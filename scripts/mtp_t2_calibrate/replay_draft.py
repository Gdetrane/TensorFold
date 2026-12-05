"""Run both frozen TP2 DSpark ranks on one offline CUDA GPU and cache their pre-Markov logits."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import threading

import torch
from safetensors.torch import load_file, save_file

from markov import math_setup, rollout, scores, tensor_digest


def parity(got, expected):
    if got.shape != expected.shape:
        raise ValueError(f"parity shape mismatch {got.shape} vs {expected.shape}")
    diff = (got.float() - expected.float()).abs().max().item()
    if not diff < 1e-3:
        raise ValueError(f"DSpark parity failed, max_abs_diff={diff}")
    return diff


class Replay:
    def __init__(self, engine, model_dir, cap):
        # The Python kernel source used by the Zig port includes a TP2-on-one-GPU harness.
        sys.path[:0] = [str(engine / "tools/dsv41"), str(engine / "src")]
        from draft_tp_emu import EmuComm, Hub
        from tensorfold.families.deepseek_v41.cuda import dspark, model as M, weights

        self.hub = Hub(2)
        self.hub.bar = threading.Barrier(2, timeout=300)
        self.ranks = []
        for rank in range(2):
            w = weights.load(model_dir, rank, 2, n_layers=0, dspark=True)
            m = M.Model(w, EmuComm(rank, self.hub))
            d = dspark.Drafter(m)
            pool = dspark.DraftPool(d, 1)
            sc = M.SeqCache(cap=cap, ring_size=pool.ring_size)
            graph = dspark.BatchDraftGraph(d, sc, pool, 1, steps=5)
            if graph.mk is None or not graph.mk.split or not M.KV_QUANT:
                raise ValueError("need split Markov and native KV for the frozen reference")
            self.ranks.append((graph, torch.cuda.Stream()))
        dw = self.ranks[0][0].d.dw
        self.embedding, self.head = dw.markov_embed, dw.markov_head
        torch.cuda.synchronize()

    def block(self, frame, q):
        taps, tokens = frame["taps"], frame["tokens"].long()
        if taps.shape != (min(128, q), 15360) or taps.dtype != torch.bfloat16 or tokens.shape != (6,):
            raise ValueError("misaligned tap window or token block")
        token = int(tokens[0])

        @torch.inference_mode()
        def run(rank):
            graph, stream = self.ranks[rank]
            mk = graph.mk
            try:
                with torch.cuda.stream(stream):
                    graph.d.absorb_many(graph.dp, graph.sc, [(0, taps.cuda(), q - len(taps))])
                    # This is draft.zig's .local probe before the real Markov kernel consumes it.
                    local = []
                    def capture(x):
                        local.append(x)
                        return x  # split TP2: logits_of is the identity
                    mk.logits_of = capture
                    try:
                        drafts, = graph.run([token], [q], [0])
                    finally:
                        del mk.logits_of
                    lg, = local
                    teacher_prev = tokens[:-1].contiguous().cuda()
                    bias = torch.empty_like(lg, dtype=torch.float16)
                    mk.bias(teacher_prev, 1, mk.none, bias, mk.cols, len(teacher_prev))
                    return lg.cpu(), (lg + bias.float()).cpu(), drafts
            except BaseException:
                self.hub.bar.abort()
                raise

        with ThreadPoolExecutor(max_workers=2) as workers:
            a, b = workers.map(run, range(2))
        if a[2] != b[2]:
            raise ValueError("TP ranks disagree on stock proposals")
        base = torch.cat((a[0], b[0]), dim=1).cuda()
        ref = torch.cat((a[1], b[1]), dim=1).cuda()
        t = tokens.cuda()
        diff = parity(scores(base, t[:-1], self.head, self.embedding), ref)
        if rollout(base, t, self.head, self.embedding).tolist() != a[2]:
            raise ValueError("stock autoregressive proposals differ from frozen engine")
        return base.cpu(), diff


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("engine", "model", "teacher", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--zig-goldens", type=Path, help="matched .local probe halves for each input frame")
    args = parser.parse_args()
    math_setup()
    manifest = json.loads((args.teacher / "manifest.json").read_text())
    if manifest["schema"] != "dspark-t2-teacher-v1" or manifest["depth"] != 2 or not manifest["frames"]:
        raise ValueError("expected complete MLX T=2 teacher frames")
    replay = Replay(args.engine, args.model, max(r["q"] for r in manifest["frames"]) + 5)
    args.out.mkdir(parents=True, exist_ok=False)
    peak = 0.0
    zig_peak = None
    for row in manifest["frames"]:
        name = row["file"]
        t = load_file(args.teacher / name)
        base, diff = replay.block(t, row["q"])
        if args.zig_goldens:
            refs = load_file(args.zig_goldens / name)
            expected = torch.cat((refs["local_rank0"], refs["local_rank1"]), dim=1)
            zig_peak = max(zig_peak or 0.0, parity(base, expected))
        peak = max(peak, diff)
        save_file({**{k: t[k] for k in ("tokens", "top_ids", "top_logits", "logsumexp", "teacher_argmax")},
                   "base": base}, args.out / name)
    manifest.update(schema="dspark-t2-replay-v1", head_sha256=tensor_digest(replay.head),
                    embed_sha256=tensor_digest(replay.embedding), score_max_abs=peak,
                    zig_local_max_abs=zig_peak)
    (args.out / "manifest.json").write_text(json.dumps(manifest) + "\n")
    print(f"{len(manifest['frames'])} stock blocks, score max_abs_diff={peak}, Zig .local={zig_peak}")


if __name__ == "__main__":
    main()
