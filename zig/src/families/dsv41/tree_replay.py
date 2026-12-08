"""Replay the Zig frontier on stitched frames using the receipt's exact conditional logits."""
import argparse
import ctypes as ct
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open


class Top(ct.Structure):
    _fields_ = [("ids", ct.c_uint32 * 4), ("probabilities", ct.c_float * 4)]


Callback = ct.CFUNCTYPE(ct.c_bool, ct.c_uint8, ct.c_uint32, ct.POINTER(Top))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("receipt", type=Path)
    parser.add_argument("library", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.receipt.resolve().parent))
    from eval_tree_spec import REPLAY_ROOT, STOCK_MODEL, load_stock_markov, stitch_split

    expected = json.loads(args.receipt.read_text())
    manifest = json.loads((REPLAY_ROOT / "manifest.json").read_text())
    head, embed = load_stock_markov(STOCK_MODEL, manifest, "cuda")
    head = head.T.contiguous()
    fn = ct.CDLL(str(args.library.resolve())).replayTree
    fn.argtypes = [Callback, ct.c_float, ct.c_uint8, ct.c_uint32, ct.POINTER(ct.c_uint32), ct.POINTER(ct.c_uint32)]
    fn.restype = ct.c_bool
    configs = [(0.15, 8), (0.12, 11)]
    for split in ("val", "train"):
        items = stitch_split(REPLAY_ROOT / split)
        totals = {c: [0, 0, 0] for c in configs}
        for item in items:
            with safe_open(item["path"], framework="pt", device="cpu") as f:
                base = f.get_tensor("base").to(device="cuda", dtype=torch.float32)
            scores = {}
            callback_errors = []

            @Callback
            def expand(depth, token, dst):
                try:
                    key = depth, token
                    if key not in scores:
                        logits = base[depth] + (embed[token].half() @ head).float()
                        values, ids = logits.topk(4)
                        probs = (values - torch.logsumexp(logits, dim=-1)).exp()
                        scores[key] = Top((ct.c_uint32 * 4)(*ids.tolist()), (ct.c_float * 4)(*probs.tolist()))
                    dst[0] = scores[key]
                    return True
                except Exception as exc:
                    callback_errors.append(exc)
                    return False

            for config in configs:
                result = (ct.c_uint32 * 3)()
                if not fn(expand, *config, item["prev"], (ct.c_uint32 * 5)(*item["future5"]), result):
                    raise RuntimeError(callback_errors or "Zig frontier rejected frame")
                totals[config] = [a + b for a, b in zip(totals[config], result)]
        for (tau, budget), counts in totals.items():
            n = len(items)
            reference = expected[split]["policies"][f"adapt_tau{tau:.2f}_B{budget}"]
            means = [v/n for v in counts]
            print(split, n, tau, budget, "rows / emitted / capped-at-five", counts, means, flush=True)
            assert n == expected[split]["n_frames"]
            assert round(means[0], 3) == reference["mean_rows"]
            assert round(means[1], 4) == reference["e_tok_per_round"]


if __name__ == "__main__":
    main()

