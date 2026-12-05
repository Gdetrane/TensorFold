"""Collect aligned DSpark tap windows and T=2 teacher rows from the r29 MLX trainer."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np


def anchors(row, count, block=5):
    """Anchor q predicts ids[q+1:q+block+1]. Keep whole supervised blocks."""
    if row.get("kind", "sup") != "sup":
        return []
    ids = row["input_ids"]
    mask = row.get("loss_mask")
    start = int(row["loss_start"])
    if not 1 <= start < len(ids) or (mask is not None and len(mask) != len(ids)):
        raise ValueError("invalid supervision mask or loss_start")
    choices = [q for q in range(max(1, start - 1), len(ids) - block)
               if mask is None or all(mask[q + 1:q + block + 1])]
    indices = np.linspace(0, len(choices) - 1, min(count, len(choices)), dtype=int)
    return [choices[i] for i in indices]


def capture(model, row, scale, positions, k):
    from exl3_mlx import loop
    import mlx.core as mx

    if model.passes != 2 or model.control or model.loop is None:
        raise ValueError("capture requires the loaded T=2 adapter and control off")
    layers = (37, 38, 39)
    taps = {}

    class TappedLayer(loop.Layer):
        def forward(self, hs, *args, **kwargs):
            i = self.W.layer
            if i in layers:
                x = hs[0].astype(mx.float32)
                if x.ndim != 3 or x.shape[1] != 4:
                    raise ValueError("expected [positions, 4, hidden] coda input")
                taps[i] = (((x[:, 0] + x[:, 1] + x[:, 2] + x[:, 3]) * 0.25)
                           .astype(mx.bfloat16))
                mx.eval(taps[i])
            return super().forward(hs, *args, **kwargs)

    with patch.object(loop, "Layer", TappedLayer):
        h, pre, _, _ = model.forward(row, {i: {} for i in model.layers}, scale, keep=False)
    if set(taps) != set(layers):
        raise ValueError("missing DSpark target layer inputs")
    final = loop.final_collapse(h, pre, model.norm, model.cfg["rms_norm_eps"])
    ids = row["input_ids"]
    for q in positions:
        window = mx.concatenate([taps[i][max(0, q - 128):q] for i in layers], axis=-1)
        hidden = final[q:q + 5]
        logits = loop._logits(hidden, model.head)
        top = mx.argpartition(-logits, kth=k - 1, axis=-1)[:, :k].astype(mx.int32)
        yield q, {"taps": window, "h_final": h[q:q + 5], "pre_final": pre[q:q + 5],
                  "tokens": mx.array(ids[q:q + 6], dtype=mx.int32), "top_ids": top,
                  "top_logits": mx.take_along_axis(logits, top, axis=-1),
                  "logsumexp": mx.logsumexp(logits, axis=-1),
                  "teacher_argmax": mx.argmax(logits, axis=-1).astype(mx.int32)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trainer", "pack", "checkpoint", "entries", "rows", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--anchors-per-row", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=64)
    args = parser.parse_args()
    if args.anchors_per_row < 1 or not 1 <= args.top_k < 129280:
        parser.error("require positive anchor count and 1 <= top-k < vocab")
    sys.path.insert(0, str(args.trainer / "tools"))
    import loop_sft_train as sft
    import mlx.core as mx

    ckpt = args.checkpoint
    if (ckpt / "loop").is_dir():
        ckpt = ckpt / "loop"
    meta = json.loads((ckpt / "loop_config.json").read_text())
    spec, params = sft.LP.load_loop(ckpt)  # checks the checkpoint SHA before use
    cfg = meta["training"]["cfg"]
    if cfg.get("control") or spec.passes < 2 or spec.lora_mode != "stem":
        raise ValueError("expected an r29 recurrent stem checkpoint trained for at least two passes")
    scale = float(cfg["scale"])
    model = sft.LP.LoopModel(args.pack, spec, layers=range(21, 40), boundary=20, frozen_spec_layers=(20,))
    if list(model.cfg["dspark_target_layer_ids"]) != [37, 38, 39]:
        raise ValueError("incompatible DSpark tap locations")
    model.set_loop(params)
    model.passes = 2
    rows, missing = sft.load_rows([args.rows], sft.T.index_entries(args.entries))
    if missing:
        raise ValueError(f"{missing} rows missing cached boundary-20 entries")
    args.out.mkdir(parents=True, exist_ok=False)
    frames = []
    skipped = 0
    for row_index, row in enumerate(rows):
        positions = anchors(row, args.anchors_per_row)
        if not positions:
            skipped += 1
            continue
        row_hash = hashlib.sha256(np.asarray(row["input_ids"], dtype="<i8").tobytes()).hexdigest()
        prompt = row.get("prompt_text") or row["input_ids"][:row["loss_start"]]
        group = hashlib.sha256(json.dumps(prompt, ensure_ascii=False).encode()).hexdigest()
        for q, tensors in capture(model, row, scale, positions, args.top_k):
            name = f"{row_index}-{row_hash}-{q}.safetensors"
            path = args.out / name
            mx.save_safetensors(str(path), tensors)
            frames.append({"file": name, "q": q, "group": group, "row": row_hash,
                           "source": row.get("source", ""), "task": row.get("task_id")})
    if not frames:
        raise ValueError("no supervised five-step blocks in these rows")
    manifest = {"schema": "dspark-t2-teacher-v1", "adapter_sha256": meta["loop_sha256"],
                "scale": scale, "depth": 2, "frames": frames, "rows_without_supervised_block": skipped}
    (args.out / "manifest.json").write_text(json.dumps(manifest) + "\n")
    print(f"{len(frames)} blocks, {len(rows)} input rows, {skipped} rows without a full block")


if __name__ == "__main__":
    main()
