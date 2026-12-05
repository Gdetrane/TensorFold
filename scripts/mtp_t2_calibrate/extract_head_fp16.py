"""Cache the frozen shared vocabulary head as [vocab,hidden] FP16 for offline replay.

Pass a checkpoint directory, a numbered shard in a checkpoint, or a dense head file.
EXL3 decoding uses TensorFold's CPU reference (--engine), in whole Hadamard blocks.
"""
import argparse
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from markov import tensor_digest

SHARED = "head.weight"
SHARED_SHAPE = (129280, 5120)
DENSE_NAMES = (SHARED, "lm_head.weight", "language_model.lm_head.weight")


def extract(source, output, shape=SHARED_SHAPE):
    if output.exists():
        raise FileExistsError(output)
    if source.is_dir():
        shards = sorted(source.glob("*.safetensors"))
    elif source.is_file() and source.match("model-*-of-*.safetensors"):
        # The EAQ kit packs the shared head in shard 38 and the Markov tables in 39.
        shards = sorted(source.parent.glob("model-*-of-*.safetensors"))
    else:
        shards = [source]
    matches = []
    for path in shards:
        with safe_open(path, framework="pt", device="cpu") as f:
            matches.extend((path, k) for k in (*DENSE_NAMES, "head.trellis") if k in f.keys())
    if len(matches) != 1:
        raise ValueError(f"expected exactly one shared head in {source}, found {matches}")
    path, key = matches[0]
    with safe_open(path, framework="pt", device="cpu") as f:
        if key == "head.trellis":
            from tensorfold.cuda.exl3 import format as exl3

            words = f.get_tensor(key)
            width, vocab = words.shape[0] * 16, words.shape[1] * 16
            if (vocab, width) != shape or vocab % 128 or width % 128 or "head.bias" in f.keys():
                raise ValueError("unexpected EXL3 head dimensions or bias")
            a, b = (f.get_tensor(k) for k in ("head.suh", "head.svh"))
            if (a.shape != (width,) or b.shape != (vocab,) or
                    a.dtype != torch.float16 or b.dtype != torch.float16):
                raise ValueError("invalid EXL3 head scales")
            cb = next((name for name in ("mul1", "mcg") if "head." + name in f.keys()), "3inst")
            bits = exl3.bits_of(words.shape)
            dense = torch.empty(shape, dtype=torch.float16)
            for i in range(0, vocab, 512):
                end = min(i + 512, vocab)
                block = exl3.dequantize(words[:, i // 16:end // 16], a, b[i:end], bits, cb)
                dense[i:end].copy_(torch.from_numpy(block.T))
        else:
            dense = f.get_tensor(key)
            if dense.shape != shape or dense.dtype not in (torch.float16, torch.float32, torch.bfloat16):
                raise ValueError("unexpected dense head shape or dtype")
            dense = dense.half().contiguous()
    for chunk in dense.split(1024):
        if not chunk.isfinite().all():
            raise ValueError("nonfinite FP16 head")
    digest = tensor_digest(dense)
    with NamedTemporaryFile(dir=output.parent, delete=False) as t:
        temp = Path(t.name)
    try:
        save_file({SHARED: dense}, temp, metadata={"format": "dspark-shared-head-fp16-v1",
                  "sha256": digest, "source": path.name, "tensor": key})
        os.link(temp, output)
    finally:
        temp.unlink(missing_ok=True)
    return digest


def read_head(path, shape=SHARED_SHAPE):
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if f.keys() != [SHARED] or meta.get("format") != "dspark-shared-head-fp16-v1":
            raise ValueError("expected extract_head_fp16.py cache")
        h = f.get_tensor(SHARED)
        if (h.dtype != torch.float16 or h.shape != shape or tensor_digest(h) != meta.get("sha256")
                or not all(c.isfinite().all() for c in h.split(1024))):
            raise ValueError("invalid frozen FP16 head")
        return h


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--engine", type=Path, help="frozen Python TensorFold checkout for EXL3")
    args = p.parse_args()
    if args.engine:
        sys.path.insert(0, str(args.engine / "src"))
    print(extract(args.source, args.output), args.output)
