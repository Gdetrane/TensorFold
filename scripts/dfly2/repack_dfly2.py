"""Stream a DFly2 HF checkpoint into the two safetensors consumed by loadDFly."""
import argparse
import json
import math
from pathlib import Path
import struct
import tempfile

from inspect_checkpoint import DEFAULT_MODEL, WIDTH, checkpoint

SPLIT_PROJECTIONS = ("gate_proj.weight", "up_proj.weight", "attention.q_in.weight",
                     "attention.kv_in.weight", "attention.block_gate.weight")
CORR = "model.hidden_correction."
RANK_BYTES = 4_529_862_920


def shard_axis(key):
    if key.endswith(("wo_b.weight", "shared_experts.w2.weight", "down_proj.weight")):
        return 1
    if key.endswith(("wq_b.weight", "wo_a.weight", "shared_experts.w1.weight",
                     "shared_experts.w3.weight", "gate_proj.weight", "up_proj.weight",
                     "block_gate.weight", "attn_sink", "block_sink", "block_rel_bias",
                     "block_gate_bias")):
        return 0
    return None


def local_shape(shape, axis):
    if axis is None:
        return shape
    if shape[axis] % 2:
        raise ValueError(f"uneven TP2 split: {shape}, axis {axis}")
    result = list(shape)
    result[axis] //= 2
    return tuple(result)


def half_bytes(raw, shape, axis, rank):
    if axis is None:
        return raw
    if axis == 0:
        n = len(raw) // 2
        return raw[rank * n:(rank + 1) * n]
    row_bytes = len(raw) // shape[0]
    half = row_bytes // 2
    return b"".join(raw[i:i + half] for i in range(rank * half, len(raw), row_bytes))


def interleave(g, u, stripe):
    """Consecutive w1, w3 stripes along K, independently on every output row."""
    return b"".join(piece for i in range(0, len(g), stripe)
                    for piece in (g[i:i + stripe], u[i:i + stripe]))


def expert_chunks(entries, layer, kind, part, rank):
    for expert in range(128):
        p = f"model.layers.{layer}.ffn.experts.{expert}."
        if kind == "down":
            e = entries[p + "w2." + part]
            yield half_bytes(e.read(), e.shape, 1, rank)
        else:
            gate, up = (entries[p + proj + "." + part] for proj in ("w1", "w3"))
            yield interleave(half_bytes(gate.read(), gate.shape, 0, rank),
                             half_bytes(up.read(), up.shape, 0, rank),
                             128 if part == "weight" else 8)


def dense_chunks(entry, axis, rank, half):
    data = half_bytes(entry.read(), entry.shape, axis, rank)
    if half is not None:
        data = half_bytes(data, local_shape(entry.shape, axis), 1, half)
    yield data


def layout(entries, rank, split_wh_we):
    for layer in range(3):
        for kind, part, shape in (
            ("gate_up", "weight", (128, 1152, 20, 256)), ("gate_up", "scale", (128, 1152, 20, 16)),
            ("down", "weight", (128, 5120, 576)), ("down", "scale", (128, 5120, 36))
        ):
            key = f"model.layers.{layer}.ffn.experts.{kind}.{part}"
            yield key, "U8", shape, expert_chunks(entries, layer, kind, part, rank)
    for key, e in sorted(entries.items()):
        if ".ffn.experts." in key:
            continue
        axis = shard_axis(key)
        shape = local_shape(e.shape, axis)
        if split_wh_we and key.removeprefix(CORR) in SPLIT_PROJECTIONS:
            for half, suffix in enumerate((".wh", ".we")):
                yield key + suffix, e.dtype, local_shape(shape, 1), dense_chunks(e, axis, rank, half)
        else:
            yield key, e.dtype, shape, dense_chunks(e, axis, rank, None)


def write_rank(path, entries, rank, split_wh_we):
    size = 0
    header = {"__metadata__": {"model": "DFly2-B6", "tp_rank": str(rank), "tp_size": "2",
                               "split_wh_we": str(split_wh_we).lower()}}
    tensors = list(layout(entries, rank, split_wh_we))
    for key, dtype, shape, _ in tensors:
        end = size + math.prod(shape) * WIDTH[dtype]
        header[key] = dict(dtype=dtype, shape=shape, data_offsets=[size, end])
        size = end
    if size != RANK_BYTES:
        raise ValueError(f"unexpected DFly2 payload: {size}")
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * (-(len(h) + 8) % 128)
    with path.open("xb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        start = f.tell()
        for key, _, _, chunks in tensors:
            for chunk in chunks:
                f.write(chunk)
            if f.tell() - start != header[key]["data_offsets"][1]:
                raise ValueError(f"wrong size for {key}")
    print(f"{path.name}: {size} payload bytes, {path.stat().st_size} file bytes", flush=True)


def repack(model, out, split_wh_we=False):
    entries = checkpoint(model)
    if out.exists():
        raise FileExistsError(f"choose a new output directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        packed = Path(temp) / "packed"
        packed.mkdir()
        for rank in range(2):
            write_rank(packed / f"rank{rank}.safetensors", entries, rank, split_wh_we)
        packed.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split-wh-we", action="store_true")
    args = parser.parse_args()
    repack(args.model, args.out, args.split_wh_we)
