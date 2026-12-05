"""Merge one TP2 capture into prompt-disjoint dspark-t2-replay-v2 train/val splits.

On BOTH ranks of a fresh offline EXL3 + TFQ3 + loop-adapter serving run set
TF_DS_MTP_CAPTURE_DIR=/path/to/new/run TF_DS_GRAPHS=0 TF_DS_LOOP_MODE=always
TF_DS_LOOP_DEPTH=2 TF_DS_MTP_CAPTURE_MAX_FRAMES=5000 TF_DS_MTP_CAPTURE_BASE=1.
Use the normal DSpark-enabled recipe. For tf-dsv41-lanes use --graphs 0 and
T=2 requests. One active stream and TF_DS_FIX_K=5 (--fix-k 5 in the harness)
maximize five-slot coverage. Use at least two distinct prompts. A reused pool
slot starts a new session. Identical prompt token sequences stay in one split.
Capture records slot zero, including shorter grants, and stops at the frame cap.
BASE=0 retains BF16 features and teacher statistics for feature-space training.
Markov fitting needs BASE=1 and a reader that masks v2 frames to valid_slots.
The trainer CLI at 5c0b8435e accepts v1 only. An unset, empty or "0" DIR, or MAX_FRAMES=0,
disables capture. Existing rank files are never truncated or appended across runs.

After collection pass the two local files (they may be in different directories):
  uv run --with numpy --with 'safetensors>=0.8' python merge_spark_capture.py \
      --rank0 /data/rank0.bin --rank1 /data/rank1.bin --out /data/replay

tokens = [pending, *target_tokens]. valid_slots is a count (1..5); only the
first valid_slots target rows are supervised. The final valid label can be a
rejection. Targets are also clipped to the stream's committed history after
length limits, EOS and forced-token policies. draft_input_tokens store Markov predecessors, with -1 for
unavailable tail tokens of short passes. Invalid teacher IDs and labels are -1.
"""
import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import json
from pathlib import Path
import struct
import tempfile

import numpy as np
from safetensors import TensorSpec, serialize_file


BLOCK, COLS, HIDDEN, K = 5, 64640, 5120, 64
HEADER = struct.Struct("<8sQQIIfI32s32s")
FRAME = struct.Struct("<5Q32s5i5i2I2f4BI")
TOP = np.dtype([("ids", "<i4", K), ("values", "<f4", K), ("lse", "<f4")])
SCHEMA = "dspark-t2-replay-v2"


def exact(f, size):
    b = f.read(size)
    if len(b) != size:
        raise ValueError(f"{f.name}: truncated capture at byte {f.tell()}")
    return b


def header(f, rank):
    magic, loop, tfq3, r, base, scale, reserved, head, embed = HEADER.unpack(exact(f, HEADER.size))
    if (magic != b"MTP2CAP1" or r != rank or base not in (0, 1) or reserved
            or not np.isfinite(scale)):
        raise ValueError(f"{f.name}: invalid capture header or rank")
    return dict(has_base=bool(base), head_sha256=head.hex(), embed_sha256=embed.hex(),
                loop_digest=f"{loop:016x}", tfq3_digest=f"{tfq3:016x}", scale=scale)


@dataclass
class Record:
    frame: int
    session: int
    passed: int
    verify: int
    q: int
    group: str
    inputs: tuple
    targets: tuple
    rows: int
    valid: int
    params: tuple
    greedy: int
    top: np.ndarray
    h: np.ndarray | None
    base: np.ndarray | None

    def identity(self):
        return (self.frame, self.session, self.passed, self.verify, self.q, self.group,
                self.inputs, self.rows, self.params)


def record(f, rank, has_base):
    raw = f.read(FRAME.size)
    if not raw:
        return None
    if len(raw) != FRAME.size:
        raise ValueError(f"{f.name}: truncated frame header")
    frame, session, passed, verify, q, prompt, *fields = FRAME.unpack(raw)
    inputs, targets = tuple(fields[:5]), tuple(fields[5:10])
    rows, valid, omega, margin, depth, ref, space, cut, greedy = fields[10:]
    if (not session < passed < verify or not 1 <= rows <= BLOCK or depth != 2 or cut not in (0, 1)
            or ref not in (0, 1) or space not in (0, 1) or greedy not in (0, 1)
            or not 0 <= omega <= 1 or not 0 <= margin <= 1):
        raise ValueError(f"{f.name}: invalid frame {frame} metadata")
    n_inputs = inputs.index(-1) if -1 in inputs else BLOCK
    if (n_inputs < rows or any(not 0 <= t < 2 * COLS for t in inputs[:n_inputs])
            or any(t != -1 for t in inputs[n_inputs:])):
        raise ValueError(f"frame {frame}: invalid Markov inputs")
    if rank == 0:
        if (not (0 if cut else 1) <= valid <= rows or any(not 0 <= t < 2 * COLS for t in targets[:valid])
                or any(t != -1 for t in targets[valid:])
                or (valid and targets[:valid - 1] != inputs[1:valid])
                or (not cut and valid < rows and targets[valid - 1] == inputs[valid])):
            raise ValueError(f"frame {frame}: invalid accepted prefix")
    elif valid != 0 or cut or greedy or targets != (-1,) * BLOCK:
        raise ValueError(f"frame {frame}: unexpected follower labels")

    top = np.frombuffer(exact(f, rows * TOP.itemsize), TOP)
    ids, values, lse = top["ids"], top["values"], top["lse"]
    lo = rank * COLS
    if (np.any(ids < lo) or np.any(ids >= lo + COLS) or np.any(np.diff(np.sort(ids), axis=1) == 0)
            or not np.isfinite(values).all() or not np.isfinite(lse).all()
            or np.any(values[:, 1:] > values[:, :-1])
            or np.any((values[:, 1:] == values[:, :-1]) & (ids[:, 1:] < ids[:, :-1]))
            or np.any(np.logaddexp.reduce(values.astype("d"), axis=1) >
                      np.nextafter(lse, np.float32(np.inf)))):
        raise ValueError(f"frame {frame}: invalid rank {rank} teacher statistics")
    h = base = None
    if rank == 0:
        h = np.frombuffer(exact(f, BLOCK * HIDDEN * 2), "<u2").reshape(BLOCK, HIDDEN)
        if np.any((h & 0x7f80) == 0x7f80):
            raise ValueError(f"frame {frame}: nonfinite hidden")
    if has_base:
        base = np.frombuffer(exact(f, BLOCK * COLS * 4), "<f4").reshape(BLOCK, COLS)
        if not np.isfinite(base).all():
            raise ValueError(f"frame {frame}: nonfinite base")
    return Record(frame, session, passed, verify, q, prompt.hex(), inputs, targets, rows,
                  valid, (ref, space, omega, margin), greedy, top, h, base)


def tensors(a, b):
    if a.identity() != b.identity():
        raise ValueError(f"ranks disagree on frame identity at frame {a.frame}")
    n = a.valid
    ids = np.concatenate((a.top["ids"][:n], b.top["ids"][:n]), axis=1)
    values = np.concatenate((a.top["values"][:n], b.top["values"][:n]), axis=1)
    order = np.lexsort((ids, -values), axis=1)[:, :K]
    top_ids = np.full((BLOCK, K), -1, dtype="<i4")
    top_values = np.zeros((BLOCK, K), dtype="<f4")
    lse = np.zeros(BLOCK, dtype="<f4")
    top_ids[:n] = np.take_along_axis(ids, order, axis=1)
    top_values[:n] = np.take_along_axis(values, order, axis=1)
    lse[:n] = np.logaddexp(a.top["lse"][:n].astype("d"), b.top["lse"][:n].astype("d"))
    if a.greedy and tuple(top_ids[:n, 0]) != a.targets[:n]:
        raise ValueError(f"frame {a.frame}: target draw disagrees with global greedy")
    result = dict(valid_slots=np.array(n, dtype="<i4"),
                  draft_input_tokens=np.array(a.inputs, dtype="<i4"),
                  target_tokens=np.array(a.targets, dtype="<i4"),
                  tokens=np.array((a.inputs[0], *a.targets), dtype="<i4"),
                  h_draft_final=a.h, top_ids=top_ids, top_logits=top_values,
                  logsumexp=lse, teacher_argmax=top_ids[:, 0].copy())
    if a.base is not None:
        result["base"] = np.concatenate((a.base, b.base), axis=1)
    return result


def save(path, arrays):
    # The hidden buffer is native BF16 bits. Describe it directly to safetensors
    # to avoid conversion through FP32 or requiring PyTorch for this merger.
    specs = {k: TensorSpec(dtype="bfloat16" if k == "h_draft_final" else a.dtype.name,
                           shape=a.shape, data_ptr=a.ctypes.data, data_len=a.nbytes)
             for k, a in arrays.items()}
    serialize_file(specs, path)


def manifest(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def merge(rank0, rank1, out, val_fraction=0.1):
    if not 0 < val_fraction < 1:
        raise ValueError("val-fraction must be between zero and one")
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp, ExitStack() as stack:
        stage = Path(tmp) / "dataset"
        stage.mkdir()
        ranks = [stack.enter_context(Path(p).open("rb")) for p in (rank0, rank1)]
        config = header(ranks[0], 0)
        if header(ranks[1], 1) != config:
            raise ValueError("rank headers disagree on base, weights or teacher")
        frames, sessions = [], {}
        previous = -1
        seen = 0
        params = None
        while True:
            a, b = [record(f, r, config["has_base"]) for r, f in enumerate(ranks)]
            if a is None and b is None:
                break
            if a is None or b is None:
                raise ValueError("rank files have different frame counts")
            if a.frame != seen or a.passed <= previous:
                raise ValueError("nonconsecutive frame ID or out-of-order wire steps")
            seen += 1
            previous = a.verify
            arrays = tensors(a, b)
            if a.valid == 0:  # no sampled target survived the serving core's commit
                continue
            if sessions.setdefault(a.session, a.group) != a.group:
                raise ValueError("prompt changed within a session")
            if params is not None and params != a.params:
                raise ValueError("capture contains different T=2 teacher configurations")
            params = a.params
            name = f"frame-{a.frame:07d}.safetensors"
            save(stage / name, arrays)
            frames.append(dict(file=name, group=a.group, session=a.session, q=a.q,
                               pass_step=a.passed, verify_step=a.verify, valid_slots=a.valid))

        # Prompt SHA-256 already gives a stable pseudorandom order. Choose whole
        # groups after reading the stream to guarantee nonempty splits.
        groups = sorted(set(sessions.values()))
        if len(groups) < 2:
            raise ValueError("capture needs at least two distinct prompts to split")
        val = set(groups[:max(1, min(len(groups) - 1, round(len(groups) * val_fraction)))])
        meta = dict(schema=SCHEMA, depth=2, source="spark-tp2", cd_ref=params[0],
                    cd_space=params[1], cd_omega=params[2], cd_margin=params[3], **config)
        splits = {}
        for split in ("train", "val"):
            dest = stage / split
            dest.mkdir()
            rows = [r for r in frames if (r["group"] in val) == (split == "val")]
            for row in rows:
                (stage / row["file"]).rename(dest / row["file"])
            manifest(dest / "manifest.json", dict(**meta, frames=rows))
            splits[split] = dict(frames=len(rows), valid_slots=sum(r["valid_slots"] for r in rows),
                                 prompts=len({r["group"] for r in rows}))
        manifest(stage / "manifest.json", dict(**meta, splits=splits, discarded_uncommitted=seen - len(frames)))
        stage.rename(out)
    return splits


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("rank0", "rank1", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    args = parser.parse_args()
    print(json.dumps(merge(args.rank0, args.rank1, args.out, args.val_fraction)))


if __name__ == "__main__":
    main()
