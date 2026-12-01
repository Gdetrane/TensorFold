"""Pair live `DFL2` binary hidden-state dumps with `r24-30L-asym` HTTP traces.

Reads:
  1. Binary `DFL2` frame file dumped by `dfly2.zig` (`TF_DS_DFLY2_DUMP_FRAMES`), fixed
     `61,456` bytes/record (packed little-endian `<Iqi` + `[6 * 5120]u16`):
       - `[0..4)`     `magic: u32 = 0x44464C32` ("DFL2")
       - `[4..12)`    `anchor_pos: i64` (`q0[0]`, 0-based position in sequence)
       - `[12..16)`   `anchor_id: i32` (`tokens[0]`, exact token at `anchor_pos`)
       - `[16..61456)` `final_norm: bf16[6, 5120]` (row-major `[slot, hidden]`)
  2. JSONL trace file produced by `collect_r24_traces.py` (sequential 1-prompt-at-a-time
     `r24-30L-asym` completions with exact `prompt_tokens` + `completion_ids`).

Matches every dumped `(anchor_pos, anchor_id)` to `seq[anchor_pos] == anchor_id` and extracts
exact ground-truth `target_tokens = seq[anchor_pos + 1 : anchor_pos + 6]`, emitting a compact
`.pt` dataset grouped by `trace_id` for prompt-level train/val splitting in `distill_hc.py`.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import struct
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from __init__ import ensure_dfly2_path
else:
    from . import ensure_dfly2_path

ensure_dfly2_path()

DFL2_MAGIC = 0x44464C32  # "DFL2"
DFL2_HEADER_STRUCT = struct.Struct("<Iqi")  # magic: u32, anchor_pos: i64, anchor_id: i32 (16 B)
DFL2_SLOTS = 6
DFL2_HIDDEN = 5120
DFL2_RECORD_BYTES = DFL2_HEADER_STRUCT.size + DFL2_SLOTS * DFL2_HIDDEN * 2  # 61,456 B


def record_bytes_for_hidden(hidden: int = DFL2_HIDDEN, slots: int = DFL2_SLOTS) -> int:
    return DFL2_HEADER_STRUCT.size + slots * hidden * 2


def write_dfl2_frames(
    path: Path,
    frames: Sequence[tuple[int, int, torch.Tensor]],
    *,
    hidden: int = DFL2_HIDDEN,
    slots: int = DFL2_SLOTS,
) -> Path:
    """Write packed `DFL2` binary records `(anchor_pos, anchor_id, final_norm[slots, hidden])`."""
    if sys.byteorder != "little":
        raise RuntimeError("DFL2 binary format requires a little-endian host")
    path.parent.mkdir(parents=True, exist_ok=True)
    expected_shape = (slots, hidden)
    with path.open("wb") as f:
        for anchor_pos, anchor_id, final_norm in frames:
            t = final_norm.detach().cpu().to(torch.bfloat16).contiguous()
            if tuple(t.shape) != expected_shape:
                raise ValueError(f"Expected final_norm shape {expected_shape}, got {tuple(t.shape)}")
            f.write(DFL2_HEADER_STRUCT.pack(DFL2_MAGIC, int(anchor_pos), int(anchor_id)))
            buf = (ctypes.c_ubyte * t.nbytes).from_address(t.data_ptr())
            f.write(memoryview(buf).cast("B"))
    return path


def read_dfl2_frames(
    path: Path,
    *,
    hidden: int = DFL2_HIDDEN,
    slots: int = DFL2_SLOTS,
    allow_truncated: bool = False,
    max_records: int | None = None,
) -> dict[str, torch.Tensor]:
    """Read a `DFL2` binary dump into contiguous CPU tensors (`anchor_pos`, `anchor_id`, `final_norm`)."""
    if sys.byteorder != "little":
        raise RuntimeError("DFL2 binary format requires a little-endian host")
    rec_bytes = record_bytes_for_hidden(hidden=hidden, slots=slots)
    raw = path.read_bytes()
    file_size = len(raw)
    rem = file_size % rec_bytes
    if rem != 0 and not allow_truncated:
        raise ValueError(
            f"{path}: size {file_size} is not a multiple of {rec_bytes} bytes "
            f"(trailing {rem} bytes; pass --allow-truncated to ignore incomplete tail)"
        )
    n_records = file_size // rec_bytes
    if max_records is not None:
        n_records = min(n_records, max_records)

    anchor_pos = torch.empty((n_records,), dtype=torch.int64)
    anchor_id = torch.empty((n_records,), dtype=torch.int64)
    final_norm = torch.empty((n_records, slots, hidden), dtype=torch.bfloat16)

    mv = memoryview(raw)
    hdr_size = DFL2_HEADER_STRUCT.size
    payload_bytes = slots * hidden * 2
    for idx in range(n_records):
        base = idx * rec_bytes
        magic, pos, aid = DFL2_HEADER_STRUCT.unpack_from(mv, base)
        if magic != DFL2_MAGIC:
            raise ValueError(
                f"{path}: bad magic at record {idx} (byte {base}): got 0x{magic:08x}, expected 0x{DFL2_MAGIC:08x}"
            )
        anchor_pos[idx] = pos
        anchor_id[idx] = aid
        # Copy slice into mutable bytearray view for torch.frombuffer without warnings.
        payload = bytearray(mv[base + hdr_size : base + hdr_size + payload_bytes])
        final_norm[idx] = torch.frombuffer(payload, dtype=torch.bfloat16).reshape(slots, hidden)

    return {
        "anchor_pos": anchor_pos,
        "anchor_id": anchor_id,
        "final_norm": final_norm,
    }


def load_traces_jsonl(path: Path) -> list[dict[str, Any]]:
    traces: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            row.setdefault("id", f"trace-{idx:04d}")
            row.setdefault("category", "general")
            traces.append(row)
    return traces


def _match_in_trace(
    trace: Mapping[str, Any], anchor_pos: int, anchor_id: int, *, n_next: int = 5
) -> tuple[str, list[int] | None]:
    """Check if `(anchor_pos, anchor_id)` matches `trace`.

    Returns:
      - `("matched", target_tokens[5])`: exact match with >= 5 subsequent verified tokens
      - `("tail_short", None)`: exact match near end of completion (< 5 tokens left before EOS)
      - `("miss", None)`: `(anchor_pos, anchor_id)` does not match this trace
    """
    comp = trace.get("completion_ids")
    prompt_tokens = trace.get("prompt_tokens")
    prompt_ids = trace.get("prompt_ids")

    # 1. Exact server-aligned completion check (`prompt_tokens + k == anchor_pos`).
    if isinstance(comp, list) and prompt_tokens is not None:
        p = int(prompt_tokens)
        k = anchor_pos - p
        if 0 <= k < len(comp) and int(comp[k]) == anchor_id:
            if k + n_next < len(comp):
                return "matched", [int(t) for t in comp[k + 1 : k + 1 + n_next]]
            return "tail_short", None
        if k == -1 and isinstance(prompt_ids, list) and prompt_ids and int(prompt_ids[-1]) == anchor_id:
            if len(comp) >= n_next:
                return "matched", [int(t) for t in comp[:n_next]]
            return "tail_short", None

    # 2. Fallback: full concatenated `token_ids` (e.g. non-TensorFold or local-tokenized traces).
    seq = trace.get("token_ids")
    if isinstance(seq, list) and 0 <= anchor_pos < len(seq) and int(seq[anchor_pos]) == anchor_id:
        if anchor_pos + n_next < len(seq):
            return "matched", [int(t) for t in seq[anchor_pos + 1 : anchor_pos + 1 + n_next]]
        return "tail_short", None

    return "miss", None


def pair_frames_with_traces(
    frames: Mapping[str, torch.Tensor],
    traces: Sequence[Mapping[str, Any]],
    *,
    dedupe: bool = True,
) -> dict[str, Any]:
    """Pair binary `DFL2` frames with sequential HTTP traces into a prompt-grouped `.pt` dataset."""
    anchor_pos_all = frames["anchor_pos"]
    anchor_id_all = frames["anchor_id"]
    final_norm_all = frames["final_norm"]
    n_frames = int(anchor_pos_all.shape[0])

    # Group matched frame indices & target tokens per trace_idx to preserve prompt boundaries.
    buckets: dict[int, list[tuple[int, list[int]]]] = {}
    seen_pos: set[tuple[int, int]] = set()
    dropped_tail_short = 0
    dropped_unmatched = 0
    dropped_duplicate = 0

    has_ranges = bool(traces) and all(
        "frame_start_idx" in t and "frame_end_idx" in t for t in traces
    )

    if has_ranges:
        covered = set()
        for t_idx, trace in enumerate(traces):
            lo = max(0, int(trace["frame_start_idx"]))
            hi = min(n_frames, int(trace["frame_end_idx"]))
            for f_idx in range(lo, hi):
                covered.add(f_idx)
                pos = int(anchor_pos_all[f_idx].item())
                aid = int(anchor_id_all[f_idx].item())
                status, tgt = _match_in_trace(trace, pos, aid)
                if status == "matched" and tgt is not None:
                    key = (t_idx, pos)
                    if dedupe and key in seen_pos:
                        dropped_duplicate += 1
                    else:
                        seen_pos.add(key)
                        buckets.setdefault(t_idx, []).append((f_idx, tgt))
                elif status == "tail_short":
                    dropped_tail_short += 1
                else:
                    dropped_unmatched += 1
        dropped_unmatched += n_frames - len(covered)
    else:
        # Chronological stream-cursor pairing (requests were issued 1-by-1 in `traces` order).
        cur_trace = 0
        last_pos = -1
        n_traces = len(traces)
        for f_idx in range(n_frames):
            pos = int(anchor_pos_all[f_idx].item())
            aid = int(anchor_id_all[f_idx].item())
            matched_trace: int | None = None
            matched_status = "miss"
            matched_tgt: list[int] | None = None

            # First try staying on current trace if anchor_pos strictly increases.
            if cur_trace < n_traces and pos > last_pos:
                status, tgt = _match_in_trace(traces[cur_trace], pos, aid)
                if status != "miss":
                    matched_trace = cur_trace
                    matched_status = status
                    matched_tgt = tgt

            # Otherwise advance forward through subsequent traces.
            if matched_trace is None:
                for cand in range(cur_trace + 1, n_traces):
                    status, tgt = _match_in_trace(traces[cand], pos, aid)
                    if status != "miss":
                        matched_trace = cand
                        matched_status = status
                        matched_tgt = tgt
                        cur_trace = cand
                        break

            # Last resort: check if frame was a duplicate/retry of current trace (pos <= last_pos).
            if matched_trace is None and cur_trace < n_traces:
                status, tgt = _match_in_trace(traces[cur_trace], pos, aid)
                if status != "miss":
                    matched_trace = cur_trace
                    matched_status = status
                    matched_tgt = tgt

            if matched_trace is None:
                dropped_unmatched += 1
                continue

            last_pos = pos
            if matched_status == "tail_short":
                dropped_tail_short += 1
                continue
            assert matched_tgt is not None
            key = (matched_trace, pos)
            if dedupe and key in seen_pos:
                dropped_duplicate += 1
                continue
            seen_pos.add(key)
            buckets.setdefault(matched_trace, []).append((f_idx, matched_tgt))

    samples: list[dict[str, Any]] = []
    category_frames: Counter[str] = Counter()
    matched_frames = 0
    for t_idx in sorted(buckets):
        rows = buckets[t_idx]
        if not rows:
            continue
        trace = traces[t_idx]
        f_indices = [r[0] for r in rows]
        idx_t = torch.tensor(f_indices, dtype=torch.int64)
        targets = torch.tensor([r[1] for r in rows], dtype=torch.int64)
        cat = str(trace.get("category", "general"))
        tid = str(trace.get("id", f"trace-{t_idx:04d}"))
        samples.append(
            {
                "case": tid,
                "trace_id": tid,
                "category": cat,
                "has_hidden_state": True,
                "has_target_tokens": True,
                "anchor_ids": anchor_id_all.index_select(0, idx_t).clone(),
                "anchor_pos": anchor_pos_all.index_select(0, idx_t).clone(),
                "final_norm": final_norm_all.index_select(0, idx_t).clone(),
                "target_tokens": targets,
            }
        )
        matched_frames += len(rows)
        category_frames[cat] += len(rows)

    usable_frames = max(1, n_frames - dropped_tail_short)
    stats = {
        "total_frames": n_frames,
        "matched_frames": matched_frames,
        "dropped_tail_short": dropped_tail_short,
        "dropped_unmatched": dropped_unmatched,
        "dropped_duplicate": dropped_duplicate,
        "matched_traces": len(samples),
        "total_traces": len(traces),
        "pairing_mode": "frame_ranges" if has_ranges else "chronological_cursor",
        "match_rate_usable": round(matched_frames / usable_frames, 4) if n_frames else 0.0,
        "per_category_frames": dict(sorted(category_frames.items())),
    }
    return {
        "kind": "paired_real_frames",
        "samples": samples,
        "stats": stats,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, required=True, help="Path to DFL2 binary dump file.")
    parser.add_argument("--traces", type=Path, required=True, help="Path to JSONL traces from collect_r24_traces.py.")
    parser.add_argument("--out", type=Path, required=True, help="Output paired `.pt` dataset path.")
    parser.add_argument("--summary", type=Path, help="Optional JSON summary output path (default: <out>.summary.json).")
    parser.add_argument("--hidden", type=int, default=DFL2_HIDDEN, help="Hidden dimension (default: 5120).")
    parser.add_argument("--allow-truncated", action="store_true", help="Ignore incomplete trailing record bytes.")
    parser.add_argument("--no-dedupe", action="store_true", help="Keep duplicate (trace_id, anchor_pos) records.")
    parser.add_argument("--max-records", type=int, help="Optional cap on binary records read.")
    args = parser.parse_args(argv)

    frames = read_dfl2_frames(
        args.frames,
        hidden=args.hidden,
        allow_truncated=args.allow_truncated,
        max_records=args.max_records,
    )
    traces = load_traces_jsonl(args.traces)
    dataset = pair_frames_with_traces(frames, traces, dedupe=not args.no_dedupe)
    dataset["frames_path"] = str(args.frames)
    dataset["traces_path"] = str(args.traces)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dataset, args.out)
    summary_path = args.summary or args.out.with_suffix(".summary.json")
    summary_payload = {"out": str(args.out), **dataset["stats"]}
    summary_path.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary_payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
