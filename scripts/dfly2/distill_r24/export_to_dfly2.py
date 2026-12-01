"""Merge trained DFly2 `hidden_correction` LoRA/weights into a clean HF safetensors checkpoint.

Outputs a standard HF checkpoint directory compatible with:
  - `scripts/dfly2/inspect_checkpoint.py`
  - `scripts/dfly2/repack_dfly2.py` (BF16, `--split-wh-we`, `--quant-w8a16`, `--quant-hc mxfp4`)
  - `scripts/dfly2/dfly2_ref.py`

When `--mlp-only-hc` is enabled (or inferred from an `mlp-only` / `parallel-1pass` checkpoint):
  - `--attn-policy zero` (default): zeroes all `model.hidden_correction.attention.*` tensors
    while preserving exact shapes, dtypes, and `RANK_BYTES` so `repack_dfly2.py` and `dfly2_ref.py`
    work unmodified with exact MLP-only behavior (zero NaNs, identical outputs).
  - `--attn-policy strip`: physically removes `model.hidden_correction.attention.*` tensors from
    the shard and `model.safetensors.index.json` (updating `metadata.total_size`).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from __init__ import (
        DEFAULT_MODEL_DIR,
        HC_ATTN_ALL_KEYS,
        HC_PREFIX,
        ensure_dfly2_path,
    )
else:
    from . import (
        DEFAULT_MODEL_DIR,
        HC_ATTN_ALL_KEYS,
        HC_PREFIX,
        ensure_dfly2_path,
    )

ensure_dfly2_path()

TORCH_TO_ST_DTYPE = {
    torch.uint8: "U8",
    torch.int8: "I8",
    torch.bfloat16: "BF16",
    torch.float32: "F32",
    torch.float16: "F16",
}
ST_TO_TORCH_DTYPE = {
    "U8": torch.uint8,
    "I8": torch.int8,
    "F8_E8M0": torch.uint8,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
}


def _tensor_raw_bytes(t: torch.Tensor) -> bytes:
    if sys.byteorder != "little":
        raise RuntimeError("export_to_dfly2 requires a little-endian host")
    cpu_t = t.detach().cpu().contiguous()
    if cpu_t.nbytes == 0:
        return b""
    buf = (ctypes.c_ubyte * cpu_t.nbytes).from_address(cpu_t.data_ptr())
    return bytes(memoryview(buf).cast("B"))


def _entry_to_tensor(entry: Any) -> torch.Tensor:
    raw = bytearray(entry.read())
    dtype = ST_TO_TORCH_DTYPE[entry.dtype]
    return torch.frombuffer(raw, dtype=dtype).reshape(entry.shape).clone()


DTYPE_WIDTH = {"F32": 4, "BF16": 2, "F16": 2, "U8": 1, "I8": 1, "F8_E8M0": 1}


def write_safetensors_shard(
    path: Path,
    records: Sequence[tuple[str, str, tuple[int, ...], bytes]],
    *,
    metadata: Mapping[str, str] | None = None,
) -> int:
    """Write a deterministic safetensors file with contiguous naturally-aligned little-endian extents."""
    ordered = sorted(records, key=lambda r: (-DTYPE_WIDTH.get(r[1], 1), r[0]))
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    offset = 0
    for name, dtype, shape, raw in ordered:
        end = offset + len(raw)
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, end],
        }
        offset = end
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Pad JSON header with spaces so payload starts on a 128-byte boundary (required for mmap view alignment).
    header_bytes += b" " * (-(len(header_bytes) + 8) % 128)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for _, _, _, raw in ordered:
            f.write(raw)
    return offset


def resolve_updated_weights(
    base_entries: Mapping[str, Any],
    ckpt: Mapping[str, Any],
    *,
    mlp_only_hc: bool | None = None,
    attn_policy: str = "zero",
) -> tuple[dict[str, torch.Tensor], set[str], bool, bool]:
    """Compute exact replacement tensors (merging LoRA if needed) and keys to strip."""
    if attn_policy not in ("zero", "strip"):
        raise ValueError(f"Unsupported attn_policy {attn_policy!r}; expected 'zero' or 'strip'")

    effective_mlp_only = bool(ckpt.get("mlp_only", False)) if mlp_only_hc is None else bool(mlp_only_hc)
    parallel_1pass = bool(ckpt.get("parallel_1pass", False))

    replacements: dict[str, torch.Tensor] = {}
    if "merged_weights" in ckpt and ckpt["merged_weights"]:
        for key, tensor in ckpt["merged_weights"].items():
            if key not in base_entries:
                raise KeyError(f"Distilled checkpoint key {key!r} not found in base HF checkpoint")
            base_e = base_entries[key]
            target_dtype = ST_TO_TORCH_DTYPE[base_e.dtype]
            t = tensor.detach().cpu().to(target_dtype)
            if tuple(t.shape) != tuple(base_e.shape):
                raise ValueError(
                    f"Shape mismatch for {key}: distilled {tuple(t.shape)} vs base {tuple(base_e.shape)}"
                )
            replacements[key] = t
    elif "adapter_state" in ckpt:
        adapter_state = ckpt["adapter_state"]
        for key, tensor in adapter_state.get("norms", {}).items():
            if key not in base_entries:
                raise KeyError(f"Adapter norm key {key!r} not found in base HF checkpoint")
            base_e = base_entries[key]
            replacements[key] = tensor.detach().cpu().to(ST_TO_TORCH_DTYPE[base_e.dtype])

        for key, factor in adapter_state.get("lora", {}).items():
            if key not in base_entries:
                raise KeyError(f"Adapter LoRA key {key!r} not found in base HF checkpoint")
            base_e = base_entries[key]
            base_t = _entry_to_tensor(base_e).float()
            lora_a = factor["lora_A"].detach().cpu().float()
            lora_b = factor["lora_B"].detach().cpu().float()
            scaling = float(factor["scaling"])
            if factor.get("grouped", False):
                g = lora_a.shape[0]
                merged = base_t.reshape(g, -1, base_t.shape[-1]) + torch.bmm(lora_b, lora_a) * scaling
                merged = merged.reshape_as(base_t)
            else:
                merged = base_t + (lora_b @ lora_a) * scaling
            replacements[key] = merged.to(ST_TO_TORCH_DTYPE[base_e.dtype])

        if "residual_boost" in adapter_state:
            down_key = HC_PREFIX + "down_proj.weight"
            base_e = base_entries[down_key]
            down_t = replacements.get(down_key, _entry_to_tensor(base_e)).float()
            boost = adapter_state["residual_boost"].detach().cpu().float()
            replacements[down_key] = (down_t * boost[:, None]).to(ST_TO_TORCH_DTYPE[base_e.dtype])
    else:
        raise ValueError("Checkpoint contains neither 'merged_weights' nor 'adapter_state'")

    strip_keys: set[str] = set()
    if effective_mlp_only:
        for key in HC_ATTN_ALL_KEYS:
            if key not in base_entries:
                continue
            if attn_policy == "strip":
                replacements.pop(key, None)
                strip_keys.add(key)
            else:
                base_e = base_entries[key]
                replacements[key] = torch.zeros(base_e.shape, dtype=ST_TO_TORCH_DTYPE[base_e.dtype])

    return replacements, strip_keys, effective_mlp_only, parallel_1pass


def export_checkpoint(
    *,
    base_model: Path,
    checkpoint_path: Path,
    out_dir: Path,
    mlp_only_hc: bool | None = None,
    attn_policy: str = "zero",
    shard_mode: str = "symlink",
    overwrite: bool = False,
    verify_repack: bool = False,
) -> dict[str, Any]:
    """Export a distilled checkpoint to a validated HF safetensors checkpoint directory."""
    from inspect_checkpoint import checkpoint as inspect_hf_checkpoint

    if shard_mode not in ("symlink", "hardlink", "copy"):
        raise ValueError(f"Unsupported shard_mode {shard_mode!r}")
    if out_dir.exists():
        if not overwrite:
            raise FileExistsError(f"Output directory already exists (pass --overwrite to replace): {out_dir}")

    base_index_path = base_model / "model.safetensors.index.json"
    base_index = json.loads(base_index_path.read_text(encoding="utf-8"))
    base_weight_map: dict[str, str] = dict(base_index["weight_map"])
    base_entries = inspect_hf_checkpoint(base_model)

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    replacements, strip_keys, effective_mlp_only, parallel_1pass = resolve_updated_weights(
        base_entries, ckpt, mlp_only_hc=mlp_only_hc, attn_policy=attn_policy
    )

    touched_keys = set(replacements) | strip_keys
    shards_by_name: dict[str, list[str]] = {}
    for key, shard in base_weight_map.items():
        shards_by_name.setdefault(shard, []).append(key)

    touched_shards = {base_weight_map[k] for k in touched_keys if k in base_weight_map}

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir.parent) as staging_root:
        stage = Path(staging_root) / out_dir.name
        stage.mkdir()

        # Copy auxiliary HF metadata files (README, LICENSE, tokenizer files if any).
        for aux in ("LICENSE", "README.md", "tokenizer.json", "tokenizer_config.json", "generation_config.json"):
            src = base_model / aux
            if src.is_file():
                shutil.copy2(src, stage / aux)

        new_weight_map: dict[str, str] = {}
        total_size = 0
        shard_meta = {
            "distill_format": str(ckpt.get("format", "dfly2_distill_hc_v1")),
            "distill_mode": str(ckpt.get("mode", "unknown")),
            "mlp_only_hc": str(effective_mlp_only).lower(),
            "parallel_1pass_hc": str(parallel_1pass).lower(),
            "attn_policy": attn_policy if effective_mlp_only else "full",
        }

        for shard_name in sorted(shards_by_name):
            src_shard = base_model / shard_name
            dst_shard = stage / shard_name
            keys_in_shard = sorted(shards_by_name[shard_name])
            if shard_name not in touched_shards:
                if shard_mode == "symlink":
                    dst_shard.symlink_to(src_shard.resolve())
                elif shard_mode == "hardlink":
                    os.link(src_shard, dst_shard)
                else:
                    shutil.copy2(src_shard, dst_shard)
                for key in keys_in_shard:
                    new_weight_map[key] = shard_name
                    total_size += base_entries[key].size
                continue

            records: list[tuple[str, str, tuple[int, ...], bytes]] = []
            for key in keys_in_shard:
                if key in strip_keys:
                    continue
                base_e = base_entries[key]
                if key in replacements:
                    t = replacements[key]
                    raw = _tensor_raw_bytes(t)
                    dtype_str = base_e.dtype
                    shape = tuple(t.shape)
                else:
                    raw = base_e.read()
                    dtype_str = base_e.dtype
                    shape = tuple(base_e.shape)
                records.append((key, dtype_str, shape, raw))
                new_weight_map[key] = shard_name
                total_size += len(raw)

            write_safetensors_shard(dst_shard, records, metadata=shard_meta)

        new_index = {
            "metadata": {
                **dict(base_index.get("metadata", {})),
                "total_size": total_size,
            },
            "weight_map": new_weight_map,
        }
        (stage / "model.safetensors.index.json").write_text(
            json.dumps(new_index, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

        base_config_path = base_model / "config.json"
        if base_config_path.is_file():
            cfg = json.loads(base_config_path.read_text(encoding="utf-8"))
            dfly_cfg = dict(cfg.get("dfly_config", {}))
            dfly_cfg["mlp_only_hc"] = effective_mlp_only
            dfly_cfg["parallel_1pass_hc"] = parallel_1pass
            if effective_mlp_only:
                dfly_cfg["attentive_correction"] = None
                dfly_cfg["attentive_correction_policy"] = attn_policy
            cfg["dfly_config"] = dfly_cfg
            cfg["distill_metadata"] = {
                "format": ckpt.get("format", "dfly2_distill_hc_v1"),
                "mode": ckpt.get("mode"),
                "adapter": ckpt.get("adapter"),
                "lora_rank": ckpt.get("lora_rank"),
                "lora_alpha": ckpt.get("lora_alpha"),
                "mlp_only_hc": effective_mlp_only,
                "parallel_1pass_hc": parallel_1pass,
                "attn_policy": attn_policy if effective_mlp_only else "full",
            }
            (stage / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

        # Validate index & shard extents before atomically committing output directory.
        validated_entries = inspect_hf_checkpoint(stage)
        if verify_repack:
            if strip_keys:
                raise ValueError("--verify-repack requires --attn-policy zero (repack_dfly2 expects full key set)")
            from repack_dfly2 import repack

            repack(stage, stage / "_dry_run", dry_run=True)
            repack(stage, stage / "_dry_run_w8", split_wh_we=True, quant_w8a16="hc_g128", dry_run=True)

        if out_dir.exists() and overwrite:
            shutil.rmtree(out_dir)
        stage.rename(out_dir)

    return {
        "out_dir": str(out_dir),
        "num_tensors": len(validated_entries),
        "total_size": total_size,
        "replaced_keys": sorted(replacements),
        "stripped_keys": sorted(strip_keys),
        "rewritten_shards": sorted(touched_shards),
        "mlp_only_hc": effective_mlp_only,
        "parallel_1pass_hc": parallel_1pass,
        "attn_policy": attn_policy if effective_mlp_only else "full",
        "verified_repack": verify_repack,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=Path, default=DEFAULT_MODEL_DIR, help="Base DFly2 HF checkpoint dir.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Distilled `.pt` checkpoint from distill_hc.py.")
    parser.add_argument("--out", type=Path, required=True, help="Output HF checkpoint directory.")
    mlp_group = parser.add_mutually_exclusive_group()
    mlp_group.add_argument(
        "--mlp-only-hc",
        dest="mlp_only_hc",
        action="store_true",
        default=None,
        help="Zero/strip attentive_correction weights cleanly (default: inferred from checkpoint).",
    )
    mlp_group.add_argument(
        "--keep-attn-hc",
        dest="mlp_only_hc",
        action="store_false",
        help="Force keeping attentive_correction weights.",
    )
    parser.add_argument(
        "--attn-policy",
        choices=("zero", "strip"),
        default="zero",
        help="How to handle attentive_correction when --mlp-only-hc is active (default: zero for repack_dfly2 compat).",
    )
    parser.add_argument(
        "--shard-mode",
        choices=("symlink", "hardlink", "copy"),
        default="symlink",
        help="How to place unmodified backbone shards in output directory.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace existing output directory.")
    parser.add_argument(
        "--verify-repack",
        action="store_true",
        help="Run repack_dfly2 dry-run (BF16 + W8A16 split_wh_we) on the exported checkpoint.",
    )
    args = parser.parse_args(argv)

    result = export_checkpoint(
        base_model=args.base_model,
        checkpoint_path=args.checkpoint,
        out_dir=args.out,
        mlp_only_hc=args.mlp_only_hc,
        attn_policy=args.attn_policy,
        shard_mode=args.shard_mode,
        overwrite=args.overwrite,
        verify_repack=args.verify_repack,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
