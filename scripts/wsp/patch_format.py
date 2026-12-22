#!/usr/bin/env python3
"""Binary reader/writer/validator for TensorFold WSP-MoE files:

  1. `.wsp` load-time weight-space patch files (`WSPP0001`, ops 1..10)
  2. `wsp_trace_r0.bin` activation & router trace files (`WSPT0001` / `WSPR`)

Strictly Python 3 stdlib with optional NumPy acceleration (zero required PyPI deps).
Matches `zig/src/families/dsv41/wsp.zig` byte-for-byte.
"""

from __future__ import annotations

import argparse
import array
import dataclasses
import hashlib
import json
import math
import re
import struct
import sys
import zlib
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, BinaryIO

PATCH_MAGIC = b"WSPP0001"
PATCH_VERSION = 1
FLAG_CRC32 = 1
PATCH_HEADER_STRUCT = struct.Struct("<8sIIIIQ")  # 32 bytes
OP_HEADER_STRUCT = struct.Struct("<BBHHHQ")  # 16 bytes

TRACE_MAGIC = b"WSPT0001"
TRACE_VERSION = 1
TRACE_HEADER_STRUCT = struct.Struct("<8sIIIIIIQI20s")  # 64 bytes
RECORD_MAGIC = 0x52505357  # "WSPR"
RECORD_HEADER_STRUCT = struct.Struct("<IHBBqiIQ")  # 32 bytes

FINAL_NORM_LAYER = 0xFFFF
ALL_RANKS = 0xFF

OP_ROUTER_BIAS_ADD = 1
OP_ROUTER_WEIGHT_ADD_LOWRANK = 2
OP_ROUTER_WEIGHT_ADD_DENSE = 3
OP_EXPERT_SCALE_MUL = 4
OP_EXPERT_DOWN_BAND_SCALE = 5
OP_NORM_WEIGHT_AFFINE = 6
OP_MHC_ADD = 7
OP_TFPW_MAT_REPLACE = 8
OP_MHC_SCALE = 9
OP_LOOP_PASS_GAIN = 10

OP_NAMES = {
    OP_ROUTER_BIAS_ADD: "ROUTER_BIAS_ADD",
    OP_ROUTER_WEIGHT_ADD_LOWRANK: "ROUTER_WEIGHT_ADD_LOWRANK",
    OP_ROUTER_WEIGHT_ADD_DENSE: "ROUTER_WEIGHT_ADD_DENSE",
    OP_EXPERT_SCALE_MUL: "EXPERT_SCALE_MUL",
    OP_EXPERT_DOWN_BAND_SCALE: "EXPERT_DOWN_BAND_SCALE",
    OP_NORM_WEIGHT_AFFINE: "NORM_WEIGHT_AFFINE",
    OP_MHC_ADD: "MHC_ADD",
    OP_TFPW_MAT_REPLACE: "TFPW_MAT_REPLACE",
    OP_MHC_SCALE: "MHC_SCALE",
    OP_LOOP_PASS_GAIN: "LOOP_PASS_GAIN",
}

assert PATCH_HEADER_STRUCT.size == 32
assert OP_HEADER_STRUCT.size == 16
assert TRACE_HEADER_STRUCT.size == 64
assert RECORD_HEADER_STRUCT.size == 32


@dataclasses.dataclass(frozen=True)
class ModelShape:
    layers: int = 40
    hidden: int = 5120
    experts: int = 384
    hc: int = 4
    world: int = 2


DEFAULT_SHAPE = ModelShape()


def check_routed_expert(expert: int, shape: ModelShape = DEFAULT_SHAPE) -> None:
    limit = min(shape.experts, DEFAULT_SHAPE.experts)
    if not 0 <= expert < limit:
        raise ValueError(f"TFPW_MAT_REPLACE requires a routed expert in 0..{limit - 1}")


def _metadata_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result and key in ("ops_sha256", "direct_fp8_sha256"):
            raise ValueError(f"duplicate {key}")
        result[key] = value
    return result


def _parse_metadata(text: str) -> dict[str, Any]:
    obj = json.loads(text, object_pairs_hook=_metadata_object)
    if not isinstance(obj, dict):
        raise ValueError("patch metadata must be a JSON object")
    return obj


def _check_digest(value: Any, key: str) -> None:
    if not isinstance(value, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", value):
        raise ValueError(f"invalid {key}, expected 64 hex digits")


def _to_f32_bytes(values: Any, expected_len: int) -> bytes:
    """Converts a 1D/ND sequence, array, numpy ndarray, or torch Tensor to packed little-endian f32 bytes."""
    if hasattr(values, "detach") and hasattr(values, "cpu"):
        values = values.detach().cpu().numpy()
    if hasattr(values, "astype") and hasattr(values, "tobytes"):
        import numpy as np  # type: ignore

        arr = np.ascontiguousarray(values, dtype="<f4").reshape(-1)
        if arr.size != expected_len:
            raise ValueError(f"expected {expected_len} f32 elements, got {arr.size}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("non-finite f32 value in WSP op payload")
        return arr.tobytes()

    if isinstance(values, (bytes, bytearray, memoryview)):
        raw = bytes(values)
        if len(raw) != expected_len * 4:
            raise ValueError(f"expected {expected_len * 4} bytes, got {len(raw)}")
        _check_finite_f32_bytes(raw)
        return raw

    flat: list[float] = []
    _flatten_numbers(values, flat)
    if len(flat) != expected_len:
        raise ValueError(f"expected {expected_len} f32 elements, got {len(flat)}")
    for v in flat:
        if not math.isfinite(v):
            raise ValueError(f"non-finite f32 value: {v}")
    a = array.array("f", flat)
    if sys.byteorder != "little":
        a.byteswap()
    return a.tobytes()


def _to_u16_f16_bytes(values: Any) -> tuple[bytes, int]:
    """Converts fp16 values (numpy float16/uint16, torch float16, or raw bytes) to little-endian bytes."""
    if hasattr(values, "detach") and hasattr(values, "cpu"):
        values = values.detach().cpu().numpy()
    if hasattr(values, "astype") and hasattr(values, "tobytes"):
        import numpy as np  # type: ignore

        arr = np.ascontiguousarray(values)
        if arr.dtype == np.uint16:
            u16 = arr.astype("<u2", copy=False).reshape(-1)
        else:
            f16 = arr.astype("<f2", copy=False).reshape(-1)
            u16 = f16.view("<u2")
        if np.any((u16 & 0x7C00) == 0x7C00):
            raise ValueError("non-finite f16 value in TFPW scales")
        return u16.tobytes(), int(u16.size)
    if isinstance(values, (bytes, bytearray, memoryview)):
        raw = bytes(values)
        if len(raw) % 2 != 0:
            raise ValueError("f16 byte length must be even")
        _check_finite_f16_bytes(raw)
        return raw, len(raw) // 2
    flat: list[float] = []
    _flatten_numbers(values, flat)
    raw = struct.pack(f"<{len(flat)}e", *flat)
    _check_finite_f16_bytes(raw)
    return raw, len(flat)


def _to_u32_bytes(values: Any) -> tuple[bytes, int]:
    """Converts u32 words (numpy uint32, torch int32/uint32, sequence of ints, or raw bytes) to LE bytes."""
    if hasattr(values, "detach") and hasattr(values, "cpu"):
        values = values.detach().cpu().numpy()
    if hasattr(values, "astype") and hasattr(values, "tobytes"):
        import numpy as np  # type: ignore

        arr = np.ascontiguousarray(values).reshape(-1)
        if arr.dtype == np.int32:
            arr = arr.view("<u4")
        else:
            arr = arr.astype("<u4", copy=False)
        return arr.tobytes(), int(arr.size)
    if isinstance(values, (bytes, bytearray, memoryview)):
        raw = bytes(values)
        if len(raw) % 4 != 0:
            raise ValueError("u32 byte length must be a multiple of 4")
        return raw, len(raw) // 4
    flat: list[int] = []
    _flatten_ints(values, flat)
    a = array.array("I", flat)
    if sys.byteorder != "little":
        a.byteswap()
    return a.tobytes(), len(flat)


def _flatten_numbers(obj: Any, out: list[float]) -> None:
    if isinstance(obj, (int, float)):
        out.append(float(obj))
    else:
        for item in obj:
            _flatten_numbers(item, out)


def _flatten_ints(obj: Any, out: list[int]) -> None:
    if isinstance(obj, int):
        out.append(obj & 0xFFFFFFFF)
    else:
        for item in obj:
            _flatten_ints(item, out)


def _check_finite_f32_bytes(raw: bytes) -> None:
    if len(raw) % 4 != 0:
        raise ValueError("f32 payload byte length must be divisible by 4")
    a = array.array("f")
    a.frombytes(raw)
    if sys.byteorder != "little":
        a.byteswap()
    for v in a:
        if not math.isfinite(v):
            raise ValueError(f"non-finite f32 value: {v}")


def _check_finite_f16_bytes(raw: bytes) -> None:
    if len(raw) % 2 != 0:
        raise ValueError("f16 payload byte length must be divisible by 2")
    a = array.array("H")
    a.frombytes(raw)
    if sys.byteorder != "little":
        a.byteswap()
    for bits in a:
        if (bits & 0x7C00) == 0x7C00:
            raise ValueError(f"non-finite f16 bits: 0x{bits:04x}")


def _unpack_f32(raw: bytes) -> array.array:
    a = array.array("f")
    a.frombytes(raw)
    if sys.byteorder != "little":
        a.byteswap()
    return a


@dataclasses.dataclass
class PatchOp:
    op_type: int
    arg0: int
    layer: int
    arg1: int
    arg2: int
    payload: bytes

    @property
    def name(self) -> str:
        return OP_NAMES.get(self.op_type, f"UNKNOWN({self.op_type})")


class WspPatchBuilder:
    """Constructs validated `WSPP0001` patch binaries matching `wsp.zig`."""

    def __init__(self, shape: ModelShape = DEFAULT_SHAPE) -> None:
        self.shape = shape
        self.ops: list[PatchOp] = []

    def add_router_bias(self, layer: int, delta: Any, target: str = "text") -> WspPatchBuilder:
        flags = {"text": 0, "vl": 1, "both": 2}[target]
        payload = _to_f32_bytes(delta, self.shape.experts)
        self.ops.append(PatchOp(OP_ROUTER_BIAS_ADD, flags, layer, 0, 0, payload))
        return self

    def add_router_weight_lowrank(self, layer: int, u: Any, v: Any, rank: int | None = None) -> WspPatchBuilder:
        if rank is None:
            if hasattr(u, "shape"):
                rank = int(u.shape[1])
            elif isinstance(u, Sequence) and len(u) == self.shape.experts and isinstance(u[0], Sequence):
                rank = len(u[0])
            else:
                raise ValueError("rank must be provided when u has no 2D shape")
        if rank <= 0 or rank > 0xFFFF:
            raise ValueError(f"invalid low-rank r={rank}")
        u_bytes = _to_f32_bytes(u, self.shape.experts * rank)
        v_bytes = _to_f32_bytes(v, rank * self.shape.hidden)
        self.ops.append(PatchOp(OP_ROUTER_WEIGHT_ADD_LOWRANK, 0, layer, rank, 0, u_bytes + v_bytes))
        return self

    def add_router_weight_dense(self, layer: int, delta: Any) -> WspPatchBuilder:
        payload = _to_f32_bytes(delta, self.shape.experts * self.shape.hidden)
        self.ops.append(PatchOp(OP_ROUTER_WEIGHT_ADD_DENSE, 0, layer, 0, 0, payload))
        return self

    def add_expert_scale(self, layer: int, alpha: Any, target: str = "down") -> WspPatchBuilder:
        target_id = {"down": 0, "gate": 1, "up": 2}[target]
        if hasattr(alpha, "size") and not isinstance(alpha, (bytes, bytearray)):
            count = int(alpha.size)
        elif isinstance(alpha, (bytes, bytearray, memoryview)):
            count = len(alpha) // 4
        else:
            count = len(alpha)
        if count not in (self.shape.experts, self.shape.experts + 1):
            raise ValueError(f"alpha length must be {self.shape.experts} or {self.shape.experts + 1}, got {count}")
        payload = _to_f32_bytes(alpha, count)
        self.ops.append(PatchOp(OP_EXPERT_SCALE_MUL, target_id, layer, count, 0, payload))
        return self

    def add_expert_down_band_scale(self, layer: int, expert: int, band_alpha: Any) -> WspPatchBuilder:
        if self.shape.hidden % 128 != 0:
            raise ValueError("hidden must be divisible by 128")
        n_bands = self.shape.hidden // 128
        payload = _to_f32_bytes(band_alpha, n_bands)
        self.ops.append(PatchOp(OP_EXPERT_DOWN_BAND_SCALE, 0, layer, expert, n_bands, payload))
        return self

    def add_norm_affine(
        self,
        which: str,
        mode: str,
        vec: Any,
        layer: int = FINAL_NORM_LAYER,
    ) -> WspPatchBuilder:
        which_id = {
            "attn": 0,
            "attn_norm": 0,
            "ffn": 1,
            "ffn_norm": 1,
            "mlp": 1,
            "mlp_norm": 1,
            "final": 2,
            "final_norm": 2,
        }[which]
        mode_id = {"mul": 0, "add": 1}[mode]
        if which_id == 2:
            layer = FINAL_NORM_LAYER
        payload = _to_f32_bytes(vec, self.shape.hidden)
        self.ops.append(PatchOp(OP_NORM_WEIGHT_AFFINE, which_id, layer, mode_id, 0, payload))
        return self

    def add_mhc(self, layer: int, which: str, part: str, delta: Any) -> WspPatchBuilder:
        return self._mhc(OP_MHC_ADD, layer, which, part, delta)

    def add_mhc_scale(self, layer: int, which: str, part: str, factors: Any) -> WspPatchBuilder:
        """Multiply fn, scale or base. Scale has three factors for pre, post and residual."""
        return self._mhc(OP_MHC_SCALE, layer, which, part, factors)

    def _mhc(self, opcode: int, layer: int, which: str, part: str, delta: Any) -> WspPatchBuilder:
        which_id = {"attn": 0, "hc_attn": 0, "ffn": 1, "hc_ffn": 1}[which]
        part_id = {"fn": 0, "scale": 1, "base": 2}[part]
        n = {0: 24 * self.shape.hc * self.shape.hidden, 1: 3, 2: 24}[part_id]
        payload = _to_f32_bytes(delta, n)
        self.ops.append(PatchOp(opcode, which_id, layer, part_id, 0, payload))
        return self

    def add_loop_pass_gain(self, layer: int, pass_index: int, gain: float) -> WspPatchBuilder:
        """Damp the entire FFN contribution on pass 2 or 3 (one-based)."""
        op = PatchOp(OP_LOOP_PASS_GAIN, pass_index, layer, 0, 0, _to_f32_bytes([gain], 1))
        validate_op(op, self.shape)
        self.ops.append(op)
        return self

    def add_tfpw_mat_replace(
        self,
        layer: int,
        rank: int,
        expert: int,
        mat: str,
        scales_f16: Any,
        words_u32: Any,
    ) -> WspPatchBuilder:
        """For routed Direct-FP8, supply direct_fp8_sha256 in the patch metadata."""
        check_routed_expert(expert, self.shape)
        mat_id = {"down": 0, "gate": 1, "up": 2}[mat]
        sc_bytes, n_scales = _to_u16_f16_bytes(scales_f16)
        w_bytes, n_words = _to_u32_bytes(words_u32)
        payload = struct.pack("<II", n_scales, n_words) + sc_bytes + w_bytes
        self.ops.append(PatchOp(OP_TFPW_MAT_REPLACE, rank, layer, expert, mat_id, payload))
        return self

    def to_bytes(self, meta: dict[str, Any] | str | None = None, *, include_checksums: bool = True) -> bytes:
        """Tag both the operation stream and the complete file by default."""
        chunks = []
        for op in self.ops:
            validate_op(op, self.shape)
            chunks.append(OP_HEADER_STRUCT.pack(op.op_type, op.arg0, op.layer, op.arg1, op.arg2, len(op.payload)))
            chunks.append(op.payload)
        label = isinstance(meta, str) and meta and not meta.lstrip(" \t\r\n").startswith("{")
        if label:
            fields = {"description": meta}
        elif isinstance(meta, str) and meta:
            fields = _parse_metadata(meta)
        else:
            fields = dict(meta or {})
        if "direct_fp8_sha256" in fields:
            _check_digest(fields["direct_fp8_sha256"], "direct_fp8_sha256")
        flags = FLAG_CRC32 if include_checksums else 0
        if include_checksums or "ops_sha256" in fields:
            digest = hashlib.sha256()
            for chunk in chunks:
                digest.update(chunk)
            if include_checksums:
                fields["ops_sha256"] = digest.hexdigest()
            else:
                _check_digest(fields["ops_sha256"], "ops_sha256")
                if fields["ops_sha256"].lower() != digest.hexdigest():
                    raise ValueError("ops_sha256 mismatch")
        if label and not include_checksums:
            meta_bytes = meta.encode()
        else:
            meta_bytes = json.dumps(fields, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() if fields else b""
        header = PATCH_HEADER_STRUCT.pack(PATCH_MAGIC, PATCH_VERSION, len(self.ops), flags, len(meta_bytes), 0)
        if include_checksums:
            crc = zlib.crc32(meta_bytes, zlib.crc32(header))
            for chunk in chunks:
                crc = zlib.crc32(chunk, crc)
            header = header[:24] + struct.pack("<II", crc, 0)
        return b"".join([header, meta_bytes, *chunks])

    def write(
        self, path: str | Path, meta: dict[str, Any] | str | None = None, *, include_checksums: bool = True
    ) -> dict[str, Any]:
        raw = self.to_bytes(meta=meta, include_checksums=include_checksums)
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(raw)
        return {
            "path": str(p),
            "bytes": len(raw),
            "num_ops": len(self.ops),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }


def validate_op(op: PatchOp, shape: ModelShape = DEFAULT_SHAPE) -> None:
    if op.op_type == OP_ROUTER_BIAS_ADD:
        if not (0 <= op.layer < shape.layers):
            raise ValueError(f"layer {op.layer} out of range 0..{shape.layers - 1}")
        if op.arg0 > 2 or op.arg1 != 0 or op.arg2 != 0:
            raise ValueError(f"invalid ROUTER_BIAS_ADD args: {(op.arg0, op.arg1, op.arg2)}")
        if len(op.payload) != shape.experts * 4:
            raise ValueError(f"ROUTER_BIAS_ADD payload len {len(op.payload)} != {shape.experts * 4}")
        _check_finite_f32_bytes(op.payload)
    elif op.op_type == OP_ROUTER_WEIGHT_ADD_LOWRANK:
        if not (0 <= op.layer < shape.layers):
            raise ValueError(f"layer {op.layer} out of range")
        if op.arg0 != 0 or op.arg1 == 0 or op.arg2 != 0:
            raise ValueError(f"invalid ROUTER_WEIGHT_ADD_LOWRANK args: {(op.arg0, op.arg1, op.arg2)}")
        expect = (shape.experts * op.arg1 + op.arg1 * shape.hidden) * 4
        if len(op.payload) != expect:
            raise ValueError(f"ROUTER_WEIGHT_ADD_LOWRANK payload len {len(op.payload)} != {expect}")
        _check_finite_f32_bytes(op.payload)
    elif op.op_type == OP_ROUTER_WEIGHT_ADD_DENSE:
        if not (0 <= op.layer < shape.layers):
            raise ValueError(f"layer {op.layer} out of range")
        if op.arg0 != 0 or op.arg1 != 0 or op.arg2 != 0:
            raise ValueError("invalid ROUTER_WEIGHT_ADD_DENSE args")
        expect = shape.experts * shape.hidden * 4
        if len(op.payload) != expect:
            raise ValueError(f"ROUTER_WEIGHT_ADD_DENSE payload len {len(op.payload)} != {expect}")
        _check_finite_f32_bytes(op.payload)
    elif op.op_type == OP_EXPERT_SCALE_MUL:
        if not (0 <= op.layer < shape.layers):
            raise ValueError(f"layer {op.layer} out of range")
        if op.arg0 > 2 or op.arg2 != 0 or op.arg1 not in (shape.experts, shape.experts + 1):
            raise ValueError(f"invalid EXPERT_SCALE_MUL args: {(op.arg0, op.arg1, op.arg2)}")
        if len(op.payload) != op.arg1 * 4:
            raise ValueError(f"EXPERT_SCALE_MUL payload len {len(op.payload)} != {op.arg1 * 4}")
        _check_finite_f32_bytes(op.payload)
    elif op.op_type == OP_EXPERT_DOWN_BAND_SCALE:
        if not (0 <= op.layer < shape.layers):
            raise ValueError(f"layer {op.layer} out of range")
        if op.arg0 != 0 or op.arg1 > shape.experts or shape.hidden % 128 != 0 or op.arg2 != shape.hidden // 128:
            raise ValueError(f"invalid EXPERT_DOWN_BAND_SCALE args: {(op.arg0, op.arg1, op.arg2)}")
        if len(op.payload) != op.arg2 * 4:
            raise ValueError(f"EXPERT_DOWN_BAND_SCALE payload len {len(op.payload)} != {op.arg2 * 4}")
        _check_finite_f32_bytes(op.payload)
    elif op.op_type == OP_NORM_WEIGHT_AFFINE:
        if op.arg0 > 2 or op.arg1 > 1 or op.arg2 != 0:
            raise ValueError(f"invalid NORM_WEIGHT_AFFINE args: {(op.arg0, op.arg1, op.arg2)}")
        if op.arg0 == 2:
            if op.layer != FINAL_NORM_LAYER:
                raise ValueError(f"final_norm requires layer=0xFFFF, got {op.layer}")
        elif not (0 <= op.layer < shape.layers):
            raise ValueError(f"layer {op.layer} out of range")
        if len(op.payload) != shape.hidden * 4:
            raise ValueError(f"NORM_WEIGHT_AFFINE payload len {len(op.payload)} != {shape.hidden * 4}")
        _check_finite_f32_bytes(op.payload)
    elif op.op_type == OP_LOOP_PASS_GAIN:
        if not (24 <= op.layer < min(shape.layers, 36)) or op.arg0 not in (2, 3) or op.arg1 or op.arg2:
            raise ValueError("invalid loop layer or pass")
        if len(op.payload) != 4 or not 0 <= struct.unpack("<f", op.payload)[0] <= 1:
            raise ValueError("loop gain must be finite and in [0, 1]")
    elif op.op_type in (OP_MHC_ADD, OP_MHC_SCALE):
        if shape.hc != 4:
            raise ValueError("expected four mHC streams")
        if not (0 <= op.layer < shape.layers):
            raise ValueError(f"layer {op.layer} out of range")
        if op.arg0 not in (0, 1) or op.arg1 not in (0, 1, 2) or op.arg2 != 0:
            raise ValueError(f"invalid {op.name} args: {(op.arg0, op.arg1, op.arg2)}")
        n = {0: 24 * shape.hc * shape.hidden, 1: 3, 2: 24}[op.arg1]
        if len(op.payload) != n * 4:
            raise ValueError(f"{op.name} payload len {len(op.payload)} != {n * 4}")
        _check_finite_f32_bytes(op.payload)
    elif op.op_type == OP_TFPW_MAT_REPLACE:
        if not (0 <= op.layer < shape.layers):
            raise ValueError(f"layer {op.layer} out of range")
        check_routed_expert(op.arg1, shape)
        if (op.arg0 != ALL_RANKS and not 0 <= op.arg0 < shape.world) or op.arg2 not in (0, 1, 2):
            raise ValueError(f"invalid TFPW_MAT_REPLACE args: {(op.arg0, op.arg1, op.arg2)}")
        if len(op.payload) < 8:
            raise ValueError("TFPW_MAT_REPLACE payload too short")
        n_scales, n_words = struct.unpack_from("<II", op.payload, 0)
        expect = 8 + n_scales * 2 + n_words * 4
        if len(op.payload) != expect:
            raise ValueError(f"TFPW_MAT_REPLACE payload len {len(op.payload)} != {expect}")
        _check_finite_f16_bytes(op.payload[8 : 8 + n_scales * 2])
    else:
        raise ValueError(f"unknown op_type: {op.op_type}")


def read_patch_bytes(raw: bytes, shape: ModelShape = DEFAULT_SHAPE, validate: bool = True) -> dict[str, Any]:
    if len(raw) < PATCH_HEADER_STRUCT.size:
        raise ValueError("patch shorter than 32-byte header")
    magic, version, num_ops, flags, meta_len, reserved = PATCH_HEADER_STRUCT.unpack_from(raw, 0)
    if magic != PATCH_MAGIC:
        raise ValueError(f"bad patch magic: {magic!r}")
    if version != PATCH_VERSION:
        raise ValueError(f"unsupported patch version: {version}")
    if flags & ~FLAG_CRC32:
        raise ValueError(f"unsupported patch flags: {flags}")
    if reserved >> 32 or (not flags and reserved):
        raise ValueError("nonzero reserved patch bytes")
    if flags & FLAG_CRC32:
        crc = zlib.crc32(memoryview(raw)[32:], zlib.crc32(raw[:24] + bytes(8)))
        if crc != reserved:
            raise ValueError("file CRC32 mismatch")
    pos = PATCH_HEADER_STRUCT.size + meta_len
    if pos > len(raw):
        raise ValueError("meta_len exceeds file length")
    if num_ops > (len(raw) - pos) // OP_HEADER_STRUCT.size:
        raise ValueError("truncated operation stream")
    meta = None
    if meta_len:
        text = raw[PATCH_HEADER_STRUCT.size : pos].decode("utf-8")
        if not flags and not text.lstrip(" \t\r\n").startswith("{"):
            meta = text  # legacy opaque label
        else:
            meta = _parse_metadata(text)
            if "ops_sha256" in meta:
                _check_digest(meta["ops_sha256"], "ops_sha256")
                if hashlib.sha256(memoryview(raw)[pos:]).hexdigest() != meta["ops_sha256"].lower():
                    raise ValueError("ops_sha256 mismatch")
            if "direct_fp8_sha256" in meta:
                _check_digest(meta["direct_fp8_sha256"], "direct_fp8_sha256")

    ops: list[PatchOp] = []
    for _ in range(num_ops):
        if pos + OP_HEADER_STRUCT.size > len(raw):
            raise ValueError("truncated op header")
        op_type, arg0, layer, arg1, arg2, payload_bytes = OP_HEADER_STRUCT.unpack_from(raw, pos)
        pos += OP_HEADER_STRUCT.size
        if pos + payload_bytes > len(raw):
            raise ValueError("truncated op payload")
        payload = raw[pos : pos + payload_bytes]
        pos += payload_bytes
        op = PatchOp(op_type, arg0, layer, arg1, arg2, payload)
        if validate:
            validate_op(op, shape)
        ops.append(op)
    if pos != len(raw):
        raise ValueError(f"trailing {len(raw) - pos} bytes at end of patch")
    return {
        "version": version,
        "flags": flags,
        "file_crc32": reserved if flags else None,
        "meta": meta,
        "ops": ops,
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def read_patch(path: str | Path, shape: ModelShape = DEFAULT_SHAPE, validate: bool = True) -> dict[str, Any]:
    return read_patch_bytes(Path(path).read_bytes(), shape=shape, validate=validate)


def summarize_patch(path: str | Path, shape: ModelShape = DEFAULT_SHAPE) -> dict[str, Any]:
    parsed = read_patch(path, shape=shape, validate=True)
    op_summaries = []
    for idx, op in enumerate(parsed["ops"]):
        info: dict[str, Any] = {
            "index": idx,
            "op": op.name,
            "op_type": op.op_type,
            "layer": None if op.layer == FINAL_NORM_LAYER else op.layer,
            "arg0": op.arg0,
            "arg1": op.arg1,
            "arg2": op.arg2,
            "payload_bytes": len(op.payload),
        }
        if op.op_type in (OP_ROUTER_BIAS_ADD, OP_ROUTER_WEIGHT_ADD_DENSE, OP_MHC_ADD):
            vals = _unpack_f32(op.payload)
            info["is_noop"] = all(v == 0.0 for v in vals)
            info["l2_norm"] = math.sqrt(sum(v * v for v in vals))
            info["max_abs"] = max((abs(v) for v in vals), default=0.0)
        elif op.op_type in (OP_EXPERT_SCALE_MUL, OP_EXPERT_DOWN_BAND_SCALE, OP_MHC_SCALE, OP_LOOP_PASS_GAIN):
            vals = _unpack_f32(op.payload)
            info["is_noop"] = all(v == 1.0 for v in vals)
            info["min"] = min(vals)
            info["max"] = max(vals)
            info["changed"] = sum(1 for v in vals if v != 1.0)
        elif op.op_type == OP_NORM_WEIGHT_AFFINE:
            vals = _unpack_f32(op.payload)
            identity = 1.0 if op.arg1 == 0 else 0.0
            info["is_noop"] = all(v == identity for v in vals)
            info["changed"] = sum(1 for v in vals if v != identity)
        elif op.op_type == OP_ROUTER_WEIGHT_ADD_LOWRANK:
            vals = _unpack_f32(op.payload)
            u_n = shape.experts * op.arg1
            info["is_noop"] = all(v == 0.0 for v in vals[:u_n]) or all(v == 0.0 for v in vals[u_n:])
        elif op.op_type == OP_TFPW_MAT_REPLACE:
            n_scales, n_words = struct.unpack_from("<II", op.payload, 0)
            info["n_scales"] = n_scales
            info["n_words"] = n_words
            info["is_noop"] = False
        op_summaries.append(info)
    return {
        "path": str(path),
        "bytes": parsed["bytes"],
        "sha256": parsed["sha256"],
        "flags": parsed["flags"],
        "file_crc32": parsed["file_crc32"],
        "meta": parsed["meta"],
        "num_ops": len(parsed["ops"]),
        "ops": op_summaries,
    }


# -- Trace Reader (`WSPT0001` / `WSPR`) --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class TraceHeader:
    version: int
    flags: int
    d_model: int
    num_experts: int
    top_k: int
    num_layers: int
    layer_mask: int
    record_bytes: int

    @property
    def has_logits(self) -> bool:
        return bool(self.flags & 1)

    @property
    def has_expert_out(self) -> bool:
        return bool(self.flags & 2)

    @property
    def expert_out_off(self) -> int:
        return self.logits_off + (self.num_experts * 4 if self.has_logits else 0)

    @property
    def wts_off(self) -> int:
        raw = RECORD_HEADER_STRUCT.size + self.top_k * 2
        return (raw + 7) & ~7

    @property
    def x_off(self) -> int:
        return self.wts_off + self.top_k * 4

    @property
    def logits_off(self) -> int:
        return self.x_off + self.d_model * 2


def parse_trace_header(raw: bytes) -> TraceHeader:
    if len(raw) < TRACE_HEADER_STRUCT.size:
        raise ValueError("trace file shorter than 64-byte header")
    magic, version, flags, d_model, num_experts, top_k, num_layers, layer_mask, rec_bytes, _ = (
        TRACE_HEADER_STRUCT.unpack_from(raw, 0)
    )
    if magic != TRACE_MAGIC:
        raise ValueError(f"bad trace magic: {magic!r}")
    if version != TRACE_VERSION:
        raise ValueError(f"unsupported trace version: {version}")
    hdr = TraceHeader(version, flags, d_model, num_experts, top_k, num_layers, layer_mask, rec_bytes)
    if flags & ~3:
        raise ValueError("unsupported trace flags")
    expect = hdr.expert_out_off + (d_model * 2 if hdr.has_expert_out else 0)
    if rec_bytes != expect:
        raise ValueError(f"header record_bytes {rec_bytes} != computed {expect}")
    return hdr


def read_trace_header(path: str | Path) -> TraceHeader:
    with open(path, "rb") as f:
        return parse_trace_header(f.read(TRACE_HEADER_STRUCT.size))


def bf16_bytes_to_f32_list(raw: bytes) -> list[float]:
    u16 = array.array("H")
    u16.frombytes(raw)
    if sys.byteorder != "little":
        u16.byteswap()
    u32 = array.array("I", (v << 16 for v in u16))
    if sys.byteorder != "little":
        u32.byteswap()
    f32 = array.array("f")
    f32.frombytes(u32.tobytes())
    if sys.byteorder != "little":
        f32.byteswap()
    return list(f32)


def bf16_bytes_to_numpy(raw: bytes) -> Any:
    import numpy as np  # type: ignore

    u16 = np.frombuffer(raw, dtype="<u2")
    return (u16.astype(np.uint32) << 16).view(np.float32)


def _iter_records_stream(
    f: BinaryIO,
    hdr: TraceHeader,
    *,
    layer: int | None = None,
    phase: str | None = None,
    decode_x: bool = True,
    as_numpy: bool = False,
) -> Iterator[dict[str, Any]]:
    ids_fmt = struct.Struct(f"<{hdr.top_k}H")
    wts_fmt = struct.Struct(f"<{hdr.top_k}f")
    logits_fmt = struct.Struct(f"<{hdr.num_experts}f") if hdr.has_logits else None
    x_len = hdr.d_model * 2
    logits_len = hdr.num_experts * 4

    while True:
        buf = f.read(hdr.record_bytes)
        if not buf:
            break
        if len(buf) != hdr.record_bytes:
            raise ValueError(f"truncated trace record: got {len(buf)} bytes, expected {hdr.record_bytes}")
        magic, layer_idx, is_prefill, flags, token_pos, token_id, step_id, token_seq = RECORD_HEADER_STRUCT.unpack_from(
            buf, 0
        )
        if magic != RECORD_MAGIC:
            raise ValueError(f"bad record magic 0x{magic:08x}")
        if flags & ~0x0E or bool(flags & 2) != hdr.has_expert_out:
            raise ValueError("invalid record flags")
        if layer is not None and layer_idx != layer:
            continue
        if phase == "decode" and is_prefill != 0:
            continue
        if phase == "prefill" and is_prefill == 0:
            continue

        top_k_ids = ids_fmt.unpack_from(buf, RECORD_HEADER_STRUCT.size)
        top_k_weights = wts_fmt.unpack_from(buf, hdr.wts_off)
        x_raw = buf[hdr.x_off : hdr.x_off + x_len]
        if decode_x:
            x_val: Any = bf16_bytes_to_numpy(x_raw) if as_numpy else bf16_bytes_to_f32_list(x_raw)
        else:
            x_val = x_raw

        logits_val: Any = None
        if hdr.has_logits:
            l_raw = buf[hdr.logits_off : hdr.logits_off + logits_len]
            if as_numpy:
                import numpy as np  # type: ignore

                logits_val = np.frombuffer(l_raw, dtype="<f4").copy()
            else:
                assert logits_fmt is not None
                logits_val = list(logits_fmt.unpack(l_raw))

        y_val: Any = None
        if hdr.has_expert_out:
            y_raw = buf[hdr.expert_out_off :]
            y_val = (bf16_bytes_to_numpy(y_raw) if as_numpy else bf16_bytes_to_f32_list(y_raw)) if decode_x else y_raw

        yield {
            "layer_idx": layer_idx,
            "loop_pass": (flags >> 2) + 1,
            "y_moe_out": y_val,
            "is_prefill": bool(is_prefill),
            "token_pos": token_pos,
            "token_id": token_id,
            "step_id": step_id,
            "token_seq": token_seq,
            "top_k_ids": list(top_k_ids),
            "top_k_weights": list(top_k_weights),
            "x_moe_in": x_val,
            "router_logits": logits_val,
        }


def iter_trace_records(
    path: str | Path,
    *,
    layer: int | None = None,
    phase: str | None = None,
    decode_x: bool = True,
    as_numpy: bool = False,
) -> Iterator[dict[str, Any]]:
    with open(path, "rb") as f:
        hdr = parse_trace_header(f.read(TRACE_HEADER_STRUCT.size))
        yield from _iter_records_stream(f, hdr, layer=layer, phase=phase, decode_x=decode_x, as_numpy=as_numpy)


def load_layer_trace(
    path: str | Path,
    *,
    layer: int | None = None,
    phase: str | None = None,
    max_records: int | None = None,
    as_numpy: bool = True,
) -> dict[str, Any]:
    """Loads matching trace records into columnar arrays (NumPy arrays when `as_numpy=True`)."""
    hdr = read_trace_header(path)
    recs: list[dict[str, Any]] = []
    for rec in iter_trace_records(path, layer=layer, phase=phase, decode_x=True, as_numpy=as_numpy):
        recs.append(rec)
        if max_records is not None and len(recs) >= max_records:
            break
    if not as_numpy:
        return {
            "header": hdr,
            "count": len(recs),
            "layer_idx": [r["layer_idx"] for r in recs],
            "loop_pass": [r["loop_pass"] for r in recs],
            "y_moe_out": [r["y_moe_out"] for r in recs] if hdr.has_expert_out else None,
            "is_prefill": [r["is_prefill"] for r in recs],
            "token_pos": [r["token_pos"] for r in recs],
            "token_id": [r["token_id"] for r in recs],
            "step_id": [r["step_id"] for r in recs],
            "token_seq": [r["token_seq"] for r in recs],
            "top_k_ids": [r["top_k_ids"] for r in recs],
            "top_k_weights": [r["top_k_weights"] for r in recs],
            "x_moe_in": [r["x_moe_in"] for r in recs],
            "router_logits": [r["router_logits"] for r in recs] if hdr.has_logits else None,
        }
    import numpy as np  # type: ignore

    n = len(recs)
    return {
        "header": hdr,
        "count": n,
        "loop_pass": np.array([r["loop_pass"] for r in recs], dtype=np.uint8),
        "y_moe_out": (
            np.asarray([r["y_moe_out"] for r in recs], dtype=np.float32).reshape(n, hdr.d_model)
            if hdr.has_expert_out
            else None
        ),
        "layer_idx": np.array([r["layer_idx"] for r in recs], dtype=np.uint16),
        "is_prefill": np.array([r["is_prefill"] for r in recs], dtype=np.bool_),
        "token_pos": np.array([r["token_pos"] for r in recs], dtype=np.int64),
        "token_id": np.array([r["token_id"] for r in recs], dtype=np.int32),
        "step_id": np.array([r["step_id"] for r in recs], dtype=np.uint32),
        "token_seq": np.array([r["token_seq"] for r in recs], dtype=np.uint64),
        "top_k_ids": np.array([r["top_k_ids"] for r in recs], dtype=np.uint16).reshape(n, hdr.top_k),
        "top_k_weights": np.array([r["top_k_weights"] for r in recs], dtype=np.float32).reshape(n, hdr.top_k),
        "x_moe_in": np.stack([r["x_moe_in"] for r in recs], axis=0)
        if n > 0
        else np.empty((0, hdr.d_model), dtype=np.float32),
        "router_logits": (
            np.stack([r["router_logits"] for r in recs], axis=0)
            if (hdr.has_logits and n > 0)
            else (np.empty((0, hdr.num_experts), dtype=np.float32) if hdr.has_logits else None)
        ),
    }


def inspect_trace(path: str | Path, limit: int = 5) -> dict[str, Any]:
    p = Path(path)
    size = p.stat().st_size
    hdr = read_trace_header(p)
    payload_bytes = size - TRACE_HEADER_STRUCT.size
    if payload_bytes < 0 or payload_bytes % hdr.record_bytes != 0:
        raise ValueError(f"trace size {size} not aligned to record_bytes={hdr.record_bytes}")
    total_records = payload_bytes // hdr.record_bytes
    layers_seen: set[int] = set()
    token_seqs: set[int] = set()
    n_prefill = 0
    n_decode = 0
    samples = []
    for idx, rec in enumerate(iter_trace_records(p, decode_x=False, as_numpy=False)):
        layers_seen.add(rec["layer_idx"])
        token_seqs.add(rec["token_seq"])
        if rec["is_prefill"]:
            n_prefill += 1
        else:
            n_decode += 1
        if idx < limit:
            samples.append(
                {
                    "layer_idx": rec["layer_idx"],
                    "is_prefill": rec["is_prefill"],
                    "token_pos": rec["token_pos"],
                    "token_id": rec["token_id"],
                    "step_id": rec["step_id"],
                    "token_seq": rec["token_seq"],
                    "top_k_ids": rec["top_k_ids"],
                    "top_k_weights": [round(w, 5) for w in rec["top_k_weights"]],
                }
            )
    return {
        "path": str(p),
        "bytes": size,
        "header": dataclasses.asdict(hdr),
        "has_logits": hdr.has_logits,
        "has_expert_out": hdr.has_expert_out,
        "total_records": total_records,
        "unique_tokens": len(token_seqs),
        "layers_seen": sorted(layers_seen),
        "prefill_records": n_prefill,
        "decode_records": n_decode,
        "samples": samples,
    }


def _cli() -> int:
    ap = argparse.ArgumentParser(description="WSP-MoE .wsp patch & trace binary tool")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_shape_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--layers", type=int, default=DEFAULT_SHAPE.layers)
        p.add_argument("--hidden", type=int, default=DEFAULT_SHAPE.hidden)
        p.add_argument("--experts", type=int, default=DEFAULT_SHAPE.experts)
        p.add_argument("--hc", type=int, default=DEFAULT_SHAPE.hc)
        p.add_argument("--world", type=int, default=DEFAULT_SHAPE.world)

    p_ip = sub.add_parser("inspect-patch", aliases=["summarize"], help="Validate and inspect a .wsp patch file")
    p_ip.add_argument("path")
    add_shape_args(p_ip)

    p_vp = sub.add_parser("validate-patch", help="Strictly validate a .wsp patch file")
    p_vp.add_argument("path")
    add_shape_args(p_vp)

    p_noop = sub.add_parser("make-noop", help="Write an explicit bit-exact no-op .wsp patch (zeros + ones)")
    outputs = p_noop.add_mutually_exclusive_group(required=True)
    outputs.add_argument("path", nargs="?")
    outputs.add_argument("--out")
    add_shape_args(p_noop)

    p_it = sub.add_parser("inspect-trace", help="Inspect a WSPT0001 trace binary file")
    p_it.add_argument("path")
    p_it.add_argument("--limit", type=int, default=5)

    args = ap.parse_args()
    if args.cmd in ("inspect-patch", "summarize", "validate-patch", "make-noop"):
        shape = ModelShape(args.layers, args.hidden, args.experts, args.hc, args.world)
    if args.cmd in ("inspect-patch", "summarize"):
        print(json.dumps(summarize_patch(args.path, shape=shape), indent=2))
        return 0
    if args.cmd == "validate-patch":
        parsed = read_patch(args.path, shape=shape, validate=True)
        print(
            json.dumps(
                {"ok": True, "bytes": parsed["bytes"], "num_ops": len(parsed["ops"]), "sha256": parsed["sha256"]}
            )
        )
        return 0
    if args.cmd == "make-noop":
        b = WspPatchBuilder(shape)
        b.add_router_bias(0, [0.0] * shape.experts)
        b.add_expert_scale(0, [1.0] * (shape.experts + 1), target="down")
        b.add_norm_affine("ffn", "mul", [1.0] * shape.hidden, layer=0)
        b.add_norm_affine("final", "add", [0.0] * shape.hidden)
        b.add_mhc(0, "ffn", "scale", [0.0, 0.0, 0.0])
        res = b.write(args.out or args.path, meta={"name": "explicit_noop_control"})
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "inspect-trace":
        print(json.dumps(inspect_trace(args.path, limit=args.limit), indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(_cli())
