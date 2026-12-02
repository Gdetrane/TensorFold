#!/usr/bin/env python3
"""Exercise the native Zig loader and CUDA wrappers against the checkout's PyTorch oracle.

uv run --python /usr/bin/python3 scripts/r28_loop_parity_test.py --refs /path/to/math_ops.py \
    --adapter /path/to/r5a-000300 --adapter /path/to/r4bp-000200 --zig /path/to/zig
The first adapter runs the math suite. All adapters run full shard and digest checks.
"""

import argparse
import ctypes as C
import importlib.util
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SITES = ("wq_a", "wkv", "wq_b", "wo_a", "wo_b", "w1", "w3", "w2")
U, P = C.c_uint32, C.c_uint64

# Only this temporary test DSO has a C ABI. PyTorch owns the primary context
# and stream. Every measured operation goes through the production Zig API.
BRIDGE = r"""
const std = @import("std");
const cuda = @import("cuda");
const loop = @import("loop");
const gpa = std.heap.c_allocator;
const io = std.Io.Threaded.global_single_threaded.io();
const probe_image align(16) = @embedFile("probe_image").*;
var probe: cuda.Module = undefined;
var raw_entry: cuda.Function = undefined;
var raw_cd: cuda.Function = undefined;
var driver: cuda.Driver = undefined;
var adapter: loop.Adapter = undefined;
var primary: loop.Scratch = undefined;
var secondary: loop.Scratch = undefined;
var primary_stream: cuda.Stream = undefined;
fn open(rank: u32, s: usize) !void {
    driver = try cuda.Driver.open();
    errdefer driver.close();
    primary_stream = .{ .d = &driver, .handle = @ptrFromInt(s) };
    adapter = (try loop.load(gpa, io, &driver, rank, 2)) orelse return error.NoAdapter;
    errdefer adapter.deinit();
    probe = try cuda.Module.load(&driver, &probe_image);
    errdefer probe.unload();
    raw_entry = try probe.function("tf_dsv41_loop_entry_bf16");
    raw_cd = try probe.function("tf_dsv41_loop_cd_bf16");
    primary = try loop.Scratch.init(&driver, 2048);
    errdefer primary.deinit();
    secondary = try loop.Scratch.init(&driver, 16);
}
fn failed(e: anyerror) c_int {
    std.debug.print("native loop: {s}\n", .{@errorName(e)});
    return -1;
}
export fn begin(rank: u32, s: usize) c_int {
    open(rank, s) catch |e| return failed(e);
    return 0;
}
export fn end() void {
    secondary.deinit();
    primary.deinit();
    probe.unload();
    adapter.deinit();
    driver.close();
}
export fn digest() u64 {
    return adapter.digest;
}
export fn weightBytes() u64 {
    return adapter.weights.len;
}
export fn entryInfo(pass: u32, out: [*]u64) void {
    const e = adapter.entryFor(pass) catch unreachable;
    out[0..5].* = .{ e.gs, e.gm, e.a, e.b, @intFromBool(e.is_zero) };
}
export fn pairInfo(li: u32, site: u32, out: [*]u64) void {
    const p = adapter.layers[li].get(@fromBackingInt(@intCast(site)));
    out[0..6].* = .{ p.a, p.b, p.k, p.n, p.groups, p.rotated_a };
}
export fn byteCopy(dest: [*]u8, src: u64, n: usize) c_int {
    driver.check(driver.api.cuMemcpyDtoH_v2(dest, src, n), "inspect loaded bytes") catch |e| return failed(e);
    return 0;
}
// Exactly the fields of weights.Layer read by prepareRotations.
const Linear = struct { k: usize, n: usize, suh: u64 };
const Layer = struct { groups: usize, wo_a: [4]Linear, wo_b: Linear };
export fn prepare(suh_a: u64, suh_b: u64) c_int {
    var layers: [40]Layer = undefined;
    for (&layers) |*l| {
        l.groups = 4;
        for (&l.wo_a, 0..) |*w, g| w.* = .{ .k = 4096, .n = 1024, .suh = suh_a + g * 8192 };
        l.wo_b = .{ .k = 4096, .n = 5120, .suh = suh_b };
    }
    loop.prepareRotations(&adapter, gpa, &layers) catch |e| return failed(e);
    return 0;
}
const Args = extern struct {
    op: u32,
    rows: u32,
    li: u32,
    site: u32,
    slot: u32,
    dtype: u32,
    stride: u32,
    depth: u32,
    omega: f32,
    x: u64,
    y: u64,
    ref: u64,
    cos: u64,
    sin: u64,
    pos: u64,
    aux_stream: u64,
};
fn run(v: Args) !void {
    const scratch = if (v.aux_stream != 0) secondary else primary;
    const stream = if (v.aux_stream != 0) cuda.Stream{ .d = &driver, .handle = @ptrFromInt(v.aux_stream) } else primary_stream;
    const l = &adapter.layers[v.li];
    const x = loop.Input{ .ptr = v.x, .dtype = @fromBackingInt(@intCast(v.dtype)) };
    const y = loop.Output{ .ptr = v.y, .stride = v.stride };
    switch (v.op) {
        0 => try loop.applyEntry(&adapter, scratch, stream, v.slot, v.rows, v.x, v.ref, v.y),
        1 => try loop.applyLoopCd(&adapter, stream, .{ .depth = @intCast(v.depth), .cd_omega = v.omega }, v.rows, v.x, v.ref, v.y),
        2 => try loop.addLoraBf16(&adapter, scratch, stream, l, @fromBackingInt(@intCast(v.site)), v.rows, x, y),
        3 => try loop.addLoraF32(&adapter, scratch, stream, l, @fromBackingInt(@intCast(v.site)), v.rows, x, y),
        4 => try loop.addLoraWqBWithRope(&adapter, scratch, stream, l, v.rows, x, v.y, .{ .cos = v.cos, .sin = v.sin, .pos = v.pos, .head_dim = 512, .rd = 64 }),
        5 => try loop.addLoraWoA(&adapter, scratch, stream, l, v.rows, x, v.y, .{ .suh = v.ref, .xb = v.pos }),
        6 => try loop.addLoraSharedGateUp(&adapter, scratch, stream, l, v.rows, x, y, .{ .ptr = v.ref, .stride = v.stride }),
        7 => try loop.addLoraSharedDown(&adapter, scratch, stream, l, v.rows, x, y),
        8, 9 => {
            var diagnostic = adapter;
            diagnostic.kernels.entry = raw_entry;
            diagnostic.kernels.cd = raw_cd;
            if (v.op == 8) try loop.applyEntry(&diagnostic, scratch, stream, v.slot, v.rows, v.x, v.ref, v.y) else try loop.applyLoopCd(&diagnostic, stream, .{ .depth = 2, .cd_omega = v.omega }, v.rows, v.x, v.ref, v.y);
        },
        else => unreachable,
    }
}
export fn call(v: *const Args) c_int {
    run(v.*) catch |e| return failed(e);
    return 0;
}
"""


class Args(C.Structure):
    _fields_ = [(k, U) for k in ("op", "rows", "li", "site", "slot", "dtype", "stride", "depth")]
    _fields_ += [("omega", C.c_float)] + [
        (k, P) for k in ("x", "y", "ref", "cos", "sin", "pos", "aux_stream")
    ]


class Native:
    def __init__(self, path, stream):
        self.dll = C.CDLL(str(path))
        self.stream = stream
        self.dll.begin.argtypes = [U, P]
        self.dll.digest.restype = self.dll.weightBytes.restype = P
        self.dll.byteCopy.argtypes = [P, P, P]
        self.dll.prepare.argtypes = [P, P]
        self.dll.call.argtypes = [C.POINTER(Args)]
        self.checks = 0

    def open(self, path, rank, flags=0):
        os.environ.update(
            TF_DS_LOOP_DIR=str(path),
            TF_DS_LOOP_ZERO=str(flags & 1),
            TF_DS_LOOP_ANCHOR_ONLY=str((flags >> 1) & 1),
        )
        if self.dll.begin(rank, self.stream.cuda_stream):
            raise RuntimeError(f"native load failed for {path.name} rank={rank} flags={flags}")
        return self.dll.digest()

    def compare_bytes(self, ptr, expected):
        copy = torch.empty(expected.shape, dtype=torch.float32)
        assert not self.dll.byteCopy(copy.data_ptr(), ptr, copy.numel() * 4)
        assert torch.equal(copy.view(torch.int32), expected.contiguous().view(torch.int32))
        self.checks += 1

    def call(self, op, rows, x, y, **kw):
        fields = {
            "op": op,
            "rows": rows,
            "li": 24,
            "slot": 1,
            "depth": 2,
            "x": x.data_ptr(),
            "y": y.data_ptr(),
        }
        fields.update({k: v.data_ptr() if isinstance(v, torch.Tensor) else v for k, v in kw.items()})
        if self.dll.call(C.byref(Args(**fields))):
            raise RuntimeError(f"native operation {op} failed")
        return y


def local_pair(layer, site, rank):
    a, b = getattr(layer, site)
    if site == "wo_a":
        a, b = a.chunk(2)[rank], b.chunk(2)[rank]
    elif site in ("wo_b", "w2"):
        a = a.chunk(2)[rank]
    elif site in ("wq_b", "w1", "w3"):
        b = b.chunk(2, dim=1)[rank]
    return a, b


def check_shards(native, bundle, rank, flags=0):
    for p, ew in bundle.entries.items():
        info = (P * 5)()
        native.dll.entryInfo(p, info)
        for i, t in enumerate((ew.gs, ew.gm, ew.a, ew.b)):
            if (i == 0 and flags) or (i == 1 and flags & 1):
                t = torch.zeros_like(t)
            if i == 2 and flags & 2:
                t = t.clone()
                t[:5120] = 0
            native.compare_bytes(info[i], t)
        assert bool(info[4]) == bool(flags & 1 or ew.is_zero)
    for li, layer in (bundle.core_lora | bundle.coda_lora).items():
        for number, name in enumerate(SITES):
            a, b = local_pair(layer, name, rank)
            info = (P * 6)()
            native.dll.pairInfo(li, number, info)
            assert tuple(info[2:5]) == (a.shape[-2], b.shape[-1], 4 if name == "wo_a" else 1)
            native.compare_bytes(info[0], a)
            native.compare_bytes(info[1], torch.zeros_like(b) if flags & 1 else b)


def fwht(x):
    y = x.reshape(-1, 128).float()
    step = 1
    while step < 128:
        a, b = y.reshape(-1, 2, step).unbind(1)
        y = torch.stack((a + b, a - b), dim=1)
        step *= 2
    return (y * (128**-0.5)).reshape(x.shape)


def rope(q, c, s, pos):
    out = q.clone()
    pair = out.reshape(len(pos), -1, 512)[:, :, -64:].unflatten(-1, (-1, 2))
    x, y = pair.float().unbind(-1)
    cs, sn = c[pos, None], s[pos, None]
    pair.copy_(torch.stack((torch.addcmul(-y * sn, x, cs), torch.addcmul(y * cs, x, sn)), dim=-1))
    return out


class Errors:
    def __init__(self):
        self.count = 0
        self.maxima = {}
        self.failures = []

    def check(self, name, actual, expected, exact=False):
        assert actual.dtype == expected.dtype and actual.shape == expected.shape, name
        if actual.dtype == torch.bfloat16:

            def ordered(t):
                bits = t.contiguous().view(torch.int16).int()
                return torch.where(bits < 0, -32768 - bits, bits)

            err = int((ordered(actual) - ordered(expected)).abs().max().item())
            unit = "BF16 ULP"
            passed = err <= (0 if exact else 1)
        else:
            err = (actual.float() - expected.float()).abs().max().item()
            unit = "abs"
            passed = err == 0 if exact else err < 1e-4
        self.count += 1
        self.maxima[(name, unit)] = max(err, self.maxima.get((name, unit), 0))
        if not passed:
            self.failures.append((name, tuple(actual.shape), err, unit))


def math_suite(n, ops, bundle, rank, errors, rows_list):
    bf = torch.bfloat16

    def rand(*shape, dtype=bf):
        return torch.randn(shape, device="cuda").to(dtype)

    # Deterministic non-unit FP16 scales exercise the reciprocal convention.
    sa = torch.randint(0, 2, (4, 4096), device="cuda").half() * 2 - 1
    sb = torch.randint(0, 2, (4096,), device="cuda").half() * 2 - 1
    sa[:, ::3] *= 0.5
    sb[::3] *= 2
    n.stream.synchronize()  # prepareRotations reads the synthetic suh on the host at model open.
    assert not n.dll.prepare(sa.data_ptr(), sb.data_ptr())
    for rows in rows_list:
        layer_id = bundle.core_start if rows != 16 else bundle.core_end
        layer = (bundle.core_lora | bundle.coda_lora)[layer_id]

        def call(op, x, y, *, rows=rows, layer_id=layer_id, **kw):
            return n.call(op, rows, x, y, li=layer_id, **kw)

        anchor, state = rand(rows, 4, 5120), rand(rows, 4, 5120)
        for slot in (1, 3):
            ew = bundle.entry_for_pass(slot).to(torch.device("cuda"))
            expected = ops.entry_apply(anchor, state, ew.gs, ew.gm, ew.a, ew.b)
            raw = ops.entry_apply(anchor.float(), state.float(), ew.gs, ew.gm, ew.a, ew.b)
            errors.check("entry", call(8, anchor, torch.empty_like(raw), ref=state, slot=slot), raw)
            errors.check("entry", call(0, anchor, torch.empty_like(anchor), ref=state, slot=slot), expected)
        raw = ops.loop_cd(state.float(), anchor.float(), 0.3)
        errors.check("cd", call(9, state, torch.empty_like(raw), ref=anchor, omega=0.3), raw)
        expected = ops.loop_cd(state, anchor, 0.3)
        errors.check("cd", call(1, state, torch.empty_like(state), ref=anchor, omega=0.3), expected)
        errors.check(
            "depth-one", call(1, state, torch.empty_like(state), ref=anchor, omega=0.3, depth=1), state, True
        )
        if rows > 128:
            continue

        def delta(name, x, dtype, layer=layer):
            a, b = (t.contiguous().cuda() for t in local_pair(layer, name, rank))
            op = ops.grouped_wo_a_lora_delta if name == "wo_a" else ops.lora_delta
            return op(x, a, b, bundle.lora_scale, dtype)

        for site, name in enumerate(SITES):
            a, b = local_pair(layer, name, rank)
            prefix = (rows, 4) if name == "wo_a" else (rows,)
            x = rand(*prefix, a.shape[-2])
            base = rand(*prefix, b.shape[-1], dtype=torch.float32)
            expected = delta(name, x, torch.float32)
            actual = call(3, x, base.clone(), site=site)
            errors.check(name, actual, base + expected)
            if name in ("wo_a", "wo_b"):
                rot = fwht(x.float() * (sa if name == "wo_a" else sb)).half()
                rot = rot.transpose(0, 1).contiguous() if name == "wo_a" else rot
                errors.check(
                    name + "-folded", call(3, rot, torch.zeros_like(base), site=site, dtype=1), expected
                )
            if name in ("wo_b", "w2"):
                if name == "w2":
                    errors.check("shared-down", call(7, x, base.clone()), base + expected)
                continue
            base = base.to(bf)
            pred = base + expected.to(bf)
            errors.check(name, call(2, x, base.clone(), site=site), pred)
            if name == "wq_b":
                pos = torch.arange(rows, device="cuda", dtype=torch.int64).flip(0)
                angle = rand(rows, 32, dtype=torch.float32)
                c, s = angle.cos(), angle.sin()
                errors.check("q-RoPE", call(4, x, base.clone(), cos=c, sin=s, pos=pos), rope(pred, c, s, pos))
                linear = rope(base.float(), c, s, pos) + rope(expected, c, s, pos)
                errors.check("RoPE-linearity", rope(base.float() + expected, c, s, pos), linear)
            if name == "wo_a":
                xb = torch.empty((rows, 4096), device="cuda", dtype=torch.float16)
                u = call(5, x, base.clone(), ref=sb, pos=xb)
                errors.check("corrected-u", u, pred)
                errors.check("refreshed-xb", xb, fwht(u.flatten(1).float() * sb).half(), True)
                downstream = call(3, xb, torch.zeros((rows, 5120), device="cuda"), site=4, dtype=1)
                errors.check("corrected-wo_b", downstream, delta("wo_b", pred.flatten(1), torch.float32))
            if name == "w1":
                gate_up = torch.cat((base, base), dim=-1)
                gate, up = gate_up.chunk(2, dim=-1)
                call(6, x, gate, ref=up, stride=gate_up.shape[-1])
                expected_up = base + delta("w3", x, bf)
                errors.check("shared-gate", gate, pred)
                errors.check("shared-up", up, expected_up)
                act = torch.nn.functional.silu(gate) * up
                want_act = torch.nn.functional.silu(pred) * expected_up
                partial = torch.zeros((rows, 5120), device="cuda")
                errors.check(
                    "shared-gate-to-down",
                    call(7, act.contiguous(), partial),
                    delta("w2", want_act.contiguous(), torch.float32),
                )
        print(f"  parity rank={rank} rows={rows}", flush=True)


def invalid_loads(n, path, tmp):
    # Only the malformed file of each fixture is copied. Peer-shard NaN must
    # fail validation on rank 0 even though that group would never be uploaded.
    root = tmp / "invalid"
    root.mkdir()

    def reject(rank=0):
        try:
            n.open(root, rank)
        except RuntimeError:
            return
        n.dll.end()
        raise AssertionError("invalid adapter accepted")

    for rel in (
        "entry.safetensors",
        "core/adapter_config.json",
        "core/adapter.safetensors",
        "coda/adapter_config.json",
        "coda/adapter.safetensors",
    ):
        dst = root / rel
        dst.parent.mkdir(exist_ok=True)
        dst.symlink_to((path / rel).resolve())
    meta = json.loads((path / "loop.json").read_text())
    (root / "loop.json").write_text(json.dumps({**meta, "coda": meta["coda"][:-1]}))
    reject()
    (root / "loop.json").write_text(json.dumps(meta))
    reject(rank=2)
    src = path / "core/adapter.safetensors"
    with src.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        header, data = json.loads(f.read(size)), bytearray(f.read())
    entry = header["blocks.24.attn.linears.wo_a.g7.lora_a"]
    struct.pack_into("<f", data, entry["data_offsets"][0], float("nan"))
    dst = root / "core/adapter.safetensors"
    dst.unlink()
    with dst.open("wb") as f:
        hdr = json.dumps(header).encode()
        f.write(len(hdr).to_bytes(8, "little"))
        f.write(hdr)
        f.write(data)
    reject()
    print("3 malformed loads rejected")


def graph_suite(n, ops, bundle, errors):
    aux = torch.cuda.Stream()
    graph = [torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()]
    inputs, outputs, references = [], [], []
    for i, stream in enumerate((n.stream, aux)):
        with torch.cuda.stream(stream):
            rows = 16 if i else 4
            x, state = (torch.randn((rows, 4, 5120), device="cuda").bfloat16() for _ in range(2))
            y, out = torch.empty_like(x), torch.empty_like(x)
            slot = 1 + i
            ew = bundle.entry_for_pass(slot).to(torch.device("cuda"))
            expected = ops.entry_apply(x, state, ew.gs, ew.gm, ew.a, ew.b)
            expected = ops.loop_cd(expected, x, 0.3) if i else expected
            # Retain all captured addresses through the final replay.
            inputs.append((x, state, y))
            outputs.append(out)
            references.append(expected)
            kw = {"aux_stream": aux.cuda_stream if i else 0}
            with torch.cuda.graph(graph[i], stream=stream):
                n.call(0, rows, x, y, ref=state, slot=slot, **kw)
                n.call(1, rows, y, out, ref=x, depth=2 if i else 1, omega=0.3, **kw)
    for _ in range(3):
        for g, stream in zip(graph, (n.stream, aux)):
            with torch.cuda.stream(stream):
                g.replay()
    aux.synchronize()
    n.stream.synchronize()
    for out, expected in zip(outputs, references):
        errors.check("concurrent-graphs", out, expected)


def capacity_suite(n, ops, bundle, errors):
    # Chunk only the oracle and comparison so a display GPU can hold them.
    rows = 2048
    bf = torch.bfloat16
    x, state, y = (torch.empty((rows, 4, 5120), device="cuda", dtype=bf) for _ in range(3))
    x.normal_()
    state.normal_()
    ew = bundle.entry_for_pass(1).to(torch.device("cuda"))
    n.call(0, rows, x, y, ref=state)
    # Keep both matmuls at their actual full shape. cuBLAS can pick a
    # different split-K reduction if the oracle's token dimension is chunked.
    pair = torch.empty((rows, 4, 10240), device="cuda")
    for xx, ss, p in zip(x.split(32), state.split(32), pair.split(32)):
        af, sf = xx.float(), ss.float()
        p[..., :5120] = sf / ops._rms(sf)
        p[..., 5120:] = af / ops._rms(af)
    delta = (pair @ ew.a) @ ew.b
    for xx, ns, dd, out in zip(x.split(32), pair[..., :5120].split(32), delta.split(32), y.split(32)):
        af = xx.float()
        shat = ns * (ops._rms(af) / ops._rms(ns))
        want = af + ew.gs.tanh() * (shat - af) + ew.gm * dd
        errors.check("capacity-entry", out, want.bfloat16())
    del pair, delta, ns, p, dd
    n.call(1, rows, x, y, ref=state, omega=0.3)
    for xx, ss, out in zip(x.split(32), state.split(32), y.split(32)):
        errors.check("capacity-cd", out, ops.loop_cd(xx, ss, 0.3))
    del x, state, y, xx, ss, out
    # Exercise the largest output projection and the grouped input/output strides.
    for site in ("wq_b", "wo_a"):
        a, b = (t.contiguous().cuda() for t in local_pair(bundle.core_lora[24], site, 0))
        prefix = (rows, 4) if site == "wo_a" else (rows,)
        x = torch.empty((*prefix, a.shape[-2]), device="cuda", dtype=bf).normal_()
        y = torch.zeros((*prefix, b.shape[-1]), device="cuda")
        n.call(3, rows, x, y, site=SITES.index(site))
        op = ops.grouped_wo_a_lora_delta if site == "wo_a" else ops.lora_delta
        for xx, out in zip(x.split(32), y.split(32)):
            errors.check("capacity-" + site, out, op(xx, a, b, bundle.lora_scale, torch.float32))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, action="append", required=True)
    parser.add_argument("--refs", type=Path, required=True, help="reference math_ops.py")
    parser.add_argument("--zig", default="zig")
    parser.add_argument("--nvcc", default="nvcc")
    parser.add_argument("--rows", nargs="+", type=int, default=[1, 4, 16, 128])
    parser.add_argument("--capacity", action="store_true", help="also check full 2048-row launches")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(1017)
    torch.backends.cuda.matmul.allow_tf32 = False
    spec = importlib.util.spec_from_file_location("dsv41_reference_math", args.refs)
    ops = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = ops
    spec.loader.exec_module(ops)
    stream = torch.cuda.Stream()
    arch = "".join(map(str, torch.cuda.get_device_capability()))
    errors = Errors()
    with tempfile.TemporaryDirectory(prefix="r28-parity-") as tmp, torch.cuda.stream(stream):
        tmp = Path(tmp)
        image = tmp / "loop.fatbin"
        probe_image = tmp / "fp32.fatbin"
        for target, flags in ((image, []), (probe_image, ["-DTF_LOOP_TEST_FP32"])):
            subprocess.run(
                [
                    args.nvcc,
                    "--fatbin",
                    "-O3",
                    "--fmad=false",
                    "--ftz=false",
                    f"-arch=sm_{arch}",
                    *flags,
                    ROOT / "zig/kernels/cuda/dsv41_loop.cu",
                    "-o",
                    target,
                ],
                check=True,
            )
        options = tmp / "kernel_options.zig"
        options.write_text("pub const with_kernels = true;\n")
        bridge = tmp / "bridge.zig"
        bridge.write_text(BRIDGE)
        so = tmp / "bridge.so"
        subprocess.run(
            [
                args.zig,
                "build-lib",
                "-dynamic",
                "-lc",
                "-OReleaseSafe",
                "--dep",
                "cuda",
                "--dep",
                "loop",
                "--dep",
                "probe_image",
                f"-Mroot={bridge}",
                "--dep",
                "cuda",
                "--dep",
                "core",
                "--dep",
                "fatbin_dsv41_loop",
                "-Mloop=zig/src/families/dsv41/loop.zig",
                "--dep",
                "kernel_options",
                "-Mcuda=zig/src/cuda/root.zig",
                "-Mcore=zig/src/core/root.zig",
                f"-Mfatbin_dsv41_loop={image}",
                f"-Mkernel_options={options}",
                f"-Mprobe_image={probe_image}",
                f"-femit-bin={so}",
            ],
            cwd=ROOT,
            check=True,
        )
        n = Native(so, stream)
        invalid_loads(n, args.adapter[0], tmp)
        identities = set()
        for i, path in enumerate(args.adapter):
            bundle = ops.load_loop_bundle(path)
            digests = []
            for rank in (0, 1):
                digests.append(n.open(path, rank))
                try:
                    check_shards(n, bundle, rank)
                    print(
                        f"{path.name} rank={rank} digest={digests[-1]:016x} weights={n.dll.weightBytes()}",
                        flush=True,
                    )
                    if i == 0:
                        math_suite(n, ops, bundle, rank, errors, args.rows)
                    if i == rank == 0:
                        graph_suite(n, ops, bundle, errors)
                        if args.capacity:
                            capacity_suite(n, ops, bundle, errors)
                finally:
                    stream.synchronize()
                    n.dll.end()
            assert digests[0] == digests[1]
            identities.add(digests[0])
            assert n.open(path, 0) == digests[0]
            n.dll.end()
            if i == 0:
                flag_digests = [digests[0]]
                for flag in (1, 2):
                    flag_digests.append(n.open(path, 0, flag))
                    try:
                        check_shards(n, bundle, 0, flag)
                        x = torch.randn((4, 4, 5120), device="cuda").bfloat16()
                        state = torch.randn_like(x)
                        if flag == 1:
                            # Identity includes signed zero and NaN payloads, with and without aliasing.
                            bits = x.view(torch.int16)
                            bits.view(-1)[:4] = torch.tensor(
                                [-32768, 0, 0x7FC1, 0x7F81], device="cuda", dtype=torch.int16
                            )
                            dest = n.call(0, 4, x, torch.empty_like(x), ref=state)
                            assert torch.equal(dest.view(torch.int16), bits)
                            n.call(0, 4, x, x, ref=state)
                            assert torch.equal(dest.view(torch.int16), bits)
                        ew = bundle.entry_for_pass(1).anchor_only().to(torch.device("cuda"))
                        expected = x if flag == 1 else ops.entry_apply(x, state, ew.gs, ew.gm, ew.a, ew.b)
                        errors.check(
                            "zero" if flag == 1 else "anchor-only",
                            n.call(0, 4, x, torch.empty_like(x), ref=state),
                            expected,
                            flag == 1,
                        )
                    finally:
                        stream.synchronize()
                        n.dll.end()
                assert len(set(flag_digests)) == len(flag_digests)
        assert len(identities) == len({p.resolve() for p in args.adapter})
        for (name, unit), err in sorted(errors.maxima.items()):
            print(f"{name:20s} {err:.9g} {unit}")
        print(
            f"{n.checks} exact loaded tensors, {errors.count - len(errors.failures)}/{errors.count} parity checks"
        )
        if errors.failures:
            raise AssertionError(errors.failures)


if __name__ == "__main__":
    main()
