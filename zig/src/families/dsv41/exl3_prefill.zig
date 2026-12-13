//! The prompt path's EXL3 linear (exl3/prefill.py matmul, more than 128 rows): the input rows rotated into fp16
//! (rot_in: fp16(((x * suh) H) / sqrt(128))), the weight's trellis decoded into fp16 W_q [K, N] (unpack), then the
//! Triton GEMM (tri_markov.matmul) with the 128 x 128 Hadamard and svh. rot_in and unpack are the served build's
//! (linear.cu's cubin of tensorfold_exl3_linear_v7), launched as exl3_rot_in_cuda and exl3_unpack_cuda launch them.
const std = @import("std");
const cuda = @import("cuda");
const elf = @import("elf.zig");
const exl3_linear = @import("exl3_linear.zig");
const tri = @import("tri.zig");
const tri_markov = @import("tri_markov.zig");
const weights = @import("weights.zig");

pub const DType = exl3_linear.DType;

pub fn woa4Requested() bool {
    return std.mem.eql(u8, std.mem.span(std.c.getenv("TF_DS_PF_WOA4") orelse "0"), "1");
}

/// Preserve every 64/128-row tile and keep both halves on the same
/// >=256-row GEMM specialization. The final partial tile belongs to B.
pub fn splitRows(n: usize) ?usize {
    return if (n >= 1024) std.mem.alignBackward(usize, n / 2, 128) else null;
}

const fused_widths = [_]u32{ 6, 8, 10, 12, 16 };
const FusedFuncs = [fused_widths.len]cuda.Function;
const Tile = enum {
    legacy,
    narrow,
    wide,
    v3_m64,
    v3_m128,

    fn select(k: u32, n: u32, m: usize) Tile {
        if (m < 256) return .legacy;
        return switch (n) {
            512, 1280 => if (k == 5120) .narrow else .legacy,
            1024 => if (k == 4096) .narrow else .legacy,
            5120 => if (k == 4096) .wide else .legacy,
            16384 => if (k == 1280) .wide else .legacy,
            else => .legacy,
        };
    }

    fn selectV3(l: weights.Linear, m: usize) Tile {
        if (!l.lanes or l.k2 != 10 or select(l.k, l.n, m) == .legacy) return .legacy;
        // The KV projection has only 64 r24 CTAs at M=2048 on 48 SMs.
        return if (l.n == 512) .v3_m64 else .v3_m128;
    }

    fn selectPacked(l: weights.Linear, m: usize) Tile {
        if (!l.lanes or m < 256) return .legacy;
        const eligible = switch (l.k) {
            5120 => (l.n == 1280 or l.n == 512) and (l.k2 == 10 or l.k2 == 12),
            1280 => (l.n == 16384 or l.n == 4096) and l.k2 == 10,
            4096 => (l.n == 1024 or l.n == 5120) and l.k2 == 10,
            3072 => l.n == 25600 and (l.k2 == 8 or l.k2 == 10),
            512 => l.n == 128 and l.k2 == 16,
            else => false,
        };
        if (!eligible) return .legacy;
        return if (l.n <= 512) .v3_m64 else .v3_m128;
    }

    fn rows(t: Tile) usize {
        return if (t == .narrow or t == .v3_m64) 64 else 128;
    }

    fn shared(t: Tile, k2: u32) u32 {
        return switch (t) {
            .legacy => sharedBytes(k2),
            .v3_m64 => 16384,
            .v3_m128 => 32768,
            .narrow => 2 * (64 * 64 * 2 + 512 * k2),
            .wide => @max(128 * 128 * 2, 3 * (128 * 32 * 2 + 256 * k2)),
        };
    }
};
const DenseArgs = extern struct {
    xh: u64,
    words: u64,
    stride_k: i64,
    stride_nb: i64,
    svh: u64,
    bias: u64 = 0,
    out: u64,
    os: i64,
    m: c_int,
    k: c_int,
    n: c_int,
    group: c_int = 8,
    out_type: c_int,
};
comptime {
    std.debug.assert(@sizeOf(DenseArgs) == 88 and @offsetOf(DenseArgs, "m") == 64);
}
fn sharedBytes(k2: u32) u32 {
    return 3 * (128 * 32 * 2 + 2 * 8 * 4 * k2 * 4) + 2 * (2 * 8 * 32 * 16);
}
fn fusedIndex(l: weights.Linear, xh: u64, out: u64, ty: tri_markov.OutType, os: usize) ?usize {
    const out_align: u64 = if (ty == .fp32) 8 else 4;
    if (l.k == 0 or l.k % 128 != 0 or l.n == 0 or l.n % 128 != 0 or
        xh % 16 != 0 or l.words % 16 != 0 or l.svh % 4 != 0 or out % out_align != 0 or os % 2 != 0) return null;
    for (fused_widths, 0..) |w, j| if (l.k2 == w) return j;
    return null;
}

pub const Kernels = struct {
    module: cuda.Module,
    rot_in: cuda.Function,
    fused_module: ?cuda.Module = null,
    prefill_topk: ?cuda.Function = null,
    fused: ?FusedFuncs = null,
    fused_lanes: ?FusedFuncs = null,
    v3: ?struct { m64: cuda.Function, m128: cuda.Function } = null,
    v4: ?struct { rot_in_fp8: cuda.Function, m64: cuda.Function, m128: cuda.Function } = null,
    woa4: ?struct { rot: cuda.Function, product: cuda.Function } = null,
    packed_fp8: ?struct { prepare: cuda.Function, m64: cuda.Function, m128: cuda.Function } = null,
    direct: ?struct { narrow: FusedFuncs, wide: FusedFuncs } = null,
    supports_f16_s16: bool = false,
    unpack: [17][3]?cuda.Function = @splat(@splat(null)),

    /// linear.cu's cubin (the one with unpack_kernel): kernels found by name, since the anonymous namespace's hash
    /// changes with every build.
    pub fn load(d: *const cuda.Driver, cubin: []const u8) !Kernels {
        var k: Kernels = .{ .module = try cuda.Module.load(d, cubin), .rot_in = undefined };
        errdefer k.module.unload();
        var names = elf.Symbols.init(cubin) orelse return error.BadCubin;
        var found = false;
        while (names.next()) |name| {
            var buf: [256]u8 = undefined;
            if (std.mem.indexOf(u8, name, "rot_in_kernel") != null) {
                k.rot_in = try k.module.function(try std.mem.printSentinel(&buf, "{s}", .{name}, 0));
                found = true;
                continue;
            }
            const at = std.mem.indexOf(u8, name, "unpack_kernelILi") orelse continue;
            const t = template2(name[at + "unpack_kernel".len ..]) orelse continue;
            if (t[0] > 16 or t[1] > 2) continue;
            k.unpack[t[0]][t[1]] = try k.module.function(try std.mem.printSentinel(&buf, "{s}", .{name}, 0));
        }
        if (!found) return error.MissingKernel;
        return k;
    }

    fn loadFuncs(module: cuda.Module, comptime prefix: []const u8, tile: Tile) !FusedFuncs {
        var funcs: FusedFuncs = undefined;
        inline for (fused_widths, 0..) |w, j| {
            funcs[j] = try module.function(std.fmt.comptimePrint(prefix ++ "{d}", .{w}));
            if (tile.shared(w) > 48 * 1024) try funcs[j].allowDynamicShared(tile.shared(w));
        }
        return funcs;
    }

    pub fn loadFused(k: *Kernels, image: []const u8, lanes: bool) !void {
        var module = try cuda.Module.load(k.module.d, image);
        errdefer module.unload();
        const strips = try loadFuncs(module, "dsv41_pfdense_k", .legacy);
        const legacy_lanes = if (lanes) try loadFuncs(module, "dsv41_pfdense_lanes_k", .legacy) else null;
        // The combined V3 image supplies both optional paths. V2 keeps its
        // existing symbol probe when the r24+TopK pairing is inactive.
        const topk = std.mem.eql(u8, std.mem.span(std.c.getenv("TF_DS_PREFILL_TOPK") orelse "0"), "1");
        const selector = if (topk) try module.function("dsv41_prefill_topk512") else null;
        const v3 = std.mem.eql(u8, std.mem.span(std.c.getenv("TF_DS_PFDENSE_V3") orelse "0"), "1");
        const v4 = std.mem.eql(u8, std.mem.span(std.c.getenv("TF_DS_PFDENSE_V4") orelse "0"), "1");
        const ext = std.mem.eql(u8, std.mem.span(std.c.getenv("TF_DS_PFDENSE_V4_EXT") orelse "0"), "1");
        if (ext and lanes) {
            k.packed_fp8 = .{
                .prepare = try module.function("dsv41_pfdense_pack_fp8"),
                .m64 = try module.function("dsv41_pfdense_packed_m64"),
                .m128 = try module.function("dsv41_pfdense_packed_m128"),
            };
        }
        if ((v4 or ext) and lanes) {
            k.v4 = .{
                .rot_in_fp8 = try module.function("dsv41_rot_in_fp8"),
                .m64 = try module.function("dsv41_pfdense_v4_m64_k10"),
                .m128 = try module.function("dsv41_pfdense_v4_m128_k10"),
            };
        }
        if (woa4Requested()) {
            if (!lanes or !v4 or ext) return error.Woa4NeedsLanesV4;
            k.woa4 = .{
                .rot = try module.function("dsv41_woa4_rot"),
                .product = try module.function("dsv41_woa4_v4"),
            };
        }
        if (v3 and lanes) {
            k.v3 = .{
                .m64 = try module.function("dsv41_pfdense_v3_m64_k10"),
                .m128 = try module.function("dsv41_pfdense_v3_m128_k10"),
            };
        } else if (!topk and lanes) {
            var probe: cuda.abi.Function = null;
            const result = module.d.api.cuModuleGetFunction(&probe, module.handle, "dsv41_pfdense_narrow_k6");
            if (result != cuda.abi.error_not_found) {
                try module.d.check(result, "cuModuleGetFunction");
                k.direct = .{
                    .narrow = try loadFuncs(module, "dsv41_pfdense_narrow_k", .narrow),
                    .wide = try loadFuncs(module, "dsv41_pfdense_wide_k", .wide),
                };
            }
        }
        var f16_abi: cuda.abi.Function = null;
        const abi_res = module.d.api.cuModuleGetFunction(&f16_abi, module.handle, "dsv41_pfdense_abi_f16_s16");
        if (abi_res != cuda.abi.error_not_found) try module.d.check(abi_res, "cuModuleGetFunction");
        k.supports_f16_s16 = abi_res == 0;
        k.prefill_topk = selector;
        k.fused_lanes = legacy_lanes;
        k.fused = strips;
        k.fused_module = module;
    }

    pub fn unload(k: *Kernels) void {
        if (k.fused_module) |*module| module.unload();
        k.module.unload();
        k.* = undefined;
    }
};

/// "ILi7ELi2EEEv..." -> {7, 2}
fn template2(s: []const u8) ?[2]u32 {
    var out: [2]u32 = undefined;
    var rest = s;
    for (&out) |*v| {
        const i = std.mem.indexOf(u8, rest, "Li") orelse return null;
        rest = rest[i + 2 ..];
        const e = std.mem.indexOfScalar(u8, rest, 'E') orelse return null;
        v.* = std.fmt.parseInt(u32, rest[0..e], 10) catch return null;
        rest = rest[e + 1 ..];
    }
    return out;
}

/// rot_in: xh [M, K] fp16 (contiguous) from x's M rows (row stride ldx elements, rows 16-byte aligned), K a multiple
/// of 128: a warp a 128-column block, four blocks a program, a row a grid row.
pub fn rotIn(k: *const Kernels, stream: cuda.Stream, x: u64, x_dtype: DType, ldx: usize, suh: u64, xh: u64, m: usize, kdim: usize) !void {
    if (kdim % 128 != 0 or x % 16 != 0 or (ldx * dtypeBytes(x_dtype)) % 16 != 0) return error.Unaligned;
    var args: cuda.Args = .{};
    args.add(x);
    args.add(@as(c_int, @backingInt(x_dtype)));
    args.add(@as(c_longlong, @intCast(ldx)));
    args.add(suh);
    args.add(xh);
    args.add(@as(c_int, @intCast(kdim)));
    try cuda.launch.launch(k.rot_in, .{ .grid = .{ .x = @intCast((kdim / 128 + 3) / 4), .y = @intCast(m) }, .block = .{ .x = 128 } }, stream, &args);
}

/// unpack: W_q [K, N] fp16 from the layer's trellis words, a warp a 16 x 16 tile.
pub fn unpack(k: *const Kernels, stream: cuda.Stream, l: weights.Linear, w: u64) !void {
    if (l.k2 >= k.unpack.len) return error.MissingKernel;
    const f = k.unpack[l.k2][exl3_linear.codebook_mul1] orelse return error.MissingKernel;
    const s = exl3_linear.strides(l);
    var args: cuda.Args = .{};
    args.add(l.words);
    args.add(w);
    args.add(@as(c_int, @intCast(l.n)));
    args.add(@as(i64, @intCast(s[0])));
    args.add(@as(i64, @intCast(s[1])));
    try cuda.launch.launch(f, .{ .grid = .{ .x = l.n / 16, .y = l.k / 16 }, .block = .{ .x = 32 } }, stream, &args);
}

fn dtypeBytes(t: DType) usize {
    return switch (t) {
        .f32 => 4,
        else => 2,
    };
}

/// prefill.Workspace: one rotated input xh (fp16, at least M * K) and one W_q (fp16, at least K * N), each the
/// largest call's, reused by every call on the stream, and the bf16 Hadamard (hadamard()).
pub const Workspace = struct { xh: u64, w: u64, h: u64 };

// Mirrors Woa4Args in pfdense_v4.cu. Pass each output view by address to
// keep the epilogue inside the two-block register budget on sm_121.
const Woa4Args = extern struct {
    x: u64,
    scratch: u64,
    views: [4]extern struct { suh: u64, words: u64, svh: u64, out: u64 },
    rows: c_int,

    fn init(layers: []const weights.Linear, scratch: u64, x: u64, ldx: usize, out: u64, os: usize, m: usize) ?Woa4Args {
        if (layers.len != 4 or ldx != 16384 or os != 4096 or m < 256 or m > 384) return null;
        if (x % 16 != 0 or scratch % 16 != 0 or out % 4 != 0) return null;
        var a: Woa4Args = .{ .x = x, .scratch = scratch, .views = undefined, .rows = @intCast(m) };
        for (layers, 0..) |l, g| {
            if (l.plain != 0 or !l.lanes or l.k != 4096 or l.n != 1024 or l.k2 != 10) return null;
            if (l.words % 16 != 0 or l.suh % 8 != 0 or l.svh % 4 != 0) return null;
            a.views[g] = .{ .suh = l.suh, .words = l.words, .svh = l.svh, .out = out + g * 1024 * 2 };
        }
        return a;
    }
};
comptime {
    std.debug.assert(@sizeOf(Woa4Args) == 152 and @offsetOf(Woa4Args, "rows") == 144);
}

/// One stream orders the four rotations before any products. The unused W_q
/// workspace already fits at least one 4096x1024 FP16 weight (8 MiB).
pub fn woa4(k: *const Kernels, stream: cuda.Stream, ws: Workspace, layers: []const weights.Linear, x: u64, ldx: usize, out: u64, os: usize, m: usize) !bool {
    const f = k.woa4 orelse return false;
    const a = Woa4Args.init(layers, ws.w, x, ldx, out, os, m) orelse return false;
    var args: cuda.Args = .{};
    args.add(a);
    try cuda.launch.launch(f.rot, .{
        .grid = .{ .x = @intCast(m), .y = 4 },
        .block = .{ .x = 256 },
        .shared = 4096 * 4,
    }, stream, &args);
    try cuda.launch.launch(f.product, .{
        .grid = .{ .x = @intCast(((m + 127) / 128) * 8), .y = 4 },
        .block = .{ .x = 256 },
        .shared = 32768,
    }, stream, &args);
    return true;
}

/// rot_in_fp8: xh_fp8 [M, K] u8 + aligned x_scales [M] f32 packed inside ws.xh.
pub fn rotInFp8(k: *const Kernels, stream: cuda.Stream, x: u64, x_dtype: DType, ldx: usize, suh: u64, xh: u64, m: usize, kdim: usize) !void {
    if (kdim % 128 != 0 or kdim > 8192 or x % 16 != 0 or (ldx * dtypeBytes(x_dtype)) % 16 != 0) return error.Unaligned;
    var args: cuda.Args = .{};
    args.add(x);
    args.add(@as(c_int, @backingInt(x_dtype)));
    args.add(@as(c_longlong, @intCast(ldx)));
    args.add(suh);
    args.add(xh);
    args.add(@as(c_int, @intCast(m)));
    args.add(@as(c_int, @intCast(kdim)));
    try cuda.launch.launch(k.v4.?.rot_in_fp8, .{
        .grid = .{ .x = @intCast(m) },
        .block = .{ .x = 256 },
        .shared = @intCast(kdim * 4),
    }, stream, &args);
}

/// Shared fused pfdense launcher (out_code: 1 = bf16, 2 = fp32, 3 = 1/16-scaled fp16).
fn launchFused(k: *const Kernels, t: tri.Tri, ws: Workspace, l: weights.Linear, x: u64, x_dtype: DType, ldx: usize, out: u64, align_ty: tri_markov.OutType, out_code: c_int, os: usize, m: usize) !bool {
    const table = if (l.lanes) &k.fused_lanes else &k.fused;
    const funcs = if (table.*) |*f| f else return false;
    const j = fusedIndex(l, ws.xh, out, align_ty, os) orelse return false;
    const packed_tile = if (k.packed_fp8 != null) Tile.selectPacked(l, m) else Tile.legacy;
    const use_packed = packed_tile != .legacy;
    const v4_tile: Tile = if (use_packed) packed_tile else if (k.v4 != null and l.k <= 8192) Tile.selectV3(l, m) else .legacy;
    const use_v4 = v4_tile != .legacy;
    if (use_v4) {
        try rotInFp8(k, t.stream, x, x_dtype, ldx, l.suh, ws.xh, m, l.k);
    } else {
        try rotIn(k, t.stream, x, x_dtype, ldx, l.suh, ws.xh, m, l.k);
    }
    const strides = exl3_linear.strides(l);
    var dense_args = DenseArgs{
        .xh = ws.xh,
        .words = l.words,
        .stride_k = strides[0],
        .stride_nb = strides[1],
        .svh = l.svh,
        .out = out,
        .os = @intCast(os),
        .m = @intCast(m),
        .k = @intCast(l.k),
        .n = @intCast(l.n),
        .out_type = out_code,
    };
    if (use_packed) {
        var prep: cuda.Args = .{};
        prep.add(dense_args);
        prep.add(ws.w);
        prep.add(l.k2);
        try cuda.launch.launch(k.packed_fp8.?.prepare, .{
            .grid = .{ .x = l.k / 32, .y = l.n / 128 },
            .block = .{ .x = 256 },
        }, t.stream, &prep);
        dense_args.words = ws.w;
    }
    var args: cuda.Args = .{};
    args.add(dense_args);
    const tile: Tile = if (use_v4)
        v4_tile
    else if (k.v3 != null)
        Tile.selectV3(l, m)
    else if (l.lanes and k.direct != null)
        Tile.select(l.k, l.n, m)
    else
        .legacy;
    const func = if (use_packed)
        (if (tile == .v3_m64) k.packed_fp8.?.m64 else k.packed_fp8.?.m128)
    else if (use_v4) switch (tile) {
        .v3_m64 => k.v4.?.m64,
        .v3_m128 => k.v4.?.m128,
        else => unreachable,
    } else switch (tile) {
        .legacy => funcs[j],
        .v3_m64 => k.v3.?.m64,
        .v3_m128 => k.v3.?.m128,
        .narrow => k.direct.?.narrow[j],
        .wide => k.direct.?.wide[j],
    };
    try cuda.launch.launch(func, .{
        .grid = .{ .x = @intCast(((m + tile.rows() - 1) / tile.rows()) * (l.n / 128)) },
        .block = .{ .x = 256 },
        .shared = tile.shared(l.k2),
    }, t.stream, &args);
    return true;
}

/// TF_DS_PF_GATHER_FP16=1: emit 1/16-scaled FP16 directly when the loaded pfdense fatbin exports OUT_F16_S16.
/// Returns false when unavailable (caller falls back to FP32 matmul + f32ToF16S16).
pub fn matmulF16S16(k: *const Kernels, t: tri.Tri, ws: Workspace, l: weights.Linear, x: u64, x_dtype: DType, ldx: usize, out: u64, os: usize, m: usize) !bool {
    if (!k.supports_f16_s16) return false;
    return launchFused(k, t, ws, l, x, x_dtype, ldx, out, .bf16, 3, os, m);
}

/// prefill.matmul without a bias (no DeepSeek-V4.1 linear has one): out [M, N] (row stride os elements) =
/// x [M, K] (row stride ldx) @ W, the prompt path's arithmetic.
pub fn matmul(k: *const Kernels, t: tri.Tri, ws: Workspace, l: weights.Linear, x: u64, x_dtype: DType, ldx: usize, out: u64, out_type: tri_markov.OutType, os: usize, m: usize) !void {
    if (try launchFused(k, t, ws, l, x, x_dtype, ldx, out, out_type, if (out_type == .bf16) 1 else 2, os, m)) return;
    try rotIn(k, t.stream, x, x_dtype, ldx, l.suh, ws.xh, m, l.k);
    try unpack(k, t.stream, l, ws.w);
    try tri_markov.matmul(t, ws.xh, ws.w, ws.h, l.svh, null, out, out_type, os, m, l.k, l.n);
}

/// prefill.Workspace.hadamard: H [128, 128] bf16, 1 - 2 * parity(i & j) (the bits of +-1.0).
pub fn hadamard(out: *[128 * 128]u16) void {
    for (0..128) |i| {
        for (0..128) |j| out[i * 128 + j] = if (@popCount(i & j) & 1 == 1) 0xbf80 else 0x3f80;
    }
}

test "the prompt GEMM's Hadamard: +-1, symmetric, orthogonal rows" {
    var h: [128 * 128]u16 = undefined;
    hadamard(&h);
    for (0..128) |j| try std.testing.expectEqual(@as(u16, 0x3f80), h[j]);
    for (0..128) |i| {
        for (0..128) |j| {
            try std.testing.expectEqual(h[i * 128 + j], h[j * 128 + i]);
            var dot: i32 = 0;
            for (0..128) |c| dot += @as(i32, if (h[i * 128 + c] == 0x3f80) 1 else -1) * @as(i32, if (h[j * 128 + c] == 0x3f80) 1 else -1);
            try std.testing.expectEqual(@as(i32, if (i == j) 128 else 0), dot);
        }
    }
}

test "unpack kernels by template arguments" {
    try std.testing.expectEqualDeep([2]u32{ 7, 2 }, template2("ILi7ELi2EEEvPKjP6__halfill").?);
    try std.testing.expectEqualDeep([2]u32{ 16, 2 }, template2("ILi16ELi2EEEvPKjP6__halfill").?);
    try std.testing.expectEqual(@as(?[2]u32, null), template2("v"));
}

test "fused prefill selects supported widths in both layouts and aligned output pairs" {
    var l: weights.Linear = .{ .words = 16, .svh = 4, .suh = 2, .k = 5120, .n = 1280, .k2 = 0 };
    for ([_]bool{ false, true }) |lanes| {
        l.lanes = lanes;
        for (2..17) |w| {
            l.k2 = @intCast(w);
            try std.testing.expectEqual(std.mem.indexOfScalar(u32, &fused_widths, l.k2), fusedIndex(l, 16, 8, .fp32, 1536));
        }
    }
    try std.testing.expect(fusedIndex(l, 16, 4, .fp32, 1536) == null);
    try std.testing.expect(fusedIndex(l, 16, 4, .bf16, 1536) != null);
    try std.testing.expect(fusedIndex(l, 16, 8, .bf16, 1281) == null);
    try std.testing.expectEqual(@as(u32, 53248), sharedBytes(16));
}

test "direct lanes grid and dynamic shared memory follow the selected CUDA tile" {
    try std.testing.expectEqual(Tile.legacy, Tile.select(5120, 512, 255));
    try std.testing.expectEqual(Tile.legacy, Tile.select(5120, 64640, 2048));
    try std.testing.expectEqual(Tile.legacy, Tile.select(5120, 5120, 2048));
    try std.testing.expectEqual(@as(usize, 64), Tile.select(5120, 1280, 2048).rows());
    try std.testing.expectEqual(@as(u32, 22528), Tile.narrow.shared(6));
    try std.testing.expectEqual(@as(u32, 32768), Tile.wide.shared(6));
    try std.testing.expectEqual(@as(u32, 36864), Tile.select(1280, 16384, 2048).shared(16));
}

test "v3 handles only the five 5-bit lanes projections on large prefill chunks" {
    var l: weights.Linear = .{ .words = 16, .suh = 2, .svh = 4, .k = 5120, .n = 512, .k2 = 10, .lanes = true };
    for ([_][2]u32{ .{ 5120, 512 }, .{ 5120, 1280 }, .{ 1280, 16384 }, .{ 4096, 1024 }, .{ 4096, 5120 } }) |d| {
        l.k, l.n = d;
        const tile = Tile.selectV3(l, 2048);
        try std.testing.expectEqual(if (d[1] == 512) Tile.v3_m64 else Tile.v3_m128, tile);
        try std.testing.expectEqual(tile.rows() * 256, tile.shared(10));
        try std.testing.expectEqual(Tile.legacy, Tile.selectV3(l, 255));
    }
    l.n = 128;
    try std.testing.expectEqual(Tile.legacy, Tile.selectV3(l, 2048));
    l.n = 5120;
    l.k2 = 8;
    try std.testing.expectEqual(Tile.legacy, Tile.selectV3(l, 2048));
    l.k2 = 10;
    l.lanes = false;
    try std.testing.expectEqual(Tile.legacy, Tile.selectV3(l, 2048));
}

test "packed FP8 prefill admits only checkpoint lanes, sizes and widths" {
    var l: weights.Linear = .{ .words = 16, .suh = 2, .svh = 4, .k = 3072, .n = 25600, .k2 = 8, .lanes = true };
    try std.testing.expectEqual(Tile.v3_m128, Tile.selectPacked(l, 257));
    try std.testing.expectEqual(Tile.legacy, Tile.selectPacked(l, 255));
    l.k2 = 12;
    try std.testing.expectEqual(Tile.legacy, Tile.selectPacked(l, 257));
    l.k, l.n = .{ 5120, 512 };
    try std.testing.expectEqual(Tile.v3_m64, Tile.selectPacked(l, 256));
    l.lanes = false;
    try std.testing.expectEqual(Tile.legacy, Tile.selectPacked(l, 256));
}

test "WO_A batching requires four compatible views and a single 96-block grid" {
    const l: weights.Linear = .{ .words = 16, .suh = 8, .svh = 4, .k = 4096, .n = 1024, .k2 = 10, .lanes = true };
    var layers: [4]weights.Linear = @splat(l);
    const k: Kernels = .{ .module = undefined, .rot_in = undefined };
    try std.testing.expect(!try woa4(&k, undefined, .{ .w = 16, .xh = 32, .h = 64 }, &layers, 32, 16384, 64, 4096, 352));
    for (0..2049) |m| {
        const a = Woa4Args.init(&layers, 16, 32, 16384, 64, 4096, m);
        try std.testing.expectEqual(m >= 256 and m <= 384, a != null);
        if (a) |args| for (args.views, 0..) |v, g| {
            try std.testing.expectEqual(64 + 2048 * g, v.out);
        };
    }
    try std.testing.expect(Woa4Args.init(layers[0..3], 16, 32, 16384, 64, 4096, 352) == null);
    try std.testing.expect(Woa4Args.init(&layers, 16, 32, 8192, 64, 4096, 352) == null);
    try std.testing.expect(Woa4Args.init(&layers, 16, 32, 16384, 64, 2048, 352) == null);
    inline for (.{ "plain", "k2", "k", "n", "suh", "words", "svh" }) |field| {
        @field(layers[3], field) += 1;
        try std.testing.expect(Woa4Args.init(&layers, 16, 32, 16384, 64, 4096, 352) == null);
        layers[3] = l;
    }
    layers[1].lanes = false;
    try std.testing.expect(Woa4Args.init(&layers, 16, 32, 16384, 64, 4096, 352) == null);
}
