//! EXL3 linears of 1 to 128 rows as the served build runs them (exl3/linear.py's Exl3Group, linear_grouped.cu): one
//! rot_many launch rotating every layer's input rows, one glinear launch for each (bits, codebook, warps) set, from
//! the served build's own cubin. Each output has its layer's own plan, K ranges and reduction order.
const std = @import("std");
const cuda = @import("cuda");
const weights = @import("weights.zig");
const dense3 = @import("exl3_dense3.zig");
const elf = @import("elf.zig");

/// The layers one launch takes (linear_grouped.cu GMAX).
pub const gmax = 8;
/// mul1, the codebook of every tensor of our checkpoint (CODEBOOK_IDS).
pub const codebook_mul1 = 2;

pub const DType = enum(c_int) { f16 = 0, bf16 = 1, f32 = 2 };

/// (K splits, warps a program) for a K x N layer (linear.py plan): the shape's alone, so a layer keeps one reduction
/// for every row count.
/// The N a layer's plan is made for: its own, or the TP2 slice's a 2D column part keeps (weights.Linear.plan_n).
fn planN(l: weights.Linear) usize {
    return if (l.plan_n != 0) l.plan_n else l.n;
}

pub fn plan(k: usize, n: usize) struct { sk: u32, wk: u32 } {
    const blocks = 192;
    const min_tiles = 8;
    const kt = k / 16;
    const nb = n / 128;
    var sk: usize = 1;
    var wk: usize = if (nb >= 64) 8 else 4;
    if (nb < 64) {
        while (nb * sk < blocks and sk < 64) sk *= 2;
    }
    while ((wk > 4 or sk > 1) and (kt % (sk * wk) != 0 or kt / (sk * wk) < min_tiles)) {
        if (wk > 4) {
            wk = 4;
        } else if (sk > 1) {
            sk /= 2;
        } else break;
    }
    return .{ .sk = @intCast(sk), .wk = @intCast(wk) };
}

/// (words between k tiles, words between 128-column blocks) of a layer's words in the strips layout.
pub fn strides(l: weights.Linear) [2]i64 {
    const tw: i64 = 4 * @as(i64, l.k2);
    return .{ 8 * tw, @divExact(@as(i64, l.k), 16) * 8 * tw };
}

/// linear_grouped.cu's GLayer, field for field (C layout).
pub const GLayer = extern struct {
    xh: u64 = 0,
    T: u64 = 0,
    svh: u64 = 0,
    bias: u64 = 0,
    y: u64 = 0,
    Z: u64 = 0,
    counters: u64 = 0,
    ldx: i64 = 0,
    ldy: i64 = 0,
    stride_k: i64 = 0,
    stride_nb: i64 = 0,
    y_dtype: c_int = 0,
    K: c_int = 0,
    N: c_int = 0,
    SK: c_int = 0,
    first: c_int = 0,
    rsuh: u64 = 0,
    rxh: u64 = 0,
    ldr: i64 = 0,
    roff: c_int = 0,
    rcos: u64 = 0,
    rsin: u64 = 0,
    rpos: u64 = 0,
    rhd: c_int = 0,
    rrd: c_int = 0,
};

pub const GArgs = extern struct { l: [gmax]GLayer = @splat(.{}), n: c_int = 0, M: c_int = 0, discard: c_int = 0 };

pub const RLayer = extern struct { x: u64 = 0, suh: u64 = 0, xh: u64 = 0, ldx: i64 = 0, x_dtype: c_int = 0, K: c_int = 0, first: c_int = 0 };

pub const RArgs = extern struct { l: [gmax]RLayer = @splat(.{}), n: c_int = 0, M: c_int = 0 };

comptime {
    // the sizes the kernels were compiled with (pointers and long longs 8 bytes, ints 4, C padding)
    std.debug.assert(@sizeOf(GLayer) == 176 and @sizeOf(GArgs) == 1424);
    std.debug.assert(@sizeOf(RLayer) == 48 and @sizeOf(RArgs) == 392);
}

/// The cubin's kernels: glinear_kernel<K2, codebook, warps> by name, and rot_many_kernel.
pub const Kernels = struct {
    module: cuda.Module,
    dense: ?*const dense3.Kernels = null,
    rot_many: cuda.Function,
    glinear: [17][3][2]?cuda.Function = @splat(@splat(@splat(null))),

    /// The served build's linear_grouped cubin (cuobjdump of tensorfold_exl3_linear_v7's .so).
    pub fn load(d: *const cuda.Driver, cubin: []const u8) !Kernels {
        var k: Kernels = .{ .module = try cuda.Module.load(d, cubin), .rot_many = undefined };
        errdefer k.module.unload();
        var names = elf.Symbols.init(cubin) orelse return error.BadCubin;
        var found_rot = false;
        while (names.next()) |name| {
            var buf: [256]u8 = undefined;
            if (std.mem.indexOf(u8, name, "rot_many_kernel") != null) {
                k.rot_many = try k.module.function(try std.mem.printSentinel(&buf, "{s}", .{name}, 0));
                found_rot = true;
                continue;
            }
            const at = std.mem.indexOf(u8, name, "glinear_kernelILi") orelse continue;
            const t = template3(name[at + "glinear_kernel".len ..]) orelse continue;
            if (t[0] > 16 or t[1] > 2 or (t[2] != 4 and t[2] != 8)) continue;
            k.glinear[t[0]][t[1]][if (t[2] == 8) 1 else 0] = try k.module.function(try std.mem.printSentinel(&buf, "{s}", .{name}, 0));
        }
        if (!found_rot) return error.MissingKernel;
        return k;
    }

    pub fn unload(k: *Kernels) void {
        k.module.unload();
        k.* = undefined;
    }
};

/// "ILi7ELi2ELi8EE..." -> {7, 2, 8}
fn template3(s: []const u8) ?[3]u32 {
    var out: [3]u32 = undefined;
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

/// Exl3Group.rotated's `rot` for a layer: its outputs also rotated into the next layer's input rows (rot_many's bits
/// of y): that layer's suh, its rotated rows (fp16, row stride ldr) and the output's column offset there.
pub const RotOut = struct { suh: u64, xh: u64, ldr: i64, off: u32 };

/// Exl3Group.rotated's `rope` for a layer: its bf16 outputs leave with rope_heads applied (cos / sin fp32 [*, rd / 2],
/// positions int64 [M], heads of hd columns, RoPE on their last rd).
pub const RopeOut = struct { cos: u64, sin: u64, pos: u64, hd: u32, rd: u32 };

/// One layer's call: its rotated input rows, its output rows and dtype, its split-K counters (int32 [8 N / 128], left
/// zero by the kernel) and, for SK > 1, its partials' place in the launch's Z; the folds its epilogue makes.
pub const Call = struct {
    layer: weights.Linear,
    x: u64,
    ldx: i64,
    x_dtype: DType,
    xh: u64,
    y: u64,
    ldy: i64,
    y_dtype: DType,
    counters: u64,
    rot: ?RotOut = null,
    rope: ?RopeOut = null,
};

/// rot_many: every layer's input rows rotated into its xh rows [M, K] fp16, one launch.
pub fn rotMany(k: *const Kernels, stream: cuda.Stream, calls: []const Call, m: usize, pdl: bool) !void {
    var a: RArgs = .{ .n = @intCast(calls.len), .M = @intCast(m) };
    var warps: usize = 0;
    for (calls, 0..) |c, i| {
        a.l[i] = .{ .x = c.x, .suh = c.layer.suh, .xh = c.xh, .ldx = c.ldx, .x_dtype = @backingInt(c.x_dtype), .K = @intCast(c.layer.k), .first = @intCast(warps) };
        warps += m * (c.layer.k / 128);
    }
    var args: cuda.Args = .{};
    args.add(a);
    try cuda.launch.launch(k.rot_many, .{ .grid = .{ .x = @intCast((warps + 3) / 4) }, .block = .{ .x = 128 }, .pdl = pdl }, stream, &args);
}

/// The glinear launches of a group (Exl3Group.rotated, with each call's folds): each (bits, codebook, warps) set in
/// first-seen order, its split layers' partials in z (fp32, SK * M * N floats each, in order).
pub fn glinear(k: *const Kernels, stream: cuda.Stream, calls: []const Call, m: usize, z: u64, pdl: bool, discard: bool) !void {
    return glinearRows(k, stream, calls, m, z, pdl, discard, false);
}

pub fn glinearRows(k: *const Kernels, stream: cuda.Stream, calls: []const Call, m: usize, z: u64, pdl: bool, discard: bool, copy_exact: bool) !void {
    const variant_rows = if (copy_exact) 1 else m;
    const mode: dense3.Mode = if (k.dense) |d| d.mode else .{};
    var done: [gmax]bool = @splat(false);
    for (calls, 0..) |first, i| {
        if (done[i]) continue;
        const pf = plan(first.layer.k, planN(first.layer));
        const cluster = dense3.clusterSize(mode, first.layer.k2, pf.sk, pf.wk);
        var a: GArgs = .{ .M = @intCast(m) };
        var blocks: usize = 0;
        var zoff: u64 = 0;
        var any_z = false;
        var attention = false;
        for (calls[i..], i..) |c, j| {
            const pj = plan(c.layer.k, planN(c.layer));
            if (done[j] or c.layer.k2 != first.layer.k2 or c.layer.lanes != first.layer.lanes or pj.wk != pf.wk) continue;
            // Contiguous ranks of a cluster are all the splits of one column block.
            if (dense3.clusterSize(mode, c.layer.k2, pj.sk, pj.wk) != cluster) continue;
            done[j] = true;
            if (mode.v4) attention = attention or dense3.attentionProjection(c.layer.k, c.layer.n);
            const s = strides(c.layer);
            const n: usize = @intCast(a.n);
            a.l[n] = .{ .xh = c.xh, .ldx = @intCast(c.layer.k), .T = c.layer.words, .stride_k = s[0], .stride_nb = s[1], .svh = c.layer.svh, .y = c.y, .y_dtype = @backingInt(c.y_dtype), .ldy = c.ldy, .K = @intCast(c.layer.k), .N = @intCast(c.layer.n), .SK = @intCast(pj.sk), .counters = if (cluster == 0) c.counters else 0, .first = @intCast(blocks) };
            if (c.rot) |r| {
                a.l[n].rsuh = r.suh;
                a.l[n].rxh = r.xh;
                a.l[n].ldr = r.ldr;
                a.l[n].roff = @intCast(r.off);
            }
            if (c.rope) |r| {
                a.l[n].rcos = r.cos;
                a.l[n].rsin = r.sin;
                a.l[n].rpos = r.pos;
                a.l[n].rhd = @intCast(r.hd);
                a.l[n].rrd = @intCast(r.rd);
            }
            if (pj.sk > 1 and cluster == 0) {
                a.l[n].Z = z + zoff * 4;
                zoff += @as(u64, pj.sk) * m * c.layer.n;
                any_z = true;
            }
            blocks += (c.layer.n / 128) * pj.sk;
            a.n += 1;
        }
        a.discard = @intFromBool(discard and any_z);
        const w: usize = @intFromBool(pf.wk == 8);
        const v = dense3.variant(mode, first.layer.lanes, first.layer.k2, variant_rows);
        const cf = dense3.clusterVariant(mode, first.layer.lanes, variant_rows);
        // A clustered grid numbers split peers consecutively. Keep its
        // reduction and shared layout separate from the V4 bands. SK=1
        // Q_B can still use V4 when other groups in this round cluster.
        const small_shape = if (pf.wk == 8) a.n == 1 and first.layer.k == 1280 and first.layer.n == 16384 else attention;
        const band = if (cluster == 0 and small_shape) dense3.smallBand(mode, first.layer.lanes, first.layer.k2, m, copy_exact) else null;
        const f = (if (cluster != 0)
            k.dense.?.clustered[@backingInt(cf)][first.layer.k2]
        else if (band) |b|
            k.dense.?.small[b][first.layer.k2][w]
        else if (v) |kind|
            (k.dense orelse return error.MissingKernel).project[@backingInt(kind)][first.layer.k2][w]
        else
            k.glinear[first.layer.k2][codebook_mul1][w]) orelse return error.MissingKernel;
        var args: cuda.Args = .{};
        args.add(a);
        const cluster_rows = if (cluster == 0) 0 else @min(m, @as(usize, if (cf == .lanes2c or cf == .strips2c) 32 else 16));
        const folded = band == 2 and pf.wk == 8;
        const physical: u32 = if (folded) 4 else pf.wk;
        const carry_rows = if (folded) m else cluster_rows;
        const smem: u32 = @intCast((physical * @min(m, 8) + carry_rows) * 128 * 4);
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(blocks) }, .block = .{ .x = physical * 32 }, .shared = smem, .cluster = if (cluster != 0) .{ .x = cluster } else null, .pdl = pdl }, stream, &args);
    }
}

/// Floats of Z a group needs at m rows (every split layer's SK * M * N).
pub fn zFloats(layers: []const weights.Linear, m: usize) usize {
    var n: usize = 0;
    for (layers) |l| {
        const p = plan(l.k, planN(l));
        if (p.sk > 1) n += p.sk * m * l.n;
    }
    return n;
}

test "plans as linear.py makes them" {
    // narrow layers take K splits to fill the SMs; wide ones 8 warps; the K tile count bounds both
    try std.testing.expectEqual(@as(u32, 8), plan(1280, 32768).wk);
    try std.testing.expectEqual(@as(u32, 1), plan(1280, 32768).sk);
    const q = plan(5120, 1280);
    try std.testing.expectEqual(@as(u32, 4), q.wk);
    try std.testing.expect(q.sk > 1 and (5120 / 16) % (q.sk * q.wk) == 0);
    try std.testing.expectEqualDeep([3]u32{ 7, 2, 8 }, template3("ILi7ELi2ELi8EEEvNS_5GArgsE").?);
}

test "plans and strides equal every recorded glinear layer of the served build" {
    // (K, N, SK, WK, K2, stride_k, stride_nb) of each distinct layer the recording's glinear calls passed
    const seen = [_][7]u32{
        .{ 512, 128, 1, 4, 16, 512, 16384 },    .{ 1280, 4096, 2, 4, 10, 320, 25600 },   .{ 1280, 16384, 1, 8, 8, 256, 20480 },
        .{ 1280, 16384, 1, 8, 10, 320, 25600 }, .{ 3072, 25600, 1, 8, 8, 256, 49152 },   .{ 3072, 25600, 1, 8, 10, 320, 61440 },
        .{ 4096, 1024, 8, 4, 8, 256, 65536 },   .{ 4096, 1024, 8, 4, 10, 320, 81920 },   .{ 4096, 5120, 8, 4, 8, 256, 65536 },
        .{ 4096, 5120, 8, 4, 10, 320, 81920 },  .{ 5120, 512, 8, 4, 8, 256, 81920 },     .{ 5120, 512, 8, 4, 10, 320, 102400 },
        .{ 5120, 512, 8, 4, 12, 384, 122880 },  .{ 5120, 1280, 8, 4, 8, 256, 81920 },    .{ 5120, 1280, 8, 4, 10, 320, 102400 },
        .{ 5120, 1280, 8, 4, 12, 384, 122880 }, .{ 5120, 64640, 1, 8, 12, 384, 122880 }, .{ 15360, 5120, 8, 4, 8, 256, 245760 },
    };
    for (seen) |r| {
        const p = plan(r[0], r[1]);
        try std.testing.expectEqual(r[2], p.sk);
        try std.testing.expectEqual(r[3], p.wk);
        const s = strides(.{ .words = 0, .suh = 0, .svh = 0, .k = r[0], .n = r[1], .k2 = r[4] });
        try std.testing.expectEqual(@as(i64, r[5]), s[0]);
        try std.testing.expectEqual(@as(i64, r[6]), s[1]);
    }
}

test "a 2D node's column part keeps its TP2 slice's plan" {
    // wq_b of a pair: 8,192 of the rank's 16,384 columns, planned as the 16,384 the TP2 rank launches
    const part: weights.Linear = .{ .words = 0, .suh = 0, .svh = 0, .k = 1024, .n = 8192, .k2 = 2, .plan_n = 16384 };
    try std.testing.expectEqual(plan(1024, 16384), plan(part.k, planN(part)));
    const whole: weights.Linear = .{ .words = 0, .suh = 0, .svh = 0, .k = 1024, .n = 16384, .k2 = 2 };
    try std.testing.expectEqual(plan(1024, 16384), plan(whole.k, planN(whole)));
}

test "grouped split-K dispatch passes the cluster and PDL to cuLaunchKernelEx" {
    const Seen = struct {
        var n: usize = 0;
        var calls: [3]struct { grid: u32, block: u32, shared: u32, cluster: u32, pdl: bool, f: cuda.abi.Function, args: GArgs } = undefined;

        fn launch(cfg: *const cuda.abi.LaunchConfig, f: cuda.abi.Function, params: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) c_int {
            var cluster: u32 = 0;
            var pdl = false;
            for (cfg.attrs.?[0..cfg.num_attrs]) |attr| switch (attr.id) {
                .cluster_dimension => {
                    if (attr.value.cluster_dim.y != 1 or attr.value.cluster_dim.z != 1) unreachable;
                    cluster = attr.value.cluster_dim.x;
                },
                .programmatic_stream_serialization => pdl = attr.value.int == 1,
                else => unreachable,
            };
            calls[n] = .{ .grid = cfg.grid_x, .block = cfg.block_x, .shared = cfg.shared_bytes, .cluster = cluster, .pdl = pdl, .f = f, .args = @as(*const GArgs, @ptrCast(@alignCast(params.?[0].?))).* };
            n += 1;
            return 0;
        }
    };
    var d: cuda.Driver = undefined;
    d.api.cuLaunchKernelEx = Seen.launch;
    const clustered: cuda.Function = .{ .d = &d, .handle = @ptrFromInt(1) };
    const plain: cuda.Function = .{ .d = &d, .handle = @ptrFromInt(2) };
    var dk: dense3.Kernels = .{ .module = undefined, .mode = .{ .cluster = true, .lin2 = true } };
    dk.clustered[@backingInt(dense3.ClusterVariant.strips2c)][10] = clustered;
    dk.project[@backingInt(dense3.Variant.strips2)][10][0] = plain;
    const k: Kernels = .{ .module = undefined, .dense = &dk, .rot_many = undefined };
    var calls: [4]Call = undefined;
    for (&calls, [_]u32{ 5120, 1280, 512, 5120 }, [_]u32{ 1280, 4096, 128, 512 }) |*c, K, N| {
        c.* = .{ .layer = .{ .k = K, .n = N, .k2 = 10, .words = 1, .suh = 2, .svh = 3 }, .x = 4, .xh = 5, .y = 6, .ldx = K, .ldy = N, .x_dtype = .bf16, .y_dtype = .f32, .counters = 7 };
    }
    Seen.n = 0;
    try glinear(&k, .{ .d = &d, .handle = null }, &calls, 20, 42, true, true);
    try std.testing.expectEqual(3, Seen.n);
    for (Seen.calls, [_]u32{ 8, 2, 0 }, [_]u32{ 112, 64, 1 }) |got, cluster, grid| {
        try std.testing.expectEqual(cluster, got.cluster);
        try std.testing.expectEqual(grid, got.grid);
        try std.testing.expectEqual(128, got.block);
        try std.testing.expectEqual(@as(u32, if (cluster != 0) (32 + 20) * 512 else 32 * 512), got.shared);
        try std.testing.expect(got.pdl);
        try std.testing.expectEqual(if (cluster != 0) clustered.handle else plain.handle, got.f);
        try std.testing.expectEqual(0, got.args.discard);
        for (got.args.l[0..@intCast(got.args.n)]) |l| {
            try std.testing.expectEqual(0, l.Z);
            if (cluster != 0) {
                try std.testing.expectEqual(0, l.counters);
                try std.testing.expectEqual(cluster, @as(u32, @intCast(l.SK)));
                try std.testing.expectEqual(0, @mod(l.first, l.SK));
            }
        }
    }
    try std.testing.expectEqual(2, Seen.calls[0].args.n);
    try std.testing.expectEqual(80, Seen.calls[0].args.l[1].first);
}

test "24-row Q_B folds eight ordered K stripes and four WO_A views stay grouped" {
    const Seen = struct {
        var count: usize = 0;
        var cfg: cuda.abi.LaunchConfig = undefined;
        var function: cuda.abi.Function = undefined;
        var args: GArgs = undefined;
        var cluster: u32 = 0;
        fn launch(c: *const cuda.abi.LaunchConfig, f: cuda.abi.Function, params: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) c_int {
            count += 1;
            cfg = c.*;
            cluster = 0;
            var pdl = false;
            for (c.attrs.?[0..c.num_attrs]) |attr| switch (attr.id) {
                .programmatic_stream_serialization => pdl = attr.value.int == 1,
                .cluster_dimension => cluster = attr.value.cluster_dim.x,
                else => unreachable,
            };
            if (!pdl) unreachable;
            function = f;
            args = @as(*const GArgs, @ptrCast(@alignCast(params.?[0].?))).*;
            return 0;
        }
    };
    var d: cuda.Driver = undefined;
    d.api.cuLaunchKernelEx = Seen.launch;
    const small: cuda.Function = .{ .d = &d, .handle = @ptrFromInt(1) };
    const legacy: cuda.Function = .{ .d = &d, .handle = @ptrFromInt(2) };
    var dk: dense3.Kernels = .{ .module = undefined, .mode = .{ .lanes = true, .lin2 = true, .v4 = true } };
    dk.small[2][10] = .{ small, small };
    dk.project[@backingInt(dense3.Variant.lanes2)][10][1] = legacy;
    const k: Kernels = .{ .module = undefined, .dense = &dk, .rot_many = undefined };
    const stream: cuda.Stream = .{ .d = &d, .handle = null };
    const qb: Call = .{ .layer = .{ .k = 1280, .n = 16384, .k2 = 10, .lanes = true, .words = 1, .suh = 2, .svh = 3 }, .x = 0, .xh = 5, .y = 6, .ldx = 1280, .ldy = 16384, .x_dtype = .bf16, .y_dtype = .bf16, .counters = 7 };
    Seen.count = 0;
    try glinear(&k, stream, &.{qb}, 24, 42, true, true);
    try std.testing.expectEqual(small.handle, Seen.function);
    try std.testing.expectEqual(128, Seen.cfg.grid_x);
    try std.testing.expectEqual(128, Seen.cfg.block_x);
    try std.testing.expectEqual((32 + 24) * 512, Seen.cfg.shared_bytes);
    try std.testing.expectEqual(1, Seen.args.l[0].SK);
    try std.testing.expectEqual(0, Seen.args.l[0].Z);
    // The Q_B specialization has a single layer. Mixed wide groups use the generic entry point.
    try glinear(&k, stream, &.{ qb, qb }, 24, 42, true, true);
    try std.testing.expectEqual(legacy.handle, Seen.function);
    try std.testing.expectEqual(256, Seen.cfg.block_x);
    var wo = qb;
    wo.layer.k = 4096;
    wo.layer.n = 1024;
    try glinear(&k, stream, &@as([4]Call, @splat(wo)), 24, 4096, true, true);
    try std.testing.expectEqual(3, Seen.count);
    try std.testing.expectEqual(4, Seen.args.n);
    try std.testing.expectEqual(256, Seen.cfg.grid_x);
    try std.testing.expectEqual(128, Seen.cfg.block_x);
    try std.testing.expectEqual(32 * 512, Seen.cfg.shared_bytes);
    try std.testing.expectEqual(3 * 64, Seen.args.l[3].first);
    try std.testing.expectEqual(4096 + 3 * 8 * 24 * 1024 * 4, Seen.args.l[3].Z);

    // Cover every band boundary under both launch policies. The loader
    // supplies these same slots for the ordinary and EF symbols.
    const clustered: cuda.Function = .{ .d = &d, .handle = @ptrFromInt(3) };
    for (0..3) |b| dk.small[b][10] = @splat(.{ .d = &d, .handle = @ptrFromInt(4 + b) });
    dk.clustered[@backingInt(dense3.ClusterVariant.lanesc)][10] = clustered;
    dk.clustered[@backingInt(dense3.ClusterVariant.lanes2c)][10] = clustered;
    dk.project[@backingInt(dense3.Variant.lanes)][10][1] = legacy;
    for ([_]bool{ false, true }) |cluster| {
        dk.mode.cluster = cluster;
        for (1..25) |rows| {
            const b = (rows - 1) / 8;
            const physical: usize = if (rows > 16) 4 else 8;
            try glinear(&k, stream, &.{qb}, rows, 42, true, true);
            try std.testing.expectEqual(dk.small[b][10][1].?.handle, Seen.function);
            try std.testing.expectEqual(0, Seen.cluster);
            try std.testing.expectEqual(physical * 32, Seen.cfg.block_x);
            try std.testing.expectEqual((physical * @min(8, rows) + (if (rows > 16) rows else 0)) * 512, Seen.cfg.shared_bytes);
            try glinearRows(&k, stream, &.{qb}, rows, 42, true, true, true);
            try std.testing.expectEqual(legacy.handle, Seen.function);
            try std.testing.expectEqual(256, Seen.cfg.block_x);
            try glinear(&k, stream, &.{wo}, rows, 4096, true, true);
            try std.testing.expectEqual(if (cluster) clustered.handle else dk.small[b][10][0].?.handle, Seen.function);
            try std.testing.expectEqual(@as(u32, if (cluster) 8 else 0), Seen.cluster);
            const red_rows: usize = @min(8, rows);
            try std.testing.expectEqual((4 * red_rows + (if (cluster) rows else 0)) * 512, Seen.cfg.shared_bytes);
            try std.testing.expectEqual(@as(u64, if (cluster) 0 else 4096), Seen.args.l[0].Z);
            try std.testing.expectEqual(@intFromBool(!cluster), Seen.args.discard);
        }
    }
}
