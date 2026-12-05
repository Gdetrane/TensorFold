// Exercise production engramApply, its mask, stream swap and collective arguments.
// The GEMM's BF16 output is preloaded. A local device copy stands in for each TP2 peer.
const std = @import("std");
const cuda = @import("cuda");
const ds = @import("dsv41");
const A = cuda.abi.Stream;
const C = cuda.nccl.Comm;
var driver: *const cuda.Driver = undefined;
var local: u64 = 0;
var peer: u64 = 0;
var gathered: u64 = 0;
var rank: usize = 0;
var count: usize = 0;
var calls: usize = 0;

fn gather(src: u64, dst: u64, n: usize, ty: cuda.nccl.DataType, _: C, stream: A) callconv(.c) c_int {
    if (src != local or dst != gathered or n != count or ty != .f32) return 1;
    calls += 1;
    for (0..2) |r| {
        if (driver.api.cuMemcpyDtoDAsync_v2(dst + r * n * 4, if (r == rank) local else peer, n * 4, stream) != 0) return 1;
    }
    return 0;
}

fn preloaded(_: ds.cublas.Handle, _: ds.cublas.Op, _: ds.cublas.Op, _: c_int, _: c_int, _: c_int, _: *const anyopaque, _: u64, _: c_int, _: c_int, _: u64, _: c_int, _: c_int, _: *const anyopaque, _: u64, _: c_int, _: c_int, _: c_int, _: c_int) callconv(.c) c_int {
    return 0;
}

fn image(a: std.mem.Allocator, io: std.Io, name: []const u8) ![]const u8 {
    return std.Io.Dir.cwd().readFileAllocOptions(io, name, a, .limited(1 << 26), .@"16", null);
}

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const argv = try init.minimal.args.toSlice(a);
    if (argv.len != 2) return error.ExpectedRows;
    const n = try std.fmt.parseInt(usize, argv[1], 10);
    if (n == 0 or n > 2048) return error.BadRows;
    const d = 5120;
    count = n * d * 5;
    const streams = n * d * 4;
    var drv = try cuda.Driver.open();
    defer drv.close();
    driver = &drv;
    var ctx = try cuda.Context.init(driver, 0);
    defer ctx.deinit();
    var s = try cuda.Stream.init(driver, true);
    defer s.deinit();
    var set = try cuda.aot.Set.load(a, init.io, driver, ctx.device, ".");
    defer set.deinit();
    var family = try cuda.Module.load(driver, try image(a, init.io, "ops75.fatbin"));
    defer family.unload();
    var pw = try cuda.Module.load(driver, try image(a, init.io, "pointwise75.fatbin"));
    defer pw.unload();
    var opt = try ds.engram.LocalGate.load(driver, try image(a, init.io, "candidate75.fatbin"));
    defer opt.module.unload();
    var ops: ds.ops.Ops = undefined;
    ops.add2_bf16 = try family.function("tf_ds_add2_bf16_kernel");
    ops.copy16 = try family.function("tf_ds_copy_rows16_kernel");
    ops.to_f32 = try pw.function("tf_bf16_to_f32_kernel");
    var comm: ds.comm.Comm = .{ .rank = 0, .world = 2, .comm = null, .lib = undefined };
    comm.lib.api.ncclAllGather = gather;
    var blas: ds.cublas.Blas = undefined;
    blas.handle = null;
    blas.api.cublasGemmEx = preloaded;
    var cfg: ds.Config = undefined;
    cfg.engram_layers = .{};
    cfg.engram_layers.items[0..2].* = .{ 1, 14 };
    cfg.engram_layers.len = 2;
    cfg.hc = 4;
    cfg.hidden = d;
    cfg.eps = 1e-20;
    var layers: [15]ds.weights.Layer = undefined;
    const weights: ds.weights.Weights = .{ .gpa = a, .layers = &layers };
    var engine: ds.prompt.Engine = undefined;
    engine.d = driver;
    engine.s = s;
    engine.t = .{ .set = &set, .stream = s, .pdl = false };
    engine.ops = &ops;
    engine.blas = &blas;
    engine.world = 2;
    engine.two = null;
    engine.c = &cfg;
    engine.w = &weights;
    engine.plain_rows = 0;
    engine.comm = &comm;
    var arena = try ds.prompt.Arena.init(driver, 1 << 20);
    defer arena.deinit();
    var ch: ds.prompt.Chunk = undefined;
    local = try arena.take(count * 4);
    peer = try arena.take(count * 4);
    gathered = try arena.take(count * 8);
    ch.ek = local;
    ch.ekg = gathered;
    ch.kv = try arena.take(count * 2);
    ch.eb = try arena.take(n * 2);
    ch.plain_tmp = try arena.take(count * 2);
    ch.n = n;
    ch.cap = n;
    ch.pending = false;
    const h = try arena.take(streams * 2);
    const alt = try arena.take(streams * 2);
    const qk = try arena.take(4 * d * 4);
    var tables: ds.engram_io.Tables = .{ .gpa = a };
    defer tables.close();
    for ([_]u32{ 1, 14 }) |li| {
        try tables.layers.put(a, li, .{ .rows = 1, .row_w = 1, .row_s = 1, .base_w = 0, .base_s = 0, .fd_w = -1, .fd_s = -1 });
        layers[li] = .{ .idx = @intCast(li), .ratio = 0, .engram_wkv = .{ .k = 1, .n = 5 * d, .k2 = 0, .words = 0, .suh = 0, .svh = 0, .plain = 1 }, .engram_qk = qk };
    }
    const ids = try a.alloc(i32, 2 * n);
    @memset(ids, 3);
    const hostrows = try a.alloc(u16, n);
    @memset(hostrows, 0);
    var eh: ds.prompt.EngramHost = undefined;
    eh.tables = &tables;
    eh.lo = 0;
    eh.hi = 1;
    eh.hasher.ngram = 2;
    eh.hasher.heads = 2;
    eh.lead_on = false;
    eh.ahead_rows = .{ hostrows, hostrows };
    eh.pf_opt = false;
    eh.io = null;
    const projection = try a.alloc(u16, count);
    const remote = try a.alloc(f32, count);
    const state = try a.alloc(u16, streams);
    const expect = try a.alloc(u16, streams);
    const result = try a.alloc(u16, streams);
    const scale = try a.alloc(f32, 4 * d);
    for (scale, 0..) |*x, i| x.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 73)) - 36)) / 19;
    try ds.prompt.upload(&engine, qk, scale.ptr, scale.len * 4);
    const mask_begin = n / 2 -| 3;
    const mask_len: usize = @min(7, n - mask_begin);
    var compared: u64 = 0;
    for (0..2) |chunk| for ([_]usize{ 1, 14 }) |li| {
        ch.start = chunk * n;
        const spans = [_]ds.prompt.Span{
            .{ .at = ch.start + mask_begin, .len = mask_len, .row = 0 },
            .{ .at = n - 1, .len = 2, .row = 0 },
        };
        ch.spans = &spans;
        for (state, 0..) |*x, i| x.* = ds.engram.bf16(@as(f32, @floatFromInt(@as(i32, @intCast((i * 13 + chunk + li) % 103)) - 51)) / 9);
        try ds.prompt.upload(&engine, h, state.ptr, streams * 2);
        for (0..2) |r| {
            rank = r;
            comm.rank = @intCast(r);
            for (projection, remote, 0..) |*p, *other, i| {
                const col = i % (5 * d);
                const row = i / (5 * d) % 29;
                var partial: [2]u16 = undefined;
                for (&partial, 0..) |*v, k| v.* = ds.engram.bf16(@as(f32, @floatFromInt(@as(i32, @intCast((row * (k + 1) + col + li + chunk * 17) % 191)) - 95)) / 13);
                p.* = partial[r];
                other.* = @bitCast(@as(u32, partial[1 - r]) << 16);
            }
            try ds.prompt.upload(&engine, ch.plain_tmp, projection.ptr, count * 2);
            try ds.prompt.upload(&engine, peer, remote.ptr, count * 4);
            var baseline_launches: u64 = 0;
            for ([_]bool{ false, true }) |enabled| {
                ch.h = h;
                ch.h_alt = alt;
                eh.local_gate = if (enabled) opt.function else null;
                eh.ahead_start = ch.start;
                eh.ahead_n = n;
                eh.ahead_ready = .{ true, true };
                try driver.check(driver.api.cuMemsetD8Async(alt, 0x55, streams * 2, s.handle), "poison output");
                const before = cuda.launch.count;
                const prev_gathers = calls;
                try ds.prompt.engramApply(&engine, &ch, &eh, li, ids);
                try s.synchronize();
                if (calls != prev_gathers + 1 or ch.h != alt or ch.h_alt != h) return error.DispatchMismatch;
                const launches = cuda.launch.count - before;
                if (!enabled) baseline_launches = launches else if (launches + @intFromBool(n >= 128) != baseline_launches) return error.UnexpectedLaunchCount;
                try driver.check(driver.api.cuMemcpyDtoH_v2(result.ptr, ch.h, streams * 2), "gated streams");
                if (!enabled and r == 0) {
                    @memcpy(expect, result);
                } else for (result, expect, 0..) |got, want, i| {
                    if (got != want) {
                        std.debug.print("chunk={d} layer={d} rank={d} local_opt={} index={d} got=0x{x} want=0x{x}\n", .{ chunk, li, r, enabled, i, got, want });
                        return error.GateMismatch;
                    }
                }
                const lo = mask_begin * d * 4;
                const len = mask_len * d * 4;
                if (!std.mem.eql(u16, result[lo..][0..len], state[lo..][0..len])) return error.MaskMismatch;
                const boundary = (if (chunk == 0) n - 1 else 0) * d * 4;
                if (!std.mem.eql(u16, result[boundary..][0 .. d * 4], state[boundary..][0 .. d * 4])) return error.ChunkBoundaryMask;
                if (enabled) compared += streams;
            }
        }
    };
    std.debug.print("M={d} gathers={d} compared={d} mask_rows={d} mismatches=0\n", .{ n, calls, compared, mask_len });
}
