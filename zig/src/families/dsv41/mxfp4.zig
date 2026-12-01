//! CUDA driver launch ABI for the DFly2 kernel modules (no host CUDA SDK linkage).
const std = @import("std");
const cuda = @import("cuda");

pub const Packed = struct { gu_codes: u64, gu_scales: u64, down_codes: u64, down_scales: u64 };

pub fn run(f: cuda.Function, stream: cuda.Stream, x: usize, y: usize, threads: u32, shared: usize, params: anytype) !void {
    return runGrid(f, stream, .{ .x = @intCast(x), .y = @intCast(y) }, threads, shared, params);
}

fn runGrid(f: cuda.Function, stream: cuda.Stream, grid: cuda.launch.Dim3, threads: u32, shared: usize, params: anytype) !void {
    var args: cuda.Args = .{};
    inline for (params) |arg| args.add(arg);
    try cuda.launch.launch(f, .{ .grid = grid, .block = .{ .x = threads }, .shared = @intCast(shared) }, stream, &args);
}

pub const W8A16 = struct { qweight: u64, scale: u64, group_size: u32 };

pub const W8A16Kernels = struct {
    module: cuda.Module,
    linear: Entry,
    linear_add: Entry,
    wo_a: Entry,
    gate_up_silu: Entry,

    const Entry = struct {
        d: *const cuda.Driver,
        handle: cuda.abi.Function,
        wide: cuda.abi.Function = null,
        tc: cuda.abi.Function = null,

        fn optional(module: cuda.Module, comptime name: [:0]const u8) !cuda.abi.Function {
            var handle: cuda.abi.Function = null;
            const result = module.d.api.cuModuleGetFunction(&handle, module.handle, name);
            if (result == cuda.abi.error_not_found) return null;
            try module.d.check(result, name);
            return handle;
        }

        fn load(module: cuda.Module, comptime stem: []const u8) !Entry {
            const narrow = try module.function(stem ++ "_kernel");
            return .{
                .d = narrow.d,
                .handle = narrow.handle,
                .wide = try optional(module, stem ++ "_wide_kernel"),
                // The sm_75 image and older sidecars omit this entry.
                .tc = try optional(module, stem ++ "_tc_kernel"),
            };
        }

        pub fn occupancy(entry: Entry, threads: u32, shared: usize) !u32 {
            const narrow: cuda.Function = .{ .d = entry.d, .handle = entry.handle };
            return narrow.occupancy(threads, shared);
        }
    };

    pub fn load(driver: *const cuda.Driver, image: []const u8) !W8A16Kernels {
        var module = try cuda.Module.load(driver, image);
        errdefer module.unload();
        return .{
            .module = module,
            .linear = try Entry.load(module, "tf_w8a16_linear"),
            .linear_add = try Entry.load(module, "tf_w8a16_linear_add"),
            .wo_a = try Entry.load(module, "tf_w8a16_wo_a_strided"),
            .gate_up_silu = .{
                .d = driver,
                .handle = try Entry.optional(module, "tf_w8a16_gate_up_silu_kernel"),
                .wide = try Entry.optional(module, "tf_w8a16_gate_up_silu_wide_kernel"),
                .tc = try Entry.optional(module, "tf_w8a16_gate_up_silu_tc_kernel"),
            },
        };
    }

    /// Return false when the separate projections are needed for this image or layout.
    pub fn gateUpSilu(k: *const W8A16Kernels, s: cuda.Stream, x: u64, gate: W8A16, up: W8A16, gate_h: u64, up_h: u64, out: u64, rows: usize, width: usize, n: usize, bounded: bool) !bool {
        if (gate.group_size != up.group_size or width % 16 != 0 or (gate.qweight | up.qweight) % 16 != 0) return false;
        const projection = if (gate_h != 0) k.linear_add else k.linear;
        // Match project's reduction for the backbone. MMA and SIMT can round differently.
        const tc = rows >= 12 and gate.group_size == 128 and width % 128 == 0 and x % 16 == 0 and projection.tc != null;
        const entry = k.gate_up_silu;
        const handle = (if (tc) entry.tc else if (rows > 4) entry.wide else entry.handle) orelse return false;
        const m: usize = if (tc) 16 else if (rows > 4) 6 else 4;
        const cols: usize = if (tc) 32 else 8;
        try run(.{ .d = entry.d, .handle = handle }, s, (n + cols - 1) / cols, (rows + m - 1) / m, if (tc) 128 else 256, 0, .{
            x,                         gate.qweight,          gate.scale,               up.qweight,                          up.scale,                        gate_h, up_h, out,
            @as(i32, @intCast(width)), @as(i32, @intCast(n)), @as(i32, @intCast(rows)), @as(i32, @intCast(gate.group_size)), @as(i32, @intFromBool(bounded)),
        });
        return true;
    }

    pub fn project(k: *const W8A16Kernels, comptime op: enum { linear, linear_add, wo_a }, s: cuda.Stream, x: u64, w: W8A16, pre_h: u64, out: u64, rows: usize, width: usize, n: usize, out_f32: bool) !void {
        const entry = @field(k, @tagName(op));
        const Tile = struct { handle: cuda.abi.Function, m: usize, n: usize = 16, threads: u32 = 256, shared: usize = 0 };
        const tile: Tile = if (rows >= 12 and w.group_size == 128 and width % 128 == 0 and
            (x | w.qweight) % 16 == 0 and entry.tc != null)
        tc: {
            const m: usize = if (rows <= 16) 16 else 32;
            break :tc .{ .handle = entry.tc, .m = m, .n = 32, .threads = 128, .shared = m * 128 * 2 + 32 * 128 };
        } else if (rows > 4 and entry.wide != null)
            .{ .handle = entry.wide, .m = 12 }
        else
            .{ .handle = entry.handle, .m = 4 };
        const func: cuda.Function = .{ .d = entry.d, .handle = tile.handle };
        const grid: cuda.launch.Dim3 = .{ .x = @intCast((n + tile.n - 1) / tile.n), .y = @intCast((rows + tile.m - 1) / tile.m), .z = if (op == .wo_a) 4 else 1 };
        const pointers = .{ x, w.qweight, w.scale };
        const shape = .{ out, @as(i32, @intCast(width)), @as(i32, @intCast(n)), @as(i32, @intCast(rows)), @as(i32, @intCast(w.group_size)) };
        const format = .{@as(i32, @intFromBool(out_f32))};
        if (op == .linear_add) {
            try runGrid(func, s, grid, tile.threads, tile.shared, pointers ++ .{pre_h} ++ shape ++ .{@as(i32, @intCast(n))} ++ format);
        } else try runGrid(func, s, grid, tile.threads, tile.shared, pointers ++ shape ++ format);
    }
};

test "W8A16 project selects the matching row tile and group grid" {
    const Host = struct {
        const Params = ?[*]?*anyopaque;
        var launch_shape: [5]u32 = undefined;
        var entry: usize = undefined;

        fn launch(f: cuda.abi.Function, gx: u32, gy: u32, gz: u32, tx: u32, _: u32, _: u32, shared: u32, _: cuda.abi.Stream, _: Params, _: Params) callconv(.c) c_int {
            launch_shape = .{ gx, gy, gz, tx, shared };
            entry = @intFromPtr(f);
            return cuda.abi.success;
        }
    };
    var driver: cuda.Driver = undefined;
    driver.api.cuLaunchKernel = Host.launch;
    var kernels: W8A16Kernels = undefined;
    inline for (.{ "linear", "linear_add", "wo_a" }, 1..) |name, id|
        @field(kernels, name) = .{ .d = &driver, .handle = @ptrFromInt(id), .wide = @ptrFromInt(id + 3), .tc = @ptrFromInt(id + 6) };
    const s: cuda.Stream = .{ .d = &driver, .handle = null };
    const w: W8A16 = .{ .qweight = 32, .scale = 3, .group_size = 128 };
    for ([_]usize{ 1, 4, 5, 6, 12, 16, 17, 24, 32, 33 }) |rows| {
        inline for (.{ .linear, .linear_add, .wo_a }, 1..) |op, id| {
            try kernels.project(op, s, 16, w, 4, 5, rows, 640, 35, false);
            const tc = rows >= 12;
            try std.testing.expectEqual([5]u32{
                if (tc) 2 else 3,
                if (rows > 32) 2 else 1,
                if (op == .wo_a) 4 else 1,
                if (tc) 128 else 256,
                if (!tc) 0 else if (rows <= 16) 8192 else 12288,
            }, Host.launch_shape);
            try std.testing.expectEqual(id + @as(usize, if (tc) 6 else if (rows > 4) 3 else 0), Host.entry);
        }
    }
    const Fallback = struct { group: u32 = 128, width: usize = 640, x: u64 = 16, q: u64 = 32, missing_tc: bool = false };
    for ([_]Fallback{ .{ .group = 0 }, .{ .group = 32 }, .{ .width = 576 }, .{ .x = 18 }, .{ .q = 33 }, .{ .missing_tc = true } }) |case| {
        if (case.missing_tc) kernels.linear.tc = null;
        try kernels.project(.linear, s, case.x, .{ .qweight = case.q, .scale = 3, .group_size = case.group }, 4, 5, 24, case.width, 19, false);
        try std.testing.expectEqual([5]u32{ 2, 2, 1, 256, 0 }, Host.launch_shape);
        try std.testing.expectEqual(@as(usize, 4), Host.entry);
    }
    kernels.linear.wide = null;
    try kernels.project(.linear, s, 16, w, 4, 5, 24, 640, 19, false);
    try std.testing.expectEqual([5]u32{ 2, 6, 1, 256, 0 }, Host.launch_shape);
    try std.testing.expectEqual(@as(usize, 1), Host.entry);
}

pub const Kernels = struct {
    moe: cuda.Module,
    attention: cuda.Module,
    w8a16: ?W8A16Kernels,
    gu: cuda.Function,
    down: cuda.Function,
    group_pairs: cuda.Function,
    prepare: ?cuda.Function,
    grouped_gu: cuda.Function,
    grouped_down: cuda.Function,
    moe_reduce: cuda.Function,
    linear_fn: cuda.Function,
    reduce: cuda.Function,
    gated: cuda.Function,
    route: cuda.Function,
    fuse: cuda.Function,
    top1: cuda.Function,
    silu_mul_add: cuda.Function,
    dflash_norm: cuda.Function,
    correction_epilogue: cuda.Function,

    pub fn load(driver: *const cuda.Driver, moe_image: []const u8, attention_image: []const u8, w8_image: ?[]const u8) !Kernels {
        var moe = try cuda.Module.load(driver, moe_image);
        errdefer moe.unload();
        var attn = try cuda.Module.load(driver, attention_image);
        errdefer attn.unload();
        // The sidecar is installed independently of the engine. Its prepare
        // entry and cached gate projection were introduced together.
        var handle: cuda.abi.Function = null;
        const result = driver.api.cuModuleGetFunction(&handle, moe.handle, "tf_mxfp4_moe_prepare_kernel");
        if (result != cuda.abi.error_not_found) try driver.check(result, "tf_mxfp4_moe_prepare_kernel");
        const prepare: ?cuda.Function = if (result == cuda.abi.success) .{ .d = driver, .handle = handle } else null;
        return .{
            .moe = moe,
            .attention = attn,
            .gu = try moe.function("tf_mxfp4_moe_gate_up_kernel"),
            .down = try moe.function("tf_mxfp4_moe_down_kernel"),
            .group_pairs = try moe.function("tf_mxfp4_group_pairs_kernel"),
            .prepare = prepare,
            .grouped_gu = if (prepare != null) try moe.function("tf_mxfp4_moe_cached_gate_up_kernel") else try moe.function("tf_mxfp4_moe_grouped_gate_up_kernel"),
            .grouped_down = try moe.function("tf_mxfp4_moe_grouped_down_kernel"),
            .moe_reduce = try moe.function("tf_mxfp4_moe_reduce_kernel"),
            .linear_fn = try moe.function("tf_mxfp4_linear_kernel"),
            .reduce = try attn.function("tf_dfly_reduce_with_block_kernel"),
            .gated = try attn.function("tf_dfly_gated_block_attn_kernel"),
            .route = try attn.function("tf_dfly_route_kernel"),
            .fuse = try attn.function("tf_dfly_mtp_slot0_kernel"),
            .top1 = try attn.function("tf_dfly_argmax_lse_kernel"),
            .silu_mul_add = try attn.function("tf_dfly_silu_mul_add_kernel"),
            .correction_epilogue = try attn.function("tf_dfly_correction_epilogue_kernel"),
            .dflash_norm = try attn.function("tf_dfly_dflash_rmsnorm_kernel"),
            .w8a16 = if (w8_image) |image| try W8A16Kernels.load(driver, image) else null,
        };
    }

    pub fn unload(k: *Kernels) void {
        if (k.w8a16) |*w| w.module.unload();
        k.attention.unload();
        k.moe.unload();
    }

    /// DFlash rounds the unit vector to BF16 before applying the stored gain.
    pub fn dflashNorm(k: *const Kernels, s: cuda.Stream, x: u64, w: u64, out: u64, rows: usize, width: usize, ldx: usize, ldo: usize, eps: f32) !void {
        const lanes = @import("exact.zig").rmsLanes(width, rows);
        try run(k.dflash_norm, s, rows, 1, @intCast(lanes), 0, .{ x, w, out, @as(i32, @intCast(width)), @as(i32, @intCast(ldx)), @as(i32, @intCast(ldo)), eps, @as(i32, 0) });
    }

    /// Split GEMMs supply FP32 partials. Ordinary projections supply already-rounded BF16 rows.
    pub fn siluMul(k: *const Kernels, s: cuda.Stream, gate: u64, up: u64, gate_h: u64, up_h: u64, out: u64, rows: usize, width: usize, bounded: bool) !void {
        try run(k.silu_mul_add, s, (width + 255) / 256, rows, 256, 0, .{ gate, up, gate_h, up_h, out, @as(i32, @intCast(width)), @as(i32, @intFromBool(gate_h != 0)), @as(i32, @intFromBool(bounded)), @as(i32, 0) });
    }

    pub fn experts(k: *const Kernels, s: cuda.Stream, w: Packed, rows: usize, x: u64, pick: u64, route: u64, topk: u32, stride: u32, act: u64, shared: u64, out: u64) !void {
        const d: u32 = 5120;
        const inter: u32 = 1152;
        if (topk == 0 or topk > stride) return error.BadMXFP4Shape;
        try run(k.gu, s, inter / 8, rows * topk, 256, 68 * (d / 32), .{ x, w.gu_codes, w.gu_scales, pick, act, d, inter, topk, stride });
        try run(k.down, s, d / 8, rows, 256, 68 * (inter / 32), .{ act, w.down_codes, w.down_scales, pick, route, shared, out, d, inter, topk, stride, @as(i32, 1) });
    }

    pub fn expertsGrouped(k: *const Kernels, s: cuda.Stream, w: Packed, rows: usize, x: u64, pick: u64, route: u64, topk: u32, stride: u32, act: u64, work: u64, partial: u64, shared: u64, out: u64, shared_ready: ?cuda.Event) !void {
        const d: u32 = 5120;
        const inter: u32 = 1152;
        const pairs: usize = rows * topk;
        if (topk == 0 or topk > stride or pairs == 0 or pairs > 96 * 6) return error.BadMXFP4Shape;
        const routing = .{ pick, work, @as(i32, @intCast(rows)), @as(i32, @intCast(topk)), @as(i32, @intCast(stride)) };
        const weights = .{ w.gu_codes, w.gu_scales, work, act, @as(i32, d), @as(i32, inter), @as(i32, @intCast(topk)) };
        if (k.prepare) |prepare| {
            // A float-aligned partial subview has room to align the smaller BF16 copy.
            const transposed = std.mem.alignForward(u64, partial, 16);
            try run(prepare, s, 1 + (rows * (d / 8) + 255) / 256, 1, 256, 0, routing ++ .{ x, transposed, @as(i32, d) });
            try run(k.grouped_gu, s, inter / 4, @min(pairs, 8), 256, 0, .{transposed} ++ weights ++ .{@as(i32, @intCast(pairs))});
        } else {
            try run(k.group_pairs, s, 1, 1, 256, 0, routing);
            try run(k.grouped_gu, s, inter / 32, pairs, 256, 8192, .{x} ++ weights);
        }
        try run(k.grouped_down, s, (d + 31) / 32, pairs, 256, 4 * 64 * (inter / 32), .{ act, w.down_codes, w.down_scales, work, partial, @as(i32, d), @as(i32, inter) });
        if (shared_ready) |event| try s.wait(event);
        try run(k.moe_reduce, s, (d + 255) / 256, rows, 256, 0, .{ partial, route, shared, out, @as(i32, d), @as(i32, @intCast(topk)), @as(i32, @intCast(stride)), @as(i32, 1) });
    }

    pub fn linear(k: *const Kernels, s: cuda.Stream, x: u64, codes: u64, scales: u64, out: u64, rows: usize, width: u32, n: u32, fp32: bool) !void {
        if (width == 0 or width % 32 != 0 or n == 0 or rows == 0 or rows > 32) return error.BadMXFP4Shape;
        try run(k.linear_fn, s, (n + 7) / 8, rows, 256, 68 * (width / 32), .{ x, codes, scales, out, width, n, @as(i32, @intFromBool(fp32)) });
    }
};

test "fused epilogue bindings preserve strides, BF16 rounding modes and launch geometry" {
    const Host = struct {
        const Params = ?[*]?*anyopaque;
        var calls: usize = 0;
        fn arg(comptime T: type, params: Params, at: usize) T {
            return @as(*const T, @ptrCast(@alignCast(params.?[at].?))).*;
        }
        fn launch(f: cuda.abi.Function, gx: u32, gy: u32, _: u32, tx: u32, _: u32, _: u32, smem: u32, _: cuda.abi.Stream, args: Params, _: Params) callconv(.c) c_int {
            calls += 1;
            const norm = @intFromPtr(f) == 1;
            std.debug.assert(smem == 0 and gx == (if (norm) @as(u32, 4) else 10) and gy == (if (norm) @as(u32, 1) else 4));
            if (norm) {
                std.debug.assert(tx == 128 and arg(i32, args, 3) == 5120 and arg(i32, args, 4) == 30720 and arg(i32, args, 5) == 10240);
                std.debug.assert(arg(f32, args, 6) == 1e-20 and arg(i32, args, 7) == 0);
            } else {
                std.debug.assert(tx == 256 and arg(i32, args, 5) == 2560 and arg(i32, args, 6) == 1);
                std.debug.assert(arg(i32, args, 7) == 0 and arg(i32, args, 8) == 0);
            }
            for (0..@as(usize, if (norm) 3 else 5)) |i| std.debug.assert(arg(u64, args, i) == i + 10);
            return cuda.abi.success;
        }
    };
    var driver: cuda.Driver = undefined;
    driver.api.cuLaunchKernel = Host.launch;
    var k: Kernels = undefined;
    k.dflash_norm = .{ .d = &driver, .handle = @ptrFromInt(1) };
    k.silu_mul_add = .{ .d = &driver, .handle = @ptrFromInt(2) };
    const s: cuda.Stream = .{ .d = &driver, .handle = null };
    Host.calls = 0;
    try k.dflashNorm(s, 10, 11, 12, 4, 5120, 30720, 10240, 1e-20);
    try k.siluMul(s, 10, 11, 12, 13, 14, 4, 2560, false);
    try std.testing.expectEqual(2, Host.calls);
}

test "grouped MoE selects the sidecar ABI and reuses float-aligned partials" {
    const Host = struct {
        const Params = ?[*]?*anyopaque;
        var calls: usize = 0;
        var cached: bool = false;
        fn launch(f: cuda.abi.Function, gx: u32, gy: u32, _: u32, tx: u32, _: u32, _: u32, smem: u32, _: cuda.abi.Stream, params: Params, _: Params) callconv(.c) c_int {
            const id = @intFromPtr(f);
            const grid = [2]u32{ gx, gy };
            const expected: [2]u32 = switch (calls) {
                0 => if (cached) .{ 16, 1 } else .{ 1, 1 },
                1 => if (cached) .{ 288, 8 } else .{ 36, 18 },
                2 => .{ 160, 18 },
                else => .{ 20, 6 },
            };
            std.debug.assert(tx == 256 and std.meta.eql(grid, expected));
            std.debug.assert(id == (if (cached and calls == 0) 5 else calls + 1));
            std.debug.assert(smem == (if (calls == 2) @as(u32, 9216) else if (calls == 1 and !cached) @as(u32, 8192) else 0));
            if (id == 5 or calls > 0) {
                const index: usize = if (id == 5) 6 else if (calls == 2) 4 else 0;
                const ptr: *const u64 = @ptrCast(@alignCast(params.?[index].?));
                const want: u64 = if (id == 5 or (cached and calls == 1)) 0x1010 else if (calls == 1) 0x800 else 0x1004;
                std.debug.assert(ptr.* == want);
            }
            calls += 1;
            return cuda.abi.success;
        }
    };
    var driver: cuda.Driver = undefined;
    driver.api.cuLaunchKernel = Host.launch;
    var kernels: Kernels = undefined;
    inline for (.{ "group_pairs", "grouped_gu", "grouped_down", "moe_reduce" }, 1..) |name, id|
        @field(kernels, name) = .{ .d = &driver, .handle = @ptrFromInt(id) };
    const w: Packed = .{ .gu_codes = 0, .gu_scales = 0, .down_codes = 0, .down_scales = 0 };
    for ([_]bool{ false, true }) |cached| {
        Host.calls = 0;
        Host.cached = cached;
        kernels.prepare = if (cached) .{ .d = &driver, .handle = @ptrFromInt(5) } else null;
        try kernels.expertsGrouped(.{ .d = &driver, .handle = null }, w, 6, 0x800, 0, 0, 3, 4, 0, 0, 0x1004, 0, 0, null);
        try std.testing.expectEqual(@as(usize, 4), Host.calls);
    }
}
