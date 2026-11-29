//! CUDA driver launch ABI for the DFly2 kernel modules (no host CUDA SDK linkage).
const std = @import("std");
const cuda = @import("cuda");

pub const Packed = struct { gu_codes: u64, gu_scales: u64, down_codes: u64, down_scales: u64 };

pub fn run(f: cuda.Function, stream: cuda.Stream, x: usize, y: usize, threads: u32, shared: usize, params: anytype) !void {
    var args: cuda.Args = .{};
    inline for (params) |arg| args.add(arg);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(x), .y = @intCast(y) }, .block = .{ .x = threads }, .shared = @intCast(shared) }, stream, &args);
}

pub const Kernels = struct {
    moe: cuda.Module,
    attention: cuda.Module,
    gu: cuda.Function,
    down: cuda.Function,
    group_pairs: cuda.Function,
    grouped_gu: cuda.Function,
    grouped_down: cuda.Function,
    moe_reduce: cuda.Function,
    linear_fn: cuda.Function,
    reduce: cuda.Function,
    gated: cuda.Function,
    route: cuda.Function,
    fuse: cuda.Function,
    top1: cuda.Function,

    pub fn load(driver: *const cuda.Driver, moe_image: []const u8, attention_image: []const u8) !Kernels {
        var moe = try cuda.Module.load(driver, moe_image);
        errdefer moe.unload();
        var attn = try cuda.Module.load(driver, attention_image);
        errdefer attn.unload();
        return .{
            .moe = moe,
            .attention = attn,
            .gu = try moe.function("tf_mxfp4_moe_gate_up_kernel"),
            .down = try moe.function("tf_mxfp4_moe_down_kernel"),
            .group_pairs = try moe.function("tf_mxfp4_group_pairs_kernel"),
            .grouped_gu = try moe.function("tf_mxfp4_moe_grouped_gate_up_kernel"),
            .grouped_down = try moe.function("tf_mxfp4_moe_grouped_down_kernel"),
            .moe_reduce = try moe.function("tf_mxfp4_moe_reduce_kernel"),
            .linear_fn = try moe.function("tf_mxfp4_linear_kernel"),
            .reduce = try attn.function("tf_dfly_reduce_with_block_kernel"),
            .gated = try attn.function("tf_dfly_gated_block_attn_kernel"),
            .route = try attn.function("tf_dfly_route_kernel"),
            .fuse = try attn.function("tf_dfly_mtp_slot0_kernel"),
            .top1 = try attn.function("tf_dfly_argmax_lse_kernel"),
        };
    }

    pub fn unload(k: *Kernels) void {
        k.attention.unload();
        k.moe.unload();
    }

    pub fn experts(k: *const Kernels, s: cuda.Stream, w: Packed, rows: usize, x: u64, pick: u64, route: u64, topk: u32, stride: u32, act: u64, shared: u64, out: u64) !void {
        const d: u32 = 5120;
        const inter: u32 = 1152;
        if (topk == 0 or topk > stride) return error.BadMXFP4Shape;
        try run(k.gu, s, inter / 8, rows * topk, 256, 68 * (d / 32), .{ x, w.gu_codes, w.gu_scales, pick, act, d, inter, topk, stride });
        try run(k.down, s, d / 8, rows, 256, 68 * (inter / 32), .{ act, w.down_codes, w.down_scales, pick, route, shared, out, d, inter, topk, stride, @as(i32, 1) });
    }

    pub fn expertsGrouped(k: *const Kernels, s: cuda.Stream, w: Packed, rows: usize, x: u64, pick: u64, route: u64, topk: u32, stride: u32, act: u64, work: u64, partial: u64, shared: u64, out: u64) !void {
        const d: u32 = 5120;
        const inter: u32 = 1152;
        const pairs: usize = rows * topk;
        if (topk == 0 or topk > stride or pairs == 0 or pairs > 96 * 6) return error.BadMXFP4Shape;
        try run(k.group_pairs, s, 1, 1, 256, 0, .{ pick, work, @as(i32, @intCast(rows)), @as(i32, @intCast(topk)), @as(i32, @intCast(stride)) });
        try run(k.grouped_gu, s, (inter + 31) / 32, pairs, 512, 4 * 68 * (d / 32), .{ x, w.gu_codes, w.gu_scales, work, act, @as(i32, d), @as(i32, inter), @as(i32, @intCast(topk)) });
        try run(k.grouped_down, s, (d + 31) / 32, pairs, 256, 4 * 68 * (inter / 32), .{ act, w.down_codes, w.down_scales, work, partial, @as(i32, d), @as(i32, inter) });
        try run(k.moe_reduce, s, (d + 255) / 256, rows, 256, 0, .{ partial, route, shared, out, @as(i32, d), @as(i32, @intCast(topk)), @as(i32, @intCast(stride)), @as(i32, 1) });
    }

    pub fn linear(k: *const Kernels, s: cuda.Stream, x: u64, codes: u64, scales: u64, out: u64, rows: usize, width: u32, n: u32, fp32: bool) !void {
        if (width == 0 or width % 32 != 0 or n == 0 or rows == 0 or rows > 32) return error.BadMXFP4Shape;
        try run(k.linear_fn, s, (n + 7) / 8, rows, 256, 68 * (width / 32), .{ x, codes, scales, out, width, n, @as(i32, @intFromBool(fp32)) });
    }
};
