//! Fused small-row router for the Flash target's BF16 activations and FP16 gates.
const cuda = @import("cuda");
const std = @import("std");

pub fn fits(hidden: usize, experts: usize, top_k: usize) bool {
    return hidden == 5120 and experts == 384 and top_k == 6;
}

pub const Args = extern struct {
    x: u64,
    w: u64,
    bias: u64,
    pick: u64,
    wts: u64,
    logits: u64,
    count: u64,
    rows: c_int,
    shared_id: c_int,
    scale: f32,
};

pub const Router = struct {
    module: cuda.Module,
    funcs: [5]cuda.Function,

    pub fn load(d: *const cuda.Driver, image: []const u8) !Router {
        var module = try cuda.Module.load(d, image);
        errdefer module.unload();
        var funcs: [5]cuda.Function = undefined;
        inline for (.{ "1", "2", "4", "8", "16" }, 0..) |tile, i|
            funcs[i] = try module.function("dsv41_router_r" ++ tile);
        return .{ .module = module, .funcs = funcs };
    }

    pub fn run(r: *const Router, stream: cuda.Stream, a: Args) !void {
        if (a.rows < 1 or a.rows > 16) return error.UnsupportedShape;
        const i = std.math.log2_int_ceil(u32, @intCast(a.rows));
        var args: cuda.Args = .{};
        args.add(a);
        try cuda.launch.launch(r.funcs[i], .{ .grid = .{ .x = 384 }, .block = .{ .x = 128 } }, stream, &args);
    }
};

comptime {
    std.debug.assert(@sizeOf(Args) == 72 and @offsetOf(Args, "rows") == 56);
}
