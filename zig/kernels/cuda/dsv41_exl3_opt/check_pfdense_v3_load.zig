// Exercise the production Zig loader against a fatbin for the local GPU.
const std = @import("std");
const cuda = @import("cuda");
const prefill = @import("prefill");

fn enabled(name: [:0]const u8) bool {
    return std.mem.eql(u8, std.mem.span(std.c.getenv(name) orelse "0"), "1");
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const argv = try init.minimal.args.toSlice(arena);
    if (argv.len != 2) return error.ExpectedImagePath;
    const image = try std.Io.Dir.cwd().readFileAllocOptions(init.io, argv[1], arena, .limited(1 << 26), .@"16", null);
    var d = try cuda.Driver.open();
    defer d.close();
    var ctx = try cuda.Context.init(&d, 0);
    defer ctx.deinit();
    // loadFused borrows the base module's driver. This probe needs no weights or rot_in launch.
    var k: prefill.Kernels = .{ .module = try cuda.Module.load(&d, image), .rot_in = undefined };
    defer k.unload();
    try k.loadFused(image, true);
    const topk = enabled("TF_DS_PREFILL_TOPK");
    const v3 = enabled("TF_DS_PFDENSE_V3");
    if (k.fused == null or k.fused_lanes == null or (k.v3 != null) != v3 or (k.prefill_topk != null) != topk)
        return error.WrongSelection;
    std.debug.print("V3={d} TopK={d} verified\n", .{ @intFromBool(v3), @intFromBool(topk) });
}
