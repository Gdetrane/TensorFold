// Exercise the normal startup loader on a local GPU with the original and combined images.
const std = @import("std");
const cuda = @import("cuda");
const dense = @import("dense");

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const argv = try init.minimal.args.toSlice(a);
    if (argv.len != 2) return error.ExpectedImagePath;
    var d = try cuda.Driver.open();
    defer d.close();
    var ctx = try cuda.Context.init(&d, 0);
    defer ctx.deinit();
    var k = try dense.Kernels.open(&d, a, init.io, "", argv[1], .{ .lanes = true, .lin2 = true });
    defer k.module.unload();
    const enabled = try dense.flag(std.mem.span(std.c.getenv("TF_DS_DENSE_V4") orelse "0"));
    if ((k.agreement != 0) != enabled or k.mode.v4 != enabled) return error.WrongSelection;
    for (k.small) |band| {
        for ([_]usize{ 10, 12, 16 }) |width| {
            for (band[width]) |function| if ((function != null) != enabled) return error.WrongSelection;
        }
    }
    std.debug.print("V4={d} image agreement {x:0>16}\n", .{ @intFromBool(enabled), k.agreement });
}
