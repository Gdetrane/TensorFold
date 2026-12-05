//! Exercise the model's real loader and launch geometry on a local GPU.
//! Select one of the three sm_75 images through its version switch.
const std = @import("std");
const cuda = @import("cuda");
const mhc = @import("mhc");

fn enabled(comptime flag: [:0]const u8) bool {
    return std.mem.eql(u8, std.mem.span(std.c.getenv(flag) orelse return false), "1");
}

test "mHC image selection and full-row prefill through Kernels.run" {
    const rows = 2049;
    const width = 5120;
    const v3b = enabled("TF_DS_MHC_PF_V3B");
    const v3 = enabled("TF_DS_MHC_PF_V3");
    const v2_image align(16) = @embedFile("pf_v2").*;
    const v3_image align(16) = @embedFile("pf_v3").*;
    const v3b_image align(16) = @embedFile("pf_v3b").*;
    var d = try cuda.Driver.open();
    defer d.close();
    var ctx = try cuda.Context.init(&d, 0);
    defer ctx.deinit();
    var stream = try cuda.Stream.init(&d, true);
    defer stream.deinit();
    var k = try mhc.Kernels.load(&d, if (v3b) &v3b_image else if (v3) &v3_image else &v2_image, .prefill);
    defer k.module.unload();
    try std.testing.expectEqual(v3b or v3, k.full_site != null);
    try std.testing.expectEqual(0, mhc.counterBytes(.prefill, rows));

    // The branch and projection weights are zero, the four streams and norm
    // weights are one, and each column of the previous mixing matrix sums to one.
    const sizes = .{
        .x = rows * 4 * width * 2,
        .xout = rows * 4 * width * 2,
        .g = 2 * rows * width * 4,
        .fn_w = 24 * 4 * width * 4,
        .scale = 3 * 4,
        .base = 24 * 4,
        .pre = rows * 4 * 4,
        .nw = width * 2,
        .out = rows * width * 2,
        .opre = rows * 4 * 4,
        .post = rows * 4 * 4,
        .comb = rows * 16 * 4,
        .part = rows * 40 * 32 * 4,
    };
    var a = std.mem.zeroInit(mhc.Args, .{ .rows = rows, .ts = width, .iters = 20, .eps = 1e-20, .hc_eps = 1e-6 });
    var buffers: std.ArrayList(cuda.DeviceBuffer) = .empty;
    defer {
        for (buffers.items) |*buf| buf.free();
        buffers.deinit(std.testing.allocator);
    }
    const fields = comptime std.meta.fieldNames(@TypeOf(sizes));
    try buffers.ensureTotalCapacity(std.testing.allocator, fields.len);
    inline for (fields) |name| {
        const buf = try cuda.DeviceBuffer.alloc(&d, @field(sizes, name));
        buffers.appendAssumeCapacity(buf);
        @field(a, name) = buf.ptr;
    }
    for (buffers.items) |buf|
        try d.check(d.api.cuMemsetD8Async(buf.ptr, 0, buf.len, stream.handle), "zero");
    try d.check(d.api.cuMemsetD32Async(a.x, 0x3f803f80, sizes.x / 4, stream.handle), "streams");
    try d.check(d.api.cuMemsetD32Async(a.pre, 0x3f800000, sizes.pre / 4, stream.handle), "pre");
    try d.check(d.api.cuMemsetD32Async(a.nw, 0x3f803f80, sizes.nw / 4, stream.handle), "norm");

    const result = try std.testing.allocator.alloc(u16, rows * width);
    defer std.testing.allocator.free(result);
    const gathered = a.g;
    for ([_]i32{ 257, 512, 1024, 2047, 2048, rows, rows }, [_]bool{ true, true, true, true, true, true, false }) |n, posted| {
        a.rows = n;
        a.g = if (posted) gathered else 0;
        const count: usize = @intCast(n);
        try d.check(d.api.cuMemsetD32Async(a.comb, 0x3e800000, count * 16, stream.handle), "mix");
        try d.check(d.api.cuMemsetD8Async(a.out, 0xff, count * width * 2, stream.handle), "sentinel");
        const before = cuda.launch.count;
        try k.run(stream, a);
        try stream.synchronize();
        try std.testing.expectEqual(@as(u64, if ((v3b or v3) and posted and n >= 2048) 1 else 2), cuda.launch.count - before);
        const got = result[0 .. count * width];
        try d.check(d.api.cuMemcpyDtoH_v2(got.ptr, a.out, got.len * 2), "result");
        for (got) |value| try std.testing.expectEqual(@as(u16, 0x3f80), value);
    }
}
