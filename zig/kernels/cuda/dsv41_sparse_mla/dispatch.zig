// Device integration check of the public Zig dispatcher and the external fatbin ABI.
// Non-matching launches go to Tri's existing recorder on an sm_75 host.
const std = @import("std");
const cuda = @import("cuda");
const ds = @import("ds");
const Buffer = cuda.DeviceBuffer;

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const path = std.c.getenv("TF_DS_SPARSE_MLA_FATBIN") orelse return error.MissingTestFatbin;
    const image = try std.Io.Dir.cwd().readFileAllocOptions(init.io, std.mem.span(path), gpa, .limited(1 << 26), .@"16", null);
    defer gpa.free(image);
    var d = try cuda.Driver.open();
    defer d.close();
    var ctx = try cuda.Context.init(&d, 0);
    defer ctx.deinit();
    var stream = try cuda.Stream.init(&d, true);
    defer stream.deinit();
    var module = try ds.tri_attn.Prefill.load(&d, image, 16);
    defer module.module.unload();

    const v2 = std.mem.eql(u8, std.mem.span(std.c.getenv("TF_DS_SPARSE_MLA_V2") orelse "0"), "1");
    const h32 = std.mem.eql(u8, std.mem.span(std.c.getenv("TF_DS_SPARSE_MLA_H32") orelse "0"), "1");
    const symbol = try module.module.function(if (v2) "dsv41_sparse_mla_pf_v2" else if (h32) "dsv41_sparse_mla_pf_h32" else "dsv41_sparse_mla_pf");
    try std.testing.expectEqual(symbol.handle, module.function.handle);

    const rows = 256;
    const width = 32 * 512;
    var q = try Buffer.alloc(&d, rows * width * 2);
    defer q.free();
    try q.fill8(0, null);
    var out = try Buffer.alloc(&d, q.len);
    defer out.free();
    try out.fill8(0xff, null);
    var win = try Buffer.alloc(&d, rows * 512 * 2);
    defer win.free();
    try win.fill32(0x3f803f80, null); // all ones in BF16
    var sink = try Buffer.alloc(&d, 32 * 4);
    defer sink.free();
    try sink.fill8(0, null);
    var pos: [rows]i64 = undefined;
    for (&pos, 0..) |*x, r| x.* = @intCast(r);
    var positions = try Buffer.fromHost(&d, std.mem.asBytes(&pos));
    defer positions.free();
    var idx = try Buffer.alloc(&d, rows * 512 * 8);
    defer idx.free();
    try idx.fill8(0xff, null);

    var log: ds.tri.Log = .{ .gpa = gpa };
    defer log.deinit();
    const t: ds.tri.Tri = .{ .stream = stream, .log = &log, .pdl = false };
    const base: ds.tri_attn.Attn = .{
        .q = q.ptr,
        .out = out.ptr,
        .rows = rows,
        .h = 32,
        .hd = 512,
        .sink = sink.ptr,
        .wsrc = win.ptr,
        .wsrc_rows = rows,
        .wlo = positions.ptr,
        .ring = false,
        .idx = idx.ptr,
        .n_idx = 512,
        .pos = positions.ptr,
        .scale = @bitCast(@as(u32, 0x3d3504f3)),
        .window = 128,
        .comp = .{ .fp4 = .{ .codes = 0, .scales = 0 } }, // all picks masked
    };
    try ds.tri_attn.sparseAttn(t, base);
    try std.testing.expectEqualStrings("_sparse_attn_part", log.items.items[0].name);

    var a = base;
    a.native_prefill = module.function;
    a.native_prefill_grid_y = module.grid_y;
    a.native_prefill_block_x = module.block_x;
    a.native_prefill_shared = module.shared;
    for ([_]usize{ 1, 4, 16, 17, 255 }) |n| {
        a.rows = n;
        const before = log.items.items.len;
        try ds.tri_attn.sparseAttn(t, a);
        try std.testing.expectEqualStrings("_sparse_attn_part", log.items.items[before].name);
        try std.testing.expectEqual(before + @as(usize, if (n <= 16) 2 else 1), log.items.items.len);
    }
    const before = log.items.items.len;
    a.rows = rows;
    try ds.tri_attn.sparseAttn(t, a);
    try stream.synchronize();
    try std.testing.expectEqual(before, log.items.items.len);
    const got = try gpa.alloc(u16, rows * width);
    defer gpa.free(got);
    try out.download(0, std.mem.sliceAsBytes(got));
    for (0..rows) |r| {
        const n: f32 = @floatFromInt(@min(r + 1, 128));
        const bits: u32 = @bitCast(n / (n + 1));
        const want: u16 = @truncate((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
        for (got[r * width ..][0..width]) |value| if (value != want) return error.NativeOutputMismatch;
    }
    std.debug.print("Zig dispatch: 6 AOT fallback cases, {d} native BF16 outputs bit-exact\n", .{got.len});
}
