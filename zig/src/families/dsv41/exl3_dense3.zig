//! Optional TP2 dense EXL3 kernels. The three projections use exl3_linear.GArgs unchanged.
const std = @import("std");
const cuda = @import("cuda");

pub const widths = [_]u32{ 4, 6, 8, 10, 12, 16 };
const strip_widths = [_]u32{ 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16 };
pub const Mode = struct { lanes: bool = false, lin2: bool = false };

pub fn flag(value: ?[]const u8) !bool {
    const v = value orelse return false;
    if (std.mem.eql(u8, v, "0")) return false;
    if (std.mem.eql(u8, v, "1")) return true;
    return error.BadDenseFlag;
}

/// Never change the served split or its summation order to fit the load groups.
pub fn canPack(k2: u32, kt: usize, splits: usize, warps: usize) bool {
    if (std.mem.indexOfScalar(u32, &widths, k2) == null) return false;
    const group: usize = if (k2 == 16) 1 else 2;
    return kt != 0 and kt % (splits * warps * group) == 0;
}

pub const Variant = enum { lanes, lanes2, strips2 };
pub fn variant(mode: Mode, lanes_layout: bool, k2: u32, m: usize) ?Variant {
    const two = mode.lin2 and m > 16 and m <= 32;
    if (lanes_layout) return if (two) .lanes2 else .lanes;
    if (two and std.mem.indexOfScalar(u32, &strip_widths, k2) != null) return .strips2;
    return null;
}

pub const Kernels = struct {
    module: cuda.Module,
    mode: Mode,
    project: [3][17][2]?cuda.Function = @splat(@splat(@splat(null))),
    unpack: [17]?cuda.Function = @splat(null),
    pack: [17]?cuda.Function = @splat(null),

    /// An explicit path wins. Otherwise use the kit first and allow a fatbin beside the executable.
    pub fn open(d: *const cuda.Driver, a: std.mem.Allocator, io: std.Io, kit: []const u8, override: ?[]const u8, mode: Mode) !Kernels {
        const filename = "dsv41_dense3.fatbin";
        const image = if (override) |path| try readImage(a, io, path) else image: {
            const path = try std.fs.path.join(a, &.{ kit, "cubins", filename });
            defer a.free(path);
            break :image readImage(a, io, path) catch |err| switch (err) {
                error.FileNotFound => blk: {
                    const dir = try std.process.executableDirPathAlloc(io, a);
                    defer a.free(dir);
                    const sibling = try std.fs.path.join(a, &.{ dir, filename });
                    defer a.free(sibling);
                    break :blk try readImage(a, io, sibling);
                },
                else => return err,
            };
        };
        defer a.free(image);
        return load(d, image, mode);
    }

    fn readImage(a: std.mem.Allocator, io: std.Io, path: []const u8) ![]align(16) u8 {
        return std.Io.Dir.cwd().readFileAllocOptions(io, path, a, .limited(1 << 28), .@"16", null);
    }

    pub fn load(d: *const cuda.Driver, image: []const u8, mode: Mode) !Kernels {
        const module = try cuda.Module.load(d, image);
        var k: Kernels = .{ .module = module, .mode = mode };
        errdefer k.module.unload();
        var name: [32]u8 = undefined;
        if (mode.lanes) {
            for (widths) |w| {
                k.pack[w] = try module.function(try std.fmt.bufPrintSentinel(&name, "pack_{d}", .{w}, 0));
                k.unpack[w] = try module.function(try std.fmt.bufPrintSentinel(&name, "unpack_{d}", .{w}, 0));
            }
        }
        for (strip_widths) |w| {
            for ([_]Variant{ .lanes, .lanes2, .strips2 }) |v| {
                const supported = std.mem.indexOfScalar(u32, &widths, w) != null;
                const active = switch (v) {
                    .lanes => mode.lanes and supported,
                    .lanes2 => mode.lanes and mode.lin2 and supported,
                    .strips2 => mode.lin2,
                };
                if (active) for ([_]u32{ 4, 8 }, 0..) |wk, i| {
                    k.project[@backingInt(v)][w][i] = try module.function(try std.fmt.bufPrintSentinel(&name, "{s}_{d}_{d}", .{ @tagName(v), w, wk }, 0));
                };
            }
        }
        return k;
    }

    /// Same default stream as cuMemcpyHtoD. One CTA per complete group, zero global scratch.
    pub fn packWords(k: *const Kernels, words: u64, bytes: usize, k2: u32) !void {
        const group_bytes: usize = 128 * k2 * @as(usize, if (k2 == 16) 1 else 2);
        var args: cuda.Args = .{};
        args.add(words);
        const stream: cuda.Stream = .{ .d = k.module.d, .handle = null };
        try cuda.launch.launch(k.pack[k2].?, .{ .grid = .{ .x = @intCast(@divExact(bytes, group_bytes)) }, .block = .{ .x = 128 } }, stream, &args);
        try stream.synchronize();
    }
};

test "dense flags, layouts, and two-tile boundaries" {
    const t = std.testing;
    try t.expect(!try flag(null) and !try flag("0") and try flag("1"));
    try t.expectError(error.BadDenseFlag, flag("yes"));
    try t.expect(canPack(12, 320, 8, 4));
    try t.expect(!canPack(12, 40, 2, 4));
    try t.expect(canPack(16, 40, 2, 4));
    try t.expect(!canPack(7, 320, 8, 4));
    const mode: Mode = .{ .lanes = true, .lin2 = true };
    for ([_]usize{ 1, 16, 33, 128 }) |m| {
        try t.expectEqual(Variant.lanes, variant(mode, true, 10, m).?);
        try t.expect(variant(mode, false, 10, m) == null);
    }
    for (17..33) |m| {
        try t.expectEqual(Variant.lanes2, variant(mode, true, 10, m).?);
        try t.expectEqual(Variant.strips2, variant(.{ .lin2 = true }, false, 10, m).?);
    }
    try t.expect(variant(.{}, false, 10, 20) == null);
}
