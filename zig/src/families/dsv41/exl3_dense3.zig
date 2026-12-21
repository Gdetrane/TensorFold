//! Optional TP2 dense EXL3 kernels. The three projections use exl3_linear.GArgs unchanged.
const std = @import("std");
const cuda = @import("cuda");

pub const widths = [_]u32{ 4, 6, 8, 10, 12, 16 };
const strip_widths = [_]u32{ 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16 };
const small_widths = [_]u32{ 10, 12, 16 };
pub const Mode = struct {
    lanes: bool = false,
    lin2: bool = false,
    cluster: bool = false,
    v4: bool = false,

    fn validate(m: Mode) !void {
        if (m.v4 and !m.lanes) return error.DenseV4NeedsPackedLanes;
    }

    /// Keep the legacy startup word zero. Bind the actual image, not its
    /// path, and every switch affecting layout, kernel selection or grid.
    fn digest(m: Mode, image: []const u8) u64 {
        if (!m.v4 and !m.cluster) return 0;
        const config = [_]u8{ @intFromBool(m.lanes), @intFromBool(m.lin2), @intFromBool(m.cluster), @intFromBool(m.v4) };
        const seed = std.hash.Wyhash.hash(0, "dsv41_dense3");
        return std.hash.Wyhash.hash(std.hash.Wyhash.hash(seed, &config), image) | 1;
    }
};

pub fn smallBand(mode: Mode, lanes: bool, k2: u32, rows: usize, copy_exact: bool) ?usize {
    if (!mode.v4 or !lanes or copy_exact or rows == 0 or rows > 24) return null;
    if (std.mem.indexOfScalar(u32, &small_widths, k2) == null) return null;
    return (rows - 1) / 8;
}

pub fn attentionProjection(k: usize, n: usize) bool {
    return switch (k) {
        5120 => n == 1280 or n == 512,
        1280 => n == 16384,
        4096 => n == 1024 or n == 5120,
        else => false,
    };
}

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

pub const ClusterVariant = enum { lanesc, lanes2c, stripsc, strips2c };

pub fn clusterSize(mode: Mode, k2: u32, sk: u32, wk: u32) u32 {
    if (!mode.cluster or wk != 4 or (sk != 2 and sk != 4 and sk != 8)) return 0;
    return if (std.mem.indexOfScalar(u32, &strip_widths, k2) != null) sk else 0;
}

pub fn clusterVariant(mode: Mode, lanes: bool, m: usize) ClusterVariant {
    const two = mode.lin2 and m > 16 and m <= 32;
    return if (lanes) (if (two) .lanes2c else .lanesc) else (if (two) .strips2c else .stripsc);
}

pub const Kernels = struct {
    module: cuda.Module,
    mode: Mode,
    /// Rank-local word for the TP2 startup exchange.
    agreement: u64 = 0,
    small: [3][17][2]?cuda.Function = @splat(@splat(@splat(null))),
    project: [3][17][2]?cuda.Function = @splat(@splat(@splat(null))),
    clustered: [4][17]?cuda.Function = @splat(@splat(null)),
    unpack: [17]?cuda.Function = @splat(null),
    pack: [17]?cuda.Function = @splat(null),

    /// An explicit path wins. Otherwise use the kit first and allow a fatbin beside the executable.
    pub fn open(d: *const cuda.Driver, a: std.mem.Allocator, io: std.Io, kit: []const u8, override: ?[]const u8, mode: Mode) !Kernels {
        var selected = mode;
        selected.v4 = try flag(std.mem.span(std.c.getenv("TF_DS_DENSE_V4") orelse "0")) or mode.v4;
        try selected.validate();
        const filename = if (selected.v4) "dsv41_dense3_v4.fatbin" else "dsv41_dense3.fatbin";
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
        return load(d, image, selected);
    }

    fn readImage(a: std.mem.Allocator, io: std.Io, path: []const u8) ![]align(16) u8 {
        return std.Io.Dir.cwd().readFileAllocOptions(io, path, a, .limited(1 << 28), .@"16", null);
    }

    pub fn load(d: *const cuda.Driver, image: []const u8, mode: Mode) !Kernels {
        try mode.validate();
        const module = try cuda.Module.load(d, image);
        var k: Kernels = .{ .module = module, .mode = mode, .agreement = mode.digest(image) };
        errdefer k.module.unload();
        var name: [32]u8 = undefined;
        if (mode.v4) {
            for (small_widths) |w| {
                for (0..3) |b| {
                    for ([_]u32{ 4, 8 }, 0..) |wk, i| {
                        k.small[b][w][i] = try module.function(try std.fmt.bufPrintSentinel(&name, "small{d}_{d}_{d}", .{ b + 1, w, wk }, 0));
                    }
                }
            }
        }
        if (mode.lanes) {
            for (widths) |w| {
                k.pack[w] = try module.function(try std.fmt.bufPrintSentinel(&name, "pack_{d}", .{w}, 0));
                k.unpack[w] = try module.function(try std.fmt.bufPrintSentinel(&name, "unpack_{d}", .{w}, 0));
            }
        }
        for (strip_widths) |w| {
            if (mode.cluster) {
                for ([_]ClusterVariant{ .lanesc, .lanes2c, .stripsc, .strips2c }) |v| {
                    const active = switch (v) {
                        .lanesc, .lanes2c => mode.lanes and std.mem.indexOfScalar(u32, &widths, w) != null,
                        .stripsc, .strips2c => true,
                    };
                    if (!active or (!mode.lin2 and (v == .lanes2c or v == .strips2c))) continue;
                    k.clustered[@backingInt(v)][w] = try module.function(try std.fmt.bufPrintSentinel(&name, "{s}_{d}", .{ @tagName(v), w }, 0));
                }
            }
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

test "clusters keep supported served splits and the selected row tile and layout" {
    const mode: Mode = .{ .cluster = true, .lin2 = true };
    for ([_]u32{ 2, 4, 8 }) |sk| try std.testing.expectEqual(sk, clusterSize(mode, 10, sk, 4));
    for ([_]u32{ 1, 3, 16 }) |sk| try std.testing.expectEqual(0, clusterSize(mode, 10, sk, 4));
    try std.testing.expectEqual(0, clusterSize(.{}, 10, 8, 4));
    try std.testing.expectEqual(0, clusterSize(mode, 9, 8, 4));
    try std.testing.expectEqual(0, clusterSize(mode, 10, 8, 8));
    for ([_]usize{ 1, 16, 33, 128 }) |m| {
        try std.testing.expectEqual(.lanesc, clusterVariant(mode, true, m));
        try std.testing.expectEqual(.stripsc, clusterVariant(mode, false, m));
    }
    for (17..33) |m| {
        try std.testing.expectEqual(.lanes2c, clusterVariant(mode, true, m));
        try std.testing.expectEqual(.strips2c, clusterVariant(mode, false, m));
        try std.testing.expectEqual(.stripsc, clusterVariant(.{ .cluster = true }, false, m));
    }
}

test "small-window bands use actual rows and keep the exact-copy path" {
    const mode: Mode = .{ .v4 = true, .lanes = true };
    for (1..25) |rows| try std.testing.expectEqual((rows - 1) / 8, smallBand(mode, true, 10, rows, false).?);
    try std.testing.expect(smallBand(mode, true, 12, 25, false) == null);
    try std.testing.expect(smallBand(mode, true, 16, 0, false) == null);
    try std.testing.expect(smallBand(mode, true, 8, 24, false) == null);
    try std.testing.expect(smallBand(mode, false, 10, 24, false) == null);
    try std.testing.expect(smallBand(mode, true, 10, 128, true) == null);
    try std.testing.expect(smallBand(.{}, true, 10, 6, false) == null);
}

test "all dense modes bind the image and resolve active projections" {
    const Mock = struct {
        var count: usize = 0;
        fn load(out: *cuda.abi.Module, _: ?*const anyopaque) callconv(.c) c_int {
            out.* = @ptrFromInt(1);
            return 0;
        }
        fn unload(_: cuda.abi.Module) callconv(.c) c_int {
            return 0;
        }
        fn lookup(out: *cuda.abi.Function, _: cuda.abi.Module, sym: [*:0]const u8) callconv(.c) c_int {
            const name = std.mem.span(sym);
            if (std.mem.endsWith(u8, name, "_ef")) unreachable;
            count += 1;
            out.* = @ptrFromInt(count);
            return 0;
        }
    };
    var d: cuda.Driver = undefined;
    d.api.cuModuleLoadData = Mock.load;
    d.api.cuModuleGetFunction = Mock.lookup;
    d.api.cuModuleUnload = Mock.unload;
    const image: [8]u8 align(8) = "dense v4".*;
    var seen: [16]u64 = @splat(0);
    for (0..16) |i| {
        const mode: Mode = .{ .lanes = i & 1 != 0, .lin2 = i & 2 != 0, .cluster = i & 4 != 0, .v4 = i & 8 != 0 };
        Mock.count = 0;
        const result = Kernels.load(&d, &image, mode);
        if (mode.v4 and !mode.lanes) {
            try std.testing.expectError(error.DenseV4NeedsPackedLanes, result);
            continue;
        }
        var k = try result;
        defer k.module.unload();
        const tiles: usize = if (mode.lin2) 2 else 1;
        var expected: usize = if (mode.lanes) widths.len * (2 + 2 * tiles) else 0;
        if (mode.lin2) expected += strip_widths.len * 2;
        if (mode.cluster) expected += (strip_widths.len + @as(usize, if (mode.lanes) widths.len else 0)) * tiles;
        if (mode.v4) expected += 18;
        try std.testing.expectEqual(expected, Mock.count);
        try std.testing.expectEqual(mode.v4, k.small[2][10][1] != null);
        try std.testing.expectEqual(mode.cluster and mode.lanes, k.clustered[@backingInt(ClusterVariant.lanesc)][10] != null);
        if (!mode.v4 and !mode.cluster) {
            try std.testing.expectEqual(0, k.agreement);
        } else {
            try std.testing.expect(k.agreement != 0 and k.agreement != mode.digest("dense v3"));
            try std.testing.expectEqual(k.agreement, mode.digest(&image));
            try std.testing.expect(std.mem.indexOfScalar(u64, seen[0..i], k.agreement) == null);
            seen[i] = k.agreement;
        }
    }
}
