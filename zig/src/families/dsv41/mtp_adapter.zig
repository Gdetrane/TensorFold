//! Optional replicated residual on the final, post-norm DSpark rows.
//! Place dsv41_mtp_adapter.fatbin beside the exported safetensors:
//! nvcc -O3 -arch=sm_121 --fatbin zig/kernels/cuda/dsv41_mtp_adapter.cu -o dsv41_mtp_adapter.fatbin
const std = @import("std");
const cuda = @import("cuda");
const st = @import("core").safetensors;

const D = 5120;
const A = "mtp.adapter.down.weight";
const B = "mtp.adapter.up.weight";
const eq = std.mem.eql;
const Payload = struct { a: []const u8, b: []const u8, rank: u32 };

fn checkBytes(bytes: []const u8, hex: []const u8) !void {
    var hash: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &hash, .{});
    if (!eq(u8, &std.fmt.bytesToHex(hash, .lower), hex)) return error.BadMtpDigest;
    var i: usize = 0;
    while (i < bytes.len) : (i += 2) {
        const bits = std.mem.readInt(u16, bytes[i..][0..2], .little);
        if (bits & 0x7c00 == 0x7c00) return error.NonfiniteMtpWeight;
    }
}

fn payload(file: *st.File) !Payload {
    const a = file.get(A) orelse return error.BadMtpWeights;
    const b = file.get(B) orelse return error.BadMtpWeights;
    const rank = a.dim(0);
    if (rank < 64 or rank > 256 or file.names.count() != 2 or
        !a.is(.f16, &.{ rank, D }) or !b.is(.f16, &.{ D, rank })) return error.BadMtpWeights;
    const ai = file.names.get(A).?;
    const bi = file.names.get(B).?;
    if (@min(ai.begin, bi.begin) != 0 or @max(ai.begin, bi.begin) != a.bytes.len or
        file.map.memory.len - file.data != 2 * a.bytes.len) return error.BadMtpWeights;
    const Meta = struct {
        format: []const u8,
        down_sha256: []const u8,
        up_sha256: []const u8,
    };
    const arena = file.arena.allocator();
    const opts: std.json.ParseOptions = .{ .ignore_unknown_fields = true };
    const hdr = try std.json.parseFromSliceLeaky(struct { __metadata__: struct { calibration: []const u8 } }, arena, file.map.memory[8..file.data], opts);
    const m = try std.json.parseFromSliceLeaky(Meta, arena, hdr.__metadata__.calibration, opts);
    if (!eq(u8, m.format, "dspark-t2-adapter-v1")) return error.BadMtpWeights;
    try checkBytes(a.bytes, m.down_sha256);
    try checkBytes(b.bytes, m.up_sha256);
    return .{ .a = a.bytes, .b = b.bytes, .rank = @intCast(rank) };
}

pub const Adapter = struct {
    weights: cuda.DeviceBuffer,
    module: cuda.Module,
    down: cuda.Function,
    up: cuda.Function,
    rank: u32,

    pub fn loadOptional(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, width: usize) !?Adapter {
        const path = std.mem.span(std.c.getenv("TF_DS_MTP_ADAPTER") orelse return null);
        if (eq(u8, path, "0")) return null;
        if (width != D) return error.BadMtpWeights;
        var file = try st.File.open(gpa, io, path);
        defer file.closeAndEvict(io);
        const p = try payload(&file);
        const name = try std.fs.path.join(gpa, &.{ std.fs.path.dirname(path) orelse ".", "dsv41_mtp_adapter.fatbin" });
        defer gpa.free(name);
        const image = try std.Io.Dir.cwd().readFileAllocOptions(io, name, gpa, .limited(8 << 20), .fromByteUnits(8), null);
        defer gpa.free(image);
        var module = try cuda.Module.load(d, image);
        errdefer module.unload();
        var weights = try cuda.DeviceBuffer.alloc(d, p.a.len + p.b.len);
        errdefer weights.free();
        try weights.upload(0, p.a);
        try weights.upload(p.a.len, p.b);
        return .{ .weights = weights, .module = module, .rank = p.rank, .down = try module.function("tf_mtp_adapter_down"), .up = try module.function("tf_mtp_adapter_up") };
    }

    pub fn deinit(self: *Adapter) void {
        self.weights.free();
        self.module.unload();
    }

    /// The caller lends [rows,rank] FP32 from the completed MoE stage.
    pub fn apply(self: *const Adapter, stream: cuda.Stream, h: u64, scratch: u64, out: u64, rows: usize) !void {
        const groups: u32 = @intCast((rows + 4) / 5);
        inline for (.{ false, true }) |up| {
            var args = cuda.Args{};
            args.add(h);
            args.add(self.weights.ptr + if (up) self.weights.len / 2 else 0);
            args.add(scratch);
            if (up) args.add(out);
            args.add(@as(u32, @intCast(rows)));
            args.add(self.rank);
            try cuda.launch.launch(if (up) self.up else self.down, .{
                .grid = .{ .x = if (up) D / 16 else self.rank, .y = groups },
                .block = .{ .x = 128 },
            }, stream, &args);
        }
    }
};

test "FP16 payload rejects corrupted and nonfinite weights" {
    const bytes = [_]u8{ 0, 60, 0, 188 };
    var sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(&bytes, &sha, .{});
    const digest = std.fmt.bytesToHex(sha, .lower);
    try checkBytes(&bytes, &digest);
    try std.testing.expectError(error.BadMtpDigest, checkBytes(&.{ 1, 60, 0, 188 }, &digest));
    const nan = [_]u8{ 0, 126 };
    std.crypto.hash.sha2.Sha256.hash(&nan, &sha, .{});
    try std.testing.expectError(error.NonfiniteMtpWeight, checkBytes(&nan, &std.fmt.bytesToHex(sha, .lower)));
}

test "exported hidden adapter loads and launches both projections on a unit vector" {
    const path = std.c.getenv("TF_DS_MTP_ADAPTER") orelse return error.SkipZigTest;
    if (eq(u8, std.mem.span(path), "0")) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var d = try cuda.Driver.open();
    defer d.close();
    var ctx = try cuda.Context.init(&d, 0);
    defer ctx.deinit();
    var stream = try cuda.Stream.init(&d, true);
    defer stream.deinit();
    var adapter = (try Adapter.loadOptional(gpa, std.testing.io, &d, D)).?;
    defer adapter.deinit();
    var file = try st.File.open(gpa, std.testing.io, std.mem.span(path));
    defer file.closeAndEvict(std.testing.io);
    const p = try payload(&file);
    var z: [256]f32 = undefined;
    for (z[0..p.rank], 0..) |*x, j| {
        const a: f16 = @bitCast(std.mem.readInt(u16, p.a[2 * j * D ..][0..2], .little));
        x.* = @as(f32, a) / (1 + @exp(-@as(f32, a)));
    }
    var h: [D]u16 = @splat(0);
    h[0] = 0x3f80;
    var input = try cuda.DeviceBuffer.fromHost(&d, std.mem.sliceAsBytes(&h));
    defer input.free();
    var out = try cuda.DeviceBuffer.alloc(&d, D * 2);
    defer out.free();
    var scratch = try cuda.DeviceBuffer.alloc(&d, p.rank * 4);
    defer scratch.free();
    try adapter.apply(stream, input.ptr, scratch.ptr, out.ptr, 1);
    try stream.synchronize();
    try out.download(0, std.mem.sliceAsBytes(&h));
    for (h, 0..) |bits, i| {
        var want: f32 = if (i == 0) 1 else 0;
        for (z[0..p.rank], 0..) |x, j| {
            const b: f16 = @bitCast(std.mem.readInt(u16, p.b[2 * (i * p.rank + j) ..][0..2], .little));
            want += x * @as(f32, b);
        }
        const got: f32 = @bitCast(@as(u32, bits) << 16);
        try std.testing.expectApproxEqAbs(want, got, @abs(want) * 0.004 + 1e-6);
    }
    // Zero B is the trained adapter's initialization. Preserve every BF16 bit,
    // including the sign of zero, through the same loader and launch ABI.
    const zeros = [_]u16{ 0x8000, 0x3f80, 0xbf00, 0, 0x3c80 };
    for (&h, 0..) |*x, i| x.* = zeros[i % zeros.len];
    try input.upload(0, std.mem.sliceAsBytes(&h));
    try d.check(d.api.cuMemsetD32Async(adapter.weights.ptr + p.a.len, 0, p.b.len / 4, stream.handle), "cuMemsetD32Async");
    try adapter.apply(stream, input.ptr, scratch.ptr, out.ptr, 1);
    try stream.synchronize();
    try out.download(0, std.mem.sliceAsBytes(&h));
    for (h, 0..) |x, i| try std.testing.expectEqual(zeros[i % zeros.len], x);
}
