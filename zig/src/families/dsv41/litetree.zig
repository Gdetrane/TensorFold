//! Wave r66 Track C Stage 2 LiteTree-DSpark (K=4) BF16 sidecar weight loader and validator.
//! File format ("LTDSPK01"): 64-byte header + 457,740-byte contiguous BF16 payload (228,870 params).
const std = @import("std");
const cuda = @import("cuda");

pub const magic = "LTDSPK01";
pub const header_bytes: usize = 64;
pub const payload_params: usize = 228_870;
pub const payload_bytes: usize = payload_params * 2;
pub const total_bytes: usize = header_bytes + payload_bytes;

pub const k_head: u32 = 4;
pub const match_rank: u32 = 256;
pub const mlp_width: u32 = 256;
pub const ctx_dim: u32 = 16;

pub const Validated = struct {
    payload: []const u8,
    digest: u64,
    sha256: [32]u8,
};

pub fn validateBytes(raw: []const u8) !Validated {
    if (raw.len != total_bytes) return error.BadLiteTreeWeights;
    if (!std.mem.eql(u8, raw[0..8], magic)) return error.BadLiteTreeWeights;
    const version = std.mem.readInt(u32, raw[8..12], .little);
    const flags = std.mem.readInt(u32, raw[12..16], .little);
    const k = std.mem.readInt(u32, raw[16..20], .little);
    const mrank = std.mem.readInt(u32, raw[20..24], .little);
    const mlp = std.mem.readInt(u32, raw[24..28], .little);
    const ctx = std.mem.readInt(u32, raw[28..32], .little);
    if (version != 1 or flags != 0 or k != k_head or mrank != match_rank or mlp != mlp_width or ctx != ctx_dim) {
        return error.BadLiteTreeWeights;
    }
    const want_sha = raw[32..64];
    const payload = raw[header_bytes..];
    var got_sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(payload, &got_sha, .{});
    if (!std.mem.eql(u8, &got_sha, want_sha)) return error.BadLiteTreeDigest;
    var i: usize = 0;
    while (i < payload.len) : (i += 2) {
        const bits = std.mem.readInt(u16, payload[i..][0..2], .little);
        if (bits & 0x7f80 == 0x7f80) return error.NonfiniteLiteTreeWeight;
    }
    const digest = std.mem.readInt(u64, got_sha[0..8], .little) | 1;
    return .{ .payload = payload, .digest = digest, .sha256 = got_sha };
}

pub const Head = struct {
    weights: cuda.DeviceBuffer,
    digest: u64,
    sha256: [32]u8,

    pub fn loadOptional(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, path_opt: ?[]const u8) !?Head {
        const path = path_opt orelse return null;
        if (path.len == 0 or std.mem.eql(u8, path, "0")) return null;
        const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(total_bytes + 4096));
        defer gpa.free(raw);
        const v = try validateBytes(raw);
        var buf = try cuda.DeviceBuffer.alloc(d, v.payload.len);
        errdefer buf.free();
        try buf.upload(0, v.payload);
        return .{ .weights = buf, .digest = v.digest, .sha256 = v.sha256 };
    }

    pub fn deinit(self: *Head) void {
        self.weights.free();
    }
};

test "LTDSPK01 validator accepts finite payload and rejects corruption, bad magic, or NaN" {
    const a = std.testing.allocator;
    const raw = try a.alloc(u8, total_bytes);
    defer a.free(raw);
    @memset(raw, 0);
    @memcpy(raw[0..8], magic);
    std.mem.writeInt(u32, raw[8..12], 1, .little);
    std.mem.writeInt(u32, raw[12..16], 0, .little);
    std.mem.writeInt(u32, raw[16..20], k_head, .little);
    std.mem.writeInt(u32, raw[20..24], match_rank, .little);
    std.mem.writeInt(u32, raw[24..28], mlp_width, .little);
    std.mem.writeInt(u32, raw[28..32], ctx_dim, .little);
    // Write one finite BF16 weight (1.0 = 0x3f80)
    std.mem.writeInt(u16, raw[header_bytes..][0..2], 0x3f80, .little);
    var sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(raw[header_bytes..], &sha, .{});
    @memcpy(raw[32..64], &sha);

    const v = try validateBytes(raw);
    try std.testing.expectEqual(@as(usize, payload_bytes), v.payload.len);
    try std.testing.expect(v.digest != 0);

    // Corrupt 1 payload byte -> digest error
    raw[header_bytes + 10] ^= 1;
    try std.testing.expectError(error.BadLiteTreeDigest, validateBytes(raw));
    raw[header_bytes + 10] ^= 1;

    // Nonfinite BF16 (Inf = 0x7f80) with recomputed valid digest -> NonfiniteLiteTreeWeight
    std.mem.writeInt(u16, raw[header_bytes + 4 ..][0..2], 0x7f80, .little);
    std.crypto.hash.sha2.Sha256.hash(raw[header_bytes..], &sha, .{});
    @memcpy(raw[32..64], &sha);
    try std.testing.expectError(error.NonfiniteLiteTreeWeight, validateBytes(raw));

    // Bad magic -> BadLiteTreeWeights
    raw[0] = 'X';
    try std.testing.expectError(error.BadLiteTreeWeights, validateBytes(raw));
}
