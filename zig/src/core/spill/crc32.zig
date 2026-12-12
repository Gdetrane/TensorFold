//! Slicing-by-eight for the spill reader's CRC-32/ISO-HDLC. CRC32C has
//! a different polynomial and cannot check existing spill points.
const std = @import("std");

// Row i advances a byte followed by i zero bytes. The table is read-only
// and shared across workers. Keep the 8 KiB table out of the hot loop's stack.
const table = blk: {
    @setEvalBranchQuota(30_000);
    var rows: [8][256]u32 = undefined;
    for (0..256) |i| {
        var x: u32 = i;
        for (0..8) |_| x = (x >> 1) ^ ((x & 1) * 0xedb88320);
        rows[0][i] = x;
    }
    for (1..8) |r| {
        for (rows[r - 1], 0..) |x, i| rows[r][i] = (x >> 8) ^ rows[0][@as(u8, @truncate(x))];
    }
    break :blk rows;
};

pub fn hash(bytes: []const u8) u32 {
    var crc: u32 = 0xffffffff;
    var rest = bytes;
    while (rest.len >= 8) : (rest = rest[8..]) {
        // Each low state byte shifts into place before that input byte
        // enters the recurrence. The oldest byte advances eight times.
        const word = std.mem.readInt(u64, rest[0..8], .little) ^ crc;
        crc = 0;
        inline for (0..8) |i| crc ^= table[7 - i][@as(u8, @truncate(word >> (8 * i)))];
    }
    for (rest) |b| crc = (crc >> 8) ^ table[0][@as(u8, @truncate(crc ^ b))];
    return ~crc;
}

test "spill CRC matches the persisted IEEE polynomial at every byte position and tail" {
    const expect = std.testing.expectEqual;
    try expect(@as(u32, 0xcbf43926), hash("123456789"));
    for (0..8) |lane| {
        var word: [8]u8 = @splat(0);
        for (0..256) |byte| {
            word[lane] = @intCast(byte);
            try expect(std.hash.Crc32.hash(&word), hash(&word));
        }
    }
    var data: [4104]u8 = undefined;
    var rng = std.Random.DefaultPrng.init(54);
    rng.random().bytes(&data);
    for (0..8) |offset| {
        for (0..129) |n| {
            const b = data[offset..][0..n];
            try expect(std.hash.Crc32.hash(b), hash(b));
        }
        try expect(std.hash.Crc32.hash(data[offset..]), hash(data[offset..]));
    }
}
