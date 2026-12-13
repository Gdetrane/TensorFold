//! IEEE CRC-32/ISO-HDLC for spill reads and writes. CRC32C has
//! a different polynomial and cannot check existing spill points.
const std = @import("std");
const builtin = @import("builtin");
const arm_linux = builtin.os.tag == .linux and builtin.cpu.arch == .aarch64;

/// Resolve once at store open. HWCAP is valid across worker migrations, including
/// between clusters. Never infer support from the build CPU or a particular core.
pub const Backend = enum {
    scalar,
    sliced,
    crc32,
    pmull,

    pub fn detect() Backend {
        if (!arm_linux) return .sliced;
        const linux = std.os.linux;
        const caps = if (builtin.link_libc) std.c.getauxval(std.elf.AT.HWCAP) else linux.getauxval(std.elf.AT.HWCAP);
        return select(caps & linux.HWCAP.CRC32 != 0, caps & linux.HWCAP.PMULL != 0);
    }

    fn select(crc: bool, mul: bool) Backend {
        if (!crc) return .sliced;
        return if (mul) .pmull else .crc32;
    }

    pub fn checksum(self: Backend, bytes: []const u8) u32 {
        return switch (self) {
            .scalar => std.hash.Crc32.hash(bytes),
            .sliced => hash(bytes),
            .crc32, .pmull => if (arm_linux) armHash(bytes, self == .pmull) else hash(bytes),
        };
    }
};

inline fn crcWord(crc: u32, x: u64) u32 {
    return asm (
        \\.arch_extension crc
        \\crc32x %[r:w], %[crc:w], %[x]
        : [r] "=r" (-> u32),
        : [crc] "r" (crc),
          [x] "r" (x),
    );
}

// For the reflected zero-bit step T, crc32x(0, p) = T^64(p).
// Shifting K left i bits cancels i steps, so basis bit i times
// K = T^(8*n-64)(1) reduces to T^(8*n)(1 << i). Both factors
// are 32-bit polynomials, hence even their full product fits in u64.
fn multiplier(comptime n: usize) u32 {
    @setEvalBranchQuota(20_000);
    var k: u32 = 1;
    for (0..8 * n - 64) |_| k = (k >> 1) ^ ((k & 1) * 0xedb88320);
    return k;
}

inline fn product(crc: u32, comptime n: usize) u64 {
    const V = @Vector(2, u64);
    const p = asm (
        \\.arch_extension crypto
        \\pmull %[p].1q, %[a].1d, %[k].1d
        : [p] "=w" (-> V),
        : [a] "w" (V{ crc, 0 }),
          [k] "w" (V{ comptime multiplier(n), 0 }),
    );
    return p[0];
}

const lane_bytes = 256;
const group = 4 * lane_bytes;

// Isolate each ISA extension behind its own runtime check. Only the first
// stream inherits the raw state. Three shifts share a single final reduction.
noinline fn foldGroups(bytes: []const u8) u32 {
    var state: u32 = 0xffffffff;
    var rest = bytes;
    while (rest.len >= group) : (rest = rest[group..]) {
        var streams = [4]u32{ state, 0, 0, 0 };
        var i: usize = 0;
        while (i < lane_bytes) : (i += 16) {
            inline for (0..2) |j| {
                inline for (0..4) |s| {
                    const p = rest[i + s * lane_bytes + 8 * j ..];
                    streams[s] = crcWord(streams[s], std.mem.readInt(u64, p[0..8], .little));
                }
            }
        }
        const merged = product(streams[0], 3 * lane_bytes) ^ product(streams[1], 2 * lane_bytes) ^ product(streams[2], lane_bytes);
        state = crcWord(0, merged) ^ streams[3];
    }
    return state;
}

noinline fn armHash(bytes: []const u8, fold: bool) u32 {
    var rest = bytes;
    var crc: u32 = 0xffffffff;
    if (fold and bytes.len >= group) {
        crc = foldGroups(bytes);
        rest = bytes[bytes.len - bytes.len % group ..];
    }
    while (rest.len >= 8) : (rest = rest[8..]) {
        crc = crcWord(crc, std.mem.readInt(u64, rest[0..8], .little));
    }
    for (rest) |b| {
        crc = asm (
            \\.arch_extension crc
            \\crc32b %[r:w], %[crc:w], %[b:w]
            : [r] "=r" (-> u32),
            : [crc] "r" (crc),
              [b] "r" (@as(u32, b)),
        );
    }
    return ~crc;
}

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

test "Grace CRC dispatch, unaligned groups and tails" {
    const expect = std.testing.expectEqual;
    try expect(Backend.sliced, Backend.select(false, false));
    try expect(Backend.sliced, Backend.select(false, true));
    try expect(Backend.crc32, Backend.select(true, false));
    try expect(Backend.pmull, Backend.select(true, true));
    const best = Backend.detect();
    if (!arm_linux) try expect(Backend.sliced, best);
    std.debug.print("Grace CRC backend={t}\n", .{best});
    try expect(@as(u32, 0xcbf43926), best.checksum("123456789"));
    var bytes: [3 * group + 64]u8 = undefined;
    // Same deterministic corpus and little-endian result stream as the
    // independent binascii.crc32 oracle in gb10_grace_crc/numeric/check.py.
    var seed: u32 = 55;
    for (&bytes) |*b| {
        seed = seed *% 1664525 +% 1013904223;
        b.* = @truncate(seed >> 24);
    }
    var digest = std.crypto.hash.sha2.Sha256.init(.{});
    for (0..64) |offset| {
        var ref = std.hash.Crc32.init();
        for (0..2 * group + 17) |len| {
            const data = bytes[offset..][0..len];
            const want = ref.final();
            const got = best.checksum(data);
            try expect(want, got);
            digest.update(std.mem.asBytes(&std.mem.nativeToLittle(u32, got)));
            if (best == .pmull) try expect(want, Backend.crc32.checksum(data));
            ref.update(bytes[offset + len ..][0..1]);
        }
    }
    const hex = std.fmt.bytesToHex(digest.finalResult(), .lower);
    try std.testing.expectEqualStrings("bf98288f1bca5ab3516b9990beddd8301ce77fd10ff20a64b0b3ac404615deea", &hex);
}
