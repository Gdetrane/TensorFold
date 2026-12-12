//! Engram's host side: the n-gram row ids of each position (DeepSeek's engram.py rule, as the served Engram.hashes
//! computes it with numpy), the FP8 row decode, and the TP2 prefill exchange layout. The I/O module reads the tables.
const std = @import("std");
const Config = @import("config.zig").Config;

pub const max_layers = 2;
pub const max_ngram = 4;
pub const max_heads = 8;
pub const max_cols = (max_ngram - 1) * max_heads;

/// One full TP2 prompt chunk. Each rank receives the other projection for its own
/// token rows and sums in rank order. The hidden streams and gate weights are
/// replicated, so each row-local gate can write directly into its owner's output slot.
pub const PrefillHalf = struct {
    rows: usize,
    peer: u32,
    send: u64,
    partial_count: usize,
    add: [2]u64,
    stream_offset: usize,
    stream_bytes: usize,

    pub fn plan(rows: usize, rank: u32, width: usize, stream_width: usize, local: u64, received: u64) ?PrefillHalf {
        if (rows != 2048) return null;
        const half = rows / 2;
        const count = half * width;
        const peer = 1 - rank;
        const own = local + rank * count * @sizeOf(f32);
        const bytes = half * stream_width * @sizeOf(u16);
        return .{
            .rows = half,
            .peer = peer,
            .send = local + peer * count * @sizeOf(f32),
            .partial_count = count,
            .add = if (rank == 0) .{ own, received } else .{ received, own },
            .stream_offset = rank * bytes,
            .stream_bytes = bytes,
        };
    }

    /// Word 4 of Model.agree. The validated prompt window occupies the low 32 bits.
    pub fn agreement(window_rows: usize, enabled: bool) u64 {
        return window_rows | (if (enabled) agreement_bit else 0);
    }

    const agreement_bit = @as(u64, 1) << 32;

    pub fn checkAgreement(local: u64, remote: u64) !void {
        if ((local ^ remote) & agreement_bit != 0) return error.EngramPrefillMismatch;
    }
};

/// Startup Word 4 agreement bits for r38/r39 opt-in prefill optimizations.
/// All default to 0, leaving Word 4 bit-exact identical when OFF.
pub const PrefillCommFlags = struct {
    engram_async_comm: bool = false,
    pf_gather_bf16: bool = false,
    pf_gather_fp16: bool = false,
    idx_split_balanced: bool = false,
    pf_tbo: bool = false,

    const async_bit = @as(u64, 1) << 33;
    const bf16_bit = @as(u64, 1) << 34;
    const fp16_bit = @as(u64, 1) << 35;
    const idx_split_bal_bit = @as(u64, 1) << 36;
    const tbo_bit = @as(u64, 1) << 37;

    pub fn agreement(base: u64, flags: PrefillCommFlags) u64 {
        return base | (if (flags.engram_async_comm) async_bit else 0) | (if (flags.pf_gather_bf16) bf16_bit else 0) | (if (flags.pf_gather_fp16) fp16_bit else 0) | (if (flags.idx_split_balanced) idx_split_bal_bit else 0) | (if (flags.pf_tbo) tbo_bit else 0);
    }

    pub fn checkAgreement(local: u64, remote: u64) !void {
        if ((local ^ remote) & tbo_bit != 0) return error.PrefillTboMismatch;
        if ((local ^ remote) & async_bit != 0) return error.EngramAsyncCommMismatch;
        if ((local ^ remote) & bf16_bit != 0) return error.PrefillGatherBf16Mismatch;
        if ((local ^ remote) & fp16_bit != 0) return error.PrefillGatherFp16Mismatch;
        if ((local ^ remote) & idx_split_bal_bit != 0) return error.IdxSplitBalancedMismatch;
    }
};

/// A rank-local replacement for the ordered TP2 sum and the four-stream gate.
pub const LocalGate = struct {
    const cuda = @import("cuda");
    module: cuda.Module,
    function: cuda.Function,
    function_bf16: ?cuda.Function = null,
    function_f16: ?cuda.Function = null,
    digest: u64,

    fn optionalFn(d: *const cuda.Driver, module: cuda.Module, name: [:0]const u8) !?cuda.Function {
        var handle: cuda.abi.Function = null;
        const res = d.api.cuModuleGetFunction(&handle, module.handle, name);
        if (res == cuda.abi.error_not_found) return null;
        try d.check(res, "cuModuleGetFunction");
        return .{ .d = d, .handle = handle };
    }

    pub fn load(d: *const cuda.Driver, image: []const u8) !LocalGate {
        var module = try cuda.Module.load(d, image);
        errdefer module.unload();
        return .{
            .module = module,
            .function = try module.function("dsv41_engram_pf"),
            .function_bf16 = try optionalFn(d, module, "dsv41_engram_pf_bf16"),
            .function_f16 = try optionalFn(d, module, "dsv41_engram_pf_f16"),
            .digest = std.hash.Wyhash.hash(0, image),
        };
    }

    const enabled_bit = @as(u64, 1) << 63;
    const failed = std.math.maxInt(u64);

    /// Off is the original word, even if the old half-row experiment is active.
    /// On binds the same window and experiment setting to the loaded image bytes.
    pub fn agreement(base: u64, result: anyerror!?LocalGate) u64 {
        const image = (result catch return failed) orelse return base;
        return enabled_bit | (std.hash.Wyhash.hash(image.digest, std.mem.asBytes(&base)) & (enabled_bit - 2));
    }

    pub fn checkAgreement(mine: u64, peer: u64) !void {
        if (mine == failed or peer == failed) return error.EngramLocalLoadFailed;
        if (mine != peer and (mine | peer) & enabled_bit != 0) return error.EngramLocalMismatch;
    }

    pub fn run(f: ?cuda.Function, s: cuda.Stream, g0: u64, g1: u64, h: u64, qk: u64, out: u64, eps: f32, rows: usize, hidden: usize, hc: usize) !bool {
        const function = f orelse return false;
        if (hidden != 5120 or hc != 4 or rows < 128 or rows > 2048 or (g0 | g1 | h | qk | out) & 15 != 0) return false;
        var args: cuda.Args = .{};
        inline for (.{ g0, g1, h, qk, out, eps }) |arg| args.add(arg);
        try cuda.launch.launch(function, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 512 } }, s, &args);
        return true;
    }
};

test "local gate agrees on the image and the existing prompt settings before serving" {
    const a: LocalGate = .{ .module = undefined, .function = undefined, .digest = 23 };
    const b: LocalGate = .{ .module = undefined, .function = undefined, .digest = 24 };
    const base = PrefillHalf.agreement(2048, false);
    const on = LocalGate.agreement(base, a);
    try std.testing.expectEqual(base, LocalGate.agreement(base, null));
    try LocalGate.checkAgreement(on, on);
    for ([_]u64{ base, LocalGate.agreement(base, b), LocalGate.agreement(base / 2, a), LocalGate.agreement(PrefillHalf.agreement(2048, true), a) }) |other| {
        try std.testing.expectError(error.EngramLocalMismatch, LocalGate.checkAgreement(on, other));
        try std.testing.expectError(error.EngramLocalMismatch, LocalGate.checkAgreement(other, on));
    }
    const bad = LocalGate.agreement(base, error.FileNotFound);
    try std.testing.expectError(error.EngramLocalLoadFailed, LocalGate.checkAgreement(on, bad));
    try std.testing.expectError(error.EngramLocalLoadFailed, LocalGate.checkAgreement(bad, bad));
}

test "r38 prefill comm flags keep Word 4 bit-exact when off and reject any rank mismatch" {
    const base = PrefillHalf.agreement(2048, false);
    const off = PrefillCommFlags.agreement(base, .{});
    try std.testing.expectEqual(base, off);
    const async_on = PrefillCommFlags.agreement(base, .{ .engram_async_comm = true });
    const bf16_on = PrefillCommFlags.agreement(base, .{ .pf_gather_bf16 = true });
    const fp16_on = PrefillCommFlags.agreement(base, .{ .pf_gather_fp16 = true });
    const both_on = PrefillCommFlags.agreement(base, .{ .engram_async_comm = true, .pf_gather_bf16 = true });
    const async_fp16 = PrefillCommFlags.agreement(base, .{ .engram_async_comm = true, .pf_gather_fp16 = true });
    try PrefillCommFlags.checkAgreement(off, off);
    try PrefillCommFlags.checkAgreement(async_on, async_on);
    try PrefillCommFlags.checkAgreement(bf16_on, bf16_on);
    try PrefillCommFlags.checkAgreement(fp16_on, fp16_on);
    try PrefillCommFlags.checkAgreement(both_on, both_on);
    try PrefillCommFlags.checkAgreement(async_fp16, async_fp16);
    try std.testing.expectError(error.EngramAsyncCommMismatch, PrefillCommFlags.checkAgreement(off, async_on));
    try std.testing.expectError(error.EngramAsyncCommMismatch, PrefillCommFlags.checkAgreement(bf16_on, both_on));
    try std.testing.expectError(error.EngramAsyncCommMismatch, PrefillCommFlags.checkAgreement(fp16_on, async_fp16));
    try std.testing.expectError(error.PrefillGatherBf16Mismatch, PrefillCommFlags.checkAgreement(off, bf16_on));
    try std.testing.expectError(error.PrefillGatherBf16Mismatch, PrefillCommFlags.checkAgreement(async_on, both_on));
    try std.testing.expectError(error.PrefillGatherFp16Mismatch, PrefillCommFlags.checkAgreement(off, fp16_on));
    try std.testing.expectError(error.PrefillGatherFp16Mismatch, PrefillCommFlags.checkAgreement(async_on, async_fp16));
    // With LocalGate enabled, all flags remain hashed into Word 4 and preserve exact OFF compatibility.
    const gate: LocalGate = .{ .module = undefined, .function = undefined, .digest = 99 };
    try std.testing.expectEqual(LocalGate.agreement(base, gate), LocalGate.agreement(off, gate));
    try std.testing.expectError(error.EngramLocalMismatch, LocalGate.checkAgreement(LocalGate.agreement(off, gate), LocalGate.agreement(async_on, gate)));
    try std.testing.expectError(error.EngramLocalMismatch, LocalGate.checkAgreement(LocalGate.agreement(off, gate), LocalGate.agreement(bf16_on, gate)));
    try std.testing.expectError(error.EngramLocalMismatch, LocalGate.checkAgreement(LocalGate.agreement(off, gate), LocalGate.agreement(fp16_on, gate)));
    try std.testing.expectError(error.EngramLocalMismatch, LocalGate.checkAgreement(LocalGate.agreement(bf16_on, gate), LocalGate.agreement(fp16_on, gate)));
    try std.testing.expectError(error.EngramLocalMismatch, LocalGate.checkAgreement(LocalGate.agreement(async_on, gate), LocalGate.agreement(both_on, gate)));
    const tbo = PrefillCommFlags.agreement(base, .{ .pf_tbo = true, .pf_gather_fp16 = true });
    try std.testing.expectError(error.PrefillTboMismatch, PrefillCommFlags.checkAgreement(fp16_on, tbo));
    try std.testing.expectError(error.EngramLocalMismatch, LocalGate.checkAgreement(LocalGate.agreement(fp16_on, gate), LocalGate.agreement(tbo, gate)));
    const idx_bal = PrefillCommFlags.agreement(base, .{ .idx_split_balanced = true });
    try PrefillCommFlags.checkAgreement(idx_bal, idx_bal);
    try std.testing.expectError(error.IdxSplitBalancedMismatch, PrefillCommFlags.checkAgreement(off, idx_bal));
    try std.testing.expectError(error.IdxSplitBalancedMismatch, PrefillCommFlags.checkAgreement(fp16_on, PrefillCommFlags.agreement(base, .{ .pf_gather_fp16 = true, .idx_split_balanced = true })));
    try std.testing.expectError(error.EngramLocalMismatch, LocalGate.checkAgreement(LocalGate.agreement(off, gate), LocalGate.agreement(idx_bal, gate)));
}

/// Miller-Rabin with the bases ops._is_prime uses (deterministic far past the bucket sizes).
pub fn isPrime(n: u64) bool {
    if (n < 2) return false;
    const bases = [_]u64{ 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37 };
    for (bases) |p| if (n % p == 0) return n == p;
    var d = n - 1;
    var r: u32 = 0;
    while (d % 2 == 0) : (r += 1) d /= 2;
    outer: for (bases) |a| {
        var x = powMod(a, d, n);
        if (x == 1 or x == n - 1) continue;
        for (0..r - 1) |_| {
            x = mulMod(x, x, n);
            if (x == n - 1) continue :outer;
        }
        return false;
    }
    return true;
}

fn mulMod(a: u64, b: u64, m: u64) u64 {
    return @intCast(@as(u128, a) * b % m);
}

fn powMod(base: u64, e: u64, m: u64) u64 {
    var r: u64 = 1;
    var b = base % m;
    var k = e;
    while (k > 0) : (k >>= 1) {
        if (k & 1 == 1) r = mulMod(r, b, m);
        b = mulMod(b, b, m);
    }
    return r;
}

/// The bucket primes [layer][(ngram - 1) * heads] (ops.engram_primes): for every layer and order, `heads` primes drawn
/// upward from engram_vocab, none reused across the whole table.
pub fn primes(c: Config, out: *[max_layers][max_cols]i64) void {
    var used: [max_layers * max_cols]u64 = undefined;
    var n_used: usize = 0;
    for (0..c.engram_layers.len) |l| {
        for (0..c.engram_ngram - 1) |o| {
            var cur: u64 = c.engram_vocab - 1;
            for (0..c.engram_heads) |h| {
                cur += 1;
                while (!isPrime(cur) or std.mem.indexOfScalar(u64, used[0..n_used], cur) != null) cur += 1;
                used[n_used] = cur;
                n_used += 1;
                out[l][o * c.engram_heads + h] = @intCast(cur);
            }
        }
    }
}

/// Row ids of positions [start, start + n) of a sequence, as the served engine reads Engram tables.
pub const Hasher = struct {
    layers: usize,
    ngram: usize,
    heads: usize,
    primes: [max_layers][max_cols]i64 = undefined,
    offsets: [max_layers][max_cols]i64 = undefined,
    mult: [max_layers][max_ngram]i64,
    /// Token id -> compressed id (the tokenizer-normalized classes engram.py builds; the lane caches them as JSON).
    map: []const i32,
    pad: i64,

    /// `mult`: engram_multipliers (numpy's seeded generator: given, not recomputed); `map`: the compressed token map.
    pub fn init(c: Config, map: []const i32, mult: [max_layers][max_ngram]i64) Hasher {
        var h: Hasher = .{ .layers = c.engram_layers.len, .ngram = c.engram_ngram, .heads = c.engram_heads, .mult = mult, .map = map, .pad = map[c.engram_pad] };
        primes(c, &h.primes);
        for (0..h.layers) |l| {
            var acc: i64 = 0;
            for (0..h.cols()) |k| {
                h.offsets[l][k] = acc;
                acc += h.primes[l][k];
            }
        }
        return h;
    }

    pub fn cols(h: Hasher) usize {
        return (h.ngram - 1) * h.heads;
    }

    /// The rows layer slot l's table needs: every column's ids, on every rank (the last column's offset + prime).
    pub fn rowsNeeded(h: Hasher, l: usize) u64 {
        const c = h.cols() - 1;
        return @intCast(h.offsets[l][c] + h.primes[l][c]);
    }

    /// `ids`: the whole sequence so far (negative at image positions, which no n-gram reaches across); `out`:
    /// [n][layers][cols] row ids, each offset into its layer's table.
    pub fn hashes(h: Hasher, ids: []const i32, start: usize, n: usize, out: []i64) void {
        const nc = h.cols();
        for (0..n) |r| {
            const pos = start + r;
            var toks: [max_ngram]i64 = undefined;
            var blocked = false;
            for (0..h.ngram) |shift| {
                // numpy: src = comp[clip(pos - shift - lo, 0)], blocked |= pos < shift or src < 0 (cumulative)
                const src: i64 = if (pos >= shift) comp(h, ids[pos - shift]) else comp(h, ids[0]);
                blocked = blocked or pos < shift or src < 0;
                toks[shift] = if (blocked) h.pad else src;
            }
            for (0..h.layers) |l| {
                var rolling: i64 = toks[0] *% h.mult[l][0];
                for (1..h.ngram) |i| {
                    rolling ^= toks[i] *% h.mult[l][i];
                    for (0..h.heads) |k| {
                        const c = (i - 1) * h.heads + k;
                        out[(r * h.layers + l) * nc + c] = @mod(rolling, h.primes[l][c]) + h.offsets[l][c];
                    }
                }
            }
        }
    }

    fn comp(h: Hasher, id: i32) i64 {
        return if (id < 0) -1 else h.map[@intCast(id)];
    }
};

/// One row's FP8 E4M3 values times their E8M0 scale (one a 32) rounded to bf16, as Engram._decode does on the GPU:
/// the value exactly in fp32, times 2^(scale - 127), then round to nearest even.
pub fn decodeRow(w: []const u8, s: []const u8, out: []u16) void {
    // the same products: each byte's value from a table of e4m3, each 32's scale once
    var i: usize = 0;
    while (i < w.len) : (i += 32) {
        const p = pow2(@as(i32, s[i / 32]) - 127);
        const end = @min(w.len, i + 32);
        for (w[i..end], out[i..end]) |b, *o| o.* = bf16(e4m3_table[b] * p);
    }
}

/// e4m3 of every byte.
const e4m3_table: [256]f32 = blk: {
    @setEvalBranchQuota(20000);
    var t: [256]f32 = undefined;
    for (&t, 0..) |*x, b| x.* = e4m3(@intCast(b));
    break :blk t;
};

/// decodeRow over m rows (row_w values and row_s scales each, rows back to back), on `threads` threads when the rows
/// are many (a prompt chunk's: 2,048 rows x 12 columns), else on this one.
pub fn decodeRows(w: []const u8, s: []const u8, out: []u16, m: usize, row_w: usize, row_s: usize, threads: usize) void {
    const Part = struct {
        fn run(pw: []const u8, ps: []const u8, po: []u16, lo: usize, hi: usize, rw: usize, rs: usize) void {
            for (lo..hi) |i| decodeRow(pw[i * rw ..][0..rw], ps[i * rs ..][0..rs], po[i * rw ..][0..rw]);
        }
    };
    const n = if (m * row_w < 1 << 20) 1 else @min(threads, max_decode_threads);
    if (n <= 1) return Part.run(w, s, out, 0, m, row_w, row_s);
    var th: [max_decode_threads]?std.Thread = @splat(null);
    const per = (m + n - 1) / n;
    for (1..n) |k| {
        const lo = @min(m, k * per);
        const hi = @min(m, lo + per);
        th[k] = std.Thread.spawn(.{}, Part.run, .{ w, s, out, lo, hi, row_w, row_s }) catch null;
        if (th[k] == null) Part.run(w, s, out, lo, hi, row_w, row_s);
    }
    Part.run(w, s, out, 0, @min(m, per), row_w, row_s);
    for (th[1..n]) |t| if (t) |x| x.join();
}
const max_decode_threads = 16;

/// 2^e as fp32 (subnormal below 2^-126, infinity from 2^128).
fn pow2(e: i32) f32 {
    if (e >= 128) return std.math.inf(f32);
    if (e >= -126) return @bitCast(@as(u32, @intCast(e + 127)) << 23);
    if (e >= -149) return @bitCast(@as(u32, 1) << @intCast(e + 149));
    return 0;
}

/// An FP8 E4M3 (fn: no infinities, 0x7f / 0xff are NaN) byte as fp32.
pub fn e4m3(b: u8) f32 {
    const sign: f32 = if (b & 0x80 != 0) -1 else 1;
    const exp: u32 = (b >> 3) & 0xf;
    const man: u32 = b & 7;
    if (exp == 15 and man == 7) return std.math.nan(f32);
    const mag: f32 = if (exp == 0)
        @as(f32, @floatFromInt(man)) * 0x1p-9
    else
        (1.0 + @as(f32, @floatFromInt(man)) / 8.0) * pow2(@as(i32, @intCast(exp)) - 7);
    return sign * mag;
}

/// fp32 -> bf16, round to nearest even; NaN becomes c10's canonical 0x7fc0.
pub fn bf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if (std.math.isNan(x)) return 0x7fc0;
    const round = 0x7fff + ((u >> 16) & 1);
    return @intCast((u +% round) >> 16);
}

test "the table decode is the per-value decode for every byte and scale" {
    var w: [64]u8 = undefined;
    var out: [64]u16 = undefined;
    for (0..4) |q| {
        for (&w, 0..) |*b, i| b.* = @intCast((q * 64 + i) & 0xff);
        for ([_]u8{ 0, 1, 100, 127, 130, 200, 254, 255 }) |sc| {
            const s = [_]u8{ sc, sc +% 3 };
            decodeRow(&w, &s, &out);
            for (w, out, 0..) |b, o, i| {
                const e: i32 = @as(i32, s[i / 32]) - 127;
                try std.testing.expectEqual(bf16(e4m3(b) * pow2(e)), o);
            }
        }
    }
    var big_w: [40 * 512]u8 = undefined;
    var big_s: [40 * 16]u8 = undefined;
    var a: [40 * 512]u16 = undefined;
    var b2: [40 * 512]u16 = undefined;
    for (&big_w, 0..) |*x, i| x.* = @intCast((i * 37) & 0xff);
    for (&big_s, 0..) |*x, i| x.* = @intCast(100 + (i % 50));
    for (0..40) |r| decodeRow(big_w[r * 512 ..][0..512], big_s[r * 16 ..][0..16], a[r * 512 ..][0..512]);
    decodeRows(&big_w, &big_s, &b2, 40, 512, 16, 4);
    try std.testing.expectEqualSlices(u16, &a, &b2);
}

test "primes are drawn upward from the vocabulary size and never repeat" {
    try std.testing.expect(isPrime(2) and isPrime(16000057) and !isPrime(16000000) and !isPrime(1));
    var why: @import("config.zig").Why = .{};
    const c = try @import("config.zig").parse(std.testing.allocator, @import("config.zig").test_config, &why);
    var p: [max_layers][max_cols]i64 = undefined;
    primes(c, &p);
    try std.testing.expect(p[0][0] >= 16000000 and isPrime(@intCast(p[0][0])));
    try std.testing.expect(p[0][1] > p[0][0] and p[0][8] > p[0][7]); // the next order skips every prime taken
    try std.testing.expect(p[1][0] > p[0][7]);
}

test "a hash row by hand: bigram to 4-gram over a two-layer toy table" {
    var why: @import("config.zig").Why = .{};
    var c = try @import("config.zig").parse(std.testing.allocator, @import("config.zig").test_config, &why);
    c.engram_vocab = 10;
    c.engram_heads = 1;
    c.engram_pad = 0;
    const map = [_]i32{ 7, 1, 2, 3, 4, 5 };
    const h = Hasher.init(c, &map, .{ .{ 3, 5, 7, 9 }, .{ 11, 13, 15, 17 } });
    // primes from 10 up, unique across the table: 11, 13, 17 (layer 0), 19, 23, 29 (layer 1)
    try std.testing.expectEqual(@as(i64, 11), h.primes[0][0]);
    try std.testing.expectEqual(@as(i64, 29), h.primes[1][2]);
    var out: [2 * 2 * 3]i64 = undefined;
    h.hashes(&.{ 1, 2, 3 }, 1, 2, &out);
    // position 1: toks [2, 1, pad 7, pad 7] (shift 2 runs past the start), layer 0: 2*3 ^ 1*5 = 3 -> % 11 = 3
    try std.testing.expectEqual(@as(i64, 3), out[0]);
    // layer 0, 3-gram: 3 ^ 7*7 = 50 -> % 13 = 11, + offset 11
    try std.testing.expectEqual(@as(i64, 11 + 11), out[1]);
    // position 2 with an image id in front: [3, -1 -> pad...] then every later shift is padded
    var dead: [2 * 3]i64 = undefined;
    h.hashes(&.{ 1, -1, 3 }, 2, 1, &dead);
    try std.testing.expectEqual(@as(i64, @mod(3 * 3 ^ 7 * 5, 11)), dead[0]);
}

test "FP8 rows decode as the GPU does: exact values, power-of-two scales, bf16 rounding" {
    try std.testing.expectEqual(@as(f32, 448), e4m3(0x7e));
    try std.testing.expectEqual(@as(f32, -0x1p-9), e4m3(0x81));
    try std.testing.expect(std.math.isNan(e4m3(0x7f)));
    var out: [32]u16 = undefined;
    const w: [32]u8 = @splat(0x38); // 1.0
    decodeRow(&w, &.{127 + 3}, &out);
    try std.testing.expectEqual(@as(u16, 0x4100), out[0]); // 8.0
    try std.testing.expectEqual(@as(u16, 0x3f80), bf16(1.0));
    try std.testing.expectEqual(@as(u16, 0x3f80), bf16(@bitCast(@as(u32, 0x3f808000)))); // a tie rounds to even
    try std.testing.expectEqual(@as(u16, 0x3f82), bf16(@bitCast(@as(u32, 0x3f818000))));
}

test "TP2 Engram partitions preserve rank order and place each gate row in its original slot" {
    const n = 2048;
    const width = 5;
    const streams = 4;
    var partial: [2][n * width]f32 = undefined;
    var received: [2][n / 2 * width]f32 = undefined;
    var gates: [2][n * streams]u16 = undefined;
    var want: [n * streams]u16 = undefined;
    var halves: [2]PrefillHalf = undefined;
    const Oracle = struct {
        // The scalar (D=1) gate, with a different replicated residual for each row and stream.
        fn gate(row: usize, stream: usize, key: u16, value: u16) u16 {
            const h: f32 = @floatFromInt(@as(i32, @intCast((row + stream) % 31)) - 15);
            const k: f32 = @bitCast(@as(u32, key) << 16);
            const v: f32 = @bitCast(@as(u32, value) << 16);
            const dot = (h * k) * (1 / @sqrt(h * h + 1e-20)) * (1 / @sqrt(k * k + 1e-20));
            const mag = @sqrt(@max(@abs(dot), 1e-6));
            const weight = 1 / (1 + @exp(if (dot < 0) mag else -mag));
            return bf16(h + weight * v);
        }
    };
    for (0..2) |rank| halves[rank] = PrefillHalf.plan(n, @intCast(rank), width, streams, @intFromPtr(&partial[rank]), @intFromPtr(&received[rank])).?;
    // Two visits per chunk, reusing the buffers on the next chunk. Duplicate projection
    // rows straddle both ownership halves; the residual depends on position.
    for (0..2) |chunk| for (0..2) |layer| {
        for (0..n) |row| {
            const token = (row + chunk * 17) % 29;
            for (0..width) |col| {
                partial[0][row * width + col] = @as(f32, @floatFromInt(token + 11 * col + layer)) / 13;
                partial[1][row * width + col] = -@as(f32, @floatFromInt(token + 7 * col + chunk)) / 17;
            }
        }
        for (0..n) |row| {
            const at = row * width;
            const v = bf16(partial[0][at + streams] + partial[1][at + streams]);
            for (0..streams) |s| want[row * streams + s] = Oracle.gate(row, s, bf16(partial[0][at + s] + partial[1][at + s]), v);
        }
        for (halves) |p| {
            const src: [*]const f32 = @ptrFromInt(p.send);
            @memcpy(&received[p.peer], src[0..p.partial_count]);
        }
        for (halves, 0..) |p, rank| {
            const g0: [*]const f32 = @ptrFromInt(p.add[0]);
            const g1: [*]const f32 = @ptrFromInt(p.add[1]);
            const first = p.stream_offset / @sizeOf(u16);
            for (0..p.rows) |i| {
                const row = first / streams + i;
                // Check both FP32 operands independently: commutative addition alone
                // would miss a rank-order reversal. Then exercise the BF16 row layout.
                for (0..width) |col| {
                    try std.testing.expectEqual(partial[0][row * width + col], g0[i * width + col]);
                    try std.testing.expectEqual(partial[1][row * width + col], g1[i * width + col]);
                }
                const v = bf16(g0[i * width + streams] + g1[i * width + streams]);
                for (0..streams) |s| gates[rank][first + i * streams + s] = Oracle.gate(row, s, bf16(g0[i * width + s] + g1[i * width + s]), v);
            }
        }
        for (halves, 0..) |p, rank| {
            const at = p.stream_offset / @sizeOf(u16);
            const len = p.stream_bytes / @sizeOf(u16);
            @memcpy(gates[p.peer][at..][0..len], gates[rank][at..][0..len]);
        }
        for (&gates) |*got| try std.testing.expectEqualSlices(u16, &want, got);
    };
    for ([_]usize{ 1, 2, 4, 16, 2047, 2049 }) |rows| try std.testing.expect(PrefillHalf.plan(rows, 1, width, streams, 0, 0) == null);
    for ([_]usize{ 64, 128 }) |window| {
        const off = PrefillHalf.agreement(window, false);
        const on = PrefillHalf.agreement(window, true);
        try std.testing.expectEqual(window, off);
        try PrefillHalf.checkAgreement(off, off);
        try PrefillHalf.checkAgreement(on, on);
        try std.testing.expectError(error.EngramPrefillMismatch, PrefillHalf.checkAgreement(off, on));
        try std.testing.expectError(error.EngramPrefillMismatch, PrefillHalf.checkAgreement(on, off));
    }
}
