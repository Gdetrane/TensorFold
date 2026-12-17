//! Adaptive best-first expansion of DSpark's conditional Markov rows.
const std = @import("std");

pub const max_rows = 16;
pub const max_depth = 5;
pub const max_tree_streams = 4;
// Full commit bound: mandatory pending root plus up to max_depth (5) drafted tokens
// matching lanes.window_rows (6), Path.rows ([6]u8), and CUDA Commit.path ([6]i32).
pub const max_commit = 1 + max_depth;
pub const Top = extern struct { ids: [4]u32, probabilities: [4]f32 };

// Bit 3 is free in the first depth nibble (limits are 1..5).
pub const t2_tag: u16 = 8;
// Second nibble's high bit is also free, including single-stream frames.
pub const t3_tag: u16 = 0x80;
pub const tree3_bit: u64 = 1 << 13;
// Bit 14 selects Wave r66 Track C lossless Keyed Gumbel Hedge across D=1..3 and C=1..4.
pub const hedge_bit: u64 = 1 << 14;
// Bit 15 selects Wave r66 MARKOV_Q8 rank-local INT8 fused Tensor-Core Markov scoring.
pub const markov_q8_bit: u64 = 1 << 15;
// Bit 50 (unused above max_streams-1 in bits 48..49) selects Wave r66 Track C Stage 2 LiteTree-DSpark.
pub const litetree_bit: u64 = 1 << 50;

pub const Price = struct {
    base: u12,
    delta: u10,

    fn parse(default: Price, base: ?[]const u8, delta: ?[]const u8) !Price {
        var p = default;
        if (base) |v| p.base = std.fmt.parseInt(u12, v, 10) catch return error.BadTreeConfig;
        if (delta) |v| p.delta = std.fmt.parseInt(u10, v, 10) catch return error.BadTreeConfig;
        // E*d/C > 2^-12 even for d=1 and 16 rows. See tf_tree_mvt_step.
        if (p.base == 0 or p.base > 4080 or p.delta == 0) return error.BadTreeConfig;
        return p;
    }

    pub fn packedWord(p: Price) u32 {
        return (@as(u32, p.base) << 10) | p.delta;
    }
};

pub const Prices = struct {
    // In 10 us, one verify row + DSpark pass + tree overhead, then the
    // rounded endpoint slope over 15 more rows. S roots are charged once.
    t1: Price = .{ .base = 2700, .delta = 275 },
    t2: Price = .{ .base = 3320, .delta = 327 },

    pub fn agreement(p: Prices) u64 {
        return (@as(u64, p.t2.packedWord()) << 32) | p.t1.packedWord();
    }
};

pub const Config = struct {
    tau: f32 = 0.15,
    max_draft: u8 = 8,
    max_branch: u8 = 3,
    temp_only: bool = false,
    max_streams: u8 = 1,
    // Zero retains the uniform v3 policy. Positive values are the marginal row cost in 10 us.
    mvt_delta: u10 = 0,
    adaptive: bool = false,
    prices: ?Prices = null,
    keyed: bool = false,
    t3: ?Price = null,
    hedge_weight: f32 = 0,
    litetree: bool = false,

    pub fn usesKeys(c: Config) bool {
        return c.keyed or c.hedge_weight > 0 or c.litetree;
    }

    pub fn withLiteTree(c: Config, enabled: bool) !Config {
        if (!enabled) return c;
        if (c.mvt_delta == 0 or c.adaptive or c.keyed) return error.BadTreeConfig;
        var cfg = c;
        cfg.litetree = true;
        return cfg;
    }

    pub fn withHedge(c: Config, flag: ?[]const u8, weight: ?[]const u8) !Config {
        const mode = flag orelse return c;
        if (std.mem.eql(u8, mode, "0")) return c;
        if (!std.mem.eql(u8, mode, "1") or c.mvt_delta == 0 or c.adaptive or c.keyed) return error.BadTreeConfig;
        const w_f64 = if (weight) |v| std.fmt.parseFloat(f64, v) catch return error.BadTreeConfig else 0.5;
        if (!std.math.isFinite(w_f64) or !(w_f64 > 0.0 and w_f64 <= 1.0)) return error.BadTreeConfig;
        var cfg = c;
        cfg.hedge_weight = @floatCast(w_f64);
        return cfg;
    }

    pub fn withThird(c: Config, flag: ?[]const u8, base: ?[]const u8, delta: ?[]const u8) !Config {
        const mode = flag orelse return c;
        if (std.mem.eql(u8, mode, "0")) return c;
        if (!std.mem.eql(u8, mode, "1") or c.prices == null or c.adaptive or c.keyed or
            base == null or delta == null) return error.BadTreeConfig;
        var cfg = c;
        cfg.t3 = try Price.parse(c.prices.?.t2, base, delta);
        return cfg;
    }

    pub fn maxLoop(c: Config) u8 {
        return if (c.t3 != null) 3 else 2;
    }

    pub fn priceFor(c: Config, limits: u16) Price {
        if (c.t3) |p| if (limits & t3_tag != 0) return p;
        return if (limits & t2_tag != 0) c.prices.?.t2 else c.prices.?.t1;
    }

    pub fn withKeyed(c: Config, flag: ?[]const u8) !Config {
        const mode = flag orelse return c;
        if (std.mem.eql(u8, mode, "0")) return c;
        // The fitted survival model and the captured ABI cover fixed MS1/2
        // pooled trees, with the original r53 policy for every ineligible pass.
        if (!std.mem.eql(u8, mode, "1") or !c.temp_only or c.max_streams > 2 or
            c.prices != null or c.adaptive or c.mvt_delta != 313 or
            c.tau != 0.15 or c.max_draft != 8 or c.max_branch != 3) return error.BadTreeConfig;
        var cfg = c;
        cfg.keyed = true;
        return cfg;
    }

    pub fn withDepth(c: Config, flag: ?[]const u8, costs: [4]?[]const u8) !Config {
        const mode = flag orelse return c;
        if (std.mem.eql(u8, mode, "0")) return c;
        if (!std.mem.eql(u8, mode, "1") or c.mvt_delta == 0) return error.BadTreeConfig;
        const defaults: Prices = .{};
        var cfg = c;
        cfg.prices = .{
            .t1 = try Price.parse(defaults.t1, costs[0], costs[1]),
            .t2 = try Price.parse(defaults.t2, costs[2], costs[3]),
        };
        return cfg;
    }

    pub fn untag(c: Config, limits: u16) u16 {
        if (c.t3 != null and limits & t3_tag != 0) return limits & ~t3_tag; // double tags fail d <= 5
        return if (c.prices != null) limits & ~t2_tag else limits;
    }

    pub fn withPolicy(c: Config, mvt: ?[]const u8, costs: ?[]const u8, adaptive: ?[]const u8) !Config {
        const flag = adaptive orelse "0";
        if (std.mem.eql(u8, flag, "0")) return c.withMvt(mvt, costs);
        if (!std.mem.eql(u8, flag, "1")) return error.BadTreeConfig;
        // Adaptive includes the pooled builder, including when fixed MVT is off.
        _ = try c.withMvt(mvt, costs);
        var cfg = try c.withMvt("1", costs);
        cfg.adaptive = true;
        return cfg;
    }

    /// The zero depth word selects the legacy uniform pass only in adaptive
    /// mode. Both ranks derive the same graph key, without sharing timers.
    pub fn forFrame(c: Config, limits: u16) Config {
        var cfg = c;
        if (c.adaptive and limits == 0) cfg.mvt_delta = 0;
        return cfg;
    }

    pub fn withMvt(c: Config, flag: ?[]const u8, costs: ?[]const u8) !Config {
        const mode = flag orelse return c;
        if (std.mem.eql(u8, mode, "0")) return c;
        if (!std.mem.eql(u8, mode, "1")) return error.BadTreeConfig;
        const us = if (costs) |v| blk: {
            for (v) |ch| if (!std.ascii.isDigit(ch)) return error.BadTreeConfig;
            break :blk std.fmt.parseInt(u16, v, 10) catch return error.BadTreeConfig;
        } else 3130;
        if (us < 10 or us > 10230 or us % 10 != 0) return error.BadTreeConfig;
        var cfg = c;
        cfg.mvt_delta = @intCast(us / 10);
        return cfg;
    }

    pub fn parse(master: ?[]const u8, tau: ?[]const u8, budget: ?[]const u8, branch: ?[]const u8, temp_only: ?[]const u8, max_streams: ?[]const u8) !?Config {
        const flag = master orelse return null;
        if (std.mem.eql(u8, flag, "0")) return null;
        if (!std.mem.eql(u8, flag, "1")) return error.BadTreeConfig;
        const only_temp = if (temp_only) |v| blk: {
            if (std.mem.eql(u8, v, "0")) break :blk false;
            if (std.mem.eql(u8, v, "1")) break :blk true;
            return error.BadTreeConfig;
        } else false;
        const c: Config = .{
            .tau = if (tau) |v| std.fmt.parseFloat(f32, v) catch return error.BadTreeConfig else 0.15,
            .max_draft = if (budget) |v| std.fmt.parseInt(u8, v, 10) catch return error.BadTreeConfig else 8,
            .max_branch = if (branch) |v| std.fmt.parseInt(u8, v, 10) catch return error.BadTreeConfig else 3,
            .temp_only = only_temp,
            .max_streams = if (max_streams) |v| std.fmt.parseInt(u8, v, 10) catch return error.BadTreeConfig else 1,
        };
        if (!(c.tau > 0 and c.tau < 1) or c.max_draft < 1 or c.max_draft >= max_rows or
            c.max_branch < 1 or c.max_branch > 4 or c.max_streams < 1 or c.max_streams > max_tree_streams) return error.BadTreeConfig;
        return c;
    }

    /// V3 partitions rows evenly. MVT reserves all roots and lets a stream use the remaining rows.
    pub fn streamBudget(c: Config, streams: usize) u8 {
        const n = @max(@as(usize, 1), streams);
        const cap = if (c.mvt_delta != 0) max_rows -| n else (max_rows / n) -| 1;
        if (cap == 0) return 0;
        return @intCast(@min(@as(usize, c.max_draft), cap));
    }

    /// The low two bits of startup word 9 belong to loop replay, including its error sentinel.
    /// Keep the full fp32 threshold, so adjacent representable settings disagree.
    /// Bits 48..51 encode `max_streams - 1` (0 when default `1`, preserving v2 word 9 verbatim).
    /// Bit 7 selects depth pricing. Bit 12 selects keyed frames (max_draft fits in bits 8..11).
    /// Bit 13 selects r63b D=3 tree pricing. Bit 14 selects r66 Keyed Gumbel Hedge.
    /// Bits 52..61 carry the MVT cost in 10 us units (zero selects v3).
    /// `temp_only` is a rank-0 request-routing policy (rank 1 follows wire frames) and does not alter word 9.
    pub fn agreement(setting: anyerror!?Config) u64 {
        const c = (setting catch return @as(u64, 1) << 63) orelse return 0;
        return @as(u64, @intFromBool(c.litetree)) << 50 | @as(u64, @intFromBool(c.prices != null)) << 7 | @as(u64, @intFromBool(c.adaptive)) << 3 | @as(u64, c.mvt_delta) << 52 | @as(u64, c.max_streams - 1) << 48 | @as(u64, @as(u32, @bitCast(c.tau))) << 16 |
            @as(u64, @intFromBool(c.hedge_weight > 0)) << 14 | @as(u64, @intFromBool(c.t3 != null)) << 13 | @as(u64, @intFromBool(c.keyed)) << 12 | @as(u64, c.max_draft) << 8 | @as(u64, c.max_branch) << 4 | 4;
    }

    pub fn check(local: u64, remote: u64) !void {
        if ((local | remote) >> 63 != 0) return error.BadTreeConfig;
        if (local >> 2 != remote >> 2) return error.TreeConfigMismatch;
    }
};

test "r63b third price preserves every limit and startup agreement" {
    const c: Config = .{ .prices = .{}, .mvt_delta = 313, .max_streams = 4 };
    const k = try c.withThird("1", "4000", "390");
    try std.testing.expectError(error.TreeConfigMismatch, Config.check(Config.agreement(k), Config.agreement(c)));
    try std.testing.expectError(error.BadTreeConfig, c.withThird("1", null, "390"));
    try std.testing.expectError(error.BadTreeConfig, c.withThird("1", "4081", "390"));
    try std.testing.expectEqual(c, try c.withThird("0", null, null));
    for ([_]u16{ 5, 0x25, 0x325, 0x4325 }) |limits| {
        try std.testing.expectEqual(limits, k.untag(limits | t3_tag));
        try std.testing.expectEqual(limits, k.untag(limits | t2_tag));
        try std.testing.expectEqual(k.prices.?.t1, k.priceFor(limits));
        try std.testing.expectEqual(k.prices.?.t2, k.priceFor(limits | t2_tag));
        try std.testing.expectEqual(@as(u12, 4000), k.priceFor(limits | t3_tag).base);
        try std.testing.expect(k.untag(limits | t2_tag | t3_tag) & 15 > 5);
    }
}

test "r66 keyed Gumbel hedge composes with D=1..3, C=1..4, and fails closed on mismatch" {
    const c: Config = .{ .prices = .{}, .mvt_delta = 313, .max_streams = 4 };
    const t3 = try c.withThird("1", "3848", "600");
    try std.testing.expectEqual(t3, try t3.withHedge(null, null));
    try std.testing.expectEqual(t3, try t3.withHedge("0", "0.75"));
    const h = try t3.withHedge("1", null);
    try std.testing.expectEqual(@as(f32, 0.5), h.hedge_weight);
    try std.testing.expect(h.usesKeys());
    try std.testing.expectEqual(hedge_bit, Config.agreement(h) ^ Config.agreement(t3));
    try std.testing.expectError(error.TreeConfigMismatch, Config.check(Config.agreement(h), Config.agreement(t3)));
    const h7 = try t3.withHedge("1", "0.75");
    try std.testing.expectEqual(@as(f32, 0.75), h7.hedge_weight);
    for ([_][]const u8{ "0", "-0.1", "1.01", "nan", "inf", "" }) |bad_w| {
        try std.testing.expectError(error.BadTreeConfig, t3.withHedge("1", bad_w));
    }
    var bad_keyed = c;
    bad_keyed.keyed = true;
    try std.testing.expectError(error.BadTreeConfig, bad_keyed.withHedge("1", null));
    // Stage 2 LiteTree composes cleanly with Hedge, D=1..3, C=1..4, and uses bit 50 without colliding with max_streams-1 (bits 48..49).
    const lt = try h.withLiteTree(true);
    try std.testing.expect(lt.usesKeys());
    try std.testing.expectEqual(litetree_bit, Config.agreement(lt) ^ Config.agreement(h));
    try std.testing.expectError(error.TreeConfigMismatch, Config.check(Config.agreement(lt), Config.agreement(h)));
    try std.testing.expectError(error.BadTreeConfig, bad_keyed.withLiteTree(true));
}

test "keyed frontier requires the calibrated pooled policy and both TP ranks" {
    const c: Config = .{ .temp_only = true, .max_streams = 2, .mvt_delta = 313 };
    try std.testing.expectEqual(c, try c.withKeyed(null));
    try std.testing.expectEqual(c, try c.withKeyed("0"));
    const k = try c.withKeyed("1");
    try std.testing.expectEqual(@as(u64, 1 << 12), Config.agreement(k) ^ Config.agreement(c));
    try std.testing.expectError(error.TreeConfigMismatch, Config.check(Config.agreement(c), Config.agreement(k)));
    try std.testing.expectError(error.BadTreeConfig, c.withKeyed("true"));
    for (0..6) |i| {
        var bad = c;
        switch (i) {
            0 => bad.temp_only = false,
            1 => bad.max_streams = 3,
            2 => bad.mvt_delta = 0,
            3 => bad.adaptive = true,
            4 => bad.prices = .{},
            else => bad.tau = 0.2,
        }
        try std.testing.expectError(error.BadTreeConfig, bad.withKeyed("1"));
    }
}

pub fn eligible(config: ?Config, active_streams: usize, draft_streams: usize, linear_suffix: bool, sampled: bool) bool {
    const c = config orelse return false;
    if (c.temp_only and !sampled) return false;
    return active_streams >= 1 and active_streams <= c.max_streams and
        draft_streams >= 1 and draft_streams <= c.max_streams and !linear_suffix;
}

const Candidate = struct { score: f64, parent: u8, token: u32, prob: f32, rank: u8 };

pub const Tree = struct {
    len: usize = 0,
    tokens: [max_rows]u32 = undefined,
    parents: [max_rows]i8 = undefined,
    depths: [max_rows]u8 = undefined,
    pos: [max_rows]usize = undefined,
    wslot: [max_rows]usize = undefined,
    mask: [max_rows]u16 = undefined,
    p_draft: [max_rows]f32 = undefined,
    ranks: [max_rows]u8 = undefined,

    /// Copy the most recent tokens ending at row r in forward order for the Engram hasher.
    /// At the start of a prompt the shorter slice preserves the hasher's padding rule.
    pub fn suffix(t: *const Tree, prefix: []const i32, r: usize, buf: []i32) []const i32 {
        var i = buf.len;
        var node: i8 = @intCast(r);
        while (i != 0 and node >= 0) {
            i -= 1;
            const j: usize = @intCast(node);
            buf[i] = @intCast(t.tokens[j]);
            node = t.parents[j];
        }
        const take = @min(i, prefix.len);
        @memcpy(buf[i - take .. i], prefix[prefix.len - take ..]);
        return buf[i - take ..];
    }

    pub fn child(t: *const Tree, parent: usize, token: u32) ?u8 {
        for (parent + 1..t.len) |r| if (t.parents[r] == parent and t.tokens[r] == token) return @intCast(r);
        return null;
    }

    /// A deterministic top-k proposal has point mass at each candidate tried. On rejection
    /// its mass is removed from the target and the remainder is renormalized. One categorical
    /// target draw followed by membership has this same joint law for the hit and the bonus.
    /// The caller can therefore use the unmodified stock keyed sampler (including truncation).
    pub fn walk(t: *const Tree, picks: []const u32, limit: usize) Path {
        std.debug.assert(picks.len == t.len and limit > 0);
        var path: Path = .{};
        var r: u8 = 0;
        while (true) r = path.advance(t, r, picks[r], limit) orelse break;
        return path;
    }
};

pub const Path = struct {
    rows: [1 + max_depth]u8 = undefined,
    len: usize = 0,
    bonus: u32 = 0,
    branch_hits: usize = 0,

    /// Shared by eager and on-path target sampling, including the final bonus.
    pub fn advance(path: *Path, t: *const Tree, r: u8, pick: u32, limit: usize) ?u8 {
        path.rows[path.len] = r;
        path.len += 1;
        path.bonus = pick;
        if (path.len == limit) return null;
        const next = t.child(r, pick) orelse return null;
        path.branch_hits += @intFromBool(t.ranks[next] != 0);
        return next;
    }
};

/// provider.expand(depth, previous_token) returns full-vocabulary softmax probabilities,
/// descending by logit. Ties in the frontier retain insertion order as in the offline replay.
pub fn build(provider: anytype, config: Config, pending: u32, q0: usize, block: usize, window: usize, ring_rows: usize) !Tree {
    if (block == 0 or block > max_depth or config.max_draft == 0 or config.max_draft >= max_rows or
        config.max_branch == 0 or config.max_branch > 4 or !(config.tau > 0 and config.tau < 1)) return error.BadTreeConfig;
    if (ring_rows < window or ring_rows - window < 1 + @as(usize, config.max_draft)) return error.TreeRingSlack;
    if (q0 > std.math.maxInt(usize) - max_rows) return error.BadTreePosition;
    var t: Tree = .{};
    t.len = 1;
    t.tokens[0] = pending;
    t.parents[0] = -1;
    t.depths[0] = 0;
    t.pos[0] = q0;
    t.wslot[0] = q0 % ring_rows;
    t.mask[0] = 1;
    t.p_draft[0] = 1;
    t.ranks[0] = 0;
    var queue: [4 * max_rows]Candidate = undefined;
    var count: usize = 0;
    var parent: usize = 0;
    var score: f64 = 1;
    while (t.len <= config.max_draft) {
        const depth = t.depths[parent];
        if (depth < block) {
            const top = try provider.expand(depth, t.tokens[parent]);
            const children: usize = if (parent == 0) 4 else config.max_branch;
            for (top.ids[0..children], top.probabilities[0..children], 0..) |token, p, j| {
                if (!(p >= 0 and p <= 1)) return error.BadMarkovProbability;
                queue[count] = .{ .score = score * p, .parent = @intCast(parent), .token = token, .prob = p, .rank = @intCast(j) };
                count += 1;
            }
        }
        if (count == 0) break;
        var best: usize = 0;
        for (1..count) |j| if (queue[j].score > queue[best].score) {
            best = j;
        };
        const v = queue[best];
        if (t.len > 1 and v.score < config.tau) break;
        count -= 1;
        std.mem.copyForwards(Candidate, queue[best..count], queue[best + 1 ..][0 .. count - best]);
        const r = t.len;
        t.len += 1;
        t.tokens[r] = v.token;
        t.parents[r] = @intCast(v.parent);
        t.depths[r] = t.depths[v.parent] + 1;
        t.pos[r] = q0 + t.depths[r];
        t.wslot[r] = (q0 + r) % ring_rows;
        t.mask[r] = t.mask[v.parent] | (@as(u16, 1) << @intCast(r));
        t.p_draft[r] = v.prob;
        t.ranks[r] = v.rank;
        parent = r;
        score = v.score;
    }
    return t;
}

test "disabled tree preserves agreement bytes and ignores dormant settings" {
    for ([_]?[]const u8{ null, "0" }) |flag| {
        const disabled = try Config.parse(flag, "nan", "16", "5", "bogus", "99");
        try std.testing.expectEqual(@as(?Config, null), disabled);
        for (0..3) |word| try std.testing.expectEqual(word, word | Config.agreement(disabled));
    }
    for ([_][]const u8{ "0", "nan", "inf", "1", "-0.1" }) |tau| try std.testing.expectError(error.BadTreeConfig, Config.parse("1", tau, null, null, null, null));
    for ([_][]const u8{ "", "2", "true", "yes" }) |bad| try std.testing.expectError(error.BadTreeConfig, Config.parse("1", null, null, null, bad, null));
    for ([_][]const u8{ "", "0", "5", "abc", "-1" }) |bad| try std.testing.expectError(error.BadTreeConfig, Config.parse("1", null, null, null, null, bad));
    const a = Config.agreement(try Config.parse("1", null, null, null, null, null));
    const a1 = Config.agreement(try Config.parse("1", null, null, null, null, "1"));
    const a_temp = Config.agreement(try Config.parse("1", null, null, null, "1", "1"));
    try std.testing.expectEqual(a, a1);
    try std.testing.expectEqual(a, a_temp);
    try std.testing.expectEqual(@as(u64, 0), a >> 48);
    const a4 = Config.agreement(try Config.parse("1", null, null, null, null, "4"));
    try std.testing.expectEqual(@as(u64, 3), a4 >> 48);
    for ([_]u64{ 0, a ^ (1 << 16), a ^ (1 << 4), a ^ (1 << 8), a4 }) |b| try std.testing.expectError(error.TreeConfigMismatch, Config.check(a, b));
    try std.testing.expectError(error.BadTreeConfig, Config.check(a, Config.agreement(error.BadTreeConfig)));
    try std.testing.expect(eligible(.{}, 1, 1, false, false));
    try std.testing.expect(eligible(.{}, 1, 1, false, true));
    try std.testing.expect(!eligible(.{}, 2, 1, false, true) and !eligible(.{}, 1, 0, false, true) and !eligible(.{}, 1, 1, true, true));
    const temp_only = (try Config.parse("1", null, null, null, "1", null)).?;
    try std.testing.expect(temp_only.temp_only);
    try std.testing.expect(!eligible(temp_only, 1, 1, false, false));
    try std.testing.expect(eligible(temp_only, 1, 1, false, true));
    try std.testing.expect(!eligible(temp_only, 2, 1, false, true));
    const default_off = (try Config.parse("1", null, null, null, "0", null)).?;
    try std.testing.expect(!default_off.temp_only);
    try std.testing.expect(eligible(default_off, 1, 1, false, false));
    const multi = (try Config.parse("1", null, "6", "2", "1", "4")).?;
    try std.testing.expectEqual(@as(u8, 4), multi.max_streams);
    try std.testing.expectEqual(@as(u8, 6), multi.streamBudget(1));
    try std.testing.expectEqual(@as(u8, 6), multi.streamBudget(2));
    try std.testing.expectEqual(@as(u8, 4), multi.streamBudget(3));
    try std.testing.expectEqual(@as(u8, 3), multi.streamBudget(4));
    const big = (try Config.parse("1", null, "8", "3", "0", "4")).?;
    try std.testing.expectEqual(@as(u8, 8), big.streamBudget(1));
    try std.testing.expectEqual(@as(u8, 7), big.streamBudget(2));
    try std.testing.expectEqual(@as(u8, 4), big.streamBudget(3));
    try std.testing.expectEqual(@as(u8, 3), big.streamBudget(4));
    try std.testing.expect(eligible(multi, 4, 4, false, true));
    try std.testing.expect(eligible(multi, 2, 1, false, true));
    try std.testing.expect(!eligible(multi, 4, 4, false, false));
    try std.testing.expect(!eligible(multi, 5, 4, false, true));
    try std.testing.expect(!eligible(multi, 4, 5, false, true));
}

const Example = struct {
    pub fn expand(_: @This(), depth: u8, prev: u32) !Top {
        const first = 4 * prev + 1;
        return .{ .ids = .{ first, first + 1, first + 2, first + 3 }, .probabilities = if (depth == 0) .{ 0.45, 0.35, 0.15, 0.05 } else .{ 0.85, 0.08, 0.05, 0.02 } };
    }
};

test "wrapped tree slots, ancestry, ngrams and keyed target walk" {
    const t = try build(Example{}, .{}, 0, 142, 5, 128, 144);
    try std.testing.expectError(error.TreeRingSlack, build(Example{}, .{}, 0, 142, 5, 128, 136));
    var picks: [max_rows]u32 = @splat(90000);
    picks[0] = 2;
    const second = t.child(0, 2).?;
    picks[second] = 9;
    const grand = t.child(second, 9).?;
    const path = t.walk(picks[0..t.len], 5);
    try std.testing.expectEqualSlices(u8, &.{ 0, second, grand }, path.rows[0..path.len]);
    try std.testing.expectEqual(@as(usize, 1), path.branch_hits);
    try std.testing.expectEqual(@as(u32, 90000), path.bonus);
    var buf: [3]i32 = undefined;
    try std.testing.expectEqualSlices(i32, &.{ -1, 0, 2 }, t.suffix(&.{ 17, -1 }, second, &buf));
    try std.testing.expectEqualSlices(i32, &.{ 0, 2, 9 }, t.suffix(&.{}, grand, &buf));
    for (0..t.len) |r| {
        try std.testing.expectEqual(142 + @as(usize, t.depths[r]), t.pos[r]);
        try std.testing.expectEqual((142 + r) % 144, t.wslot[r]);
        try std.testing.expect(t.wslot[r] < 7 or t.wslot[r] >= 142);
        try std.testing.expectEqual(t.depths[r] + 1, @popCount(t.mask[r]));
    }
}

test "forced primary below threshold, stable frontier ties, full width and finite depth" {
    const Uniform = struct {
        pub fn expand(_: @This(), _: u8, tok: u32) !Top {
            return .{ .ids = .{ tok * 4 + 1, tok * 4 + 2, tok * 4 + 3, tok * 4 + 4 }, .probabilities = @splat(0.25) };
        }
    };
    const cold = try build(Uniform{}, .{ .tau = 0.5 }, 0, 0, 5, 128, 144);
    try std.testing.expectEqual(@as(usize, 2), cold.len);
    try std.testing.expectEqual(@as(u32, 1), cold.tokens[1]);
    const full = try build(Uniform{}, .{ .tau = 0.001, .max_draft = 15, .max_branch = 4 }, 0, 0, 5, 128, 144);
    try std.testing.expectEqual(@as(usize, 16), full.len);
    for (0..16) |r| try std.testing.expectEqual(r, full.tokens[r]);
    try std.testing.expectEqual(@as(u16, 0x8009), full.mask[15]);
    const edge = try build(Uniform{}, .{ .tau = 0.25 }, 0, 0, 1, 128, 144);
    try std.testing.expectEqual(@as(usize, 5), edge.len);
}

test "greedy and stochastic walks reproduce serial keyed targets including residual bonuses" {
    const sampling = @import("sampling.zig");
    const Source = struct {
        pub fn expand(_: @This(), _: u8, _: u32) !Top {
            return .{ .ids = .{ 1, 2, 0, 3 }, .probabilities = .{ 0.50, 0.28, 0.14, 0.07 } };
        }
    };
    const t = try build(Source{}, .{ .tau = 0.08, .max_draft = 11 }, 3, 137, 5, 128, 144);
    const logits = [4][4]f32{ .{ 1, 0, 2, 0 }, .{ 0, 0, 0, 2 }, .{ 2, 0, 1, 0 }, .{ 0, 1, 2, 0 } };
    var counts: [4]usize = @splat(0);
    const trials = 12000;
    for (0..trials + 1) |seed| {
        const sm: sampling.Sampling = .{ .seed = seed, .temperature = if (seed == trials) 0 else 0.7, .top_k = 4, .top_p = 1 };
        var draws: [max_rows]u32 = undefined;
        for (0..t.len) |r| draws[r] = @intCast(try sampling.sampleRow(&logits[t.tokens[r]], t.pos[r] + 1, sm));
        const path = t.walk(draws[0..t.len], 5);
        var prev: u32 = t.tokens[0];
        for (path.rows[0..path.len], 0..) |r, i| {
            const serial: u32 = @intCast(try sampling.sampleRow(&logits[prev], 138 + i, sm));
            try std.testing.expectEqual(serial, if (i + 1 == path.len) path.bonus else t.tokens[path.rows[i + 1]]);
            try std.testing.expectEqual(prev, t.tokens[r]);
            prev = serial;
            if (i == 0 and seed < trials) counts[serial] += 1;
        }
    }
    var mass: f64 = 0;
    for (logits[3]) |v| mass += @exp(@as(f64, v) / 0.7);
    var tv: f64 = 0;
    for (counts, logits[3]) |n, v| tv += @abs(@as(f64, @floatFromInt(n)) / trials - @exp(@as(f64, v) / 0.7) / mass);
    try std.testing.expect(tv / 2 < 0.015);
}

test "MVT wire agreement preserves every v3 bit and rejects differing calibration" {
    const base: Config = .{ .max_streams = 4 };
    const legacy = (@as(u64, 3) << 48) | (@as(u64, @as(u32, @bitCast(base.tau))) << 16) | 0x834;
    try std.testing.expectEqual(legacy, Config.agreement(try base.withMvt("0", "ignored")));
    const mvt = try base.withMvt("1", null);
    try std.testing.expectEqual(@as(u10, 313), mvt.mvt_delta);
    const word = Config.agreement(mvt);
    try std.testing.expectEqual(legacy | (@as(u64, 313) << 52), word);
    try std.testing.expectError(error.TreeConfigMismatch, Config.check(legacy, word));
    try std.testing.expectError(error.TreeConfigMismatch, Config.check(word, Config.agreement(try base.withMvt("1", "3120"))));
    try std.testing.expectError(error.BadTreeConfig, base.withMvt("yes", null));
    for ([_][]const u8{ "", "0", "11", "-1", "10240", "NaN" }) |bad| {
        try std.testing.expectError(error.BadTreeConfig, base.withMvt("1", bad));
    }
}

test "depth pricing is opt-in, exact on TP2 and bounded for Q35" {
    const fixed = try (Config{}).withMvt("1", null);
    const none: [4]?[]const u8 = @splat(null);
    const old = Config.agreement(fixed);
    try std.testing.expectEqual(old, Config.agreement(try fixed.withDepth(null, none)));
    try std.testing.expectEqual(old, Config.agreement(try fixed.withDepth("0", @splat("bad"))));
    try std.testing.expectError(error.BadTreeConfig, (Config{}).withDepth("1", none));
    try std.testing.expectError(error.BadTreeConfig, fixed.withDepth("2", none));
    const cfg = try fixed.withDepth("1", none);
    try std.testing.expectEqual(old | 0x80, Config.agreement(cfg));
    try std.testing.expectError(error.TreeConfigMismatch, Config.check(old, Config.agreement(cfg)));
    const prices = cfg.prices.?;
    try std.testing.expectEqual(@as(u32, (2700 << 10) | 275), prices.t1.packedWord());
    try std.testing.expectEqual(@as(u32, (3320 << 10) | 327), prices.t2.packedWord());
    for (0..4) |i| {
        var override = none;
        override[i] = "1";
        const alternate = try fixed.withDepth("1", override);
        try std.testing.expect(prices.agreement() != alternate.prices.?.agreement());
        for ([_][]const u8{ "", "0", "-1", "nan", if (i % 2 == 0) "4081" else "1024" }) |bad| {
            override[i] = bad;
            try std.testing.expectError(error.BadTreeConfig, fixed.withDepth("1", override));
        }
    }
}

// Independent rational reference for merging already probability-ordered stream prefixes.
fn mvtLengths(cfg: Config, scores: []const []const f32) [max_tree_streams]usize {
    var lengths: [max_tree_streams]usize = @splat(1);
    var expected: f64 = @floatFromInt(scores.len);
    const delta: f64 = @floatFromInt(cfg.mvt_delta);
    for (scores.len..max_rows) |rows| {
        var p: f64 = 0;
        var winner: usize = 0;
        for (scores, 0..) |stream, s| {
            const j = lengths[s] - 1;
            if (j < stream.len and j < cfg.streamBudget(scores.len) and stream[j] > p) {
                winner = s;
                p = stream[j];
            }
        }
        const cost = 3434 + @as(f64, @floatFromInt(rows - 1)) * delta;
        if (p < cfg.tau or p * cost <= expected * delta) break;
        lengths[winner] += 1;
        expected += p;
    }
    return lengths;
}

test "MVT pooled budgets allow eight drafts or just a root at S=1..4" {
    const cfg = try (Config{}).withMvt("1", null);
    const scores = [_][]const f32{ &.{0.01}, &.{0.01}, &.{0.01}, &.{ 0.95, 0.90, 0.8, 0.7, 0.6, 0.5, 0.45, 0.44 } };
    for (1..5) |n| {
        const lens = mvtLengths(cfg, scores[4 - n ..]);
        try std.testing.expectEqual(@as(usize, 9), lens[n - 1]);
        for (lens[0 .. n - 1]) |len| try std.testing.expectEqual(@as(usize, 1), len);
    }
    // For an exact dyadic tie use delta=202: C(2)=3636=18*202. E=1.125 after a 1/8 gain,
    // hence the next threshold is exactly 1/16.
    const eqcfg: Config = .{ .mvt_delta = 202, .tau = 0.001 };
    const eq = mvtLengths(eqcfg, &.{&.{ 0.125, 0.0625 }});
    const up = mvtLengths(eqcfg, &.{&.{ 0.125, 0.06250001 }});
    try std.testing.expectEqual(@as(usize, 2), eq[0]);
    try std.testing.expectEqual(@as(usize, 3), up[0]);
}

test "heterogeneous packed masks and Engram suffixes are local to each stream" {
    var row0: usize = 0;
    for ([_]usize{ 1, 1, 6, 8 }, 0..) |len, stream| {
        var t = try build(Example{}, .{ .max_draft = 15, .tau = 0.001 }, @intCast(stream), 100 + stream, 5, 128, 144);
        t.len = len;
        const prefix = [_]i32{ -100, @as(i32, @intCast(stream)) - 10 };
        for (0..len) |r| {
            const packed_mask = @as(u32, t.mask[r]) << @intCast(row0);
            const allowed = ((@as(u32, 1) << @intCast(len)) - 1) << @intCast(row0);
            try std.testing.expectEqual(@as(u32, 0), packed_mask & ~allowed);
            var buf: [8]i32 = undefined;
            const suffix = t.suffix(&prefix, r, &buf);
            try std.testing.expectEqualSlices(i32, &prefix, suffix[0..2]);
            try std.testing.expectEqual(@as(i32, @intCast(stream)), suffix[2]);
            try std.testing.expectEqual(@as(i32, @intCast(t.tokens[r])), suffix[suffix.len - 1]);
        }
        row0 += len;
    }
    try std.testing.expectEqual(@as(usize, max_rows), row0);
}

pub const Arm = enum { linear, uniform, pooled };

/// One bucket per active stream count. Compare tokens / ns by exact cross
/// products. The first pass of each arm can include graph capture. Train on
/// eight subsequent complete rounds and refresh the controls periodically.
pub const Adaptive = struct {
    const Rate = struct {
        warm: bool = false,
        count: usize = 0,
        tokens: usize = 0,
        ns: u128 = 0,
        history: [sample_count]struct { tokens: usize = 0, ns: u64 = 0 } = @splat(.{}),

        fn beats(a: *const Rate, b: *const Rate) bool {
            return @as(u128, a.tokens) * b.ns > @as(u128, b.tokens) * a.ns;
        }
    };
    const arms = [_]Arm{ .linear, .uniform, .pooled };
    const sample_count = 8;
    rates: [3]Rate = @splat(.{}),
    rounds: usize = 0,

    pub fn choose(b: *const Adaptive) Arm {
        return b.select(true);
    }

    /// Boundaries use a calibrated winner but cannot supply a probe sample.
    pub fn activeArm(b: *const Adaptive) Arm {
        return b.select(false);
    }

    fn select(b: *const Adaptive, probe: bool) Arm {
        var best: Arm = .linear;
        for (arms, &b.rates) |arm, *r| {
            if (r.count < sample_count) return if (probe) arm else .pooled;
            if (r.beats(&b.rates[@backingInt(best)])) best = arm;
        }
        return best;
    }

    pub fn observe(b: *Adaptive, arm: Arm, tokens: usize, ns: u64) void {
        if (ns == 0 or tokens == 0 or tokens > max_rows) return;
        const r = &b.rates[@backingInt(arm)];
        if (!r.warm) {
            r.warm = true;
            return;
        }
        // Evict the exact contribution. Halving an odd token total
        // would bias ties and retain stale evidence after a regime change.
        const prev = &r.history[r.count % sample_count];
        r.ns = r.ns - prev.ns + ns;
        r.tokens = r.tokens - prev.tokens + tokens;
        prev.* = .{ .tokens = tokens, .ns = ns };
        r.count += 1;
        b.rounds += 1;
        if (b.rounds == 128) {
            // The first pass of a new epoch can still pay the previous
            // tree's commit and absorb costs, even with graphs already warm.
            for (&b.rates) |*rate| rate.* = .{ .warm = false };
            b.rounds = 0;
        }
    }
};

test "adaptive MVT preserves fixed startup, frame selection and hybrid bit" {
    const c: Config = .{ .max_streams = 4 };
    const fixed = try c.withMvt("1", null);
    try std.testing.expectEqualDeep(fixed, try c.withPolicy("1", null, "0"));
    try std.testing.expectEqualDeep(c, try c.withPolicy(null, null, null));
    const a = try c.withPolicy(null, null, "1");
    try std.testing.expectEqual(Config.agreement(fixed) | 8, Config.agreement(a));
    try std.testing.expectError(error.TreeConfigMismatch, Config.check(Config.agreement(a), Config.agreement(fixed)));
    try std.testing.expectError(error.BadTreeConfig, c.withPolicy(null, null, "yes"));
    try std.testing.expectEqual(@as(u8, 3), a.forFrame(0).streamBudget(4));
    try std.testing.expectEqual(@as(u8, 8), a.forFrame(0x5555).streamBudget(4));
}

test "adaptive selection includes both controls, ties, stale wins and regime changes" {
    for (1..5) |n| {
        for ([_]Arm{ .linear, .uniform, .pooled }) |best| {
            var b: Adaptive = .{};
            for (0..27) |_| {
                const arm = b.choose();
                b.observe(arm, if (arm == best) 2 * n else n, 1000);
            }
            try std.testing.expectEqual(best, b.choose());
            for (0..32) |_| b.observe(b.choose(), n, 10000);
            // Equal losing controls start at the same price. Recalibrate
            // under a sustained shift, where both tree paths lose.
            for (0..160) |_| {
                const arm = b.choose();
                b.observe(arm, n, if (arm == .linear) 100 else 500);
            }
            try std.testing.expectEqual(Arm.linear, b.choose());
        }
    }
    var b: Adaptive = .{};
    for (0..27) |_| b.observe(b.choose(), 4, 100);
    try std.testing.expectEqual(Arm.linear, b.choose());
    b.observe(.pooled, 16, 0);
    try std.testing.expectEqual(Arm.linear, b.choose());
}

test "adaptive prices exact rolling ties and drops stale pooled wins within eight samples" {
    for (1..5) |n| {
        var b: Adaptive = .{};
        for (0..27) |_| {
            const arm = b.choose();
            b.observe(arm, if (arm == .pooled) 2 * n else n, 1000);
        }
        try std.testing.expectEqual(Arm.pooled, b.choose());
        for (0..8) |i| {
            const arm = b.choose();
            try std.testing.expectEqual(Arm.pooled, arm);
            b.observe(arm, n, 1000);
            if (i == 7) try std.testing.expectEqual(Arm.linear, b.choose());
        }
        for (0..28) |i| {
            const tokens = n + @as(usize, @intFromBool(i % 5 == 0));
            b.observe(.linear, tokens, 1000 * tokens);
            b.observe(.uniform, tokens, 1000 * tokens);
            b.observe(.pooled, tokens, 1000 * tokens);
            if (i >= 7) try std.testing.expectEqual(Arm.linear, b.choose());
        }
    }
}

test "keyed targets match serial x1 across x1..x4, changing prefix lengths and ring wrap" {
    const sampling = @import("sampling.zig");
    const Source = struct {
        pub fn expand(_: @This(), _: u8, _: u32) !Top {
            return .{ .ids = .{ 1, 2, 0, 3 }, .probabilities = .{ 0.50, 0.28, 0.14, 0.07 } };
        }
    };
    const logits = [4][4]f32{ .{ 0, 0, 0, 0 }, .{ 0, 0, 0, 2 }, .{ 2, 0, 1, 0 }, .{ 0, 1, 2, 0 } };
    const q0 = 143;
    for ([_]f32{ 0, 0.7, 2 }) |temp| {
        for (0..64) |seed| {
            const sm: sampling.Sampling = .{ .seed = seed, .temperature = temp, .top_k = 4, .top_p = 1 };
            var serial: [64]u32 = undefined;
            var prev: u32 = 3;
            for (&serial, 0..) |*tok, i| {
                tok.* = @intCast(try sampling.sampleRow(&logits[prev], q0 + i + 1, sm));
                prev = tok.*;
            }
            for (1..5) |n| {
                var i: usize = 0;
                var pending: u32 = 3;
                while (i < serial.len) {
                    const cfg: Config = .{ .tau = 0.001, .max_draft = 15, .mvt_delta = 313 };
                    var t = try build(Source{}, cfg, pending, q0 + i, 5, 128, 144);
                    // Vary the other streams' demand, including root-only
                    // proposals and the maximum legal allocation for slot 0.
                    t.len = 1 + (seed + i * 7 + n) % (1 + @as(usize, cfg.streamBudget(n)));
                    var draws: [max_rows]u32 = undefined;
                    for (0..t.len) |r| draws[r] = @intCast(try sampling.sampleRow(&logits[t.tokens[r]], t.pos[r] + 1, sm));
                    const path = t.walk(draws[0..t.len], @min(max_commit, serial.len - i));
                    for (path.rows[0..path.len]) |r| {
                        try std.testing.expectEqual(serial[i], draws[r]);
                        i += 1;
                    }
                    pending = path.bonus;
                }
            }
        }
    }
}

test "r40 rate replay charges calibration to the first adaptive epoch" {
    // Measured aggregate tok/s in hundredths. Replay equal token counts
    // per arm to isolate policy overhead from context and capture noise.
    const Case = struct { n: usize, rates: [3]u64, best: Arm, epoch_ns: u64 };
    for ([_]Case{
        .{ .n = 1, .rates = .{ 7505, 8035, 7726 }, .best = .uniform, .epoch_ns = 1642756972 },
        .{ .n = 2, .rates = .{ 8656, 9402, 9043 }, .best = .uniform, .epoch_ns = 2810741023 },
        .{ .n = 4, .rates = .{ 12691, 11516, 12489 }, .best = .linear, .epoch_ns = 4162441168 },
    }) |case| {
        var b: Adaptive = .{};
        var elapsed: u64 = 0;
        for (0..131) |i| {
            const arm = b.choose();
            if (i >= 27) try std.testing.expectEqual(case.best, arm);
            const ns = 100 * std.time.ns_per_s * case.n / case.rates[@backingInt(arm)];
            b.observe(arm, case.n, ns);
            elapsed += ns;
        }
        try std.testing.expectEqual(case.epoch_ns, elapsed);
        try std.testing.expectEqual(@as(usize, 0), b.rounds);
    }
}

test "adaptive reset discards each arm's first observation before counting again" {
    var b: Adaptive = .{};
    for (0..131) |_| {
        const arm = b.choose();
        b.observe(arm, if (arm == .pooled) 8 else 4, 1000);
    }
    try std.testing.expectEqual(@as(usize, 0), b.rounds);
    for (Adaptive.arms, &b.rates, 0..) |arm, *rate, i| {
        try std.testing.expectEqual(arm, b.choose());
        try std.testing.expectEqual(Arm.pooled, b.activeArm());
        // A transition may still pay for committing the preceding tree.
        b.observe(arm, 16, 1_000_000);
        try std.testing.expect(rate.warm);
        try std.testing.expectEqual(@as(usize, 0), rate.count);
        try std.testing.expectEqual(@as(usize, 0), rate.tokens);
        try std.testing.expectEqual(@as(u128, 0), rate.ns);
        try std.testing.expectEqual(i * Adaptive.sample_count, b.rounds);
        for (0..Adaptive.sample_count) |_| b.observe(b.choose(), 4, 1000);
        try std.testing.expectEqual(Adaptive.sample_count, rate.count);
        try std.testing.expectEqual(4 * Adaptive.sample_count, rate.tokens);
        try std.testing.expectEqual(1000 * Adaptive.sample_count, rate.ns);
    }
    try std.testing.expectEqual(Arm.linear, b.choose());
    try std.testing.expectEqual(Arm.linear, b.activeArm());
}
