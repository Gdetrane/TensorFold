//! TF_DS_HYBRID_SPARK=1 prices indexed copy drafts on rank 0. The verifier still draws every target row.
//! The logistic coefficients and cost slopes follow TensorFold 1.4.2 hybrid_spark.zig.
const std = @import("std");

pub const max_rows = 64;
const beta = [_]f64{ -0.220, 0.210, 0.360, 0.460, 0.530, 0.585, 0.630, 0.670, 0.700, 0.725, 0.748, 0.768, 0.785, 0.799, 0.811 };

pub const Features = struct {
    /// Length of the matching suffix, including the extension past position 15 (upstream copy_len_m).
    match: usize,
    agree: bool,

    fn band(f: Features) usize {
        return if (f.match >= 32) 3 else if (f.match >= 16) 2 else if (f.match >= 8) 1 else 0;
    }

    fn priors(f: Features, out: []f64) void {
        const n: f64 = @floatFromInt(std.math.clamp(f.match, 1, 15));
        const m: f64 = @floatFromInt(std.math.clamp(f.match, 15, 256));
        const log_m = @log(m / 15.0);
        for (out, 0..) |*p, pos| {
            const first = pos == 0;
            var logit = beta[@min(pos, beta.len - 1)] + (if (first) @as(f64, -0.0893) else -0.0001) * (n - 5);
            if (f.agree) logit += 1.2455;
            if (f.match >= 15) logit += if (first) 1.1998 + 2.0118 * log_m else 0.1322 + 1.8333 * log_m;
            p.* = std.math.clamp(1.0 / (1.0 + @exp(-logit)), 0.01, 0.995);
        }
    }
};

/// Price the same continuation the indexed-copy planner will consume. Its cursor makes
/// the planner's second lookup a single suffix check, including prediction-first precedence.
pub const Policy = struct {
    history: History = .{},
    last: Features = .{ .match = 0, .agree = false },

    pub fn room(p: *Policy, gpa: std.mem.Allocator, matcher: *@import("lanes").copy_index.Matcher, cfg: @import("lanes").copy_index.Config, prediction: []const u32, context: []const u32, limit: usize, prices: *const Prices) !usize {
        if (limit < 2 or context.len < cfg.match or context.len < matcher.resume_at) return 0;
        const old_prediction = .{ matcher.predicted.cursor, matcher.predicted.context_at };
        const old_history = .{ matcher.history.cursor, matcher.history.context_at };
        const old_width = matcher.width;
        errdefer matcher.width = old_width;
        matcher.width = cfg.rows;
        const offer = try matcher.propose(gpa, cfg, prediction, context, limit);
        if (offer.len == 0) return 0;
        const pred_end = matcher.predicted.cursor;
        const from_prediction = pred_end < prediction.len and offer.ptr == prediction[pred_end..].ptr;
        const source = if (from_prediction) prediction else context;
        const idx = if (from_prediction) matcher.predicted else matcher.history;
        const end = idx.cursor;
        const match = matchingSuffix(source, context, end);
        // The stock index keeps the first and last occurrence in each four-token hash bucket.
        // Validate every alternative's actual suffix, including the cursor from the previous round.
        const gram = std.mem.sliceAsBytes(context[context.len - 4 ..]);
        const bucket = idx.buckets[std.hash.Wyhash.hash(0, gram) & (idx.buckets.len - 1)];
        const previous = if (from_prediction) old_prediction else old_history;
        const old_cursor = if (previous[0] != 0 and context.len >= previous[1]) previous[0] + (context.len - previous[1]) else 0;
        var runner_match: usize = 0;
        var agree = true; // upstream also credits a unique match
        for ([_]usize{ bucket.last, bucket.first, old_cursor }) |alt| {
            if (alt == end or alt >= source.len) continue;
            const n = matchingSuffix(source, context, alt);
            if (n >= cfg.match and n > runner_match) {
                runner_match = n;
                agree = source[alt] == offer[0];
            }
        }
        p.last = .{ .match = match, .agree = agree };
        const k = p.history.depth(p.last, prices, offer.len);
        if (k == 0) {
            // Matcher.used() affects stop handling. A priced-out lookup never consumed a copy.
            matcher.predicted.cursor, matcher.predicted.context_at = old_prediction;
            matcher.history.cursor, matcher.history.context_at = old_history;
        }
        return 1 + k;
    }

    pub fn observe(p: *Policy, proposal: []const u32, draws: []const u32) void {
        const accepted = std.mem.findDiff(u32, proposal, draws[0..proposal.len]) orelse proposal.len;
        p.history.observe(p.last, accepted, proposal.len);
    }
};

fn matchingSuffix(source: []const u32, context: []const u32, end: usize) usize {
    const limit = @min(end, context.len, 256);
    var n: usize = 0;
    while (n < limit and source[end - n - 1] == context[context.len - n - 1]) n += 1;
    return n;
}

pub const Prices = [max_rows]f64;

/// Keep all supplied timings. Continue their early marginal cost at 65% after row 16 and 50% after row 32.
pub fn verifyPrices(measured: []const f64) Prices {
    std.debug.assert(measured.len > 0);
    var prices: Prices = undefined;
    const n = @min(measured.len, prices.len);
    @memcpy(prices[0..n], measured[0..n]);
    const lo = @min(7, n -| 2);
    const hi = @min(15, n - 1);
    const slope = if (hi > lo) @max(0.0, (prices[hi] - prices[lo]) / @as(f64, @floatFromInt(hi - lo))) else 0;
    for (n..prices.len) |i| {
        const scale: f64 = if (i < 16) 1 else if (i < 32) 0.65 else 0.5;
        prices[i] = prices[i - 1] + slope * scale;
    }
    return prices;
}

const Evidence = struct {
    accepted: f64 = 0,
    trials: f64 = 0,

    fn probability(e: Evidence, prior: f64) f64 {
        return std.math.clamp((e.accepted + 2 * prior) / (e.trials + 2), 0.01, 0.995);
    }
};

pub const History = struct {
    bands: [4]Evidence = @splat(.{}),

    /// Number of copied tokens maximizing expected committed tokens per verify millisecond.
    pub fn depth(h: History, features: Features, prices: *const Prices, available: usize) usize {
        var probs: [max_rows - 1]f64 = undefined;
        const qs = probs[0..@min(available, probs.len)];
        features.priors(qs);
        const evidence = h.bands[features.band()];
        var best: usize = 0;
        var rate = 1.0 / prices[0];
        var expected: f64 = 1;
        var survival: f64 = 1;
        for (qs, 1..) |prior, k| {
            survival *= evidence.probability(prior);
            expected += survival;
            const candidate = expected / prices[k];
            if (candidate > rate) {
                best = k;
                rate = candidate;
            }
        }
        return best;
    }

    /// Only drafts through the first mismatch were judged by the target.
    pub fn observe(h: *History, features: Features, accepted: usize, proposed: usize) void {
        std.debug.assert(accepted <= proposed);
        if (proposed == 0) return;
        const e = &h.bands[features.band()];
        const wins: f64 = @floatFromInt(accepted);
        e.accepted = 0.85 * e.accepted + wins;
        e.trials = 0.85 * e.trials + wins + @as(f64, if (accepted < proposed) 1 else 0);
    }
};

test "price the indexed winner against distinct successor offsets; a skipped offer stays unused" {
    const index = @import("lanes").copy_index;
    const cfg = try index.Config.parse("48", "8");
    const context = [_]u32{ 99, 1, 2, 3, 4, 5, 6, 7, 8 };
    var pred = [_]u32{ 99, 1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 21, 1, 2, 3, 4, 5, 6, 7, 8, 42 };
    const a = std.testing.allocator;
    for ([_]bool{ false, true }) |agree| {
        if (agree) pred[pred.len - 1] = 11;
        var matcher: index.Matcher = .{};
        defer matcher.deinit(a);
        var p: Policy = .{};
        const cap = try p.room(a, &matcher, cfg, &pred, &context, 48, &verifyPrices(&.{ 1, 1e5 }));
        try std.testing.expectEqual(1, cap);
        try std.testing.expect(!matcher.used());
        try std.testing.expectEqual(Features{ .match = 9, .agree = agree }, p.last);
        const width = try p.room(a, &matcher, cfg, &pred, &context, 48, &verifyPrices(&.{10}));
        const offer = try matcher.propose(a, cfg, &pred, &context, width);
        try std.testing.expectEqual(11, offer[0]);
        try std.testing.expectEqual(width - 1, offer.len);
    }
}

test "Hybrid Spark position priors, extension and runner-up agreement" {
    var p: [24]f64 = undefined;
    (Features{ .match = 5, .agree = false }).priors(&p);
    try std.testing.expectApproxEqAbs(1 / (1 + @exp(@as(f64, 0.220))), p[0], 1e-14);
    try std.testing.expectApproxEqAbs(1 / (1 + @exp(@as(f64, -0.210))), p[1], 1e-14);
    try std.testing.expectEqual(p[14], p[23]);
    (Features{ .match = 15, .agree = true }).priors(&p);
    try std.testing.expectApproxEqAbs(1 / (1 + @exp(@as(f64, -1.3323))), p[0], 1e-14);
    (Features{ .match = 256, .agree = true }).priors(&p);
    try std.testing.expectEqual(0.995, p[0]);
}

test "copy depth prices both knees, preserves measured rows and respects the live row cap" {
    var measured: [16]f64 = undefined;
    for (&measured, 0..) |*v, i| v.* = 20 + 2 * @as(f64, @floatFromInt(i));
    const prices = verifyPrices(&measured);
    try std.testing.expectEqualSlices(f64, &measured, prices[0..16]);
    try std.testing.expectApproxEqAbs(1.3, prices[31] - prices[30], 1e-12);
    try std.testing.expectApproxEqAbs(1.0, prices[32] - prices[31], 1e-12);
    try std.testing.expectApproxEqAbs(1.0, prices[63] - prices[62], 1e-12);
    const h: History = .{};
    const f: Features = .{ .match = 256, .agree = true };
    for ([_]usize{ 1, 16, 32, 48, 64 }) |rows| try std.testing.expectEqual(rows - 1, h.depth(f, &prices, rows - 1));
    try std.testing.expectEqual(63, h.depth(f, &prices, 256));
}

test "per-band Beta-Binomial updates count one rejection and discount old evidence" {
    var h: History = .{};
    const f: Features = .{ .match = 32, .agree = true };
    const prior = h.bands[3].probability(0.7);
    try std.testing.expectEqual(0.7, prior);
    h.observe(f, 3, 47);
    try std.testing.expectEqual(4.0, h.bands[3].trials);
    try std.testing.expectApproxEqAbs((3.0 + 1.4) / 6.0, h.bands[3].probability(prior), 1e-14);
    h.observe(f, 1, 1);
    try std.testing.expectEqual(0.85 * 4 + 1, h.bands[3].trials);
    try std.testing.expectEqual(0.0, h.bands[2].trials);
    const prices = verifyPrices(&.{ 20, 22 });
    const before = h.depth(f, &prices, 47);
    for (0..20) |_| h.observe(f, 0, 47);
    try std.testing.expect(h.depth(f, &prices, 47) < before);
}
