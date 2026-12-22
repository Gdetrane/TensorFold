//! Exact cycles in committed output. The stream already owns the token history.
const std = @import("std");

pub const Config = struct {
    min_tokens: u32 = 192,
    min_reps: u32 = 8,
    max_period: u32 = 64,
    p1_min: u32 = 64,
};

pub const Hit = struct {
    period: u32,
    reps: u32,
    repeated_tokens: u32,
    total_tokens: u32,
};

/// Check the suffix ending at the token just committed. Report the shortest
/// matching period and count only complete copies within the tested suffix.
pub fn check(out: []const u32, cfg: Config) ?Hit {
    const n = std.math.cast(u32, out.len) orelse return null;
    if (n < 2 or cfg.max_period == 0) return null;

    const need1 = @max(cfg.p1_min, cfg.min_reps);
    if (need1 >= 2 and n >= need1 and out[n - 1] == out[n - 2] and
        std.mem.eql(u32, out[n - need1 .. n - 1], out[n - need1 + 1 ..]))
    {
        return .{ .period = 1, .reps = need1, .repeated_tokens = need1, .total_tokens = n };
    }

    var p: u32 = 2;
    while (p <= cfg.max_period and p < n) : (p += 1) {
        // Widen before multiplying, even for overrides larger than the context.
        const wide = @max(cfg.min_tokens, @as(u64, cfg.min_reps) * p);
        if (wide > n or wide <= p) break;
        const need: u32 = @intCast(wide);
        if (out[n - 1] != out[n - 1 - p]) continue;
        if (need - p >= 2 and out[n - 2] != out[n - 2 - p]) continue;
        if (std.mem.eql(u32, out[n - need .. n - p], out[n - need + p ..])) {
            return .{ .period = p, .reps = need / p, .repeated_tokens = need, .total_tokens = n };
        }
    }
    return null;
}

test "rep guard requires 64 identical tokens" {
    const ids: [64]u32 = @splat(7);
    try std.testing.expectEqual(null, check(ids[0..63], .{}));
    try std.testing.expectEqual(Hit{ .period = 1, .reps = 64, .repeated_tokens = 64, .total_tokens = 64 }, check(&ids, .{}).?);
}

test "rep guard enforces both thresholds and the period limit" {
    var ids: [1024]u32 = undefined;
    for ([_]u32{ 4, 32, 64, 65 }, [_]u32{ 192, 256, 512, 520 }) |p, n| {
        for (&ids, 0..) |*id, i| id.* = @intCast(i % p);
        try std.testing.expectEqual(null, check(ids[0 .. n - p], .{}));
        try std.testing.expectEqual(null, check(ids[0 .. n - 1], .{}));
        if (p == 65) {
            try std.testing.expectEqual(null, check(&ids, .{}));
            continue;
        }
        try std.testing.expectEqual(Hit{ .period = p, .reps = n / p, .repeated_tokens = n, .total_tokens = n }, check(ids[0..n], .{}).?);
        // Matching trailing pairs alone do not prove a cycle.
        ids[1] += 100;
        try std.testing.expectEqual(null, check(ids[0..n], .{}));
    }
}

test "rep guard handles overrides, fractional cycles and extreme bounds" {
    var ids: [24]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(i % 3);
    const cfg: Config = .{ .min_tokens = 13, .min_reps = 4 };
    try std.testing.expectEqual(null, check(ids[0..12], cfg));
    try std.testing.expectEqual(Hit{ .period = 3, .reps = 4, .repeated_tokens = 13, .total_tokens = 13 }, check(ids[0..13], cfg).?);
    try std.testing.expectEqual(null, check(ids[0..14], .{ .min_tokens = 13, .min_reps = 5 }));
    try std.testing.expectEqual(5, check(ids[0..15], .{ .min_tokens = 13, .min_reps = 5 }).?.reps);
    try std.testing.expectEqual(null, check(&ids, .{ .min_tokens = 13, .min_reps = 4, .max_period = 2 }));
    try std.testing.expectEqual(6, check(&@as([6]u32, @splat(9)), .{ .p1_min = 4, .min_reps = 6 }).?.reps);
    const max = std.math.maxInt(u32);
    try std.testing.expectEqual(null, check(&ids, .{ .min_tokens = 1, .min_reps = max, .max_period = max }));
    try std.testing.expectEqual(null, check(&ids, .{ .min_tokens = max, .max_period = max }));
    try std.testing.expectEqual(null, check(&.{}, .{}));
    try std.testing.expectEqual(null, check(&.{1}, .{ .p1_min = 0, .min_reps = 0 }));
    try std.testing.expectEqual(2, check(&.{ 1, 2, 1 }, .{ .min_tokens = 3, .min_reps = 1 }).?.period);
}

test "rep guard catches S8-shaped tag, XML, DSML and UTF-8 token cycles at onset plus 192" {
    // Representative token IDs, independent of any particular tokenizer.
    for ([_]u32{ 3, 4, 5, 6, 16, 2 }, [_]u32{ 11, 11, 321, 0, 0, 0 }) |p, prefix| {
        var ids: [321 + 192]u32 = undefined;
        for (ids[0..prefix], 0..) |*id, i| id.* = @intCast(1000 + i);
        const n = prefix + 192;
        for (ids[prefix..n], 0..) |*id, i| id.* = @intCast(100_000 + i % p);
        for (1..n) |k| try std.testing.expectEqual(null, check(ids[0..k], .{}));
        try std.testing.expectEqual(Hit{ .period = p, .reps = 192 / p, .repeated_tokens = 192, .total_tokens = n }, check(ids[0..n], .{}).?);
    }
}
