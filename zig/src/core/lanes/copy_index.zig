//! A solo stream's speculative source. Buckets contain successor offsets, never
//! pointers into the growing context. Collisions can only discard a proposal.
const std = @import("std");

pub const max_rows = 48;

pub const Config = struct {
    rows: u8 = 0,
    match: u8 = 8,

    pub fn parse(rows: ?[]const u8, match: ?[]const u8) !Config {
        const n = try decimal(rows orelse "0");
        const k = try decimal(match orelse "8");
        if (n == 1 or n > max_rows or k < 4 or k > 64) return error.BadCopyConfig;
        return .{ .rows = n, .match = k };
    }

    /// Bucket cuts and short source tails use eager execution on both ranks.
    pub fn captureWidth(cfg: Config, rows: usize) bool {
        return cfg.rows != 0 and (rows == @min(16, cfg.rows) or rows == @min(32, cfg.rows) or rows == cfg.rows);
    }

    fn decimal(s: []const u8) !u8 {
        if (s.len == 0) return error.BadCopyConfig;
        for (s) |c| if (!std.ascii.isDigit(c)) return error.BadCopyConfig;
        return std.fmt.parseInt(u8, s, 10) catch error.BadCopyConfig;
    }
};

const Bucket = struct { first: u32 = 0, last: u32 = 0 };
const Index = struct {
    buckets: []Bucket = &.{},
    indexed: usize = 4,
    // Last aligned source position and transcript length, also useful across a short edit.
    cursor: usize = 0,
    context_at: usize = 0,

    fn slot(tokens: []const u32, end: usize, n: usize) usize {
        const key = std.mem.sliceAsBytes(tokens[end - 4 .. end]);
        return @intCast(std.hash.Wyhash.hash(0, key) & (n - 1));
    }

    fn extend(idx: *Index, a: std.mem.Allocator, tokens: []const u32) !void {
        if (idx.indexed >= tokens.len) return;
        if (idx.buckets.len == 0) {
            const n = std.math.ceilPowerOfTwoAssert(usize, std.math.clamp(tokens.len, 256, 1 << 17));
            idx.buckets = try a.alloc(Bucket, n);
            @memset(idx.buckets, .{});
        }
        // Only index a gram once it has an actual successor.
        while (idx.indexed < tokens.len) : (idx.indexed += 1) {
            const b = &idx.buckets[slot(tokens, idx.indexed, idx.buckets.len)];
            if (b.first == 0) b.first = @intCast(idx.indexed);
            b.last = @intCast(idx.indexed);
        }
    }

    fn find(idx: *Index, source: []const u32, context: []const u32, match: usize, limit: usize) []const u32 {
        if (idx.buckets.len == 0) return &.{};
        const tail = context[context.len - match ..];
        const cursor = if (idx.cursor != 0 and context.len >= idx.context_at) idx.cursor + (context.len - idx.context_at) else 0;
        const b = idx.buckets[slot(tail, tail.len, idx.buckets.len)];
        var best: []const u32 = &.{};
        for ([_]usize{ cursor, b.last, b.first }) |end| {
            if (end < tail.len or end >= source.len) continue;
            const size = @min(limit, source.len - end);
            if (size > best.len and std.mem.eql(u32, tail, source[end - tail.len .. end])) {
                best = source[end..][0..size];
                idx.cursor = end;
                idx.context_at = context.len;
                if (size == limit) break;
            }
        }
        return best;
    }
};

pub const Matcher = struct {
    predicted: Index = .{},
    history: Index = .{},
    width: usize = 16,
    resume_at: usize = 0,
    misses: u3 = 0,

    pub fn used(m: *const Matcher) bool {
        return m.predicted.cursor != 0 or m.history.cursor != 0;
    }

    pub fn deinit(m: *Matcher, a: std.mem.Allocator) void {
        a.free(m.predicted.buckets);
        a.free(m.history.buckets);
        m.* = .{};
    }

    pub fn propose(m: *Matcher, a: std.mem.Allocator, cfg: Config, prediction: []const u32, context: []const u32, room: usize) ![]const u32 {
        const limit = @min(cfg.rows, m.width, room) -| 1;
        if (context.len < cfg.match or context.len < m.resume_at or limit == 0) return &.{};
        try m.predicted.extend(a, prediction);
        const first = m.predicted.find(prediction, context, cfg.match, limit);
        if (first.len != 0) {
            m.misses = 0;
            return first;
        }
        try m.history.extend(a, context);
        const found = m.history.find(context, context, cfg.match, limit);
        if (found.len == 0) {
            m.width = 16;
            m.resume_at = context.len + (@as(usize, 1) << m.misses);
            m.misses = @min(3, m.misses + 1);
        } else m.misses = 0;
        return found;
    }

    pub fn observe(m: *Matcher, cfg: Config, proposed: usize, accepted: usize, len: usize) void {
        if (accepted == proposed) {
            m.width = @min(cfg.rows, m.width * 2);
        } else {
            m.width = 16;
            m.misses = 0;
            // A mismatch usually marks an edit. Let a fresh suffix form.
            m.resume_at = len + cfg.match;
        }
    }
};

test "indexed successors prefer prediction and only extend committed history" {
    const a = std.testing.allocator;
    var m: Matcher = .{};
    defer m.deinit(a);
    const cfg = try Config.parse("48", "4");
    const context = [_]u32{ 1, 2, 3, 4, 10, 11, 1, 2, 3, 4, 10, 11, 12 };
    const pred = [_]u32{ 1, 2, 3, 4, 99 };
    try std.testing.expectEqualSlices(u32, &.{99}, try m.propose(a, cfg, &pred, context[0..10], 16));
    var h: Matcher = .{};
    defer h.deinit(a);
    try std.testing.expectEqualSlices(u32, context[4..10], try h.propose(a, cfg, &.{}, context[0..10], 16));
    try std.testing.expectEqualSlices(u32, context[5..11], try h.propose(a, cfg, &.{}, context[0..11], 16));
    try std.testing.expectEqual(@as(usize, 11), h.history.indexed);
    // Four matching final IDs with a different predecessor cannot satisfy five.
    const five = try Config.parse("48", "5");
    try std.testing.expectEqual(@as(usize, 0), (try h.propose(a, five, &.{}, context[0..10], 16)).len);
}

test "copy configuration bounds and adaptive width" {
    const cfg = try Config.parse("48", null);
    try std.testing.expectEqual(@as(u8, 8), cfg.match);
    for (2..49) |width| {
        const c: Config = .{ .rows = @intCast(width) };
        for (1..49) |r| try std.testing.expectEqual(r == width or (r <= width and (r == 16 or r == 32)), c.captureWidth(r));
    }
    for ([_][]const u8{ "", "-1", "1", "49", "+48", "4_8", " 48" }) |bad| try std.testing.expectError(error.BadCopyConfig, Config.parse(bad, null));
    for ([_][]const u8{ "0", "3", "65", "x" }) |bad| try std.testing.expectError(error.BadCopyConfig, Config.parse("16", bad));
    var m: Matcher = .{};
    try std.testing.expectEqual(@as(usize, 16), m.width);
    m.observe(cfg, 15, 15, 23);
    try std.testing.expectEqual(@as(usize, 32), m.width);
    m.observe(cfg, 31, 31, 55);
    try std.testing.expectEqual(@as(usize, 48), m.width);
    m.observe(cfg, 47, 0, 56);
    try std.testing.expectEqual(@as(usize, 16), m.width);
    try std.testing.expectEqual(@as(usize, 64), m.resume_at);
}

test "cold misses poll at most once per eight new tokens and catch up the context at the next probe" {
    const a = std.testing.allocator;
    var matcher: Matcher = .{};
    defer matcher.deinit(a);
    const cfg = try Config.parse("48", "4");
    var ids: [32]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(i);
    for ([_]usize{ 5, 6, 8, 12 }) |n| try std.testing.expectEqual(0, (try matcher.propose(a, cfg, &.{}, ids[0..n], 48)).len);
    try std.testing.expectEqual(20, matcher.resume_at);
    try std.testing.expectEqual(0, (try matcher.propose(a, cfg, &.{}, ids[0..19], 48)).len);
    try std.testing.expectEqual(12, matcher.history.indexed);
    @memcpy(ids[16..20], ids[0..4]);
    try std.testing.expectEqual(ids[4], (try matcher.propose(a, cfg, &.{}, ids[0..20], 48))[0]);
    try std.testing.expectEqual(20, matcher.history.indexed);
}
