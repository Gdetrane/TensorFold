//! Copy proposals from a stream's own context (Python SuffixLookupProposer) behind a small proposer interface.
const std = @import("std");
const Allocator = std.mem.Allocator;

/// What the round loop asks of a proposer: a copied continuation, its evidence, and how it fared.
pub const Proposer = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        propose: *const fn (ptr: *anyopaque, context: []const u32, max_draft: i64) anyerror![]const u32,
        last_match: *const fn (ptr: *anyopaque) i64,
        observe: ?*const fn (ptr: *anyopaque, proposed: i64, accepted: i64) void = null,
    };

    /// Tokens valid until the next `propose`.
    pub fn propose(p: Proposer, context: []const u32, max_draft: i64) ![]const u32 {
        return p.vtable.propose(p.ptr, context, max_draft);
    }

    pub fn lastMatch(p: Proposer) i64 {
        return p.vtable.last_match(p.ptr);
    }

    pub fn observe(p: Proposer, proposed: i64, accepted: i64) void {
        if (p.vtable.observe) |f| f(p.ptr, proposed, accepted);
    }
};

pub const max_ngram = 8;
const Key = [max_ngram]u32;

pub const Params = struct {
    ngram: usize = 3,
    min_match: i64 = 6,
    max_extension: i64 = 64,
    silence_rounds: i64 = 16,
    window: usize = 4,
    confident_match: i64 = 24,
};

// Bucket heads and links are exclusive token offsets. Zero is never a valid
// end. A collision costs a comparison, never a false proposal. Grow both
// arrays geometrically so a one-token append usually just writes two words.
const Chain = struct {
    width: usize = 0,
    head: []u32 = &.{},
    prev: std.ArrayList(u32) = .empty,

    fn deinit(c: *Chain, a: Allocator) void {
        a.free(c.head);
        c.prev.deinit(a);
        c.* = .{};
    }

    fn bucket(c: *const Chain, ids: []const u32, end: usize) usize {
        const bytes = std.mem.sliceAsBytes(ids[end - c.width .. end]);
        return @intCast(std.hash.Wyhash.hash(0, bytes) & (c.head.len - 1));
    }

    fn extend(c: *Chain, a: Allocator, ids: []const u32) !void {
        if (c.prev.items.len == ids.len) return;
        try c.prev.ensureTotalCapacity(a, ids.len);
        if (ids.len > c.head.len) {
            const size = std.math.ceilPowerOfTwoAssert(usize, @max(256, ids.len + 1));
            const head = try a.alloc(u32, size);
            @memset(head, 0);
            a.free(c.head);
            c.head = head;
            c.prev.clearRetainingCapacity();
        }
        const start = @max(c.prev.items.len + 1, c.width);
        c.prev.items.len = ids.len;
        for (start..ids.len + 1) |end| {
            const h = &c.head[c.bucket(ids, end)];
            c.prev.items[end - 1] = h.*;
            h.* = @intCast(end);
        }
    }
};

const Match = struct { len: i64 = 0, end: usize = 0 };

/// Continuations backed by enough matching context; silent for a while after a run of rejected proposals.
pub const SuffixLookup = struct {
    gpa: Allocator,
    params: Params,
    index: std.AutoHashMapUnmanaged(Key, std.ArrayList(u32)) = .empty,
    flat: bool,
    chains: [4]Chain = @splat(.{}),
    indexed: usize = 0,
    last_key: Key = undefined,
    recent: std.ArrayList(i64) = .empty,
    silent_for: i64 = 0,
    out: std.ArrayList(u32) = .empty,
    proposals: i64 = 0,
    proposed_tokens: i64 = 0,
    judged_tokens: i64 = 0,
    accepted_tokens: i64 = 0,
    silenced_rounds: i64 = 0,
    last_match: i64 = 0,
    last_confident: bool = false,

    pub fn init(gpa: Allocator, params: Params) !SuffixLookup {
        if (params.ngram < 1 or params.ngram > max_ngram) return error.BadNgram;
        if (params.min_match < @as(i64, @intCast(params.ngram))) return error.MinMatchBelowNgram;
        var p = params;
        p.window = @max(1, p.window);
        const flag = if (@import("builtin").link_libc) std.c.getenv("TF_DS_SUFFIX_FLAT") else null;
        return .{ .gpa = gpa, .params = p, .flat = flag != null and std.mem.eql(u8, std.mem.span(flag.?), "1") };
    }

    pub fn deinit(s: *SuffixLookup) void {
        s.clearIndex();
        s.index.deinit(s.gpa);
        s.recent.deinit(s.gpa);
        s.out.deinit(s.gpa);
    }

    pub fn proposer(s: *SuffixLookup) Proposer {
        return .{ .ptr = s, .vtable = &vtable };
    }

    pub const vtable: Proposer.VTable = .{ .propose = proposeFn, .last_match = lastMatchFn, .observe = observeFn };

    fn proposeFn(ptr: *anyopaque, context: []const u32, max_draft: i64) anyerror![]const u32 {
        const s: *SuffixLookup = @ptrCast(@alignCast(ptr));
        return s.propose(context, max_draft);
    }

    fn lastMatchFn(ptr: *anyopaque) i64 {
        const s: *SuffixLookup = @ptrCast(@alignCast(ptr));
        return s.last_match;
    }

    fn observeFn(ptr: *anyopaque, proposed: i64, accepted: i64) void {
        const s: *SuffixLookup = @ptrCast(@alignCast(ptr));
        s.observe(proposed, accepted) catch {};
    }

    fn clearIndex(s: *SuffixLookup) void {
        for (&s.chains) |*chain| chain.deinit(s.gpa);
        var it = s.index.valueIterator();
        while (it.next()) |list| list.deinit(s.gpa);
        s.index.clearRetainingCapacity();
    }

    fn keyAt(s: *const SuffixLookup, context: []const u32, end: usize) Key {
        var key: Key = @splat(0xFFFF_FFFF);
        const n = s.params.ngram;
        @memcpy(key[0..n], context[end - n .. end]);
        return key;
    }

    fn extend(s: *SuffixLookup, context: []const u32) !void {
        const n = s.params.ngram;
        var position = @max(s.indexed, n - 1);
        while (position < context.len) : (position += 1) {
            const got = try s.index.getOrPut(s.gpa, s.keyAt(context, position + 1));
            if (!got.found_existing) got.value_ptr.* = .empty;
            try got.value_ptr.append(s.gpa, @intCast(position));
        }
    }

    fn matchLength(s: *const SuffixLookup, context: []const u32, end: usize) i64 {
        const len: i64 = @intCast(context.len);
        const e: i64 = @intCast(end);
        var length: i64 = 0;
        const limit = @min(s.params.max_extension, e);
        while (length < limit and context[@intCast(e - 1 - length)] == context[@intCast(len - 1 - length)]) {
            length += 1;
            if (len - 1 - length < 0) break;
        }
        return length;
    }

    // After 32 recent probes, only a suffix longer than the best seen
    // can change the answer (ties go to the newest). Lazily index that
    // length and reuse it across rounds. Cap the extra indexes, then
    // finish the current chain exactly if no refinement is available.
    fn flatMatch(s: *SuffixLookup, ids: []const u32) !Match {
        var best: Match = .{};
        var chain = &s.chains[0];
        chain.width = s.params.ngram;
        var end_limit = ids.len;
        outer: while (true) {
            const width = chain.width;
            try chain.extend(s.gpa, ids);
            // The final gram is the query itself, already at the head.
            var end: usize = chain.prev.items[ids.len - 1];
            var probes: usize = 0;
            while (end != 0 and end > best.len) : (end = chain.prev.items[end - 1]) {
                if (end >= end_limit) continue;
                if (std.mem.eql(u32, ids[end - width .. end], ids[ids.len - width ..])) {
                    const len = s.matchLength(ids, end);
                    if (len > best.len) best = .{ .len = len, .end = end };
                    if (len >= s.params.max_extension) return best;
                }
                probes += 1;
                if (probes == 32 and best.len >= width and end > best.len + 1) {
                    const longer: usize = @intCast(best.len + 1);
                    for (&s.chains) |*c| {
                        if (c.width != 0 and c.width != longer) continue;
                        chain = c;
                        chain.width = longer;
                        end_limit = end;
                        continue :outer;
                    }
                }
            }
            return best;
        }
    }

    fn mapMatch(s: *SuffixLookup, context: []const u32) !Match {
        try s.extend(context);
        const positions = s.index.get(s.keyAt(context, context.len)).?.items;
        var best: Match = .{};
        var i = positions.len;
        while (i > 0) {
            i -= 1;
            const end = positions[i] + 1;
            if (end >= context.len) continue;
            const length = s.matchLength(context, end);
            if (length > best.len) {
                best = .{ .len = length, .end = end };
                if (length >= s.params.max_extension) break;
            }
        }
        return best;
    }

    /// Python `propose`: the copied continuation (owned by the proposer until the next call), or empty.
    pub fn propose(s: *SuffixLookup, context: []const u32, max_draft: i64) ![]const u32 {
        const n = s.params.ngram;
        s.out.clearRetainingCapacity();
        if (max_draft <= 0 or context.len < n + 1) return s.out.items;
        if (s.silent_for > 0) {
            s.silent_for -= 1;
            s.silenced_rounds += 1;
            return s.out.items;
        }
        // the context changed underneath the index (a new request): rebuild it
        const changed = s.indexed > context.len or (s.indexed != 0 and !std.mem.eql(u32, &s.keyAt(context, s.indexed), &s.last_key));
        if (changed) {
            s.clearIndex();
            s.indexed = 0;
        }
        errdefer {
            s.clearIndex();
            s.indexed = 0;
        }
        const best = if (s.flat) try s.flatMatch(context) else try s.mapMatch(context);
        s.indexed = context.len;
        s.last_key = s.keyAt(context, s.indexed);
        s.last_confident = false;
        s.last_match = best.len;
        if (best.len < s.params.min_match) return s.out.items;
        s.last_confident = best.len >= s.params.confident_match;
        const from = best.end;
        const to = @min(context.len, from + @as(usize, @intCast(max_draft)));
        try s.out.appendSlice(s.gpa, context[from..to]);
        if (s.out.items.len > 0) {
            s.proposals += 1;
            s.proposed_tokens += @intCast(s.out.items.len);
        }
        return s.out.items;
    }

    pub fn observe(s: *SuffixLookup, proposed: i64, accepted: i64) !void {
        s.judged_tokens += proposed;
        s.accepted_tokens += accepted;
        if (proposed <= 0) return;
        try s.recent.append(s.gpa, accepted);
        if (s.recent.items.len > s.params.window) {
            const drop = s.recent.items.len - s.params.window;
            std.mem.copyForwards(i64, s.recent.items, s.recent.items[drop..]);
            s.recent.shrinkRetainingCapacity(s.params.window);
        }
        if (s.recent.items.len >= s.params.window and std.mem.max(i64, s.recent.items) == 0) {
            s.silent_for = s.params.silence_rounds;
            s.recent.clearRetainingCapacity();
        }
    }
};

test "suffix lookup copies the continuation after a repeated n-gram" {
    const gpa = std.testing.allocator;
    var s = try SuffixLookup.init(gpa, .{ .ngram = 2, .min_match = 2 });
    defer s.deinit();
    const ctx = [_]u32{ 1, 2, 3, 4, 5, 9, 1, 2, 3 };
    const got = try s.propose(&ctx, 3);
    try std.testing.expectEqualSlices(u32, &.{ 4, 5, 9 }, got);
    try std.testing.expectEqual(@as(i64, 3), s.last_match);
}

test "flat suffix parity across reindex, ties, suppression, and all gram sizes" {
    const a = std.testing.allocator;
    var rng = std.Random.DefaultPrng.init(606);
    const r = rng.random();
    var ids: [2048]u32 = undefined;
    for (1..max_ngram + 1) |n| {
        var stock = try SuffixLookup.init(a, .{ .ngram = n, .min_match = @intCast(n), .max_extension = 31, .confident_match = 9 });
        defer stock.deinit();
        stock.flat = false;
        var flat = try SuffixLookup.init(a, stock.params);
        defer flat.deinit();
        flat.flat = true;
        for (&ids, 0..) |*id, i| {
            id.* = if (i % 16 < 10) @intCast(i % 16) else r.uintLessThan(u32, 3);
            const end = if (i == 1800) 37 else i + 1;
            const room = r.uintLessThan(u8, 24);
            const want = try stock.propose(ids[0..end], room);
            try std.testing.expectEqualSlices(u32, want, try flat.propose(ids[0..end], room));
            try std.testing.expectEqual(stock.last_match, flat.last_match);
            try std.testing.expectEqual(stock.last_confident, flat.last_confident);
            const accepted = r.uintLessThan(u8, 2);
            try stock.observe(@intCast(want.len), accepted);
            try flat.observe(@intCast(want.len), accepted);
        }
        try std.testing.expectEqual(stock.silenced_rounds, flat.silenced_rounds);
    }
}

test "older longest suffix survives the recent probe limit" {
    var ids: [512]u32 = undefined;
    for (&ids, 0..) |*v, i| v.* = if (i % 4 == 0) @intCast(i) else @intCast(i % 4);
    ids[508] = 0;
    var flat = try SuffixLookup.init(std.testing.allocator, .{ .min_match = 4 });
    defer flat.deinit();
    flat.flat = true;
    try std.testing.expectEqualSlices(u32, ids[4..8], try flat.propose(&ids, 4));
    try std.testing.expectEqual(4, flat.last_match);
    try std.testing.expectEqual(4, flat.chains[1].width);
}

test "W1-F benchmark suffix 128K plus 1000 steps" {
    if (@import("builtin").mode != .fast or !@import("builtin").link_libc) return;
    const a = std.heap.c_allocator;
    const size = 128 * 1024;
    const ids = try a.alloc(u32, size + 1000);
    defer a.free(ids);
    // Common three-token delimiter preceded by a distinct record number.
    for (ids, 0..) |*v, i| v.* = if (i % 4 == 0) @intCast(i) else @intCast(i % 4);
    var evidence: [1000]i64 = undefined;
    for ([_]bool{ false, true }) |fast| {
        var lookup = try SuffixLookup.init(a, .{ .min_match = 4 });
        defer lookup.deinit();
        lookup.flat = fast;
        const start = std.Io.Clock.awake.now(std.testing.io);
        _ = try lookup.propose(ids[0..size], 8);
        const warm = std.Io.Clock.awake.now(std.testing.io);
        for (0..1000) |i| {
            try std.testing.expectEqual(0, (try lookup.propose(ids[0 .. size + i + 1], 8)).len);
            if (fast) try std.testing.expectEqual(evidence[i], lookup.last_match) else evidence[i] = lookup.last_match;
        }
        const stop = std.Io.Clock.awake.now(std.testing.io);
        std.debug.print("flat={} build {d} ns, 1000 steps {d} ns\n", .{ fast, start.durationTo(warm).nanoseconds, warm.durationTo(stop).nanoseconds });
    }
}
