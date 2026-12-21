//! A map with a cap on its entries: past the cap, a put hands back the least recently used entry for its owner to
//! free (round.Graphs: the captured stretches, each an instantiated CUDA graph on the device and the host).

const std = @import("std");

pub fn Lru(comptime K: type, comptime V: type) type {
    return struct {
        const Self = @This();
        // Link by key so a map growth or a move of the owner cannot
        // invalidate the list. Only capped, opt-in caches maintain it.
        const Slot = struct { v: V, used: u64, older: ?K = null, newer: ?K = null };

        linked: bool,
        oldest: ?K = null,
        newest: ?K = null,

        map: std.AutoHashMapUnmanaged(K, Slot) = .empty,
        cap: usize, // the entries kept at most (0: no cap)
        tick: u64 = 0,
        evicted: u64 = 0, // the entries put has handed back so far

        pub fn init(cap: usize) Self {
            const flag = if (@import("builtin").link_libc) std.c.getenv("TF_DS_SUFFIX_FLAT") else null;
            return .{ .cap = cap, .linked = cap != 0 and flag != null and std.mem.eql(u8, std.mem.span(flag.?), "1") };
        }

        pub fn deinit(self: *Self, gpa: std.mem.Allocator) void {
            self.map.deinit(gpa);
            self.* = undefined;
        }

        pub fn count(self: *const Self) usize {
            return self.map.count();
        }

        fn unlink(self: *Self, s: *Slot) void {
            if (s.older) |k| self.map.getPtr(k).?.newer = s.newer else self.oldest = s.newer;
            if (s.newer) |k| self.map.getPtr(k).?.older = s.older else self.newest = s.older;
        }

        fn append(self: *Self, k: K, s: *Slot) void {
            s.older = self.newest;
            s.newer = null;
            if (self.newest) |last| self.map.getPtr(last).?.newer = k else self.oldest = k;
            self.newest = k;
        }

        /// The entry of `k`, now the most recently used.
        pub fn get(self: *Self, k: K) ?*V {
            const s = self.map.getPtr(k) orelse return null;
            self.tick += 1;
            s.used = self.tick;
            if (self.linked and s.newer != null) {
                self.unlink(s);
                self.append(k, s);
            }
            return &s.v;
        }

        /// Keeps `v` under `k` (not in the map yet); at the cap first takes out the least recently used entry and
        /// returns its value, which the caller frees. A put that fails keeps every entry.
        pub fn put(self: *Self, gpa: std.mem.Allocator, k: K, v: V) !?V {
            try self.map.ensureUnusedCapacity(gpa, 1);
            var out: ?V = null;
            if (self.cap != 0 and self.map.count() >= self.cap) {
                if (self.linked) {
                    const oldest = self.oldest.?;
                    const slot = self.map.getPtr(oldest).?;
                    self.unlink(slot);
                    out = slot.v;
                    _ = self.map.remove(oldest);
                } else {
                    // a scan, on a miss only (each costs a capture anyway): the cap keeps it short
                    var it = self.map.iterator();
                    var lru = it.next().?;
                    while (it.next()) |en| if (en.value_ptr.used < lru.value_ptr.used) {
                        lru = en;
                    };
                    out = lru.value_ptr.v;
                    self.map.removeByPtr(lru.key_ptr);
                }
                self.evicted += 1;
            }
            self.tick += 1;
            self.map.putAssumeCapacityNoClobber(k, .{ .v = v, .used = self.tick });
            if (self.linked) self.append(k, self.map.getPtr(k).?);
            return out;
        }

        /// Every value kept, for the owner to free before deinit.
        pub fn valueIterator(self: *const Self) ValueIterator {
            return .{ .it = self.map.valueIterator() };
        }

        pub const ValueIterator = struct {
            it: std.AutoHashMapUnmanaged(K, Slot).ValueIterator,
            pub fn next(i: *ValueIterator) ?*V {
                const s = i.it.next() orelse return null;
                return &s.v;
            }
        };
    };
}

/// Every host control that selects kernel arguments or a different sequence of launches.
pub const Key = struct {
    copy_exact: bool = false,
    rows: u32,
    bucket: u64,
    stretch: u32,
    mode: u8 = 0,
    loop_depth: u8 = 1,
    loop_cd_bits: u32 = 0,
    loop_cd_ref: u8 = 0,
    loop_logits: bool = false,
};

test "recurrent graphs distinguish depth, exact omega and reference" {
    const base = key(1, 1024, 2);
    var keys: [6]Key = @splat(base);
    for (keys[1..]) |*k| k.loop_depth = 2;
    keys[2].loop_depth = 3;
    keys[3].loop_cd_bits = @bitCast(@as(f32, 0.3));
    keys[4] = keys[3];
    keys[4].loop_cd_ref = 1;
    keys[5] = keys[4];
    keys[5].copy_exact = true;
    var cache = Lru(Key, usize).init(0);
    defer cache.deinit(std.testing.allocator);
    for (keys, 0..) |k, i| _ = try cache.put(std.testing.allocator, k, i);
    for (keys, 0..) |k, i| try std.testing.expectEqual(i, cache.get(k).?.*);
}

fn key(rows: u32, bucket: u64, stretch: u32) Key {
    return .{ .rows = rows, .bucket = bucket, .stretch = stretch };
}

test "at the cap a put hands back the least recently used entry, a get counting as a use" {
    const gpa = std.testing.allocator;
    var c = Lru(Key, u32).init(3);
    defer c.deinit(gpa);
    try std.testing.expectEqual(@as(?u32, null), try c.put(gpa, key(1, 1024, 0), 10));
    try std.testing.expectEqual(@as(?u32, null), try c.put(gpa, key(1, 1024, 1), 11));
    try std.testing.expectEqual(@as(?u32, null), try c.put(gpa, key(1, 1024, 2), 12));
    // replaying the first stretch makes the second the least recently used
    try std.testing.expectEqual(@as(u32, 10), c.get(key(1, 1024, 0)).?.*);
    try std.testing.expectEqual(@as(?u32, 11), try c.put(gpa, key(2, 1024, 0), 20));
    try std.testing.expectEqual(@as(?*u32, null), c.get(key(1, 1024, 1)));
    try std.testing.expectEqual(@as(u32, 10), c.get(key(1, 1024, 0)).?.*);
    try std.testing.expectEqual(@as(u32, 12), c.get(key(1, 1024, 2)).?.*);
    try std.testing.expectEqual(@as(u32, 20), c.get(key(2, 1024, 0)).?.*);
    try std.testing.expectEqual(@as(usize, 3), c.count());
    try std.testing.expectEqual(@as(u64, 1), c.evicted);
}

test "cap 0 keeps every entry: the cache before GRAPH_CAP" {
    const gpa = std.testing.allocator;
    var c = Lru(Key, u32).init(0);
    defer c.deinit(gpa);
    for (0..600) |i| try std.testing.expectEqual(@as(?u32, null), try c.put(gpa, key(@intCast(i % 16 + 1), @as(u64, 1024) << @intCast(i / 48), @intCast(i % 3)), @intCast(i)));
    try std.testing.expectEqual(@as(usize, 600), c.count());
    try std.testing.expectEqual(@as(u64, 0), c.evicted);
}

test "over days of new shapes the cache stays at its cap and hands back each oldest graph once" {
    const gpa = std.testing.allocator;
    var c = Lru(Key, u32).init(128);
    defer c.deinit(gpa);
    // 600 distinct stretches, none replayed: the n-th put past the cap hands back the n-th one kept
    for (0..600) |i| {
        const out = try c.put(gpa, key(@intCast(i % 16 + 1), @as(u64, 1024) << @intCast(i / 48), @intCast(i % 3)), @intCast(i));
        try std.testing.expectEqual(if (i < 128) null else @as(?u32, @intCast(i - 128)), out);
        try std.testing.expect(c.count() <= 128);
    }
    try std.testing.expectEqual(@as(usize, 128), c.count());
    try std.testing.expectEqual(@as(u64, 472), c.evicted);
}

test "linked LRU matches scan on growth, hits, misses and evictions" {
    const a = std.testing.allocator;
    var rng = std.Random.DefaultPrng.init(61);
    const r = rng.random();
    for ([_]usize{ 1, 3, 17, 512 }) |cap| {
        var scan = Lru(Key, u32).init(cap);
        defer scan.deinit(a);
        scan.linked = false;
        var list = Lru(Key, u32).init(cap);
        defer list.deinit(a);
        list.linked = true;
        for (0..4096) |i| {
            const k = key(32, r.uintLessThan(usize, 2 * cap), 0);
            const want = scan.get(k);
            const got = list.get(k);
            if (want) |v| {
                try std.testing.expectEqual(v.*, got.?.*);
            } else {
                try std.testing.expect(got == null);
                try std.testing.expectEqual(try scan.put(a, k, @intCast(i)), try list.put(a, k, @intCast(i)));
            }
        }
        try std.testing.expectEqual(scan.evicted, list.evicted);
        try std.testing.expectEqual(scan.count(), list.count());
    }
}
