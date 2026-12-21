//! Serialized by Backend's metadata lock. The bit stays set throughout
//! pending, live and retired-but-still-pinned states.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Position = packed struct(u64) {
    slot: u8,
    group: u24,
    slab_kind: u8 = 0,
    stride_shift: u8 = 0,
    _reserved: u16 = 0,

    pub fn index(p: Position) u32 {
        return @as(u32, p.group) * 256 + p.slot;
    }

    /// The slab validates capacity * stride against off_t at open.
    pub fn offset(p: Position, stride: u64) u64 {
        return (@as(u64, p.group) * 256 + p.slot) * stride;
    }

    pub fn eql(p: Position, other: Position) bool {
        return @as(u64, @bitCast(p)) == @as(u64, @bitCast(other));
    }
};

pub const GroupBits = struct {
    bits: [4]u64 = @splat(0),
    used: u16 = 0,

    fn mask(slot: u8) u64 {
        return @as(u64, 1) << @as(u6, @truncate(slot));
    }

    pub fn contains(g: *const GroupBits, slot: u8) bool {
        return g.bits[slot >> 6] & mask(slot) != 0;
    }

    pub fn firstFree(g: *const GroupBits) ?u8 {
        inline for (0..4) |w| {
            const free = ~g.bits[w];
            if (free != 0) return @intCast(w * 64 + @ctz(free));
        }
        return null;
    }

    pub fn allocate(g: *GroupBits) ?u8 {
        const slot = g.firstFree() orelse return null;
        g.set(slot);
        return slot;
    }

    fn set(g: *GroupBits, slot: u8) void {
        g.bits[slot >> 6] |= mask(slot);
        g.used += 1;
    }

    pub fn deallocate(g: *GroupBits, slot: u8) error{DoubleFree}!void {
        if (!g.contains(slot)) return error.DoubleFree;
        g.bits[slot >> 6] &= ~mask(slot);
        g.used -= 1;
    }
};

pub const State = enum { unallocated, empty, active, frozen, full };
pub const Group = struct {
    map: GroupBits = .{},
    state: State = .unallocated,
    // small.slab grows in subgroups. The last group may also be short.
    backed: u16 = 0,
    // Free slots below the high-water mark whose preallocation was handed
    // to the other slab. These require fallocate before they can be used.
    punched: std.StaticBitSet(256) = .empty,
};

pub const GroupPool = struct {
    groups: []Group,
    capacity: u64,
    occupied: u64 = 0,
    first: usize = 0,
    kind: u8,
    shift: u8,

    pub fn init(gpa: Allocator, capacity: u64, kind: u8, shift: u8) !GroupPool {
        if (capacity == 0 or capacity > 1 << 32) return error.BadCapacity;
        const groups = try gpa.alloc(Group, (capacity + 255) / 256);
        @memset(groups, .{});
        return .{ .groups = groups, .capacity = capacity, .kind = kind, .shift = shift };
    }

    pub fn deinit(pool: *GroupPool, gpa: Allocator) void {
        gpa.free(pool.groups);
    }

    pub fn limit(pool: *const GroupPool, id: u24) u16 {
        return @intCast(@min(256, pool.capacity - @as(u64, id) * 256));
    }

    pub fn valid(pool: *const GroupPool, p: Position) bool {
        return p._reserved == 0 and p.slab_kind == pool.kind and p.stride_shift == pool.shift and p.index() < pool.capacity;
    }

    fn refresh(pool: *GroupPool, id: u24) void {
        const g = &pool.groups[id];
        if (g.state == .frozen) return;
        g.state = if (g.backed == 0) .unallocated else if (g.map.used == 0) .empty else if (g.map.used == pool.limit(id)) .full else .active;
        if (g.state != .full) pool.first = @min(pool.first, id);
    }

    pub fn setBacked(pool: *GroupPool, id: u24, slots: u16) void {
        std.debug.assert(slots <= pool.limit(id));
        pool.groups[id].backed = slots;
        pool.refresh(id);
    }

    /// Return the lowest address. Growth happens outside the lock, then
    /// claim reserves this exact address, even if a lower pin drained meanwhile.
    pub fn candidate(pool: *GroupPool) ?Position {
        while (pool.first < pool.groups.len) : (pool.first += 1) {
            const g = &pool.groups[pool.first];
            if (g.state == .frozen or g.state == .full) continue;
            return .{ .group = @intCast(pool.first), .slot = g.map.firstFree() orelse continue, .slab_kind = pool.kind, .stride_shift = pool.shift };
        }
        return null;
    }

    /// Also used by replay, which derives the entire bitmap from extents.
    pub fn claim(pool: *GroupPool, p: Position) !void {
        if (!pool.valid(p)) return error.BadPosition;
        const g = &pool.groups[p.group];
        if (g.state == .frozen or g.map.contains(p.slot)) return error.Occupied;
        g.backed = @max(g.backed, @as(u16, p.slot) + 1);
        g.map.set(p.slot);
        pool.occupied += 1;
        pool.refresh(p.group);
    }

    pub fn deallocate(pool: *GroupPool, p: Position) !void {
        if (!pool.valid(p)) return error.BadPosition;
        try pool.groups[p.group].map.deallocate(p.slot);
        pool.occupied -= 1;
        pool.refresh(p.group);
    }

    pub fn freezeHighest(pool: *GroupPool) ?u24 {
        var i = pool.groups.len;
        while (i > 0) {
            i -= 1;
            const g = &pool.groups[i];
            if (g.state != .active) continue;
            g.state = .frozen;
            return @intCast(i);
        }
        return null;
    }

    pub fn thaw(pool: *GroupPool, id: u24) void {
        const g = &pool.groups[id];
        std.debug.assert(g.state == .frozen);
        g.state = .empty;
        pool.refresh(id);
    }

    pub fn rebuild(pool: *GroupPool, live: []const Position) !void {
        @memset(pool.groups, .{});
        pool.first = 0;
        pool.occupied = 0;
        for (live) |p| try pool.claim(p);
    }
};
