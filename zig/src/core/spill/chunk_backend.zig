//! Single-rank chunk engine. Store owns owner.lock and joins its workers
//! before close. Only pin/unpin and lookups may run under Store's mutex.
//! A writer reserves the next transaction under mu, releases mu for all
//! syscalls, then publishes under mu. Readers never wait on writer I/O.
//! The caller owns staging and supplies checksums of the logical bytes.
const std = @import("std");
const c = std.c;
const Allocator = std.mem.Allocator;
const format = @import("format.zig");
const Crc = @import("crc32.zig").Backend;
const journal = @import("chunk_wal.zig");
const disk = @import("chunk_slab.zig");
const Slab = disk.Slab;
const Encoder = journal.Encoder;
const Decoder = journal.Decoder;
pub const Position = @import("chunk_bitset.zig").Position;
pub const Buffer = disk.Buffer;
pub const Hooks = disk.Hooks;
pub const Digest = format.Digest;
const none = std.math.maxInt(u32);

pub const Config = struct {
    compat: Digest,
    limits: format.Limits,
    cap_bytes: u64,
    floor_bytes: u64 = 0,
    owner_layout: format.OwnerLayout = .replicated,
    block_slot: usize = 0,
    small_slot: usize = 0,
    direct: bool = true,
    punch_holes: bool = true,
    hooks: Hooks = .{},
    crc: ?Crc = null,
};

pub const PinnedExtent = struct {
    fd: c.fd_t,
    direct: bool,
    offset: u64,
    logical_len: u32,
    aligned_len: u32,
    crc: u32,
    pos: Position,

    /// Validate a completed AIO request before exposing its logical bytes.
    pub fn verify(extent: PinnedExtent, crc_backend: Crc, buf: []const u8, completed: usize) !void {
        if (completed != extent.aligned_len or completed > buf.len or extent.logical_len > completed) return error.ShortRead;
        if (crc_backend.checksum(buf[0..extent.logical_len]) != extent.crc) return error.Corrupt;
    }
};

/// Input slices are borrowed only during commit. Export returns independent
/// copies. The manifest retains legacy identity fields, never an ids file.
pub const PointRecord = struct {
    manifest: format.Manifest,
    chain: []const Digest,
    tail: []const u32 = &.{},
    used: i96 = 0,

    pub fn deinit(p: *PointRecord, gpa: Allocator) void {
        p.manifest.deinit(gpa);
        gpa.free(p.chain);
        gpa.free(p.tail);
        p.* = undefined;
    }

    fn clone(p: PointRecord, gpa: Allocator) !PointRecord {
        var q = p;
        q.manifest.lineage = try p.manifest.lineage.clone(gpa);
        errdefer q.manifest.lineage.deinit(gpa);
        q.manifest.media = try gpa.dupe(format.Media, p.manifest.media);
        errdefer gpa.free(q.manifest.media);
        q.manifest.blocks = try gpa.dupe(format.BlockRef, p.manifest.blocks);
        errdefer gpa.free(q.manifest.blocks);
        q.manifest.sections = try gpa.dupe(format.Section, p.manifest.sections);
        errdefer gpa.free(q.manifest.sections);
        q.chain = try gpa.dupe(Digest, p.chain);
        errdefer gpa.free(q.chain);
        q.tail = try gpa.dupe(u32, p.tail);
        return q;
    }
};
pub const RecoveredPoint = PointRecord;
pub const PendingBlock = struct { name: Digest, ticket: u64 };
pub const PutBlockResult = struct { pending: PendingBlock, dedup: bool, pos: Position };
pub const CompactStats = struct { group: ?u24 = null, moved: u64 = 0, bytes: u64 = 0, reclaimed_bytes: u64 = 0 };
const Point = struct { record: PointRecord, small: Position };
const Name = struct { id: u32, refs: u64 = 0, staged: u64 = 0 };
const Ticket = struct { name: Digest, id: u32 };
const Chunk = struct {
    sha: Digest,
    pos: Position,
    len: u32,
    crc: u32,
    refs: u64 = 0,
    staged: u64 = 0,
    next_free: u32 = none,
};

fn same(x: Digest, y: Digest) bool {
    return std.mem.eql(u8, &x, &y);
}

pub const Backend = struct {
    gpa: Allocator,
    io: std.Io,
    dir: c.fd_t,
    cfg: Config,
    crc: Crc,
    blocks: Slab,
    small: Slab,
    wal: journal.Wal,
    mu: std.Io.Mutex = .init,
    ready: std.Io.Condition = .init,
    writing: bool = false,
    waiting: u64 = 0,
    reserved: u64 = 0,
    slot_to_chunk: []u32,
    chunks: std.ArrayList(Chunk) = .empty,
    free_head: u32 = none,
    live_chunks: u64 = 0,
    by_sha: std.AutoHashMapUnmanaged(Digest, u32) = .empty,
    names: std.AutoHashMapUnmanaged(Digest, Name) = .empty,
    points: std.AutoHashMapUnmanaged(Digest, Point) = .empty,
    tickets: std.AutoHashMapUnmanaged(u64, Ticket) = .empty,
    next_ticket: u64 = 0,

    pub fn open(gpa: Allocator, io: std.Io, dir_fd: c.fd_t, cfg: Config) !*Backend {
        const l = cfg.limits;
        const bs = if (cfg.block_slot == 0) l.block_bytes else cfg.block_slot;
        const ss = if (cfg.small_slot == 0) @max(1, l.max_small_bytes) else cfg.small_slot;
        if (l.block_tokens == 0 or l.max_tokens == 0 or l.block_bytes == 0 or l.foreign_block_bytes > l.block_bytes or
            bs < l.block_bytes or ss < l.max_small_bytes) return error.BadGeometry;
        const max_record = 24 + l.maxManifest() + @as(u64, l.maxBlocks()) * 40 + @as(u64, @min(l.block_tokens, l.max_tokens)) * 4;
        if (max_record > 64 << 20) return error.BadGeometry;
        var hooks = cfg.hooks;
        if (!cfg.direct) hooks.no_direct = true;
        const crc = cfg.crc orelse Crc.detect();
        const b = try gpa.create(Backend);
        errdefer gpa.destroy(b);
        if (c.mkdirat(dir_fd, "chunk_engine", 0o700) != 0 and disk.errno() != error.Exists) return disk.errno();
        const dir = try disk.openAt(dir_fd, "chunk_engine", .{ .ACCMODE = .RDONLY, .DIRECTORY = true });
        errdefer _ = c.close(dir);
        if (c.flock(dir, c.LOCK.EX | c.LOCK.NB) != 0) return error.Busy;
        var blocks = try Slab.open(gpa, dir, 0, bs, cfg.cap_bytes, hooks);
        errdefer blocks.close(gpa);
        var small = try Slab.open(gpa, dir, 1, ss, cfg.cap_bytes, hooks);
        errdefer small.close(gpa);
        if (blocks.stride + small.stride > cfg.cap_bytes) return error.BadCapacity;
        const reverse = try gpa.alloc(u32, blocks.pool.capacity);
        errdefer gpa.free(reverse);
        @memset(reverse, none);
        var wal = try journal.Wal.open(gpa, dir, hooks, crc, .{
            .compat = cfg.compat,
            .block_shift = blocks.pool.shift,
            .small_stride = @intCast(small.stride),
            .max_chunks = blocks.pool.capacity,
            .max_points = small.pool.capacity,
            .max_payload = @intCast(max_record),
        }, cfg.floor_bytes);
        errdefer wal.close();
        try disk.sync(hooks, dir, "chunk_engine", true);
        try disk.sync(hooks, dir_fd, "rank", true);
        b.* = .{ .gpa = gpa, .io = io, .dir = dir, .cfg = cfg, .crc = crc, .blocks = blocks, .small = small, .wal = wal, .slot_to_chunk = reverse };
        errdefer b.freeTables();
        try b.wal.recover(b);
        // Keep a conservative upper bound on preallocation after restart.
        // Bitmaps and the reverse index came only from sealed records.
        for ([_]*Slab{ &b.blocks, &b.small }) |s| {
            const slots = @min(s.pool.capacity, s.file_len / s.stride);
            b.reserved += slots * s.stride;
            for (s.pool.groups, 0..) |_, i| {
                if (i * 256 >= slots) break;
                s.pool.setBacked(@intCast(i), @intCast(@min(256, slots - i * 256)));
            }
        }
        return b;
    }

    fn freeTables(b: *Backend) void {
        var it = b.points.valueIterator();
        while (it.next()) |p| p.record.deinit(b.gpa);
        b.points.deinit(b.gpa);
        b.names.deinit(b.gpa);
        b.by_sha.deinit(b.gpa);
        b.tickets.deinit(b.gpa);
        b.chunks.deinit(b.gpa);
    }

    pub fn close(b: *Backend) void {
        // The WAL remains authoritative if checkpoint creation fails.
        b.checkpoint() catch {};
        b.closeWithoutCheckpoint();
    }

    pub fn closeWithoutCheckpoint(b: *Backend) void {
        const gpa = b.gpa;
        b.freeTables();
        gpa.free(b.slot_to_chunk);
        b.wal.close();
        b.small.close(gpa);
        b.blocks.close(gpa);
        _ = c.close(b.dir);
        gpa.destroy(b);
    }

    fn lock(b: *Backend) void {
        b.mu.lockUncancelable(b.io);
    }
    fn unlock(b: *Backend) void {
        b.mu.unlock(b.io);
    }

    fn begin(b: *Backend) !void {
        b.lock();
        defer b.unlock();
        b.waiting += 1;
        defer b.waiting -= 1;
        while (b.writing) b.ready.waitUncancelable(b.io, &b.mu);
        if (b.wal.poisoned) return error.NeedsRecovery;
        b.writing = true;
    }

    fn end(b: *Backend) void {
        b.lock();
        b.writing = false;
        b.ready.broadcast(b.io);
        b.unlock();
    }

    fn periodic(b: *Backend) void {
        if (b.wal.due()) b.snapshot() catch {};
    }

    fn slabFor(b: *Backend, p: Position) *Slab {
        return if (p.slab_kind == 0) &b.blocks else &b.small;
    }

    fn usedLocked(b: *Backend) u64 {
        return b.blocks.pool.occupied * b.blocks.stride + b.small.pool.occupied * b.small.stride;
    }

    /// Includes pending writes and retired extents awaiting their last reader.
    pub fn storedBytes(b: *Backend) u64 {
        b.lock();
        defer b.unlock();
        return b.usedLocked();
    }

    fn releaseLocked(b: *Backend, p: Position) void {
        b.slabFor(p).pool.deallocate(p) catch unreachable;
    }

    fn retireLocked(b: *Backend, p: Position) void {
        if (b.slabFor(p).states.markDeleted(p.index())) b.releaseLocked(p);
    }

    pub fn unpin(b: *Backend, pos: Position) void {
        if (!b.slabFor(pos).states.unpin(pos.index())) return;
        b.lock();
        defer b.unlock();
        b.releaseLocked(pos);
    }

    fn pinLocked(b: *Backend, p: Position, len: u32, crc: u32) ?PinnedExtent {
        const s = b.slabFor(p);
        if (!s.states.tryPin(p.index())) return null;
        const fd = s.directFd();
        return .{ .pos = p, .fd = fd orelse s.normal_fd, .direct = fd != null, .offset = p.offset(s.stride), .logical_len = len, .aligned_len = @intCast(std.mem.alignForward(u64, len, disk.alignment)), .crc = crc };
    }

    pub fn pinBlock(b: *Backend, name: Digest) ?PinnedExtent {
        b.lock();
        defer b.unlock();
        const n = b.names.get(name) orelse return null;
        // A different committed name may keep this same SHA alive.
        if (n.refs == 0) return null;
        const chunk = &b.chunks.items[n.id];
        return b.pinLocked(chunk.pos, chunk.len, chunk.crc);
    }

    pub fn pinSmall(b: *Backend, key: Digest) ?PinnedExtent {
        b.lock();
        defer b.unlock();
        const point = b.points.getPtr(key) orelse return null;
        const m = &point.record.manifest;
        return b.pinLocked(point.small, @intCast(m.small_bytes), m.small_crc);
    }

    /// Synchronous fallback. The caller retains the pin until completion.
    pub fn readPinned(b: *Backend, extent: PinnedExtent, buf: Buffer) !void {
        try b.slabFor(extent.pos).read(extent.pos, buf, extent.logical_len);
        try extent.verify(b.crc, buf, extent.aligned_len);
    }

    /// An idle compactor can poll this without joining the writer queue.
    pub fn emptySlotsInActiveGroups(b: *Backend) u64 {
        b.lock();
        defer b.unlock();
        var empty: u64 = 0;
        for (b.blocks.pool.groups, 0..) |g, i| {
            if (g.state == .active) empty += b.blocks.pool.limit(@intCast(i)) - g.map.used;
        }
        return empty;
    }

    /// Transfer unused preallocation between slabs without exceeding the
    /// combined cap. Only the writer allocates. Unpins can only shrink used.
    fn trimSpare(b: *Backend, need: u64) !void {
        if (!b.cfg.punch_holes) return error.NoSpace;
        for ([_]*Slab{ &b.blocks, &b.small }) |s| {
            var i = s.pool.groups.len;
            while (i > 0) {
                i -= 1;
                const id: u24 = @intCast(i);
                b.lock();
                const group = s.pool.groups[i];
                b.unlock();
                // A live tail can strand all spare space in interior runs.
                // Only the writer allocates, so free slots in this snapshot
                // remain free through the punch, even as readers unpin.
                if (group.map.used + group.punched.count() == group.backed) continue;
                var stop = group.backed;
                while (stop > 0) {
                    var first = stop;
                    while (first > 0 and !group.map.contains(@intCast(first - 1)) and !group.punched.isSet(first - 1)) first -= 1;
                    if (first < stop) {
                        try s.range(i * 256 + first, stop - first, true, 0);
                        b.lock();
                        if (stop == group.backed) {
                            s.pool.setBacked(id, first);
                        } else {
                            s.pool.groups[i].punched.setRangeValue(.{ .start = first, .end = stop }, true);
                        }
                        b.unlock();
                        b.reserved -= @as(u64, stop - first) * s.stride;
                        if (b.reserved <= b.cfg.cap_bytes - need) return;
                    }
                    stop = first -| 1;
                }
            }
        }
        return error.NoSpace;
    }

    fn reserve(b: *Backend, s: *Slab, below: ?u24) !Position {
        while (true) {
            b.lock();
            const candidate = s.pool.candidate();
            const used = b.usedLocked();
            b.unlock();
            const p = candidate orelse return error.NoSpace;
            if (below) |id| if (p.group >= id) return error.NoSpace;
            if (used > b.cfg.cap_bytes - s.stride) return error.NoSpace;
            const g = &s.pool.groups[p.group];
            const punched = g.punched.isSet(p.slot);
            const need = if (punched or p.slot >= g.backed) s.stride else 0;
            // KEEP_SIZE holes count towards file length on reopen. Correct
            // that conservative estimate before reusing a possibly sparse slot.
            if (b.reserved > b.cfg.cap_bytes - need) {
                try b.trimSpare(need);
                // A last reader may have drained during punching.
                continue;
            }
            if (punched) {
                try s.range(p.index(), 1, false, b.cfg.floor_bytes);
                b.reserved += s.stride;
                b.lock();
                g.punched.unset(p.slot);
                b.unlock();
            } else if (need != 0) {
                const first = @as(u64, p.group) * 256 + g.backed;
                const remaining = b.cfg.cap_bytes - b.reserved;
                const pair = b.blocks.stride * b.blocks.growth + b.small.stride * b.small.growth;
                // With punching disabled we cannot hand unused preallocation
                // back to the other slab. Grow on demand near the cap.
                const growth = if (!b.cfg.punch_holes and remaining < pair) 1 else s.growth;
                var count: u64 = @min(remaining / s.stride, growth, s.pool.limit(p.group) - g.backed);
                s.range(first, count, false, b.cfg.floor_bytes) catch |err| {
                    if (err != error.NoSpace or count == 1) return err;
                    count = 1;
                    try s.range(first, count, false, b.cfg.floor_bytes);
                };
                b.reserved += count * s.stride;
                b.lock();
                s.pool.setBacked(p.group, g.backed + @as(u16, @intCast(count)));
                b.unlock();
            }
            try disk.checkFloor(s.hooks, s.normal_fd, b.cfg.floor_bytes, s.stride);
            b.lock();
            defer b.unlock();
            try s.pool.claim(p);
            s.states.initPending(p.index());
            return p;
        }
    }

    fn addChunk(b: *Backend, chunk: Chunk) u32 {
        const id = if (b.free_head != none) blk: {
            const id = b.free_head;
            b.free_head = b.chunks.items[id].next_free;
            b.chunks.items[id] = chunk;
            break :blk id;
        } else blk: {
            const id: u32 = @intCast(b.chunks.items.len);
            b.chunks.appendAssumeCapacity(chunk);
            break :blk id;
        };
        b.slot_to_chunk[chunk.pos.index()] = id;
        b.by_sha.putAssumeCapacityNoClobber(chunk.sha, id);
        return id;
    }

    fn removeChunk(b: *Backend, id: u32) void {
        const chunk = &b.chunks.items[id];
        std.debug.assert(chunk.refs == 0 and chunk.staged == 0);
        _ = b.by_sha.remove(chunk.sha);
        b.slot_to_chunk[chunk.pos.index()] = none;
        chunk.next_free = b.free_head;
        b.free_head = id;
    }

    fn ensureChunks(b: *Backend, n: u32) !void {
        if (b.by_sha.count() > (1 << 29) - n) return error.TooLarge;
        try b.by_sha.ensureUnusedCapacity(b.gpa, n);
        try b.chunks.ensureUnusedCapacity(b.gpa, n);
    }

    fn ensureTicketLocked(b: *Backend, name: Digest) !void {
        if (b.next_ticket == std.math.maxInt(u64) or b.tickets.count() >= 1 << 29) return error.TooLarge;
        try b.tickets.ensureUnusedCapacity(b.gpa, 1);
        if (!b.names.contains(name)) {
            if (b.names.count() >= 1 << 29) return error.TooLarge;
            try b.names.ensureUnusedCapacity(b.gpa, 1);
        }
    }

    fn ticketLocked(b: *Backend, name: Digest, id: u32, dedup: bool) PutBlockResult {
        if (b.names.getPtr(name)) |n| {
            std.debug.assert(n.id == id);
            n.staged += 1;
        } else b.names.putAssumeCapacityNoClobber(name, .{ .id = id, .staged = 1 });
        const chunk = &b.chunks.items[id];
        chunk.staged += 1;
        b.next_ticket += 1;
        b.tickets.putAssumeCapacityNoClobber(b.next_ticket, .{ .name = name, .id = id });
        return .{ .pending = .{ .name = name, .ticket = b.next_ticket }, .dedup = dedup, .pos = chunk.pos };
    }

    /// All tickets for a SHA share one writer pin. After eviction ALIVE
    /// is clear, but another ticket can still share this existing pin.
    fn stageExisting(b: *Backend, name: Digest, id: u32) !PutBlockResult {
        b.lock();
        defer b.unlock();
        try b.ensureTicketLocked(name);
        const chunk = &b.chunks.items[id];
        if (chunk.staged == 0 and !b.blocks.states.tryPin(chunk.pos.index())) return error.Busy;
        return b.ticketLocked(name, id, true);
    }

    /// Retain before evicting a parent. Pass the ticket to commitPoint or
    /// abortBlocks exactly as for putBlock. No payload I/O is needed.
    pub fn retainBlock(b: *Backend, name: Digest) !?PutBlockResult {
        try b.begin();
        defer b.end();
        const n = b.names.get(name) orelse return null;
        return try b.stageExisting(name, n.id);
    }

    /// A returned ticket must be committed or aborted.
    pub fn putBlock(b: *Backend, name: Digest, sha: Digest, crc: u32, buf: Buffer, len: usize) !PutBlockResult {
        if (len == 0 or len > b.cfg.limits.block_bytes or try b.blocks.alignedLen(len) > buf.len) return error.BadLength;
        try b.begin();
        defer b.end();
        const existing = b.by_sha.get(sha);
        if (b.names.get(name)) |n| if (existing != n.id) return error.Conflict;
        if (existing) |id| {
            const chunk = &b.chunks.items[id];
            if (chunk.len != len or chunk.crc != crc) return error.Conflict;
            return b.stageExisting(name, id);
        }
        {
            b.lock();
            defer b.unlock();
            try b.ensureTicketLocked(name);
            try b.ensureChunks(1);
        }
        const p = try b.reserve(&b.blocks, null);
        errdefer b.unpin(p);
        try b.blocks.write(p, buf, len);
        b.lock();
        defer b.unlock();
        const id = b.addChunk(.{ .sha = sha, .pos = p, .len = @intCast(len), .crc = crc });
        return b.ticketLocked(name, id, false);
    }

    fn consumeLocked(b: *Backend, pending: PendingBlock) void {
        const tk = b.tickets.get(pending.ticket) orelse return;
        if (!same(tk.name, pending.name)) return;
        _ = b.tickets.remove(pending.ticket);
        const n = b.names.getPtr(tk.name).?;
        n.staged -= 1;
        if (n.refs == 0 and n.staged == 0) _ = b.names.remove(tk.name);
        const chunk = &b.chunks.items[tk.id];
        chunk.staged -= 1;
        if (chunk.staged == 0) {
            const p = chunk.pos;
            if (chunk.refs == 0) b.removeChunk(tk.id);
            if (b.blocks.states.unpin(p.index())) b.releaseLocked(p);
        }
    }

    /// On a failed commit the caller may retry, or cancel these tickets.
    pub fn abortBlocks(b: *Backend, pending: []const PendingBlock) void {
        b.begin() catch return;
        defer b.end();
        b.lock();
        defer b.unlock();
        for (pending) |tk| b.consumeLocked(tk);
    }

    /// A forgotten, damaged chunk must not survive the last point deletion
    /// solely because an older capture has a ticket. Such a ticket cannot
    /// commit, even if a fresh copy of the same SHA is staged later.
    pub fn abortDamaged(b: *Backend, sha: Digest) !void {
        try b.begin();
        defer b.end();
        const id = b.by_sha.get(sha) orelse return;
        var left = b.chunks.items[id].staged;
        while (left != 0) : (left -= 1) {
            // Only the writer changes tickets. Restart after removal, and
            // keep the scan outside the metadata lock used by readers.
            var it = b.tickets.iterator();
            while (it.next()) |entry| {
                if (entry.value_ptr.id != id) continue;
                const tk: PendingBlock = .{ .ticket = entry.key_ptr.*, .name = entry.value_ptr.name };
                b.lock();
                b.consumeLocked(tk);
                b.unlock();
                break;
            } else unreachable;
        }
    }

    // POINT_PUT = used:i96, small position:u64, manifest length:u32,
    // bounded v2/v3/v4 manifest, whole-block chain, tail ids, then one
    // physical position per BlockRef. A repeated SHA denotes CHUNK_LINK.
    fn encodePoint(b: *Backend, e: *Encoder, p: Point) !void {
        const r = p.record;
        const m = &r.manifest;
        const l = b.cfg.limits;
        if (m.at == 0 or m.at > l.max_tokens or m.block_tokens != l.block_tokens or m.owner_layout != b.cfg.owner_layout or
            m.blocks.len != @divCeil(m.at, l.block_tokens) or m.lineage.forks.len > l.max_forks or m.media.len > l.max_media or
            m.sections.len > l.max_sections or r.chain.len != m.at / l.block_tokens or r.tail.len != m.at % l.block_tokens)
            return error.Corrupt;
        const raw = try m.encodeWithCrc(b.gpa, b.cfg.compat, b.crc);
        defer b.gpa.free(raw);
        try e.int(i96, r.used);
        try e.int(u64, @bitCast(p.small));
        try e.int(u32, @intCast(raw.len));
        try e.add(raw);
        try e.add(std.mem.sliceAsBytes(r.chain));
        try e.add(std.mem.sliceAsBytes(r.tail));
        for (m.blocks) |block| {
            const id = b.by_sha.get(block.sha) orelse return error.MissingBlock;
            try e.int(u64, @bitCast(b.chunks.items[id].pos));
        }
    }

    const Decoded = struct {
        point: Point,
        positions: []const u8,

        fn pos(d: Decoded, i: usize) Position {
            return @bitCast(std.mem.readInt(u64, d.positions[i * 8 ..][0..8], .little));
        }
    };

    fn decodePoint(b: *Backend, data: []const u8) !Decoded {
        var d: Decoder = .{ .rest = data };
        const used = try d.int(i96);
        const small: Position = @bitCast(try d.int(u64));
        const raw = try d.take(try d.int(u32));
        const l = b.cfg.limits;
        // Check the namespace before applying local slab bounds. A foreign
        // WAL must never be truncated just because its slots are larger.
        if (raw.len >= format.header_bytes and !std.mem.eql(u8, raw[16..48], &b.cfg.compat)) return error.Foreign;
        if (!validExtent(&b.small, small)) return error.Corrupt;
        var m = try format.Manifest.parseWithCrc(b.gpa, raw, b.cfg.compat, l, b.crc);
        errdefer m.deinit(b.gpa);
        if (m.owner_layout != b.cfg.owner_layout) return error.Foreign;
        const whole: usize = m.at / l.block_tokens;
        const partial: usize = m.at % l.block_tokens;
        const chain_bytes = try d.take(whole * 32);
        const tail_bytes = try d.take(partial * 4);
        const positions = try d.take(m.blocks.len * 8);
        try d.finish();
        const chain = try b.gpa.alloc(Digest, whole);
        errdefer b.gpa.free(chain);
        @memcpy(std.mem.sliceAsBytes(chain), chain_bytes);
        const tail = try b.gpa.alloc(u32, partial);
        @memcpy(std.mem.sliceAsBytes(tail), tail_bytes);
        return .{ .point = .{ .small = small, .record = .{ .manifest = m, .used = used, .chain = chain, .tail = tail } }, .positions = positions };
    }

    fn validExtent(s: *const Slab, p: Position) bool {
        return s.pool.valid(p) and p.offset(s.stride) + s.stride <= s.file_len;
    }

    fn occupied(s: *const Slab, p: Position) bool {
        return s.pool.groups[p.group].map.contains(p.slot);
    }

    /// Reject duplicate physical owners, conflicting aliases and stale
    /// tickets before mutating any binding or appending the transaction.
    fn prepare(b: *Backend, d: Decoded, pending: ?[]const PendingBlock) !void {
        const m = &d.point.record.manifest;
        if (b.points.contains(m.key)) return error.Corrupt;
        if (pending == null and occupied(&b.small, d.point.small)) return error.Corrupt;
        var seen: std.AutoHashMapUnmanaged(Digest, ?u32) = .empty;
        defer seen.deinit(b.gpa);
        var hashes: std.AutoHashMapUnmanaged(Digest, usize) = .empty;
        defer hashes.deinit(b.gpa);
        var positions: std.AutoHashMapUnmanaged(u32, void) = .empty;
        defer positions.deinit(b.gpa);
        if (pending) |list| {
            if (list.len > m.blocks.len) return error.BadTicket;
            for (list) |p| {
                const tk = b.tickets.get(p.ticket) orelse return error.BadTicket;
                if (!same(tk.name, p.name) or seen.contains(p.name)) return error.BadTicket;
                try seen.put(b.gpa, p.name, tk.id);
            }
        }
        var matched: usize = 0;
        var new_names: u32 = 0;
        for (m.blocks, 0..) |block, i| {
            const pos = d.pos(i);
            if (!validExtent(&b.blocks, pos)) return error.Corrupt;
            const id = b.by_sha.get(block.sha);
            const binding = b.names.get(block.name);
            if (binding) |n| {
                if (id != n.id) return error.Corrupt;
            } else new_names += 1;
            const slot = try seen.getOrPut(b.gpa, block.name);
            if (slot.found_existing) {
                if (slot.value_ptr.* == null or slot.value_ptr.* != id) return error.Corrupt;
                matched += 1;
            } else if (pending != null and (binding == null or binding.?.refs == 0)) return error.MissingBlock;
            slot.value_ptr.* = null;
            if (id) |idx| {
                const chunk = &b.chunks.items[idx];
                if (!chunk.pos.eql(pos) or chunk.len != block.bytes or chunk.crc != block.crc) return error.Corrupt;
            } else {
                if (pending != null or occupied(&b.blocks, pos)) return error.Corrupt;
                const prev = try hashes.getOrPut(b.gpa, block.sha);
                if (prev.found_existing) {
                    const j = prev.value_ptr.*;
                    const other = m.blocks[j];
                    if (!d.pos(j).eql(pos) or block.bytes != other.bytes or block.crc != other.crc) return error.Corrupt;
                } else {
                    if (positions.contains(pos.index())) return error.Corrupt;
                    try positions.put(b.gpa, pos.index(), {});
                    prev.value_ptr.* = i;
                }
            }
        }
        if (pending) |list| {
            if (matched != list.len) return error.BadTicket;
        } else {
            const extra = @as(u64, hashes.count()) * b.blocks.stride + b.small.stride;
            if (extra > b.cfg.cap_bytes - b.usedLocked()) return error.BadCapacity;
        }
        b.lock();
        defer b.unlock();
        if (b.names.count() > (1 << 29) - new_names or b.points.count() >= 1 << 29) return error.TooLarge;
        try b.names.ensureUnusedCapacity(b.gpa, new_names);
        try b.points.ensureUnusedCapacity(b.gpa, 1);
        if (hashes.count() != 0) try b.ensureChunks(hashes.count());
    }

    /// Only run on open after prepare validates the whole transaction.
    /// An unexpected claim failure aborts open without trimming the log.
    fn claimRecovered(b: *Backend, d: Decoded) !void {
        try b.small.pool.claim(d.point.small);
        for (d.point.record.manifest.blocks, 0..) |block, i| {
            if (b.by_sha.contains(block.sha)) continue;
            const pos = d.pos(i);
            try b.blocks.pool.claim(pos);
            _ = b.addChunk(.{ .sha = block.sha, .len = @intCast(block.bytes), .crc = block.crc, .pos = pos });
        }
    }

    /// No fallible work after WAL sync. All bindings and physical positions
    /// already exist, either from staging or from claimRecovered.
    fn publish(b: *Backend, d: Decoded, pending: ?[]const PendingBlock) void {
        const m = &d.point.record.manifest;
        const small = d.point.small;
        b.lock();
        defer b.unlock();
        b.small.states.markAlive(small.index());
        if (pending != null) {
            const freed = b.small.states.unpin(small.index());
            std.debug.assert(!freed);
        }
        for (m.blocks, 0..) |block, i| {
            const pos = d.pos(i);
            const id = b.by_sha.get(block.sha).?;
            const chunk = &b.chunks.items[id];
            if (chunk.refs == 0) {
                b.blocks.states.markAlive(pos.index());
                b.live_chunks += 1;
            }
            chunk.refs += 1;
            if (b.names.getPtr(block.name)) |n| {
                n.refs += 1;
            } else b.names.putAssumeCapacityNoClobber(block.name, .{ .id = id, .refs = 1 });
        }
        b.points.putAssumeCapacityNoClobber(m.key, d.point);
        if (pending) |list| for (list) |tk| b.consumeLocked(tk);
    }

    pub fn commitPoint(b: *Backend, point_rec: PointRecord, small_buf: Buffer, small_len: usize, new_blocks: []const PendingBlock) !void {
        if (small_len > b.cfg.limits.max_small_bytes or try b.small.alignedLen(small_len) > small_buf.len) return error.BadLength;
        try b.begin();
        defer b.end();
        if (b.points.contains(point_rec.manifest.key)) return error.Exists;
        const p = try b.reserve(&b.small, null);
        errdefer b.unpin(p);
        var record = point_rec;
        record.manifest.small_bytes = small_len;
        record.manifest.small_crc = b.crc.checksum(small_buf[0..small_len]);
        var e: Encoder = .{ .gpa = b.gpa };
        defer e.deinit();
        try b.encodePoint(&e, .{ .record = record, .small = p });
        var decoded = try b.decodePoint(e.bytes.items);
        errdefer decoded.point.record.deinit(b.gpa);
        try b.prepare(decoded, new_blocks);
        try b.small.write(p, small_buf, small_len);
        if (new_blocks.len != 0) try b.blocks.flush();
        try b.small.flush();
        try b.wal.append(.point_put, e.bytes.items, true);
        b.publish(decoded, new_blocks);
        b.periodic();
    }

    /// POINT_DEL binds the key and exact small slot. The committed manifest
    /// determines all CHUNK_DELs. Caller hints cannot delete a shared block.
    pub fn deletePoint(b: *Backend, key: Digest, dead_blocks: []const Digest) !void {
        try b.begin();
        defer b.end();
        const point = b.points.getPtr(key) orelse return;
        for (dead_blocks) |name| {
            if (b.names.get(name)) |n| if (n.refs > 1) return error.SharedBlock;
        }
        var e: Encoder = .{ .gpa = b.gpa };
        defer e.deinit();
        try e.add(&key);
        try e.int(u64, @bitCast(point.small));
        try b.wal.append(.point_del, e.bytes.items, true);
        b.remove(key);
        b.periodic();
    }

    fn remove(b: *Backend, key: Digest) void {
        b.lock();
        var point = b.points.fetchRemove(key).?.value;
        b.retireLocked(point.small);
        for (point.record.manifest.blocks) |block| {
            const n = b.names.getPtr(block.name).?;
            const id = n.id;
            n.refs -= 1;
            if (n.refs == 0 and n.staged == 0) _ = b.names.remove(block.name);
            const chunk = &b.chunks.items[id];
            chunk.refs -= 1;
            if (chunk.refs == 0) {
                b.live_chunks -= 1;
                // Clear reader visibility now. A staged writer pin keeps
                // the allocation occupied until republish or final abort.
                b.retireLocked(chunk.pos);
                if (chunk.staged == 0) b.removeChunk(id);
            }
        }
        b.unlock();
        point.record.deinit(b.gpa);
    }

    pub fn markShared(b: *Backend, key: Digest) !void {
        try b.metadata(key, null);
    }

    pub fn touch(b: *Backend, key: Digest, ns: i96) !void {
        try b.metadata(key, ns);
    }

    fn metadata(b: *Backend, key: Digest, ns: ?i96) !void {
        try b.begin();
        defer b.end();
        const p = b.points.getPtr(key) orelse return error.Missing;
        if (ns == null and p.record.manifest.flags.shared) return;
        var raw: [44]u8 = undefined;
        @memcpy(raw[0..32], &key);
        if (ns) |time| {
            std.mem.writeInt(i96, raw[32..44], time, .little);
            try b.wal.append(.point_touch, &raw, false);
        } else {
            try b.wal.append(.point_shared, raw[0..32], true);
        }
        b.lock();
        if (ns) |time| p.record.used = time else p.record.manifest.flags.shared = true;
        b.unlock();
        b.periodic();
    }

    pub fn exportRecoveredPoints(b: *Backend, gpa: Allocator) ![]RecoveredPoint {
        try b.begin();
        defer b.end();
        const result = try gpa.alloc(RecoveredPoint, b.points.count());
        var n: usize = 0;
        errdefer {
            for (result[0..n]) |*p| p.deinit(gpa);
            gpa.free(result);
        }
        var it = b.points.valueIterator();
        while (it.next()) |p| : (n += 1) result[n] = try p.record.clone(gpa);
        return result;
    }

    pub fn checkpoint(b: *Backend) !void {
        try b.begin();
        defer b.end();
        try b.snapshot();
    }

    fn snapshot(b: *Backend) !void {
        var e: Encoder = .{ .gpa = b.gpa };
        defer e.deinit();
        _ = try e.bytes.addManyAsSlice(b.gpa, journal.snapshot_header);
        var it = b.points.valueIterator();
        while (it.next()) |p| {
            const start = e.bytes.items.len;
            try e.int(u32, 0);
            try b.encodePoint(&e, p.*);
            const len = e.bytes.items.len - start - 4;
            if (len > b.wal.geometry.max_payload or e.bytes.items.len - journal.snapshot_header > std.math.maxInt(u32)) return error.TooLarge;
            std.mem.writeInt(u32, e.bytes.items[start..][0..4], @intCast(len), .little);
        }
        try b.wal.checkpoint(&e, @intCast(b.live_chunks), b.points.count());
    }

    pub fn loadSnapshot(b: *Backend, data: []const u8, chunks: u32, points: u32) !void {
        var d: Decoder = .{ .rest = data };
        for (0..points) |_| {
            const len = try d.int(u32);
            if (len > b.wal.geometry.max_payload) return error.Corrupt;
            try b.replay(.point_put, try d.take(len));
            if (b.cfg.hooks.progress) |p| _ = p.fetchAdd(1, .monotonic);
        }
        try d.finish();
        if (b.live_chunks != chunks) return error.Corrupt;
    }

    pub fn replay(b: *Backend, op: journal.Op, data: []const u8) !void {
        var d: Decoder = .{ .rest = data };
        switch (op) {
            .point_put => {
                var decoded = try b.decodePoint(data);
                errdefer decoded.point.record.deinit(b.gpa);
                try b.prepare(decoded, null);
                try b.claimRecovered(decoded);
                b.publish(decoded, null);
            },
            .point_del => {
                const key = try d.digest();
                const current = b.points.getPtr(key) orelse return error.Corrupt;
                if (!current.small.eql(@bitCast(try d.int(u64)))) return error.Corrupt;
                try d.finish();
                b.remove(key);
            },
            .point_shared, .point_touch => {
                const key = try d.digest();
                const p = b.points.getPtr(key) orelse return error.Corrupt;
                const ns = if (op == .point_touch) try d.int(i96) else null;
                try d.finish();
                if (ns) |time| p.record.used = time else p.record.manifest.flags.shared = true;
            },
            .chunk_move => {
                const sha = try d.digest();
                const old: Position = @bitCast(try d.int(u64));
                const new: Position = @bitCast(try d.int(u64));
                try d.finish();
                const id = b.by_sha.get(sha) orelse return error.Corrupt;
                if (!b.chunks.items[id].pos.eql(old) or !validExtent(&b.blocks, new) or occupied(&b.blocks, new)) return error.Corrupt;
                try b.blocks.pool.claim(new);
                b.finishMove(id, old, new, false);
            },
            .checkpoint_barrier => try d.finish(),
            else => return error.Corrupt,
        }
    }

    fn finishMove(b: *Backend, id: u32, old: Position, new: Position, pending: bool) void {
        b.lock();
        defer b.unlock();
        b.blocks.states.markAlive(new.index());
        if (pending) {
            const freed = b.blocks.states.unpin(new.index());
            std.debug.assert(!freed);
        }
        b.chunks.items[id].pos = new;
        b.slot_to_chunk[new.index()] = id;
        b.slot_to_chunk[old.index()] = none;
        b.retireLocked(old);
    }

    fn move(b: *Backend, id: u32, buf: Buffer) !void {
        const chunk = b.chunks.items[id];
        const old = chunk.pos;
        const new = try b.reserve(&b.blocks, old.group);
        errdefer b.unpin(new);
        // The writer reservation prevents deletion until publication. Other
        // readers may acquire old up to the metadata-lock handoff.
        try b.blocks.read(old, buf, chunk.len);
        if (b.crc.checksum(buf[0..chunk.len]) != chunk.crc) return error.Corrupt;
        try b.blocks.write(new, buf, chunk.len);
        try b.blocks.flush();
        var e: Encoder = .{ .gpa = b.gpa };
        defer e.deinit();
        try e.add(&chunk.sha);
        try e.int(u64, @bitCast(old));
        try e.int(u64, @bitCast(new));
        try b.wal.append(.chunk_move, e.bytes.items, true);
        b.finishMove(id, old, new, true);
    }

    fn thaw(b: *Backend, group: u24) void {
        b.lock();
        defer b.unlock();
        b.blocks.pool.thaw(group);
    }

    pub fn compactOneGroup(b: *Backend, scratch_buf: Buffer) !CompactStats {
        try b.begin();
        defer b.end();
        var stats: CompactStats = .{};
        const pool = &b.blocks.pool;
        b.lock();
        const highest = pool.freezeHighest();
        b.unlock();
        if (highest) |group| {
            defer b.thaw(group);
            stats.group = group;
            if (group > 0) for (0..pool.limit(group)) |slot| {
                b.lock();
                const yield = b.waiting != 0;
                b.unlock();
                if (yield) return stats;
                const id = b.slot_to_chunk[@as(u64, group) * 256 + slot];
                if (id == none or b.chunks.items[id].staged != 0) continue;
                b.move(id, scratch_buf) catch |err| switch (err) {
                    error.NoSpace => break,
                    else => return err,
                };
                stats.moved += 1;
                stats.bytes += b.chunks.items[id].len;
                b.periodic();
            };
        }
        // Also collect an earlier migration whose last reader just drained.
        if (b.cfg.punch_holes) {
            var i = pool.groups.len;
            while (i > 1) {
                i -= 1;
                b.lock();
                const group = pool.groups[i];
                const yield = b.waiting != 0;
                b.unlock();
                if (yield) return stats;
                if (group.state != .empty) continue;
                b.blocks.range(i * 256, group.backed, true, 0) catch |err| switch (err) {
                    error.Unsupported => break,
                    else => return err,
                };
                stats.reclaimed_bytes = (group.backed - group.punched.count()) * b.blocks.stride;
                b.reserved -= stats.reclaimed_bytes;
                b.lock();
                pool.groups[i].punched = .empty;
                pool.setBacked(@intCast(i), 0);
                b.unlock();
                break;
            }
        }
        return stats;
    }
};
