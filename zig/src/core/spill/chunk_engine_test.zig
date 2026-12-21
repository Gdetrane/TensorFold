const std = @import("std");
const t = std.testing;
const a = t.allocator;
const bits = @import("chunk_bitset.zig");
const refs = @import("chunk_refcount.zig");

fn conservation(g: bits.GroupBits) !void {
    var used: u16 = 0;
    var free: u16 = 0;
    for (g.bits) |word| {
        used += @popCount(word);
        free += @popCount(~word);
    }
    try t.expectEqual(g.used, used);
    try t.expectEqual(256, free + used);
}

test "all 256 single holes, lowest clear bit, population and double free" {
    var g: bits.GroupBits = .{};
    for (0..256) |i| {
        try t.expectEqual(i, g.allocate().?);
        try conservation(g);
    }
    try t.expectEqual(null, g.allocate());
    for (0..256) |i| {
        const slot: u8 = @intCast(i);
        try g.deallocate(slot);
        try t.expectError(error.DoubleFree, g.deallocate(slot));
        try conservation(g);
        try t.expectEqual(slot, g.allocate().?);
        try conservation(g);
    }
}

test "group lifecycle, freeze excludes alloc, deterministic rebuild, short last group" {
    var pool = try bits.GroupPool.init(a, 513, 0, 12);
    defer pool.deinit(a);
    try t.expectEqual(.unallocated, pool.groups[0].state);
    pool.setBacked(0, 256);
    try t.expectEqual(.empty, pool.groups[0].state);
    var live: [513]bits.Position = undefined;
    for (&live, 0..) |*p, i| {
        p.* = pool.candidate().?;
        try t.expectEqual(i, p.index());
        try pool.claim(p.*);
    }
    try t.expectEqual(null, pool.candidate());
    try t.expectEqual(.full, pool.groups[0].state);
    try pool.deallocate(live[400]);
    try pool.deallocate(live[2]);
    try t.expectEqual(.active, pool.groups[0].state);
    try t.expectEqual(1, pool.freezeHighest().?);
    try t.expectEqual(.frozen, pool.groups[1].state);
    try t.expectError(error.Occupied, pool.claim(live[400]));
    try pool.claim(pool.candidate().?);
    try t.expectEqual(null, pool.candidate());
    try pool.deallocate(live[401]);
    pool.thaw(1);
    try t.expectEqual(400, pool.candidate().?.index());
    try pool.rebuild(&.{ live[512], live[0], live[400] });
    try t.expectEqual(3, pool.occupied);
    try t.expectEqual(1, pool.candidate().?.index());
    try t.expectError(error.Occupied, pool.claim(live[0]));
    try t.expectError(error.BadPosition, pool.claim(.{ .group = 2, .slot = 1, .stride_shift = 12 }));
    for (pool.groups) |g| try conservation(g.map);
}

test "packed positions at 512 GiB and 2 TiB" {
    try t.expectEqual(8, @sizeOf(bits.Position));
    for ([_]u64{ 512 << 30, 2 << 40 }) |bytes| {
        var pool = try bits.GroupPool.init(a, bytes / (512 << 10), 0, 19);
        defer pool.deinit(a);
        const p: bits.Position = .{ .group = @intCast(pool.groups.len - 1), .slot = 255, .stride_shift = 19 };
        try pool.claim(p);
        try t.expectEqual(bytes - (512 << 10), p.offset(512 << 10));
        try t.expectEqual(bytes / (512 << 10) - 1, p.index());
    }
}

test "pending, publication, overflow refusal and unique deferred reclaim" {
    const s = try refs.SlotStates.init(a, 1);
    defer s.deinit(a);
    s.initPending(0);
    try t.expect(!s.tryPin(0));
    s.markAlive(0);
    try t.expect(!s.unpin(0));
    try t.expect(s.tryPin(0));
    try t.expect(!s.markDeleted(0) and !s.tryPin(0));
    try t.expect(s.unpin(0));
    try t.expect(!s.markDeleted(0));
    s.markAlive(0);
    try t.expect(s.markDeleted(0));
    s.slot_states[0].store(refs.ALIVE_BIT | refs.RC_MASK, .release);
    try t.expect(!s.tryPin(0));
    try t.expectEqual(refs.RC_MASK, s.refCount(0));
}

const slab = @import("chunk_slab.zig");
const c = std.c;
extern "c" fn mkdtemp(template: [*:0]u8) ?[*:0]u8;

const Temp = struct {
    path: ["/tmp/tf-chunk-XXXXXX".len:0]u8 = "/tmp/tf-chunk-XXXXXX".*,
    fd: c.fd_t = -1,

    fn create() !Temp {
        var d: Temp = .{};
        _ = mkdtemp(&d.path) orelse return error.CreateFailed;
        errdefer d.cleanup();
        d.fd = try slab.openAt(c.AT.FDCWD, &d.path, .{ .ACCMODE = .RDONLY, .DIRECTORY = true });
        return d;
    }

    fn cleanup(d: *Temp) void {
        if (d.fd >= 0) _ = c.close(d.fd);
        std.Io.Dir.cwd().deleteTree(t.io, &d.path) catch @panic("test cleanup");
    }
};

const Short = struct {
    reads: usize = 0,
    writes: usize = 0,
    drops: usize = 0,
    refuse: bool = false,
    fn write(ctx: ?*anyopaque, fd: c.fd_t, b: []const u8, off: u64) slab.Error!usize {
        const s: *Short = @ptrCast(@alignCast(ctx.?));
        s.writes += 1;
        if (s.writes == 1) return error.Interrupted;
        if (s.refuse and s.writes == 2) return error.Unsupported;
        const n = c.pwrite(fd, b.ptr, @min(b.len, 4096), @intCast(off));
        if (n < 0) return slab.errno();
        return @intCast(n);
    }
    fn read(ctx: ?*anyopaque, fd: c.fd_t, b: []u8, off: u64) slab.Error!usize {
        const s: *Short = @ptrCast(@alignCast(ctx.?));
        s.reads += 1;
        if (s.reads == 1) return error.Interrupted;
        const n = c.pread(fd, b.ptr, b.len, @intCast(off));
        if (n < 0) return slab.errno();
        return if (s.reads == 2) 1536 else @intCast(n);
    }
    fn event(ctx: ?*anyopaque, ev: slab.Event, _: []const u8) void {
        const s: *Short = @ptrCast(@alignCast(ctx.?));
        if (ev == .drop_pages) s.drops += 1;
    }
};

test "slab retries EINTR, aligned and off-grid shorts, EINVAL and buffered fallback" {
    var d = try Temp.create();
    defer d.cleanup();
    var b: [8192]u8 align(4096) = undefined;
    for (0..3) |mode| {
        var sc: Short = .{};
        var s = try slab.Slab.open(a, d.fd, 0, 8192, 1 << 20, .{ .no_direct = mode == 1, .ctx = &sc, .pread = Short.read, .pwrite = Short.write, .event = Short.event });
        defer s.close(a);
        sc.refuse = mode == 2 and s.directFd() != null;
        if (mode == 0) std.debug.print("direct fd available={} ", .{s.directFd() != null});
        const p = s.pool.candidate().?;
        try s.range(0, 2, false, 0);
        @memset(&b, 77);
        try t.expectError(error.BufferTooSmall, s.write(p, b[0..4096], 4097));
        try t.expectError(error.TooLarge, s.write(p, &b, 8193));
        try t.expectError(error.Unaligned, slab.transfer(false, .{}, s.normal_fd, s.normal_fd, b[1..], 0));
        try s.write(p, &b, 4101);
        try s.flush();
        @memset(&b, 99);
        try s.read(p, &b, 4101);
        try t.expect(std.mem.allEqual(u8, b[0..4101], 77));
        try t.expect(std.mem.allEqual(u8, b[4101..], 0));
        try t.expect(sc.reads >= 3 and sc.writes >= 3 and sc.drops > 0);
        try t.expectEqual(null, s.directFd());
        try s.range(0, 2, true, 0);
        try s.read(p, &b, 4101);
        try t.expect(std.mem.allEqual(u8, &b, 0));
    }
}

const journal = @import("chunk_wal.zig");
const Ledger = struct {
    count: u64 = 0,
    pub fn replay(l: *Ledger, op: journal.Op, payload: []const u8) !void {
        if (op != .point_put or payload.len != 96 or payload[0] != l.count) return error.Corrupt;
        l.count += 1;
    }
    pub fn loadSnapshot(l: *Ledger, data: []const u8, chunks: u32, points: u32) !void {
        if (chunks != points or data.len != 4) return error.Corrupt;
        l.count = points;
    }
};
fn testWal(dir: c.fd_t) !journal.Wal {
    return journal.Wal.open(a, dir, .{}, .sliced, .{ .compat = @splat(1), .block_shift = 12, .small_stride = 4096, .max_chunks = 100, .max_points = 100, .max_payload = 128 }, 0);
}
const frame_len = 124;
fn seal(frame: []u8) void {
    std.mem.writeInt(u32, frame[20..24], std.hash.Crc32.hash(frame[0..20]), .little);
    std.mem.writeInt(u32, frame[frame.len - 4 ..][0..4], std.hash.Crc32.hash(frame[0 .. frame.len - 4]), .little);
}

test "every byte cut and bit flip in frame two, a valid orphan, zeroes and resealed bad sequence or length" {
    var d = try Temp.create();
    defer d.cleanup();
    var w = try testWal(d.fd);
    defer w.close();
    for (0..3) |i| try w.append(.point_put, &@as([96]u8, @splat(@intCast(i))), true);
    var raw: [3 * frame_len]u8 = undefined;
    _ = try slab.transfer(false, .{}, w.fd, null, &raw, 0);
    for (0..2 * frame_len + 4) |i| {
        var bytes = raw;
        const frame = bytes[frame_len..][0..frame_len];
        const size = if (i < frame_len) frame_len + i else bytes.len;
        if (i >= frame_len and i < 2 * frame_len) frame[i - frame_len] ^= 1;
        switch (i) {
            2 * frame_len => @memset(frame, 0),
            2 * frame_len + 1 => {
                std.mem.writeInt(u64, frame[8..16], 4, .little);
                seal(frame);
            },
            2 * frame_len + 2 => {
                std.mem.writeInt(u32, frame[16..20], 0xffffffff, .little);
                seal(frame);
            },
            2 * frame_len + 3 => {
                frame[24] = 7;
                seal(frame);
            },
            else => {},
        }
        try slab.truncate(w.fd, size);
        _ = try slab.transfer(true, .{}, w.fd, null, bytes[0..size], 0);
        var recovered = try testWal(d.fd);
        defer recovered.close();
        var l: Ledger = .{};
        try recovered.recover(&l);
        try t.expectEqual(1, l.count);
        try t.expectEqual(frame_len, try slab.fileSize(w.fd));
        try recovered.append(.point_put, &@as([96]u8, @splat(1)), true);
        try t.expectEqual(2, recovered.seq);
    }
}

test "snapshot resets WAL and replay starts at the next sequence" {
    var d = try Temp.create();
    defer d.cleanup();
    var w = try testWal(d.fd);
    defer w.close();
    try w.append(.point_put, &@as([96]u8, @splat(0)), true);
    var data: journal.Encoder = .{ .gpa = a };
    defer data.deinit();
    try data.add(&@as([68]u8, @splat(0)));
    try w.checkpoint(&data, 1, 1);
    try t.expectEqual(0, try slab.fileSize(w.fd));
    try w.append(.point_put, &@as([96]u8, @splat(1)), true);
    var w2 = try testWal(d.fd);
    defer w2.close();
    var l: Ledger = .{};
    try w2.recover(&l);
    try t.expectEqual(2, l.count);
    try t.expectEqual(2, w2.seq);
}

const engine = @import("chunk_backend.zig");
const format = @import("format.zig");
const Backend = engine.Backend;
const std_cfg: engine.Config = .{
    .compat = @splat(21),
    .limits = .{ .max_tokens = 4096, .block_tokens = 4, .block_bytes = 64, .max_small_bytes = 256 },
    .cap_bytes = 8 << 20,
};
const Page = [4096]u8;

fn digest(i: usize) format.Digest {
    return format.sha256(std.mem.asBytes(&i));
}

fn block(name: format.Digest, tokens: u32, buf: []const u8) format.BlockRef {
    return .{ .name = name, .tokens = tokens, .bytes = buf.len, .crc = format.crc32(buf), .sha = format.sha256(buf) };
}

fn record(key: format.Digest, blocks: []const format.BlockRef, chain: []const format.Digest, tail: []const u32) engine.PointRecord {
    const at: u32 = @intCast(chain.len * 4 + tail.len);
    return .{
        .manifest = .{ .key = key, .at = at, .block_tokens = 4, .lineage = .{ .root = @splat(3) }, .ids_bytes = @as(u64, at) * 4, .ids_crc = 0, .small_bytes = 0, .small_crc = 0, .blocks = blocks },
        .chain = chain,
        .tail = tail,
    };
}

fn stage(b: *Backend, ref: format.BlockRef, buf: engine.Buffer) !engine.PutBlockResult {
    return b.putBlock(ref.name, ref.sha, ref.crc, buf, ref.bytes);
}

fn writePoint(b: *Backend, id: usize, value: usize) !void {
    var page: Page align(4096) = @splat(12);
    std.mem.writeInt(u64, page[0..8], value, .little);
    const ref = block(digest(id), 4, page[0..64]);
    const result = try stage(b, ref, &page);
    errdefer b.abortBlocks(&.{result.pending});
    try b.commitPoint(record(digest(id), &.{ref}, &.{digest(value)}, &.{}), &page, 16, &.{result.pending});
}

fn checkPoint(b: *Backend, id: usize, value: usize) !void {
    var page: Page align(4096) = undefined;
    const key = digest(id);
    const data = b.pinBlock(key) orelse return error.MissingBlock;
    defer b.unpin(data.pos);
    const small = b.pinSmall(key) orelse return error.MissingSmall;
    defer b.unpin(small.pos);
    try b.readPinned(data, &page);
    try t.expectEqual(value, std.mem.readInt(u64, page[0..8], .little));
    try b.readPinned(small, &page);
    try t.expectEqual(value, std.mem.readInt(u64, page[0..8], .little));
    try t.expect(b.slot_to_chunk[data.pos.index()] != std.math.maxInt(u32));
}

test "point commit, SHA aliases, shared metadata and deletion survive WAL and checkpoint" {
    var dir = try Temp.create();
    defer dir.cleanup();
    {
        const b = try Backend.open(a, t.io, dir.fd, std_cfg);
        defer b.closeWithoutCheckpoint();
        try t.expectError(error.Busy, Backend.open(a, t.io, dir.fd, std_cfg));
        try writePoint(b, 1, 7);
        try writePoint(b, 2, 7);
        try t.expectEqual(3 * 4096, b.storedBytes());
        try b.touch(digest(2), -(@as(i96, 1) << 80));
        try b.markShared(digest(2));
        try checkPoint(b, 1, 7);
        try checkPoint(b, 2, 7);
    }
    {
        const b = try Backend.open(a, t.io, dir.fd, std_cfg);
        defer b.close();
        try checkPoint(b, 2, 7);
        try b.deletePoint(digest(1), &.{digest(1)});
        try t.expectEqual(null, b.pinBlock(digest(1)));
        try t.expectEqual(2 * 4096, b.storedBytes());
        try checkPoint(b, 2, 7);
    }
    const b = try Backend.open(a, t.io, dir.fd, std_cfg);
    defer b.close();
    try t.expectEqual(null, b.pinSmall(digest(1)));
    try checkPoint(b, 2, 7);
    const points = try b.exportRecoveredPoints(a);
    defer a.free(points);
    try t.expectEqual(1, points.len);
    defer points[0].deinit(a);
    try t.expectEqual(-(@as(i96, 1) << 80), points[0].used);
    try t.expect(points[0].manifest.flags.shared);
    try t.expectEqual(digest(7), points[0].chain[0]);
    try b.deletePoint(digest(2), &.{});
    try t.expectEqual(0, b.storedBytes());
    var page: Page align(4096) = undefined;
    try t.expectEqual(0, (try b.compactOneGroup(&page)).moved);
}

test "live Spark slots, direct transfers stop at the aligned boundary and no ids file exists" {
    var dir = try Temp.create();
    defer dir.cleanup();
    const logical = 455680;
    const slot = 458752;
    const small_size = 14483456;
    const cfg: engine.Config = .{
        .compat = digest(300),
        .limits = .{ .max_tokens = 512 * 1024, .block_tokens = 512, .block_bytes = logical, .max_small_bytes = small_size },
        .block_slot = slot,
        .small_slot = small_size,
        .cap_bytes = 256 << 20,
    };
    const buf = try a.alignedAlloc(u8, .fromByteUnits(4096), slot + 4096);
    defer a.free(buf);
    const small = try a.alignedAlloc(u8, .fromByteUnits(4096), small_size);
    defer a.free(small);
    @memset(buf, 0x5d);
    @memset(small, 0xa7);
    const ref = block(digest(22), 512, buf[0..logical]);
    {
        const b = try Backend.open(a, t.io, dir.fd, cfg);
        defer b.closeWithoutCheckpoint();
        try t.expectEqual(524288, b.blocks.stride);
        try t.expectEqual(14483456, b.small.stride);
        try t.expectEqual(8, b.small.growth);
        try t.expectError(error.BadLength, stage(b, ref, buf[0..logical]));
        const fresh = try stage(b, ref, buf[0..slot]);
        try t.expect(!fresh.dedup);
        try t.expect(std.mem.allEqual(u8, buf[logical..slot], 0));
        try t.expect(std.mem.allEqual(u8, buf[slot..], 0x5d));
        var rec = record(digest(20), &.{ref}, &.{digest(21)}, &.{});
        rec.manifest.block_tokens = 512;
        rec.manifest.at = 512;
        rec.manifest.ids_bytes = 2048;
        try b.commitPoint(rec, small, small.len, &.{fresh.pending});
        try t.expectEqual(128 << 20, try slab.fileSize(b.blocks.normal_fd));
        try t.expectEqual(8 * small_size, try slab.fileSize(b.small.normal_fd));
        try t.expectEqual(524288 + small_size, b.storedBytes());
    }
    const b = try Backend.open(a, t.io, dir.fd, cfg);
    defer b.close();
    const data = b.pinBlock(ref.name).?;
    defer b.unpin(data.pos);
    const state = b.pinSmall(digest(20)).?;
    defer b.unpin(state.pos);
    try t.expectEqual(logical, data.logical_len);
    try t.expectEqual(slot, data.aligned_len);
    try t.expectEqual(small_size, state.logical_len);
    try t.expectEqual(small_size, state.aligned_len);
    @memset(buf, 0x81);
    @memset(small, 0);
    try b.readPinned(data, buf[0..slot]);
    try b.readPinned(state, small);
    try t.expect(std.mem.allEqual(u8, buf[0..logical], 0x5d));
    try t.expect(std.mem.allEqual(u8, buf[logical..slot], 0));
    try t.expect(std.mem.allEqual(u8, buf[slot..], 0x81));
    try t.expect(std.mem.allEqual(u8, small, 0xa7));
    try b.checkpoint();
    var scan = try std.Io.Dir.openDir(.{ .handle = dir.fd }, t.io, "chunk_engine", .{ .iterate = true });
    defer scan.close(t.io);
    var it = scan.iterate();
    var files: u32 = 0;
    while (try it.next(t.io)) |entry| {
        try t.expect(!std.mem.endsWith(u8, entry.name, ".ids"));
        files += 1;
    }
    try t.expectEqual(4, files);
}

test "owner-sharded full blocks, tagged prefix, tail, sections, media, origin and lineage" {
    var dir = try Temp.create();
    defer dir.cleanup();
    var cfg = std_cfg;
    cfg.owner_layout = .owner_sharded;
    cfg.limits.own_part = 1;
    cfg.limits.foreign_block_bytes = 24;
    cfg.direct = false;
    const tail = [_]u32{ 15, 16 };
    const sections = [_]format.Section{.{ .name = try format.Name.of("rotary"), .offset = 0, .len = 8, .crc = 0 }};
    {
        const b = try Backend.open(a, t.io, dir.fd, cfg);
        defer b.close();
        var page: Page align(4096) = @splat(35);
        for (0..2) |part| {
            const full = block(digest(part * 10), 4, page[0..if (part == 0) @as(usize, 24) else 64]);
            const partial = block(digest(part * 10 + 1), 2, page[0..12]);
            const x = try stage(b, full, &page);
            const y = try stage(b, partial, &page);
            var rec = record(digest(part), &.{ full, partial }, &.{digest(900)}, &tail);
            rec.manifest.lineage.part = @intCast(part);
            rec.manifest.lineage.forks = &.{.{ .name = @splat(8), .at = 3 }};
            rec.manifest.origin = .{ .key = digest(88), .at = 3 };
            rec.manifest.owner_layout = .owner_sharded;
            rec.manifest.media = &.{.{ .start = 0, .len = 2, .digest = digest(1) }};
            rec.manifest.flags.has_raw = true;
            rec.manifest.ids_bytes *= 2;
            rec.manifest.prefix_tag = 12;
            rec.manifest.sections = &sections;
            const pending = [_]engine.PendingBlock{ x.pending, y.pending };
            if (part == 0) {
                rec.manifest.lineage.part = 1;
                try t.expectError(error.Corrupt, b.commitPoint(rec, &page, 40, &pending));
                rec.manifest.lineage.part = 0;
            }
            try b.commitPoint(rec, &page, 40, &pending);
        }
    }
    const b = try Backend.open(a, t.io, dir.fd, cfg);
    defer b.close();
    const recovered = try b.exportRecoveredPoints(a);
    defer {
        for (recovered) |*p| p.deinit(a);
        a.free(recovered);
    }
    try t.expectEqual(2, recovered.len);
    try t.expectEqual(3, b.live_chunks);
    for (recovered) |p| {
        const m = p.manifest;
        try t.expectEqualSlices(u32, &tail, p.tail);
        try t.expectEqual(digest(900), p.chain[0]);
        try t.expectEqual(12, m.prefix_tag);
        try t.expectEqual(3, m.lineage.forks[0].at);
        try t.expectEqual(digest(88), m.origin.?.key);
        try t.expectEqual(2, m.media[0].len);
        try t.expectEqualStrings("rotary", m.sections[0].name.slice());
        try t.expectEqual(cfg.limits.fullBlockBytes(m.lineage.part).?, m.blocks[0].bytes);
        try t.expectEqual(12, m.blocks[1].bytes);
    }
}

test "keep reuse retains one writer pin across parent eviction, child commit and sibling abort" {
    var dir = try Temp.create();
    defer dir.cleanup();
    const name = digest(1);
    {
        const b = try Backend.open(a, t.io, dir.fd, std_cfg);
        defer b.closeWithoutCheckpoint();
        try t.expectEqual(null, try b.retainBlock(name));
        try writePoint(b, 1, 73);
        const ref = b.points.getPtr(name).?.record.manifest.blocks[0];
        const child = (try b.retainBlock(name)).?;
        const sibling = (try b.retainBlock(name)).?;
        try t.expect(child.dedup and sibling.dedup and child.pos.eql(sibling.pos));
        try t.expect(child.pending.ticket != sibling.pending.ticket);
        try b.deletePoint(name, &.{name});
        try t.expectEqual(null, b.pinBlock(name));
        try t.expectEqual(2, b.names.get(name).?.staged);
        try t.expectEqual(0, b.names.get(name).?.refs);
        try t.expect(!b.blocks.states.isAlive(child.pos.index()));
        try t.expectEqual(1, b.blocks.states.refCount(child.pos.index()));
        try t.expectEqual(4096, b.storedBytes());
        // The lowest slot would be reused immediately if retention failed.
        for (4..12) |i| {
            try writePoint(b, i, i);
            const pin = b.pinBlock(digest(i)).?;
            defer b.unpin(pin.pos);
            try t.expect(!pin.pos.eql(child.pos));
        }
        try b.checkpoint();
        var page: Page align(4096) = @splat(35);
        const p2 = record(digest(2), &.{ref}, &.{digest(73)}, &.{});
        try t.expectError(error.MissingBlock, b.commitPoint(p2, &page, 8, &.{}));
        try b.commitPoint(p2, &page, 8, &.{child.pending});
        const pin = b.pinBlock(name).?;
        try t.expect(pin.pos.eql(child.pos));
        try b.readPinned(pin, &page);
        try t.expectEqual(73, std.mem.readInt(u64, page[0..8], .little));
        b.unpin(pin.pos);
        b.abortBlocks(&.{sibling.pending});
        try t.expectEqual(0, b.tickets.count());
        try t.expectEqual(0, b.names.get(name).?.staged);
        try t.expectEqual(1, b.names.get(name).?.refs);
        try checkMaps(b);
    }
    const b = try Backend.open(a, t.io, dir.fd, std_cfg);
    defer b.close();
    try t.expectEqual(null, b.pinSmall(name));
    try t.expect(b.points.contains(digest(2)));
    var page: Page align(4096) = undefined;
    const pin = b.pinBlock(name).?;
    defer b.unpin(pin.pos);
    try b.readPinned(pin, &page);
    try t.expectEqual(73, std.mem.readInt(u64, page[0..8], .little));
}

test "retaining staged names keeps aliases private and final abort releases the last extent" {
    var dir = try Temp.create();
    defer dir.cleanup();
    const b = try Backend.open(a, t.io, dir.fd, std_cfg);
    defer b.close();
    var page: Page align(4096) = @splat(5);
    const first = block(digest(1), 4, page[0..64]);
    const alias = block(digest(2), 4, page[0..64]);
    const fresh = try stage(b, first, &page);
    const retained = (try b.retainBlock(first.name)).?;
    b.abortBlocks(&.{fresh.pending});
    try b.commitPoint(record(digest(10), &.{first}, &.{digest(1)}, &.{}), &page, 8, &.{retained.pending});
    const link = try stage(b, alias, &page);
    try t.expect(link.pos.eql(fresh.pos));
    try t.expectEqual(null, b.pinBlock(alias.name));
    const keep = (try b.retainBlock(first.name)).?;
    try b.deletePoint(digest(10), &.{first.name});
    const after = (try b.retainBlock(first.name)).?;
    b.abortBlocks(&.{ keep.pending, after.pending });
    try t.expectEqual(null, try b.retainBlock(first.name));
    try t.expectEqual(4096, b.storedBytes());
    b.abortBlocks(&.{link.pending});
    try t.expectEqual(0, b.names.count());
    try t.expectEqual(0, b.tickets.count());
    try t.expectEqual(0, b.storedBytes());
    try checkMaps(b);
}

test "same name shared across points, cancelled tickets, stale ticket rejection and republish after eviction" {
    var dir = try Temp.create();
    defer dir.cleanup();
    const b = try Backend.open(a, t.io, dir.fd, std_cfg);
    defer b.close();
    var page: Page align(4096) = @splat(9);
    const one = block(digest(1), 4, page[0..64]);
    const two = block(digest(2), 4, page[0..64]);
    const x = try stage(b, one, &page);
    const y = try stage(b, two, &page);
    try t.expect(x.pos.eql(y.pos) and y.dedup);
    try t.expectEqual(null, b.pinBlock(one.name));
    const rec = record(digest(10), &.{one}, &.{digest(10)}, &.{});
    b.abortBlocks(&.{x.pending});
    try t.expectError(error.BadTicket, b.commitPoint(rec, &page, 20, &.{x.pending}));
    const z = try stage(b, one, &page);
    try b.commitPoint(rec, &page, 20, &.{z.pending});
    var other = rec;
    other.manifest.key = digest(11);
    try b.commitPoint(other, &page, 20, &.{});
    try t.expectError(error.SharedBlock, b.deletePoint(digest(10), &.{one.name}));
    try b.deletePoint(digest(10), &.{});
    const old = b.pinBlock(one.name).?;
    defer b.unpin(old.pos);
    try b.deletePoint(digest(11), &.{one.name});
    try t.expectEqual(null, b.pinBlock(one.name));
    try t.expectEqual(4096, b.storedBytes());
    try b.checkpoint();
    try b.commitPoint(record(digest(12), &.{two}, &.{digest(12)}, &.{}), &page, 20, &.{y.pending});
    const new = b.pinBlock(two.name).?;
    defer b.unpin(new.pos);
    try t.expect(old.pos.eql(new.pos));
    try b.readPinned(old, &page);
    try b.readPinned(new, &page);
    try t.expectEqual(0, b.tickets.count());
}

test "full shared capacity respects dying pins and immediately reuses after drain" {
    var dir = try Temp.create();
    defer dir.cleanup();
    var cfg = std_cfg;
    cfg.cap_bytes = 4 * 4096;
    const b = try Backend.open(a, t.io, dir.fd, cfg);
    defer b.close();
    try writePoint(b, 0, 0);
    try writePoint(b, 1, 1);
    try t.expectError(error.NoSpace, writePoint(b, 2, 2));
    const old = b.pinBlock(digest(0)).?;
    const state = b.pinSmall(digest(0)).?;
    try b.deletePoint(digest(0), &.{});
    try t.expectEqual(null, b.pinSmall(digest(0)));
    try t.expectError(error.NoSpace, writePoint(b, 2, 2));
    var page: Page align(4096) = undefined;
    try b.readPinned(old, &page);
    b.unpin(old.pos);
    try t.expectError(error.NoSpace, writePoint(b, 2, 2));
    try b.readPinned(state, &page);
    b.unpin(state.pos);
    try writePoint(b, 2, 2);
    const new = b.pinBlock(digest(2)).?;
    defer b.unpin(new.pos);
    try t.expect(new.pos.eql(old.pos));
    try t.expectEqual(cfg.cap_bytes, b.storedBytes());
    try t.expectEqual(0, b.tickets.count());
    try checkPoint(b, 1, 1);
    try checkPoint(b, 2, 2);
}

test "50 reopen cycles alternate checkpoint and WAL, evict and reuse" {
    var dir = try Temp.create();
    defer dir.cleanup();
    var cfg = std_cfg;
    cfg.cap_bytes = 4 * 4096;
    {
        const b = try Backend.open(a, t.io, dir.fd, cfg);
        defer b.closeWithoutCheckpoint();
        try writePoint(b, 0, 0);
    }
    for (0..50) |i| {
        const b = try Backend.open(a, t.io, dir.fd, cfg);
        defer if (i % 2 == 0) b.close() else b.closeWithoutCheckpoint();
        try checkPoint(b, i, i);
        try t.expectEqual(1, b.points.count());
        try b.deletePoint(digest(i), &.{digest(i)});
        try writePoint(b, i + 1, i + 1);
    }
}

const Fault = struct {
    step: slab.Step = .written,
    name: []const u8 = "",
    free_bytes: u64 = std.math.maxInt(u64),
    fail_fd: c.fd_t = -1,
    partial: bool = false,
    backend: ?*Backend = null,
    held: bool = false,
    snapshot_drops: usize = 0,
    wal_drops: usize = 0,
    log: [32]u8 = undefined,
    n: usize = 0,

    fn from(ctx: ?*anyopaque) *Fault {
        return @ptrCast(@alignCast(ctx.?));
    }
    fn crash(ctx: ?*anyopaque, step: slab.Step, name: []const u8) bool {
        const f = from(ctx);
        return f.step == step and std.mem.eql(u8, f.name, name);
    }
    fn free(ctx: ?*anyopaque) u64 {
        return from(ctx).free_bytes;
    }
    fn write(ctx: ?*anyopaque, fd: c.fd_t, buf: []const u8, off: u64) slab.Error!usize {
        const f = from(ctx);
        if (fd == f.fail_fd and !f.partial) return error.NoSpace;
        const want = if (fd == f.fail_fd) @max(1, buf.len / 2) else buf.len;
        if (fd == f.fail_fd) f.partial = false;
        const n = c.pwrite(fd, buf.ptr, want, @intCast(off));
        if (n < 0) return slab.errno();
        return @intCast(n);
    }
    fn event(ctx: ?*anyopaque, ev: slab.Event, name: []const u8) void {
        const f = from(ctx);
        if (ev == .drop_pages) {
            if (std.mem.eql(u8, name, "meta.ckpt")) f.snapshot_drops += 1;
            if (std.mem.eql(u8, name, "meta.wal")) f.wal_drops += 1;
        }
        const b = f.backend orelse return;
        if (b.mu.tryLock()) b.mu.unlock(b.io) else f.held = true;
        if (ev != .write and ev != .fsync) return;
        const ch: u8 = if (std.mem.eql(u8, name, "blocks.slab")) 'b' else if (std.mem.eql(u8, name, "small.slab")) 's' else 'w';
        if (f.n < f.log.len) {
            f.log[f.n] = if (ev == .write) ch else std.ascii.toUpper(ch);
            f.n += 1;
        }
    }
    fn config(f: *Fault) engine.Config {
        var cfg = std_cfg;
        cfg.direct = false;
        cfg.hooks = .{ .ctx = f, .free = free, .pwrite = write, .crash = crash, .event = event };
        return cfg;
    }
};

test "shared upgrade syncs before publication and survives a crash at the WAL barrier" {
    var dir = try Temp.create();
    defer dir.cleanup();
    {
        var f: Fault = .{};
        const b = try Backend.open(a, t.io, dir.fd, f.config());
        defer b.closeWithoutCheckpoint();
        try writePoint(b, 1, 1);
        try writePoint(b, 2, 2);
        f.backend = b;
        try b.touch(digest(1), 55);
        try t.expectEqualStrings("w", f.log[0..f.n]);
        try b.markShared(digest(1));
        try t.expectEqualStrings("wwW", f.log[0..f.n]);
        try t.expect(!f.held);
        f.step = .synced;
        f.name = "meta.wal";
        try t.expectError(error.Crashed, b.markShared(digest(2)));
        try t.expect(!b.points.getPtr(digest(2)).?.record.manifest.flags.shared);
    }
    const b = try Backend.open(a, t.io, dir.fd, std_cfg);
    defer b.close();
    try t.expect(b.points.getPtr(digest(1)).?.record.manifest.flags.shared);
    try t.expect(b.points.getPtr(digest(2)).?.record.manifest.flags.shared);
    try t.expectEqual(55, b.points.getPtr(digest(1)).?.record.used);
}

test "recovery drops checkpoint and WAL pages and keeps the post-checkpoint suffix" {
    var dir = try Temp.create();
    defer dir.cleanup();
    {
        const b = try Backend.open(a, t.io, dir.fd, std_cfg);
        defer b.closeWithoutCheckpoint();
        try writePoint(b, 1, 1);
        try b.checkpoint();
        try writePoint(b, 2, 2);
    }
    var f: Fault = .{};
    const b = try Backend.open(a, t.io, dir.fd, f.config());
    defer b.closeWithoutCheckpoint();
    try t.expectEqual(1, f.snapshot_drops);
    try t.expectEqual(1, f.wal_drops);
    try t.expectEqual(1, b.wal.records);
    try t.expect(try slab.fileSize(b.wal.fd) > 0);
    try checkPoint(b, 1, 1);
    try checkPoint(b, 2, 2);
}

test "partial checkpoint ENOSPC unlinks the temp and preserves the previous checkpoint and WAL" {
    const Partial = struct {
        fn write(_: ?*anyopaque, fd: c.fd_t, buf: []const u8, off: u64) slab.Error!usize {
            if (off != 0) return error.NoSpace;
            const n = c.pwrite(fd, buf.ptr, buf.len / 2, 0);
            if (n < 0) return slab.errno();
            return @intCast(n);
        }
    };
    var dir = try Temp.create();
    defer dir.cleanup();
    {
        const b = try Backend.open(a, t.io, dir.fd, std_cfg);
        defer b.closeWithoutCheckpoint();
        try writePoint(b, 1, 1);
        try b.checkpoint();
        try writePoint(b, 2, 2);
        b.wal.hooks.pwrite = Partial.write;
        try t.expectError(error.NoSpace, b.checkpoint());
        if (slab.openAt(b.dir, "meta.ckpt.tmp", .{ .ACCMODE = .RDONLY })) |fd| {
            _ = c.close(fd);
            return error.OrphanedCheckpoint;
        } else |err| try t.expectEqual(error.Missing, err);
    }
    const b = try Backend.open(a, t.io, dir.fd, std_cfg);
    defer b.close();
    try checkPoint(b, 1, 1);
    try checkPoint(b, 2, 2);
}

test "recovery after checkpoint rename truncates the fully covered WAL before new appends" {
    var dir = try Temp.create();
    defer dir.cleanup();
    {
        var f: Fault = .{ .step = .renamed, .name = "meta.ckpt" };
        const b = try Backend.open(a, t.io, dir.fd, f.config());
        defer b.closeWithoutCheckpoint();
        try writePoint(b, 1, 1);
        try t.expectError(error.Crashed, b.checkpoint());
        try t.expect(try slab.fileSize(b.wal.fd) > 0);
    }
    {
        const b = try Backend.open(a, t.io, dir.fd, std_cfg);
        defer b.closeWithoutCheckpoint();
        try t.expectEqual(0, try slab.fileSize(b.wal.fd));
        try t.expectEqual(0, b.wal.bytes);
        try t.expectEqual(0, b.wal.records);
        try t.expectEqual(1, b.wal.seq);
        try writePoint(b, 2, 2);
    }
    const b = try Backend.open(a, t.io, dir.fd, std_cfg);
    defer b.close();
    try t.expectEqual(2, b.wal.seq);
    try checkPoint(b, 1, 1);
    try checkPoint(b, 2, 2);
}

test "growth ENOSPC, free floor, partial payload and partial WAL roll back without publication" {
    var dir = try Temp.create();
    defer dir.cleanup();
    var f: Fault = .{};
    var cfg = f.config();
    cfg.hooks.fail_growth = true;
    {
        const b = try Backend.open(a, t.io, dir.fd, cfg);
        defer b.closeWithoutCheckpoint();
        try t.expectError(error.NoSpace, writePoint(b, 1, 1));
        try t.expectEqual(0, b.storedBytes());
    }
    cfg.hooks.fail_growth = false;
    cfg.floor_bytes = 65536;
    {
        const b = try Backend.open(a, t.io, dir.fd, cfg);
        defer b.closeWithoutCheckpoint();
        f.free_bytes = 65536 + 4095;
        try t.expectError(error.NoSpace, writePoint(b, 1, 1));
        try t.expectEqual(0, try slab.fileSize(b.blocks.normal_fd));
        f.free_bytes = 8 << 20;
        for ([_]c.fd_t{ b.blocks.normal_fd, b.small.normal_fd, b.wal.fd }) |bad| {
            f.fail_fd = bad;
            f.partial = true;
            try t.expectError(error.NoSpace, writePoint(b, 1, 1));
            try t.expectEqual(0, b.storedBytes());
            try t.expectEqual(0, try slab.fileSize(b.wal.fd));
            try t.expectEqual(null, b.pinBlock(digest(1)));
        }
        f.backend = b;
        f.fail_fd = -1;
        try writePoint(b, 1, 1);
        try t.expectEqualStrings("bsBSwW", f.log[0..f.n]);
        try t.expect(!f.held);
        const good = try slab.fileSize(b.wal.fd);
        f.fail_fd = b.wal.fd;
        f.partial = true;
        try t.expectError(error.NoSpace, b.deletePoint(digest(1), &.{}));
        try t.expectEqual(good, try slab.fileSize(b.wal.fd));
        f.backend = null;
        try checkPoint(b, 1, 1);
    }
    const b = try Backend.open(a, t.io, dir.fd, std_cfg);
    defer b.close();
    try checkPoint(b, 1, 1);
}

test "payload and WAL crash barriers before publication, including durable tombstone" {
    for ([_]Fault{
        .{ .step = .written, .name = "blocks.slab" }, .{ .step = .written, .name = "small.slab" },
        .{ .step = .synced, .name = "blocks.slab" },  .{ .step = .synced, .name = "small.slab" },
        .{ .step = .written, .name = "meta.wal" },    .{ .step = .synced, .name = "meta.wal" },
    }, 0..) |cut, i| {
        var dir = try Temp.create();
        defer dir.cleanup();
        var f = cut;
        {
            const b = try Backend.open(a, t.io, dir.fd, f.config());
            defer b.closeWithoutCheckpoint();
            try t.expectError(error.Crashed, writePoint(b, 1, 1));
            try t.expectEqual(null, b.pinSmall(digest(1)));
            try t.expectEqual(null, b.pinBlock(digest(1)));
        }
        const b = try Backend.open(a, t.io, dir.fd, std_cfg);
        defer b.close();
        // A complete unsynced frame may also survive a crash.
        if (i < 4) try t.expectEqual(0, b.storedBytes()) else try checkPoint(b, 1, 1);
    }
    var dir = try Temp.create();
    defer dir.cleanup();
    {
        var f: Fault = .{};
        const b = try Backend.open(a, t.io, dir.fd, f.config());
        defer b.closeWithoutCheckpoint();
        try writePoint(b, 5, 5);
        f.step = .synced;
        f.name = "meta.wal";
        try t.expectError(error.Crashed, b.deletePoint(digest(5), &.{}));
        try checkPoint(b, 5, 5);
        try t.expectError(error.NeedsRecovery, writePoint(b, 6, 6));
    }
    const b = try Backend.open(a, t.io, dir.fd, std_cfg);
    defer b.close();
    try t.expectEqual(0, b.storedBytes());
}

test "checkpoint crashes at temp write, sync, rename, directory barrier and WAL truncation" {
    for ([_]Fault{
        .{ .step = .written, .name = "meta.ckpt.tmp" }, .{ .step = .synced, .name = "meta.ckpt.tmp" },
        .{ .step = .renamed, .name = "meta.ckpt" },     .{ .step = .dir_synced, .name = "meta.ckpt" },
        .{ .step = .synced, .name = "meta.wal" },
    }) |cut| {
        var dir = try Temp.create();
        defer dir.cleanup();
        {
            var f: Fault = .{};
            const b = try Backend.open(a, t.io, dir.fd, f.config());
            defer b.closeWithoutCheckpoint();
            try writePoint(b, 1, 1);
            try b.checkpoint();
            try writePoint(b, 2, 2);
            f = cut;
            try t.expectError(error.Crashed, b.checkpoint());
        }
        {
            const b = try Backend.open(a, t.io, dir.fd, std_cfg);
            defer b.closeWithoutCheckpoint();
            try checkPoint(b, 1, 1);
            try checkPoint(b, 2, 2);
            try writePoint(b, 3, 3);
        }
        const b = try Backend.open(a, t.io, dir.fd, std_cfg);
        defer b.close();
        try t.expectEqual(3, b.wal.seq);
        try checkPoint(b, 3, 3);
    }
}

test "foreign compat refused for WAL and checkpoint, checkpoint corruption and valid-CRC hostile counts" {
    var dir = try Temp.create();
    defer dir.cleanup();
    var foreign = std_cfg;
    foreign.compat = digest(100);
    {
        const b = try Backend.open(a, t.io, dir.fd, std_cfg);
        defer b.closeWithoutCheckpoint();
        try writePoint(b, 1, 1);
    }
    try t.expectError(error.Foreign, Backend.open(a, t.io, dir.fd, foreign));
    {
        const b = try Backend.open(a, t.io, dir.fd, std_cfg);
        defer b.close();
        try checkPoint(b, 1, 1);
    }
    try t.expectError(error.Foreign, Backend.open(a, t.io, dir.fd, foreign));
    const fd = try slab.openAt(dir.fd, "chunk_engine/meta.ckpt", .{ .ACCMODE = .RDWR });
    defer _ = c.close(fd);
    const raw = try a.alloc(u8, try slab.fileSize(fd));
    defer a.free(raw);
    _ = try slab.transfer(false, .{}, fd, null, raw, 0);
    for ([_]usize{ 0, 6, 35, 63, 64, 100, raw.len - 1 }) |at| {
        raw[at] ^= 1;
        _ = try slab.transfer(true, .{}, fd, null, raw, 0);
        try t.expectError(error.Corrupt, Backend.open(a, t.io, dir.fd, std_cfg));
        raw[at] ^= 1;
    }
    for ([_]usize{ 52, 56, 60, 64, 88 }) |at| {
        const bad = try a.dupe(u8, raw);
        defer a.free(bad);
        @memset(bad[at..][0..4], 255);
        std.mem.writeInt(u32, bad[bad.len - 4 ..][0..4], format.crc32(bad[0 .. bad.len - 4]), .little);
        _ = try slab.transfer(true, .{}, fd, null, bad, 0);
        try t.expectError(error.Corrupt, Backend.open(a, t.io, dir.fd, std_cfg));
    }
    try slab.truncate(fd, 40);
    try t.expectError(error.Corrupt, Backend.open(a, t.io, dir.fd, std_cfg));
}

test "corrupt payload fails verification and resealed bad WAL positions cannot alias a live slot" {
    var dir = try Temp.create();
    defer dir.cleanup();
    var end: u64 = 0;
    {
        const b = try Backend.open(a, t.io, dir.fd, std_cfg);
        defer b.closeWithoutCheckpoint();
        try writePoint(b, 1, 1);
        end = b.wal.bytes;
        try writePoint(b, 2, 2);
        try writePoint(b, 3, 3);
        var page: Page align(4096) = undefined;
        const pin = b.pinBlock(digest(1)).?;
        defer b.unpin(pin.pos);
        const state = b.pinSmall(digest(1)).?;
        defer b.unpin(state.pos);
        var zero = [_]u8{0};
        for ([_]engine.PinnedExtent{ pin, state }, [_]c.fd_t{ b.blocks.normal_fd, b.small.normal_fd }) |ext, fd| {
            _ = try slab.transfer(true, .{}, fd, null, &zero, ext.offset);
            try t.expectError(error.Corrupt, b.readPinned(ext, &page));
        }
    }
    const fd = try slab.openAt(dir.fd, "chunk_engine/meta.wal", .{ .ACCMODE = .RDWR });
    defer _ = c.close(fd);
    const raw = try a.alloc(u8, try slab.fileSize(fd));
    defer a.free(raw);
    _ = try slab.transfer(false, .{}, fd, null, raw, 0);
    const second = raw[end..][0..end];
    const good = second[end - 12 ..][0..8].*;
    for ([_]u64{ 0xffff_ffff_ffff_ffff, 0x0c00_0000_0000, 0x0c01_0000_0001, 0x0c00_ffff_ffff }) |bad| {
        std.mem.writeInt(u64, second[end - 12 ..][0..8], bad, .little);
        seal(second);
        _ = try slab.transfer(true, .{}, fd, null, raw, 0);
        const b = try Backend.open(a, t.io, dir.fd, std_cfg);
        defer b.closeWithoutCheckpoint();
        try t.expectEqual(1, b.points.count());
        try t.expectEqual(end, try slab.fileSize(fd));
        try t.expectEqual(2 * 4096, b.storedBytes());
    }
    @memcpy(second[end - 12 ..][0..8], &good);
    seal(second);
    for (0..end) |cut| {
        _ = try slab.transfer(true, .{}, fd, null, raw[0 .. end + cut], 0);
        const b = try Backend.open(a, t.io, dir.fd, std_cfg);
        defer b.closeWithoutCheckpoint();
        try t.expectEqual(1, b.points.count());
        try t.expectEqual(end, try slab.fileSize(fd));
    }
    std.debug.print("POINT_PUT byte cuts={d} ", .{end});
}

// Fill slots 0..254 in a single batch. Slots 255 and 256 alternate between
// the two hot points in the reader/writer stress test.
fn fillLow(b: *Backend) !void {
    var page: Page align(4096) = @splat(88);
    var blocks: [255]format.BlockRef = undefined;
    var chain: [255]format.Digest = undefined;
    var pending: [255]engine.PendingBlock = undefined;
    var count: usize = 0;
    errdefer b.abortBlocks(pending[0..count]);
    for (&blocks, &chain, &pending, 0..) |*ref, *ch, *tk, i| {
        std.mem.writeInt(u64, page[0..8], i, .little);
        ch.* = digest(i + 100);
        ref.* = block(ch.*, 4, page[0..64]);
        tk.* = (try stage(b, ref.*, &page)).pending;
        count += 1;
    }
    try b.commitPoint(record(digest(999), &blocks, &chain, &.{}), &page, 8, &pending);
}

fn checkMaps(b: *Backend) !void {
    var count: u64 = 0;
    for (b.slot_to_chunk, 0..) |id, i| {
        const used = b.blocks.pool.groups[i / 256].map.contains(@truncate(i));
        try t.expectEqual(used, id != std.math.maxInt(u32));
        try t.expectEqual(used, b.blocks.states.isAlive(@intCast(i)));
        try t.expectEqual(0, b.blocks.states.refCount(@intCast(i)));
        if (!used) continue;
        count += 1;
        const chunk = b.chunks.items[id];
        try t.expectEqual(i, chunk.pos.index());
        try t.expectEqual(id, b.by_sha.get(chunk.sha).?);
    }
    try t.expectEqual(count, b.live_chunks);
    try t.expectEqual(count, b.blocks.pool.occupied);
    try t.expectEqual(b.points.count(), b.small.pool.occupied);
    for (b.blocks.pool.groups) |g| try conservation(g.map);
    for (b.small.pool.groups) |g| try conservation(g.map);
}

test "compaction yields before hole punching when a foreground writer queues during migration" {
    const Foreground = struct {
        b: *Backend,
        start: std.Io.Event = .unset,
        failure: ?anyerror = null,

        fn run(f: *@This()) void {
            f.start.waitUncancelable(f.b.io);
            f.b.touch(digest(1), 42) catch |err| {
                f.failure = err;
            };
        }

        fn event(ctx: ?*anyopaque, ev: slab.Event, _: []const u8) void {
            if (ev != .write) return;
            const f: *@This() = @ptrCast(@alignCast(ctx.?));
            f.start.set(f.b.io);
            // Hold the migration at its payload write until touch queues.
            while (true) {
                f.b.mu.lockUncancelable(f.b.io);
                const waiting = f.b.waiting;
                f.b.mu.unlock(f.b.io);
                if (waiting != 0) return;
                std.Thread.yield() catch {};
            }
        }
    };
    var dir = try Temp.create();
    defer dir.cleanup();
    const b = try Backend.open(a, t.io, dir.fd, std_cfg);
    defer b.close();
    try fillLow(b);
    try writePoint(b, 0, 0);
    try writePoint(b, 1, 1);
    try b.deletePoint(digest(0), &.{});
    var page: Page align(4096) = undefined;
    var fg: Foreground = .{ .b = b };
    {
        const worker = try std.Thread.spawn(.{}, Foreground.run, .{&fg});
        defer {
            fg.start.set(b.io);
            worker.join();
        }
        b.blocks.hooks = .{ .ctx = &fg, .event = Foreground.event };
        defer b.blocks.hooks = std_cfg.hooks;
        const stats = try b.compactOneGroup(&page);
        try t.expectEqual(1, stats.moved);
        try t.expectEqual(0, stats.reclaimed_bytes);
    }
    if (fg.failure) |err| return err;
    try t.expectEqual(42, b.points.getPtr(digest(1)).?.record.used);
    try t.expectEqual(.empty, b.blocks.pool.groups[1].state);
    try t.expectEqual(1 << 20, (try b.compactOneGroup(&page)).reclaimed_bytes);
    try checkPoint(b, 1, 1);
}

test "crash during relocation retains old or new binding and rebuilds the exact reverse map" {
    for ([_]Fault{
        .{ .step = .written, .name = "blocks.slab" }, .{ .step = .synced, .name = "blocks.slab" },
        .{ .step = .written, .name = "meta.wal" },    .{ .step = .synced, .name = "meta.wal" },
    }, 0..) |cut, i| {
        var dir = try Temp.create();
        defer dir.cleanup();
        var page: Page align(4096) = undefined;
        {
            var f: Fault = .{};
            const b = try Backend.open(a, t.io, dir.fd, f.config());
            defer b.closeWithoutCheckpoint();
            try fillLow(b);
            try writePoint(b, 0, 0);
            try writePoint(b, 1, 1);
            try b.checkpoint();
            try b.deletePoint(digest(0), &.{});
            f = cut;
            try t.expectError(error.Crashed, b.compactOneGroup(&page));
        }
        const b = try Backend.open(a, t.io, dir.fd, std_cfg);
        defer b.close();
        try checkPoint(b, 1, 1);
        try checkMaps(b);
        const pin = b.pinBlock(digest(1)).?;
        try t.expectEqual(if (i < 2) @as(u32, 256) else 255, pin.pos.index());
        b.unpin(pin.pos);
        const stats = try b.compactOneGroup(&page);
        try t.expectEqual(if (i < 2) @as(u64, 1) else 0, stats.moved);
        try t.expectEqual(1 << 20, stats.reclaimed_bytes);
        try t.expectEqual(.unallocated, b.blocks.pool.groups[1].state);
        try checkMaps(b);
        try checkPoint(b, 1, 1);
    }
}

const Race = struct {
    const readers = 4;
    const rounds = 64;
    const probes = 64;
    const Counter = std.atomic.Value(u32);
    b: *Backend,
    phase: Counter = .init(0),
    arrived: Counter = .init(0),
    failed: std.atomic.Value(bool) = .init(false),
    hits: Counter = .init(0),

    fn wait(r: *Race, counter: *Counter, target: usize) !void {
        while (counter.load(.acquire) < target) {
            if (r.failed.load(.acquire)) return error.RaceFailed;
            std.Thread.yield() catch {};
        }
    }

    fn announce(r: *Race, phase: usize) void {
        r.phase.store(@intCast(phase), .release);
    }

    fn arrive(r: *Race) void {
        _ = r.arrived.fetchAdd(1, .acq_rel);
    }

    fn run(r: *Race, index: usize) void {
        r.reader(index) catch {
            r.failed.store(true, .release);
        };
    }

    fn verify(r: *Race, pin: engine.PinnedExtent, value: usize, page: engine.Buffer) !void {
        try r.b.readPinned(pin, page);
        if (std.mem.readInt(u64, page[0..8], .little) != value) return error.StaleBytes;
    }

    fn probe(r: *Race, random: std.Random, round: usize, page: engine.Buffer) !void {
        for (0..probes) |_| {
            const high = random.boolean();
            const id = if (high) (round + 1) % 2 else round % 2;
            const key = digest(id);
            const pin = (if (random.boolean()) r.b.pinSmall(key) else r.b.pinBlock(key)) orelse {
                if (high) return error.LostBinding;
                continue;
            };
            defer r.b.unpin(pin.pos);
            if (random.boolean()) std.Thread.yield() catch {};
            try r.verify(pin, 1000 + round + @as(usize, @intFromBool(high)), page);
            _ = r.hits.fetchAdd(1, .monotonic);
        }
    }

    fn reader(r: *Race, index: usize) !void {
        var page: Page align(4096) = undefined;
        var rng = std.Random.DefaultPrng.init(0x5eed + index);
        for (0..rounds) |round| {
            const base = 4 * round;
            try r.wait(&r.phase, base + 1);
            const low_key = digest(round % 2);
            const old = (if (index % 2 == 0) r.b.pinBlock(low_key) else r.b.pinSmall(low_key)) orelse return error.LostBinding;
            const moving = r.b.pinBlock(digest((round + 1) % 2)) orelse return error.LostBinding;
            if (moving.pos.index() != 256) return error.BadGroup;
            r.arrive();
            try r.wait(&r.phase, base + 2);
            try r.probe(rng.random(), round, &page);
            try r.verify(old, 1000 + round, &page);
            r.b.unpin(old.pos);
            r.arrive();
            try r.wait(&r.phase, base + 3);
            try r.probe(rng.random(), round, &page);
            try r.wait(&r.phase, base + 4);
            try r.verify(moving, 1001 + round, &page);
            r.b.unpin(moving.pos);
            r.arrive();
        }
    }

    fn writer(r: *Race) !void {
        var page: Page align(4096) = undefined;
        for (0..rounds) |round| {
            const base = 4 * round;
            const arrived = 3 * readers * round;
            r.announce(base + 1);
            try r.wait(&r.arrived, arrived + readers);
            r.announce(base + 2);
            try r.b.deletePoint(digest(round % 2), &.{});
            try r.wait(&r.arrived, arrived + 2 * readers);
            r.announce(base + 3);
            const stats = try r.b.compactOneGroup(&page);
            try t.expectEqual(1, stats.moved);
            try t.expectEqual(0, stats.reclaimed_bytes);
            try t.expect(!r.b.blocks.states.isAlive(256));
            try t.expect(r.b.blocks.states.refCount(256) >= readers);
            r.announce(base + 4);
            try r.wait(&r.arrived, arrived + 3 * readers);
            try t.expectEqual(0, r.b.blocks.states.refCount(256));
            try writePoint(r.b, round % 2, 1002 + round);
        }
    }

    fn exercise(r: *Race) !void {
        var threads: [readers]std.Thread = undefined;
        var started: usize = 0;
        defer for (threads[0..started]) |thread| thread.join();
        errdefer r.failed.store(true, .release);
        for (&threads, 0..) |*thread, i| {
            thread.* = try std.Thread.spawn(.{}, run, .{ r, i });
            started += 1;
        }
        try r.writer();
    }
};

test "four readers fuzz lookup, deletion, old pins, migration, reclaim and ABA reuse" {
    var dir = try Temp.create();
    defer dir.cleanup();
    var cfg = std_cfg;
    cfg.direct = false;
    {
        const b = try Backend.open(a, t.io, dir.fd, cfg);
        defer b.closeWithoutCheckpoint();
        try fillLow(b);
        try writePoint(b, 0, 1000);
        try writePoint(b, 1, 1001);
        var race: Race = .{ .b = b };
        try race.exercise();
        try t.expect(!race.failed.load(.acquire));
        try checkMaps(b);
        std.debug.print("readers={d} rounds={d} held={d} probes={d} hits={d} ", .{
            Race.readers, Race.rounds, 2 * Race.readers * Race.rounds, 2 * Race.readers * Race.rounds * Race.probes, race.hits.load(.acquire),
        });
    }
    const b = try Backend.open(a, t.io, dir.fd, cfg);
    defer b.close();
    try checkPoint(b, 0, 1000 + Race.rounds);
    try checkPoint(b, 1, 1001 + Race.rounds);
    try checkMaps(b);
}

fn allocationRun(gpa: std.mem.Allocator) !void {
    var dir = try Temp.create();
    defer dir.cleanup();
    var cfg = std_cfg;
    cfg.cap_bytes = 16 * 4096;
    cfg.direct = false;
    {
        const b = try Backend.open(gpa, t.io, dir.fd, cfg);
        defer b.closeWithoutCheckpoint();
        try writePoint(b, 0, 1);
        try b.checkpoint();
        try writePoint(b, 1, 1);
    }
    const b = try Backend.open(gpa, t.io, dir.fd, cfg);
    defer b.closeWithoutCheckpoint();
    const points = try b.exportRecoveredPoints(gpa);
    defer {
        for (points) |*p| p.deinit(gpa);
        gpa.free(points);
    }
    try b.deletePoint(digest(0), &.{});
    try b.checkpoint();
}

test "allocation failure at every open, stage, commit, rotate, recover, export and delete allocation" {
    try t.checkAllAllocationFailures(a, allocationRun, .{});
}

test "tight cap works without hole punching and reopened sparse files share one reservation budget" {
    for ([_]bool{ true, false }) |punch| {
        var dir = try Temp.create();
        defer dir.cleanup();
        var cfg = std_cfg;
        cfg.cap_bytes = 4 * 4096;
        cfg.punch_holes = punch;
        {
            const b = try Backend.open(a, t.io, dir.fd, cfg);
            defer b.close();
            try writePoint(b, 0, 0);
            try writePoint(b, 1, 1);
            try b.deletePoint(digest(1), &.{});
        }
        const b = try Backend.open(a, t.io, dir.fd, cfg);
        defer b.close();
        try writePoint(b, 1, 1);
        try t.expect(b.reserved <= cfg.cap_bytes);
        try checkPoint(b, 0, 0);
        try checkPoint(b, 1, 1);
    }
}

test "2 TiB sparse slab writes only the final slot above 32-bit file offsets" {
    var dir = try Temp.create();
    defer dir.cleanup();
    const capacity: u64 = 2 << 40;
    var s = try slab.Slab.open(a, dir.fd, 0, 458752, capacity, .{});
    defer s.close(a);
    const pos: bits.Position = .{ .group = 16383, .slot = 255, .stride_shift = 19 };
    try t.expectEqual(4194303, pos.index());
    try s.range(pos.index(), 1, false, 0);
    try t.expectEqual(capacity, try slab.fileSize(s.normal_fd));
    var page: Page align(4096) = @splat(237);
    try s.write(pos, &page, 75);
    try s.flush();
    @memset(&page, 0);
    try s.read(pos, &page, 75);
    try t.expect(std.mem.allEqual(u8, page[0..75], 237));
    try s.read(.{ .group = 0, .slot = 255, .stride_shift = 19 }, &page, 75);
    try t.expect(std.mem.allEqual(u8, &page, 0));
}

test "AIO descriptors verify logical bytes only and refuse short completions" {
    var dir = try Temp.create();
    defer dir.cleanup();
    const b = try Backend.open(a, t.io, dir.fd, std_cfg);
    defer b.close();
    try writePoint(b, 1, 1);
    try writePoint(b, 2, 2);
    try t.expectEqual(254, b.emptySlotsInActiveGroups());
    var page: Page align(4096) = undefined;
    const pin = b.pinBlock(digest(2)).?;
    defer b.unpin(pin.pos);
    try t.expectEqual(4096, pin.offset);
    try t.expectEqual(4096, pin.aligned_len);
    const got = c.pread(pin.fd, &page, pin.aligned_len, @intCast(pin.offset));
    try t.expectEqual(4096, got);
    try t.expectError(error.ShortRead, pin.verify(b.crc, &page, 4095));
    page[4000] ^= 1;
    try pin.verify(b.crc, &page, @intCast(got));
    page[2] ^= 1;
    try t.expectError(error.Corrupt, pin.verify(b.crc, &page, @intCast(got)));
}

test "borrowed Store hook bridge forwards context, short writes, events and crash cuts" {
    const Interface = struct {
        pub const Buffer = engine.Buffer;
        pub const Hooks = engine.Hooks;
        pub const Event = slab.Event;
        pub const Step = slab.Step;
        pub fn crashAt(h: *const Hooks, step: Step, name: []const u8) bool {
            return h.crash.?(h.ctx, step, name);
        }
    };
    var f: Fault = .{ .step = .synced, .name = "small.slab", .free_bytes = 99 };
    const cfg = f.config();
    const hooks = slab.Hooks.fromFsio(Interface, &cfg.hooks);
    try t.expectEqual(99, hooks.free.?(hooks.ctx));
    try t.expectError(error.NoSpace, hooks.pwrite.?(hooks.ctx, -1, "data", 0));
    hooks.note(.fsync, "meta.wal");
    try t.expectError(error.Crashed, hooks.cut(.synced, "small.slab"));
}

const Writer = struct {
    b: *Backend,
    id: usize,
    failure: ?anyerror = null,

    fn run(w: *Writer) void {
        w.exercise() catch |err| {
            w.failure = err;
        };
    }

    fn exercise(w: *Writer) !void {
        for (0..32) |i| {
            const id = w.id * 32 + i;
            try writePoint(w.b, id, i);
            try w.b.touch(digest(id), @intCast(i));
            if (i % 7 == 0) try w.b.checkpoint();
            if (i % 2 == 0) try w.b.deletePoint(digest(id), &.{});
        }
    }
};

test "multiple writers serialize WAL appends, shared staging, cancellation and rotation" {
    var dir = try Temp.create();
    defer dir.cleanup();
    {
        const b = try Backend.open(a, t.io, dir.fd, std_cfg);
        defer b.closeWithoutCheckpoint();
        var writers: [3]Writer = undefined;
        var threads: [3]std.Thread = undefined;
        {
            var n: usize = 0;
            defer for (threads[0..n]) |th| th.join();
            for (&writers, &threads, 0..) |*w, *th, i| {
                w.* = .{ .b = b, .id = i };
                th.* = try std.Thread.spawn(.{}, Writer.run, .{w});
                n += 1;
            }
        }
        for (writers) |w| if (w.failure) |err| return err;
        try checkMaps(b);
    }
    const b = try Backend.open(a, t.io, dir.fd, std_cfg);
    defer b.close();
    try checkMaps(b);
    try t.expectEqual(240, b.wal.seq);
    try t.expectEqual(48, b.points.count());
    try t.expectEqual(16, b.live_chunks);
    for (0..96) |id| {
        if (id % 2 == 1) try checkPoint(b, id, id % 32) else try t.expectEqual(null, b.pinSmall(digest(id)));
    }
}
