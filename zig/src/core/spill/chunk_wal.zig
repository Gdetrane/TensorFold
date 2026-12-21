//! Single-writer log. One seal covers a whole point and all its chunk
//! bindings (or removals), so recovery cannot expose half of a batch.
const std = @import("std");
const c = std.c;
const Allocator = std.mem.Allocator;
const disk = @import("chunk_slab.zig");
const Digest = @import("format.zig").Digest;
const Crc = @import("crc32.zig").Backend;
pub const header_len = 24;
pub const snapshot_header = 64;
const version = 1;
const log_name = "meta.wal";
const snapshot_name = "meta.ckpt";
const temp_name = "meta.ckpt.tmp";

pub const Op = enum(u8) {
    chunk_add = 1,
    chunk_link = 2,
    chunk_move = 3,
    chunk_del = 4,
    point_put = 5,
    point_del = 6,
    point_shared = 7,
    point_touch = 8,
    checkpoint_barrier = 9,
};

pub const Encoder = struct {
    gpa: Allocator,
    bytes: std.ArrayList(u8) = .empty,

    pub fn deinit(e: *Encoder) void {
        e.bytes.deinit(e.gpa);
    }

    pub fn add(e: *Encoder, data: []const u8) !void {
        try e.bytes.appendSlice(e.gpa, data);
    }

    pub fn int(e: *Encoder, comptime T: type, x: T) !void {
        const b = try e.bytes.addManyAsSlice(e.gpa, @bitSizeOf(T) / 8);
        put(T, b, x);
    }
};

pub const Decoder = struct {
    rest: []const u8,

    pub fn take(d: *Decoder, len: usize) ![]const u8 {
        if (len > d.rest.len) return error.Corrupt;
        defer d.rest = d.rest[len..];
        return d.rest[0..len];
    }

    pub fn int(d: *Decoder, comptime T: type) !T {
        return get(T, try d.take(@bitSizeOf(T) / 8));
    }

    pub fn digest(d: *Decoder) !Digest {
        return (try d.take(32))[0..32].*;
    }

    pub fn finish(d: Decoder) !void {
        if (d.rest.len != 0) return error.Corrupt;
    }
};

fn get(comptime T: type, raw: []const u8) T {
    return std.mem.readInt(T, raw[0 .. @bitSizeOf(T) / 8], .little);
}

fn put(comptime T: type, raw: []u8, x: T) void {
    std.mem.writeInt(T, raw[0 .. @bitSizeOf(T) / 8], x, .little);
}

pub const Geometry = struct {
    compat: Digest,
    block_shift: u8,
    small_stride: u32,
    max_chunks: u64,
    max_points: u64,
    max_payload: u32,
};

pub const Wal = struct {
    gpa: Allocator,
    dir: c.fd_t,
    fd: c.fd_t,
    hooks: disk.Hooks,
    crc: Crc,
    geometry: Geometry,
    floor: u64,
    seq: u64 = 0,
    bytes: u64 = 0,
    records: u64 = 0,
    poisoned: bool = false,

    pub fn open(gpa: Allocator, dir: c.fd_t, hooks: disk.Hooks, crc: Crc, geometry: Geometry, floor: u64) !Wal {
        const fd = try disk.openAt(dir, log_name, .{ .ACCMODE = .RDWR, .CREAT = true });
        errdefer _ = c.close(fd);
        _ = try disk.fileSize(fd);
        return .{ .gpa = gpa, .dir = dir, .fd = fd, .hooks = hooks, .crc = crc, .geometry = geometry, .floor = floor };
    }

    pub fn close(w: *Wal) void {
        _ = c.close(w.fd);
    }

    pub fn due(w: *const Wal) bool {
        return w.bytes >= 32 << 20 or w.records >= 65536;
    }

    fn trim(w: *Wal, end: u64) !void {
        try disk.truncate(w.fd, end);
        try disk.sync(w.hooks, w.fd, log_name, false);
        w.bytes = end;
    }

    /// Only advisory touches may defer the durability barrier.
    pub fn append(w: *Wal, op: Op, payload: []const u8, durable: bool) !void {
        if (w.poisoned) return error.NeedsRecovery;
        if (payload.len > w.geometry.max_payload or w.seq >= std.math.maxInt(u64) - 1) return error.TooLarge;
        const len = 28 + payload.len;
        if (w.bytes > std.math.maxInt(i64) - len) return error.TooLarge;
        try disk.checkFloor(w.hooks, w.fd, w.floor, std.mem.alignForward(u64, len, disk.alignment));
        const frame = try w.gpa.alloc(u8, len);
        defer w.gpa.free(frame);
        @memcpy(frame[0..4], "TFWL");
        put(u16, frame[4..], version);
        frame[6] = @backingInt(op);
        frame[7] = 0;
        put(u64, frame[8..], w.seq + 1);
        put(u32, frame[16..], @intCast(payload.len));
        put(u32, frame[20..], w.crc.checksum(frame[0..20]));
        @memcpy(frame[24..][0..payload.len], payload);
        put(u32, frame[len - 4 ..], w.crc.checksum(frame[0 .. len - 4]));

        // A failed append must never leave a valid but unpublished binding
        // in front of a later reuse. If rollback fails, require a reopen.
        w.writeFrame(frame, durable) catch |err| {
            if (err == error.Crashed) {
                w.poisoned = true;
            } else {
                w.trim(w.bytes) catch {
                    w.poisoned = true;
                };
            }
            return err;
        };
        w.seq += 1;
        w.records += 1;
        w.bytes += len;
    }

    fn writeFrame(w: *Wal, frame: []u8, durable: bool) !void {
        _ = try disk.transfer(true, w.hooks, w.fd, null, frame, w.bytes);
        w.hooks.note(.write, log_name);
        try w.hooks.cut(.written, log_name);
        if (durable) try disk.sync(w.hooks, w.fd, log_name, false);
    }

    /// The fixed header stores the power-of-two block stride as a shift.
    /// Bytes 8..40 are the complete namespace digest, 40..44 small stride,
    /// 44..52 sequence, 52..64 chunk count, point count and payload length.
    pub fn checkpoint(w: *Wal, snapshot: *Encoder, chunks: u32, points: u32) !void {
        if (w.poisoned) return error.NeedsRecovery;
        const size = snapshot.bytes.items.len;
        if (size < snapshot_header or size - snapshot_header > std.math.maxInt(u32)) return error.TooLarge;
        try disk.checkFloor(w.hooks, w.fd, w.floor, std.mem.alignForward(u64, size + 4, disk.alignment));
        const header = snapshot.bytes.items[0..snapshot_header];
        @memcpy(header[0..4], "TFCK");
        put(u16, header[4..], version);
        header[6] = w.geometry.block_shift;
        header[7] = 0;
        @memcpy(header[8..40], &w.geometry.compat);
        put(u32, header[40..], w.geometry.small_stride);
        put(u64, header[44..], w.seq);
        put(u32, header[52..], chunks);
        put(u32, header[56..], points);
        put(u32, header[60..], @intCast(size - snapshot_header));
        try snapshot.int(u32, w.crc.checksum(snapshot.bytes.items));

        // Unlink any abandoned temp first. Never truncate a planted hard link.
        try w.unlinkTemp();
        const temp = try disk.openAt(w.dir, temp_name, .{ .ACCMODE = .WRONLY, .CREAT = true, .EXCL = true });
        defer _ = c.close(temp);
        w.rotate(temp, snapshot.bytes.items) catch |err| {
            if (err == error.Crashed) {
                w.poisoned = true;
            } else {
                try w.unlinkTemp();
            }
            return err;
        };
    }

    fn unlinkTemp(w: *Wal) !void {
        while (c.unlinkat(w.dir, temp_name, 0) != 0) {
            const err = disk.errno();
            if (err == error.Missing) return;
            if (err != error.Interrupted) return err;
        }
    }

    fn rotate(w: *Wal, temp: c.fd_t, data: []u8) !void {
        _ = try disk.transfer(true, w.hooks, temp, null, data, 0);
        w.hooks.note(.write, temp_name);
        try w.hooks.cut(.written, temp_name);
        try disk.sync(w.hooks, temp, temp_name, false);
        disk.drop(w.hooks, temp, temp_name, 0, 0);
        if (c.renameat(w.dir, temp_name, w.dir, snapshot_name) != 0) return disk.errno();
        w.hooks.note(.rename, snapshot_name);
        try w.hooks.cut(.renamed, snapshot_name);
        try disk.sync(w.hooks, w.dir, snapshot_name, true);
        w.trim(0) catch |err| {
            w.poisoned = true;
            return err;
        };
        w.records = 0;
    }

    fn loadSnapshot(w: *Wal, consumer: anytype) !void {
        const fd = disk.openAt(w.dir, snapshot_name, .{ .ACCMODE = .RDONLY }) catch |err| switch (err) {
            error.Missing => return,
            else => return err,
        };
        defer _ = c.close(fd);
        // Defer order unmaps the snapshot before advising the open fd.
        defer disk.drop(w.hooks, fd, snapshot_name, 0, 0);
        const size = try disk.fileSize(fd);
        if (size < snapshot_header + 4 or size > @as(u64, std.math.maxInt(u32)) + snapshot_header + 4) return error.Corrupt;
        var h: [snapshot_header]u8 = undefined;
        _ = try disk.transfer(false, w.hooks, fd, null, &h, 0);
        if (!std.mem.eql(u8, h[0..4], "TFCK") or get(u16, h[4..]) != version or h[7] != 0) return error.Corrupt;
        const len: u64 = get(u32, h[60..]);
        const chunks = get(u32, h[52..]);
        const points = get(u32, h[56..]);
        const g = w.geometry;
        if (len + snapshot_header + 4 != size or len > @as(u64, points) * (@as(u64, g.max_payload) + 4) or
            len < @as(u64, points) * 4 or chunks > g.max_chunks or points > g.max_points) return error.Corrupt;
        // The owning rank lock excludes concurrent truncation. No heap
        // allocation based on the on-disk snapshot length.
        const data = try std.posix.mmap(null, size, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0);
        defer std.posix.munmap(data);
        if (get(u32, data[size - 4 ..]) != w.crc.checksum(data[0 .. size - 4])) return error.Corrupt;
        if (!std.mem.eql(u8, h[8..40], &g.compat) or h[6] != g.block_shift or get(u32, h[40..]) != g.small_stride) return error.Foreign;
        w.seq = get(u64, h[44..]);
        if (w.seq == std.math.maxInt(u64) or points > w.seq) return error.Corrupt;
        try consumer.loadSnapshot(data[snapshot_header .. size - 4], chunks, points);
    }

    /// Validate framing before decoding. A consumer rejects malformed
    /// transactions before mutating any binding. Transient errors propagate
    /// without truncation. A crash between rename and truncate can leave a
    /// contiguous run of old, already checkpointed records at offset zero.
    pub fn recover(w: *Wal, consumer: anytype) !void {
        try w.loadSnapshot(consumer);
        defer disk.drop(w.hooks, w.fd, log_name, 0, 0);
        const base = w.seq;
        const size = try disk.fileSize(w.fd);
        var prev: ?u64 = null;
        var storage: std.ArrayList(u8) = .empty;
        defer storage.deinit(w.gpa);
        while (size - w.bytes >= 28) {
            var h: [24]u8 = undefined;
            _ = try disk.transfer(false, w.hooks, w.fd, null, &h, w.bytes);
            if (!std.mem.eql(u8, h[0..4], "TFWL") or get(u16, h[4..]) != version or h[7] != 0 or
                get(u32, h[20..]) != w.crc.checksum(h[0..20])) break;
            const op = std.enums.fromInt(Op, h[6]) orelse break;
            const seq = get(u64, h[8..]);
            if (seq == 0 or seq == std.math.maxInt(u64) or seq > w.seq + 1) break;
            if (prev) |p| if (seq != p + 1) break;
            const len: u64 = get(u32, h[16..]);
            if (len > w.geometry.max_payload or len + 28 > size - w.bytes) break;
            try storage.resize(w.gpa, len + 28);
            const frame = storage.items;
            @memcpy(frame[0..24], &h);
            _ = try disk.transfer(false, w.hooks, w.fd, null, frame[24..], w.bytes + 24);
            if (get(u32, frame[24 + len ..]) != w.crc.checksum(frame[0 .. 24 + len])) break;
            if (seq > base) {
                consumer.replay(op, frame[24 .. 24 + len]) catch |err| switch (@as(anyerror, err)) {
                    error.Corrupt => break,
                    else => return err,
                };
                w.seq = seq;
                w.records += 1;
            }
            prev = seq;
            w.bytes += len + 28;
            if (w.hooks.progress) |p| _ = p.fetchAdd(1, .monotonic);
        }
        // A crash after checkpoint rename can leave the entire old WAL.
        // With no new records its valid prefix is fully checkpointed.
        if (w.records == 0) w.bytes = 0;
        if (w.bytes != size) try w.trim(w.bytes);
    }
};
