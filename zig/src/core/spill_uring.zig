//! A cold-spill reader owns a ring for the lifetime of its aligned staging slots.
//! Each batch can span multiple block files. The caller retains its slots and descriptors until read returns.
//! A slot can appear at most once in a batch.
const std = @import("std");
const builtin = @import("builtin");
const dio = @import("direct_io.zig");
const linux = std.os.linux;

pub const depth = 32;
pub const Mode = enum { sequential, fixed, unregistered };
pub const Block = struct {
    file: dio.File,
    offset: u64 = 0, // page aligned
    slot: usize,
    len: usize, // logical bytes (the last file page can be partial)
    err: ?anyerror = null,
};

pub const Reader = struct {
    buffers: []const dio.Buffer,
    ring: ?linux.IoUring = null,
    mode: Mode = .sequential,
    /// Full ring completions in the last read. A pread retry never increments this count.
    completed: usize = 0,

    pub fn init(gpa: std.mem.Allocator, buffers: []const dio.Buffer, enabled: bool) Reader {
        var reader: Reader = .{ .buffers = buffers };
        if (enabled and builtin.os.tag == .linux and buffers.len > 0) reader.open(gpa) catch reader.deinit();
        return reader;
    }

    fn open(r: *Reader, gpa: std.mem.Allocator) error{RingDisabled}!void {
        r.ring = linux.IoUring.init(depth, 0) catch return error.RingDisabled;
        r.mode = .unregistered;
        if (r.buffers.len > std.math.maxInt(u16)) return;
        const iovs = gpa.alloc(std.posix.iovec, r.buffers.len) catch return;
        defer gpa.free(iovs);
        for (iovs, r.buffers) |*v, b| v.* = .{ .base = b.ptr, .len = b.len };
        // The std wrapper traces ENOSYS/EPERM as unexpected in debug builds. Here a container denying
        // registration is an expected fallback; a memlock limit still permits ordinary ring reads.
        switch (linux.errno(linux.io_uring_register(r.ring.?.fd, .REGISTER_BUFFERS, iovs.ptr, @intCast(iovs.len)))) {
            .SUCCESS => r.mode = .fixed,
            .NOMEM => {},
            else => return error.RingDisabled,
        }
    }

    pub fn deinit(r: *Reader) void {
        if (builtin.os.tag == .linux) {
            if (r.ring) |*ring| ring.deinit();
        }
        r.ring = null;
        r.mode = .sequential;
    }

    fn pread(r: *Reader, block: *Block) void {
        _ = block.file.read(r.buffers[block.slot], block.offset, block.len) catch |err| {
            block.err = err;
            return;
        };
        block.err = null;
    }

    pub fn read(r: *Reader, blocks: []Block) void {
        std.debug.assert(blocks.len <= depth);
        r.completed = 0;
        for (blocks) |*b| {
            std.debug.assert(b.slot < r.buffers.len and b.offset % dio.alignment == 0);
            b.err = null;
        }
        if (builtin.os.tag == .linux and r.mode != .sequential) {
            r.batch(blocks) catch {
                r.deinit(); // all consumed SQEs were drained before the slots can be reused
                for (blocks) |*b| r.pread(b);
                return;
            };
            // Retry short reads and individual CQE errors with the original aligned pread loop.
            for (blocks) |*b| if (b.err != null) r.pread(b);
        } else for (blocks) |*b| r.pread(b);
    }

    fn batch(r: *Reader, blocks: []Block) !void {
        const ring = &r.ring.?;
        var queued: usize = 0;
        for (blocks, 0..) |*b, i| {
            const buf = r.buffers[b.slot];
            if (b.len == 0) continue;
            const size = dio.span(b.offset, b.len);
            if (size > buf.len or size > std.math.maxInt(i32)) {
                b.err = error.BufferTooSmall;
                continue;
            }
            if (r.mode == .fixed) {
                var v: std.posix.iovec = .{ .base = buf.ptr, .len = size };
                _ = try ring.read_fixed(i, b.file.fd, &v, b.offset, @intCast(b.slot));
            } else {
                _ = try ring.read(i, b.file.fd, .{ .buffer = buf[0..size] }, b.offset);
            }
            queued += 1;
        }
        var disabled = false;
        while (ring.sq_ready() > 0) {
            const taken = ring.submit() catch |err| {
                if (err == error.SignalInterrupt) continue;
                disabled = true;
                break;
            };
            if (taken == 0) {
                disabled = true;
                break;
            }
        }
        // No SQPOLL: the kernel cannot consume unsubmitted SQEs after enter returns.
        var owed = queued - ring.sq_ready();
        var cqes: [depth]linux.io_uring_cqe = undefined;
        while (owed > 0) {
            const n = ring.copy_cqes(&cqes, 1) catch |err| {
                if (err == error.SignalInterrupt) continue;
                // Even if io_uring_enter is denied, keep every destination alive until completion.
                var fd: [1]linux.pollfd = .{.{ .fd = ring.fd, .events = linux.POLL.IN, .revents = 0 }};
                _ = linux.poll(&fd, 1, -1);
                disabled = true;
                continue;
            };
            for (cqes[0..n]) |cq| {
                const b = &blocks[@intCast(cq.user_data)];
                if (cq.res < 0 or @as(usize, @intCast(cq.res)) < b.len) {
                    b.err = error.ReadFailed;
                } else r.completed += 1;
                if (cq.res == -@as(i32, @backingInt(linux.E.PERM)) or cq.res == -@as(i32, @backingInt(linux.E.NOSYS)) or
                    cq.res == -@as(i32, @backingInt(linux.E.OPNOTSUPP))) disabled = true;
            }
            owed -= n;
        }
        if (disabled) return error.RingDisabled;
    }
};

test "batched cold reads preserve independent files, offsets, partial final pages and errors" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const a = try tmp.dir.createFile(io, "a.blk", .{ .read = true });
    defer a.close(io);
    const b = try tmp.dir.createFile(io, "b.blk", .{ .read = true });
    defer b.close(io);
    var pattern: [dio.alignment + 17]u8 = undefined;
    for (&pattern, 0..) |*p, i| p.* = @truncate(i * 19 + i / dio.alignment);
    try a.writePositionalAll(io, &pattern, 0);
    try b.writePositionalAll(io, pattern[1..], 0);
    var arena: [3 * dio.alignment]u8 align(dio.alignment) = undefined;
    const slots = [_]dio.Buffer{ arena[0..dio.alignment], arena[dio.alignment..][0..dio.alignment], arena[2 * dio.alignment ..] };
    for ([_]bool{ false, true }) |on| {
        var reader = Reader.init(gpa, &slots, on);
        defer reader.deinit();
        @memset(&arena, 0);
        const first: dio.File = .{ .fd = a.handle, .direct = false };
        const second: dio.File = .{ .fd = b.handle, .direct = false };
        var blocks = [_]Block{
            .{ .file = second, .slot = 1, .len = dio.alignment },
            .{ .file = first, .offset = dio.alignment, .slot = 0, .len = 17 },
            .{ .file = second, .offset = 2 * dio.alignment, .slot = 2, .len = dio.alignment },
        };
        reader.read(&blocks);
        try std.testing.expect(blocks[0].err == null and blocks[1].err == null);
        try std.testing.expectEqual(error.EndOfFile, blocks[2].err.?);
        try std.testing.expectEqualSlices(u8, pattern[1..][0..dio.alignment], slots[1]);
        try std.testing.expectEqualSlices(u8, pattern[dio.alignment..], slots[0][0..17]);
    }
}
