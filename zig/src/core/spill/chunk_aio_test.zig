const std = @import("std");
const testing = std.testing;
const expect = testing.expect;
const eq = testing.expectEqual;
const gpa = testing.allocator;
const io = testing.io;
const linux = std.os.linux;
const c = std.c;
const aio = @import("chunk_aio.zig");
const crc32 = @import("crc32.zig");
const page = aio.alignment;
const mib = aio.default_slice_bytes;

test "Linux iocb and io_event match the LP64 little-endian ABI" {
    try eq(64, @sizeOf(aio.Iocb));
    try eq(32, @sizeOf(aio.IoEvent));
    inline for (.{ "data", "key", "rw_flags", "lio_opcode", "reqprio", "fildes", "buf", "nbytes", "offset", "reserved2", "flags", "resfd" }, .{ 0, 8, 12, 16, 18, 20, 24, 32, 40, 48, 56, 60 }) |field, offset| {
        try eq(offset, @offsetOf(aio.Iocb, field));
    }
    inline for (.{ "data", "obj", "res", "res2" }, .{ 0, 8, 16, 24 }) |field, offset| {
        try eq(offset, @offsetOf(aio.IoEvent, field));
    }
}

// One writable handle for the fixture and a separate O_DIRECT descriptor
// when the filesystem accepts it. The temporary directory owns both paths.
const Slab = struct {
    file: std.Io.File,
    fd: c.fd_t,
    direct: bool,

    fn create(dir: std.Io.Dir, name: [:0]const u8) !Slab {
        const file = try dir.createFile(io, name, .{ .read = true });
        errdefer file.close(io);
        const fd = c.openat(dir.handle, name, .{ .ACCMODE = .RDONLY, .CLOEXEC = true, .DIRECT = true });
        if (fd >= 0) return .{ .file = file, .fd = fd, .direct = true };
        switch (c.errno(fd)) {
            .INVAL, .OPNOTSUPP => return .{ .file = file, .fd = file.handle, .direct = false },
            else => return error.OpenDirect,
        }
    }

    fn close(s: Slab) void {
        if (s.direct) _ = c.close(s.fd);
        s.file.close(io);
    }

    fn op(s: Slab, offset: u64, buf: []u8, logical: usize, crc: u32) aio.ReadOp {
        return .{
            .fd = s.fd,
            .direct = s.direct,
            .offset = offset,
            .buf = buf,
            .logical_len = logical,
            .aligned_len = buf.len,
            .expected_crc = crc,
        };
    }
};

fn alloc(n: usize) ![]align(page) u8 {
    return gpa.alignedAlloc(u8, .fromByteUnits(page), n);
}

test "live Linux AIO matches pread at 1, 16, 32, 64 and 128 reads with persistent QD 32 and 64" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const slab = try Slab.create(tmp.dir, "parity.slab");
    defer slab.close();
    const size = 128 * page;
    const source = try alloc(size);
    defer gpa.free(source);
    const async_buf = try alloc(size);
    defer gpa.free(async_buf);
    const sync_buf = try alloc(size);
    defer gpa.free(sync_buf);
    var random = std.Random.DefaultPrng.init(432);
    random.random().bytes(source);
    try slab.file.writePositionalAll(io, source, 0);
    var ops: [128]aio.ReadOp = undefined;
    var sync_ops: [128]aio.ReadOp = undefined;
    for (&ops, &sync_ops, 0..) |*op, *sync_op, i| {
        const start = i * page;
        const logical = page - i;
        op.* = slab.op(start, async_buf[start..][0..page], logical, std.hash.Crc32.hash(source[start..][0..logical]));
        sync_op.* = op.*;
        sync_op.buf = sync_buf[start..][0..page];
    }
    for ([_]usize{ 32, 64 }) |depth| {
        var reader = try aio.AioReader.init(gpa, .{ .use_aio = true, .depth = depth });
        defer reader.deinit();
        var sync = try aio.AioReader.init(gpa, .{ .use_aio = false });
        defer sync.deinit();
        try expect(reader.stats.aio_active and !sync.stats.aio_active);
        for ([_]usize{ 1, 16, 32, 64, 128 }) |n| {
            @memset(async_buf, 0xaa);
            @memset(sync_buf, 0xbb);
            const a = try reader.readBatch(ops[0..n], .{});
            const b = try sync.readBatch(sync_ops[0..n], .{});
            try eq(n, a.completed);
            try eq(a, b);
            try testing.expectEqualSlices(u8, source[0 .. n * page], async_buf[0 .. n * page]);
            try testing.expectEqualSlices(u8, sync_buf[0 .. n * page], async_buf[0 .. n * page]);
        }
        try eq(5, reader.stats.aio_batches);
        try eq(241, reader.stats.aio_ops);
        try eq(241 * page, reader.stats.aio_bytes);
        try eq(0, reader.stats.pread_fallback_ops);
        try eq(241, sync.stats.pread_fallback_ops);
        try eq(0, sync.stats.aio_ops);
        std.debug.print("live Linux AIO QD={d} O_DIRECT={} ops={d}\n", .{ depth, slab.direct, reader.stats.aio_ops });
    }
}

// Observe the actual first submit, then forward it unmodified to the kernel.
const Window = struct {
    state_fd: c.fd_t,
    slices: usize = 0,
    blocks: usize = 0,
    first_accepted: usize = 0,

    fn submit(ctx: ?*anyopaque, id: usize, cbs: []const *aio.Iocb) isize {
        const w: *Window = @ptrCast(@alignCast(ctx.?));
        const rc = (aio.Syscalls{}).submit(null, id, cbs);
        if (rc > 0 and w.first_accepted == 0) {
            w.first_accepted = @intCast(rc);
            for (cbs) |cb| {
                if (cb.fildes == w.state_fd) {
                    std.debug.assert(cb.nbytes == @min(mib, state_len - w.slices * mib));
                    w.slices += 1;
                } else w.blocks += 1;
            }
        }
        return rc;
    }
};

const block_len = 455_680;
const block_slot = 458_752;
const stride = 524_288;
const state_len = 14_483_456;

test "Spark geometry with 64 exact slots and a state last, all 14 slices multiplexed at QD 52" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const blocks = try Slab.create(tmp.dir, "blocks.slab");
    defer blocks.close();
    const state = try Slab.create(tmp.dir, "small.slab");
    defer state.close();
    const source = try alloc(state_len);
    defer gpa.free(source);
    const staging = try alloc(64 * block_slot + state_len + page);
    defer gpa.free(staging);
    @memset(staging, 0xcd);
    const backend = crc32.Backend.detect();
    var ops: [65]aio.ReadOp = undefined;
    for (ops[0..64], 0..) |*op, i| {
        @memset(source[0..block_len], @intCast(i));
        @memset(source[block_len..block_slot], 0xad);
        try blocks.file.writePositionalAll(io, source[0..block_slot], i * stride);
        op.* = blocks.op(i * stride, staging[i * block_slot ..][0..block_slot], block_len, backend.checksum(source[0..block_len]));
    }
    var random = std.Random.DefaultPrng.init(1214);
    random.random().bytes(source);
    try state.file.writePositionalAll(io, source, state_len);
    const state_buf = staging[64 * block_slot ..][0..state_len];
    const state_crc = backend.checksum(source);
    ops[64] = state.op(state_len, state_buf, state_len, state_crc);

    var window: Window = .{ .state_fd = state.fd };
    var reader = try aio.AioReader.init(gpa, .{
        .use_aio = true,
        .depth = 52,
        .sys = .{ .ctx = &window, .submit = Window.submit },
    });
    defer reader.deinit();
    try expect(reader.stats.aio_active);
    const got = try reader.readBatch(&ops, .{});
    try eq(65, got.completed);
    try eq(64 * block_len + state_len, got.logical_bytes);
    try eq(1, reader.stats.aio_batches);
    try eq(64 + 14, reader.stats.aio_ops);
    try eq(64 * block_slot + state_len, reader.stats.aio_bytes);
    try eq(14, window.slices);
    try eq(38, window.blocks);
    std.debug.print("live Spark geometry O_DIRECT blocks={} state={} first submit={d} blocks + {d} slices ({d} accepted), {d} bytes total\n", .{
        blocks.direct, state.direct, window.blocks, window.slices, window.first_accepted, reader.stats.aio_bytes,
    });
    for (ops[0..64], 0..) |op, i| {
        try expect(std.mem.allEqual(u8, op.buf[0..block_len], @intCast(i)));
        try expect(std.mem.allEqual(u8, op.buf[block_len..], 0xad));
    }
    try testing.expectEqualSlices(u8, source, state_buf);
    try expect(std.mem.allEqual(u8, staging[staging.len - page ..], 0xcd));

    // Flip a single bit in the middle and final state slices independently.
    for ([_]usize{ 7 * mib + 11, state_len - 1 }) |at| {
        try state.file.writePositionalAll(io, &.{source[at] ^ 1}, state_len + at);
        try testing.expectError(error.CrcMismatch, reader.readSlicedLarge(state.fd, state.direct, state_len, state_buf, state_len, state_len, mib, state_crc));
        try state.file.writePositionalAll(io, source[at..][0..1], state_len + at);
    }
    try blocks.file.writePositionalAll(io, &.{1}, block_len - 1);
    try testing.expectError(error.CrcMismatch, reader.readBatch(ops[0..64], .{}));
    try eq(3, reader.stats.crc_mismatches);
    try blocks.file.writePositionalAll(io, &.{0}, block_len - 1);
    // The failed batch left no stale events for the next restore.
    _ = try reader.readBatch(ops[0..1], .{});
}

test "live sparse slab above 512 GiB, aligned and partial-page truncations on both transports" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const slab = try Slab.create(tmp.dir, "sparse.slab");
    defer slab.close();
    const offset = (512 << 30) + stride;
    var buf: [2 * page]u8 align(page) = @splat(0xa6);
    try slab.file.writePositionalAll(io, &buf, offset);
    const op = slab.op(offset, &buf, buf.len, crc32.hash(&buf));
    for ([_]usize{ buf.len, page + 17, page, 0 }) |file_bytes| {
        try slab.file.setLength(io, offset + file_bytes);
        for ([_]bool{ true, false }) |use_aio| {
            var reader = try aio.AioReader.init(gpa, .{ .use_aio = use_aio });
            defer reader.deinit();
            try eq(use_aio, reader.stats.aio_active);
            @memset(&buf, 0);
            if (file_bytes == buf.len) {
                _ = try reader.readBatch(&.{op}, .{});
                try expect(std.mem.allEqual(u8, &buf, 0xa6));
            } else {
                try testing.expectError(error.EndOfFile, reader.readBatch(&.{op}, .{}));
                if (file_bytes != 0) try expect(reader.stats.short_reads > 0);
                try eq(0, reader.stats.crc_mismatches);
            }
        }
    }
}

test "buffered slab with arbitrary byte offsets, unaligned destinations and partial EOF" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try tmp.dir.createFile(io, "buffered.slab", .{ .read = true });
    defer file.close(io);
    const data = "buffered read, no direct I/O";
    try file.writePositionalAll(io, data, 7);
    var buf: [data.len + 2]u8 align(page) = undefined;
    for ([_]bool{ true, false }) |use_aio| {
        var reader = try aio.AioReader.init(gpa, .{ .use_aio = use_aio });
        defer reader.deinit();
        @memset(&buf, 0);
        const dst = buf[1..][0..data.len];
        try reader.readSlicedLarge(file.handle, false, 7, dst, dst.len, dst.len, 5, crc32.hash(data));
        try testing.expectEqualStrings(data, dst);
        try eq(0, buf[0]);
        try eq(0, buf[buf.len - 1]);
        try testing.expectError(error.EndOfFile, reader.readSlicedLarge(file.handle, false, 8, dst, dst.len, dst.len, 5, crc32.hash(data)));
    }
}

fn neg(e: linux.E) isize {
    return -@as(isize, @backingInt(e));
}

// A deterministic kernel model. Nothing touches a submitted buffer until
// getevents retires it. Successful cancellations retire through cancel alone.
const Script = struct {
    setup_errno: linux.E = .SUCCESS,
    submits: []const isize = &.{},
    waits: []const isize = &.{},
    results: []const isize = &.{},
    reverse: bool = false,
    cancel_one: bool = false,
    setup_calls: usize = 0,
    destroy_calls: usize = 0,
    cancel_calls: usize = 0,
    accepted: usize = 0,
    reaped: usize = 0,
    canceled: usize = 0,
    preads: usize = 0,
    queued: usize = 0,
    queue: [aio.max_depth]*aio.Iocb = undefined,

    fn sys(s: *Script) aio.Syscalls {
        return .{ .ctx = s, .setup = setup, .submit = submit, .getevents = getevents, .cancel = cancel, .destroy = destroy, .pread = pread };
    }

    fn from(ctx: ?*anyopaque) *Script {
        return @ptrCast(@alignCast(ctx.?));
    }

    fn step(script: *[]const isize, fallback: usize) isize {
        if (script.len == 0) return @intCast(fallback);
        const result = script.*[0];
        script.* = script.*[1..];
        return result;
    }

    fn setup(ctx: ?*anyopaque, _: usize, id: *usize) isize {
        const s = from(ctx);
        s.setup_calls += 1;
        if (s.setup_errno != .SUCCESS) return neg(s.setup_errno);
        id.* = 17;
        return 0;
    }

    fn destroy(ctx: ?*anyopaque, id: usize) isize {
        const s = from(ctx);
        std.debug.assert(id == 17 and s.queued == 0);
        s.destroy_calls += 1;
        return 0;
    }

    fn submit(ctx: ?*anyopaque, id: usize, cbs: []const *aio.Iocb) isize {
        const s = from(ctx);
        std.debug.assert(id == 17 and cbs.len != 0);
        const rc = step(&s.submits, cbs.len);
        if (rc <= 0) return rc;
        for (cbs[0..@intCast(rc)]) |cb| {
            for (s.queue[0..s.queued]) |live| std.debug.assert(live != cb);
            s.queue[s.queued] = cb;
            s.queued += 1;
            s.accepted += 1;
        }
        return rc;
    }

    fn remove(s: *Script, i: usize) *aio.Iocb {
        const cb = s.queue[i];
        s.queued -= 1;
        @memmove(s.queue[i..s.queued], s.queue[i + 1 .. s.queued + 1]);
        return cb;
    }

    fn cancel(ctx: ?*anyopaque, _: usize, cb: *aio.Iocb, event: *aio.IoEvent) isize {
        const s = from(ctx);
        s.cancel_calls += 1;
        for (s.queue[0..s.queued], 0..) |live, i| {
            if (live != cb) continue;
            if (!s.cancel_one) return neg(.INPROGRESS);
            s.cancel_one = false;
            _ = s.remove(i);
            s.canceled += 1;
            event.* = .{ .data = cb.data, .obj = @intFromPtr(cb), .res = neg(.CANCELED), .res2 = 0 };
            return 0;
        }
        @panic("cancel on an unsubmitted or already retired request");
    }

    fn getevents(ctx: ?*anyopaque, _: usize, events: []aio.IoEvent) isize {
        const s = from(ctx);
        std.debug.assert(s.queued != 0 and events.len == s.queued);
        const rc = step(&s.waits, 1);
        if (rc <= 0) return rc;
        for (events[0..@intCast(rc)]) |*ev| {
            const cb = s.remove(if (s.reverse) s.queued - 1 else 0);
            const buf: [*]u8 = @ptrFromInt(cb.buf);
            ev.* = .{
                .data = cb.data,
                .obj = @intFromPtr(cb),
                .res = s.transfer(buf[0..cb.nbytes], cb.offset),
                .res2 = 0,
            };
            s.reaped += 1;
        }
        return rc;
    }

    fn pread(ctx: ?*anyopaque, _: c.fd_t, buf: []u8, offset: i64) isize {
        const s = from(ctx);
        s.preads += 1;
        return s.transfer(buf, offset);
    }

    fn transfer(s: *Script, buf: []u8, offset: i64) isize {
        std.debug.assert(@intFromPtr(buf.ptr) % page == 0 and buf.len % page == 0 and @mod(offset, page) == 0);
        const rc = step(&s.results, buf.len);
        if (rc > 0) pattern(buf[0..@intCast(rc)], @intCast(offset));
        return rc;
    }

    fn drained(s: *Script) !void {
        try eq(0, s.queued);
        try eq(s.accepted, s.reaped + s.canceled);
    }
};

fn pattern(buf: []u8, offset: u64) void {
    var at: usize = 0;
    while (at < buf.len) : (at += page) {
        @memset(buf[at..@min(buf.len, at + page)], @truncate((offset + at) / page + 1));
    }
}

fn makeOps(ops: []aio.ReadOp, buf: []u8) void {
    const n = buf.len / ops.len;
    for (ops, 0..) |*op, i| {
        const dst = buf[i * n ..][0..n];
        pattern(dst, i * n);
        op.* = .{
            .fd = 42,
            .direct = true,
            .offset = i * n,
            .buf = dst,
            .logical_len = n - 11,
            .aligned_len = n,
            .expected_crc = crc32.hash(dst[0 .. n - 11]),
        };
    }
    @memset(buf, 0);
}

test "validate every op before any I/O, including direct alignment, staging capacity and signed kernel offsets" {
    var ops: [2]aio.ReadOp = undefined;
    var buf: [2 * page]u8 align(page) = undefined;
    makeOps(&ops, &buf);
    const good = ops[1];
    for ([_]bool{ true, false }) |use_aio| {
        var s: Script = .{};
        var reader = try aio.AioReader.init(gpa, .{ .use_aio = use_aio, .sys = s.sys() });
        defer reader.deinit();
        try eq(aio.BatchResult{}, try reader.readBatch(&.{}, .{}));
        ops[1].buf = buf[1..][0..page];
        try testing.expectError(error.UnalignedDirectRead, reader.readBatch(&ops, .{}));
        ops[1] = good;
        ops[1].offset += 1;
        try testing.expectError(error.UnalignedDirectRead, reader.readBatch(&ops, .{}));
        ops[1] = good;
        ops[1].aligned_len -= 1;
        try testing.expectError(error.UnalignedDirectRead, reader.readBatch(&ops, .{}));
        ops[1] = good;
        ops[1].slice_bytes = page - 1;
        try testing.expectError(error.UnalignedDirectRead, reader.readBatch(&ops, .{}));
        ops[1] = good;
        ops[1].slice_bytes = 0;
        try testing.expectError(error.InvalidLength, reader.readBatch(&ops, .{}));
        ops[1] = good;
        ops[1].logical_len = page + 1;
        try testing.expectError(error.InvalidLength, reader.readBatch(&ops, .{}));
        ops[1] = good;
        ops[1].aligned_len = 2 * page;
        try testing.expectError(error.BufferTooSmall, reader.readBatch(&ops, .{}));
        ops[1] = good;
        for ([_]u64{ std.math.maxInt(u64), (1 << 63) - page }) |off| {
            ops[1].offset = off;
            try testing.expectError(error.OffsetOutOfRange, reader.readBatch(&ops, .{}));
        }
        ops[1] = good;
        ops[1].fd = -1;
        try testing.expectError(error.BadFileDescriptor, reader.readBatch(&ops, .{}));
        ops[1] = good;
        try eq(0, s.accepted);
        try eq(0, s.preads);
    }
}

const Handoff = struct {
    script: *Script,
    ops: []const aio.ReadOp,
    first_queued: ?usize = null,
    calls: usize = 0,
    seen: [657]bool = @splat(false),
    fail: bool = false,

    fn callback(ctx: ?*anyopaque, i: usize) anyerror!void {
        const h: *Handoff = @ptrCast(@alignCast(ctx.?));
        if (h.calls == 0) h.first_queued = h.script.queued;
        h.calls += 1;
        try expect(!h.seen[i]);
        h.seen[i] = true;
        const op = h.ops[i];
        try eq(op.expected_crc, crc32.hash(op.buf[0..op.logical_len]));
        // Simulate immediate reuse. No future slice can touch this buffer.
        @memset(op.buf, 0xee);
        if (h.fail) return error.HandoffFailed;
    }

    fn opts(h: *Handoff) aio.BatchOpts {
        return .{ .ctx = h, .on_complete = callback };
    }
};

test "partial submit, EAGAIN with and without flight, EINTR and short reads keep QD full before callback" {
    var buf: [8 * 2 * page]u8 align(page) = undefined;
    var ops: [8]aio.ReadOp = undefined;
    makeOps(&ops, &buf);
    var s: Script = .{
        .submits = &.{ neg(.INTR), neg(.AGAIN), 2, neg(.AGAIN), 1 },
        .waits = &.{ neg(.INTR), 1 },
        .results = &.{page},
    };
    var reader = try aio.AioReader.init(gpa, .{ .use_aio = true, .depth = 4, .sys = s.sys() });
    defer reader.deinit();
    var h: Handoff = .{ .script = &s, .ops = &ops };
    const got = try reader.readBatch(&ops, h.opts());
    try eq(8, got.completed);
    try eq(8, h.calls);
    try eq(4, h.first_queued.?);
    try expect(std.mem.allEqual(u8, &buf, 0xee));
    try eq(2, reader.stats.eagain_retries);
    try eq(2, reader.stats.eintr_retries);
    try eq(1, reader.stats.short_reads);
    try eq(9, reader.stats.aio_ops);
    try eq(buf.len, reader.stats.aio_bytes);
    try s.drained();
}

test "656 blocks plus 14 state slices keep QD 52 full through the first verified handoff" {
    // Scale down only the byte sizes. Exercise a long restore with both
    // full-window and single-completion reaps, including out-of-order slices.
    const buf = try alloc((656 + 14) * page);
    defer gpa.free(buf);
    var ops: [657]aio.ReadOp = undefined;
    makeOps(ops[0..656], buf[0 .. 656 * page]);
    makeOps(ops[656..], buf[656 * page ..]);
    ops[656].slice_bytes = page;
    var s: Script = .{ .reverse = true, .waits = &.{ 52, 1, 52 } };
    var reader = try aio.AioReader.init(gpa, .{ .use_aio = true, .depth = 52, .sys = s.sys() });
    defer reader.deinit();
    var h: Handoff = .{ .script = &s, .ops = &ops };
    const got = try reader.readBatch(&ops, h.opts());
    try eq(52, h.first_queued.?);
    try eq(657, h.calls);
    try eq(657, got.completed);
    try eq(670, s.accepted);
    try s.drained();
    try expect(std.mem.allEqual(u8, buf, 0xee));
}

test "sustained EAGAIN with an empty queue returns without waiting and the reader remains reusable" {
    var buf: [2 * page]u8 align(page) = undefined;
    var ops: [1]aio.ReadOp = undefined;
    makeOps(&ops, &buf);
    ops[0].slice_bytes = page;
    const pressure: [64]isize = @splat(neg(.AGAIN));
    var s: Script = .{ .submits = &pressure };
    var reader = try aio.AioReader.init(gpa, .{ .use_aio = true, .depth = 1, .sys = s.sys() });
    defer reader.deinit();
    try testing.expectError(error.WouldBlock, reader.readBatch(&ops, .{}));
    try eq(0, s.accepted);
    try eq(pressure.len, reader.stats.eagain_retries);
    _ = try reader.readBatch(&ops, .{});
    try eq(2, s.accepted);
    try s.drained();
}

test "out-of-order multi-slice reads spanning windows hand off once, allocation-free across restores" {
    var buf: [24 * 5 * page]u8 align(page) = undefined;
    var ops: [24]aio.ReadOp = undefined;
    makeOps(&ops, &buf);
    for (&ops, 0..) |*op, i| op.slice_bytes = if (i % 3 == 0) mib else page;
    var s: Script = .{ .reverse = true, .waits = &.{ 2, 1, 3 }, .results = &.{ 17, neg(.INTR) } };
    var failing = testing.FailingAllocator.init(gpa, .{});
    {
        var reader = try aio.AioReader.init(failing.allocator(), .{ .use_aio = true, .depth = 4, .sys = s.sys() });
        defer reader.deinit();
        failing.fail_index = failing.alloc_index;
        for (0..3) |_| {
            var h: Handoff = .{ .script = &s, .ops = &ops };
            _ = try reader.readBatch(&ops, h.opts());
            try eq(24, h.calls);
            try expect(std.mem.allEqual(u8, &buf, 0xee));
            try s.drained();
        }
        try eq(1, reader.stats.short_reads);
        try eq(1, reader.stats.eintr_retries);
        try eq(3 * (8 + 16 * 5) + 2, reader.stats.aio_ops);
        try eq(3, reader.stats.aio_batches);
        try eq(0, s.destroy_calls);
        try expect(!failing.has_induced_failure);
    }
    try eq(1, s.setup_calls);
    try eq(1, s.destroy_calls);
}

test "drain on failed submit, wait, event, EOF, CRC or callback, including synchronous cancel and interrupted drain" {
    var ops: [8]aio.ReadOp = undefined;
    var buf: [8 * page]u8 align(page) = undefined;
    const Fault = enum { submit, wait, io, eof, crc, handoff };
    for (std.enums.values(Fault)) |fault| {
        makeOps(&ops, &buf);
        var s: Script = .{ .cancel_one = true };
        const want: anyerror = switch (fault) {
            .crc => error.CrcMismatch,
            .handoff => error.HandoffFailed,
            .eof => error.EndOfFile,
            else => error.Io,
        };
        switch (fault) {
            .submit => {
                s.submits = &.{ 2, neg(.IO) };
                s.waits = &.{neg(.INTR)};
            },
            .wait => s.waits = &.{ neg(.IO), neg(.INTR) },
            .io, .eof => {
                // Both events left the kernel, even though the first failed.
                s.waits = &.{ 2, neg(.INTR) };
                s.results = if (fault == .io) &.{neg(.IO)} else &.{0};
            },
            .crc, .handoff => {
                if (fault == .crc) ops[0].expected_crc ^= 1;
                s.waits = &.{ 1, neg(.INTR) };
            },
        }
        var reader = try aio.AioReader.init(gpa, .{ .use_aio = true, .depth = 4, .sys = s.sys() });
        defer reader.deinit();
        var h: Handoff = .{ .script = &s, .ops = &ops, .fail = fault == .handoff };
        try testing.expectError(want, reader.readBatch(&ops, h.opts()));
        try s.drained();
        try eq(1, s.canceled);
        try eq(1, reader.stats.eintr_retries);
        try eq(@intFromBool(fault == .handoff), h.calls);
        try eq(@intFromBool(fault == .crc), reader.stats.crc_mismatches);
        try eq(@as(usize, switch (fault) {
            .io, .eof, .submit => 2,
            .wait, .crc, .handoff => 4,
        }), s.cancel_calls);
        makeOps(&ops, &buf);
        _ = try reader.readBatch(&ops, .{});
        try s.drained();
        try eq(1, s.setup_calls);
    }
}

test "disabled and refused setup use pread with identical short-read, EINTR, CRC, EOF and EIO behavior" {
    var buf: [2 * page]u8 align(page) = undefined;
    var ops: [1]aio.ReadOp = undefined;
    makeOps(&ops, &buf);
    for ([_]linux.E{ .SUCCESS, .NOSYS, .PERM, .AGAIN, .NOMEM, .OPNOTSUPP }) |errno| {
        const enabled = errno != .SUCCESS;
        var s: Script = .{ .setup_errno = errno, .results = &.{ neg(.INTR), page + 13, page, 0, neg(.IO) } };
        {
            var reader = try aio.AioReader.init(gpa, .{ .use_aio = enabled, .sys = s.sys() });
            defer reader.deinit();
            try expect(!reader.stats.aio_active);
            var h: Handoff = .{ .script = &s, .ops = &ops };
            _ = try reader.readBatch(&ops, h.opts());
            try eq(1, h.calls);
            try testing.expectError(error.EndOfFile, reader.readBatch(&ops, .{}));
            try testing.expectError(error.Io, reader.readBatch(&ops, .{}));
            ops[0].expected_crc ^= 1;
            try testing.expectError(error.CrcMismatch, reader.readBatch(&ops, .{}));
            ops[0].expected_crc ^= 1;
            try eq(4, reader.stats.pread_fallback_ops);
            try eq(1, reader.stats.eintr_retries);
            try eq(1, reader.stats.short_reads);
            try eq(1, reader.stats.crc_mismatches);
            try eq(6, s.preads);
            try eq(0, s.accepted);
        }
        try eq(@intFromBool(enabled), s.setup_calls);
        try eq(0, s.destroy_calls);
    }
}

test "invalid depth, allocation failure and unexpected setup errors have no live context" {
    var s: Script = .{ .setup_errno = .INVAL };
    for ([_]usize{ 0, 65 }) |depth| {
        try testing.expectError(error.InvalidDepth, aio.AioReader.init(gpa, .{ .use_aio = true, .depth = depth, .sys = s.sys() }));
    }
    var failing = testing.FailingAllocator.init(gpa, .{ .fail_index = 0 });
    const options: aio.Options = .{ .use_aio = true, .sys = s.sys() };
    try testing.expectError(error.OutOfMemory, aio.AioReader.init(failing.allocator(), options));
    try eq(0, s.setup_calls);
    try testing.expectError(error.InvalidArgument, aio.AioReader.init(gpa, options));
    try eq(1, s.setup_calls);
    try eq(0, s.destroy_calls);
}
