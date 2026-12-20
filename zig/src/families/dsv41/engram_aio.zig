//! Decode rounds' Engram reads without a thread hand-off (the served lane's engram_io.cpp aio_init / aio_start /
//! aio_wait / aio_touch): Linux AIO on the tables' O_DIRECT descriptors. Each read takes its row's 4 KiB-aligned span
//! (one or two blocks) into a bounce slot of a ring; a batch's rows are copied out to their places as its reads
//! complete, reaped by the thread that waits (polling, no sleep): on GB10 a woken reader thread costs ~0.6 ms after an
//! idle round, an AIO submit and reap by the round's own thread ~0.4-0.8 ms for a 6-row window. A touch (a round's
//! first rows read only to wake the drive) goes through a thread of its own and copies nothing. The bytes are the
//! preads' (engram_io.Pool.gather's). A positive TF_DS_ENGRAM_AIO_TIMEOUT_MS gives each submit and wait its
//! own monotonic deadline and enables bounded waits for completions under submission pressure.
const std = @import("std");
const linux = std.os.linux;

pub const block = 4096;
/// A read's slot: a row's span is at most two blocks (rows are far smaller than a block).
pub const slot = 2 * block;

const aio_context_t = usize;
const cmd_pread: u16 = 0; // IOCB_CMD_PREAD

/// struct iocb (linux/aio_abi.h, little-endian).
const Iocb = extern struct {
    data: u64 = 0,
    key: u32 = 0,
    rw_flags: u32 = 0,
    lio_opcode: u16 = 0,
    reqprio: i16 = 0,
    fildes: u32 = 0,
    buf: u64 = 0,
    nbytes: u64 = 0,
    offset: i64 = 0,
    reserved2: u64 = 0,
    flags: u32 = 0,
    resfd: u32 = 0,
};

/// struct io_event.
const IoEvent = extern struct { data: u64, obj: u64, res: i64, res2: i64 };

fn ioSetup(n: u32, ctx: *aio_context_t) usize {
    return linux.syscall2(.io_setup, n, @intFromPtr(ctx));
}

fn ioDestroy(ctx: aio_context_t) usize {
    return linux.syscall1(.io_destroy, ctx);
}

fn ioSubmit(ctx: aio_context_t, n: usize, cbs: [*]*Iocb) isize {
    return @bitCast(linux.syscall3(.io_submit, ctx, n, @intFromPtr(cbs)));
}

fn ioGetevents(ctx: aio_context_t, min: usize, n: usize, ev: [*]IoEvent, ts: ?*linux.timespec) isize {
    return @bitCast(linux.syscall5(.io_getevents, ctx, min, n, @intFromPtr(ev), @intFromPtr(ts)));
}

fn timeoutMs(value: ?[*:0]const u8) !u32 {
    const text = std.mem.span(value orelse return 0);
    if (text.len == 0 or text.len > 10) return error.BadEngramAioTimeout;
    for (text) |c| if (!std.ascii.isDigit(c)) return error.BadEngramAioTimeout;
    return std.fmt.parseUnsigned(u32, text, 10) catch error.BadEngramAioTimeout;
}

const again = -@as(isize, @backingInt(linux.E.AGAIN));

const Batch = struct {
    first: u64, // reads [first, first + n) of the ring
    n: usize,
    left: usize, // still in flight
    dst: []?[*]u8, // per read: where its row goes (null: nothing copied, a touch)
    skew: []usize,
    bytes: []usize,
    failed: bool = false,
    touch: bool = false,
};

pub const Aio = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    ctx: aio_context_t = 0,
    ring: []align(block) u8,
    slots: usize,
    head: u64 = 0, // reads issued so far (slot = index % slots)
    next_id: u64 = 1,
    batches: std.AutoHashMapUnmanaged(u64, Batch) = .empty,
    live: std.ArrayList([2]u64) = .empty, // (batch id, first read) in issue order
    mutex: std.Io.Mutex = .init,
    timeout_ms: u32 = 0,

    /// The AIO context and a ring of `slots` bounce slots (8 KiB each); error.AioUnavailable when the kernel refuses.
    pub fn init(gpa: std.mem.Allocator, io: std.Io, slots: usize) !*Aio {
        const timeout = try timeoutMs(std.c.getenv("TF_DS_ENGRAM_AIO_TIMEOUT_MS"));
        const a = try gpa.create(Aio);
        errdefer gpa.destroy(a);
        a.* = .{ .gpa = gpa, .io = io, .ring = try gpa.alignedAlloc(u8, .fromByteUnits(block), slots * slot), .slots = slots, .timeout_ms = timeout };
        errdefer gpa.free(a.ring);
        if (linux.errno(ioSetup(@intCast(@min(slots, 65536)), &a.ctx)) != .SUCCESS) return error.AioUnavailable;
        return a;
    }

    pub fn deinit(a: *Aio) void {
        // every read in flight lands before the ring goes
        a.mutex.lockUncancelable(a.io);
        const end = a.deadline();
        while (a.inFlight() and a.reap(end)) {}
        a.mutex.unlock(a.io);
        // Even after expiry the kernel must stop using the bounce ring before free.
        _ = ioDestroy(a.ctx);
        var it = a.batches.valueIterator();
        while (it.next()) |b| a.freeBatch(b.*);
        a.batches.deinit(a.gpa);
        a.live.deinit(a.gpa);
        a.gpa.free(a.ring);
        a.gpa.destroy(a);
    }

    fn inFlight(a: *Aio) bool {
        var it = a.batches.valueIterator();
        while (it.next()) |b| if (b.left > 0) return true;
        return false;
    }

    fn freeBatch(a: *Aio, b: Batch) void {
        a.gpa.free(b.dst);
        a.gpa.free(b.skew);
        a.gpa.free(b.bytes);
    }

    // .awake is CLOCK_MONOTONIC on Linux. No clock reads on the polling path.
    fn deadline(a: *const Aio) ?std.Io.Timestamp {
        if (a.timeout_ms == 0) return null;
        return std.Io.Timestamp.now(a.io, .awake).addDuration(.fromMilliseconds(a.timeout_ms));
    }

    fn expired(a: *const Aio, end: ?std.Io.Timestamp) bool {
        return if (end) |t| std.Io.Timestamp.now(a.io, .awake).nanoseconds >= t.nanoseconds else false;
    }

    fn timedOut(a: *const Aio, phase: []const u8, id: u64) error{ReadFailed} {
        std.log.warn("Engram AIO {s} timed out after {d} ms (batch {d})", .{ phase, a.timeout_ms, id });
        return error.ReadFailed; // handled as a rank fault by the Engram caller
    }

    /// The caller can release its output immediately. Late events still own
    /// their bounce slots and count down as a touch, with no copy out.
    fn abandon(b: *Batch) void {
        b.failed = true;
        b.touch = true;
        @memset(b.dst, null);
    }

    /// Drain without waiting by default. With a deadline, wait for at most
    /// one short slice, then let the caller recheck progress. Holds `mutex`.
    fn reap(a: *Aio, end: ?std.Io.Timestamp) bool {
        var ev: [256]IoEvent = undefined;
        var ts: linux.timespec = .{ .sec = 0, .nsec = 0 };
        if (end) |t| {
            const left = std.Io.Timestamp.now(a.io, .awake).durationTo(t).nanoseconds;
            if (left <= 0) return false;
            ts.nsec = @intCast(@min(left, std.time.ns_per_ms));
        }
        while (true) {
            const r = ioGetevents(a.ctx, @intFromBool(end != null), ev.len, &ev, &ts);
            if (r <= 0) return true;
            for (ev[0..@intCast(r)]) |e| {
                const id = e.data >> 20;
                const j: usize = @intCast(e.data & 0xFFFFF);
                const b = a.batches.getPtr(id) orelse continue;
                if (e.res < @as(i64, @intCast(b.skew[j] + b.bytes[j]))) {
                    b.failed = true;
                } else if (b.dst[j]) |d| {
                    const at = ((b.first + j) % a.slots) * slot + b.skew[j];
                    @memcpy(d[0..b.bytes[j]], a.ring[at..][0..b.bytes[j]]);
                }
                b.left -= 1;
            }
            if (end != null) {
                a.collectTouches();
                return true;
            }
        }
    }

    /// The submission (`mutex` held): rows `ids` of engram_io.Table `t`, a weight then a scale read each, copied into out_w /
    /// out_s as they complete when given (null: a touch). Returns the batch id.
    fn submitLocked(a: *Aio, t: anytype, ids: []const i64, out_w: ?[]u8, out_s: ?[]u8, comptime submit: @TypeOf(ioSubmit)) !u64 {
        const end = a.deadline();
        const reads = 2 * ids.len;
        if (reads > a.slots or reads >= 1 << 20) return error.TooManyRows;
        if (t.row_w + block > slot or t.row_s + block > slot) return error.RowTooWide;
        for (ids) |x| if (x < 0 or @as(u64, @intCast(x)) >= t.rows) return error.RowOutOfRange; // before the batch allocates
        const fd_w = if (t.fd_wd >= 0) t.fd_wd else t.fd_w;
        const fd_s = if (t.fd_sd >= 0) t.fd_sd else t.fd_s;
        // the ring's slots [head, head + reads) must be free: reap until no live batch of the last lap holds them
        while (true) {
            var busy = false;
            for (a.live.items) |l| {
                const b = a.batches.get(l[0]) orelse continue;
                const lap_lo = a.head -| a.slots;
                const lap_hi = (a.head + reads) -| a.slots;
                if (b.left > 0 and l[1] < lap_hi and l[1] + b.n > lap_lo) {
                    busy = true;
                    break;
                }
            }
            if (!busy) break;
            if (!a.reap(end)) return a.timedOut("ring reservation", a.next_id);
        }
        // Allocate before committing. After that point the map owns the slices,
        // including when a partial submission times out.
        try a.batches.ensureUnusedCapacity(a.gpa, 1);
        try a.live.ensureUnusedCapacity(a.gpa, 1);
        var committed = false;
        const dst = try a.gpa.alloc(?[*]u8, reads);
        errdefer if (!committed) a.gpa.free(dst);
        const skew = try a.gpa.alloc(usize, reads);
        errdefer if (!committed) a.gpa.free(skew);
        const bytes = try a.gpa.alloc(usize, reads);
        errdefer if (!committed) a.gpa.free(bytes);
        const cbs = try a.gpa.alloc(Iocb, reads);
        defer a.gpa.free(cbs);
        const ptrs = try a.gpa.alloc(*Iocb, reads);
        defer a.gpa.free(ptrs);
        const id = a.next_id;
        var b: Batch = .{ .first = a.head, .n = reads, .left = reads, .touch = out_w == null, .dst = dst, .skew = skew, .bytes = bytes };
        for (0..reads) |j| {
            const i = j >> 1;
            const sc = j & 1 == 1;
            const rb = if (sc) t.row_s else t.row_w;
            const row: u64 = @intCast(ids[i]); // checked above
            const off = (if (sc) t.base_s else t.base_w) + row * rb;
            const lo = std.mem.alignBackward(u64, off, block);
            b.skew[j] = @intCast(off - lo);
            b.bytes[j] = rb;
            b.dst[j] = if (out_w) |w| (if (sc) out_s.?[i * t.row_s ..].ptr else w[i * t.row_w ..].ptr) else null;
            cbs[j] = .{
                .data = (id << 20) | j,
                .lio_opcode = cmd_pread,
                .fildes = @intCast(if (sc) fd_s else fd_w),
                .buf = @intFromPtr(a.ring[((a.head + j) % a.slots) * slot ..].ptr),
                .nbytes = std.mem.alignForward(u64, off + rb - lo, block),
                .offset = @intCast(lo),
            };
            ptrs[j] = &cbs[j];
        }
        a.next_id += 1;
        a.head += reads;
        a.batches.putAssumeCapacity(id, b);
        a.live.appendAssumeCapacity(.{ id, b.first });
        committed = true;
        defer a.collectTouches();
        var sent: usize = 0;
        while (sent < reads and !a.expired(end)) {
            const r = submit(a.ctx, reads - sent, ptrs[sent..].ptr);
            if (end != null and r == again) {
                // left includes the unsubmitted tail, so even a touch cannot
                // be retired while we reap previously accepted reads.
                if (!a.reap(end)) break;
                continue;
            }
            if (r <= 0) {
                const bp = a.batches.getPtr(id).?;
                bp.left -= reads - sent; // never submitted
                bp.failed = true;
                return id;
            }
            sent += @intCast(r);
        }
        if (a.expired(end)) {
            // Only the accepted prefix can generate events. Return the tail
            // to the ring while holding the lock, retaining any in-flight prefix.
            const bp = a.batches.getPtr(id).?;
            bp.left -= reads - sent;
            bp.n = sent;
            a.head -= reads - sent;
            abandon(bp);
            return a.timedOut("submit", id);
        }
        return id;
    }

    fn collectTouches(a: *Aio) void {
        // finished touches leave the bookkeeping (a waited-for batch leaves in wait)
        var k: usize = 0;
        while (k < a.live.items.len) {
            const lid = a.live.items[k][0];
            const lb = a.batches.get(lid);
            if (lb == null or (lb.?.touch and lb.?.left == 0)) {
                if (a.batches.fetchRemove(lid)) |kv| a.freeBatch(kv.value);
                _ = a.live.orderedRemove(k);
            } else k += 1;
        }
    }

    /// Submit rows `ids` of table `t` (weight and scale rows), landing in out_w ([ids.len, row_w]) and out_s as they
    /// complete (keep both alive until `wait` returns). Returns the batch id.
    pub fn start(a: *Aio, t: anytype, ids: []const i64, out_w: []u8, out_s: []u8) !u64 {
        if (out_w.len < ids.len * t.row_w or out_s.len < ids.len * t.row_s) return error.BadSize;
        a.mutex.lockUncancelable(a.io);
        defer a.mutex.unlock(a.io);
        return a.submitLocked(t, ids, out_w, out_s, ioSubmit);
    }

    /// A touch of rows `ids`: their reads submitted, nothing copied, nobody waits (the lane hands these to a thread of
    /// their own so a slow submit never holds the round's thread; callers that want that run it on one).
    pub fn touch(a: *Aio, t: anytype, ids: []const i64) !void {
        a.mutex.lockUncancelable(a.io);
        defer a.mutex.unlock(a.io);
        _ = try a.submitLocked(t, ids, null, null, ioSubmit);
    }

    /// Reap (polling) until batch `id`'s rows are all in; error.ReadFailed when one failed. A batch is waited for once.
    pub fn wait(a: *Aio, id: u64) !void {
        const end = a.deadline();
        while (true) {
            a.mutex.lockUncancelable(a.io);
            defer a.mutex.unlock(a.io);
            const b = a.batches.getPtr(id) orelse return;
            if (end != null and b.touch) return error.ReadFailed; // already abandoned
            if ((end == null or b.left != 0) and !a.reap(end)) {
                abandon(b);
                return a.timedOut("wait", id);
            }
            if (b.left == 0) {
                const failed = b.failed;
                if (a.batches.fetchRemove(id)) |kv| a.freeBatch(kv.value);
                for (a.live.items, 0..) |l, k| if (l[0] == id) {
                    _ = a.live.orderedRemove(k);
                    break;
                };
                if (failed) return error.ReadFailed;
                return;
            }
        }
    }
};

// A raw table keeps these syscall tests runnable with just zig test -lc.
// engram_lead.zig exercises the full safetensors, reader pool and AIO paths together.
const TestTable = struct {
    fd_w: std.c.fd_t,
    fd_s: std.c.fd_t,
    fd_wd: std.c.fd_t,
    fd_sd: std.c.fd_t,
    rows: u64,
    base_w: u64 = block - 37,
    base_s: u64,
    row_w: usize = 100,
    row_s: usize = 3,

    fn open(comptime rows: usize) !TestTable {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        var data: [block - 37 + rows * 103]u8 = undefined;
        for (&data, 0..) |*x, i| x.* = @intCast((i * 7 + 3) % 251);
        try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "rows", .data = &data });
        const fd = std.c.openat(tmp.dir.handle, "rows", .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
        if (fd < 0) return error.OpenFailed;
        const direct = std.c.openat(tmp.dir.handle, "rows", .{ .ACCMODE = .RDONLY, .CLOEXEC = true, .DIRECT = true });
        return .{ .fd_w = fd, .fd_s = fd, .fd_wd = direct, .fd_sd = direct, .base_s = block - 37 + rows * 100, .rows = rows };
    }

    fn close(t: TestTable) void {
        if (t.fd_wd >= 0) _ = std.c.close(t.fd_wd);
        _ = std.c.close(t.fd_w);
    }

    fn gather(t: TestTable, ids: []const i64, w: []u8, s: []u8) !void {
        for (ids, 0..) |id, i| {
            const row: u64 = @intCast(id);
            try std.testing.expectEqual(100, std.c.pread(t.fd_w, w[i * 100 ..].ptr, 100, @intCast(t.base_w + row * 100)));
            try std.testing.expectEqual(3, std.c.pread(t.fd_s, s[i * 3 ..].ptr, 3, @intCast(t.base_s + row * 3)));
        }
    }
};

test "AIO timeout defaults off and accepts only decimal milliseconds within u32" {
    try std.testing.expectEqual(0, try timeoutMs(null));
    try std.testing.expectEqual(0, try timeoutMs("0"));
    try std.testing.expectEqual(1, try timeoutMs("01"));
    try std.testing.expectEqual(30000, try timeoutMs("30000"));
    try std.testing.expectEqual(std.math.maxInt(u32), try timeoutMs("4294967295"));
    for ([_][*:0]const u8{ "", "-1", "+1", "1_000", " 1", "3ms", "4294967296", "10000000000" }) |bad| {
        try std.testing.expectError(error.BadEngramAioTimeout, timeoutMs(bad));
    }
}

test "AIO EAGAIN after a partial submit reaps the prefix and retries only the tail when enabled" {
    const Script = struct {
        var calls: usize = 0;
        fn submit(ctx: aio_context_t, n: usize, ptrs: [*]*Iocb) isize {
            calls += 1;
            if (calls == 1) return ioSubmit(ctx, 1, ptrs);
            std.debug.assert(n == 1 and ptrs[0].data & 0xFFFFF == 1);
            if (calls == 2) return again;
            return ioSubmit(ctx, n, ptrs);
        }
    };
    const tab = try TestTable.open(4);
    defer tab.close();
    var buffered = tab;
    buffered.fd_wd = -1; // buffered first read completes synchronously on submit
    const aio = try Aio.init(std.testing.allocator, std.testing.io, 2);
    defer aio.deinit();
    var w: [100]u8 = undefined;
    var s: [3]u8 = undefined;
    var want_w: [100]u8 = undefined;
    var want_s: [3]u8 = undefined;
    try tab.gather(&.{0}, &want_w, &want_s);
    for ([_]u32{ 0, 1000 }) |ms| {
        Script.calls = 0;
        aio.timeout_ms = ms;
        const id = try aio.submitLocked(buffered, &.{0}, &w, &s, Script.submit);
        if (ms == 0) {
            try std.testing.expectEqual(2, Script.calls);
            try std.testing.expectError(error.ReadFailed, aio.wait(id));
        } else {
            try std.testing.expectEqual(3, Script.calls);
            try std.testing.expectEqual(1, aio.batches.get(id).?.left);
            try aio.wait(id);
            try std.testing.expectEqualSlices(u8, &want_w, &w);
            try std.testing.expectEqualSlices(u8, &want_s, &s);
        }
        try std.testing.expectEqual(0, aio.batches.count());
        try std.testing.expectEqual(0, aio.live.items.len);
    }
}

test "submit and wait timeouts quarantine accepted slots, detach outputs and recover on late events" {
    // Hold accepted requests until after expiry, then let Linux complete them
    // into the original slots while a new batch is trying to wrap the ring.
    const Delay = struct {
        var accept: usize = 0;
        var held: [2]Iocb = undefined;
        var count: usize = 0;
        fn submit(_: aio_context_t, _: usize, ptrs: [*]*Iocb) isize {
            if (count != 0 or accept == 0) return again;
            for (0..accept) |j| held[j] = ptrs[j].*;
            count = accept;
            return @intCast(count);
        }
    };
    const tab = try TestTable.open(4);
    defer tab.close();
    const io = std.testing.io;
    const aio = try Aio.init(std.testing.allocator, io, 2);
    defer aio.deinit();
    for (0..3) |accepted| {
        Delay.accept = accepted;
        Delay.count = 0;
        aio.timeout_ms = 10;
        const before = aio.head;
        const id = aio.next_id;
        var w: [100]u8 = @splat(0xaa);
        var s: [3]u8 = @splat(0xbb);
        const t0 = std.Io.Timestamp.now(io, .awake);
        const sub = aio.submitLocked(tab, &.{0}, &w, &s, Delay.submit);
        if (accepted < 2) {
            try std.testing.expectError(error.ReadFailed, sub);
        } else {
            try std.testing.expectEqual(id, try sub);
            try std.testing.expectError(error.ReadFailed, aio.wait(id));
        }
        const elapsed = t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds;
        try std.testing.expect(elapsed >= 10 * std.time.ns_per_ms and elapsed < std.time.ns_per_s);
        try std.testing.expectEqual(before + accepted, aio.head);
        if (accepted == 0) {
            try std.testing.expectEqual(0, aio.batches.count());
            try std.testing.expectEqual(0, aio.live.items.len);
        } else {
            const b = aio.batches.get(id).?;
            try std.testing.expect(b.failed and b.touch);
            try std.testing.expectEqual(accepted, b.left);
            try std.testing.expectEqual(accepted, b.n);
            try std.testing.expect(b.dst[0] == null and b.dst[1] == null);
            try std.testing.expectError(error.ReadFailed, aio.touch(tab, &.{2}));
            try std.testing.expectEqual(before + accepted, aio.head);
            try std.testing.expectEqual(1, aio.batches.count());
            var ptrs = [_]*Iocb{ &Delay.held[0], &Delay.held[1] };
            try std.testing.expectEqual(@as(isize, @intCast(accepted)), ioSubmit(aio.ctx, accepted, &ptrs));
        }
        aio.timeout_ms = 1000;
        var next_w: [100]u8 = undefined;
        var next_s: [3]u8 = undefined;
        try aio.wait(try aio.start(tab, &.{3}, &next_w, &next_s));
        try std.testing.expectEqualSlices(u8, &@as([100]u8, @splat(0xaa)), &w);
        try std.testing.expectEqualSlices(u8, &@as([3]u8, @splat(0xbb)), &s);
        try tab.gather(&.{3}, &w, &s);
        try std.testing.expectEqualSlices(u8, &w, &next_w);
        try std.testing.expectEqualSlices(u8, &s, &next_s);
        try std.testing.expectEqual(0, aio.batches.count());
        try std.testing.expectEqual(0, aio.live.items.len);
    }
}

test "AIO rows equal buffered preads, across a ring that wraps" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;
    const rows = 300;
    const tab = try TestTable.open(rows);
    defer tab.close();
    const aio = Aio.init(a, io, 16) catch |e| switch (e) {
        error.AioUnavailable => return error.SkipZigTest,
        else => return e,
    };
    defer aio.deinit();
    var prng = std.Random.DefaultPrng.init(7);
    for (0..12) |round| {
        var ids: [6]i64 = undefined;
        for (&ids) |*x| x.* = prng.random().intRangeLessThan(i64, 0, rows);
        var want_w: [6 * 100]u8 = undefined;
        var want_s: [6 * 3]u8 = undefined;
        try tab.gather(&ids, &want_w, &want_s);
        var got_w: [6 * 100]u8 = @splat(0);
        var got_s: [6 * 3]u8 = @splat(0);
        if (round % 3 == 0) try aio.touch(tab, ids[0..2]);
        const id = try aio.start(tab, &ids, &got_w, &got_s);
        try aio.wait(id);
        try std.testing.expectEqualSlices(u8, &want_w, &got_w);
        try std.testing.expectEqualSlices(u8, &want_s, &got_s);
    }
    var big_w: [9 * 100]u8 = undefined;
    var big_s: [9 * 3]u8 = undefined;
    const nine: [9]i64 = @splat(0);
    try std.testing.expectError(error.TooManyRows, aio.start(tab, &nine, &big_w, &big_s));
}

test "a refused row id leaves the ring and its allocations as they were" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const rows = 40;
    const tab = try TestTable.open(rows);
    defer tab.close();
    const aio = Aio.init(a, io, 16) catch |e| switch (e) {
        error.AioUnavailable => return error.SkipZigTest,
        else => return e,
    };
    defer aio.deinit();
    var w: [2 * 100]u8 = undefined;
    var sc: [2 * 3]u8 = undefined;
    // an id past the table after a good one, and a negative id: refused before anything is allocated
    try std.testing.expectError(error.RowOutOfRange, aio.start(tab, &.{ 3, rows }, &w, &sc));
    try std.testing.expectError(error.RowOutOfRange, aio.start(tab, &.{-1}, w[0..100], sc[0..3]));
    // the ring still reads: the same bytes as buffered reads
    var want_w: [2 * 100]u8 = undefined;
    var want_s: [2 * 3]u8 = undefined;
    try tab.gather(&.{ 3, rows - 1 }, &want_w, &want_s);
    const id = try aio.start(tab, &.{ 3, rows - 1 }, &w, &sc);
    try aio.wait(id);
    try std.testing.expectEqualSlices(u8, &want_w, &w);
    try std.testing.expectEqualSlices(u8, &want_s, &sc);
}

test "an allocation failure while submitting commits nothing and leaks nothing" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;
    const rows = 40;
    const tab = try TestTable.open(rows);
    defer tab.close();
    var want_w: [3 * 100]u8 = undefined;
    var want_s: [3 * 3]u8 = undefined;
    const ids = [_]i64{ 5, 17, rows - 1 };
    try tab.gather(&ids, &want_w, &want_s);

    // fail the k-th allocation of one submission, for every k until the submission goes through
    inline for (.{ false, true }) |touch| {
        var k: usize = 0;
        while (true) : (k += 1) {
            var failing = std.testing.FailingAllocator.init(a, .{});
            const aio = Aio.init(failing.allocator(), io, 16) catch |e| switch (e) {
                error.AioUnavailable => return error.SkipZigTest,
                else => return e,
            };
            failing.fail_index = failing.alloc_index + k;
            var got_w: [3 * 100]u8 = @splat(0);
            var got_s: [3 * 3]u8 = @splat(0);
            const sub = if (touch) aio.touch(tab, &ids) else aio.start(tab, &ids, &got_w, &got_s);
            if (sub) |id| {
                if (!touch) {
                    try aio.wait(id);
                    try std.testing.expectEqualSlices(u8, &want_w, &got_w);
                    try std.testing.expectEqualSlices(u8, &want_s, &got_s);
                }
                aio.deinit();
                try std.testing.expect(k >= 5); // every allocation of the submission was tried
                break;
            } else |err| {
                try std.testing.expectEqual(error.OutOfMemory, err);
                // nothing was recorded or issued: no read to wait for, and the ring starts where it did
                try std.testing.expect(!aio.inFlight());
                try std.testing.expectEqual(@as(usize, 0), aio.batches.count());
                try std.testing.expectEqual(@as(u64, 0), aio.head);
                // the next submission works
                failing.fail_index = std.math.maxInt(usize);
                const id = try aio.start(tab, &ids, &got_w, &got_s);
                try aio.wait(id);
                try std.testing.expectEqualSlices(u8, &want_w, &got_w);
                try std.testing.expectEqualSlices(u8, &want_s, &got_s);
                aio.deinit();
            }
        }
    }
}
