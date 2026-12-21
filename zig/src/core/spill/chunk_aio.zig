//! Single-owner slab reader. Keep one context per reader, across restores.
//! Callers supply disjoint staging slots and hold their extent pins until the
//! verified callback (possibly out of order) or readBatch returns, even on error.
//! The operation descriptors stay immutable throughout. Do not reenter the reader.
const std = @import("std");
const linux = std.os.linux;
const crc32 = @import("crc32.zig");
const fd_t = std.c.fd_t;

pub const alignment = 4096;
pub const default_slice_bytes = 1 << 20;
pub const max_depth = 64;

// linux/aio_abi.h, little-endian LP64 (x86_64 and aarch64).
pub const Iocb = extern struct {
    data: u64,
    key: u32 = 0,
    rw_flags: u32 = 0,
    lio_opcode: u16 = 0, // IOCB_CMD_PREAD
    reqprio: i16 = 0,
    fildes: u32,
    buf: u64,
    nbytes: u64,
    offset: i64,
    reserved2: u64 = 0,
    flags: u32 = 0,
    resfd: u32 = 0,
};
pub const IoEvent = extern struct { data: u64, obj: u64, res: i64, res2: i64 };

comptime {
    if (@sizeOf(usize) != 8 or @import("builtin").cpu.arch.endian() != .little or
        @sizeOf(Iocb) != 64 or @alignOf(Iocb) != 8 or @offsetOf(Iocb, "key") != 8 or
        @offsetOf(Iocb, "lio_opcode") != 16 or @offsetOf(Iocb, "fildes") != 20 or
        @offsetOf(Iocb, "buf") != 24 or @offsetOf(Iocb, "nbytes") != 32 or
        @offsetOf(Iocb, "offset") != 40 or @offsetOf(Iocb, "flags") != 56 or
        @sizeOf(IoEvent) != 32 or @alignOf(IoEvent) != 8 or
        @offsetOf(IoEvent, "res") != 16 or @offsetOf(IoEvent, "res2") != 24)
        @compileError("unsupported Linux AIO ABI");
}

/// Injectable raw syscall boundary. Results are counts or negative Linux errno.
pub const Syscalls = struct {
    ctx: ?*anyopaque = null,
    setup: *const fn (?*anyopaque, usize, *usize) isize = ioSetup,
    destroy: *const fn (?*anyopaque, usize) isize = ioDestroy,
    submit: *const fn (?*anyopaque, usize, []const *Iocb) isize = ioSubmit,
    getevents: *const fn (?*anyopaque, usize, []IoEvent) isize = ioGetevents,
    cancel: *const fn (?*anyopaque, usize, *Iocb, *IoEvent) isize = ioCancel,
    pread: *const fn (?*anyopaque, fd_t, []u8, i64) isize = ioPread,

    fn ioSetup(_: ?*anyopaque, depth: usize, ctx: *usize) isize {
        return @bitCast(linux.syscall2(.io_setup, depth, @intFromPtr(ctx)));
    }

    fn ioDestroy(_: ?*anyopaque, ctx: usize) isize {
        return @bitCast(linux.syscall1(.io_destroy, ctx));
    }

    fn ioSubmit(_: ?*anyopaque, ctx: usize, cbs: []const *Iocb) isize {
        return @bitCast(linux.syscall3(.io_submit, ctx, cbs.len, @intFromPtr(cbs.ptr)));
    }

    fn ioGetevents(_: ?*anyopaque, ctx: usize, events: []IoEvent) isize {
        return @bitCast(linux.syscall5(.io_getevents, ctx, 1, events.len, @intFromPtr(events.ptr), 0));
    }

    fn ioCancel(_: ?*anyopaque, ctx: usize, cb: *Iocb, event: *IoEvent) isize {
        return @bitCast(linux.syscall3(.io_cancel, ctx, @intFromPtr(cb), @intFromPtr(event)));
    }

    fn ioPread(_: ?*anyopaque, fd: fd_t, buf: []u8, offset: i64) isize {
        return @bitCast(linux.pread(fd, buf.ptr, buf.len, offset));
    }
};

pub const Options = struct {
    use_aio: bool = false,
    depth: usize = 32,
    backend: ?crc32.Backend = null,
    sys: Syscalls = .{},
};

pub const ReadOp = struct {
    fd: fd_t,
    direct: bool,
    offset: u64,
    buf: []u8,
    logical_len: usize,
    aligned_len: usize,
    expected_crc: u32,
    slice_bytes: usize = default_slice_bytes,

    fn validate(op: ReadOp) !void {
        if (op.fd < 0) return error.BadFileDescriptor;
        if (op.aligned_len == 0 or op.logical_len > op.aligned_len or op.slice_bytes == 0)
            return error.InvalidLength;
        if (op.aligned_len > op.buf.len) return error.BufferTooSmall;
        if (op.offset > std.math.maxInt(i64) or op.aligned_len > std.math.maxInt(i64) - op.offset)
            return error.OffsetOutOfRange;
        if (op.direct and (@intFromPtr(op.buf.ptr) | op.offset | op.aligned_len | op.slice_bytes) % alignment != 0)
            return error.UnalignedDirectRead;
    }
};

pub const BatchOpts = struct {
    /// Set only for a failing payload, never for a queue-wide syscall error.
    failed_index: ?*?usize = null,
    ctx: ?*anyopaque = null,
    /// Called once per verified payload, with its original index. A failure
    /// stops further callbacks and drains all outstanding DMA before returning.
    on_complete: ?*const fn (?*anyopaque, usize) anyerror!void = null,
};

pub const BatchResult = struct {
    completed: usize = 0,
    logical_bytes: u64 = 0,
};

/// Lifetime counters. aio_ops counts accepted iocbs (including retries),
/// pread_fallback_ops counts logical reads. Padding is included in aio_bytes.
pub const Stats = struct {
    aio_ops: u64 = 0,
    aio_batches: u64 = 0,
    aio_bytes: u64 = 0,
    pread_fallback_ops: u64 = 0,
    crc_mismatches: u64 = 0,
    short_reads: u64 = 0,
    eagain_retries: u64 = 0,
    eintr_retries: u64 = 0,
    aio_active: bool = false,
};

fn ioError(errno: linux.E) anyerror {
    return switch (errno) {
        .BADF => error.BadFileDescriptor,
        .PERM, .ACCES => error.AccessDenied,
        .AGAIN => error.WouldBlock,
        .NOMEM => error.OutOfMemory,
        .INVAL => error.InvalidArgument,
        .NOSYS, .OPNOTSUPP => error.Unsupported,
        else => error.Io,
    };
}

// One physical request. Siblings share a countdown for the *whole* payload,
// including slices not yet submitted. Short reads never decrement it.
const Request = struct {
    cb: Iocb,
    index: usize,
    remaining: ?*usize = null,
    retried_fragment: bool = false,

    fn init(slot: usize, index: usize, op: ReadOp, start: usize, len: usize) Request {
        return .{ .index = index, .cb = .{
            .data = slot,
            .fildes = @intCast(op.fd),
            .buf = @intFromPtr(op.buf.ptr + start),
            .nbytes = len,
            .offset = @intCast(op.offset + start),
        } };
    }

    /// Same retry, EOF and errno rules for pread and io_event.res.
    fn advance(req: *Request, stats: *Stats, direct: bool, res: i64) !bool {
        if (res < 0) {
            const errno = linux.errno(res);
            if (errno != .INTR) return ioError(errno);
            stats.eintr_retries += 1;
            return false;
        }
        if (res == 0) return error.EndOfFile;
        const got: usize = @intCast(res);
        if (got > req.cb.nbytes) return error.Io;
        if (got == req.cb.nbytes) return true;
        stats.short_reads += 1;
        // Re-read a partial sector from its aligned start. A truncated file
        // can repeatedly return the same fragment, with no full page of progress.
        const done = if (direct) std.mem.alignBackward(usize, got, alignment) else got;
        if (done == 0 and req.retried_fragment) return error.EndOfFile;
        req.retried_fragment = done == 0;
        req.cb.buf += done;
        req.cb.offset += @intCast(done);
        req.cb.nbytes -= done;
        return false;
    }
};

const Scratch = struct {
    requests: [max_depth]Request,
    pending: [max_depth]*Iocb,
    events: [max_depth]IoEvent,
    ready: [max_depth]usize,
};

pub const AioReader = struct {
    gpa: std.mem.Allocator,
    depth: usize,
    backend: crc32.Backend,
    sys: Syscalls,
    ctx: usize = 0,
    scratch: ?*Scratch = null,
    stats: Stats = .{},

    pub fn init(gpa: std.mem.Allocator, options: Options) !AioReader {
        if (options.depth == 0 or options.depth > max_depth) return error.InvalidDepth;
        var reader: AioReader = .{
            .gpa = gpa,
            .depth = options.depth,
            .backend = options.backend orelse crc32.Backend.detect(),
            .sys = options.sys,
        };
        if (!options.use_aio) return reader;
        const scratch = try gpa.create(Scratch);
        const sys = options.sys;
        const rc = sys.setup(sys.ctx, options.depth, &reader.ctx);
        if (rc < 0) {
            gpa.destroy(scratch);
            switch (linux.errno(rc)) {
                .NOSYS, .PERM, .AGAIN, .NOMEM, .OPNOTSUPP => return reader,
                else => |e| return ioError(e),
            }
        }
        reader.scratch = scratch;
        reader.stats.aio_active = true;
        return reader;
    }

    pub fn deinit(r: *AioReader) void {
        if (r.scratch) |scratch| {
            const sys = r.sys;
            _ = sys.destroy(sys.ctx, r.ctx);
            r.gpa.destroy(scratch);
        }
        r.* = undefined;
    }

    pub fn readSlicedLarge(r: *AioReader, fd: fd_t, direct: bool, offset: u64, buf: []u8, logical_len: usize, aligned_len: usize, slice_bytes: usize, expected_crc: u32) !void {
        _ = try r.readBatch(&.{.{
            .fd = fd,
            .direct = direct,
            .offset = offset,
            .buf = buf,
            .logical_len = logical_len,
            .aligned_len = aligned_len,
            .slice_bytes = slice_bytes,
            .expected_crc = expected_crc,
        }}, .{});
    }

    pub fn readBatch(r: *AioReader, ops: []const ReadOp, opts: BatchOpts) !BatchResult {
        if (opts.failed_index) |failed| failed.* = null;
        var result: BatchResult = .{};
        if (ops.len == 0) return result;
        for (ops) |op| try op.validate();

        if (r.scratch) |scratch| {
            r.stats.aio_batches += 1;
            var batch: Batch = .{
                .reader = r,
                .scratch = scratch,
                .ops = ops,
                .free = @as(u64, std.math.maxInt(u64)) >> @intCast(max_depth - r.depth),
            };
            errdefer batch.drain();
            try batch.refill();
            while (batch.flight != 0) {
                const ready = try batch.reap(opts.failed_index);
                try batch.refill();
                for (ready) |i| try r.verify(ops[i], i, opts, &result);
            }
        } else {
            for (ops, 0..) |op, i| {
                r.readSync(op) catch |err| {
                    if (opts.failed_index) |failed| failed.* = i;
                    return err;
                };
                try r.verify(op, i, opts, &result);
            }
        }
        std.debug.assert(result.completed == ops.len);
        return result;
    }

    fn readSync(r: *AioReader, op: ReadOp) !void {
        r.stats.pread_fallback_ops += 1;
        const sys = r.sys;
        var req = Request.init(0, 0, op, 0, op.aligned_len);
        while (true) {
            const rest = op.buf[op.aligned_len - req.cb.nbytes .. op.aligned_len];
            const res = sys.pread(sys.ctx, op.fd, rest, req.cb.offset);
            if (try req.advance(&r.stats, op.direct, res)) return;
        }
    }

    fn verify(r: *AioReader, op: ReadOp, index: usize, opts: BatchOpts, result: *BatchResult) !void {
        if (!op.direct) _ = linux.fadvise(op.fd, @intCast(op.offset), @intCast(op.aligned_len), 4); // DONTNEED
        if (r.backend.checksum(op.buf[0..op.logical_len]) != op.expected_crc) {
            if (opts.failed_index) |failed| failed.* = index;
            r.stats.crc_mismatches += 1;
            return error.CrcMismatch;
        }
        result.completed += 1;
        result.logical_bytes += op.logical_len;
        if (opts.on_complete) |callback| try callback(opts.ctx, index);
    }
};

// Slots transition free -> pending -> flight -> free (or back to pending
// for a short read). Only the accepted prefix of io_submit is ever in flight.
const Batch = struct {
    reader: *AioReader,
    scratch: *Scratch,
    ops: []const ReadOp,
    free: u64,
    flight: u64 = 0,
    pending: usize = 0,

    // Two forward-only cursors interleave blocks and large reads even if the
    // state descriptor follows hundreds of blocks. No per-restore work list.
    block: usize = 0,
    large: usize = 0,
    prefer_large: bool = true,
    slice_start: usize = 0,
    countdowns: [max_depth]usize = @splat(0),
    current: *usize = undefined,

    fn next(b: *Batch, slot: usize, sliced: bool) ?Request {
        const cursor = if (sliced) &b.large else &b.block;
        while (cursor.* < b.ops.len) : (cursor.* += 1) {
            const i = cursor.*;
            const op = b.ops[i];
            if ((op.aligned_len > op.slice_bytes) != sliced) continue;
            if (!sliced) {
                cursor.* += 1;
                return Request.init(slot, i, op, 0, op.aligned_len);
            }
            if (b.slice_start == 0) {
                // Each previous unfinished payload owns at least one pending
                // or in-flight request. Thus a free slot implies a free counter.
                for (&b.countdowns) |*count| {
                    if (count.* != 0) continue;
                    count.* = 1 + (op.aligned_len - 1) / op.slice_bytes;
                    b.current = count;
                    break;
                } else unreachable;
            }
            const n = @min(op.slice_bytes, op.aligned_len - b.slice_start);
            var req = Request.init(slot, i, op, b.slice_start, n);
            req.remaining = b.current;
            b.slice_start += n;
            if (b.slice_start == op.aligned_len) {
                cursor.* += 1;
                b.slice_start = 0;
            }
            return req;
        }
        return null;
    }

    fn bit(slot: usize) u64 {
        return @as(u64, 1) << @intCast(slot);
    }

    fn enqueue(b: *Batch, cb: *Iocb) void {
        b.scratch.pending[b.pending] = cb;
        b.pending += 1;
    }

    fn refill(b: *Batch) !void {
        while (b.free != 0) {
            const slot = @ctz(b.free);
            const req = b.next(slot, b.prefer_large) orelse b.next(slot, !b.prefer_large) orelse break;
            b.prefer_large = !b.prefer_large;
            b.free &= ~bit(slot);
            b.scratch.requests[slot] = req;
            b.enqueue(&b.scratch.requests[slot].cb);
        }

        const sys = b.reader.sys;
        const stats = &b.reader.stats;
        var sent: usize = 0;
        var stalls: usize = 0;
        while (sent < b.pending) {
            const tail = b.scratch.pending[sent..b.pending];
            const rc = sys.submit(sys.ctx, b.reader.ctx, tail);
            if (rc > 0) {
                const n: usize = @intCast(rc);
                for (tail[0..n]) |cb| b.flight |= bit(cb.data);
                stats.aio_ops += n;
                sent += n;
                continue;
            }
            if (linux.errno(rc) == .INTR) {
                stats.eintr_retries += 1;
                continue;
            }
            if (rc != 0 and linux.errno(rc) != .AGAIN) return ioError(linux.errno(rc));
            stats.eagain_retries += 1;
            if (b.flight != 0) {
                // Reap at least one before retrying the unaccepted tail.
                @memmove(b.scratch.pending[0..tail.len], tail);
                b.pending = tail.len;
                return;
            }
            // No completions to wait for. Bound retries under sustained pressure.
            stalls += 1;
            if (stalls == 64) return error.WouldBlock;
            _ = linux.sched_yield();
        }
        b.pending = 0;
    }

    fn collect(b: *Batch) ![]const IoEvent {
        const sys = b.reader.sys;
        while (true) {
            const rc = sys.getevents(sys.ctx, b.reader.ctx, b.scratch.events[0..@popCount(b.flight)]);
            if (rc > 0) {
                const events = b.scratch.events[0..@intCast(rc)];
                // The whole syscall result has left the kernel, even if the
                // first event fails. Never wait for any of these a second time.
                for (events) |event| {
                    std.debug.assert(b.flight & bit(event.data) != 0);
                    b.flight &= ~bit(event.data);
                    if (event.res > 0) b.reader.stats.aio_bytes += @intCast(event.res);
                }
                return events;
            }
            if (rc == 0) continue;
            if (linux.errno(rc) != .INTR) return ioError(linux.errno(rc));
            b.reader.stats.eintr_retries += 1;
        }
    }

    fn reap(b: *Batch, failed_index: ?*?usize) ![]const usize {
        var ready: usize = 0;
        for (try b.collect()) |event| {
            const req = &b.scratch.requests[event.data];
            const op = b.ops[req.index];
            const completed = req.advance(&b.reader.stats, op.direct, event.res) catch |err| {
                if (failed_index) |failed| failed.* = req.index;
                return err;
            };
            if (!completed) {
                b.enqueue(&req.cb);
                continue;
            }
            b.free |= bit(event.data);
            if (req.remaining) |count| {
                count.* -= 1;
                if (count.* != 0) continue;
            }
            b.scratch.ready[ready] = req.index;
            ready += 1;
        }
        return b.scratch.ready[0..ready];
    }

    fn drain(b: *Batch) void {
        const sys = b.reader.sys;
        var outstanding = b.flight;
        while (outstanding != 0) : (outstanding &= outstanding - 1) {
            const slot = @ctz(outstanding);
            var event: IoEvent = undefined;
            // Only a synchronous cancellation supplies the event here.
            // EINPROGRESS, EAGAIN and races with completion still owe a reap.
            if (sys.cancel(sys.ctx, b.reader.ctx, &b.scratch.requests[slot].cb, &event) == 0)
                b.flight &= ~bit(slot);
        }
        while (b.flight != 0) {
            _ = b.collect() catch {
                // A failed wait does not transfer ownership of the buffer.
                _ = linux.sched_yield();
                continue;
            };
        }
    }
};
