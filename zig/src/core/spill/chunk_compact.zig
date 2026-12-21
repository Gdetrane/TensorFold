//! One idle worker per enabled chunk store. Never call back into Store while
//! holding the worker mutex. The backend yields between moves to waiting writers.
const std = @import("std");
const backend = @import("chunk_backend.zig");

pub const Stats = struct {
    groups: u64 = 0,
    moved: u64 = 0,
    reclaimed_bytes: u64 = 0,
    errors: u64 = 0,
};

pub const Compactor = struct {
    ce: *backend.Backend,
    scratch: backend.Buffer,
    ctx: *anyopaque,
    idle: *const fn (*anyopaque) bool,
    mu: std.Io.Mutex = .init,
    cv: std.Io.Condition = .init,
    stopping: bool = false,
    requested: bool = false,
    totals: Stats = .{},
    thread: std.Thread = undefined,

    pub fn start(ce: *backend.Backend, ctx: *anyopaque, idle: *const fn (*anyopaque) bool) !*Compactor {
        const w = try ce.gpa.create(Compactor);
        errdefer ce.gpa.destroy(w);
        const buf = try ce.gpa.alignedAlloc(u8, .fromByteUnits(4096), ce.blocks.stride);
        errdefer ce.gpa.free(buf);
        w.* = .{ .ce = ce, .ctx = ctx, .idle = idle, .scratch = buf };
        w.thread = try std.Thread.spawn(.{}, run, .{w});
        return w;
    }

    pub fn nudge(w: *Compactor) void {
        w.mu.lockUncancelable(w.ce.io);
        defer w.mu.unlock(w.ce.io);
        w.requested = true;
        w.cv.signal(w.ce.io);
    }

    pub fn stats(w: *Compactor) Stats {
        w.mu.lockUncancelable(w.ce.io);
        defer w.mu.unlock(w.ce.io);
        return w.totals;
    }

    pub fn stop(w: *Compactor) void {
        const io = w.ce.io;
        w.mu.lockUncancelable(io);
        w.stopping = true;
        w.cv.signal(io);
        w.mu.unlock(io);
        w.thread.join();
        const gpa = w.ce.gpa;
        gpa.free(w.scratch);
        gpa.destroy(w);
    }

    fn run(w: *Compactor) void {
        const io = w.ce.io;
        w.mu.lockUncancelable(io);
        defer w.mu.unlock(io);
        var deferred = false;
        while (!w.stopping) {
            if (!w.requested) w.cv.waitTimeout(io, &w.mu, .{ .duration = .{ .raw = .fromMilliseconds(250), .clock = .awake } }) catch {};
            if (w.stopping) break;
            const requested = w.requested or deferred;
            w.requested = false;
            w.mu.unlock(io);
            const idle = w.idle(w.ctx);
            deferred = requested and !idle;
            const work = idle and (requested or w.ce.emptySlotsInActiveGroups() >= 256);
            const result = if (work) w.ce.compactOneGroup(w.scratch) else @as(backend.CompactStats, .{});
            w.mu.lockUncancelable(io);
            if (result) |r| {
                w.totals.groups += @intFromBool(r.moved != 0 or r.reclaimed_bytes != 0);
                w.totals.moved += r.moved;
                w.totals.reclaimed_bytes += r.reclaimed_bytes;
            } else |_| w.totals.errors += 1;
        }
    }
};

test "idle compactor owns one aligned slot, wakes and joins even while foreground is busy" {
    const t = std.testing;
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const ce = try backend.Backend.open(t.allocator, t.io, tmp.dir.handle, .{
        .compat = @splat(1),
        .limits = .{ .max_tokens = 128, .block_tokens = 16, .block_bytes = 455680, .max_small_bytes = 4096 },
        .cap_bytes = 4 << 20,
    });
    defer ce.close();
    var busy = std.atomic.Value(bool).init(true);
    const worker = try Compactor.start(ce, &busy, struct {
        fn idle(ctx: *anyopaque) bool {
            const flag: *std.atomic.Value(bool) = @ptrCast(@alignCast(ctx));
            return !flag.load(.acquire);
        }
    }.idle);
    defer worker.stop();
    try t.expectEqual(524288, worker.scratch.len);
    worker.nudge();
    busy.store(false, .release);
    worker.nudge();
    try t.expectEqual(0, worker.stats().errors);
}

test "short final group with a retired but pinned extent stays within the reverse index" {
    const t = std.testing;
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const ce = try backend.Backend.open(t.allocator, t.io, tmp.dir.handle, .{
        .compat = @splat(1),
        .limits = .{ .max_tokens = 128, .block_tokens = 16, .block_bytes = 4096, .max_small_bytes = 4096 },
        .cap_bytes = 258 * 4096,
    });
    defer ce.closeWithoutCheckpoint();
    // Model the interval between retirement and the last reader unpin.
    const pos: backend.Position = .{ .group = 1, .slot = 0, .stride_shift = 12 };
    try ce.blocks.pool.claim(pos);
    ce.blocks.states.initPending(pos.index());
    defer ce.unpin(pos);
    var scratch: [4096]u8 align(4096) = undefined;
    const result = try ce.compactOneGroup(&scratch);
    try t.expectEqual(1, result.group.?);
    try t.expectEqual(0, result.moved);
}
