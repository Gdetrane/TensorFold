//! Linux slab descriptors live until all pins have drained at Backend.close.
//! All syscalls, including growth and hole punching, run outside metadata locks.
const std = @import("std");
const c = std.c;
const bits = @import("chunk_bitset.zig");
const Position = bits.Position;
const SlotStates = @import("chunk_refcount.zig").SlotStates;
const Allocator = std.mem.Allocator;

pub const alignment = 4096;
// Identical to fsio.Buffer / slots.Buffer. The standalone spill/ test root
// cannot import fsio.zig, which imports ../direct_io.zig outside that root.
pub const Buffer = []align(alignment) u8;
pub const Error = error{ Interrupted, NoSpace, Unsupported, Missing, Exists, Busy, Io };
pub const Step = enum { written, synced, renamed, dir_synced, published };
pub const Event = enum { fsync, drop_pages, dir_fsync, rename, write };

pub const Hooks = struct {
    ctx: ?*anyopaque = null,
    pwrite: ?*const fn (?*anyopaque, c.fd_t, []const u8, u64) Error!usize = null,
    pread: ?*const fn (?*anyopaque, c.fd_t, []u8, u64) Error!usize = null,
    free: ?*const fn (?*anyopaque) u64 = null,
    event: ?*const fn (?*anyopaque, Event, []const u8) void = null,
    crash: ?*const fn (?*anyopaque, Step, []const u8) bool = null,
    no_direct: bool = false,
    fail_growth: bool = false,
    progress: ?*std.atomic.Value(u64) = null,

    /// Borrow the Store's stable fsio.Hooks. Event enums are nominal types.
    pub fn fromFsio(comptime fsio: type, h: *const fsio.Hooks) Hooks {
        comptime std.debug.assert(Buffer == fsio.Buffer);
        const Bridge = struct {
            fn get(ctx: ?*anyopaque) *const fsio.Hooks {
                return @ptrCast(@alignCast(ctx.?));
            }
            fn write(ctx: ?*anyopaque, fd: c.fd_t, b: []const u8, off: u64) Error!usize {
                return get(ctx).pwrite.?(get(ctx).ctx, fd, b, off);
            }
            fn space(ctx: ?*anyopaque) u64 {
                return get(ctx).free.?(get(ctx).ctx);
            }
            fn event(ctx: ?*anyopaque, ev: Event, name: []const u8) void {
                get(ctx).event.?(get(ctx).ctx, switch (ev) {
                    inline else => |e| @field(fsio.Event, @tagName(e)),
                }, name);
            }
            fn crash(ctx: ?*anyopaque, step: Step, name: []const u8) bool {
                return fsio.crashAt(get(ctx), switch (step) {
                    inline else => |s| @field(fsio.Step, @tagName(s)),
                }, name);
            }
        };
        return .{
            .ctx = @constCast(h),
            .pwrite = if (h.pwrite != null) Bridge.write else null,
            .free = if (h.free != null) Bridge.space else null,
            .event = if (h.event != null) Bridge.event else null,
            .crash = if (h.crash != null) Bridge.crash else null,
            .no_direct = h.no_direct,
            .progress = h.progress,
        };
    }

    pub fn note(h: Hooks, ev: Event, name: []const u8) void {
        if (h.event) |f| f(h.ctx, ev, name);
    }

    pub fn cut(h: Hooks, step: Step, name: []const u8) !void {
        if (h.crash) |f| if (f(h.ctx, step, name)) return error.Crashed;
    }
};

pub fn errno() Error {
    return switch (c.errno(@as(c_int, -1))) {
        .INTR => error.Interrupted,
        .NOSPC, .DQUOT => error.NoSpace,
        .INVAL, .OPNOTSUPP, .NOSYS => error.Unsupported,
        .NOENT => error.Missing,
        .EXIST => error.Exists,
        .AGAIN, .BUSY => error.Busy,
        else => error.Io,
    };
}

pub fn openAt(dir: c.fd_t, name: [:0]const u8, flags: c.O) Error!c.fd_t {
    var f = flags;
    f.CLOEXEC = true;
    f.NOFOLLOW = true;
    while (true) {
        const fd = c.openat(dir, name, f, @as(c.mode_t, 0o600));
        if (fd >= 0) return fd;
        const err = errno();
        if (err != error.Interrupted) return err;
    }
}

pub fn fileSize(fd: c.fd_t) !u64 {
    var st: std.os.linux.Statx = undefined;
    while (c.statx(fd, "", 0x1000, .{ .SIZE = true, .TYPE = true, .NLINK = true }, &st) != 0) {
        const err = errno();
        if (err != error.Interrupted) return err;
    }
    if (!c.S.ISREG(st.mode) or st.nlink != 1 or st.size > std.math.maxInt(i64)) return error.BadFile;
    return st.size;
}

extern "c" fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) c_int;
extern "c" fn fstatvfs(fd: c_int, buf: *Statvfs) c_int;
const Statvfs = extern struct {
    bsize: c_ulong,
    frsize: c_ulong,
    blocks: u64,
    bfree: u64,
    bavail: u64,
    rest: [128]u8,
};

pub fn checkFloor(h: Hooks, fd: c.fd_t, floor: u64, need: u64) !void {
    if (floor == 0) return;
    const free = if (h.free) |f| f(h.ctx) else blk: {
        var st: Statvfs = undefined;
        if (fstatvfs(fd, &st) != 0) return error.NoSpace;
        break :blk st.frsize *| st.bavail;
    };
    if (free < floor or free - floor < need) return error.NoSpace;
}

pub fn drop(h: Hooks, fd: c.fd_t, name: []const u8, offset: u64, len: u64) void {
    _ = posix_fadvise(fd, @intCast(offset), @intCast(len), 4);
    h.note(.drop_pages, name);
}

pub fn sync(h: Hooks, fd: c.fd_t, name: []const u8, dir: bool) !void {
    while ((if (dir) c.fsync(fd) else c.fdatasync(fd)) != 0) {
        const err = errno();
        if (err != error.Interrupted) return err;
    }
    h.note(if (dir) .dir_fsync else .fsync, name);
    try h.cut(if (dir) .dir_synced else .synced, name);
}

pub fn truncate(fd: c.fd_t, len: u64) !void {
    if (len > std.math.maxInt(i64)) return error.Io;
    while (c.ftruncate(fd, @intCast(len)) != 0) {
        const err = errno();
        if (err != error.Interrupted) return err;
    }
}

fn one(comptime write: bool, h: Hooks, fd: c.fd_t, b: []u8, off: u64) Error!usize {
    if (write) {
        if (h.pwrite) |f| return f(h.ctx, fd, b, off);
    } else if (h.pread) |f| return f(h.ctx, fd, b, off);
    const n = if (write) c.pwrite(fd, b.ptr, b.len, @intCast(off)) else c.pread(fd, b.ptr, b.len, @intCast(off));
    if (n < 0) return errno();
    return @intCast(n);
}

/// Direct short transfers may end off-grid. Resume on the buffered fd
/// from the previous aligned boundary, never submitting a misaligned retry.
pub fn transfer(comptime write: bool, h: Hooks, normal: c.fd_t, direct: ?c.fd_t, buf: []u8, off: u64) !bool {
    if (off > std.math.maxInt(i64) or buf.len > std.math.maxInt(i64) - off) return error.Io;
    if (direct != null and (@intFromPtr(buf.ptr) % alignment != 0 or off % alignment != 0 or buf.len % alignment != 0)) return error.Unaligned;
    var use_direct = direct != null;
    var done: usize = 0;
    while (done < buf.len) {
        const fd = if (use_direct) direct.? else normal;
        const n = one(write, h, fd, buf[done..], off + done) catch |err| switch (err) {
            error.Interrupted => continue,
            error.Unsupported => {
                if (!use_direct) return err;
                use_direct = false;
                continue;
            },
            else => return err,
        };
        if (n == 0 or n > buf.len - done) return error.Io;
        done += n;
        if (use_direct and done % alignment != 0) {
            use_direct = false;
            done = std.mem.alignBackward(usize, done, alignment);
        }
    }
    return use_direct;
}

pub const Slab = struct {
    name: [:0]const u8,
    normal_fd: c.fd_t,
    direct_fd: ?c.fd_t,
    direct: std.atomic.Value(bool),
    hooks: Hooks,
    stride: u64,
    slot_bytes: u64,
    growth: u16,
    pool: bits.GroupPool,
    states: SlotStates,
    file_len: u64,

    pub fn open(gpa: Allocator, dir: c.fd_t, kind: u8, slot: u64, cap: u64, h: Hooks) !Slab {
        if (slot == 0 or slot > 0xffff_f000 or cap > std.math.maxInt(i64) or kind > 1) return error.BadGeometry;
        const aligned = std.mem.alignForward(u64, slot, alignment);
        const stride = if (kind == 0) try std.math.ceilPowerOfTwo(u64, aligned) else aligned;
        const name: [:0]const u8 = if (kind == 0) "blocks.slab" else "small.slab";
        const fd = try openAt(dir, name, .{ .ACCMODE = .RDWR, .CREAT = true });
        errdefer _ = c.close(fd);
        const size = try fileSize(fd);
        const direct = if (h.no_direct) null else openAt(dir, name, .{ .ACCMODE = .RDWR, .DIRECT = true }) catch |err| switch (err) {
            error.Unsupported => null,
            else => return err,
        };
        errdefer if (direct) |d| {
            _ = c.close(d);
        };
        const count = cap / stride;
        var pool = try bits.GroupPool.init(gpa, count, kind, if (kind == 0) @intCast(@ctz(stride)) else 0);
        errdefer pool.deinit(gpa);
        const states = try SlotStates.init(gpa, count);
        return .{
            .name = name,
            .normal_fd = fd,
            .direct_fd = direct,
            .direct = .init(direct != null),
            .hooks = h,
            .slot_bytes = aligned,
            .stride = stride,
            // Use whole subdivisions of a 256-slot group (8 live small states).
            .growth = if (kind == 0) 256 else @intCast(std.math.floorPowerOfTwo(u64, std.math.clamp((128 << 20) / stride, 1, 256))),
            .pool = pool,
            .states = states,
            .file_len = size,
        };
    }

    pub fn close(s: *Slab, gpa: Allocator) void {
        if (s.direct_fd) |fd| _ = c.close(fd);
        _ = c.close(s.normal_fd);
        s.pool.deinit(gpa);
        s.states.deinit(gpa);
    }

    pub fn directFd(s: *const Slab) ?c.fd_t {
        return if (s.direct.load(.acquire)) s.direct_fd else null;
    }

    pub fn alignedLen(s: *const Slab, logical: usize) !u32 {
        if (logical > s.slot_bytes) return error.TooLarge;
        return @intCast(std.mem.alignForward(u64, logical, alignment));
    }

    fn rw(s: *Slab, comptime writing: bool, p: Position, buf: Buffer, logical: usize) !void {
        if (!s.pool.valid(p)) return error.BadPosition;
        const n = try s.alignedLen(logical);
        if (n > buf.len) return error.BufferTooSmall;
        if (writing) @memset(buf[logical..n], 0);
        const offset = p.offset(s.stride);
        if (!try transfer(writing, s.hooks, s.normal_fd, s.directFd(), buf[0..n], offset)) {
            s.direct.store(false, .release);
            if (!writing) drop(s.hooks, s.normal_fd, s.name, offset, n);
        }
        if (writing) {
            s.hooks.note(.write, s.name);
            try s.hooks.cut(.written, s.name);
        }
    }

    pub fn read(s: *Slab, p: Position, buf: Buffer, logical: usize) !void {
        try s.rw(false, p, buf, logical);
    }

    pub fn write(s: *Slab, p: Position, buf: Buffer, logical: usize) !void {
        try s.rw(true, p, buf, logical);
    }

    pub fn flush(s: *Slab) !void {
        try sync(s.hooks, s.normal_fd, s.name, false);
        if (s.directFd() == null) drop(s.hooks, s.normal_fd, s.name, 0, 0);
    }

    /// The caller reserves a range of whole slots in the shared byte budget.
    pub fn range(s: *Slab, start: u64, count: u64, punch: bool, floor: u64) !void {
        if (start >= s.pool.capacity or count == 0 or count > s.pool.capacity - start) return error.BadPosition;
        const offset = start * s.stride;
        const len = count * s.stride;
        if (!punch) {
            if (s.hooks.fail_growth) return error.NoSpace;
            try checkFloor(s.hooks, s.normal_fd, floor, len);
        }
        // FALLOC_FL_KEEP_SIZE | FALLOC_FL_PUNCH_HOLE
        while (c.fallocate(s.normal_fd, if (punch) 3 else 0, @intCast(offset), @intCast(len)) != 0) {
            const err = errno();
            if (err == error.Interrupted) continue;
            if (err == error.Unsupported and !punch) {
                if (offset + len > s.file_len) try truncate(s.normal_fd, offset + len);
                break;
            }
            return err;
        }
        if (!punch) s.file_len = @max(s.file_len, offset + len);
    }
};
