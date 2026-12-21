//! Linux-only Phase A driver. Each invocation owns a new subdirectory and
//! touches only its own files. All workloads use the production Store API.
const std = @import("std");
const c = std.c;
const spill = @import("core").spill;
const fs = spill.fsio;
const fmt = spill.format;
const Store = spill.Store;
const Digest = spill.Digest;
const gpa = std.heap.c_allocator;
const mib = 1 << 20;
const gib = 1 << 30;
const grid = 512;
const timeout = 120 * std.time.ns_per_s;
const equal = std.mem.eql;
var io: std.Io = undefined;

extern "c" fn setenv([*:0]const u8, [*:0]const u8, c_int) c_int;

const Mode = enum { @"boot-scan", @"cold-restore", @"steady-churn", torture };
const Engine = enum { legacy, chunk };
const Options = struct {
    dir: [:0]const u8 = "",
    engine: Engine = .legacy,
    aio: bool = true,
    compact: bool = true,
    trie: bool = true,
    arm_crc: bool = true,
    block_bytes: usize = 455680,
    small_bytes: usize = 14483456,
    cap_gib: f64 = 0,
    staging_mib: usize = 128,
    blocks: usize = 10000,
    points: usize = 100,
    reps: usize = 5,
    sparse: bool = false,
    working_mib: usize = 8192,
    lengths: [:0]const u8 = "16,88,176,656",
    cap_mib: usize = 16384,
    duration_s: usize = 120,
    readers: usize = 4,
    cuts: usize = 200,
    frag_groups: usize = 2,
    race_s: usize = 60,
    reboots: usize = 50,

    fn parse(args: []const [:0]const u8) !Options {
        var o: Options = .{};
        var i: usize = 0;
        flags: while (i < args.len) : (i += 1) {
            const arg = args[i];
            if (equal(u8, arg, "--json")) continue;
            i += 1;
            if (i == args.len) return error.MissingValue;
            const value = args[i];
            inline for (@typeInfo(Options).@"struct".field_names) |field| {
                const flag = comptime blk: {
                    var name = ("--" ++ field).*;
                    for (&name) |*ch| if (ch.* == '_') {
                        ch.* = '-';
                    };
                    break :blk name;
                };
                if (equal(u8, arg, &flag)) {
                    @field(o, field) = switch (@FieldType(Options, field)) {
                        bool => if (equal(u8, value, "1")) true else if (equal(u8, value, "0")) false else return error.BadFlag,
                        Engine => std.meta.stringToEnum(Engine, value) orelse return error.BadEngine,
                        usize => try std.fmt.parseInt(u32, value, 10),
                        f64 => try std.fmt.parseFloat(f64, value),
                        [:0]const u8 => value,
                        else => unreachable,
                    };
                    continue :flags;
                }
            }
            return error.UnknownOption;
        }
        if (o.dir.len == 0 or o.block_bytes < 8 or o.block_bytes > 1 << 30 or o.small_bytes > 1 << 30 or
            o.reps == 0 or o.points == 0 or o.blocks < o.points or o.staging_mib == 0 or
            o.duration_s == 0 or o.readers == 0 or o.readers > 128 or o.frag_groups == 0 or o.frag_groups > 65536 or
            !std.math.isFinite(o.cap_gib) or o.cap_gib < 0 or o.cap_gib >= 1 << 33) return error.BadOptions;
        return o;
    }
};

fn now() u64 {
    return @intCast(std.Io.Clock.awake.now(io).toNanoseconds());
}

fn sleepMs(ms: i64) void {
    std.Io.sleep(io, .fromMilliseconds(ms), .awake) catch {};
}

fn emit(data: anytype) !void {
    const line = try std.json.Stringify.valueAlloc(gpa, data, .{});
    defer gpa.free(line);
    try std.Io.File.stdout().writeStreamingAll(io, line);
    try std.Io.File.stdout().writeStreamingAll(io, "\n");
}

fn proc(path: [:0]const u8, key: []const u8) !u64 {
    const fd = c.openat(c.AT.FDCWD, path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
    if (fd < 0) return error.ProcUnavailable;
    defer _ = c.close(fd);
    var buf: [16384]u8 = undefined;
    const n = c.read(fd, &buf, buf.len);
    if (n <= 0) return error.ProcUnavailable;
    var lines = std.mem.tokenizeScalar(u8, buf[0..@intCast(n)], '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, key)) continue;
        var fields = std.mem.tokenizeAny(u8, line[key.len..], " \t");
        return std.fmt.parseInt(u64, fields.next() orelse return error.ProcUnavailable, 10);
    }
    return error.ProcUnavailable;
}

fn rss() !u64 {
    return proc("/proc/self/status", "VmRSS:");
}

const Summary = struct {
    n: usize,
    p50: f64,
    p95: f64,
    p99: f64,
    p999: f64,
    max: f64,
};
const Samples = struct {
    list: std.ArrayList(u64) = .empty,

    fn add(s: *Samples, n: u64) void {
        s.list.append(gpa, n) catch @panic("sample allocation failed");
    }

    fn deinit(s: *Samples) void {
        s.list.deinit(gpa);
    }

    fn pct(s: *Samples, permille: usize) f64 {
        const a = s.list.items;
        if (a.len == 0) return 0;
        return @as(f64, @floatFromInt(a[@divCeil(permille * a.len, 1000) - 1])) / 1e6;
    }

    fn summary(s: *Samples) Summary {
        std.mem.sort(u64, s.list.items, {}, std.sort.asc(u64));
        return .{ .n = s.list.items.len, .p50 = s.pct(500), .p95 = s.pct(950), .p99 = s.pct(990), .p999 = s.pct(999), .max = s.pct(1000) };
    }
};

// Only the benchmark root installs Store probes. Accumulate lock-held time
// across trie unlock/relock cycles, excluding hashing, waiting and disk I/O.
threadlocal var measuring = false;
threadlocal var acquired: u64 = 0;
threadlocal var elapsed: u64 = 0;
threadlocal var eviction_start: u64 = 0;
var evictions: ?*Samples = null;

pub fn spillBenchEvent(comptime event: []const u8) void {
    if (comptime equal(u8, event, "lock")) {
        if (measuring) acquired = now();
    } else if (comptime equal(u8, event, "unlock")) {
        if (measuring) elapsed += now() - acquired;
    } else if (comptime equal(u8, event, "evict")) {
        if (evictions != null) eviction_start = now();
    } else if (evictions) |dest| dest.add(now() - eviction_start);
}

fn startSample() void {
    elapsed = 0;
    measuring = true;
}

fn endSample(dest: *Samples) void {
    measuring = false;
    dest.add(elapsed);
}

const Item = struct {
    key: Digest,
    seed: u64,
    blocks: usize,

    fn bytes(item: Item, o: Options) usize {
        return item.blocks * o.block_bytes + o.small_bytes;
    }
};

fn idsFor(seed: u64, blocks: usize) ![]u32 {
    const ids = try gpa.alloc(u32, blocks * grid);
    var random = std.Random.DefaultPrng.init(seed);
    for (ids) |*id| id.* = random.random().uintLessThan(u32, 150000);
    return ids;
}

fn fill(buf: []u8, seed: u64, index: usize, sparse: bool) void {
    const value = (seed << 32) ^ (index + 1);
    if (sparse) {
        @memset(buf, 0);
        if (buf.len >= 8) std.mem.writeInt(u64, buf[0..8], value, .little);
    } else {
        var random = std.Random.DefaultPrng.init(value);
        random.random().bytes(buf);
    }
}

const Workload = struct {
    o: Options,
    cfg: spill.Config,
    memory: fs.Buffer,
    partitions: [4][1]fs.Buffer = undefined,
    store: ?*Store = null,
    crash_step: ?fs.Step = null,
    crash_name: []const u8 = "",
    high: [2]u64 = .{ 0, 0 },

    fn init(o: Options, mode: Mode, root: [:0]const u8, capacity: u64) !*Workload {
        const w = try gpa.create(Workload);
        errdefer gpa.destroy(w);
        const readers: u32 = if (mode == .@"steady-churn") @intCast(o.readers) else 4;
        const restores = if (mode == .@"steady-churn") readers else 2;
        const plan = try spill.slots.plan(o.staging_mib * mib, o.block_bytes, o.small_bytes, if (mode == .@"steady-churn") 1 else 4, restores);
        const mem = try gpa.alignedAlloc(u8, .fromByteUnits(4096), plan.bytes());
        errdefer gpa.free(mem);
        w.* = .{ .o = o, .memory = mem, .cfg = .{
            .root = root,
            .rank = 0,
            .compat = @splat(0xb7),
            .limits = .{ .max_tokens = 1 << 26, .block_tokens = grid, .block_bytes = o.block_bytes, .max_small_bytes = o.small_bytes },
            .cap_bytes = capacity,
            .floor_bytes = 0,
            .min_tokens = grid,
            .turns = 0,
            .staging = .{},
            .max_reads = restores,
            .readers = readers,
            .chunk_engine = o.engine == .chunk,
            .chunk_aio = o.aio,
            .chunk_compact = o.compact,
            .arm_crc = o.arm_crc,
            .direct = !o.sparse,
            .hooks = .{ .ctx = w, .pwrite = if (o.sparse) sparseWrite else null, .crash = if (mode == .torture) crash else null },
        } };
        var at: usize = 0;
        for ([_]usize{ plan.write, plan.read, plan.small, plan.restore }, 0..) |n, i| {
            const size = n * (if (i < 2) plan.block_slot else plan.small_slot);
            w.partitions[i][0] = @alignCast(mem[at..][0..size]);
            at += size;
        }
        w.cfg.staging = .{ .write = &w.partitions[0], .read = &w.partitions[1], .small = &w.partitions[2], .restore = &w.partitions[3] };
        try w.open();
        return w;
    }

    fn open(w: *Workload) !void {
        w.store = try Store.open(gpa, io, w.cfg);
    }

    fn close(w: *Workload) void {
        if (w.store) |s| s.close();
        w.store = null;
    }

    fn deinit(w: *Workload) void {
        w.close();
        gpa.free(w.memory);
        gpa.destroy(w);
    }

    fn crash(ctx: ?*anyopaque, step: fs.Step, name: []const u8) bool {
        const w: *Workload = @ptrCast(@alignCast(ctx.?));
        return w.crash_step == step and std.mem.endsWith(u8, name, w.crash_name);
    }

    // Only payload pointers are inside staging. Keep the unique eight-byte
    // marker and the real file size. All omitted bytes are zeros, so SHA,
    // CRC, names, ids and WAL/checkpoint records are genuine and restorable.
    fn sparseWrite(ctx: ?*anyopaque, fd: c.fd_t, buf: []const u8, off: u64) fs.Error!usize {
        const w: *Workload = @ptrCast(@alignCast(ctx.?));
        const start = @intFromPtr(w.memory.ptr);
        const address = @intFromPtr(buf.ptr);
        if (address < start or address >= start + w.memory.len) {
            const n = c.pwrite(fd, buf.ptr, buf.len, @intCast(off));
            if (n < 0) return error.Io;
            return @intCast(n);
        }
        if (w.store.?.chunk) |ch| {
            const kind: usize = @intFromBool(fd == ch.ce.small.normal_fd);
            if (off + buf.len > w.high[kind]) {
                // Relinquish this newly fallocated run before writing markers.
                const size = (try fs.statFd(fd)).size;
                const prev = w.high[kind];
                if (size > prev and c.fallocate(fd, 3, @intCast(prev), @intCast(size - prev)) != 0) return error.Unsupported;
                w.high[kind] = size;
            }
        } else if (c.ftruncate(fd, @intCast(off + buf.len)) != 0) return error.Io;
        const n = @min(8, buf.len);
        if (c.pwrite(fd, buf.ptr, n, @intCast(off)) != n) return error.Io;
        return buf.len;
    }

    fn write(w: *Workload, seed: u64, n: usize, timing: ?*WriterTimes) !Item {
        const s = w.store.?;
        const ids = try idsFor(seed, n);
        defer gpa.free(ids);
        const specs = [_]spill.store.SectionSpec{.{ .name = "dsv41.small", .len = w.o.small_bytes }};
        const keep: spill.Keep = .{
            .keyed = ids,
            .lineage = spill.Lineage.fresh(@splat(0x71), seed),
            .sections = if (w.o.small_bytes == 0) &.{} else &specs,
            .source = .{ .id = seed, .generation = 1 },
        };
        if (timing != null) startSample();
        const start = now();
        const result = s.keep(keep);
        if (timing) |t| {
            const wall = now() - start;
            endSample(&t.keep);
            t.keep_wall.add(wall);
        }
        const queued = switch (result) {
            .queued => |q| q,
            .no_space => return error.NoSpace,
            .stored => return error.Duplicate,
            .no_staging => return error.NoStaging,
            .short => return error.Short,
            .backlog => return error.Backlog,
            .invalid => return error.InvalidPoint,
        };
        fill(queued.small, seed, n, w.o.sparse);
        s.captured(queued.job, true);
        while (now() - start < timeout) {
            var reqs: [64]spill.StageReq = undefined;
            const count = s.stage(&reqs);
            for (reqs[0..count]) |req| {
                fill(req.dst, seed, req.ticket.index, w.o.sparse);
                s.staged(req.ticket, true);
            }
            var completed: [1]spill.Completion = undefined;
            if (s.poll(&completed) != 0) {
                if (completed[0] != .published) {
                    if (s.isCrashed()) return error.Crashed;
                    std.debug.print("write {d} failed {any}\n", .{ seed, completed[0] });
                    return error.WriteFailed;
                }
                if (timing) |t| {
                    t.commit.add(now() - start);
                    t.logical_blocks += n;
                }
                return .{ .key = completed[0].published.key, .seed = seed, .blocks = n };
            }
            if (s.isCrashed()) return error.Crashed;
            if (count == 0) std.Io.sleep(io, .fromMicroseconds(25), .awake) catch {};
        }
        return error.WriteTimeout;
    }

    fn sync(w: *Workload) !void {
        if (!w.store.?.drain(timeout).done) return error.DrainTimeout;
    }

    fn drop(w: *Workload, item: Item) !void {
        const s = w.store.?;
        if (s.chunk) |ch| {
            fs.dropPages(&s.hooks, ch.ce.blocks.normal_fd, "blocks.slab");
            fs.dropPages(&s.hooks, ch.ce.small.normal_fd, "small.slab");
        } else {
            const p = s.points.get(item.key) orelse return error.Missing;
            var name: [96]u8 = undefined;
            for (p.blocks) |b| try dropFile(s.blocks_fd, try std.fmt.bufPrintSentinel(&name, "{s}.blk", .{fmt.hex(&b.name)}, 0));
            try dropFile(s.points_fd, try std.fmt.bufPrintSentinel(&name, "{s}.st", .{fmt.hex(&item.key)}, 0));
        }
    }

    fn dropFile(dir: c.fd_t, name: [:0]const u8) !void {
        const file = try fs.openRead(dir, name, false);
        defer _ = c.close(file.fd);
        fs.dropPages(&.{}, file.fd, name);
    }

    // The timer includes Store's CRC checks and the consumer copy. Independent
    // SHA-256 verification against regenerated input happens after the timer.
    fn restore(w: *Workload, item: Item, dst: ?[]u8, times: ?*ReaderTimes) !u64 {
        const s = w.store.?;
        const start = now();
        if (times != null) startSample();
        const started = s.beginRead(item.key);
        if (times) |t| endSample(&t.begin);
        const id = try started;
        errdefer _ = s.endRead(id, .abort) catch {};
        var i: u32 = 0;
        while (i < item.blocks) {
            if (!s.readAwait(id, i, timeout, .{})) return error.ReadFailed;
            var ready: [32]spill.ReadyBlock = undefined;
            const got = s.readReady(id, null, &ready);
            for (ready[0..got.n]) |b| {
                if (dst) |out| @memcpy(out[b.index * w.o.block_bytes ..][0..b.data.len], b.data);
                s.readRelease(b.slot);
                i += 1;
            }
            if (got.status == .failed) return error.ReadFailed;
        }
        while (s.readSmallView(id) == null) {
            if (s.readFailure(id).err != null or now() - start > timeout) return error.SmallFailed;
            std.Io.sleep(io, .fromMicroseconds(10), .awake) catch {};
        }
        if (dst) |out| @memcpy(out[item.blocks * w.o.block_bytes ..], s.readSmallView(id).?.bytes);
        var done = (try s.endRead(id, .commit)).?;
        done.lineage.deinit(gpa);
        return now() - start;
    }

    fn verify(w: *Workload, item: Item, dst: []const u8) !void {
        const buf = try gpa.alloc(u8, @max(w.o.block_bytes, w.o.small_bytes));
        defer gpa.free(buf);
        for (0..item.blocks + 1) |i| {
            const n = if (i == item.blocks) w.o.small_bytes else w.o.block_bytes;
            fill(buf[0..n], item.seed, i, w.o.sparse);
            const bytes = dst[i * w.o.block_bytes ..][0..n];
            if (!equal(u8, &fmt.sha256(buf[0..n]), &fmt.sha256(bytes)) or !equal(u8, bytes, buf[0..n])) return error.ByteMismatch;
        }
    }

    fn check(w: *Workload, item: Item) !void {
        const buf = try gpa.alloc(u8, item.bytes(w.o));
        defer gpa.free(buf);
        _ = try w.restore(item, buf, null);
        try w.verify(item, buf);
    }
};
fn boot(w: *Workload) !void {
    const o = w.o;
    var first: Item = undefined;
    for (0..o.points) |i| {
        const n = o.blocks / o.points + @as(usize, @intFromBool(i < o.blocks % o.points));
        const item = try w.write(i + 1, n, null);
        if (i == 0) first = item;
    }
    try w.sync();
    if (w.store.?.counts().points != o.points) return error.UndersizedCapacity;
    w.close();
    var samples: Samples = .{};
    defer samples.deinit();
    var recovered: u64 = 0;
    var steady: u64 = 0;
    var peak: u64 = 0;
    for (0..o.reps) |i| {
        const start = now();
        try w.open();
        samples.add(now() - start);
        const counts = w.store.?.counts();
        recovered = counts.recovered_points;
        if (recovered != o.points or counts.blocks != o.blocks) return error.LostPoint;
        steady = try rss();
        if (i + 1 == o.reps) try w.check(first);
        peak = @max(peak, try proc("/proc/self/status", "VmHWM:"));
        w.close();
    }
    const ms = samples.summary();
    try emit(.{
        .mode = "boot-scan",
        .engine = o.engine,
        .sparse = o.sparse,
        .blocks = o.blocks,
        .recovered_points = recovered,
        .reps = o.reps,
        .open_ms = .{ .median = ms.p50, .p95 = ms.p95, .max = ms.max },
        .vm_rss_kib = steady,
        .vm_hwm_kib = peak,
    });
}

const ColdResult = struct {
    blocks: usize,
    median_ms: f64,
    p95_ms: f64,
    max_ms: f64,
    gib_per_s: f64,
    io_read_bytes: u64,
    expected_bytes: u64,
    cold_verified: bool,
    aio_active: bool,
    aio_batches: u64,
    aio_ops: u64,
    pread_fallback_ops: u64,
    crc_errors: u64,
};

fn cold(w: *Workload, lengths: []const usize) !void {
    const o = w.o;
    var items: std.ArrayList(Item) = .empty;
    defer items.deinit(gpa);
    var total: usize = 0;
    while (items.items.len < lengths.len or total < o.working_mib * mib) {
        const i = items.items.len;
        const item = try w.write(i + 1, lengths[i % lengths.len], null);
        try items.append(gpa, item);
        total += item.bytes(o);
    }
    try w.sync();
    const s = w.store.?;
    if (s.counts().points != items.items.len) return error.UndersizedCapacity;
    const rows = try gpa.alloc(ColdResult, lengths.len);
    defer gpa.free(rows);
    for (lengths, 0..) |len, i| {
        var samples: Samples = .{};
        defer samples.deinit();
        const size = items.items[i].bytes(o);
        const out = try gpa.alloc(u8, size);
        defer gpa.free(out);
        @memset(out, 0);
        const before = s.chunkStats();
        var bytes: u64 = 0;
        var verified = true;
        for (0..o.reps) |rep| {
            const count = 1 + (items.items.len - 1 - i) / lengths.len;
            const item = items.items[i + (rep % count) * lengths.len];
            try w.drop(item);
            const start = try proc("/proc/self/io", "read_bytes:");
            samples.add(try w.restore(item, out, null));
            const delta = try proc("/proc/self/io", "read_bytes:") - start;
            if (delta < size) verified = false;
            bytes += delta;
            try w.verify(item, out);
        }
        const ms = samples.summary();
        const after = s.chunkStats();
        const errors = s.counts().crc_errors;
        if (errors != 0) return error.CrcMismatch;
        rows[i] = .{
            .blocks = len,
            .median_ms = ms.p50,
            .p95_ms = ms.p95,
            .max_ms = ms.max,
            .gib_per_s = @as(f64, @floatFromInt(size)) * 1000 / (ms.p50 * gib),
            .io_read_bytes = bytes,
            .expected_bytes = size * o.reps,
            .cold_verified = verified,
            .aio_active = after.chunk_aio_active,
            .aio_batches = after.chunk_aio_batches - before.chunk_aio_batches,
            .aio_ops = after.chunk_aio_ops - before.chunk_aio_ops,
            .pread_fallback_ops = after.chunk_pread_fallback_ops - before.chunk_pread_fallback_ops,
            .crc_errors = errors,
        };
    }
    try emit(.{ .mode = "cold-restore", .engine = o.engine, .working_bytes = total, .reps = o.reps, .lengths = rows });
}

const ReaderTimes = struct {
    query: Samples = .{},
    begin: Samples = .{},
    read: Samples = .{},

    fn deinit(t: *ReaderTimes) void {
        t.query.deinit();
        t.begin.deinit();
        t.read.deinit();
    }
};

const WriterTimes = struct {
    keep: Samples = .{},
    keep_wall: Samples = .{},
    logical_blocks: u64 = 0,
    commit: Samples = .{},
    eviction: Samples = .{},

    fn deinit(t: *WriterTimes) void {
        t.keep.deinit();
        t.keep_wall.deinit();
        t.commit.deinit();
        t.eviction.deinit();
    }
};

const Churn = struct {
    w: *Workload,
    mu: std.Io.Mutex = .init,
    ring: [128]Item = undefined,
    num: usize = 0,
    stopped: std.atomic.Value(bool) = .init(false),
    between_bursts: std.atomic.Value(bool) = .init(false),
    parked: std.atomic.Value(usize) = .init(0),
    gaps: usize = 0,
    errors: std.atomic.Value(usize) = .init(0),

    fn publish(ch: *Churn, item: Item) void {
        ch.mu.lockUncancelable(io);
        defer ch.mu.unlock(io);
        ch.ring[ch.num % ch.ring.len] = item;
        ch.num += 1;
    }

    fn pick(ch: *Churn, random: std.Random) Item {
        ch.mu.lockUncancelable(io);
        defer ch.mu.unlock(io);
        const age = random.uintLessThan(usize, @min(ch.num, ch.ring.len));
        return ch.ring[(ch.num - 1 - age) % ch.ring.len];
    }

    fn reader(ch: *Churn, index: usize, times: *ReaderTimes) void {
        var random = std.Random.DefaultPrng.init(index);
        while (!ch.stopped.load(.acquire)) {
            if (ch.between_bursts.load(.acquire)) {
                _ = ch.parked.fetchAdd(1, .acq_rel);
                while (ch.between_bursts.load(.acquire)) std.Io.sleep(io, .fromMicroseconds(50), .awake) catch {};
                _ = ch.parked.fetchSub(1, .acq_rel);
                continue;
            }
            const item = ch.pick(random.random());
            const ids = idsFor(item.seed, item.blocks) catch {
                _ = ch.errors.fetchAdd(1, .monotonic);
                break;
            };
            defer gpa.free(ids);
            startSample();
            const hit = ch.w.store.?.lookup(.{ .keyed = ids, .max_at = @intCast(ids.len) });
            endSample(&times.query);
            if (hit == null) continue;
            const elapsed_ns = ch.w.restore(item, null, times) catch |err| switch (err) {
                error.Missing, error.NoSlot, error.TooMany => continue,
                else => {
                    _ = ch.errors.fetchAdd(1, .monotonic);
                    break;
                },
            };
            times.read.add(elapsed_ns);
        }
    }

    // Give the idle-only worker a chance to start. Resume the next burst
    // without waiting for compaction, so any interference is measured.
    // Use the same gaps for both engines and the compaction ablation.
    fn gap(ch: *Churn) !void {
        ch.between_bursts.store(true, .release);
        defer ch.between_bursts.store(false, .release);
        const deadline = now() + timeout;
        while (ch.parked.load(.acquire) != ch.w.o.readers) {
            if (ch.errors.load(.acquire) != 0 or now() >= deadline) return error.ReaderFailed;
            std.Io.sleep(io, .fromMicroseconds(50), .awake) catch {};
        }
        try ch.w.sync();
        if (ch.w.store.?.chunk) |chunk| {
            if (chunk.compactor) |compactor| compactor.nudge();
        }
        sleepMs(1);
        ch.gaps += 1;
    }

    fn run(ch: *Churn, writers: *WriterTimes, readers: []ReaderTimes, n: usize) !void {
        const w = ch.w;
        var threads: [128]std.Thread = undefined;
        var spawned: usize = 0;
        defer {
            ch.stopped.store(true, .release);
            for (threads[0..spawned]) |t| t.join();
        }
        for (readers, 0..) |*r, i| {
            threads[i] = try std.Thread.spawn(.{}, reader, .{ ch, i, r });
            spawned += 1;
        }
        const end = now() + w.o.duration_s * std.time.ns_per_s;
        const initial = ch.num;
        const turns = @min(4, n);
        while (now() < end) {
            // Grow a conversation over successive keeps. The common seed
            // reproduces the same lineage, token ids and bytes for every
            // prefix block. Start a new conversation after the full turn.
            const i = ch.num - initial;
            const seed = initial + 1 + i / turns;
            const blocks = @divCeil(n * (1 + i % turns), turns);
            const item = w.write(seed, blocks, writers) catch |err| switch (err) {
                // All candidates may be pinned temporarily.
                error.NoSpace => {
                    sleepMs(1);
                    continue;
                },
                else => return err,
            };
            ch.publish(item);
            if (i % 8 == 7) try ch.gap();
        }
    }
};

fn churn(w: *Workload) !void {
    const o = w.o;
    const cost = if (w.store.?.chunk) |ch| ch.ce.blocks.stride else o.block_bytes + 4 * grid + 80;
    const small = if (w.store.?.chunk) |ch| ch.ce.small.stride else o.small_bytes + 1024;
    const per = w.cfg.cap_bytes / (o.readers + 2);
    if (per < small + cost) return error.UndersizedCapacity;
    const n = @min(88, (per - small) / cost);
    var ch: Churn = .{ .w = w };
    // Fill to the cap before sampling, so evacuation is on the measured path.
    const target = w.cfg.cap_bytes / (n * cost + small);
    for (0..target) |i| ch.publish(try w.write(i + 1, n, null));
    try w.sync();
    var writers: WriterTimes = .{};
    defer writers.deinit();
    const readers = try gpa.alloc(ReaderTimes, o.readers);
    defer gpa.free(readers);
    @memset(readers, .{});
    defer for (readers) |*t| t.deinit();
    const start_rss = try rss();
    // The writer is idle across installation and removal of the sample sink.
    evictions = &writers.eviction;
    defer {
        w.close();
        evictions = null;
    }
    const staged_before = w.store.?.counts().staged_blocks;
    try ch.run(&writers, readers, n);
    try w.sync();
    var aggregate: ReaderTimes = .{};
    defer aggregate.deinit();
    for (readers) |r| {
        try aggregate.query.list.appendSlice(gpa, r.query.list.items);
        try aggregate.begin.list.appendSlice(gpa, r.begin.list.items);
        try aggregate.read.list.appendSlice(gpa, r.read.list.items);
    }
    const stats = w.store.?.chunkStats();
    const counters = w.store.?.counts();
    const staged = counters.staged_blocks - staged_before;
    const errors = ch.errors.load(.acquire) + counters.write_failed + stats.chunk_compact_errors;
    if (staged > writers.logical_blocks or (n > 1 and writers.commit.list.items.len > 1 and staged == writers.logical_blocks)) return error.NoPrefixReuse;
    if (errors != 0 or writers.commit.list.items.len == 0 or writers.eviction.list.items.len == 0 or aggregate.read.list.items.len == 0) return error.ChurnFailed;
    try emit(.{
        .mode = "steady-churn",
        .engine = o.engine,
        .readers = o.readers,
        .blocks_per_point = n,
        .turns_per_conversation = @min(4, n),
        .short_turn_blocks = @divCeil(n, @min(4, n)),
        .staged_blocks = staged,
        .reused_blocks = writers.logical_blocks - staged,
        .bursts_completed = ch.gaps,
        .keep_wall_ms = writers.keep_wall.summary(),
        .lock_hold_ms = .{ .keep = writers.keep.summary(), .query = aggregate.query.summary(), .beginRead = aggregate.begin.summary() },
        .write_commit_ms = writers.commit.summary(),
        .eviction_ms = writers.eviction.summary(),
        .read_ms = aggregate.read.summary(),
        .vm_rss_start_kib = start_rss,
        .vm_rss_end_kib = try rss(),
        .compact_groups = stats.chunk_compact_groups,
        .compact_moved = stats.chunk_compact_moved,
        .compact_reclaimed_bytes = stats.chunk_compact_reclaimed_bytes,
        .errors = errors,
    });
}
// Simulated process loss: stop the workers and close descriptors, bypassing
// Store's clean checkpoint. Never leave a worker running across a reopen.
fn abrupt(w: *Workload) void {
    const s = w.store.?;
    s.mutex.lockUncancelable(io);
    s.crashed = true;
    s.mutex.unlock(io);
    w.close();
    w.crash_step = null;
}

fn inventory(w: *Workload, expected: usize) !void {
    const s = w.store.?;
    const counters = s.counts();
    if (counters.points != expected) return error.LostPoint;
    const ch = s.chunk orelse return;
    const ce = ch.ce;
    ce.mu.lockUncancelable(io);
    defer ce.mu.unlock(io);
    if (ce.blocks.pool.occupied != counters.blocks or ce.small.pool.occupied != expected or
        ce.live_chunks != counters.blocks or ce.tickets.count() != 0) return error.ExtentLeak;
    for ([_]*spill.chunk_slab.Slab{ &ce.blocks, &ce.small }) |slab| {
        var occupied: u64 = 0;
        for (slab.pool.groups, 0..) |group, g| {
            var count: usize = 0;
            for (group.map.bits, 0..) |bits, word| {
                count += @popCount(bits);
                var remaining = bits;
                while (remaining != 0) : (remaining &= remaining - 1) {
                    const slot: u32 = @intCast(g * 256 + word * 64 + @ctz(remaining));
                    if (slot >= slab.pool.capacity or !slab.states.isAlive(slot) or slab.states.refCount(slot) != 0) return error.LeakedPin;
                    if (slab == &ce.blocks) {
                        const id = ce.slot_to_chunk[slot];
                        if (id >= ce.chunks.items.len or ce.chunks.items[id].pos.index() != slot) return error.OverlappingExtent;
                    }
                }
            }
            if (count != group.map.used or count > slab.pool.limit(@intCast(g))) return error.BadBitmap;
            occupied += count;
        }
        if (occupied != slab.pool.occupied) return error.BadBitmap;
    }
}

fn openNamed(dir: c.fd_t, digest: Digest, suffix: []const u8) !c.fd_t {
    var buf: [96]u8 = undefined;
    const name = try std.fmt.bufPrintSentinel(&buf, "{s}{s}", .{ fmt.hex(&digest), suffix }, 0);
    const fd = c.openat(dir, name, .{ .ACCMODE = .RDWR, .CLOEXEC = true, .NOFOLLOW = true });
    if (fd < 0) return error.Missing;
    return fd;
}

fn flip(fd: c.fd_t, offset: u64, n: usize) !void {
    var buf: [8]u8 = undefined;
    if (c.pread(fd, &buf, n, @intCast(offset)) != n) return error.ReadFailed;
    for (buf[0..n]) |*b| b.* ^= if (n == 1) @as(u8, 1) else 0xff;
    try fs.pwriteAll(&.{}, fd, buf[0..n], offset);
}

fn cutSweep(w: *Workload, cuts: usize) !void {
    const good = try w.write(1, 1, null);
    try w.sync();
    w.close();
    w.cfg.chunk_compact = false;
    try w.open();
    for (0..cuts) |i| {
        const s = w.store.?;
        const offset = if (s.chunk) |ch| ch.ce.wal.bytes else 0;
        const torn = try w.write(i + 2, 1, null);
        try w.sync();
        const fd = if (s.chunk) |ch| c.dup(ch.ce.wal.fd) else try openNamed(s.points_fd, torn.key, ".man");
        if (fd < 0) return error.OpenFailed;
        defer _ = c.close(fd);
        const size = (try fs.statFd(fd)).size - offset;
        if (size < 32) return error.BadRecord;
        abrupt(w);
        // Truncate throughout the header, payload and seal. Interleave
        // intact-size records with single-bit and eight-byte burst damage.
        const cut = (i * 193) % size;
        switch (i % 10) {
            0 => try flip(fd, offset + cut, 1),
            1 => try flip(fd, offset + cut % (size - 7), 8),
            2 => try spill.chunk_slab.truncate(fd, offset + i % 24),
            3 => try spill.chunk_slab.truncate(fd, offset + size - 1 - (i / 10) % 4),
            else => try spill.chunk_slab.truncate(fd, offset + cut),
        }
        try w.open();
        if (w.store.?.presence(torn.key) or !w.store.?.presence(good.key)) return error.BadPrefix;
        try inventory(w, 1);
    }
    try w.check(good);
    try w.sync();
    // Both payloads must be synced before there can be a visible record.
    // Missing a sync entirely is itself a failure (MissedCut).
    for ([_]fs.Step{ .written, .synced, .synced }, 0..) |step, i| {
        w.crash_step = step;
        w.crash_name = if (w.o.engine == .chunk)
            (if (i == 2) "small.slab" else "blocks.slab")
        else
            (if (i == 2) ".st" else ".blk");
        if (w.write(cuts + 10, 1, null)) |_| return error.MissedCut else |err| if (err != error.Crashed) return err;
        abrupt(w);
        try w.open();
        try inventory(w, 1);
        try w.check(good);
        try w.sync();
    }
    if (w.o.engine == .chunk) {
        for ([_]fs.Step{ .written, .renamed }) |step| {
            w.crash_step = step;
            w.crash_name = if (step == .written) "meta.ckpt.tmp" else "meta.ckpt";
            if (w.store.?.chunk.?.ce.checkpoint()) |_| return error.MissedCut else |err| if (err != error.Crashed) return err;
            abrupt(w);
            try w.open();
            try inventory(w, 1);
            try w.check(good);
            try w.sync();
        }
    }
    // Damage actual payload sectors, independently of metadata validation.
    const s = w.store.?;
    const name = s.points.get(good.key).?.blocks[0].name;
    const fd = if (s.chunk) |ch| c.dup(ch.ce.blocks.normal_fd) else try openNamed(s.blocks_fd, name, ".blk");
    if (fd < 0) return error.OpenFailed;
    defer _ = c.close(fd);
    const off = if (s.chunk) |ch| blk: {
        const ext = ch.ce.pinBlock(name) orelse return error.Missing;
        defer ch.ce.unpin(ext.pos);
        break :blk ext.offset;
    } else 0;
    for ([_]usize{ 1, 8 }) |n| {
        try flip(fd, off, n);
        if (w.check(good)) |_| return error.SilentCorruption else |err| if (err != error.ReadFailed) return err;
        try flip(fd, off, n);
    }
    if (s.counts().crc_errors != 2) return error.MissingCrcFailure;
    s.forget(good.key, &.{}, &.{});
    try w.sync();
    w.close();
    try w.open();
    try inventory(w, 0);
}

// A barrier keeps all eight readers pinned on precisely the name being
// evicted. Linux open descriptors serve as the legacy inode pins.
const Race = struct {
    w: *Workload,
    name: Digest = undefined,
    seed: u64 = 0,
    generation: std.atomic.Value(usize) = .init(0),
    pinned: std.atomic.Value(usize) = .init(0),
    finished: std.atomic.Value(usize) = .init(0),
    failed: std.atomic.Value(bool) = .init(false),
    stop: std.atomic.Value(bool) = .init(false),

    fn readOne(r: *Race, id: usize, buf: fs.Buffer, expected: []u8) !void {
        const s = r.w.store.?;
        const seed = r.seed;
        const name = r.name;
        const stall: u64 = 5 + (id * 2 + r.generation.load(.acquire)) % 16;
        if (s.chunk) |ch| {
            const pin = ch.ce.pinBlock(name) orelse return error.Missing;
            defer ch.ce.unpin(pin.pos);
            _ = r.pinned.fetchAdd(1, .acq_rel);
            sleepMs(@intCast(stall));
            try ch.ce.readPinned(pin, buf);
        } else {
            const fd = try openNamed(s.blocks_fd, name, ".blk");
            defer _ = c.close(fd);
            _ = r.pinned.fetchAdd(1, .acq_rel);
            sleepMs(@intCast(stall));
            if (c.pread(fd, buf.ptr, expected.len, 0) != expected.len) return error.ReadFailed;
        }
        fill(expected, seed, 0, false);
        if (!equal(u8, &fmt.sha256(expected), &fmt.sha256(buf[0..expected.len]))) return error.PinnedMismatch;
    }

    fn worker(r: *Race, id: usize) void {
        const buf = gpa.alignedAlloc(u8, .fromByteUnits(4096), r.w.store.?.block_slot) catch {
            r.failed.store(true, .release);
            return;
        };
        defer gpa.free(buf);
        const expected = gpa.alloc(u8, r.w.o.block_bytes) catch {
            r.failed.store(true, .release);
            return;
        };
        defer gpa.free(expected);
        var last: usize = 0;
        while (!r.stop.load(.acquire)) {
            const gen = r.generation.load(.acquire);
            if (gen == last) {
                std.Io.sleep(io, .fromMicroseconds(100), .awake) catch {};
                continue;
            }
            last = gen;
            r.readOne(id, buf, expected) catch {
                r.failed.store(true, .release);
                return;
            };
            _ = r.finished.fetchAdd(1, .acq_rel);
        }
    }

    fn wait(r: *Race, counter: *std.atomic.Value(usize)) !void {
        const deadline = now() + timeout;
        while (counter.load(.acquire) != 8) {
            if (r.failed.load(.acquire)) return error.ReaderFailed;
            if (now() >= deadline) return error.BarrierTimeout;
            std.Io.sleep(io, .fromMicroseconds(50), .awake) catch {};
        }
    }

    fn run(r: *Race) !usize {
        var threads: [8]std.Thread = undefined;
        var started: usize = 0;
        defer {
            r.stop.store(true, .release);
            for (threads[0..started]) |t| t.join();
        }
        for (&threads, 0..) |*t, i| {
            t.* = try std.Thread.spawn(.{}, worker, .{ r, i });
            started += 1;
        }
        const s = r.w.store.?;
        var item = try r.w.write(50000000, 1, null);
        const end = now() + r.w.o.race_s * std.time.ns_per_s;
        var rounds: usize = 0;
        while (rounds == 0 or now() < end) {
            r.name = s.points.get(item.key).?.blocks[0].name;
            r.seed = item.seed;
            r.finished.store(0, .release);
            r.pinned.store(0, .release);
            rounds += 1;
            r.generation.store(rounds, .release);
            try r.wait(&r.pinned);
            s.forget(item.key, &.{}, &.{});
            try r.w.sync();
            item = try r.w.write(item.seed + 1, 1, null);
            try r.wait(&r.finished);
        }
        s.forget(item.key, &.{}, &.{});
        try r.w.sync();
        return rounds * 8;
    }
};

fn torture(w: *Workload) !void {
    const o = w.o;
    const cuts = @max(o.cuts, 200);
    try cutSweep(w, cuts);

    // Keep the worker off until every group has exactly its odd slots free.
    const items = try gpa.alloc(Item, o.frag_groups * 256);
    defer gpa.free(items);
    for (items, 0..) |*item, i| item.* = try w.write(i + 1000000, 1, null);
    try w.sync();
    try inventory(w, items.len);
    for (items, 0..) |item, i| {
        if (i % 2 == 1) w.store.?.forget(item.key, &.{}, &.{});
    }
    try w.sync();
    try inventory(w, items.len / 2);
    var move_cuts: usize = 0;
    if (w.store.?.chunk) |ch| {
        for (ch.ce.blocks.pool.groups[0..o.frag_groups]) |group| {
            if (group.map.used != 128) return error.NotFragmented;
        }
        // Lose the process during the physical copy and again during WAL
        // publication. Either location may win, but only one may remain live.
        if (o.compact and o.frag_groups >= 2) {
            const scratch = try gpa.alignedAlloc(u8, .fromByteUnits(4096), ch.ce.blocks.stride);
            defer gpa.free(scratch);
            for ([_][]const u8{ "blocks.slab", "meta.wal" }) |name| {
                w.crash_step = .written;
                w.crash_name = name;
                const ce = w.store.?.chunk.?.ce;
                if (ce.compactOneGroup(scratch)) |_| return error.MissedCut else |err| if (err != error.Crashed) return err;
                abrupt(w);
                try w.open();
                try inventory(w, items.len / 2);
                move_cuts += 1;
            }
        }
    }
    w.close();
    w.cfg.chunk_compact = o.compact;
    try w.open();
    const s = w.store.?;
    if (s.chunk) |ch| {
        if (ch.compactor) |worker| {
            worker.nudge();
            if (o.frag_groups >= 2) {
                const end = now() + timeout;
                while (worker.stats().reclaimed_bytes == 0) {
                    if (worker.stats().errors != 0 or now() >= end) return error.NoCompaction;
                    sleepMs(5);
                }
            }
        }
    }
    for (items, 0..) |item, i| {
        if (i % 2 == 0) try w.check(item);
    }
    // Real multi-block allocations must fit the holes without eviction.
    for ([_]usize{ 16, 88, 176 }) |n| {
        if (n > items.len / 2) continue;
        const multi = try w.write(40000000 + n, n, null);
        try w.check(multi);
        try w.sync();
        if (s.counts().points != items.len / 2 + 1) return error.UnexpectedEviction;
        s.forget(multi.key, &.{}, &.{});
        try w.sync();
    }
    var race: Race = .{ .w = w };
    const pinned = try race.run();
    for (items, 0..) |item, i| {
        if (i % 2 == 0) {
            try w.check(item);
            s.forget(item.key, &.{}, &.{});
        }
    }
    try w.sync();
    const stats = s.chunkStats();
    if (stats.chunk_compact_errors != 0 or s.counts().crc_errors != 0) return error.CompactionFailed;
    w.close();
    w.cfg.chunk_compact = false;
    try w.open();
    try inventory(w, 0);

    // Interrupt a live publication at both sides of the visibility boundary.
    // No early visibility before WAL publication or manifest rename. The
    // post-sync/rename candidate must survive a process loss byte-for-byte.
    const anchor = try w.write(80000000, 1, null);
    for (0..o.reboots) |i| {
        try w.sync();
        const seed = i + 81000000;
        const ids = try idsFor(seed, 1);
        defer gpa.free(ids);
        const item: Item = .{ .key = fmt.pointKey(ids, grid, &.{}), .seed = seed, .blocks = 1 };
        w.crash_step = if (i % 2 == 0) .written else if (o.engine == .chunk) .synced else .renamed;
        w.crash_name = if (o.engine == .chunk) (if (i % 2 == 0) "small.slab" else "meta.wal") else ".man";
        if (w.write(seed, 1, null)) |_| return error.MissedCut else |err| if (err != error.Crashed) return err;
        abrupt(w);
        try w.open();
        const visible = w.store.?.presence(item.key);
        if (visible != (i % 2 == 1)) return error.BadVisibility;
        try inventory(w, if (visible) 2 else 1);
        try w.check(anchor);
        if (visible) {
            try w.check(item);
            w.store.?.forget(item.key, &.{}, &.{});
        }
    }
    w.store.?.forget(anchor.key, &.{}, &.{});
    try w.sync();
    try inventory(w, 0);
    try emit(.{
        .mode = "torture",
        .engine = o.engine,
        .ok = true,
        .cuts_passed = cuts,
        .compaction_cuts_passed = move_cuts,
        .payload_corruptions_detected = 2,
        .frag_groups = o.frag_groups,
        .survivors_verified = items.len / 2,
        .compact_groups = stats.chunk_compact_groups,
        .compact_moved = stats.chunk_compact_moved,
        .compact_reclaimed_bytes = stats.chunk_compact_reclaimed_bytes,
        .race_readers = 8,
        .pinned_reads = pinned,
        .reboots_passed = o.reboots,
        .errors = 0,
    });
}

fn execute(args: []const [:0]const u8) !void {
    if (args.len < 2) return error.MissingCommand;
    const mode = std.meta.stringToEnum(Mode, args[1]) orelse return error.UnknownCommand;
    const o = try Options.parse(args[2..]);
    if (o.sparse and mode != .@"boot-scan") return error.BadOptions;
    if (setenv("TF_DS_SPILL_TRIE", if (o.trie) "1" else "0", 1) != 0) return error.SetEnv;
    var lengths: std.ArrayList(usize) = .empty;
    defer lengths.deinit(gpa);
    var fields = std.mem.splitScalar(u8, o.lengths, ',');
    var sweep: usize = 0;
    while (fields.next()) |field| {
        const len = try std.fmt.parseInt(u32, field, 10);
        if (len == 0 or len > (1 << 26) / grid) return error.BadLength;
        try lengths.append(gpa, len);
        sweep = try std.math.add(usize, sweep, @as(usize, len) * o.block_bytes + o.small_bytes);
    }
    const stride = try std.math.ceilPowerOfTwo(u64, @max(4096, o.block_bytes));
    const small = std.mem.alignForward(u64, @max(1, o.small_bytes), 4096);
    const cap = if (mode == .@"steady-churn") o.cap_mib * mib else if (o.cap_gib != 0)
        @as(u64, @intFromFloat(o.cap_gib * gib))
    else switch (mode) {
        .@"boot-scan" => o.blocks * (stride + 4096) + o.points * (small + 4096),
        .@"cold-restore" => (o.working_mib * mib + sweep) * 3,
        .torture => (o.frag_groups * 256 + 32) * (stride + small + 4096),
        else => unreachable,
    };
    if (cap == 0 or cap >= 1 << 63 or (mode == .@"boot-scan" and @divCeil(o.blocks, o.points) > (1 << 26) / grid)) return error.BadCapacity;

    try std.Io.Dir.cwd().createDirPath(io, o.dir);
    const parent = try fs.openDir(o.dir);
    defer _ = c.close(parent);
    var nb: [96]u8 = undefined;
    const sub = try std.fmt.bufPrintSentinel(&nb, "tf-chunk-bench-{d}-{d}", .{ c.getpid(), now() }, 0);
    if (c.mkdirat(parent, sub, 0o700) != 0) return error.CreateScratch;
    defer fs.removeTree(gpa, parent, sub);
    var path: [4096]u8 = undefined;
    const root = try std.fmt.bufPrintSentinel(&path, "{s}/{s}", .{ o.dir, sub }, 0);
    const w = try Workload.init(o, mode, root, cap);
    defer w.deinit();
    switch (mode) {
        .@"boot-scan" => try boot(w),
        .@"cold-restore" => try cold(w, lengths.items),
        .@"steady-churn" => try churn(w),
        .torture => try torture(w),
    }
}

pub fn main(init: std.process.Init) !u8 {
    io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    execute(args) catch |err| {
        try emit(.{ .ok = false, .failure = @errorName(err) });
        return 1;
    };
    return 0;
}
