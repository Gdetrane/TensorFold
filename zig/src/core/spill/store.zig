//! Port of wojo's GLM 0088 (PR #78) and 0110 (PR #124; BadAd84's block layout, lineage, write-at-keep staging ring,
//! release and fsync order; eviction by conversation for issue #122, reported by xiepengqi) spill tier: the native,
//! family-neutral, GPU-free spill v2 store of one rank.
//!
//! A kept prompt state is its rows, in blocks of `limits.block_tokens` tokens of the family's packed per-rank planes,
//! plus named small-state sections. The family packs and unpacks bytes on its CUDA stream; this store never touches
//! the device, never allocates staging and issues no CUDA call. It hands the engine thread aligned host slots out of
//! the caller's staging buffers, takes them back when the engine says the device copy into or out of them is done,
//! and does the disk work on its own threads:
//!
//! - writes (`keep` at an eligible keep, `stage` between rounds, `staged`/`captured` once the engine's events
//!   complete): each missing block under a unique temporary name, its CRC-32 and SHA-256 computed, fsynced, renamed
//!   (or hard-linked to a block with equal bytes), then the point's ids and small state, the directories fsynced, and
//!   the manifest last. `guard` stages or cancels unpublished points before their source rows change.
//! - reads (`lookup`, `beginRead`, `readReady`/`readRelease` between rounds, `readAwait` for a follower's bounded
//!   wait that recycles slots while it waits, `endRead`): reader threads read and check blocks into read slots ahead
//!   of the engine's copies; damage to a block invalidates every name linked to its inode, a missing name only itself.
//! - room: a cap, a free-disk floor and an optional per-conversation quota, made in 0110's order: old turns past
//!   retention on a conversation's active path, abandoned forks, whole conversations by last use, shared prefixes
//!   last. A conversation is the branch below the deepest shared point a state extends, merged with any states that
//!   carry the same 0111 `group`.
//! - recovery at open: temporaries deleted, manifests parsed with fixed bounds, points with any missing or wrongly
//!   sized file dropped, references rebuilt, unreferenced blocks collected. An exclusive lock keeps a second process
//!   from scanning or deleting a live store.
//!
//! Every public function runs on the engine thread unless it says otherwise. Engine-thread calls take the store's
//! lock only briefly and do no file I/O (deletions, touches and metadata rewrites are queued to the writer).
const std = @import("std");
const builtin = @import("builtin");
const c = std.c;
const format = @import("format.zig");
const CrcBackend = @import("crc32.zig").Backend;
const fsio = @import("fsio.zig");
const slots_mod = @import("slots.zig");
const direct_io = @import("../direct_io.zig");
const spill_uring = direct_io.spill_uring;
const mutants = @import("mutants.zig");
const mut = mutants.on;
const backend = @import("chunk_backend.zig");
const aio = @import("chunk_aio.zig");
const Compactor = @import("chunk_compact.zig").Compactor;
const Allocator = std.mem.Allocator;

pub const Digest = format.Digest;
pub const Lineage = format.Lineage;
pub const Media = format.Media;
pub const Slot = slots_mod.Slot;
pub const Staging = slots_mod.Staging;
pub const Hooks = fsio.Hooks;

/// The logical rows a write reads from: the family's extent and its generation. A later occupant of the same base
/// has another generation, so a delayed staging can never attach to it.
pub const Source = struct {
    id: u64,
    generation: u64,

    pub fn eql(a: Source, b: Source) bool {
        return a.id == b.id and a.generation == b.generation;
    }
};

pub const Config = struct {
    /// The spill directory (a local NVMe per rank; never the shared model/Engram mount). Must exist.
    root: [:0]const u8,
    rank: u32,
    /// The agreed compatibility digest (`format.compatDigest` over the common digest every rank exchanged).
    /// rank_wire's startup agreement exchanges the common digest and the ordered per-rank digests and refuses
    /// differing configurations before any spill collective (fingerprint.Agreement.storeCommon); this store only
    /// trusts what it is given.
    compat: Digest,
    /// Written into every manifest; a point of another layout is foreign here (owner_sharded with TF_DS_KV_SHARD).
    owner_layout: format.OwnerLayout = .replicated,
    limits: format.Limits,
    /// Bytes this rank's store may hold.
    cap_bytes: u64,
    /// No write leaves less than this free on the store's file system.
    floor_bytes: u64 = 50 << 30,
    /// A conversation holding more than this fraction of the cap trims its own old turns and forks first (0: off).
    quota: f64 = 0,
    /// Newest states kept on a conversation's active path (0: every turn until room is needed).
    turns: u32 = 4,
    /// Shorter states are not written.
    min_tokens: u32 = 8192,
    /// Bytes of unpublished writes (rows still in device memory, queued staging) past which a keep is refused.
    backlog_bytes: u64 = 16 << 30,
    /// The caller's staging buffers (block slots of `limits.block_bytes`, small slots of `limits.max_small_bytes`).
    staging: Staging,
    readers: u32 = 4,
    uring_reads: bool = false,
    chunk_engine: bool = false,
    chunk_aio: bool = true,
    chunk_compact: bool = true,
    /// Accelerate payload verification on restore only. The stored CRC is unchanged.
    sliced_crc: bool = false,
    /// Accelerate reads and writes using ARM CRC32/PMULL or slicing on other CPUs.
    arm_crc: bool = false,
    /// Restores at once (each holds a restore slot for its small state).
    max_reads: u32 = 4,
    direct: bool = true,
    /// Other compat namespaces kept at open, newest first (a live one, still locked, is never touched).
    keep_builds: u32 = 1,
    hooks: Hooks = .{},
};

pub const SectionSpec = struct { name: []const u8, len: u64 };

/// What `keep` stores.
pub const Keep = struct {
    prefix_tag: u64 = 0,
    /// Canonical key ids of [0, at) (the prompt cache's keyed ids, picture keys included).
    keyed: []const u32,
    /// The raw ids when they differ from `keyed` (pictures), else null.
    raw: ?[]const u32 = null,
    media: []const Media = &.{},
    lineage: Lineage,
    origin: ?format.Origin = null,
    shared: bool = false,
    group: u64 = 0,
    sections: []const SectionSpec,
    /// Bytes of the last block when `keyed.len` is not a whole number of blocks (captured now: a mutable tail).
    tail_bytes: u64 = 0,
    source: Source,
};

pub const JobId = u64;
pub const ReadId = u64;

pub const Queued = struct {
    job: JobId,
    /// The small state's bytes: the caller fills each section at its offset (asynchronously), then `captured`.
    small: []u8,
    sections: []const format.Section,
    /// The tail block's bytes when the point has a tail (filled with the small state, before `captured`).
    tail: ?[]u8 = null,
};

pub const KeepResult = union(enum) {
    queued: Queued,
    /// Stored or on its way already (a shared request made it shared).
    stored,
    short,
    no_space,
    no_staging,
    backlog,
    invalid,
};

/// One block to pack into `dst`: the source's tokens [first, first + tokens), `bytes` long.
pub const StageReq = struct {
    ticket: Ticket,
    source: Source,
    first: u32,
    tokens: u32,
    dst: []u8,
};

pub const Ticket = struct { job: JobId, index: u32, slot: Slot };

pub const WriteFailure = enum { io, no_space, capture, stage, missing_block, crashed, invalid };
pub const CancelReason = enum { guard, source_gone, explicit, shutdown };

pub const Completion = union(enum) {
    published: struct { job: JobId, key: Digest, at: u32 },
    failed: struct { job: JobId, key: Digest, why: WriteFailure },
    cancelled: struct { job: JobId, key: Digest, why: CancelReason },
};

pub const GuardResult = struct { staged: usize = 0, cancelled: usize = 0 };

pub const Query = struct {
    prefix_tag: u64 = 0,
    keyed: []const u32,
    media: []const Media = &.{},
    /// Only points longer than this.
    longer_than: u32 = 0,
    /// The longest usable point (`Lanes.usable`: at < prompt.len, at <= prompt.len - window, ...).
    max_at: u32,
    /// Points on this grid only (0: any).
    grid: u32 = 0,
};

/// A lookup's point: `part` is its lineage's part salt (owner-sharded stores: the part its rows were written from,
/// where a restore must put them back; null in a replicated store).
pub const Hit = struct { key: Digest, at: u32, shared: bool, group: u64, part: ?u32 = null };

pub const ReadyBlock = struct { index: u32, first: u32, tokens: u32, data: []const u8, slot: Slot };

pub const ReadStatus = enum { more, waiting, done, failed };

pub const ReadError = enum { missing, damaged, io, small, cancelled };

pub const ReadDone = struct {
    prefix_tag: u64 = 0,
    key: Digest,
    at: u32,
    shared: bool,
    group: u64,
    has_raw: bool,
    lineage: Lineage, // gpa-owned
    origin: ?format.Origin,
};

pub const SmallView = struct { bytes: []const u8, sections: []const format.Section };

pub const Counters = struct {
    keeps: u64 = 0,
    queued: u64 = 0,
    stored_skips: u64 = 0,
    short: u64 = 0,
    no_space: u64 = 0,
    no_staging: u64 = 0,
    backlog_refused: u64 = 0,
    invalid: u64 = 0,
    committed: u64 = 0,
    write_failed: u64 = 0,
    cancelled: u64 = 0,
    cancelled_guard: u64 = 0,
    cancelled_source: u64 = 0,
    staged_blocks: u64 = 0,
    guard_staged: u64 = 0,
    written_blocks: u64 = 0,
    written_bytes: u64 = 0,
    written_small_bytes: u64 = 0,
    dedup_blocks: u64 = 0,
    dedup_bytes: u64 = 0,
    shared_marked: u64 = 0,
    shared_rewrites: u64 = 0,
    pruned_turns: u64 = 0,
    pruned_forks: u64 = 0,
    pruned_conversations: u64 = 0,
    pruned_shared: u64 = 0,
    trimmed_turns: u64 = 0,
    quota_trims: u64 = 0,
    dropped: u64 = 0,
    disk_lookups: u64 = 0,
    disk_hits: u64 = 0,
    read_deferred: u64 = 0,
    /// Batches with a successful ring CQE, full block CQEs, and the subset using registered buffers.
    uring_batches: u64 = 0,
    uring_blocks: u64 = 0,
    uring_fixed_blocks: u64 = 0,
    loaded: u64 = 0,
    loaded_tokens: u64 = 0,
    loaded_bytes: u64 = 0,
    load_failed: u64 = 0,
    crc_errors: u64 = 0,
    size_errors: u64 = 0,
    missing_errors: u64 = 0,
    recovered_points: u64 = 0,
    recovered_dropped: u64 = 0,
    /// Points recovery could not read for a reason other than damage (an I/O error, EMFILE, a busy file): left on
    /// disk untouched, with every unreferenced block, until the next open.
    recover_deferred: u64 = 0,
    temps_removed: u64 = 0,
    orphans_removed: u64 = 0,
    builds_pruned: u64 = 0,
    direct_refused: u64 = 0,
    // gauges
    points: u64 = 0,
    blocks: u64 = 0,
    stored_bytes: u64 = 0,
    queued_bytes: u64 = 0,
    pending_jobs: u64 = 0,
    reads: u64 = 0,
    staging_bytes: u64 = 0,
    staging_peak_bytes: u64 = 0,
    disk_free_bytes: u64 = 0,
};

const BlockInfo = struct { crc: u32, sha: Digest, ino: u64, bytes: u64 };
const Inode = struct { bytes: u64, names: std.ArrayList(Digest) = .empty };

const Point = struct {
    node: *ChainIndex.Node = undefined,
    terminal: std.DoublyLinkedList.Node = .{},
    prefix_tag: u64 = 0,
    key: Digest,
    at: u32,
    shared: bool,
    group: u64,
    used: i96,
    created_ns: i64,
    has_raw: bool,
    mutable_tail: bool,
    lineage: Lineage,
    origin: ?format.Origin,
    chain: []Digest,
    tail: []u32, // ids after the last whole block
    media: []Media,
    blocks: []format.BlockRef,
    sections: []format.Section,
    ids_bytes: u64,
    ids_crc: u32,
    small_bytes: u64,
    small_crc: u32,
    files: u64 = 0, // bytes of its .ids, .st and .man
    pins: u32 = 0, // restores holding it (freed only once none does)
    removed: bool = false,

    fn deinit(p: *Point, gpa: Allocator) void {
        p.lineage.deinit(gpa);
        gpa.free(p.chain);
        gpa.free(p.tail);
        gpa.free(p.media);
        gpa.free(p.blocks);
        gpa.free(p.sections);
        gpa.destroy(p);
    }

    fn whole(p: *const Point) usize {
        return p.chain.len;
    }
};

const WriteJob = struct {
    id: JobId,
    point: *Point,
    source: Source,
    new: std.ArrayList(u32) = .empty, // block indices this job stages (no tail)
    next: usize = 0,
    tail: ?u32 = null,
    tail_slot: ?Slot = null,
    outstanding: u32 = 0, // staging slots and the writer's pending retain task
    engine: u32 = 0, // of those, slots the engine holds (its copy not yet reported by `staged`)
    small_slot: Slot,
    capture: enum { pending, ok, failed } = .pending,
    state: enum { open, publishing, failed, cancelled } = .open,
    fail: WriteFailure = .io,
    cancel: CancelReason = .explicit,
    size: u64,
    ids: []u8,
    // One ticket per logical block. Zero while another job is staging it.
    pending: []backend.PendingBlock = &.{},
    // Committed names charged at admission, before the writer gets tickets.
    reuse: []bool = &.{},
    listed: bool = true, // in the staging FIFO
    parked: bool = false,
    shared_at_write: bool = false,
};

const ReadJob = struct {
    id: ReadId,
    point: *Point,
    total: u32,
    state: []BState,
    extents: []backend.PinnedExtent = &.{},
    slot: []Slot,
    next_assign: u32 = 0,
    next_hand: u32 = 0,
    small_slot: Slot,
    small: enum { queued, ready, failed } = .queued,
    err: ?ReadError = null,
    bad: std.ArrayList(Digest) = .empty,
    lost: std.ArrayList(Digest) = .empty,
    disk: u32 = 0, // tasks queued or running on readers
    held: u32 = 0, // read slots it holds (reading, read, or handed and not released)
    ended: bool = false,
    t0: i96,

    const BState = enum(u8) { idle, reading, ready, handed, failed };
};

const Task = union(enum) {
    block: struct { job: *WriteJob, index: u32, slot: Slot },
    point: *WriteJob,
    shared: Digest,
    touch: struct { key: Digest, ns: i96 },
    unlink_block: struct { name: Digest, bytes: u64 },
    unlink_point: struct { key: Digest, bytes: u64 },
    sync: u64,
    retain_job: *WriteJob,
    abort_damaged: Digest,
    abort_blocks: []backend.PendingBlock,
};

const RTask = struct { job: *ReadJob, index: ?u32, slot: Slot };

// Full blocks and partial tails use different edges. A tail can only be
// compared to another tail after exactly the same number of whole blocks.
// Parent links between trie nodes implicitly adopt every descendant when a
// previously missing intermediate checkpoint becomes resident.
const ChainIndex = struct {
    const Label = union(enum) { tag: u64, block: Digest, token: u32 };
    const Edge = struct { parent: ?*Node, label: Label };
    const Node = struct {
        edge: Edge,
        blocks: usize = 0,
        tails: usize = 0,
        ends: std.DoublyLinkedList = .{},

        fn first(n: *Node, s: *Store) ?*Point {
            var it = n.ends.first;
            var best: ?*Point = null;
            while (it) |p| : (it = p.next) {
                const q: *Point = @alignCast(@fieldParentPtr("terminal", p));
                if (best == null or s.earlier(q, best.?)) best = q;
            }
            return best;
        }
    };
    edges: std.AutoHashMapUnmanaged(Edge, *Node) = .empty,
    // Equal token chains with different full media IDs can have two parents
    // of equal length. Preserve historical choices across removal and rehash.
    explicit: bool = false,
    generation: u64 = 0,

    fn deinit(t: *ChainIndex, a: Allocator) void {
        var it = t.edges.valueIterator();
        while (it.next()) |p| a.destroy(p.*);
        t.edges.deinit(a);
    }

    fn child(t: *const ChainIndex, parent: ?*Node, label: Label) ?*Node {
        return t.edges.get(.{ .parent = parent, .label = label });
    }

    fn ensure(t: *ChainIndex, a: Allocator, parent: ?*Node, label: Label) !*Node {
        const edge: Edge = .{ .parent = parent, .label = label };
        if (t.edges.get(edge)) |n| return n;
        const n = try a.create(Node);
        errdefer a.destroy(n);
        n.* = .{ .edge = edge };
        try t.edges.putNoClobber(a, edge, n);
        if (parent) |up| {
            if (label == .block) up.blocks += 1 else up.tails += 1;
        }
        return n;
    }

    fn prune(t: *ChainIndex, a: Allocator, leaf: *Node) void {
        var up: ?*Node = leaf;
        while (up) |n| {
            if (n.blocks != 0 or n.tails != 0 or n.ends.first != null) break;
            up = n.edge.parent;
            if (up) |p| {
                if (n.edge.label == .block) p.blocks -= 1 else p.tails -= 1;
            }
            _ = t.edges.remove(n.edge);
            a.destroy(n);
        }
    }

    fn link(t: *ChainIndex, a: Allocator, p: *Point) !void {
        var n = try t.ensure(a, null, .{ .tag = p.prefix_tag });
        errdefer t.prune(a, n);
        for (p.chain) |d| n = try t.ensure(a, n, .{ .block = d });
        for (p.tail) |id| n = try t.ensure(a, n, .{ .token = id });
        if (n.ends.first != null) t.explicit = true;
        n.ends.append(&p.terminal);
        p.node = n;
        t.generation +%= 1;
    }

    fn unlink(t: *ChainIndex, a: Allocator, p: *Point) void {
        p.node.ends.remove(&p.terminal);
        t.prune(a, p.node);
        t.generation +%= 1;
    }

    fn parentOf(t: *const ChainIndex, s: *Store, p: *const Point) ?Digest {
        var n = t.child(null, .{ .tag = p.prefix_tag }) orelse return null;
        var best: ?Digest = null;
        for (p.chain) |d| {
            if (n.first(s)) |q| best = q.key;
            n = t.child(n, .{ .block = d }) orelse return best;
        }
        for (p.tail) |id| {
            if (n.first(s)) |q| best = q.key;
            n = t.child(n, .{ .token = id }) orelse return best;
        }
        return best;
    }

    fn candidate(t: *const ChainIndex, s: *Store, q: Query, node: *Node, whole: usize, limit: usize) ?Hit {
        var n = node;
        if (n.tails != 0) {
            for (q.keyed[whole..@min(limit, whole + s.cfg.limits.block_tokens - 1)]) |id| {
                n = t.child(n, .{ .token = id }) orelse break;
                if (n.tails == 0) break;
            }
        }
        while (true) {
            var best: ?*Point = null;
            var it = n.ends.first;
            while (it) |p| : (it = p.next) {
                const x: *Point = @alignCast(@fieldParentPtr("terminal", p));
                if (!Store.eligible(x, q) or !Store.mediaMatch(x, q.media) or !s.complete_(x)) continue;
                if (best == null or x.used > best.?.used or (x.used == best.?.used and s.earlier(x, best.?))) best = x;
            }
            if (best) |x| return .{ .key = x.key, .at = x.at, .shared = x.shared, .group = x.group, .part = x.lineage.part };
            if (n == node) return null;
            n = n.edge.parent.?;
        }
    }
};

pub const ChunkStats = struct {
    chunk_aio_active: bool = false,
    chunk_aio_batches: u64 = 0,
    chunk_aio_ops: u64 = 0,
    chunk_pread_fallback_ops: u64 = 0,
    chunk_compact_groups: u64 = 0,
    chunk_compact_moved: u64 = 0,
    chunk_compact_reclaimed_bytes: u64 = 0,
    chunk_compact_errors: u64 = 0,
};

const ChunkStore = struct {
    const Block = struct { sha: Digest, crc: u32, bytes: u64, refs: u32 };

    ce: *backend.Backend,
    // Exactly the names in Store.points, under Store.mutex. The backend may
    // still have old names awaiting deletion or uncommitted staging tickets.
    committed: std.AutoHashMapUnmanaged(Digest, Block) = .empty,
    reader: aio.AioReader,
    compactor: ?*Compactor = null,
    stats: ChunkStats = .{},
    // A ticket can keep a damaged physical extent alive after forget has
    // removed every visible point. Only a fresh write can clear its SHA.
    damaged: std.AutoHashMapUnmanaged(Digest, void) = .empty,

    fn publish(ch: *ChunkStore, p: *const Point) void {
        for (p.blocks) |b| {
            const entry = ch.committed.getOrPutAssumeCapacity(b.name);
            if (!entry.found_existing) entry.value_ptr.* = .{ .sha = b.sha, .crc = b.crc, .bytes = b.bytes, .refs = 0 };
            const info = entry.value_ptr;
            std.debug.assert(info.bytes == b.bytes and info.crc == b.crc and std.mem.eql(u8, &info.sha, &b.sha));
            info.refs += 1;
        }
    }

    fn remove(ch: *ChunkStore, name: Digest) void {
        const info = ch.committed.getPtr(name).?;
        info.refs -= 1;
        if (info.refs == 0) _ = ch.committed.remove(name);
    }

    fn damagedBlock(ch: *ChunkStore, p: *const Point) bool {
        if (ch.damaged.count() == 0) return false;
        for (p.blocks) |b| if (ch.damaged.contains(b.sha)) return true;
        return false;
    }
};

pub const Store = struct {
    chunk: ?*ChunkStore = null,
    index: ?ChainIndex = null,
    gpa: Allocator,
    io: std.Io,
    cfg: Config,
    write_crc: CrcBackend,
    read_crc: CrcBackend,
    hooks: Hooks,
    root_fd: c.fd_t = -1,
    top_fd: c.fd_t = -1,
    rank_fd: c.fd_t = -1,
    blocks_fd: c.fd_t = -1,
    points_fd: c.fd_t = -1,
    lock: fsio.Lock = .{ .fd = -1 },
    writer: fsio.Writer = undefined,
    block_slot: usize,
    small_slot: usize,

    mutex: std.Io.Mutex = .init,
    work: std.Io.Condition = .init,
    rwork: std.Io.Condition = .init,
    done: std.Io.Condition = .init,

    points: std.AutoHashMapUnmanaged(Digest, *Point) = .empty,
    have: std.AutoHashMapUnmanaged(Digest, BlockInfo) = .empty,
    content: std.AutoHashMapUnmanaged(Digest, Digest) = .empty,
    inodes: std.AutoHashMapUnmanaged(u64, Inode) = .empty,
    refs: std.AutoHashMapUnmanaged(Digest, u32) = .empty,
    inflight: std.AutoHashMapUnmanaged(Digest, JobId) = .empty,
    parent: std.AutoHashMapUnmanaged(Digest, ?Digest) = .empty,
    reading: std.AutoHashMapUnmanaged(Digest, u32) = .empty,
    waiting: std.AutoHashMapUnmanaged(Digest, *WriteJob) = .empty,
    jobs_by_id: std.AutoHashMapUnmanaged(JobId, *WriteJob) = .empty,
    fifo: std.ArrayList(*WriteJob) = .empty, // jobs with blocks left to stage, oldest first
    parked: std.ArrayList(*WriteJob) = .empty,
    tasks: std.ArrayList(Task) = .empty,
    task_head: usize = 0,
    rtasks: std.ArrayList(RTask) = .empty,
    rtask_head: usize = 0,
    reads: std.ArrayList(*ReadJob) = .empty,
    read_turn: usize = 0,
    completions: std.ArrayList(Completion) = .empty,
    slots: slots_mod.Slots = .{},
    counters: Counters = .{},

    next_id: u64 = 1,
    clock: i96 = 0,
    stored_bytes: u64 = 0,
    queued_bytes: u64 = 0,
    disk_free: u64 = 0,
    pending_free: u64 = 0, // bytes removed from the index whose files the writer has not unlinked yet
    sync_sent: u64 = 0,
    sync_done: u64 = 0,
    busy: u32 = 0, // writer tasks running
    stopping: bool = false,
    crashed: bool = false,
    writer_thread: ?std.Thread = null,
    reader_threads: std.ArrayList(std.Thread) = .empty,

    // -- open / close --------------------------------------------------------------------------------------------
    /// Opens (or makes) this rank's store under `cfg.root` and recovers it; fails with StoreBusy, before scanning or
    /// deleting anything, while another process owns it.
    pub fn open(gpa: Allocator, io: std.Io, cfg: Config) !*Store {
        const l = cfg.limits;
        if (l.block_tokens == 0 or l.block_bytes == 0 or l.max_tokens == 0 or cfg.cap_bytes == 0) return error.BadConfig;
        if (l.foreign_block_bytes > l.block_bytes or (l.foreign_block_bytes != 0 and cfg.owner_layout != .owner_sharded)) return error.BadConfig;
        if (!std.math.isFinite(cfg.quota) or cfg.quota < 0 or cfg.quota > 1) return error.BadConfig;
        const write_crc: CrcBackend = if (cfg.arm_crc) CrcBackend.detect() else .scalar;
        const s = try gpa.create(Store);
        s.* = .{
            .gpa = gpa,
            .io = io,
            .cfg = cfg,
            .write_crc = write_crc,
            .read_crc = if (cfg.sliced_crc and !cfg.arm_crc) .sliced else write_crc,
            .hooks = cfg.hooks,
            .block_slot = std.mem.alignForward(usize, @intCast(l.block_bytes), fsio.alignment),
            .small_slot = std.mem.alignForward(usize, @intCast(@max(l.max_small_bytes, 1)), fsio.alignment),
        };
        if (builtin.link_libc) {
            if (std.c.getenv("TF_DS_SPILL_TRIE")) |v| {
                if (std.mem.eql(u8, std.mem.span(v), "1")) s.index = .{};
            }
        }
        s.writer = fsio.Writer.init(&s.hooks, cfg.direct);
        errdefer s.destroy();
        s.slots = try slots_mod.Slots.init(gpa, cfg.staging, s.block_slot, s.small_slot);
        s.root_fd = try fsio.openDir(cfg.root);
        var nb: [64]u8 = undefined;
        const top = try namespaceName(&nb, cfg.compat);
        try fsio.ensureDirAt(s.root_fd, top);
        s.top_fd = try fsio.openDirAt(s.root_fd, top);
        var rb: [32]u8 = undefined;
        const rank = std.fmt.bufPrintSentinel(&rb, "rank{d}", .{cfg.rank}, 0) catch unreachable;
        try fsio.ensureDirAt(s.top_fd, rank);
        s.rank_fd = try fsio.openDirAt(s.top_fd, rank);
        s.lock = fsio.Lock.take(s.rank_fd) catch |e| if (mut(.owner_lock_ignored) and e == error.Busy) fsio.Lock{ .fd = -1 } else return if (e == error.Busy) error.StoreBusy else e;
        var readers = @max(cfg.readers, 1);
        if (cfg.chunk_engine) {
            try s.openChunk();
            if (s.chunk.?.stats.chunk_aio_active) readers = 1;
            s.pruneBuilds(top, rank);
        } else {
            try fsio.ensureDirAt(s.rank_fd, "blocks");
            try fsio.ensureDirAt(s.rank_fd, "points");
            s.blocks_fd = try fsio.openDirAt(s.rank_fd, "blocks");
            s.points_fd = try fsio.openDirAt(s.rank_fd, "points");
            s.pruneBuilds(top, rank);
            try s.scan();
        }
        s.disk_free = fsio.diskFree(&s.hooks, s.diskFd());
        try s.reader_threads.ensureTotalCapacity(gpa, readers);
        if (s.chunk) |ch| {
            if (cfg.chunk_compact) ch.compactor = try Compactor.start(ch.ce, s, idle);
        }
        s.writer_thread = try std.Thread.spawn(.{}, writerLoop, .{s});
        for (0..readers) |_| {
            const t = std.Thread.spawn(.{}, readerLoop, .{s}) catch |e| {
                s.stopThreads();
                return e;
            };
            s.reader_threads.appendAssumeCapacity(t);
        }
        return s;
    }

    fn diskFd(s: *Store) c.fd_t {
        return if (s.chunk != null) s.rank_fd else s.blocks_fd;
    }

    fn idle(ctx: *anyopaque) bool {
        const s: *Store = @ptrCast(@alignCast(ctx));
        s.lockS();
        defer s.unlockS();
        return !s.stopping and !s.crashed and s.busy == 0 and s.jobs_by_id.count() == 0 and
            s.task_head == s.tasks.items.len and s.reads.items.len == 0;
    }

    fn openChunk(s: *Store) !void {
        const cfg = s.cfg;
        const gpa = s.gpa;
        {
            const ch = try gpa.create(ChunkStore);
            errdefer gpa.destroy(ch);
            const ce = try backend.Backend.open(gpa, s.io, s.rank_fd, .{
                .compat = cfg.compat,
                .limits = cfg.limits,
                .cap_bytes = cfg.cap_bytes,
                .floor_bytes = cfg.floor_bytes,
                .owner_layout = cfg.owner_layout,
                .block_slot = s.block_slot,
                .small_slot = s.small_slot,
                .direct = cfg.direct,
                .crc = s.write_crc,
                .hooks = backend.Hooks.fromFsio(fsio, &s.hooks),
            });
            errdefer ce.closeWithoutCheckpoint();
            ch.* = .{ .ce = ce, .reader = try aio.AioReader.init(gpa, .{
                .depth = std.math.clamp(s.slots.count(.read), 32, aio.max_depth),
                .backend = s.read_crc,
                .use_aio = cfg.chunk_aio,
            }) };
            ch.stats.chunk_aio_active = ch.reader.stats.aio_active;
            s.chunk = ch;
        }
        const ce = s.chunk.?.ce;
        const records = try ce.exportRecoveredPoints(gpa);
        var taken: usize = 0;
        defer {
            for (records[taken..]) |*rec| rec.deinit(gpa);
            gpa.free(records);
        }
        try s.points.ensureTotalCapacity(gpa, @intCast(records.len));
        for (records) |rec| {
            // Transfer the exported copies directly. No .ids, reparsing or rehashing.
            const m = rec.manifest;
            const p = try gpa.create(Point);
            p.* = .{
                .prefix_tag = m.prefix_tag,
                .key = m.key,
                .at = m.at,
                .shared = m.flags.shared,
                .group = m.group,
                .used = rec.used,
                .created_ns = m.created_ns,
                .has_raw = m.flags.has_raw,
                .mutable_tail = m.flags.mutable_tail,
                .lineage = m.lineage,
                .origin = m.origin,
                .chain = @constCast(rec.chain),
                .tail = @constCast(rec.tail),
                .media = @constCast(m.media),
                .blocks = @constCast(m.blocks),
                .sections = @constCast(m.sections),
                .ids_bytes = m.ids_bytes,
                .ids_crc = m.ids_crc,
                .small_bytes = m.small_bytes,
                .small_crc = m.small_crc,
                .files = ce.small.stride,
            };
            s.points.putAssumeCapacityNoClobber(p.key, p);
            taken += 1;
            try s.chunk.?.committed.ensureUnusedCapacity(gpa, @intCast(p.blocks.len));
            s.chunk.?.publish(p);
            for (p.blocks) |b| try s.chargeChunk(b.sha);
        }
        s.stored_bytes = ce.storedBytes();
        s.counters.recovered_points = taken;
        try s.recoverParents();
    }

    fn stopThreads(s: *Store) void {
        s.mutex.lockUncancelable(s.io);
        s.stopping = true;
        s.work.broadcast(s.io);
        s.rwork.broadcast(s.io);
        s.mutex.unlock(s.io);
        if (s.writer_thread) |t| t.join();
        s.writer_thread = null;
        for (s.reader_threads.items) |t| t.join();
        s.reader_threads.clearRetainingCapacity();
    }

    /// Stops the workers (deletions, touches and metadata rewrites already queued still run; unpublished points
    /// stay unpublished and are reported), frees memory and releases the owner lock. Never deletes a published point.
    pub fn close(s: *Store) void {
        s.stopThreads();
        s.destroy();
    }

    fn destroy(s: *Store) void {
        const gpa = s.gpa;
        var jit = s.jobs_by_id.valueIterator();
        if (s.chunk) |ch| {
            if (ch.compactor) |w| w.stop();
        }
        while (jit.next()) |j| {
            freeJob(gpa, j.*, true);
        }
        s.jobs_by_id.deinit(gpa);
        for (s.reads.items) |r| {
            r.point.pins -= 1;
            if (r.point.pins == 0 and r.point.removed) r.point.deinit(gpa);
            s.freeRead(r);
        }
        s.reads.deinit(gpa);
        var pit = s.points.valueIterator();
        while (pit.next()) |p| p.*.deinit(gpa);
        if (s.index) |*t| t.deinit(gpa);
        s.points.deinit(gpa);
        s.have.deinit(gpa);
        s.content.deinit(gpa);
        var iit = s.inodes.valueIterator();
        while (iit.next()) |x| x.names.deinit(gpa);
        s.inodes.deinit(gpa);
        s.refs.deinit(gpa);
        s.inflight.deinit(gpa);
        s.parent.deinit(gpa);
        s.reading.deinit(gpa);
        s.waiting.deinit(gpa);
        s.fifo.deinit(gpa);
        s.parked.deinit(gpa);
        s.tasks.deinit(gpa);
        s.rtasks.deinit(gpa);
        s.completions.deinit(gpa);
        s.reader_threads.deinit(gpa);
        s.slots.deinit(gpa);
        if (s.chunk) |ch| {
            ch.committed.deinit(gpa);
            ch.damaged.deinit(gpa);
            ch.reader.deinit();
            if (s.crashed) ch.ce.closeWithoutCheckpoint() else ch.ce.close();
            gpa.destroy(ch);
        }
        if (s.lock.fd >= 0) s.lock.release();
        for ([_]c.fd_t{ s.points_fd, s.blocks_fd, s.rank_fd, s.top_fd, s.root_fd }) |fd| if (fd >= 0) {
            _ = c.close(fd);
        };
        gpa.destroy(s);
    }

    fn freeJob(gpa: Allocator, j: *WriteJob, with_point: bool) void {
        j.new.deinit(gpa);
        gpa.free(j.ids);
        gpa.free(j.pending);
        gpa.free(j.reuse);
        if (with_point) j.point.deinit(gpa);
        gpa.destroy(j);
    }

    fn freeRead(s: *Store, r: *ReadJob) void {
        const gpa = s.gpa;
        for (r.extents) |ext| s.chunk.?.ce.unpin(ext.pos);
        gpa.free(r.extents);
        gpa.free(r.state);
        gpa.free(r.slot);
        r.bad.deinit(gpa);
        r.lost.deinit(gpa);
        gpa.destroy(r);
    }

    fn namespaceName(buf: []u8, compat: Digest) ![:0]const u8 {
        const h = format.hex(&compat);
        return std.fmt.bufPrintSentinel(buf, "native-spill-{s}", .{h[0..16]}, 0) catch unreachable;
    }

    // Only the standalone benchmark defines these probes. Production builds
    // have no clock reads, observer state or callback on the lock path.
    fn benchEvent(comptime event: []const u8) void {
        const root = @import("root");
        if (@hasDecl(root, "spillBenchEvent")) root.spillBenchEvent(event);
    }

    fn lockS(s: *Store) void {
        s.mutex.lockUncancelable(s.io);
        benchEvent("lock");
    }

    fn unlockS(s: *Store) void {
        benchEvent("unlock");
        s.mutex.unlock(s.io);
    }

    fn now(s: *Store) i96 {
        const t = std.Io.Clock.real.now(s.io).toNanoseconds();
        s.clock = @max(t, s.clock + 1); // strictly increasing: last use orders every point
        return s.clock;
    }

    /// Other builds' namespaces: the newest `keep_builds` stay; of the rest, this rank's directory goes unless a
    /// live process holds its lock. The lock is taken (not probed) and held until the directory is gone, so a process
    /// of that build starting meanwhile fails with StoreBusy instead of losing its store underneath it; one that holds
    /// it already is skipped. Symlinks are unlinked, never followed.
    fn pruneBuilds(s: *Store, mine: []const u8, rank: [:0]const u8) void {
        const gpa = s.gpa;
        var names = fsio.list(gpa, s.root_fd) catch return;
        defer fsio.freeList(gpa, &names);
        const Other = struct { name: [:0]const u8, mtime: i96 };
        var others: std.ArrayList(Other) = .empty;
        defer others.deinit(gpa);
        for (names.items) |n| {
            if (!std.mem.startsWith(u8, n, "native-spill-") or std.mem.eql(u8, n, mine)) continue;
            if (fsio.isSymlinkAt(s.root_fd, n)) { // never ours: the link goes, its target is left alone
                fsio.unlinkAt(s.root_fd, n);
                continue;
            }
            const st = fsio.statAt(s.root_fd, n) catch continue;
            others.append(gpa, .{ .name = n, .mtime = st.mtime_ns }) catch return;
        }
        std.mem.sort(Other, others.items, {}, struct {
            fn newer(_: void, a: Other, b: Other) bool {
                return a.mtime > b.mtime;
            }
        }.newer);
        if (others.items.len <= s.cfg.keep_builds) return;
        for (others.items[s.cfg.keep_builds..]) |o| {
            const dir = fsio.openDirAt(s.root_fd, o.name) catch continue;
            defer _ = c.close(dir);
            if (fsio.isSymlinkAt(dir, rank)) fsio.unlinkAt(dir, rank);
            const sub = fsio.openDirAt(dir, rank) catch {
                _ = c.unlinkat(s.root_fd, o.name, c.AT.REMOVEDIR); // empty once every rank pruned its own
                continue;
            };
            defer _ = c.close(sub);
            var lock = fsio.Lock.take(sub) catch continue; // live (or unlockable): left alone
            defer lock.release();
            fsio.removeTree(gpa, dir, rank); // (its owner.lock goes too, while held)
            s.counters.builds_pruned += 1;
            _ = c.unlinkat(s.root_fd, o.name, c.AT.REMOVEDIR);
        }
    }

    // -- recovery ------------------------------------------------------------------------------------------------
    fn pointName(buf: []u8, key: *const Digest, comptime suffix: []const u8) [:0]const u8 {
        const h = format.hex(key);
        return std.fmt.bufPrintSentinel(buf, "{s}" ++ suffix, .{h}, 0) catch unreachable;
    }

    fn blockName(buf: []u8, name: *const Digest) [:0]const u8 {
        const h = format.hex(name);
        return std.fmt.bufPrintSentinel(buf, "{s}.blk", .{h}, 0) catch unreachable;
    }

    /// Points whose manifest, ids, small state and every block are on disk at the sizes the manifest says; the rest
    /// (a write a crash cut short, a damaged or foreign point) go, and so do blocks no point names. Only damage
    /// deletes: a point that could not be read for another reason (I/O error, EMFILE, a busy file) keeps its files,
    /// and while any did, so does every unreferenced block (it may be that point's); the next open tries again. Out of
    /// memory fails the open with the store untouched.
    fn scan(s: *Store) !void {
        const gpa = s.gpa;
        for ([_]c.fd_t{ s.points_fd, s.blocks_fd }) |dir| {
            var names = try fsio.list(gpa, dir);
            defer fsio.freeList(gpa, &names);
            for (names.items) |n| if (n[0] == '.' and !mut(.scan_keeps_temps)) {
                fsio.unlinkAt(dir, n);
                s.counters.temps_removed += 1;
            };
        }
        var present: std.AutoHashMapUnmanaged(Digest, fsio.Stat) = .empty;
        defer present.deinit(gpa);
        var unsure: std.AutoHashMapUnmanaged(Digest, void) = .empty; // blocks whose stat failed, not as missing
        defer unsure.deinit(gpa);
        var kept: std.AutoHashMapUnmanaged(Digest, void) = .empty; // points left on disk unread
        defer kept.deinit(gpa);
        {
            var names = try fsio.list(gpa, s.blocks_fd);
            defer fsio.freeList(gpa, &names);
            for (names.items) |n| {
                s.scanned(n);
                const d = if (std.mem.endsWith(u8, n, ".blk")) format.parseHex(n[0 .. n.len - 4]) else null;
                if (d == null) {
                    fsio.unlinkAt(s.blocks_fd, n);
                    s.counters.orphans_removed += 1;
                    continue;
                }
                const st = fsio.statAt(s.blocks_fd, n) catch |e| {
                    if (e != error.Missing) try unsure.put(gpa, d.?, {});
                    continue;
                };
                try present.put(gpa, d.?, st);
            }
        }
        var names = try fsio.list(gpa, s.points_fd);
        defer fsio.freeList(gpa, &names);
        for (names.items) |n| {
            s.scanned(n);
            if (!std.mem.endsWith(u8, n, ".man")) continue;
            const key = format.parseHex(n[0 .. n.len - 4]) orelse continue;
            const p = s.recover(key, &present, &unsure) catch |e| switch (e) {
                error.OutOfMemory => return error.OutOfMemory,
                error.Corrupt, error.Foreign, error.Missing, error.TooLarge, error.Short => null,
                else => if (mut(.recover_drops_on_io)) null else {
                    try kept.put(gpa, key, {});
                    s.counters.recover_deferred += 1;
                    continue;
                },
            };
            if (p) |pt| {
                try s.points.put(gpa, key, pt);
                s.counters.recovered_points += 1;
            } else s.counters.recovered_dropped += 1;
        }
        // files of no point, then blocks no point names
        for (names.items) |n| {
            const dot = std.mem.indexOfScalar(u8, n, '.') orelse n.len;
            const key = format.parseHex(n[0..dot]);
            if (key == null or !(s.points.contains(key.?) or kept.contains(key.?))) {
                fsio.unlinkAt(s.points_fd, n);
                s.counters.orphans_removed += 1;
            }
        }
        var pit = s.points.valueIterator();
        while (pit.next()) |pp| {
            const p = pp.*;
            for (p.blocks) |b| {
                if (!s.have.contains(b.name)) try s.addBlock(b.name, b.crc, b.sha, present.get(b.name).?.ino, b.bytes);
            }
            s.stored_bytes += p.files;
            s.ref(p.blocks, 1);
        }
        // blocks no point names (kept while a point was left unread: they may be its)
        if (kept.count() == 0 and unsure.count() == 0) {
            var bit = present.iterator();
            while (bit.next()) |e| {
                if (s.have.contains(e.key_ptr.*)) continue;
                var bb: [80]u8 = undefined;
                fsio.unlinkAt(s.blocks_fd, blockName(&bb, e.key_ptr));
                s.counters.orphans_removed += 1;
            }
        }
        try s.recoverParents();
    }

    fn recoverParents(s: *Store) !void {
        const gpa = s.gpa;
        var pit = s.points.valueIterator();
        if (s.index) |*t| {
            s.clock = 0;
            pit = s.points.valueIterator();
            while (pit.next()) |pp| {
                try t.link(gpa, pp.*);
                s.clock = @max(s.clock, pp.*.used);
            }
            if (t.explicit) try s.materialize(null);
            return;
        }
        // parents, shortest first
        var order: std.ArrayList(*Point) = .empty;
        defer order.deinit(gpa);
        pit = s.points.valueIterator();
        while (pit.next()) |p| try order.append(gpa, p.*);
        std.mem.sort(*Point, order.items, {}, struct {
            fn shorter(_: void, a: *Point, b: *Point) bool {
                return a.at < b.at;
            }
        }.shorter);
        for (order.items) |p| try s.parent.put(gpa, p.key, s.parentOf(p));
        s.clock = 0;
        for (order.items) |p| s.clock = @max(s.clock, p.used);
    }

    /// One name the scan read: counted for a watcher on another thread (Hooks.progress), and the test's hook.
    fn scanned(s: *Store, name: []const u8) void {
        if (s.hooks.progress) |p| _ = p.fetchAdd(1, .monotonic);
        if (s.hooks.scanned) |f| f(s.hooks.ctx, name);
    }

    fn recover(s: *Store, key: Digest, present: *const std.AutoHashMapUnmanaged(Digest, fsio.Stat), unsure: *const std.AutoHashMapUnmanaged(Digest, void)) !*Point {
        const gpa = s.gpa;
        const l = s.cfg.limits;
        var nb: [80]u8 = undefined;
        const raw = try fsio.readSmall(gpa, s.points_fd, pointName(&nb, &key, ".man"), l.maxManifest());
        defer gpa.free(raw);
        var m = try format.Manifest.parseWithCrc(gpa, raw, s.cfg.compat, l, s.write_crc);
        defer {
            gpa.free(m.media);
            gpa.free(m.blocks);
            gpa.free(m.sections);
        }
        var lineage_owned = true;
        defer if (lineage_owned) gpa.free(m.lineage.forks);
        if (!std.mem.eql(u8, &m.key, &key) or m.owner_layout != s.cfg.owner_layout) return error.Corrupt;
        const man_st = try fsio.statAt(s.points_fd, pointName(&nb, &key, ".man"));
        const ids_raw = try fsio.readSmall(gpa, s.points_fd, pointName(&nb, &key, ".ids"), m.ids_bytes);
        defer gpa.free(ids_raw);
        if (ids_raw.len != m.ids_bytes or s.write_crc.checksum(ids_raw) != m.ids_crc) return error.Corrupt;
        const small_st = try fsio.statAt(s.points_fd, pointName(&nb, &key, ".st"));
        if (small_st.size != m.small_bytes) return error.Corrupt;
        const keyed = try gpa.alloc(u32, m.at);
        defer gpa.free(keyed);
        @memcpy(std.mem.sliceAsBytes(keyed), ids_raw[0 .. m.at * 4]);
        const ch = try chainOf(gpa, keyed, l.block_tokens, m.prefix_tag);
        var ch_owned = true;
        defer if (ch_owned) gpa.free(ch);
        if (!std.mem.eql(u8, &format.pointKeyChainedTagged(ch, keyed, l.block_tokens, m.media, m.prefix_tag), &key)) return error.Corrupt;
        if (m.media.len > 0) { // a point with pictures: its keyed and raw ids agree with its media (version 3)
            const raw_ids = try gpa.alloc(u32, m.at);
            defer gpa.free(raw_ids);
            @memcpy(std.mem.sliceAsBytes(raw_ids), ids_raw[m.at * 4 ..][0 .. m.at * 4]);
            if (!format.mediaIds(keyed, raw_ids, m.media)) return error.Corrupt;
        }
        const spans = try gpa.alloc(format.Span, m.blocks.len);
        defer gpa.free(spans);
        format.blockNamesTagged(m.lineage, ch, keyed, l.block_tokens, spans, m.prefix_tag);
        for (m.blocks, spans) |b, sp| {
            if (!std.mem.eql(u8, &b.name, &sp.name)) return error.Corrupt;
            const st = present.get(b.name) orelse return if (unsure.contains(b.name)) error.Io else error.Missing;
            if (st.size != b.bytes and !mut(.recover_no_size_check)) return error.Corrupt;
        }
        const p = try s.makePoint(keyed, ch, m.media, m.lineage, .{
            .prefix_tag = m.prefix_tag,
            .key = key,
            .at = m.at,
            .shared = m.flags.shared,
            .group = m.group,
            .created_ns = m.created_ns,
            .has_raw = m.flags.has_raw,
            .mutable_tail = m.flags.mutable_tail,
            .origin = m.origin,
        });
        lineage_owned = false; // the point owns them now
        ch_owned = false;
        errdefer p.deinit(gpa);
        @memcpy(p.blocks, m.blocks);
        gpa.free(p.sections);
        p.sections = try gpa.dupe(format.Section, m.sections);
        p.ids_bytes = m.ids_bytes;
        p.ids_crc = m.ids_crc;
        p.small_bytes = m.small_bytes;
        p.small_crc = m.small_crc;
        p.used = man_st.mtime_ns;
        p.files = man_st.size + m.ids_bytes + m.small_bytes;
        return p;
    }

    const PointInit = struct {
        prefix_tag: u64 = 0,
        key: Digest,
        at: u32,
        shared: bool,
        group: u64,
        created_ns: i64,
        has_raw: bool,
        mutable_tail: bool,
        origin: ?format.Origin,
    };

    /// `keyed`'s id chain (gpa-owned): the one pass over a state's ids its key and block names derive from.
    fn chainOf(gpa: Allocator, keyed: []const u32, block: u32, prefix_tag: u64) ![]Digest {
        var ch: std.ArrayList(Digest) = .empty;
        errdefer ch.deinit(gpa);
        try format.chainTagged(gpa, keyed, block, &ch, prefix_tag);
        return ch.toOwnedSlice(gpa);
    }

    /// A point for `keyed` (tail, media, block names) with its chain `ch`; on success it owns `ch` and `lineage`'s
    /// forks (on an error the caller still owns both).
    fn makePoint(s: *Store, keyed: []const u32, ch: []Digest, media: []const Media, lineage: Lineage, i: PointInit) !*Point {
        const gpa = s.gpa;
        const block = s.cfg.limits.block_tokens;
        const p = try gpa.create(Point);
        errdefer gpa.destroy(p);
        const whole = ch.len * block;
        const tail = try gpa.dupe(u32, keyed[whole..]);
        errdefer gpa.free(tail);
        const md = try gpa.dupe(Media, media);
        errdefer gpa.free(md);
        const nblocks = std.math.divCeil(usize, keyed.len, block) catch unreachable;
        const spans = try gpa.alloc(format.Span, nblocks);
        defer gpa.free(spans);
        format.blockNamesTagged(lineage, ch, keyed, block, spans, i.prefix_tag);
        const blocks = try gpa.alloc(format.BlockRef, nblocks);
        for (blocks, spans) |*b, sp| b.* = .{ .name = sp.name, .tokens = sp.end - sp.start, .bytes = 0, .crc = 0, .sha = format.zero_digest };
        p.* = .{
            .prefix_tag = i.prefix_tag,
            .key = i.key,
            .at = i.at,
            .shared = i.shared,
            .group = i.group,
            .used = 0,
            .created_ns = i.created_ns,
            .has_raw = i.has_raw,
            .mutable_tail = i.mutable_tail,
            .lineage = lineage,
            .origin = i.origin,
            .chain = ch,
            .tail = tail,
            .media = md,
            .blocks = blocks,
            .sections = &.{},
            .ids_bytes = 0,
            .ids_crc = 0,
            .small_bytes = 0,
            .small_crc = 0,
        };
        return p;
    }

    // -- block and reference bookkeeping (lock held) -------------------------------------------------------------
    // Account physical strides by SHA separately from committed names.
    // Waiting writes protect reused strides before evicting their parents.
    fn chargeChunk(s: *Store, sha: Digest) !void {
        const ref_count = try s.refs.getOrPut(s.gpa, sha);
        if (!ref_count.found_existing) {
            ref_count.value_ptr.* = 0;
            s.stored_bytes += s.chunk.?.ce.blocks.stride;
        }
        ref_count.value_ptr.* += 1;
    }

    fn unchargeChunk(s: *Store, sha: Digest) void {
        const n = s.refs.getPtr(sha).?;
        n.* -= 1;
        if (n.* == 0) {
            _ = s.refs.remove(sha);
            s.stored_bytes -= s.chunk.?.ce.blocks.stride;
        }
    }

    fn addBlock(s: *Store, name: Digest, crc: u32, sha: Digest, ino: u64, bytes: u64) !void {
        const gpa = s.gpa;
        try s.have.put(gpa, name, .{ .crc = crc, .sha = sha, .ino = ino, .bytes = bytes });
        const gop = try s.inodes.getOrPut(gpa, ino);
        if (!gop.found_existing) {
            gop.value_ptr.* = .{ .bytes = bytes };
            s.stored_bytes += bytes;
        }
        try gop.value_ptr.names.append(gpa, name);
        const cg = try s.content.getOrPut(gpa, sha);
        if (!cg.found_existing) cg.value_ptr.* = name;
    }

    /// Block `name` leaves the index; its bytes once no name holds its inode. Its file is unlinked by the writer.
    fn dropBlock(s: *Store, name: Digest) void {
        const info = (s.have.fetchRemove(name) orelse return).value;
        var freed: u64 = 0;
        if (s.inodes.getPtr(info.ino)) |ino| {
            for (ino.names.items, 0..) |n, i| if (std.mem.eql(u8, &n, &name)) {
                _ = ino.names.swapRemove(i);
                break;
            };
            if (s.content.get(info.sha)) |cur| if (std.mem.eql(u8, &cur, &name)) {
                if (ino.names.items.len > 0) s.content.putAssumeCapacity(info.sha, ino.names.items[0]) else _ = s.content.remove(info.sha);
            };
            if (ino.names.items.len == 0) {
                s.stored_bytes -= ino.bytes;
                freed = ino.bytes;
                ino.names.deinit(s.gpa);
                _ = s.inodes.remove(info.ino);
            }
        }
        s.pending_free += freed;
        s.queue(.{ .unlink_block = .{ .name = name, .bytes = freed } });
    }

    fn ref(s: *Store, blocks: []const format.BlockRef, k: i32) void {
        for (blocks) |b| {
            const gop = s.refs.getOrPut(s.gpa, b.name) catch continue;
            const cur: i64 = if (gop.found_existing) gop.value_ptr.* else 0;
            const v = cur + k;
            if (v > 0) gop.value_ptr.* = @intCast(v) else _ = s.refs.remove(b.name);
        }
    }

    /// Of `blocks`, those nothing names any more (no point, waiting write or write in flight) go.
    fn gc(s: *Store, blocks: []const format.BlockRef) void {
        for (blocks) |b| {
            if (s.have.contains(b.name) and !s.refs.contains(b.name) and !s.inflight.contains(b.name)) s.dropBlock(b.name);
        }
    }

    fn queue(s: *Store, t: Task) void {
        // Leave one cancellation slot for every accepted chunk job. endJob
        // removes its job before consuming that slot, even under allocator
        // failure. Never acquire the backend writer reservation here.
        if (t != .abort_blocks) {
            const reserved = if (s.chunk != null) s.jobs_by_id.count() else 0;
            s.tasks.ensureUnusedCapacity(s.gpa, reserved + 1) catch {
                // Refuse subsequent keeps if a tombstone or ticket revocation
                // could not be ordered before them.
                if (s.chunk != null and (t == .unlink_point or t == .abort_damaged)) s.crashed = true;
                std.log.err("spill: rank {d}: writer queue allocation failed", .{s.cfg.rank});
                return;
            };
        }
        s.tasks.appendAssumeCapacity(t);
        s.work.signal(s.io);
    }

    fn complete(s: *Store, x: Completion) void {
        s.completions.append(s.gpa, x) catch {};
    }

    /// A point goes from the index (its files queued for the writer), then the blocks only it named.
    fn remove(s: *Store, key: Digest, comptime why: []const u8) void {
        const kv = s.points.fetchRemove(key) orelse return;
        const p = kv.value;
        if (s.chunk) |ch| {
            for (p.blocks) |b| {
                ch.remove(b.name);
                s.unchargeChunk(b.sha);
            }
        } else s.ref(p.blocks, -1);
        s.detach(p);
        s.stored_bytes -= p.files;
        s.pending_free += p.files;
        s.queue(.{ .unlink_point = .{ .key = key, .bytes = p.files } });
        @field(s.counters, why) += 1;
        if (s.chunk == null) s.gc(p.blocks);
        if (p.pins > 0) p.removed = true else p.deinit(s.gpa);
    }

    fn detach(s: *Store, p: *Point) void {
        if (s.index) |*t| {
            t.unlink(s.gpa, p);
            if (!t.explicit) return;
        }
        const key = p.key;
        const up = if (s.parent.fetchRemove(key)) |e| e.value else null;
        var it = s.parent.iterator();
        while (it.next()) |e| {
            if (e.value_ptr.*) |v| if (std.mem.eql(u8, &v, &key)) {
                e.value_ptr.* = up;
            };
        }
    }

    /// Whether `p`'s ids strictly extend `q`'s (block chains, then q's tail). A tail of q inside one of p's whole
    /// blocks cannot be compared from memory (only the last block's ids are kept): not counted as an extension.
    fn extends(s: *Store, p: *const Point, q: *const Point) bool {
        _ = s;
        if (q.prefix_tag != p.prefix_tag or q.at >= p.at) return false;
        const k = q.chain.len;
        if (k > p.chain.len) return false;
        for (q.chain, p.chain[0..k]) |a, b| if (!std.mem.eql(u8, &a, &b)) return false;
        if (q.tail.len == 0) return true;
        if (k != p.chain.len) return false;
        return std.mem.eql(u32, p.tail[0..q.tail.len], q.tail);
    }

    // valueIterator traverses the slots in address order. Compare current
    // slots only under the lock, never retaining pointers across a rehash.
    fn earlier(s: *Store, x: *Point, y: *Point) bool {
        return @intFromPtr(s.points.getPtr(x.key).?) < @intFromPtr(s.points.getPtr(y.key).?);
    }

    fn parentKey(s: *Store, k: Digest) ?Digest {
        if (s.index) |*t| if (!t.explicit) {
            var up = s.points.get(k).?.node.edge.parent;
            while (up) |n| : (up = n.edge.parent) {
                if (n.first(s)) |p| return p.key;
            }
            return null;
        };
        return s.parent.get(k) orelse null;
    }

    fn materialize(s: *Store, except: ?*Point) !void {
        try s.parent.ensureTotalCapacity(s.gpa, s.points.count());
        var it = s.points.valueIterator();
        while (it.next()) |pp| {
            if (pp.* != except) s.parent.putAssumeCapacity(pp.*.key, s.parentOf(pp.*));
        }
    }

    fn parentOf(s: *Store, p: *const Point) ?Digest {
        if (s.index) |*t| return t.parentOf(s, p);
        var best: ?*Point = null;
        var it = s.points.valueIterator();
        while (it.next()) |qq| {
            const q = qq.*;
            if (q == p) continue;
            if ((best == null or q.at > best.?.at) and s.extends(p, q)) best = q;
        }
        return if (best) |b| b.key else null;
    }

    /// `p` just entered the index: its parent, and the points it now stands between.
    fn adopt(s: *Store, p: *Point) !void {
        if (s.index) |*t| {
            const explicit = t.explicit;
            try t.link(s.gpa, p);
            if (!t.explicit) return;
            if (!explicit) {
                // Capture previous choices before allowing the new tied point
                // to compete as a parent.
                t.unlink(s.gpa, p);
                t.explicit = false;
                try s.materialize(p);
                try t.link(s.gpa, p);
            }
        }
        s.parent.put(s.gpa, p.key, s.parentOf(p)) catch {};
        var it = s.points.valueIterator();
        while (it.next()) |qq| {
            const q = qq.*;
            if (q == p or !s.extends(q, p)) continue;
            const cur = s.parent.get(q.key) orelse null;
            if (cur == null or s.points.get(cur.?).?.at < p.at) s.parent.put(s.gpa, q.key, p.key) catch {};
        }
    }

    // -- conversations and room (lock held) ----------------------------------------------------------------------
    const Tree = struct {
        keys: []Digest,
        conv: []?usize, // a conversation id per key (null: a shared point)
        index: std.AutoHashMapUnmanaged(Digest, usize),

        fn deinit(t: *Tree, gpa: Allocator) void {
            gpa.free(t.keys);
            gpa.free(t.conv);
            t.index.deinit(gpa);
        }
    };

    fn find(uf: []usize, x: usize) usize {
        var r = x;
        while (uf[r] != r) r = uf[r];
        var y = x;
        while (uf[y] != r) {
            const nx = uf[y];
            uf[y] = r;
            y = nx;
        }
        return r;
    }

    /// Each point's conversation: the topmost non-shared point on its path below a shared one, merged with every
    /// point carrying the same nonzero 0111 group (a rewound or restored conversation counts once).
    fn tree(s: *Store) !Tree {
        const gpa = s.gpa;
        const n = s.points.count();
        const keys = try gpa.alloc(Digest, n);
        errdefer gpa.free(keys);
        var index: std.AutoHashMapUnmanaged(Digest, usize) = .empty;
        errdefer index.deinit(gpa);
        var it = s.points.keyIterator();
        var i: usize = 0;
        while (it.next()) |k| : (i += 1) {
            keys[i] = k.*;
            try index.put(gpa, k.*, i);
        }
        std.mem.sort(Digest, keys, {}, struct {
            fn lt(_: void, a: Digest, b: Digest) bool {
                return std.mem.order(u8, &a, &b) == .lt;
            }
        }.lt);
        for (keys, 0..) |k, j| index.putAssumeCapacity(k, j);
        const uf = try gpa.alloc(usize, n);
        defer gpa.free(uf);
        for (uf, 0..) |*u, j| u.* = j;
        const conv = try gpa.alloc(?usize, n);
        errdefer gpa.free(conv);
        var groups: std.AutoHashMapUnmanaged(u64, usize) = .empty;
        defer groups.deinit(gpa);
        if (s.index != null) @memset(conv, null);
        for (keys, 0..) |k, j| {
            if (s.index != null and conv[j] != null) continue;
            const p = s.points.get(k).?;
            if (p.shared) {
                conv[j] = null;
                continue;
            }
            var top = j;
            var cur = s.parentKey(k);
            while (cur) |ck| {
                const q = s.points.get(ck) orelse break;
                if (q.shared) break;
                top = index.get(ck).?;
                if (s.index != null) if (conv[top]) |known| {
                    top = known;
                    break;
                };
                cur = s.parentKey(ck);
            }
            if (s.index != null) {
                // Memoize the entire path before merging groups. Each
                // non-shared point needs at most two parent traversals.
                var pos = j;
                while (conv[pos] == null) {
                    conv[pos] = top;
                    if (pos == top) break;
                    pos = index.get(s.parentKey(keys[pos]).?).?;
                }
            } else conv[j] = top;
        }
        for (keys, 0..) |k, j| {
            const top = conv[j] orelse continue;
            const p = s.points.get(k).?;
            if (p.group == 0) continue;
            const gop = try groups.getOrPut(gpa, p.group);
            if (!gop.found_existing) gop.value_ptr.* = top else {
                const a = find(uf, top);
                const b = find(uf, gop.value_ptr.*);
                if (a != b) uf[@max(a, b)] = @min(a, b);
            }
        }
        for (conv) |*x| if (x.*) |t| {
            x.* = find(uf, t);
        };
        return .{ .keys = keys, .conv = conv, .index = index };
    }

    pub const Why = enum { pruned_turns, pruned_forks, pruned_conversations, pruned_shared };
    pub const Victim = struct { key: Digest, why: Why };

    /// The order room would be made in now (gpa-owned): what /health or a test inspects, nothing removed.
    pub fn evictionOrder(s: *Store) ![]Victim {
        s.lockS();
        defer s.unlockS();
        var v = try s.victims(null);
        return v.toOwnedSlice(s.gpa);
    }

    /// Points in eviction order: old turns, abandoned forks, whole conversations by last use, shared states last.
    /// `only`: a conversation's own old turns and forks (its quota).
    fn victims(s: *Store, only: ?usize) !std.ArrayList(Victim) {
        const gpa = s.gpa;
        var t = try s.tree();
        defer t.deinit(gpa);
        const n = t.keys.len;
        var out: std.ArrayList(Victim) = .empty;
        errdefer out.deinit(gpa);
        const used = try gpa.alloc(i96, n);
        defer gpa.free(used);
        const at = try gpa.alloc(u32, n);
        defer gpa.free(at);
        const par = try gpa.alloc(?usize, n);
        defer gpa.free(par);
        const has_kid = try gpa.alloc(bool, n);
        defer gpa.free(has_kid);
        @memset(has_kid, false);
        for (t.keys, 0..) |k, j| {
            const p = s.points.get(k).?;
            used[j] = p.used;
            at[j] = p.at;
            par[j] = if (s.parentKey(k)) |pk| t.index.get(pk) else null;
        }
        for (0..n) |j| if (par[j]) |pj| {
            if (t.conv[j] != null and t.conv[pj] == t.conv[j]) has_kid[pj] = true;
        };
        const kind = try gpa.alloc(u8, n); // 0 keep, 1 turn, 2 fork
        defer gpa.free(kind);
        @memset(kind, 0);
        const Whole = struct { conv: usize, used: i96 };
        var wholes: std.ArrayList(Whole) = .empty;
        defer wholes.deinit(gpa);
        var seen: std.AutoHashMapUnmanaged(usize, void) = .empty;
        defer seen.deinit(gpa);
        const on_path = try gpa.alloc(bool, n);
        defer gpa.free(on_path);
        // Conversation IDs are positions in digest-sorted keys. Reverse
        // prepend preserves strict newest comparisons and all stable ties.
        const first = if (s.index != null) try gpa.alloc(usize, n) else null;
        defer if (first) |buf| gpa.free(buf);
        const next = if (s.index != null) try gpa.alloc(usize, n) else null;
        defer if (next) |buf| gpa.free(buf);
        if (first) |head| {
            @memset(head, n);
            @memset(on_path, false);
            var j = n;
            while (j != 0) {
                j -= 1;
                const cv = t.conv[j] orelse continue;
                next.?[j] = head[cv];
                head[cv] = j;
            }
        }
        for (0..n) |j0| {
            const cv = t.conv[j0] orelse continue;
            if (first) |head| {
                if (head[cv] != j0) continue;
            } else if ((try seen.getOrPut(gpa, cv)).found_existing) continue;
            if (only != null and only.? != cv) continue;
            var newest: ?usize = null;
            var newest_any: ?usize = null;
            var last: i96 = std.math.minInt(i96);
            var j = if (first != null) j0 else 0;
            while (j < n) : (j = if (next) |links| links[j] else j + 1) {
                if (t.conv[j] != cv) continue;
                last = @max(last, used[j]);
                if (newest_any == null or used[j] > used[newest_any.?]) newest_any = j;
                if (!has_kid[j] and (newest == null or used[j] > used[newest.?])) newest = j;
            }
            if (first == null) @memset(on_path, false);
            var path_len: usize = 0;
            var cur: ?usize = newest orelse newest_any;
            const keep_n = @max(1, s.cfg.turns);
            while (cur) |pos| {
                if (t.conv[pos] != cv) break;
                on_path[pos] = true;
                if (path_len >= keep_n) kind[pos] = 1;
                path_len += 1;
                cur = par[pos];
            }
            j = if (first != null) j0 else 0;
            while (j < n) : (j = if (next) |links| links[j] else j + 1) {
                if (t.conv[j] != cv or on_path[j]) continue;
                kind[j] = if (has_kid[j]) 1 else 2;
            }
            try wholes.append(gpa, .{ .conv = cv, .used = last });
        }
        const Ent = struct { j: usize, used: i96, at: u32 };
        var turns: std.ArrayList(Ent) = .empty;
        defer turns.deinit(gpa);
        var forks: std.ArrayList(Ent) = .empty;
        defer forks.deinit(gpa);
        for (0..n) |j| switch (kind[j]) {
            1 => try turns.append(gpa, .{ .j = j, .used = used[j], .at = at[j] }),
            2 => try forks.append(gpa, .{ .j = j, .used = used[j], .at = at[j] }),
            else => {},
        };
        const byUsed = struct {
            fn lt(_: void, a: Ent, b: Ent) bool {
                return a.used < b.used or (a.used == b.used and a.at > b.at);
            }
        }.lt;
        std.mem.sort(Ent, turns.items, {}, byUsed);
        std.mem.sort(Ent, forks.items, {}, byUsed);
        for (turns.items) |e| try out.append(gpa, .{ .key = t.keys[e.j], .why = .pruned_turns });
        for (forks.items) |e| try out.append(gpa, .{ .key = t.keys[e.j], .why = .pruned_forks });
        if (only != null) return out;
        if (mut(.evict_shared_first)) {
            var sh: std.ArrayList(Ent) = .empty;
            defer sh.deinit(gpa);
            for (0..n) |j| if (t.conv[j] == null) try sh.append(gpa, .{ .j = j, .used = used[j], .at = at[j] });
            std.mem.sort(Ent, sh.items, {}, byUsed);
            for (sh.items) |e| try out.append(gpa, .{ .key = t.keys[e.j], .why = .pruned_shared });
        }
        std.mem.sort(Whole, wholes.items, {}, struct {
            fn lt(_: void, a: Whole, b: Whole) bool {
                return a.used < b.used;
            }
        }.lt);
        var rest: std.ArrayList(Ent) = .empty;
        defer rest.deinit(gpa);
        for (wholes.items) |w| {
            rest.clearRetainingCapacity();
            var j = if (first) |head| head[w.conv] else 0;
            while (j < n) : (j = if (next) |links| links[j] else j + 1) {
                if (t.conv[j] == w.conv and kind[j] == 0) try rest.append(gpa, .{ .j = j, .used = used[j], .at = at[j] });
            }
            std.mem.sort(Ent, rest.items, {}, struct {
                fn longer(_: void, a: Ent, b: Ent) bool {
                    return a.at > b.at;
                }
            }.longer);
            for (rest.items) |e| try out.append(gpa, .{ .key = t.keys[e.j], .why = .pruned_conversations });
        }
        rest.clearRetainingCapacity();
        if (!mut(.evict_shared_first)) for (0..n) |j| if (t.conv[j] == null) try rest.append(gpa, .{ .j = j, .used = used[j], .at = at[j] });
        std.mem.sort(Ent, rest.items, {}, byUsed);
        for (rest.items) |e| try out.append(gpa, .{ .key = t.keys[e.j], .why = .pruned_shared });
        return out;
    }

    fn removeWhy(s: *Store, key: Digest, why: Why) void {
        switch (why) {
            inline else => |w| s.remove(key, @tagName(w)),
        }
    }

    /// Frees at least `nbytes` in eviction order, never `protect` or a point being read.
    fn makeRoom(s: *Store, nbytes: u64, protect: ?Digest) void {
        var v = s.victims(null) catch return;
        defer v.deinit(s.gpa);
        const target = s.stored_bytes -| nbytes;
        for (v.items) |x| {
            if (s.stored_bytes <= target) return;
            if (protect != null and std.mem.eql(u8, &protect.?, &x.key)) continue;
            if (!s.points.contains(x.key) or s.reading.contains(x.key)) continue;
            s.removeWhy(x.key, x.why);
        }
    }

    /// After `p` is published: on its conversation's path (its ancestors below a shared point) the newest `turns`
    /// stay, older ones go now (they free their small files only: `p` names every block they named).
    fn trimPath(s: *Store, p: *Point) void {
        if (s.cfg.turns == 0 or p.shared) return;
        var path: std.ArrayList(Digest) = .empty;
        defer path.deinit(s.gpa);
        var cur: ?Digest = p.key;
        while (cur) |k| {
            const q = s.points.get(k) orelse break;
            if (q.shared) break;
            path.append(s.gpa, k) catch return;
            cur = s.parentKey(k);
        }
        if (path.items.len <= s.cfg.turns) return;
        for (path.items[s.cfg.turns..]) |k| {
            if (!s.reading.contains(k)) s.remove(k, "trimmed_turns");
        }
    }

    /// Bytes only `keys`' points hold: their files and blocks no other point names (each inode once).
    fn convBytes(s: *Store, keys: []const Digest) u64 {
        const gpa = s.gpa;
        var mine: std.AutoHashMapUnmanaged(Digest, void) = .empty;
        defer mine.deinit(gpa);
        for (keys) |k| mine.put(gpa, k, {}) catch return 0;
        var others: std.AutoHashMapUnmanaged(Digest, void) = .empty;
        defer others.deinit(gpa);
        var it = s.points.iterator();
        while (it.next()) |e| {
            if (mine.contains(e.key_ptr.*)) continue;
            for (e.value_ptr.*.blocks) |b| others.put(gpa, if (s.chunk != null) b.sha else b.name, {}) catch return 0;
        }
        var inos: std.AutoHashMapUnmanaged(u64, void) = .empty;
        defer inos.deinit(gpa);
        var n: u64 = 0;
        for (keys) |k| {
            const p = s.points.get(k).?;
            n += p.files;
            for (p.blocks) |b| {
                if (s.chunk) |ch| {
                    if (!(others.getOrPut(gpa, b.sha) catch return n).found_existing) n += ch.ce.blocks.stride;
                    continue;
                }
                if (others.contains(b.name)) continue;
                const info = s.have.get(b.name) orelse continue;
                const ino = s.inodes.get(info.ino) orelse continue;
                var all_mine = true;
                for (ino.names.items) |nm| if (others.contains(nm)) {
                    all_mine = false;
                };
                if (!all_mine) continue;
                if ((inos.getOrPut(gpa, info.ino) catch return n).found_existing) continue;
                n += ino.bytes;
            }
        }
        return n;
    }

    /// A write of `p` whose conversation holds more than its quota: its own old turns and forks go first.
    fn trimOwn(s: *Store, p: *Point, need: u64) void {
        if (s.cfg.quota <= 0 or p.shared or s.points.count() == 0) return;
        const gpa = s.gpa;
        var t = s.tree() catch return;
        defer t.deinit(gpa);
        // the conversation `p` would join: its parent's (below a shared point), or its group's
        var cv: ?usize = null;
        if (s.parentOf(p)) |up| {
            const q = s.points.get(up).?;
            if (!q.shared) cv = t.conv[t.index.get(up).?];
        }
        if (cv == null and p.group != 0) {
            for (t.keys, 0..) |k, j| if (s.points.get(k).?.group == p.group) {
                cv = t.conv[j];
                break;
            };
        }
        const conv = cv orelse return;
        var keys: std.ArrayList(Digest) = .empty;
        defer keys.deinit(gpa);
        for (t.keys, 0..) |k, j| if (t.conv[j] == conv) keys.append(gpa, k) catch return;
        const allowed: u64 = @intFromFloat(s.cfg.quota * @as(f64, @floatFromInt(s.cfg.cap_bytes)));
        const held = s.convBytes(keys.items) + need;
        if (held <= allowed) return;
        s.counters.quota_trims += 1;
        const target = s.stored_bytes -| (held - allowed);
        var v = s.victims(conv) catch return;
        defer v.deinit(gpa);
        for (v.items) |x| {
            if (s.stored_bytes <= target) break;
            if (s.reading.contains(x.key) or !s.points.contains(x.key)) continue;
            s.removeWhy(x.key, x.why);
        }
    }

    // -- writes (engine thread) ----------------------------------------------------------------------------------
    /// At an eligible keep: queue the point's missing blocks (left in device memory; `stage` asks for them between
    /// rounds), reserve its small state's slot (and a tail block's), or say why not. Ids stored or on their way are
    /// not written again; kept again as a shared prefix their point becomes shared, durably.
    pub fn keep(s: *Store, k: Keep) KeepResult {
        const gpa = s.gpa;
        const l = s.cfg.limits;
        const at: u32 = @intCast(@min(k.keyed.len, std.math.maxInt(u32)));
        if (at < s.cfg.min_tokens or at == 0) return s.refuse(.short);
        if (!s.validKeep(k)) return s.refuse(.invalid);
        // hashing runs before the lock (the writer and readers never wait on it), one pass over the ids: the chain,
        // from which the key and the block names derive
        const ch = chainOf(gpa, k.keyed, l.block_tokens, k.prefix_tag) catch return s.refuse(.no_staging);
        var ch_owned = true;
        defer if (ch_owned) gpa.free(ch);
        const key = format.pointKeyChainedTagged(ch, k.keyed, l.block_tokens, k.media, k.prefix_tag);
        if (s.alreadyKept(key, k.shared)) return .stored;
        var lineage = k.lineage.clone(gpa) catch return s.refuse(.no_staging);
        const p = s.makePoint(k.keyed, ch, k.media, lineage, .{
            .prefix_tag = k.prefix_tag,
            .key = key,
            .at = at,
            .shared = k.shared,
            .group = k.group,
            .created_ns = 0,
            .has_raw = k.raw != null,
            .mutable_tail = at % l.block_tokens != 0,
            .origin = k.origin,
        }) catch {
            lineage.deinit(gpa);
            return s.refuse(.no_staging);
        };
        ch_owned = false;
        var ok = false;
        defer if (!ok) p.deinit(gpa);
        // sections, laid out on 256-byte boundaries
        const secs = gpa.alloc(format.Section, k.sections.len) catch return s.refuse(.no_staging);
        p.sections = secs;
        var off: u64 = 0;
        for (k.sections, secs) |spec, *sec| {
            off = std.mem.alignForward(u64, off, 256);
            sec.* = .{ .name = format.Name.of(spec.name) catch unreachable, .offset = off, .len = spec.len, .crc = 0 };
            off += spec.len;
        }
        p.small_bytes = off;
        p.ids_bytes = @as(u64, at) * 4 * (if (k.raw != null) @as(u64, 2) else 1);
        const has_tail = at % l.block_tokens != 0;
        const full = l.fullBlockBytes(k.lineage.part).?; // (validKeep: a part where the store needs one)
        for (p.blocks, 0..) |*b, i| b.bytes = if (has_tail and i + 1 == p.blocks.len) k.tail_bytes else full;
        const pending: []backend.PendingBlock = if (s.chunk != null) gpa.alloc(backend.PendingBlock, p.blocks.len) catch return s.refuse(.no_staging) else &.{};
        defer if (!ok) gpa.free(pending);
        const reuse = gpa.alloc(bool, pending.len) catch return s.refuse(.no_staging);
        defer if (!ok) gpa.free(reuse);
        @memset(pending, .{ .ticket = 0, .name = format.zero_digest });
        @memset(reuse, false);
        const ids: []u8 = if (s.chunk == null) format.encodeIds(gpa, k.keyed, k.raw) catch return s.refuse(.no_staging) else &.{};
        var ids_owned = true;
        defer if (ids_owned) gpa.free(ids);
        s.lockS();
        defer s.unlockS();
        s.counters.keeps += 1;
        if (s.chunk != null and s.crashed) {
            s.counters.no_space += 1;
            return .no_space;
        }
        if (s.points.contains(key) or s.waiting.contains(key)) { // (only the engine thread keeps: never, in practice)
            s.counters.stored_skips += 1;
            return .stored;
        }
        p.created_ns = @intCast(s.now());
        var size: u64 = 0;
        var new: std.ArrayList(u32) = .empty;
        defer if (!ok) new.deinit(gpa);
        var tail: ?u32 = null;
        var retain = false;
        defer if (!ok and retain) {
            for (reuse, p.blocks) |used, b| if (used) s.unchargeChunk(b.sha);
        };
        for (p.blocks, 0..) |*b, i| {
            if (s.chunk) |cs| {
                if (cs.committed.get(b.name)) |info| {
                    if (info.bytes != b.bytes) {
                        s.counters.invalid += 1;
                        return .invalid;
                    }
                    if (!cs.damaged.contains(info.sha)) {
                        b.sha = info.sha;
                        b.crc = info.crc;
                        s.refs.getPtr(info.sha).?.* += 1;
                        reuse[i] = true;
                        retain = true;
                        continue;
                    }
                }
            }
            if (s.have.contains(b.name) or s.inflight.contains(b.name)) continue;
            size += if (s.chunk) |ch_store| ch_store.ce.blocks.stride else b.bytes;
            if (has_tail and i + 1 == p.blocks.len and !mut(.tail_staged_later)) tail = @intCast(i) else new.append(gpa, @intCast(i)) catch return s.refuseOom();
        }
        const need = if (s.chunk) |cs| size + cs.ce.small.stride else size + p.small_bytes + p.ids_bytes + format.header_bytes + 80 * p.blocks.len;
        // GLM 0110's pin: the point holds its references before room is made, so making room never takes a block it
        // is about to reuse (a resumed least recently used conversation would evict its own parent's blocks, and its
        // write fail on them). Every refusal below gives them back.
        var pinned = false;
        defer if (!ok and pinned) {
            s.ref(p.blocks, -1);
            s.gc(p.blocks);
        };
        if (s.chunk == null and !mut(.keep_unpinned)) {
            s.ref(p.blocks, 1);
            pinned = true;
        }
        // No other task can be appended while we hold the mutex. Reserve
        // the worst-case victim list, the retain and the new job's abort
        // before trimOwn/makeRoom can remove any committed name.
        const task_mark = s.tasks.items.len;
        if (s.chunk != null) {
            const victims_max = if (s.cfg.quota > 0 or s.floorShort(need) > 0 or s.stored_bytes + s.queued_bytes + need > s.cfg.cap_bytes)
                s.points.count()
            else
                0;
            s.tasks.ensureUnusedCapacity(gpa, s.jobs_by_id.count() + victims_max + 2) catch return s.refuseOom();
        }
        s.trimOwn(p, need);
        const room = s.floorShort(need);
        const over = (s.stored_bytes + s.queued_bytes + need) -| s.cfg.cap_bytes;
        if (@max(room, over) > s.stored_bytes) {
            s.counters.no_space += 1;
            return .no_space;
        }
        if (room > 0 or over > 0) {
            s.makeRoom(@max(room, over), key);
            if (s.floorShort(need) > 0 or s.stored_bytes + s.queued_bytes + need > s.cfg.cap_bytes) {
                s.counters.no_space += 1;
                return .no_space;
            }
        }
        if (s.queued_bytes + size > s.cfg.backlog_bytes) {
            s.counters.backlog_refused += 1;
            return .backlog;
        }
        const id = s.next_id;
        const small_slot = s.slots.take(.small, id) orelse {
            s.counters.no_staging += 1;
            return .no_staging;
        };
        var tail_slot: ?Slot = null;
        if (tail != null) {
            tail_slot = s.slots.take(.write, id) orelse {
                s.slots.give(small_slot);
                s.counters.no_staging += 1;
                return .no_staging;
            };
        }
        const j = gpa.create(WriteJob) catch {
            s.slots.give(small_slot);
            if (tail_slot) |t| s.slots.give(t);
            return s.refuseOom();
        };
        j.* = .{ .id = id, .point = p, .source = k.source, .new = new, .tail = tail, .tail_slot = tail_slot, .small_slot = small_slot, .size = need, .ids = ids, .pending = pending, .reuse = reuse };
        if (s.chunk == null and !pinned) { // (the keep_unpinned mutant: references taken only now)
            s.ref(p.blocks, 1);
            pinned = true;
        }
        s.registerJob(j) catch {
            gpa.destroy(j);
            s.slots.give(small_slot);
            if (tail_slot) |t| s.slots.give(t);
            return s.refuseOom();
        };
        if (retain) {
            // Behind all prior deletions, ahead of this keep's own victims.
            j.outstanding += 1;
            s.tasks.insertAssumeCapacity(task_mark, .{ .retain_job = j });
            s.work.signal(s.io);
        }
        ok = true;
        ids_owned = false;
        s.next_id += 1;
        s.counters.queued += 1;
        const small = s.slots.bytes(small_slot);
        return .{ .queued = .{
            .job = id,
            .small = small[0..@intCast(p.small_bytes)],
            .sections = p.sections,
            .tail = if (tail_slot) |t| s.slots.bytes(t)[0..@intCast(k.tail_bytes)] else null,
        } };
    }

    fn refuseOom(s: *Store) KeepResult {
        s.counters.no_staging += 1;
        return .no_staging;
    }

    /// A refusal decided before the lock (counted under it).
    fn refuse(s: *Store, why: std.meta.Tag(KeepResult)) KeepResult {
        s.lockS();
        defer s.unlockS();
        s.counters.keeps += 1;
        switch (why) {
            .short => s.counters.short += 1,
            .invalid => s.counters.invalid += 1,
            else => s.counters.no_staging += 1,
        }
        return switch (why) {
            .short => .short,
            .invalid => .invalid,
            else => .no_staging,
        };
    }

    /// Ids stored or on their way: not written again. Kept again as a shared prefix their point becomes shared,
    /// durably (its manifest rewritten on the writer, or written so if it is still waiting).
    fn alreadyKept(s: *Store, key: Digest, shared: bool) bool {
        s.lockS();
        defer s.unlockS();
        if (s.points.get(key)) |p| {
            s.counters.keeps += 1;
            p.used = s.now();
            s.queue(.{ .touch = .{ .key = key, .ns = p.used } });
            if (shared and !p.shared and !mut(.no_upgrade)) {
                p.shared = true;
                s.counters.shared_marked += 1;
                if (!mut(.upgrade_not_durable)) s.queue(.{ .shared = key });
            }
            s.counters.stored_skips += 1;
            return true;
        }
        if (s.waiting.get(key)) |j| {
            s.counters.keeps += 1;
            if (shared and !j.point.shared and !mut(.waiting_not_flagged) and !mut(.no_upgrade)) {
                j.point.shared = true; // its manifest takes the flag (or is rewritten after, if already written)
                s.counters.shared_marked += 1;
            }
            s.counters.stored_skips += 1;
            return true;
        }
        return false;
    }

    fn validKeep(s: *Store, k: Keep) bool {
        const l = s.cfg.limits;
        if (k.keyed.len > l.max_tokens) return false;
        if (k.raw) |r| if (r.len != k.keyed.len) return false;
        if (k.media.len > l.max_media or k.sections.len > l.max_sections or k.lineage.forks.len > l.max_forks) return false;
        if (l.fullBlockBytes(k.lineage.part) == null) return false; // (owner-sharded: every point names its part)
        // pictures: in order, inside the point, the keyed ids made from their digests and the raw ids beside them
        if (!format.mediaIds(k.keyed, k.raw, k.media)) return false;
        var total: u64 = 0;
        for (k.sections) |sec| {
            if (sec.name.len == 0 or sec.name.len > 32) return false;
            total = std.mem.alignForward(u64, total, 256) + sec.len;
        }
        if (total > l.max_small_bytes or total > s.small_slot) return false;
        const has_tail = k.keyed.len % l.block_tokens != 0;
        if (has_tail and (k.tail_bytes == 0 or k.tail_bytes > l.block_bytes)) return false;
        if (!has_tail and k.tail_bytes != 0) return false;
        return true;
    }

    /// Bytes the floor would be short by after writing `need` more (queued writes count as written).
    fn floorShort(s: *Store, need: u64) u64 {
        if (mut(.floor_ignored)) return 0;
        const want = s.cfg.floor_bytes + need + s.queued_bytes;
        return want -| (s.disk_free + s.pending_free);
    }

    fn registerJob(s: *Store, j: *WriteJob) !void {
        const gpa = s.gpa;
        try s.jobs_by_id.ensureUnusedCapacity(gpa, 1);
        try s.waiting.ensureUnusedCapacity(gpa, 1);
        try s.fifo.ensureUnusedCapacity(gpa, 1);
        try s.inflight.ensureUnusedCapacity(gpa, @intCast(j.new.items.len + 1));
        s.jobs_by_id.putAssumeCapacity(j.id, j);
        s.waiting.putAssumeCapacity(j.point.key, j);
        for (j.new.items) |i| s.inflight.putAssumeCapacity(j.point.blocks[i].name, j.id);
        if (j.tail) |i| s.inflight.putAssumeCapacity(j.point.blocks[i].name, j.id);
        s.queued_bytes += j.size; // (its references were taken by `keep` before it made room)
        s.fifo.appendAssumeCapacity(j);
    }

    /// The engine's capture of `job`'s small state (and tail) completed on the device (`ok`), or failed.
    pub fn captured(s: *Store, job: JobId, ok: bool) void {
        s.lockS();
        defer s.unlockS();
        const j = s.jobs_by_id.get(job) orelse return;
        if (j.capture != .pending) return;
        j.capture = if (ok) .ok else .failed;
        if (!ok and j.state == .open) {
            j.state = .failed;
            j.fail = .capture;
        }
        if (j.tail) |ti| {
            const slot = j.tail_slot.?;
            j.tail_slot = null;
            if (j.state == .open) {
                j.outstanding += 1;
                s.queue(.{ .block = .{ .job = j, .index = ti, .slot = slot } });
            } else s.slots.give(slot);
        }
        s.settle(j);
    }

    /// Between rounds: the waiting points' next blocks, oldest point first, into free write slots (at most
    /// `out.len`). The engine packs each one into `dst` from `source`'s rows (checking the source's generation)
    /// and calls `staged` once its copy completed. Never waits.
    pub fn stage(s: *Store, out: []StageReq) usize {
        s.lockS();
        defer s.unlockS();
        var n: usize = 0;
        var i: usize = 0;
        while (i < s.fifo.items.len and n < out.len) {
            const j = s.fifo.items[i];
            if (j.state != .open) {
                i += 1;
                continue;
            }
            while (j.next < j.new.items.len and n < out.len) {
                const slot = s.slots.take(.write, j.id) orelse return n;
                out[n] = s.req(j, slot);
                n += 1;
            }
            if (j.next >= j.new.items.len) {
                j.listed = false;
                _ = s.fifo.orderedRemove(i);
            } else i += 1;
        }
        return n;
    }

    fn req(s: *Store, j: *WriteJob, slot: Slot) StageReq {
        const idx = j.new.items[j.next];
        j.next += 1;
        j.outstanding += 1;
        j.engine += 1;
        s.counters.staged_blocks += 1;
        const b = j.point.blocks[idx];
        return .{
            .ticket = .{ .job = j.id, .index = idx, .slot = slot },
            .source = j.source,
            .first = idx * s.cfg.limits.block_tokens,
            .tokens = b.tokens,
            .dst = s.slots.bytes(slot)[0..@intCast(b.bytes)],
        };
    }

    /// The engine's copy into a staged slot completed (`ok`), or could not be made (the source changed): the
    /// block goes to the writer, or the point is not written.
    pub fn staged(s: *Store, t: Ticket, ok: bool) void {
        s.lockS();
        defer s.unlockS();
        const j = s.jobs_by_id.get(t.job) orelse {
            s.slots.give(t.slot);
            return;
        };
        j.engine -= 1;
        if (!ok and j.state == .open) {
            j.state = .failed;
            j.fail = .stage;
            s.release(j);
        }
        if (j.state == .open or (ok and s.stillNamed(j, t.index))) {
            s.queue(.{ .block = .{ .job = j, .index = t.index, .slot = t.slot } });
        } else {
            s.slots.give(t.slot);
            j.outstanding -= 1;
            s.dropInflight(j, t.index);
            s.settle(j);
        }
    }

    /// Whether another point or waiting write names block `index` of `j` (its bytes are worth writing anyway).
    fn stillNamed(s: *Store, j: *WriteJob, index: u32) bool {
        if (s.chunk != null) return s.waiter(j, j.point.blocks[index].name) != null;
        return (s.refs.get(j.point.blocks[index].name) orelse 0) > 1;
    }

    fn dropInflight(s: *Store, j: *WriteJob, index: u32) void {
        const name = j.point.blocks[index].name;
        if (s.inflight.get(name)) |owner| if (owner == j.id) {
            _ = s.inflight.remove(name);
            s.recheckParked();
        };
    }

    /// Source rows `source.id` from token `from` on are about to change: waiting points still to stage blocks
    /// there have them staged now into `out` (the engine queues those copies before the change, on its stream),
    /// or, past the free slots or `out`, are cancelled. Points of an older generation of the source are cancelled.
    pub fn guard(s: *Store, source: Source, from: u32, out: []StageReq) GuardResult {
        s.lockS();
        defer s.unlockS();
        var r: GuardResult = .{};
        var i: usize = 0;
        while (i < s.fifo.items.len) {
            const j = s.fifo.items[i];
            i += 1;
            if (j.state != .open or j.source.id != source.id) continue;
            if (j.source.generation != source.generation) {
                s.cancelJob(j, .source_gone);
                r.cancelled += 1;
                i = 0;
                continue;
            }
            // the blocks left reaching past `from`
            var needed: usize = 0;
            for (j.new.items[j.next..]) |idx| {
                const b = j.point.blocks[idx];
                if (idx * s.cfg.limits.block_tokens + b.tokens > from) needed += 1;
            }
            if (needed == 0) continue;
            const left = j.new.items.len - j.next;
            if (left > out.len - r.staged or left > s.slots.available(.write) or mut(.guard_cancels_only)) {
                s.cancelJob(j, .guard);
                r.cancelled += 1;
                i = 0;
                continue;
            }
            while (j.next < j.new.items.len) {
                out[r.staged] = s.req(j, s.slots.take(.write, j.id).?);
                r.staged += 1;
                s.counters.guard_staged += 1;
            }
            j.listed = false;
            for (s.fifo.items, 0..) |x, k| if (x == j) {
                _ = s.fifo.orderedRemove(k);
                break;
            };
            i = 0;
        }
        return r;
    }

    /// Cancel an unpublished point (true), or false when it is past cancelling (already being published).
    pub fn cancel(s: *Store, job: JobId) bool {
        s.lockS();
        defer s.unlockS();
        const j = s.jobs_by_id.get(job) orelse return false;
        if (j.state != .open) return j.state != .publishing;
        s.cancelJob(j, .explicit);
        return true;
    }

    fn cancelJob(s: *Store, j: *WriteJob, why: CancelReason) void {
        j.state = .cancelled;
        j.cancel = why;
        switch (why) {
            .guard => s.counters.cancelled_guard += 1,
            .source_gone => s.counters.cancelled_source += 1,
            else => {},
        }
        s.release(j);
        s.settle(j);
    }

    /// A job that will not publish gives its unstaged blocks to another open job that names them (their rows are
    /// the same bytes there, and their reservation moves with them), else lets their names go.
    fn release(s: *Store, j: *WriteJob) void {
        if (j.listed) {
            for (s.fifo.items, 0..) |x, k| if (x == j) {
                _ = s.fifo.orderedRemove(k);
                break;
            };
            j.listed = false;
        }
        for (j.new.items[j.next..]) |idx| {
            const name = j.point.blocks[idx].name;
            if (!s.handOver(j, name)) {
                if (s.inflight.get(name)) |owner| if (owner == j.id) {
                    _ = s.inflight.remove(name);
                };
            }
        }
        j.next = j.new.items.len;
        if (j.tail) |ti| if (j.tail_slot != null and j.capture != .pending) {
            s.slots.give(j.tail_slot.?);
            j.tail_slot = null;
            s.dropInflight(j, ti);
        };
        s.recheckParked();
    }

    fn handOver(s: *Store, from: *WriteJob, name: Digest) bool {
        var it = s.jobs_by_id.valueIterator();
        while (it.next()) |kk| {
            const k = kk.*;
            if (k == from or k.state != .open) continue;
            for (k.point.blocks, 0..) |b, idx| {
                if (!std.mem.eql(u8, &b.name, &name) or b.tokens != s.cfg.limits.block_tokens) continue;
                if (s.chunk != null and (k.reuse[idx] or k.pending[idx].ticket != 0)) continue;
                s.fifo.ensureUnusedCapacity(s.gpa, 1) catch return false;
                k.new.append(s.gpa, @intCast(idx)) catch return false;
                s.inflight.put(s.gpa, name, k.id) catch {
                    _ = k.new.pop();
                    return false;
                };
                if (!k.listed) {
                    s.fifo.appendAssumeCapacity(k);
                    k.listed = true;
                }
                // its bytes are now `k`'s to write: reserved with `k` (the giver's reservation ends with it)
                if (!mut(.handover_unreserved)) {
                    const bytes = if (s.chunk) |ch| ch.ce.blocks.stride else b.bytes;
                    k.size += bytes;
                    s.queued_bytes += bytes;
                }
                return true;
            }
        }
        return false;
    }

    /// Lock held: a job ready to publish goes to the writer; a failed or cancelled one with nothing outstanding
    /// ends and frees its staging.
    fn settle(s: *Store, j: *WriteJob) void {
        switch (j.state) {
            .open => if (j.next >= j.new.items.len and j.outstanding == 0 and j.capture == .ok and j.tail_slot == null) {
                j.state = .publishing;
                j.shared_at_write = j.point.shared;
                s.queue(.{ .point = j });
            },
            .publishing => {},
            .failed, .cancelled => if (j.outstanding == 0 and j.capture != .pending) s.endJob(j, false),
        }
    }

    /// Lock held: `j` leaves (published or not); its references, names in flight, reservation and slots go.
    fn endJob(s: *Store, j: *WriteJob, published: bool) void {
        if (j.listed) {
            for (s.fifo.items, 0..) |x, k| if (x == j) {
                _ = s.fifo.orderedRemove(k);
                break;
            };
        }
        for (s.parked.items, 0..) |x, k| if (x == j) {
            _ = s.parked.swapRemove(k);
            break;
        };
        if (j.tail_slot) |t| s.slots.give(t);
        s.slots.give(j.small_slot);
        var it = s.inflight.iterator();
        var drop: std.ArrayList(Digest) = .empty;
        defer drop.deinit(s.gpa);
        while (it.next()) |e| if (e.value_ptr.* == j.id) drop.append(s.gpa, e.key_ptr.*) catch {};
        for (drop.items) |d| _ = s.inflight.remove(d);
        _ = s.waiting.remove(j.point.key);
        _ = s.jobs_by_id.remove(j.id);
        s.queued_bytes -= j.size;
        if (s.chunk != null) {
            // On success commitPoint consumed the tickets and their accounting
            // now belongs to the point. Failed jobs relinquish both.
            if (!published) {
                for (j.pending, j.reuse, j.point.blocks) |tk, used, b| {
                    if (used or tk.ticket != 0) s.unchargeChunk(b.sha);
                }
                s.queue(.{ .abort_blocks = j.pending });
                j.pending = &.{};
            }
        } else {
            s.ref(j.point.blocks, -1);
            s.gc(j.point.blocks);
        }
        const key = j.point.key;
        if (published) {
            s.complete(.{ .published = .{ .job = j.id, .key = key, .at = j.point.at } });
        } else if (j.state == .cancelled) {
            s.counters.cancelled += 1;
            s.complete(.{ .cancelled = .{ .job = j.id, .key = key, .why = j.cancel } });
        } else {
            s.counters.write_failed += 1;
            s.complete(.{ .failed = .{ .job = j.id, .key = key, .why = j.fail } });
        }
        freeJob(s.gpa, j, !published);
        s.recheckParked();
        s.done.broadcast(s.io);
    }

    fn recheckParked(s: *Store) void {
        var i: usize = 0;
        while (i < s.parked.items.len) {
            const j = s.parked.items[i];
            if (s.blocksSettled(j)) {
                _ = s.parked.swapRemove(i);
                j.parked = false;
                s.queue(.{ .point = j });
            } else i += 1;
        }
    }

    /// Every block `j` names is on disk or no longer being written by anyone.
    fn blocksSettled(s: *Store, j: *WriteJob) bool {
        for (j.point.blocks, 0..) |b, i| {
            const waiting = if (s.chunk != null) j.pending[i].ticket == 0 else !s.have.contains(b.name);
            if (waiting and s.inflight.contains(b.name)) return false;
        }
        return true;
    }

    /// Completions since the last poll (published, failed, cancelled points), oldest first.
    pub fn poll(s: *Store, out: []Completion) usize {
        s.lockS();
        defer s.unlockS();
        const n = @min(out.len, s.completions.items.len);
        @memcpy(out[0..n], s.completions.items[0..n]);
        std.mem.copyForwards(Completion, s.completions.items, s.completions.items[n..]);
        s.completions.shrinkRetainingCapacity(s.completions.items.len - n);
        return n;
    }

    /// Unpublished points still waiting for the engine (blocks to stage or a capture to report).
    pub fn pendingStage(s: *Store) usize {
        s.lockS();
        defer s.unlockS();
        var n: usize = 0;
        var it = s.jobs_by_id.valueIterator();
        while (it.next()) |j| {
            if (waitsOnEngine(j.*)) n += 1;
        }
        return n;
    }

    pub const Drain = struct { done: bool, unpublished: usize };

    fn waitsOnEngine(j: *const WriteJob) bool {
        if (j.engine > 0 or j.capture == .pending) return true;
        return j.state == .open and j.next < j.new.items.len;
    }

    /// A clean stop or an idle engine: waits, at most `timeout_ns`, until every write the engine has handed over is
    /// published and every queued metadata rewrite and deletion ran (a sync behind them). Points still waiting for
    /// the engine (staging) are not waited for: they count in `unpublished`, as do those the deadline cut off.
    pub fn drain(s: *Store, timeout_ns: u64) Drain {
        const deadline = std.Io.Clock.awake.now(s.io).toNanoseconds() + timeout_ns;
        s.lockS();
        defer s.unlockS();
        while (true) {
            var engine_wait: usize = 0;
            var writer_wait: usize = 0;
            var it = s.jobs_by_id.valueIterator();
            while (it.next()) |jj| {
                const j = jj.*;
                if (waitsOnEngine(j)) engine_wait += 1 else writer_wait += 1;
            }
            if (writer_wait == 0 and mut(.drain_skips_rewrites)) return .{ .done = engine_wait == 0, .unpublished = engine_wait };
            if (writer_wait == 0) {
                s.sync_sent += 1;
                const want = s.sync_sent;
                s.queue(.{ .sync = want });
                while (s.sync_done < want) {
                    const left = deadline - std.Io.Clock.awake.now(s.io).toNanoseconds();
                    if (left <= 0 or s.crashed) return .{ .done = false, .unpublished = engine_wait };
                    s.done.waitTimeout(s.io, &s.mutex, .{ .duration = .{ .raw = .fromNanoseconds(@min(left, 50 * std.time.ns_per_ms)), .clock = .awake } }) catch {};
                }
                return .{ .done = engine_wait == 0, .unpublished = engine_wait };
            }
            const left = deadline - std.Io.Clock.awake.now(s.io).toNanoseconds();
            if (left <= 0 or s.crashed) return .{ .done = false, .unpublished = engine_wait + writer_wait };
            s.done.waitTimeout(s.io, &s.mutex, .{ .duration = .{ .raw = .fromNanoseconds(@min(left, 50 * std.time.ns_per_ms)), .clock = .awake } }) catch {};
        }
    }

    /// Whether unpublished points still read `source`'s rows from token `from` on (they pin those rows).
    pub fn pins(s: *Store, source: Source, from: u32) bool {
        s.lockS();
        defer s.unlockS();
        for (s.fifo.items) |j| {
            if (j.state != .open or j.source.id != source.id) continue;
            for (j.new.items[j.next..]) |idx| if (idx * s.cfg.limits.block_tokens + j.point.blocks[idx].tokens > from) return true;
        }
        return false;
    }

    /// pins(.{ .id = ids[i] }, 0) for every id under one lock and one walk of the write fifo: `out[i]` whether an
    /// unpublished point still reads source `ids[i]`'s rows (any unstaged block). `out.len == ids.len`.
    pub fn pinsAny(s: *Store, ids: []const u64, out: []bool) void {
        std.debug.assert(out.len == ids.len);
        @memset(out, false);
        if (ids.len == 0) return;
        s.lockS();
        defer s.unlockS();
        for (s.fifo.items) |j| {
            if (j.state != .open) continue;
            const i = std.mem.indexOfScalar(u64, ids, j.source.id) orelse continue;
            if (out[i]) continue;
            for (j.new.items[j.next..]) |idx| if (idx * s.cfg.limits.block_tokens + j.point.blocks[idx].tokens > 0) {
                out[i] = true;
                break;
            };
        }
    }

    // -- the writer thread ---------------------------------------------------------------------------------------
    fn writerLoop(s: *Store) void {
        s.lockS();
        defer s.unlockS();
        while (true) {
            while (s.task_head >= s.tasks.items.len and !s.stopping) s.work.waitUncancelable(s.io, &s.mutex);
            if (s.task_head >= s.tasks.items.len) break;
            const t = s.tasks.items[s.task_head];
            s.task_head += 1;
            if (s.task_head == s.tasks.items.len) {
                s.tasks.clearRetainingCapacity();
                s.task_head = 0;
            }
            if (s.stopping) {
                switch (t) {
                    .block, .point, .retain_job => {
                        s.dropTask(t);
                        continue;
                    },
                    else => {},
                }
            }
            if (s.crashed) {
                s.dropTask(t);
                continue;
            }
            s.busy += 1;
            s.runTask(t);
            s.busy -= 1;
            s.done.broadcast(s.io);
        }
        // Shutdown has stopped admission and drained the FIFO. Jobs still
        // waiting for an engine capture may already own backend tickets.
        if (s.chunk) |ch| {
            s.unlockS();
            defer s.lockS();
            var it = s.jobs_by_id.valueIterator();
            while (it.next()) |j| ch.ce.abortBlocks(j.*.pending);
        }
    }

    /// Lock held: a task that will not run (a stop, or a simulated crash) gives back what it holds.
    fn dropTask(s: *Store, t: Task) void {
        switch (t) {
            .block => |b| {
                s.slots.give(b.slot);
                b.job.outstanding -= 1;
                if (b.job.state == .open) {
                    b.job.state = .failed;
                    b.job.fail = .crashed;
                }
                s.dropInflight(b.job, b.index);
                if (!s.crashed) s.settle(b.job);
            },
            .point => |j| if (!s.crashed) {
                j.state = .failed;
                j.fail = .crashed;
                s.endJob(j, false);
            },
            .sync => |g| s.sync_done = @max(s.sync_done, g),
            .retain_job => |j| {
                j.outstanding -= 1;
                if (j.state == .open) {
                    j.state = .failed;
                    j.fail = .crashed;
                }
                if (!s.crashed) s.settle(j);
            },
            .abort_blocks => |tickets| s.gpa.free(tickets),
            else => {},
        }
        s.done.broadcast(s.io);
    }

    /// Lock held on entry and exit; released around the disk work.
    fn runTask(s: *Store, t: Task) void {
        switch (t) {
            .abort_blocks => |tickets| {
                s.unlockS();
                s.chunk.?.ce.abortBlocks(tickets);
                s.gpa.free(tickets);
                s.lockS();
            },
            .abort_damaged => |sha| {
                s.unlockS();
                const result = s.chunk.?.ce.abortDamaged(sha);
                s.lockS();
                result catch {
                    s.crashed = true;
                };
            },
            .retain_job => |j| s.retainJob(j),
            .block => |b| s.writeBlock(b.job, b.index, b.slot),
            .point => |j| s.writePoint(j),
            .shared => |k| s.rewriteShared(k),
            .touch => |x| {
                var nb: [80]u8 = undefined;
                const name = pointName(&nb, &x.key, ".man");
                s.unlockS();
                if (s.chunk) |ch| {
                    ch.ce.touch(x.key, x.ns) catch {};
                } else fsio.touchAt(s.points_fd, name, x.ns);
                s.lockS();
            },
            .unlink_block => |x| {
                var nb: [80]u8 = undefined;
                const name = blockName(&nb, &x.name);
                s.unlockS();
                fsio.unlinkAt(s.blocks_fd, name);
                const free = fsio.diskFree(&s.hooks, s.blocks_fd);
                s.lockS();
                s.disk_free = free;
                s.pending_free -|= x.bytes;
            },
            .unlink_point => |x| {
                s.unlockS();
                benchEvent("evict");
                if (s.chunk) |ch| {
                    ch.ce.deletePoint(x.key, &.{}) catch {
                        // Do not admit further writes against an uncommitted eviction.
                        s.lockS();
                        s.crashed = true;
                        return;
                    };
                    if (ch.compactor) |w| w.nudge();
                } else s.unlinkPointFiles(x.key);
                benchEvent("evicted");
                const free = fsio.diskFree(&s.hooks, s.diskFd());
                s.lockS();
                s.disk_free = free;
                s.pending_free -|= x.bytes;
            },
            .sync => |g| s.sync_done = @max(s.sync_done, g),
        }
    }

    fn unlinkPointFiles(s: *Store, key: Digest) void {
        var nb: [80]u8 = undefined;
        fsio.unlinkAt(s.points_fd, pointName(&nb, &key, ".man")); // the manifest first: the point is gone at once
        fsio.unlinkAt(s.points_fd, pointName(&nb, &key, ".st"));
        fsio.unlinkAt(s.points_fd, pointName(&nb, &key, ".ids"));
    }

    fn crash(s: *Store, step: fsio.Step, name: []const u8) bool {
        if (!fsio.crashAt(&s.hooks, step, name)) return false;
        s.lockS();
        s.crashed = true;
        s.unlockS();
        return true;
    }

    // A retain task counts as outstanding even if the engine cancels. Its
    // reuse entries are writer-owned until the task settles. A later abort
    // goes to the FIFO tail, behind any overlapping keep already admitted.
    fn retainJob(s: *Store, j: *WriteJob) void {
        const ce = s.chunk.?.ce;
        var failure: ?WriteFailure = null;
        s.unlockS();
        for (j.reuse, j.point.blocks, j.pending) |used, b, *ticket| {
            if (!used) continue;
            const got = ce.retainBlock(b.name) catch {
                failure = .io;
                break;
            } orelse {
                failure = .missing_block;
                break;
            };
            ticket.* = got.pending;
        }
        if (failure != null) {
            // A preceding producer may also have supplied a shared ticket.
            // Leave those entries and their accounting for endJob.
            for (j.reuse, j.pending) |used, *ticket| {
                if (!used or ticket.ticket == 0) continue;
                ce.abortBlocks(&.{ticket.*});
                ticket.ticket = 0;
            }
        }
        s.lockS();
        j.outstanding -= 1;
        if (failure) |why| {
            if (j.state == .open) {
                j.state = .failed;
                j.fail = why;
                s.release(j);
            }
        }
        s.settle(j);
    }

    const Waiter = struct { id: JobId, index: usize };

    fn waiter(s: *Store, owner: *WriteJob, name: Digest) ?Waiter {
        if (s.jobs_by_id.count() < 2) return null;
        var it = s.jobs_by_id.valueIterator();
        while (it.next()) |entry| {
            const j = entry.*;
            if (j == owner or (j.state != .open and j.state != .publishing)) continue;
            for (j.point.blocks, 0..) |b, i| {
                if (!j.reuse[i] and j.pending[i].ticket == 0 and std.mem.eql(u8, &b.name, &name)) return .{ .id = j.id, .index = i };
            }
        }
        return null;
    }

    fn setTicket(s: *Store, j: *WriteJob, index: usize, tk: backend.PendingBlock, sha: Digest, crc: u32) !void {
        try s.chargeChunk(sha);
        j.pending[index] = tk;
        const b = &j.point.blocks[index];
        b.crc = crc;
        b.sha = sha;
    }

    // One staged copy may serve several queued points. Each needs its own
    // durable-commit ticket, even if the original producer gets cancelled.
    fn shareTicket(s: *Store, j: *WriteJob, name: Digest, sha: Digest, crc: u32) void {
        const ce = s.chunk.?.ce;
        while (s.waiter(j, name)) |other| {
            s.unlockS();
            const retained = ce.retainBlock(name) catch null;
            s.lockS();
            const got = retained orelse break;
            const target = s.jobs_by_id.get(other.id);
            if (target) |to| {
                if (s.setTicket(to, other.index, got.pending, sha, crc)) |_| continue else |_| {}
            }
            s.unlockS();
            ce.abortBlocks(&.{got.pending});
            s.lockS();
            // A cancelled waiter may vanish while retainBlock is unlocked.
            // Still serve the others, but don't spin on allocation failure.
            if (target != null) break;
        }
    }

    /// The writer: one block (CRC-32 and SHA-256 of its bytes), or a hard link to a block on disk with the same
    /// bytes. Lock held on entry and exit.
    fn writeBlock(s: *Store, j: *WriteJob, index: u32, slot: Slot) void {
        if (j.state != .open and !s.stillNamed(j, index)) { // cancelled meanwhile and nobody else names it
            s.slots.give(slot);
            j.outstanding -= 1;
            s.dropInflight(j, index);
            s.settle(j);
            return;
        }
        const b = j.point.blocks[index];
        const data = s.slots.bytes(slot);
        const len: usize = @intCast(b.bytes);
        s.unlockS();
        const crc = s.write_crc.checksum(data[0..len]);
        const sha = format.sha256(data[0..len]);
        if (s.chunk) |ch| {
            const result = ch.ce.putBlock(b.name, sha, crc, data, len);
            const free = fsio.diskFree(&s.hooks, s.rank_fd);
            s.lockS();
            s.disk_free = free;
            s.slots.give(slot);
            if (result) |got| {
                if (!got.dedup) _ = ch.damaged.remove(sha);
                if (s.setTicket(j, index, got.pending, sha, crc)) |_| {
                    j.size -= ch.ce.blocks.stride;
                    s.queued_bytes -= ch.ce.blocks.stride;
                    if (got.dedup) {
                        s.counters.dedup_blocks += 1;
                        s.counters.dedup_bytes += b.bytes;
                    } else {
                        s.counters.written_blocks += 1;
                        s.counters.written_bytes += b.bytes;
                    }
                    s.shareTicket(j, b.name, sha, crc);
                } else |_| {
                    s.unlockS();
                    ch.ce.abortBlocks(&.{got.pending});
                    s.lockS();
                }
            } else |err| {
                if (err == error.Crashed or err == error.NeedsRecovery) s.crashed = true;
                if (err == error.NoSpace) j.fail = .no_space;
            }
            j.outstanding -= 1;
            if (j.pending[index].ticket == 0 and j.state == .open) {
                j.state = .failed;
                s.release(j);
            }
            s.dropInflight(j, index);
            s.settle(j);
            return;
        }
        s.lockS();
        var same: ?Digest = null;
        if (s.content.get(sha)) |other| {
            if (s.have.get(other)) |info| if (info.crc == crc and info.bytes == b.bytes) {
                same = other;
            };
        }
        if (same == null and mut(.dedup_without_sha)) {
            var hit = s.have.iterator();
            while (hit.next()) |e| if (e.value_ptr.crc == crc and e.value_ptr.bytes == b.bytes) {
                same = e.key_ptr.*;
                break;
            };
        }
        s.unlockS();
        var nb: [80]u8 = undefined;
        const name = blockName(&nb, &b.name);
        var linked = false;
        var failed: ?WriteFailure = null;
        var crashed = false;
        if (same) |other| {
            var ob: [80]u8 = undefined;
            var tb: [160]u8 = undefined;
            const tmp = s.writer.tmpName(&tb, name);
            if (fsio.linkAt(s.blocks_fd, blockName(&ob, &other), tmp)) {
                if (s.crash(.linked, name)) {
                    crashed = true;
                } else if (fsio.renameAt(&s.hooks, s.blocks_fd, tmp, name)) {
                    linked = true;
                } else |_| fsio.unlinkAt(s.blocks_fd, tmp);
            } else |_| {} // gone meanwhile: written below instead
        }
        if (!linked and !crashed) {
            s.writer.putForStore(s.blocks_fd, name, .{ .aligned = .{ .buf = data, .len = len } }, s.cfg.arm_crc) catch |e| {
                if (e == error.Crashed) {
                    s.lockS();
                    s.crashed = true;
                    s.unlockS();
                    crashed = true;
                } else failed = if (e == error.NoSpace) .no_space else .io;
            };
        }
        var ino: u64 = 0;
        if (failed == null and !crashed) {
            if (fsio.statAt(s.blocks_fd, name)) |st| ino = st.ino else |_| failed = .io;
        }
        const free = fsio.diskFree(&s.hooks, s.blocks_fd);
        s.lockS();
        s.disk_free = free;
        s.counters.direct_refused = s.writer.direct_refused.load(.monotonic);
        s.slots.give(slot);
        j.outstanding -= 1;
        if (crashed) return;
        if (failed) |why| {
            if (j.state == .open) {
                j.state = .failed;
                j.fail = why;
                s.release(j);
            }
        } else {
            s.addBlock(b.name, crc, sha, ino, b.bytes) catch {};
            if (linked) {
                s.counters.dedup_blocks += 1;
                s.counters.dedup_bytes += b.bytes;
            } else {
                s.counters.written_blocks += 1;
                s.counters.written_bytes += b.bytes;
            }
        }
        s.dropInflight(j, index);
        s.settle(j);
    }

    /// The writer: a point whose blocks are all handed over. Its blocks durable first (the directory fsynced),
    /// then its ids and small state, the directory again, then the manifest, then the directory: only now is the
    /// point readable. Lock held on entry and exit.
    fn writePoint(s: *Store, j: *WriteJob) void {
        const gpa = s.gpa;
        const p = j.point;
        if (j.state != .publishing) {
            s.settle(j);
            return;
        }
        if (!s.blocksSettled(j)) { // a block another write owns is still on its way
            j.parked = true;
            s.parked.append(gpa, j) catch {};
            return;
        }
        for (p.blocks, 0..) |*b, i| {
            if (s.chunk != null) {
                if (j.pending[i].ticket == 0) return s.failPoint(j, .missing_block);
                continue;
            }
            const info = s.have.get(b.name) orelse return s.failPoint(j, .missing_block);
            b.crc = info.crc;
            b.sha = info.sha;
        }
        const shared = p.shared;
        if (s.chunk) |ch| {
            if (ch.damagedBlock(p)) return s.failPoint(j, .missing_block);
            // Only this writer publishes. Removals while unlocked cannot
            // consume the capacity reserved here.
            ch.committed.ensureUnusedCapacity(gpa, @intCast(p.blocks.len)) catch return s.failPoint(j, .io);
            p.used = s.now();
        }
        const small = s.slots.bytes(j.small_slot);
        s.unlockS();
        var why: ?WriteFailure = null;
        var crashed = false;
        var nb: [80]u8 = undefined;
        var nb2: [80]u8 = undefined;
        var nb3: [80]u8 = undefined;
        var man_bytes: u64 = 0;
        p.ids_crc = s.write_crc.checksum(j.ids);
        p.small_crc = s.write_crc.checksum(small[0..@intCast(p.small_bytes)]);
        for (p.sections) |*sec| {
            sec.crc = if (s.cfg.arm_crc and sec.offset == 0 and sec.len == p.small_bytes)
                p.small_crc
            else
                s.write_crc.checksum(small[@intCast(sec.offset)..][0..@intCast(sec.len)]);
        }
        publish: {
            if (s.chunk) |ch| {
                const record: backend.PointRecord = .{
                    .manifest = manifestOf(p, shared, s.cfg.limits.block_tokens, s.cfg.owner_layout),
                    .chain = p.chain,
                    .tail = p.tail,
                    .used = p.used,
                };
                ch.ce.commitPoint(record, small, @intCast(p.small_bytes), j.pending) catch |err| {
                    if (err == error.Crashed or err == error.NeedsRecovery) crashed = true;
                    why = if (err == error.NoSpace) .no_space else .io;
                };
                break :publish;
            }
            fsio.syncDir(&s.hooks, s.blocks_fd, "blocks") catch {
                why = .io;
                break :publish;
            };
            if (s.crash(.dir_synced, "blocks")) {
                crashed = true;
                break :publish;
            }
            var m = manifestOf(p, shared, s.cfg.limits.block_tokens, s.cfg.owner_layout);
            const raw = m.encodeWithCrc(gpa, s.cfg.compat, s.write_crc) catch {
                why = .io;
                break :publish;
            };
            defer gpa.free(raw);
            man_bytes = raw.len;
            const files = [_]struct { name: [:0]const u8, src: fsio.Source }{
                .{ .name = pointName(&nb, &p.key, ".ids"), .src = .{ .parts = &.{j.ids} } },
                .{ .name = pointName(&nb2, &p.key, ".st"), .src = .{ .aligned = .{ .buf = small, .len = @intCast(p.small_bytes) } } },
                .{ .name = pointName(&nb3, &p.key, ".man"), .src = .{ .parts = &.{raw} } },
            };
            const order: [3]usize = if (mut(.manifest_not_last)) .{ 2, 0, 1 } else .{ 0, 1, 2 };
            for (order) |fi| {
                if (fi == 2) { // the manifest last: the files it names durable first
                    fsio.syncDir(&s.hooks, s.points_fd, "points") catch {
                        why = .io;
                        break :publish;
                    };
                    if (s.crash(.dir_synced, "points")) {
                        crashed = true;
                        break :publish;
                    }
                }
                s.writer.putForStore(s.points_fd, files[fi].name, files[fi].src, s.cfg.arm_crc) catch |e| {
                    if (e == error.Crashed) crashed = true else why = if (e == error.NoSpace) .no_space else .io;
                    break :publish;
                };
            }
            fsio.syncDir(&s.hooks, s.points_fd, "points") catch {
                why = .io;
                break :publish;
            };
            if (s.crash(.published, "points")) {
                crashed = true;
                break :publish;
            }
        }
        const free = fsio.diskFree(&s.hooks, s.diskFd());
        s.lockS();
        s.disk_free = free;
        if (crashed) {
            s.crashed = true;
            return;
        }
        if (why) |w| {
            if (s.chunk != null) return s.failPoint(j, w);
            s.unlockS();
            s.unlinkPointFiles(p.key);
            s.lockS();
            return s.failPoint(j, w);
        }
        if (s.chunk) |ch| {
            // Damage can also be reported while commitPoint holds the
            // backend writer reservation and the Store mutex is released.
            if (ch.damagedBlock(p)) {
                s.queue(.{ .unlink_point = .{ .key = p.key, .bytes = 0 } });
                return s.failPoint(j, .missing_block);
            }
        } else for (p.blocks) |b| if (!s.have.contains(b.name)) {
            s.queue(.{ .unlink_point = .{ .key = p.key, .bytes = 0 } }); // a block it names was dropped while it was written
            return s.failPoint(j, .missing_block);
        };
        p.files = if (s.chunk) |ch| ch.ce.small.stride else man_bytes + p.ids_bytes + p.small_bytes;
        if (s.chunk == null) p.used = s.now();
        s.points.put(gpa, p.key, p) catch {
            s.queue(.{ .unlink_point = .{ .key = p.key, .bytes = 0 } });
            return s.failPoint(j, .io);
        };
        s.adopt(p) catch {
            _ = s.points.remove(p.key);
            s.queue(.{ .unlink_point = .{ .key = p.key, .bytes = 0 } });
            return s.failPoint(j, .io);
        };
        if (s.chunk) |ch| ch.publish(p) else s.ref(p.blocks, 1);
        s.stored_bytes += p.files;
        s.counters.committed += 1;
        s.counters.written_small_bytes += p.small_bytes;
        s.endJob(j, true);
        if (p.shared and !shared and !mut(.written_no_rewrite)) s.queue(.{ .shared = p.key }); // made shared while it was written
        s.trimPath(p);
    }

    fn failPoint(s: *Store, j: *WriteJob, why: WriteFailure) void {
        j.state = .failed;
        j.fail = why;
        s.endJob(j, false);
    }

    fn manifestOf(p: *const Point, shared: bool, block_tokens: u32, layout: format.OwnerLayout) format.Manifest {
        return .{
            .prefix_tag = p.prefix_tag,
            .key = p.key,
            .at = p.at,
            .block_tokens = block_tokens,
            .owner_layout = layout,
            .flags = .{ .shared = shared, .has_raw = p.has_raw, .mutable_tail = p.mutable_tail },
            .group = p.group,
            .created_ns = p.created_ns,
            .lineage = p.lineage,
            .origin = p.origin,
            .ids_bytes = p.ids_bytes,
            .ids_crc = p.ids_crc,
            .small_bytes = p.small_bytes,
            .small_crc = p.small_crc,
            .media = p.media,
            .blocks = p.blocks,
            .sections = p.sections,
        };
    }

    /// The writer: point `key`'s manifest again with its shared flag (temporary name, fsync, rename, directory
    /// fsync, like its first write). A point dropped before is left alone; one dropped while this ran loses the
    /// manifest this wrote back (no resurrection). Lock held on entry and exit.
    fn rewriteShared(s: *Store, key: Digest) void {
        const gpa = s.gpa;
        const p = s.points.get(key) orelse return;
        if (s.chunk) |ch| {
            s.unlockS();
            const result = ch.ce.markShared(key);
            s.lockS();
            if (result) |_| {
                s.counters.shared_rewrites += 1;
            } else |err| {
                if (err == error.Crashed or err == error.NeedsRecovery) s.crashed = true;
                if (s.points.get(key) == p) p.shared = false;
            }
            return;
        }
        var m = manifestOf(p, p.shared, s.cfg.limits.block_tokens, s.cfg.owner_layout);
        const raw = m.encodeWithCrc(gpa, s.cfg.compat, s.write_crc) catch return;
        defer gpa.free(raw);
        var nb: [80]u8 = undefined;
        const name = pointName(&nb, &key, ".man");
        s.unlockS();
        var crashed = false;
        const ok = blk: {
            if (mut(.rewrite_not_put)) {
                const fd = c.openat(s.points_fd, name, .{ .ACCMODE = .WRONLY, .TRUNC = true, .CLOEXEC = true }, @as(c.mode_t, 0));
                if (fd < 0) break :blk false;
                fsio.pwriteAll(&s.hooks, fd, raw, 0) catch {};
                _ = c.close(fd);
            } else s.writer.putForStore(s.points_fd, name, .{ .parts = &.{raw} }, s.cfg.arm_crc) catch |e| {
                crashed = e == error.Crashed;
                break :blk false;
            };
            if (!mut(.rewrite_no_dir_fsync)) fsio.syncDir(&s.hooks, s.points_fd, "points") catch break :blk false;
            if (s.crash(.rewritten, name)) {
                crashed = true;
                break :blk false;
            }
            break :blk true;
        };
        s.lockS();
        if (crashed) {
            s.crashed = true;
            return;
        }
        if (ok) s.counters.shared_rewrites += 1;
        if (ok and s.points.get(key) == p) s.queue(.{ .touch = .{ .key = key, .ns = p.used } }); // its last use, kept
        if (s.points.get(key) != p and !mut(.rewrite_resurrects)) {
            s.unlockS();
            fsio.unlinkAt(s.points_fd, name);
            s.lockS();
        }
    }

    // -- lookups (engine thread) ---------------------------------------------------------------------------------
    /// The longest complete point `q.keyed` extends with the same media before its cut, within `q`'s bounds, or
    /// null. Points being written do not count. The prompt's block chain is hashed outside the lock, only as far as
    /// the longest candidate needs; the comparison under it is digests and a tail of ids.
    pub fn lookup(s: *Store, q: Query) ?Hit {
        if (s.index != null) return s.lookupIndexed(q);
        return s.lookupScan(q);
    }

    fn lookupIndexed(s: *Store, q: Query) ?Hit {
        const block = s.cfg.limits.block_tokens;
        const limit = @min(q.max_at, q.keyed.len);
        s.lockS();
        defer s.unlockS();
        s.counters.disk_lookups += 1;
        const t = &s.index.?;
        // Never hold the writer lock over SHA. A generation change invalidates
        // every borrowed node. Retry once, then use the bounded scan on churn.
        retry: for (0..2) |_| {
            var n = t.child(null, .{ .tag = q.prefix_tag }) orelse return null;
            const generation = t.generation;
            var prev = format.chainSeed(q.prefix_tag);
            var whole: usize = 0;
            while (n.blocks != 0 and whole + block <= limit) {
                s.unlockS();
                var h = std.crypto.hash.sha2.Sha256.init(.{});
                h.update(&prev);
                h.update(std.mem.sliceAsBytes(q.keyed[whole..][0..block]));
                h.final(&prev);
                s.lockS();
                if (generation != t.generation) continue :retry;
                n = t.child(n, .{ .block = prev }) orelse break;
                whole += block;
            }
            while (true) {
                if (t.candidate(s, q, n, whole, limit)) |hit| {
                    s.counters.disk_hits += 1;
                    return hit;
                }
                if (whole == 0 or whole <= q.longer_than) return null;
                whole -= block;
                n = n.edge.parent.?;
            }
        }
        s.counters.disk_lookups -= 1;
        s.unlockS();
        const hit = s.lookupScan(q);
        s.lockS();
        return hit;
    }

    fn lookupScan(s: *Store, q: Query) ?Hit {
        const gpa = s.gpa;
        const block = s.cfg.limits.block_tokens;
        var need: usize = 0;
        {
            s.lockS();
            defer s.unlockS();
            s.counters.disk_lookups += 1;
            var it = s.points.valueIterator();
            while (it.next()) |pp| if (eligible(pp.*, q)) {
                need = @max(need, pp.*.chain.len);
            };
        }
        const chain = gpa.alloc(Digest, need) catch return null;
        defer gpa.free(chain);
        var prev = format.chainSeed(q.prefix_tag);
        for (chain, 0..) |*d, i| {
            var h = std.crypto.hash.sha2.Sha256.init(.{});
            h.update(&prev);
            h.update(std.mem.sliceAsBytes(q.keyed[i * block .. (i + 1) * block]));
            h.final(&prev);
            d.* = prev;
        }
        s.lockS();
        defer s.unlockS();
        var best: ?*Point = null;
        var it = s.points.valueIterator();
        while (it.next()) |pp| {
            const p = pp.*;
            if (!eligible(p, q) or p.chain.len > chain.len) continue;
            if (best != null and (p.at < best.?.at or (p.at == best.?.at and p.used <= best.?.used))) continue;
            var same = true;
            for (p.chain, chain[0..p.chain.len]) |a, b| if (!std.mem.eql(u8, &a, &b)) {
                same = false;
                break;
            };
            if (!same) continue;
            const whole = p.chain.len * block;
            if (!std.mem.eql(u32, p.tail, q.keyed[whole..p.at])) continue;
            if (!mediaMatch(p, q.media)) continue;
            if (!s.complete_(p)) continue;
            best = p;
        }
        const b = best orelse return null;
        s.counters.disk_hits += 1;
        return .{ .key = b.key, .at = b.at, .shared = b.shared, .group = b.group, .part = b.lineage.part };
    }

    fn eligible(p: *const Point, q: Query) bool {
        if (p.prefix_tag != q.prefix_tag or p.at <= q.longer_than or p.at > q.max_at or p.at > q.keyed.len) return false;
        return q.grid == 0 or p.at % q.grid == 0;
    }

    fn mediaMatch(p: *const Point, media: []const Media) bool {
        var i: usize = 0;
        for (media) |m| {
            if (m.start >= p.at) continue;
            if (i >= p.media.len or !p.media[i].eql(m)) return false;
            i += 1;
        }
        return i == p.media.len;
    }

    fn complete_(s: *Store, p: *const Point) bool {
        if (s.chunk != null) return !p.removed;
        for (p.blocks) |b| if (!s.have.contains(b.name)) return false;
        return true;
    }

    /// Whether this rank holds `key` complete (manifest, ids, small state, every block): what a rank answers to
    /// the all-rank presence check.
    /// Rank 0 asks rank_wire's `has` with the point digest in the ordered stream; every rank answers with this, and
    /// nobody reads unless all hold it.
    pub fn presence(s: *Store, key: Digest) bool {
        s.lockS();
        defer s.unlockS();
        const p = s.points.get(key) orelse return false;
        return s.complete_(p);
    }

    /// The part salt of the point `key` this rank holds (null inside: a part-less point), or null when it holds none.
    /// An owner-sharded rank checks it against the part a restore names: the same ids kept from another part are
    /// other bytes here.
    pub fn partOf(s: *Store, key: Digest) ?struct { part: ?u32 } {
        s.lockS();
        defer s.unlockS();
        const p = s.points.get(key) orelse return null;
        return .{ .part = p.lineage.part };
    }

    /// `key` was used now (its manifest's time follows, on the writer).
    pub fn touch(s: *Store, key: Digest) void {
        s.lockS();
        defer s.unlockS();
        const p = s.points.get(key) orelse return;
        p.used = s.now();
        s.queue(.{ .touch = .{ .key = key, .ns = p.used } });
    }

    /// Makes a stored point a shared prefix, durably (its manifest rewritten on the writer).
    pub fn markShared(s: *Store, key: Digest) void {
        s.lockS();
        defer s.unlockS();
        if (s.points.get(key)) |p| {
            if (!p.shared) {
                p.shared = true;
                s.counters.shared_marked += 1;
                s.queue(.{ .shared = key });
            }
        } else if (s.waiting.get(key)) |j| j.point.shared = true;
    }

    // -- reads (engine thread, readers) --------------------------------------------------------------------------
    pub const BeginError = error{ Missing, NoSlot, TooMany, OutOfMemory };

    /// Starts reading point `key`: its small state into a restore slot and its blocks, in order, into read slots as
    /// they come free (several restores share the slots fairly). The point is pinned against eviction until
    /// `endRead`. NoSlot / TooMany: defer the restore.
    pub fn beginRead(s: *Store, key: Digest) BeginError!ReadId {
        const gpa = s.gpa;
        s.lockS();
        defer s.unlockS();
        const p = s.points.get(key) orelse return error.Missing;
        if (!s.complete_(p)) return error.Missing;
        if (s.liveReads() >= s.cfg.max_reads) {
            s.counters.read_deferred += 1;
            return error.TooMany;
        }
        const id = s.next_id;
        const small_slot = s.slots.take(.restore, id) orelse {
            s.counters.read_deferred += 1;
            return error.NoSlot;
        };
        errdefer s.slots.give(small_slot);
        const r = try gpa.create(ReadJob);
        errdefer gpa.destroy(r);
        const n: u32 = @intCast(p.blocks.len);
        r.* = .{ .id = id, .point = p, .total = n, .state = try gpa.alloc(ReadJob.BState, n), .slot = undefined, .small_slot = small_slot, .t0 = std.Io.Clock.awake.now(s.io).toNanoseconds() };
        errdefer gpa.free(r.state);
        r.slot = try gpa.alloc(Slot, n);
        errdefer gpa.free(r.slot);
        @memset(r.state, .idle);
        if (s.chunk) |ch| {
            const held_extents = try gpa.alloc(backend.PinnedExtent, p.blocks.len + 1);
            errdefer gpa.free(held_extents);
            var held: usize = 0;
            errdefer for (held_extents[0..held]) |pin| ch.ce.unpin(pin.pos);
            for (p.blocks, 0..) |b, i| {
                held_extents[i] = ch.ce.pinBlock(b.name) orelse return error.Missing;
                held += 1;
                if (held_extents[i].logical_len != b.bytes or held_extents[i].crc != b.crc or held_extents[i].aligned_len > s.block_slot) return error.Missing;
            }
            const small = ch.ce.pinSmall(key) orelse return error.Missing;
            held_extents[n] = small;
            held += 1;
            if (small.logical_len != p.small_bytes or small.crc != p.small_crc or small.aligned_len > s.small_slot) return error.Missing;
            r.extents = held_extents;
        }
        errdefer {
            for (r.extents) |ext| s.chunk.?.ce.unpin(ext.pos);
            gpa.free(r.extents);
        }
        try s.reads.append(gpa, r);
        errdefer _ = s.reads.pop();
        const gop = try s.reading.getOrPut(gpa, key);
        gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
        p.pins += 1;
        s.next_id += 1;
        p.used = s.now();
        s.queue(.{ .touch = .{ .key = key, .ns = p.used } });
        if (s.chunk != null and p.small_bytes == 0) {
            if (p.small_crc == s.read_crc.checksum(&.{}) and s.validSections(p, &.{})) {
                r.small = .ready;
            } else {
                r.small = .failed;
                r.err = .small;
                s.counters.crc_errors += 1;
            }
        } else {
            r.disk += 1;
            s.rtasks.append(gpa, .{ .job = r, .index = null, .slot = small_slot }) catch {
                r.disk -= 1;
                r.small = .failed;
                r.err = .io;
            };
        }
        s.assign();
        s.rwork.broadcast(s.io);
        return id;
    }

    fn readJob(s: *Store, id: ReadId) ?*ReadJob {
        for (s.reads.items) |r| if (r.id == id and !r.ended) return r;
        return null;
    }

    /// Whether beginRead would refuse for capacity now (TooMany: max_reads in flight; NoSlot: no restore slot free),
    /// changing nothing: a tier asks before the prompt cache makes room for a restore (Tier.VTable.full).
    pub fn readsFull(s: *Store) bool {
        s.lockS();
        defer s.unlockS();
        return s.liveReads() >= s.cfg.max_reads or s.slots.available(.restore) == 0;
    }

    fn liveReads(s: *Store) usize {
        var n: usize = 0;
        for (s.reads.items) |r| n += @intFromBool(!r.ended);
        return n;
    }

    /// Lock held: free read slots go to the next blocks of the restores in flight, each to the restore holding the
    /// fewest slots (ties in turn), so one large restore cannot keep another waiting for the whole ring.
    fn assign(s: *Store) void {
        const n = s.reads.items.len;
        while (s.slots.available(.read) > 0 and n > 0) {
            var pick: ?*ReadJob = null;
            for (0..n) |k| {
                const r = s.reads.items[(s.read_turn + k) % n];
                if (r.ended or r.err != null or r.next_assign >= r.total) continue;
                if (pick == null or r.held < pick.?.held) pick = r;
            }
            const r = pick orelse break;
            s.read_turn +%= 1;
            const slot = s.slots.take(.read, r.id) orelse break;
            const i = r.next_assign;
            r.next_assign += 1;
            r.state[i] = .reading;
            r.slot[i] = slot;
            r.disk += 1;
            r.held += 1;
            s.rtasks.append(s.gpa, .{ .job = r, .index = i, .slot = slot }) catch {
                r.disk -= 1;
                r.held -= 1;
                r.state[i] = .failed;
                r.err = .io;
                s.slots.give(slot);
                continue;
            };
        }
        s.rwork.broadcast(s.io);
    }

    fn giveRead(s: *Store, r: *ReadJob, slot: Slot) void {
        s.slots.give(slot);
        r.held -= 1;
    }

    fn popRead(s: *Store) RTask {
        const t = s.rtasks.items[s.rtask_head];
        s.rtask_head += 1;
        if (s.rtask_head == s.rtasks.items.len) {
            s.rtasks.clearRetainingCapacity();
            s.rtask_head = 0;
        }
        return t;
    }

    fn skipRead(s: *Store, t: RTask) bool {
        const r = t.job;
        if (!r.ended and (r.err == null or t.index == null)) return false;
        if (t.index) |i| {
            s.giveRead(r, t.slot);
            r.state[i] = .failed;
        } else s.slots.give(t.slot);
        r.disk -= 1;
        s.maybeFreeRead(r);
        s.assign();
        s.done.broadcast(s.io);
        return true;
    }

    fn validSections(s: *Store, p: *const Point, bytes: []const u8) bool {
        for (p.sections) |sec| {
            const crc = if (sec.offset == 0 and sec.len == bytes.len) p.small_crc else s.read_crc.checksum(bytes[sec.offset..][0..sec.len]);
            if (crc != sec.crc) return false;
        }
        return true;
    }

    const Delivery = struct {
        s: *Store,
        tasks: [aio.max_depth]RTask = undefined,
        ready: [aio.max_depth]bool = @splat(false),
        reader: *aio.AioReader,
        prior: aio.Stats,

        fn account(d: *Delivery) void {
            const stats = &d.s.chunk.?.stats;
            const now_stats = d.reader.stats;
            stats.chunk_aio_batches += now_stats.aio_batches - d.prior.aio_batches;
            stats.chunk_aio_ops += now_stats.aio_ops - d.prior.aio_ops;
            stats.chunk_pread_fallback_ops += now_stats.pread_fallback_ops - d.prior.pread_fallback_ops;
            d.prior = now_stats;
        }

        fn verified(ctx: ?*anyopaque, i: usize) anyerror!void {
            const d: *Delivery = @ptrCast(@alignCast(ctx.?));
            const t = d.tasks[i];
            const s = d.s;
            // disk owns this job and slot until finish, even after endRead.
            const valid = t.index != null or s.validSections(t.job.point, s.slots.bytes(t.slot)[0..t.job.point.small_bytes]);
            s.lockS();
            defer s.unlockS();
            d.account();
            d.ready[i] = true;
            s.finishChunk(t, if (valid) {} else error.Damaged);
        }
    };

    fn finishChunk(s: *Store, t: RTask, result: BlockReadError!void) void {
        const r = t.job;
        if (t.index != null) {
            s.finishBlock(t, result);
        } else {
            r.disk -= 1;
            if (r.ended) {
                s.slots.give(t.slot);
                s.maybeFreeRead(r);
                s.assign();
            } else if (result) |_| {
                r.small = .ready;
            } else |err| {
                r.small = .failed;
                if (r.err == null) r.err = if (err == error.Damaged) .small else .io;
                if (err == error.Damaged) s.counters.crc_errors += 1;
            }
        }
        s.done.broadcast(s.io);
    }

    fn chunkReaderLoop(s: *Store, ch: *ChunkStore) void {
        // Exactly one worker owns an active context. In fallback mode each
        // worker has private counters and no context or scratch to share.
        var fallback: aio.AioReader = undefined;
        const reader = if (ch.stats.chunk_aio_active) &ch.reader else blk: {
            fallback = ch.reader;
            break :blk &fallback;
        };
        s.lockS();
        defer s.unlockS();
        while (true) {
            while (s.rtask_head >= s.rtasks.items.len and !s.stopping) s.rwork.waitUncancelable(s.io, &s.mutex);
            if (s.stopping) return;
            var delivery: Delivery = .{ .s = s, .reader = reader, .prior = reader.stats };
            var ops: [aio.max_depth]aio.ReadOp = undefined;
            var n: usize = 0;
            const limit: usize = if (reader.stats.aio_active) ops.len else 1;
            while (n < limit and s.rtask_head < s.rtasks.items.len) {
                // A failed batch must not fail another restore.
                if (n != 0 and s.rtasks.items[s.rtask_head].job != delivery.tasks[0].job) break;
                const t = s.popRead();
                if (s.skipRead(t)) continue;
                const ext = t.job.extents[t.index orelse t.job.total];
                delivery.tasks[n] = t;
                ops[n] = .{
                    .fd = ext.fd,
                    .direct = ext.direct,
                    .offset = ext.offset,
                    .buf = s.slots.bytes(t.slot),
                    .logical_len = ext.logical_len,
                    .aligned_len = ext.aligned_len,
                    .expected_crc = ext.crc,
                };
                n += 1;
            }
            if (n == 0) continue;
            var failed: ?usize = null;
            s.unlockS();
            const result = reader.readBatch(ops[0..n], .{
                .ctx = &delivery,
                .on_complete = Delivery.verified,
                .failed_index = &failed,
            });
            s.lockS();
            delivery.account();
            if (result) |_| {} else |err| {
                // All unreported buffers are ours again after the error drain.
                // Attribute corruption only to the actual failing descriptor.
                if (failed) |i| {
                    delivery.ready[i] = true;
                    s.finishChunk(delivery.tasks[i], if (err == error.CrcMismatch or err == error.EndOfFile) error.Damaged else error.Io);
                }
                for (delivery.tasks[0..n], 0..) |t, i| {
                    if (!delivery.ready[i]) s.finishChunk(t, error.Io);
                }
                if (s.slots.available(.read) > 0) s.assign();
            }
        }
    }

    fn readerLoop(s: *Store) void {
        if (s.chunk) |ch| return s.chunkReaderLoop(ch);
        // Slot descriptors are immutable until stopThreads joins every reader. Only this worker touches its ring.
        var reader = spill_uring.Reader.init(s.gpa, s.slots.mem[@backingInt(slots_mod.Pool.read)], s.cfg.uring_reads);
        defer reader.deinit();
        if (s.cfg.uring_reads) std.log.info("spill_uring rank={d} mode={t}", .{ s.cfg.rank, reader.mode });
        s.lockS();
        defer s.unlockS();
        while (true) {
            while (s.rtask_head >= s.rtasks.items.len and !s.stopping) s.rwork.waitUncancelable(s.io, &s.mutex);
            if (s.stopping) break;
            const t = s.popRead();
            if (s.skipRead(t)) continue;
            const r = t.job;
            const buf = s.slots.bytes(t.slot);
            if (t.index) |i| {
                if (reader.mode != .sequential) {
                    s.batchRead(&reader, t);
                } else {
                    const b = r.point.blocks[i];
                    s.unlockS();
                    const got = s.readBlock(b, buf);
                    s.lockS();
                    s.finishBlock(t, got);
                }
            } else {
                s.unlockS();
                const ok = s.readSmall(r.point, buf);
                s.lockS();
                r.disk -= 1;
                if (r.ended) {
                    s.slots.give(t.slot);
                    s.maybeFreeRead(r);
                    s.assign();
                } else if (ok) r.small = .ready else {
                    r.small = .failed;
                    if (r.err == null) r.err = .small;
                    s.counters.crc_errors += 1;
                }
            }
            s.done.broadcast(s.io);
        }
    }

    const BlockReadError = error{ Missing, Damaged, Io };

    fn finishBlock(s: *Store, t: RTask, result: BlockReadError!void) void {
        const r = t.job;
        const i = t.index.?;
        r.disk -= 1;
        if (r.ended) {
            s.giveRead(r, t.slot);
            r.state[i] = .failed;
            s.maybeFreeRead(r);
            s.assign();
        } else if (result) |_| {
            r.state[i] = .ready;
        } else |e| {
            r.state[i] = .failed;
            s.giveRead(r, t.slot);
            s.readFailed(r, r.point.blocks[i].name, e);
        }
    }

    /// Starts and returns locked. Stop at a small-state task so it keeps its place in the FIFO.
    fn batchRead(s: *Store, reader: *spill_uring.Reader, first: RTask) void {
        var tasks: [spill_uring.depth]RTask = undefined;
        tasks[0] = first;
        var n: usize = 1;
        // Each reader also checks its blocks' CRCs. Share a window of ready slots across workers
        // so one submission cannot serialize every checksum and leave the other readers idle.
        const readers = @max(1, s.cfg.readers);
        const per_reader = std.math.divCeil(usize, reader.buffers.len, readers) catch unreachable;
        // Long checksum runs also delay the first ready block. With several workers, hand off
        // roughly 2 MiB at a time (at least a pair of blocks) while the other workers keep reading.
        const window = if (readers == 1) tasks.len else @min(per_reader, (2 << 20) / s.block_slot);
        const limit = @min(tasks.len, @max(2, window));
        while (n < limit and s.rtask_head < s.rtasks.items.len) {
            if (s.rtasks.items[s.rtask_head].index == null) break;
            const t = s.popRead();
            if (s.skipRead(t)) continue;
            tasks[n] = t;
            n += 1;
        }
        s.unlockS();

        var results: [spill_uring.depth]BlockReadError!void = undefined;
        var blocks: [spill_uring.depth]spill_uring.Block = undefined;
        var indices: [spill_uring.depth]usize = undefined;
        var k: usize = 0;
        const mode = reader.mode;
        {
            defer for (blocks[0..k]) |*b| b.file.close();
            for (tasks[0..n], 0..) |t, i| {
                const b = t.job.point.blocks[t.index.?];
                const f = s.openBlock(b) catch |err| {
                    results[i] = err;
                    continue;
                };
                // assign takes a distinct read slot per task; disk and held keep it pinned through completion.
                for (blocks[0..k]) |pending| std.debug.assert(pending.slot != t.slot.index);
                indices[k] = i;
                blocks[k] = .{ .file = f, .slot = t.slot.index, .len = @intCast(b.bytes) };
                k += 1;
            }
            reader.read(blocks[0..k]);
            for (blocks[0..k], indices[0..k]) |block, i| {
                const t = tasks[i];
                results[i] = if (block.err) |e| readError(e) else s.checkBlock(block.file, t.job.point.blocks[t.index.?], reader.buffers[block.slot]);
            }
        }

        if (reader.mode != mode) std.log.info("spill_uring rank={d} mode={t} (read fallback)", .{ s.cfg.rank, reader.mode });
        s.lockS();
        if (reader.completed > 0) {
            if (s.counters.uring_batches == 0) std.log.info("spill_uring rank={d} first completion mode={t} blocks={d}", .{ s.cfg.rank, mode, reader.completed });
            s.counters.uring_blocks += reader.completed;
            if (mode == .fixed) s.counters.uring_fixed_blocks += reader.completed;
            s.counters.uring_batches += 1;
        }
        for (tasks[0..n], results[0..n]) |t, result| s.finishBlock(t, result);
        if (s.slots.available(.read) > 0) s.assign();
    }

    fn openBlock(s: *Store, b: format.BlockRef) BlockReadError!direct_io.File {
        var nb: [80]u8 = undefined;
        var f = fsio.openRead(s.blocks_fd, blockName(&nb, &b.name), s.cfg.direct and !s.hooks.no_direct) catch |e| return if (e == error.Missing) error.Missing else error.Io;
        errdefer f.close();
        const st = fsio.statFd(f.fd) catch return error.Io;
        if (st.size != b.bytes) return error.Damaged;
        return f;
    }

    fn readError(e: anyerror) BlockReadError {
        return if (e == error.EndOfFile) error.Damaged else error.Io;
    }

    fn checkBlock(s: *Store, f: direct_io.File, b: format.BlockRef, buf: slots_mod.Buffer) BlockReadError!void {
        if (!f.direct) fsio.dropPages(&s.hooks, f.fd, "block");
        if (s.read_crc.checksum(buf[0..@intCast(b.bytes)]) != b.crc) return error.Damaged;
    }

    fn readBlock(s: *Store, b: format.BlockRef, buf: slots_mod.Buffer) BlockReadError!void {
        var f = try s.openBlock(b);
        defer f.close();
        _ = f.read(buf, 0, @intCast(b.bytes)) catch |e| return readError(e);
        try s.checkBlock(f, b, buf);
    }

    fn readSmall(s: *Store, p: *const Point, buf: slots_mod.Buffer) bool {
        var nb: [80]u8 = undefined;
        var f = fsio.openRead(s.points_fd, pointName(&nb, &p.key, ".st"), s.cfg.direct and !s.hooks.no_direct) catch return false;
        defer f.close();
        const st = fsio.statFd(f.fd) catch return false;
        if (st.size != p.small_bytes) return false;
        const len: usize = @intCast(p.small_bytes);
        if (len == 0) return p.small_crc == s.read_crc.checksum(&.{});
        _ = f.read(buf, 0, len) catch return false;
        if (!f.direct) fsio.dropPages(&s.hooks, f.fd, "small");
        const whole = s.read_crc.checksum(buf[0..len]);
        if (whole != p.small_crc) return false;
        for (p.sections) |sec| {
            // dsv41.small covers the whole snapshot. Reuse that scan, but still
            // check both recorded CRCs independently. Other ranges need their own scan.
            const crc = if (s.read_crc != .scalar and sec.offset == 0 and sec.len == len)
                whole
            else
                s.read_crc.checksum(buf[@intCast(sec.offset)..][0..@intCast(sec.len)]);
            if (crc != sec.crc) return false;
        }
        return true;
    }

    fn recordFailedName(s: *Store, r: *ReadJob, names: *std.ArrayList(Digest), name: Digest) void {
        // readFailure lends these names until endRead. Once a job fails only its already-held slots can
        // report more failures; allocate that bound once so later workers cannot invalidate a lent slice.
        if (names.capacity == 0) names.ensureTotalCapacity(s.gpa, @min(r.total, s.slots.count(.read))) catch return;
        names.appendAssumeCapacity(name);
    }

    fn readFailed(s: *Store, r: *ReadJob, name: Digest, e0: BlockReadError) void {
        const e = if (mut(.lost_is_damage) and e0 == error.Missing) error.Damaged else e0;
        switch (e) {
            error.Missing => {
                s.recordFailedName(r, &r.lost, name);
                s.counters.missing_errors += 1;
                if (r.err == null) r.err = .missing;
            },
            error.Damaged => {
                s.recordFailedName(r, &r.bad, name);
                s.counters.crc_errors += 1;
                if (r.err == null) r.err = .damaged;
            },
            error.Io => if (r.err == null) {
                r.err = .io;
            },
        }
    }

    /// Between rounds: `id`'s next blocks read and checked, in order, before block `upto` (null: all), at most
    /// `out.len`. The engine copies each into the destination and calls `readRelease` once that copy completed
    /// (a slot goes back to the readers then). `.waiting`: the next block is not read yet.
    pub fn readReady(s: *Store, id: ReadId, upto: ?u32, out: []ReadyBlock) struct { n: usize, status: ReadStatus } {
        s.lockS();
        defer s.unlockS();
        const r = s.readJob(id) orelse return .{ .n = 0, .status = .failed };
        const stop = if (mut(.loadpart_past_upto)) r.total else @min(upto orelse r.total, r.total);
        var n: usize = 0;
        while (r.next_hand < stop and n < out.len) {
            const i = r.next_hand;
            switch (r.state[i]) {
                .ready => {},
                .failed => return .{ .n = n, .status = .failed },
                else => break,
            }
            r.state[i] = .handed;
            r.next_hand += 1;
            const b = r.point.blocks[i];
            out[n] = .{ .index = i, .first = i * s.cfg.limits.block_tokens, .tokens = b.tokens, .data = s.slots.bytes(r.slot[i])[0..@intCast(b.bytes)], .slot = r.slot[i] };
            s.counters.loaded_bytes += b.bytes;
            n += 1;
        }
        if (r.err != null and r.next_hand < stop and r.state[r.next_hand] != .ready) return .{ .n = n, .status = .failed };
        if (r.next_hand >= r.total) return .{ .n = n, .status = .done };
        if (r.next_hand >= stop) return .{ .n = n, .status = .done };
        return .{ .n = n, .status = if (r.state[r.next_hand] == .ready) .more else .waiting };
    }

    /// The engine's copy out of `slot` completed: it goes back to the readers.
    pub fn readRelease(s: *Store, slot: Slot) void {
        s.lockS();
        defer s.unlockS();
        const holder = s.slots.holder(slot);
        for (s.reads.items) |r| if (r.id == holder) {
            r.held -= 1;
            break;
        };
        s.slots.give(slot);
        if (holder != 0) for (s.reads.items) |r| if (r.id == holder) {
            s.maybeFreeRead(r);
            break;
        };
        s.assign();
    }

    /// The engine's way to recycle slots while it waits: it polls its copies' events and calls `readRelease`.
    pub const Recycler = struct {
        ctx: ?*anyopaque = null,
        recycle: ?*const fn (ctx: ?*anyopaque) void = null,
    };

    /// The follower copies up to rank 0's copied-block boundary with this, its slots recycled by its events.
    /// A follower (or an idle engine) waiting for block `index` of `id`, at most `timeout_ns`: it gives back the read
    /// slots its own copies held before each wait (PR 124: a rank whose peer failed early, with more blocks left
    /// than read slots, waited for ever on a block the reader had no slot for). True once it is read, false when
    /// the read failed, was cancelled, or the time ran out.
    pub fn readAwait(s: *Store, id: ReadId, index: u32, timeout_ns: u64, rc: Recycler) bool {
        const deadline = std.Io.Clock.awake.now(s.io).toNanoseconds() + timeout_ns;
        while (true) {
            if (rc.recycle) |f| if (!mut(.hang_no_recycle_in_wait)) f(rc.ctx);
            s.lockS();
            const r = s.readJob(id) orelse {
                s.unlockS();
                return false;
            };
            if (index >= r.total) {
                s.unlockS();
                return false;
            }
            const st = r.state[index];
            if (st == .ready or st == .handed) {
                s.unlockS();
                return true;
            }
            if (st == .failed or r.ended or (r.err != null and st == .idle)) {
                s.unlockS();
                return false;
            }
            const left = deadline - std.Io.Clock.awake.now(s.io).toNanoseconds();
            if (left <= 0) {
                s.unlockS();
                return false;
            }
            s.done.waitTimeout(s.io, &s.mutex, .{ .duration = .{ .raw = .fromNanoseconds(@min(left, 20 * std.time.ns_per_ms)), .clock = .awake } }) catch {};
            s.unlockS();
        }
    }

    /// The small state once read and checked (null: not yet, or failed: see `readFailure`).
    pub fn readSmallView(s: *Store, id: ReadId) ?SmallView {
        s.lockS();
        defer s.unlockS();
        const r = s.readJob(id) orelse return null;
        if (r.small != .ready) return null;
        return .{ .bytes = s.slots.bytes(r.small_slot)[0..@intCast(r.point.small_bytes)], .sections = r.point.sections };
    }

    pub const Failure = struct { err: ?ReadError, bad: []const Digest, lost: []const Digest };

    /// Why `id` failed: the blocks whose bytes are damaged (`bad`) or whose names are gone (`lost`). Valid until
    /// `endRead`.
    pub fn readFailure(s: *Store, id: ReadId) Failure {
        s.lockS();
        defer s.unlockS();
        const r = s.readJob(id) orelse return .{ .err = .cancelled, .bad = &.{}, .lost = &.{} };
        return .{ .err = r.err, .bad = r.bad.items, .lost = r.lost.items };
    }

    pub const EndError = error{ Unknown, Incomplete, Failed, OutOfMemory };

    /// How a restore ends: every rank agreed and copied it (`commit`), it failed on some rank (`abort`: counted as
    /// a failed restore), or its request went away (`cancel`).
    pub const Outcome = enum { commit, abort, cancel };

    /// `.commit` only after every rank reported validation for the transaction (rank 0 publishes the entry then); a
    /// link or rank failure ends the pair instead (no local fallback).
    /// Ends restore `id`. `.commit`: every block was handed and copied and every rank agreed; the restore counts and
    /// its point's lineage comes back (gpa-owned); an incomplete or failed one refuses to commit and stays open for
    /// the caller to abort. Otherwise (`.abort`, `.cancel`) its reads stop: slots of blocks
    /// still being read come back once their reads end. The engine must have released every handed slot's copy
    /// (or will, through `readRelease`) and finished with the small state before calling this.
    pub fn endRead(s: *Store, id: ReadId, outcome: Outcome) EndError!?ReadDone {
        s.lockS();
        defer s.unlockS();
        const r = s.readJob(id) orelse return error.Unknown;
        var done: ?ReadDone = null;
        var result: EndError!?ReadDone = null;
        if (outcome == .commit) {
            if (r.err != null) {
                result = error.Failed;
            } else if (r.next_hand < r.total or r.small != .ready) {
                result = error.Incomplete;
            } else {
                const p = r.point;
                const lineage = p.lineage.clone(s.gpa) catch return error.OutOfMemory;
                done = .{ .prefix_tag = p.prefix_tag, .key = p.key, .at = p.at, .shared = p.shared, .group = p.group, .has_raw = p.has_raw, .lineage = lineage, .origin = p.origin };
                s.counters.loaded += 1;
                s.counters.loaded_tokens += p.at;
                result = done;
            }
            if (done == null) return result; // nothing ended: the caller aborts it next
        } else if (outcome == .abort) s.counters.load_failed += 1;
        r.ended = true;
        if (r.small != .queued) s.slots.give(r.small_slot); // (else its reader gives it back)
        if (s.reading.getPtr(r.point.key)) |v| {
            v.* -= 1;
            if (v.* == 0) _ = s.reading.remove(r.point.key);
        }
        // blocks read but never handed: their slots back now (a block still reading gives its own back)
        for (r.state, 0..) |st, i| if (st == .ready) {
            s.giveRead(r, r.slot[i]);
            r.state[i] = .failed;
        };
        s.maybeFreeRead(r);
        s.assign();
        return done;
    }

    fn maybeFreeRead(s: *Store, r: *ReadJob) void {
        if (!r.ended or r.disk != 0 or r.held != 0) return;
        for (s.reads.items, 0..) |x, k| if (x == r) {
            _ = s.reads.orderedRemove(k);
            break;
        };
        const p = r.point;
        p.pins -= 1;
        if (p.pins == 0 and p.removed) p.deinit(s.gpa);
        s.freeRead(r);
    }

    /// Every rank, when a restore of `key` failed on some rank (each rank passes its own `readFailure` lists: the
    /// abort carries only that the point is forgotten, spill_tier rxEnd): the point goes, and so do the blocks in `bad`
    /// (damaged bytes: every name linked to their inode too) and in `lost` (a name whose file is gone: that name
    /// only), with every point naming one of them.
    pub fn forget(s: *Store, key: Digest, bad: []const Digest, lost: []const Digest) void {
        const gpa = s.gpa;
        s.lockS();
        defer s.unlockS();
        if (s.chunk) |ch| {
            for (bad) |name| {
                const b = ch.committed.get(name) orelse continue;
                const mark = ch.damaged.getOrPut(gpa, b.sha) catch {
                    s.crashed = true;
                    continue;
                };
                // Revoke prior captures before the tombstones. A fresh keep
                // behind them must not deduplicate against a staged alias.
                if (!mark.found_existing) s.queue(.{ .abort_damaged = b.sha });
            }
        }
        var gone: std.AutoHashMapUnmanaged(Digest, void) = .empty;
        defer gone.deinit(gpa);
        for (bad) |b| {
            gone.put(gpa, b, {}) catch {};
            if (mut(.damage_not_widened)) continue;
            if (s.have.get(b)) |info| if (s.inodes.get(info.ino)) |ino| {
                for (ino.names.items) |nm| gone.put(gpa, nm, {}) catch {};
            };
        }
        if (!mut(.lost_names_kept)) for (lost) |b| gone.put(gpa, b, {}) catch {};
        var drop: std.ArrayList(Digest) = .empty;
        defer drop.deinit(gpa);
        drop.append(gpa, key) catch {};
        var it = s.points.iterator();
        while (it.next()) |e| {
            if (std.mem.eql(u8, e.key_ptr, &key)) continue;
            if (s.chunk) |ch| {
                if (ch.damagedBlock(e.value_ptr.*)) {
                    drop.append(gpa, e.key_ptr.*) catch {};
                    continue;
                }
            }
            for (e.value_ptr.*.blocks) |b| if (gone.contains(b.name)) {
                drop.append(gpa, e.key_ptr.*) catch {};
                break;
            };
        }
        // every one goes, read or not: a point being read is unlisted now and freed when its last read ends (those
        // reads fail on the names dropped below); left listed, it would stay incomplete, hidden from lookups, holding
        // its files, and claim its key as stored for ever
        for (drop.items) |k| {
            if (mut(.forget_skips_reading) and s.reading.contains(k) and !std.mem.eql(u8, &k, &key)) continue;
            s.remove(k, "dropped");
        }
        if (s.chunk != null) return;
        var git = gone.keyIterator();
        while (git.next()) |b| s.dropBlock(b.*);
    }

    /// A read-side fairness helper (0110's step between rounds): one time budget shared by every restore in flight,
    /// each pause starting with the next restore in turn. `copy` takes one ready block (the engine's H2D copy and
    /// event) and returns false to stop. Blocks copied.
    pub fn stepReads(s: *Store, ids: []const ReadId, turn: *usize, budget_ns: u64, ctx: ?*anyopaque, copy: *const fn (ctx: ?*anyopaque, id: ReadId, b: ReadyBlock) bool) usize {
        if (ids.len == 0) return 0;
        const deadline = std.Io.Clock.awake.now(s.io).toNanoseconds() + budget_ns;
        const k = if (mut(.budget_same_first)) 0 else turn.* % ids.len;
        turn.* +%= 1;
        var n: usize = 0;
        for (0..ids.len) |x| {
            const id = ids[(k + x) % ids.len];
            const own = std.Io.Clock.awake.now(s.io).toNanoseconds() + budget_ns;
            while (std.Io.Clock.awake.now(s.io).toNanoseconds() < (if (mut(.budget_each_read)) own else deadline)) {
                var one: [1]ReadyBlock = undefined;
                const got = s.readReady(id, null, &one);
                if (got.n == 0) break;
                n += 1;
                if (!copy(ctx, id, one[0])) return n;
            }
        }
        return n;
    }

    // -- status ----------------------------------------------------------------------------------------------------
    pub fn chunkStats(s: *Store) ChunkStats {
        s.lockS();
        defer s.unlockS();
        const ch = s.chunk orelse return .{};
        var stats = ch.stats;
        if (ch.compactor) |w| {
            const compact = w.stats();
            stats.chunk_compact_groups = compact.groups;
            stats.chunk_compact_moved = compact.moved;
            stats.chunk_compact_reclaimed_bytes = compact.reclaimed_bytes;
            stats.chunk_compact_errors = compact.errors;
        }
        return stats;
    }

    pub fn counts(s: *Store) Counters {
        s.lockS();
        defer s.unlockS();
        var x = s.counters;
        x.points = s.points.count();
        x.blocks = if (s.chunk != null) s.refs.count() else s.have.count();
        x.stored_bytes = s.stored_bytes;
        x.queued_bytes = s.queued_bytes;
        x.pending_jobs = s.jobs_by_id.count();
        x.reads = s.reads.items.len;
        x.staging_bytes = s.slots.heldBytes();
        x.staging_peak_bytes = s.slots.peakBytes();
        x.disk_free_bytes = s.disk_free;
        return x;
    }

    /// Reads the file system's free bytes now (the writer refreshes them after every write and deletion).
    pub fn refreshDiskFree(s: *Store) void {
        const free = fsio.diskFree(&s.hooks, s.diskFd());
        s.lockS();
        defer s.unlockS();
        s.disk_free = free;
    }

    /// Whether a test's simulated crash stopped the writer.
    pub fn isCrashed(s: *Store) bool {
        s.lockS();
        defer s.unlockS();
        return s.crashed;
    }

    pub const Summary = struct {
        conversations: u64 = 0,
        shared_states: u64 = 0,
        forks: u64 = 0,
        turns_kept_max: u64 = 0,
        conversation_bytes_max: u64 = 0,
        conversation_tokens_max: u64 = 0,
    };

    /// What the store holds by conversation (for /health): conversations, shared states, abandoned forks, the most
    /// states on one active path, the largest conversation's own bytes and tokens.
    pub fn summary(s: *Store) Summary {
        const gpa = s.gpa;
        s.lockS();
        defer s.unlockS();
        var out: Summary = .{};
        var t = s.tree() catch return out;
        defer t.deinit(gpa);
        var v = s.victims(null) catch return out;
        defer v.deinit(gpa);
        for (v.items) |x| switch (x.why) {
            .pruned_forks => out.forks += 1,
            .pruned_shared => out.shared_states += 1,
            else => {},
        };
        var convs: std.AutoHashMapUnmanaged(usize, void) = .empty;
        defer convs.deinit(gpa);
        for (t.conv) |cv| if (cv) |x| {
            convs.put(gpa, x, {}) catch {};
        };
        out.conversations = convs.count();
        var cit = convs.keyIterator();
        var keys: std.ArrayList(Digest) = .empty;
        defer keys.deinit(gpa);
        while (cit.next()) |cv| {
            keys.clearRetainingCapacity();
            var tokens: u64 = 0;
            for (t.keys, 0..) |k, j| if (t.conv[j] == cv.*) {
                keys.append(gpa, k) catch {};
                tokens = @max(tokens, s.points.get(k).?.at);
            };
            out.conversation_bytes_max = @max(out.conversation_bytes_max, s.convBytes(keys.items));
            out.conversation_tokens_max = @max(out.conversation_tokens_max, tokens);
            // its active path's length (from its newest leaf)
            var newest: ?Digest = null;
            var used: i96 = std.math.minInt(i96);
            for (keys.items) |k| {
                const p = s.points.get(k).?;
                if (p.used > used) {
                    used = p.used;
                    newest = k;
                }
            }
            var len: u64 = 0;
            var cur = newest;
            while (cur) |k| {
                const p = s.points.get(k) orelse break;
                if (p.shared) break;
                len += 1;
                cur = s.parentKey(k);
            }
            out.turns_kept_max = @max(out.turns_kept_max, len);
        }
        return out;
    }
};

// In-memory point fixtures exercise the production index under the store
// mutex without starting disk threads or timing NVMe in the scaling proxy.
fn testStore(a: Allocator, block: u32) Store {
    return .{
        .gpa = a,
        .io = std.testing.io,
        .cfg = .{ .root = "", .rank = 0, .compat = format.zero_digest, .cap_bytes = 1 << 30, .staging = .{}, .limits = .{ .max_tokens = 131072, .block_tokens = block, .block_bytes = 1, .max_small_bytes = 1 } },
        .write_crc = .scalar,
        .read_crc = .scalar,
        .hooks = .{},
        .block_slot = 0,
        .small_slot = 0,
    };
}

fn testPoint(s: *Store, key: []const u32, tag: u64, media: []const Media) !*Point {
    const block = s.cfg.limits.block_tokens;
    const ch = try Store.chainOf(s.gpa, key, block, tag);
    errdefer s.gpa.free(ch);
    return s.makePoint(key, ch, media, .{ .root = @splat(1) }, .{
        .prefix_tag = tag,
        .key = format.pointKeyChainedTagged(ch, key, block, media, tag),
        .at = @intCast(key.len),
        .shared = false,
        .group = 0,
        .created_ns = 0,
        .has_raw = false,
        .mutable_tail = false,
        .origin = null,
    });
}

fn testDropStore(s: *Store) void {
    const a = s.gpa;
    if (s.index) |*t| t.deinit(a);
    var it = s.points.valueIterator();
    while (it.next()) |p| p.*.deinit(a);
    s.points.deinit(a);
    s.parent.deinit(a);
    s.have.deinit(a);
}

test "spill differential on 12000 mutations, bounded lookups, parent links and victim sequences" {
    var rng = std.Random.DefaultPrng.init(250104);
    const rand = rng.random();
    var buf: [128 * 1024]u8 = undefined;
    for (0..100) |batch| {
        var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        var slow = testStore(a, 4);
        defer testDropStore(&slow);
        var fast = testStore(a, 4);
        fast.index = .{};
        defer testDropStore(&fast);
        const stores = [_]*Store{ &slow, &fast };
        var ids: [24]u32 = @splat(1);
        for (0..120) |step| {
            const tag = rand.uintLessThan(u64, 2);
            ids[0] = rand.uintLessThan(u32, 3);
            ids[13] = rand.uintLessThan(u32, 2);
            var img: Media = .{ .start = 6, .len = 1, .digest = @splat(1) };
            img.digest[31] = if (batch % 2 == 0) 0 else rand.uintLessThan(u8, 3);
            ids[6] = format.pictureId(&img.digest, 0);
            const cut = rand.intRangeAtMost(usize, 1, ids.len);
            const media: []const Media = if (cut > 6) &.{img} else &.{};
            if (slow.points.count() >= 32 or (slow.points.count() > 0 and rand.uintLessThan(u8, 3) == 0)) {
                var it = slow.points.keyIterator();
                for (0..rand.uintLessThan(u32, slow.points.count())) |_| _ = it.next();
                const key = it.next().?.*;
                for (stores) |s| {
                    const p = s.points.fetchRemove(key).?.value;
                    s.detach(p);
                    p.deinit(a);
                }
            } else {
                const group = rand.uintLessThan(u64, 6);
                const shared = rand.uintLessThan(u8, 5) == 0;
                for (stores) |s| {
                    const p = try testPoint(s, ids[0..cut], tag, media);
                    if (s.points.get(p.key)) |old| {
                        old.used = step % 7;
                        old.shared = old.shared or shared;
                        p.deinit(a);
                    } else {
                        p.used = step % 7;
                        p.group = group;
                        p.shared = shared;
                        for (p.blocks) |b| {
                            if (step % 11 == 0) continue; // some points are incomplete
                            try s.have.put(a, b.name, .{ .ino = 1, .crc = 0, .bytes = 1, .sha = format.zero_digest });
                        }
                        try s.points.put(a, p.key, p);
                        try s.adopt(p);
                    }
                }
            }
            if (rand.boolean()) img.digest[31] ^= 1;
            const q: Query = .{ .keyed = &ids, .media = &.{img}, .prefix_tag = tag, .grid = rand.uintLessThan(u32, 5), .max_at = rand.uintLessThan(u32, 26), .longer_than = rand.uintLessThan(u32, 9) };
            try std.testing.expectEqualDeep(slow.lookup(q), fast.lookup(q));
            var it = slow.points.keyIterator();
            while (it.next()) |k| try std.testing.expectEqualDeep(slow.parentKey(k.*), fast.parentKey(k.*));
            slow.cfg.turns = rand.uintLessThan(u32, 6);
            fast.cfg.turns = slow.cfg.turns;
            const only = if (step % 4 == 0) rand.uintLessThan(usize, 12) else null;
            var scratch = std.heap.FixedBufferAllocator.init(&buf);
            for (stores) |s| s.gpa = scratch.allocator();
            defer for (stores) |s| {
                s.gpa = a;
            };
            var x = try slow.victims(only);
            defer x.deinit(slow.gpa);
            var y = try fast.victims(only);
            defer y.deinit(fast.gpa);
            try std.testing.expectEqualDeep(x.items, y.items);
        }
    }
}

test "spill prefix scaling" {
    if (!builtin.link_libc or c.getenv("TF_DS_DSA_BENCH") == null) return;
    const a = std.heap.smp_allocator;
    for ([_]usize{ 4096, 32768, 131072 }) |len| {
        var s = testStore(a, 512);
        s.index = .{};
        defer testDropStore(&s);
        const ids = try a.alloc(u32, len);
        defer a.free(ids);
        @memset(ids, 1);
        for ([_]usize{ 100, 1000, 4000 }) |count| {
            for (s.points.count()..count) |j| {
                ids[0] = @intCast(j + 2);
                const p = try testPoint(&s, ids, 0, &.{});
                try s.points.put(a, p.key, p);
                try s.adopt(p);
                try s.parent.put(a, p.key, null); // disjoint conversations for the scan oracle
            }
            ids[0] = 1;
            const indexed = s.index;
            for ([_]bool{ false, true }) |on| {
                s.index = if (on) indexed else null;
                defer s.index = indexed;
                const rounds: usize = if (on) 2048 else 32;
                const start = std.Io.Clock.awake.now(std.testing.io).toNanoseconds();
                for (0..rounds) |_| try std.testing.expect(s.lookup(.{ .keyed = ids, .max_at = @intCast(len) }) == null);
                const ns = std.Io.Clock.awake.now(std.testing.io).toNanoseconds() - start;
                std.debug.print("spill N={d} L={d} fast={} ns/op={d}\n", .{ count, len, on, @divTrunc(ns, rounds) });
                if (len == 4096) {
                    const before = std.Io.Clock.awake.now(std.testing.io).toNanoseconds();
                    for (0..5) |_| {
                        var order = try s.victims(null);
                        defer order.deinit(a);
                        try std.testing.expectEqual(count, order.items.len);
                    }
                    const elapsed = std.Io.Clock.awake.now(std.testing.io).toNanoseconds() - before;
                    std.debug.print("victims N={d} fast={} ns/op={d}\n", .{ count, on, @divTrunc(elapsed, 5) });
                }
            }
        }
    }
}
