//! Zero-copy tree indexer/attention helpers and zero-sync on-GPU Markov tree builder storage.
const std = @import("std");
const cuda = @import("cuda");
const prompt = @import("prompt.zig");
const spec = @import("tree_spec.zig");
const E = prompt.Engine;
const rows_max = spec.max_rows;
const streams_max = spec.max_tree_streams;

pub const Row = extern struct {
    pos: i32,
    mask: i32,
    slot_base: i32,
    parent: i32,
    extent_base: i32,
    q0: i32,
    row0: i32,
    pad: i32 = 0,
};
pub const Leaves = extern struct {
    num_streams: i32 = 0,
    pad: [3]i32 = @splat(0),
    q0: [streams_max]i32 = @splat(0),
    slot_base: [streams_max]i32 = @splat(0),
    row0: [streams_max]i32 = @splat(0),
    leaf_start: [streams_max]i32 = @splat(0),
    leaf_count: [streams_max]i32 = @splat(0),
    leaf_mask: [rows_max]i32 = @splat(0),
    leaf_depth: [rows_max]i32 = @splat(0),
};
pub const StageBuf = extern struct {
    rows: [rows_max]Row = undefined,
    hist_vis: [2][rows_max]i64 = @splat(@splat(0)),
    leaves: Leaves = .{},
};

const Kind = enum(i32) { ring, raw, comp1, comp2, taps };
const Plane = extern struct { src: u64, dst: u64, words: i32, kind: Kind };
const CommitStream = extern struct {
    q0: i32 = 0,
    slot: i32 = 0,
    base: i32 = 0,
    end: i32 = 0,
    n: i32 = 0,
    tap_offset: i32 = 0,
    path: [6]i32 = @splat(0),
};
const Commit = extern struct {
    ring_rows: i32 = 0,
    raw_rows: i32 = 0,
    num_streams: i32 = 0,
    pad: i32 = 0,
    streams: [streams_max]CommitStream = @splat(.{}),
};
pub const Stats = extern struct { val: [4]f32, id: [4]u32, maximum: f32, mass: f32, pad: [2]u32 };

const PoolNode = extern struct { score: f32, prob: f32, token: u32, meta: i32 };
pub const BuildState = extern struct {
    batch_scores: [rows_max]f32,
    batch_pool_idx: [rows_max]i32,
    batch_count: i32,
    primary_batch_slot: i32,
    pool_len: i32,
    pad: i32,
    pool: [80]PoolNode,
    next_level: [64]PoolNode,
    pool_to_tree: [80]i32,
};
pub const BuildWork = extern struct {
    batch_tokens: [rows_max]i64,
    states: [streams_max]BuildState,
};

pub const PackedOut = extern struct {
    len: i32 = 0,
    pad: i32 = 0,
    tokens: [rows_max]u32 = @splat(0),
    p_draft: [rows_max]f32 = @splat(0),
    mask: [rows_max]u16 = @splat(0),
    parents: [rows_max]i8 = @splat(-1),
    depths: [rows_max]u8 = @splat(0),
    ranks: [rows_max]u8 = @splat(0),

    pub fn unpack(p: *const PackedOut, q0: usize, ring_rows: usize) !spec.Tree {
        if (p.len <= 0 or p.len > rows_max) return error.BadTreeFrame;
        if (q0 > std.math.maxInt(usize) - rows_max) return error.BadTreePosition;
        var t: spec.Tree = .{};
        const n: usize = @intCast(p.len);
        t.len = n;
        for (0..n) |r| {
            t.tokens[r] = p.tokens[r];
            t.parents[r] = p.parents[r];
            t.depths[r] = p.depths[r];
            t.pos[r] = q0 + t.depths[r];
            t.wslot[r] = (q0 + r) % ring_rows;
            t.mask[r] = p.mask[r];
            t.p_draft[r] = p.p_draft[r];
            t.ranks[r] = p.ranks[r];
        }
        return t;
    }
};

comptime {
    std.debug.assert(@sizeOf(Row) == 32);
    std.debug.assert(@sizeOf(Leaves) == 224);
    std.debug.assert(@offsetOf(StageBuf, "hist_vis") == 512);
    std.debug.assert(@offsetOf(StageBuf, "leaves") == 768);
    std.debug.assert(@sizeOf(StageBuf) == 992);
    std.debug.assert(@sizeOf(Stats) == 48);
    std.debug.assert(@sizeOf(PoolNode) == 16);
    std.debug.assert(@sizeOf(BuildState) == 2768);
    std.debug.assert(@offsetOf(BuildWork, "batch_tokens") == 0);
    std.debug.assert(@offsetOf(BuildWork, "states") == 128);
    std.debug.assert(@sizeOf(BuildWork) == 11200);
    std.debug.assert(@sizeOf(CommitStream) == 48);
    std.debug.assert(@sizeOf(Commit) == 208);
    std.debug.assert(@sizeOf(PackedOut) == 216);
}

pub fn merge(shards: []const Stats) !spec.Top {
    var top: spec.Top = undefined;
    var at: [2]usize = @splat(0);
    if (shards.len != 2) return error.BadTreeTP;
    const maximum = @max(shards[0].maximum, shards[1].maximum);
    var mass: f64 = 0;
    for (shards) |s| mass += @as(f64, s.mass) * @exp(@as(f64, s.maximum) - maximum);
    if (!(mass > 0 and std.math.isFinite(mass))) return error.BadMarkovProbability;
    for (0..4) |j| {
        const a = shards[0].val[at[0]];
        const b = shards[1].val[at[1]];
        const rank: usize = @intFromBool(b > a or (a == b and shards[1].id[at[1]] < shards[0].id[at[0]]));
        const s = shards[rank];
        top.ids[j] = s.id[at[rank]];
        top.probabilities[j] = @floatCast(@exp(@as(f64, s.val[at[rank]]) - maximum) / mass);
        at[rank] += 1;
    }
    return top;
}

/// Partition 1..4 concurrent trees into root-to-leaf paths so window rings are materialized
/// once per leaf instead of once per node, with global packed leaf indices across streams.
pub fn assignLeavesMulti(
    trees: []const *const spec.Tree,
    slot_bases: []const usize,
    row0s: []const usize,
    out_leaves: *Leaves,
    leaf_of: *[rows_max]usize,
) void {
    std.debug.assert(trees.len >= 1 and trees.len <= streams_max);
    std.debug.assert(slot_bases.len == trees.len and row0s.len == trees.len);
    var leaves: Leaves = .{ .num_streams = int(trees.len) };
    var nl: usize = 0;
    for (trees, slot_bases, row0s, 0..) |t, slot_base, row0, si| {
        var has_child: [rows_max]bool = @splat(false);
        for (1..t.len) |r| {
            const p = t.parents[r];
            if (p >= 0 and p < rows_max) has_child[@intCast(p)] = true;
        }
        const l0 = nl;
        leaves.q0[si] = int(t.pos[0]);
        leaves.slot_base[si] = int(slot_base);
        leaves.row0[si] = int(row0);
        leaves.leaf_start[si] = int(l0);
        for (0..t.len) |r| {
            if (!has_child[r]) {
                leaves.leaf_mask[nl] = t.mask[r];
                leaves.leaf_depth[nl] = t.depths[r];
                nl += 1;
            }
        }
        const lc = nl - l0;
        leaves.leaf_count[si] = int(lc);
        for (0..t.len) |r| {
            const bit: i32 = @as(i32, 1) << @intCast(r);
            var assigned: usize = l0;
            for (l0..nl) |l| {
                if ((leaves.leaf_mask[l] & bit) != 0) {
                    assigned = l;
                    break;
                }
            }
            leaf_of[row0 + r] = assigned;
        }
    }
    out_leaves.* = leaves;
}

pub const ProposalKernels = struct {
    select: cuda.Function,
    merge: cuda.Function,
    bias: cuda.Function,
    choose: cuda.Function,
    scaled_tiles: cuda.Function,
    point: cuda.Function,

    pub fn load(module: cuda.Module) !ProposalKernels {
        return .{
            .select = try module.function("tf_tree_draft_select"),
            .merge = try module.function("tf_tree_draft_merge"),
            .bias = try module.function("tf_tree_draft_bias"),
            .choose = try module.function("tf_tree_draft_choose"),
            .scaled_tiles = try module.function("tf_tree_draft_scaled_tiles"),
            .point = try module.function("tf_tree_draft_point"),
        };
    }
};

pub const TargetRow = extern struct {
    count: u64,
    items: [64]extern struct { value: f32, id: u32 },

    pub fn valid(row: *const TargetRow) bool {
        return row.count >= 20 and row.count <= row.items.len;
    }
};

const TargetKernels = struct { peaks: cuda.Function, collect: cuda.Function };
pub const MarkovQ8Kernels = struct {
    pack: cuda.Function,
    bias: cuda.Function,
    fused: cuda.Function,
};
pub const LiteTreeKernels = struct {
    ctx_gate: cuda.Function,
    score_level: cuda.Function,
};

/// One rank-zero buffer reused after verification, outside graph capture.
pub const TargetBuffer = struct {
    host: cuda.HostBuffer,
    device: u64,

    pub fn init(d: *const cuda.Driver) !TargetBuffer {
        comptime std.debug.assert(@sizeOf(TargetRow) == 520 and @offsetOf(TargetRow, "items") == 8);
        var host = try cuda.HostBuffer.allocMapped(d, rows_max * @sizeOf(TargetRow));
        errdefer host.free();
        return .{ .host = host, .device = try host.device() };
    }

    pub fn read(b: TargetBuffer, storage: *const Storage, s: cuda.Stream, logits: u64, vocab: usize, n: usize) !?[]const TargetRow {
        if (n == 0 or n > storage.r_cap or n > rows_max) return error.BadTreeFrame;
        if (vocab < 20 * 128 or vocab > 1024 * 128) return null;
        const k = storage.k.target orelse return null;
        // The previous draft has completed. Its 256 Stats per row are dead
        // until the next draft and cover the 1024 temporary peak keys.
        comptime std.debug.assert(256 * @sizeOf(Stats) >= 1024 * @sizeOf(u64));
        try run(k.peaks, s, .{ .x = 128, .y = @intCast(n) }, .{ .x = 256 }, .{ logits, int(vocab), storage.partials });
        try run(k.collect, s, .{ .x = @intCast(n) }, .{ .x = 256 }, .{ logits, int(vocab), storage.partials, b.device });
        try s.synchronize();
        const rows = b.host.slice(TargetRow)[0..n];
        for (rows) |*row| if (!row.valid()) return null;
        return rows;
    }
};

pub const Kernels = struct {
    module: cuda.Module,
    window_leaves: cuda.Function,
    index_tail: cuda.Function,
    index_tail_cand: cuda.Function,
    filter_picks: cuda.Function,
    attn_tail_comp: cuda.Function,
    build_init: cuda.Function,
    tiles_batch: cuda.Function,
    rank_batch: cuda.Function,
    build_step: cuda.Function,
    mvt_init: ?cuda.Function,
    mvt_step: ?cuda.Function,
    pairs: cuda.Function,
    commit: cuda.Function,
    target: ?TargetKernels = null,
    markov_q8: ?MarkovQ8Kernels = null,
    litetree: ?LiteTreeKernels = null,

    pub fn load(d: *const cuda.Driver, image: []const u8, mvt: bool, depth: bool, keyed: bool, hedge: bool, mapped: bool, markov_q8: bool, litetree: bool) !Kernels {
        var m = try cuda.Module.load(d, image);
        errdefer m.unload();
        return .{
            .module = m,
            .window_leaves = try m.function("tf_tree_window_leaves"),
            .index_tail = try m.function("tf_tree_index_tail"),
            .index_tail_cand = try m.function("tf_tree_index_tail_cand"),
            .filter_picks = try m.function("tf_tree_filter_picks"),
            .attn_tail_comp = try m.function("tf_tree_attn_tail_comp"),
            .build_init = try m.function("tf_tree_build_init"),
            .tiles_batch = try m.function("tf_tree_markov_tiles_batch"),
            .rank_batch = try m.function("tf_tree_markov_rank_batch"),
            .build_step = try m.function("tf_tree_build_step"),
            .mvt_init = if (mvt) try m.function(if (depth) "tf_tree_mvt_depth_init" else "tf_tree_mvt_init") else null,
            .mvt_step = if (mvt) try m.function(if (litetree) "tf_tree_mvt_litetree_step" else if (hedge) "tf_tree_mvt_hedge_step" else if (keyed) "tf_tree_mvt_keyed_step" else "tf_tree_mvt_step") else null,
            .pairs = try m.function("tf_tree_pairs"),
            .commit = try m.function("tf_tree_commit"),
            .target = if (mapped) .{
                .peaks = try m.function("tf_tree_target_peaks"),
                .collect = try m.function("tf_tree_target_collect"),
            } else null,
            .markov_q8 = if (markov_q8) .{
                .pack = try m.function("tf_markov_pack_q8"),
                .bias = try m.function("tf_markov_bias_q8"),
                .fused = try m.function("tf_tree_markov_fused_q8"),
            } else null,
            .litetree = if (litetree) .{
                .ctx_gate = try m.function("tf_litetree_ctx_gate"),
                .score_level = try m.function("tf_litetree_score_level"),
            } else null,
        };
    }
};

pub fn run(f: cuda.Function, s: cuda.Stream, grid: cuda.launch.Dim3, block: cuda.launch.Dim3, params: anytype) !void {
    var args: cuda.Args = .{};
    inline for (params) |param| args.add(param);
    try cuda.launch.launch(f, .{ .grid = grid, .block = block }, s, &args);
}

pub fn int(x: usize) i32 {
    return @intCast(x);
}

pub const Storage = struct {
    k: Kernels,
    max_streams: usize,
    r_cap: usize,
    stage_buf: u64,
    ring_view: u64,
    picks: u64,
    tail_nodes: u64,
    tail_counts: u64,
    partials: u64,
    local: u64,
    ranks: u64,
    build_work: u64,
    tree_outs: u64,
    taps: u64,
    planes: u64,
    counts: [4]usize = @splat(0),
    cs: prompt.Caches = .{},
    rings: [64]u64 = @splat(0),
    extra: [64]u64 = @splat(0),
    second: [64]u64 = @splat(0),

    pub fn init(e: *const E, a: *prompt.Arena, k: Kernels, cs: *const prompt.Caches, rings: []const u64, taps: u64, budget: usize, max_streams: usize, third: bool) !Storage {
        const c = e.c;
        if (max_streams == 0 or max_streams > streams_max) return error.BadTreeLayout;
        const R = if (max_streams == 1) budget + 1 else @min(@as(usize, rows_max), max_streams * (budget + 1));
        if (e.world != 2 or R > rows_max or R > e.swa_extra or cs.shard != null) return error.BadTreeLayout;
        const ring_rows = c.window + e.swa_extra;
        const size = R * c.index_topk;
        const max_batch: usize = R;
        const ring_stage_bytes = R * c.head_dim * 2;
        var s: Storage = .{
            .k = k,
            .max_streams = max_streams,
            .r_cap = R,
            .stage_buf = try a.take(@sizeOf(StageBuf)),
            .ring_view = try a.take(R * ring_rows * c.head_dim * 2),
            .picks = try a.take(size * 8),
            .tail_nodes = try a.take(R * 6 * 4),
            .tail_counts = try a.take(R * 4),
            .partials = try a.take(max_batch * 256 * @sizeOf(Stats)),
            .local = try a.take(max_batch * @sizeOf(Stats)),
            .ranks = try a.take(2 * max_batch * @sizeOf(Stats)),
            .build_work = try a.take(@sizeOf(BuildWork)),
            .tree_outs = try a.take(max_streams * @sizeOf(PackedOut)),
            .taps = try a.take(R * c.dspark_taps.slice().len * c.hidden * 2),
            .planes = 0,
        };
        var planes: [64 * 9 + 1]Plane = undefined;
        var n: usize = 0;
        for (rings, 0..) |live, li| {
            s.rings[li] = try a.take(ring_stage_bytes);
            add(&planes, &n, s.rings[li], live, c.head_dim * 2, .ring);
            const ratio = c.ratios[li];
            if (cs.comp_codes[li] == 0) continue;
            const kind: Kind = if (ratio == 1) .comp1 else .comp2;
            inline for (.{ "comp_codes", "comp_scales", "idx_codes", "idx_scales", "raw_kv", "raw_score" }, 0..) |field, j| {
                const dst = @field(cs, field)[li];
                if (dst != 0) {
                    const bytes = ([6]usize{ c.head_dim / 2, c.head_dim / 16, c.index_head_dim / 2, c.index_head_dim / 32, c.head_dim * 4, c.head_dim * 4 })[j];
                    const src = try a.take(R * bytes);
                    @field(s.cs, field)[li] = src;
                    add(&planes, &n, src, dst, bytes, if (j >= 4) .raw else kind);
                }
            }
        }
        add(&planes, &n, taps, s.taps, c.dspark_taps.slice().len * c.hidden * 2, .taps);
        s.counts[1] = n;
        if (e.recurrent) |re| {
            for (re.rings.first..re.rings.end) |li| {
                s.extra[li] = try a.take(ring_stage_bytes);
                add(&planes, &n, s.extra[li], re.rings.base(rings[li], 1, li), c.head_dim * 2, .ring);
            }
        }
        s.counts[2] = n;
        if (third) {
            const re = e.recurrent orelse return error.BadTreeLayout;
            if (re.adapter.passes < 3 or re.adapter.control) return error.BadTreeLayout;
            for (re.rings.first..re.rings.end) |li| {
                s.second[li] = try a.take(ring_stage_bytes);
                add(&planes, &n, s.second[li], re.rings.base(rings[li], 2, li), c.head_dim * 2, .ring);
            }
            s.counts[3] = n;
        }
        s.planes = try a.take(n * @sizeOf(Plane));
        try prompt.upload(e, s.planes, &planes, n * @sizeOf(Plane));
        return s;
    }

    pub fn rowsPtr(s: *const Storage) u64 {
        return s.stage_buf + @offsetOf(StageBuf, "rows");
    }

    pub fn histVisPtr(s: *const Storage, ratio: usize) u64 {
        return s.stage_buf + @offsetOf(StageBuf, "hist_vis") + (ratio - 1) * rows_max * 8;
    }

    pub fn leavesPtr(s: *const Storage) u64 {
        return s.stage_buf + @offsetOf(StageBuf, "leaves");
    }

    fn add(planes: []Plane, n: *usize, src: u64, dst: u64, bytes: usize, kind: Kind) void {
        std.debug.assert(bytes % 4 == 0);
        planes[n.*] = .{ .src = src, .dst = dst, .words = int(bytes / 4), .kind = kind };
        n.* += 1;
    }

    /// Stage all per-round multi-stream tree metadata (rows, hist_vis[ratio 1/2], leaf views)
    /// in a single 992-byte upload and populate `leaf_of` for `setGlue`.
    pub fn stageMulti(
        s: *const Storage,
        e: *const E,
        trees: []const *const spec.Tree,
        slots: []const usize,
        bases: []const usize,
        row0s: []const usize,
        leaf_of: *[rows_max]usize,
    ) !void {
        if (trees.len == 0 or trees.len > s.max_streams) return error.BadTreeFrame;
        const ring_rows = e.c.window + e.swa_extra;
        var buf: StageBuf = .{};
        var slot_bases: [streams_max]usize = undefined;
        var total: usize = 0;
        for (trees, slots, bases, row0s, 0..) |t, slot, base, row0, si| {
            if (row0 + t.len > s.r_cap) return error.BadTreeFrame;
            const slot_base = slot * ring_rows;
            slot_bases[si] = slot_base;
            const q0: i64 = @intCast(t.pos[0]);
            for (0..t.len) |r| {
                const gr = row0 + r;
                buf.rows[gr] = .{
                    .pos = int(t.pos[r]),
                    .mask = t.mask[r],
                    .slot_base = int(slot_base),
                    .parent = if (t.parents[r] < 0) -1 else int(row0 + @as(usize, @intCast(t.parents[r]))),
                    .extent_base = int(base),
                    .q0 = int(t.pos[0]),
                    .row0 = int(row0),
                };
                buf.hist_vis[0][gr] = q0;
                buf.hist_vis[1][gr] = @divFloor(q0, 2);
            }
            total += t.len;
        }
        if (total > s.r_cap) return error.BadTreeFrame;
        assignLeavesMulti(trees, slot_bases[0..trees.len], row0s, &buf.leaves, leaf_of);
        try prompt.upload(e, s.stage_buf, &buf, @sizeOf(StageBuf));
    }

    pub fn windowLeaves(s: *const Storage, e: *const E, history: u64, write_ring: u64) !void {
        const c = e.c;
        const ring_rows = c.window + e.swa_extra;
        const positions = c.window + spec.max_depth + 1;
        try run(s.k.window_leaves, e.s, .{ .x = @intCast(positions), .y = @intCast(s.max_streams) }, .{ .x = 64 }, .{
            history, write_ring, s.ring_view, s.leavesPtr(), int(c.window), int(ring_rows), int(c.head_dim / 8),
        });
    }

    pub fn indexTail(
        s: *const Storage,
        e: *const E,
        src: usize,
        q: u64,
        w: u64,
        cand: u64,
        cand_stride: usize,
        cand_block: usize,
        out_f32: u64,
        out_keys: u64,
        tmax: u64,
        R: usize,
        nb: usize,
        ratio: usize,
        keys_mode: bool,
        has_cand: bool,
        has_tmax: bool,
        dead_pad: bool,
        first_row: usize,
    ) !void {
        const nt = (nb + 63) / 64;
        try run(s.k.index_tail, e.s, .{ .x = @intCast(R) }, .{ .x = 128 }, .{
            q,
            w,
            s.cs.idx_codes[src],
            s.cs.idx_scales[src],
            cand,
            int(cand_stride),
            int(cand_block),
            s.rowsPtr(),
            out_f32,
            out_keys,
            tmax,
            int(nb),
            int(nt),
            int(ratio),
            @as(i32, @intFromBool(keys_mode)),
            @as(i32, @intFromBool(has_cand)),
            @as(i32, @intFromBool(has_tmax)),
            @as(i32, @intFromBool(dead_pad)),
            int(first_row),
        });
    }

    pub fn indexTailCand(
        s: *const Storage,
        e: *const E,
        src: usize,
        q: u64,
        w: u64,
        cblk: u64,
        nblk: usize,
        cb: usize,
        out_keys: u64,
        R: usize,
        nb: usize,
        ratio: usize,
        first_row: usize,
    ) !void {
        try run(s.k.index_tail_cand, e.s, .{ .x = @intCast(R) }, .{ .x = 128 }, .{
            q,
            w,
            s.cs.idx_codes[src],
            s.cs.idx_scales[src],
            cblk,
            int(nblk),
            int(cb),
            s.rowsPtr(),
            out_keys,
            int(nb),
            int(ratio),
            int(first_row),
        });
    }

    pub fn filterPicks(s: *const Storage, e: *const E, picks: u64, R: usize, width: usize, ratio: usize, first_row: usize) !void {
        try run(s.k.filter_picks, e.s, .{ .x = @intCast(R) }, .{ .x = 256 }, .{
            picks, s.picks, s.tail_nodes, s.tail_counts, s.rowsPtr(), int(width), int(ratio), int(first_row),
        });
    }

    pub fn attnTailComp(s: *const Storage, e: *const E, src: usize, q: u64, pm: u64, pl: u64, po: u64, R: usize, h_total: usize, scale: f32) !void {
        try run(s.k.attn_tail_comp, e.s, .{ .x = @intCast(R), .y = @intCast(h_total / 16) }, .{ .x = 256 }, .{
            q, s.cs.comp_codes[src], s.cs.comp_scales[src], s.tail_nodes, s.tail_counts, pm, pl, po, int(h_total), scale,
        });
    }

    pub fn commitMulti(
        s: *const Storage,
        e: *const E,
        trees: []const *const spec.Tree,
        paths: []const []const u8,
        slots: []const usize,
        bases: []const usize,
        ends: []const usize,
        row0s: []const usize,
        depth: u8,
    ) !void {
        if (depth < 1 or depth > 3 or s.counts[depth] == 0 or trees.len == 0 or trees.len > s.max_streams) return error.BadVerifyPath;
        var c: Commit = .{
            .ring_rows = int(e.c.window + e.swa_extra),
            .raw_rows = prompt.raw_rows,
            .num_streams = int(trees.len),
        };
        var tap_off: usize = 0;
        for (trees, paths, slots, bases, ends, row0s, 0..) |t, path, slot, base, end, row0, si| {
            if (path.len == 0 or path.len > spec.max_commit or path[0] != 0) return error.BadVerifyPath;
            var cs: CommitStream = .{
                .q0 = int(t.pos[0]),
                .slot = int(slot),
                .base = int(base),
                .end = int(end),
                .n = int(path.len),
                .tap_offset = int(tap_off),
            };
            for (path, 0..) |r, j| {
                if (r >= t.len or (j > 0 and t.parents[r] != path[j - 1])) return error.BadVerifyPath;
                cs.path[j] = int(row0 + r);
            }
            c.streams[si] = cs;
            tap_off += path.len;
        }
        if (tap_off > s.r_cap) return error.BadVerifyPath;
        try run(s.k.commit, e.s, .{ .x = @intCast(s.counts[depth]) }, .{ .x = 256 }, .{ s.planes, c });
    }
};

test "two rank top four and stable partition function include unselected mass" {
    const a = Stats{ .val = .{ 1000, 998, 997, 996 }, .id = .{ 0, 1, 2, 3 }, .maximum = 1000, .mass = 2, .pad = .{ 0, 0 } };
    const b = Stats{ .val = .{ 1000, 999, 998, 990 }, .id = .{ 4, 5, 6, 7 }, .maximum = 1000, .mass = 3, .pad = .{ 0, 0 } };
    const t = try merge(&.{ a, b });
    try std.testing.expectEqual([4]u32{ 0, 4, 5, 1 }, t.ids);
    try std.testing.expectApproxEqAbs(@as(f32, 0.2), t.probabilities[0], 1e-7);
    try std.testing.expectApproxEqAbs(@as(f32, @exp(@as(f32, -1)) / 5), t.probabilities[2], 1e-7);
}

test "assignLeavesMulti deduplicates multi-stream root-to-leaf paths and unpack restores positions" {
    var p0: PackedOut = .{ .len = 6 };
    const parents0 = [_]i8{ -1, 0, 0, 1, 2, 3 };
    const depths0 = [_]u8{ 0, 1, 1, 2, 2, 3 };
    const masks0 = [_]u16{ 0x01, 0x03, 0x05, 0x0b, 0x15, 0x2b };
    for (0..6) |r| {
        p0.tokens[r] = @intCast(100 + r);
        p0.parents[r] = parents0[r];
        p0.depths[r] = depths0[r];
        p0.mask[r] = masks0[r];
        p0.p_draft[r] = 0.5;
        p0.ranks[r] = @intCast(r % 2);
    }
    var p1: PackedOut = .{ .len = 4 };
    const parents1 = [_]i8{ -1, 0, 0, 1 };
    const depths1 = [_]u8{ 0, 1, 1, 2 };
    const masks1 = [_]u16{ 0x01, 0x03, 0x05, 0x0b };
    for (0..4) |r| {
        p1.tokens[r] = @intCast(200 + r);
        p1.parents[r] = parents1[r];
        p1.depths[r] = depths1[r];
        p1.mask[r] = masks1[r];
        p1.p_draft[r] = 0.4;
        p1.ranks[r] = @intCast(r % 2);
    }
    const t0 = try p0.unpack(142, 144);
    const t1 = try p1.unpack(30, 144);
    try std.testing.expectEqual(@as(usize, 6), t0.len);
    try std.testing.expectEqual(@as(usize, 145), t0.pos[5]);
    try std.testing.expectEqual(@as(usize, 3), t0.wslot[5]);
    var leaves: Leaves = .{};
    var leaf_of: [rows_max]usize = @splat(99);
    assignLeavesMulti(&.{ &t0, &t1 }, &.{ 0, 144 }, &.{ 0, 6 }, &leaves, &leaf_of);
    try std.testing.expectEqual(@as(i32, 2), leaves.num_streams);
    try std.testing.expectEqual(@as(i32, 0), leaves.leaf_start[0]);
    try std.testing.expectEqual(@as(i32, 2), leaves.leaf_count[0]);
    try std.testing.expectEqual(@as(i32, 2), leaves.leaf_start[1]);
    try std.testing.expectEqual(@as(i32, 2), leaves.leaf_count[1]);
    try std.testing.expectEqual(@as(i32, 0x15), leaves.leaf_mask[0]);
    try std.testing.expectEqual(@as(i32, 0x2b), leaves.leaf_mask[1]);
    try std.testing.expectEqual(@as(i32, 0x05), leaves.leaf_mask[2]);
    try std.testing.expectEqual(@as(i32, 0x0b), leaves.leaf_mask[3]);
    for (0..t0.len) |r| {
        const l = leaf_of[r];
        try std.testing.expect(l < 2);
        try std.testing.expect((leaves.leaf_mask[l] & (@as(i32, 1) << @intCast(r))) != 0);
    }
    for (0..t1.len) |r| {
        const l = leaf_of[6 + r];
        try std.testing.expect(l >= 2 and l < 4);
        try std.testing.expect((leaves.leaf_mask[l] & (@as(i32, 1) << @intCast(r))) != 0);
    }
}
