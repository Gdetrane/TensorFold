//! Zero-copy tree indexer/attention helpers and zero-sync on-GPU Markov tree builder storage.
const std = @import("std");
const cuda = @import("cuda");
const prompt = @import("prompt.zig");
const spec = @import("tree_spec.zig");
const E = prompt.Engine;
const rows_max = spec.max_rows;

pub const Row = extern struct { pos: i32, mask: i32, slot_base: i32, parent: i32, extent_base: i32 };
pub const Leaves = extern struct {
    num_leaves: i32 = 0,
    q0: i32 = 0,
    slot_base: i32 = 0,
    pad: i32 = 0,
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
const Commit = extern struct { q0: i32, slot: i32, base: i32, end: i32, ring_rows: i32, raw_rows: i32, n: i32, path: [6]i32 };
pub const Stats = extern struct { val: [4]f32, id: [4]u32, maximum: f32, mass: f32, pad: [2]u32 };

const PoolNode = extern struct { score: f32, prob: f32, token: u32, meta: i32 };
pub const BuildState = extern struct {
    batch_tokens: [rows_max]i64,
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
    std.debug.assert(@sizeOf(Row) == 20);
    std.debug.assert(@sizeOf(Leaves) == 144);
    std.debug.assert(@offsetOf(StageBuf, "hist_vis") == 320);
    std.debug.assert(@offsetOf(StageBuf, "leaves") == 576);
    std.debug.assert(@sizeOf(Stats) == 48);
    std.debug.assert(@sizeOf(PoolNode) == 16);
    std.debug.assert(@offsetOf(BuildState, "batch_tokens") == 0);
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

/// Partition tree rows into their root-to-leaf paths so window rings are materialized
/// once per leaf (~1..3) instead of once per node (R=6..12).
pub fn assignLeaves(t: *const spec.Tree, slot_base: usize, out_leaves: *Leaves, leaf_of: *[rows_max]usize) void {
    var has_child: [rows_max]bool = @splat(false);
    for (1..t.len) |r| {
        const p = t.parents[r];
        if (p >= 0 and p < rows_max) has_child[@intCast(p)] = true;
    }
    var leaves: Leaves = .{
        .num_leaves = 0,
        .q0 = int(t.pos[0]),
        .slot_base = int(slot_base),
    };
    var nl: usize = 0;
    for (0..t.len) |r| {
        if (!has_child[r]) {
            leaves.leaf_mask[nl] = t.mask[r];
            leaves.leaf_depth[nl] = t.depths[r];
            nl += 1;
        }
    }
    leaves.num_leaves = int(nl);
    out_leaves.* = leaves;
    for (0..t.len) |r| {
        const bit: i32 = @as(i32, 1) << @intCast(r);
        var assigned: usize = 0;
        for (0..nl) |l| {
            if ((leaves.leaf_mask[l] & bit) != 0) {
                assigned = l;
                break;
            }
        }
        leaf_of[r] = assigned;
    }
}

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
    pairs: cuda.Function,
    commit: cuda.Function,

    pub fn load(d: *const cuda.Driver, image: []const u8) !Kernels {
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
            .pairs = try m.function("tf_tree_pairs"),
            .commit = try m.function("tf_tree_commit"),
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
    stage_buf: u64,
    ring_view: u64,
    picks: u64,
    tail_nodes: u64,
    tail_counts: u64,
    partials: u64,
    local: u64,
    ranks: u64,
    build_state: u64,
    tree_out: u64,
    taps: u64,
    planes: u64,
    counts: [3]usize = @splat(0),
    cs: prompt.Caches = .{},
    rings: [64]u64 = @splat(0),
    extra: [64]u64 = @splat(0),

    pub fn init(e: *const E, a: *prompt.Arena, k: Kernels, cs: *const prompt.Caches, rings: []const u64, taps: u64, budget: usize) !Storage {
        const c = e.c;
        const R = budget + 1;
        if (e.world != 2 or R > rows_max or R > e.swa_extra or cs.shard != null) return error.BadTreeLayout;
        const ring_rows = c.window + e.swa_extra;
        const size = R * c.index_topk;
        const max_batch: usize = @min(rows_max, budget + 1);
        var s: Storage = .{
            .k = k,
            .stage_buf = try a.take(@sizeOf(StageBuf)),
            .ring_view = try a.take(R * ring_rows * c.head_dim * 2),
            .picks = try a.take(size * 8),
            .tail_nodes = try a.take(R * 6 * 4),
            .tail_counts = try a.take(R * 4),
            .partials = try a.take(max_batch * 256 * @sizeOf(Stats)),
            .local = try a.take(max_batch * @sizeOf(Stats)),
            .ranks = try a.take(2 * max_batch * @sizeOf(Stats)),
            .build_state = try a.take(@sizeOf(BuildState)),
            .tree_out = try a.take(@sizeOf(PackedOut)),
            .taps = try a.take(R * c.dspark_taps.slice().len * c.hidden * 2),
            .planes = 0,
        };
        var planes: [64 * 8 + 1]Plane = undefined;
        var n: usize = 0;
        for (rings, 0..) |live, li| {
            s.rings[li] = try a.take(e.ringBytes());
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
                s.extra[li] = try a.take(e.ringBytes());
                add(&planes, &n, s.extra[li], re.rings.base(rings[li], 1, li), c.head_dim * 2, .ring);
            }
        }
        s.counts[2] = n;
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

    /// Stage all per-round tree metadata (rows, hist_vis[ratio 1/2], leaf views) in one 720-byte upload.
    /// Populates `leaf_of` on the host so `setGlue` assigns each row's `wbase` to its leaf's ring view.
    pub fn stage(s: *const Storage, e: *const E, t: *const spec.Tree, slot: usize, base: usize, leaf_of: *[rows_max]usize) !void {
        const ring_rows = e.c.window + e.swa_extra;
        const slot_base = slot * ring_rows;
        const q0: i64 = @intCast(t.pos[0]);
        var buf: StageBuf = .{};
        for (0..t.len) |r| {
            buf.rows[r] = .{
                .pos = int(t.pos[r]),
                .mask = t.mask[r],
                .slot_base = int(slot_base),
                .parent = t.parents[r],
                .extent_base = int(base),
            };
            buf.hist_vis[0][r] = q0;
            buf.hist_vis[1][r] = @divFloor(q0, 2);
        }
        assignLeaves(t, slot_base, &buf.leaves, leaf_of);
        try prompt.upload(e, s.stage_buf, &buf, @sizeOf(StageBuf));
    }

    pub fn windowLeaves(s: *const Storage, e: *const E, history: u64, write_ring: u64) !void {
        const c = e.c;
        const ring_rows = c.window + e.swa_extra;
        const positions = c.window + spec.max_depth + 1;
        try run(s.k.window_leaves, e.s, .{ .x = @intCast(positions) }, .{ .x = 64 }, .{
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

    pub fn commit(s: *const Storage, e: *const E, t: *const spec.Tree, path: []const u8, slot: usize, base: usize, end: usize, depth: u8) !void {
        if (depth < 1 or depth > 2 or path.len == 0 or path.len > spec.max_commit or path[0] != 0) return error.BadVerifyPath;
        var c: Commit = .{ .q0 = int(t.pos[0]), .slot = int(slot), .base = int(base), .end = int(end), .ring_rows = int(e.c.window + e.swa_extra), .raw_rows = prompt.raw_rows, .n = int(path.len), .path = @splat(0) };
        for (path, 0..) |r, i| {
            if (r >= t.len or (i > 0 and t.parents[r] != path[i - 1])) return error.BadVerifyPath;
            c.path[i] = r;
        }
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

test "assignLeaves deduplicates root-to-leaf paths and unpack restores positions and wrapped slots" {
    var p: PackedOut = .{ .len = 6 };
    const parents = [_]i8{ -1, 0, 0, 1, 2, 3 };
    const depths = [_]u8{ 0, 1, 1, 2, 2, 3 };
    const masks = [_]u16{ 0x01, 0x03, 0x05, 0x0b, 0x15, 0x2b };
    for (0..6) |r| {
        p.tokens[r] = @intCast(100 + r);
        p.parents[r] = parents[r];
        p.depths[r] = depths[r];
        p.mask[r] = masks[r];
        p.p_draft[r] = 0.5;
        p.ranks[r] = @intCast(r % 2);
    }
    const t = try p.unpack(142, 144);
    try std.testing.expectEqual(@as(usize, 6), t.len);
    try std.testing.expectEqual(@as(usize, 145), t.pos[5]);
    try std.testing.expectEqual(@as(usize, 3), t.wslot[5]);
    var leaves: Leaves = .{};
    var leaf_of: [rows_max]usize = @splat(99);
    assignLeaves(&t, 144, &leaves, &leaf_of);
    // Leaves are node 4 (mask 0x15, depth 2) and node 5 (mask 0x2b, depth 3): 2 leaves for 6 nodes.
    try std.testing.expectEqual(@as(i32, 2), leaves.num_leaves);
    try std.testing.expectEqual(@as(i32, 0x15), leaves.leaf_mask[0]);
    try std.testing.expectEqual(@as(i32, 2), leaves.leaf_depth[0]);
    try std.testing.expectEqual(@as(i32, 0x2b), leaves.leaf_mask[1]);
    try std.testing.expectEqual(@as(i32, 3), leaves.leaf_depth[1]);
    // Every node is assigned to a leaf that contains it as an ancestor.
    for (0..t.len) |r| {
        const l = leaf_of[r];
        try std.testing.expect(l < 2);
        try std.testing.expect((leaves.leaf_mask[l] & (@as(i32, 1) << @intCast(r))) != 0);
    }
}
