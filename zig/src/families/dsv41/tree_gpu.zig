//! Private per-node cache writes and logical per-query views for the stock index/attention kernels.
const std = @import("std");
const cuda = @import("cuda");
const prompt = @import("prompt.zig");
const spec = @import("tree_spec.zig");
const E = prompt.Engine;
const rows_max = spec.max_rows;
const Row = extern struct { pos: i32, mask: i32, slot_base: i32, parent: i32, extent_base: i32 };
const Kind = enum(i32) { ring, raw, comp1, comp2, taps };
const Plane = extern struct { src: u64, dst: u64, words: i32, kind: Kind };
const Commit = extern struct { q0: i32, slot: i32, base: i32, end: i32, ring_rows: i32, raw_rows: i32, n: i32, path: [6]i32 };
pub const Stats = extern struct { val: [4]f32, id: [4]u32, maximum: f32, mass: f32, pad: [2]u32 };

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

pub const Kernels = struct {
    module: cuda.Module,
    tiles: cuda.Function,
    rank: cuda.Function,
    window: cuda.Function,
    pairs: cuda.Function,
    packed_view: cuda.Function,
    commit: cuda.Function,

    pub fn load(d: *const cuda.Driver, image: []const u8) !Kernels {
        var m = try cuda.Module.load(d, image);
        errdefer m.unload();
        return .{ .module = m, .tiles = try m.function("tf_tree_markov_tiles"), .rank = try m.function("tf_tree_markov_rank"), .window = try m.function("tf_tree_window"), .pairs = try m.function("tf_tree_pairs"), .packed_view = try m.function("tf_tree_packed"), .commit = try m.function("tf_tree_commit") };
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
    rows: u64,
    index_bases: u64,
    zeros: u64,
    ring_view: u64,
    index_codes: u64,
    index_scales: u64,
    pick_codes: u64,
    pick_scales: u64,
    picks: u64,
    partials: u64,
    local: u64,
    ranks: u64,
    token: u64,
    taps: u64,
    planes: u64,
    counts: [3]usize = @splat(0),
    cs: prompt.Caches = .{},
    rings: [64]u64 = @splat(0),
    extra: [64]u64 = @splat(0),

    pub fn init(e: *const E, a: *prompt.Arena, k: Kernels, cs: *const prompt.Caches, rings: []const u64, taps: u64, cap: usize, budget: usize) !Storage {
        const c = e.c;
        const R = budget + 1;
        if (e.world != 2 or R > rows_max or R > e.swa_extra or cs.shard != null) return error.BadTreeLayout;
        const nb = @max(cap, 1024);
        const size = R * c.index_topk;
        var s: Storage = .{
            .k = k,
            .rows = try a.take(R * @sizeOf(Row)),
            .index_bases = try a.take(2 * rows_max * 8),
            .zeros = try a.take(rows_max * 8),
            .ring_view = try a.take(R * c.window * c.head_dim * 2),
            .index_codes = try a.take(R * nb * c.index_head_dim / 2),
            .index_scales = try a.take(R * nb * c.index_head_dim / 32),
            .pick_codes = try a.take(size * c.head_dim / 2),
            .pick_scales = try a.take(size * c.head_dim / 16),
            .picks = try a.take(size * 8),
            .partials = try a.take(256 * @sizeOf(Stats)),
            .local = try a.take(@sizeOf(Stats)),
            .ranks = try a.take(2 * @sizeOf(Stats)),
            .token = try a.take(8),
            .taps = try a.take(R * c.dspark_taps.slice().len * c.hidden * 2),
            .planes = 0,
        };
        try prompt.fill(e, s.zeros, 0, rows_max * 8);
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

    fn add(planes: []Plane, n: *usize, src: u64, dst: u64, bytes: usize, kind: Kind) void {
        std.debug.assert(bytes % 4 == 0);
        planes[n.*] = .{ .src = src, .dst = dst, .words = int(bytes / 4), .kind = kind };
        n.* += 1;
    }
    pub fn stage(s: *const Storage, e: *const E, t: *const spec.Tree, slot: usize, base: usize, bucket: usize) !void {
        var rs: [rows_max]Row = undefined;
        var bases: [2 * rows_max]i64 = @splat(0);
        for (0..t.len) |r| {
            rs[r] = .{ .pos = int(t.pos[r]), .mask = t.mask[r], .slot_base = int(slot * (e.c.window + e.swa_extra)), .parent = t.parents[r], .extent_base = int(base) };
            bases[r] = @intCast(r * bucket);
            bases[rows_max + r] = @intCast(r * (bucket / 2));
        }
        try prompt.upload(e, s.rows, &rs, t.len * @sizeOf(Row));
        try prompt.upload(e, s.index_bases, &bases, @sizeOf(@TypeOf(bases)));
    }
    pub fn packedView(s: *const Storage, e: *const E, cs: *const prompt.Caches, li: usize, ratio: usize, R: usize, width: usize, picks: ?u64, first_row: usize) !void {
        const selected = picks != null;
        const hd = if (selected) e.c.head_dim else e.c.index_head_dim;
        const codes = if (selected) cs.comp_codes[li] else cs.idx_codes[li];
        const scales = if (selected) cs.comp_scales[li] else cs.idx_scales[li];
        const tc = if (selected) s.cs.comp_codes[li] else s.cs.idx_codes[li];
        const ts = if (selected) s.cs.comp_scales[li] else s.cs.idx_scales[li];
        try run(s.k.packed_view, e.s, .{ .x = @intCast((width + 7) / 8), .y = @intCast(R) }, .{ .x = 32, .y = 8 }, .{ codes, scales, tc, ts, if (selected) s.pick_codes else s.index_codes, if (selected) s.pick_scales else s.index_scales, picks orelse s.zeros, s.picks, s.rows, int(width), int(ratio), int(hd / 8), int(hd / if (selected) @as(usize, 64) else @as(usize, 128)), @as(i32, @intFromBool(selected)), int(first_row) });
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
