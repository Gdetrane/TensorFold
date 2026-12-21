//! The DSpark drafter of the served lane's concurrent decoder (dspark.py's Drafter, DraftPool and BatchDraftGraph as
//! multi.py runs them) on one TP rank: the streams' window rings in one pool, the target's taps absorbed into them
//! (absorb after a prompt chunk; absorb_many of every drafting stream's window rows after a round's forward, the served
//! TF_DS_EAGER_ABSORB), and N streams' drafts and confidences from one pass: BatchDraftGraph._body with
//! TF_DS_DRAFT_FUSED and the hc switch (the three stages, each sublayer's post fused into the next mixes; q's RMSNorm
//! writing wq_b's rotated rows and q's RoPE in wq_b's epilogue; the block rows' keys normed and roped, stored nowhere;
//! the sparse attention over the stream's 128 newest absorbed positions and its own block rows; wo_a's epilogue
//! rotating wo_b's rows; the MoE at top 3 of the routed experts and the shared one), the Markov loop (markov.py: the
//! vocabulary split over the ranks, the bias rows of 256 frequent tokens cached, each step's bests gathered) and the
//! confidence head (the collapsed row and its preceding Markov token in one fp32 dot product). The served L2
//! prefetch forks move no bytes and are left out; the RDMA gathers are NCCL all-gathers (the same bytes).
const std = @import("std");
const cuda = @import("cuda");
const prompt = @import("prompt.zig");
const weights = @import("weights.zig");
const plan = @import("plan.zig");
const tri_basic = @import("tri_basic.zig");
const tri_hc = @import("tri_hc.zig");
const tri_norm = @import("tri_norm.zig");
const tri = @import("tri.zig");
const tri_attn = @import("tri_attn.zig");
const tri_markov = @import("tri_markov.zig");
const exl3_linear = @import("exl3_linear.zig");
const exl3_experts = @import("exl3_experts.zig");
const markov_tokens = @import("markov_tokens.zig");
const draft2d = @import("draft2d.zig");

const gpu = @import("tree_gpu.zig");

pub const Proposal = struct {
    scale: f32 = 1,
    topk: u16 = 0,

    pub fn parse(scale: ?[]const u8, topk: ?[]const u8) !Proposal {
        const s = if (scale) |v| std.fmt.parseFloat(f64, v) catch return error.BadDraftScale else 1;
        if (!(s >= 0 and s <= 1)) return error.BadDraftScale;
        if (topk) |v| for (v) |digit| {
            if (!std.ascii.isDigit(digit)) return error.BadMarkovTopK;
        };
        const k = if (topk) |v| std.fmt.parseInt(u16, v, 10) catch return error.BadMarkovTopK else 0;
        if (k > 256) return error.BadMarkovTopK;
        return .{ .scale = if (s == 0) 0 else @floatCast(s), .topk = k };
    }

    pub fn active(p: Proposal) bool {
        return p.scale != 1 or p.topk != 0;
    }

    // Word 0's low byte is the original KV-shard mode or its error sentinel.
    pub fn agreement(setting: anyerror!Proposal) u64 {
        const p = setting catch return 1 << 30;
        const bits: u32 = @bitCast(p.scale);
        return (@as(u64, bits ^ 0x3f800000) << 32) | (@as(u64, p.topk) << 8);
    }

    pub fn check(a: u64, b: u64) !void {
        if ((a | b) & (1 << 30) != 0 or a >> 8 != b >> 8) return error.TreeConfigMismatch;
    }
};

// Uploaded before graph launch. Every stream owns its temperature and random key.
pub const ProposalRow = extern struct {
    seed: u64 = 0,
    position: u64 = 0,
    temperature: f32 = 0,
    top_k: u32 = 1,
    top_p: f32 = 1,
    min_p: f32 = 0,

    pub fn keyed(s: ?@import("lanes").Sampling, q0: u64) ?ProposalRow {
        const sm = s orelse return null;
        if (!(sm.temperature >= 0.7 and sm.temperature <= 1) or
            sm.top_k != 20 or sm.top_p != 0.95 or sm.min_p != 0) return null;
        return of(sm, q0, 1);
    }

    /// Wave r66 Track C Keyed Gumbel Hedge row: carries exact verifier key and
    /// validated hedge weight `w` in `min_p` for any sampled stream (`T > 0`).
    /// Greedy streams (`T == 0`) or null sampling yield zero temperature (bypass).
    pub fn forHedge(s: ?@import("lanes").Sampling, q0: u64, hedge_w: f32) ProposalRow {
        const sm = s orelse return .{};
        if (!(sm.temperature > 0) or !(hedge_w >= 0) or sm.min_p > 0) return .{};
        return .{
            .seed = sm.seed,
            .position = q0 + 1,
            .temperature = @floatCast(@max(1e-6, sm.temperature)),
            .top_k = sm.top_k,
            .top_p = @floatCast(if (sm.top_p > 0 and sm.top_p <= 1) sm.top_p else 1.0),
            .min_p = hedge_w,
        };
    }

    // At identity, top-K alone changes support. r39 uses argmax for its linear
    // chain and unit-temperature softmax masses for best-first tree expansion.
    pub fn forPass(s: ?@import("lanes").Sampling, q0: u64, scale: f32, tree: bool) ProposalRow {
        if (scale == 1) return .{ .temperature = if (tree) 1 else 0 };
        return of(s, q0, scale);
    }

    pub fn of(s: ?@import("lanes").Sampling, q0: u64, scale: f32) ProposalRow {
        const sm = s orelse return .{};
        if (!(sm.temperature > 0) or scale == 0) return .{};
        return .{ .seed = sm.seed, .position = q0 + 1, .temperature = @floatCast(@max(1e-6, sm.temperature * scale)), .top_k = sm.top_k, .top_p = @floatCast(sm.top_p), .min_p = @floatCast(sm.min_p) };
    }
};

test "draft settings validate, agree at TP2 startup and leave target temperature alone" {
    const off = try Proposal.parse(null, null);
    try std.testing.expectEqual(@as(u64, 0), Proposal.agreement(off));
    try std.testing.expectEqual(@as(u64, 0), Proposal.agreement(try Proposal.parse("1.0", "0")));
    for ([_][]const u8{ "-0.1", "nan", "inf", "1.01", "" }) |v| try std.testing.expectError(error.BadDraftScale, Proposal.parse(v, null));
    for ([_][]const u8{ "-1", "257", "6_4", "+64", "" }) |v| try std.testing.expectError(error.BadMarkovTopK, Proposal.parse(null, v));
    for ([_][]const u8{ "1", "64", "256" }) |v| try std.testing.expectError(error.TreeConfigMismatch, Proposal.check(0, Proposal.agreement(try Proposal.parse(null, v))));
    try std.testing.expectError(error.TreeConfigMismatch, Proposal.check(0, Proposal.agreement(try Proposal.parse("0", null))));
    try std.testing.expectError(error.TreeConfigMismatch, Proposal.check(0, Proposal.agreement(error.BadDraftScale)));
    const combined = Proposal.agreement(try Proposal.parse("0.5", "64"));
    try Proposal.check(combined | 1, combined | 1);
    try std.testing.expectError(error.TreeConfigMismatch, Proposal.check(combined, Proposal.agreement(try Proposal.parse("0.50000006", "64"))));
    try std.testing.expectError(error.TreeConfigMismatch, Proposal.check(combined, Proposal.agreement(try Proposal.parse("0.5", "63"))));
    const sm: @import("lanes").Sampling = .{ .seed = 7, .temperature = 2 };
    try std.testing.expectEqual(@as(f32, 1), ProposalRow.of(sm, 15, 0.5).temperature);
    try std.testing.expectEqual(@as(u64, 16), ProposalRow.of(sm, 15, 0.5).position);
    try std.testing.expectEqual(@as(f32, 0), ProposalRow.of(sm, 15, 0).temperature);
    try std.testing.expectEqual(@as(f32, 0), ProposalRow.forPass(sm, 15, 1, false).temperature);
    try std.testing.expectEqual(@as(f32, 1), ProposalRow.forPass(sm, 15, 1, true).temperature);
    try std.testing.expectEqual(@as(f64, 2), sm.temperature);
}

const Engine = prompt.Engine;
const Chunk = prompt.Chunk;

/// MultiDecoder's stream slots in the served lane (--parallel 4): the pool's streams.
pub const max_streams = 16; // the most streams any stream setting (Model.streams) gives the pool
/// The served pool's streams when unset (--parallel 4); the four-node lane serves 16.
pub const default_streams = 4;
/// A pass's rows at most: every stream's block (four streams: 20). Past kernels.decode_rows() (16 rows: four streams) the MoE gate is a
/// cuBLAS matmul with the plain routing and the attention one split (its pick list padded to 16 columns of -1).
pub const max_rows = max_streams * 5; // every stream of the pool, a five-row block each
/// kernels.decode_rows(): the row-invariant decode kernels' rows at most.
/// sparse_attn's pick list of a single-split call: padded with -1 to a multiple of 16 entries.
const pick_pad = 16;
/// dspark.py: ring_size = window + 16.
pub const ring_extra = 16;
/// Maximum rows per packed prompt projection, independent of the attention window.
pub const prompt_absorb_rows = 128;
/// The stages (DSpark blocks) and a stream's block rows at most.
pub const max_stages = 4;
pub const max_block = 8;
/// absorb_many's rows at most: every drafting stream's verify window (16 rows a round).
pub const max_absorb = 48; // a round's drafting rows at most (round.max_rows)

/// Zero selects the checkpoint window and its existing sparse AOT kernels.
pub fn parseWindow(value: ?[]const u8) !usize {
    const v = value orelse return 0;
    if (std.mem.eql(u8, v, "0")) return 0;
    inline for (.{ 128, 256, 512, 1024 }) |w| {
        if (std.mem.eql(u8, v, std.fmt.comptimePrint("{d}", .{w}))) return w;
    }
    return error.BadDraftWindow;
}

/// Contiguous positions actually projected on this rank. Rejected verify rows
/// may occupy the high end. The pass reads strictly below its committed q0.
const Available = struct {
    lo: usize = 0,
    end: usize = 0,

    fn write(a: *Available, start: usize, n: usize, ring: usize) void {
        if (start < a.lo or start > a.end) a.lo = start;
        a.end = start + n;
        a.lo = @max(a.lo, a.end -| ring);
    }

    fn count(a: Available, q: usize, window: usize) usize {
        return if (q <= a.end) @min(window, q -| a.lo) else 0;
    }
};

/// DraftPool: one ring plane a stage, bf16 [slots * ring, head_dim]; slot s's rows [s * ring, (s + 1) * ring). Positions
/// below `absorbed[s]` are in slot s's rings.
pub const Pool = struct {
    rings: [max_stages]u64 = @splat(0),
    stages: usize,
    slots: usize,
    ring: usize,
    hd: usize,
    available: [max_streams]Available = @splat(.{}),
    absorbed: [max_streams]usize = @splat(0),

    /// Zeros (torch.zeros), as the served pool starts.
    pub fn init(e: *const Engine, a: *prompt.Arena, slots: usize) !Pool {
        const ds = e.w.dspark orelse return error.NoDrafter;
        if (ds.blocks.len > max_stages or slots > max_streams) return error.DrafterTooLarge;
        var p: Pool = .{ .stages = ds.blocks.len, .slots = slots, .ring = @max(e.c.window, e.draft_window) + e.swa_extra, .hd = e.c.head_dim };
        for (0..p.stages) |j| {
            p.rings[j] = try a.take(p.planeBytes());
            try prompt.fill(e, p.rings[j], 0, p.planeBytes());
        }
        return p;
    }

    pub fn planeBytes(p: *const Pool) usize {
        return p.slots * p.ring * p.hd * 2;
    }

    /// Slot s's rows of stage j's plane (DraftPool.views[s].rings[j]).
    pub fn view(p: *const Pool, j: usize, s: usize) u64 {
        return p.rings[j] + s * p.ring * p.hd * 2;
    }
};

/// The points of a pass a checker sees, in the order the served build's recorder takes them (stage j: layer
/// layers + j): each stage's attention input rows and its stage's ring plane, its partial and gather, the MoE's input
/// rows, partial and gather; the streams and pre after the stages; the head's logits (this rank's columns); the drafts.
pub const Point = enum { attn_in, attn_ring, attn_out, attn_gather, moe_in, moe_out, moe_gather, stages_h, stages_pre, local, markov };

/// A checker of a pass's buffers between its steps (synchronized first by the checker): false stops the pass.
pub const Probe = struct {
    ctx: *anyopaque,
    at: *const fn (ctx: *anyopaque, what: Point, stage: usize, dev: u64) anyerror!bool,

    fn check(pb: ?Probe, what: Point, stage: usize, dev: u64) !void {
        const p = pb orelse return;
        if (!try p.at(p.ctx, what, stage, dev)) return error.DraftMismatch;
    }
};

/// An absorb_many item: a drafting stream's slot, its window rows' taps (bf16 [n, taps * D], contiguous rows) and the
/// window's first position.
pub const Item = struct { slot: usize, taps: u64, n: usize, start: usize };

/// The per-step gather of the Markov loop's bests: [world, rows, 4] fp32 into dst.
const MarkovGather = struct {
    e: *const Engine,
    dst: u64,

    fn run(ctx: *anyopaque, send: u64, rows: usize) anyerror!u64 {
        const g: *MarkovGather = @ptrCast(@alignCast(ctx));
        try g.e.gatherF32(send, g.dst, rows * 4);
        return g.dst;
    }
};

const max_result_bytes = max_streams * (max_block + 1) * @sizeOf(i64) + max_rows * @sizeOf(f32);

// dr.out has space for all 16 linear lanes. A keyed tree uses at most
// two. Append the keys in the same H2D upload as the roots. Once expansion
// ends the confidence kernel overwrites this region with the usual scores.
fn stageKeys(ho: []i64, token_bytes: usize, rows: []const ProposalRow) usize {
    const keys = std.mem.sliceAsBytes(rows);
    const end = token_bytes + keys.len;
    std.debug.assert(end <= max_result_bytes);
    @memcpy(std.mem.sliceAsBytes(ho)[token_bytes..end], keys);
    return end;
}

test "keyed tree staging preserves limits and seeds across active and idle replays" {
    const SM = @import("lanes").Sampling;
    for ([_]?SM{ null, .{ .seed = 1, .temperature = 0 }, .{ .seed = 2, .temperature = 1.1 }, .{ .seed = 3, .top_k = 1 }, .{ .seed = 4, .top_p = 1 }, .{ .seed = 5, .min_p = 0.1 } }) |sm| {
        try std.testing.expect(ProposalRow.keyed(sm, 500) == null);
    }
    const keys = [_]ProposalRow{
        ProposalRow.keyed(.{ .seed = 0xfedcba9876543210, .temperature = 0.7 }, 500).?,
        ProposalRow.keyed(.{ .seed = 999 }, 1000).?,
    };
    try std.testing.expectEqual(@as(u64, 501), keys[0].position);
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(ProposalRow));
    for (1..3) |n| for (1..6) |steps| {
        var buf: [36]i64 = @splat(1);
        const start = n * (steps + 1) * 8;
        for ([_][2]ProposalRow{ keys, @splat(.{}), keys }) |pass| {
            const end = stageKeys(&buf, start, pass[0..n]);
            try std.testing.expectEqual(start + 32 * n, end);
            try std.testing.expectEqual(@as(i64, 1), buf[start / 8 - 1]);
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(pass[0..n]), std.mem.asBytes(&buf)[start..end]);
        }
    };
}
const PassShape = struct {
    streams: usize,
    steps: usize,

    fn tokenBytes(shape: PassShape) usize {
        return shape.streams * (shape.steps + 1) * @sizeOf(i64);
    }

    fn bytes(shape: PassShape) usize {
        return shape.tokenBytes() + shape.streams * shape.steps * @sizeOf(f32);
    }
};

const TreePassShape = struct {
    streams: u8,
    steps: usize,
    max_draft: u8,
    max_branch: u8,
    tau_bits: u32,
    mvt_delta: u10,

    fn stage(cfg: @import("tree_spec.zig").Config, tokens: []const i64, steps: usize, budget: u8, depth_limits: u16, ho: []i64) TreePassShape {
        const ts = steps + 1;
        for (tokens, 0..) |token, i| {
            ho[i * ts] = token;
            // Consumed by mvt_init before the first primary token overwrites this column.
            if (cfg.mvt_delta != 0) ho[i * ts + 1] = (cfg.untag(depth_limits) >> @intCast(4 * i)) & 15;
        }
        // Per-replay data, never a graph key or a captured kernel constant.
        if (cfg.mvt_delta != 0 and cfg.prices != null) {
            const tspec = @import("tree_spec.zig");
            const price = cfg.priceFor(depth_limits);
            ho[1] |= @as(i64, price.packedWord()) << 32;
            if (cfg.litetree) {
                const loop_depth: u64 = if (cfg.t3 != null and depth_limits & tspec.t3_tag != 0)
                    3
                else if (depth_limits & tspec.t2_tag != 0)
                    2
                else
                    1;
                ho[1] |= @as(i64, @intCast(loop_depth)) << 56;
            }
        }
        return .{
            .streams = @intCast(tokens.len),
            .steps = steps,
            .max_draft = budget,
            .max_branch = cfg.max_branch,
            .tau_bits = @bitCast(cfg.tau),
            .mvt_delta = cfg.mvt_delta,
        };
    }
};

/// One model owns these graphs and their fixed drafter, chunk, pool and host result buffer.
/// Variable taps, positions and ring slots are staged before replay of an absorb shape.
pub const PassGraphs = struct {
    gpa: std.mem.Allocator,
    map: std.AutoHashMapUnmanaged(Key, cuda.graph.Exec) = .empty,
    result: ?cuda.HostBuffer = null,
    tree_result: ?cuda.HostBuffer = null,

    pub const Key = union(enum) { pass: PassShape, absorb: usize, tree_pass: TreePassShape };

    pub fn init(gpa: std.mem.Allocator) PassGraphs {
        return .{ .gpa = gpa };
    }

    pub fn deinit(g: *PassGraphs) void {
        var it = g.map.valueIterator();
        while (it.next()) |x| x.deinit();
        g.map.deinit(g.gpa);
        if (g.result) |*r| r.free();
        if (g.tree_result) |*r| r.free();
        g.* = undefined;
    }

    pub fn count(g: *const PassGraphs) usize {
        return g.map.count();
    }

    fn hostResult(g: *PassGraphs, d: *const cuda.Driver) ![]align(16) u8 {
        if (g.result == null) g.result = try cuda.HostBuffer.alloc(d, max_result_bytes);
        return g.result.?.bytes;
    }

    fn hostTreeResult(g: *PassGraphs, d: *const cuda.Driver) ![]align(16) u8 {
        const bytes = @import("tree_spec.zig").max_tree_streams * @sizeOf(@import("tree_gpu.zig").PackedOut);
        if (g.tree_result == null) g.tree_result = try cuda.HostBuffer.alloc(d, bytes);
        return g.tree_result.?.bytes;
    }

    fn run(g: *PassGraphs, dr: *Drafter, e: *const Engine, ch: *const Chunk, pool: *const Pool, key: Key) !void {
        if (g.map.getPtr(key)) |x| return x.launchOn(e.s);
        try g.map.ensureUnusedCapacity(g.gpa, 1);
        try cuda.graph.beginCapture(e.s, .thread_local);
        const work = switch (key) {
            .pass => |shape| dr.passBody(e, ch, pool, shape, null, g.result.?.bytes),
            .absorb => |rows| dr.absorbBody(e, ch, pool, rows),
            .tree_pass => unreachable,
        };
        work catch |err| {
            if (cuda.graph.endCapture(e.s)) |got| {
                var x = got;
                x.deinit();
            } else |_| {}
            return err;
        };
        var graph = try cuda.graph.endCapture(e.s);
        defer graph.deinit();
        var exec = try graph.instantiate();
        errdefer exec.deinit();
        try exec.launchOn(e.s);
        g.map.putAssumeCapacity(key, exec);
    }

    fn runTree(
        g: *PassGraphs,
        dr: *Drafter,
        e: *const Engine,
        ch: *const Chunk,
        pool: *const Pool,
        st: *const @import("tree_gpu.zig").Storage,
        cfg: @import("tree_spec.zig").Config,
        shape: TreePassShape,
    ) !void {
        const key: Key = .{ .tree_pass = shape };
        if (g.map.getPtr(key)) |x| return x.launchOn(e.s);
        try g.map.ensureUnusedCapacity(g.gpa, 1);
        try cuda.graph.beginCapture(e.s, .thread_local);
        dr.passTreesBody(e, ch, pool, st, cfg, shape, g.result.?.bytes, g.tree_result.?.bytes) catch |err| {
            if (cuda.graph.endCapture(e.s)) |got| {
                var x = got;
                x.deinit();
            } else |_| {}
            return err;
        };
        var graph = try cuda.graph.endCapture(e.s);
        defer graph.deinit();
        var exec = try graph.instantiate();
        errdefer exec.deinit();
        try exec.launchOn(e.s);
        g.map.putAssumeCapacity(key, exec);
    }
};

/// Only launch sites paired with tree_dependency() in the external image.
/// Leave the one-time pack, attention and commit kernels on the plain path.
/// The gather between rank_batch and mvt_step retains its own ordering.
pub fn enableTreePdl(pdl: *cuda.Stream.Pdl, k: *gpu.Kernels, proposal: *?gpu.ProposalKernels) !void {
    inline for (.{ "build_init", "tiles_batch", "rank_batch", "build_step" }) |name|
        try pdl.bind(&@field(k, name));
    if (k.mvt_init) |*f| try pdl.bind(f);
    if (k.mvt_step) |*f| try pdl.bind(f);
    if (k.markov_q8) |*q| {
        try pdl.bind(&q.bias);
        try pdl.bind(&q.fused);
    }
    if (k.litetree) |*lt| {
        try pdl.bind(&lt.ctx_gate);
        try pdl.bind(&lt.score_level);
    }
    if (k.target) |*target| {
        try pdl.bind(&target.peaks);
        try pdl.bind(&target.collect);
    }
    if (proposal.*) |*p| inline for (@typeInfo(gpu.ProposalKernels).@"struct".field_names) |name|
        try pdl.bind(&@field(p, name));
}

// The TP2 collective ships packed (score, token) keys. Both ranks then have the
// same shortlist and complete Markov tables, including across captured replays.
pub const ProposalPass = struct {
    k: gpu.ProposalKernels,
    width: usize,
    stock_linear: bool,
    params: u64,
    partials: [2]u64,
    ranks: u64,
    candidates: u64,
    scores: u64,

    pub fn init(a: *prompt.Arena, kernels: gpu.ProposalKernels, policy: Proposal, cols: usize) !ProposalPass {
        const width: usize = @min(policy.topk, 2 * cols);
        const k = if (width > 0) width else @as(usize, @import("sampling.zig").max_candidates);
        const rows: usize = if (width > 0) max_rows else max_streams;
        const tiles = (cols + 1023) / 1024;
        const partials = rows * tiles * k * 8;
        return .{
            .k = kernels,
            .width = width,
            .stock_linear = policy.scale == 0 and width == 0,
            .params = try a.take(max_streams * @sizeOf(ProposalRow)),
            .partials = .{ try a.take(partials), try a.take(partials) },
            .ranks = try a.take(2 * rows * k * 8),
            .candidates = try a.take(rows * k * 8),
            .scores = try a.take(max_streams * k * 8),
        };
    }

    fn select(p: ProposalPass, dr: *const Drafter, e: *const Engine, rows: usize, level: usize, ts: usize, conditional: bool) !void {
        const mk = dr.mk;
        const k = if (conditional) @as(usize, @import("sampling.zig").max_candidates) else p.width;
        var width = mk.cols;
        var src = dr.local + level * width * 4;
        var stride = if (conditional) dr.n * width else width;
        var mode: i32 = @intFromBool(conditional);
        var buf: usize = 0;
        while (true) {
            const tiles = (width + 1023) / 1024;
            try gpu.run(p.k.select, e.s, .{ .x = @intCast(tiles), .y = @intCast(rows) }, .{ .x = 256 }, .{
                src,                p.partials[buf], gpu.int(width), gpu.int(stride), gpu.int(mk.seg0 * mk.n_cols), gpu.int(k), mode,
                dr.out + level * 8, gpu.int(ts),     mk.slot,        mk.cache,        dr.msc.stage,
            });
            src = p.partials[buf];
            if (tiles == 1) break;
            width = tiles * k;
            stride = width;
            buf ^= 1;
            mode = 2;
        }
        try e.gatherF32(src, p.ranks, rows * k * 2);
        try gpu.run(p.k.merge, e.s, .{ .x = @intCast(rows) }, .{ .x = 256 }, .{ p.ranks, p.candidates, gpu.int(k) });
    }

    fn bias(p: ProposalPass, dr: *const Drafter, e: *const Engine, previous: u64, ts: usize, parents: usize, w_per: usize, level: usize) !void {
        try gpu.run(p.k.bias, e.s, .{ .x = @intCast((p.width + 7) / 8), .y = @intCast(parents) }, .{ .x = 256 }, .{
            p.candidates, previous,   gpu.int(ts),             gpu.int(w_per), gpu.int(dr.n), gpu.int(level), gpu.int(p.width),
            dr.mk.emb,    dr.mk.head, gpu.int(dr.mk.rank_dim), p.scores,
        });
    }

    fn choose(p: ProposalPass, dr: *const Drafter, e: *const Engine, parents: usize, w_per: usize, level: usize, ts: usize, stats: u64) !void {
        const k = if (p.width > 0) p.width else @as(usize, @import("sampling.zig").max_candidates);
        try gpu.run(p.k.choose, e.s, .{ .x = @intCast(parents) }, .{ .x = 256 }, .{
            if (p.width > 0) p.scores else p.candidates, gpu.int(k), p.params, gpu.int(level), gpu.int(w_per), dr.out, gpu.int(ts), stats,
        });
    }

    fn linear(p: ProposalPass, dr: *const Drafter, e: *const Engine, shape: PassShape) !void {
        const N = shape.streams;
        const ts = shape.steps + 1;
        if (p.width > 0) try p.select(dr, e, N * dr.n, 0, ts, false);
        for (0..shape.steps) |level| {
            const previous = dr.out + level * 8;
            if (p.width > 0) {
                try p.bias(dr, e, previous, ts, N, 1, level);
            } else {
                if (dr.q8) |q| {
                    try q.bias(e.s, dr.mk, previous, ts, dr.msc.stage, N);
                } else try dr.mk.bias(e.t, previous, ts, dr.mk.slot, dr.msc.stage, dr.mk.cols, N);
                try p.select(dr, e, N, level, ts, true);
            }
            try p.choose(dr, e, N, 1, level, ts, 0);
        }
    }
};

pub const MarkovQ8 = struct {
    head: u64, // pre-swizzled int8 [n_tiles * 65536]
    scales: u64, // fp32 [n_tiles * 256]
    n_tiles: usize,
    k: gpu.MarkovQ8Kernels,

    pub fn bias(q: MarkovQ8, s: cuda.Stream, mk: tri_markov.Markov, tok: u64, t_stride: usize, out: u64, n_rows: usize) !void {
        try gpu.run(q.k.bias, s, .{ .x = @intCast(q.n_tiles) }, .{ .x = 256 }, .{
            tok, gpu.int(t_stride), mk.slot, mk.emb, q.head, q.scales, out, gpu.int(mk.cols), gpu.int(n_rows), gpu.int(mk.cols),
        });
    }
};

pub const LiteTreeState = struct {
    weights: u64,
    ctx_h: u64, // fp32 [max_tree_streams * max_depth, 16]
    ctx_gate: u64, // fp32 [max_tree_streams * max_depth, 256]
    k: gpu.LiteTreeKernels,
};

pub const Drafter = struct {
    proposal: ?ProposalPass = null,
    q8: ?MarkovQ8 = null,
    litetree: ?LiteTreeState = null,
    sampling_rows: [max_streams]ProposalRow = @splat(.{}),
    ds: weights.DSpark,
    n: usize, // a stream's block rows: [token, noise x (n - 1)]
    noise: i64,
    topk: usize,
    slots_moe: usize, // the MoE's slots a row: top-k routed and the shared expert
    taps_w: usize, // the taps' row width: taps * D
    // the pass's index rows (int64, max_rows a row: ids, positions, window positions, ring bases, zeros, -1), bidx
    // [max_rows, n] (each row's stream's block rows; a single-split pass's padded to 16 columns of -1), wlo int64 [1] =
    // 0 (Model._zero)
    rows: u64,
    bidx: u64,
    wlo: u64,
    // the streams and the mHC state
    h: u64,
    h_alt: u64,
    x: u64,
    part: u64,
    pre: u64,
    pre_a: u64,
    pre_f: u64,
    post: u64,
    comb: u64,
    // attention
    qa: u64,
    ykv: u64,
    qr: u64,
    xhq: u64, // fp16 [R, q_lora]: wq_b's rotated input rows (the RMSNorm writes them)
    q: u64,
    kvb: u64, // bf16 [R, head_dim]: the block rows' keys
    o: u64,
    pm_: u64,
    pl_: u64,
    po_: u64,
    u: u64,
    xb: u64, // fp16 [R, wo_b.k]: wo_b's rotated input rows (wo_a's epilogue writes them)
    pa: u64,
    ga: u64,
    // MoE
    gl: u64,
    xf: u64, // fp32 [R, D]: a wide pass's rows for the gate's cuBLAS matmul
    gate_f: [max_stages]u64, // fp32 [experts, D]: each stage's gate widened (gate_w.float())
    pick: u64,
    mw: u64,
    pm: u64,
    gm: u64,
    xsd: exl3_experts.DecodeScratch,
    xs: exl3_experts.Scratch, // a pass of EXACT_ROWS rows or more (13+ streams): the chunk path on a scratch of its own (d48)
    // the head
    xc: u64, // bf16 [R, D]: the collapsed streams (pre-norm: the confidence head reads them)
    xn: u64,
    local: u64, // fp32 [R, this rank's vocabulary columns]
    // the Markov loop
    mk: tri_markov.Markov,
    msc: tri_markov.Scratch,
    mg: u64, // fp32 [world, max_streams, 4]: a step's gathered bests
    out: u64, // int64 [max_streams, n + 1]: each stream's last token, then its drafts
    // the confidence head
    conf_kernel: cuda.Function,
    window_kernel: ?cuda.Function,
    // absorbs: the taps rows (one item's or the items' cat), main_proj's rows, main_x, each stage's wkv rows, the
    // keys' normed rows (kv_norm_rope's out, not read), positions and ring rows
    at: u64,
    ay: u64,
    ax: u64,
    ak: [max_stages]u64,
    ao: u64,
    apos: u64,
    arows: u64,
    // the pass's graphs (BatchDraftGraph: one a streams and steps; null: eager)
    graphs: ?*PassGraphs = null,
    // the last pass on the host: each stream's drafts and confidences (`steps` of them)
    streams: usize = 0,
    steps: usize = 0,
    drafts: [max_streams][max_block]i64 = undefined,
    confs: [max_streams][max_block]f32 = undefined,

    /// Every buffer for passes of up to max_rows rows and absorbs of up to a ring of rows; the Markov loop's cached
    /// bias rows (Markov.fill, at load as served) for rank s.rank of s.world.
    pub fn init(e: *const Engine, a: *prompt.Arena, sp: plan.Split) !Drafter {
        const c = e.c;
        const ds = e.w.dspark orelse return error.NoDrafter;
        if (ds.blocks.len > max_stages or c.dspark_block > max_block or c.dspark_block == 0) return error.DrafterTooLarge;
        const d = c.hidden;
        const hc = c.hc;
        const hd = c.head_dim;
        const R = max_rows;
        const b0 = ds.blocks[0];
        const hl = b0.wq_b.n / hd; // the blocks' heads (TP2's on a 2D node too: TP2 inside the pair)
        var dr: Drafter = undefined;
        dr.proposal = null;
        dr.q8 = null;
        dr.litetree = null;
        dr.sampling_rows = @splat(.{});
        dr.ds = ds;
        dr.n = c.dspark_block;
        dr.noise = c.dspark_noise;
        dr.topk = c.draft_top_k;
        dr.slots_moe = c.draft_top_k + 1;
        dr.taps_w = c.dspark_taps.slice().len * d;
        dr.streams = 0;
        dr.steps = 0;
        dr.graphs = null;
        dr.rows = try a.take(6 * R * 8);
        dr.bidx = try a.take(R * pick_pad * 8);
        dr.wlo = try a.take(8);
        try prompt.fill(e, dr.wlo, 0, 8);
        dr.h = try a.take(R * hc * d * 2);
        dr.h_alt = try a.take(R * hc * d * 2);
        dr.x = try a.take(R * d * 2);
        dr.part = try a.take(R * tri_basic.hc_blocks * 32 * 4);
        dr.pre = try a.take(R * hc * 4);
        dr.pre_a = try a.take(R * hc * 4);
        dr.pre_f = try a.take(R * hc * 4);
        dr.post = try a.take(R * hc * 4);
        dr.comb = try a.take(R * hc * hc * 4);
        dr.qa = try a.take(R * b0.wq_a.n * 2);
        dr.ykv = try a.take(R * hd * 2);
        dr.qr = try a.take(R * b0.wq_a.n * 2);
        dr.xhq = try a.take(R * b0.wq_b.k * 2);
        dr.q = try a.take(R * hl * hd * 2);
        dr.kvb = try a.take(R * hd * 2);
        dr.o = try a.take(R * hl * hd * 2);
        dr.pm_ = try a.take(R * hl * tri_attn.attn_splits * 4);
        dr.pl_ = try a.take(R * hl * tri_attn.attn_splits * 4);
        dr.po_ = try a.take(R * hl * tri_attn.attn_splits * hd * 4);
        dr.u = try a.take(R * b0.groups * b0.wo_a[0].n * 2);
        dr.xb = try a.take(R * b0.wo_b.k * 2);
        dr.pa = try a.take(R * d * 4);
        dr.ga = try a.take(e.world * R * d * 4);
        const ne: usize = b0.experts.count - 1;
        dr.gl = try a.take(@max(16 * (d / 256), R) * ne * 4);
        dr.xf = try a.take(R * d * 4);
        dr.gate_f = @splat(0);
        for (ds.blocks, 0..) |lay, j| {
            dr.gate_f[j] = try a.take(ne * d * 4);
            try e.ops.f16ToF32(e.s, lay.gate_w, dr.gate_f[j], ne * d);
        }
        dr.pick = try a.take(R * dr.slots_moe * 4);
        dr.mw = try a.take(R * dr.slots_moe * 4);
        dr.pm = try a.take(R * d * 4);
        dr.gm = try a.take(e.world * R * d * 4);
        // Model._moe_scratch(("moe", top-k + 1, the stages' experts, decode)): one decode scratch of their own
        dr.xsd = try prompt.decodeScratch(e, a, b0.experts, dr.slots_moe);
        {
            const ex = b0.experts;
            const sz = exl3_experts.Scratch.sizes(R, dr.slots_moe, ex.dims, ex.width, ex.count);
            dr.xs.rows = R;
            dr.xs.slots = dr.slots_moe;
            inline for (.{ "xg", "xu", "xd", "z", "no_y", "ids", "count", "counts", "members", "work_gu", "work_d" }, 0..) |f, j| {
                @field(dr.xs, f) = try a.take(sz[j]);
            }
        }
        dr.xc = try a.take(R * d * 2);
        dr.xn = try a.take(R * d * 2);
        dr.local = try a.take(R * e.w.head.n * 4);
        // the Markov loop: every token's slot -1 (none), then the cached rows of the first 256 frequent tokens
        const none = try a.take(c.vocab * 4);
        try e.d.check(e.d.api.cuMemsetD32Async(none, 0xffffffff, c.vocab, e.s.handle), "cuMemsetD32Async");
        dr.mk = if (e.two) |tw| try draft2d.markov(c.*, tw, ds.markov_head, ds.markov_embed, none) else try tri_markov.Markov.init(c.*, sp, ds.markov_head, ds.markov_embed, none);
        const k = markov_tokens.cached.len;
        const tok = try a.take(k * 8);
        try prompt.upload(e, tok, &markov_tokens.cached, k * 8);
        const cache = try a.take(k * dr.mk.cols * 2);
        const slot = try a.take(c.vocab * 4);
        {
            const host = try std.heap.page_allocator.alloc(i32, c.vocab);
            defer std.heap.page_allocator.free(host);
            @memset(host, -1);
            for (markov_tokens.cached, 0..) |t, j| host[@intCast(t)] = @intCast(j);
            try prompt.upload(e, slot, host.ptr, c.vocab * 4);
            try e.s.synchronize(); // (the host table is freed next)
        }
        try dr.mk.fill(e.t, tok, k, cache, slot);
        dr.msc = .{
            .pv = try a.take(max_streams * dr.mk.n_part * 4),
            .pi = try a.take(max_streams * dr.mk.n_part * 4),
            .send = try a.take(max_streams * 4 * 4),
            .stage = try a.take(max_streams * dr.mk.cols * 2),
        };
        try prompt.fill(e, dr.msc.send, 0, max_streams * 4 * 4);
        dr.mg = try a.take(dr.mk.world * max_streams * 4 * 4);
        dr.out = try a.take(max_result_bytes); // active token rows immediately followed by active fp32 confidences
        // the confidence head
        dr.conf_kernel = try e.ops.family.function("tf_dspark_conf_kernel");
        dr.window_kernel = if (e.draft_window == 0) null else blk: {
            if (hd != 512) return error.BadDraftWindow;
            break :blk try e.ops.family.function("tf_dspark_window_kernel");
        };
        // Projection scratch is independent of the retained history. Prompt
        // absorb uses tiles of at most 128 rows; verify absorbs at most 48.
        const ring = c.window + e.swa_extra;
        dr.at = try a.take(ring * dr.taps_w * 2);
        dr.ay = try a.take(ring * d * 2);
        dr.ax = try a.take(ring * d * 2);
        dr.ak = @splat(0);
        for (0..ds.blocks.len) |j| dr.ak[j] = try a.take(ring * hd * 2);
        dr.ao = try a.take(ring * hd * 2);
        const ring_stride = std.mem.alignForward(usize, ring, 2);
        dr.apos = try a.take((ring_stride + ring) * 8);
        dr.arows = dr.apos + ring_stride * 8;
        return dr;
    }

    /// Pack this rank's FP16 markov_head into pre-swizzled INT8 + FP32 scales once at load.
    pub fn enableMarkovQ8(dr: *Drafter, e: *const Engine, a: *prompt.Arena, k: gpu.MarkovQ8Kernels) !usize {
        if (dr.mk.rank_dim != 256 or dr.mk.segs != 1 or dr.mk.lg_w != 0) return error.BadMarkovQ8;
        const n_tiles = (dr.mk.cols + 255) / 256;
        const q8_bytes = n_tiles * 65536;
        const scale_bytes = n_tiles * 256 * 4;
        const head = try a.take(q8_bytes);
        const scales = try a.take(scale_bytes);
        try gpu.run(k.pack, e.s, .{ .x = @intCast(n_tiles) }, .{ .x = 256 }, .{
            dr.mk.head,
            gpu.int(dr.mk.seg0 * dr.mk.n_cols),
            gpu.int(dr.mk.cols),
            head,
            scales,
        });
        dr.q8 = .{ .head = head, .scales = scales, .n_tiles = n_tiles, .k = k };
        return q8_bytes + scale_bytes;
    }

    /// Enable Wave r66 Track C Stage 2 LiteTree-DSpark rescorer with preloaded BF16 weights.
    pub fn enableLiteTree(dr: *Drafter, e: *const Engine, a: *prompt.Arena, weights_ptr: u64, k: gpu.LiteTreeKernels) !void {
        if (e.c.hidden != 5120 or dr.mk.rank_dim != 256) return error.BadLiteTreeWeights;
        const tspec = @import("tree_spec.zig");
        const max_slots = tspec.max_tree_streams * tspec.max_depth;
        const ctx_h = try a.take(max_slots * 16 * 4);
        const ctx_gate = try a.take(max_slots * 256 * 4);
        dr.litetree = .{ .weights = weights_ptr, .ctx_h = ctx_h, .ctx_gate = ctx_gate, .k = k };
    }

    fn row(dr: *const Drafter, i: usize) u64 {
        return dr.rows + i * max_rows * 8;
    }

    /// Drafter.absorb into slot `slot`'s view: the target's taps rows of positions start .. start + n - 1 (bf16
    /// [n, taps * D], contiguous) into every stage's ring, the last ring rows of them: main_x = RMSNorm(main_proj @
    /// taps), each stage's wkv of it normed and roped into its ring row (position % ring).
    pub fn absorb(dr: *Drafter, e: *const Engine, ch: *const Chunk, pool: *Pool, slot: usize, taps: u64, n: usize, start: usize) !void {
        if (n == 0 or slot >= pool.slots) return error.BadAbsorb;
        const keep = @min(n, pool.ring);
        if (keep > prompt_absorb_rows) return error.BadAbsorb; // the caller packs one projection tile
        const first = start + n - keep;
        var pos: [prompt_absorb_rows]i64 = undefined;
        var rows: [prompt_absorb_rows]i64 = undefined;
        for (0..keep) |r| {
            pos[r] = @intCast(first + r);
            rows[r] = @intCast((first + r) % pool.ring);
        }
        try prompt.upload(e, dr.apos, &pos, keep * 8);
        try prompt.upload(e, dr.arows, &rows, keep * 8);
        try dr.mainKeys(e, ch, taps + (n - keep) * dr.taps_w * 2, keep);
        for (dr.ds.blocks, 0..) |lay, j| {
            try tri_norm.kvNormRope(e.t, dr.ak[j], lay.kv_norm, e.plain.cos, e.plain.sin, dr.apos, pool.view(j, slot), pool.ring, dr.arows, e.c.eps, true, e.c.rope_dim, dr.ao, keep, e.c.head_dim);
        }
        if (dr.window_kernel != null) pool.available[slot].write(first, keep, pool.ring);
        pool.absorbed[slot] = start + n;
    }

    /// Drafter.absorb_many: every item's rows in one pass over the pool's planes (ring row slot * ring + position %
    /// ring); the caller sets each slot's `absorbed` (eager: the kept length, known after sampling).
    pub fn absorbMany(dr: *Drafter, e: *const Engine, ch: *const Chunk, pool: *Pool, items: []const Item) !void {
        var n: usize = 0;
        for (items) |it| {
            if (it.slot >= pool.slots or it.n > max_absorb - n) return error.BadAbsorb;
            n += it.n;
        }
        if (n == 0) return;
        if (n > pool.ring) return error.BadAbsorb;

        // The AOT KV kernel can specialize both pointers as 16-byte aligned.
        const row_offset = std.mem.alignForward(usize, n, 2);
        var indices: [2 * max_absorb + 1]i64 = undefined;
        indices[n] = 0; // padding for an odd row count
        var at: usize = 0;
        var span: usize = 0;
        var source: u64 = 0;
        const stride = dr.taps_w * 2;
        for (items) |it| {
            if (it.n == 0) continue;
            if (at == 0 or it.taps != source + (at - span) * stride) {
                if (at > span) try dr.copyTaps(e, source, span, at - span);
                span = at;
                source = it.taps;
            }
            for (it.start..it.start + it.n) |pos| {
                indices[at] = @intCast(pos);
                indices[row_offset + at] = @intCast(it.slot * pool.ring + pos % pool.ring);
                at += 1;
            }
        }
        try dr.copyTaps(e, source, span, at - span);
        try prompt.upload(e, dr.apos, &indices, (row_offset + n) * 8);
        if (dr.graphs != null and !e.copy_exact) {
            try dr.graphs.?.run(dr, e, ch, pool, .{ .absorb = n });
        } else try dr.absorbBody(e, ch, pool, n);
        if (dr.window_kernel != null) for (items) |it| {
            if (it.n > 0) pool.available[it.slot].write(it.start, it.n, pool.ring);
        };
    }

    fn copyTaps(dr: *Drafter, e: *const Engine, source: u64, row0: usize, rows: usize) !void {
        const stride = dr.taps_w * 2;
        try e.d.check(e.d.api.cuMemcpyDtoDAsync_v2(dr.at + row0 * stride, source, rows * stride, e.s.handle), "cuMemcpyDtoDAsync");
    }

    fn absorbBody(dr: *Drafter, e: *const Engine, ch: *const Chunk, pool: *const Pool, n: usize) !void {
        try dr.mainKeys(e, ch, dr.at, n);
        for (dr.ds.blocks, 0..) |lay, j| {
            try tri_norm.kvNormRope(e.t, dr.ak[j], lay.kv_norm, e.plain.cos, e.plain.sin, dr.apos, pool.rings[j], pool.slots * pool.ring, dr.apos + std.mem.alignForward(usize, n, 2) * 8, e.c.eps, true, e.c.rope_dim, dr.ao, n, e.c.head_dim);
        }
    }

    /// main_x = RMSNorm(main_proj @ taps) of n rows, then every stage's wkv of it (stage_kv: one group).
    fn mainKeys(dr: *Drafter, e: *const Engine, ch: *const Chunk, taps: u64, n: usize) !void {
        const c = e.c;
        const d = c.hidden;
        const hd = c.head_dim;
        try prompt.grouped(e, ch, n, &.{dr.ds.main_proj}, &.{taps}, &.{dr.taps_w}, &.{dr.ay}, &.{d}, &.{.bf16});
        try tri_basic.rmsnorm(e.t, dr.ay, d, dr.ds.main_norm, dr.ax, d, c.eps, n, d);
        const S = dr.ds.blocks.len;
        var ls: [max_stages]weights.Linear = undefined;
        var xs: [max_stages]u64 = undefined;
        var ldxs: [max_stages]usize = undefined;
        var ldos: [max_stages]usize = undefined;
        var types: [max_stages]exl3_linear.DType = undefined;
        for (dr.ds.blocks, 0..) |lay, j| {
            ls[j] = lay.wkv;
            xs[j] = dr.ax;
            ldxs[j] = d;
            ldos[j] = hd;
            types[j] = .bf16;
        }
        try prompt.grouped(e, ch, n, ls[0..S], xs[0..S], ldxs[0..S], dr.ak[0..S], ldos[0..S], types[0..S]);
    }

    /// BatchDraftGraph.run for N streams (tokens at positions q0 in slots): each stream's `steps` drafts and their
    /// confidences into drafts / confs. Each slot's rings hold its positions before q0 (absorbed).
    pub fn pass(dr: *Drafter, e: *const Engine, ch: *const Chunk, pool: *const Pool, tokens: []const i64, q0: []const i64, slots: []const i64, steps: usize, probe: ?Probe) !void {
        const N = tokens.len;
        const n = dr.n;
        const R = N * n;
        if (N == 0 or N > max_streams or R > max_rows or q0.len != N or slots.len != N) return notPorted(@src());
        if (steps == 0 or steps > n) return error.BadDraftPass;
        // _body's index rows: ids [token, noise ...], positions q0 + j, window positions q0 - 1, ring bases
        var hv: [6 * max_rows]i64 = @splat(0);
        var hb: [max_rows * pick_pad]i64 = @splat(-1);
        const bw: usize = if (R > tri.decode_rows) pick_pad else n; // the pick list's columns
        for (0..N) |i| {
            if (slots[i] < 0 or slots[i] >= pool.slots) return error.BadSlot;
            if (q0[i] < 0) return error.BadDraftPass;
            const count = if (dr.window_kernel != null) pool.available[@intCast(slots[i])].count(@intCast(q0[i]), e.draft_window) else 0;
            for (0..n) |j| {
                const r = i * n + j;
                hv[0 * max_rows + r] = if (j == 0) tokens[i] else dr.noise;
                hv[1 * max_rows + r] = q0[i] + @as(i64, @intCast(j));
                hv[2 * max_rows + r] = q0[i] - 1;
                hv[3 * max_rows + r] = slots[i] * @as(i64, @intCast(pool.ring));
                hv[4 * max_rows + r] = @intCast(count); // stock compressed base, or available history
                hv[5 * max_rows + r] = -1;
                for (0..n) |k| hb[r * bw + k] = @intCast(i * n + k);
            }
        }
        if (dr.proposal) |p| try prompt.upload(e, p.params, &dr.sampling_rows, N * @sizeOf(ProposalRow));
        try prompt.upload(e, dr.rows, &hv, hv.len * 8);
        try prompt.upload(e, dr.bidx, &hb, R * bw * 8);
        // the Markov loop's out [N, steps + 1]: each stream's last token first
        const ts = steps + 1;
        var ho: [max_streams * (max_block + 1)]i64 = @splat(0);
        for (0..N) |i| ho[i * ts] = tokens[i];
        try prompt.upload(e, dr.out, &ho, N * ts * 8);
        const shape: PassShape = .{ .streams = N, .steps = steps };
        // A captured copy needs a stable pinned destination until all graph execs are destroyed.
        var eager: [max_result_bytes]u8 align(16) = undefined;
        const host = if (dr.graphs) |g| try g.hostResult(e.d) else &eager;
        if (dr.graphs != null and probe == null) {
            try dr.graphs.?.run(dr, e, ch, pool, .{ .pass = shape });
        } else {
            try dr.passBody(e, ch, pool, shape, probe, host);
        }
        try e.s.synchronize();
        const ids = std.mem.bytesAsSlice(i64, host[0..shape.tokenBytes()]);
        const hc = std.mem.bytesAsSlice(f32, host[shape.tokenBytes()..shape.bytes()]);
        for (0..N) |i| for (0..steps) |j| {
            dr.drafts[i][j] = ids[i * ts + 1 + j];
            dr.confs[i][j] = hc[i * steps + j];
        };
        dr.streams = N;
        dr.steps = steps;
    }

    /// Multi-stream (N=1..4) DSpark pass with zero-sync on-GPU batched Markov tree expansion.
    /// Replaces the 5-step linear Markov loop inside the captured CUDA graph while still
    /// emitting the exact primary chains and confidences for linear fallback on all N streams.
    pub fn passTrees(
        dr: *Drafter,
        e: *const Engine,
        ch: *const Chunk,
        pool: *const Pool,
        st: *const @import("tree_gpu.zig").Storage,
        cfg: @import("tree_spec.zig").Config,
        tokens: []const i64,
        q0: []const i64,
        slots: []const i64,
        steps: usize,
        budget: u8,
        depth_limits: u16,
        out_trees: []@import("tree_spec.zig").Tree,
    ) !void {
        const tspec = @import("tree_spec.zig");
        const N = tokens.len;
        const n = dr.n;
        const R = N * n;
        if (N == 0 or N > st.max_streams or N > tspec.max_tree_streams or q0.len != N or slots.len != N or out_trees.len != N) return error.BadDraftPass;
        if (steps == 0 or steps > n or R > max_rows) return error.BadDraftPass;
        if (cfg.mvt_delta != 0 and steps > tspec.max_depth) return error.BadDraftPass;
        const max_budget = if (cfg.mvt_delta != 0) cfg.streamBudget(N) else st.r_cap / N -| 1;
        if (budget == 0 or budget > max_budget) return error.BadTreeLayout;
        if (dr.mk.world != 2 or dr.mk.lg_w != 0 or (dr.mk.cols + 255) / 256 > 256) return error.BadTreeLayout;
        var hv: [6 * max_rows]i64 = @splat(0);
        var hb: [max_rows * pick_pad]i64 = @splat(-1);
        const bw: usize = if (R > tri.decode_rows) pick_pad else n;
        for (0..N) |i| {
            if (slots[i] < 0 or slots[i] >= pool.slots) return error.BadSlot;
            if (q0[i] < 0) return error.BadDraftPass;
            const count = if (dr.window_kernel != null) pool.available[@intCast(slots[i])].count(@intCast(q0[i]), e.draft_window) else 0;
            for (0..n) |j| {
                const r = i * n + j;
                hv[0 * max_rows + r] = if (j == 0) tokens[i] else dr.noise;
                hv[1 * max_rows + r] = q0[i] + @as(i64, @intCast(j));
                hv[2 * max_rows + r] = q0[i] - 1;
                hv[3 * max_rows + r] = slots[i] * @as(i64, @intCast(pool.ring));
                hv[4 * max_rows + r] = @intCast(count);
                hv[5 * max_rows + r] = -1;
                for (0..n) |k| hb[r * bw + k] = @intCast(i * n + k);
            }
        }
        if (dr.proposal) |p| try prompt.upload(e, p.params, &dr.sampling_rows, N * @sizeOf(ProposalRow));
        try prompt.upload(e, dr.rows, &hv, hv.len * 8);
        try prompt.upload(e, dr.bidx, &hb, R * bw * 8);
        const ts = steps + 1;
        // Reserve stack space for max_tree_streams (4) token rows + 4 ProposalRows (320 B <= max_result_bytes).
        var ho: [tspec.max_tree_streams * (max_block + 1) + tspec.max_tree_streams * (@sizeOf(ProposalRow) / 8)]i64 = @splat(0);
        const tree_shape = TreePassShape.stage(cfg, tokens, steps, budget, depth_limits, &ho);
        const token_bytes = N * ts * 8;
        const bytes = if (cfg.usesKeys()) stageKeys(&ho, token_bytes, dr.sampling_rows[0..N]) else token_bytes;
        try prompt.upload(e, dr.out, &ho, bytes);

        const shape: PassShape = .{ .streams = N, .steps = steps };
        var eager: [max_result_bytes]u8 align(16) = undefined;
        var eager_tree: [tspec.max_tree_streams * @sizeOf(gpu.PackedOut)]u8 align(16) = undefined;
        const host = if (dr.graphs) |g| try g.hostResult(e.d) else &eager;
        const tree_host = if (dr.graphs) |g| try g.hostTreeResult(e.d) else &eager_tree;
        if (dr.graphs) |g| {
            try g.runTree(dr, e, ch, pool, st, cfg, tree_shape);
        } else {
            try dr.passTreesBody(e, ch, pool, st, cfg, tree_shape, host, tree_host);
        }
        try e.s.synchronize();
        const ids = std.mem.bytesAsSlice(i64, host[0..shape.tokenBytes()]);
        const hc = std.mem.bytesAsSlice(f32, host[shape.tokenBytes()..shape.bytes()]);
        for (0..N) |i| for (0..steps) |j| {
            dr.drafts[i][j] = ids[i * ts + 1 + j];
            dr.confs[i][j] = hc[i * steps + j];
        };
        dr.streams = N;
        dr.steps = steps;
        const packed_outs: [*]const gpu.PackedOut = @ptrCast(@alignCast(tree_host.ptr));
        for (0..N) |i| {
            out_trees[i] = try packed_outs[i].unpack(@intCast(q0[i]), e.c.window + e.swa_extra);
        }
    }

    fn passStagesAndHead(dr: *Drafter, e: *const Engine, ch: *const Chunk, pool: *const Pool, N: usize, probe: ?Probe) !void {
        const c = e.c;
        const t = e.t;
        const n = dr.n;
        const R = N * n;
        const d = c.hidden;
        // the streams: every row's token embedding in each stream, pre (1, 0, 0, 0)
        try tri_basic.embedInit(t, e.w.embed, dr.row(0), dr.h, dr.pre, R, d, c.hc);
        // _stages_fused
        var h = dr.h;
        var spare = dr.h_alt;
        var pre = dr.pre;
        var pre_f = dr.pre_f;
        var pending: ?u64 = null;
        for (dr.ds.blocks, 0..) |lay, j| {
            h = try dr.mix(e, h, &spare, &pending, lay.hc_attn, pre, lay.attn_norm, dr.pre_a, R);
            try Probe.check(probe, .attn_in, j, dr.x);
            try Probe.check(probe, .attn_ring, j, pool.rings[j]);
            try dr.attention(e, ch, pool, j, R);
            try Probe.check(probe, .attn_out, j, dr.pa);
            if (e.two) |tw| try tw.pairGather(e, dr.pa, dr.ga, R, d, 4) else try e.gatherF32(dr.pa, dr.ga, R * d);
            try Probe.check(probe, .attn_gather, j, dr.ga);
            pending = dr.ga;
            h = try dr.mix(e, h, &spare, &pending, lay.hc_ffn, dr.pre_a, lay.ffn_norm, pre_f, R);
            try Probe.check(probe, .moe_in, j, dr.x);
            try dr.moe(e, j, R);
            try Probe.check(probe, .moe_out, j, dr.pm);
            if (e.two) |tw| try tw.pairGather(e, dr.pm, dr.gm, R, d, 4) else try e.gatherF32(dr.pm, dr.gm, R * d);
            try Probe.check(probe, .moe_gather, j, dr.gm);
            pending = dr.gm;
            std.mem.swap(u64, &pre, &pre_f);
        }
        try tri_basic.hcPost(t, dr.gm, h, dr.post, dr.comb, h, e.world, R, d);
        const S = dr.ds.blocks.len;
        try Probe.check(probe, .stages_h, S, h);
        try Probe.check(probe, .stages_pre, S, pre);
        // the head on every row (this rank's columns: the Markov loop scores them without a gather)
        try tri_basic.collapse(t, h, pre, dr.xc, R, d);
        try tri_basic.rmsnorm(t, dr.xc, d, dr.ds.norm, dr.xn, d, c.eps, R, d);
        const head_input = if (dr.ds.adapter) |*adapter| blk: {
            try adapter.apply(e.s, dr.xn, dr.xf, dr.x, R);
            break :blk dr.x;
        } else dr.xn;
        try prompt.grouped(e, ch, R, &.{e.w.head}, &.{head_input}, &.{d}, &.{dr.local}, &.{e.w.head.n}, &.{.f32});
        try Probe.check(probe, .local, S, dr.local);
    }

    fn passTreesBody(
        dr: *Drafter,
        e: *const Engine,
        ch: *const Chunk,
        pool: *const Pool,
        st: *const @import("tree_gpu.zig").Storage,
        cfg: @import("tree_spec.zig").Config,
        tshape: TreePassShape,
        host: []u8,
        tree_host: []u8,
    ) !void {
        const N: usize = tshape.streams;
        const steps = tshape.steps;
        const budget = tshape.max_draft;
        const c = e.c;
        const d = c.hidden;
        const n = dr.n;
        const mk = dr.mk;
        const ts = steps + 1;
        try dr.passStagesAndHead(e, ch, pool, N, null);

        if (dr.proposal) |p| if (p.width > 0) try p.select(dr, e, N * n, 0, ts, false);
        const n_tiles = (mk.cols + 255) / 256;
        const w_per_next: usize = @min(@as(usize, @import("tree_spec.zig").max_rows) / N, @as(usize, budget) + 1);
        const mvt = tshape.mvt_delta != 0;
        const pooled_width = @min(st.r_cap, N * (@as(usize, budget) + 1));
        const pad_tok: i32 = @intCast(markov_tokens.cached[0]);
        try gpu.run(if (mvt) st.k.mvt_init.? else st.k.build_init, e.s, .{ .x = @intCast(N) }, .{ .x = 32 }, .{
            dr.out, st.build_work, gpu.int(ts), pad_tok, gpu.int(w_per_next),
        });
        if (mvt) if (dr.litetree) |lt| {
            try gpu.run(lt.k.ctx_gate, e.s, .{ .x = @intCast(steps), .y = @intCast(N) }, .{ .x = 256 }, .{
                dr.xn, lt.weights, gpu.int(n), gpu.int(steps), lt.ctx_h, lt.ctx_gate,
            });
        };
        for (0..steps) |level| {
            const w_per_cur: usize = if (level == 0) 1 else w_per_next;
            const w_tot_cur: usize = if (mvt and level != 0) pooled_width else N * w_per_cur;
            // A zero stride selects the MVT workspace's row-to-stream lookup.
            const stride = if (mvt) 0 else gpu.int(w_per_cur);
            if (dr.proposal != null and dr.proposal.?.width > 0) {
                const p = dr.proposal.?;
                try p.bias(dr, e, st.build_work, 1, w_tot_cur, w_per_cur, level);
                try p.choose(dr, e, w_tot_cur, w_per_cur, level, ts, st.ranks);
            } else {
                if (dr.proposal == null and dr.q8 != null) {
                    const q = dr.q8.?;
                    try gpu.run(q.k.fused, e.s, .{ .x = @intCast(n_tiles) }, .{ .x = 256 }, .{
                        dr.local,
                        mk.emb,
                        q.head,
                        q.scales,
                        mk.cache,
                        mk.slot,
                        st.build_work,
                        gpu.int(w_tot_cur),
                        gpu.int(level),
                        gpu.int(n),
                        stride,
                        gpu.int(mk.cols),
                        gpu.int(mk.seg0 * mk.n_cols),
                        st.partials,
                        gpu.int(n_tiles),
                    });
                } else {
                    if (dr.q8) |q| {
                        try q.bias(e.s, mk, st.build_work, 1, dr.msc.stage, w_tot_cur);
                    } else try mk.bias(e.t, st.build_work, 1, mk.slot, dr.msc.stage, mk.cols, w_tot_cur);
                    const tiles_args = .{
                        dr.local,
                        dr.msc.stage,
                        mk.cache,
                        mk.slot,
                        st.build_work,
                        gpu.int(level),
                        gpu.int(n),
                        stride,
                        gpu.int(mk.cols),
                        gpu.int(mk.seg0 * mk.n_cols),
                        st.partials,
                        gpu.int(n_tiles),
                    };
                    const grid: cuda.launch.Dim3 = .{ .x = @intCast(n_tiles), .y = @intCast(w_tot_cur) };
                    if (dr.proposal) |p| {
                        try gpu.run(p.k.scaled_tiles, e.s, grid, .{ .x = 256 }, tiles_args ++ .{p.params});
                    } else try gpu.run(st.k.tiles_batch, e.s, grid, .{ .x = 256 }, tiles_args);
                }
                try gpu.run(st.k.rank_batch, e.s, .{ .x = 1, .y = @intCast(w_tot_cur) }, .{ .x = 256 }, .{
                    st.partials,
                    st.build_work,
                    stride,
                    gpu.int(n_tiles),
                    st.local,
                });
                try e.gatherF32(st.local, st.ranks, w_tot_cur * @sizeOf(gpu.Stats) / 4);
                if (dr.proposal) |p| try gpu.run(p.k.point, e.s, .{ .x = @intCast(w_tot_cur) }, .{ .x = 32 }, .{ st.ranks, p.params, st.build_work, stride });
            }
            if (mvt) {
                if (dr.litetree) |lt| {
                    try gpu.run(lt.k.score_level, e.s, .{ .x = @intCast(w_tot_cur) }, .{ .x = 256 }, .{
                        st.ranks,       st.build_work,  mk.emb,             lt.weights, lt.ctx_h, lt.ctx_gate,
                        gpu.int(level), gpu.int(steps), gpu.int(w_tot_cur),
                    });
                }
                try gpu.run(st.k.mvt_step.?, e.s, .{ .x = 1 }, .{ .x = 32 }, .{
                    st.ranks,                                                  st.build_work,                              dr.out,                   st.tree_outs,
                    gpu.int(level),                                            gpu.int(ts),                                gpu.int(N),               gpu.int(w_tot_cur),
                    cfg.tau,                                                   @as(i32, budget),                           @as(i32, cfg.max_branch), pad_tok,
                    @as(i32, if (cfg.prices != null) 0 else tshape.mvt_delta), @as(i32, @intFromBool(level + 1 == steps)),
                });
            } else try gpu.run(st.k.build_step, e.s, .{ .x = @intCast(N) }, .{ .x = 32 }, .{
                st.ranks,
                st.build_work,
                dr.out,
                st.tree_outs,
                gpu.int(level),
                gpu.int(ts),
                gpu.int(w_per_cur),
                gpu.int(w_per_next),
                gpu.int(w_tot_cur),
                cfg.tau,
                @as(i32, budget),
                @as(i32, cfg.max_branch),
                pad_tok,
                @as(i32, @intFromBool(level + 1 == steps)),
            });
        }
        const shape: PassShape = .{ .streams = N, .steps = steps };
        var args: cuda.Args = .{};
        for ([_]u64{ dr.xc, dr.ds.markov_embed, dr.out, dr.ds.conf, dr.out + shape.tokenBytes() }) |ptr| args.add(ptr);
        for ([_]usize{ d, c.markov_rank, c.vocab, n, steps }) |v| args.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(dr.conf_kernel, .{
            .grid = .{ .x = @intCast(steps), .y = @intCast(N) },
            .block = .{ .x = 256 },
        }, e.s, &args);
        try e.d.check(e.d.api.cuMemcpyDtoHAsync_v2(host.ptr, dr.out, shape.bytes(), e.s.handle), "cuMemcpyDtoHAsync");
        try e.d.check(e.d.api.cuMemcpyDtoHAsync_v2(tree_host.ptr, st.tree_outs, N * @sizeOf(gpu.PackedOut), e.s.handle), "tree packed out");
    }

    /// The pass's device work for N streams of `steps` drafts, from the rows' embeddings to the confidence head (its
    /// inputs uploaded: the index rows, the pick lists, the Markov loop's first column): what a pass graph captures.
    fn passBody(dr: *Drafter, e: *const Engine, ch: *const Chunk, pool: *const Pool, shape: PassShape, probe: ?Probe, host: []u8) !void {
        const N = shape.streams;
        const steps = shape.steps;
        const c = e.c;
        const t = e.t;
        const n = dr.n;
        const d = c.hidden;
        try dr.passStagesAndHead(e, ch, pool, N, probe);
        // the Markov loop: out [N, steps + 1], each stream's last token first
        const ts = steps + 1;
        var g: MarkovGather = .{ .e = e, .dst = dr.mg };
        // A zero scale is exactly stock argmax on the full vocabulary.
        if (dr.proposal != null and !dr.proposal.?.stock_linear) {
            try dr.proposal.?.linear(dr, e, shape);
        } else if (dr.q8) |q| {
            for (0..steps) |i| {
                try q.bias(e.s, dr.mk, dr.out + 8 * i, ts, dr.msc.stage, N);
                const send = try dr.mk.localBestStaged(t, dr.local, dr.out, ts, N, n, i, dr.msc) orelse continue;
                try dr.mk.pick(t, try MarkovGather.run(&g, send, N), dr.mk.world, dr.out, ts, N, i);
            }
        } else try dr.mk.steps(t, dr.local, dr.out, ts, N, n, steps, dr.msc, .{ .ctx = &g, .run = MarkovGather.run });
        const S = dr.ds.blocks.len;
        try Probe.check(probe, .markov, S, dr.out);
        var args: cuda.Args = .{};
        for ([_]u64{ dr.xc, dr.ds.markov_embed, dr.out, dr.ds.conf, dr.out + shape.tokenBytes() }) |ptr| args.add(ptr);
        for ([_]usize{ d, c.markov_rank, c.vocab, n, steps }) |v| args.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(dr.conf_kernel, .{
            .grid = .{ .x = @intCast(steps), .y = @intCast(N) },
            .block = .{ .x = 256 },
        }, e.s, &args);
        try e.d.check(e.d.api.cuMemcpyDtoHAsync_v2(host.ptr, dr.out, shape.bytes(), e.s.handle), "cuMemcpyDtoHAsync");
    }

    /// pre_mix of _stages_fused: hc_pre2 of the streams h with the pending gathered partials posted in (into the spare
    /// buffer, which becomes the streams; no side stream in the drafter); returns the streams.
    fn mix(dr: *Drafter, e: *const Engine, h: u64, spare: *u64, pending: *?u64, params: [3]u64, pre_in: u64, norm: u64, pre_out: u64, R: usize) !u64 {
        const c = e.c;
        if (pending.*) |gp| {
            const out = try tri_hc.hcPre2(e.t, h, params[0], params[1], params[2], pre_in, norm, c.eps, c.hc_eps, c.hc_iters, dr.x, pre_out, dr.post, dr.comb, dr.part, .{ .gathered = gp, .world = e.world, .h_out = spare.* }, null, R, c.hidden);
            pending.* = null;
            spare.* = h;
            return out;
        }
        return tri_hc.hcPre2(e.t, h, params[0], params[1], params[2], pre_in, norm, c.eps, c.hc_eps, c.hc_iters, dr.x, pre_out, dr.post, dr.comb, dr.part, null, null, R, c.hidden);
    }

    /// BatchDraftGraph._attention (fused): stage j's attention partial pa [R, D] fp32 from its mixed rows x.
    fn attention(dr: *Drafter, e: *const Engine, ch: *const Chunk, pool: *const Pool, j: usize, R: usize) !void {
        const c = e.c;
        const t = e.t;
        const lay = dr.ds.blocks[j];
        const hd = c.head_dim;
        const rd = c.rope_dim;
        const hl = lay.wq_b.n / hd; // the block's heads (TP2's on a 2D node too)
        const rope = e.plain; // a window-only stage (Model._cs: ratio 0)
        const pos = dr.row(1);
        // attn_in(comp=False): wq_a and wkv, one group
        try prompt.grouped(e, ch, R, &.{ lay.wq_a, lay.wkv }, &.{ dr.x, dr.x }, &.{ c.hidden, c.hidden }, &.{ dr.qa, dr.ykv }, &.{ lay.wq_a.n, hd }, &.{ .bf16, .bf16 });
        // q_proj with rope (rot_q): q's RMSNorm writes wq_b's rotated rows; wq_b's epilogue applies q's RoPE
        const rot = [_]tri_norm.Rot{.{ .suh = lay.wq_b.suh, .h = dr.xhq }};
        try tri_norm.rmsnormRot(t, dr.qa, lay.wq_a.n, lay.q_norm, c.eps, &rot, dr.qr, lay.wq_a.n, R, lay.wq_a.n);
        var qc = [_]exl3_linear.Call{.{ .layer = lay.wq_b, .x = 0, .ldx = 0, .x_dtype = .bf16, .xh = dr.xhq, .y = dr.q, .ldy = @intCast(lay.wq_b.n), .y_dtype = .bf16, .counters = 0, .rope = .{ .cos = rope.cos, .sin = rope.sin, .pos = pos, .hd = @intCast(hd), .rd = @intCast(rd) } }};
        try prompt.groupedRotated(e, ch, R, &qc);
        // the block rows' keys: normed and roped, stored nowhere (ring row -1)
        const plane_rows = pool.slots * pool.ring;
        try tri_norm.kvNormRope(t, dr.ykv, lay.kv_norm, rope.cos, rope.sin, pos, pool.rings[j], plane_rows, dr.row(5), c.eps, true, rd, dr.kvb, R, hd);
        // Stock uses the recorded sparse variants. Wide passes stage history
        // counts along with positions before graph replay, including after reuse.
        if (dr.window_kernel) |kernel| {
            var args: cuda.Args = .{};
            for ([_]u64{ dr.q, pool.rings[j], dr.kvb, lay.sink, dr.row(2), dr.row(3), dr.row(4), dr.o }) |ptr| args.add(ptr);
            args.add(@as(i32, @intCast(pool.ring)));
            args.add(@as(i32, @intCast(dr.n)));
            args.add(prompt.scale(hd));
            try cuda.launch.launch(kernel, .{ .grid = .{ .x = @intCast(R), .y = @intCast(hl) }, .block = .{ .x = 256 } }, e.s, &args);
        } else try tri_attn.sparseAttn(t, .{
            .q = dr.q,
            .out = dr.o,
            .rows = R,
            .h = hl,
            .hd = hd,
            .sink = lay.sink,
            .wsrc = pool.rings[j],
            .wsrc_rows = plane_rows,
            .wlo = dr.wlo,
            .ring = true,
            .comp = .{ .bf16 = dr.kvb },
            .idx = dr.bidx,
            .n_idx = dr.n,
            .pos = dr.row(2),
            .scale = prompt.scale(hd),
            .window = c.window,
            .wbase = dr.row(3),
            .cbase = dr.row(4),
            .ring_rows = pool.ring,
            .parts = .{ .pm = dr.pm_, .pl = dr.pl_, .po = dr.po_ },
        });
        try tri_norm.ropeHeads(t, dr.o, rope.cos, rope.sin, pos, rd, true, R, hl, hd);
        // wo_ab: wo_a's inputs rotated from o's column blocks, its epilogue writing wo_b's rotated rows; wo_b (fp32)
        var calls: [exl3_linear.gmax]exl3_linear.Call = undefined;
        const uw = lay.groups * lay.wo_a[0].n;
        const gw = hl * hd / lay.groups;
        var col: usize = 0;
        var off: usize = 0;
        for (lay.wo_a[0..lay.groups], 0..) |wo, gi| {
            calls[gi] = .{ .layer = wo, .x = dr.o + gi * gw * 2, .ldx = @intCast(hl * hd), .x_dtype = .bf16, .xh = ch.gxh + off * 2, .y = dr.u + col * 2, .ldy = @intCast(uw), .y_dtype = .bf16, .counters = try prompt.counterOf(ch, wo), .rot = .{ .suh = lay.wo_b.suh, .xh = dr.xb, .ldr = @intCast(lay.wo_b.k), .off = @intCast(col) } };
            col += wo.n;
            off += R * wo.k;
        }
        try exl3_linear.rotMany(e.lin, e.s, calls[0..lay.groups], R, true);
        try exl3_linear.glinearRows(e.lin, e.s, calls[0..lay.groups], R, ch.gz, true, true, e.copy_exact);
        var cb = [_]exl3_linear.Call{.{ .layer = lay.wo_b, .x = 0, .ldx = 0, .x_dtype = .bf16, .xh = dr.xb, .y = dr.pa, .ldy = @intCast(lay.wo_b.n), .y_dtype = .f32, .counters = 0 }};
        try prompt.groupedRotated(e, ch, R, &cb);
    }

    /// Model.moe(lay, x, topk) of a pass's rows: the gate's chunk sums (rowmm_gate; past decode_rows rows the gate's fp32
    /// matmul), the routing at the stages' top-k with the shared expert in every row's last slot, the routed experts'
    /// decode path on the stages' own scratch.
    fn moe(dr: *Drafter, e: *const Engine, j: usize, R: usize) !void {
        const c = e.c;
        const lay = dr.ds.blocks[j];
        const ne: usize = lay.experts.count - 1;
        var kc: usize = 0;
        if (R <= tri.decode_rows) {
            kc = try tri_norm.rowmmGate(e.t, dr.x, c.hidden, lay.gate_w, dr.gl, R, c.hidden, ne);
        } else {
            // x.float() @ gate_w.float().t() through cuBLAS, then the plain routing
            try e.ops.toF32(e.s, dr.x, dr.xf, R * c.hidden);
            try e.blas.xwT(dr.xf, dr.gate_f[j], dr.gl, R, c.hidden, ne);
        }
        try tri_norm.route(e.t, dr.gl, kc, lay.gate_b, dr.topk, c.routed_scaling, lay.experts.count - 1, dr.pick, dr.mw, R, ne, dr.slots_moe);
        // routed(): fewer than EXACT_ROWS rows take the decode window's fused path, more the chunk's (13+ streams)
        if (R < exl3_experts.exact_rows) return exl3_experts.decode(e.ex, e.s, lay.experts, dr.xsd, dr.x, c.hidden, dr.pick, dr.mw, dr.pm, R, c.swiglu_limit);
        try exl3_experts.prompt(e.ex, e.s, lay.experts, dr.xs, dr.x, c.hidden, dr.pick, dr.mw, dr.pm, R, c.swiglu_limit);
    }
};

/// MultiDecoder._depth: the most drafts a stream verifies in a round of `live` streams (TF_DS_PARALLEL_DEPTH unset:
/// 5, 5, 3, 3), at most the engine's drafts and the rows a stream may take of a round (max_rows / live - 1).
pub fn depth(live: usize, drafts: usize, round_rows: usize) usize {
    const by = [_]usize{ 5, 5, 3, 3 };
    const k = by[@min(live, by.len) - 1];
    return @min(@min(k, drafts), (round_rows / @max(live, 1)) -| 1);
}

/// The batched pass's Markov steps for N drafting streams (BatchDraftGraph's `steps` under the served "conf" policy):
/// as deep as any round with N or more live streams may verify.
pub fn passSteps(n_streams: usize, slots: usize, drafts: usize, round_rows: usize, block: usize) usize {
    var s: usize = 0;
    var live = n_streams;
    while (live <= slots) : (live += 1) s = @max(s, depth(live, drafts, round_rows));
    return @max(1, @min(block, s));
}

/// The served ROUND_MS table (TF_DS_ROUND_MS unset): a round's forward ms by its rows, and DRAFT_MS.
pub const round_ms = [_]f64{ 30.0, 35.2, 39.9, 44.9, 48.6, 52.1, 55.6, 59.1, 62.7, 66.3, 69.6, 72.9, 75.5, 78.2, 81.3, 84.4, 87.5, 90.6, 93.7, 96.8, 99.9, 103.0, 106.1, 109.2 };
pub const draft_ms: f64 = 3.5;

/// Six measured r23b verify widths. For wider packs use the final marginal cost
/// until a wider measured table is supplied.
pub const r23_round_ms = blk: {
    const measured = [_]f64{ 21.5, 27.4, 33.3, 39.3, 44.5, 49.5 };
    var ms: [@import("round.zig").max_rows]f64 = undefined;
    @memcpy(ms[0..measured.len], &measured);
    for (measured.len..ms.len) |i| ms[i] = ms[i - 1] + (measured[5] - measured[4]);
    break :blk ms;
};

/// Measured r28 Wave 2 T=2 graph verify widths on 2x DGX Spark (R=2..6 median ms, R=1 extrapolated; R=14 measured 81.9 ms).
pub const r28_t2_round_ms = blk: {
    const measured = [_]f64{ 27.6, 32.0, 36.0, 39.9, 45.4, 49.5 };
    var ms: [@import("round.zig").max_rows]f64 = undefined;
    @memcpy(ms[0..measured.len], &measured);
    for (measured.len..ms.len) |i| ms[i] = ms[i - 1] + (measured[5] - measured[4]);
    break :blk ms;
};

pub const parseRoundMs = @import("lanes").config.parseRoundMs;

pub const Costs = struct {
    verify: []const f64,
    pass_ms: ?f64,

    pub fn fromEnv(a: std.mem.Allocator, cli: ?[]const f64) !Costs {
        return resolve(a, cli, env("TF_DS_ROUND_MS"), env("TF_DS_R23_CURVE"), env("TF_DS_DRAFT_MS"));
    }

    pub fn loopVerify(a: std.mem.Allocator, cli: ?[]const f64) !?[]const f64 {
        return resolveLoop(a, cli, env("TF_DS_LOOP_ROUND_MS"), env("TF_DS_R23_CURVE"));
    }

    fn resolveLoop(a: std.mem.Allocator, cli: ?[]const f64, table: ?[]const u8, preset: ?[]const u8) !?[]const f64 {
        if (cli) |ms| {
            if (ms.len == 0) return error.BadRoundMs;
            for (ms) |v| if (!std.math.isFinite(v) or v <= 0) return error.BadRoundMs;
            return ms;
        }
        if (table) |s| return try parseRoundMs(a, s);
        return if (std.mem.eql(u8, preset orelse "", "1")) &r28_t2_round_ms else null;
    }

    pub fn forDepth(base: Costs, depth_value: u8, recurrent: ?[]const f64) Costs {
        return .{ .verify = if (depth_value >= 2) recurrent orelse base.verify else base.verify, .pass_ms = base.pass_ms };
    }

    fn env(name: [:0]const u8) ?[]const u8 {
        return std.mem.span(std.c.getenv(name) orelse return null);
    }

    fn resolve(a: std.mem.Allocator, cli: ?[]const f64, table: ?[]const u8, preset: ?[]const u8, overhead: ?[]const u8) !Costs {
        const flag = preset orelse "0";
        const r23 = std.mem.eql(u8, flag, "1");
        if (!r23 and !std.mem.eql(u8, flag, "0")) return error.BadR23Curve;
        const pass: ?f64 = if (overhead) |s| blk: {
            const v = std.fmt.parseFloat(f64, s) catch return error.BadDraftMs;
            if (!std.math.isFinite(v) or v < 0) return error.BadDraftMs;
            break :blk v;
        } else null;
        const verify = cli orelse if (table) |s| try parseRoundMs(a, s) else if (r23) &r23_round_ms else &round_ms;
        if (verify.len == 0) return error.BadRoundMs;
        return .{ .verify = verify, .pass_ms = pass };
    }
};

extern "c" fn exp(x: f64) f64;

/// MultiDecoder._choose_k: the k in 0 .. kmax with the most expected tokens a millisecond (1 + the prefix survivals'
/// sum, survival the sigmoid of each confidence, over the round's table cost with the other streams at their table
/// depth), in Python's float64 arithmetic (libm's exp, as Python's math.exp calls it); the first best wins.
pub fn chooseK(costs: Costs, conf: []const f32, kmax: usize, live: usize, drafts: usize, round_rows: usize) usize {
    const others = (live - 1) * (depth(live, drafts, round_rows) + 1);
    var best: usize = 0;
    var best_v: f64 = -1.0;
    var surv: f64 = 1.0;
    var exp_tokens: f64 = 1.0;
    for (0..kmax + 1) |kk| {
        if (kk > 0) {
            surv *= 1.0 / (1.0 + exp(-@as(f64, conf[kk - 1])));
            exp_tokens += surv;
        }
        const rows = @min(costs.verify.len, others + kk + 1);
        const v = exp_tokens * @as(f64, @floatFromInt(live)) / (costs.verify[rows - 1] + (costs.pass_ms orelse draft_ms));
        if (v > best_v) {
            best = kk;
            best_v = v;
        }
    }
    return best;
}

test "draft depths and pass steps as multi.py takes them" {
    // 16-row rounds, 5 drafts: 5 alone or beside one other stream, 3 at three or four
    try std.testing.expectEqual(@as(usize, 5), depth(1, 5, 16));
    try std.testing.expectEqual(@as(usize, 5), depth(2, 5, 16));
    try std.testing.expectEqual(@as(usize, 3), depth(3, 5, 16));
    try std.testing.expectEqual(@as(usize, 3), depth(4, 5, 16));
    try std.testing.expectEqual(@as(usize, 5), passSteps(1, 4, 5, 16, 5));
    try std.testing.expectEqual(@as(usize, 5), passSteps(2, 4, 5, 16, 5));
    try std.testing.expectEqual(@as(usize, 3), passSteps(3, 4, 5, 16, 5));
    try std.testing.expectEqual(@as(usize, 3), passSteps(4, 4, 5, 16, 5));
}

/// error.NotPortedYet with its site on stderr (a request that reaches a path the port lacks names it in the log).
fn notPorted(src: std.builtin.SourceLocation) error{NotPortedYet} {
    std.debug.print("{{\"not_ported\": \"{s}:{d}\"}}\n", .{ src.file, src.line });
    return error.NotPortedYet;
}

test "depth-one costs stay stock and a measured recurrent curve prices wider drafts" {
    const a = std.testing.allocator;
    const base: Costs = .{ .verify = &r23_round_ms, .pass_ms = 2 };
    const custom = (try Costs.resolveLoop(a, null, "30,31,32", "1")).?;
    defer a.free(custom);
    const conf = [_]f32{ 0.85, -0.75 };
    try std.testing.expectEqual(@as(usize, 1), chooseK(base.forDepth(1, custom), &conf, 2, 1, 5, 16));
    try std.testing.expectEqual(@as(usize, 2), chooseK(base.forDepth(2, custom), &conf, 2, 1, 5, 16));
    const estimate = (try Costs.resolveLoop(a, null, null, "1")).?;
    try std.testing.expectEqualSlices(f64, &.{ 27.6, 32.0, 36.0, 39.9, 45.4, 49.5, 53.6 }, estimate[0..7]);
    try std.testing.expectEqualSlices(f64, &.{42}, (try Costs.resolveLoop(a, &.{42}, "3,4", "1")).?);
    try std.testing.expectEqual(null, try Costs.resolveLoop(a, null, null, "0"));
    for ([_][]const u8{ "", "0", "nan", "2,", "inf" }) |bad| try std.testing.expectError(error.BadRoundMs, Costs.resolveLoop(a, null, bad, null));
}

test "DSpark verify and pass costs select depth and preserve explicit table precedence" {
    const a = std.testing.allocator;
    const base = try Costs.resolve(a, null, null, null, null);
    const r23 = try Costs.resolve(a, null, null, "1", "2.0");
    try std.testing.expectEqualSlices(f64, &round_ms, base.verify);
    try std.testing.expectEqualSlices(f64, &.{ 21.5, 27.4, 33.3, 39.3, 44.5, 49.5, 54.5 }, r23.verify[0..7]);
    try std.testing.expectEqual(@as(usize, 2), chooseK(base, &.{ 0.85, -0.75 }, 2, 1, 5, 16));
    try std.testing.expectEqual(@as(usize, 1), chooseK(r23, &.{ 0.85, -0.75 }, 2, 1, 5, 16));
    const slow_pass = try Costs.resolve(a, null, null, "1", "40");
    try std.testing.expectEqual(@as(usize, 2), chooseK(slow_pass, &.{ 0.85, -0.75 }, 2, 1, 5, 16));
    const custom = try Costs.resolve(a, null, "15, 18", "1", "0");
    defer a.free(custom.verify);
    try std.testing.expectEqualSlices(f64, &.{ 15, 18 }, custom.verify);
    try std.testing.expectEqualSlices(f64, &.{11}, (try Costs.resolve(a, &.{11}, "15", "0", null)).verify);
    for ([_][]const u8{ "", "1,", "1,0", "-1", "inf", "nan" }) |v|
        try std.testing.expectError(error.BadRoundMs, Costs.resolve(a, null, v, null, null));
    for ([_][]const u8{ "", "-1", "inf", "nan" }) |v|
        try std.testing.expectError(error.BadDraftMs, Costs.resolve(a, null, null, null, v));
    try std.testing.expectError(error.BadR23Curve, Costs.resolve(a, null, null, "on", null));
}

/// Slot zero of the TP2 serving lane. The five backbone rows are computed together from
/// [pending, noise, ...]. Only the Markov previous-token chain is autoregressive.
/// The pass and verify callbacks run after their existing stream synchronizations.
pub const Capture = struct {
    const Model = @import("model.zig").Model;
    const Params = @import("loop.zig").LoopRunParams;
    const Sha = std.crypto.hash.sha2.Sha256;
    const block = 5;
    const hidden = 5120;
    const cols = 64640;
    const k = 64;
    const Header = extern struct {
        magic: [8]u8 = "MTP2CAP1".*,
        loop_digest: u64,
        tfq3_digest: u64,
        rank: u32,
        has_base: u32,
        scale: f32,
        reserved: u32 = 0,
        head_sha: [32]u8,
        embed_sha: [32]u8,
    };
    const Frame = extern struct {
        id: u64,
        session: u64, // fill_begin wire step; prompt SHA groups repeated requests
        pass: u64,
        verify: u64,
        q: u64,
        prompt_sha: [32]u8,
        inputs: [block]i32,
        targets: [block]i32 = @splat(-1), // only rank zero draws
        rows: u32, // matching input rows physically verified, before rejection
        valid: u32 = 0,
        omega: f32,
        margin: f32,
        depth: u8,
        ref: u8,
        space: u8,
        commit_cut: u8 = 0, // a serving limit, forced token or stop shortened the sampled prefix
        greedy: u32 = 0, // rank zero's actual sampling mode
    };
    const Top = extern struct {
        ids: [k]i32,
        values: [k]f32,
        lse: f32,

        fn summarize(logits: []const f32, offset: usize) !Top {
            var top: Top = .{ .ids = @splat(-1), .values = @splat(-std.math.inf(f32)), .lse = undefined };
            // Visit IDs in order, so ties retain the lower global ID. Only insert
            // when the score beats the current cutoff.
            for (logits, 0..) |v, i| {
                if (!std.math.isFinite(v)) return error.NonfiniteCaptureLogit;
                if (v <= top.values[k - 1]) continue;
                var at: usize = k - 1;
                while (at > 0 and v > top.values[at - 1]) : (at -= 1) {
                    top.values[at] = top.values[at - 1];
                    top.ids[at] = top.ids[at - 1];
                }
                top.values[at] = v;
                top.ids[at] = @intCast(offset + i);
            }
            const mx: f64 = top.values[0];
            var sum: f64 = 0;
            for (logits) |v| sum += @exp(@as(f64, v) - mx);
            top.lse = @floatCast(mx + @log(sum));
            return top;
        }
    };
    comptime {
        std.debug.assert(@sizeOf(Header) == 104 and @sizeOf(Frame) == 136 and @sizeOf(Top) == 516);
    }

    pub const Draw = struct { stream: *const @import("lanes").Stream, picks: []const u32, greedy: bool };

    file: std.Io.File,
    owner: ?*const @import("lanes").Stream = null,
    frame: Frame = undefined,
    top: [block]Top = undefined,
    limit: u64,
    count: u64 = 0,
    session: u64 = 0,
    active: bool = false,
    all_depths: bool = false,
    staged: usize = 0,
    pass_step: u64 = 0,
    q: i64 = 0,
    prompt_sha: [32]u8 = undefined,
    inputs: [block]i32 = undefined,
    h: []u16,
    base: []f32,
    scratch: []f32,

    fn deviceRead(m: *const Model, src: u64, bytes: []u8) !void {
        if (bytes.len != 0) try m.ctx.d.check(m.ctx.d.api.cuMemcpyDtoH_v2(bytes.ptr, src, bytes.len), "capture DtoH");
    }

    fn tableSha(m: *const Model, src: u64, scratch: []u8) ![32]u8 {
        const len = m.vocab * m.cfg.markov_rank * 2;
        var sha = Sha.init(.{});
        var at: usize = 0;
        while (at < len) {
            const bytes = scratch[0..@min(scratch.len, len - at)];
            try deviceRead(m, src + at, bytes);
            sha.update(bytes);
            at += bytes.len;
        }
        return sha.finalResult();
    }

    pub fn open(m: *Model, dir: []const u8, limit: u64, with_base: bool) !*Capture {
        if (m.world != 2 or m.dr == null or m.dr.?.n != block or m.cfg.hidden != hidden or
            m.w.head.n != cols or m.vocab != cols * 2) return error.BadCaptureGeometry;
        if (m.graphs != null) return error.CaptureRequiresGraphsOff;
        const a = m.host.allocator();
        const c = try a.create(Capture);
        const scratch = try a.alloc(f32, cols);
        const ds = m.dr.?.ds;
        const header: Header = .{
            .rank = m.rank,
            .has_base = @intFromBool(with_base),
            .loop_digest = m.loop_digest,
            .tfq3_digest = m.tq_digest,
            .scale = if (m.loop_adapter) |ad| ad.lora_scale else 0,
            .head_sha = try tableSha(m, ds.markov_head, std.mem.sliceAsBytes(scratch)),
            .embed_sha = try tableSha(m, ds.markov_embed, std.mem.sliceAsBytes(scratch)),
        };
        var folder = try std.Io.Dir.cwd().createDirPathOpen(m.io, dir, .{});
        defer folder.close(m.io);
        const h = try a.alloc(u16, if (m.rank == 0) block * hidden else 0);
        const base = try a.alloc(f32, if (with_base) block * cols else 0);
        const file = try folder.createFile(m.io, if (m.rank == 0) "rank0.bin" else "rank1.bin", .{ .exclusive = true });
        errdefer file.close(m.io);
        try file.writeStreamingAll(m.io, std.mem.asBytes(&header));
        c.* = .{ .file = file, .limit = limit, .scratch = scratch, .h = h, .base = base };
        return c;
    }

    pub fn begin(c: *Capture, slot: usize, depth_value: u8, step: u64, ids: []const i32) void {
        if (slot != 0) return;
        c.staged = 0;
        const depth_ok = if (c.all_depths) (depth_value >= 1 and depth_value <= 3) else (depth_value == 2);
        c.active = depth_ok and c.count < c.limit;
        if (c.active) {
            c.session = step;
            Sha.hash(std.mem.sliceAsBytes(ids), &c.prompt_sha, .{});
        }
    }

    pub fn stage(c: *Capture, m: *Model, step: u64, slots: []const i64, pos: []const i64, pending: []const i64) !void {
        try c.confirm(m);
        if (!c.active or c.count >= c.limit) return;
        const i = std.mem.indexOfScalar(i64, slots, 0) orelse return;
        c.staged = 0;
        const dr = &m.dr.?;
        const row = i * block;
        try deviceRead(m, dr.xn + row * hidden * 2, std.mem.sliceAsBytes(c.h));
        try deviceRead(m, dr.local + row * cols * 4, std.mem.sliceAsBytes(c.base));
        c.inputs = @splat(-1);
        c.inputs[0] = @intCast(pending[i]);
        for (0..@min(block - 1, dr.steps)) |j| c.inputs[j + 1] = @intCast(dr.drafts[i][j]);
        // A shorter Markov pass still produced all five backbone rows. Accepting
        // its last proposal verifies one additional row with that token as input.
        c.staged = @min(block, dr.steps + 1);
        c.pass_step = step;
        c.q = pos[i];
    }

    pub fn record(c: *Capture, m: *Model, params: Params, step: u64, slot: usize, q: usize, row0: usize, ids: []const i32, draw: ?Draw) !void {
        if (slot != 0 or c.staged == 0) return;
        const n = @min(c.staged, ids.len);
        c.staged = 0; // the first verify of this slot consumes its pass, even a different window
        const depth_ok = if (c.all_depths) (params.depth >= 1 and params.depth <= 3) else (params.depth == 2);
        if (!depth_ok or c.q != q) return;
        var rows: usize = 0;
        while (rows < n and ids[rows] == c.inputs[rows]) rows += 1;
        if (rows == 0) return;
        var frame: Frame = .{
            .id = c.count,
            .session = c.session,
            .pass = c.pass_step,
            .verify = step,
            .q = q,
            .prompt_sha = c.prompt_sha,
            .inputs = c.inputs,
            .rows = @intCast(rows),
            .depth = params.depth,
            .ref = @backingInt(params.cd_ref),
            .space = @backingInt(params.cd_space),
            .omega = params.cd_omega,
            .margin = params.cd_margin,
            .greedy = @intFromBool(if (draw) |d| d.greedy else false),
        };
        if (draw) |d| {
            for (d.picks[0..rows], 0..) |pick, j| {
                frame.targets[j] = @intCast(pick);
                frame.valid += 1;
                if (j + 1 < rows and frame.targets[j] != ids[j + 1]) break;
            }
        }
        for (c.top[0..rows], 0..) |*t, j| {
            const col = m.rank * cols;
            // rd.logits is gathered and includes the final logit-space CD blend.
            // Read only this rank's columns. m.logits may still serve other windows' draws.
            try deviceRead(m, m.rd.logits + ((row0 + j) * m.vocab + col) * 4, std.mem.sliceAsBytes(c.scratch));
            t.* = try Top.summarize(c.scratch, col);
        }
        c.frame = frame;
        if (draw) |d| {
            c.owner = d.stream;
        } else try c.write(m);
    }

    /// The lane core can stop early or replace a target draw (e.g. at a thinking
    /// budget). Compare to what it actually committed before persisting rank zero.
    pub fn confirm(c: *Capture, m: *Model) !void {
        const s = c.owner orelse return;
        c.owner = null;
        const f = &c.frame;
        const ctx = s.context.items;
        var valid: usize = 0;
        if (f.q < ctx.len and ctx[f.q] == f.inputs[0]) {
            const tail = ctx[f.q + 1 ..];
            while (valid < @min(tail.len, f.valid) and tail[valid] == f.targets[valid]) valid += 1;
        }
        if (valid < f.valid) {
            f.commit_cut = 1;
            f.valid = @intCast(valid);
            @memset(f.targets[valid..], -1);
        }
        try c.write(m);
    }

    fn write(c: *Capture, m: *Model) !void {
        try c.file.writeStreamingAll(m.io, std.mem.asBytes(&c.frame));
        try c.file.writeStreamingAll(m.io, std.mem.sliceAsBytes(c.top[0..c.frame.rows]));
        try c.file.writeStreamingAll(m.io, std.mem.sliceAsBytes(c.h));
        try c.file.writeStreamingAll(m.io, std.mem.sliceAsBytes(c.base));
        c.count += 1;
    }
};

test "capture snapshots slot zero from a batched pass, then follows sampled prefix on final target rows" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const Fake = struct {
        fn download(dst: ?*anyopaque, src: u64, n: usize) callconv(.c) c_int {
            @memcpy(@as([*]u8, @ptrCast(dst.?))[0..n], @as([*]const u8, @ptrFromInt(src))[0..n]);
            return 0;
        }
    };
    var driver: cuda.Driver = undefined;
    driver.api.cuMemcpyDtoH_v2 = Fake.download;
    const ctx: cuda.Context = .{ .d = &driver, .device = 0, .handle = null };
    const cols = Capture.cols;
    const vocab = cols * 2;
    const h = try a.alloc(u16, 10 * Capture.hidden);
    defer a.free(h);
    const base = try a.alloc(f32, 10 * cols);
    defer a.free(base);
    const lg = try a.alloc(f32, 7 * vocab);
    defer a.free(lg);
    const table = try a.alloc(u16, vocab);
    defer a.free(table);
    @memset(table, 0);
    for (lg, 0..) |*x, i| x.* = @floatFromInt(i / vocab + i % vocab / cols);
    for (0..2) |rank| {
        var m: Capture.Model = undefined;
        m.host = std.heap.ArenaAllocator.init(a);
        defer m.host.deinit();
        m.ctx = &ctx;
        m.io = io;
        m.world = 2;
        m.rank = @intCast(rank);
        m.vocab = vocab;
        m.w.head.n = cols;
        m.cfg.hidden = Capture.hidden;
        m.cfg.markov_rank = 1;
        m.loop_adapter = null;
        m.loop_digest = 0;
        m.tq_digest = 0;
        m.graphs = null;
        m.dr = @as(Drafter, undefined);
        m.dr.?.n = Capture.block;
        m.dr.?.steps = 5;
        m.dr.?.ds.markov_embed = @intFromPtr(table.ptr);
        m.dr.?.ds.markov_head = @intFromPtr(table.ptr);
        m.dr.?.xn = @intFromPtr(h.ptr);
        m.dr.?.local = @intFromPtr(base.ptr);
        m.dr.?.drafts[1] = .{ 11, 12, 13, 14, 15, 0, 0, 0 };
        m.rd.logits = @intFromPtr(lg.ptr);
        const c = try Capture.open(&m, dir, 2, true);
        defer c.file.close(io);
        const ids = [_]i32{ 10, 11, 12, 13, 14, 15 };
        var stream: @import("lanes").Stream = undefined;
        var context = [_]u32{ 0, 0, 0, 0, 0, 0, 0, 0, 10, 11, 12, 99 };
        stream.context = .empty;
        stream.context.items = &context;
        const sampled: ?Capture.Draw = if (rank == 0) .{ .stream = &stream, .picks = &.{ 11, 12, 99, 14, 15, 16 }, .greedy = false } else null;
        c.begin(0, 1, 0, &.{8});
        try c.stage(&m, 1, &.{ 1, 0 }, &.{ 777, 8 }, &.{ 88, 10 });
        try std.testing.expectEqual(0, c.staged);
        c.begin(0, 2, 0, &.{8});
        m.dr.?.steps = 2;
        try c.stage(&m, 1, &.{ 1, 0 }, &.{ 777, 8 }, &.{ 88, 10 });
        try std.testing.expectEqual(3, c.staged);
        try std.testing.expectEqualSlices(i32, &.{ 10, 11, 12, -1, -1 }, &c.inputs);
        m.dr.?.steps = 5;
        for (0..2) |frame| {
            const start = 2 + 3 * frame;
            const prompt_id: i32 = @intCast(frame + 8);
            c.begin(0, 2, start, &.{prompt_id});
            for (h, 0..) |*x, i| x.* = @intCast(0x3f80 + i / Capture.hidden);
            for (base, 0..) |*x, i| x.* = @floatFromInt(rank * 10 + i / cols);
            try c.stage(&m, start + 1, &.{ 1, 0 }, &.{ 777, 8 }, &.{ 88, 10 });
            @memset(h, 0);
            @memset(base, 0);
            // An intervening pass on another slot must not replace the staged rows.
            try c.stage(&m, start + 1, &.{1}, &.{900}, &.{70});
            try c.record(&m, .{ .depth = 2 }, start + 2, 0, 8, 2, &ids, sampled);
            if (frame == 1) stream.context.items = context[0..11]; // EOS/forced cut after two matching draws
            try c.confirm(&m);
            try std.testing.expectEqual(frame + 1, c.count);
            try c.record(&m, .{ .depth = 2 }, start + 2, 0, 8, 2, &ids, sampled);
            try std.testing.expectEqual(frame + 1, c.count);
        }
        c.begin(0, 2, 10, &.{30});
        try c.stage(&m, 11, &.{0}, &.{19}, &.{30});
        try std.testing.expectEqual(0, c.staged);
        const name = if (rank == 0) "rank0.bin" else "rank1.bin";
        const bytes = try tmp.dir.readFileAlloc(io, name, a, .limited(4 << 20));
        defer a.free(bytes);
        // Same raw-file golden as test_spark_capture.py. It covers both rank halves,
        // stream and target row offsets, sampled-vs-greedy labels and BF16 storage.
        var digest: [32]u8 = undefined;
        Capture.Sha.hash(bytes, &digest, .{});
        const sha = std.fmt.bytesToHex(digest, .lower);
        try std.testing.expectEqualStrings(if (rank == 0) "e8f730cad5a7e9c9c62b0ab100c3a9758993a3da0ba1616496d1edaa203c5296" else "0d80633be3413ad053fa98435f5662f4dd1668a9b3ebe325c523f1c0c963c193", &sha);
    }
}

test "draft history begins at materialized taps and excludes rejected and previous occupant rows" {
    try std.testing.expectEqual(0, try parseWindow(null));
    try std.testing.expectEqual(0, try parseWindow("0"));
    try std.testing.expectEqual(128, try parseWindow("128"));
    for ([_][]const u8{ "", "-1", "129", "255", "257", "1025", " 512" }) |bad| try std.testing.expectError(error.BadDraftWindow, parseWindow(bad));
    inline for (.{ 256, 512, 1024 }) |w| {
        try std.testing.expectEqual(w, try parseWindow(std.fmt.comptimePrint("{d}", .{w})));
        for ([_]usize{ 16, 48 }) |slack| {
            const ring = w + slack;
            var slots: [1024 + 48]?usize = @splat(null);
            var history: Available = .{};
            var start: usize = 3907; // restored prefix, only its decoder tail was run
            for (0..1000) |i| {
                const n = if (i == 0) 127 else 1 + i % slack;
                for (start..start + n) |p| slots[p % ring] = p;
                history.write(start, n, ring);
                const q = start + 1 + i % n;
                const count = history.count(q, w);
                try std.testing.expectEqual(@min(q - 3907, w), count);
                for (q - count..q) |p| try std.testing.expectEqual(p, slots[p % ring].?);
                start = q;
            }
            history = .{}; // fillBegin of a reused slot
            try std.testing.expectEqual(0, history.count(start, w));
            history.write(4097, 1, ring);
            try std.testing.expectEqual(1, history.count(4098, w));
            try std.testing.expectEqual(0, history.count(4100, w));
        }
    }
}

test "pass graph cache is private to one fixed pool and keyed by streams and steps" {
    var stock = PassGraphs.init(std.testing.allocator);
    defer stock.map.deinit(std.testing.allocator);
    var wide = PassGraphs.init(std.testing.allocator);
    defer wide.map.deinit(std.testing.allocator);
    const key: PassGraphs.Key = .{ .pass = .{ .streams = 4, .steps = 3 } };
    try stock.map.put(std.testing.allocator, key, undefined);
    try std.testing.expect(stock.map.contains(key));
    try std.testing.expect(!wide.map.contains(key));
    try std.testing.expect(!stock.map.contains(.{ .pass = .{ .streams = 4, .steps = 5 } }));
    try std.testing.expect(!stock.map.contains(.{ .pass = .{ .streams = 1, .steps = 3 } }));
    try std.testing.expect(!stock.map.contains(.{ .absorb = 4 }));
}

test "MVT prices vary per replay without increasing the tree pass graph count" {
    const tree = @import("tree_spec.zig");
    const a = std.testing.allocator;
    var graphs = PassGraphs.init(a);
    defer graphs.map.deinit(a);
    const fixed: tree.Config = .{ .mvt_delta = 313, .max_streams = 4 };
    const priced = try fixed.withDepth("1", @splat(null));
    const roots = [_]i64{ 103, 5, 200, 8 };
    for (1..5) |n| {
        for (1..6) |steps| {
            const budget = fixed.streamBudget(n);
            var limits: u16 = 0;
            for (0..n) |i| limits |= @as(u16, @intCast(steps)) << @intCast(i * 4);
            var buf: [24]i64 = @splat(0);
            const old = TreePassShape.stage(fixed, roots[0..n], steps, budget, limits, &buf);
            try std.testing.expectEqual(@as(i64, @intCast(steps)), buf[1]);
            for ([_]u16{ 0, tree.t2_tag, 0 }) |tag| {
                const shape = TreePassShape.stage(priced, roots[0..n], steps, budget, limits | tag, &buf);
                try std.testing.expectEqual(old, shape);
                try graphs.map.put(a, .{ .tree_pass = shape }, undefined);
                const price = if (tag == 0) priced.prices.?.t1 else priced.prices.?.t2;
                try std.testing.expectEqual(@as(i64, price.packedWord()), buf[1] >> 32);
                for (0..n) |i| {
                    try std.testing.expectEqual(roots[i], buf[i * (steps + 1)]);
                    try std.testing.expectEqual(@as(i64, @intCast(steps)), buf[i * (steps + 1) + 1] & 0xffffffff);
                }
            }
        }
        try std.testing.expectEqual(n * 5, graphs.count());
    }
    // LiteTree packs loop depth (1..3) in bits 56..57 without altering stock price words when off.
    const t3 = try priced.withThird("1", "3848", "600");
    const lt = try t3.withLiteTree(true);
    var lbuf: [24]i64 = @splat(0);
    for ([_]struct { tag: u16, want_d: i64 }{ .{ .tag = 0, .want_d = 1 }, .{ .tag = tree.t2_tag, .want_d = 2 }, .{ .tag = tree.t3_tag, .want_d = 3 } }) |tc| {
        _ = TreePassShape.stage(lt, roots[0..1], 5, 8, 5 | tc.tag, &lbuf);
        try std.testing.expectEqual(@as(i64, lt.priceFor(5 | tc.tag).packedWord()), (lbuf[1] >> 32) & 0x3fffff);
        try std.testing.expectEqual(tc.want_d, (lbuf[1] >> 56) & 3);
    }
}
