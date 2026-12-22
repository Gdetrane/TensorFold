//! One TP rank of DeepSeek-V4.1-Flash loaded for serving: the weights, kernels, caches and buffers the layer gate sets
//! up (layer_main.zig), for a pool of draft.max_streams streams (MultiDecoder's slots: each stream's window rings,
//! positional stores and drafter rings in its slot, its compressed rows in its extent of one shared plane), and the
//! primitives a lane round runs on them. Both ranks run the same primitives in the same order (lanes.zig sends them
//! to rank 1): a prompt's chunks into its stream's slot and extent (fill), one round over every stream's window and
//! the windows' taps absorbed (verify), and the drafter's batched pass (pass). Every primitive is the gates' own code
//! path (prompt.zig, round.zig, draft.zig) with no checks.
const std = @import("std");
const mhc = @import("mhc_cuda.zig");
const cuda = @import("cuda");
const Config = @import("config.zig").Config;
const rank_cache = @import("rank_cache.zig");
const weights = @import("weights.zig");
const prompt = @import("prompt.zig");
const IndexScore = @import("tri_index.zig").NativeScore;
const SparseMla = @import("tri_attn.zig").Prefill;
const loop = prompt.loop;
const LoopIdentity = @import("rank_wire.zig").LoopIdentity;
pub const LoopRunParams = loop.LoopRunParams;
// cuBLAS GEAM supports C == A for contiguous, untransposed matrices.
const Geam = *const fn (cublas.Handle, cublas.Op, cublas.Op, c_int, c_int, *const f32, u64, c_int, *const f32, u64, c_int, u64, c_int) callconv(.c) cublas.Status;
const engram_lead = @import("engram_lead.zig");
const prompt2d = @import("prompt2d.zig");
const router_cuda = @import("router_cuda.zig");
const round = @import("round.zig");
const draft = @import("draft.zig");
const engram = @import("engram.zig");
const engram_io = @import("engram_io.zig");
const engram_aio = @import("engram_aio.zig");
const exl3_prefill = @import("exl3_prefill.zig");
const dense3 = @import("exl3_dense3.zig");
const exl3_linear = @import("exl3_linear.zig");
const exl3_experts = @import("exl3_experts.zig");
const ops_mod = @import("ops.zig");
const exact = @import("exact.zig");
const cublas = @import("cublas.zig");
const comm_mod = @import("comm.zig");
const link = @import("link.zig");
const ring2d = @import("ring2d.zig");
const rdma = @import("rdma.zig");
const rdma_env = @import("rdma_env.zig");
const pool_mod = @import("pool.zig");
const shard = @import("shard.zig");
const tree = @import("tree_spec.zig");
const tree_gpu = @import("tree_gpu.zig");
const litetree = @import("litetree.zig");
const shard_ops = @import("shard_ops.zig");
const prompt_rows = @import("prompt_rows.zig");
const tfq3 = @import("tfq3.zig");
const tfq3_format = @import("tfq3_format.zig");
const wsp = @import("wsp.zig");

/// Maximum compute width and stride of intermediate loop checkpoints.
pub const chunk_rows = 2048;
/// The pool's streams (--parallel 4).
pub const max_streams = draft.max_streams;
/// The pool's streams when unset (--parallel 4).
pub const max_streams_default = draft.default_streams;
/// The RDMA ring's slot (the served 4.25 MiB: a 16-row round's logits half fits).
pub const ring_bytes = 4456448;

fn cacheGrid(raw: ?[]const u8, mode: shard.Mode, ratios: []const u8) !usize {
    const grid: usize = inline for (.{ 256, 512, 1024, 2048 }) |n| {
        if (std.mem.eql(u8, raw orelse "2048", std.fmt.comptimePrint("{d}", .{n}))) break n;
    } else return error.BadPromptCacheGrid;
    if (chunk_rows % grid != 0) return error.BadPromptCacheGrid;
    if (grid != chunk_rows and mode != .off) return error.PromptCacheGridSharded;
    for (ratios) |r| if (r != 0 and grid % r != 0) return error.PromptCacheGridRatio;
    return grid;
}

// Startup word 0: after the shard byte and Proposal.topk (u16), below
// Proposal's error bit 30. The stock grid leaves every legacy bit intact.
const grid_mask = 0xf << 24;

fn gridWord(setting: anyerror!usize) u64 {
    const grid = setting catch return grid_mask;
    return (chunk_rows / grid - 1) << 24;
}

fn checkGridWord(a: u64, b: u64) !void {
    if (a & grid_mask == grid_mask or (a ^ b) & grid_mask != 0) return error.PromptCacheGridMismatch;
}

test "TF_DS_PROMPT_CACHE_GRID validates the exact spelling, ratios, shards and both ranks" {
    const ratios = [_]u8{ 0, 1, 2 };
    try std.testing.expectEqual(2048, try cacheGrid(null, .off, &ratios));
    try std.testing.expectEqual(0, gridWord(cacheGrid(null, .off, &ratios)));
    const proposal = draft.Proposal.agreement(.{ .scale = 0.5, .topk = 256 });
    for ([_]usize{ 256, 512, 1024, 2048 }, [_][]const u8{ "256", "512", "1024", "2048" }) |n, value| {
        const grid = try cacheGrid(value, .off, &ratios);
        try std.testing.expectEqual(n, grid);
        try std.testing.expectEqual(0, chunk_rows % grid);
        try std.testing.expectEqual(0, proposal & gridWord(grid));
        for ([_]shard.Mode{ .fetch, .owner, .auto }) |mode| {
            if (grid == chunk_rows) {
                try std.testing.expectEqual(grid, try cacheGrid(value, mode, &ratios));
            } else try std.testing.expectError(error.PromptCacheGridSharded, cacheGrid(value, mode, &ratios));
        }
        for ([_]usize{ 256, 512, 1024, 2048 }) |peer| {
            const a = gridWord(grid) | proposal;
            const b = gridWord(peer) | proposal;
            if (grid == peer) try checkGridWord(a, b) else try std.testing.expectError(error.PromptCacheGridMismatch, checkGridWord(a, b));
        }
    }
    for ([_][]const u8{ "", "0", "128", "300", "4096", "0256", "+512", " 512", "512 ", "1_024", "1024x" }) |bad| {
        const result = cacheGrid(bad, .off, &ratios);
        try std.testing.expectError(error.BadPromptCacheGrid, result);
        try std.testing.expectError(error.PromptCacheGridMismatch, checkGridWord(0, gridWord(result)));
    }
    try std.testing.expectError(error.PromptCacheGridRatio, cacheGrid("256", .off, &.{ 0, 3 }));
}

pub const LoopReplay = struct {
    cut: bool = true,
    window: usize = 0,

    fn parse(cut: ?[]const u8, window: ?[]const u8) !LoopReplay {
        var result: LoopReplay = .{};
        if (cut) |v| {
            if (std.mem.eql(u8, v, "0")) result.cut = false else if (!std.mem.eql(u8, v, "1")) return error.BadLoopReplayCut;
        }
        if (window) |v| {
            if (v.len == 0) return error.BadLoopReplayWindow;
            for (v) |c| if (!std.ascii.isDigit(c)) return error.BadLoopReplayWindow;
            result.window = std.fmt.parseInt(usize, v, 10) catch return error.BadLoopReplayWindow;
        }
        return result;
    }

    pub fn tail(r: LoopReplay, window: usize, tagged: bool) usize {
        return if (tagged and r.cut) @max(window, r.window) else window;
    }

    fn bounded(r: LoopReplay, depth: u8, replay: usize) bool {
        // With no discarded rows the nonzero adapter uses the original full pass,
        // including its original layer-20 launch sequence.
        return r.cut and depth > 1 and replay != 0;
    }
};

pub const Options = struct {
    loop_replay: ?LoopReplay = null, // null reads both switches once in Model.open on every rank
    model_dir: []const u8, // config.json
    cache_dir: []const u8, // the lane's per-rank weight file (TF_DS_RANK_CACHE)
    kit_dir: []const u8, // a gate dir's layout: aot/, cubins/, rope-{plain,compressed}-{cos,sin}.f32, engram.json
    aot_dir: ?[]const u8 = null, // the recorded Triton set (aot.json and its cubins; null: kit_dir/aot)
    rank: u32,
    world: u32,
    master: [4]u8,
    port: u16,
    engram_dir: ?[]const u8 = null, // the Engram tables (none: a checkpoint without Engram layers)
    token_map: ?[]const u8 = null, // the compressed token map (the lane's JSON cache)
    pool: usize = 1 << 18, // positions of the streams' shared plane (their extents together)
    // the positions one conversation may reach (its prompt and reply: the RoPE table's rows, the prompt chunks' and
    // rounds' buckets); null: rank 0's (a follower adopts it at open), or the pool's on rank 0 (today's engine)
    window: ?usize = null,
    // TF_DS_KV_SHARD (shard.zig): owner-only compressed rows over the TP2 ranks; null: read from the environment on
    // every rank alike (TF_DS_KV_SHARD, TF_DS_KV_SHARD_DECODE), as TF_DS_IDX_SPLIT is
    kv_shard: ?shard.Mode = null,
    drafts: bool = true, // load the DSpark drafter
    rdma_devices: ?[]const u8 = null, // the decode gathers over RDMA on these devices (comma separated), else NCCL: TP2's
    // ring (rdma.zig), or at world 4 the 2D split's decode-size exchanges over its rings (ring2d.zig)
    rdma_kernels: ?[]const u8 = null, // world 4: the rings' kernels' image (rdma_gather.cu's fatbin; null: the embedded one)
    graphs: bool = false, // the rounds' stretches as CUDA graphs (round.Graphs)
    graph_cap: usize = 0, // the captured stretches kept at most, least recently replayed out first (TF_DS_GRAPH_CAP; 0: all)
    side: bool = false, // the mixes' side work on a stream of its own (round.Round.useSide)
    prefetch: bool = false, // the paced L2 prefetch (round.Round.usePrefetch)
    engram_aio: bool = false, // a round's Engram reads by Linux AIO on O_DIRECT (else the reader pool)
    arena_bytes: usize = 0, // the device arena's first block (0: it grows from 256 MiB blocks as the buffers ask)
    round_rows: usize = round.default_rows, // a round's rows at most (TF_DS_ROUND_ROWS; the four-node lane's 48)
    plain_rows: usize = round.default_rows, // a mixed pack's plain linear runs over at least these rows (TF_DS_PLAIN_ROWS; 0: the round's own)
    window_rows: usize = prompt_rows.default_window, // a chunk under these rows takes the MoE decode window (TF_DS_PROMPT_WINDOW_ROWS; every rank alike)
    gemm_rows: usize = prompt_rows.default_gemm, // a chunk over these rows takes the prefill GEMM (TF_DS_PROMPT_GEMM_ROWS; every rank alike)
    streams: usize = draft.default_streams, // the pool's streams (--parallel; the four-node lane's 16)
    loop_round_ms: ?[]const f64 = null,
    round_ms: ?[]const f64 = null, // the lane core's round costs by rows (TF_DS_ROUND_MS; null: the served ROUND_MS)
    vision_bias: ?[]const u8 = null, // gate_bias_vl.safetensors (null: the kit's vision/): the image-span routing bias
};

pub const RetainedBase = struct { slot: i64, q0: i64, token: i64 };

const hybrid_word_bit = @as(u64, 1) << 62; // free above tree.Config.max_streams (48..51) & MVT delta (52..61); bit 63 is sentinel

fn hybridAgreement(value: ?[]const u8) u64 {
    const v = value orelse return 0;
    if (std.mem.eql(u8, v, "0")) return 0;
    if (std.mem.eql(u8, v, "1")) return hybrid_word_bit;
    return @as(u64, 1) << 63; // existing startup error sentinel, checked by both ranks
}

fn markovQ8Agreement(value: ?[]const u8) u64 {
    const v = value orelse return 0;
    if (std.mem.eql(u8, v, "0")) return 0;
    if (std.mem.eql(u8, v, "1")) return tree.markov_q8_bit;
    return @as(u64, 1) << 63; // existing startup error sentinel, checked by both ranks
}

fn foldDenseAgreement(tq_digest: u64, dense_agreement: u64) u64 {
    if (dense_agreement == 0) return tq_digest;
    return std.hash.Wyhash.hash(tq_digest, std.mem.asBytes(&dense_agreement));
}

test "foldDenseAgreement preserves legacy tq_digest and binds non-zero dense3 digests" {
    try std.testing.expectEqual(@as(u64, 0), foldDenseAgreement(0, 0));
    try std.testing.expectEqual(@as(u64, 0x123456789abcdef0), foldDenseAgreement(0x123456789abcdef0, 0));
    const a = foldDenseAgreement(0x123456789abcdef0, 0x55aa0001);
    const b = foldDenseAgreement(0x123456789abcdef0, 0x55aa0003);
    try std.testing.expect(a != 0x123456789abcdef0);
    try std.testing.expect(a != b);
    try std.testing.expectEqual(a, foldDenseAgreement(0x123456789abcdef0, 0x55aa0001));
    try std.testing.expect(foldDenseAgreement(0, 0x55aa0001) != 0);
}

test "MARKOV_Q8 preserves stock startup words, composes with hedge, and fails closed on mismatch" {
    const base = tree.Config.agreement(@as(?tree.Config, .{ .prices = .{}, .mvt_delta = 313, .max_streams = 4, .hedge_weight = 0.5 })) | 1;
    for ([_]?[]const u8{ null, "0" }) |off| try std.testing.expectEqual(base, base | markovQ8Agreement(off));
    const on = base | markovQ8Agreement("1");
    try std.testing.expectEqual(tree.markov_q8_bit, on ^ base);
    try tree.Config.check(on, on);
    try std.testing.expectError(error.TreeConfigMismatch, tree.Config.check(base, on));
    try std.testing.expectError(error.TreeConfigMismatch, tree.Config.check(on, base));
    try std.testing.expectError(error.BadTreeConfig, tree.Config.check(base, base | markovQ8Agreement("yes")));
    // Independent of hybrid_word_bit and hedge_bit.
    const both = on | hybridAgreement("1");
    try std.testing.expectEqual(hybrid_word_bit, both ^ on);
    try tree.Config.check(both, both);
}

test "Hybrid Spark preserves stock startup words and fails closed on mixed ranks" {
    const t = tree.Config.agreement(@as(?tree.Config, .{})) | 1;
    for ([_]?[]const u8{ null, "0" }) |off| try std.testing.expectEqual(t, t | hybridAgreement(off));
    const on = t | hybridAgreement("1");
    try tree.Config.check(on, on);
    try std.testing.expectError(error.TreeConfigMismatch, tree.Config.check(t, on));
    try std.testing.expectError(error.TreeConfigMismatch, tree.Config.check(on, t));
    try std.testing.expectError(error.BadTreeConfig, tree.Config.check(t, t | hybridAgreement("true")));
}

pub const Model = struct {
    proposal: draft.Proposal = .{},
    tree_module: ?cuda.Module = null,
    tree_config: ?tree.Config = null,
    tree_storage: ?tree_gpu.Storage = null,
    litetree: ?litetree.Head = null,
    proposals: [max_streams]?tree.Tree = @splat(null),
    retained_bases: [max_streams]?RetainedBase = @splat(null),
    loop_replay: LoopReplay = .{},
    hybrid_spark: bool = false,
    copy_config: @import("lanes").copy_index.Config = .{},
    batch_rows: usize = round.default_rows,
    gpa: std.mem.Allocator,
    host: std.heap.ArenaAllocator, // allocations that live as long as the model
    io: std.Io,
    ctx: *const cuda.Context,
    stream: cuda.Stream,
    cfg: Config,
    rank: u32,
    world: u32,
    streams: usize, // the pool's streams (Options.streams)
    window_rows: usize, // Options.window_rows
    gemm_rows: usize, // Options.gemm_rows
    draft_costs: draft.Costs,
    loop_verify_ms: ?[]const f64,
    pool_cap: usize,
    cache_grid: usize,
    lcm_ratio: usize, // whole compressed rows on every KV plane, including a partial final pair
    cache_dir: std.Io.Dir,
    cache_file: std.Io.File,
    ix: rank_cache.Index,
    w: weights.Weights,
    fan: prompt2d.Fan,
    comm: comm_mod.Comm,
    rdma_mod: ?cuda.Module = null, // the RDMA kernels (TP2's ring or world 4's rings)
    ring: ?*rdma.Ring = null,
    set: cuda.aot.Set,
    pf: exl3_prefill.Kernels,
    sparse_mla: ?SparseMla,
    index_score: ?IndexScore,
    engram_local: ?engram.LocalGate,
    pf_lanes: exl3_prefill.Kernels, // borrows pf and dense module handles
    lg: exl3_linear.Kernels,
    dense: ?dense3.Kernels,
    exk: exl3_experts.Kernels,
    router: ?router_cuda.Router,
    ops: ops_mod.Ops,
    ex: exact.Exact,
    rope_buf: cuda.DeviceBuffer,
    arena: prompt.Arena,
    mhc_dec: ?mhc.Kernels,
    mhc_pf: ?mhc.Kernels,
    eng: prompt.Engine,
    ch: prompt.Chunk,
    caches: prompt.Caches,
    blas: cublas.Blas,
    logit_blend: ?Geam,
    rings: []u64, // each layer's window rings, max_streams slots
    ring_view: []u64, // a filling stream's slot of them
    rd: round.Round,
    l2: ?cuda.Context.L2Reservation,
    graphs: ?round.Graphs = null,
    capture: ?*draft.Capture = null,
    pgraphs: ?draft.PassGraphs = null, // the drafter pass as CUDA graphs (with graphs)
    dpool: ?draft.Pool = null,
    dr: ?draft.Drafter = null,
    tables: ?engram_io.Tables = null,
    epool: ?*engram_io.Pool = null,
    aio: ?*engram_aio.Aio = null,
    paio: ?*engram_aio.Aio = null, // the prompt chunks' Engram reads, on a ring of their own
    paio2: ?*engram_aio.Aio = null, // TF_DS_ENGRAM_LEAD: the second Engram layer's prompt reads, on a ring of their own
    pf_tbo: ?prompt.EngramAsync = null, // independent of Engram and TFQ3 side streams
    engram_async: ?prompt.EngramAsync = null, // TF_DS_ENGRAM_ASYNC_COMM: dedicated comm stream + events
    eh: ?prompt.EngramHost = null,
    host_pos: []i64,
    ids64: []i64,
    vocab: usize,
    logits: []f32, // round.max_rows rows of logits on the host
    amax: u64, // u32 [round.max_rows]: a round's greedy tokens on the device (roundArgmax)
    amax_host: [round.max_rows]u32 = undefined,
    // the stream a fill is running: its slot and its view of the caches (its extent from base)
    fill_slot: usize = 0,
    // the prompt a fill's chunks come from (the caller's, set for the fill) and the thread reading the next chunk's
    // Engram rows during this one (fillChunk), joined before the prompt can change (joinAhead)
    fill_seq: []const i32 = &.{},
    ahead: ?std.Thread = null,
    // TF_DS_ENGRAM_LEAD=1: each Engram layer's prompt rows a chunk ahead on its own reader, in place of `ahead`
    lead: engram_lead.Lead = .{},
    view: prompt.Caches = undefined,
    // the filling prompt's image spans and their rows (setImages; cleared by fillBegin)
    spans: std.ArrayList(prompt.Span) = .empty,
    img_buf: ?cuda.DeviceBuffer = null,
    // profiling (lanes' --profile): the last round's forward and absorb, synchronized apart (ns)
    prof: bool = false,
    timer: ?*round.PhaseTimer = null, // a profile's GPU time by phase (eager rounds)
    ptimer: ?*round.PhaseTimer = null, // the same for prompt chunks (fills), a chunk a 'round'
    t_enqueue: u64 = 0, // the host's time to issue the forward (the GPU idle before it)
    // Model.useClock: the rounds' GPU clock gaps summed (ns; gap i = clock i + 1 - clock i: the forward's start to
    // the first stretch, then each stretch, then the wait before the next), and the rounds counted
    clk_ph: [256]u64 = @splat(0), // by the phase of the clock that ends it
    clk_cnt: [256]u64 = @splat(0),
    clk_rounds: u64 = 0,
    t_forward: u64 = 0,
    t_absorb: u64 = 0,
    // world 4: the 2D split's exchanges (prompt2d.zig, TP4's), with the RDMA rings when asked
    two: ?prompt2d.Two = null,
    rdma_rings: ?ring2d.Rings = null,
    // the pool / window split and TF_DS_KV_SHARD (open): the positions one stream's extent may take at most (a part
    // sharded; the request check's bound), the single-conversation limit reported (shard.plan), the shard's kernels
    request_cap: usize = 0,
    window_cap: usize = 0,
    kvs: ?shard_ops.KvShard = null,
    // arm T (TF_DS_TFQ3_DIR; tfq3.zig): the TFQ3 layers' kernels, codebook and scratch; the digest the ranks compare
    // (0: off, production)
    tq_k: ?tfq3.Kernels = null,
    tq_tables: ?cuda.DeviceBuffer = null,
    tq_fp8_tables: ?cuda.DeviceBuffer = null,
    tq_bufs: ?[10]cuda.DeviceBuffer = null,
    tq_fp8_bufs: ?[4]cuda.DeviceBuffer = null,
    tq_dw_bufs: ?[8]cuda.DeviceBuffer = null, // TF_DS_TFQ3_DW: the decode-window kernels' scratch
    tq_side: ?tfq3.Side = null, // TF_DS_TFQ3_DW_SIDE (round 20): the shared expert's stream in decode windows
    tq_side_blas: ?cublas.Blas = null,
    tq_eng: tfq3.Engine = undefined,
    tq_trace: tfq3.Trace = .{},
    tq_digest: u64 = 0,
    wsp_digest: u64 = 0,
    loop_adapter: ?loop.Adapter,
    loop_digest: u64,
    loop_state: prompt.Recurrent,
    extra_rings: []u64,
    loop_buffers: ?cuda.DeviceBuffer, // per-pass rings, saved pre and optional inherited top-k
    seed_zero_fill: bool, // a newly bound slot can inherit a depth-one prefix
    extra_rings_dirty: [3]u64, // word p-1 marks slots where pass p needs a copy of pass 0
    loop_aux: ?cuda.Module, // shared-expert epilogues when all loaded layers are EXL3

    /// Loads rank o.rank's weights from the lane's rank cache, links the ranks (rank 0 listens on o.port), opens NCCL
    /// and sets up every buffer. Needs `ctx` current on this thread.
    pub fn open(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, o: Options) !*Model {
        if (o.world != 2 and o.world != 4) return error.NotPortedYet; // TP2, or the four-node 2D split (prompt2d.zig)
        const m = try gpa.create(Model);
        errdefer gpa.destroy(m);
        m.* = undefined;
        m.gpa = gpa;
        if (std.c.getenv("TF_DS_REPLAY_FLOOR")) |v| prompt.replay_floor = std.mem.eql(u8, std.mem.span(v), "1"); // every rank alike
        const idx_split_env = std.c.getenv("TF_DS_IDX_SPLIT"); // every rank alike
        prompt.idx_split = if (idx_split_env) |v| std.mem.eql(u8, std.mem.span(v), "1") else true;
        prompt.idx_split_min_comp = if (idx_split_env != null) 0 else 65536;
        m.spans = .empty;
        m.img_buf = null;
        m.host = std.heap.ArenaAllocator.init(gpa);
        errdefer m.host.deinit();
        const a = m.host.allocator();
        m.io = io;
        m.ctx = ctx;
        m.rank = o.rank;
        m.world = o.world;
        if (o.streams == 0 or o.streams > max_streams) return error.BadStreams;
        m.streams = o.streams;
        if (!prompt_rows.validWindow(o.window_rows)) return error.BadPromptWindowRows;
        if (!prompt_rows.validGemm(o.gemm_rows)) return error.BadPromptGemmRows;
        m.window_rows = o.window_rows;
        m.gemm_rows = o.gemm_rows;
        m.draft_costs = try draft.Costs.fromEnv(a, o.round_ms);
        m.loop_verify_ms = try draft.Costs.loopVerify(a, o.loop_round_ms);
        m.pool_cap = o.pool; // (agree, below, compares it with the other rank's)
        m.fill_slot = 0;
        m.prof = false;
        m.timer = null;
        m.ptimer = null;
        m.t_enqueue = 0;
        m.t_forward = 0;
        m.t_absorb = 0;
        m.dpool = null;
        m.dr = null;
        m.tables = null;
        m.epool = null;
        m.aio = null;
        m.paio = null;
        m.paio2 = null;
        m.eh = null;
        m.fill_seq = &.{};
        m.ahead = null;
        m.lead = .{};
        m.rdma_mod = null;
        m.ring = null;
        m.graphs = null;
        m.pgraphs = null;
        m.two = null;
        m.rdma_rings = null;
        m.kvs = null;
        m.tq_k = null;
        m.tq_tables = null;
        m.tq_fp8_tables = null;
        m.tq_bufs = null;
        m.tq_fp8_bufs = null;
        m.tq_dw_bufs = null;
        m.tq_side = null;
        m.tq_side_blas = null;
        m.tq_digest = 0;
        var fp8_sha256: ?[32]u8 = null;
        m.loop_adapter = null;
        m.loop_digest = 0;
        m.extra_rings = &.{};
        m.loop_buffers = null;
        m.seed_zero_fill = false;
        m.extra_rings_dirty = @splat(0);
        m.loop_aux = null;
        m.logit_blend = null;
        const d = ctx.d;
        m.cfg = try Config.read(a, io, o.model_dir);
        const c = &m.cfg;
        m.stream = try cuda.Stream.init(d, true);
        errdefer m.stream.deinit();

        // rank 0's ports for the followers first: a worker that loads its weights sooner waits in its port's backlog
        // (before this, rank 0 listened only after its own weights had loaded, and a worker that was ready more
        // than TF_DS_CONNECT_S earlier exited with ConnectFailed)
        var ports = try prompt2d.Fan.bind(o.master, o.port, o.rank, o.world);
        defer ports.close();

        // the weights (and the DSpark blocks) from the lane's rank cache
        m.cache_dir = try std.Io.Dir.cwd().openDir(io, o.cache_dir, .{ .iterate = true });
        errdefer m.cache_dir.close(io);
        const cache_name = try rank_cache.find(a, io, m.cache_dir, o.rank, o.world);
        m.ix = try rank_cache.open(gpa, io, m.cache_dir, cache_name);
        errdefer m.ix.deinit();
        m.cache_file = try m.cache_dir.openFile(io, cache_name, .{});
        errdefer m.cache_file.close(io);
        const sp = try prompt2d.split(o.rank, o.world);
        // arm T: TF_DS_TFQ3_DIR (every rank alike; agree compares what each loaded); unset, production's load
        const tq_cfg = try tfq3.fromEnv(c.layers);
        if (tq_cfg != null and (o.world != 2 or sp.pair != null)) return error.Tfq3NeedsTp2;
        var tq_got: tfq3.Loaded = .{};
        const dense_mode: dense3.Mode = .{
            .lanes = try dense3.flag(envOf("TF_DS_DENSE_V3")),
            .lin2 = try dense3.flag(envOf("TF_DS_LIN2")),
            .cluster = try dense3.flag(envOf("TF_DS_DENSE_CLUSTER")),
            .v4 = try dense3.flag(envOf("TF_DS_DENSE_V4")),
        };
        m.dense = null;
        if (dense_mode.lanes or dense_mode.lin2 or dense_mode.cluster or dense_mode.v4) {
            if (o.world != 2) return error.Dense3NeedsTp2;
            m.dense = try dense3.Kernels.open(d, gpa, io, o.kit_dir, envOf("TF_DS_DENSE3_FATBIN"), dense_mode);
        }
        errdefer if (m.dense) |*dk| dk.module.unload();
        m.w = try weights.loadDense(gpa, d, .{ .cache = .{ .file = m.cache_file, .index = &m.ix, .io = io } }, c.*, sp, o.drafts, tq_cfg, &tq_got, if (dense_mode.lanes) &m.dense.? else null);
        errdefer m.w.deinit();
        m.lcm_ratio = 1;
        for (m.w.layers) |lay| {
            if (lay.comp_wkv == null) continue;
            const r: usize = lay.ratio;
            if (r == 0) return error.BadView;
            m.lcm_ratio = try std.math.mul(usize, m.lcm_ratio / std.math.gcd(m.lcm_ratio, r), r);
        }
        errdefer if (m.tq_tables) |*b| b.free();
        errdefer if (m.tq_fp8_tables) |*b| b.free();
        errdefer if (m.tq_k) |*k| k.unload();
        if (tq_cfg) |tc| {
            if (tq_got.layers != tc.layers) {
                std.log.err("tfq3: layers asked 0x{x}, loaded 0x{x}", .{ tc.layers, tq_got.layers });
                return error.Tfq3LayersMissing;
            }
            const tbl = try std.Io.Dir.cwd().readFileAllocOptions(io, try std.fs.path.join(a, &.{ tc.dir, tfq3.tables_name }), a, .limited(1 << 20), .@"16", null);
            try tfq3_format.validateTables(tbl);
            for (m.w.layers) |lay| if (lay.tfq3) |tl| if (tl.has2Bit()) {
                if (!tfq3_format.tablesHave2Bit(tbl)) {
                    std.log.err("tfq3: layer {d} uses 2-bit weights but {s} lacks r23 lut2/c64_2 tables", .{ tl.index, tfq3.tables_name });
                    return error.Tfq3TablesMissing2Bit;
                }
                break;
            };
            var sha: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(tbl, &sha, .{});
            m.tq_tables = try cuda.DeviceBuffer.fromHost(d, tbl);
            const image_path = tc.image orelse try std.fs.path.join(a, &.{ tc.dir, tfq3.image_name });
            const image = try std.Io.Dir.cwd().readFileAllocOptions(io, image_path, a, .limited(1 << 28), .@"16", null);
            m.tq_k = try tfq3.Kernels.load(d, image);
            m.tq_digest = std.hash.Wyhash.hash(tq_got.finish(sha), image);
            m.tq_digest = std.hash.Wyhash.hash(m.tq_digest, &.{@intFromBool(tc.pf_acc)});
            if (try tfq3.parseDw(envOf(tfq3.env_shared_join) orelse "")) {
                const join_img = try optionalImage(a, io, o.kit_dir, tfq3.env_join_fatbin, tfq3.join_image_name);
                try m.tq_k.?.loadSharedJoin(d, join_img);
                m.tq_digest = std.hash.Wyhash.hash(m.tq_digest, join_img);
            }
            if (tc.dw) {
                // the decode-window kernels: both ranks must agree, so the switch is part of the digest agree compares
                try m.tq_k.?.loadDw();
                for (m.w.layers) |lay| if (lay.tfq3) |tl| if (tl.has_fused_shared) {
                    try m.tq_k.?.loadDwFused();
                    break;
                };
                m.tq_digest = std.hash.Wyhash.hash(m.tq_digest, tfq3.env_dw ++ "=1");
            }
            if (tc.fp8_dir) |fdir| {
                if (m.tq_k.?.direct_fp8 == null) {
                    std.log.err("tfq3: {s} set but fatbin lacks r33 direct_fp8 kernels", .{tfq3.env_fp8_dir});
                    return error.Tfq3DirectFp8NotLoaded;
                }
                const fp8_tbl = try std.Io.Dir.cwd().readFileAllocOptions(io, try std.fs.path.join(a, &.{ fdir, tfq3.fp8_tables_name }), a, .limited(1 << 20), .@"16", null);
                try tfq3.validateDirectFp8Tables(fp8_tbl);
                var fsha: [32]u8 = undefined;
                std.crypto.hash.sha2.Sha256.hash(fp8_tbl, &fsha, .{});
                fp8_sha256 = fsha;
                m.tq_fp8_tables = try cuda.DeviceBuffer.fromHost(d, fp8_tbl);
                m.tq_digest = std.hash.Wyhash.hash(m.tq_digest, &fsha);
                m.tq_digest = std.hash.Wyhash.hash(m.tq_digest, std.mem.asBytes(&tq_got.fp8_layers));
                std.log.info("tfq3: direct-fp8 active on {d} layers (mask 0x{x}) from {s}; fp8_tables sha256 {x}; digest {x:0>16}", .{ @popCount(tq_got.fp8_layers), tq_got.fp8_layers, fdir, fsha[0..4], m.tq_digest });
            }
            std.log.info("tfq3: {d} layers (mask 0x{x}) from {s}: {d:.2} GiB of TFPW sections; codebook sha256 {x}; digest {x:0>16}; per-slot kernels up to {d} rows; decode-window kernels {s}", .{ @popCount(tq_got.layers), tq_got.layers, tc.dir, @as(f64, @floatFromInt(tq_got.bytes)) / (1 << 30), sha[0..4], m.tq_digest, tc.slot_rows, if (!tc.dw) "off" else if (tc.dw_side) "on (up to 128 rows), the shared expert on its own stream" else "on (up to 128 rows), the shared expert on the caller's stream" });
        }
        if (o.drafts and m.w.dspark == null) return error.NoDrafter;

        // the ranks' link and NCCL (rank 0 takes the connections its ports have waiting; rank 1 connects)
        m.fan = try prompt2d.Fan.openBound(io, &ports, o.master, o.port, o.rank, o.world);
        errdefer m.fan.close();
        m.comm = try m.fan.comm(o.rank, o.world);
        errdefer m.comm.deinit();

        // the pool, the window and the shard: every rank's compared first thing after NCCL, before anything rank-local
        // can fail and before any buffer depends on them (a follower without a window takes rank 0's). A setting this
        // rank cannot parse is refused after the gather, so the other rank refuses with it instead of waiting. Then the
        // plan (shard.plan: the effective single-conversation limit), the same on every rank from the same numbers.
        const want_mode: anyerror!shard.Mode = if (o.kv_shard) |k| k else shard.Mode.parse(envOf("TF_DS_KV_SHARD"), envOf("TF_DS_KV_SHARD_DECODE"));
        // the pool and window are 0008's (pool.zig): rank 0's pool is TF_DS_POOL over --context (native.open), a
        // follower's its --pool; a window is --context on rank 0 and TF_DS_WINDOW on a follower (else rank 0's)
        const want_pool: anyerror!usize = if (o.pool == 0) error.BadPool else o.pool;
        const want_window: anyerror!?usize = windowOf(o);
        var loop_error: ?anyerror = null;
        m.loop_adapter = loop.load(gpa, io, d, o.rank, o.world) catch |err| failed: {
            loop_error = err;
            break :failed null;
        };
        errdefer if (m.loop_adapter) |*ad| ad.deinit();
        if (m.loop_adapter) |*ad| {
            m.loop_digest = ad.digest;
            if (std.mem.eql(u8, envOf("TF_DS_LOOP_PDL") orelse "0", "1") and (try ctx.capability()) >= 90) {
                if (try cuda.Stream.Pdl.init(a, ad.module, "tf_loop_pdl")) |pdl| {
                    inline for (@typeInfo(@TypeOf(ad.kernels)).@"struct".field_names) |name| {
                        const field = &@field(ad.kernels, name);
                        if (@TypeOf(field.*) == ?cuda.Function) {
                            if (field.*) |*f| try pdl.bind(f);
                        } else try pdl.bind(field);
                    }
                }
            }
        }
        const copying = @import("lanes").copy_index.Config.parse(envOf("TF_DS_COPY_ROWS"), envOf("TF_DS_COPY_MATCH"));
        m.copy_config = copying catch .{};
        const hybrid_word = hybridAgreement(envOf("TF_DS_HYBRID_SPARK"));
        m.hybrid_spark = hybrid_word == hybrid_word_bit;
        const markov_q8_word = markovQ8Agreement(envOf("TF_DS_MARKOV_Q8"));
        const use_markov_q8 = markov_q8_word == tree.markov_q8_bit;
        m.batch_rows = o.round_rows;
        const copy_bits: u64 = if (copying) |cfg| (if (cfg.rows == 0) 0 else @as(u64, cfg.rows) | (@as(u64, cfg.match) << 8)) else |_| 0xffff;
        const replay_config: anyerror!LoopReplay = if (o.loop_replay) |v| v else LoopReplay.parse(envOf("TF_DS_LOOP_REPLAY_CUT"), envOf("TF_DS_LOOP_REPLAY_WINDOW"));
        m.loop_replay = replay_config catch .{};
        const mla = loadSparseMla(a, io, d, o);
        m.sparse_mla = mla catch null;
        errdefer if (m.sparse_mla) |*k| k.module.unload();
        const prompt_word: anyerror!u64 = if (mla) |k| (if (k) |loaded| loaded.agreement else o.gemm_rows) else |err| err;
        const idx = loadIndexScore(a, io, d, o);
        m.index_score = idx catch null;
        errdefer if (m.index_score) |*k| k.module.unload();
        const pf_gather_bf16 = o.world == 2 and engram_lead.enabled(envOf("TF_DS_PF_GATHER_BF16"));
        const pf_gather_fp16 = o.world == 2 and engram_lead.enabled(envOf("TF_DS_PF_GATHER_FP16"));
        const want_pf_fmt: prompt.GatherFormat = if (pf_gather_fp16) .f16_s16 else if (pf_gather_bf16) .bf16 else .f32;
        const local_gate = loadEngramGate(a, io, d, o, want_pf_fmt);
        m.engram_local = local_gate catch null;
        errdefer if (m.engram_local) |*k| k.module.unload();
        const wide = draft.parseWindow(envOf("TF_DS_DRAFT_WINDOW"));
        const combined = IndexScore.promptAgreement(prompt_word, idx);
        const loaded_litetree = litetree.Head.loadOptional(gpa, io, d, envOf("TF_DS_R66_LITETREE_PATH"));
        m.litetree = loaded_litetree catch null;
        errdefer if (m.litetree) |*lt| lt.deinit();
        const parsed_tree: anyerror!?tree.Config = blk: {
            const base_cfg = readTreeConfig() catch |err| break :blk err;
            const lt_head = loaded_litetree catch |err| break :blk err;
            if (lt_head != null) {
                const c0 = base_cfg orelse break :blk error.BadTreeConfig;
                break :blk try c0.withLiteTree(true);
            }
            break :blk base_cfg;
        };
        const proposal = draft.Proposal.parse(envOf("TF_DS_DRAFT_TEMP_SCALE"), envOf("TF_DS_MARKOV_TOPK"));
        m.proposal = proposal catch .{};
        m.tree_module = null;
        var proposal_kernels: ?tree_gpu.ProposalKernels = null;
        const loaded_tree: anyerror!?tree_gpu.Kernels = blk: {
            const cfg = parsed_tree catch |err| break :blk err;
            const policy = proposal catch |err| break :blk err;
            if (o.rank == 0) {
                const v = envOf("TF_DS_SAMPLED_CAL") orelse "0";
                if (!std.mem.eql(u8, v, "0") and !std.mem.eql(u8, v, "1")) break :blk error.BadSampledCal;
            }
            if (cfg == null and !policy.active() and !use_markov_q8) break :blk null;
            if (o.world != 2 or !o.drafts) break :blk error.BadTreeLayout;
            if ((want_mode catch |err| break :blk err) != .off and !policy.active() and !use_markov_q8) break :blk null;
            const image = if (envOf("TF_DS_TREE_FATBIN")) |p|
                std.Io.Dir.cwd().readFileAllocOptions(io, p, a, .limited(1 << 26), .@"16", null) catch |err| break :blk err
            else
                readKit(a, io, o.kit_dir, "dsv41_tree_attn.fatbin") catch |err| break :blk err;
            // Shortlist and temperature kernels index uniform stream strides only.
            const pooled = cfg != null and cfg.?.mvt_delta != 0;
            if (pooled and policy.active()) break :blk error.IncompatibleTreeProposal;
            const mapped = o.rank == 0 and std.mem.eql(u8, envOf("TF_DS_TREE_MAPPED_TOPK") orelse "0", "1");
            const use_lt = cfg != null and cfg.?.litetree;
            var kernels = tree_gpu.Kernels.load(d, image, pooled, pooled and cfg.?.prices != null, pooled and cfg.?.keyed, pooled and cfg.?.hedge_weight > 0, mapped, use_markov_q8, use_lt) catch |err| break :blk err;
            if (policy.active()) proposal_kernels = tree_gpu.ProposalKernels.load(kernels.module) catch |err| {
                kernels.module.unload();
                break :blk err;
            };
            break :blk kernels;
        };
        var tree_kernels = loaded_tree catch null;
        errdefer if (tree_kernels) |*k| k.module.unload();
        if (tree_kernels) |*k| {
            if (std.mem.eql(u8, envOf("TF_DS_TREE_PDL") orelse "0", "1") and (try ctx.capability()) >= 90) {
                if (try cuda.Stream.Pdl.init(a, k.module, "tf_tree_pdl")) |pdl|
                    try draft.enableTreePdl(pdl, k, &proposal_kernels);
            }
        }
        const tree_config: anyerror!?tree.Config = if (loaded_tree) |_| parsed_tree else |err| err;
        m.tree_config = tree_config catch null;
        m.tree_storage = null;
        m.proposals = @splat(null);
        m.retained_bases = @splat(null);
        // Never return a rank-local WSP error until the startup gathers complete.
        const wsp_shape: wsp.Shape = .{
            .layers = c.layers,
            .hidden = c.hidden,
            .experts = c.experts,
            .hc = c.hc,
            .rank = o.rank,
            .world = o.world,
            .fp8_sha256 = fp8_sha256,
            .fp8_layers = tq_got.fp8_layers,
        };
        const want_patch = wsp.Patch.loadFromEnv(gpa, io, wsp_shape);
        var wsp_patch = want_patch catch null;
        defer if (wsp_patch) |*p| p.deinit();
        const want_dump = wsp.DumpConfig.fromEnv(c.layers, o.rank);
        const dump = want_dump catch null;
        const trace_mode: u64 = if (dump) |cfg| (if (cfg.mode.allows(false)) 2 else 1) else 0;
        m.wsp_digest = wsp.startupDigest(want_patch, want_dump);
        const ag = agree(m, o, want_mode, want_pool, want_window, loop_error, copy_bits, wide, replay_config, combined, local_gate, tree_config, proposal, hybrid_word | markov_q8_word, trace_mode) catch |err| {
            _ = try want_patch;
            _ = try want_dump;
            _ = try local_gate;
            _ = try idx;
            return err;
        };
        if (tree_kernels) |k| m.tree_module = k.module;
        const mode = ag.mode;
        m.cache_grid = ag.cache_grid;
        if (mode != .off) m.tree_config = null; // owner-sharded compressed planes use the linear lane
        const pool = ag.pool;
        const window = ag.window;
        m.pool_cap = pool;
        if (mode != .off and (o.world != 2 or sp.pair != null)) return error.KvShardNeedsTwoRanks;
        if (o.round_rows < round.default_rows or o.round_rows > round.max_rows) return error.BadRoundRows;
        const capacity = @max(o.round_rows, m.copy_config.rows);
        const pl = try shard.plan(pool, window, o.round_rows, o.world, mode != .off);
        // (with the spill tier: spillLayout is owner_sharded with the part size, so its compat digest and block lineage
        // carry the owner layout and the part salt; spill_state packs a sharded plane's part-local rows)
        m.request_cap = pl.extent;
        m.window_cap = pl.window;
        // TP2: the decode gathers' RDMA ring (both ranks connect before either returns)
        if (sp.pair == null and o.rdma_devices != null) {
            const list = o.rdma_devices.?;
            if (!cuda.kernels.available) return error.NoKernelImages;
            m.rdma_mod = try cuda.Module.load(d, cuda.kernels.dsv41_rdma);
            var devices: std.ArrayList([]const u8) = .empty;
            var it = std.mem.splitScalar(u8, list, ',');
            while (it.next()) |dev| try devices.append(a, dev);
            m.ring = try openRing(gpa, d, try rdma.Kernels.load(m.rdma_mod.?), devices.items, o.rank, &m.comm, m.stream);
        }
        errdefer if (m.ring) |r| r.destroy(gpa);
        errdefer if (m.rdma_mod) |*x| x.unload();

        // kernels: the recorded Triton set, the served extension cubins, the torch-op images
        m.set = try cuda.aot.Set.load(gpa, io, d, ctx.device, o.aot_dir orelse try std.fs.path.join(a, &.{ o.kit_dir, "aot" }));
        errdefer m.set.deinit();
        m.pf = try exl3_prefill.Kernels.load(d, try readKit(a, io, o.kit_dir, "linear.cubin"));
        errdefer m.pf.unload();
        if (o.world == 2 and std.mem.eql(u8, envOf("TF_DS_PFDENSE") orelse "0", "1")) {
            const img = if (envOf("TF_DS_PFDENSE_FATBIN")) |p|
                try std.Io.Dir.cwd().readFileAllocOptions(io, p, a, .limited(1 << 26), .@"16", null)
            else
                try readKit(a, io, o.kit_dir, "dsv41_pfdense.fatbin");
            try m.pf.loadFused(img, dense_mode.lanes);
        }
        if (exl3_prefill.woa4Requested() and m.pf.woa4 == null) return error.Woa4NeedsLanesV4;
        m.mhc_dec = null;
        m.mhc_pf = null;
        const mhc_shape = o.world == 2 and c.hidden == 5120 and c.hc == 4;
        if (mhc_shape and std.mem.eql(u8, envOf("TF_DS_MHC_CUDA") orelse "0", "1"))
            m.mhc_dec = try loadMhc(a, io, d, o.kit_dir, .decode, "TF_DS_MHC_FATBIN", "dsv41_mhc.fatbin");
        errdefer if (m.mhc_dec) |*k| k.module.unload();
        if (mhc_shape and std.mem.eql(u8, envOf("TF_DS_MHC_PF") orelse "0", "1")) {
            m.mhc_pf = try loadMhc(a, io, d, o.kit_dir, .prefill, "TF_DS_MHC_PF_FATBIN", "dsv41_mhc_pf.fatbin");
            if (ag.pf_gather_fmt != .f32 and m.mhc_pf.?.finish != null and !m.mhc_pf.?.supportsGatherFormat(ag.pf_gather_fmt)) return error.MissingKernel;
        }
        errdefer if (m.mhc_pf) |*k| k.module.unload();
        m.lg = try exl3_linear.Kernels.load(d, try readKit(a, io, o.kit_dir, "linear_grouped.cubin"));
        errdefer m.lg.unload();
        m.lg.dense = if (m.dense) |*dk| dk else null;
        m.exk = try exl3_experts.Kernels.load(d, try readKit(a, io, o.kit_dir, "experts.cubin"), try readKit(a, io, o.kit_dir, "experts_cb.cubin"), exl3_linear.codebook_mul1);
        errdefer m.exk.unload();
        if (o.world == 2 and std.mem.eql(u8, envOf("TF_DS_EXPERT_LOADS") orelse "0", "1")) {
            const img = if (envOf("TF_DS_X3LD_FATBIN")) |p|
                try std.Io.Dir.cwd().readFileAllocOptions(io, p, a, .limited(1 << 26), .@"16", null)
            else
                try readKit(a, io, o.kit_dir, "dsv41_x3ld.fatbin");
            try m.exk.loadExpertLoads(ctx, img);
        }
        if (o.world == 2 and std.mem.eql(u8, envOf("TF_DS_X3PF") orelse "0", "1")) {
            try m.exk.loadPrompt(try optionalImage(a, io, o.kit_dir, "TF_DS_X3PF_FATBIN", "dsv41_x3pf.fatbin"));
        }
        m.router = if (router_cuda.fits(c.hidden, c.experts, c.top_k) and std.mem.eql(u8, envOf("TF_DS_ROUTER_CUDA") orelse "0", "1"))
            try router_cuda.Router.load(d, try optionalImage(a, io, o.kit_dir, "TF_DS_ROUTER_FATBIN", "dsv41_router_gemv.fatbin"))
        else
            null;
        errdefer if (m.router) |*r| r.module.unload();
        if (!cuda.kernels.available) return error.NoKernelImages;
        m.ops = try ops_mod.Ops.load(d, cuda.kernels.torch_pointwise, cuda.kernels.torch_movement, cuda.kernels.dsv41_ops);
        errdefer m.ops.unload();
        m.ex = try exact.Exact.load(d, cuda.kernels.dsv41_torch);
        errdefer m.ex.unload();

        // the RoPE tables (the served build's bits: torch CPU pow and polar), every position a stream can reach (the window, not the pool)
        const half = c.rope_dim / 2;
        // (0008's ropeRows over the longest extent a stream may take: the window's rows rounded up to whole blocks,
        // and in a part when sharded; the pool's only when the pool is the window)
        const rope_rows = pool_mod.ropeRows(m.request_cap, round.max_rows);
        m.rope_buf = try cuda.DeviceBuffer.alloc(d, 4 * rope_rows * half * 4);
        errdefer m.rope_buf.free();
        {
            const part = try gpa.alloc(u8, rope_rows * half * 4);
            defer gpa.free(part);
            for ([_][]const u8{ "rope-plain-cos.f32", "rope-plain-sin.f32", "rope-compressed-cos.f32", "rope-compressed-sin.f32" }, 0..) |name, j| {
                var f = try std.Io.Dir.cwd().openFile(io, try std.fs.path.join(a, &.{ o.kit_dir, name }), .{});
                defer f.close(io);
                if (try f.readPositionalAll(io, part, 0) != part.len) return error.ShortRopeTable; // a table of fewer rows than the window
                try m.rope_buf.upload(j * part.len, part);
            }
        }
        const tbl = rope_rows * half * 4;
        const rope: prompt.Rope = .{ .cos = m.rope_buf.ptr, .sin = m.rope_buf.ptr + tbl };
        const rope_c: prompt.Rope = .{ .cos = m.rope_buf.ptr + 2 * tbl, .sin = m.rope_buf.ptr + 3 * tbl };

        m.arena = try prompt.Arena.init(d, o.arena_bytes);
        errdefer m.arena.deinit();
        // world 4 (layer_main's setup): the 2D exchanges' buffers, and with rdma_devices their rings (whose infos go
        // round over NCCL world 4)
        errdefer if (m.rdma_rings) |*x| x.close(gpa);
        if (sp.pair != null) {
            m.two = try prompt2d.Two.init(c, &m.w, &m.arena, sp, chunk_rows);
            if (o.rdma_devices) |devs| {
                const image: []const u8 = if (o.rdma_kernels) |path|
                    try std.Io.Dir.cwd().readFileAllocOptions(io, path, a, .limited(1 << 26), .@"16", null)
                else if (cuda.kernels.available) cuda.kernels.dsv41_rdma else return error.NoRdmaKernels;
                m.rdma_mod = try cuda.Module.load(d, image);
                var devices: std.ArrayList([]const u8) = .empty;
                var dit = std.mem.splitScalar(u8, devs, ',');
                while (dit.next()) |x| try devices.append(a, x);
                m.rdma_rings = try ring2d.Rings.open(gpa, d, try rdma.Kernels.load(m.rdma_mod.?), devices.items, o.rank, .{ .max_bytes = ring_bytes, .gid_index = try rdma_env.servedGidIndex(), .ack_timeout = try rdma_env.servedAckTimeout() }, &m.comm, m.stream);
                m.two.?.rings = &m.rdma_rings.?;
            }
        }
        m.eng = .{ .d = d, .s = m.stream, .t = .{ .set = &m.set, .stream = m.stream }, .blas = undefined, .comm = &m.comm, .pf = &m.pf, .lin = &m.lg, .ex = &m.exk, .router = if (m.router) |*r| r else null, .ops = &m.ops, .exact = &m.ex, .c = c, .w = &m.w, .world = sp.world, .plain = rope, .compressed = rope_c, .ring = m.ring, .two = if (m.two) |*t| t else null };
        m.eng.mhc_defer = std.mem.eql(u8, envOf("TF_DS_MHC_DEFER") orelse "0", "1");
        m.eng.mhc_dec = if (m.mhc_dec) |*k| k else null;
        if (m.index_score) |*k| m.eng.index_score = k;
        if (m.sparse_mla) |k| {
            m.eng.sparse_mla_pf = k.function;
            m.eng.sparse_mla_pf_grid_y = k.grid_y;
            m.eng.sparse_mla_pf_block_x = k.block_x;
            m.eng.sparse_mla_pf_shared = k.shared;
        }
        m.eng.mhc_pf = if (m.mhc_pf) |*k| k else null;
        m.eng.pf_gather_fmt = ag.pf_gather_fmt;
        prompt.idx_split_balanced = ag.idx_split_balanced;
        m.engram_async = if (ag.engram_async_comm and sp.pair == null) try prompt.EngramAsync.init(d) else null;
        errdefer if (m.engram_async) |*ea| ea.deinit();
        m.eng.engram_async = m.engram_async;
        m.pf_tbo = if (ag.pf_tbo and sp.pair == null) try prompt.EngramAsync.init(d) else null;
        errdefer if (m.pf_tbo) |*side| side.deinit();
        if (m.pf_tbo != null) {
            // Plain cuBLAS layers can select a different reduction for half M.
            // Never make a rank-local decision to skip a collective mid-fill.
            for (m.w.layers) |*lay| {
                if (lay.wo_b.plain != 0) return error.TboNeedsQuantizedProjection;
                for (lay.wo_a[0..lay.groups]) |wo| if (wo.plain != 0) return error.TboNeedsQuantizedProjection;
            }
            if (o.rank == 0) std.log.info("dsv41: PF_TBO enabled for TP2 projection batches >=1024", .{});
        }
        if (o.rank == 0 and (ag.engram_async_comm or ag.pf_gather_fmt != .f32 or ag.idx_split_balanced)) {
            std.log.info("dsv41: prefill opt: engram_async_comm={} pf_gather_fmt={s} pfdense_f16_s16={} idx_split_balanced={}", .{
                ag.engram_async_comm,
                @tagName(ag.pf_gather_fmt),
                m.pf.supports_f16_s16,
                ag.idx_split_balanced,
            });
        }
        if (dense_mode.lanes) {
            m.pf_lanes = m.pf;
            for (dense3.widths) |w| m.pf_lanes.unpack[w][exl3_linear.codebook_mul1] = m.dense.?.unpack[w];
            m.eng.pf_lanes = &m.pf_lanes;
        }
        m.eng.round_rows = capacity;
        m.eng.draft_window = try wide;
        m.eng.swa_extra = std.mem.alignForward(usize, @max(prompt.ring_extra, m.copy_config.rows), 16);
        if (m.rank == 0 and m.copy_config.rows != 0)
            std.log.info("dsv41: solo copy rows={d} match={d} ring slack={d}", .{ m.copy_config.rows, m.copy_config.match, m.eng.swa_extra });
        m.eng.window_rows = m.window_rows;
        m.eng.gemm_rows = m.gemm_rows;
        m.eng.plain_rows = o.plain_rows;
        m.eng.plain_cap = if (m.copy_config.rows != 0) o.round_rows else 0;
        // (null until set below: registered first, so an error inside the block frees what it made)
        errdefer if (m.tq_bufs) |*bs| for (bs) |*b| b.free();
        errdefer if (m.tq_fp8_bufs) |*bs| for (bs) |*b| b.free();
        errdefer if (m.tq_dw_bufs) |*bs| for (bs) |*b| b.free();
        errdefer if (m.tq_side) |*x| x.deinit();
        var prefill_side = false;
        if (tq_cfg) |tc| {
            // the TFQ3 layers' scratch: a prompt chunk's rows (a round's are fewer), its own device buffers
            const tl = for (m.w.layers) |lay| {
                if (lay.tfq3) |x| break x;
            } else return error.Tfq3LayersMissing;
            var any_fused = false;
            var all_fused = true;
            for (m.w.layers) |lay| if (lay.tfq3) |x| {
                if (x.has_fused_shared) any_fused = true else all_fused = false;
            };
            if (tc.dw and !tfq3.dwShapeOk(tl.dims, tl.inter, tl.experts + @intFromBool(any_fused))) return error.Tfq3DwShape;
            var bufs: [10]cuda.DeviceBuffer = undefined;
            const sc = try tfq3.allocScratchFor(d, chunk_rows, tl.dims, tl.inter, tl.experts, any_fused, &bufs);
            m.tq_bufs = bufs;
            m.tq_trace = .{ .want = tc.layers };
            m.tq_eng = .{ .pf_acc = tc.pf_acc, .pf_shared_overlap = tc.pf_shared_overlap, .k = &m.tq_k.?, .tables = m.tq_tables.?.ptr, .slot_rows = tc.slot_rows, .sc = sc, .trace = &m.tq_trace };
            if (m.tq_fp8_tables) |ft| {
                var fbufs: [4]cuda.DeviceBuffer = undefined;
                m.tq_eng.fp8_sc = try tfq3.allocDirectFp8ScratchFor(d, chunk_rows, tl.dims, tl.inter, any_fused, &fbufs);
                m.tq_eng.fp8_tables = ft.ptr;
                m.tq_fp8_bufs = fbufs;
            }
            if (tc.dw) {
                // every decode window (EXL3's takes at most 128 rows) on the decode-window kernels: one arithmetic
                // for every window size, so a row's result does not depend on the rows beside it
                var dbufs: [8]cuda.DeviceBuffer = undefined;
                m.tq_eng.dw = try tfq3.allocDwScratchFor(d, @min(tfq3.dw_rows, chunk_rows), tl.dims, tl.inter, tl.experts, any_fused, &dbufs);
                m.tq_dw_bufs = dbufs;
            }
            const decode_side = tc.dw and tc.dw_side and !all_fused;
            prefill_side = tc.pf_acc and (o.side or decode_side or tc.pf_shared_overlap) and any_fused;
            if (decode_side or prefill_side) {
                m.tq_side = if (tc.pf_shared_overlap and prefill_side)
                    try tfq3.Side.initHighPriority(d)
                else
                    try tfq3.Side.init(d);
                if (decode_side) m.tq_eng.side = m.tq_side;
            }
            if (o.rank == 0 and tc.pf_shared_overlap) {
                std.log.info("tfq3: pf_shared_overlap=true (prefill_side={} high_priority={} min_rows={d})", .{
                    prefill_side,
                    prefill_side,
                    tfq3.shared_overlap_min_rows,
                });
            }
            m.eng.tq = &m.tq_eng;
        }
        if (m.loop_adapter) |*ad| {
            try m.checkLoopLayers(ad);
            if (!ad.is_zero) for (m.w.layers[ad.core_start..], ad.core_start..) |lay, li| {
                if (lay.tfq3) |tl| if (tl.has_fused_shared) continue;
                m.eng.loop_shared[li] = try m.sharedLinears(lay.experts);
            };
        }
        m.ch = try prompt.Chunk.init(&m.eng, &m.arena, chunk_rows, m.request_cap);
        errdefer if (m.kvs) |*x| x.k.unload(); // (registered before the load: nothing between them leaks it)
        if (mode != .off) {
            // TF_DS_KV_SHARD: the fetch kernels, the parts (a trash row a round row), owner-only planes
            if (!cuda.kernels.available) return error.NoKernelImages;
            const sh = try shard.Shard.init(o.rank, o.world, pool, round.max_rows);
            m.kvs = .{ .sh = sh, .mode = mode, .k = try shard_ops.Kernels.load(d, cuda.kernels.dsv41_shard) };
            m.eng.kv = &m.kvs.?;
            m.caches = try prompt.Caches.initShard(&m.eng, &m.arena, pool, m.streams, sh);
            try m.ch.useShard(&m.eng, &m.arena, prompt.prompt_fetch_rows, m.request_cap);
        } else m.caches = try prompt.Caches.init(&m.eng, &m.arena, pool, m.streams);
        m.blas = try cublas.Blas.open(m.stream, m.ch.blas_ws);
        errdefer m.blas.close();
        m.eng.blas = &m.blas;
        if (m.eng.tq != null) m.tq_eng.blas = &m.blas;
        errdefer if (m.tq_side_blas) |*blas| blas.close();
        if (prefill_side) {
            const side = m.tq_side.?;
            // Ordered by the fork/join: the main stream only runs grouped CUDA
            // kernels while the side handle owns the shared 32 MiB workspace.
            m.tq_side_blas = try cublas.Blas.open(side.s, m.ch.blas_ws);
            m.tq_eng.prefill_side = .{
                .side = side,
                .blas = &m.tq_side_blas.?,
                .dense = m.ch.ga,
                .dense_bytes = m.eng.world * chunk_rows * c.hidden * 4,
                .act = m.ch.q,
                .act_bytes = chunk_rows * m.eng.heads() * c.head_dim * 2,
            };
        }
        m.rings = try a.alloc(u64, c.layers);
        m.ring_view = try a.alloc(u64, c.layers);
        for (m.rings) |*r| {
            r.* = try m.arena.take(m.streams * m.eng.ringBytes());
            try d.check(d.api.cuMemsetD8Async(r.*, 0, m.streams * m.eng.ringBytes(), m.stream.handle), "cuMemsetD8Async");
        }
        errdefer if (m.loop_aux) |*mod| mod.unload();
        errdefer if (m.loop_buffers) |*b| b.free();
        if (m.loop_adapter) |*ad| try m.initLoop(ad, o);
        errdefer if (m.eng.recurrent != null) m.loop_state.scratch.deinit();
        m.rd = try round.Round.init(&m.eng, &m.arena, a, m.request_cap);
        if (m.kvs != null) try m.rd.useShard(&m.eng, &m.arena, a);
        if (m.tree_config) |cfg| {
            m.tree_storage = try tree_gpu.Storage.init(&m.eng, &m.arena, tree_kernels.?, &m.caches, m.rings, m.rd.taps, cfg.max_draft, cfg.max_streams, cfg.t3 != null);
        }
        m.amax = try m.arena.take(round.max_rows * 4);
        if (o.graphs and !ag.trace_decode) m.graphs = round.Graphs.init(gpa, o.graph_cap);
        if (o.side) try m.rd.useSide(&m.eng);
        if (o.prefetch) try m.rd.usePrefetch(&m.eng);
        if (o.drafts) {
            m.dpool = try draft.Pool.init(&m.eng, &m.arena, m.streams);
            m.dr = try draft.Drafter.init(&m.eng, &m.arena, sp);
            if (use_markov_q8) {
                const q8_bytes = try m.dr.?.enableMarkovQ8(&m.eng, &m.arena, tree_kernels.?.markov_q8.?);
                if (m.rank == 0) std.log.info("dsv41: MARKOV_Q8 enabled (int8 fused Tensor-Core scorer, {d:.2} MiB/rank)", .{@as(f64, @floatFromInt(q8_bytes)) / (1 << 20)});
            }
            if (m.tree_config != null) if (m.litetree) |lt| {
                try m.dr.?.enableLiteTree(&m.eng, &m.arena, lt.weights.ptr, tree_kernels.?.litetree.?);
                if (m.rank == 0) std.log.info("dsv41: LiteTree-DSpark enabled (457.7 KiB BF16, sha256={s})", .{std.fmt.bytesToHex(lt.sha256[0..8], .lower)});
            };
            if (proposal_kernels) |k| m.dr.?.proposal = try draft.ProposalPass.init(&m.arena, k, m.proposal, m.dr.?.mk.cols);
            if (m.rank == 0 and m.eng.draft_window != 0) {
                const p = &m.dpool.?;
                std.log.info("dsv41: DSpark window={d} ring={d} bytes/rank={d}", .{ m.eng.draft_window, p.ring, p.stages * p.planeBytes() });
            }
            if (o.graphs) {
                m.pgraphs = draft.PassGraphs.init(gpa);
                m.dr.?.graphs = &m.pgraphs.?;
            }
        }
        try m.stream.synchronize();
        try d.check(d.api.cuCtxSynchronize(), "cuCtxSynchronize"); // the setup's legacy-stream copies too

        // whatever the Engram setup below has made goes if the open fails after it (close() only runs for an open model);
        // registered here, not inside the block, so a later failure runs them too
        errdefer if (m.tables) |*t| t.close();
        errdefer if (m.epool) |p| p.deinit(gpa);
        errdefer if (m.aio) |x| x.deinit();
        errdefer if (m.paio) |x| x.deinit();
        errdefer if (m.paio2) |x| x.deinit();
        // Engram on the host: the compressed token map, the multipliers, the tables and 64 readers
        if (o.engram_dir) |edir| {
            const map_text = try std.Io.Dir.cwd().readFileAlloc(io, o.token_map orelse return error.NoTokenMap, a, .limited(1 << 26));
            const map = try std.json.parseFromSliceLeaky([]i32, a, map_text, .{});
            const EngramJson = struct { multipliers: [][]i64 };
            const ej_text = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ o.kit_dir, "engram.json" }), a, .limited(1 << 26));
            const ej = try std.json.parseFromSliceLeaky(EngramJson, a, ej_text, .{ .ignore_unknown_fields = true });
            var mult: [engram.max_layers][engram.max_ngram]i64 = @splat(@splat(0));
            for (ej.multipliers, 0..) |row, l| for (row, 0..) |v, k| {
                mult[l][k] = v;
            };
            m.tables = try engram_io.Tables.open(gpa, io, edir);
            m.epool = try engram_io.Pool.init(gpa, io, 64);
            m.eh = try prompt.EngramHost.init(a, c, engram.Hasher.init(c.*, map, mult), &m.tables.?, m.epool.?, sp.rank, sp.world, chunk_rows);
            m.eh.?.pf_opt = ag.engram_pf_opt;
            if (m.engram_local) |k| {
                m.eh.?.local_gate = k.function;
                m.eh.?.local_gate_bf16 = k.function_bf16;
                m.eh.?.local_gate_f16 = k.function_f16;
            }
            if (o.engram_aio) {
                // a round's reads, 2 x 12 x its rows at most: 1,024 slots for each 16 rows of the round-row setting
                m.aio = try engram_aio.Aio.init(gpa, io, 1024 * ((capacity + 15) / 16));
                m.eh.?.aio = m.aio;
                // a prompt chunk's reads (2 x 12 x 2,048 at most): a ring of 4,096 slots (32 MiB), 1,024 rows a batch
                m.paio = try engram_aio.Aio.init(gpa, io, 4096);
                m.eh.?.paio = m.paio;
            }
            // TF_DS_ENGRAM_LEAD=1, read on each rank (they need not agree): each Engram layer's prompt reads on a ring
            if (engram_lead.enabled(if (std.c.getenv("TF_DS_ENGRAM_LEAD")) |v| std.mem.span(v) else null)) {
                if (m.paio) |ring| {
                    m.paio2 = try engram_aio.Aio.init(gpa, io, 4096);
                    try m.eh.?.useLead(a, chunk_rows, .{ ring, m.paio2.? });
                    std.log.info("engram-lead: on (rank {d}): each Engram layer's prompt rows read a chunk ahead", .{o.rank});
                } else std.log.warn("engram-lead: off (rank {d}): it needs the Engram AIO (TF_DS_ENGRAM_AIO=1; rank 1: --aio 1)", .{o.rank});
            }
        } else if (c.engram_layers.slice().len > 0) return error.NoEngramTables;

        // a vision checkpoint's image routing bias (without it a prompt with images is refused; text runs as ever)
        if (c.vision) {
            const path = o.vision_bias orelse try std.fs.path.join(a, &.{ o.kit_dir, "vision", "gate_bias_vl.safetensors" });
            m.loadVisionBias(path) catch |err| if (o.vision_bias != null or err != error.FileNotFound) return err;
        }

        // A rank-specific replacement can fail even with identical patch bytes.
        // Reuse idle round scratch to report apply/open errors before inference.
        errdefer if (m.eng.wsp_dump) |wd| wd.close();
        if (wsp_patch != null or ag.trace_enabled) {
            const ready = m.setupWsp(wsp_patch, wsp_shape, dump);
            const ok: u64 = if (ready) |_| 1 else |_| 0;
            try prompt.upload(&m.eng, m.rd.pm, &ok, 8);
            try m.comm.allGather(m.rd.pm, m.rd.gm, 1, .u64, m.stream);
            try m.stream.synchronize();
            try ready;
            var results: [4]u64 = undefined;
            try d.check(d.api.cuMemcpyDtoH_v2(&results, m.rd.gm, o.world * 8), "cuMemcpyDtoH(wsp_status)");
            for (results[0..o.world]) |r| if (r != 1) return error.WspPeerSetupFailed;
        }

        m.host_pos = try a.alloc(i64, chunk_rows);
        m.ids64 = try a.alloc(i64, chunk_rows);
        m.vocab = sp.world * (if (m.two) |t| t.hw[0] + t.hw[1] else m.w.head.n); // 2D: both pairs' vocabulary parts
        m.logits = try a.alloc(f32, round.max_rows * m.vocab);
        m.capture = try m.openCapture();
        m.l2 = null;
        if (std.mem.eql(u8, envOf("TF_DS_L2_PERSIST") orelse "0", "1")) {
            m.l2 = ctx.reserveL2(4 << 20);
            if (m.l2) |*reservation| m.eng.s.l2 = &reservation.api;
        }
        if (mode != .off or window != pool) m.notePlan(mode, pl);
        return m;
    }

    fn setupWsp(m: *Model, patch: ?wsp.Patch, shape: wsp.Shape, dump: ?wsp.DumpConfig) !void {
        const a = m.host.allocator();
        if (patch) |p| {
            m.eng.wsp_gains = try p.loopGains(a, if (m.loop_adapter) |*ad| ad else null);
            const st = try p.apply(m.gpa, &m.w, shape, wsp.CudaMem{ .d = m.ctx.d });
            try m.ctx.d.check(m.ctx.d.api.cuCtxSynchronize(), "cuCtxSynchronize(wsp)");
            // Rank identity, spill reuse and draft captures must follow the patched weights.
            m.tq_digest = std.hash.Wyhash.hash(m.tq_digest, std.mem.asBytes(&p.digest));
            std.log.info("wsp: rank {d}, applied={d}, noop={d}, other_rank={d}, wrote={d} B, digest={x:0>16}", .{ m.rank, st.ops_applied, st.ops_skipped_noop, st.ops_skipped_other_rank, st.bytes_written, p.digest });
        }
        if (dump) |cfg| {
            const wd = try a.create(wsp.Dumper);
            wd.* = try wsp.Dumper.open(m.gpa, m.io, cfg, shape.hidden, shape.experts, m.cfg.top_k, shape.layers);
            m.eng.wsp_dump = wd;
            if (cfg.include_expert_out) m.eng.wsp_out = wd;
        }
    }

    fn openCapture(m: *Model) !?*draft.Capture {
        const dir = envOf("TF_DS_MTP_CAPTURE_DIR") orelse return null;
        if (dir.len == 0 or std.mem.eql(u8, dir, "0")) return null;
        const options = try captureOptions(envOf("TF_DS_MTP_CAPTURE_MAX_FRAMES"), envOf("TF_DS_MTP_CAPTURE_BASE")) orelse return null;
        const c = try draft.Capture.open(m, dir, options.limit, options.base);
        c.all_depths = std.mem.eql(u8, envOf("TF_DS_MTP_CAPTURE_ALL_DEPTHS") orelse "0", "1");
        return c;
    }

    /// The environment variable `name` (null when unset).
    fn readTreeConfig() !?tree.Config {
        const master = envOf("TF_DS_TREE_SPEC") orelse return null;
        if (std.mem.eql(u8, master, "0")) return null;
        const cfg = (try tree.Config.parse(
            master,
            envOf("TF_DS_TREE_TAU"),
            envOf("TF_DS_TREE_MAX_DRAFT"),
            envOf("TF_DS_TREE_MAX_BRANCH"),
            envOf("TF_DS_TREE_TEMP_ONLY"),
            envOf("TF_DS_TREE_MAX_STREAMS"),
        )).?;
        const policy = try cfg.withPolicy(envOf("TF_DS_TREE_MVT"), envOf("TF_DS_TREE_MVT_COSTS"), envOf("TF_DS_TREE_MVT_ADAPTIVE"));
        const priced = try policy.withDepth(envOf("TF_DS_TREE_MVT_DEPTH"), .{
            envOf("TF_DS_TREE_MVT_T1_BASE"), envOf("TF_DS_TREE_MVT_T1_DELTA"),
            envOf("TF_DS_TREE_MVT_T2_BASE"), envOf("TF_DS_TREE_MVT_T2_DELTA"),
        });
        const keyed = try priced.withKeyed(envOf("TF_DS_TREE_MVT_KEYED"));
        if (std.mem.eql(u8, envOf("TF_DS_R63B_PROFILE") orelse "0", "1") and
            (keyed.prices == null or keyed.adaptive or keyed.keyed or keyed.max_streams != 4 or
                !keyed.temp_only or envOf("TF_DS_FIX_K") != null)) return error.BadTreeConfig;
        const third = try keyed.withThird(envOf("TF_DS_R63B_TREE3"), envOf("TF_DS_TREE_MVT_T3_BASE"), envOf("TF_DS_TREE_MVT_T3_DELTA"));
        return try third.withHedge(envOf("TF_DS_R66_HEDGE"), envOf("TF_DS_R66_HEDGE_W"));
    }

    fn envOf(name: [:0]const u8) ?[]const u8 {
        return std.mem.span(std.c.getenv(name) orelse return null);
    }

    /// The window this rank was given: `o.window` (rank 0: --context), else TF_DS_WINDOW (0008: the recipe gives it to
    /// every rank, = CONTEXT; never past the pool), else null (agree takes rank 0's). When both are given they must be one
    /// number, so the RoPE tables and the request bound cannot disagree on a rank.
    fn windowOf(o: Options) !?usize {
        return pickWindow(o.window, o.pool, envOf("TF_DS_WINDOW"));
    }
    fn pickWindow(given: ?usize, pool: usize, env: ?[]const u8) !?usize {
        const set = env != null and std.mem.trim(u8, env.?, " \t\r\n").len != 0;
        const from_env: ?usize = if (set) try pool_mod.window(pool, env) else null;
        if (given) |w| {
            if (from_env) |e| if (e != @min(w, pool)) return error.BadWindow;
            return w;
        }
        return from_env;
    }

    /// What every rank serves once agree has compared them.
    const Agreed = struct {
        mode: shard.Mode,
        cache_grid: usize,
        pool: usize,
        window: usize,
        engram_pf_opt: bool,
        engram_async_comm: bool,
        pf_tbo: bool,
        pf_gather_fmt: prompt.GatherFormat,
        idx_split_balanced: bool,
        trace_enabled: bool,
        trace_decode: bool,
    };

    /// Every rank's (mode, pool, window, round rows, prompt window rows, prompt GEMM rows) gathered and compared before any buffer depends on them. A rank
    /// whose shard switch or pool did not parse sends a sentinel (bad_setting) instead of failing before the gather,
    /// then refuses with its own error after it; the other rank sees the sentinel and refuses too (KvShardMismatch),
    /// so neither waits on the other. A rank whose switch, pool or round rows differ from rank 0's refuses
    /// (KvShardMismatch, on both at once), a window given on both must match, and a rank without one takes rank 0's
    /// (the follower lane has no --context). Ranks on different prompt rows refuse too (PromptRowsMismatch): they would
    /// launch different kernels for one chunk and sum wrong partials.
    fn agree(m: *Model, o: Options, want_mode: anyerror!shard.Mode, want_pool: anyerror!usize, want_window: anyerror!?usize, loop_error: ?anyerror, copy_bits: u64, draft_window: anyerror!usize, replay_config: anyerror!LoopReplay, prompt_word: anyerror!u64, local_gate: anyerror!?engram.LocalGate, tree_config: anyerror!?tree.Config, proposal: anyerror!draft.Proposal, hybrid_word: u64, trace_mode: u64) !Agreed {
        // The native leader and follower must run the same 12-word ABI.
        const n: usize = 12;
        const bad_setting: u64 = 0xff;
        const identity: LoopIdentity = .{
            .state = if (loop_error != null) .failed else if (m.loop_adapter != null) .loaded else .absent,
            .digest = m.loop_digest,
        };
        const engram_pf_opt = o.world == 2 and engram_lead.enabled(envOf("TF_DS_ENGRAM_PF_OPT"));
        const pf_tbo = o.world == 2 and engram_lead.enabled(envOf("TF_DS_PF_TBO"));
        const engram_async_comm = o.world == 2 and engram_lead.enabled(envOf("TF_DS_ENGRAM_ASYNC_COMM"));
        const pf_gather_bf16 = o.world == 2 and engram_lead.enabled(envOf("TF_DS_PF_GATHER_BF16"));
        const pf_gather_fp16 = o.world == 2 and engram_lead.enabled(envOf("TF_DS_PF_GATHER_FP16"));
        const idx_split_balanced = o.world == 2 and engram_lead.enabled(envOf("TF_DS_IDX_SPLIT_BALANCED"));
        const bad_idx_split = idx_split_balanced and !prompt.idx_split;
        const base4 = engram.PrefillCommFlags.agreement(engram.PrefillHalf.agreement(o.window_rows, engram_pf_opt), .{
            .engram_async_comm = engram_async_comm,
            .pf_tbo = pf_tbo,
            .pf_gather_bf16 = pf_gather_bf16,
            .pf_gather_fp16 = pf_gather_fp16,
            .idx_split_balanced = idx_split_balanced,
        });
        // Agree even without spill. An invalid rank still takes part in all startup gathers.
        const grid = cacheGrid(envOf("TF_DS_PROMPT_CACHE_GRID"), want_mode catch .off, &m.cfg.ratios);
        const mine = [n]u64{
            (if (bad_idx_split) bad_setting else if (want_mode) |x| @as(u64, @backingInt(x)) else |_| bad_setting) | draft.Proposal.agreement(proposal) | gridWord(grid),
            if (want_pool) |x| x else |_| 0,
            if (want_window) |x| x orelse 0 else |_| bad_setting,
            o.round_rows | (copy_bits << 32) | (@as(u64, draft_window catch 0xffff) << 48),
            // PrefillCommFlags uses bits 33..37. Include WO_A batching before the optional image hash.
            engram.LocalGate.agreement(base4 | (@as(u64, @intFromBool(exl3_prefill.woa4Requested())) << 38), local_gate),
            prompt_word catch std.math.maxInt(u64),
            // Rank 0 advertises tracing above the two loop-state bits. Decode
            // capture and eager NCCL collectives must not mix across TP ranks.
            @backingInt(identity.state) | (trace_mode << 2),
            identity.digest,
            foldDenseAgreement(m.tq_digest, if (m.dense) |dk| dk.agreement else 0), // arm T + optional dense3 V4/cluster agreement (0 when off)
            (if (replay_config) |r| @as(u64, @intFromBool(r.cut)) else |_| @as(u64, 2)) | tree.Config.agreement(tree_config) | hybrid_word,
            m.loop_replay.window,
            m.wsp_digest, // 0 off, maxInt on local load failure
        };
        var dev = try cuda.DeviceBuffer.alloc(m.ctx.d, (1 + o.world) * n * 8);
        defer dev.free();
        try dev.upload(0, std.mem.sliceAsBytes(&mine));
        try m.comm.allGather(dev.ptr, dev.ptr + n * 8, n, .u64, m.stream);
        try m.stream.synchronize();
        var all: [4][n]u64 = undefined;
        if (o.world > all.len) return error.BadWorld;
        try dev.download(n * 8, std.mem.sliceAsBytes(all[0..o.world]));
        // Decide from the same gathered words on both ranks, before any
        // rank-local early return. A parse/load error clears the mode bit.
        // Leave the entire r52 startup exchange untouched when disabled.
        const depth = for (all[0..o.world]) |r| {
            if (r[9] & 0x80 == 0) break false;
        } else true;
        if (depth) {
            const prices = (try tree_config).?.prices.?.agreement();
            try dev.upload(0, std.mem.asBytes(&prices));
            try m.comm.allGather(dev.ptr, dev.ptr + 8, 1, .u64, m.stream);
            try m.stream.synchronize();
            var words: [4]u64 = undefined;
            try dev.download(8, std.mem.sliceAsBytes(words[0..o.world]));
            for (words[0..o.world]) |word| if (word != prices) return error.TreeConfigMismatch;
            // Branch on gathered flags, never local flags. Mixed builds fail word 9.
            for (all[0..o.world]) |r| {
                if (r[9] & tree.tree3_bit == 0) break;
            } else {
                const third: u64 = (try tree_config).?.t3.?.packedWord();
                try dev.upload(0, std.mem.asBytes(&third));
                try m.comm.allGather(dev.ptr, dev.ptr + 8, 1, .u64, m.stream);
                try m.stream.synchronize();
                try dev.download(8, std.mem.sliceAsBytes(words[0..o.world]));
                for (words[0..o.world]) |word| if (word != third) return error.TreeConfigMismatch;
            }
        }
        // Wave r66 Track C Keyed Gumbel Hedge exact f32 weight agreement across ranks.
        for (all[0..o.world]) |r| {
            if (r[9] & tree.hedge_bit == 0) break;
        } else {
            const hedge_w: u64 = @as(u32, @bitCast((try tree_config).?.hedge_weight));
            try dev.upload(0, std.mem.asBytes(&hedge_w));
            try m.comm.allGather(dev.ptr, dev.ptr + 8, 1, .u64, m.stream);
            try m.stream.synchronize();
            var hwords: [4]u64 = undefined;
            try dev.download(8, std.mem.sliceAsBytes(hwords[0..o.world]));
            for (hwords[0..o.world]) |word| if (word != hedge_w) return error.TreeConfigMismatch;
        }
        // Wave r66 Track C Stage 2 LiteTree-DSpark exact 64-bit payload digest agreement across ranks.
        for (all[0..o.world]) |r| {
            if (r[9] & tree.litetree_bit == 0) break;
        } else {
            const lt_dig: u64 = (m.litetree orelse return error.TreeConfigMismatch).digest;
            try dev.upload(0, std.mem.asBytes(&lt_dig));
            try m.comm.allGather(dev.ptr, dev.ptr + 8, 1, .u64, m.stream);
            try m.stream.synchronize();
            var lwords: [4]u64 = undefined;
            try dev.download(8, std.mem.sliceAsBytes(lwords[0..o.world]));
            for (lwords[0..o.world]) |word| if (word != lt_dig) return error.TreeConfigMismatch;
        }
        // this rank's own parse errors first (each rank names what it could not read), then any other rank's
        const mode = try want_mode;
        const cache_grid = try grid;
        const pool = try want_pool;
        const own_window = try want_window;
        if (loop_error) |err| return err;
        const draft_width = try draft_window;
        _ = try tree_config;
        _ = try replay_config;
        _ = try prompt_word;
        if (bad_idx_split) return error.BadIdxSplitConfig;
        for (all[0..o.world]) |r| {
            if (r[5] == std.math.maxInt(u64)) return error.SparseMlaLoadFailed;
            try IndexScore.checkAgreement(mine[5], r[5]);
            if (r[5] != mine[5] and (r[5] | mine[5]) >> 63 != 0) return error.SparseMlaConfigMismatch;
            try checkGridWord(mine[0], r[0]);
            try draft.Proposal.check(mine[0], r[0]);
            try tree.Config.check(mine[9], r[9]);
            if (r[9] != mine[9] or r[10] != mine[10]) return error.LoopReplayMismatch;
            if (r[3] >> 48 == 0xffff) return error.BadDraftWindow;
            if (r[3] >> 48 != draft_width) return error.DraftWindowMismatch;
            if ((r[3] >> 32) & 0xffff == 0xffff) return error.BadCopyConfig;
            if ((r[3] >> 32) & 0xffff != copy_bits) return error.CopyConfigMismatch;
            if (r[0] & 0xff == bad_setting or r[1] == 0 or r[2] == bad_setting) return error.KvShardMismatch;
            if (r[0] != all[0][0] or r[1] != all[0][1] or r[3] != all[0][3]) return error.KvShardMismatch;
            try engram.LocalGate.checkAgreement(mine[4], r[4]);
            try engram.PrefillCommFlags.checkAgreement(mine[4], r[4]);
            try engram.PrefillHalf.checkAgreement(mine[4], r[4]);
            if (r[4] != all[0][4] or r[5] != all[0][5]) return error.PromptRowsMismatch;
            try wsp.checkDigest(m.wsp_digest, r[11]);
            try identity.agree(.{ .state = @fromBackingInt(r[6] & 3), .digest = r[7] });
            if (r[8] != all[0][8]) return error.Tfq3Mismatch;
            if (r[2] != 0 and all[0][2] != 0 and r[2] != all[0][2]) return error.KvShardMismatch;
        }
        if (pf_gather_bf16 and pf_gather_fp16) return error.BadPrefillGatherConfig;
        const window = if (own_window) |w| w else if (all[0][2] != 0) all[0][2] else pool;
        return .{
            .mode = mode,
            .cache_grid = cache_grid,
            .pool = pool,
            .window = window,
            .engram_pf_opt = engram_pf_opt,
            .engram_async_comm = engram_async_comm,
            .pf_tbo = pf_tbo,
            .pf_gather_fmt = if (pf_gather_fp16) .f16_s16 else if (pf_gather_bf16) .bf16 else .f32,
            .idx_split_balanced = idx_split_balanced,
            .trace_enabled = (all[0][6] >> 2) != 0,
            .trace_decode = (all[0][6] >> 2) == 2,
        };
    }

    /// The start-up's note of what it serves when the pool is not the window or the shard is on: the pool, its parts,
    /// the single-conversation limit (below the window asked: said so, with the numbers), the compressed planes'
    /// bytes a rank (calculated: rows by the formula; the arena's figure is the measured one).
    fn notePlan(m: *const Model, mode: shard.Mode, pl: shard.Plan) void {
        var buf: [16]shard.Source = undefined;
        const src = m.kvSources(&buf);
        const sharded = mode != .off;
        const trash: usize = if (m.kvs) |k| k.sh.trash else 0;
        const planes = shard.poolBytes(src, pl.pool, m.world, sharded, trash);
        const flat = shard.poolBytes(src, pl.pool, m.world, false, 0);
        std.log.info("dsv41: pool {d} positions, {s} {d} a part; a conversation may use up to {d} tokens{s}; compressed planes {d} MiB a rank ({d} MiB replicated); arena {d} MiB used", .{
            pl.pool, @tagName(mode), pl.part, pl.window, if (pl.shrunk) " (less than the window asked: a part holds no more)" else "", planes >> 20, flat >> 20, m.arena.used >> 20,
        });
    }

    /// Every kv-source layer's packed row bytes (shard.Source: the capacity arithmetic's and the carry cost's), the
    /// first `buf.len` of them.
    pub fn kvSources(m: *const Model, buf: *[16]shard.Source) []shard.Source {
        var ns: usize = 0;
        const c = m.eng.c;
        for (m.w.layers) |lay| {
            if (lay.comp_wkv == null or ns == buf.len) continue;
            buf[ns] = .{ .ratio = lay.ratio, .comp_row = c.head_dim / 2 + c.head_dim / 16, .idx_row = if (lay.idx_wk != null) c.index_head_dim / 2 + c.index_head_dim / 32 else 0 };
            ns += 1;
        }
        return buf[0..ns];
    }

    fn checkLoopLayers(m: *const Model, ad: *const loop.Adapter) !void {
        const c = &m.cfg;
        if (ad.core_start <= c.layers / 2 or ad.core_start >= ad.core_end or ad.core_end >= c.layers or c.layers != 40 or
            c.hc != 4 or c.hidden != 5120 or c.candidate_source >= ad.core_start) return error.BadLoopLayers;
        for (m.w.layers[ad.core_start..]) |lay| {
            if (lay.engram_wkv != null or lay.comp_wkv != null) return error.BadLoopLayers;
        }
    }

    fn initLoop(m: *Model, ad: *loop.Adapter, o: Options) !void {
        const c = &m.cfg;
        const max_depth = 4;
        const width = ad.core_end - ad.core_start;
        m.extra_rings = try m.host.allocator().alloc(u64, (max_depth - 1) * width);
        const bank_bytes = m.streams * m.eng.ringBytes();
        const rings_bytes = bank_bytes * m.extra_rings.len;
        const pre_bytes = chunk_rows * c.hc * 4;
        const idx_bytes = if (m.w.layers[ad.core_start].idx_wq_b == null) chunk_rows * c.index_topk * 8 else 0;
        // A dedicated allocation keeps the rings from triggering a 256 MiB arena growth.
        m.loop_buffers = try cuda.DeviceBuffer.alloc(m.ctx.d, rings_bytes + pre_bytes + idx_bytes);
        const bank = m.loop_buffers.?.ptr;
        for (m.extra_rings, 0..) |*ptr, j| ptr.* = bank + j * bank_bytes;
        try prompt.fill(&m.eng, bank, 0, rings_bytes);
        const state_bytes = chunk_rows * c.hc * c.hidden * 2;
        // Engram activations are dead after the prelude. Reuse its rank gather for the anchor
        // and CD reference if the two live states fit. Decode and prefill share the model stream.
        var workspace: u64 = 0;
        for (m.w.layers[0..ad.core_start]) |lay| if (lay.engram_wkv) |ew| {
            if (@as(usize, ew.n) * m.world * 4 >= 2 * c.hc * c.hidden * 2) workspace = m.ch.ekg;
            break;
        };
        if (workspace == 0) workspace = try m.arena.take(2 * state_bytes);
        if ((c.layers - ad.core_end) * m.eng.ringBytes() > state_bytes) return error.BadLoopLayers;
        m.loop_state = .{
            .adapter = ad,
            .rings = .{ .first = ad.core_start, .end = ad.core_end, .extra = m.extra_rings },
            .anchor = workspace,
            .cd_ref = workspace + state_bytes,
            .anchor_pre = bank + rings_bytes,
            .topk = if (idx_bytes != 0) bank + rings_bytes + pre_bytes else 0,
            .max_depth = max_depth,
            .epilogue = if (ad.is_zero) undefined else try m.loopEpilogue(o),
            .scratch = try loop.Scratch.init(m.ctx.d, chunk_rows),
        };
        m.eng.recurrent = &m.loop_state;
    }

    /// Expert trellises are K-major. The standalone EXL3 linear reads eight-column strips.
    /// Keep a second layout for the one shared expert so ordinary fused passes retain their weights.
    fn sharedLinears(m: *Model, ex: weights.Experts) ![3]weights.Linear {
        if (ex.count == 0 or ex.dims != 5120 or ex.width != 1152 or ex.down_n != ex.dims or ex.down_k != ex.width) return error.BadLoopExperts;
        var mats: [3]weights.Linear = undefined;
        const idx: usize = ex.count - 1;
        const trellises = [_][2]u64{ ex.shared_gate, ex.shared_up, ex.shared_down };
        const suhs = [_]u64{ ex.suh_g, ex.suh_u, ex.suh_d };
        const svhs = [_]u64{ ex.svh_g, ex.svh_u, ex.svh_d };
        for (&mats, trellises, suhs, svhs, 0..) |*mat, tr, suh, svh, j| {
            const k: usize = if (j < 2) ex.dims else ex.width;
            const n: usize = if (j < 2) ex.width else ex.dims;
            const k2 = try std.math.divExact(usize, tr[1] * 16, k * n);
            if (k2 < 2 or k2 > 16) return error.BadLoopExperts;
            const raw = try m.gpa.alloc(u8, tr[1]);
            defer m.gpa.free(raw);
            const strips = try m.gpa.alloc(u8, tr[1]);
            defer m.gpa.free(strips);
            const d = m.ctx.d;
            try d.check(d.api.cuMemcpyDtoH_v2(raw.ptr, tr[0], raw.len), "read shared trellis");
            weights.strips(raw, strips, k / 16, n / 16, k2 * 16);
            const ptr = try m.arena.take(strips.len);
            try d.check(d.api.cuMemcpyHtoD_v2(ptr, strips.ptr, strips.len), "upload shared strips");
            mat.* = .{ .words = ptr, .k2 = @intCast(k2), .suh = suh + idx * k * 2, .svh = svh + idx * n * 2, .k = @intCast(k), .n = @intCast(n) };
        }
        return mats;
    }

    fn loopEpilogue(m: *Model, o: Options) !tfq3.LoopEpilogue {
        if (m.tq_k) |k| return tfq3.LoopEpilogue.init(k.module);
        const a = m.host.allocator();
        const path = envOf(tfq3.env_fatbin) orelse try std.fs.path.join(a, &.{ o.kit_dir, "cubins", tfq3.image_name });
        const bytes = try std.Io.Dir.cwd().readFileAllocOptions(m.io, path, m.gpa, .limited(1 << 28), .@"16", null);
        defer m.gpa.free(bytes);
        m.loop_aux = try cuda.Module.load(m.ctx.d, bytes);
        return tfq3.LoopEpilogue.init(m.loop_aux.?);
    }

    fn checkLoop(m: *const Model, p: LoopRunParams) !LoopRunParams {
        if (p.depth < 1 or p.depth > 4 or !std.math.isFinite(p.cd_omega) or p.cd_omega < 0 or p.cd_omega > 1 or !std.math.isFinite(p.cd_margin) or p.cd_margin < 0 or p.cd_margin > 1) return error.BadLoopParams;
        const ad = m.loop_adapter orelse return if (p.active()) error.NoLoopAdapter else .{};
        if (!p.active() and !ad.control) return .{};
        // Identical passes have identical logits. Bypass arithmetic (including rounding) under ZERO.
        if (ad.is_zero and p.logitCd()) return .{ .depth = p.depth };
        return p.canonical();
    }

    pub fn close(m: *Model) void {
        if (m.eng.wsp_dump) |wd| wd.close();
        if (m.capture) |c| c.file.close(m.io);
        m.joinAhead();
        m.stream.synchronize() catch {};
        if (m.l2) |l2| l2.release();
        if (m.pf_tbo) |*side| {
            side.s.synchronize() catch {};
            side.deinit();
        }
        if (m.tree_module) |*module| module.unload();
        if (m.litetree) |*lt| lt.deinit();
        if (m.img_buf) |*b| b.free();
        m.spans.deinit(m.gpa);
        if (m.graphs) |*g| g.deinit();
        if (m.pgraphs) |*g| g.deinit();
        if (m.timer) |t| {
            t.deinit();
            m.gpa.destroy(t);
        }
        if (m.ptimer) |t| {
            t.deinit();
            m.gpa.destroy(t);
        }
        m.rd.dropSide(&m.eng);
        m.rd.dropPrefetch();
        m.rd.dropShard();
        if (m.aio) |x| x.deinit();
        if (m.paio) |x| x.deinit();
        if (m.paio2) |x| x.deinit();
        if (m.epool) |p| p.deinit(m.gpa);
        if (m.tables) |*t| t.close();
        if (m.rdma_rings) |*r| r.close(m.gpa);
        if (m.tq_side_blas) |*blas| blas.close();
        m.blas.close();
        if (m.kvs) |*x| x.k.unload();
        if (m.eng.recurrent != null) m.loop_state.scratch.deinit();
        if (m.loop_aux) |*mod| mod.unload();
        if (m.loop_buffers) |*b| b.free();
        if (m.loop_adapter) |*ad| ad.deinit();
        m.arena.deinit();
        if (m.tq_bufs) |*bs| for (bs) |*b| b.free();
        if (m.tq_fp8_bufs) |*bs| for (bs) |*b| b.free();
        if (m.tq_dw_bufs) |*bs| for (bs) |*b| b.free();
        if (m.tq_side) |*x| x.deinit();
        if (m.engram_async) |*ea| ea.deinit();
        if (m.tq_fp8_tables) |*b| b.free();
        if (m.tq_tables) |*b| b.free();
        if (m.tq_k) |*k| k.unload();
        m.rope_buf.free();
        m.ex.unload();
        m.ops.unload();
        if (m.router) |*r| r.module.unload();
        m.exk.unload();
        m.lg.unload();
        if (m.dense) |*dk| dk.module.unload();
        if (m.mhc_dec) |*k| k.module.unload();
        if (m.mhc_pf) |*k| k.module.unload();
        if (m.engram_local) |*k| k.module.unload();
        if (m.index_score) |*k| k.module.unload();
        if (m.sparse_mla) |*k| k.module.unload();
        m.pf.unload();
        m.set.deinit();
        if (m.ring) |r| {
            r.stop();
            r.destroy(m.gpa);
        }
        if (m.rdma_mod) |*x| x.unload();
        m.comm.deinit();
        m.fan.close();
        m.w.deinit();
        m.cache_file.close(m.io);
        m.ix.deinit();
        m.cache_dir.close(m.io);
        m.stream.deinit();
        m.host.deinit();
        m.gpa.destroy(m);
    }

    /// TP2's RDMA ring for the decode gathers: created on both ranks, the queue-pair infos exchanged over NCCL,
    /// connected, and started once both are (an all-gather as the barrier).
    pub fn openRing(gpa: std.mem.Allocator, d: *const cuda.Driver, k: rdma.Kernels, devices: []const []const u8, rank: u32, comm: *const comm_mod.Comm, stream: cuda.Stream) !*rdma.Ring {
        if (comm.world != 2) return error.NotTwoRanks;
        const r = try rdma.Ring.create(gpa, d, k, devices, rank, 2, .{ .max_bytes = ring_bytes, .gid_index = try rdma_env.servedGidIndex(), .ack_timeout = try rdma_env.servedAckTimeout(), .cpu = rdma_env.proxyCpus()[0] });
        errdefer r.destroy(gpa);
        const per = @sizeOf(rdma.Info);
        const mine = [2]rdma.Info{ r.info(0), r.info(1) };
        var dev = try cuda.DeviceBuffer.alloc(d, 3 * 2 * per);
        defer dev.free();
        try dev.upload(0, std.mem.sliceAsBytes(&mine));
        try comm.allGather(dev.ptr, dev.ptr + 2 * per, 2 * per, .u8, stream);
        try stream.synchronize();
        var all: [2][2]rdma.Info = undefined;
        try dev.download(2 * per, std.mem.sliceAsBytes(&all));
        try r.connect(&.{ all[0][rank], all[1][rank] });
        // every queue pair ready on both ranks before either sends
        try comm.allGather(dev.ptr, dev.ptr + 2 * per, 1, .u8, stream);
        try stream.synchronize();
        try r.start();
        return r;
    }

    fn optionalImage(a: std.mem.Allocator, io: std.Io, kit: []const u8, env: [:0]const u8, name: []const u8) ![]const u8 {
        if (envOf(env)) |p| return std.Io.Dir.cwd().readFileAllocOptions(io, p, a, .limited(1 << 26), .@"16", null);
        return readKit(a, io, kit, name);
    }

    fn loadEngramGate(a: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, o: Options, pf_gather_fmt: prompt.GatherFormat) !?engram.LocalGate {
        if (o.world != 2 or !engram_lead.enabled(envOf("TF_DS_ENGRAM_LOCAL_OPT"))) return null;
        const image = try optionalImage(a, io, o.kit_dir, "TF_DS_ENGRAM_FATBIN", "dsv41_engram_pf.fatbin");
        var gate = try engram.LocalGate.load(d, image);
        errdefer gate.module.unload();
        switch (pf_gather_fmt) {
            .f32 => {},
            .bf16 => if (gate.function_bf16 == null) return error.MissingKernel,
            .f16_s16 => if (gate.function_f16 == null) return error.MissingKernel,
        }
        return gate;
    }

    fn loadIndexScore(a: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, o: Options) !?IndexScore {
        const native = try dense3.flag(envOf("TF_DS_INDEX_SCORE_CUDA"));
        const r8 = try dense3.flag(envOf("TF_DS_INDEX_SCORE_R8"));
        if (!native and !r8) return null;
        const image = if (r8)
            try optionalImage(a, io, o.kit_dir, "TF_DS_INDEX_SCORE_R8_FATBIN", "dsv41_index_score_r8.fatbin")
        else
            try optionalImage(a, io, o.kit_dir, "TF_DS_INDEX_SCORE_FATBIN", "dsv41_index_score.fatbin");
        return try IndexScore.load(d, image, .{ .legacy = native, .r8 = r8 });
    }

    fn loadSparseMla(a: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, o: Options) !?SparseMla {
        if (!try dense3.flag(envOf("TF_DS_SPARSE_MLA_PF_CUDA"))) return null;
        const image = try optionalImage(a, io, o.kit_dir, "TF_DS_SPARSE_MLA_FATBIN", "dsv41_sparse_mla_pf.fatbin");
        return try SparseMla.load(d, image, o.gemm_rows);
    }

    fn loadMhc(a: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, kit: []const u8, kind: mhc.Kind, env: [:0]const u8, name: []const u8) !mhc.Kernels {
        const image = try optionalImage(a, io, kit, env, name);
        return mhc.Kernels.load(d, image, kind);
    }

    fn readKit(a: std.mem.Allocator, io: std.Io, kit: []const u8, name: []const u8) ![]const u8 {
        return std.Io.Dir.cwd().readFileAllocOptions(io, try std.fs.path.join(a, &.{ kit, "cubins", name }), a, .limited(1 << 28), .@"16", null);
    }

    /// The link to the other rank (rank 0's to rank 1, rank 1's to rank 0).
    pub fn peer(m: *const Model) link.Link {
        return m.fan.links[0].?;
    }

    /// Rank 0's links to its followers: rank 1's, or ranks 1-3's on the four-node split.
    pub fn followers(m: *const Model) []const ?link.Link {
        return m.fan.links[0 .. m.world - 1];
    }

    pub fn drafting(m: *const Model) bool {
        return m.dr != null;
    }

    // -- the primitives (both ranks, in the same order) ----------------------------------------------------------

    /// A stream's prompt is about to fill pool slot `slot`, its compressed rows in its extent from position `base`.
    /// Wait for the next chunk's Engram read-ahead, if one runs (before the prompt it reads changes or goes).
    pub fn joinAhead(m: *Model) void {
        if (m.ahead) |th| th.join();
        m.ahead = null;
        m.lead.joinAll(); // (TF_DS_ENGRAM_LEAD's readers)
    }

    /// A kept prompt state's own bytes (the prompt cache's snapshots; the compressed plane stays in the stream's
    /// extent): one slot's window ring of every layer and positional stores of every ratio-2 layer.
    pub fn snapBytes(m: *const Model) usize {
        const pb = prompt.raw_rows * m.eng.c.head_dim * 4;
        var n: usize = (m.rings.len + m.extra_rings.len) * m.eng.ringBytes();
        for (m.caches.raw_kv[0..m.eng.c.layers], m.caches.raw_score[0..m.eng.c.layers]) |k, sc| {
            if (k != 0) n += pb;
            if (sc != 0) n += pb;
        }
        return n;
    }

    /// Slot `slot`'s own state into `buf` (save: true) or back from it, in the stream's order (no wait): with the
    /// extent's compressed rows, the state a prompt pass stands in at a chunk end.
    pub fn snapCopy(m: *Model, slot: usize, buf: u64, save: bool) !void {
        const rb = m.eng.ringBytes();
        const pb = prompt.raw_rows * m.eng.c.head_dim * 4;
        var at = buf;
        for (m.rings) |r| {
            try m.copyState(r + slot * rb, at, rb, save);
            at += rb;
        }
        for (m.caches.raw_kv[0..m.eng.c.layers], m.caches.raw_score[0..m.eng.c.layers]) |k, sc| {
            for ([_]u64{ k, sc }) |live| if (live != 0) {
                try m.copyState(live + slot * pb, at, pb, save);
                at += pb;
            };
        }
        for (m.extra_rings) |r| {
            try m.copyState(r + slot * rb, at, rb, save);
            at += rb;
        }
    }

    /// This rank's RDMA rings (TP2's decode gathers, or world 4's three), into `buf`: what a broken pair's abort stops.
    pub fn rdmaRings(m: *Model, buf: *[3]*rdma.Ring) []const *rdma.Ring {
        var n: usize = 0;
        if (m.ring) |r| {
            buf[n] = r;
            n += 1;
        }
        if (m.rdma_rings) |rs| for ([_]*rdma.Ring{ rs.all4, rs.col, rs.pair }) |r| {
            if (n == buf.len) break;
            buf[n] = r;
            n += 1;
        };
        return buf[0..n];
    }

    /// A ring that failed (its proxy saw a dead peer, or an abort): a round replayed from a graph does not ask the
    /// ring, its collect kernel just gave up on the abort word, so the round's rows are not the model's. Rounds check
    /// this after reading their tokens back (error.RingFailed: rank pair broken).
    pub fn ringFailed(m: *Model) bool {
        var buf: [3]*rdma.Ring = undefined;
        for (m.rdmaRings(&buf)) |r| if (r.failure() != null) return true;
        return false;
    }

    /// The compressed rows of positions [0, at) of the extent at `from` copied into the extent at `to` (a kept prompt
    /// resumed in another extent while a live stream holds its own), in the stream's order: every kv-source layer's
    /// codes and scales and its index keys, the rows view() places at those positions.
    /// TF_DS_KV_SHARD: the extents lie in one part each (else CrossesPart, nothing copied); the index keys copy on
    /// every rank as replicated, the compressed rows by shard.Shard.extentMove: within a part its owner copies them
    /// (the other rank holds none), across parts (a carry) the source's owner sends them straight from its plane and the
    /// destination's owner receives them into its own, both ranks in this same order (lanes.zig runs copyExtent on
    /// every rank in its frame order). Replicated planes also support shifts over their own source.
    ///
    /// Every refusal comes first (checkExtent: the pool's bounds, the parts, every source's ratio, sharded overlap),
    /// so a refused copy enqueues nothing: never a partial copy that leaves some layers' rows moved and others not.
    /// With every argument valid the copies are the same, in the same order, as before the check moved up front.
    pub fn copyExtent(m: *Model, from: usize, to: usize, at: usize) !void {
        return m.copyExtentPinned(from, to, at, null);
    }

    /// copyExtent whose source rows must still be the ones `pin` recorded (its generation stamp, spill_state's
    /// Generations): a source rewritten since then (a placement staled it, a stream wrote over it) is refused with
    /// error.StaleExtent before anything is enqueued, so a late copy never attaches old bytes to a reused extent.
    pub fn copyExtentPinned(m: *Model, from: usize, to: usize, at: usize, pin: ?ExtentPin) !void {
        const mv = try m.checkExtentPinned(from, to, at, pin);
        const c = m.eng.c;
        const cs = &m.caches;
        var spans: [2 * max_extent_sources]comm_mod.Span = undefined;
        var ns: usize = 0;
        for (m.eng.w.layers, 0..) |lay, i| {
            if (lay.comp_wkv == null) continue;
            const r: usize = lay.ratio;
            std.debug.assert(from % r == 0 and to % r == 0 and at % r == 0 and ns + 2 <= spans.len); // (checkExtent)
            const n = at / r;
            const cb = c.head_dim / 2;
            const sb = c.head_dim / 16;
            if (mv) |x| switch (x) {
                .none => {},
                .local => |l| {
                    try m.copySpan(cs.comp_codes[i], l.from / r, l.to / r, n, cb);
                    try m.copySpan(cs.comp_scales[i], l.from / r, l.to / r, n, sb);
                },
                .send => |t| {
                    spans[ns] = .{ .ptr = cs.comp_codes[i] + t.from / r * cb, .bytes = n * cb };
                    spans[ns + 1] = .{ .ptr = cs.comp_scales[i] + t.from / r * sb, .bytes = n * sb };
                    ns += 2;
                },
                .recv => |t| {
                    spans[ns] = .{ .ptr = cs.comp_codes[i] + t.to / r * cb, .bytes = n * cb };
                    spans[ns + 1] = .{ .ptr = cs.comp_scales[i] + t.to / r * sb, .bytes = n * sb };
                    ns += 2;
                },
            } else {
                try m.copySpan(cs.comp_codes[i], from / r, to / r, n, cb);
                try m.copySpan(cs.comp_scales[i], from / r, to / r, n, sb);
            }
            if (lay.idx_wk != null) {
                try m.copySpan(cs.idx_codes[i], from / r, to / r, n, c.index_head_dim / 2);
                try m.copySpan(cs.idx_scales[i], from / r, to / r, n, c.index_head_dim / 32);
            }
        }
        // a carry or a live move across parts (kv_lanes.zig runs parts.zig's ops in frame order on every rank, rank 0
        // decides the transfer's ok and every rank finishes with it; the generation is published at finish)
        const x = mv orelse return;
        var bytes: usize = 0;
        for (spans[0..ns]) |sp| bytes += sp.bytes;
        switch (x) {
            .send => |t| try m.comm.sendSpans(spans[0..ns], t.peer, m.stream),
            .recv => |t| try m.comm.recvSpans(spans[0..ns], t.peer, m.stream),
            else => return,
        }
        if (m.kvs) |*k| {
            k.stats.carries += 1;
            k.stats.carry_bytes += bytes;
        }
    }

    /// copyExtent's refusals with nothing enqueued: the extents' parts (shard.Shard.extentMove: CrossesPart) and every
    /// kv source's ratio (BadView). Deterministic: every rank refuses the same arguments alike under the agreed
    /// layout (kv_lanes.zig checks before any rank enqueues its side, so a refused carry leaves no NCCL half waiting).
    pub fn checkExtent(m: *const Model, from: usize, to: usize, at: usize) !void {
        _ = try m.checkExtentPinned(from, to, at, null);
    }

    /// The kv-source layers a copyExtent carries at most (its span list: codes and scales of each).
    pub const max_extent_sources = 64;

    /// A copyExtent source's generation, recorded when its rows were the caller's (Generations.pin over
    /// [from, from + at)): copyExtentPinned refuses the copy when they changed since.
    pub const ExtentPin = struct { gens: *const spill.Generations, src: spill.ExtentRef };

    /// checkExtent with an optional source pin; the compressed rows' move on this rank (null: replicated).
    fn checkExtentPinned(m: *const Model, from: usize, to: usize, at: usize, pin: ?ExtentPin) !?shard.Move {
        var ratios: [16]usize = undefined;
        var nr: usize = 0;
        var sources: usize = 0;
        for (m.eng.w.layers) |lay| {
            if (lay.comp_wkv == null) continue;
            sources += 1;
            if (sources > max_extent_sources) return error.BadView; // (copyExtent's spans: two a source)
            const r: usize = lay.ratio;
            if (std.mem.indexOfScalar(usize, ratios[0..nr], r) != null) continue;
            if (nr == ratios.len) return error.BadView;
            ratios[nr] = r;
            nr += 1;
        }
        return extentRefusal(m.caches.cap, ratios[0..nr], m.caches.shard, from, to, at, pin);
    }

    /// copyExtent's refusals as plain data (host-testable): the extents [from, from + at) and [to, to + at) inside the
    /// pool's `cap` positions (ExtentOutOfPool), in one part each (shard.Shard.extentMove: CrossesPart), on every
    /// source's ratio (BadView), disjoint in sharded mode (ExtentsOverlap), and the source still at its
    /// pin's generation (StaleExtent). Returns the
    /// compressed rows' move on this rank (sharded), else null.
    pub fn extentRefusal(cap: usize, ratios: []const usize, sh: ?shard.Shard, from: usize, to: usize, at: usize, pin: ?ExtentPin) !?shard.Move {
        if (from > cap or to > cap or at > cap - from or at > cap - to) return error.ExtentOutOfPool;
        const mv: ?shard.Move = if (sh) |x| try x.extentMove(from, to, at) else null;
        for (ratios) |r| if (r == 0 or from % r != 0 or to % r != 0 or at % r != 0) return error.BadView;
        if (sh != null and from != to and from < to + at and to < from + at) return error.ExtentsOverlap;
        if (pin) |p| {
            if (p.src.lo > from or p.src.hi < from + at or !p.gens.current(p.src)) return error.StaleExtent;
        }
        return mv;
    }

    /// Rows [from, from + n) of `plane` (rows of `row` bytes; a sharded plane's rows of this rank's part) to rows
    /// [to, to + n), in the stream's order.
    fn copySpan(m: *Model, plane: u64, from: usize, to: usize, n: usize, row: usize) !void {
        if (n == 0 or from == to) return;
        if (to + n <= from or from + n <= to) return m.copyRows(plane, from, to, n, row);
        // CUDA requires disjoint operands in each call. The same stream consumes
        // the source rows before a later chunk can overwrite them.
        if (to < from) {
            var off: usize = 0;
            while (off < n) {
                const chunk = @min(n - off, from - to);
                try m.copyRows(plane, from + off, to + off, chunk, row);
                off += chunk;
            }
        } else {
            var rem = n;
            while (rem > 0) {
                const chunk = @min(rem, to - from);
                rem -= chunk;
                try m.copyRows(plane, from + rem, to + rem, chunk, row);
            }
        }
    }

    fn copyRows(m: *Model, plane: u64, from: usize, to: usize, n: usize, row: usize) !void {
        const d = m.ctx.d;
        try d.check(d.api.cuMemcpyDtoDAsync_v2(plane + to * row, plane + from * row, n * row, m.stream.handle), "cuMemcpyDtoDAsync");
    }

    fn copyState(m: *Model, live: u64, kept: u64, bytes: usize, save: bool) !void {
        const d = m.ctx.d;
        const dst = if (save) kept else live;
        const src = if (save) live else kept;
        try d.check(d.api.cuMemcpyDtoDAsync_v2(dst, src, bytes, m.stream.handle), "cuMemcpyDtoDAsync");
    }

    // -- spill v2's checkpoint state (port of wojo's GLM 0110, PR #124: spill_state.zig) ------------------------------
    // A kept point's state on this rank as the spill tier stores it: the descriptor derived from the loaded weights and
    // the live allocation, and the planes' addresses and copies for spill.Packer. Nothing here runs unless the tier
    // calls it (round 2's lanes wiring); the served path is unchanged.

    pub const spill = @import("spill_state.zig");

    comptime {
        std.debug.assert(draft.max_streams <= spill.max_slots);
    }

    /// This rank's state planes as spill.Packer reads and writes them: their device addresses (the whole pool's
    /// compressed planes, a slot's rings and raw stores) and copies in the model's stream's order.
    pub const SpillDev = struct {
        m: *Model,

        pub const Event = cuda.Event;

        /// Row 0 of a block plane over the whole pool (the extent at base b starts b / ratio rows in, as view() puts it);
        /// TF_DS_KV_SHARD: an owner-only plane's is row 0 of this rank's part (spill_state's rowAddr adds the local row).
        pub fn blockPlane(dv: SpillDev, p: spill.Plane) u64 {
            const cs = &dv.m.caches;
            return switch (p.kind) {
                .comp_codes => cs.comp_codes[p.layer],
                .comp_scales => cs.comp_scales[p.layer],
                .idx_codes => cs.idx_codes[p.layer],
                .idx_scales => cs.idx_scales[p.layer],
                .ring, .raw_kv, .raw_score => 0,
            };
        }

        /// Slot `slot`'s rows of a small plane (snapCopy's addresses).
        pub fn slotPlane(dv: SpillDev, p: spill.Plane, slot: usize) u64 {
            const m = dv.m;
            const base: u64 = switch (p.kind) {
                .ring => if (p.layer < m.rings.len) m.rings[p.layer] else m.extra_rings[p.layer - m.rings.len],
                .raw_kv => m.caches.raw_kv[p.layer],
                .raw_score => m.caches.raw_score[p.layer],
                .comp_codes, .comp_scales, .idx_codes, .idx_scales => 0,
            };
            return if (base == 0) 0 else base + slot * p.slotBytes();
        }

        pub fn capacity(dv: SpillDev) usize {
            return dv.m.caches.cap;
        }

        pub fn slots(dv: SpillDev) usize {
            return dv.m.streams;
        }

        pub fn d2h(dv: SpillDev, dst: []u8, src: u64) !void {
            const d = dv.m.ctx.d;
            try d.check(d.api.cuMemcpyDtoHAsync_v2(dst.ptr, src, dst.len, dv.m.stream.handle), "cuMemcpyDtoHAsync");
        }

        pub fn h2d(dv: SpillDev, dst: u64, src: []const u8) !void {
            const d = dv.m.ctx.d;
            try d.check(d.api.cuMemcpyHtoDAsync_v2(dst, src.ptr, src.len, dv.m.stream.handle), "cuMemcpyHtoDAsync");
        }

        pub fn fill(dv: SpillDev, dst: u64, value: u8, bytes: usize) !void {
            const d = dv.m.ctx.d;
            try d.check(d.api.cuMemsetD8Async(dst, value, bytes, dv.m.stream.handle), "cuMemsetD8Async");
        }

        pub fn record(dv: SpillDev, ev: cuda.Event) !void {
            try ev.record(dv.m.stream);
        }

        /// Whether the copies before `ev` completed (spill_tier polls it; a device error reads as done, and the next
        /// copy on the stream reports it).
        pub fn done(_: SpillDev, ev: cuda.Event) bool {
            return ev.done() catch true;
        }

        /// The copies before `ev` completed (a cancel, a drop, a shutdown: bounded by what was enqueued).
        pub fn wait(_: SpillDev, ev: cuda.Event) void {
            ev.synchronize() catch {};
        }
    };

    /// The spill state descriptor of this rank, derived from the loaded layers (Caches.init's reading of them) and
    /// checked against the live allocation: snapCopy's bytes, a ring per layer, every plane present. TF_DS_KV_SHARD:
    /// owner_sharded, cut into the shard's parts (its codes and scales owner-only, at their part-local rows).
    pub fn spillLayout(m: *const Model) !spill.StateLayout {
        const layers = m.eng.w.layers;
        if (layers.len > spill.max_layers) return error.SpillLayoutMismatch;
        var shapes: [spill.max_layers]spill.LayerShape = undefined;
        for (layers, shapes[0..layers.len]) |lay, *s| {
            const kv = lay.comp_wkv != null;
            s.* = .{ .ratio = if (kv) lay.ratio else 0, .kv = kv, .idx = kv and lay.idx_wk != null, .raw = kv and lay.ratio > 1 };
        }
        const sh = m.caches.shard;
        const raw = try spill.StateLayout.init(shapes[0..layers.len], spill.Geometry.of(m.eng.c, m.cache_grid, m.eng.swa_extra, prompt.raw_rows), if (sh != null) .owner_sharded else .replicated);
        var l = if (sh) |x| try raw.withParts(x.part) else raw;
        for (0..m.extra_rings.len) |j| {
            const i = l.n_block + l.n_small;
            if (i == l.planes.len) return error.SpillLayoutMismatch;
            var plane = l.smallPlanes()[0];
            plane.layer = @intCast(layers.len + j);
            l.planes[i] = plane;
            l.offsets[i] = l.small_bytes;
            l.small_bytes += plane.slotBytes();
            l.n_small += 1;
        }
        if (l.small_bytes != m.snapBytes() or m.rings.len != layers.len) return error.SpillLayoutMismatch;
        const dv: SpillDev = .{ .m = @constCast(m) };
        for (l.blockPlanes()) |p| if (dv.blockPlane(p) == 0) return error.SpillLayoutMismatch;
        for (l.smallPlanes()) |p| {
            if (dv.slotPlane(p, 0) == 0) return error.SpillLayoutMismatch;
            if (p.kind == .ring and p.slotBytes() != m.eng.ringBytes()) return error.SpillLayoutMismatch;
        }
        return l;
    }

    /// The pool's extent and slot generations (one counter per cache block), sized once at setup.
    pub fn spillGenerations(m: *const Model, gpa: std.mem.Allocator) !spill.Generations {
        return spill.Generations.init(gpa, m.caches.cap, m.cache_grid);
    }

    /// A packer over this rank's planes, `l` from spillLayout and `g` from spillGenerations (both the caller's, alive
    /// while it is used). Its calls enqueue on the model's stream and record the caller's event: no allocation, no wait.
    pub fn spillPacker(m: *Model, l: *const spill.StateLayout, g: *spill.Generations) spill.Packer(SpillDev) {
        return .{ .dev = .{ .m = m }, .layout = l, .gens = g, .rank = m.rank };
    }

    /// The Engram read-ahead joined and its rows dropped, so the next chunk reads its own rows from its prompt's ids.
    /// Baseline hazard (also without spill): fillChunk takes a joined read-ahead whose (ahead_start, ahead_n) match its
    /// chunk, and a pass that ends between chunks (cancel, error) leaves one standing; a later prompt resuming a kept
    /// point at that position (in memory or restored) would consume rows hashed from the other prompt's ids. The fix
    /// is one call at the start of every pass, in fillBegin after its joinAhead (outside this block: routed to the
    /// coordinator, docs/port/dsv41-state.md); until it lands, a restore calls this right before the resumed pass.
    pub fn resetEngramAhead(m: *Model) void {
        m.joinAhead();
        if (m.eh) |*eh| { // rows read ahead for another prompt are not this one's, even at the same positions
            eh.ahead_start = std.math.maxInt(usize);
            eh.ahead_ready = .{ false, false };
            eh.ahead_n = 0;
            eh.ahead_err = null;
            if (eh.lead_on) m.lead.reset(eh);
        }
    }

    /// After a restored prompt's fill: the drafter's rings were rebuilt by its replay through the prompt's end
    /// (spill.checkReplayRebuilds' rule, here as the pool records it), so the first draft reads no unwritten row.
    pub fn spillCheckResumed(m: *const Model, slot: usize, len: usize) !void {
        if (slot >= m.streams) return error.BadSlot;
        if (m.dpool) |*p| if (p.absorbed[slot] != len) return error.DraftNotRebuilt;
    }

    /// A compressed plane as copyExtent copies it: its address, row bytes (copyExtent's own widths from the config)
    /// and ratio.
    const SpillRefPlane = struct { plane: u64, row: usize, ratio: usize };

    /// copyExtent's planes in its order (every kv layer: codes, scales, then the index keys' codes and scales), read
    /// from the loaded layers and the config, not from the spill layout.
    fn spillRefPlanes(m: *const Model, out: *[4 * spill.max_layers]SpillRefPlane) ![]SpillRefPlane {
        const c = m.eng.c;
        const cs = &m.caches;
        var k: usize = 0;
        for (m.eng.w.layers, 0..) |lay, i| {
            if (lay.comp_wkv == null) continue;
            if (k + 4 > out.len) return error.SpillLayoutMismatch;
            const r: usize = lay.ratio;
            out[k] = .{ .plane = cs.comp_codes[i], .row = c.head_dim / 2, .ratio = r };
            out[k + 1] = .{ .plane = cs.comp_scales[i], .row = c.head_dim / 16, .ratio = r };
            k += 2;
            if (lay.idx_wk != null) {
                out[k] = .{ .plane = cs.idx_codes[i], .row = c.index_head_dim / 2, .ratio = r };
                out[k + 1] = .{ .plane = cs.idx_scales[i], .row = c.index_head_dim / 32, .ratio = r };
                k += 2;
            }
        }
        return out[0..k];
    }

    /// Stage 2's completeness check on one instance (a GPU tool, not a serving path), against the engine's own resume
    /// primitives rather than the layout itself. The point at `at` of slot `from_slot` and the extent at `from`:
    ///   - reference: copyExtent(from, ref, at) into a third extent and snapCopy(from_slot) into a scratch Snap buffer;
    ///   - packed, unpacked into slot `to_slot` and the extent at `to` (both overwritten, as is `ref`), packed again.
    /// Then (round trip) both packs are equal; (blocks) the restored rows of `to` equal copyExtent's rows at `ref`, and
    /// the packed blocks, cut with offsets computed from copyExtent's loop and the config's row widths, equal them;
    /// (small) a snapCopy of the restored slot equals the reference Snap, and the packed small state equals it too.
    /// Every argument is checked before anything is enqueued; its own pinned staging, device scratch and event, none
    /// freed before the stream is idle.
    pub fn spillSelfCheck(m: *Model, gpa: std.mem.Allocator, from_slot: usize, from: usize, to_slot: usize, to: usize, ref: usize, at: usize) !void {
        // (its reference reads the pool-wide planes copyExtent's replicated loop addresses; TF_DS_KV_SHARD's packing is
        // checked by spill_state's two-rank host tests and on the GPU by the restored token_sha)
        if (m.caches.shard != null) return error.SpillSelfCheckSharded;
        if (from_slot >= m.streams or to_slot >= m.streams or from_slot == to_slot) return error.BadSlot;
        if (at == 0) return error.BadRange;
        for ([_]usize{ from, to, ref, at }) |v| if (v % m.cache_grid != 0) return error.BadRange;
        const cap = m.caches.cap;
        for ([_]usize{ from, to, ref }) |b| if (b >= cap or at > cap - b) return error.BadRange;
        for ([_][2]usize{ .{ from, to }, .{ from, ref }, .{ to, ref } }) |p| if (p[0] < p[1] + at and p[1] < p[0] + at) return error.BadRange;
        const l = try m.spillLayout();
        var refs_buf: [4 * spill.max_layers]SpillRefPlane = undefined;
        const refs = try m.spillRefPlanes(&refs_buf);
        var ref_bytes: usize = 0;
        for (refs) |rp| ref_bytes += at / rp.ratio * rp.row;
        const nb = try l.blocks(at);
        const blk = try std.math.mul(usize, nb, l.block_bytes);
        if (ref_bytes != blk) return error.SpillLayoutMismatch; // the layout's block bytes are copyExtent's
        const small = l.small_bytes;
        var g = try m.spillGenerations(gpa);
        defer g.deinit(gpa);
        var pk = m.spillPacker(&l, &g);

        var a = try cuda.HostBuffer.alloc(m.ctx.d, blk + small);
        defer a.free();
        var b = try cuda.HostBuffer.alloc(m.ctx.d, blk + small);
        defer b.free();
        var rows = try cuda.HostBuffer.alloc(m.ctx.d, 2 * blk); // copyExtent's rows at ref, then the restored rows at to
        defer rows.free();
        var snaps = try cuda.HostBuffer.alloc(m.ctx.d, 2 * small); // the reference Snap, then the restored slot's
        defer snaps.free();
        var sa = try cuda.DeviceBuffer.alloc(m.ctx.d, m.snapBytes());
        defer sa.free();
        var sb = try cuda.DeviceBuffer.alloc(m.ctx.d, m.snapBytes());
        defer sb.free();
        var ev = try cuda.Event.init(m.ctx.d, false);
        defer ev.deinit();
        defer m.stream.synchronize() catch {}; // (runs first: nothing above is freed under an enqueued copy)

        // the engine's own copies of the point
        try m.snapCopy(from_slot, sa.ptr, true);
        try m.copyExtent(from, ref, at);
        // pack, restore elsewhere, pack again
        _ = try pk.packBlocks(try g.pin(from, from + at), 0, nb, a.bytes[0..blk], ev);
        _ = try pk.packSmall(try g.pinSlot(from_slot), a.bytes[blk..][0..small], ev);
        try ev.synchronize();
        const dst = try g.reserve(to, to + at);
        const ds = try g.reserveSlot(to_slot);
        const ub = try pk.unpackBlocks(dst, 0, nb, a.bytes[0..blk], ev);
        const us = try pk.unpackSmall(ds, a.bytes[blk..][0..small], ev);
        _ = try pk.packBlocks(dst, 0, nb, b.bytes[0..blk], ev);
        _ = try pk.packSmall(ds, b.bytes[blk..][0..small], ev);
        try m.snapCopy(to_slot, sb.ptr, true);
        // plain copies of each plane's rows [ref / r, (ref + at) / r) and [to / r, (to + at) / r), plane after plane
        const d = m.ctx.d;
        var off: usize = 0;
        for ([_]usize{ ref, to }) |base| for (refs) |rp| {
            const n = at / rp.ratio * rp.row;
            try d.check(d.api.cuMemcpyDtoHAsync_v2(rows.bytes[off..].ptr, rp.plane + base / rp.ratio * rp.row, n, m.stream.handle), "cuMemcpyDtoHAsync");
            off += n;
        };
        try d.check(d.api.cuMemcpyDtoHAsync_v2(snaps.bytes.ptr, sa.ptr, small, m.stream.handle), "cuMemcpyDtoHAsync");
        try d.check(d.api.cuMemcpyDtoHAsync_v2(snaps.bytes[small..].ptr, sb.ptr, small, m.stream.handle), "cuMemcpyDtoHAsync");
        try m.stream.synchronize();
        if (!g.valid(ub) or !g.valid(us)) return error.StaleExtent;

        if (!std.mem.eql(u8, a.bytes[0 .. blk + small], b.bytes[0 .. blk + small])) return error.SpillRoundTripMismatch;
        const ref_rows = rows.bytes[0..blk];
        if (!std.mem.eql(u8, ref_rows, rows.bytes[blk..][0..blk])) return error.SpillRestoreMismatch;
        // Check each packed block against copyExtent's rows starting at k * block_tokens / ratio.
        var in_block: usize = 0; // plane j's offset in a block (copyExtent's order and widths)
        var in_rows: usize = 0; // plane j's offset in ref_rows
        for (refs) |rp| {
            const per = l.geo.block_tokens / rp.ratio * rp.row;
            for (0..nb) |k| {
                if (!std.mem.eql(u8, b.bytes[k * l.block_bytes + in_block ..][0..per], ref_rows[in_rows + k * per ..][0..per])) return error.SpillLayoutMismatch;
            }
            in_block += per;
            in_rows += at / rp.ratio * rp.row;
        }
        if (in_block != l.block_bytes) return error.SpillLayoutMismatch;
        const ref_snap = snaps.bytes[0..small];
        if (!std.mem.eql(u8, ref_snap, snaps.bytes[small..][0..small])) return error.SpillRestoreMismatch;
        if (!std.mem.eql(u8, ref_snap, b.bytes[blk..][0..small])) return error.SpillLayoutMismatch;
    }

    /// Each layer's gate_bias_vl (f32 [experts], the checkpoint's extra file) on the device: Gate.forward's bias at
    /// image-span positions.
    fn loadVisionBias(m: *Model, path: []const u8) !void {
        const core = @import("core");
        var f = try core.safetensors.File.open(m.gpa, m.io, path);
        defer f.closeAndEvict(m.io);
        var nb: [64]u8 = undefined;
        for (m.w.layers, 0..) |*lay, i| {
            const t = f.get(try std.fmt.bufPrint(&nb, "layers.{d}.ffn.gate.bias_vl", .{i})) orelse return error.MissingVisionBias;
            if (!t.is(.f32, &.{m.cfg.experts})) return error.BadVisionBias;
            const dst = try m.arena.take(t.bytes.len);
            const tmp = try m.gpa.dupe(u8, t.bytes); // (a copy out of the file mapping first: see vit.zig)
            defer m.gpa.free(tmp);
            try m.ctx.d.check(m.ctx.d.api.cuMemcpyHtoD_v2(dst, tmp.ptr, tmp.len), "cuMemcpyHtoD");
            lay.gate_b_vl = dst;
        }
    }

    /// The filling prompt's image spans (absolute positions, in order) and their rows bf16 [tokens, hidden] from the
    /// host, after fillBegin and before its chunks.
    pub fn setImages(m: *Model, spans: []const prompt.Span, rows: []const u8) !void {
        if (rows.len > 0) {
            if (m.img_buf == null or m.img_buf.?.len < rows.len) {
                if (m.img_buf) |*b| b.free();
                m.img_buf = null;
                m.img_buf = try cuda.DeviceBuffer.alloc(m.ctx.d, rows.len);
            }
            const d = m.ctx.d;
            try d.check(d.api.cuMemcpyHtoDAsync_v2(m.img_buf.?.ptr, rows.ptr, rows.len, m.stream.handle), "cuMemcpyHtoDAsync");
            try m.stream.synchronize(); // (the caller's rows may go once this returns)
        }
        m.spans.clearRetainingCapacity();
        try m.spans.appendSlice(m.gpa, spans);
        m.ch.spans = m.spans.items;
        m.ch.img_rows = if (m.img_buf) |b| b.ptr else 0;
    }

    pub fn fillBegin(m: *Model, slot: usize, base: usize) !void {
        try m.fillResume(slot, base);
        if (m.dpool) |*p| p.available[slot] = .{};
    }

    /// Rebind the paused prompt without discarding its materialized DSpark taps.
    pub fn fillResume(m: *Model, slot: usize, base: usize) !void {
        if (slot >= m.streams) return error.BadSlot;
        // a read-ahead an earlier pass left (cancelled between chunks) never feeds this one: a resume at that pass's
        // next chunk start would otherwise take its rows, hashed from the other prompt's ids
        m.resetEngramAhead();
        m.spans.clearRetainingCapacity();
        m.ch.spans = &.{};
        m.view = try m.caches.view(&m.eng, slot, base);
        for (m.rings, m.ring_view) |r, *v| v.* = r + slot * m.eng.ringBytes();
        m.fill_slot = slot;
        m.seed_zero_fill = true;
        if (slot < 64) {
            const bit = @as(u64, 1) << @intCast(slot);
            for (&m.extra_rings_dirty) |*dirty| dirty.* &= ~bit;
        }
    }

    /// TF_DS_KV_SHARD: the filling prompt's view (fillBegin's, at `base`) with its borrowed twins (`on`; `local`: this
    /// rank's twin when it does not own the extent; prompt.Caches.twinned), or plain again. Both ranks bind at the
    /// same frame (kv_lanes.zig), between chunks only.
    pub fn bindTwin(m: *Model, base: usize, on: bool, local: ?usize) !void {
        const v = try m.caches.view(&m.eng, m.fill_slot, base);
        m.view = if (on) try v.twinned(&m.caches, &m.eng, base, local) else v;
    }

    /// The prompt's chunk of n rows from position `start` (seq: the stream's ids through the chunk's end) through every
    /// layer with the served bounded replay (replay = the prompt's length - the window: an encoder-only chunk stops at
    /// the decoder's first layer). A chunk that reaches the head leaves the logits of its last row in ch.head_g and,
    /// drafting, its DSpark taps absorbed into the slot's drafter rings. True when it reached the head.
    pub fn fillChunk(m: *Model, seq: []const i32, start: usize, n: usize, replay: usize) !bool {
        return m.fillChunkLoop(seq, start, n, replay, .{});
    }

    pub fn fillChunkLoop(m: *Model, seq: []const i32, start: usize, n: usize, requested_replay: usize, params: LoopRunParams) !bool {
        return m.fillChunkAtFloors(seq, start, n, requested_replay, requested_replay, params);
    }

    pub fn fillChunkAtFloors(m: *Model, seq: []const i32, start: usize, n: usize, decoder_floor: usize, absorb_floor: usize, params: LoopRunParams) !bool {
        const p = try m.checkLoop(params);
        const active = m.eng.recurrent != null and (p.active() or m.eng.recurrent.?.adapter.control);
        if (active) return m.fillChunkImpl(true, seq, start, n, decoder_floor, absorb_floor, p);
        return m.fillChunkImpl(false, seq, start, n, decoder_floor, absorb_floor, .{});
    }

    fn fillChunkImpl(m: *Model, comptime recurrent: bool, seq: []const i32, start: usize, n: usize, decoder_floor: usize, absorb_floor: usize, params: LoopRunParams) !bool {
        if (n == 0 or n > chunk_rows or seq.len != start + n) return error.BadChunk;
        const e = &m.eng;
        if (e.wsp_dump) |wd| wd.beginPrefillPass(seq[start..], start) catch |err| wd.fail(err);
        defer if (e.wsp_dump) |wd| wd.endPass() catch |err| wd.fail(err);
        if (e.tq) |t| if (t.trace) |tr| tr.begin(.prompt); // tfq3.Trace: a new pass
        const c = e.c;
        const ch = &m.ch;
        const pool = ch.pool;
        defer ch.pool = pool; // replayCut can select a suffix of the candidate mask
        // an image position's id is negative in the sequence (its n-grams dead for Engram): its embedding's id is the
        // image token's, which its span row then replaces
        const image_id: i64 = if (c.image_token) |t| t else 0;
        for (0..n) |j| m.ids64[j] = if (seq[start + j] < 0) image_id else seq[start + j];
        var shared: prompt.Shared = .{};
        const pt = m.ptimer;
        if (pt) |t| try t.mark(m.stream, .start);
        try prompt.begin(e, ch, m.ids64[0..n], start, m.host_pos);
        if (ch.spans.len > 0) try prompt.embedSpans(e, ch);
        if (pt) |t| try t.mark(m.stream, .embed);
        const taps = m.dr != null;
        var floor: usize = 0;
        var kv_done: ?usize = null;
        // Engram rows read ahead on a thread while the GPU runs the layers before them (the served reader pool's
        // overlap): this chunk's both layers' during the chunk before it (m.ahead), else the first layer's from the
        // chunk's start and the next's once the first is applied
        var ahead: ?std.Thread = m.ahead;
        m.ahead = null;
        defer if (ahead) |th| th.join();
        if (m.eh) |*eh| ref: {
            // TF_DS_ENGRAM_LEAD: each layer's rows come from its own reader (engram_lead.zig), not the read-ahead below
            if (eh.lead_on) {
                m.lead.begin(eh, c, seq, start, n);
                break :ref;
            }
            if (ahead != null and (eh.ahead_start != start or eh.ahead_n != n)) {
                ahead.?.join();
                ahead = null;
            }
            if (ahead != null) break :ref; // the matching reader joins at the layer
            // A reader joined before a round can still cover this entire chunk.
            const whole = eh.ahead_start == start and eh.ahead_n == n and eh.ahead_err == null and eh.ahead_ready[0] and (c.engram_layers.slice().len < 2 or eh.ahead_ready[1]);
            if (!whole) {
                eh.ahead_start = start;
                eh.ahead_n = n;
                eh.ahead_ready = .{ false, false };
                eh.ahead_err = null;
                ahead = std.Thread.spawn(.{}, prompt.engramReadAhead, .{ eh, c, seq, start, n, @as(usize, 0) }) catch null;
            }
        }
        const bounded_loop = recurrent and m.loop_replay.bounded(params.depth, decoder_floor);
        // A newly subdivided decoder window can be short enough to use ring attention
        // before it has rebuilt a whole window. Exclude stale rows below the replay cut.
        const subdivided = start % chunk_rows != 0 or (n < chunk_rows and seq.len < m.fill_seq.len);
        ch.strict_replay_floor = bounded_loop or subdivided;
        const prelude_end = if (recurrent) m.loop_state.rings.first else c.layers;
        for (0..prelude_end) |li| {
            if (li == c.layers / 2 and (!recurrent or bounded_loop or m.loop_state.adapter.is_zero)) {
                if (!try prompt.replayCutTimed(e, ch, &m.view, &shared, li, decoder_floor, pt)) {
                    // encoder-only: no synchronize either (as at the chunk's end below), so the next chunk's host steps
                    // run while this one's last layers do; the profile alone waits
                    if (pt) |t| {
                        try m.stream.synchronize();
                        try prompt.finishPrefillProfile(t);
                    }
                    return false;
                }
                floor = decoder_floor;
                kv_done = li;
            }
            if (e.w.layers[li].engram_wkv != null) {
                const eh = if (m.eh) |*x| x else return error.NoEngramTables;
                if (ahead) |th| {
                    th.join();
                    ahead = null;
                }
                if (eh.ahead_err) |err| return err;
                const j = std.mem.indexOfScalar(u16, c.engram_layers.slice(), @intCast(li)).?;
                if (eh.lead_on) try m.lead.before(eh, j, start, n); // (TF_DS_ENGRAM_LEAD: this layer's reader)
                try prompt.engramApply(e, ch, eh, li, seq);
                const ne = @min(2, c.engram_layers.slice().len);
                if (eh.lead_on) {
                    // this layer's rows of the next chunk from now, a whole chunk ahead of their layer
                    const more = m.fill_seq.len > start + n and m.fill_seq.ptr == seq.ptr;
                    const nn = if (more) @min(n, m.fill_seq.len - start - n) else 0;
                    m.lead.after(eh, c, seq, start, n, j, if (more) m.fill_seq[0 .. start + n + nn] else null, nn);
                } else if (j + 1 < ne) {
                    if (!eh.ahead_ready[j + 1])
                        ahead = std.Thread.spawn(.{}, prompt.engramReadAhead, .{ eh, c, seq, start, n, j + 1 }) catch null;
                } else if (m.fill_seq.len > start + n and m.fill_seq.ptr == seq.ptr) {
                    // Predict the current width. Both readers match (start, n) again on entry
                    // if the leader changes the width after the next decode round.
                    const nn = @min(n, m.fill_seq.len - start - n);
                    eh.ahead_start = start + n;
                    eh.ahead_n = nn;
                    eh.ahead_ready = .{ false, false };
                    eh.ahead_err = null;
                    m.ahead = std.Thread.spawn(.{}, prompt.engramReadAheadAll, .{ eh, c, m.fill_seq[0 .. start + n + nn], start + n, nn }) catch null;
                }
                if (pt) |t| try t.mark(m.stream, .engram);
            }
            const ep: ?EngramPrefetch = if (e.engram_async != null and e.two == null and e.world == 2 and
                li + 1 < prelude_end and li + 1 != c.layers / 2 and e.w.layers[li + 1].engram_wkv != null)
                (if (m.eh) |*eh| (if (!eh.pf_opt) .{ .eh = eh, .next_li = li + 1, .seq = seq, .ahead = &ahead } else null) else null)
            else
                null;
            try m.fillLayerRows(false, ch, li, m.ring_view[li], &shared, taps, floor, kv_done != null and kv_done.? == li, ep, 0);
        }
        var ref_selection: prompt.Shared = .{};
        if (recurrent) {
            const r = &m.loop_state;
            if (r.adapter.is_zero) try m.seedZeroHistory(params.depth);
            try prompt.materialize(e, ch);
            const anchor_shared = shared;
            const kk = shared.kk orelse 0;
            if (params.active()) try r.save(e, ch.n, ch.h, ch.pre, ch.cidx, kk);
            for (0..params.depth) |p| {
                if (p != 0) {
                    try r.enter(e, p, ch.n, &ch.h, &ch.h_alt, ch.pre, ch.cidx, kk);
                    shared = anchor_shared;
                }
                const final_taps = taps and p + 1 == params.depth;
                for (r.rings.first..r.rings.end) |li| {
                    const ring = r.rings.base(m.rings[li], p, li) + m.fill_slot * e.ringBytes();
                    if (!r.adapter.is_zero and (p > 0 or r.adapter.control)) {
                        try m.fillLayer(true, li, ring, &shared, final_taps, floor, p);
                    } else {
                        try m.fillLayer(false, li, ring, &shared, final_taps, floor, p);
                    }
                }
                try prompt.materialize(e, ch);
                if (params.logitCd()) {
                    if (params.referencePass(p)) {
                        // Only the last row reaches the prompt head. Decode buffers are idle during fill.
                        const last = ch.n - 1;
                        const bytes = c.hc * c.hidden * 2;
                        try prompt.copy(e, ch.h + last * bytes, r.cd_ref, bytes);
                        try prompt.copy(e, ch.pre + last * c.hc * 4, m.rd.pre, c.hc * 4);
                        ref_selection = shared;
                        const width = (shared.kk orelse 0) * 8;
                        if (width != 0 and m.w.layers[r.rings.end].idx_wq_b == null)
                            try prompt.copy(e, ch.cidx + last * width, m.rd.cidx, width);
                    }
                } else try r.finishPass(e, params, p, ch.n, &ch.h, &ch.h_alt);
            }
            for (r.rings.end..c.layers) |li| {
                if (r.adapter.is_zero) try m.fillLayer(false, li, m.ring_view[li], &shared, taps, floor, 0) else try m.fillLayer(true, li, m.ring_view[li], &shared, taps, floor, 0);
            }
        }
        try prompt.head(e, ch);
        if (recurrent and params.logitCd()) {
            if (e.wsp_dump) |wd| wd.endPass() catch |err| wd.fail(err); // exclude the auxiliary readout
            m.promptLogitCd(params, ref_selection, floor) catch |err| return m.readoutError(err);
        }
        if (pt) |t| try t.mark(m.stream, .head);
        if (m.dr) |*dr| {
            if (draftTapTail(ch.start, ch.n, absorb_floor, @max(e.draft_window, c.window))) |tail| {
                const row_bytes = c.hidden * 2;
                var at: usize = 0;
                while (at < tail.keep) {
                    const tile = @min(draft.prompt_absorb_rows, tail.keep - at);
                    for (c.dspark_taps.slice(), 0..) |li, j| {
                        // Taps taken before the cut still use the original chunk origin.
                        const off = if (li < c.layers / 2) tail.lo - start else tail.off;
                        const src = prompt.tapRows(e, ch, j) + (off + at) * row_bytes;
                        try e.ops.copyRows(e.s, src, row_bytes, dr.at + j * row_bytes, dr.taps_w * 2, row_bytes, tile);
                    }
                    try dr.absorb(e, ch, &m.dpool.?, m.fill_slot, dr.at, tile, tail.lo + at);
                    at += tile;
                }
            }
        }
        // no synchronize: the next chunk's host steps (its first Engram layer's hashing, table reads and decode, ~0.14 s
        // at 2,048 rows) run while this chunk's kernels do; readers of the results (the prompt's logits) synchronize.
        // The profile (--profile 2) times a chunk to its end, so it alone waits.
        if (pt) |t| {
            try m.stream.synchronize();
            try prompt.finishPrefillProfile(t);
        }
        return true;
    }

    /// Re-evaluate the prompt head's last position and preserve the original chunk's
    /// taps, position range and head destination for its callers.
    fn promptLogitCd(m: *Model, params: LoopRunParams, selection: prompt.Shared, floor: usize) !void {
        const ch = &m.ch;
        var omega: [1]f32 = undefined;
        try m.logitWeights(ch.head_g, params, &omega);
        if (omega[0] == 0) return;
        const e = &m.eng;
        const last = ch.n - 1;
        const r = &m.loop_state;
        var row = ch.*;
        row.start += last;
        row.n = 1;
        row.pending = false;
        row.pending_fmt = .f32;
        row.pa_fmt = .f32;
        row.ga_fmt = .f32;
        row.engram_staged = null;
        if (row.pool != 0) row.pool += last * row.pool_ms;
        row.head_g = m.rd.logits;
        // Keep the 16-byte alignment required by the one-row Triton specializations.
        row.pos = m.rd.inputs;
        try prompt.copy(e, ch.pos + last * 8, row.pos, 8);
        try prompt.copy(e, r.cd_ref, row.h, e.c.hc * e.c.hidden * 2);
        try prompt.copy(e, m.rd.pre, row.pre, e.c.hc * 4);
        var shared = selection;
        if (m.w.layers[r.rings.end].idx_wq_b == null) {
            const bytes = (selection.kk orelse 0) * 8;
            if (bytes != 0) try prompt.copy(e, m.rd.cidx, row.cidx, bytes);
        }
        var scratch: [@import("config.zig").max_layers]u64 = undefined;
        try round.copyCodaRings(e, m.ring_view, 0, &scratch);
        for (r.rings.end..e.c.layers) |li|
            try m.fillLayerRows(true, &row, li, scratch[li], &shared, false, floor, false, null, 0);
        try prompt.head(e, &row);
        try m.blendLogits(ch.head_g, row.head_g, omega[0]);
    }

    /// At a bounded replay cut or a stock prefix restore, every zero-gate pass
    /// starts with exactly the physical history visible to the base pass.
    fn seedZeroHistory(m: *Model, depth: u8) !void {
        if (!m.seed_zero_fill) return;
        const rings = m.loop_state.rings;
        const rb = m.eng.ringBytes();
        for (1..depth) |p| for (rings.first..rings.end) |li| {
            const dst = rings.base(m.rings[li], p, li) + m.fill_slot * rb;
            try prompt.copy(&m.eng, m.ring_view[li], dst, rb);
        };
        m.seed_zero_fill = false;
    }

    /// Each extra pass inherits the base ring on its own first use after T=1.
    /// A T=2 round must leave passes 2 and 3 pending for deeper rounds.
    fn prepareExtraRings(m: *Model, slots: ?[]const i64, params: LoopRunParams) !void {
        if (params.active() and std.mem.allEqual(u64, m.extra_rings_dirty[0 .. params.depth - 1], 0)) return;
        var mask: u64 = 0;
        for (slots orelse &[_]i64{0}) |slot| {
            if (slot >= 0 and slot < 64 and slot < m.streams) mask |= @as(u64, 1) << @intCast(slot);
        }
        if (!params.active()) {
            for (&m.extra_rings_dirty) |*dirty| dirty.* |= mask;
            return;
        }
        for (1..params.depth) |p| {
            const dirty = &m.extra_rings_dirty[p - 1];
            var pending = dirty.* & mask;
            while (pending != 0) : (pending &= pending - 1) {
                const slot = @ctz(pending);
                try m.syncExtraRingSlot(slot, p);
                dirty.* &= ~(@as(u64, 1) << @intCast(slot));
            }
        }
    }

    fn syncExtraRingSlot(m: *Model, slot: usize, p: usize) !void {
        const rings = m.loop_state.rings;
        const rb = m.eng.ringBytes();
        for (rings.first..rings.end) |li| {
            const src = m.rings[li] + slot * rb;
            const dst = rings.base(m.rings[li], p, li) + slot * rb;
            try prompt.copy(&m.eng, src, dst, rb);
        }
    }

    const EngramPrefetch = struct {
        eh: *prompt.EngramHost,
        next_li: usize,
        seq: []const i32,
        ahead: *?std.Thread,
    };

    fn fillLayer(m: *Model, comptime adapted: bool, li: usize, ring: u64, shared: *prompt.Shared, taps: bool, floor: usize, pass_idx: usize) !void {
        return m.fillLayerRows(adapted, &m.ch, li, ring, shared, taps, floor, false, null, pass_idx);
    }

    fn fillLayerRows(m: *Model, comptime adapted: bool, ch: *prompt.Chunk, li: usize, ring: u64, shared: *prompt.Shared, taps: bool, floor: usize, kv_done: bool, engram_prefetch: ?EngramPrefetch, pass_idx: usize) !void {
        const e = &m.eng;
        const c = e.c;
        const pt = m.ptimer;
        const want_fmt = prompt.gatherFormat(e, ch, adapted);
        // a DSpark tap reads the streams after the layer's Engram (_forward_k's order)
        const tap_index = if (taps) std.mem.indexOfScalar(u16, c.dspark_taps.slice(), @intCast(li)) else null;
        try prompt.attnMixesTapped(e, ch, li, tap_index);
        const tbo = if (!adapted and exl3_prefill.splitRows(ch.n) != null) m.pf_tbo else null;
        {
            // A failed enqueue after the fork could leave a peer in exchange
            // and ga still in flight. End this communicator before reuse.
            errdefer if (tbo) |side| {
                _ = m.comm.abort();
                side.s.synchronize() catch {};
            };
            if (pt) |t| {
                try prompt.beginAttentionProfile(t, m.stream);
                try prompt.attentionImpl(adapted, e, ch, &m.view, shared, li, ring, floor, kv_done, tbo, t);
            } else try prompt.attentionImpl(adapted, e, ch, &m.view, shared, li, ring, floor, kv_done, tbo, null);
        }
        if (tbo == null) switch (want_fmt) {
            .f32 => try prompt.gather(e, ch, ch.pa, ch.ga),
            .bf16 => try prompt.gatherWithFormat(e, ch, ch.pa, ch.ga, .bf16),
            .f16_s16 => {
                if (ch.pa_fmt == .f16_s16) {
                    try prompt.gatherWithFormat(e, ch, ch.pa, ch.ga, .f16_s16);
                } else {
                    try e.ops.f32ToF16S16(e.s, ch.pa, ch.pm, ch.n * c.hidden);
                    try prompt.gatherWithFormat(e, ch, ch.pm, ch.ga, .f16_s16);
                }
            },
        };
        ch.ga_fmt = want_fmt;
        if (pt) |t| try t.mark(m.stream, .gather_a);
        if (engram_prefetch) |ep| {
            if (ep.ahead.*) |th| {
                th.join();
                ep.ahead.* = null;
            }
            if (ep.eh.ahead_err) |err| return err;
            const next_j = std.mem.indexOfScalar(u16, c.engram_layers.slice(), @intCast(ep.next_li)).?;
            if (ep.eh.lead_on) try m.lead.before(ep.eh, next_j, ch.start, ch.n);
            try prompt.engramPrefetch(e, ch, ep.eh, ep.next_li, ep.seq);
            if (pt) |t| try t.mark(m.stream, .engram);
        }
        errdefer if (engram_prefetch != null) prompt.engramAbortStaged(e, ch);
        try prompt.ffnMixes(e, ch, li);
        if (pt) |t| try t.mark(m.stream, .mix_ffn);
        if (e.wsp_dump) |wd| wd.loop_pass = pass_idx;
        const pm_fmt = try prompt.moeImpl(adapted, e, ch, li);
        if (e.wsp_gains) |g| try g.run(e.s, pass_idx, li, ch.pm, ch.n * c.hidden, pm_fmt);
        if (pt) |t| try t.mark(m.stream, .moe);
        if (engram_prefetch) |ep| try prompt.engramWaitComm(e, ch, ep.eh);
        switch (want_fmt) {
            .f32 => try prompt.gather(e, ch, ch.pm, ch.gm),
            .bf16 => {
                if (pm_fmt == .bf16) {
                    try prompt.gatherWithFormat(e, ch, ch.pm, ch.gm, .bf16);
                } else {
                    try e.ops.toBf16(e.s, ch.pm, ch.pa, ch.n * c.hidden);
                    try prompt.gatherWithFormat(e, ch, ch.pa, ch.gm, .bf16);
                }
            },
            .f16_s16 => {
                if (pm_fmt == .f16_s16) {
                    try prompt.gatherWithFormat(e, ch, ch.pm, ch.gm, .f16_s16);
                } else {
                    try e.ops.f32ToF16S16(e.s, ch.pm, ch.pa, ch.n * c.hidden);
                    try prompt.gatherWithFormat(e, ch, ch.pa, ch.gm, .f16_s16);
                }
            },
        }
        ch.pending_fmt = want_fmt;
        if (pt) |t| try t.mark(m.stream, .gather_m);
        if (e.wsp_out) |wd| wd.captureOutput(e.s, li, ch.gm, ch.n, want_fmt) catch |err| wd.fail(err);
        prompt.endLayer(ch);
    }

    /// The prompt's logits (its last row's, the ranks' columns in rank order) after a fill's last chunk.
    pub fn promptLogits(m: *const Model) u64 {
        return m.ch.head_g;
    }

    /// One round over every stream's window (rows.windows, each with its stream's slot and extent), then each window
    /// whose stream drafts has its rows' taps absorbed into its slot's drafter rings at its positions (the served
    /// eager absorb: rows past the ones the round keeps sit where the drafter never reads, and the next window
    /// overwrites them). absorb[i]: window i's stream drafts.
    pub fn verify(m: *Model, rows: round.Rows, absorb: []const bool) !void {
        return m.verifyLoop(rows, absorb, .{});
    }

    pub fn verifyLoop(m: *Model, rows: round.Rows, absorb: []const bool, params: LoopRunParams) !void {
        const p = try m.checkLoop(params);
        if (rows.copy_exact and (rows.windows == null or rows.windows.?.len != 1 or rows.ids.len > m.copy_config.rows)) return error.BadCopyWindow;
        if (rows.copy_exact) {
            m.eng.copy_exact = true;
            if (m.eng.recurrent != null) m.loop_state.scratch.copy_exact = true;
        }
        defer if (rows.copy_exact) {
            m.eng.copy_exact = false;
            if (m.eng.recurrent != null) m.loop_state.scratch.copy_exact = false;
        };
        m.joinAhead(); // a prompt chunk's Engram read-ahead shares the host buffers a round's Engram reads use
        const e = &m.eng;
        if (m.prof) try m.stream.synchronize(); // (the GPU idle, so the issue time shows whether the host keeps it fed)
        const t0 = m.now();
        if (m.loop_adapter != null) try m.prepareExtraRings(rows.slots, p);
        const graph = if (rows.copy_exact and !m.copy_config.captureWidth(rows.ids.len)) null else if (m.graphs) |*g| g else null;
        {
            if (e.wsp_dump) |wd| wd.beginDecodePass(rows.pos, rows.ids) catch |err| wd.fail(err);
            defer if (e.wsp_dump) |wd| wd.endPass() catch |err| wd.fail(err);
            // Set before any stretch begins capture and clear after endCapture,
            // including error exits. Prefill, absorb and passTrees never inherit it.
            const original = e.tq;
            var scratch: tfq3.Engine = undefined;
            if (m.l2) |l2| if (rows.ids.len > 0 and rows.ids.len <= e.round_rows) {
                const win = round.DecodeWindow.plan(e, &m.rd, rows.ids.len, l2.bytes, &scratch);
                if (original != null) e.tq = &scratch;
                if (e.s.setL2PersistWindow(win.ptr, win.bytes, 1)) m.rd.l2_window = win;
            };
            defer {
                e.tq = original;
                if (m.rd.l2_window != null) {
                    _ = e.s.clearL2PersistWindow();
                    m.rd.l2_window = null;
                }
            }
            try round.forwardLoop(e, &m.rd, &m.ch, &m.caches, m.rings, if (m.eh) |*x| x else null, &.{}, rows, m.request_cap, null, graph, p);
        }
        if (p.logitCd()) m.roundLogitCd(rows, p) catch |err| return m.readoutError(err);
        if (m.prof) {
            m.t_enqueue = m.now() - t0;
            try m.stream.synchronize();
            m.t_forward = m.now() - t0;
            if (m.timer) |t| try t.finish();
            if (m.rd.clk != 0) {
                var h: [1 + 2 * round.Round.max_clocks]u64 = undefined;
                const d = m.ctx.d;
                try d.check(d.api.cuMemcpyDtoH_v2(&h, m.rd.clk, h.len * 8), "cuMemcpyDtoH");
                const n = @min(h[0], round.Round.max_clocks);
                for (1..n) |i| {
                    const tag = h[2 + 2 * i] & 0xff;
                    m.clk_ph[tag] += h[1 + 2 * i] -% h[1 + 2 * (i - 1)];
                    m.clk_cnt[tag] += 1;
                }
                m.clk_rounds += 1;
            }
        }
        const t1 = m.now();
        if (rows.tree == null) if (m.dr) |*dr| {
            const wins = rows.windows orelse return error.BadRound;
            var items: [max_streams]draft.Item = undefined;
            var n: usize = 0;
            for (wins, absorb) |win, yes| {
                if (!yes) continue;
                items[n] = .{ .slot = @intCast(rows.slots.?[win.row]), .taps = m.rd.taps + win.row * dr.taps_w * 2, .n = win.n, .start = @intCast(rows.pos[win.row]) };
                n += 1;
            }
            if (n > 0) try dr.absorbMany(e, &m.ch, &m.dpool.?, items[0..n]);
        };
        try m.stream.synchronize();
        if (m.l2) |l2| l2.reset(); // the existing verify join retired every access
        if (m.prof) m.t_absorb = m.now() - t1;
    }

    fn readoutError(m: *Model, err: anyerror) anyerror {
        if (m.world == 1) return err;
        // The peer may already be waiting for the decision or a reference-layer gather.
        std.log.err("rank {d} logit readout failed ({s}), ending TP pair", .{ m.rank, @errorName(err) });
        _ = m.comm.abort();
        return error.CommAborted;
    }

    fn roundLogitCd(m: *Model, rows: round.Rows, p: LoopRunParams) !void {
        var weights_buf: [round.max_rows]f32 = undefined;
        const omegas = weights_buf[0..rows.ids.len];
        try m.logitWeights(m.rd.logits, p, omegas);
        for (omegas, 0..) |omega, i| {
            if (omega == 0) continue;
            try round.referenceCoda(&m.eng, &m.rd, &m.ch, &m.caches, m.rings, rows, i);
            try m.blendLogits(m.rd.logits + i * m.vocab * 4, m.ch.head_g, omega);
        }
    }

    /// Rank zero chooses all row weights from the gathered, untempered logits. Replicate
    /// its decision before either rank branches into a Coda containing collectives.
    fn logitWeights(m: *Model, logits: u64, p: LoopRunParams, out: []f32) !void {
        @memset(out, p.cd_omega);
        if (p.cd_margin == 0) return;
        const e = &m.eng;
        if (m.rank == 0) {
            const scores = m.logits[0 .. out.len * m.vocab];
            try m.readLogits(logits, scores);
            for (out, 0..) |*w, i| w.* = adaptiveWeight(scores[i * m.vocab ..][0..m.vocab], p.cd_omega, p.cd_margin);
        }
        if (m.world == 1) return;
        try prompt.upload(e, m.amax, out.ptr, out.len * 4);
        try e.comm.allGather(m.amax, m.rd.hg, out.len, .f32, e.s);
        if (m.rank != 0) try m.readLogits(m.rd.hg, out);
    }

    fn readLogits(m: *Model, src: u64, dst: []f32) !void {
        try m.stream.synchronize();
        try m.ctx.d.check(m.ctx.d.api.cuMemcpyDtoH_v2(dst.ptr, src, dst.len * 4), "cuMemcpyDtoH");
    }

    fn blendLogits(m: *Model, final: u64, reference: u64, omega: f32) !void {
        const geam = m.logit_blend orelse m.blas.lib.lookup(Geam, "cublasSgeam") orelse return error.MissingSymbol;
        m.logit_blend = geam;
        const width: c_int = @intCast(m.vocab);
        const alpha: f32 = 1 + omega;
        const beta: f32 = -omega;
        if (geam(m.blas.handle, .n, .n, width, 1, &alpha, final, width, &beta, reference, width, final, width) != 0)
            return error.CublasFailed;
    }

    /// The rounds' GPU clocks (a profile): the forward's start and each stretch's ends, for its gaps.
    pub fn useClock(m: *Model, marks: u8) !void {
        m.rd.clk_marks = marks == 1 or marks == 3;
        m.rd.clk_shard = marks == 4; // the sharded attention's parts alone (round.PhaseTimer.shardMark)
        m.rd.clk_ratio = if (marks == 3) 2 else null;
        m.rd.clk_layers = marks == 2 or marks == 3;
        if (m.rd.clk == 0) m.rd.clk = try m.arena.take((1 + 2 * round.Round.max_clocks) * 8);
    }

    /// The rounds' GPU time by phase (eager rounds; --profile 2): a timer on the round.
    pub fn usePhaseTimer(m: *Model) !void {
        if (m.timer != null) return;
        const t = try m.gpa.create(round.PhaseTimer);
        errdefer m.gpa.destroy(t);
        t.* = try round.PhaseTimer.init(m.gpa, m.ctx.d);
        m.timer = t;
        const pt = try m.gpa.create(round.PhaseTimer);
        errdefer m.gpa.destroy(pt);
        pt.* = try round.PhaseTimer.init(m.gpa, m.ctx.d);
        m.ptimer = pt;
        m.rd.timer = t;
    }

    /// The monotonic clock (ns).
    pub fn now(m: *const Model) u64 {
        return @intCast(std.Io.Timestamp.now(m.io, .awake).nanoseconds);
    }

    /// The round's logits, R rows of the vocabulary, on the host (after verify).
    /// The round's greedy tokens, R rows (the device's argmax of the round's logits, as sampling.argmax), on the host.
    pub fn roundArgmax(m: *Model, R: usize) ![]const u32 {
        const d = m.ctx.d;
        try m.ops.argmaxRows(m.stream, m.rd.logits, m.vocab, m.vocab, R, m.amax);
        try m.stream.synchronize();
        try d.check(d.api.cuMemcpyDtoH_v2(&m.amax_host, m.amax, R * 4), "cuMemcpyDtoH");
        return m.amax_host[0..R];
    }

    pub fn roundLogits(m: *Model, R: usize) ![]const f32 {
        const d = m.ctx.d;
        try m.stream.synchronize();
        try d.check(d.api.cuMemcpyDtoH_v2(m.logits.ptr, m.rd.logits, R * m.vocab * 4), "cuMemcpyDtoH");
        return m.logits[0 .. R * m.vocab];
    }

    /// The prompt's logits on the host (after a fill's last chunk).
    pub fn promptLogitsHost(m: *Model) ![]const f32 {
        const d = m.ctx.d;
        try m.stream.synchronize();
        try d.check(d.api.cuMemcpyDtoH_v2(m.logits.ptr, m.ch.head_g, m.vocab * 4), "cuMemcpyDtoH");
        const out = m.logits[0..m.vocab];
        if (std.c.getenv("TF_DS_DUMP_PROMPT_LOGITS")) |p| {
            if (p[0] != 0) appendPromptLogits(p, out);
        }
        return out;
    }

    fn appendPromptLogits(path: [*:0]const u8, logits: []const f32) void {
        const flags: std.c.O = .{ .ACCMODE = .WRONLY, .CREAT = true, .APPEND = true };
        const fd = std.c.open(path, flags, @as(std.c.mode_t, 0o644));
        if (fd < 0) return;
        defer _ = std.c.close(fd);
        const bytes = std.mem.sliceAsBytes(logits);
        var off: usize = 0;
        while (off < bytes.len) {
            const n = std.c.write(fd, bytes.ptr + off, bytes.len - off);
            if (n <= 0) break;
            off += @intCast(n);
        }
    }

    pub fn clearTreeState(m: *Model) void {
        m.proposals = @splat(null);
        m.retained_bases = @splat(null);
    }

    pub fn clearTreeSlot(m: *Model, slot: usize) void {
        if (slot < max_streams) {
            m.proposals[slot] = null;
            m.retained_bases[slot] = null;
        }
    }

    /// Multi-stream (1..max_streams) DSpark pass with zero-sync on-GPU batched tree expansion.
    /// Produces both ready `m.proposals[slot]` trees and exact linear fallback drafts/confs.
    pub fn passTrees(m: *Model, tokens: []const i64, q0: []const i64, slots: []const i64, steps: usize, budget: u8, depth_limits: u16) !void {
        if (m.dr == null) return error.NoDrafter;
        const cfg = m.tree_config orelse return error.BadTreeFrame;
        const st = &(m.tree_storage orelse return error.BadTreeFrame);
        const dr = &m.dr.?;
        const pool = &m.dpool.?;
        if (tokens.len == 0 or tokens.len > cfg.max_streams or tokens.len > tree.max_tree_streams) return error.BadTreeFrame;
        var out_trees: [tree.max_tree_streams]tree.Tree = undefined;
        try dr.passTrees(&m.eng, &m.ch, pool, st, cfg.forFrame(depth_limits), tokens, q0, slots, steps, budget, depth_limits, out_trees[0..tokens.len]);
        for (tokens, q0, slots, 0..) |tok, q, sl, i| {
            const su: usize = @intCast(sl);
            pool.absorbed[su] = @intCast(q);
            m.proposals[su] = out_trees[i];
            m.retained_bases[su] = .{ .slot = sl, .q0 = q, .token = tok };
        }
    }

    pub fn pass(m: *Model, tokens: []const i64, q0: []const i64, slots: []const i64, steps: usize) !void {
        if (m.dr == null) return error.NoDrafter;
        const dr = &m.dr.?;
        const pool = &m.dpool.?;
        try dr.pass(&m.eng, &m.ch, pool, tokens, q0, slots, steps, null);
        for (q0, slots) |q, s| {
            const su: usize = @intCast(s);
            pool.absorbed[su] = @intCast(q);
            m.clearTreeSlot(su);
        }
    }
};

test "pass rejects invalid ring coordinates before updating the committed cursor" {
    var m: Model = undefined;
    m.dr = @as(draft.Drafter, undefined);
    m.dr.?.n = 5;
    m.dpool = .{ .stages = 3, .slots = 4, .hd = 512, .ring = 272 };
    m.dpool.?.absorbed[0] = 100;
    try std.testing.expectError(error.BadSlot, m.pass(&.{1}, &.{42}, &.{-1}, 5));
    try std.testing.expectError(error.BadSlot, m.pass(&.{1}, &.{42}, &.{16}, 5));
    try std.testing.expectError(error.BadDraftPass, m.pass(&.{1}, &.{-1}, &.{0}, 5));
    try std.testing.expectEqual(100, m.dpool.?.absorbed[0]);
}

const CaptureOptions = struct { limit: u64, base: bool };

fn captureOptions(max_frames: ?[]const u8, capture_base: ?[]const u8) !?CaptureOptions {
    const limit = try std.fmt.parseInt(u64, max_frames orelse "5000", 10);
    if (limit == 0) return null;
    const base = capture_base orelse "1";
    if (!std.mem.eql(u8, base, "0") and !std.mem.eql(u8, base, "1")) return error.BadCaptureBase;
    return .{ .limit = limit, .base = base[0] == '1' };
}

test "capture frame limit and optional FP32 bases" {
    try std.testing.expectEqual(CaptureOptions{ .limit = 5000, .base = true }, (try captureOptions(null, null)).?);
    try std.testing.expectEqual(CaptureOptions{ .limit = 3, .base = false }, (try captureOptions("3", "0")).?);
    try std.testing.expect((try captureOptions("0", "ignored")) == null);
    try std.testing.expectError(error.BadCaptureBase, captureOptions(null, "2"));
}

/// Full-vocabulary softmax in a max-shifted frame. Tied maxima represent two tokens.
fn adaptiveWeight(logits: []const f32, omega: f32, threshold: f32) f32 {
    if (threshold == 0) return omega;
    var best: f32 = -std.math.inf(f32);
    var second = best;
    for (logits) |z| {
        second = @max(second, @min(best, z));
        best = @max(best, z);
    }
    if (!std.math.isFinite(best)) return 0;
    if (best == second) return omega;
    const runner_up = @exp(@as(f64, second) - best);
    const gap = 1 - runner_up;
    // Each remaining exponential is at most the runner-up's. This lower bound
    // can certify a confident row without exponentiating the entire vocabulary.
    const max_total = 1 + @as(f64, @floatFromInt(logits.len - 1)) * runner_up;
    if (gap / max_total >= threshold) return 0;
    var total: f64 = 0;
    for (logits) |z| total += @exp(@as(f64, z) - best);
    const margin: f32 = @floatCast(gap / total);
    return if (margin < threshold) omega * (1 - margin) else 0;
}

test "Eq 4 uses the full softmax margin, strict cutoff, and unguided logits" {
    const z = [_]f32{ @log(@as(f32, 4)), @log(@as(f32, 2)), 0, 0 };
    // Probabilities 4/8 and 2/8, so a cutoff of 1/4 is exactly on the boundary.
    try std.testing.expectEqual(@as(f32, 0), adaptiveWeight(&z, 0.5, 0.25));
    const omega = adaptiveWeight(&z, 0.5, 0.3);
    try std.testing.expectApproxEqAbs(@as(f32, 0.375), omega, 1e-6);
    try std.testing.expectEqual(@as(f32, 0.5), adaptiveWeight(&z, 0.5, 0));
    try std.testing.expectEqual(@as(f32, 0.5), adaptiveWeight(&.{ 1000, 1000, 999 }, 0.5, 0.01));
    try std.testing.expectEqual(@as(f32, 0), adaptiveWeight(&.{ -1000, 1000, 0 }, 0.5, 0.9));
    var guided = z;
    const ref = [_]f32{ 0, 3, -1, 1 };
    const Blas = struct {
        fn geam(_: cublas.Handle, a: cublas.Op, b: cublas.Op, width: c_int, rows: c_int, alpha: *const f32, final: u64, lda: c_int, beta: *const f32, reference: u64, ldb: c_int, dst: u64, ldc: c_int) callconv(.c) cublas.Status {
            if (a != .n or b != .n or rows != 1 or width != lda or ldb != ldc or ldc != width or final != dst) return 7;
            const f: [*]f32 = @ptrFromInt(final);
            const r: [*]const f32 = @ptrFromInt(reference);
            for (0..@intCast(width)) |i| f[i] = alpha.* * f[i] + beta.* * r[i];
            return 0;
        }
    };
    var m: Model = undefined;
    m.blas.handle = null;
    m.logit_blend = Blas.geam;
    m.vocab = z.len;
    try m.blendLogits(@intFromPtr(&guided), @intFromPtr(&ref), omega);
    for (z, ref, guided) |f, r, got| try std.testing.expectApproxEqAbs(f + 0.375 * (f - r), got, 1e-6);
}

test "both TP ranks take rank zero's adaptive row decisions and fixed CD has no decision collective" {
    const Fake = struct {
        var calls: usize = 0;
        var leader: [2]f32 = undefined;
        fn sync(_: cuda.abi.Stream) callconv(.c) c_int {
            return 0;
        }
        fn download(dst: ?*anyopaque, src: u64, n: usize) callconv(.c) c_int {
            const out: [*]u8 = @ptrCast(dst.?);
            const in: [*]const u8 = @ptrFromInt(src);
            @memcpy(out[0..n], in[0..n]);
            return 0;
        }
        fn upload(dst: u64, src: ?*const anyopaque, n: usize, _: cuda.abi.Stream) callconv(.c) c_int {
            const out: [*]u8 = @ptrFromInt(dst);
            const in: [*]const u8 = @ptrCast(src.?);
            @memcpy(out[0..n], in[0..n]);
            return 0;
        }
        fn gather(send: u64, recv: u64, count: usize, ty: cuda.nccl.DataType, _: cuda.nccl.Comm, _: cuda.abi.Stream) callconv(.c) c_int {
            std.debug.assert(count == 2 and ty == .f32);
            const src: [*]const f32 = @ptrFromInt(send);
            const dst: [*]f32 = @ptrFromInt(recv);
            if (calls == 0) leader = src[0..2].*;
            @memcpy(dst[0..2], &leader);
            calls += 1;
            return 0;
        }
    };
    Fake.calls = 0;
    var driver: cuda.Driver = undefined;
    driver.api.cuMemcpyDtoH_v2 = Fake.download;
    driver.api.cuMemcpyHtoDAsync_v2 = Fake.upload;
    driver.api.cuStreamSynchronize = Fake.sync;
    const ctx: cuda.Context = .{ .d = &driver, .device = 0, .handle = null };
    var comm: @import("comm.zig").Comm = .{ .lib = undefined, .comm = null, .world = 2, .rank = 0 };
    comm.lib.api.ncclAllGather = Fake.gather;
    var m: Model = undefined;
    m.ctx = &ctx;
    m.stream = .{ .d = &driver, .handle = null };
    m.eng.d = &driver;
    m.eng.s = m.stream;
    m.eng.comm = &comm;
    m.world = 2;
    m.vocab = 3;
    var host: [6]f32 = undefined;
    m.logits = &host;
    var send: [2]f32 = undefined;
    var recv: [4]f32 = undefined;
    m.amax = @intFromPtr(&send);
    m.rd.hg = @intFromPtr(&recv);
    var p: LoopRunParams = .{ .depth = 2, .cd_space = .logits, .cd_omega = 0.5, .cd_margin = 0.2 };
    const logits = [_]f32{ 3, 3, 0, -1, 0, 10 };
    var out: [2]f32 = undefined;
    for (0..2) |rank| {
        m.rank = @intCast(rank);
        try m.logitWeights(if (rank == 0) @intFromPtr(&logits) else 0, p, &out);
        try std.testing.expectEqualSlices(f32, &.{ 0.5, 0 }, &out);
    }
    p.cd_margin = 0;
    try m.logitWeights(0, p, &out);
    try std.testing.expectEqualSlices(f32, &.{ 0.5, 0.5 }, &out);
    try std.testing.expectEqual(@as(usize, 2), Fake.calls);
}

const DraftTapTail = struct { lo: usize, off: usize, keep: usize };

test "loop replay controls preserve short prompts, legacy passes and the minimum decoder window" {
    const def = try LoopReplay.parse(null, null);
    try std.testing.expectEqual(LoopReplay{}, def);
    const wide = try LoopReplay.parse("1", "512");
    const legacy = try LoopReplay.parse("0", "512");
    for ([_]usize{ 1, 16, 127, 128, 512 }) |n| try std.testing.expect(!wide.bounded(2, n -| wide.tail(128, true)));
    try std.testing.expect(wide.bounded(2, 1));
    try std.testing.expect(!wide.bounded(1, 1));
    try std.testing.expect(!legacy.bounded(2, 8192));
    try std.testing.expectEqual(@as(usize, 128), legacy.tail(128, true));
    try std.testing.expectEqual(@as(usize, 128), wide.tail(128, false));
    try std.testing.expectEqual(@as(usize, 128), (try LoopReplay.parse(null, "64")).tail(128, true));
    for ([_][]const u8{ "", "2", "true", "-1" }) |bad| try std.testing.expectError(error.BadLoopReplayCut, LoopReplay.parse(bad, null));
    for ([_][]const u8{ "", "-1", "0x100", "3.5", "18446744073709551616" }) |bad| try std.testing.expectError(error.BadLoopReplayWindow, LoopReplay.parse(null, bad));
}

test "wider recurrent replay absorbs at most the model window from compacted rows across chunks" {
    const r: LoopReplay = .{ .window = 512 };
    const floor = 4103 - r.tail(128, true);
    const absorb = 4103 - 128;
    const a = draftTapTail(floor, 4096 - floor, absorb, 128).?;
    try std.testing.expectEqual(DraftTapTail{ .lo = 3975, .off = 3975 - floor, .keep = 121 }, a);
    try std.testing.expectEqual(DraftTapTail{ .lo = 4096, .off = 0, .keep = 7 }, draftTapTail(4096, 7, absorb, 128).?);
}

// Recurrent prefill can retain the whole chunk for its target SWA rings. The drafter stages
// at most one window of taps, starting at an absolute position at or past the requested replay.
fn draftTapTail(start: usize, rows: usize, absorb_floor: usize, window: usize) ?DraftTapTail {
    const end = start + rows;
    const lo = @max(start, absorb_floor, end -| window);
    if (lo >= end) return null;
    return .{ .lo = lo, .off = lo - start, .keep = end - lo };
}

test "fine checkpoint cuts preserve Engram hashes across boundaries and image spans" {
    const config = @import("config.zig");
    var why: config.Why = .{};
    var c = try config.parse(std.testing.allocator, config.test_config, &why);
    c.engram_vocab = 10;
    c.engram_heads = 1;
    c.engram_pad = 0;
    const h = engram.Hasher.init(c, &.{ 7, 1, 2, 3, 4, 5 }, .{ .{ 3, 5, 7, 9 }, .{ 11, 13, 15, 17 } });
    var ids: [chunk_rows]i32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(i % 5 + 1);
    ids[511] = -1;
    ids[512] = -1;
    const stride = h.layers * h.cols();
    const whole = try std.testing.allocator.alloc(i64, stride * chunk_rows);
    defer std.testing.allocator.free(whole);
    const split = try std.testing.allocator.alloc(i64, stride * chunk_rows);
    defer std.testing.allocator.free(split);
    h.hashes(&ids, 0, ids.len, whole);
    for ([_]usize{ 256, 512, 1024 }) |grid| {
        for (0..2) |rank| try std.testing.expect(engram.PrefillHalf.plan(grid, @intCast(rank), 5120, 20480, 0, 0) == null);
        var start: usize = 0;
        while (start < ids.len) : (start += grid) {
            h.hashes(ids[0 .. start + grid], start, grid, split[start * stride ..][0 .. grid * stride]);
        }
        try std.testing.expectEqualSlices(i64, whole, split);
    }
}

test "wide drafter absorbs only available decoder rows across partial prompt tiles" {
    const end = 4103;
    for ([_]usize{ 128, 256, 512, 1024 }) |w| {
        for ([_]usize{ 128, 512, 2048 }) |decoder_tail| {
            const floor = end - decoder_tail;
            const requested = end - w;
            var next = @max(floor, requested);
            for ([_]usize{ 0, 2048, 4096 }) |start| {
                const chunk_end = @min(end, start + chunk_rows);
                const compact = @min(chunk_end, @max(start, floor));
                const tail = draftTapTail(compact, chunk_end - compact, requested, w) orelse continue;
                try std.testing.expectEqual(next, tail.lo);
                try std.testing.expectEqual(next, compact + tail.off);
                next += tail.keep;
            }
            try std.testing.expectEqual(end, next);
        }
    }
}

test "DSpark prompt tap tail fits one window for every supported chunk size" {
    const window = 128;
    for (1..chunk_rows + 1) |rows| {
        const keep = @min(rows, window);
        const off = rows - keep;
        const expected: DraftTapTail = .{ .lo = off, .off = off, .keep = keep };
        try std.testing.expectEqual(expected, draftTapTail(0, rows, 0, window).?);
        try std.testing.expectEqual(expected, draftTapTail(0, rows, off, window).?);
    }
}

test "DSpark prompt tap tail matches stock replay across chunk and prefix boundaries" {
    const window = 128;
    const Case = struct { total: usize, start: usize, rows: usize, tail: ?DraftTapTail };
    const cases = [_]Case{
        .{ .total = 2100, .start = 0, .rows = 2048, .tail = .{ .lo = 1972, .off = 1972, .keep = 76 } },
        .{ .total = 2100, .start = 2048, .rows = 52, .tail = .{ .lo = 2048, .off = 0, .keep = 52 } },
        .{ .total = 2176, .start = 0, .rows = 2048, .tail = null },
        .{ .total = 2176, .start = 2048, .rows = 128, .tail = .{ .lo = 2048, .off = 0, .keep = 128 } },
        .{ .total = 4096, .start = 0, .rows = 2048, .tail = null },
        .{ .total = 4096, .start = 2048, .rows = 2048, .tail = .{ .lo = 3968, .off = 1920, .keep = 128 } },
        // Resume at the 2048-token prefix before the replay floor, then finish the prompt.
        .{ .total = 4100, .start = 2048, .rows = 2048, .tail = .{ .lo = 3972, .off = 1924, .keep = 124 } },
        .{ .total = 4100, .start = 4096, .rows = 4, .tail = .{ .lo = 4096, .off = 0, .keep = 4 } },
    };
    for (cases) |case| {
        const replay = case.total -| window;
        try std.testing.expectEqual(case.tail, draftTapTail(case.start, case.rows, replay, window));

        // replayCut discards the first rows and compacts the surviving rows to offset zero.
        const first = @max(case.start, replay) - case.start;
        if (first >= case.rows) {
            try std.testing.expect(case.tail == null);
            continue;
        }
        const compacted: DraftTapTail = .{ .lo = case.start + first, .off = 0, .keep = case.rows - first };
        try std.testing.expectEqual(compacted, draftTapTail(case.start + first, case.rows - first, replay, window).?);
        try std.testing.expectEqual(case.tail.?, DraftTapTail{ .lo = compacted.lo, .off = first + compacted.off, .keep = compacted.keep });
    }
}

test "ordinary depth one selects stock and global zero still exercises every requested pass" {
    var m: Model = undefined;
    m.loop_adapter = null;
    try std.testing.expectEqual(LoopRunParams{}, try m.checkLoop(.{}));
    try std.testing.expectError(error.NoLoopAdapter, m.checkLoop(.{ .depth = 2 }));
    m.loop_adapter = @as(loop.Adapter, undefined);
    m.loop_adapter.?.control = false;
    m.loop_adapter.?.is_zero = false;
    try std.testing.expectEqual(LoopRunParams{}, try m.checkLoop(.{ .cd_omega = 0.3, .cd_ref = .first }));
    const recurrent: LoopRunParams = .{ .depth = 3, .cd_omega = 0.3, .cd_ref = .first };
    try std.testing.expectEqual(recurrent, try m.checkLoop(recurrent));
    m.loop_adapter.?.is_zero = true;
    for (1..5) |depth| try std.testing.expectEqual(depth, (try m.checkLoop(.{ .depth = @intCast(depth), .cd_omega = 0.3 })).depth);
}

fn testRingCopy(dst: u64, src: u64, n: usize, _: cuda.abi.Stream) callconv(.c) c_int {
    const out: [*]u8 = @ptrFromInt(dst);
    const in: [*]const u8 = @ptrFromInt(src);
    @memcpy(out[0..n], in[0..n]);
    return cuda.abi.success;
}

test "T=1 to T=2 to T=3 syncs each extra ring once and a fresh fill resets only its slot" {
    var driver: cuda.Driver = undefined;
    driver.api.cuMemcpyDtoDAsync_v2 = testRingCopy;
    var storage: [4][2]u16 = @splat(@splat(0));
    var ptrs: [4]u64 = undefined;
    for (&storage, &ptrs) |*bank, *ptr| ptr.* = @intFromPtr(bank);
    var view: [1]u64 = undefined;
    var m: Model = undefined;
    m.streams = 2;
    m.cfg.window = 1;
    m.cfg.head_dim = 1;
    m.eng.c = &m.cfg;
    m.eng.swa_extra = 0;
    m.eng.d = &driver;
    m.eng.s = .{ .d = &driver, .handle = null };
    m.rings = ptrs[0..1];
    m.ring_view = &view;
    m.loop_state.rings = .{ .first = 0, .end = 1, .extra = ptrs[1..] };
    m.extra_rings_dirty = @splat(0);

    try m.prepareExtraRings(null, .{});
    try m.prepareExtraRings(&.{ 1, 1 }, .{});
    try std.testing.expectEqual([3]u64{ 3, 3, 3 }, m.extra_rings_dirty);
    storage[0][1] = 11;
    try m.prepareExtraRings(&.{1}, .{ .depth = 2 });
    try std.testing.expectEqual([3]u64{ 1, 3, 3 }, m.extra_rings_dirty);
    try std.testing.expectEqual(11, storage[1][1]);
    try std.testing.expectEqual(0, storage[2][1]);
    storage[0][1] = 22;
    try m.prepareExtraRings(&.{1}, .{ .depth = 3 });
    try std.testing.expectEqual([3]u64{ 1, 1, 3 }, m.extra_rings_dirty);
    try std.testing.expectEqual(11, storage[1][1]);
    try std.testing.expectEqual(22, storage[2][1]);
    try std.testing.expectEqual(0, storage[3][1]);

    m.ahead = null;
    m.lead = .{};
    m.eh = null;
    m.spans = .empty;
    m.dpool = null;
    m.w.layers = &.{};
    m.eng.w = &m.w;
    m.caches = .{ .slots = 2, .cap = 16 };
    try m.fillBegin(0, 0);
    try std.testing.expectEqual([3]u64{ 0, 0, 2 }, m.extra_rings_dirty);
    storage[0][1] = 33;
    try m.prepareExtraRings(&.{1}, .{ .depth = 4 });
    try std.testing.expectEqual(33, storage[3][1]);
    try std.testing.expectEqual([3]u64{ 0, 0, 0 }, m.extra_rings_dirty);
}

test "snapshot moves every pass to another slot and leaves the source live" {
    const slack = round.max_rows;
    const rb = (8 + slack) * 2;
    var storage: [5][2][rb]u8 = undefined;
    var ptrs: [5]u64 = undefined;
    for (&storage, &ptrs, 0..) |*bank, *ptr, i| {
        ptr.* = @intFromPtr(bank);
        @memset(&bank[0], @intCast(i + 1));
        @memset(&bank[1], 0xaa);
    }
    var driver: cuda.Driver = undefined;
    driver.api.cuMemcpyDtoDAsync_v2 = testRingCopy;
    const ctx: cuda.Context = .{ .d = &driver, .device = 0, .handle = null };
    var m: Model = undefined;
    m.ctx = &ctx;
    m.stream = .{ .d = &driver, .handle = null };
    m.rings = ptrs[0..2];
    m.extra_rings = ptrs[2..];
    m.caches = .{};
    m.cfg = undefined;
    m.cfg.layers = 2;
    m.cfg.window = 8;
    m.cfg.head_dim = 1;
    m.eng.c = &m.cfg;
    m.eng.swa_extra = slack;
    m.eng.d = &driver;
    m.eng.s = m.stream;
    var snap: [5 * rb]u8 = undefined;
    try std.testing.expectEqual(snap.len, m.snapBytes());
    try m.snapCopy(0, @intFromPtr(&snap), true);
    for (&storage) |*bank| @memset(&bank[0], 0xbb);
    try m.snapCopy(1, @intFromPtr(&snap), false);
    for (&storage, 0..) |*bank, i| {
        for (bank[0]) |b| try std.testing.expectEqual(@as(u8, 0xbb), b);
        for (bank[1]) |b| try std.testing.expectEqual(@as(u8, @intCast(i + 1)), b);
    }

    // A resumed depth-one prefix initializes only the requested zero-gate passes
    // of its destination slot. The next chunk continues with those passes' rings.
    m.loop_state.rings = .{ .first = 1, .end = 2, .extra = m.extra_rings };
    m.fill_slot = 1;
    var view = [_]u64{ ptrs[0] + rb, ptrs[1] + rb };
    m.ring_view = &view;
    m.seed_zero_fill = true;
    try m.seedZeroHistory(3);
    @memset(&storage[1][1], 0xcc);
    try m.seedZeroHistory(3);
    for (storage[2..4]) |bank| {
        for (bank[0]) |b| try std.testing.expectEqual(@as(u8, 0xbb), b);
        for (bank[1]) |b| try std.testing.expectEqual(@as(u8, 2), b);
    }
    for (storage[4][1]) |b| try std.testing.expectEqual(@as(u8, 5), b);
}

test "copyExtent's refusals come before anything is enqueued: pool bounds, parts, ratios, overlap, a stale source" {
    const R = Model.extentRefusal;
    const ratios = [_]usize{ 1, 2 };
    const cap: usize = 16384;
    // valid: replicated (no move), the same extent (a copy onto itself stays as before), an empty copy
    try std.testing.expectEqual(@as(?shard.Move, null), try R(cap, &ratios, null, 0, 4096, 2048, null));
    try std.testing.expectEqual(@as(?shard.Move, null), try R(cap, &ratios, null, 2048, 2048, 2048, null));
    _ = try R(cap, &ratios, null, 0, 14336, 2048, null); // ends exactly at the pool's end
    // bounds: either extent past the pool (no wrap-around through a huge `at`)
    try std.testing.expectError(error.ExtentOutOfPool, R(cap, &ratios, null, 15360, 0, 2048, null));
    try std.testing.expectError(error.ExtentOutOfPool, R(cap, &ratios, null, 0, 15360, 2048, null));
    try std.testing.expectError(error.ExtentOutOfPool, R(cap, &ratios, null, 20000, 0, 0, null));
    try std.testing.expectError(error.ExtentOutOfPool, R(cap, &ratios, null, 2048, 0, std.math.maxInt(usize) - 1024, null));
    // ratios: every source's rows whole
    try std.testing.expectError(error.BadView, R(cap, &ratios, null, 0, 4096, 2047, null));
    try std.testing.expectError(error.BadView, R(cap, &ratios, null, 1, 4096, 2048, null));
    _ = try R(cap, &ratios, null, 0, 1024, 2048, null);
    _ = try R(cap, &ratios, null, 1024, 0, 2048, null);
    _ = try R(cap, &ratios, null, 0, 2048, 2048, null); // adjacent: fine
    // sharded (two 8192-position parts): within a part the owner copies, across parts rank 0 sends to rank 1
    const sh = try shard.Shard.init(0, 2, cap, 48);
    try std.testing.expectError(error.ExtentsOverlap, R(cap, &ratios, sh, 0, 1024, 2048, null));
    try std.testing.expectError(error.ExtentsOverlap, R(cap, &ratios, sh, 1024, 0, 2048, null));
    try std.testing.expectEqual(shard.Move{ .local = .{ .from = 0, .to = 4096 } }, (try R(cap, &ratios, sh, 0, 4096, 2048, null)).?);
    try std.testing.expectEqual(shard.Move{ .send = .{ .from = 0, .peer = 1 } }, (try R(cap, &ratios, sh, 0, 8192, 2048, null)).?);
    try std.testing.expectError(error.CrossesPart, R(cap, &ratios, sh, 7168, 0, 2048, null));
    // a source pinned at its generation: refused once its rows changed, or when the pin does not cover them
    var gens = try Model.spill.Generations.init(std.testing.allocator, cap, 2048);
    defer gens.deinit(std.testing.allocator);
    const pin: Model.ExtentPin = .{ .gens = &gens, .src = try gens.pin(4096, 8192) };
    _ = try R(cap, &ratios, null, 4096, 0, 4096, pin);
    try std.testing.expectError(error.StaleExtent, R(cap, &ratios, null, 4096, 10240, 6144, pin)); // past the pin
    try std.testing.expectError(error.StaleExtent, R(cap, &ratios, null, 2048, 8192, 2048, pin)); // before it
    gens.bump(6000, 6001); // a stream wrote over one of its rows
    try std.testing.expectError(error.StaleExtent, R(cap, &ratios, null, 4096, 0, 4096, pin));
    try std.testing.expectError(error.StaleExtent, R(cap, &ratios, null, 4096, 4608, 4096, pin));
    // bounds come first, then the parts, then the ratios (each refusal alike on every rank)
    try std.testing.expectError(error.ExtentOutOfPool, R(cap, &ratios, sh, 15360, 7168, 2047, null));
    try std.testing.expectError(error.CrossesPart, R(cap, &ratios, sh, 7168, 0, 2047, null));
}

test "copySpan shifts both ways in whole disjoint FIFO copies at ratios one and two" {
    const Copier = struct {
        var calls: usize = 0;
        fn copy(dst: u64, src: u64, bytes: usize, stream: cuda.abi.Stream) callconv(.c) c_int {
            std.debug.assert(stream == null and bytes > 0 and (dst + bytes <= src or src + bytes <= dst));
            calls += 1;
            @memcpy(@as([*]u8, @ptrFromInt(dst))[0..bytes], @as([*]const u8, @ptrFromInt(src))[0..bytes]);
            return cuda.abi.success;
        }
    };
    var driver: cuda.Driver = undefined;
    driver.api.cuMemcpyDtoDAsync_v2 = Copier.copy;
    const ctx: cuda.Context = .{ .d = &driver, .device = 0, .handle = null };
    var m: Model = undefined;
    m.ctx = &ctx;
    m.stream = .{ .d = &driver, .handle = null };
    const row = 7;
    var data: [9216 * row]u8 = undefined;
    const plane = @intFromPtr(&data);
    for ([_]usize{ 1, 2 }) |ratio| {
        for ([_][3]usize{ .{ 512, 0, 8192 }, .{ 0, 512, 8192 }, .{ 6, 0, 20 }, .{ 0, 6, 20 }, .{ 2, 0, 16 }, .{ 0, 2, 16 }, .{ 0, 512, 512 }, .{ 512, 0, 0 }, .{ 2, 2, 20 } }) |case| {
            const from, const to, const n = case;
            for (&data, 0..) |*byte, i| byte.* = @intCast(i % 251);
            var expected = data;
            const bytes = n / ratio * row;
            @memcpy(expected[to / ratio * row ..][0..bytes], data[from / ratio * row ..][0..bytes]);
            Copier.calls = 0;
            try m.copySpan(plane, from / ratio, to / ratio, n / ratio, row);
            const gap = @max(from, to) - @min(from, to);
            try std.testing.expectEqual(if (gap == 0) 0 else (n + gap - 1) / gap, Copier.calls);
            try std.testing.expectEqualSlices(u8, &expected, &data);
        }
    }
}

test "pickWindow: --context wins and must match TF_DS_WINDOW; a follower takes TF_DS_WINDOW, else rank 0's" {
    try std.testing.expectEqual(@as(?usize, 1048576), try Model.pickWindow(1048576, 2101248, null));
    try std.testing.expectEqual(@as(?usize, 1048576), try Model.pickWindow(1048576, 2101248, "1048576"));
    try std.testing.expectEqual(@as(?usize, 1048576), try Model.pickWindow(1048576, 2101248, " "));
    try std.testing.expectError(error.BadWindow, Model.pickWindow(1048576, 2101248, "65536"));
    try std.testing.expectError(error.BadWindow, Model.pickWindow(null, 2101248, "x"));
    try std.testing.expectEqual(@as(?usize, 65536), try Model.pickWindow(null, 2101248, "65536"));
    try std.testing.expectEqual(@as(?usize, 2101248), try Model.pickWindow(null, 2101248, "9999999")); // never past the pool
    try std.testing.expectEqual(@as(?usize, null), try Model.pickWindow(null, 2101248, null));
}
