//! A prompt chunk's forward on one TP rank, the served build's Model._forward_k (model.py) step by step on the served
//! build's kernels: the streams of the chunk's tokens (embed_init), then a layer at a time the attention mixes (hc_pre, or
//! hc_pre_pf with the previous layer's gathered MoE partials posted first), attention (attention_k), the gather of its
//! partials, the FFN mixes with that post fused in (hc_pre_pf), the MoE and its gather, whose post goes into the next
//! layer's mixes (switch "hc_pf2"); before an Engram layer's mixes, its Engram (engram_apply). Compressed layers
//! (ratio 1, 2): a kv source's compressor and index keys into the caches (kv_source_update), the indexer's top-k
//! (prompt_keys: scored keys and the selection; from the candidate source on: fp32 scores and topk_indices), and the
//! sparse attention over the window (a later chunk's first keys from the ring) and the selected latents. Decode-sized
//! rows (1..128) take the grouped EXL3 linears. With replay (bounded replay prefill) the decoder's first layer cuts the
//! chunk to its rows at or past replay (replayCut); DSpark taps (tap) and the head on the last row (head) end it.
//! Not yet: ring mode (verify windows), a pool that leaves blocks out, a chunk starting inside a compressor group;
//! those return error.NotPortedYet.
const std = @import("std");
const mhc = @import("mhc_cuda.zig");
const wsp = @import("wsp.zig");
const cuda = @import("cuda");
const Config = @import("config.zig").Config;
const weights = @import("weights.zig");
const tri = @import("tri.zig");
const tri_basic = @import("tri_basic.zig");
const tri_hc = @import("tri_hc.zig");
const tri_norm = @import("tri_norm.zig");
const tri_attn = @import("tri_attn.zig");
const tri_markov = @import("tri_markov.zig");
const exl3_prefill = @import("exl3_prefill.zig");
const exl3_experts = @import("exl3_experts.zig");
const tfq3 = @import("tfq3.zig");
pub const loop = @import("loop.zig");
const exl3_experts2d = @import("exl3_experts2d.zig");
const ops = @import("ops.zig");
const cublas = @import("cublas.zig");
const comm = @import("comm.zig");
const engram = @import("engram.zig");
const engram_io = @import("engram_io.zig");
const engram_aio = @import("engram_aio.zig");
const exact = @import("exact.zig");
const tri_index = @import("tri_index.zig");
const exl3_linear = @import("exl3_linear.zig");
const prompt2d = @import("prompt2d.zig");
const rdma = @import("rdma.zig");
const shard = @import("shard.zig");
const shard_ops = @import("shard_ops.zig");
const prompt_rows = @import("prompt_rows.zig");

comptime {
    std.debug.assert(prompt_rows.default_window == exl3_experts.exact_rows and prompt_rows.max_window == exl3_experts.max_window_rows);
}

/// The indexer's [rows, n_comp] keys a row block holds at most (model.py: rb * n_comp <= 2^26 / 4 past 16 rows).
const key_elems: usize = 1 << 24;
/// A row block's rows at most where the layers before the candidate source prune (prunes: n_comp > 32,768, so rb =
/// 2^26 / (4 n_comp) < 512).
const pruned_rows: usize = 512;

/// model.py's RING_EXTRA: window ring slots beyond the window (a verify window never clobbers a key it reads).
pub const ring_extra = 16;
/// model.py's RAW: per-position compressor inputs kept (a ratio-2 group's earlier row for the next chunk).
pub const raw_rows = 64;

/// Device memory carved in 256-byte aligned pieces from blocks allocated as it grows, all freed together: the first
/// block init's size, then blocks of `block` bytes; a piece of `own` bytes or more takes a block of its own (the
/// pool's caches), so a pool of any size costs what its pieces take plus at most one block. `used`: the pieces'
/// bytes; `reserved`: the blocks'.
pub const Arena = struct {
    d: *const cuda.Driver,
    blocks: [max_blocks]cuda.DeviceBuffer = undefined,
    n: usize = 0,
    cur: ?usize = null, // the block small pieces come from
    at: usize = 0, // its next free byte
    used: usize = 0,
    reserved: usize = 0,

    const max_blocks = 1024;
    const block: usize = 256 << 20;
    const own: usize = 64 << 20;

    pub fn init(d: *const cuda.Driver, bytes: usize) !Arena {
        var a: Arena = .{ .d = d };
        if (bytes > 0) {
            a.cur = try a.grow(bytes);
            a.at = 0;
        }
        return a;
    }

    fn grow(a: *Arena, bytes: usize) !usize {
        if (a.n == max_blocks) return error.ArenaFull;
        a.blocks[a.n] = try cuda.DeviceBuffer.alloc(a.d, bytes);
        a.reserved += bytes;
        a.n += 1;
        return a.n - 1;
    }

    pub fn deinit(a: *Arena) void {
        for (a.blocks[0..a.n]) |*b| b.free();
        a.n = 0;
    }

    pub fn take(a: *Arena, bytes: usize) !u64 {
        if (bytes >= own) {
            const i = try a.grow(std.mem.alignForward(usize, bytes, 256));
            a.used += bytes;
            return a.blocks[i].ptr;
        }
        var at = std.mem.alignForward(usize, a.at, 256);
        if (a.cur == null or at + bytes > a.blocks[a.cur.?].len) {
            a.cur = try a.grow(block);
            at = 0;
        }
        a.at = at + bytes;
        a.used += bytes;
        return a.blocks[a.cur.?].ptr + at;
    }
};

/// A RoPE kind's tables on the device: cos, sin fp32 [rows, rope_dim / 2] (ops.RopeTables' rows).
pub const Rope = struct { cos: u64, sin: u64 };

/// Every device pointer starts one layer's complete bank of stream slots.
pub const PassRings = struct {
    first: usize,
    end: usize,
    extra: []const u64,

    pub fn base(r: PassRings, stock: u64, pass: usize, li: usize) u64 {
        if (pass == 0) return stock;
        std.debug.assert(li >= r.first and li < r.end);
        return r.extra[(pass - 1) * (r.end - r.first) + li - r.first];
    }
};

test "SWA rings isolate every recurrent layer, pass and stream across chunk resumes" {
    const banks = [_]u64{ 100, 200, 300, 400, 500, 600 };
    const r: PassRings = .{ .first = 24, .end = 26, .extra = &banks };
    var seen = std.AutoHashMap(u64, void).init(std.testing.allocator);
    defer seen.deinit();
    for (0..4) |pass| for (24..26) |li| {
        for (0..4) |slot| {
            const address = r.base(1000 * li, pass, li) + slot * 16;
            try std.testing.expect(!(try seen.getOrPut(address)).found_existing);
            if (pass > 0) try std.testing.expectEqual(banks[(pass - 1) * 2 + li - 24] + slot * 16, address);
        }
    };
}

pub const Recurrent = struct {
    adapter: *const loop.Adapter,
    scratch: loop.Scratch,
    rings: PassRings,
    anchor: u64,
    anchor_pre: u64,
    cd_ref: u64,
    topk: u64, // only for a core whose first layer reuses the prelude's selection
    max_depth: u8,
    epilogue: tfq3.LoopEpilogue,

    pub fn save(r: *const Recurrent, e: *const Engine, rows: usize, h: u64, pre: u64, idx: u64, kk: usize) !void {
        try copy(e, h, r.anchor, rows * e.c.hc * e.c.hidden * 2);
        try copy(e, pre, r.anchor_pre, rows * e.c.hc * 4);
        if (r.topk != 0 and kk != 0) try copy(e, idx, r.topk, rows * kk * 8);
    }

    /// h contains the materialized previous pass. Its spare is distinct from both entry inputs.
    pub fn enter(r: *const Recurrent, e: *const Engine, p: usize, rows: usize, h: *u64, spare: *u64, pre: u64, idx: u64, kk: usize) !void {
        if (r.topk != 0 and kk != 0) try copy(e, r.topk, idx, rows * kk * 8);
        try loop.applyEntry(r.adapter, r.scratch, e.s, p, @intCast(rows), r.anchor, h.*, spare.*);
        std.mem.swap(u64, h, spare);
        try copy(e, r.anchor_pre, pre, rows * e.c.hc * 4);
    }

    pub fn finishPass(r: *const Recurrent, e: *const Engine, params: loop.LoopRunParams, p: usize, rows: usize, h: *u64, spare: *u64) !void {
        if (!params.cdActive()) return;
        if (p + 1 == params.depth) {
            if (r.scratch.copy_exact) {
                const stride = e.c.hc * e.c.hidden * 2;
                for (0..rows) |i| try loop.applyLoopCd(r.adapter, e.s, params, 1, h.* + i * stride, r.cd_ref + i * stride, spare.* + i * stride);
            } else try loop.applyLoopCd(r.adapter, e.s, params, @intCast(rows), h.*, r.cd_ref, spare.*);
            std.mem.swap(u64, h, spare);
        } else if (p == (if (params.cd_ref == .first) @as(usize, 0) else @as(usize, params.depth) - 2)) {
            try copy(e, h.*, r.cd_ref, rows * e.c.hc * e.c.hidden * 2);
        }
    }
};

test "re-entry restores the immutable anchor, lag and inherited index selection" {
    const Copier = struct {
        fn run(dst: u64, src: u64, n: usize, _: cuda.abi.Stream) callconv(.c) c_int {
            const out: [*]u8 = @ptrFromInt(dst);
            const in: [*]const u8 = @ptrFromInt(src);
            @memcpy(out[0..n], in[0..n]);
            return cuda.abi.success;
        }
    };
    var drv: cuda.Driver = undefined;
    drv.api.cuMemcpyDtoDAsync_v2 = Copier.run;
    var c: Config = undefined;
    c.hc = 4;
    c.hidden = 5120;
    var e: Engine = undefined;
    e.d = &drv;
    e.s = .{ .d = &drv, .handle = null };
    e.c = &c;
    var buffers: [4][4 * 5120]u16 = undefined;
    var pre: [4]u32 = .{ 0x3f800000, 0x3f000000, 0, 0x80000000 };
    var saved_pre: [4]u32 = undefined;
    var idx: [3]i64 = .{ 16, 2, -1 };
    var saved_idx: [3]i64 = undefined;
    var ad: loop.Adapter = undefined;
    ad.passes = 3;
    ad.is_zero = true;
    for (&ad.entries) |*entry| entry.is_zero = true;
    var r: Recurrent = undefined;
    r.adapter = &ad;
    r.scratch.capacity = 1;
    r.scratch.copy_exact = false;
    r.anchor = @intFromPtr(&buffers[2]);
    r.cd_ref = @intFromPtr(&buffers[3]);
    r.anchor_pre = @intFromPtr(&saved_pre);
    r.topk = @intFromPtr(&saved_idx);
    var h = @intFromPtr(&buffers[0]);
    var spare = @intFromPtr(&buffers[1]);
    for (&buffers[0], 0..) |*word, j| word.* = @truncate(j * 53);
    try r.save(&e, 1, h, @intFromPtr(&pre), @intFromPtr(&idx), idx.len);
    const params: loop.LoopRunParams = .{ .depth = 4, .cd_omega = 0.3, .cd_ref = .prev };
    for (0..params.depth) |pass| {
        if (pass > 0) {
            try r.enter(&e, pass, 1, &h, &spare, @intFromPtr(&pre), @intFromPtr(&idx), idx.len);
            const actual: *const [4 * 5120]u16 = @ptrFromInt(h);
            try std.testing.expectEqualSlices(u16, &buffers[2], actual);
            try std.testing.expectEqualSlices(u32, &saved_pre, &pre);
            try std.testing.expectEqualSlices(i64, &.{ 16, 2, -1 }, &idx);
        }
        // Stand in for a core that overwrites all three live inputs in place.
        const live: *[4 * 5120]u16 = @ptrFromInt(h);
        @memset(live, @intCast(pass + 1));
        @memset(&pre, 0);
        @memset(&idx, 99);
        try r.finishPass(&e, params, pass, 1, &h, &spare);
    }
    try std.testing.expectEqual(@as(u16, 3), buffers[3][0]);
    const final: *const u16 = @ptrFromInt(h);
    try std.testing.expectEqual(@as(u16, 4), final.*);
}

pub fn addLoopInputs(e: *const Engine, li: usize, n: usize, x: u64, qa: u64, kv: u64) !void {
    const r = e.recurrent.?;
    const l = &r.adapter.layers[li];
    try loop.addLoraQkv(r.adapter, r.scratch, e.s, l, @intCast(n), x, qa, kv);
}

pub fn loopQ(e: *const Engine, li: usize, n: usize, qr: u64, q: u64, pos: u64, rope: Rope) !void {
    const r = e.recurrent.?;
    try loop.addLoraWqBWithRope(r.adapter, r.scratch, e.s, &r.adapter.layers[li], @intCast(n), .{ .ptr = qr }, q, .{ .cos = rope.cos, .sin = rope.sin, .pos = pos, .head_dim = @intCast(e.c.head_dim), .rd = @intCast(e.c.rope_dim) });
}

pub fn loopWoA(e: *const Engine, li: usize, n: usize, x: u64, u: u64, suh: u64, xb: u64) !void {
    const r = e.recurrent.?;
    try loop.addLoraWoA(r.adapter, r.scratch, e.s, &r.adapter.layers[li], @intCast(n), .{ .ptr = x, .dtype = .bf16 }, u, if (xb != 0) .{ .suh = suh, .xb = xb } else null);
}

pub fn loopWoB(e: *const Engine, li: usize, n: usize, u: u64, pa: u64) !void {
    const r = e.recurrent.?;
    try loop.addLoraF32(r.adapter, r.scratch, e.s, &r.adapter.layers[li], .wo_b, @intCast(n), .{ .ptr = u }, .{ .ptr = pa });
}

pub fn copy(e: *const Engine, src: u64, dst: u64, bytes: usize) !void {
    try e.d.check(e.d.api.cuMemcpyDtoDAsync_v2(dst, src, bytes, e.s.handle), "cuMemcpyDtoDAsync");
}

fn enabled(comptime name: [:0]const u8) bool {
    return std.mem.eql(u8, std.mem.span(std.c.getenv(name) orelse return false), "1");
}

/// TF_DS_ENGRAM_ASYNC_COMM=1: dedicated stream + ordering events for overlapping Engram RoCE AllGather with MoE.
pub const EngramAsync = struct {
    s: cuda.Stream,
    start: cuda.Event,
    done: cuda.Event,

    pub fn init(d: *const cuda.Driver) !EngramAsync {
        var s = try cuda.Stream.init(d, true);
        errdefer s.deinit();
        var start = try cuda.Event.init(d, false);
        errdefer start.deinit();
        const done = try cuda.Event.init(d, false);
        return .{ .s = s, .start = start, .done = done };
    }

    pub fn deinit(ea: *EngramAsync) void {
        ea.done.deinit();
        ea.start.deinit();
        ea.s.deinit();
        ea.* = undefined;
    }
};

pub const GatherFormat = mhc.GatherFormat;

/// State of an Engram layer whose upload + projection + async AllGather were staged during the preceding layer.
pub const EngramStaged = struct {
    li: usize,
    start: usize,
    n: usize,
    fmt: GatherFormat,
    waited: bool = false,
};

/// What a chunk's steps run on: one rank's weights, kernels, stream and gather.
pub const Engine = struct {
    recurrent: ?*const Recurrent = null,
    wsp_dump: ?*wsp.Dumper = null,
    wsp_out: ?*wsp.Dumper = null,
    wsp_gains: ?*const wsp.LoopGains = null,
    loop_shared: [40]?[3]weights.Linear = @splat(null),
    d: *const cuda.Driver,
    s: cuda.Stream,
    t: tri.Tri,
    blas: *const cublas.Blas,
    comm: *const comm.Comm,
    pf: *const exl3_prefill.Kernels,
    sparse_mla_pf: ?cuda.Function = null,
    sparse_mla_pf_grid_y: u32 = 2,
    sparse_mla_pf_block_x: u32 = 256,
    sparse_mla_pf_shared: u32 = 0,
    index_score: ?*const tri_index.NativeScore = null,
    pf_lanes: ?*const exl3_prefill.Kernels = null, // same rot_in; only the unpack table differs
    lin: *const exl3_linear.Kernels,
    ex: *const exl3_experts.Kernels,
    router: ?*const @import("router_cuda.zig").Router = null,
    ops: *const ops.Ops,
    exact: *const exact.Exact,
    c: *const Config,
    w: *const weights.Weights,
    world: usize,
    plain: Rope,
    compressed: Rope,
    mhc_dec: ?*const mhc.Kernels = null,
    mhc_pf: ?*const mhc.Kernels = null,
    mhc_defer: bool = false,
    copy_exact: bool = false,
    swa_extra: usize = ring_extra,
    draft_window: usize = 0, // model-lifetime DSpark override; zero uses c.window
    round_rows: usize = 16, // a concurrent round's rows at most (TF_DS_ROUND_ROWS; round.max_rows at most)
    plain_cap: usize = 0, // baseline round capacity for cuBLAS shape selection
    plain_rows: usize = 0, // a mixed pack's plain linear runs over at least these rows (TF_DS_PLAIN_ROWS; model.zig sets it)
    window_rows: usize = prompt_rows.default_window, // a chunk under these rows takes the MoE decode window (TF_DS_PROMPT_WINDOW_ROWS)
    gemm_rows: usize = prompt_rows.default_gemm, // a chunk over these rows takes the prefill GEMM (TF_DS_PROMPT_GEMM_ROWS)
    two: ?*const prompt2d.Two = null, // a node of the four-node 2D split (prompt2d.zig); `world` stays TP2's
    ring: ?*rdma.Ring = null, // TP2: the decode-size all-gathers over the RDMA ring (the served lane's), else NCCL
    kv: ?*shard_ops.KvShard = null, // TF_DS_KV_SHARD: the parts, the decode mode, the fetch kernels (null: replicated)
    tq: ?*const tfq3.Engine = null, // arm T (TF_DS_TFQ3_DIR): the TFQ3 layers' kernels and scratch (null: production)
    engram_async: ?EngramAsync = null, // TF_DS_ENGRAM_ASYNC_COMM=1: overlap L1/L14 Engram AllGather with L0/L13 MoE
    pf_gather_fmt: GatherFormat = .f32, // TF_DS_PF_GATHER_BF16=1 (.bf16) or TF_DS_PF_GATHER_FP16=1 (.f16_s16)

    /// A decode-size all-gather of `count` fp32 a rank into `dst`, rank after rank: the RDMA ring when the engine has
    /// one and the slice fits a slot (whole float4s), else NCCL. The same bytes either way.
    pub fn gatherF32(e: *const Engine, src: u64, dst: u64, count: usize) !void {
        if (e.ring) |r| if (count % 4 == 0 and count * 4 <= r.s.max_bytes) return r.gather(e.s, src, @intCast(count / 4), dst);
        return e.comm.allGather(src, dst, count, .f32, e.s);
    }

    pub fn heads(e: *const Engine) usize {
        if (e.two) |t| return t.heads;
        return e.c.heads / e.world;
    }

    pub fn slots(e: *const Engine) usize {
        return e.c.top_k + 1;
    }

    /// A sequence's window ring for one layer: bf16 [window + RING_EXTRA, head_dim].
    pub fn ringBytes(e: *const Engine) usize {
        return (e.c.window + e.swa_extra) * e.c.head_dim * 2;
    }
};

/// A prompt chunk's buffers for up to `cap` rows (model.py _forward_k's and its steps' torch.empty's).
/// An image span of the prompt: positions [at, at + len), its rows from row `row` of the image rows buffer.
pub const Span = struct { at: usize, len: usize, row: usize };

/// The rows [r0, r1) of the chunk (relative to its start) a span covers, if any.
fn overlap(sp: Span, start: usize, n: usize) ?[2]usize {
    const lo = @max(sp.at, start);
    const hi = @min(sp.at + sp.len, start + n);
    return if (lo < hi) .{ lo - start, hi - start } else null;
}

pub const Chunk = struct {
    window_store: bool = false,
    staged_window: ?Window = null,
    strict_replay_floor: bool = false, // bounded recurrent prefill can restore encoder-only snapshots
    cap: usize,
    spans: []const Span = &.{}, // the prompt's image spans (absolute positions)
    img_rows: u64 = 0, // bf16 [span tokens, D]: their rows
    pick_vl: u64 = 0, // int32 [cap, slots]: the routing of span rows with the image bias, before it joins pick
    wts_vl: u64 = 0, // fp32 [cap, slots]
    n: usize = 0,
    start: usize = 0,
    ids: u64, // int64 [cap]
    pos: u64, // int64 [n]: start .. start + n (after a replay cut a view into pos0, pos[first:])
    pos0: u64, // int64 [cap]: the chunk's positions as begin() wrote them
    pos1: u64 = 0, // int64 [cap]: a replay cut's positions moved to a 16-byte boundary (replayCut)
    h: u64, // bf16 [cap, hc, D]: the streams
    h_alt: u64, // their second buffer (hc_pre_pf writes the posted streams there)
    x: u64, // bf16 [cap, D]: a block's input rows
    mhc_cnt: u64,
    mhc_prefill: ?mhc.Kernels = null, // borrows the engine module
    part: u64, // fp32 [cap * HC_BLOCKS * 32]
    pre: u64, // fp32 [cap, hc]: the layer's input pre (the previous layer's FFN pre_out)
    pre_a: u64, // fp32 [cap, hc]
    pre_f: u64, // fp32 [cap, hc]
    post: u64, // fp32 [cap, hc]
    comb: u64, // fp32 [cap, hc, hc]
    // attention
    qa: u64, // bf16 [cap, q_lora]
    y: u64, // bf16 [cap, head_dim]
    qr: u64, // bf16 [cap, q_lora]
    q: u64, // bf16 [cap, heads, head_dim]
    wsrc: u64, // bf16 [window - 1 + cap, head_dim]
    wlo: u64, // int64 [1]
    o: u64, // bf16 [cap, heads, head_dim]
    u: u64, // bf16 [cap, groups * o_lora]
    pa: u64, // fp32 [cap, D]: the attention partial
    ga: u64, // fp32 [world, cap, D]: its gather
    neg: u64, // int64 [cap], -1 in the reference path, or the kept tail's slots under TF_DS_PREFILL_RING_STORE
    ring_idx: u64, // int64 [ring]
    rslot: u64 = 0, // int64 [RING_EXTRA]: ring mode's slots, pos % R
    pm_: u64 = 0, // fp32 [16, heads, 8]: the split attention's partials (ring mode's rows)
    pl_: u64 = 0,
    po_: u64 = 0, // fp32 [16, heads, 8, head_dim]
    invalid: u64, // uint32 [1]
    // compressed layers
    kvc: u64 = 0, // fp32 [cap, head_dim]: the compressor's kv projection
    scc: u64 = 0, // fp32 [cap, head_dim]: its gate scores
    lat: u64 = 0, // bf16 [cap, head_dim]: the compressed latents
    lat2: u64 = 0, // bf16 [cap, head_dim]: their RoPE'd copy (the cache's)
    ik: u64 = 0, // bf16 [cap, index_head_dim]: the index keys
    groups: u64 = 0, // int64 [cap]: the new latents' groups
    gpos: u64 = 0, // int64 [cap]: their positions (group * ratio)
    raw_idx: u64 = 0, // int64 [RAW]
    iq: u64 = 0, // bf16 [cap, index_heads * index_head_dim]
    iq4: u64 = 0, // bf16 [cap, index_heads * index_head_dim]: fp4_qd's bytes
    wl: u64 = 0, // fp32 [cap, index_heads]
    iw: u64 = 0, // bf16 [cap, index_heads]: the heads' weights
    vis: u64 = 0, // int64 [cap]: compressed entries a row sees
    vis_blk: u64 = 0, // int64 [cap]: an indexer row block's vis when its view of vis is not 16-byte aligned
    keys: u64 = 0, // int64 [rows of a block, n_comp]: at most key_elems
    score: u64 = 0, // fp32 [rows of a block, n_comp]: the candidate pool's layers' index scores
    tmax: u64 = 0, // int64 [rows of a block, cdiv(n_comp, 64)]
    cidx: u64 = 0, // int64 [cap, index_topk]: the selected latents
    max_comp: usize = 0,
    // the candidate pool past candidate_blocks blocks (model.py _candidates, apply_candidates): the chunk's block mask
    // (u8 [cap, pool_ms]), a row block's block maxima (fp32) and their top blocks (int64 [rows, candidate_blocks]), a
    // row's every_vis (no mask); the layers before the candidate source's pruned selection (tpos, cand: up to
    // pruned_rows rows)
    pool: u64 = 0,
    pool_ms: usize = 0,
    bmax: u64 = 0,
    pidx: u64 = 0,
    every: u64 = 0,
    pbufs: tri_index.PrunedBufs = .{ .tpos = 0, .cand = 0, .every = 0 },
    // MoE
    xf: u64, // fp32 [cap, D]
    gate_f: u64, // fp32 [experts, D]
    logits: u64, // fp32 [cap, experts]
    pick: u64, // int32 [cap, slots]
    wts: u64, // fp32 [cap, slots]
    pm: u64, // fp32 [cap, D]: the MoE partial
    gm: u64, // fp32 [world, cap, D]: its gather (the pending post)
    xs: exl3_experts.Scratch,
    // Model._moe_scratch's decode scratch: windows under 64 rows (a prompt's small chunk, every decode round), one for
    // every layer of the same slots and experts, its epoch carried from call to call
    xsd: exl3_experts.DecodeScratch,
    router_count: u64,
    gl: u64, // fp32 [16, D / 256, experts]: rowmm_gate's chunk sums (chunks of up to 16 rows)
    cidxp: u64 = 0, // int64 [cap, index_topk + 16]: the selection padded with -1 to whole 16-column tiles
    // Engram (zero when no layer has it)
    eb: u64 = 0, // bf16 [cap, cols * engram_head_dim]: the rows read
    ek: u64 = 0, // fp32 [cap, hc * D + D]: their projection, this rank's columns
    ekg: u64 = 0, // fp32 [world, cap, hc * D + D]: its gather
    kv: u64 = 0, // bf16 [cap, hc * D + D]: the ranks' sum
    ws: exl3_prefill.Workspace,
    blas_ws: u64, // cuBLAS workspace
    // the grouped EXL3 linears of decode-sized rows (1..128): rotated rows, split-K partials, each layer's counters
    gxh: u64 = 0, // fp16 [128, the largest group's sum of K]
    gz: u64 = 0, // fp32 [the largest group's split-K partials at 128 rows]
    plain_tmp: u64 = 0, // bf16 [cap, the widest plain linear's N]: a plain linear's result when the caller wants fp32
    counters: [640]Counter = undefined,
    n_counters: usize = 0,
    ktop: u64 = 0, // int64 [cap, index_topk]: torch's top-k values for _topk_finish
    // the DSpark taps and the head
    taps: u64 = 0, // bf16 [taps, cap, D]: each tap layer's mean of the streams (Model.forward's taps)
    head_x: u64 = 0, // bf16 [1, D]: collapse_norm of the last row
    head_l: u64 = 0, // fp32 [1, this rank's vocabulary columns]: its logits
    head_g: u64 = 0, // fp32 [world, 1, columns]: their gather (the prompt's logits, rank after rank)
    pending: bool = false, // gm holds a MoE gather whose post is not in h yet
    pending_fmt: GatherFormat = .f32, // format of pending gm partials [2, n, D]
    pa_fmt: GatherFormat = .f32, // format written to pa by attentionImpl
    ga_fmt: GatherFormat = .f32, // format of ga partials [2, n, D]
    engram_staged: ?EngramStaged = null, // async Engram AllGather staged during preceding layer
    // TF_DS_KV_SHARD (useShard): a prompt block's fetched rows (sf_rows of them: codes [sf_rows, head_dim / 2], scales
    // [sf_rows, head_dim / 16]; the owner packs into them and sends, the other rank receives into them) and the block's
    // picks renumbered to them (int64 [cap, index_topk + 16])
    sf_codes: u64 = 0,
    sf_scales: u64 = 0,
    sf_idx: u64 = 0,
    sf_rows: usize = 0,
    // the union's marks and their prefix sums (int32 [sf_cum_rows]: a compressed row a position at most) and the scan's
    // segment sums with the count after them (int32 [shard_ops.scan_segs + 1])
    sf_cum: u64 = 0,
    sf_cum_rows: usize = 0,
    sf_sums: u64 = 0,

    /// Every buffer for `cap` rows from `a`, the compressed layers' for chunks ending by position `tokens`; the scratch
    /// the served build zeros (or fills with -1) is set the same.
    pub fn init(e: *const Engine, a: *Arena, cap: usize, tokens: usize) !Chunk {
        const c = e.c;
        const d = c.hidden;
        const hc = c.hc;
        const l0 = e.w.layers[0];
        const hl = e.heads();
        const hd = c.head_dim;
        const groups = l0.groups;
        const o_lora = l0.wo_a[0].n;
        // the widest layer's experts (a TFQ3 layer holds its shared expert alone; production: every layer alike)
        var ex = l0.experts;
        for (e.w.layers) |lay| if (lay.experts.count > ex.count) {
            ex = lay.experts;
        };
        const sl = e.slots();
        var ch: Chunk = undefined;
        ch.window_store = enabled("TF_DS_PREFILL_RING_STORE");
        ch.staged_window = null;
        ch.strict_replay_floor = false;
        ch.pool = 0;
        ch.pool_ms = 0;
        ch.spans = &.{};
        ch.img_rows = 0;
        ch.sf_codes = 0;
        ch.sf_scales = 0;
        ch.sf_idx = 0;
        ch.sf_rows = 0;
        ch.sf_cum = 0;
        ch.sf_cum_rows = 0;
        ch.sf_sums = 0;
        ch.cap = cap;
        ch.n = 0;
        ch.start = 0;
        ch.pending = false;
        ch.pending_fmt = .f32;
        ch.pa_fmt = .f32;
        ch.ga_fmt = .f32;
        ch.engram_staged = null;
        ch.ids = try a.take(cap * 8);
        ch.pos0 = try a.take(cap * 8);
        ch.pos1 = try a.take(cap * 8);
        ch.pos = ch.pos0;
        ch.h = try a.take(cap * hc * d * 2);
        ch.h_alt = try a.take(cap * hc * d * 2);
        ch.x = try a.take(cap * d * 2);
        ch.part = try a.take(cap * tri_basic.hc_blocks * 32 * 4);
        ch.mhc_cnt = 0;
        ch.mhc_prefill = null;
        if (e.mhc_pf) |k| if (mhc.supported(.prefill, cap)) {
            ch.mhc_prefill = try prefillMhcKernels(k.*);
            const bytes = mhc.counterBytes(.prefill, cap);
            ch.mhc_cnt = try a.take(bytes);
            try fill(e, ch.mhc_cnt, 0, bytes);
        };
        ch.pre = try a.take(cap * hc * 4);
        ch.pre_a = try a.take(cap * hc * 4);
        ch.pre_f = try a.take(cap * hc * 4);
        ch.post = try a.take(cap * hc * 4);
        ch.comb = try a.take(cap * hc * hc * 4);
        ch.qa = try a.take(cap * l0.wq_a.n * 2);
        ch.y = try a.take(cap * hd * 2);
        ch.qr = try a.take(cap * l0.wq_a.n * 2);
        ch.q = try a.take(cap * hl * hd * 2);
        ch.wsrc = try a.take((c.window - 1 + cap) * hd * 2);
        ch.wlo = try a.take(8);
        ch.o = try a.take(cap * hl * hd * 2);
        ch.u = try a.take(cap * groups * o_lora * 2);
        ch.pa = try a.take(cap * d * 4);
        ch.ga = try a.take(e.world * cap * d * 4);
        ch.neg = try a.take(cap * 8);
        ch.ring_idx = try a.take((c.window + e.swa_extra) * 8);
        ch.rslot = try a.take(ring_extra * 8);
        ch.pm_ = try a.take(ring_extra * hl * tri_attn.attn_splits * 4);
        ch.pl_ = try a.take(ring_extra * hl * tri_attn.attn_splits * 4);
        ch.po_ = try a.take(ring_extra * hl * tri_attn.attn_splits * hd * 4);
        ch.invalid = try a.take(4);
        ch.xf = try a.take(cap * d * 4);
        ch.gate_f = try a.take(c.experts * d * 4);
        ch.logits = try a.take(cap * c.experts * 4);
        ch.pick = try a.take(cap * sl * 4);
        ch.wts = try a.take(cap * sl * 4);
        ch.pick_vl = try a.take(cap * sl * 4);
        ch.wts_vl = try a.take(cap * sl * 4);
        ch.pm = try a.take(cap * d * 4);
        ch.gm = try a.take(e.world * cap * d * 4);
        // compressed layers: the smallest ratio sets the most compressed entries a row can see
        var min_ratio: usize = 0;
        for (e.w.layers) |lay| {
            if (lay.ratio != 0 and (min_ratio == 0 or lay.ratio < min_ratio)) min_ratio = lay.ratio;
        }
        if (min_ratio != 0) {
            const ih = c.index_heads * c.index_head_dim;
            ch.max_comp = tokens / min_ratio;
            ch.kvc = try a.take(cap * c.head_dim * 4);
            ch.scc = try a.take(cap * c.head_dim * 4);
            ch.lat = try a.take(cap * c.head_dim * 2);
            ch.lat2 = try a.take(cap * c.head_dim * 2);
            ch.ik = try a.take(cap * c.index_head_dim * 2);
            ch.groups = try a.take(cap * 8);
            ch.gpos = try a.take(cap * 8);
            ch.raw_idx = try a.take(raw_rows * 8);
            ch.iq = try a.take(cap * ih * 2);
            ch.iq4 = try a.take(cap * ih * 2);
            ch.wl = try a.take(cap * c.index_heads * 4);
            ch.iw = try a.take(cap * c.index_heads * 2);
            ch.vis = try a.take(cap * 8);
            ch.vis_blk = try a.take(cap * 8);
            // the indexer's row blocks keep rows * n_comp under 2^24 (model.py rb), so their keys under key_elems
            const ke: usize = @min(cap * ch.max_comp, key_elems); // (typed: @min with a comptime bound narrows)
            ch.keys = try a.take(ke * 8);
            ch.score = try a.take(ke * 4);
            ch.tmax = try a.take((ke / tri_index.tile + cap) * 8);
            ch.cidx = try a.take(cap * c.index_topk * 8);
            ch.ktop = try a.take(cap * c.index_topk * 8);
            ch.cidxp = try a.take(cap * (c.index_topk + 16) * 8);
            // the pool: only past candidate_blocks blocks, so a row block holds at most key_elems / 2048 rows there
            const cb = c.candidate_block;
            ch.pool_ms = (ch.max_comp + cb - 1) / cb;
            if (ch.pool_ms > c.candidate_blocks) {
                ch.pool = try a.take(cap * ch.pool_ms);
                ch.bmax = try a.take(@max(16 * ch.pool_ms, key_elems / cb + cap) * 4);
                ch.pidx = try a.take(cap * c.candidate_blocks * 8);
            }
            ch.every = try a.take(cap * 8);
            {
                const ev = try std.heap.page_allocator.alloc(i64, cap);
                defer std.heap.page_allocator.free(ev);
                @memset(ev, tri_index.every_vis);
                try upload(e, ch.every, ev.ptr, cap * 8);
                try e.s.synchronize(); // (the host copy is freed next)
            }
            if (tri_index.prunes(ch.max_comp, c.index_topk)) {
                ch.pbufs = .{ .tpos = try a.take(pruned_rows * c.index_topk * 8), .cand = try a.take(pruned_rows * c.index_topk * tri_index.tile * 8), .every = ch.every };
            }
        }
        for (e.w.layers) |lay| {
            const ew = lay.engram_wkv orelse continue;
            const en = if (e.two) |t| t.engramWidth() else ew.n; // the summed projection's width (2D: both pairs')
            ch.eb = try a.take(cap * ew.k * 2);
            ch.ek = try a.take(cap * ew.n * 4);
            ch.ekg = try a.take(e.world * cap * en * 4);
            ch.kv = try a.take(cap * en * 2);
            break;
        }
        const sz = exl3_experts.Scratch.sizes(cap, sl, ex.dims, ex.width, ex.count);
        var xs: exl3_experts.Scratch = undefined;
        xs.rows = cap;
        xs.slots = sl;
        inline for (.{ "xg", "xu", "xd", "z", "no_y", "ids", "count", "counts", "members", "work_gu", "work_d" }, 0..) |f, j| {
            @field(xs, f) = try a.take(sz[j]);
        }
        ch.xs = xs;
        ch.xsd = try decodeScratch(e, a, ex, sl);
        ch.router_count = if (e.router != null) try a.take(4) else 0;
        if (e.router != null) try fill(e, ch.router_count, 0, 4);
        ch.gl = try a.take(16 * (d / 256) * c.experts * 4);
        // prefill.Workspace: the largest prompt GEMM's rotated input and W_q (fp16) over every layer, and the Hadamard
        var max_xk: usize = 0;
        var max_kn: usize = 0;
        var max_plain_n: usize = 0;
        for (e.w.layers) |lay| {
            var ls: [16]?weights.Linear = @splat(null);
            ls[0] = lay.wq_a;
            ls[1] = lay.wkv;
            ls[2] = lay.wq_b;
            ls[3] = lay.wo_b;
            for (lay.wo_a[0..lay.groups], 0..) |wo, g| ls[4 + g] = wo;
            ls[8] = lay.comp_wkv;
            ls[9] = lay.comp_wgate;
            ls[10] = lay.idx_wq_b;
            ls[11] = lay.idx_wk;
            ls[12] = lay.engram_wkv;
            for (ls) |ol| {
                const l = ol orelse continue;
                max_xk = @max(max_xk, l.k);
                max_kn = @max(max_kn, @as(usize, l.k) * l.n);
                if (l.plain != 0) max_plain_n = @max(max_plain_n, l.n);
            }
        }
        if (e.plain_cap != 0) if (e.w.dspark) |ds| {
            const l = ds.main_proj;
            if (l.plain != 0) {
                max_plain_n = @max(max_plain_n, l.n);
                max_xk = @max(max_xk, l.k);
            }
            for (ds.blocks) |lay| if (lay.wkv.plain != 0) {
                max_plain_n = @max(max_plain_n, lay.wkv.n);
                max_xk = @max(max_xk, lay.wkv.k);
            };
        };
        ch.ws = .{ .xh = try a.take(cap * max_xk * 2), .w = try a.take(max_kn * 2), .h = try a.take(128 * 128 * 2) };
        ch.blas_ws = try a.take(cublas.Blas.workspace_bytes);
        // a plain (mixed pack) linear's fp32 output: its bf16 result, then ops.toF32
        ch.plain_tmp = try a.take(@max(cap * max_plain_n * 2, 1));
        // grouped linears: every layer's counters (int32 [8 N / 128], zeros, left zero by each launch), the largest
        // group's rotated rows and partials at 128 rows
        var max_gk: usize = 0;
        var max_gz: usize = 0;
        ch.n_counters = 0;
        for (e.w.layers) |lay| try layerLinears(e, &ch, a, lay, &max_gk, &max_gz);
        for (e.loop_shared) |ls| if (ls) |mats| {
            for (mats) |mat| try addLinear(e, &ch, a, mat, &max_gk, &max_gz);
        };
        {
            // the head: one row through its own group
            const l = e.w.head;
            try addLinear(e, &ch, a, l, &max_gk, &max_gz);
            ch.head_x = try a.take(d * 2);
            ch.head_l = try a.take(l.n * 4);
            const hn = if (e.two) |t| t.hw[0] + t.hw[1] else l.n; // a rank's vocabulary half (2D: both pairs' parts)
            ch.head_g = try a.take(e.world * hn * 4);
        }
        if (e.w.dspark) |ds| {
            // the drafter (draft.zig): its stages' linears as a layer's, main_proj, and the stages' wkv as one group
            // (Drafter.stage_kv)
            var kv_k: usize = 0;
            var kv: [8]weights.Linear = undefined;
            if (ds.blocks.len > kv.len) return error.TooManyStages;
            for (ds.blocks, 0..) |lay, j| {
                try layerLinears(e, &ch, a, lay, &max_gk, &max_gz);
                kv[j] = lay.wkv;
                kv_k += lay.wkv.k;
            }
            max_gk = @max(max_gk, kv_k);
            max_gz = @max(max_gz, exl3_linear.zFloats(kv[0..ds.blocks.len], 128));
            try addLinear(e, &ch, a, ds.main_proj, &max_gk, &max_gz);
        }
        ch.taps = try a.take(@max(c.dspark_taps.slice().len, 1) * cap * d * 2);
        ch.gxh = try a.take(128 * max_gk * 2);
        ch.gz = try a.take(@max(max_gz, 1) * 4);
        // the scratch as experts.py makes it: zeros, the member lists -1
        for ([_]u64{ xs.xg, xs.xu, xs.xd, xs.z, xs.no_y, xs.ids, xs.count, xs.counts }, [_]usize{ sz[0], sz[1], sz[2], sz[3], sz[4], sz[5], sz[6], sz[7] }) |p, n| try fill(e, p, 0, n);
        try fill32(e, xs.members, 0xffffffff, sz[8] / 4);
        try fill(e, ch.neg, 0xff, cap * 8);
        var had: [128 * 128]u16 = undefined;
        exl3_prefill.hadamard(&had);
        try upload(e, ch.ws.h, &had, had.len * 2);
        return ch;
    }

    /// TF_DS_KV_SHARD: the prompt fetch's buffers, allocated once at open: the fetched rows bounded by `fetch_rows`
    /// (64K rows, 18 MiB: a chunk's visible rows up to 64K compressed rows, or its union, or a block's at this
    /// checkpoint's 512 picks a row 128 rows a block), the renumbered picks, and the union's marks for chunks ending by
    /// position `positions` (4 bytes a position).
    pub fn useShard(ch: *Chunk, e: *const Engine, a: *Arena, fetch_rows: usize, positions: usize) !void {
        const c = e.c;
        ch.sf_rows = fetch_rows;
        ch.sf_codes = try a.take(fetch_rows * c.head_dim / 2);
        ch.sf_scales = try a.take(fetch_rows * c.head_dim / 16);
        ch.sf_idx = try a.take(ch.cap * (c.index_topk + 16) * 8);
        ch.sf_cum_rows = positions + 2;
        ch.sf_cum = try a.take(ch.sf_cum_rows * 4);
        ch.sf_sums = try a.take((shard_ops.scan_segs + 1) * 4);
    }
};

/// The prompt fetch buffer's rows (Chunk.useShard): a chunk's visible rows up to this many, its union, or a block of
/// 128 rows of 512 picks.
pub const prompt_fetch_rows: usize = 65536;

/// A layer's linears in the chunk's grouped-linear sizes (its attention input group, its wo_a group, each alone at 128
/// rows) and each one's split-K counters (Chunk.init).
fn layerLinears(e: *const Engine, ch: *Chunk, a: *Arena, lay: weights.Layer, max_gk: *usize, max_gz: *usize) !void {
    const in_group = [_]weights.Linear{ lay.wq_a, lay.wkv };
    max_gk.* = @max(max_gk.*, lay.wq_a.k + lay.wkv.k);
    max_gz.* = @max(max_gz.*, exl3_linear.zFloats(&in_group, 128));
    var wo_k: usize = 0;
    for (lay.wo_a[0..lay.groups]) |wo| wo_k += wo.k;
    max_gk.* = @max(max_gk.*, wo_k);
    max_gz.* = @max(max_gz.*, exl3_linear.zFloats(lay.wo_a[0..lay.groups], 128));
    var ls: [16]?weights.Linear = @splat(null);
    ls[0] = lay.wq_a;
    ls[1] = lay.wkv;
    ls[2] = lay.wq_b;
    ls[3] = lay.wo_b;
    for (lay.wo_a[0..lay.groups], 0..) |wo, g| ls[4 + g] = wo;
    ls[8] = lay.comp_wkv;
    ls[9] = lay.comp_wgate;
    ls[10] = lay.idx_wq_b;
    ls[11] = lay.idx_wk;
    ls[12] = lay.engram_wkv;
    for (ls) |ol| {
        const l = ol orelse continue;
        try addLinear(e, ch, a, l, max_gk, max_gz);
    }
}

/// One linear alone at 128 rows in the chunk's grouped-linear sizes, and its split-K counters (int32 [8 N / 128], zeros,
/// left zero by each launch).
fn addLinear(e: *const Engine, ch: *Chunk, a: *Arena, l: weights.Linear, max_gk: *usize, max_gz: *usize) !void {
    // A mixed pack's plain linear runs on cuBLAS: no rot_many / glinear counters.
    if (l.plain != 0) return;
    max_gk.* = @max(max_gk.*, l.k);
    max_gz.* = @max(max_gz.*, exl3_linear.zFloats(&[_]weights.Linear{l}, 128));
    if (ch.n_counters == ch.counters.len) return error.TooManyLinears;
    const bytes = 8 * (l.n / 128) * 4;
    const ptr = try a.take(bytes);
    try fill(e, ptr, 0, bytes);
    ch.counters[ch.n_counters] = .{ .words = l.words, .ptr = ptr };
    ch.n_counters += 1;
}

/// Model._moe_scratch's decode scratch: experts.py Scratch(rows=max(n, 64), prompt=False), zeros but its member lists'
/// -1 (made at the first window under 64 rows and never replaced). TF_DS_PROMPT_WINDOW_ROWS grows it to its rows.
pub fn decodeScratch(e: *const Engine, a: *Arena, ex: weights.Experts, slots: usize) !exl3_experts.DecodeScratch {
    const rows = e.window_rows;
    if (rows < exl3_experts.exact_rows or rows > exl3_experts.max_window_rows) return error.BadWindowRows;
    const sz = if (e.two != null) try exl3_experts2d.decodeSizes(rows, slots, ex) else try exl3_experts.DecodeScratch.sizes(rows, slots, ex.dims, ex.width, ex.count); // 2D: this node's widths
    var sc: exl3_experts.DecodeScratch = undefined;
    sc.rows = rows;
    sc.slots = slots;
    inline for (.{ "xg", "xu", "xd", "z", "y", "cnt_gu", "cnt_d", "epoch", "ready", "ready_cnt", "ids", "count", "members" }, 0..) |f, j| {
        const ptr = try a.take(sz[j]);
        @field(sc, f) = ptr;
        if (j == 12) try fill32(e, ptr, 0xffffffff, sz[j] / 4) else try fill(e, ptr, 0, sz[j]);
    }
    return sc;
}

/// Host bytes to the device in the stream's order (the stream is non-blocking: the legacy stream's synchronous copies
/// would not wait for its kernels). Pageable host memory is staged before the call returns.
pub fn upload(e: *const Engine, dst: u64, src: *const anyopaque, bytes: usize) !void {
    try e.d.check(e.d.api.cuMemcpyHtoDAsync_v2(dst, src, bytes, e.s.handle), "cuMemcpyHtoDAsync");
}

/// cuMemsetD8 in the stream's order.
pub fn fill(e: *const Engine, dst: u64, value: u8, bytes: usize) !void {
    try e.d.check(e.d.api.cuMemsetD8Async(dst, value, bytes, e.s.handle), "cuMemsetD8Async");
}

/// cuMemsetD32 in the stream's order.
fn fill32(e: *const Engine, dst: u64, value: u32, words: usize) !void {
    try e.d.check(e.d.api.cuMemsetD32Async(dst, value, words, e.s.handle), "cuMemsetD32Async");
}

/// A layer's split-K counters (Exl3Linear.counters) by its trellis words.
pub const Counter = struct { words: u64, ptr: u64 };

pub fn counterOf(ch: *const Chunk, l: weights.Linear) !u64 {
    for (ch.counters[0..ch.n_counters]) |c| if (c.words == l.words) return c.ptr;
    return error.NoCounters;
}

/// The rows a mixed pack's plain (cuBLAS) linear runs over: `m`, padded to the engine's plain-rows setting and never
/// beyond a round's rows (the buffers are sized for those). cuBLAS picks its kernel and split-K from the GEMM's shape
/// and its rounding follows the pick, so a fixed shape keeps a token's bits the same whether it is decoded alone,
/// beside other streams, or under the draft block (TF_DS_PLAIN_ROWS=0 turns the padding off).
fn plainRows(e: *const Engine, m: usize) usize {
    if (e.plain_rows <= m) return m;
    return @min(e.plain_rows, if (e.plain_cap != 0) e.plain_cap else e.round_rows);
}

fn groupedPlain(e: *const Engine, ch: *const Chunk, l: weights.Linear, x: u64, y: u64, ty: exl3_linear.DType, rows: usize) !void {
    if (!e.copy_exact) {
        const mp = plainRows(e, rows);
        try e.blas.linearBf16(x, l.plain, if (ty == .bf16) y else ch.plain_tmp, mp, l.k, l.n);
        if (ty != .bf16) try e.ops.toF32(e.s, ch.plain_tmp, y, mp * l.n);
        return;
    }
    const width = plainRows(e, 1);
    var at: usize = 0;
    while (at < rows) {
        const take = @min(width, rows - at);
        var src = x + at * l.k * 2;
        const dst = y + at * l.n * @as(usize, if (ty == .bf16) 2 else 4);
        if (take < width) {
            try copy(e, src, ch.ws.xh, take * l.k * 2);
            try fill(e, ch.ws.xh + take * l.k * 2, 0, (width - take) * l.k * 2);
            src = ch.ws.xh;
        }
        const tmp = ty != .bf16 or take < width;
        try e.blas.linearBf16(src, l.plain, if (tmp) ch.plain_tmp else dst, width, l.k, l.n);
        if (ty != .bf16) {
            try e.ops.toF32(e.s, ch.plain_tmp, dst, take * l.n);
        } else if (tmp) try copy(e, ch.plain_tmp, dst, take * l.n * 2);
        at += take;
    }
}

/// Exl3Group(ls) on m (1..128) rows (linear.py): one rot_many launch rotating every layer's input rows xs[i] (bf16,
/// row stride ldxs[i]) into the group's buffer, then a glinear launch for each (bits, warps) set, outputs into outs[i]
/// (row stride ldos[i], dtype types[i]); programmatic dependent launches, split-K partials dropped from L2 (the served
/// TF_EXL3_PDL and TF_EXL3_L2_DISCARD).
pub fn grouped(e: *const Engine, ch: *const Chunk, m: usize, ls: []const weights.Linear, xs: []const u64, ldxs: []const usize, outs: []const u64, ldos: []const usize, types: []const exl3_linear.DType) !void {
    if (m == 0 or m > 128 or ls.len > 8) return error.NotADecodeWindow;
    // The group's EXL3 linears go through rot_many + glinear; a mixed pack's plain ones run on cuBLAS after them
    // (the same stream, so they start after glinear has read the rotated rows in ch.gxh).
    var calls: [8]exl3_linear.Call = undefined;
    var plain: [8]usize = undefined;
    var n_calls: usize = 0;
    var n_plain: usize = 0;
    var off: usize = 0;
    for (ls, 0..) |l, i| {
        if (l.plain != 0) {
            plain[n_plain] = i;
            n_plain += 1;
            continue;
        }
        calls[n_calls] = .{ .layer = l, .x = xs[i], .ldx = @intCast(ldxs[i]), .x_dtype = .bf16, .xh = ch.gxh + off * 2, .y = outs[i], .ldy = @intCast(ldos[i]), .y_dtype = types[i], .counters = try counterOf(ch, l) };
        off += m * l.k;
        n_calls += 1;
    }
    if (n_calls > 0) {
        try exl3_linear.rotMany(e.lin, e.s, calls[0..n_calls], m, true);
        try exl3_linear.glinearRows(e.lin, e.s, calls[0..n_calls], m, ch.gz, true, true, e.copy_exact);
    }
    for (plain[0..n_plain]) |i| {
        const l = ls[i];
        if (ldxs[i] != l.k or ldos[i] != l.n) return error.UnsupportedPlainLinear;
        try groupedPlain(e, ch, l, xs[i], outs[i], types[i], m);
    }
}

/// Exl3Group.rotated on m rows already rotated into each call's xh (a kernel that folds the rotation in wrote them):
/// the glinear launches alone, each call's counters and folds as given.
pub fn groupedRotated(e: *const Engine, ch: *const Chunk, m: usize, calls: []exl3_linear.Call) !void {
    if (m == 0 or m > 128 or calls.len > exl3_linear.gmax) return error.NotADecodeWindow;
    // The rows are already rotated for the EXL3 linears (a kernel wrote each call's xh). A mixed pack's plain linear
    // takes the unrotated rows: its call carries x, not xh.
    var exl3: [exl3_linear.gmax]exl3_linear.Call = undefined;
    var plain: [exl3_linear.gmax]exl3_linear.Call = undefined;
    var n_exl3: usize = 0;
    var n_plain: usize = 0;
    for (calls) |c| {
        if (c.layer.plain != 0) {
            plain[n_plain] = c;
            n_plain += 1;
        } else {
            exl3[n_exl3] = c;
            n_exl3 += 1;
        }
    }
    for (exl3[0..n_exl3]) |*c| c.counters = try counterOf(ch, c.layer);
    if (n_exl3 > 0) try exl3_linear.glinearRows(e.lin, e.s, exl3[0..n_exl3], m, ch.gz, true, true, e.copy_exact);
    for (plain[0..n_plain]) |c| {
        if (c.x == 0 or c.xh != 0 or c.ldx != c.layer.k or c.ldy != c.layer.n) return error.UnsupportedPlainLinear;
        try groupedPlain(e, ch, c.layer, c.x, c.y, c.y_dtype, m);
    }
}

/// The pool's compressed-attention caches (model.py PoolCache: comp, index_k, comp_raw), by kv-source layer: the
/// compressed latents as packed FP4 (codes [rows, head_dim / 2], E8M0 scales [rows, head_dim / 16]), the index keys
/// (codes [rows, index_head_dim / 2], scales [rows, index_head_dim / 32], 127 when unwritten) over `cap` positions of
/// streams' extents (rows = cap / ratio + 2), and, at ratio 2, each slot's positional store of the compressor's raw kv
/// and scores (fp32 [RAW, head_dim] each, `slots` of them). One stream's caches (SeqCache) are a view.
pub const Caches = struct {
    comp_codes: [64]u64 = @splat(0),
    comp_scales: [64]u64 = @splat(0),
    idx_codes: [64]u64 = @splat(0),
    idx_scales: [64]u64 = @splat(0),
    raw_kv: [64]u64 = @splat(0),
    raw_score: [64]u64 = @splat(0),
    cap: usize = 0, // positions
    slots: usize = 1, // the positional stores' slots
    /// TF_DS_KV_SHARD: the compressed codes and scales hold this rank's part only (shard.Shard.planeRows rows: the
    /// part's, the pad rows, the trash rows), from the part's first position; the index keys stay pool-wide.
    shard: ?shard.Shard = null,
    /// A sharded view: whether this rank holds its extent's compressed rows (the planes 0 when it does not: no pointer
    /// into rows this rank does not have). null: replicated.
    own: ?bool = null,

    pub fn init(e: *const Engine, a: *Arena, cap: usize, slots: usize) !Caches {
        return initParts(e, a, cap, slots, null);
    }

    /// TF_DS_KV_SHARD: the pool's caches with owner-only compressed rows (`sh`'s parts; its pool `cap`).
    pub fn initShard(e: *const Engine, a: *Arena, cap: usize, slots: usize, sh: shard.Shard) !Caches {
        if (sh.pool != cap) return error.BadShard;
        return initParts(e, a, cap, slots, sh);
    }

    fn initParts(e: *const Engine, a: *Arena, cap: usize, slots: usize, sh: ?shard.Shard) !Caches {
        const c = e.c;
        var cs: Caches = .{ .cap = cap, .slots = slots, .shard = sh };
        for (e.w.layers, 0..) |lay, i| {
            if (lay.comp_wkv == null) continue;
            const r: usize = lay.ratio;
            const rows = cap / r + 2;
            const crows = cs.compRows(r);
            cs.comp_codes[i] = try a.take(crows * c.head_dim / 2);
            cs.comp_scales[i] = try a.take(crows * c.head_dim / 16);
            if (lay.idx_wk != null) {
                cs.idx_codes[i] = try a.take(rows * c.index_head_dim / 2);
                cs.idx_scales[i] = try a.take(rows * c.index_head_dim / 32);
            }
            if (r > 1) {
                cs.raw_kv[i] = try a.take(slots * raw_rows * c.head_dim * 4);
                cs.raw_score[i] = try a.take(slots * raw_rows * c.head_dim * 4);
            }
        }
        try cs.clear(e);
        return cs;
    }

    /// Rows of a ratio-`r` source's compressed codes (and scales) on this rank: the pool's and two, or sharded its
    /// part's, two and the trash rows.
    pub fn compRows(cs: *const Caches, r: usize) usize {
        if (cs.shard) |sh| return sh.planeRows(r);
        return cs.cap / r + 2;
    }

    /// A new pool's caches, as PoolCache makes them: zeros, the index keys' E8M0 scales 127 (1.0).
    pub fn clear(cs: *const Caches, e: *const Engine) !void {
        const c = e.c;
        for (e.w.layers, 0..) |lay, i| {
            if (lay.comp_wkv == null) continue;
            const r: usize = lay.ratio;
            const rows = cs.cap / r + 2;
            const crows = cs.compRows(r);
            try fill(e, cs.comp_codes[i], 0, crows * c.head_dim / 2);
            try fill(e, cs.comp_scales[i], 0, crows * c.head_dim / 16);
            if (lay.idx_wk != null) {
                try fill(e, cs.idx_codes[i], 0, rows * c.index_head_dim / 2);
                try fill(e, cs.idx_scales[i], 127, rows * c.index_head_dim / 32);
            }
            if (r > 1) {
                try fill(e, cs.raw_kv[i], 0, cs.slots * raw_rows * c.head_dim * 4);
                try fill(e, cs.raw_score[i], 0, cs.slots * raw_rows * c.head_dim * 4);
            }
        }
    }

    /// The stream in pool slot `slot` with its extent from position `base` (MultiDecoder: pool_view): its compressed
    /// rows from base / ratio, its slot's positional stores (one slot's view: its prompt chunks read positions from 0).
    pub fn view(cs: *const Caches, e: *const Engine, slot: usize, base: usize) !Caches {
        const c = e.c;
        if (slot >= cs.slots or base >= cs.cap) return error.BadView;
        var v = cs.*;
        v.slots = 1;
        v.cap = cs.cap - base;
        if (cs.shard) |sh| {
            // sharded: the extent ends in its part (Model.request_cap keeps an extent to one), its compressed rows
            // from the part's first row on the owner, none on the other rank
            v.own = sh.owns(base);
            v.cap = sh.start(sh.owner(base)) + sh.part - base;
        }
        for (e.w.layers, 0..) |lay, i| {
            if (lay.comp_wkv == null) continue;
            const r: usize = lay.ratio;
            if (base % r != 0) return error.BadView;
            const g = base / r;
            if (cs.shard) |sh| {
                if (sh.planeBase(base, r)) |lg| {
                    v.comp_codes[i] += lg * c.head_dim / 2;
                    v.comp_scales[i] += lg * c.head_dim / 16;
                } else {
                    v.comp_codes[i] = 0;
                    v.comp_scales[i] = 0;
                }
            } else {
                v.comp_codes[i] += g * c.head_dim / 2;
                v.comp_scales[i] += g * c.head_dim / 16;
            }
            if (lay.idx_wk != null) {
                v.idx_codes[i] += g * c.index_head_dim / 2;
                v.idx_scales[i] += g * c.index_head_dim / 32;
            }
            if (r > 1) {
                v.raw_kv[i] += slot * raw_rows * c.head_dim * 4;
                v.raw_score[i] += slot * raw_rows * c.head_dim * 4;
            }
        }
        return v;
    }

    /// TF_DS_KV_SHARD's borrowed twins (stage 6, GLM 0118): view `v` of the extent at `base` while its filling prompt
    /// holds twins (parts.zig: free rows in every other part, all or none). Both ranks then hold the prompt's
    /// compressed rows, the owner in its extent and the other rank in its twin at `local` (null on the owner), so the
    /// view is replicated on both (`own` null): every chunk stores its rows on both ranks and attends locally, with no
    /// prompt fetch. The twin's rows have every row of the prompt because a twin is only made for a pass from 0, and
    /// the owner keeps storing its own, so dropping the twin between chunks (a plain view again) is always safe.
    pub fn twinned(v: Caches, cs: *const Caches, e: *const Engine, base: usize, local: ?usize) !Caches {
        const sh = cs.shard orelse return error.NoKvShard;
        if (sh.owns(base) != (local == null)) return error.BadPart; // (the owner has no twin; the other rank has one)
        var t = v;
        t.own = null;
        const tb = local orelse return t;
        if (!sh.owns(tb)) return error.BadPart; // (its rows are the reservation's, inside its part: the planner's)
        const c = e.c;
        for (e.w.layers, 0..) |lay, i| {
            if (lay.comp_wkv == null) continue;
            const r: usize = lay.ratio;
            const lg = sh.planeBase(tb, r) orelse return error.BadPart;
            t.comp_codes[i] = cs.comp_codes[i] + lg * c.head_dim / 2;
            t.comp_scales[i] = cs.comp_scales[i] + lg * c.head_dim / 16;
        }
        return t;
    }
};

/// What one forward carries from layer to layer (model.py _forward_k's `shared`): the latest kv-source layer, and the
/// latest indexer's selection (in the chunk's cidx, kk a row).
pub const Shared = struct { kv_layer: ?usize = null, kk: ?usize = null, pool: bool = false };

/// The chunk's rows: token ids at positions start .., their streams h [n, hc, D] (every stream the token's embedding
/// row) and pre [n, hc] = (1, 0, 0, 0): embed_init, the bytes of forward()'s embedding rows expanded over the streams.
pub fn begin(e: *const Engine, ch: *Chunk, ids: []const i64, start: usize, host_pos: []i64) !void {
    const n = ids.len;
    if (n > ch.cap or host_pos.len < n) return error.ChunkTooLong;
    ch.n = n;
    ch.start = start;
    ch.staged_window = null;
    ch.pending = false;
    ch.pending_fmt = .f32;
    ch.pa_fmt = .f32;
    ch.ga_fmt = .f32;
    ch.engram_staged = null;
    for (host_pos[0..n], 0..) |*p, i| p.* = @intCast(start + i);
    try upload(e, ch.ids, ids.ptr, n * 8);
    ch.pos = ch.pos0;
    try upload(e, ch.pos, host_pos.ptr, n * 8);
    try tri_basic.embedInit(e.t, e.w.embed, ch.ids, ch.h, ch.pre, n, e.c.hidden, e.c.hc);
}

/// merge_image_embeddings on the chunk: each span row's embedding (in every one of the hc streams) replaced by its
/// image row (the delimiters' learned rows and the aligner's), before the first layer.
pub fn embedSpans(e: *const Engine, ch: *Chunk) !void {
    const c = e.c;
    const row = c.hidden * 2;
    for (ch.spans) |sp| {
        const o = overlap(sp, ch.start, ch.n) orelse continue;
        const src = ch.img_rows + (sp.row + (ch.start + o[0] - sp.at)) * row;
        for (0..c.hc) |s| try e.ops.copyRows(e.s, src, row, ch.h + (o[0] * c.hc + s) * row, c.hc * row, row, o[1] - o[0]);
    }
}

/// The streams' second buffer becomes the streams (hc_pre_pf wrote the posted ones there) and the old one the spare.
fn swapStreams(ch: *Chunk, src: u64) void {
    std.debug.assert(src == ch.h_alt);
    ch.h_alt = ch.h;
    ch.h = src;
}

/// Layer `li`'s attention mixes: x = RMSNorm of the streams mixed by pre, pre_a / post / comb from their own mixes;
/// with a pending MoE gather, hc_pre_pf posts it into the streams first.
pub fn attnMixes(e: *const Engine, ch: *Chunk, li: usize) !void {
    return attnMixesTapped(e, ch, li, null);
}

// Resolve the optional full-site entry once per chunk allocation, before graph
// capture. Kernels.run retains V2 for short chunks and unposted sites.
pub fn prefillMhcKernels(base: mhc.Kernels) !mhc.Kernels {
    if (!enabled("TF_DS_MHC_PF_V4")) return base;
    var k = base;
    const site = try k.module.function("prefill_site_v4");
    const shared = 65280;
    try site.allowDynamicShared(shared);
    k.site = try k.module.function("prefill_tile_v2");
    k.finish = try k.module.function("prefill_finish_v2");
    k.coef = null;
    k.full_site = .{ .kernel = site, .rows_per_cta = 8, .threads = 512, .shared = shared };
    return k;
}

/// Format for prefill gather_a / gather_m (TF_DS_PF_GATHER_BF16=1 or TF_DS_PF_GATHER_FP16=1).
/// Restricted to TP2 non-adapted large prefill chunks (n >= 256); decoder suffix and short chunks stay FP32.
pub fn gatherFormat(e: *const Engine, ch: *const Chunk, adapted: bool) GatherFormat {
    if (e.pf_gather_fmt == .f32 or e.two != null or e.world != 2 or adapted or ch.n < 256) return .f32;
    return e.pf_gather_fmt;
}

/// Format for prefill Engram exchange (TF_DS_PF_GATHER_BF16=1 or TF_DS_PF_GATHER_FP16=1).
pub fn engramGatherFormat(e: *const Engine, ch: *const Chunk, eh: *const EngramHost) GatherFormat {
    if (e.pf_gather_fmt == .f32 or e.two != null or e.world != 2 or eh.pf_opt or ch.n < 128) return .f32;
    return e.pf_gather_fmt;
}

fn fusedMix(e: *const Engine, ch: *Chunk, params: [3]u64, pre: u64, norm_w: u64, pre_out: u64, gathered: ?u64, g_fmt: GatherFormat, tap_dst: u64) !bool {
    const kernels = ch.mhc_prefill orelse return false;
    if (!mhc.supported(.prefill, ch.n)) return false;
    if (g_fmt != .f32 and gathered != null and !kernels.supportsGatherFormat(g_fmt)) return false;
    const args = mhc.Args.init(e.c, ch, ch.n, ch.h, ch.h_alt, gathered, params, pre, norm_w, pre_out, tap_dst, e.c.hidden);
    try kernels.runWithFormat(e.s, args, g_fmt);
    if (gathered != null) swapStreams(ch, ch.h_alt);
    return true;
}

pub fn attnMixesTapped(e: *const Engine, ch: *Chunk, li: usize, tap_index: ?usize) !void {
    const lay = e.w.layers[li];
    const c = e.c;
    const tap_dst = if (tap_index) |j| tapRows(e, ch, j) else 0;
    const g_fmt: GatherFormat = if (ch.pending) ch.pending_fmt else .f32;
    if (try fusedMix(e, ch, lay.hc_attn, ch.pre, lay.attn_norm, ch.pre_a, if (ch.pending) ch.gm else null, g_fmt, tap_dst)) {
        ch.pending = false;
        ch.pending_fmt = .f32;
        return;
    }
    if (ch.pending and ch.pending_fmt != .f32) try materialize(e, ch);
    if (tap_index) |j| try tap(e, ch, j);
    if (ch.pending) {
        const src = try tri_hc.hcPrePf(e.t, ch.h, lay.hc_attn[0], lay.hc_attn[1], lay.hc_attn[2], ch.pre, lay.attn_norm, c.eps, c.hc_eps, c.hc_iters, ch.x, ch.pre_a, ch.post, ch.comb, ch.part, .{ .gathered = ch.gm, .world = e.world, .h_out = ch.h_alt }, ch.n, c.hidden);
        swapStreams(ch, src);
        ch.pending = false;
        ch.pending_fmt = .f32;
    } else {
        try tri_basic.hcPre(e.t, ch.h, lay.hc_attn[0], lay.hc_attn[1], lay.hc_attn[2], ch.pre, lay.attn_norm, c.eps, c.hc_eps, c.hc_iters, ch.x, ch.pre_a, ch.post, ch.comb, ch.part, ch.n, c.hidden);
    }
}

/// mm(layer, x, out_dtype) of m rows: the prompt GEMM beyond Engine.gemm_rows (128) rows, the layer's own group (GROUPED) up to it.
fn mmRows(e: *const Engine, ch: *const Chunk, m: usize, l: weights.Linear, x: u64, ldx: usize, out: u64, out_type: tri_markov.OutType, os: usize) !void {
    // A mixed pack's float linear: torch's nn.Linear on bf16 rows (cublas.Blas.linearBf16), then the exact
    // bf16 -> fp32 widen when the caller wants fp32 (torch's mm's out_dtype).
    if (l.plain != 0) {
        if (ldx != @as(usize, l.k) or os != @as(usize, l.n)) return error.UnsupportedPlainLinear;
        const mp = plainRows(e, m);
        if (out_type == .bf16) {
            try e.blas.linearBf16(x, l.plain, out, mp, @as(usize, l.k), @as(usize, l.n));
        } else {
            try e.blas.linearBf16(x, l.plain, ch.plain_tmp, mp, @as(usize, l.k), @as(usize, l.n));
            try e.ops.toF32(e.s, ch.plain_tmp, out, mp * @as(usize, l.n));
        }
        return;
    }
    if (prompt_rows.denseOnGemm(m, e.gemm_rows)) return exl3_prefill.matmul(if (l.lanes) (e.pf_lanes orelse return error.MissingKernel) else e.pf, e.t, ch.ws, l, x, .bf16, ldx, out, out_type, os, m);
    const dt: exl3_linear.DType = switch (out_type) {
        .bf16 => .bf16,
        .fp32 => .f32,
    };
    try grouped(e, ch, m, &.{l}, &.{x}, &.{ldx}, &.{out}, &.{os}, &.{dt});
}

/// mm of the chunk's rows.
pub fn mm(e: *const Engine, ch: *const Chunk, l: weights.Linear, x: u64, ldx: usize, out: u64, out_type: tri_markov.OutType, os: usize) !void {
    try mmRows(e, ch, ch.n, l, x, ldx, out, out_type, os);
}

/// mm supporting direct 1/16-scaled FP16 output via pfdense when `want == .f16_s16` and the loaded fatbin supports it.
/// Returns the actual format written into `out` (falls back to `.f32` when `.f16_s16` cannot be fused directly).
fn mmWithFormat(e: *const Engine, ch: *const Chunk, l: weights.Linear, x: u64, ldx: usize, out: u64, want: GatherFormat, os: usize) !GatherFormat {
    switch (want) {
        .f32 => {
            try mm(e, ch, l, x, ldx, out, .fp32, os);
            return .f32;
        },
        .bf16 => {
            try mm(e, ch, l, x, ldx, out, .bf16, os);
            return .bf16;
        },
        .f16_s16 => {
            if (l.plain == 0 and prompt_rows.denseOnGemm(ch.n, e.gemm_rows)) {
                const k = if (l.lanes) (e.pf_lanes orelse return error.MissingKernel) else e.pf;
                if (try exl3_prefill.matmulF16S16(k, e.t, ch.ws, l, x, .bf16, ldx, out, os, ch.n)) return .f16_s16;
            }
            try mm(e, ch, l, x, ldx, out, .fp32, os);
            return .f32;
        },
    }
}

/// TF_DS_REPLAY_FLOOR=1 (model.zig sets it on every rank): a small chunk whose window reaches below the floor reads it
/// by the gather path (off: ring mode, as the served lane reads, the slot's previous request's keys below the floor).
pub var replay_floor = false;

/// TP2 splits prompt_keys row blocks and all-gathers their selections. TF_DS_IDX_SPLIT unset enables this at 65,536
/// compressed keys; "1" enables every eligible width, other values disable it. Both ranks must agree (model.zig).
/// TF_DS_IDX_SPLIT_BALANCED=1 (default false) splits eligible keyed chunks 50/50 at 16-row alignment from 1,024 keys
/// onward and enables `dsv41_prefill_topk512` across widths 512..32,768 (100% bit-exact, rank-agreed).
pub var idx_split = true;
pub var idx_split_min_comp: usize = 65536;
pub var idx_split_balanced = false;

pub const IndexSplitPlan = struct { h0: usize, big: usize };

/// Row-split boundary for TP2 keyed prompt indexing. Pure & host-testable; preserves exact default behavior when
/// `balanced == false`, and performs 16-row-aligned 50/50 splitting (>= 64 rows/rank for native `dsv41_index_score`)
/// when `balanced == true`.
pub fn indexSplitPlan(n: usize, n_comp_end: usize, rb: usize, kk: usize, ke: usize, min_comp: usize, split_enabled: bool, balanced: bool) ?IndexSplitPlan {
    if (!split_enabled or kk == 0) return null;
    if (balanced) {
        if (n < 128 or n_comp_end < 1024) return null;
        const h0 = (n / 2) & ~@as(usize, 15);
        if (h0 < 64 or n - h0 < 64) return null;
        const big = @max(h0, n - h0);
        if (2 * big * kk > ke) return null;
        return .{ .h0 = h0, .big = big };
    }
    if (n_comp_end < min_comp) return null;
    const nb = (n + rb - 1) / rb;
    if (nb < 2) return null;
    var h0: usize = n;
    for (1..nb) |s| {
        if (@max(s * rb, n - s * rb) < @max(h0, n - h0)) h0 = s * rb;
    }
    const big = @max(h0, n - h0);
    if (2 * big * kk > ke) return null;
    return .{ .h0 = h0, .big = big };
}

/// Sub-block stride inside one rank's slice of `len` rows. Keeps `step <= rb`, 16-row alignment, and avoids
/// `< 64`-row tail blocks that would fall back from native `dsv41_index_score` to Triton `_index_score_rows`.
pub fn indexSubBlockRows(len: usize, rb: usize, balanced: bool) usize {
    if (!balanced or len <= rb) return rb;
    const nb_half = (len + rb - 1) / rb;
    const even_rb = ((len + nb_half - 1) / nb_half + 15) & ~@as(usize, 15);
    return if (even_rb <= rb and even_rb >= 64) even_rb else rb;
}

/// attention_k: the partial pa [n, D] fp32 of this rank's heads; the chunk's keys go into the layer's window ring
/// (bf16 [window + RING_EXTRA, head_dim]). A compressed layer also attends to its kv source's latents the indexer picks
/// (a kv source first compresses the chunk into them). `floor`: no window key before this position.
pub fn attention(e: *const Engine, ch: *Chunk, cs: *const Caches, sh: *Shared, li: usize, ring: u64, floor: usize, kv_done: bool) !void {
    return attentionImpl(false, e, ch, cs, sh, li, ring, floor, kv_done, null, null);
}

fn useWindowRing(n: usize, start: usize, window: usize, floor: usize, enforce_floor: bool) bool {
    return n <= ring_extra and !(enforce_floor and floor > start -| (window - 1));
}

const Window = struct {
    start: usize,
    n: usize,
    lo: usize,
    ring_rows: usize,

    fn keep(w: Window) usize {
        return @min(w.n, w.ring_rows);
    }

    /// Gather the old ring prefix before kv_norm_rope writes this layer's new keys.
    /// Its OUT and RING stores use the same BF16 values. Only the last lap writes
    /// RING, so concurrent rows cannot race, even for chunks spanning many laps.
    fn stage(w: Window, e: *const Engine, ch: *Chunk) !void {
        if (ch.staged_window) |previous| if (std.meta.eql(previous, w)) return;
        ch.staged_window = null;
        if (w.start > w.lo) {
            try uploadRingIndices(e, ch.ring_idx, w.lo, w.start - w.lo, w.ring_rows);
            try fill(e, ch.invalid, 0, 4);
        }
        const skip = w.n - w.keep();
        if (skip > 0) try fill(e, ch.neg, 0xff, skip * 8);
        try uploadRingIndices(e, ch.neg + skip * 8, w.start + skip, w.keep(), w.ring_rows);
        const lo: i64 = @intCast(w.lo);
        try upload(e, ch.wlo, &lo, 8);
        ch.staged_window = w;
    }
};

fn uploadRingIndices(e: *const Engine, dst: u64, start: usize, n: usize, ring_rows: usize) !void {
    var idx: [256 + 48]i64 = undefined;
    if (n > idx.len) return error.WindowTooLong;
    for (idx[0..n], 0..) |*slot, j| slot.* = @intCast((start + j) % ring_rows);
    try upload(e, dst, &idx, n * 8);
}

test "staged KV slots reproduce scatter and preserve old history across wraps and replay cuts" {
    const Host = struct {
        var calls: usize = 0;
        fn uploadBytes(dst: u64, src: ?*const anyopaque, n: usize, _: cuda.abi.Stream) callconv(.c) c_int {
            @memcpy(@as([*]u8, @ptrFromInt(dst))[0..n], @as([*]const u8, @ptrCast(src.?))[0..n]);
            calls += 1;
            return 0;
        }
        fn fillBytes(dst: u64, byte: u8, n: usize, _: cuda.abi.Stream) callconv(.c) c_int {
            @memset(@as([*]u8, @ptrFromInt(dst))[0..n], byte);
            calls += 1;
            return 0;
        }
    };
    var driver: cuda.Driver = undefined;
    driver.api.cuMemcpyHtoDAsync_v2 = Host.uploadBytes;
    driver.api.cuMemsetD8Async = Host.fillBytes;
    var e: Engine = undefined;
    e.d = &driver;
    e.s = .{ .d = &driver, .handle = null };
    var slots: [2048]i64 = undefined;
    var history: [144]i64 = undefined;
    var lo: i64 = undefined;
    var invalid: u32 = undefined;
    var ch: Chunk = undefined;
    ch.staged_window = null;
    ch.neg = @intFromPtr(&slots);
    ch.ring_idx = @intFromPtr(&history);
    ch.wlo = @intFromPtr(&lo);
    ch.invalid = @intFromPtr(&invalid);
    for ([_]usize{ 1, 17, 127, 128, 143, 144, 145, 512, 2048 }) |n| {
        for ([_]usize{ 0, 1, 143, 2048, 320513 }) |start| {
            for ([_]usize{ start -| 127, start -| 3, start }) |floor| {
                const w: Window = .{ .n = n, .start = start, .lo = floor, .ring_rows = history.len };
                try w.stage(&e, &ch);
                try std.testing.expectEqual(@as(i64, @intCast(floor)), lo);
                for (history[0 .. start - floor], 0..) |idx, j| try std.testing.expectEqual(@as(i64, @intCast((floor + j) % history.len)), idx);
                var want: [144]u16 = @splat(0xfebe);
                var got = want;
                var written: [144]bool = @splat(false);
                // Reference scatter publishes the final lap, after all W rows are normalized.
                for (n - w.keep()..n) |j| want[(start + j) % want.len] = @truncate(j * 17389);
                for (slots[0..n], 0..) |slot, j| {
                    if (slot < 0) continue;
                    const k: usize = @intCast(slot);
                    try std.testing.expect(!written[k]);
                    written[k] = true;
                    got[k] = @truncate(j * 17389);
                }
                try std.testing.expectEqualSlices(u16, &want, &got);
                const before = Host.calls;
                try w.stage(&e, &ch); // different layer, same geometry: no transfers
                try std.testing.expectEqual(before, Host.calls);
            }
        }
    }
}

test "a sliced loop pass and a one-row reference coda can only read replayed ring positions" {
    const floor = 2041;
    for (1..ring_extra + 1) |n| {
        for (0..128) |offset| {
            const start = floor + offset;
            const can_read_ring = useWindowRing(n, start, 128, floor, true);
            try std.testing.expectEqual(offset >= 127, can_read_ring);
            try std.testing.expect(useWindowRing(n, start, 128, 0, true));
        }
    }
    try std.testing.expect(!useWindowRing(128, floor + 128, 128, floor, true));
}

const PhaseTimer = @import("round.zig").PhaseTimer;

// Null is a comptime type in the ordinary forward. Only the profiled forward
// compiles CUDA event records into the attention dispatch.
inline fn attentionMark(pt: anytype, stream: cuda.Stream, phase: PhaseTimer.Phase) !void {
    if (@TypeOf(pt) != @TypeOf(null)) try pt.mark(stream, phase);
}

pub fn beginAttentionProfile(pt: *PhaseTimer, stream: cuda.Stream) !void {
    // Deep recurrent fills can exceed the chunk timer's event pool. Leave room
    // for this layer and its outer marks. Carry the last timestamp across a
    // drain so the next interval and the count of chunks stay exact.
    if (pt.n + 24 > pt.events.len) {
        const last = pt.n - 1;
        try pt.finish();
        pt.rounds -= 1;
        std.mem.swap(cuda.Event, &pt.events[0], &pt.events[last]);
        pt.n = 1;
    }
    try pt.mark(stream, .mix_attn);
}

pub fn finishPrefillProfile(pt: *PhaseTimer) !void {
    try pt.finish();
    var attention_ms: f64 = 0;
    inline for (.{ .a_in, .a_q, .a_idx, .a_core, .a_woa, .a_x }) |p|
        attention_ms += pt.ms[@backingInt(@as(PhaseTimer.Phase, p))];
    pt.ms[@backingInt(PhaseTimer.Phase.attn)] = attention_ms;
}

/// Only the row-local output projections are split. All KV writes, index
/// collectives and MLA have completed in program order before this point.
/// TP2 sends its own rows directly from the final [rank, row, D] buffer.
/// No pack, transpose, new tensor allocation or intermediate rounding.
const Tbo = struct {
    e: *const Engine,
    ch: *Chunk,
    lay: *const weights.Layer,
    side: EngramAsync,
    fmt: GatherFormat,

    fn project(t: Tbo, first: usize, rows: usize, dst: u64) !void {
        const e = t.e;
        const ch = t.ch;
        const lay = t.lay;
        const d = e.c.hidden;
        const stride = e.heads() * e.c.head_dim;
        const gk = stride / lay.groups;
        const uw = lay.groups * lay.wo_a[0].n;
        var col: usize = 0;
        for (lay.wo_a[0..lay.groups], 0..) |wo, g| {
            const x = ch.o + (first * stride + g * gk) * 2;
            try mmRows(e, ch, rows, wo, x, stride, ch.u + col * 2, .bf16, uw);
            col += wo.n;
        }
        // ch.u, ws, and the optional conversion scratch ch.pa are main-only.
        // On older kits preserve the original FP32 -> scaled FP16 conversion.
        const wo = lay.wo_b;
        if (t.fmt == .f16_s16) {
            const k = if (wo.lanes) (e.pf_lanes orelse return error.MissingKernel) else e.pf;
            if (try exl3_prefill.matmulF16S16(k, e.t, ch.ws, wo, ch.u, .bf16, uw, dst, d, rows)) return;
            try mmRows(e, ch, rows, wo, ch.u, uw, ch.pa, .fp32, d);
            try e.ops.f32ToF16S16(e.s, ch.pa, dst, rows * d);
        } else {
            try mmRows(e, ch, rows, wo, ch.u, uw, dst, if (t.fmt == .bf16) .bf16 else .fp32, d);
        }
    }

    fn exchange(t: Tbo, send: u64, recv: u64, count: usize, first: bool) !void {
        const ty: cuda.nccl.DataType = switch (t.fmt) {
            .f32 => .f32,
            .bf16 => .bf16,
            .f16_s16 => .f16,
        };
        const main = t.e.s;
        const side = t.side;
        if (first) {
            try side.start.record(main);
            try side.s.wait(side.start);
        } else {
            // B is ready. Join A before reusing this communicator on main.
            try main.wait(side.done);
        }
        try t.e.comm.exchange(send, count, recv, count, ty, 1 - t.e.comm.rank, if (first) side.s else main);
        if (first) try side.done.record(side.s);
    }

    fn run(pipeline: anytype, rank: u32, ga: u64, n: usize, d: usize, fmt: GatherFormat) !void {
        const bytes: usize = if (fmt == .f32) 4 else 2;
        const a = exl3_prefill.splitRows(n).?;
        for ([_]usize{ 0, a }, [_]usize{ a, n - a }) |first, rows| {
            const send = ga + (rank * n + first) * d * bytes;
            const recv = ga + ((1 - rank) * n + first) * d * bytes;
            try pipeline.project(first, rows, send);
            try pipeline.exchange(send, recv, rows * d, first == 0);
        }
    }
};

pub fn attentionImpl(comptime adapted: bool, e: *const Engine, ch: *Chunk, cs: *const Caches, sh: *Shared, li: usize, ring: u64, floor: usize, kv_done: bool, tbo: ?EngramAsync, pt: anytype) !void {
    const lay = e.w.layers[li];
    const c = e.c;
    const n = ch.n;
    const start = ch.start;
    const hd = c.head_dim;
    const rd = c.rope_dim;
    const hl = e.heads();
    // _cs: the layer's RoPE kind (compressed layers rotate by the compressed table) for every rotation it makes
    const rope = if (lay.ratio != 0) e.compressed else e.plain;
    const ring_rows = c.window + e.swa_extra;
    // ring mode (a chunk of RING_EXTRA rows or fewer): the rows' keys into the ring first, the attention reads the ring.
    // With replay_floor, not when the window reaches below `floor` (the replay's cut: below it the ring holds the slot's
    // previous request's keys): such a chunk reads by the gather path from the floor, as one large chunk's rows would
    const ring_mode = useWindowRing(n, start, c.window, floor, replay_floor or ch.strict_replay_floor);
    const one_split = !ring_mode and n <= tri.decode_rows;
    // attn_in: wq_a and wkv of x, one prompt GEMM each, or one group up to Engine.gemm_rows rows
    if (prompt_rows.denseOnGemm(n, e.gemm_rows)) {
        try mm(e, ch, lay.wq_a, ch.x, c.hidden, ch.qa, .bf16, lay.wq_a.n);
        try mm(e, ch, lay.wkv, ch.x, c.hidden, ch.y, .bf16, hd);
    } else {
        try grouped(e, ch, n, &.{ lay.wq_a, lay.wkv }, &.{ ch.x, ch.x }, &.{ c.hidden, c.hidden }, &.{ ch.qa, ch.y }, &.{ lay.wq_a.n, hd }, &.{ .bf16, .bf16 });
    }
    if (adapted) try addLoopInputs(e, li, n, ch.x, ch.qa, ch.y);
    try attentionMark(pt, e.s, .a_q);
    try tri_basic.rmsnorm(e.t, ch.qa, lay.wq_a.n, lay.q_norm, ch.qr, lay.wq_a.n, c.eps, n, lay.wq_a.n);
    try attentionMark(pt, e.s, .a_in);
    try mm(e, ch, lay.wq_b, ch.qr, lay.wq_a.n, ch.q, .bf16, hl * hd);
    if (adapted) try loopQ(e, li, n, ch.qr, ch.q, ch.pos, rope) else try tri_norm.ropeHeads(e.t, ch.q, rope.cos, rope.sin, ch.pos, rd, false, n, hl, hd);
    try attentionMark(pt, e.s, .a_q);
    // the window keys: the ring's last window - 1 positions before start, then this chunk's rows
    const lo = @max(floor, start -| (c.window - 1));
    const wsrc_rows = if (ring_mode) ring_rows else start - lo + n;
    const window: Window = .{ .start = start, .n = n, .lo = lo, .ring_rows = ring_rows };
    const store_tail = ch.window_store and !ring_mode;
    if (store_tail) try window.stage(e, ch) else ch.staged_window = null;
    if (ring_mode) {
        // kv_norm_rope into ring rows pos % R (and its rows out), the attention's window keys the ring, WLO zero
        var slots: [ring_extra]i64 = undefined;
        for (0..n) |j| slots[j] = @intCast((start + j) % ring_rows);
        try upload(e, ch.rslot, &slots, n * 8);
        try tri_norm.kvNormRope(e.t, ch.y, lay.kv_norm, rope.cos, rope.sin, ch.pos, ring, ring_rows, ch.rslot, c.eps, true, rd, ch.wsrc, n, hd);
    } else if (start > lo) {
        // wsrc[:start - lo] = ring[arange(lo, start) % R]
        if (!store_tail) {
            try uploadRingIndices(e, ch.ring_idx, lo, start - lo, ring_rows);
            try fill(e, ch.invalid, 0, 4);
        }
        try e.ops.gatherRows(e.s, ring, ring_rows, ch.ring_idx, ch.wsrc, hd * 2, start - lo, ch.invalid);
    }
    if (!store_tail) {
        const lo64: i64 = if (ring_mode) 0 else @intCast(lo);
        try upload(e, ch.wlo, &lo64, 8);
    }
    const kv = ch.wsrc + (start - lo) * hd * 2;
    // Outside ring mode, attention reads only wsrc, including the gathered old prefix.
    if (!ring_mode) try tri_norm.kvNormRope(e.t, ch.y, lay.kv_norm, rope.cos, rope.sin, ch.pos, ring, ring_rows, ch.neg, c.eps, true, rd, kv, n, hd);
    var comp: tri_attn.Comp = .none;
    var n_idx: usize = 0;
    var padded = false;
    var n_comp_end: usize = 0;
    if (lay.ratio != 0) {
        const r: usize = lay.ratio;
        if (lay.comp_wkv != null and !kv_done) try kvSourceUpdate(e, ch, cs, sh, li);
        const src = sh.kv_layer orelse return error.NoKvSource;
        n_comp_end = (start + n) / r;
        // Only a new index selection reads vis. Other layers use the source's cidx.
        if (!store_tail or lay.idx_wq_b != null) {
            var vis_host: [4096]i64 = undefined;
            if (n > vis_host.len) return error.ChunkTooLong;
            for (0..n) |i| vis_host[i] = @intCast((start + i + 1) / r);
            try upload(e, ch.vis, &vis_host, n * 8);
        }
        if (lay.idx_wq_b) |wqb| {
            try attentionMark(pt, e.s, .a_core);
            try indexer(e, ch, cs, sh, li, wqb, src, n_comp_end, rope);
            try attentionMark(pt, e.s, .a_idx);
        }
        const kk = sh.kk orelse return error.NoIndexerSelection;
        comp = .{ .fp4 = .{ .codes = cs.comp_codes[src], .scales = cs.comp_scales[src] } };
        n_idx = kk;
        if (paddedPickCount(kk, n, one_split, c.index_topk)) |kp| {
            // sparse_attn: pad pick lists with -1 to whole 16-column tiles (prompt) or index_topk (split decode ring)
            try fill(e, ch.cidxp, 0xff, n * kp * 8);
            try e.ops.copyRows(e.s, ch.cidx, kk * 8, ch.cidxp, kp * 8, kk * 8, n);
            n_idx = kp;
            padded = true;
        }
    }
    const attn: tri_attn.Attn = .{
        .q = ch.q,
        .out = ch.o,
        .rows = n,
        .h = hl,
        .hd = hd,
        .sink = lay.sink,
        .wsrc = if (ring_mode) ring else ch.wsrc,
        .wsrc_rows = wsrc_rows,
        .wlo = ch.wlo,
        .ring = ring_mode,
        .parts = .{ .pm = ch.pm_, .pl = ch.pl_, .po = ch.po_ },
        .comp = comp,
        .idx = if (n_idx > 0) (if (padded) ch.cidxp else ch.cidx) else 0,
        .n_idx = n_idx,
        .pos = ch.pos,
        .scale = scale(hd),
        .window = c.window,
        .one_split = one_split,
        .native_prefill = e.sparse_mla_pf,
        .native_prefill_grid_y = e.sparse_mla_pf_grid_y,
        .native_prefill_block_x = e.sparse_mla_pf_block_x,
        .native_prefill_shared = e.sparse_mla_pf_shared,
    };
    // TF_DS_KV_SHARD: the extent's compressed rows are on its owner only: the picked ones fetched to the other rank
    if (cs.own != null and n_idx > 0) try shardAttend(e, ch, cs, attn, n_comp_end) else try tri_attn.sparseAttn(e.t, attn);
    try attentionMark(pt, e.s, .a_core);
    try tri_norm.ropeHeads(e.t, ch.o, rope.cos, rope.sin, ch.pos, rd, true, n, hl, hd);
    try attentionMark(pt, e.s, .a_x);
    // ring[pos[-keep:] % R] = kv[-keep:] (ring mode wrote them before the attention)
    const keep = window.keep();
    if (!ring_mode and !store_tail and keep > 0) {
        try uploadRingIndices(e, ch.ring_idx, start + n - keep, keep, ring_rows);
        try e.ops.scatterRows(e.s, kv + (n - keep) * hd * 2, hd * 2, ch.ring_idx, ring, hd * 2, hd * 2, keep);
        try attentionMark(pt, e.s, .a_core);
    }
    if (tbo) |side| {
        const fmt = gatherFormat(e, ch, adapted);
        const t: Tbo = .{ .e = e, .ch = ch, .lay = &e.w.layers[li], .side = side, .fmt = fmt };
        try Tbo.run(t, e.comm.rank, ch.ga, n, c.hidden, fmt);
        return attentionMark(pt, e.s, .a_woa);
    }
    // wo_a: each group's column block of o read in place, written into its column block of u; then wo_b to fp32
    const groups = lay.groups;
    const gk = hl * hd / groups;
    const uw = groups * lay.wo_a[0].n;
    var col: usize = 0;
    if (prompt_rows.denseOnGemm(n, e.gemm_rows)) {
        const views = lay.wo_a[0..groups];
        const batched = if (e.pf_lanes) |pf| try exl3_prefill.woa4(pf, e.s, ch.ws, views, ch.o, hl * hd, ch.u, uw, n) else false;
        if (!batched) {
            for (views, 0..) |wo, g| {
                try mm(e, ch, wo, ch.o + g * gk * 2, hl * hd, ch.u + col * 2, .bf16, uw);
                col += wo.n;
            }
        }
    } else {
        // one group: the column blocks of o read in place, written into u's column blocks
        var xs: [4]u64 = undefined;
        var outs: [4]u64 = undefined;
        for (lay.wo_a[0..groups], 0..) |wo, g| {
            xs[g] = ch.o + g * gk * 2;
            outs[g] = ch.u + col * 2;
            col += wo.n;
        }
        const lds = [_]usize{ hl * hd, hl * hd, hl * hd, hl * hd };
        const oss = [_]usize{ uw, uw, uw, uw };
        const dts = [_]exl3_linear.DType{ .bf16, .bf16, .bf16, .bf16 };
        try grouped(e, ch, n, lay.wo_a[0..groups], xs[0..groups], lds[0..groups], outs[0..groups], oss[0..groups], dts[0..groups]);
    }
    if (adapted) try loopWoA(e, li, n, ch.o, ch.u, 0, 0);
    if (e.two) |t| {
        try t.woB(e, ch, lay);
        return attentionMark(pt, e.s, .a_woa);
    }
    ch.pa_fmt = try mmWithFormat(e, ch, lay.wo_b, ch.u, uw, ch.pa, gatherFormat(e, ch, adapted), c.hidden);
    try attentionMark(pt, e.s, .a_woa);
    if (adapted) {
        try loopWoB(e, li, n, ch.u, ch.pa);
        try attentionMark(pt, e.s, .a_x);
    }
}

/// TF_DS_KV_SHARD's prompt attention (GLM 0118's sparse fetch, its final form: the chunk's history rows sent once):
/// the owner sends what the chunk's picks read, the other rank attends over that copy for its own 32 heads; both ranks
/// choose the same way from the same integers (shard.promptFetch) and run the same sends and receives in order.
/// - contiguous: the visible rows [0, n_comp_end) straight from the owner's plane into the fetch buffer at the same rows
///   (no kernel, no host read); the other rank runs the replicated launch with only its compressed pointers moved.
/// - union: the chunk's distinct picks (dsv41_shard.cu's mark and scan; their count read on the host, both ranks alike
///   from the replicated picks), the owner packing them in position order and the other rank renumbering its picks to
///   them; one send and the replicated launch over the whole chunk when they fit the buffer, else per block of
///   shard.blockRows rows (a block's union fits: at most its picks), a block of a one-pass chunk kept one pass.
/// Either way every row reads the same bytes in the same order as replicated (shard.zig's "prompt fetch" test), so its
/// bits are the replicated ones. The owner attends its own rows after its sends, so the other rank starts at once.
/// Needs GPU validation of the blocked launches against the whole-chunk one (docs/port/shard-attn.md).
/// Borrowed twins (the other part's free rows hold a copy of the filling prompt's latents, all or none, released
/// before the first round: Caches.twinned) skip this fetch entirely: their view is replicated, own null.
fn shardAttend(e: *const Engine, ch: *Chunk, cs: *const Caches, a: tri_attn.Attn, n_comp_end: usize) !void {
    const kv = e.kv orelse return error.NoKvShard;
    const own = cs.own.?;
    const c = e.c;
    const n = a.rows;
    const kk = a.n_idx;
    const cb = c.head_dim / 2;
    const sb = c.head_dim / 16;
    if (ch.sf_rows == 0 or n_comp_end > ch.sf_cum_rows) return error.NoKvShard;
    const peer = kv.sh.peer();
    const CSpan = @import("comm.zig").Span;
    const sf: tri_attn.Comp = .{ .fp4 = .{ .codes = ch.sf_codes, .scales = ch.sf_scales } };
    kv.stats.prompt_fetches += 1;
    kv.stats.prompt_picks += n * kk;
    switch (shard.promptFetch(n_comp_end, n, kk, ch.sf_rows)) {
        .contiguous => {
            if (own) {
                const spans = [_]CSpan{ .{ .ptr = a.comp.fp4.codes, .bytes = n_comp_end * cb }, .{ .ptr = a.comp.fp4.scales, .bytes = n_comp_end * sb } };
                try e.comm.sendSpans(&spans, peer, e.s);
                try tri_attn.sparseAttn(e.t, a);
            } else {
                const spans = [_]CSpan{ .{ .ptr = ch.sf_codes, .bytes = n_comp_end * cb }, .{ .ptr = ch.sf_scales, .bytes = n_comp_end * sb } };
                try e.comm.recvSpans(&spans, peer, e.s);
                var b = a;
                b.comp = sf;
                try tri_attn.sparseAttn(e.t, b);
            }
            kv.stats.prompt_rows += n_comp_end;
            kv.stats.prompt_bytes += n_comp_end * (cb + sb);
        },
        .@"union" => {
            // (a.idx's row stride: padded to whole 16-column tiles exactly when attention() padded it)
            const final = n > tri.decode_rows or a.one_split;
            const kos = if (final) (kk + 15) / 16 * 16 else kk;
            const total = try unionOf(e, ch, kv, 0, n, kk, n_comp_end);
            const B = shard.unionBlockRows(total, n, kk, ch.sf_rows);
            var r0: usize = 0;
            while (r0 < n) : (r0 += B) {
                const blk = shard.promptBlock(r0, n, B, a.h, a.hd, kk);
                const count = if (B == n) total else try unionOf(e, ch, kv, r0, blk.m, kk, n_comp_end);
                if (count > ch.sf_rows) return error.FetchTooLarge; // (both ranks: the same count)
                const spans = [_]CSpan{ .{ .ptr = ch.sf_codes, .bytes = count * cb }, .{ .ptr = ch.sf_scales, .bytes = count * sb } };
                if (own) {
                    try shard_ops.unionCompact(&kv.k, e.s, a.comp.fp4.codes, a.comp.fp4.scales, cb, sb, ch.sf_cum, n_comp_end, ch.sf_codes, ch.sf_scales);
                    try e.comm.sendSpans(&spans, peer, e.s);
                } else {
                    try shard_ops.unionRenumber(&kv.k, e.s, ch.cidx + blk.idx, kk, kk, blk.m, ch.sf_cum, n_comp_end, ch.sf_idx, kos);
                    try e.comm.recvSpans(&spans, peer, e.s);
                    var b = a;
                    if (B != n) {
                        b.q = a.q + blk.act;
                        b.out = a.out + blk.act;
                        b.pos = a.pos + blk.pos;
                        b.rows = blk.m;
                        b.one_split = final; // (a block of a one-pass chunk stays one pass, whatever its rows)
                    }
                    b.comp = sf;
                    b.idx = ch.sf_idx;
                    b.n_idx = kk;
                    try tri_attn.sparseAttn(e.t, b);
                }
                kv.stats.prompt_rows += count;
                kv.stats.prompt_bytes += count * (cb + sb);
            }
            if (own) try tri_attn.sparseAttn(e.t, a);
        },
    }
}

/// The union of rows [r0, r0 + m)'s picks below `limit` (shard.UnionRef): marked and scanned into ch.sf_cum on this
/// rank, both ranks alike (the picks are replicated), and its count read on the host (a stream synchronize: a prompt
/// chunk is never captured).
fn unionOf(e: *const Engine, ch: *Chunk, kv: *shard_ops.KvShard, r0: usize, m: usize, kk: usize, limit: usize) !usize {
    try fill32(e, ch.sf_cum, 0, limit);
    try shard_ops.unionCount(&kv.k, e.s, ch.cidx + r0 * kk * 8, kk, kk, m, ch.sf_cum, limit, ch.sf_sums);
    try e.s.synchronize();
    var count: i32 = 0;
    try e.d.check(e.d.api.cuMemcpyDtoH_v2(&count, ch.sf_sums + shard_ops.scan_segs * 4, 4), "cuMemcpyDtoH");
    kv.stats.prompt_syncs += 1;
    if (count < 0 or count > m * kk) return error.BadFetch;
    return @intCast(count);
}

/// kv_source_update of a kv-source layer on the chunk (no earlier pending row: a chunk starting on a group boundary):
/// _compress's new latents (ratio 1: RMSNorm of the bf16 projection; ratio 2: of the pairs' softmax-weighted kv), its
/// positional store's last RAW rows, then the index keys (RMSNorm of idx_wk's projection, RoPE) and the RoPE'd latents
/// into the caches as FP4 (fp4_store).
fn kvSourceUpdate(e: *const Engine, ch: *Chunk, cs: *const Caches, sh: *Shared, li: usize) !void {
    const lay = e.w.layers[li];
    const c = e.c;
    const n = ch.n;
    const start = ch.start;
    const hd = c.head_dim;
    const rd = c.rope_dim;
    const r: usize = lay.ratio;
    const cwkv = lay.comp_wkv.?;
    if (start % r != 0) return notPorted(@src()); // the group's earlier rows from the positional store
    // TF_DS_KV_SHARD: a sharded view ends at its part's end (an extent never crosses a part: refused, not written past)
    if (cs.shard != null and start + n > cs.cap) return error.CrossesPart;
    const full = n / r;
    if (r == 1) {
        try mm(e, ch, cwkv, ch.x, c.hidden, ch.lat2, .bf16, hd);
        try e.exact.rmsNorm(e.s, ch.lat2, hd, lay.comp_norm, ch.lat, hd, n, hd, c.eps);
    } else {
        if (r != 2) return notPorted(@src());
        try mm(e, ch, cwkv, ch.x, c.hidden, ch.kvc, .fp32, hd);
        try mm(e, ch, lay.comp_wgate.?, ch.x, c.hidden, ch.scc, .fp32, hd);
        // rk[pw] = kv[-keep:], rs[pw] = score[-keep:]: pw = positions start + n - keep .. % RAW
        const keep: usize = @min(n, raw_rows);
        var idx: [raw_rows]i64 = undefined;
        for (0..keep) |j| idx[j] = @intCast((start + n - keep + j) % raw_rows);
        try upload(e, ch.raw_idx, &idx, keep * 8);
        try e.ops.scatterRows(e.s, ch.kvc + (n - keep) * hd * 4, hd * 4, ch.raw_idx, cs.raw_kv[li], hd * 4, hd * 4, keep);
        try e.ops.scatterRows(e.s, ch.scc + (n - keep) * hd * 4, hd * 4, ch.raw_idx, cs.raw_score[li], hd * 4, hd * 4, keep);
        if (full == 0) { // a one-row chunk (a prompt one past a chunk end): its row waits in the store, no new group
            sh.kv_layer = li;
            return;
        }
        try e.exact.compress2(e.s, ch.kvc, ch.scc, ch.lat2, full, hd);
        try e.exact.rmsNorm(e.s, ch.lat2, hd, lay.comp_norm, ch.lat, hd, full, hd, c.eps);
    }
    sh.kv_layer = li;
    // groups first // r .. and their positions group * r (the rotations _rot reads)
    var g_host: [4096]i64 = undefined;
    var p_host: [4096]i64 = undefined;
    if (full > g_host.len) return error.ChunkTooLong;
    for (0..full) |j| {
        g_host[j] = @intCast(start / r + j);
        p_host[j] = @intCast((start / r + j) * r);
    }
    try upload(e, ch.groups, &g_host, full * 8);
    try upload(e, ch.gpos, &p_host, full * 8);
    const rot = e.compressed;
    if (lay.idx_wk) |iwk| {
        const id = c.index_head_dim;
        try mmRows(e, ch, full, iwk, ch.lat, hd, ch.lat2, .bf16, id);
        try e.exact.rmsNorm(e.s, ch.lat2, id, lay.idx_k_norm, ch.ik, id, full, id, c.eps);
        try e.exact.rope(e.s, ch.ik, id, id - rd, rot.cos, rot.sin, ch.gpos, full, rd / 2, false);
        // switch "comp": the packed cache's rows in one launch (fp4_store: store_rows' bytes)
        try tri_attn.fp4Store(e.t, ch.ik, id, cs.idx_codes[li], cs.idx_scales[li], ch.groups, full, id, 32, false);
    }
    // TF_DS_KV_SHARD: only the extent's owner holds (and stores) its compressed rows; the other rank's view has none
    if (cs.own != null and !cs.own.?) return;
    try e.ops.copyRows(e.s, ch.lat, hd * 2, ch.lat2, hd * 2, hd * 2, full);
    try e.exact.rope(e.s, ch.lat2, hd, hd - rd, rot.cos, rot.sin, ch.gpos, full, rd / 2, false);
    try tri_attn.fp4Store(e.t, ch.lat2, hd, cs.comp_codes[li], cs.comp_scales[li], ch.groups, full, hd, 16, true);
}

/// vis[r0..][0..m] at a 16-byte-aligned address, as the kit's indexer variants take VIS: the view, else a copy.
fn visBlock(e: *const Engine, ch: *const Chunk, r0: usize, m: usize) !u64 {
    const view = ch.vis + r0 * 8;
    if (view % 16 == 0) return view;
    try e.ops.copyRows(e.s, view, m * 8, ch.vis_blk, m * 8, m * 8, 1);
    return ch.vis_blk;
}

/// The indexer of a layer with index queries (switch "prompt_keys", layers before the candidate source): the
/// queries (idx_wq_b of q's latent, RoPE, fp4_qd's bytes), the heads' weights (x.float() @ idx_proj.t() through cuBLAS,
/// to bf16, times idx_dim ** -0.5 * idx_heads ** -0.5), each row's int64 keys of the kv source's index keys and the
/// top-k selection into cidx.
fn indexer(e: *const Engine, ch: *Chunk, cs: *const Caches, sh: *Shared, li: usize, wqb: weights.Linear, src: usize, n_comp_end: usize, rope: Rope) !void {
    const lay = e.w.layers[li];
    const c = e.c;
    const n = ch.n;
    const ih = c.index_heads;
    const id = c.index_head_dim;
    if (n_comp_end == 0) { // cidx [n, 0]: no compressed entry yet (a one-token prompt), the attention reads none
        sh.kk = 0;
        return;
    }
    if (n_comp_end > ch.max_comp) return error.ChunkTooLong;
    try mm(e, ch, wqb, ch.qr, lay.wq_a.n, ch.iq, .bf16, ih * id);
    try tri_norm.ropeHeads(e.t, ch.iq, rope.cos, rope.sin, ch.pos, c.rope_dim, false, n, ih, id);
    // switch "idx": fp4_qd's bytes in one launch
    try tri_attn.fp4QdP2(e.t, ch.iq, ch.iq4, n * ih * id);
    if (n <= tri.decode_rows) {
        // a decode-sized chunk: the row-invariant matmul of the fp16 projection (rowmm2)
        try tri_norm.rowmm2(e.t, ch.x, c.hidden, lay.idx_proj_h, ch.wl, n, c.hidden, ih);
    } else {
        try e.ops.toF32(e.s, ch.x, ch.xf, n * c.hidden);
        try e.blas.xwT(ch.xf, lay.idx_proj, ch.wl, n, c.hidden, ih);
    }
    try e.exact.bf16Scale(e.s, ch.wl, ch.iw, n * ih, exact.indexScale(id, ih));
    const kk = @min(c.index_topk, n_comp_end);
    // rows in blocks so the [rows, n_comp] keys stay bounded at long contexts, each a multiple of 16 rows
    const rb = indexRowBlock(n, n_comp_end);
    if (rb * n_comp_end > key_elems) return error.ChunkTooLong;
    const keyed = li != c.candidate_source and !(c.candidate_source < li) and kk & (kk - 1) == 0;
    const k: tri_index.IndexK = .{ .fp4 = .{ .codes = cs.idx_codes[src], .scales = cs.idx_scales[src] } };
    var torch_topk: tri_index.TopK = .{ .top = ch.ktop, .prefill512 = if (n >= 256) e.pf.prefill_topk else null, .all_widths = idx_split_balanced, .ctx = e, .run = torchTopk };
    if (keyed and tri_index.prunes(n_comp_end, kk) and (rb > pruned_rows or ch.pbufs.cand == 0)) return error.ChunkTooLong;
    // the candidate source and the layers after it: fp32 scores, the pool (_candidates at the source, apply_candidates
    // after it), topk_indices and -1 past vis. While every block of the scores fits in the pool (cand_blocks of them)
    // the pool keeps each block with a finite score (the newest pinned: it holds the row's last visible key) and
    // apply_candidates rewrites only scores already -inf: no launch changes a byte. Past it the source's block maxima
    // (the newest block pinned to +inf) pick the pool's cand_blocks blocks (topk_indices: ties to the lower block), the
    // picked blocks with a finite maximum make the chunk's mask, and the later layers' scores outside it become -inf.
    const cb = c.candidate_block;
    const nbk = (n_comp_end + cb - 1) / cb;
    const pooled = !keyed and nbk > c.candidate_blocks;
    if (pooled and (ch.pool == 0 or nbk > ch.pool_ms)) return error.ChunkTooLong;
    const pk = @min(c.candidate_blocks, nbk);
    // TP2 (idx_split / idx_split_balanced): split prompt_keys rows between ranks and all-gather their selections.
    // Every block keeps the replicated loop's row-independent math and 16-row alignment, so each row's selection has
    // the exact same bits; the gather below gives both ranks every row's.
    const ke = @min(ch.cap * ch.max_comp, key_elems);
    const split_plan = if (keyed and e.two == null and e.world == 2 and e.comm.world == 2)
        indexSplitPlan(n, n_comp_end, rb, kk, ke, idx_split_min_comp, idx_split, idx_split_balanced)
    else
        null;
    const mine: [2]usize = if (split_plan) |sp| (if (e.comm.rank == 0) .{ 0, sp.h0 } else .{ sp.h0, n }) else .{ 0, n };
    const step_rb = indexSubBlockRows(mine[1] - mine[0], rb, split_plan != null and idx_split_balanced);
    var r0: usize = mine[0];
    while (r0 < mine[1]) : (r0 += step_rb) {
        // the block's rows: iq[r0:r1] and wts[r0:r1] as views (their offsets the served pointers'), vis[r0:r1] at a
        // 16-byte-aligned address (visBlock), its selection into cidx[r0:r1]
        const m = @min(mine[1], r0 + step_rb) - r0;
        const q = ch.iq4 + r0 * ih * id * 2;
        const wb = ch.iw + r0 * ih * 2;
        const vr = try visBlock(e, ch, r0, m);
        const out = ch.cidx + r0 * kk * 8;
        if (keyed) {
            torch_topk.format = try tri_index.prefillScore(e.t, e.index_score, e.ops.compact, q, k, wb, vr, n_comp_end, ch.keys, ch.tmax, m, ih, id);
            try tri_index.topkSelectPruned(e.t, ch.keys, n_comp_end, ch.tmax, kk, vr, out, ch.pbufs, torch_topk, m, n_comp_end);
        } else {
            try tri_index.indexScore(e.t, q, k, wb, vr, n_comp_end, ch.score, null, false, null, false, m, ih, id);
            const mrows = ch.pool + r0 * ch.pool_ms;
            if (pooled and li == c.candidate_source) {
                try e.ops.blockMax(e.s, ch.score, n_comp_end, n_comp_end, cb, vr, ch.bmax, nbk, m);
                try e.ops.topkIndices(e.s, ch.bmax, nbk, m, nbk, pk, ch.every, ch.pidx);
                try e.ops.poolPick(e.s, ch.bmax, nbk, nbk, ch.pidx, pk, mrows, ch.pool_ms, 0, m);
            } else if (pooled and c.candidate_source < li) {
                if (!sh.pool) return error.NoCandidatePool;
                try e.ops.applyPool(e.s, ch.score, n_comp_end, n_comp_end, cb, mrows, ch.pool_ms, m);
            }
            try e.ops.topkIndices(e.s, ch.score, n_comp_end, m, n_comp_end, kk, vr, out);
        }
    }
    if (split_plan) |sp| {
        // `big` rows a rank into keys [2, big, kk] (free now: the blocks' launches before it on the stream are done
        // with it): rank 0 the rows [0, big) (its own [0, h0) first), rank 1 the rows [n - big, n) (its own [h0, n)
        // last); the rest of each part is the other rank's rows, dropped. Each rank then copies the other's rows into
        // cidx: int64 ids moved, no arithmetic.
        const h0 = sp.h0;
        const big = sp.big;
        std.debug.assert(0 < h0 and h0 < n and big <= n);
        const row = kk * 8;
        const send = if (e.comm.rank == 0) ch.cidx else ch.cidx + (n - big) * row;
        try e.comm.allGather(send, ch.keys, big * kk, .i64, e.s);
        if (e.comm.rank == 0) {
            try e.ops.copyRows(e.s, ch.keys + (big + h0 + big - n) * row, row, ch.cidx + h0 * row, row, row, n - h0);
        } else {
            try e.ops.copyRows(e.s, ch.keys, row, ch.cidx, row, row, h0);
        }
    }
    if (pooled and li == c.candidate_source) sh.pool = true;
    sh.kk = kk;
}

/// topk_select's torch step, keys.topk(k).values: the top-k set of the unique int64 keys (ops.topkI64).
pub fn torchTopk(ctx: ?*const Engine, _: tri.Tri, keys: u64, ks: usize, rows: usize, n: usize, k: usize, top: u64) anyerror!void {
    const e = ctx.?;
    try e.ops.topkI64(e.s, keys, ks, rows, n, k, top);
}

/// hd ** -0.5 as Triton passes the Python float: rounded to fp32.
pub fn scale(hd: usize) f32 {
    return @floatCast(std.math.pow(f64, @floatFromInt(hd), -0.5));
}

/// Comm.gather: [world, n, D] fp32 of every rank's partial, in rank order.
pub fn gather(e: *const Engine, ch: *const Chunk, src: u64, dst: u64) !void {
    if (e.two) |t| return t.quarters(e, src, dst, ch.n, t.ow, 4); // 2D: the same [2, n, D] from the four quarters
    try e.comm.allGather(src, dst, ch.n * e.c.hidden, .f32, e.s);
}

/// TF_DS_PF_GATHER_BF16=1 / TF_DS_PF_GATHER_FP16=1: [world, n, D] 2-byte partials in rank order.
pub fn gatherWithFormat(e: *const Engine, ch: *const Chunk, src: u64, dst: u64, fmt: GatherFormat) !void {
    switch (fmt) {
        .f32 => try gather(e, ch, src, dst),
        .bf16 => try e.comm.allGather(src, dst, ch.n * e.c.hidden, .bf16, e.s),
        .f16_s16 => try e.comm.allGather(src, dst, ch.n * e.c.hidden, .f16, e.s),
    }
}

/// Layer `li`'s FFN mixes: hc_pre_pf with the gathered attention partials posted into the streams first; x the MoE's
/// input rows, pre_f / post / comb the FFN's.
pub fn ffnMixes(e: *const Engine, ch: *Chunk, li: usize) !void {
    const lay = e.w.layers[li];
    const c = e.c;
    const ga_fmt = ch.ga_fmt;
    ch.ga_fmt = .f32;
    if (try fusedMix(e, ch, lay.hc_ffn, ch.pre_a, lay.ffn_norm, ch.pre_f, ch.ga, ga_fmt, 0)) return;
    if (ga_fmt != .f32) {
        switch (ga_fmt) {
            .bf16 => try e.ops.hcPostBf16(e.s, ch.ga, ch.h, ch.post, ch.comb, ch.h_alt, ch.n, c.hidden),
            .f16_s16 => try e.ops.hcPostF16(e.s, ch.ga, ch.h, ch.post, ch.comb, ch.h_alt, ch.n, c.hidden),
            .f32 => unreachable,
        }
        swapStreams(ch, ch.h_alt);
        try tri_basic.hcPre(e.t, ch.h, lay.hc_ffn[0], lay.hc_ffn[1], lay.hc_ffn[2], ch.pre_a, lay.ffn_norm, c.eps, c.hc_eps, c.hc_iters, ch.x, ch.pre_f, ch.post, ch.comb, ch.part, ch.n, c.hidden);
        return;
    }
    const src = try tri_hc.hcPrePf(e.t, ch.h, lay.hc_ffn[0], lay.hc_ffn[1], lay.hc_ffn[2], ch.pre_a, lay.ffn_norm, c.eps, c.hc_eps, c.hc_iters, ch.x, ch.pre_f, ch.post, ch.comb, ch.part, .{ .gathered = ch.ga, .world = e.world, .h_out = ch.h_alt }, ch.n, c.hidden);
    swapStreams(ch, src);
}

/// Model.moe of a prompt chunk: the gate's logits in fp32 (x.float() @ gate_w.float().t(), one cuBLAS GEMM as torch
/// issues it), the routing (the shared expert in every row's last slot) and the routed experts: the partial pm [n, D].
pub fn moe(e: *const Engine, ch: *Chunk, li: usize) !void {
    _ = try moeImpl(false, e, ch, li);
}

/// Returns the actual format written to `ch.pm` (`.bf16`/`.f16_s16` on direct-FP8 TFQ3 fast path, else `.f32`).
pub fn moeImpl(comptime adapted: bool, e: *const Engine, ch: *Chunk, li: usize) !GatherFormat {
    const lay = e.w.layers[li];
    const c = e.c;
    const n = ch.n;
    const d = c.hidden;
    const sl = e.slots();
    const shared_id = sharedId(e, lay);
    const window = prompt_rows.moeInWindow(n, e.window_rows);
    // TF_DS_TFQ3_PF_SHARED_OVERLAP=1: ch.ga is dead after ffnMixes; pre-dequantize shared gate|up weights on
    // high-priority prefill_side concurrently with router + FWHT (no blas_ws or xrot touch until sd.fork).
    const preforked = if (e.two == null) blk: {
        if (lay.tfq3) |tl| if (e.tq) |t| {
            break :blk try tfq3.preforkSharedGateUp(t, e.s, tl, adapted, window, n);
        };
        break :blk false;
    } else false;
    errdefer if (preforked) tfq3.syncPrefillSide(e.tq.?);
    var kc: usize = 0;
    if (e.router != null and n <= 16 and ch.spans.len == 0) {
        try e.router.?.run(e.s, .{
            .x = ch.x,
            .w = lay.gate_w,
            .bias = lay.gate_b,
            .pick = ch.pick,
            .wts = ch.wts,
            .logits = ch.gl,
            .count = ch.router_count,
            .rows = @intCast(n),
            .shared_id = @intCast(shared_id),
            .scale = c.routed_scaling,
        });
    } else if (n <= tri.decode_rows) {
        // a decode-sized chunk: the row-invariant gate (rowmm_gate's chunk sums) and its routing
        kc = try tri_norm.rowmmGate(e.t, ch.x, d, lay.gate_w, ch.gl, n, d, c.experts);
        try tri_norm.route(e.t, ch.gl, kc, lay.gate_b, c.top_k, c.routed_scaling, shared_id, ch.pick, ch.wts, n, c.experts, sl);
    } else {
        try e.ops.toF32(e.s, ch.x, ch.xf, n * d);
        try e.ops.f16ToF32(e.s, lay.gate_w, ch.gate_f, c.experts * d);
        try e.blas.xwT(ch.xf, ch.gate_f, ch.logits, n, d, c.experts);
        try tri_norm.route(e.t, ch.logits, 0, lay.gate_b, c.top_k, c.routed_scaling, shared_id, ch.pick, ch.wts, n, c.experts, sl);
    }
    try routeSpans(e, ch, lay, shared_id, sl, kc);
    if (e.wsp_dump) |wd| {
        wd.prefillRows(ch.start, n);
        wd.captureLayer(e.d, e.s, li, ch.x, ch.pick, ch.wts, if (n <= tri.decode_rows) ch.gl else ch.logits, kc) catch |err| wd.fail(err);
    }
    if (adapted) {
        try loopExpertsImpl(e, ch, li, n, ch.x, ch.pick, ch.wts, ch.pm, window, preforked);
        return .f32;
    }
    if (e.two) |t| {
        try t.experts(e, ch, lay); // 2D: gate / up here, the intermediate's exchange, down here
        return .f32;
    }
    if (lay.tfq3) |tl| return tfq3.moeWithOutFormatPreforked(e.tq orelse return error.Tfq3NotReady, .prompt, e.ex, e.s, tl, lay.experts, window, ch.xsd, ch.xs, ch.x, d, ch.pick, ch.wts, ch.pm, n, c.swiglu_limit, gatherFormat(e, ch, adapted), preforked);
    // routed(): a chunk of fewer than EXACT_ROWS rows (Engine.window_rows) takes the decode window's fused path and scratch
    if (window) {
        try exl3_experts.decode(e.ex, e.s, lay.experts, ch.xsd, ch.x, d, ch.pick, ch.wts, ch.pm, n, c.swiglu_limit);
        return .f32;
    }
    try exl3_experts.prompt(e.ex, e.s, lay.experts, ch.xs, ch.x, d, ch.pick, ch.wts, ch.pm, n, c.swiglu_limit);
    return .f32;
}

/// Bounded row groups share the normal dense decode launcher and split-K counters.
fn sharedLinear(e: *const Engine, ch: *const Chunk, l: weights.Linear, n: usize, x: u64, y: u64, stride: usize, ty: exl3_linear.DType) !void {
    var row: usize = 0;
    const bytes: usize = if (ty == .f32) 4 else 2;
    while (row < n) {
        const take = @min(128, n - row);
        try grouped(e, ch, take, &.{l}, &.{x + row * l.k * 2}, &.{l.k}, &.{y + row * stride * bytes}, &.{stride}, &.{ty});
        row += take;
    }
}

pub fn loopExperts(e: *const Engine, ch: *const Chunk, li: usize, n: usize, x: u64, pick: u64, wts: u64, out: u64, window: bool) !void {
    return loopExpertsImpl(e, ch, li, n, x, pick, wts, out, window, false);
}

fn loopExpertsImpl(e: *const Engine, ch: *const Chunk, li: usize, n: usize, x: u64, pick: u64, wts: u64, out: u64, window: bool, preforked_gu: bool) !void {
    const r = e.recurrent.?;
    const lay = e.w.layers[li];
    const l: tfq3.SharedLora = .{ .ad = r.adapter, .sc = r.scratch, .layer = &r.adapter.layers[li], .ep = r.epilogue, .x = x };
    const limit = e.c.swiglu_limit;
    if (lay.tfq3) |tl| if (tl.has_fused_shared) {
        const t = e.tq orelse return error.Tfq3NotReady;
        // q is dead after attention and holds 16384 BF16s per TP2 row.
        if (tfq3.canUseDwFusedAdapted(t, tl, window, n))
            return tfq3.dwFusedAdapted(t, e.s, tl, l, ch.q, pick, wts, out, n, limit);
        return tfq3.adaptedMoePreforked(t, e.s, tl, l, x, pick, wts, out, n, limit, preforked_gu);
    };

    const ls = e.loop_shared[li].?;
    const d = e.c.hidden;
    const i = ls[0].n;
    // Attention's q and pa are dead after the attention gather and FFN mix.
    const gu = ch.q;
    const act = gu + 4 * n * i;
    const partial = ch.pa;
    try sharedLinear(e, ch, ls[0], n, x, gu, 2 * i, .bf16);
    try sharedLinear(e, ch, ls[1], n, x, gu + 2 * i, 2 * i, .bf16);
    try l.gateUp(e.s, n, i, gu);
    try l.ep.activate(e.s, gu, act, n, i, limit);
    try sharedLinear(e, ch, ls[2], n, act, partial, d, .f32);
    try l.down(e.s, n, act, partial);

    if (lay.tfq3) |tl| {
        const t = e.tq.?;
        try copy(e, partial, t.sc.shared, n * d * 4);
        try tfq3.routed(t, e.s, tl, x, d, pick, n, limit);
        return tfq3.combine(t, e.s, d, tl.experts, pick, wts, out, n);
    }
    const slots = e.c.top_k;
    try e.ops.copyRows(e.s, pick, (slots + 1) * 4, ch.pick_vl, slots * 4, slots * 4, n);
    try e.ops.copyRows(e.s, wts, (slots + 1) * 4, ch.wts_vl, slots * 4, slots * 4, n);
    if (window) {
        var sc = ch.xsd;
        sc.slots = slots;
        try exl3_experts.decode(e.ex, e.s, lay.experts, sc, x, d, ch.pick_vl, ch.wts_vl, out, n, limit);
    } else {
        var sc = ch.xs;
        sc.slots = slots;
        try exl3_experts.prompt(e.ex, e.s, lay.experts, sc, x, d, ch.pick_vl, ch.wts_vl, out, n, limit);
    }
    try l.ep.combineShared(e.s, out, partial, wts, n, d);
}

/// The id routing puts in every row's last slot: the shared expert's, the last of the layer's EXL3 group (a TFQ3
/// layer: the routed experts' count, the id production's group gives it; the group holds the shared expert alone).
pub fn sharedId(e: *const Engine, lay: weights.Layer) usize {
    return if (lay.tfq3 != null) e.c.experts else lay.experts.count - 1;
}

/// The VL routing (Gate.forward's bias = where(image_mask, bias_vl, bias)) as the served build runs it (recording v0's
/// launches): every row routed with the text bias, then each span's rows of the gate's output (the logits, or a
/// decode-sized chunk's chunk sums [n, kc, NE]) routed again with the image bias in a launch of their own, their picks and
/// weights put over the text ones. Row by row the routing is independent, so the text rows keep theirs.
fn routeSpans(e: *const Engine, ch: *Chunk, lay: weights.Layer, shared_id: usize, sl: usize, kc: usize) !void {
    if (ch.spans.len == 0) return;
    if (lay.gate_b_vl == 0) return error.NoImageRoutingBias;
    const c = e.c;
    const n = ch.n;
    const src = if (n <= tri.decode_rows) ch.gl else ch.logits;
    const row = @max(kc, 1) * c.experts * 4;
    for (ch.spans) |sp| {
        const o = overlap(sp, ch.start, n) orelse continue;
        const rows = o[1] - o[0];
        try tri_norm.route(e.t, src + o[0] * row, kc, lay.gate_b_vl, c.top_k, c.routed_scaling, shared_id, ch.pick_vl, ch.wts_vl, rows, c.experts, sl);
        const dd = e.d;
        try dd.check(dd.api.cuMemcpyDtoDAsync_v2(ch.pick + o[0] * sl * 4, ch.pick_vl, rows * sl * 4, e.s.handle), "cuMemcpyDtoDAsync");
        try dd.check(dd.api.cuMemcpyDtoDAsync_v2(ch.wts + o[0] * sl * 4, ch.wts_vl, rows * sl * 4, e.s.handle), "cuMemcpyDtoDAsync");
    }
}

/// Engram on the host: the hasher (the compressed token map, the multipliers), this rank's hash columns [lo, hi) of
/// each Engram layer's, its tables and readers, and host buffers for a chunk's rows (model.py's Engram).
pub const EngramHost = struct {
    unique_reads: bool = false,
    local_gate: ?cuda.Function = null,
    local_gate_bf16: ?cuda.Function = null,
    local_gate_f16: ?cuda.Function = null,
    pf_opt: bool = false, // enabled only after Model.agree on both TP2 ranks
    hasher: engram.Hasher,
    tables: *const engram_io.Tables,
    pool: *engram_io.Pool,
    lo: usize,
    hi: usize,
    hashes: []i64, // [cap][layers][cols]
    flat: []i64, // [cap * (hi - lo)]
    w: []u8, // FP8 rows
    s: []u8, // their E8M0 scales
    rows: []u16, // bf16 [cap, (hi - lo) * head_dim]
    aio: ?*engram_aio.Aio = null, // a round's reads by Linux AIO on the tables' O_DIRECT descriptors (else the pool)
    paio: ?*engram_aio.Aio = null, // a prompt chunk's reads the same way, on a ring of its own (else the pool)
    // the rounds' Engram host time (ns, summed; a profile reads it): hashing, the table reads, the decode, the upload
    io: ?std.Io = null,
    t_hash: u64 = 0,
    t_read: u64 = 0,
    t_decode: u64 = 0,
    t_upload: u64 = 0,
    calls: u64 = 0,
    // a prompt chunk's rows read ahead on a thread (engramReadAhead): Engram layer j's rows of the chunk at
    // [ahead_start, ahead_start + ahead_n), ready when ahead_ready[j]
    ahead_w: [2][]u8 = .{ &.{}, &.{} },
    ahead_s: [2][]u8 = .{ &.{}, &.{} },
    ahead_rows: [2][]u16 = .{ &.{}, &.{} },
    ahead_flat: [2][]i64 = .{ &.{}, &.{} },
    ahead_ready: [2]bool = .{ false, false },
    ahead_start: usize = 0,
    ahead_n: usize = 0,
    ahead_err: ?anyerror = null,
    // TF_DS_ENGRAM_LEAD=1 (engram_lead.zig): layer j's rows of the chunk at lead_start[j] in ahead_rows[j], on ring j
    lead_on: bool = false,
    lead_ring: [2]?*engram_aio.Aio = .{ null, null },
    lead_hashes: [2][]i64 = .{ &.{}, &.{} },
    lead_start: [2]usize = .{ std.math.maxInt(usize), std.math.maxInt(usize) },
    lead_n: [2]usize = .{ 0, 0 },
    lead_ready: [2]bool = .{ false, false },
    lead_err: [2]?anyerror = .{ null, null },
    lead_late: u64 = 0, // reads that started at their own chunk, with no lead
    // a profile's prompt Engram split (ns summed, the stream synchronized at each cut): the rows ready on the host,
    // their upload, the projection, the quarters' exchange, the sum and gate
    p_rows: u64 = 0,
    p_upload: u64 = 0,
    p_mm: u64 = 0,
    p_x: u64 = 0,
    p_gate: u64 = 0,
    p_calls: u64 = 0,

    pub fn init(gpa: std.mem.Allocator, c: *const Config, hasher: engram.Hasher, tables: *const engram_io.Tables, pool: *engram_io.Pool, rank: usize, world: usize, cap: usize) !EngramHost {
        const cols = hasher.cols();
        const lo = rank * cols / world;
        const hi = (rank + 1) * cols / world;
        const k = hi - lo;
        const t = tables.layers.get(@intCast(c.engram_layers.slice()[0])) orelse return error.MissingEngramTable;
        // a table short of any column's ids would fail one rank's reads and not the other's (the ranks split the
        // columns): both refuse it here, before any collective, from the same tables and the same hasher
        for (c.engram_layers.slice(), 0..) |id, l| {
            const tl = tables.layers.get(@intCast(id)) orelse return error.MissingEngramTable;
            if (tl.rows < hasher.rowsNeeded(l)) {
                std.log.warn("dsv41: Engram layer {d}'s table has {d} rows; its hashes reach {d}", .{ id, tl.rows, hasher.rowsNeeded(l) });
                return error.BadEngramTable;
            }
        }
        var aw: [2][]u8 = .{ &.{}, &.{} };
        var as: [2][]u8 = .{ &.{}, &.{} };
        var ar: [2][]u16 = .{ &.{}, &.{} };
        var af: [2][]i64 = .{ &.{}, &.{} };
        for (0..@min(2, c.engram_layers.slice().len)) |j| {
            const tj = tables.layers.get(@intCast(c.engram_layers.slice()[j])) orelse return error.MissingEngramTable;
            aw[j] = try gpa.alloc(u8, cap * k * tj.row_w);
            as[j] = try gpa.alloc(u8, cap * k * tj.row_s);
            ar[j] = try gpa.alloc(u16, cap * k * tj.row_w);
            af[j] = try gpa.alloc(i64, cap * k);
        }
        return .{
            .unique_reads = enabled("TF_DS_PREFILL_ENGRAM_UNIQUE"),
            .ahead_w = aw,
            .ahead_s = as,
            .ahead_rows = ar,
            .ahead_flat = af,
            .hasher = hasher,
            .tables = tables,
            .pool = pool,
            .lo = lo,
            .hi = hi,
            .hashes = try gpa.alloc(i64, cap * hasher.layers * cols),
            .flat = try gpa.alloc(i64, cap * k),
            .w = try gpa.alloc(u8, cap * k * t.row_w),
            .s = try gpa.alloc(u8, cap * k * t.row_s),
            .rows = try gpa.alloc(u16, cap * k * t.row_w),
        };
    }

    pub fn readDecode(eh: *const EngramHost, ring: ?*engram_aio.Aio, t: engram_io.Table, ids: []const i64, w: []u8, s: []u8, rows: []u16) !void {
        const out = rows[0 .. ids.len * t.row_w];
        const plan = if (eh.unique_reads) UniqueRows.plan(ids, std.mem.sliceAsBytes(out)) else null;
        const read_ids = if (plan) |p| p.ids else ids;
        const rw = w[0 .. read_ids.len * t.row_w];
        const rs = s[0 .. read_ids.len * t.row_s];
        if (ring) |aio| try aioGather(aio, t, read_ids, rw, rs) else try eh.pool.gather(t, read_ids, rw, rs);
        if (plan) |p| p.expand(w, s, t.row_w, t.row_s);
        engram.decodeRows(w, s, out, ids.len, t.row_w, t.row_s, 8);
    }

    /// TF_DS_ENGRAM_LEAD: each Engram layer's prompt reader gets a hash buffer of its own and its ring, rings[j].
    pub fn useLead(eh: *EngramHost, gpa: std.mem.Allocator, cap: usize, rings: [2]*engram_aio.Aio) !void {
        for (&eh.lead_hashes) |*h| h.* = try gpa.alloc(i64, cap * eh.hasher.layers * eh.hasher.cols());
        eh.lead_ring = .{ rings[0], rings[1] };
        eh.lead_on = true;
    }
};

/// A prompt chunk's Engram layer j rows ahead of its layer, on a thread of the caller's while the GPU runs the layers
/// before it: the n-grams hashed (j 0: every layer's at once), the rows read and decoded into ahead_rows[j], exactly
/// as engramApply would at the layer. Errors land in ahead_err.
pub fn engramReadAhead(eh: *EngramHost, c: *const Config, seq: []const i32, start: usize, n: usize, j: usize) void {
    engramAhead1(eh, c, seq, start, n, j) catch |err| {
        eh.ahead_err = rankFault(err);
    };
}

/// The next chunk's rows of both Engram layers (fillChunk starts it once this chunk's last Engram layer is applied).
pub fn engramReadAheadAll(eh: *EngramHost, c: *const Config, seq: []const i32, start: usize, n: usize) void {
    for (0..@min(2, c.engram_layers.slice().len)) |j| {
        engramAhead1(eh, c, seq, start, n, j) catch |err| {
            eh.ahead_err = rankFault(err);
            return;
        };
    }
}

fn engramAhead1(eh: *EngramHost, c: *const Config, seq: []const i32, start: usize, n: usize, j: usize) !void {
    const li = c.engram_layers.slice()[j];
    const t = eh.tables.layers.get(@intCast(li)) orelse return error.MissingEngramTable;
    const cols = eh.hasher.cols();
    const k = eh.hi - eh.lo;
    if (j == 0) eh.hasher.hashes(seq, start, n, eh.hashes[0 .. n * eh.hasher.layers * cols]);
    for (0..n) |r| {
        for (0..k) |q| eh.ahead_flat[j][r * k + q] = eh.hashes[(r * eh.hasher.layers + j) * cols + eh.lo + q];
    }
    const m = n * k;
    // by AIO on the prompt's ring when it is open (the main thread reads by it only after joining this one)
    try eh.readDecode(eh.paio, t, eh.ahead_flat[j][0..m], eh.ahead_w[j], eh.ahead_s[j], eh.ahead_rows[j]);
    eh.ahead_ready[j] = true;
}

/// An Engram row read that failed on this rank alone (a disk or memory fault; the peer's own read went through) leaves
/// this rank without its part of the layer's allGather while the peer waits in it, so the ranks cannot go on together:
/// the error becomes EngramRankFault, which ends the pair (round.pair_ending) instead of failing one request. It is
/// applied where a read's error is made or stored (engramRows, the read-ahead, TF_DS_ENGRAM_LEAD's reader). Any other
/// error passes through unchanged.
pub fn rankFault(err: anyerror) anyerror {
    switch (err) {
        error.ReadFailed, error.EndOfFile, error.OutOfMemory, error.RowOutOfRange => {
            std.log.warn("dsv41: an Engram row read failed on this rank ({s}); the ranks end", .{@errorName(err)});
            return error.EngramRankFault;
        },
        else => return err,
    }
}

/// Layer slot l's decoded rows of chunk [start, start + n) (engramApply's host part): read ahead if ready, else here.
pub fn engramRows(eh: *EngramHost, l: usize, t: engram_io.Table, seq: []const i32, start: usize, n: usize) ![]u16 {
    const cols = eh.hasher.cols();
    const k = eh.hi - eh.lo;
    const m = n * k;
    const lead = eh.lead_on and l < 2;
    if (lead) {
        if (eh.lead_ready[l] and eh.lead_start[l] == start and eh.lead_n[l] == n) {
            eh.lead_ready[l] = false;
            return eh.ahead_rows[l];
        }
    } else if (l < 2 and eh.ahead_ready[l] and eh.ahead_start == start and eh.ahead_n == n) {
        eh.ahead_ready[l] = false;
        return eh.ahead_rows[l];
    }
    eh.hasher.hashes(seq, start, n, eh.hashes[0 .. n * eh.hasher.layers * cols]);
    for (0..n) |r| {
        for (0..k) |j| eh.flat[r * k + j] = eh.hashes[(r * eh.hasher.layers + l) * cols + eh.lo + j];
    }
    // (TF_DS_ENGRAM_LEAD: on this layer's ring, its reader joined; the other layer's may be reading on its own)
    const ring = if (lead) eh.lead_ring[l] else eh.paio;
    eh.readDecode(ring, t, eh.flat[0..m], eh.w, eh.s, eh.rows) catch |err| return rankFault(err);
    return eh.rows[0 .. m * t.row_w];
}

/// First occurrences retain their order. The lookup, compact ids and source indices
/// live in this reader's BF16 output until decode starts. A narrow table can use
/// the original read path if its output cannot hold the temporary indices.
const UniqueRows = struct {
    ids: []const i64,
    source: []const u32,

    fn plan(ids: []const i64, storage: []u8) ?UniqueRows {
        var buffer = std.heap.FixedBufferAllocator.init(storage);
        const a = buffer.allocator();
        const unique = a.alloc(i64, ids.len) catch return null;
        const source = a.alloc(u32, ids.len) catch return null;
        var seen: std.AutoHashMapUnmanaged(i64, u32) = .empty;
        seen.ensureTotalCapacity(a, @intCast(ids.len)) catch return null;
        var count: u32 = 0;
        for (ids, source) |id, *src| {
            const entry = seen.getOrPutAssumeCapacity(id);
            if (!entry.found_existing) {
                entry.value_ptr.* = count;
                unique[count] = id;
                count += 1;
            }
            src.* = entry.value_ptr.*;
        }
        return if (count < ids.len) .{ .ids = unique[0..count], .source = source } else null;
    }

    fn expand(p: UniqueRows, w: []u8, s: []u8, row_w: usize, row_s: usize) void {
        // source[i] <= i. Walk backwards so reads never see an expanded row.
        var end = p.source.len;
        while (end > 0) {
            end -= 1;
            const from: usize = p.source[end];
            if (from == end) continue;
            @memcpy(w[end * row_w ..][0..row_w], w[from * row_w ..][0..row_w]);
            @memcpy(s[end * row_s ..][0..row_s], s[from * row_s ..][0..row_s]);
        }
    }
};

fn engramGateFromGathered(e: *const Engine, ch: *const Chunk, eh: *const EngramHost, qk: u64, n: usize, en: usize, fmt: GatherFormat) !bool {
    const c = e.c;
    const elem_bytes: usize = if (fmt == .f32) 4 else 2;
    const g1 = ch.ekg + n * en * elem_bytes;
    const gate_fn: ?cuda.Function = switch (fmt) {
        .f32 => eh.local_gate,
        .bf16 => eh.local_gate_bf16,
        .f16_s16 => eh.local_gate_f16,
    };
    var gated = false;
    if (e.two == null and !eh.pf_opt and en == 5 * c.hidden)
        gated = try engram.LocalGate.run(gate_fn, e.s, ch.ekg, g1, ch.h, qk, ch.h_alt, c.eps, n, c.hidden, c.hc);
    if (!gated) switch (fmt) {
        .f32 => try e.ops.add2Bf16(e.s, ch.ekg, g1, ch.kv, n * en),
        .bf16 => try e.ops.add2Bf16FromBf16(e.s, ch.ekg, g1, ch.kv, n * en),
        .f16_s16 => try e.ops.add2Bf16FromF16(e.s, ch.ekg, g1, ch.kv, n * en),
    };
    return gated;
}

/// TF_DS_ENGRAM_ASYNC_COMM=1: stage layer `li`'s Engram upload + projection on the main stream and launch its
/// RoCE AllGather on `e.engram_async.s` so it overlaps with the preceding layer's FFN mHC + MoE.
pub fn engramPrefetch(e: *const Engine, ch: *Chunk, eh: *EngramHost, li: usize, seq: []const i32) !void {
    const ea = e.engram_async orelse return;
    if (e.two != null or e.world != 2 or eh.pf_opt) return;
    const lay = e.w.layers[li];
    const ew = lay.engram_wkv orelse return;
    const c = e.c;
    const n = ch.n;
    const li32: u16 = @intCast(li);
    const l = std.mem.indexOfScalar(u16, c.engram_layers.slice(), li32) orelse return error.NotAnEngramLayer;
    const t = eh.tables.layers.get(@intCast(li)) orelse return error.MissingEngramTable;
    const k = eh.hi - eh.lo;
    const m = n * k;
    const prof = eh.io != null;
    var tq = if (prof) pstamp(e, eh) else 0;
    const rows = try engramRows(eh, l, t, seq, ch.start, n);
    if (m * t.row_w != n * ew.k) return error.EngramShape;
    if (prof) eh.p_rows += lap(e, eh, &tq);
    try upload(e, ch.eb, rows.ptr, m * t.row_w * 2);
    if (prof) eh.p_upload += lap(e, eh, &tq);
    const ek_want = engramGatherFormat(e, ch, eh);
    const ek_written = try mmWithFormat(e, ch, ew, ch.eb, ew.k, ch.ek, ek_want, ew.n);
    var send_ptr = ch.ek;
    if (ek_want == .f16_s16 and ek_written != .f16_s16) {
        try e.ops.f32ToF16S16(e.s, ch.ek, ch.kv, n * ew.n);
        send_ptr = ch.kv;
    }
    if (prof) eh.p_mm += lap(e, eh, &tq);
    const nccl_ty: cuda.nccl.DataType = switch (ek_want) {
        .f32 => .f32,
        .bf16 => .bf16,
        .f16_s16 => .f16,
    };
    try ea.start.record(e.s);
    try ea.s.wait(ea.start);
    try e.comm.allGather(send_ptr, ch.ekg, n * ew.n, nccl_ty, ea.s);
    try ea.done.record(ea.s);
    ch.engram_staged = .{ .li = li, .start = ch.start, .n = n, .fmt = ek_want, .waited = false };
}

/// Join a staged async Engram AllGather back onto the main stream before the next collective (`gather_m`).
pub fn engramWaitComm(e: *const Engine, ch: *Chunk, eh: ?*EngramHost) !void {
    const st = &(ch.engram_staged orelse return);
    if (st.waited) return;
    const ea = e.engram_async orelse return;
    const prof = if (eh) |x| x.io != null else false;
    var tq = if (prof) pstamp(e, eh.?) else 0;
    try e.s.wait(ea.done);
    st.waited = true;
    if (prof) eh.?.p_x += lap(e, eh.?, &tq);
}

/// Best-effort cleanup if a step between `engramPrefetch` and `engramWaitComm` fails.
pub fn engramAbortStaged(e: *const Engine, ch: *Chunk) void {
    const st = ch.engram_staged orelse return;
    if (!st.waited) {
        if (e.engram_async) |ea| e.s.wait(ea.done) catch {};
    }
    ch.engram_staged = null;
}

/// Layer li's Engram on the chunk (engram_apply, no image span), as _forward_k runs it before the attention mixes: a
/// pending MoE post into the streams first (hc_post), then the rows of each position's n-grams (hashed on the host from
/// `seq`, the whole sequence's ids so far; read from the tables; decoded to bf16 as Engram._decode does), their
/// projection summed over the ranks in rank order, rounded to bf16, and the gate into the streams.
pub fn engramApply(e: *const Engine, ch: *Chunk, eh: *EngramHost, li: usize, seq: []const i32) !void {
    const lay = e.w.layers[li];
    const ew = lay.engram_wkv orelse return;
    const c = e.c;
    const n = ch.n;
    try materialize(e, ch);
    const prof = eh.io != null;
    const en = if (e.two) |two| two.engramWidth() else ew.n;
    var gated = false;
    var half: ?engram.PrefillHalf = null;
    var tq: u64 = 0;

    const staged: ?EngramStaged = blk: {
        if (ch.engram_staged) |st| {
            if (st.li == li and st.start == ch.start and st.n == n) {
                try engramWaitComm(e, ch, eh);
                ch.engram_staged = null;
                break :blk st;
            }
            engramAbortStaged(e, ch);
        }
        break :blk null;
    };

    if (staged) |st| {
        if (prof) tq = pstamp(e, eh);
        if (e.world != 2) return notPorted(@src());
        gated = try engramGateFromGathered(e, ch, eh, lay.engram_qk, n, en, st.fmt);
    } else {
        const li32: u16 = @intCast(li);
        const l = std.mem.indexOfScalar(u16, c.engram_layers.slice(), li32) orelse return error.NotAnEngramLayer;
        const t = eh.tables.layers.get(@intCast(li)) orelse return error.MissingEngramTable;
        const k = eh.hi - eh.lo;
        const m = n * k;
        if (prof) tq = pstamp(e, eh);
        // the rows read ahead (fillChunk's thread) when they are this chunk's, else read here
        const rows = try engramRows(eh, l, t, seq, ch.start, n);
        if (m * t.row_w != n * ew.k) return error.EngramShape;
        if (prof) eh.p_rows += lap(e, eh, &tq);
        try upload(e, ch.eb, rows.ptr, m * t.row_w * 2);
        if (prof) eh.p_upload += lap(e, eh, &tq);
        const ek_want = engramGatherFormat(e, ch, eh);
        const ek_written = try mmWithFormat(e, ch, ew, ch.eb, ew.k, ch.ek, ek_want, ew.n);
        var send_ptr = ch.ek;
        if (ek_want == .f16_s16 and ek_written != .f16_s16) {
            try e.ops.f32ToF16S16(e.s, ch.ek, ch.kv, n * ew.n);
            send_ptr = ch.kv;
        }
        if (prof) eh.p_mm += lap(e, eh, &tq);
        // 2D chunks past the rings: the pair's sum then the pairs' bf16 halves (Two.engramSum), the same bits
        const psum = if (e.two) |two| two.rings == null or n >= 64 else false;
        half = if (eh.pf_opt and e.two == null and e.world == 2)
            engram.PrefillHalf.plan(n, e.comm.rank, en, c.hc * c.hidden, ch.ek, ch.ekg)
        else
            null;
        if (half) |p| {
            try e.comm.exchange(p.send, p.partial_count, ch.ekg, p.partial_count, .f32, p.peer, e.s);
            if (prof) eh.p_x += lap(e, eh, &tq);
            try e.ops.add2Bf16(e.s, p.add[0], p.add[1], ch.kv, p.partial_count);
        } else if (psum) {
            try e.two.?.engramSum(e, ch.ek, ch.ekg, ch.kv, n);
            if (prof) eh.p_x += lap(e, eh, &tq);
        } else if (ek_want != .f32) {
            const nccl_ty: cuda.nccl.DataType = if (ek_want == .bf16) .bf16 else .f16;
            try e.comm.allGather(send_ptr, ch.ekg, n * ew.n, nccl_ty, e.s);
            if (prof) eh.p_x += lap(e, eh, &tq);
            if (e.world != 2) return notPorted(@src());
            gated = try engramGateFromGathered(e, ch, eh, lay.engram_qk, n, en, ek_want);
        } else {
            if (e.two) |two| try two.quarters(e, ch.ek, ch.ekg, n, two.ew, 4) else try e.comm.allGather(ch.ek, ch.ekg, n * ew.n, .f32, e.s);
            if (prof) eh.p_x += lap(e, eh, &tq);
            if (e.world != 2) return notPorted(@src()); // Comm.sum of more ranks: acc += g[r]
            gated = try engramGateFromGathered(e, ch, eh, lay.engram_qk, n, en, .f32);
        }
    }
    const offset = if (half) |p| p.stream_offset else 0;
    if (!gated) try tri_basic.engramGate(e.t, ch.h + offset, ch.kv, lay.engram_qk, ch.h_alt + offset, c.eps, if (half) |p| p.rows else n, c.hidden);
    if (half) |p| {
        if (prof) eh.p_gate += lap(e, eh, &tq);
        try e.comm.allGatherInPlace(ch.h_alt, p.stream_bytes, e.s);
        if (prof) eh.p_x += lap(e, eh, &tq);
    }
    swapStreams(ch, ch.h_alt);
    // image spans take no Engram contribution: their rows keep the streams they came with (engram_mask)
    const rowb = c.hc * c.hidden * 2;
    for (ch.spans) |sp| {
        const o = overlap(sp, ch.start, n) orelse continue;
        try e.ops.copyRows(e.s, ch.h_alt + o[0] * rowb, rowb, ch.h + o[0] * rowb, rowb, rowb, o[1] - o[0]);
    }
    if (prof) {
        eh.p_gate += lap(e, eh, &tq);
        eh.p_calls += 1;
    }
}

/// A profile's clock after the stream drains (prompt Engram split).
fn pstamp(e: *const Engine, eh: *const EngramHost) u64 {
    e.s.synchronize() catch {};
    return @intCast(std.Io.Timestamp.now(eh.io.?, .awake).nanoseconds);
}

fn lap(e: *const Engine, eh: *const EngramHost, t: *u64) u64 {
    const now = pstamp(e, eh);
    defer t.* = now;
    return now - t.*;
}

/// A chunk's rows `ids` of table `t` by AIO (the pool's bytes, at ~0.07 s for 24,576 rows where the pool's preads take
/// ~0.5 s on one GB10): batches of a quarter of the ring's slots (two reads a row), all submitted (a submit reaps while the
/// ring is full), then waited for in order.
pub fn aioGather(aio: *engram_aio.Aio, t: engram_io.Table, ids: []const i64, out_w: []u8, out_s: []u8) !void {
    const per = @max(aio.slots / 4, 1);
    var batch: [64]u64 = undefined;
    var nb: usize = 0;
    var at: usize = 0;
    errdefer for (batch[0..nb]) |id| aio.wait(id) catch {};
    while (at < ids.len) : (at += per) {
        const n = @min(per, ids.len - at);
        if (nb == batch.len) return error.TooManyRows;
        batch[nb] = try aio.start(t, ids[at..][0..n], out_w[at * t.row_w ..][0 .. n * t.row_w], out_s[at * t.row_s ..][0 .. n * t.row_s]);
        nb += 1;
    }
    for (batch[0..nb], 0..) |id, i| {
        aio.wait(id) catch |err| {
            for (batch[i + 1 .. nb]) |rest| aio.wait(rest) catch {};
            nb = 0;
            return err;
        };
    }
    nb = 0;
}

/// The rows of one block of the indexer's scores for a chunk of `n` rows over `n_comp_end` compressed keys: as many as
/// keep the [rows, n_comp] keys within 2^26 / 4 elements, a multiple of 16 unless one block holds the whole chunk, so
/// every later block's views (vis + r0 * 8 and the rest) start on a 16-byte boundary, the alignment the kit's index
/// kernels were captured for (137,612 compressed keys gave 121-row blocks: MissingTritonVariant at the second). A row's
/// scores and picks are its own, so the block size changes no bits.
fn indexRowBlock(n: usize, n_comp_end: usize) usize {
    return @max(16, @min(n, (@as(usize, 1) << 26) / (4 * @max(n_comp_end, 1)) / 16 * 16));
}

/// The decoder's bounded replay at its first layer (_forward_k's `replay`, CED's prefill): the layer's attention mixes
/// (the pending MoE post fused in) and its kv-source update over every row of the chunk, then the chunk cut to its rows
/// at positions >= replay, the streams and their pre copied down (h[first:], pre[first:]). The decoder layers then run
/// on those rows with no window key before replay and this layer's update done. False: an encoder-only chunk (no
/// row at or past replay), which ends here.
pub fn replayCut(e: *const Engine, ch: *Chunk, cs: *const Caches, sh: *Shared, li: usize, replay: usize, host_pos: []i64) !bool {
    _ = host_pos;
    return replayCutImpl(e, ch, cs, sh, li, replay, null);
}

/// Replay prepares the decoder's KV source even when the chunk ends at the cut.
pub fn replayCutTimed(e: *const Engine, ch: *Chunk, cs: *const Caches, sh: *Shared, li: usize, replay: usize, pt: ?*PhaseTimer) !bool {
    if (pt) |t| return replayCutImpl(e, ch, cs, sh, li, replay, t);
    return replayCutImpl(e, ch, cs, sh, li, replay, null);
}

fn replayCutImpl(e: *const Engine, ch: *Chunk, cs: *const Caches, sh: *Shared, li: usize, replay: usize, pt: anytype) !bool {
    try attnMixes(e, ch, li);
    if (@TypeOf(pt) != @TypeOf(null)) try beginAttentionProfile(pt, e.s);
    if (e.w.layers[li].comp_wkv == null) return error.NoKvSource;
    try kvSourceUpdate(e, ch, cs, sh, li);
    try attentionMark(pt, e.s, .a_core);
    const before = ch.n;
    const keep = try keepReplayRows(e, ch, sh, e.w.layers[li].idx_wq_b == null, replay);
    if (@TypeOf(pt) != @TypeOf(null) and ch.n != before) try pt.mark(e.s, .a_x);
    return keep;
}

fn keepReplayRows(e: *const Engine, ch: *Chunk, sh: *const Shared, inherited_picks: bool, replay: usize) !bool {
    const first = @max(ch.start, replay) - ch.start;
    if (first >= ch.n) return false;
    if (first == 0) return true;
    const c = e.c;
    const n = ch.n - first;
    const row_h = c.hc * c.hidden * 2;
    try copy(e, ch.h + first * row_h, ch.h_alt, n * row_h);
    std.mem.swap(u64, &ch.h, &ch.h_alt);
    const row_p = c.hc * 4;
    try copy(e, ch.pre + first * row_p, ch.pre_f, n * row_p);
    std.mem.swap(u64, &ch.pre, &ch.pre_f);
    // A candidate source before the cut produced one mask per original row.
    // The usual source at li builds its mask on the compacted chunk instead.
    if (sh.pool) ch.pool += first * ch.pool_ms;
    if (inherited_picks) {
        const width = (sh.kk orelse 0) * 8;
        if (width > 0) {
            try copy(e, ch.cidx + first * width, ch.cidxp, n * width);
            try copy(e, ch.cidxp, ch.cidx, n * width);
        }
    }
    ch.start += first;
    ch.n = n;
    // pos[first:]: a view, first * 8 bytes in (its alignment is the one the served kernels were specialized for). An odd
    // `first` leaves it off a 16-byte boundary, and the kit has no variant for some launches with such a view (a short
    // chunk's split attention: _sparse_attn_part with SPLITS > 1 and no row bases); the same positions copied, in the
    // stream's order, to a 16-byte boundary then: the kernels read the same values from an address they were captured for.
    if ((first * 8) % 16 != 0) {
        try copy(e, ch.pos + first * 8, ch.pos1, n * 8);
        ch.pos = ch.pos1;
    } else ch.pos += first * 8;
    return true;
}

test "replay compacts both streams, inherited picks and aligned positions before recurrent passes" {
    const Host = struct {
        fn memcpyDevice(dst: u64, src: u64, bytes: usize, _: cuda.abi.Stream) callconv(.c) c_int {
            @memcpy(@as([*]u8, @ptrFromInt(dst))[0..bytes], @as([*]const u8, @ptrFromInt(src))[0..bytes]);
            return 0;
        }
    };
    var drv: cuda.Driver = undefined;
    drv.api.cuMemcpyDtoDAsync_v2 = Host.memcpyDevice;
    var c: Config = undefined;
    c.hc = 2;
    c.hidden = 2;
    var e: Engine = undefined;
    e.d = &drv;
    e.s = .{ .d = &drv, .handle = null };
    e.c = &c;
    const h = [4]u64{ 11, 12, 13, 14 };
    const pre = [4]u64{ 21, 22, 23, 24 };
    const pos: [4]i64 align(16) = .{ 100, 101, 102, 103 };
    const expected = [4][2]i64{ .{ 1, 2 }, .{ 3, 4 }, .{ 5, 6 }, .{ 7, 8 } };
    for (0..6) |first| {
        var h_alt: [4]u64 = @splat(0);
        var pre_f: [4]u64 = @splat(0);
        var pos1: [4]i64 align(16) = @splat(0);
        var picks = expected;
        var tmp: [4][2]i64 = undefined;
        var ch: Chunk = undefined;
        ch.start = 100;
        ch.n = h.len;
        ch.h = @intFromPtr(&h);
        ch.h_alt = @intFromPtr(&h_alt);
        ch.pre = @intFromPtr(&pre);
        ch.pre_f = @intFromPtr(&pre_f);
        ch.pos = @intFromPtr(&pos);
        ch.pos1 = @intFromPtr(&pos1);
        ch.cidx = @intFromPtr(&picks);
        ch.cidxp = @intFromPtr(&tmp);
        ch.pool = 1024;
        ch.pool_ms = 8;
        try std.testing.expectEqual(first < h.len, try keepReplayRows(&e, &ch, &.{ .pool = true, .kk = 2 }, true, 100 + first));
        if (first >= h.len) continue;
        try std.testing.expectEqual(100 + first, ch.start);
        try std.testing.expectEqual(h.len - first, ch.n);
        try std.testing.expectEqual(1024 + 8 * first, ch.pool);
        try std.testing.expectEqual(0, ch.pos % 16);
        try std.testing.expectEqualSlices(u64, h[first..], @as([*]const u64, @ptrFromInt(ch.h))[0..ch.n]);
        try std.testing.expectEqualSlices(u64, pre[first..], @as([*]const u64, @ptrFromInt(ch.pre))[0..ch.n]);
        try std.testing.expectEqualSlices(i64, pos[first..], @as([*]const i64, @ptrFromInt(ch.pos))[0..ch.n]);
        try std.testing.expectEqualSlices([2]i64, expected[first..], picks[0..ch.n]);
    }
}

/// DSpark tap j (_forward_k at a tap layer): a pending MoE gather posted into the streams first (hc_post, not fused),
/// then h.to(fp32).mean(1).to(bf16) into tap j's rows.
pub fn tap(e: *const Engine, ch: *Chunk, j: usize) !void {
    const c = e.c;
    try materialize(e, ch);
    try e.exact.hcMean4(e.s, ch.h, ch.taps + j * ch.cap * c.hidden * 2, c.hidden, ch.n, c.hidden);
}

/// Tap j's rows (bf16 [n, D]).
pub fn tapRows(e: *const Engine, ch: *const Chunk, j: usize) u64 {
    return ch.taps + j * ch.cap * e.c.hidden * 2;
}

pub fn materialize(e: *const Engine, ch: *Chunk) !void {
    if (!ch.pending) return;
    switch (ch.pending_fmt) {
        .f32 => try tri_basic.hcPost(e.t, ch.gm, ch.h, ch.post, ch.comb, ch.h, e.world, ch.n, e.c.hidden),
        .bf16 => try e.ops.hcPostBf16(e.s, ch.gm, ch.h, ch.post, ch.comb, ch.h, ch.n, e.c.hidden),
        .f16_s16 => try e.ops.hcPostF16(e.s, ch.gm, ch.h, ch.post, ch.comb, ch.h, ch.n, e.c.hidden),
    }
    ch.pending = false;
    ch.pending_fmt = .f32;
}

/// The head on the chunk's last row (_forward_k without all_logits): the pending MoE post, collapse_norm of the row with
/// its pre, the head's columns (one row through the head's own group, fp32) and their gather: head_g holds the
/// prompt's logits, the ranks' columns in rank order.
pub fn head(e: *const Engine, ch: *Chunk) !void {
    const c = e.c;
    const n = ch.n;
    try materialize(e, ch);
    const last_h = ch.h + (n - 1) * c.hc * c.hidden * 2;
    const last_pre = ch.pre + (n - 1) * c.hc * 4;
    try tri_basic.collapseNorm(e.t, last_h, last_pre, e.w.norm, ch.head_x, c.eps, 1, c.hidden);
    const hl = e.w.head;
    try mmRows(e, ch, 1, hl, ch.head_x, c.hidden, ch.head_l, .fp32, hl.n);
    if (e.two) |t| return t.quarters(e, ch.head_l, ch.head_g, 1, t.hw, 4); // 2D: the vocabulary quarters, TP2's layout
    try e.comm.allGather(ch.head_l, ch.head_g, hl.n, .f32, e.s);
}

/// A layer's end: the MoE's gather is pending (the next layer's attention mixes post it) and the FFN's pre_out is the
/// next layer's pre (_forward_k's `pre, pre_f = pre_f, pre`).
pub fn endLayer(ch: *Chunk) void {
    ch.pending = true;
    std.mem.swap(u64, &ch.pre, &ch.pre_f);
}

test {
    // the shard's host-only geometry and the launchers' declarations
    _ = shard;
    _ = shard_ops;
}

test "hd ** -0.5 as the served build passes it" {
    try std.testing.expectEqual(@as(u32, 0x3d3504f3), @as(u32, @bitCast(scale(512))));
}

/// error.NotPortedYet with its site on stderr (a request that reaches a path the port lacks names it in the log).
fn notPorted(src: std.builtin.SourceLocation) error{NotPortedYet} {
    std.debug.print("{{\"not_ported\": \"{s}:{d}\"}}\n", .{ src.file, src.line });
    return error.NotPortedYet;
}

test "rankFault: a read this rank could not make ends the pair; other errors pass through" {
    for ([_]anyerror{ error.ReadFailed, error.EndOfFile, error.OutOfMemory, error.RowOutOfRange }) |err|
        try std.testing.expectEqual(@as(anyerror, error.EngramRankFault), rankFault(err));
    for ([_]anyerror{ error.EngramRankFault, error.TooManyRows, error.MissingEngramTable, error.BadSize, error.CommAborted, error.PairBroken, error.RingFailed }) |err|
        try std.testing.expectEqual(err, rankFault(err));
}

test "the indexer's row blocks are whole 16-row multiples, so every block's views stay 16-byte aligned" {
    // 137,612 compressed keys gave 121-row blocks before: the second block's views began at row 121 (968 bytes), off
    // the 16-byte boundary the kit's kernels were captured for
    try std.testing.expectEqual(@as(usize, 112), indexRowBlock(2048, 137_612));
    var n_comp: usize = 1;
    while (n_comp < 600_000) : (n_comp += 997) {
        const rb = indexRowBlock(2048, n_comp);
        try std.testing.expect(rb >= 16);
        if (rb < 2048) try std.testing.expectEqual(@as(usize, 0), rb % 16); // several blocks: each starts on a 16-row multiple
        try std.testing.expect(rb == 16 or rb * n_comp * 4 <= (@as(usize, 1) << 26)); // the keys stay within their bound
    }
    // a chunk that fits in one block is one block, whatever its size
    try std.testing.expectEqual(@as(usize, 100), indexRowBlock(100, 10));
}

/// Padded pick count for _sparse_attn_part: prompt/one-split chunks pad non-16-aligned kk to 16-column tiles,
/// while split decode-ring launches (RING=1, FINAL=0, SPLITS=8) only have AOT variants for NBLK=5 (<=32) and
/// NBLK=20 (index_topk=512), so intermediate counts (33..511, e.g. promptLogitCd on short prompts) pad to index_topk.
fn paddedPickCount(kk: usize, n: usize, one_split: bool, index_topk: usize) ?usize {
    if (n > tri.decode_rows or one_split) {
        return if (kk % 16 != 0) (kk + 15) / 16 * 16 else null;
    }
    if (kk > 32 and kk < index_topk) return index_topk;
    return null;
}

test "paddedPickCount covers split decode-ring short promptLogitCd picks without breaking prompt tiling" {
    try std.testing.expectEqual(@as(?usize, null), paddedPickCount(0, 1, false, 512));
    try std.testing.expectEqual(@as(?usize, null), paddedPickCount(17, 1, false, 512));
    try std.testing.expectEqual(@as(?usize, null), paddedPickCount(32, 1, false, 512));
    try std.testing.expectEqual(@as(?usize, 512), paddedPickCount(34, 1, false, 512));
    try std.testing.expectEqual(@as(?usize, 512), paddedPickCount(511, 1, false, 512));
    try std.testing.expectEqual(@as(?usize, null), paddedPickCount(512, 1, false, 512));
    try std.testing.expectEqual(@as(?usize, 48), paddedPickCount(34, 64, false, 512));
    try std.testing.expectEqual(@as(?usize, 48), paddedPickCount(34, 1, true, 512));
    try std.testing.expectEqual(@as(?usize, null), paddedPickCount(48, 64, false, 512));
}

test "gatherFormat and engramGatherFormat default to f32 and gate TP2 prefill chunk shapes" {
    var e: Engine = undefined;
    e.two = null;
    e.world = 2;
    e.pf_gather_fmt = .f32;
    var ch: Chunk = undefined;
    ch.n = 2048;
    var eh: EngramHost = undefined;
    eh.pf_opt = false;
    try std.testing.expectEqual(GatherFormat.f32, gatherFormat(&e, &ch, false));
    try std.testing.expectEqual(GatherFormat.f32, engramGatherFormat(&e, &ch, &eh));

    for ([_]GatherFormat{ .bf16, .f16_s16 }) |fmt| {
        e.pf_gather_fmt = fmt;
        e.world = 2;
        ch.n = 2048;
        eh.pf_opt = false;
        try std.testing.expectEqual(fmt, gatherFormat(&e, &ch, false));
        try std.testing.expectEqual(GatherFormat.f32, gatherFormat(&e, &ch, true)); // decoder adapted suffix stays FP32
        ch.n = 255;
        try std.testing.expectEqual(GatherFormat.f32, gatherFormat(&e, &ch, false));
        ch.n = 256;
        try std.testing.expectEqual(fmt, gatherFormat(&e, &ch, false));
        ch.n = 127;
        try std.testing.expectEqual(GatherFormat.f32, engramGatherFormat(&e, &ch, &eh));
        ch.n = 128;
        try std.testing.expectEqual(fmt, engramGatherFormat(&e, &ch, &eh));
        eh.pf_opt = true;
        try std.testing.expectEqual(GatherFormat.f32, engramGatherFormat(&e, &ch, &eh));
        eh.pf_opt = false;
        e.world = 4;
        try std.testing.expectEqual(GatherFormat.f32, gatherFormat(&e, &ch, false));
        try std.testing.expectEqual(GatherFormat.f32, engramGatherFormat(&e, &ch, &eh));
    }
}

test "balanced TP2 indexer split partitions 50/50 with 16-row alignment and >= 64-row native sub-blocks" {
    const ke: usize = key_elems;
    const kk: usize = 512;
    // Default (balanced=false, min_comp=65536) does not split below 65,536 compressed keys.
    try std.testing.expectEqual(@as(?IndexSplitPlan, null), indexSplitPlan(2048, 23260, indexRowBlock(2048, 23260), kk, ke, 65536, true, false));
    // Balanced=true splits every PF46.5K chunk (n_comp 1024..23260) cleanly 50/50.
    for ([_]usize{ 1024, 2048, 5120, 9216, 13312, 16640, 17408, 23260, 46520 }) |nc| {
        const rb = indexRowBlock(2048, nc);
        const sp = indexSplitPlan(2048, nc, rb, kk, ke, 65536, true, true).?;
        try std.testing.expectEqual(@as(usize, 1024), sp.h0);
        try std.testing.expectEqual(@as(usize, 1024), sp.big);
        const step = indexSubBlockRows(sp.h0, rb, true);
        try std.testing.expect(step <= rb);
        try std.testing.expect(step == sp.h0 or step % 16 == 0);
        var r0: usize = 0;
        while (r0 < sp.h0) : (r0 += step) {
            const m = @min(sp.h0, r0 + step) - r0;
            try std.testing.expect(m >= 64 and m <= rb);
            try std.testing.expectEqual(@as(usize, 0), r0 % 16);
        }
    }
    // Tail chunk (n=1465, n_comp=23260): 720 / 745 split with all sub-blocks >= 64 rows.
    const rb_tail = indexRowBlock(1465, 23260);
    const sp_tail = indexSplitPlan(1465, 23260, rb_tail, kk, ke, 65536, true, true).?;
    try std.testing.expectEqual(@as(usize, 720), sp_tail.h0);
    try std.testing.expectEqual(@as(usize, 745), sp_tail.big);
    try std.testing.expectEqual(@as(usize, 0), sp_tail.h0 % 16);
    const step_r1 = indexSubBlockRows(1465 - sp_tail.h0, rb_tail, true);
    try std.testing.expect(step_r1 <= rb_tail and step_r1 % 16 == 0);
    var r1: usize = sp_tail.h0;
    while (r1 < 1465) : (r1 += step_r1) {
        const m = @min(1465, r1 + step_r1) - r1;
        try std.testing.expect(m >= 64 and m <= rb_tail);
        try std.testing.expectEqual(@as(usize, 0), r1 % 16);
    }
    // Short chunks (< 128 rows) or tiny contexts (< 1024 keys) or split disabled do not split.
    try std.testing.expectEqual(@as(?IndexSplitPlan, null), indexSplitPlan(127, 8192, 127, kk, ke, 65536, true, true));
    try std.testing.expectEqual(@as(?IndexSplitPlan, null), indexSplitPlan(2048, 512, 2048, kk, ke, 65536, true, true));
    try std.testing.expectEqual(@as(?IndexSplitPlan, null), indexSplitPlan(2048, 8192, 2048, kk, ke, 65536, false, true));
}

test "TP2 TBO projects A then B into disjoint rank planes, including odd tails" {
    const Probe = struct {
        ga: u64,
        n: usize,
        rank: usize,
        width: usize,
        next: usize = 0,
        issued: usize = 0,
        ready: ?u64 = null,

        fn project(p: *@This(), first: usize, rows: usize, dst: u64) !void {
            try std.testing.expectEqual(p.next, first);
            try std.testing.expect(p.ready == null);
            try std.testing.expectEqual(p.ga + (p.rank * p.n + first) * p.width, dst);
            try std.testing.expect(first % 128 == 0 and rows >= 512);
            try std.testing.expectEqual(@as(usize, @intFromBool(first != 0)), p.issued);
            p.ready = dst;
            p.next += rows;
        }

        fn exchange(p: *@This(), send: u64, recv: u64, count: usize, first: bool) !void {
            try std.testing.expectEqual(p.ready.?, send);
            try std.testing.expectEqual(p.issued == 0, first);
            const start = if (first) 0 else exl3_prefill.splitRows(p.n).?;
            try std.testing.expectEqual(p.ga + ((1 - p.rank) * p.n + start) * p.width, recv);
            try std.testing.expectEqual((p.next - start) * 5120, count);
            p.ready = null;
            p.issued += 1;
        }
    };
    for ([_]usize{ 0, 1, 128, 352, 1023 }) |n| try std.testing.expect(exl3_prefill.splitRows(n) == null);
    for (1024..2049) |n| {
        for ([_]GatherFormat{ .f32, .bf16, .f16_s16 }) |fmt| {
            for (0..2) |rank| {
                var probe: Probe = .{ .ga = 1024, .rank = rank, .n = n, .width = if (fmt == .f32) 20480 else 10240 };
                try Tbo.run(&probe, @intCast(rank), probe.ga, n, 5120, fmt);
                try std.testing.expectEqual(n, probe.next);
                try std.testing.expectEqual(@as(usize, 2), probe.issued);
            }
        }
    }
}

test "TP2 TBO records and waits before NCCL consumes A and before main exchanges B" {
    const Trace = struct {
        var calls: [12]u8 = undefined;
        var at: usize = 0;
        fn append(c: u8) c_int {
            calls[at] = c;
            at += 1;
            return 0;
        }
        fn record(ev: cuda.abi.Event, s: cuda.abi.Stream) callconv(.c) c_int {
            std.debug.assert(@intFromPtr(ev) == (if (s == null) @as(usize, 2) else 3));
            return append(if (s == null) 'A' else 'D');
        }
        fn wait(s: cuda.abi.Stream, ev: cuda.abi.Event, flags: c_uint) callconv(.c) c_int {
            std.debug.assert(flags == 0 and @intFromPtr(ev) == (if (s == null) @as(usize, 3) else 2));
            return append(if (s == null) 'J' else 'W');
        }
        fn begin() callconv(.c) c_int {
            return append('(');
        }
        fn end() callconv(.c) c_int {
            return append(')');
        }
        fn send(src: u64, n: usize, ty: cuda.nccl.DataType, peer: c_int, _: cuda.nccl.Comm, s: cuda.abi.Stream) callconv(.c) c_int {
            std.debug.assert(src == 100 and peer == 1 and ty == .f16 and n == 32);
            return append(if (s == null) 's' else 'S');
        }
        fn recv(dst: u64, n: usize, ty: cuda.nccl.DataType, peer: c_int, _: cuda.nccl.Comm, s: cuda.abi.Stream) callconv(.c) c_int {
            std.debug.assert(dst == 200 and peer == 1 and ty == .f16 and n == 32);
            return append(if (s == null) 'r' else 'R');
        }
    };
    var driver: cuda.Driver = undefined;
    driver.api.cuStreamWaitEvent = Trace.wait;
    driver.api.cuEventRecord = Trace.record;
    var nc: comm.Comm = .{ .lib = undefined, .comm = null, .world = 2, .rank = 0 };
    nc.lib.api.ncclGroupStart = Trace.begin;
    nc.lib.api.ncclGroupEnd = Trace.end;
    nc.lib.api.ncclSend = Trace.send;
    nc.lib.api.ncclRecv = Trace.recv;
    var e: Engine = undefined;
    e.s = .{ .d = &driver, .handle = null };
    e.comm = &nc;
    const side: EngramAsync = .{
        .s = .{ .d = &driver, .handle = @ptrFromInt(1) },
        .start = .{ .d = &driver, .handle = @ptrFromInt(2) },
        .done = .{ .d = &driver, .handle = @ptrFromInt(3) },
    };
    const t: Tbo = .{ .e = &e, .ch = undefined, .lay = undefined, .fmt = .f16_s16, .side = side };
    Trace.at = 0;
    try t.exchange(100, 200, 32, true);
    try std.testing.expectEqualStrings("AW(SR)D", Trace.calls[0..Trace.at]);
    try t.exchange(100, 200, 32, false);
    try std.testing.expectEqualStrings("AW(SR)DJ(sr)", Trace.calls[0..Trace.at]);
}

test "TP2 TBO CUDA reuses GA and events across 37 layers with loopback transport" {
    if (!enabled("TF_DS_TEST_PF_TBO")) return error.SkipZigTest;
    // Use real asynchronous CUDA streams, event dependencies and the production
    // exchange path. Substitute a device copy for the two-node wire and row
    // stamps for the Blackwell-only projections. Capture each layer before
    // reusing GA, with no intermediate host barrier.
    const Loopback = struct {
        var driver: *const cuda.Driver = undefined;
        var source: u64 = 0;
        fn group() callconv(.c) c_int {
            return 0;
        }
        fn send(src: u64, _: usize, _: cuda.nccl.DataType, _: c_int, _: cuda.nccl.Comm, _: cuda.abi.Stream) callconv(.c) c_int {
            source = src;
            return 0;
        }
        fn recv(dst: u64, count: usize, ty: cuda.nccl.DataType, _: c_int, _: cuda.nccl.Comm, s: cuda.abi.Stream) callconv(.c) c_int {
            const bytes: usize = if (ty == .f32) 4 else 2;
            return driver.api.cuMemcpyDtoDAsync_v2(dst, source, count * bytes, s);
        }

        t: Tbo,
        layer: u32,
        fn project(p: @This(), first: usize, rows: usize, dst: u64) !void {
            const stamp = 2 * p.layer + @as(u32, @intFromBool(first != 0)) + 1;
            try driver.check(driver.api.cuMemsetD32Async(dst, stamp, rows * 128, p.t.e.s.handle), "TBO stamp");
        }
        fn exchange(p: @This(), send_ptr: u64, recv_ptr: u64, count: usize, first: bool) !void {
            try p.t.exchange(send_ptr, recv_ptr, count, first);
        }
    };
    var driver = try cuda.Driver.open();
    defer driver.close();
    Loopback.driver = &driver;
    var ctx = try cuda.Context.init(&driver, 0);
    defer ctx.deinit();
    var nc: comm.Comm = .{ .lib = undefined, .comm = null, .world = 2, .rank = 0 };
    nc.lib.api.ncclGroupStart = Loopback.group;
    nc.lib.api.ncclGroupEnd = Loopback.group;
    nc.lib.api.ncclSend = Loopback.send;
    nc.lib.api.ncclRecv = Loopback.recv;
    var e: Engine = undefined;
    e.s = try cuda.Stream.init(&driver, true);
    defer e.s.deinit();
    e.comm = &nc;
    var side = try EngramAsync.init(&driver);
    defer side.deinit();
    const n = 1153;
    const per_rank = n * 128;
    const size = 2 * per_rank * 4;
    var ga = try cuda.DeviceBuffer.alloc(&driver, size);
    defer ga.free();
    var snapshots = try cuda.DeviceBuffer.alloc(&driver, 37 * size);
    defer snapshots.free();
    const got = try std.testing.allocator.alloc(u32, 2 * per_rank);
    defer std.testing.allocator.free(got);
    for ([_]GatherFormat{ .f32, .bf16, .f16_s16 }, 0..) |fmt, i| {
        nc.rank = @intCast(i % 2);
        const t: Tbo = .{ .e = &e, .ch = undefined, .lay = undefined, .fmt = fmt, .side = side };
        for (0..37) |li| {
            const pipe: Loopback = .{ .t = t, .layer = @intCast(li) };
            try Tbo.run(pipe, nc.rank, ga.ptr, n, if (fmt == .f32) 128 else 256, fmt);
            try driver.check(driver.api.cuMemcpyDtoDAsync_v2(snapshots.ptr + li * size, ga.ptr, size, e.s.handle), "TBO snapshot");
        }
        try e.s.synchronize();
        for (0..37) |li| {
            try snapshots.download(li * size, std.mem.sliceAsBytes(got));
            for (got, 0..) |value, j| {
                const expected = 2 * li + @as(usize, @intFromBool(j % per_rank >= 512 * 128)) + 1;
                if (value != expected) return error.StaleTboRow;
            }
        }
    }
}
