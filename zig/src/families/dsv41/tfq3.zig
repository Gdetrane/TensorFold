//! Arm T (profile T-exp): the routed experts of chosen layers from TFQ3 TFPW files, every other weight as production
//! loads it. One switch: TF_DS_TFQ3_DIR names a directory with pw_v3_tables.bin, dsv41_tfq3.fatbin and
//! layer_XX.rank{0,1}.tffpw; unset, nothing here runs and the engine is production's.
//!
//! A TFQ3 layer keeps an EXL3 group of its shared expert alone (weights.zig: count 1, id 0, its K2 range widened to the
//! whole layer's so the shared expert runs production's kernel template). Its MoE:
//!   1. the routed slots 0..5 (picks [R, 7], slot 6 is the shared id and is never read here): x rotated once
//!      (tf_tfq3_fwht_x), gate / up / SwiGLU and down by PR #4986's kernels into ey fp32 [R, 6, D]: per (row, slot)
//!      blocks (tf_tfq3_moe_*) at up to slot_rows rows, else the grouped expert-major path (tf_tfq3g_group and
//!      tf_dsv41_tfq3_gp_*);
//!   2. the shared expert by production's EXL3 call with one slot, pick 0 and weight 1: shared = y_6 bit for bit;
//!   3. tf_dsv41_tfq3_combine: acc = 0, fma(w_q, ey_q, acc) for q = 0..5, then fma(w_6, shared, acc), production's
//!      slot order, into the partial `out` [R, D] that the ranks gather.
//! With TF_DS_TFQ3_DW=1 a call its caller runs as a decode window (the shared expert through EXL3's decode window,
//! up to dw_rows rows) takes the decode-window kernels instead (tfq3_decode.cu, s6-decode v7), each distinct expert
//! decoded once a pass of up to 8 member rows: tf_tfq3d_prep_v2 (the call's ready counters zeroed, pairs grouped by expert,
//! x rotated), gate / up / SwiGLU per bit width the layer
//! has, the shared expert as in 2, then down per bit width, whose last arriver for a (row, 128 columns) writes 3's
//! combine (the same fma chain) into `out`; every launch a programmatic dependent (PDL).
//! Round 20: the shared expert does not depend on the routed stages, so with TF_DS_TFQ3_DW_SIDE (on unless "0") it runs
//! on a stream of its own (Side): forked from the caller's stream before prep (an event recorded there, waited on the
//! side), joined back before down (an event recorded on the side after its last launch, waited on the caller's stream),
//! and the first down launch after the join is an ordinary launch, not a programmatic dependent, so it starts only
//! after both the gate / up launches and the shared call completed. The same launches with the same inputs in the same
//! scratch: the outputs are the serial order's bit for bit (results/s6-decode/bench/bench_whole.cu checks it eagerly
//! and as CUDA graphs); on GB10 it hides most of the shared call (one row: T/P 1.25 serial, 1.11 forked).
//! Every grid depends on R (and the layer's widths) alone, so a round's CUDA graph captures it like production's
//! launches; the fork and the join are captured as the graph's edges (both streams rejoin within the call).
const std = @import("std");
const cuda = @import("cuda");
const dio = @import("core").direct_io;
const fmt = @import("tfq3_format.zig");
const cublas = @import("cublas.zig");
const loop = @import("loop.zig");
const weights = @import("weights.zig");
const exl3_experts = @import("exl3_experts.zig");
const mhc = @import("mhc_cuda.zig");

pub const env_dir = "TF_DS_TFQ3_DIR";
pub const env_layers = "TF_DS_TFQ3_LAYERS"; // optional: "0-17,23-39" (default: every layer with both rank files)
pub const env_slot_rows = "TF_DS_TFQ3_SLOT_ROWS"; // optional: per-slot kernels up to these rows (default 16)
pub const env_fatbin = "TF_DS_TFQ3_FATBIN"; // optional kernel image, defaults to <dir>/dsv41_tfq3.fatbin
pub const env_image = "TF_DS_TFQ3_IMAGE"; // legacy image override
pub const env_dw = "TF_DS_TFQ3_DW"; // optional: "1" runs decode windows through tf_tfq3d_* (default "0": off)
pub const env_pf_acc = "TF_DS_TFQ3_PF_ACC";
pub const env_pf_shared_overlap = "TF_DS_TFQ3_PF_SHARED_OVERLAP"; // optional: "1" uses high-priority side stream, pre-forks shared gate|up dequant, and overlaps r >= 128 adaptedMoE (default "0": off)
pub const env_pf_gu_reuse = "TF_DS_TFQ3_PF_GU_REUSE";
pub const env_pf_down_reuse = "TF_DS_TFQ3_PF_DOWN_REUSE";
pub const env_pf_lane_lut = "TF_DS_TFQ3_PF_LANE_LUT";
pub const env_pf_r2 = "TF_DS_TFQ3_PF_R2";
pub const env_pf_timing = "TF_DS_TFQ3_PF_TIMING";
pub const env_dw_v8 = "TF_DS_TFQ3_DW_V8";
// Identify the qualified sm_121 V8 build in Loaded.digest. Model.agree also
// covers the complete image actually loaded, including other enabled tracks.
const dw_v8_sm121_sha256 = "74968b42206eb900477f8c7cc2749175470d2ed92c8e15b50cce0af03a0813ef";
pub const env_enqueue_opt = "TF_DS_DECODE_ENQUEUE_OPT";
pub const env_shared_join = "TF_DS_TFQ3_SHARED_JOIN";
pub const env_join_fatbin = "TF_DS_TFQ3_JOIN_FATBIN";
pub const join_image_name = "dsv41_tfq3_join.fatbin";
pub const env_dw_side = "TF_DS_TFQ3_DW_SIDE"; // optional, with DW: "0" runs the shared expert on the caller's stream (default "1": its own)
pub const env_fp8_dir = "TF_DS_TFQ3_FP8_DIR"; // optional: r33 Direct-E4M3-LUT override directory (pw_fp8_tables.bin + layer_XX.rank{0,1}.fp8.tffpw)
pub const env_fp8_acc = "TF_DS_TFQ3_FP8_ACC"; // optional: "1" enables r33b zero-ey atomic down accumulate for r >= shared_fast_min_rows
pub const env_pf_v4 = "TF_DS_TFQ3_PF_V4";
pub const env_ey_bf16 = "TF_DS_TFQ3_EY_BF16"; // optional: "1" enables r33b zero-atomic BF16 ey + shared_combine_bf16 for r >= shared_fast_min_rows
pub const tables_name = "pw_v3_tables.bin";
pub const fp8_tables_name = "pw_fp8_tables.bin";
pub const fp8_tables_bytes: usize = 13328;
pub const fp8_tables_magic: u32 = 0x54385046; // "FP8T"
pub const direct_fp8_gp_smem: u32 = 25088; // 2*4*512*4 + 2*4*16*4 + 8192 = 25,088 B (< 48 KiB default)
pub const direct_fp8_slot_smem: u32 = 8192; // 8 KiB LUT
pub const image_name = "dsv41_tfq3.fatbin";
pub const default_slot_rows = 16;
pub const max_layers = 64;
pub const bm = 48; // legacy grouped path's pairs a tile (BM = 16 * MS, MS = 3); also upper-bounds Scratch.tiles
pub const gu_smem = 49152; // tfq3gp_smem_bytes<3>(true, true)
pub const down_smem = 36864; // tfq3gp_smem_bytes<3>(false, true)
pub const bm_v2 = 64; // r23 Opt 1 register-direct grouped path's pairs a tile (BM = 16 * MS, MS = 4)
pub const gu_smem_small = 42496; // tfq3_v2::smem_bytes_v2<4, true>(true): 2b or 3b specialized (256-entry LUT)
pub const down_smem_small = 26112; // tfq3_v2::smem_bytes_v2<4, true>(false): 2b or 3b specialized
pub const gu_smem_v2 = 45568; // tfq3_v2::smem_bytes_v2<4, false>(true): generic 2/3/4/5b (1024-entry LUT)
pub const down_smem_v2 = 29184; // tfq3_v2::smem_bytes_v2<4, false>(false): generic 2/3/4/5b
const lane_lut_smem = 16 * 1024 + 8192 * @sizeOf(u32) + 1024 * 8; // MMA/epilogue arena, centroid replicas, affine replicas
pub const shared_fast_min_rows = 256; // r23 Opt 2 dense shared dequant + cublasGemmEx threshold (GB10 crossover between 128 and 512)
pub const shared_overlap_min_rows = 128; // TF_DS_TFQ3_PF_SHARED_OVERLAP: minimum rows for side-stream adapted shared overlap
pub const shared_dequant_alpha: f32 = 1.0 / 64.0; // undoes exact 64x denormal-free prescale in tf_tfq3_dequant_f16
pub const routed_slots = 6; // top_k; slot 6 holds the shared expert
pub const act_mode = 0; // tfq3_glu: bf16 operands, the clamp at the SwiGLU limit, the product rounded to bf16
pub const dw_rows = 128; // the decode-window kernels' rows: every window EXL3's decode path takes (at most 128)
pub const dw_bands_per_block = 1; // tfq3_decode.cu's TFQ3D_DN_BPB as the image is built
/// Round 21 (v7): the down kernels walk each strip's whole K range in one warp (TFQ3D_DN_KS 1): 256-thread blocks,
/// three an SM, so one block's serial tail overlaps the others' streaming (GB10, one row: down ~160 -> ~200 GB/s, the
/// whole forked MoE 1.12 -> 1.06 x production's call). Their names carry the split, so an image built otherwise fails
/// to load rather than run with the wrong block size.
pub const dw_down_threads = 256;
const piece = 64 << 20; // one direct read of a layer file

/// What TF_DS_TFQ3_* asked for (every rank reads the same environment; Model.agree compares the digests).
pub const Config = struct {
    dir: []const u8,
    layers: u64, // bit i: layer i's routed experts from TFPW (before the files are checked)
    slot_rows: usize = default_slot_rows,
    image: ?[]const u8 = null,
    dw: bool = false, // TF_DS_TFQ3_DW: decode windows through the decode-window kernels
    pf_acc: bool = true, // release images overlap the ordered combine; experimental images also export atomic down
    pf_shared_overlap: bool = false, // TF_DS_TFQ3_PF_SHARED_OVERLAP: high-priority side stream + pre-forked dequant + r >= 128 side overlap
    dw_side: bool = true, // TF_DS_TFQ3_DW_SIDE: with dw, the shared expert on a stream of its own (Side)
    fp8_dir: ?[]const u8 = null, // TF_DS_TFQ3_FP8_DIR: opt-in r33 Direct-E4M3-LUT shard/table directory

    pub fn has(c: Config, i: usize) bool {
        return i < max_layers and (c.layers >> @intCast(i)) & 1 == 1;
    }
};

/// "0-17,23-39" (or "all") as a bit mask over `n` layers.
pub fn parseLayers(text: []const u8, n: usize) !u64 {
    if (n > max_layers) return error.TooManyLayers;
    const all: u64 = if (n == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(n)) - 1;
    const t = std.mem.trim(u8, text, " \t");
    if (std.mem.eql(u8, t, "all")) return all;
    var mask: u64 = 0;
    var it = std.mem.splitScalar(u8, t, ',');
    while (it.next()) |part_raw| {
        const part = std.mem.trim(u8, part_raw, " \t");
        if (part.len == 0) return error.BadTfq3Layers;
        var lo: usize = undefined;
        var hi: usize = undefined;
        if (std.mem.indexOfScalar(u8, part, '-')) |dash| {
            lo = std.fmt.parseInt(usize, part[0..dash], 10) catch return error.BadTfq3Layers;
            hi = std.fmt.parseInt(usize, part[dash + 1 ..], 10) catch return error.BadTfq3Layers;
        } else {
            lo = std.fmt.parseInt(usize, part, 10) catch return error.BadTfq3Layers;
            hi = lo;
        }
        if (lo > hi or hi >= n) return error.BadTfq3Layers;
        for (lo..hi + 1) |i| mask |= @as(u64, 1) << @intCast(i);
    }
    if (mask == 0) return error.BadTfq3Layers;
    return mask;
}

/// The switch from the environment: null when TF_DS_TFQ3_DIR is unset or empty (production).
pub fn fromEnv(n_layers: usize) !?Config {
    const dir = std.mem.span(std.c.getenv(env_dir) orelse return null);
    if (dir.len == 0) return null;
    var c: Config = .{ .dir = dir, .layers = try parseLayers("all", n_layers) };
    if (std.c.getenv(env_layers)) |v| {
        const s = std.mem.span(v);
        if (s.len > 0) c.layers = try parseLayers(s, n_layers);
    }
    if (std.c.getenv(env_slot_rows)) |v| c.slot_rows = std.fmt.parseInt(usize, std.mem.span(v), 10) catch return error.BadTfq3SlotRows;
    for ([_][*:0]const u8{ env_fatbin, env_image }) |name| {
        const path = std.mem.span(std.c.getenv(name) orelse continue);
        if (path.len == 0) continue;
        c.image = path;
        break;
    }
    if (std.c.getenv(env_dw)) |v| c.dw = try parseDw(std.mem.span(v));
    if (std.c.getenv(env_pf_acc)) |v| c.pf_acc = try parsePfAcc(std.mem.span(v));
    if (std.c.getenv(env_pf_shared_overlap)) |v| c.pf_shared_overlap = try parsePfSharedOverlap(std.mem.span(v));
    if (std.c.getenv(env_dw_side)) |v| c.dw_side = try parseDwSide(std.mem.span(v));
    if (std.c.getenv(env_fp8_dir)) |v| {
        const s = std.mem.span(v);
        if (s.len > 0) c.fp8_dir = s;
    }
    return c;
}

fn parsePfAcc(v: []const u8) !bool {
    if (std.mem.eql(u8, v, "0")) return false;
    if (std.mem.eql(u8, v, "1")) return true;
    return error.BadTfq3PrefillAcc;
}

/// TF_DS_TFQ3_PF_SHARED_OVERLAP: "1" on, "0" or empty off (default); anything else is refused.
pub fn parsePfSharedOverlap(v: []const u8) !bool {
    if (v.len == 0 or std.mem.eql(u8, v, "0")) return false;
    if (std.mem.eql(u8, v, "1")) return true;
    return error.BadTfq3PrefillSharedOverlap;
}

/// TF_DS_TFQ3_DW_SIDE: "0" off, "1" or empty on (the default); anything else is refused.
pub fn parseDwSide(text: []const u8) !bool {
    if (text.len == 0 or std.mem.eql(u8, text, "1")) return true;
    if (std.mem.eql(u8, text, "0")) return false;
    return error.BadTfq3DwSide;
}

/// TF_DS_TFQ3_DW: "1" on, "0" or empty off; anything else is refused.
pub fn parseDw(text: []const u8) !bool {
    if (text.len == 0 or std.mem.eql(u8, text, "0")) return false;
    if (std.mem.eql(u8, text, "1")) return true;
    return error.BadTfq3Dw;
}

/// A layer's TFPW experts on the device: the file's three sections as they are (the kernels read the 64-byte metas,
/// the fp16 scales and the 32-bit words straight).
pub const Layer = struct {
    words: u64,
    scales: u64,
    metas: u64,
    experts: u32, // routed expert count (e.g. 384); fused shared expert lives at index `experts` when `has_fused_shared`
    dims: u32,
    inter: u32,
    bits_hist: [6]u32 = @splat(0), // all experts by gate/up bit width (index 2..5)
    down_bits_hist: [6]u32 = @splat(0), // all experts by down bit width (index 2..5)
    routed_bits_hist: [6]u32 = @splat(0), // routed experts [0..experts) by gate/up bit width
    routed_down_bits_hist: [6]u32 = @splat(0), // routed experts [0..experts) by down bit width
    index: u8 = 0, // the model layer
    has_fused_shared: bool = false, // true when TFPW holds num_experts == experts + 1 (slot 6 at index `experts`)
    is_direct_fp8: bool = false, // true when loaded from TF_DS_TFQ3_FP8_DIR (*.fp8.tffpw)

    pub fn has2Bit(self: Layer) bool {
        return self.bits_hist[2] > 0 or self.down_bits_hist[2] > 0;
    }
};

/// The file name of layer `i`, rank `rank`.
pub fn fileName(buf: []u8, i: usize, rank: usize) ![]u8 {
    return std.fmt.bufPrint(buf, "layer_{d:0>2}.rank{d}.tffpw", .{ i, rank });
}

/// The Direct-E4M3-LUT override file name of layer `i`, rank `rank`.
pub fn fp8FileName(buf: []u8, i: usize, rank: usize) ![]u8 {
    return std.fmt.bufPrint(buf, "layer_{d:0>2}.rank{d}.fp8.tffpw", .{ i, rank });
}

/// Validates pw_fp8_tables.bin (13,328 bytes, magic FP8T, version 1, finite alpha/inv_alpha, zero E4M3FN NaN bytes).
pub fn validateDirectFp8Tables(raw: []const u8) !void {
    if (raw.len != fp8_tables_bytes) return error.InvalidDirectFp8Tables;
    const magic = std.mem.readInt(u32, raw[0..4], .little);
    const ver = std.mem.readInt(u32, raw[4..8], .little);
    if (magic != fp8_tables_magic or ver != 1) return error.InvalidDirectFp8Tables;
    const alpha: f32 = @bitCast(std.mem.readInt(u32, raw[8..12], .little));
    const inv_alpha: f32 = @bitCast(std.mem.readInt(u32, raw[12..16], .little));
    if (!std.math.isFinite(alpha) or alpha <= 0 or !std.math.isFinite(inv_alpha) or inv_alpha <= 0) return error.InvalidDirectFp8Tables;
    for (raw[16..]) |b| {
        if ((b & 0x7f) == 0x7f) return error.InvalidDirectFp8Tables;
    }
}

/// The header fields both ranks must share, with the rank tag cleared: the digest's input.
pub fn headerKey(h: fmt.TfpwHeader) fmt.TfpwHeader {
    var k = h;
    k.meta_tag = @splat(0);
    return k;
}

/// The checks a TFPW header passes before its sections are read: shape, layer, rank tag and section bounds.
/// Accepts `experts` (legacy routed-only) or `experts + 1` (routed + fused shared expert at index `experts`).
pub fn checkHeader(h: fmt.TfpwHeader, file_len: u64, layer: usize, rank: usize, experts: u32, dims: u32, inter: u32) !void {
    if (h.magic != fmt.magic_tfpw or h.version != fmt.format_version) return error.InvalidTfq3Shard;
    if (h.layer_idx != layer) return error.Tfq3WrongLayer;
    if ((h.num_experts != experts and h.num_experts != experts + 1) or h.hidden_size != dims or h.moe_inter != inter) return error.Tfq3WrongShape;
    var tag_buf: [16]u8 = undefined;
    const tag = try std.fmt.bufPrint(&tag_buf, "tp2.r{d}", .{rank});
    const end = std.mem.indexOfScalar(u8, &h.meta_tag, 0) orelse h.meta_tag.len;
    if (!std.mem.endsWith(u8, h.meta_tag[0..end], tag)) return error.Tfq3WrongRank;
    if (h.off_scales % fmt.section_align != 0 or h.off_weights % fmt.section_align != 0) return error.InvalidTfq3Shard;
    const meta_end = try std.math.add(u64, h.off_meta, try std.math.mul(u64, h.num_experts, @sizeOf(fmt.TfpwExpertMeta)));
    const sc_end = try std.math.add(u64, h.off_scales, try std.math.mul(u64, h.scale_halfs, 2));
    const w_end = try std.math.add(u64, h.off_weights, try std.math.mul(u64, h.stream_words, 4));
    if (h.off_meta < @sizeOf(fmt.TfpwHeader) or meta_end > h.off_scales or sc_end > h.off_weights or w_end > file_len) return error.InvalidTfq3Shard;
}

/// Each expert's descriptor inside the sections (fmt.validateTfpw's per-expert checks, including 2-bit and down_bits).
pub fn checkMetasDetailed(
    h: fmt.TfpwHeader,
    metas: []align(1) const fmt.TfpwExpertMeta,
    n_routed: u32,
    hist: *[6]u32,
    down_hist: *[6]u32,
    routed_hist: *[6]u32,
    routed_down_hist: *[6]u32,
) !void {
    const sc_gu = fmt.tensorScales(h.moe_inter, h.hidden_size);
    const sc_dn = fmt.tensorScales(h.hidden_size, h.moe_inter);
    for (metas, 0..) |m, idx| {
        const db = m.downBits();
        if (!fmt.validBits(m.b_bits) or !fmt.validBits(db)) return error.InvalidTfq3Shard;
        hist[m.b_bits] += 1;
        down_hist[db] += 1;
        if (idx < n_routed) {
            routed_hist[m.b_bits] += 1;
            routed_down_hist[db] += 1;
        }
        const gu_w = fmt.tensorWords(h.moe_inter, h.hidden_size, m.b_bits);
        const dn_w = fmt.tensorWords(h.hidden_size, h.moe_inter, db);
        if (try std.math.add(u64, m.gate_word_off, gu_w) > h.stream_words) return error.InvalidTfq3Shard;
        if (try std.math.add(u64, m.up_word_off, gu_w) > h.stream_words) return error.InvalidTfq3Shard;
        if (try std.math.add(u64, m.down_word_off, dn_w) > h.stream_words) return error.InvalidTfq3Shard;
        if (try std.math.add(u64, m.gate_sc_off, sc_gu) > h.scale_halfs) return error.InvalidTfq3Shard;
        if (try std.math.add(u64, m.up_sc_off, sc_gu) > h.scale_halfs) return error.InvalidTfq3Shard;
        if (try std.math.add(u64, m.down_sc_off, sc_dn) > h.scale_halfs) return error.InvalidTfq3Shard;
    }
}

/// Backward-compatible wrapper over `checkMetasDetailed`.
pub fn checkMetas(h: fmt.TfpwHeader, metas: []align(1) const fmt.TfpwExpertMeta, hist: *[6]u32) !void {
    var dh: [6]u32 = @splat(0);
    var rh: [6]u32 = @splat(0);
    var rdh: [6]u32 = @splat(0);
    try checkMetasDetailed(h, metas, h.num_experts, hist, &dh, &rh, &rdh);
}

const env_fp8_gu_opt = "TF_DS_TFQ3_FP8_GU_OPT";
const Fp8DwOptConfig = struct {
    gu_opt: bool = false,

    fn digest(self: Fp8DwOptConfig, hh: *std.hash.Wyhash) void {
        if (!self.gu_opt) return;
        hh.update("tfq3/fp8-gu-opt/v1");
        hh.update(&.{1});
    }

    fn guSuffix(self: Fp8DwOptConfig) []const u8 {
        return if (self.gu_opt) "_dw_opt" else "";
    }
};

const ProcessFp8Env = struct {
    fn get(_: @This(), name: [:0]const u8) ?[]const u8 {
        return std.mem.span(std.c.getenv(name) orelse return null);
    }
};

fn fp8OptFlag(value: ?[]const u8) !bool {
    const v = value orelse return false;
    if (std.mem.eql(u8, v, "0")) return false;
    if (std.mem.eql(u8, v, "1")) return true;
    return error.BadTfq3Fp8GuOpt;
}

fn resolveFp8DwOpt(env: anytype) !Fp8DwOptConfig {
    return .{ .gu_opt = try fp8OptFlag(env.get(env_fp8_gu_opt)) };
}

/// What the load of every TFQ3 layer read: the layers really loaded, the files' shared header fields and the codebook,
/// folded into one digest the ranks compare (Model.agree).
pub const Loaded = struct {
    layers: u64 = 0,
    fp8_layers: u64 = 0,
    digest: u64 = 0,
    hasher: std.hash.Wyhash = .init(0x7466_7133), // "tfq3"
    bytes: u64 = 0,

    pub fn add(l: *Loaded, i: usize, h: fmt.TfpwHeader) void {
        l.layers |= @as(u64, 1) << @intCast(i);
        const k = headerKey(h);
        l.hasher.update(std.mem.asBytes(&k));
    }

    pub fn addFp8(l: *Loaded, i: usize, h: fmt.TfpwHeader) void {
        l.fp8_layers |= @as(u64, 1) << @intCast(i);
        l.add(i, h);
    }

    pub fn finish(l: *Loaded, tables_sha: [32]u8) u64 {
        var hh = l.hasher;
        hh.update(&tables_sha);
        hh.update(std.mem.asBytes(&l.layers));
        inline for (.{ env_pf_lane_lut, env_pf_r2, env_dw_v8, env_enqueue_opt, env_shared_join, env_fp8_acc, env_ey_bf16, env_pf_v4, env_pf_shared_overlap }) |flag| {
            if (std.c.getenv(flag)) |v| {
                if (std.mem.eql(u8, std.mem.span(v), "1")) {
                    hh.update(flag);
                    if (comptime std.mem.eql(u8, flag, env_dw_v8)) hh.update(dw_v8_sm121_sha256);
                }
            }
        }
        // Kernels.load rejects invalid values. Keep this non-fallible digest
        // API distinct from the all-off identity even on invalid input.
        if (resolveFp8DwOpt(ProcessFp8Env{})) |opt| opt.digest(&hh) else |_| hh.update("tfq3/fp8-dw/invalid");
        const v = hh.final();
        l.digest = if (v == 0) 1 else v; // 0 means "off"
        return l.digest;
    }
};

/// Layer `i`'s file for `rank` from `dir`, its sections uploaded to device buffers kept in `w` (named
/// layers.<i>.ffn.tfq3.{metas,scales,words}). Direct reads in 64 MiB pieces through one aligned host buffer.
pub fn loadLayer(gpa: std.mem.Allocator, d: *const cuda.Driver, w: *weights.Weights, dir: []const u8, i: usize, rank: usize, experts: u32, dims: u32, inter: u32, host: *?dio.Buffer, got: *Loaded) !Layer {
    var nb: [64]u8 = undefined;
    const name = try fileName(&nb, i, rank);
    const path = try std.fs.path.joinZ(gpa, &.{ dir, name });
    defer gpa.free(path);
    return loadLayerAtPath(gpa, d, w, path, false, i, rank, experts, dims, inter, host, got);
}

/// Like `loadLayer`, but prefers `{fp8_dir}/layer_XX.rankR.fp8.tffpw` when `fp8_dir` is set and the file exists.
pub fn loadLayerFp8(gpa: std.mem.Allocator, d: *const cuda.Driver, w: *weights.Weights, dir: []const u8, fp8_dir: ?[]const u8, i: usize, rank: usize, experts: u32, dims: u32, inter: u32, host: *?dio.Buffer, got: *Loaded) !Layer {
    if (fp8_dir) |fdir| {
        var nb: [64]u8 = undefined;
        const name = try fp8FileName(&nb, i, rank);
        const fpath = try std.fs.path.joinZ(gpa, &.{ fdir, name });
        defer gpa.free(fpath);
        if (std.c.access(fpath, 0) == 0) {
            return loadLayerAtPath(gpa, d, w, fpath, true, i, rank, experts, dims, inter, host, got);
        }
    }
    return loadLayer(gpa, d, w, dir, i, rank, experts, dims, inter, host, got);
}

fn loadLayerAtPath(gpa: std.mem.Allocator, d: *const cuda.Driver, w: *weights.Weights, path: [:0]const u8, is_direct_fp8: bool, i: usize, rank: usize, experts: u32, dims: u32, inter: u32, host: *?dio.Buffer, got: *Loaded) !Layer {
    var f = dio.File.open(path) catch |err| {
        std.log.err("tfq3: cannot open {s}: {t}", .{ path, err });
        return err;
    };
    defer f.close();
    const end = std.c.lseek(f.fd, 0, std.c.SEEK.END);
    if (end < 0) return error.ReadFailed;
    const file_len: u64 = @intCast(end);
    if (host.* == null) host.* = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(dio.alignment), piece + 2 * dio.alignment);
    const buf = host.*.?;
    const head = try f.read(buf, 0, @sizeOf(fmt.TfpwHeader));
    const h = std.mem.bytesToValue(fmt.TfpwHeader, head[0..@sizeOf(fmt.TfpwHeader)]);
    try checkHeader(h, file_len, i, rank, experts, dims, inter);

    const fused = h.num_experts == experts + 1;
    var lay: Layer = .{ .words = 0, .scales = 0, .metas = 0, .experts = experts, .dims = dims, .inter = inter, .index = @intCast(i), .has_fused_shared = fused, .is_direct_fp8 = is_direct_fp8 };
    // metas and scales (under 1 MiB together): one read of [off_meta, off_weights)
    const meta_bytes: usize = @as(usize, h.num_experts) * @sizeOf(fmt.TfpwExpertMeta);
    const sc_bytes: usize = @intCast(h.scale_halfs * 2);
    const small_len: usize = @intCast(h.off_weights - h.off_meta);
    if (dio.span(h.off_meta, small_len) > buf.len) return error.InvalidTfq3Shard;
    const small = try f.read(buf, h.off_meta, small_len);
    const metas: []align(1) const fmt.TfpwExpertMeta = std.mem.bytesAsSlice(fmt.TfpwExpertMeta, small[0..meta_bytes]);
    try checkMetasDetailed(h, metas, experts, &lay.bits_hist, &lay.down_bits_hist, &lay.routed_bits_hist, &lay.routed_down_bits_hist);
    if (is_direct_fp8 and (lay.routed_bits_hist[5] > 0 or lay.routed_down_bits_hist[5] > 0)) return error.InvalidTfq3Shard;
    const sc_at: usize = @intCast(h.off_scales - h.off_meta);
    var sec: [2]cuda.DeviceBuffer = undefined;
    sec[0] = try cuda.DeviceBuffer.fromHost(d, small[0..meta_bytes]);
    errdefer sec[0].free();
    sec[1] = try cuda.DeviceBuffer.fromHost(d, small[sc_at..][0..sc_bytes]);
    errdefer sec[1].free();
    // the words: stream_words * 4 bytes in pieces
    const w_bytes: usize = @intCast(h.stream_words * 4);
    var words = try cuda.DeviceBuffer.alloc(d, w_bytes);
    errdefer words.free();
    var done: usize = 0;
    while (done < w_bytes) {
        const n = @min(piece, w_bytes - done);
        const bytes = try f.read(buf, h.off_weights + done, n);
        try words.upload(done, bytes);
        done += n;
    }
    lay.metas = sec[0].ptr;
    lay.scales = sec[1].ptr;
    lay.words = words.ptr;
    const parts = [_]struct { b: cuda.DeviceBuffer, what: []const u8 }{ .{ .b = sec[0], .what = "metas" }, .{ .b = sec[1], .what = "scales" }, .{ .b = words, .what = "words" } };
    for (parts) |p| {
        try w.buffers.append(gpa, p.b);
        try w.named.append(gpa, .{ .name = try std.fmt.allocPrint(gpa, "layers.{d}.ffn.tfq3.{s}", .{ i, p.what }), .ptr = p.b.ptr, .len = p.b.len });
        w.bytes += p.b.len;
    }
    if (is_direct_fp8) got.addFp8(i, h) else got.add(i, h);
    got.bytes += meta_bytes + sc_bytes + w_bytes;
    return lay;
}

/// The kernels of dsv41_tfq3.cu (r22 baseline + r23 Opt 1/Opt 2 prefill + 2-bit decode).
pub const Kernels = struct {
    acc: ?Acc = null,
    module: cuda.Module,
    fwht_x: cuda.Function,
    gu: cuda.Function, // tf_tfq3_moe_gu_swiglu
    down: cuda.Function, // tf_tfq3_moe_down
    group: cuda.Function, // tf_tfq3g_group
    gp_gu: cuda.Function,
    gp_down: cuda.Function,
    combine: cuda.Function,
    // r23 Opt 1 (register-direct BM=64 grouped prefill) & Opt 2 (dense shared dequant + fused epilogues)
    gp_gu_b3: ?cuda.Function = null,
    gp_down_b3: ?cuda.Function = null,
    gp_gu_b2: ?cuda.Function = null,
    gp_down_b2: ?cuda.Function = null,
    gp_gu_v2: ?cuda.Function = null,
    gp_down_v2: ?cuda.Function = null,
    gp_gu_m48: ?cuda.Function = null,
    gp_gu_reuse: ?cuda.Function = null,
    gp_down_reuse: ?cuda.Function = null,
    lane_lut: ?LaneLut = null,
    r2: ?LaneLut = null,
    pf_timing: bool = false,
    gp_down_m48: ?cuda.Function = null,
    dequant_f16: ?cuda.Function = null,
    shared_glu_fwht: ?cuda.Function = null,
    shared_down_fwht: ?cuda.Function = null,
    join_module: ?cuda.Module = null,
    shared_combine: ?cuda.Function = null,
    direct_fp8: ?DirectFp8 = null,
    dw: ?DwKernels = null, // TF_DS_TFQ3_DW: resolved by loadDw only, so the switch off loads an image without them

    const DirectFp8 = struct {
        fwht_x_fp8: cuda.Function,
        gp_gu_8k: cuda.Function,
        gp_down_8k: cuda.Function,
        gp_down_8k_acc: ?cuda.Function = null,
        int8: ?struct { down: cuda.Function, combine: cuda.Function } = null,
        gp_down_8k_bf16: ?cuda.Function = null,
        shared_combine_bf16: ?cuda.Function = null,
        shared_combine_bf16_out_bf16: ?cuda.Function = null,
        shared_combine_bf16_out_f16_s16: ?cuda.Function = null,
        add_shared: ?cuda.Function = null,
        slot_gu: cuda.Function,
        slot_down: cuda.Function,
        dw_prep_v3: ?cuda.Function = null,
        dw_gu_fused: ?cuda.Function = null,
        dw_gu_fused_adapted: ?cuda.Function = null,
        dw_down_fused: ?cuda.Function = null,
    };

    const Acc = struct {
        b2: cuda.Function,
        b3: cuda.Function,
        v2: cuda.Function,
        m48: ?cuda.Function,
        add_shared: cuda.Function,
    };

    pub const DwKernels = struct {
        v8: ?struct { gu: cuda.Function, gu_adapted: cuda.Function, down: cuda.Function } = null,

        prep: cuda.Function, // tf_tfq3d_prep_v2
        gu: [3]cuda.Function, // tf_tfq3d_gu_b3, _b4, _b5
        down: [3]cuda.Function, // tf_tfq3d_down_k1_b3, _b4, _b5 (dw_down_threads a block)
        gu_b2: ?cuda.Function = null, // tf_tfq3d_gu_b2 (r23)
        down_b2: ?cuda.Function = null, // tf_tfq3d_down_k1_b2 (r23)
        prep_v3: ?cuda.Function = null, // tf_tfq3d_prep_v3 (385-expert fused shared slot 6)
        gu_fused: ?cuda.Function = null, // tf_tfq3d_gu_fused (block-uniform 2/3/4/5-bit dispatch)
        gu_fused_adapted: ?cuda.Function = null,
        down_fused: ?cuda.Function = null, // tf_tfq3d_down_k1_fused (3-PDL fused shared + combine + down_bits)

        fn useV8(k: DwKernels, lay: Layer) bool {
            return k.v8 != null and lay.dims == 5120 and lay.inter == 1152;
        }
    };

    // A qualified TFQ3 image may omit independently selected kernel variants.
    fn optionalFunction(m: cuda.Module, name: [:0]const u8) !?cuda.Function {
        var handle: cuda.abi.Function = null;
        const rc = m.d.api.cuModuleGetFunction(&handle, m.handle, name.ptr);
        if (rc == cuda.abi.error_not_found) return null;
        try m.d.check(rc, "cuModuleGetFunction");
        return .{ .d = m.d, .handle = handle };
    }

    fn fp8DwFunction(m: cuda.Module, comptime name: [:0]const u8, suffix: []const u8, required: bool) !?cuda.Function {
        var buf: [80]u8 = undefined;
        const symbol = if (suffix.len == 0) name else try std.fmt.bufPrintSentinel(&buf, "{s}{s}", .{ name, suffix }, 0);
        const function = try optionalFunction(m, symbol);
        if (required and function == null) return error.MissingTfq3Fp8DwKernel;
        return function;
    }

    fn reuseFunction(m: cuda.Module, flag: [:0]const u8, symbol: [:0]const u8) !?cuda.Function {
        const value = std.mem.span(std.c.getenv(flag) orelse return null);
        if (value.len == 0 or std.mem.eql(u8, value, "0")) return null;
        if (!std.mem.eql(u8, value, "1")) return error.BadTfq3PrefillReuse;
        return try m.function(symbol);
    }

    const LaneLut = struct { gu: cuda.Function, down: cuda.Function };

    fn loadLaneLut(m: cuda.Module, comptime flag: [:0]const u8, comptime suffix: []const u8) !?LaneLut {
        const gu = try reuseFunction(m, flag, "tf_dsv41_tfq3_gp_gu_" ++ suffix) orelse return null;
        const down = try m.function("tf_dsv41_tfq3_gp_down_" ++ suffix);
        try gu.allowDynamicShared(lane_lut_smem);
        try down.allowDynamicShared(lane_lut_smem);
        return .{ .gu = gu, .down = down };
    }

    pub fn load(d: *const cuda.Driver, image: []const u8) !Kernels {
        const opt = try resolveFp8DwOpt(ProcessFp8Env{});
        const required = opt.gu_opt;
        var m = try cuda.Module.load(d, image);
        errdefer m.unload();
        return .{
            .acc = if (try optionalFunction(m, "tf_dsv41_tfq3_gp_down_acc_v2")) |v2| .{
                .v2 = v2,
                .b2 = try m.function("tf_dsv41_tfq3_gp_down_acc_b2"),
                .b3 = try m.function("tf_dsv41_tfq3_gp_down_acc_b3"),
                .m48 = try optionalFunction(m, "tf_dsv41_tfq3_gp_down_acc_m48"),
                .add_shared = try m.function("tf_dsv41_tfq3_add_shared"),
            } else null,
            .module = m,
            .fwht_x = try m.function("tf_tfq3_fwht_x"),
            .gu = try m.function("tf_tfq3_moe_gu_swiglu"),
            .down = try m.function("tf_tfq3_moe_down"),
            .group = try m.function("tf_tfq3g_group"),
            .gp_gu = try m.function("tf_dsv41_tfq3_gp_gu"),
            .gp_down = try m.function("tf_dsv41_tfq3_gp_down"),
            .combine = try m.function("tf_dsv41_tfq3_combine"),
            .gp_gu_b3 = m.function("tf_dsv41_tfq3_gp_gu_b3") catch null,
            .gp_down_b3 = m.function("tf_dsv41_tfq3_gp_down_b3") catch null,
            .gp_gu_b2 = m.function("tf_dsv41_tfq3_gp_gu_b2") catch null,
            .gp_down_b2 = m.function("tf_dsv41_tfq3_gp_down_b2") catch null,
            .gp_gu_v2 = m.function("tf_dsv41_tfq3_gp_gu_v2") catch null,
            .gp_down_v2 = m.function("tf_dsv41_tfq3_gp_down_v2") catch null,
            .lane_lut = try loadLaneLut(m, env_pf_lane_lut, "lane_lut"),
            .r2 = try loadLaneLut(m, env_pf_r2, "r2"),
            .pf_timing = if (std.c.getenv(env_pf_timing)) |v| try parsePfAcc(std.mem.span(v)) else false,
            .gp_gu_reuse = try reuseFunction(m, env_pf_gu_reuse, "tf_dsv41_tfq3_gp_gu_reuse"),
            .gp_down_reuse = try reuseFunction(m, env_pf_down_reuse, "tf_dsv41_tfq3_gp_down_reuse"),
            .gp_gu_m48 = try optionalFunction(m, "tf_dsv41_tfq3_gp_gu_m48"),
            .gp_down_m48 = try optionalFunction(m, "tf_dsv41_tfq3_gp_down_m48"),
            .dequant_f16 = m.function("tf_tfq3_dequant_f16") catch null,
            .shared_glu_fwht = m.function("tf_tfq3_shared_glu_fwht") catch null,
            .shared_down_fwht = m.function("tf_tfq3_shared_down_fwht") catch null,
            .direct_fp8 = if (try optionalFunction(m, "tf_tfq3_fwht_x_fp8")) |fwht_fp8| .{
                .fwht_x_fp8 = fwht_fp8,
                .gp_gu_8k = try m.function("tf_dsv41_direct_fp8_gp_gu_8k"),
                .gp_down_8k = try m.function("tf_dsv41_direct_fp8_gp_down_8k"),
                .gp_down_8k_acc = if (if (std.c.getenv(env_fp8_acc)) |v| std.mem.eql(u8, std.mem.span(v), "1") else false) try optionalFunction(m, "tf_dsv41_direct_fp8_gp_down_8k_acc") else null,
                .gp_down_8k_bf16 = if (if (std.c.getenv(env_ey_bf16)) |v| std.mem.eql(u8, std.mem.span(v), "1") else false) try optionalFunction(m, "tf_dsv41_direct_fp8_gp_down_8k_bf16") else null,
                .int8 = if (try reuseFunction(m, env_pf_v4, "tf_dsv41_direct_fp8_gp_down_8k_i8")) |down|
                    .{ .down = down, .combine = try m.function("dsv41_tf_shared_combine_i8") }
                else
                    null,
                .shared_combine_bf16 = if (if (std.c.getenv(env_ey_bf16)) |v| std.mem.eql(u8, std.mem.span(v), "1") else false) try optionalFunction(m, "dsv41_tf_shared_combine_bf16") else null,
                .shared_combine_bf16_out_bf16 = if ((if (std.c.getenv(env_ey_bf16)) |v| std.mem.eql(u8, std.mem.span(v), "1") else false) and (if (std.c.getenv("TF_DS_PF_GATHER_BF16")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false)) try optionalFunction(m, "dsv41_tf_shared_combine_bf16_out_bf16") else null,
                .shared_combine_bf16_out_f16_s16 = if ((if (std.c.getenv(env_ey_bf16)) |v| std.mem.eql(u8, std.mem.span(v), "1") else false) and (if (std.c.getenv("TF_DS_PF_GATHER_FP16")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false)) try optionalFunction(m, "dsv41_tf_shared_combine_bf16_out_f16_s16") else null,
                .add_shared = try optionalFunction(m, "tf_dsv41_loop_add_shared"),
                .slot_gu = try m.function("tf_dsv41_direct_fp8_slot_gu"),
                .slot_down = try m.function("tf_dsv41_direct_fp8_slot_down"),
                .dw_prep_v3 = try fp8DwFunction(m, "tf_tfq3d_prep_v3_fp8", "", required),
                .dw_gu_fused = try fp8DwFunction(m, "tf_tfq3d_direct_fp8_gu_fused", opt.guSuffix(), required),
                .dw_gu_fused_adapted = try fp8DwFunction(m, "tf_tfq3d_direct_fp8_gu_fused_adapted", opt.guSuffix(), required),
                .dw_down_fused = try fp8DwFunction(m, "tf_tfq3d_direct_fp8_down_k1_fused", "", required),
            } else if (required) return error.MissingTfq3Fp8DwKernel else null,
        };
    }

    /// The decode-window kernels from the same image (error if the image predates them: prep is resolved as
    /// tf_tfq3d_prep_v2, the round-18 arguments, so an image from before round 18 fails here rather than run the old prep;
    /// down as tf_tfq3d_down_k1_b*, so an image from before round 21 (768-thread down blocks) fails here too).
    pub fn loadDw(k: *Kernels) !void {
        const m = k.module;
        k.dw = .{
            .v8 = if (try parseDw(std.mem.span(std.c.getenv(env_dw_v8) orelse ""))) .{
                .gu = try m.function("tf_tfq3d_gu_v8"),
                .gu_adapted = try m.function("tf_tfq3d_gu_adapted_v8"),
                .down = try m.function("tf_tfq3d_down_k1_v8"),
            } else null,
            .prep = try m.function("tf_tfq3d_prep_v2"),
            .gu = .{ try m.function("tf_tfq3d_gu_b3"), try m.function("tf_tfq3d_gu_b4"), try m.function("tf_tfq3d_gu_b5") },
            .down = .{ try m.function("tf_tfq3d_down_k1_b3"), try m.function("tf_tfq3d_down_k1_b4"), try m.function("tf_tfq3d_down_k1_b5") },
            .gu_b2 = m.function("tf_tfq3d_gu_b2") catch null,
            .down_b2 = m.function("tf_tfq3d_down_k1_b2") catch null,
            .prep_v3 = m.function("tf_tfq3d_prep_v3") catch null,
            .gu_fused = m.function("tf_tfq3d_gu_fused") catch null,
            .gu_fused_adapted = try optionalFunction(m, "tf_tfq3d_gu_fused_adapted"),
            .down_fused = m.function("tf_tfq3d_down_k1_fused") catch null,
        };
    }

    pub fn loadDwFused(k: *Kernels) !void {
        if (k.dw == null) try k.loadDw();
        const m = k.module;
        k.dw.?.prep_v3 = try m.function("tf_tfq3d_prep_v3");
        k.dw.?.gu_fused = try m.function("tf_tfq3d_gu_fused");
        k.dw.?.down_fused = try m.function("tf_tfq3d_down_k1_fused");
    }

    pub fn loadSharedJoin(k: *Kernels, d: *const cuda.Driver, image: []const u8) !void {
        var m = try cuda.Module.load(d, image);
        errdefer m.unload();
        const f = try m.function("dsv41_tf_shared_combine");
        if (k.join_module) |*old| old.unload();
        k.join_module = m;
        k.shared_combine = f;
    }

    pub fn unload(k: *Kernels) void {
        if (k.join_module) |*jm| jm.unload();
        k.module.unload();
    }
};

/// The grouped path's tiles at most for `pairs` (row, slot) pairs over `experts` experts with block size `block_m`.
pub fn maxTilesFor(pairs: usize, experts: usize, block_m: usize) usize {
    return (pairs + block_m - 1) / block_m + @min(experts, pairs);
}

/// The grouped path's tiles at most for `pairs` (row, slot) pairs over `experts` experts (bm=48 upper bound for Scratch).
pub fn maxTiles(pairs: usize, experts: usize) usize {
    return maxTilesFor(pairs, experts, bm);
}

/// One chunk's buffers for up to `rows` rows (device addresses; the caller owns them).
pub const Scratch = struct {
    rows: usize,
    xrot: u64, // fp16 [rows, D]
    act: u64, // fp16 [rows * 6, I]
    ey: u64, // fp32 [rows, 6, D]
    shared: u64, // fp32 [rows, D]: the shared expert's output
    pick1: u64, // int32 [rows]: zeros (the shared-only group's expert 0)
    wts1: u64, // fp32 [rows]: ones
    pair_src: u64, // uint32 [rows * 6]
    expert_off: u64, // uint32 [experts + 1]
    tiles: u64, // Tfq3Tile (16 B) [maxTiles(rows * 6, experts)]
    n_tiles: u64, // uint32 [1]

    pub const fields = .{ "xrot", "act", "ey", "shared", "pick1", "wts1", "pair_src", "expert_off", "tiles", "n_tiles" };

    /// Bytes of each buffer in `fields` order (`fused_shared`: `act` covers slot 6 and `expert_off` covers expert `experts`).
    pub fn sizesFor(rows: usize, d: usize, i: usize, experts: usize, fused_shared: bool) [10]usize {
        const p = rows * routed_slots;
        const p_act = rows * (routed_slots + @as(usize, @intFromBool(fused_shared)));
        const e_off = experts + 1 + @as(usize, @intFromBool(fused_shared));
        return .{ 2 * rows * d, 2 * p_act * i, 4 * p * d, 4 * rows * d, 4 * rows, 4 * rows, 4 * p, 4 * e_off, 16 * maxTiles(p, experts), 4 };
    }

    pub fn sizes(rows: usize, d: usize, i: usize, experts: usize) [10]usize {
        return sizesFor(rows, d, i, experts, false);
    }
};

/// Opt-in r33 Direct-E4M3-LUT activation & scale scratch (only allocated when TF_DS_TFQ3_FP8_DIR is set; ~26.5 MiB).
pub const DirectFp8Scratch = struct {
    rows: usize,
    xrot_fp8: u64, // u8 [rows, D]
    xrot_sc: u64, // f32 [rows, D/128]
    act_fp8: u64, // u8 [rows * (6 + fused_shared), I]
    act_sc: u64, // f32 [rows * (6 + fused_shared), I/128]
    fused_shared: bool = false,

    pub const fields = .{ "xrot_fp8", "xrot_sc", "act_fp8", "act_sc" };

    pub fn sizesFor(rows: usize, d: usize, i: usize, fused_shared: bool) [4]usize {
        const p_act = rows * (routed_slots + @as(usize, @intFromBool(fused_shared)));
        return .{ rows * d, 4 * rows * (d / 128), p_act * i, 4 * p_act * (i / 128) };
    }

    pub fn sizes(rows: usize, d: usize, i: usize) [4]usize {
        return sizesFor(rows, d, i, false);
    }
};

/// The decode-window kernels' own buffers for up to `rows` rows (U = places(rows, experts) distinct experts at most,
/// plus 1 when `fused_shared` includes slot 6); x rotated, act, ey and the shared output are the Scratch's.
pub const DwScratch = struct {
    rows: usize,
    place_expert: u64, // uint32 [U]
    place_count: u64, // uint32 [U]
    place_members: u64, // uint32 [U, slots_total * rows]: member stride slots_total * rows
    n_places: u64, // uint32 [1]
    row_need: u64, // uint32 [rows]: each row's valid picks (plus 1 when fused_shared)
    raw: u64, // fp32 [slots_total * rows, 2, I]: gate / up sums before the SwiGLU epilogue
    ready_gu: u64, // uint32 [U, I/128]: prep zeroes the call's range; the last arriver resets its counter
    ready_dn: u64, // uint32 [rows, D/128]: as ready_gu
    fused_shared: bool = false,

    pub const fields = .{ "place_expert", "place_count", "place_members", "n_places", "row_need", "raw", "ready_gu", "ready_dn" };

    pub fn places(rows: usize, experts: usize) usize {
        return @min(rows * routed_slots, experts);
    }

    pub fn placesFor(rows: usize, experts: usize, fused_shared: bool) usize {
        return places(rows, experts) + @intFromBool(fused_shared);
    }

    /// Bytes of each buffer in `fields` order.
    pub fn sizesFor(rows: usize, d: usize, i: usize, experts: usize, fused_shared: bool) [8]usize {
        const p = rows * (routed_slots + @as(usize, @intFromBool(fused_shared)));
        const n = placesFor(rows, experts, fused_shared);
        return .{ 4 * n, 4 * n, 4 * n * p, 4, 4 * rows, 4 * p * 2 * i, 4 * n * (i / 128), 4 * rows * (d / 128) };
    }

    pub fn sizes(rows: usize, d: usize, i: usize, experts: usize) [8]usize {
        return sizesFor(rows, d, i, experts, false);
    }
};

/// Whether the decode-window kernels take a layer of this shape: D and I multiples of 128 with every K part nonempty
/// (gate / up: four parts of D/128 tiles, down: three of I/128), I/16 even (two strips a block), and at most 1024
/// experts (the prep kernel's tables).
pub fn dwShapeOk(dims: usize, inter: usize, experts: usize) bool {
    if (dims % 128 != 0 or inter % 128 != 0 or (inter / 16) % 2 != 0 or experts == 0 or experts > 1024) return false;
    const g = dims / 128;
    const n = inter / 128;
    return 3 * ((g + 3) / 4) < g and 2 * ((n + 2) / 3) < n;
}

/// Adapted passes materialize the ordinary BF16 activation before the down projection.
pub const LoopEpilogue = struct {
    glu: cuda.Function,
    add_shared: cuda.Function,
    inv: cuda.Function,

    pub fn init(module: cuda.Module) !LoopEpilogue {
        return .{ .glu = try module.function("tf_dsv41_loop_shared_glu"), .add_shared = try module.function("tf_dsv41_loop_add_shared"), .inv = try module.function("tf_tfq3_fwht_y") };
    }

    pub fn activate(k: LoopEpilogue, s: cuda.Stream, gu: u64, act: u64, rows: usize, inter: usize, limit: f32) !void {
        var a: cuda.Args = .{};
        a.add(gu);
        a.add(act);
        a.add(u(inter));
        a.add(limit);
        try launch(k.glu, s, .{ (inter + 255) / 256, rows }, 256, 0, &a);
    }

    pub fn combineShared(k: LoopEpilogue, s: cuda.Stream, partial: u64, shared: u64, wts: u64, rows: usize, dims: usize) !void {
        var a: cuda.Args = .{};
        a.add(partial);
        a.add(shared);
        a.add(wts);
        a.add(u(dims));
        a.add(u(routed_slots + 1));
        try launch(k.add_shared, s, .{ (dims + 255) / 256, rows }, 256, 0, &a);
    }
};

pub const SharedLora = struct {
    ad: *const loop.Adapter,
    sc: loop.Scratch,
    layer: *const loop.Layer,
    ep: LoopEpilogue,
    x: u64,

    pub fn gateUp(l: SharedLora, s: cuda.Stream, rows: usize, i: usize, gu: u64) !void {
        try loop.addLoraSharedGateUp(l.ad, l.sc, s, l.layer, u(rows), .{ .ptr = l.x }, .{ .ptr = gu, .stride = u(2 * i) }, .{ .ptr = gu + 2 * i, .stride = u(2 * i) });
    }
    pub fn gateUpDelta(l: SharedLora, s: cuda.Stream, rows: usize, delta: u64) !void {
        try loop.writeLoraSharedGateUpDelta(l.ad, l.sc, s, l.layer, u(rows), l.x, delta);
    }
    pub fn down(l: SharedLora, s: cuda.Stream, rows: usize, act: u64, partial: u64) !void {
        try loop.addLoraSharedDown(l.ad, l.sc, s, l.layer, u(rows), .{ .ptr = act }, .{ .ptr = partial });
    }
};

/// The prompt's attention gather and Q are idle from the FFN mix through the MoE join.
pub const PrefillSide = struct {
    side: Side,
    blas: *const cublas.Blas,
    dense: u64,
    dense_bytes: usize,
    act: u64,
    act_bytes: usize,

    fn fits(p: PrefillSide, adapted: bool, rows: usize, dims: usize, inter: usize) bool {
        return sharedFastScratchBytes(rows, dims, inter).total <= p.dense_bytes and
            rows * inter * @as(usize, if (adapted) 8 else 2) <= p.act_bytes;
    }
};

/// What a TFQ3 engine runs on: the kernels, the codebook, the dispatch rows and a scratch, plus the shared expert's
/// one-slot views of the chunk's EXL3 scratches.
pub const Engine = struct {
    pf_acc: bool = true,
    pf_shared_overlap: bool = false,
    prefill_side: ?PrefillSide = null,
    k: *const Kernels,
    tables: u64,
    slot_rows: usize,
    sc: Scratch,
    trace: ?*Trace = null,
    dw: ?DwScratch = null, // TF_DS_TFQ3_DW: the decode-window kernels' scratch (null: off)
    side: ?Side = null, // TF_DS_TFQ3_DW_SIDE: the shared expert's stream in decode windows (null: the caller's stream)
    blas: ?*const cublas.Blas = null, // r23 Opt 2: cuBLAS handle for dense shared expert GEMM (r >= 128)
    fp8_tables: u64 = 0, // r33 DirectFp8Tables device buffer (0 when unused)
    fp8_sc: ?DirectFp8Scratch = null,
};

/// The shared expert's stream in a decode window (round 20) and its two ordering-only events. One engine, one forward
/// thread: a call forks and joins within itself, so the events are free again when it returns (a later record
/// replaces the earlier one; a CUDA graph's capture turns record and wait into edges).
pub const Side = struct {
    s: cuda.Stream,
    fork: cuda.Event,
    join: cuda.Event,
    pre_fork: ?cuda.Event = null,

    pub fn init(d: *const cuda.Driver) !Side {
        var s = try cuda.Stream.init(d, true);
        errdefer s.deinit();
        var f = try cuda.Event.init(d, false);
        errdefer f.deinit();
        const j = try cuda.Event.init(d, false);
        return .{ .s = s, .fork = f, .join = j };
    }

    /// High-priority non-blocking side stream with an extra ordering event for pre-forking shared gate|up dequant
    /// before router + FWHT (used strictly when TF_DS_TFQ3_PF_SHARED_OVERLAP=1).
    pub fn initHighPriority(d: *const cuda.Driver) !Side {
        var s = try cuda.Stream.initHighPriority(d, true);
        errdefer s.deinit();
        var f = try cuda.Event.init(d, false);
        errdefer f.deinit();
        var j = try cuda.Event.init(d, false);
        errdefer j.deinit();
        const pf = try cuda.Event.init(d, false);
        return .{ .s = s, .fork = f, .join = j, .pre_fork = pf };
    }

    pub fn deinit(sd: *Side) void {
        if (sd.pre_fork) |*pf| pf.deinit();
        sd.join.deinit();
        sd.fork.deinit();
        sd.s.deinit();
        sd.* = undefined;
    }
};

/// Who calls the TFQ3 MoE: a prompt chunk (prompt.zig) or a decode / draft-verification round (round.zig).
pub const Caller = enum(u1) { prompt, round };

/// Which routed path a call takes: per (row, slot), grouped, or the decode-window kernels (TF_DS_TFQ3_DW).
pub const Path = enum { slot, grouped, window };

/// Evidence that whole passes go through every TFQ3 layer (round 14). Per caller (prompt chunk, round) one pass is
/// followed from its `begin` (round.forward, Model.fillChunk) to the next: it must see the lowest TFQ3 layer first and
/// then the other TFQ3 layers in increasing order, a round with the same row count (a prompt chunk's rows may shrink at
/// its bounded replay's cut, prompt.replayCut); a pass that has seen all of `want` before
/// the next `begin` is complete and logs one line (row bucket: 1 row; 2..slot_rows rows,
/// per-slot path; more, grouped path), up to `max_lines` lines per caller and bucket. A layer out of order, a row count
/// change or a new pass before the end abandons the pass: calls of different passes never add up to a complete one.
/// Host-side: a CUDA graph's capture pass is followed (its kernels are what the replays run), its replays are not.
pub const Trace = struct {
    want: u64 = 0,
    pass: [2]Pass = .{ .{}, .{} },
    lines: [2][4]u32 = .{ .{ 0, 0, 0, 0 }, .{ 0, 0, 0, 0 } },
    complete: [2][4]u64 = .{ .{ 0, 0, 0, 0 }, .{ 0, 0, 0, 0 } },

    pub const max_lines = 256;
    const Pass = struct { open: bool = false, mask: u64 = 0, last: i16 = -1, r: usize = 0, path: Path = .slot };
    const bucket_name = [_][]const u8{ "1-row", "2-to-slot_rows-row (per-slot path)", "larger (grouped path)", "decode-window path (TF_DS_TFQ3_DW)" };

    /// A new pass of `caller` starts: whatever the last one saw no longer counts (a stretch replayed from a CUDA graph
    /// calls no host moe(), so the layers one pass saw and the next pass's never add up to a complete one).
    pub fn begin(tr: *Trace, caller: Caller) void {
        tr.pass[@backingInt(caller)] = .{ .open = true };
    }

    /// The bucket and the count of a pass that became complete with this call, if one did.
    pub fn step(tr: *Trace, caller: Caller, layer: u8, r: usize, path: Path) ?struct { b: usize, n: u64, log: bool, r: usize } {
        if (tr.want == 0 or layer >= 64) return null;
        const bit = @as(u64, 1) << @intCast(layer);
        if (tr.want & bit == 0) return null;
        const c: usize = @backingInt(caller);
        const p = &tr.pass[c];
        if (!p.open) return null;
        if (layer == @ctz(tr.want) and p.mask == 0) {
            p.* = .{ .open = true, .mask = bit, .last = @intCast(layer), .r = r, .path = path };
        } else if (p.mask != 0 and @as(i16, @intCast(layer)) > p.last and (p.r == r or (caller == .prompt and r <= p.r))) {
            p.mask |= bit;
            p.last = @intCast(layer);
        } else {
            p.* = .{};
            return null;
        }
        if (p.mask != tr.want) return null;
        const start_r = p.r;
        const b: usize = switch (p.path) {
            .window => 3,
            .slot => if (p.r == 1) 0 else 1,
            .grouped => if (p.r == 1) 0 else 2,
        };
        p.* = .{};
        tr.complete[c][b] += 1;
        const log = tr.lines[c][b] < max_lines;
        if (log) tr.lines[c][b] += 1;
        return .{ .b = b, .n = tr.complete[c][b], .log = log, .r = start_r };
    }

    pub fn note(tr: *Trace, caller: Caller, layer: u8, r: usize, path: Path) void {
        const g = tr.step(caller, layer, r, path) orelse return; // one forward thread per rank, as in round 13
        if (!g.log) return;
        std.log.info("tfq3 trace: a {s} pass of {d} rows, {s} shape, went through all {d} TFQ3 layers in order (mask 0x{x}); complete passes of this shape: {d}{s}", .{ @tagName(caller), g.r, bucket_name[g.b], @popCount(tr.want), tr.want, g.n, if (g.n == max_lines) "; further passes are not logged" else "" });
    }
};

test "trace: only a whole pass in order, one caller and row count, is complete" {
    var tr: Trace = .{ .want = 0b1011 }; // layers 0, 1, 3
    const T = struct {
        fn pass(t: *Trace, c: Caller, layers: []const u8, r: usize) ?u64 {
            var last: ?u64 = null;
            t.begin(c);
            for (layers) |l| if (t.step(c, l, r, if (r <= 16) Path.slot else .grouped)) |g| {
                last = g.n;
            };
            return last;
        }
    };
    try std.testing.expectEqual(@as(?u64, 1), T.pass(&tr, .round, &.{ 0, 1, 2, 3 }, 4)); // layer 2 is not TFQ3: ignored
    try std.testing.expectEqual(@as(?u64, null), T.pass(&tr, .round, &.{ 0, 1 }, 4)); // cut short
    try std.testing.expectEqual(@as(?u64, null), T.pass(&tr, .round, &.{3}, 4)); // the rest, in the next pass: not complete
    tr.begin(.round); // no begin between: the steps of one pass only
    for ([_]u8{ 0, 1, 3, 0, 1, 3 }) |l| _ = tr.step(.round, l, 4, .slot);
    try std.testing.expectEqual(@as(u64, 2), tr.complete[1][1]); // one more: the second 0 is no new start
    try std.testing.expectEqual(@as(?u64, null), T.pass(&tr, .round, &.{ 0, 3, 1 }, 4)); // out of order
    try std.testing.expectEqual(@as(?u64, null), T.pass(&tr, .round, &.{ 0, 1 }, 4) orelse T.pass(&tr, .round, &.{3}, 5)); // row count changed
    try std.testing.expectEqual(@as(?u64, null), T.pass(&tr, .prompt, &.{ 1, 3 }, 2048)); // no start
    // a prompt chunk's rows shrink at its replay cut: still one pass; they never grow
    tr.begin(.prompt);
    try std.testing.expect(tr.step(.prompt, 0, 2048, .grouped) == null and tr.step(.prompt, 1, 2048, .grouped) == null);
    try std.testing.expectEqual(@as(usize, 2048), tr.step(.prompt, 3, 700, .grouped).?.r);
    tr.begin(.prompt);
    try std.testing.expect(tr.step(.prompt, 0, 700, .grouped) == null and tr.step(.prompt, 1, 700, .grouped) == null);
    try std.testing.expect(tr.step(.prompt, 3, 2048, .grouped) == null);
    tr.complete[0][2] = 0;
    // two callers interleaved: each pass is followed on its own
    tr.begin(.prompt);
    tr.begin(.round);
    try std.testing.expect(tr.step(.prompt, 0, 2048, .grouped) == null);
    try std.testing.expect(tr.step(.round, 0, 1, .slot) == null);
    try std.testing.expect(tr.step(.prompt, 1, 2048, .grouped) == null);
    try std.testing.expect(tr.step(.round, 1, 1, .slot) == null);
    try std.testing.expectEqual(@as(u64, 1), tr.step(.prompt, 3, 2048, .grouped).?.n);
    const g = tr.step(.round, 3, 1, .slot).?;
    try std.testing.expectEqual(@as(usize, 0), g.b);
    try std.testing.expectEqual(@as(u64, 3), T.pass(&tr, .round, &.{ 0, 1, 3 }, 4).?); // the 4-row bucket's third
    tr.lines[1][1] = Trace.max_lines; // the line cap: still counted, no longer logged
    var last: ?u64 = null;
    tr.begin(.round);
    for ([_]u8{ 0, 1, 3 }) |l| if (tr.step(.round, l, 4, .slot)) |h| {
        try std.testing.expect(!h.log);
        last = h.n;
    };
    try std.testing.expectEqual(@as(?u64, 4), last);
    // the decode-window path: its own bucket at any row count, 1 row included
    tr.begin(.round);
    for ([_]u8{ 0, 1 }) |l| try std.testing.expect(tr.step(.round, l, 1, .window) == null);
    const w = tr.step(.round, 3, 1, .window).?;
    try std.testing.expectEqual(@as(usize, 3), w.b);
    tr.begin(.round);
    for ([_]u8{ 0, 1 }) |l| try std.testing.expect(tr.step(.round, l, 16, .window) == null);
    try std.testing.expectEqual(@as(u64, 2), tr.step(.round, 3, 16, .window).?.n);
}

fn u(v: usize) u32 {
    return @intCast(v);
}

fn launch(f: cuda.Function, s: cuda.Stream, grid: [2]usize, block: usize, shared: u32, args: *cuda.Args) !void {
    try cuda.launch.launch(f, .{ .grid = .{ .x = u(grid[0]), .y = u(grid[1]) }, .block = .{ .x = u(block) }, .shared = shared }, s, args);
}

fn launchPdl(f: cuda.Function, s: cuda.Stream, grid: [2]usize, block: usize, args: *cuda.Args) !void {
    try cuda.launch.launch(f, .{ .grid = .{ .x = u(grid[0]), .y = u(grid[1]) }, .block = .{ .x = u(block) }, .pdl = true }, s, args);
}

/// Which routed path `r` rows take.
pub fn perSlot(t: *const Engine, r: usize) bool {
    return r <= t.slot_rows;
}

/// Whether a call takes the decode-window kernels: switched on, a call its caller runs as a decode window (the shared
/// expert through EXL3's decode path), and no more rows than their scratch.
pub fn useDw(t: *const Engine, window: bool, r: usize) bool {
    const w = t.dw orelse return false;
    return window and r <= w.rows;
}

/// The routed path a call takes (the trace's bucket).
pub fn routedPath(t: *const Engine, window: bool, r: usize) Path {
    if (useDw(t, window, r)) return .window;
    return if (perSlot(t, r)) .slot else .grouped;
}

/// The decode-window kernels' first stage: tf_tfq3d_prep_v2 (this call's ready counters zeroed, the round's (row, slot)
/// pairs grouped by expert into the DwScratch, x bf16 [r, D] (row stride x_stride) rotated into sc.xrot), then gate /
/// up / SwiGLU into sc.act, one launch for each bit width the layer has (3, 4, 5 in that order).
pub fn dwGateUp(t: *const Engine, s: cuda.Stream, lay: Layer, x: u64, x_stride: usize, pick: u64, r: usize, limit: f32) !void {
    const k = t.k.dw orelse return error.Tfq3DwNotLoaded;
    const w = t.dw orelse return error.Tfq3DwNotLoaded;
    const d: usize = lay.dims;
    const i: usize = lay.inter;
    const e: usize = lay.experts;
    if (r == 0 or r > w.rows or r > t.sc.rows) return error.Tfq3RowsOverScratch;
    if (!dwShapeOk(d, i, e)) return error.UnsupportedShape;
    const p = r * routed_slots;
    var a: cuda.Args = .{};
    a.add(x);
    a.add(u(x_stride));
    a.add(t.sc.xrot);
    a.add(u(d));
    a.add(pick);
    for ([_]usize{ r, routed_slots, routed_slots + 1, e, p }) |v| a.add(u(v));
    for ([_]u64{ w.place_expert, w.place_count, w.place_members, w.n_places, w.row_need }) |v| a.add(v);
    // the call's ready counters, zeroed by prep before anything else (a chain cut short leaves nothing for this call)
    a.add(w.ready_gu);
    a.add(u(DwScratch.places(r, e) * (i / 128)));
    a.add(w.ready_dn);
    a.add(u(r * (d / 128)));
    try launchPdl(k.prep, s, .{ 1 + (d / 128 * r + 7) / 8, 1 }, 256, &a);
    if (k.useV8(lay)) return dwRoutedGu(t, s, lay, r, limit, k.v8.?.gu);
    for (2..6) |b| {
        if (lay.bits_hist[b] == 0) continue;
        const f = if (b == 2) (k.gu_b2 orelse return error.Tfq3Dw2BitNotLoaded) else k.gu[b - 3];
        try dwRoutedGu(t, s, lay, r, limit, f);
    }
}

fn dwRoutedGu(t: *const Engine, s: cuda.Stream, lay: Layer, r: usize, limit: f32, f: cuda.Function) !void {
    const w = t.dw.?;
    var a: cuda.Args = .{};
    for ([_]u64{ lay.words, lay.scales, lay.metas, t.tables, t.sc.xrot, w.place_expert, w.place_count, w.place_members, w.n_places }) |v| a.add(v);
    a.add(u(r * routed_slots));
    a.add(u(routed_slots));
    for ([_]u64{ w.raw, t.sc.act, w.ready_gu }) |v| a.add(v);
    a.add(lay.dims);
    a.add(lay.inter);
    a.add(limit);
    a.add(@as(u32, act_mode));
    try launchPdl(f, s, .{ DwScratch.places(r, lay.experts), lay.inter / 16 }, 256, &a);
}

/// The decode-window kernels' second stage, after the shared expert wrote sc.shared: down per bit width into sc.ey
/// fp32 [r, 6, D], each (row, 128 columns) combined by its last arriver into out fp32 [r, D] as `combine` does (a row
/// without a valid pick by the first launch: fma(w_6, shared, 0)). `first_pdl`: the first launch a programmatic
/// dependent of the stream's previous kernel (the shared call or gate / up on the same stream); false after a join
/// from another stream (Side), so it waits for everything before it to complete.
pub fn dwDown(t: *const Engine, s: cuda.Stream, lay: Layer, pick: u64, wts: u64, out: u64, r: usize, first_pdl: bool) !void {
    const k = t.k.dw orelse return error.Tfq3DwNotLoaded;
    const w = t.dw orelse return error.Tfq3DwNotLoaded;
    const d: usize = lay.dims;
    const i: usize = lay.inter;
    const e: usize = lay.experts;
    if (r == 0 or r > w.rows or r > t.sc.rows) return error.Tfq3RowsOverScratch;
    if (!dwShapeOk(d, i, e)) return error.UnsupportedShape;
    if (k.useV8(lay)) return dwDownAll(t, s, lay, pick, wts, out, r, k.v8.?.down, false, first_pdl);
    const p = r * routed_slots;
    const bands = d / 128;
    const use_dn_hist = (lay.down_bits_hist[2] + lay.down_bits_hist[3] + lay.down_bits_hist[4] + lay.down_bits_hist[5]) > 0;
    const hist = if (use_dn_hist) lay.down_bits_hist else lay.bits_hist;
    var first: u32 = 1;
    for (2..6) |b| {
        if (hist[b] == 0) continue;
        const f = if (b == 2) (k.down_b2 orelse return error.Tfq3Dw2BitNotLoaded) else k.down[b - 3];
        var a: cuda.Args = .{};
        for ([_]u64{ lay.words, lay.scales, lay.metas, t.tables, t.sc.act, w.place_expert, w.place_count, w.place_members, w.n_places }) |v| a.add(v);
        a.add(u(p));
        a.add(u(routed_slots));
        a.add(t.sc.ey);
        a.add(u(d));
        a.add(u(i));
        a.add(pick);
        a.add(wts);
        a.add(u(routed_slots + 1));
        a.add(u(e));
        for ([_]u64{ t.sc.shared, out, w.ready_dn }) |v| a.add(v);
        a.add(u(r));
        a.add(w.row_need);
        a.add(first);
        const grid: [2]usize = .{ @max(DwScratch.places(r, e), r), (bands + dw_bands_per_block - 1) / dw_bands_per_block };
        if (first == 1 and !first_pdl) try launch(f, s, grid, dw_down_threads, 0, &a) else try launchPdl(f, s, grid, dw_down_threads, &a);
        first = 0;
    }
    if (first == 1) return error.Tfq3NoWidths; // a layer without experts: nothing would write out
}

/// Rotates x bf16 [r, D] (row stride x_stride) into t.sc.xrot fp16 [r, D], and for r33 direct-fp8 layers
/// also emits E4M3FN xrot_fp8 + float xrot_sc in one fused read.
pub fn fwhtXFor(t: *const Engine, s: cuda.Stream, lay: Layer, x: u64, x_stride: usize, r: usize) !void {
    if (!lay.is_direct_fp8) return fwhtX(t, s, lay.dims, x, x_stride, r);
    const df = t.k.direct_fp8 orelse return error.Tfq3DirectFp8NotLoaded;
    const fsc = t.fp8_sc orelse return error.Tfq3DirectFp8NotLoaded;
    if (r == 0 or r > t.sc.rows or r > fsc.rows) return error.Tfq3RowsOverScratch;
    if (lay.dims % 128 != 0) return error.UnsupportedShape;
    var a: cuda.Args = .{};
    a.add(x);
    a.add(t.sc.xrot);
    a.add(fsc.xrot_fp8);
    a.add(fsc.xrot_sc);
    a.add(lay.dims);
    a.add(u(x_stride));
    try launch(df.fwht_x_fp8, s, .{ lay.dims / 128, r }, 32, 0, &a);
}

/// Rotates x bf16 [r, D] (row stride x_stride) into t.sc.xrot fp16 [r, D].
pub fn fwhtX(t: *const Engine, s: cuda.Stream, dims: usize, x: u64, x_stride: usize, r: usize) !void {
    if (r == 0 or r > t.sc.rows) return error.Tfq3RowsOverScratch;
    if (dims % 128 != 0) return error.UnsupportedShape;
    var a: cuda.Args = .{};
    a.add(x);
    a.add(t.sc.xrot);
    a.add(u(dims));
    a.add(u(x_stride));
    try launch(t.k.fwht_x, s, .{ dims / 128, r }, 32, 0, &a);
}

/// Selects the fastest available grouped gate/up kernel + dynamic smem for `lay`'s routed experts.
fn selectGpGu(k: *const Kernels, lay: Layer) struct { f: cuda.Function, smem: u32, block_m: usize } {
    if (k.gp_gu_v2) |v2| {
        if (lay.routed_bits_hist[3] == lay.experts and lay.experts > 0) {
            if (k.gp_gu_b3) |b3| return .{ .f = b3, .smem = gu_smem_small, .block_m = bm_v2 };
        }
        if (lay.routed_bits_hist[2] == lay.experts and lay.experts > 0) {
            if (k.gp_gu_b2) |b2| return .{ .f = b2, .smem = gu_smem_small, .block_m = bm_v2 };
        }
        return .{ .f = v2, .smem = gu_smem_v2, .block_m = bm_v2 };
    }
    return .{ .f = k.gp_gu, .smem = gu_smem, .block_m = bm };
}

/// Selects the fastest available grouped down kernel + dynamic smem for `lay`'s routed experts.
fn selectGpDown(k: *const Kernels, lay: Layer) struct { f: cuda.Function, acc: ?cuda.Function = null, smem: u32, block_m: usize } {
    if (k.gp_down_v2) |v2| {
        if (lay.routed_down_bits_hist[3] == lay.experts and lay.experts > 0) {
            if (k.gp_down_b3) |b3| return .{ .f = b3, .acc = if (k.acc) |x| x.b3 else null, .smem = down_smem_small, .block_m = bm_v2 };
        }
        if (lay.routed_down_bits_hist[2] == lay.experts and lay.experts > 0) {
            if (k.gp_down_b2) |b2| return .{ .f = b2, .acc = if (k.acc) |x| x.b2 else null, .smem = down_smem_small, .block_m = bm_v2 };
        }
        return .{ .f = v2, .acc = if (k.acc) |x| x.v2 else null, .smem = down_smem_v2, .block_m = bm_v2 };
    }
    return .{ .f = k.gp_down, .smem = down_smem, .block_m = bm };
}

// The v4 image adds a 48-row tile for chunks averaging at most 48 pairs per
// expert. Both projections must support the tile. Scratch already reserves bm=48.
fn useM48(lay: Layer, pairs: usize) bool {
    return lay.experts > 0 and pairs <= @as(usize, lay.experts) * bm and
        lay.routed_bits_hist[2] + lay.routed_bits_hist[3] == lay.experts and
        lay.routed_down_bits_hist[2] + lay.routed_down_bits_hist[3] == lay.experts;
}

const EyFormat = enum { fp32, bf16, int8 };

// The existing FP32 ey arena has four bytes per value. Compact ey occupies
// one byte per value, then one aligned f32 scale per 128 adjacent columns.
fn eyScales(t: *const Engine, rows: usize, dims: usize) u64 {
    return t.sc.ey + rows * routed_slots * dims;
}

const Direct = struct { kernel: cuda.Function, wts: u64, out: u64 };

fn hasM48(t: *const Engine, lay: Layer, r: usize) bool {
    return t.k.gp_gu_m48 != null and t.k.gp_down_m48 != null and useM48(lay, r * routed_slots);
}

fn directDown(t: *const Engine, lay: Layer, r: usize, wts: u64, out: u64) ?Direct {
    if (lay.is_direct_fp8) {
        if (!t.pf_acc or r < shared_fast_min_rows or perSlot(t, r)) return null;
        const df = t.k.direct_fp8 orelse return null;
        if (df.int8 != null) return null;
        const k = df.gp_down_8k_acc orelse return null;
        if (df.add_shared == null) return null;
        return .{ .kernel = k, .wts = wts, .out = out };
    }
    const acc = t.k.acc orelse return null;
    if (!t.pf_acc or r < shared_fast_min_rows or perSlot(t, r)) return null;
    const kernel = if (hasM48(t, lay, r)) acc.m48 else if (t.k.gp_gu_v2 != null) selectGpDown(t.k, lay).acc else null;
    return .{ .kernel = kernel orelse return null, .wts = wts, .out = out };
}

/// The routed slots 0..5 of `r` rows into t.sc.ey, assuming t.sc.xrot already holds FWHT(x).
pub fn routedNoFwht(t: *const Engine, s: cuda.Stream, lay: Layer, pick: u64, r: usize, limit: f32) !void {
    return routedGrouped(t, s, lay, pick, r, limit, null, .fp32, null);
}

fn routedGrouped(t: *const Engine, s: cuda.Stream, lay: Layer, pick: u64, r: usize, limit: f32, direct: ?Direct, ey: EyFormat, timing: ?*PrefillTiming) !void {
    const d: usize = lay.dims;
    const i: usize = lay.inter;
    const e: usize = lay.experts;
    const sl = routed_slots + 1;
    if (r == 0 or r > t.sc.rows) return error.Tfq3RowsOverScratch;
    if (d % 128 != 0 or i % 128 != 0) return error.UnsupportedShape;
    if (lay.is_direct_fp8) {
        const df = t.k.direct_fp8 orelse return error.Tfq3DirectFp8NotLoaded;
        const fsc = t.fp8_sc orelse return error.Tfq3DirectFp8NotLoaded;
        if (r > fsc.rows) return error.Tfq3RowsOverScratch;
        if (t.fp8_tables == 0) return error.Tfq3DirectFp8NotLoaded;
        var fa: cuda.Args = .{};
        if (perSlot(t, r)) {
            for ([_]u64{ lay.words, lay.scales, lay.metas, t.fp8_tables, fsc.xrot_fp8, fsc.xrot_sc, pick, fsc.act_fp8, fsc.act_sc }) |v| fa.add(v);
            for ([_]usize{ d, i, e, routed_slots, sl }) |v| fa.add(u(v));
            fa.add(limit);
            fa.add(@as(u32, act_mode));
            try launch(df.slot_gu, s, .{ i / 128, r * routed_slots }, 256, direct_fp8_slot_smem, &fa);
            fa = .{};
            for ([_]u64{ lay.words, lay.scales, lay.metas, t.fp8_tables, fsc.act_fp8, fsc.act_sc, pick, t.sc.ey }) |v| fa.add(v);
            for ([_]usize{ d, i, e, routed_slots, sl, routed_slots }) |v| fa.add(u(v));
            try launch(df.slot_down, s, .{ d / 128, r * routed_slots }, 256, direct_fp8_slot_smem, &fa);
            return;
        }
        if (e > 1024 or d % 256 != 0) return error.UnsupportedShape;
        const mt_fp8 = maxTilesFor(r * routed_slots, e, bm_v2);
        fa.add(pick);
        for ([_]usize{ r, routed_slots, sl, e, bm_v2 }) |v| fa.add(u(v));
        for ([_]u64{ t.sc.pair_src, t.sc.expert_off, t.sc.tiles, t.sc.n_tiles }) |v| fa.add(v);
        if (timing) |pt| try pt.mark(.route_start, s);
        try launch(t.k.group, s, .{ 1, 1 }, 1024, 0, &fa);
        if (timing) |pt| try pt.mark(.route_end, s);
        fa = .{};
        for ([_]u64{ lay.words, lay.scales, lay.metas, t.fp8_tables, fsc.xrot_fp8, fsc.xrot_sc, t.sc.pair_src, t.sc.tiles, t.sc.n_tiles, fsc.act_fp8, fsc.act_sc }) |v| fa.add(v);
        for ([_]usize{ d, i, routed_slots }) |v| fa.add(u(v));
        fa.add(limit);
        fa.add(@as(u32, act_mode));
        try launch(df.gp_gu_8k, s, .{ i / 128, mt_fp8 }, 512, direct_fp8_gp_smem, &fa);
        if (timing) |pt| try pt.mark(.gu_end, s);
        if (direct) |to| {
            try s.d.check(s.d.api.cuMemsetD8Async(to.out, 0, r * lay.dims * 4, s.handle), "zero direct-fp8 grouped down output");
            fa = .{};
            for ([_]u64{ lay.words, lay.scales, lay.metas, t.fp8_tables, fsc.act_fp8, fsc.act_sc, t.sc.pair_src, t.sc.tiles, t.sc.n_tiles, to.out }) |v| fa.add(v);
            for ([_]usize{ d, i, routed_slots }) |v| fa.add(u(v));
            fa.add(to.wts);
            try launch(to.kernel, s, .{ d / 256, mt_fp8 }, 512, direct_fp8_gp_smem, &fa);
            return;
        }
        fa = .{};
        for ([_]u64{ lay.words, lay.scales, lay.metas, t.fp8_tables, fsc.act_fp8, fsc.act_sc, t.sc.pair_src, t.sc.tiles, t.sc.n_tiles, t.sc.ey }) |v| fa.add(v);
        for ([_]usize{ d, i, routed_slots }) |v| fa.add(u(v));
        const down_k = switch (ey) {
            .fp32 => df.gp_down_8k,
            .bf16 => df.gp_down_8k_bf16.?,
            .int8 => blk: {
                fa.add(eyScales(t, r, d));
                break :blk df.int8.?.down;
            },
        };
        try launch(down_k, s, .{ d / 256, mt_fp8 }, 512, direct_fp8_gp_smem, &fa);
        return;
    }
    var a: cuda.Args = .{};
    if (perSlot(t, r)) {
        for ([_]u64{ lay.words, lay.scales, lay.metas, t.tables, t.sc.xrot, pick, t.sc.act }) |v| a.add(v);
        for ([_]usize{ d, i, e, routed_slots, sl }) |v| a.add(u(v));
        a.add(limit);
        a.add(@as(u32, act_mode));
        try launch(t.k.gu, s, .{ i / 128, r * routed_slots }, 256, 0, &a);
        a = .{};
        for ([_]u64{ lay.words, lay.scales, lay.metas, t.tables, t.sc.act, pick, t.sc.ey }) |v| a.add(v);
        for ([_]usize{ d, i, e, routed_slots, sl, routed_slots, 1 }) |v| a.add(u(v));
        try launch(t.k.down, s, .{ d / 128, r * routed_slots }, 256, 0, &a);
        return;
    }
    if (direct) |to| try s.d.check(s.d.api.cuMemsetD8Async(to.out, 0, r * lay.dims * 4, s.handle), "zero grouped down output");
    if (e > 1024) return error.UnsupportedShape; // tf_tfq3g_group's one block
    const gu_sel = selectGpGu(t.k, lay);
    const dn_sel = selectGpDown(t.k, lay);
    const m48 = hasM48(t, lay, r);
    const v2 = !m48 and gu_sel.block_m == bm_v2 and dn_sel.block_m == bm_v2;
    const use_bm: usize = if (v2) bm_v2 else bm;
    // BM48 and BM64 share the same expert-major tile ABI. Each tile carries its live row count.
    const reuse_tiles = (m48 or v2) and r >= shared_fast_min_rows;
    const lane_lut = if (reuse_tiles) t.k.r2 orelse t.k.lane_lut else null;
    const small_gu = lay.routed_bits_hist[2] + lay.routed_bits_hist[3] == e;
    const small_down = lay.routed_down_bits_hist[2] + lay.routed_down_bits_hist[3] == e;
    const gu_reuse = if (lane_lut) |lut| lut.gu else if (reuse_tiles and small_gu) t.k.gp_gu_reuse else null;
    const can_pair_down = reuse_tiles and direct == null and d % 256 == 0;
    const dn_reuse = if (!can_pair_down) null else if (lane_lut) |lut| lut.down else if (small_down) t.k.gp_down_reuse else null;
    const gu_f = gu_reuse orelse (if (m48) t.k.gp_gu_m48.? else if (v2) gu_sel.f else t.k.gp_gu);
    const dn_f = if (m48) t.k.gp_down_m48.? else if (v2) dn_sel.f else t.k.gp_down;
    // Two 48 x 64 fp16 stages plus 1536 B of tables, and 48 x 128 bf16 for gate.
    const dn_sm = if (m48) 13824 else if (v2) dn_sel.smem else down_smem;
    const paired_smem: u32 = if (lane_lut != null) lane_lut_smem else 2 * 16 * 128 * @sizeOf(f32) + 1536; // two epilogue slabs plus the 2/3-bit tables
    const gu_sm = if (gu_reuse != null) paired_smem else if (m48) 26112 else if (v2) gu_sel.smem else gu_smem;
    const mt = maxTilesFor(r * routed_slots, e, use_bm);
    a.add(pick);
    for ([_]usize{ r, routed_slots, sl, e, use_bm }) |v| a.add(u(v));
    for ([_]u64{ t.sc.pair_src, t.sc.expert_off, t.sc.tiles, t.sc.n_tiles }) |v| a.add(v);
    if (timing) |pt| try pt.mark(.route_start, s);
    try launch(t.k.group, s, .{ 1, 1 }, 1024, 0, &a);
    if (timing) |pt| try pt.mark(.route_end, s);
    a = .{};
    for ([_]u64{ lay.words, lay.scales, lay.metas, t.tables, t.sc.xrot, t.sc.pair_src, t.sc.tiles, t.sc.n_tiles, t.sc.act }) |v| a.add(v);
    for ([_]usize{ d, i, routed_slots }) |v| a.add(u(v));
    a.add(limit);
    a.add(@as(u32, act_mode));
    try launch(gu_f, s, .{ i / 128, mt }, if (gu_reuse != null) 512 else 256, gu_sm, &a);
    if (timing) |pt| try pt.mark(.gu_end, s);
    a = .{};
    for ([_]u64{ lay.words, lay.scales, lay.metas, t.tables, t.sc.act, t.sc.pair_src, t.sc.tiles, t.sc.n_tiles }) |v| a.add(v);
    a.add(if (direct) |to| to.out else t.sc.ey);
    for ([_]usize{ d, i, routed_slots }) |v| a.add(u(v));
    if (direct) |to| {
        a.add(to.wts);
        return launch(to.kernel, s, .{ d / 128, mt }, 256, dn_sm, &a);
    }
    if (dn_reuse) |f| return launch(f, s, .{ d / 256, mt }, 512, paired_smem, &a);
    a.add(u(routed_slots));
    a.add(u(1));
    try launch(dn_f, s, .{ d / 128, mt }, 256, dn_sm, &a);
}

/// The routed slots 0..5 of `r` rows into t.sc.ey: x bf16 [r, D] (row stride x_stride), pick int32 [r, 7].
pub fn routed(t: *const Engine, s: cuda.Stream, lay: Layer, x: u64, x_stride: usize, pick: u64, r: usize, limit: f32) !void {
    try fwhtXFor(t, s, lay, x, x_stride, r);
    try routedNoFwht(t, s, lay, pick, r, limit);
}

/// out fp32 [r, D] = sum over q < 6 of w_q * ey_q, then + w_6 * shared, as fma's from 0 in that order.
pub fn combine(t: *const Engine, s: cuda.Stream, d: usize, experts: usize, pick: u64, wts: u64, out: u64, r: usize) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ t.sc.ey, t.sc.shared, wts, pick, out }) |v| a.add(v);
    for ([_]usize{ d, routed_slots, routed_slots + 1, experts }) |v| a.add(u(v));
    try launch(t.k.combine, s, .{ (d + 255) / 256, r }, 256, 0, &a);
}

/// The shared expert alone through production's EXL3 decode window: one slot, pick 0, weight 1 (sc: the chunk's
/// decode scratch, its buffers sized for 7 slots, so one slot fits).
pub fn sharedDecode(t: *const Engine, ex: *const exl3_experts.Kernels, s: cuda.Stream, group: weights.Experts, sc: exl3_experts.DecodeScratch, x: u64, x_stride: usize, r: usize, limit: f32) !void {
    if (group.count != 1) return error.NotASharedGroup;
    var one = sc;
    one.slots = 1;
    try exl3_experts.decode(ex, s, group, one, x, x_stride, t.sc.pick1, t.sc.wts1, t.sc.shared, r, limit);
}

/// The same through production's prompt path (r >= 64 rows).
pub fn sharedPrompt(t: *const Engine, ex: *const exl3_experts.Kernels, s: cuda.Stream, group: weights.Experts, sc: exl3_experts.Scratch, x: u64, x_stride: usize, r: usize, limit: f32) !void {
    if (group.count != 1) return error.NotASharedGroup;
    var one = sc;
    one.slots = 1;
    try exl3_experts.prompt(ex, s, group, one, x, x_stride, t.sc.pick1, t.sc.wts1, t.sc.shared, r, limit);
}

/// Fused 3-PDL decode-window path (round 22): prep_v3, gu_fused, down_k1_fused. Runs routed slots 0..5 AND the
/// 4/5-bit TFQ3 shared expert (slot 6 at expert index `lay.experts`) on one stream with zero side stream, zero
/// `s.wait`, and unconditional PDL (`first_pdl = true`).
pub fn dwFused(t: *const Engine, s: cuda.Stream, lay: Layer, x: u64, x_stride: usize, pick: u64, wts: u64, out: u64, r: usize, limit: f32) !void {
    return dwFusedImpl(false, t, s, lay, x, x_stride, pick, wts, out, r, limit, undefined, 0);
}

/// True when an r33 Direct-E4M3-LUT layer can run the 3-PDL fused decode-window path.
pub fn canUseDwFusedFp8(t: *const Engine, lay: Layer, window: bool, rows: usize) bool {
    if (!lay.is_direct_fp8 or !lay.has_fused_shared or !useDw(t, window, rows) or !t.dw.?.fused_shared) return false;
    if (t.fp8_tables == 0) return false;
    const fsc = t.fp8_sc orelse return false;
    if (!fsc.fused_shared or rows > fsc.rows) return false;
    const df = t.k.direct_fp8 orelse return false;
    return df.dw_prep_v3 != null and df.dw_gu_fused != null and df.dw_down_fused != null;
}

/// Older TFQ3 images, routed-only scratch and windows outside capacity use the regular adapted path.
pub fn canUseDwFusedAdapted(t: *const Engine, lay: Layer, window: bool, rows: usize) bool {
    if (lay.is_direct_fp8) {
        return canUseDwFusedFp8(t, lay, window, rows) and t.k.direct_fp8.?.dw_gu_fused_adapted != null;
    }
    if (!lay.has_fused_shared or !useDw(t, window, rows) or !t.dw.?.fused_shared) return false;
    const k = t.k.dw orelse return false;
    return k.prep_v3 != null and k.gu_fused_adapted != null and k.down_fused != null;
}

/// scratch is 3 * r * inter BF16s from the caller's dead attention workspace.
/// The router supplies a unit shared-slot weight. The final FP32 LoRA add thus
/// has the same coefficient as the base shared output in down_fused's combine.
pub fn dwFusedAdapted(t: *const Engine, s: cuda.Stream, lay: Layer, l: SharedLora, scratch: u64, pick: u64, wts: u64, out: u64, r: usize, limit: f32) !void {
    if (l.ad.is_zero) return dwFused(t, s, lay, l.x, lay.dims, pick, wts, out, r, limit);
    return dwFusedImpl(true, t, s, lay, l.x, lay.dims, pick, wts, out, r, limit, l, scratch);
}

fn dwFusedFp8Impl(comptime adapted: bool, t: *const Engine, s: cuda.Stream, lay: Layer, x: u64, x_stride: usize, pick: u64, wts: u64, out: u64, r: usize, limit: f32, l: SharedLora, scratch: u64) !void {
    const df = t.k.direct_fp8 orelse return error.Tfq3DirectFp8NotLoaded;
    const fsc = t.fp8_sc orelse return error.Tfq3DirectFp8NotLoaded;
    if (t.fp8_tables == 0 or !fsc.fused_shared) return error.Tfq3DirectFp8NotLoaded;
    const prep_v3 = df.dw_prep_v3 orelse return error.Tfq3DwFusedNotLoaded;
    const gu_fused = (if (adapted) df.dw_gu_fused_adapted else df.dw_gu_fused) orelse return error.Tfq3DwFusedNotLoaded;
    const down_fused = df.dw_down_fused orelse return error.Tfq3DwFusedNotLoaded;
    const w = t.dw orelse return error.Tfq3DwNotLoaded;
    if (!w.fused_shared) return error.Tfq3DwScratchNotFused;
    const d: usize = lay.dims;
    const i: usize = lay.inter;
    const e: usize = lay.experts;
    if (r == 0 or r > w.rows or r > t.sc.rows or r > fsc.rows) return error.Tfq3RowsOverScratch;
    if (!dwShapeOk(d, i, e + 1)) return error.UnsupportedShape;
    const slot_stride = routed_slots + 1;
    const p = r * slot_stride;
    const u_max = DwScratch.placesFor(r, e, true);
    const bands = d / 128;

    const shared_act = scratch + 4 * r * i;
    if (adapted) {
        if (lay.inter != l.layer.get(.shexp_w1).n or lay.dims != l.layer.get(.shexp_w1).k) return error.UnsupportedShape;
        try l.gateUpDelta(s, r, scratch);
    }

    var a: cuda.Args = .{};
    a.add(x);
    a.add(u(x_stride));
    for ([_]u64{ t.sc.xrot, fsc.xrot_fp8, fsc.xrot_sc }) |v| a.add(v);
    a.add(u(d));
    a.add(pick);
    for ([_]usize{ r, routed_slots, slot_stride, e, 1, p }) |v| a.add(u(v));
    for ([_]u64{ w.place_expert, w.place_count, w.place_members, w.n_places, w.row_need }) |v| a.add(v);
    a.add(w.ready_gu);
    a.add(u(u_max * (i / 128)));
    a.add(w.ready_dn);
    a.add(u(r * bands));
    try launchPdl(prep_v3, s, .{ 1 + (bands * r + 7) / 8, 1 }, 256, &a);

    a = .{};
    for ([_]u64{ lay.words, lay.scales, lay.metas, t.tables, t.fp8_tables, t.sc.xrot, fsc.xrot_fp8, fsc.xrot_sc, w.place_expert, w.place_count, w.place_members, w.n_places }) |v| a.add(v);
    for ([_]usize{ p, slot_stride, e }) |v| a.add(u(v));
    for ([_]u64{ w.raw, t.sc.act, fsc.act_fp8, fsc.act_sc, w.ready_gu }) |v| a.add(v);
    a.add(u(d));
    a.add(u(i));
    a.add(limit);
    a.add(@as(u32, act_mode));
    if (adapted) {
        a.add(scratch);
        a.add(shared_act);
    }
    try launchPdl(gu_fused, s, .{ u_max, i / 16 }, 256, &a);

    a = .{};
    for ([_]u64{ lay.words, lay.scales, lay.metas, t.tables, t.fp8_tables, t.sc.act, fsc.act_fp8, fsc.act_sc, w.place_expert, w.place_count, w.place_members, w.n_places }) |v| a.add(v);
    a.add(u(p));
    a.add(u(routed_slots));
    a.add(u(slot_stride));
    a.add(@as(u32, 1));
    a.add(t.sc.ey);
    a.add(lay.dims);
    a.add(lay.inter);
    a.add(pick);
    a.add(wts);
    a.add(u(routed_slots + 1));
    a.add(lay.experts);
    for ([_]u64{ t.sc.shared, out, w.ready_dn }) |v| a.add(v);
    a.add(u(r));
    a.add(w.row_need);
    a.add(@as(u32, 1));
    try launchPdl(down_fused, s, .{ @max(u_max, r), (bands + dw_bands_per_block - 1) / dw_bands_per_block }, dw_down_threads, &a);
    if (adapted) try l.down(s, r, shared_act, out);
}

fn dwFusedImpl(comptime adapted: bool, t: *const Engine, s: cuda.Stream, lay: Layer, x: u64, x_stride: usize, pick: u64, wts: u64, out: u64, r: usize, limit: f32, l: SharedLora, scratch: u64) !void {
    if (lay.is_direct_fp8) return dwFusedFp8Impl(adapted, t, s, lay, x, x_stride, pick, wts, out, r, limit, l, scratch);
    const k = t.k.dw orelse return error.Tfq3DwNotLoaded;
    const prep_v3 = k.prep_v3 orelse return error.Tfq3DwFusedNotLoaded;
    const gu_fused = if (k.useV8(lay))
        (if (adapted) k.v8.?.gu_adapted else k.v8.?.gu)
    else
        (if (adapted) k.gu_fused_adapted else k.gu_fused) orelse return error.Tfq3DwFusedNotLoaded;
    const down_fused = (if (k.useV8(lay)) k.v8.?.down else k.down_fused) orelse return error.Tfq3DwFusedNotLoaded;
    const w = t.dw orelse return error.Tfq3DwNotLoaded;
    if (!w.fused_shared) return error.Tfq3DwScratchNotFused;
    const d: usize = lay.dims;
    const i: usize = lay.inter;
    const e: usize = lay.experts;
    if (r == 0 or r > w.rows or r > t.sc.rows) return error.Tfq3RowsOverScratch;
    if (!dwShapeOk(d, i, e + 1)) return error.UnsupportedShape;
    const slot_stride = routed_slots + 1;
    const p = r * slot_stride;
    const u_max = DwScratch.placesFor(r, e, true);
    const bands = d / 128;

    const shared_act = scratch + 4 * r * i;
    if (adapted) {
        if (lay.inter != l.layer.get(.shexp_w1).n or lay.dims != l.layer.get(.shexp_w1).k) return error.UnsupportedShape;
        try l.gateUpDelta(s, r, scratch);
    }

    var a: cuda.Args = .{};
    a.add(x);
    a.add(u(x_stride));
    a.add(t.sc.xrot);
    a.add(u(d));
    a.add(pick);
    for ([_]usize{ r, routed_slots, slot_stride, e, 1, p }) |v| a.add(u(v));
    for ([_]u64{ w.place_expert, w.place_count, w.place_members, w.n_places, w.row_need }) |v| a.add(v);
    a.add(w.ready_gu);
    a.add(u(u_max * (i / 128)));
    a.add(w.ready_dn);
    a.add(u(r * bands));
    try launchPdl(prep_v3, s, .{ 1 + (bands * r + 7) / 8, 1 }, 256, &a);

    a = .{};
    for ([_]u64{ lay.words, lay.scales, lay.metas, t.tables, t.sc.xrot, w.place_expert, w.place_count, w.place_members, w.n_places }) |v| a.add(v);
    a.add(u(p));
    a.add(u(slot_stride));
    for ([_]u64{ w.raw, t.sc.act, w.ready_gu }) |v| a.add(v);
    a.add(u(d));
    a.add(u(i));
    a.add(limit);
    a.add(@as(u32, act_mode));
    if (adapted) {
        a.add(u(e));
        a.add(scratch);
        a.add(shared_act);
    }
    try launchPdl(gu_fused, s, .{ u_max, i / 16 }, 256, &a);

    try dwFusedDown(t, s, lay, pick, wts, out, r, down_fused);
    if (adapted) try l.down(s, r, shared_act, out);
}

fn dwFusedDown(t: *const Engine, s: cuda.Stream, lay: Layer, pick: u64, wts: u64, out: u64, r: usize, down_fused: cuda.Function) !void {
    return dwDownAll(t, s, lay, pick, wts, out, r, down_fused, true, true);
}

fn dwDownAll(t: *const Engine, s: cuda.Stream, lay: Layer, pick: u64, wts: u64, out: u64, r: usize, f: cuda.Function, fused: bool, pdl: bool) !void {
    const w = t.dw.?;
    const slot_stride = routed_slots + @as(usize, @intFromBool(fused));
    const bands = lay.dims / 128;
    const u_max = DwScratch.placesFor(r, lay.experts, fused);
    var a: cuda.Args = .{};
    for ([_]u64{ lay.words, lay.scales, lay.metas, t.tables, t.sc.act, w.place_expert, w.place_count, w.place_members, w.n_places }) |v| a.add(v);
    a.add(u(r * slot_stride));
    a.add(u(routed_slots));
    a.add(u(slot_stride));
    a.add(@as(u32, @intFromBool(fused)));
    a.add(t.sc.ey);
    a.add(lay.dims);
    a.add(lay.inter);
    a.add(pick);
    a.add(wts);
    a.add(u(routed_slots + 1));
    a.add(lay.experts);
    for ([_]u64{ t.sc.shared, out, w.ready_dn }) |v| a.add(v);
    a.add(u(r));
    a.add(w.row_need);
    a.add(@as(u32, 1));
    const grid: [2]usize = .{ @max(u_max, r), (bands + dw_bands_per_block - 1) / dw_bands_per_block };
    if (pdl) try launchPdl(f, s, grid, dw_down_threads, &a) else try launch(f, s, grid, dw_down_threads, 0, &a);
}

/// Scratch bytes needed inside `t.sc.ey` for Opt 2 dense shared expert (W_f16 [2*I, D] fp16 + 4KB-aligned C_buf fp32).
pub fn sharedFastScratchBytes(r: usize, d: usize, i: usize) struct { c_off: usize, total: usize } {
    const w_bytes = 2 * i * d * 2;
    const c_off = (w_bytes + 4095) & ~@as(usize, 4095);
    const c_bytes = r * @max(2 * i, d) * 4;
    return .{ .c_off = c_off, .total = c_off + c_bytes };
}

/// True when r23 Opt 2 fast dense shared path (`dequant_f16` + `cublasGemmEx` + fused epilogues) can safely borrow `t.sc.ey`.
pub fn canUseSharedFast(t: *const Engine, lay: Layer, r: usize) bool {
    if (!lay.has_fused_shared or r < shared_fast_min_rows) return false;
    if (t.blas == null or t.k.dequant_f16 == null or t.k.shared_glu_fwht == null or t.k.shared_down_fwht == null) return false;
    const d: usize = lay.dims;
    const i: usize = lay.inter;
    if (d % 128 != 0 or i % 128 != 0) return false;
    const need = sharedFastScratchBytes(r, d, i).total;
    const ey_cap = 4 * t.sc.rows * routed_slots * d;
    return ey_cap >= need;
}

/// Opt 2 fast dense shared expert (`r >= 128`, reusing `t.sc.xrot` and borrowing `t.sc.ey` BEFORE `routedNoFwht` writes it).
pub fn sharedTfq3Fast(t: *const Engine, s: cuda.Stream, lay: Layer, r: usize, limit: f32) !void {
    return sharedDense(false, t, s, lay, r, limit, undefined);
}

/// Minimum row count for prefill side-stream overlap inside `prefillMoeImpl`.
pub fn sideOverlapMinRows(t: *const Engine) usize {
    return if (t.pf_shared_overlap) shared_overlap_min_rows else shared_fast_min_rows;
}

/// True when `preforkSharedGateUp` can safely pre-dequantize the shared expert's gate|up weights into `p.dense`
/// (`ch.ga`, dead after `ffnMixes`) on the high-priority side stream before router + FWHT run on `s`.
/// Guarantees `prefillMoeImpl` will take `on_side == true` with `borrow_ey == false` and consume `p.dense`.
pub fn canPreforkSharedGateUp(t: *const Engine, lay: Layer, adapted: bool, window: bool, r: usize) bool {
    if (!t.pf_shared_overlap or !t.pf_acc or !lay.has_fused_shared) return false;
    if (t.k.dequant_f16 == null or t.k.shared_glu_fwht == null or t.k.shared_down_fwht == null) return false;
    if (r == 0 or r > t.sc.rows or perSlot(t, r) or lay.dims % 128 != 0 or lay.inter % 128 != 0) return false;
    const p = t.prefill_side orelse return false;
    if (p.side.pre_fork == null) return false;
    if (adapted) {
        if (canUseDwFusedAdapted(t, lay, window, r)) return false;
        if (r < shared_overlap_min_rows) return false;
    } else {
        if (window or !canUseSharedFast(t, lay, r)) return false;
        if (lay.is_direct_fp8 and canUseDwFusedFp8(t, lay, window, r)) return false;
        if (!lay.is_direct_fp8 and useDw(t, window, r)) return false;
    }
    if (directDown(t, lay, r, 0, 0) != null) return false;
    return p.fits(adapted, r, lay.dims, lay.inter);
}

/// TF_DS_TFQ3_PF_SHARED_OVERLAP=1: launch `tf_tfq3_dequant_f16` for the shared expert's gate|up weights into `p.dense`
/// on `sd.s` right after `ffnMixes` finishes reading `ch.ga`, before router + `fwhtXFor` execute on `s`.
/// Does not touch `blas_ws`, `x`, `xrot`, or `act`. Returns true iff dequant was queued on `sd.s`.
pub fn preforkSharedGateUp(t: *const Engine, s: cuda.Stream, lay: Layer, adapted: bool, window: bool, r: usize) !bool {
    if (!canPreforkSharedGateUp(t, lay, adapted, window, r)) return false;
    const p = t.prefill_side.?;
    const sd = p.side;
    const pre_fork = sd.pre_fork.?;
    const dq = t.k.dequant_f16.?;
    try pre_fork.record(s);
    try sd.s.wait(pre_fork);
    errdefer sd.s.synchronize() catch {};
    var a: cuda.Args = .{};
    for ([_]u64{ lay.words, lay.scales, lay.metas, t.tables }) |v| a.add(v);
    a.add(lay.experts);
    a.add(@as(u32, 0));
    a.add(p.dense);
    a.add(u(lay.dims));
    a.add(u(lay.inter));
    try launch(dq, sd.s, .{ 2 * @as(usize, lay.inter) / 128, 4 }, 256, 0, &a);
    return true;
}

/// Best-effort side-stream drain if an error occurs between `preforkSharedGateUp` and `prefillMoeImpl`.
pub fn syncPrefillSide(t: *const Engine) void {
    if (t.prefill_side) |p| p.side.s.synchronize() catch {};
}

/// Run shared expert 384 while ey still holds temporary dense weight and GEMM buffers.
/// The six routed slots subsequently reuse ey, consuming the original rotated x.
pub fn adaptedMoe(t: *const Engine, s: cuda.Stream, lay: Layer, l: SharedLora, x: u64, pick: u64, wts: u64, out: u64, r: usize, limit: f32) !void {
    return prefillMoe(true, t, s, lay, l, x, lay.dims, pick, wts, out, r, limit);
}

/// Same as `adaptedMoe`, consuming a shared gate|up weight dequant already queued on `prefill_side` when `preforked_gu` is true.
pub fn adaptedMoePreforked(t: *const Engine, s: cuda.Stream, lay: Layer, l: SharedLora, x: u64, pick: u64, wts: u64, out: u64, r: usize, limit: f32, preforked_gu: bool) !void {
    _ = try prefillMoeImpl(true, t, s, lay, l, x, lay.dims, pick, wts, out, r, limit, .f32, preforked_gu);
}

// Eager, opt-in GPU timestamps. Both streams enqueue their work before the
// final event is synchronized. Side-stream time overlaps the routed stages.
const PrefillTiming = struct {
    const Cut = enum { start, rotated, shared_start, shared_end, route_start, route_end, gu_end, down_end, joined, end };
    events: [@typeInfo(Cut).@"enum".field_names.len]cuda.Event,

    fn init(d: *const cuda.Driver) !PrefillTiming {
        var pt: PrefillTiming = undefined;
        var count: usize = 0;
        errdefer for (pt.events[0..count]) |*ev| ev.deinit();
        for (&pt.events) |*ev| {
            ev.* = try cuda.Event.init(d, true);
            count += 1;
        }
        return pt;
    }

    fn deinit(pt: *PrefillTiming) void {
        for (&pt.events) |*ev| ev.deinit();
    }

    fn mark(pt: *PrefillTiming, cut: Cut, s: cuda.Stream) !void {
        try pt.events[@backingInt(cut)].record(s);
    }

    fn ms(pt: *PrefillTiming, from: Cut, to: Cut) !f32 {
        return cuda.Event.elapsedMs(pt.events[@backingInt(from)], pt.events[@backingInt(to)]);
    }

    fn report(pt: *PrefillTiming, layer: usize, rows: usize, side: bool) !void {
        try pt.events[@backingInt(Cut.end)].synchronize();
        std.log.info("tfq3 prefill layer={d} rows={d} side={} ms fwht={d:.3} m_rt={d:.3} m_gu={d:.3} m_x={d:.3} shared={d:.3} join={d:.3} combine={d:.3} total={d:.3}", .{
            layer,
            rows,
            side,
            try pt.ms(.start, .rotated),
            try pt.ms(.route_start, .route_end),
            try pt.ms(.route_end, .gu_end),
            try pt.ms(.gu_end, .down_end),
            try pt.ms(.shared_start, .shared_end),
            try pt.ms(.down_end, .joined),
            try pt.ms(.joined, .end),
            try pt.ms(.start, .end),
        });
    }
};

fn prefillMoe(comptime adapted: bool, t: *const Engine, s: cuda.Stream, lay: Layer, l: SharedLora, x: u64, stride: usize, pick: u64, wts: u64, out: u64, r: usize, limit: f32) !void {
    _ = try prefillMoeImpl(adapted, t, s, lay, l, x, stride, pick, wts, out, r, limit, .f32, false);
}

fn prefillMoeImpl(comptime adapted: bool, t: *const Engine, s: cuda.Stream, lay: Layer, l: SharedLora, x: u64, stride: usize, pick: u64, wts: u64, out: u64, r: usize, limit: f32, want_out: mhc.GatherFormat, preforked_gu: bool) !mhc.GatherFormat {
    var profile: ?PrefillTiming = if (t.k.pf_timing and !perSlot(t, r) and try cuda.graph.captureStatus(s) == .none)
        try PrefillTiming.init(s.d)
    else
        null;
    const timing = if (profile) |*pt| pt else null;
    defer if (timing) |pt| pt.deinit();
    if (timing) |pt| try pt.mark(.start, s);
    try fwhtXFor(t, s, lay, x, stride, r);
    if (timing) |pt| try pt.mark(.rotated, s);
    const direct = directDown(t, lay, r, wts, out);
    var join_raw: ?u64 = null;
    const on_side = side: {
        if (t.pf_acc) if (t.prefill_side) |p| {
            const sd = p.side;
            // A direct down leaves all of ey free, including space for the shared
            // activation after the GEMM result. Ordered down needs its own ey.
            const sc_need = sharedFastScratchBytes(r, lay.dims, lay.inter);
            const dense_bytes = sc_need.total;
            const ey_bytes = t.sc.rows * routed_slots * lay.dims * 4;
            const need_act = r * lay.inter * @as(usize, if (adapted) 8 else 2);
            const borrow_ey = direct != null and dense_bytes + need_act <= ey_bytes;
            if (r >= sideOverlapMinRows(t) and (borrow_ey or p.fits(adapted, r, lay.dims, lay.inter))) {
                const raw_join = !adapted and !borrow_ey and direct == null and t.k.shared_combine != null and lay.dims % 1024 == 0;
                const skip_dequant_gu = preforked_gu and !borrow_ey;
                try sd.fork.record(s);
                try sd.s.wait(sd.fork);
                errdefer sd.s.synchronize() catch {};
                if (timing) |pt| try pt.mark(.shared_start, sd.s);
                try sharedDenseBuffers(adapted, raw_join, skip_dequant_gu, t, sd.s, lay, r, limit, l, p.blas, if (borrow_ey) t.sc.ey else p.dense, if (borrow_ey) t.sc.ey + dense_bytes else p.act);
                if (timing) |pt| try pt.mark(.shared_end, sd.s);
                try sd.join.record(sd.s);
                if (raw_join) join_raw = p.dense + sc_need.c_off;
                break :side true;
            }
        };
        if (timing) |pt| try pt.mark(.shared_start, s);
        try sharedDense(adapted, t, s, lay, r, limit, l);
        if (timing) |pt| try pt.mark(.shared_end, s);
        break :side false;
    };
    errdefer if (on_side) t.prefill_side.?.side.s.synchronize() catch {};
    const ey: EyFormat = blk: {
        if (lay.is_direct_fp8 and direct == null and join_raw != null and !perSlot(t, r)) {
            const df = t.k.direct_fp8 orelse return error.Tfq3DirectFp8NotLoaded;
            if (df.int8 != null) break :blk .int8;
            if (df.gp_down_8k_bf16 != null and df.shared_combine_bf16 != null) break :blk .bf16;
        }
        break :blk .fp32;
    };
    try routedGrouped(t, s, lay, pick, r, limit, direct, ey, timing);
    if (timing) |pt| try pt.mark(.down_end, s);
    if (on_side) try s.wait(t.prefill_side.?.side.join);
    if (timing) |pt| try pt.mark(.joined, s);
    const out_fmt = try finishPrefill(t, s, lay, pick, wts, out, r, direct != null, join_raw, ey, want_out);
    if (timing) |pt| {
        try pt.mark(.end, s);
        try pt.report(lay.index, r, on_side);
    }
    return out_fmt;
}

fn finishPrefill(t: *const Engine, s: cuda.Stream, lay: Layer, pick: u64, wts: u64, out: u64, r: usize, direct: bool, join_raw: ?u64, ey: EyFormat, want_out: mhc.GatherFormat) !mhc.GatherFormat {
    if (!direct) {
        if (join_raw) |raw| {
            var a: cuda.Args = .{};
            for ([_]u64{ t.sc.ey, raw, wts, pick, out }) |v| a.add(v);
            for ([_]usize{ lay.dims, routed_slots, routed_slots + 1, lay.experts }) |v| a.add(u(v));
            if (ey == .bf16) switch (want_out) {
                .bf16 => if (t.k.direct_fp8.?.shared_combine_bf16_out_bf16) |k_bf16| {
                    try launch(k_bf16, s, .{ lay.dims / 1024, r }, 256, 0, &a);
                    return .bf16;
                },
                .f16_s16 => if (t.k.direct_fp8.?.shared_combine_bf16_out_f16_s16) |k_f16| {
                    try launch(k_f16, s, .{ lay.dims / 1024, r }, 256, 0, &a);
                    return .f16_s16;
                },
                .f32 => {},
            };
            const combine_k = switch (ey) {
                .fp32 => t.k.shared_combine.?,
                .bf16 => t.k.direct_fp8.?.shared_combine_bf16.?,
                .int8 => blk: {
                    a.add(eyScales(t, r, lay.dims));
                    break :blk t.k.direct_fp8.?.int8.?.combine;
                },
            };
            try launch(combine_k, s, .{ lay.dims / 1024, r }, 256, 0, &a);
            return .f32;
        }
        try combine(t, s, lay.dims, lay.experts, pick, wts, out, r);
        return .f32;
    }
    var a: cuda.Args = .{};
    for ([_]u64{ out, t.sc.shared, wts }) |v| a.add(v);
    a.add(u(lay.dims));
    a.add(u(routed_slots + 1));
    const add_fn = if (lay.is_direct_fp8) t.k.direct_fp8.?.add_shared.? else t.k.acc.?.add_shared;
    try launch(add_fn, s, .{ (lay.dims + 255) / 256, r }, 256, 0, &a);
    return .f32;
}

fn sharedDense(comptime adapted: bool, t: *const Engine, s: cuda.Stream, lay: Layer, r: usize, limit: f32, l: SharedLora) !void {
    const need = sharedFastScratchBytes(r, lay.dims, lay.inter);
    if (4 * t.sc.rows * routed_slots * lay.dims < need.total) return error.Tfq3SharedFastScratchTooSmall;
    const blas = t.blas orelse return error.Tfq3SharedFastUnavailable;
    return sharedDenseBuffers(adapted, false, false, t, s, lay, r, limit, l, blas, t.sc.ey, t.sc.act);
}

fn sharedDenseBuffers(comptime adapted: bool, skip_down_fwht: bool, skip_dequant_gu: bool, t: *const Engine, s: cuda.Stream, lay: Layer, r: usize, limit: f32, l: SharedLora, blas: *const cublas.Blas, w_f16: u64, rotated: u64) !void {
    if (!lay.has_fused_shared) return error.Tfq3NoFusedShared;
    const dq = t.k.dequant_f16 orelse return error.Tfq3SharedFastUnavailable;
    const glu_k = t.k.shared_glu_fwht orelse return error.Tfq3SharedFastUnavailable;
    const dn_k = t.k.shared_down_fwht orelse return error.Tfq3SharedFastUnavailable;
    const d: usize = lay.dims;
    const i: usize = lay.inter;
    if (r == 0 or r > t.sc.rows) return error.Tfq3RowsOverScratch;
    const sc_need = sharedFastScratchBytes(r, d, i);
    const c_buf = w_f16 + sc_need.c_off;
    const row_blks = (r + 7) / 8;

    // 1. Dequant gate|up [2*I, D] fp16 (64x prescaled) — already queued before router+FWHT when skip_dequant_gu is true.
    var a: cuda.Args = .{};
    if (!skip_dequant_gu) {
        for ([_]u64{ lay.words, lay.scales, lay.metas, t.tables }) |v| a.add(v);
        a.add(lay.experts);
        a.add(@as(u32, 0));
        a.add(w_f16);
        a.add(u(d));
        a.add(u(i));
        try launch(dq, s, .{ 2 * i / 128, 4 }, 256, 0, &a);
    }

    // 2. cuBLAS C_gu[r, 2*I] = (1/64) * X_rot[r, D] @ W_gu[2*I, D]^T
    try blas.gemmF16ToF32(t.sc.xrot, w_f16, c_buf, r, d, 2 * i, shared_dequant_alpha);

    // 3. Fused inv-FWHT + SwiGLU + fwd-FWHT -> rotated [r, I] fp16
    // The first plane is rotated FP16, the next
    // two hold gate/up and the fourth holds the unrotated BF16 activation.
    const gu = rotated + 2 * r * i;
    const act = gu + 4 * r * i;
    if (adapted) {
        a = .{};
        a.add(c_buf);
        a.add(gu);
        for ([_]usize{ r, 2 * i, 2 * i, i, 0, 1, 0 }) |v| a.add(u(v));
        try launch(l.ep.inv, s, .{ 2 * i / 128, r }, 32, 0, &a);
        try l.gateUp(s, r, i, gu);
        try l.ep.activate(s, gu, act, r, i, limit);
        a = .{};
        a.add(act);
        a.add(rotated);
        a.add(u(i));
        a.add(u(i));
        try launch(t.k.fwht_x, s, .{ i / 128, r }, 32, 0, &a);
    } else {
        a = .{};
        a.add(c_buf);
        a.add(rotated);
        a.add(u(r));
        a.add(u(i));
        a.add(limit);
        a.add(@as(u32, act_mode));
        try launch(glu_k, s, .{ i / 128, row_blks }, 256, 0, &a);
    }

    // 4. Dequant down [D, I] fp16 (64x prescaled)
    a = .{};
    for ([_]u64{ lay.words, lay.scales, lay.metas, t.tables }) |v| a.add(v);
    a.add(lay.experts);
    a.add(@as(u32, 1));
    a.add(w_f16);
    a.add(u(d));
    a.add(u(i));
    try launch(dq, s, .{ d / 128, 3 }, 256, 0, &a);

    // 5. cuBLAS C_dn[r, D] = (1/64) * act_rot[r, I] @ W_dn[D, I]^T
    try blas.gemmF16ToF32(rotated, w_f16, c_buf, r, i, d, shared_dequant_alpha);

    if (skip_down_fwht) return;

    // 6. inv-FWHT + row sign -> t.sc.shared [r, D] fp32
    a = .{};
    a.add(c_buf);
    a.add(t.sc.shared);
    a.add(u(r));
    a.add(u(d));
    try launch(dn_k, s, .{ d / 128, row_blks }, 256, 0, &a);
    if (adapted) try l.down(s, r, act, t.sc.shared);
}

/// Slot 6 (expert index `lay.experts`) from a 385-expert TFPW layer into `t.sc.shared`, reusing `t.sc.xrot`
/// produced by `routed()` without touching `t.sc.ey`. Used when `r < 128`, `TF_DS_TFQ3_DW=0`, or standalone tests.
pub fn sharedTfq3(t: *const Engine, s: cuda.Stream, lay: Layer, pick: u64, r: usize, limit: f32) !void {
    if (!lay.has_fused_shared) return error.Tfq3NoFusedShared;
    const d: usize = lay.dims;
    const i: usize = lay.inter;
    const e_total: usize = lay.experts + 1;
    const sl = routed_slots + 1;
    if (r == 0 or r > t.sc.rows) return error.Tfq3RowsOverScratch;
    if (d % 128 != 0 or i % 128 != 0) return error.UnsupportedShape;
    const pick_slot6 = pick + routed_slots * 4;
    if (perSlot(t, r)) {
        var a: cuda.Args = .{};
        for ([_]u64{ lay.words, lay.scales, lay.metas, t.tables, t.sc.xrot, pick_slot6, t.sc.act }) |v| a.add(v);
        for ([_]usize{ d, i, e_total, 1, sl }) |v| a.add(u(v));
        a.add(limit);
        a.add(@as(u32, act_mode));
        try launch(t.k.gu, s, .{ i / 128, r }, 256, 0, &a);
        a = .{};
        for ([_]u64{ lay.words, lay.scales, lay.metas, t.tables, t.sc.act, pick_slot6, t.sc.shared }) |v| a.add(v);
        for ([_]usize{ d, i, e_total, 1, sl, 1, 1 }) |v| a.add(u(v));
        try launch(t.k.down, s, .{ d / 128, r }, 256, 0, &a);
        return;
    }
    if (e_total > 1024) return error.UnsupportedShape;
    const use_v2 = t.k.gp_gu_v2 != null and t.k.gp_down_v2 != null;
    const use_bm: usize = if (use_v2) bm_v2 else bm;
    const gu_f = if (use_v2) t.k.gp_gu_v2.? else t.k.gp_gu;
    const gu_sm: u32 = if (use_v2) gu_smem_v2 else gu_smem;
    const dn_f = if (use_v2) t.k.gp_down_v2.? else t.k.gp_down;
    const dn_sm: u32 = if (use_v2) down_smem_v2 else down_smem;
    const mt = maxTilesFor(r, e_total, use_bm);
    var a: cuda.Args = .{};
    a.add(pick_slot6);
    for ([_]usize{ r, 1, sl, e_total, use_bm }) |v| a.add(u(v));
    for ([_]u64{ t.sc.pair_src, t.sc.expert_off, t.sc.tiles, t.sc.n_tiles }) |v| a.add(v);
    try launch(t.k.group, s, .{ 1, 1 }, 1024, 0, &a);
    a = .{};
    for ([_]u64{ lay.words, lay.scales, lay.metas, t.tables, t.sc.xrot, t.sc.pair_src, t.sc.tiles, t.sc.n_tiles, t.sc.act }) |v| a.add(v);
    for ([_]usize{ d, i, 1 }) |v| a.add(u(v));
    a.add(limit);
    a.add(@as(u32, act_mode));
    try launch(gu_f, s, .{ i / 128, mt }, 256, gu_sm, &a);
    a = .{};
    for ([_]u64{ lay.words, lay.scales, lay.metas, t.tables, t.sc.act, t.sc.pair_src, t.sc.tiles, t.sc.n_tiles, t.sc.shared }) |v| a.add(v);
    for ([_]usize{ d, i, 1, 1, 1 }) |v| a.add(u(v));
    try launch(dn_f, s, .{ d / 128, mt }, 256, dn_sm, &a);
}

/// A TFQ3 layer's MoE partial: routed slots, the shared expert (fused 4/5-bit TFQ3 when `lay.has_fused_shared`, else
/// production's EXL3 decode window or prompt path), and the combine into `out`.
pub fn moe(t: *const Engine, caller: Caller, ex: *const exl3_experts.Kernels, s: cuda.Stream, lay: Layer, group: weights.Experts, window: bool, xsd: exl3_experts.DecodeScratch, xs: ?exl3_experts.Scratch, x: u64, x_stride: usize, pick: u64, wts: u64, out: u64, r: usize, limit: f32) !void {
    _ = try moeWithOutFormat(t, caller, ex, s, lay, group, window, xsd, xs, x, x_stride, pick, wts, out, r, limit, .f32);
}

/// Same as `moe`, optionally writing BF16 or 1/16-scaled FP16 directly into `out` when `want_out` is requested and the
/// matching direct-FP8 shared-combine kernel is loaded. Returns the actual format written to `out`.
pub fn moeWithOutFormat(t: *const Engine, caller: Caller, ex: *const exl3_experts.Kernels, s: cuda.Stream, lay: Layer, group: weights.Experts, window: bool, xsd: exl3_experts.DecodeScratch, xs: ?exl3_experts.Scratch, x: u64, x_stride: usize, pick: u64, wts: u64, out: u64, r: usize, limit: f32, want_out: mhc.GatherFormat) !mhc.GatherFormat {
    return moeWithOutFormatPreforked(t, caller, ex, s, lay, group, window, xsd, xs, x, x_stride, pick, wts, out, r, limit, want_out, false);
}

/// Same as `moeWithOutFormat`, optionally consuming a pre-forked shared gate|up dequant queued on `prefill_side`.
pub fn moeWithOutFormatPreforked(t: *const Engine, caller: Caller, ex: *const exl3_experts.Kernels, s: cuda.Stream, lay: Layer, group: weights.Experts, window: bool, xsd: exl3_experts.DecodeScratch, xs: ?exl3_experts.Scratch, x: u64, x_stride: usize, pick: u64, wts: u64, out: u64, r: usize, limit: f32, want_out: mhc.GatherFormat, preforked_gu: bool) !mhc.GatherFormat {
    if (t.trace) |tr| tr.note(caller, lay.index, r, routedPath(t, window, r));
    if (lay.is_direct_fp8 and canUseDwFusedFp8(t, lay, window, r)) {
        try dwFused(t, s, lay, x, x_stride, pick, wts, out, r, limit);
        return .f32;
    }
    if (!lay.is_direct_fp8 and useDw(t, window, r)) {
        if (lay.has_fused_shared) {
            try dwFused(t, s, lay, x, x_stride, pick, wts, out, r, limit);
            return .f32;
        }
        if (t.side) |sd| {
            // round 20: the shared expert on its own stream, forked before prep and joined before down (Side)
            try sd.fork.record(s);
            try sd.s.wait(sd.fork);
            sharedDecode(t, ex, sd.s, group, xsd, x, x_stride, r, limit) catch |err| {
                // what was queued on the side is joined anyway: nothing of this call outlives it on another stream
                sd.join.record(sd.s) catch {};
                s.wait(sd.join) catch {};
                return err;
            };
            try sd.join.record(sd.s);
            dwGateUp(t, s, lay, x, x_stride, pick, r, limit) catch |err| {
                s.wait(sd.join) catch {};
                return err;
            };
            try s.wait(sd.join);
            try dwDown(t, s, lay, pick, wts, out, r, false);
            return .f32;
        }
        try dwGateUp(t, s, lay, x, x_stride, pick, r, limit);
        try sharedDecode(t, ex, s, group, xsd, x, x_stride, r, limit);
        try dwDown(t, s, lay, pick, wts, out, r, true);
        return .f32;
    }
    if (lay.has_fused_shared and !window and canUseSharedFast(t, lay, r)) {
        return prefillMoeImpl(false, t, s, lay, undefined, x, x_stride, pick, wts, out, r, limit, want_out, preforked_gu);
    }
    try routed(t, s, lay, x, x_stride, pick, r, limit);
    if (lay.has_fused_shared) {
        try sharedTfq3(t, s, lay, pick, r, limit);
    } else if (window) {
        try sharedDecode(t, ex, s, group, xsd, x, x_stride, r, limit);
    } else {
        try sharedPrompt(t, ex, s, group, xs orelse return error.NoPromptScratch, x, x_stride, r, limit);
    }
    try combine(t, s, lay.dims, lay.experts, pick, wts, out, r);
    return .f32;
}

/// Device buffers for a Scratch of `rows` rows, pick1 zeroed and wts1 set to 1.0; the caller frees `bufs`.
pub fn allocScratchFor(d: *const cuda.Driver, rows: usize, dims: usize, inter: usize, experts: usize, fused_shared: bool, bufs: *[10]cuda.DeviceBuffer) !Scratch {
    const sz = Scratch.sizesFor(rows, dims, inter, experts, fused_shared);
    var sc: Scratch = undefined;
    sc.rows = rows;
    var made: usize = 0;
    errdefer for (bufs[0..made]) |*b| b.free();
    inline for (Scratch.fields, 0..) |f, j| {
        bufs[j] = try cuda.DeviceBuffer.alloc(d, sz[j]);
        made += 1;
        @field(sc, f) = bufs[j].ptr;
    }
    const ones = try std.heap.page_allocator.alloc(f32, rows);
    defer std.heap.page_allocator.free(ones);
    @memset(ones, 1.0);
    try bufs[5].upload(0, std.mem.sliceAsBytes(ones));
    const zeros = try std.heap.page_allocator.alloc(i32, rows);
    defer std.heap.page_allocator.free(zeros);
    @memset(zeros, 0);
    try bufs[4].upload(0, std.mem.sliceAsBytes(zeros));
    // the uploads above are the legacy stream's: done before any kernel of a non-blocking stream reads them
    try d.check(d.api.cuCtxSynchronize(), "cuCtxSynchronize");
    return sc;
}

pub fn allocScratch(d: *const cuda.Driver, rows: usize, dims: usize, inter: usize, experts: usize, bufs: *[10]cuda.DeviceBuffer) !Scratch {
    return allocScratchFor(d, rows, dims, inter, experts, false, bufs);
}

/// Device buffers for r33 DirectFp8Scratch (~26.5 MiB at 2048 rows with fused shared); caller frees `bufs`.
pub fn allocDirectFp8ScratchFor(d: *const cuda.Driver, rows: usize, dims: usize, inter: usize, fused_shared: bool, bufs: *[4]cuda.DeviceBuffer) !DirectFp8Scratch {
    const sz = DirectFp8Scratch.sizesFor(rows, dims, inter, fused_shared);
    var sc: DirectFp8Scratch = undefined;
    sc.rows = rows;
    sc.fused_shared = fused_shared;
    var made: usize = 0;
    errdefer for (bufs[0..made]) |*b| b.free();
    inline for (DirectFp8Scratch.fields, 0..) |f, j| {
        bufs[j] = try cuda.DeviceBuffer.alloc(d, sz[j]);
        made += 1;
        @field(sc, f) = bufs[j].ptr;
    }
    return sc;
}

pub fn allocDirectFp8Scratch(d: *const cuda.Driver, rows: usize, dims: usize, inter: usize, bufs: *[4]cuda.DeviceBuffer) !DirectFp8Scratch {
    return allocDirectFp8ScratchFor(d, rows, dims, inter, false, bufs);
}

/// Device buffers for a DwScratch of `rows` rows, every byte zero (prep zeroes the ready counters each call anyway); the caller
/// frees `bufs`.
pub fn allocDwScratchFor(d: *const cuda.Driver, rows: usize, dims: usize, inter: usize, experts: usize, fused_shared: bool, bufs: *[8]cuda.DeviceBuffer) !DwScratch {
    const sz = DwScratch.sizesFor(rows, dims, inter, experts, fused_shared);
    var sc: DwScratch = undefined;
    sc.rows = rows;
    sc.fused_shared = fused_shared;
    var made: usize = 0;
    errdefer for (bufs[0..made]) |*b| b.free();
    inline for (DwScratch.fields, 0..) |f, j| {
        bufs[j] = try cuda.DeviceBuffer.alloc(d, sz[j]);
        made += 1;
        try bufs[j].fill8(0, null);
        @field(sc, f) = bufs[j].ptr;
    }
    try d.check(d.api.cuCtxSynchronize(), "cuCtxSynchronize");
    return sc;
}

pub fn allocDwScratch(d: *const cuda.Driver, rows: usize, dims: usize, inter: usize, experts: usize, bufs: *[8]cuda.DeviceBuffer) !DwScratch {
    return allocDwScratchFor(d, rows, dims, inter, experts, false, bufs);
}

test "TF_DS_TFQ3_LAYERS: ranges, single layers, all" {
    try std.testing.expectEqual(@as(u64, 0xFF_FF83_FFFF), try parseLayers("0-17,23-39", 40));
    try std.testing.expectEqual(@as(u64, 1), try parseLayers("0", 40));
    try std.testing.expectEqual(@as(u64, (1 << 40) - 1), try parseLayers("all", 40));
    try std.testing.expectEqual(@as(u64, 0b1010), try parseLayers(" 1, 3 ", 40));
    for ([_][]const u8{ "", "40", "3-1", "a", "1,,2", "-1", "0-40" }) |bad| try std.testing.expectError(error.BadTfq3Layers, parseLayers(bad, 40));
    const c: Config = .{ .dir = "/x", .layers = try parseLayers("0-17,23-39", 40) };
    for (0..40) |i| try std.testing.expectEqual(i < 18 or i > 22, c.has(i));
    try std.testing.expect(!c.has(63));
}

test "a TP2 DeepSeek-V4.1 rank's TFQ3 scratch and grouped tiles" {
    // 2048 rows: xrot 21 MB, act 28.3 MB, ey 251.7 MB, shared 41.9 MB
    const sz = Scratch.sizes(2048, 5120, 1152, 384);
    try std.testing.expectEqual([10]usize{ 20971520, 28311552, 251658240, 41943040, 8192, 8192, 49152, 1540, 16 * (256 + 384), 4 }, sz);
    var total: usize = 0;
    for (sz) |b| total += b;
    try std.testing.expect(total < 350 << 20);
    try std.testing.expectEqual(@as(usize, 1 + 6), maxTiles(6, 384));
    try std.testing.expectEqual(@as(usize, 2 + 96), maxTiles(96, 384));
    try std.testing.expectEqual(@as(usize, 256 + 384), maxTiles(12288, 384));
}

test "48-row grouped tile selection respects both routed projections and the scratch bound" {
    var lay = std.mem.zeroes(Layer);
    try std.testing.expect(!useM48(lay, 0));
    lay.experts = 384;
    lay.routed_bits_hist[2] = 300;
    lay.routed_bits_hist[3] = 84;
    lay.routed_down_bits_hist[3] = 384;
    try std.testing.expect(useM48(lay, 2048 * routed_slots));
    try std.testing.expect(useM48(lay, bm * 384));
    try std.testing.expect(!useM48(lay, bm * 384 + 1));
    lay.routed_down_bits_hist[3] -= 1;
    lay.routed_down_bits_hist[4] = 1;
    try std.testing.expect(!useM48(lay, 2048 * routed_slots));
}

test "TFPW header checks: layer, rank tag, shape, bounds" {
    var h: fmt.TfpwHeader = std.mem.zeroes(fmt.TfpwHeader);
    h.magic = fmt.magic_tfpw;
    h.version = fmt.format_version;
    h.layer_idx = 7;
    h.num_experts = 384;
    h.num_tensors = 1152;
    h.hidden_size = 5120;
    h.moe_inter = 1152;
    h.stream_words = 637009920;
    h.scale_halfs = 414720;
    h.off_meta = 144;
    h.off_scales = 32768;
    h.off_weights = 868352;
    @memcpy(h.meta_tag[0..15], "uniform3 tp2.r1");
    const len: u64 = 2548908032;
    try checkHeader(h, len, 7, 1, 384, 5120, 1152);
    try std.testing.expectError(error.Tfq3WrongRank, checkHeader(h, len, 7, 0, 384, 5120, 1152));
    try std.testing.expectError(error.Tfq3WrongLayer, checkHeader(h, len, 8, 1, 384, 5120, 1152));
    try std.testing.expectError(error.Tfq3WrongShape, checkHeader(h, len, 7, 1, 384, 5120, 2304));
    try std.testing.expectError(error.InvalidTfq3Shard, checkHeader(h, len - 1, 7, 1, 384, 5120, 1152));
    var r0 = h;
    @memcpy(r0.meta_tag[0..15], "uniform3 tp2.r0");
    try std.testing.expectEqual(std.mem.asBytes(&headerKey(h)).*, std.mem.asBytes(&headerKey(r0)).*);
    // metas: expert 0 of a real file (3 bits; gate, up, down words and scales back to back)
    const m: fmt.TfpwExpertMeta = .{ .b_bits = 3, .heat_rank = 0, .gate_word_off = 0, .up_word_off = 552960, .down_word_off = 1105920, .gate_sc_off = 0, .up_sc_off = 360, .down_sc_off = 720, .gate_snr_db = 17.2, .up_snr_db = 17.2, .down_snr_db = 17.1, .reserved = .{ 0, 0 } };
    var hist: [6]u32 = @splat(0);
    try checkMetas(h, &.{m}, &hist);
    try std.testing.expectEqual(@as(u32, 1), hist[3]);
    var bad = m;
    bad.down_sc_off = 414720 - 359;
    try std.testing.expectError(error.InvalidTfq3Shard, checkMetas(h, &.{bad}, &hist));
    bad = m;
    bad.b_bits = 1;
    try std.testing.expectError(error.InvalidTfq3Shard, checkMetas(h, &.{bad}, &hist));
    bad = m;
    bad.b_bits = 2;
    bad.reserved = .{ 3, 0 }; // 2.33b: w1/w3 @ 2b, w2 @ 3b
    var dh: [6]u32 = @splat(0);
    var rh: [6]u32 = @splat(0);
    var rdh: [6]u32 = @splat(0);
    try checkMetasDetailed(h, &.{bad}, 1, &hist, &dh, &rh, &rdh);
    try std.testing.expectEqual(@as(u32, 1), rh[2]);
    try std.testing.expectEqual(@as(u32, 1), rdh[3]);
    // Opt 2 scratch sizing guard: 2048-row Scratch ey (251.7 MB) comfortably fits W_f16 (23.6 MB) + C_buf (41.9 MB)
    const need2048 = sharedFastScratchBytes(2048, 5120, 1152);
    try std.testing.expect(need2048.total <= 4 * 2048 * routed_slots * 5120);
    // While a tiny 128-row Scratch ey (15.7 MB) is cleanly rejected by canUseSharedFast
    const need128 = sharedFastScratchBytes(128, 5120, 1152);
    try std.testing.expect(need128.total > 4 * 128 * routed_slots * 5120);
    // the digest: the same headers and codebook on both ranks give one value, a different layer set another
    var a0: Loaded = .{};
    a0.add(7, h);
    var a1: Loaded = .{};
    a1.add(7, r0);
    const sha: [32]u8 = @splat(1);
    try std.testing.expectEqual(a0.finish(sha), a1.finish(sha));
    var a2: Loaded = .{};
    a2.add(8, h);
    try std.testing.expect(a2.finish(sha) != a0.digest);
}

test "TF_DS_TFQ3_DW and the decode-window kernels' shapes and scratch" {
    try std.testing.expect(try parseDw("1"));
    try std.testing.expect(!try parseDw("0"));
    try std.testing.expect(!try parseDw(""));
    for ([_][]const u8{ "2", "on", "true", " 1" }) |bad| try std.testing.expectError(error.BadTfq3Dw, parseDw(bad));
    // TF_DS_TFQ3_DW_SIDE: on unless "0"
    try std.testing.expect(try parseDwSide(""));
    try std.testing.expect(try parseDwSide("1"));
    try std.testing.expect(!try parseDwSide("0"));
    for ([_][]const u8{ "2", "off", "false", " 0" }) |bad| try std.testing.expectError(error.BadTfq3DwSide, parseDwSide(bad));
    const cfg: Config = .{ .dir = "/x", .layers = 1 };
    try std.testing.expect(cfg.dw_side);
    // DeepSeek-V4.1 TP2: D 5120 (40 tiles, 4 parts of 10), I 1152 (9 tiles, 3 parts of 3), 384 experts
    try std.testing.expect(dwShapeOk(5120, 1152, 384));
    try std.testing.expect(dwShapeOk(1024, 768, 7)); // the mixed-width fixture
    try std.testing.expect(!dwShapeOk(640, 1152, 384)); // 5 tiles in 4 parts of 2: the last part empty
    try std.testing.expect(dwShapeOk(5120, 1280, 384)); // 10 tiles in 3 parts of 4: the last part 2
    try std.testing.expect(!dwShapeOk(5120, 512, 384)); // 4 tiles in 3 parts of 2: the last part empty
    try std.testing.expect(!dwShapeOk(5120, 1152, 1025));
    try std.testing.expect(!dwShapeOk(5100, 1152, 384));
    // 128 rows: 384 places, members 384 x 768, raw 768 x 2 x 1152 fp32, counters 384 x 9 and 128 x 40
    const sz = DwScratch.sizes(dw_rows, 5120, 1152, 384);
    try std.testing.expectEqual([8]usize{ 1536, 1536, 1179648, 4, 512, 7077888, 13824, 20480 }, sz);
    try std.testing.expectEqual(@as(usize, 6), DwScratch.places(1, 384));
    try std.testing.expectEqual(@as(usize, 7), DwScratch.places(2, 7));
}

test "file names" {
    var b: [64]u8 = undefined;
    try std.testing.expectEqualStrings("layer_03.rank1.tffpw", try fileName(&b, 3, 1));
    try std.testing.expectEqualStrings("layer_39.rank0.tffpw", try fileName(&b, 39, 0));
}

test "385-expert TFPW header/meta bounds and fused DwScratch / Scratch sizes" {
    var h: fmt.TfpwHeader = std.mem.zeroes(fmt.TfpwHeader);
    h.magic = fmt.magic_tfpw;
    h.version = fmt.format_version;
    h.layer_idx = 2;
    h.num_experts = 385;
    h.num_tensors = 385 * 3;
    h.hidden_size = 5120;
    h.moe_inter = 1152;
    const gw3 = fmt.tensorWords(1152, 5120, 3);
    const dn3 = fmt.tensorWords(5120, 1152, 3);
    const gw5 = fmt.tensorWords(1152, 5120, 5);
    const dn5 = fmt.tensorWords(5120, 1152, 5);
    const sc_gu = fmt.tensorScales(1152, 5120);
    const sc_dn = fmt.tensorScales(5120, 1152);
    h.stream_words = 384 * (2 * gw3 + dn3) + (2 * gw5 + dn5);
    h.scale_halfs = 385 * (2 * sc_gu + sc_dn);
    h.off_meta = @sizeOf(fmt.TfpwHeader);
    h.off_scales = 32768;
    h.off_weights = 884736;
    @memcpy(h.meta_tag[0..14], "fused5b tp2.r0");
    const len: u64 = h.off_weights + h.stream_words * 4;
    // checkHeader accepts both 384 (routed-only) and 385 (routed + fused shared), rejects 383 and 386
    try checkHeader(h, len, 2, 0, 384, 5120, 1152);
    try checkHeader(h, len, 2, 0, 385, 5120, 1152);
    try std.testing.expectError(error.Tfq3WrongShape, checkHeader(h, len, 2, 0, 383, 5120, 1152));
    try std.testing.expectError(error.Tfq3WrongShape, checkHeader(h, len, 2, 0, 386, 5120, 1152));

    const r0_w: u64 = 384 * (2 * gw3 + dn3);
    const m_shared: fmt.TfpwExpertMeta = .{
        .b_bits = 5,
        .heat_rank = 0,
        .gate_word_off = r0_w,
        .up_word_off = r0_w + gw5,
        .down_word_off = r0_w + 2 * gw5,
        .gate_sc_off = @intCast(384 * (2 * sc_gu + sc_dn)),
        .up_sc_off = @intCast(384 * (2 * sc_gu + sc_dn) + sc_gu),
        .down_sc_off = @intCast(384 * (2 * sc_gu + sc_dn) + 2 * sc_gu),
        .gate_snr_db = 29.35,
        .up_snr_db = 29.35,
        .down_snr_db = 29.30,
        .reserved = .{ 0, 0 },
    };
    var hist: [6]u32 = @splat(0);
    try checkMetas(h, &.{m_shared}, &hist);
    try std.testing.expectEqual(@as(u32, 1), hist[5]);

    // Fused DwScratch and Scratch sizing (slot_stride = 7, places = min(6R, 384) + 1)
    try std.testing.expectEqual(@as(usize, 7), DwScratch.placesFor(1, 384, true));
    try std.testing.expectEqual(@as(usize, 385), DwScratch.placesFor(128, 384, true));
    const dw_sz = DwScratch.sizesFor(dw_rows, 5120, 1152, 384, true);
    try std.testing.expectEqual([8]usize{ 1540, 1540, 385 * 896 * 4, 4, 512, 896 * 2 * 1152 * 4, 385 * 9 * 4, 20480 }, dw_sz);
    const sc_sz = Scratch.sizesFor(16, 5120, 1152, 384, true);
    try std.testing.expectEqual(@as(usize, 2 * 16 * 7 * 1152), sc_sz[1]); // act covers 7 slots
    try std.testing.expectEqual(@as(usize, 4 * 386), sc_sz[7]); // expert_off covers 385 experts + end
}

test "fused shared dispatch invariants: dwFused errors cleanly when fused kernels or fused scratch absent" {
    const k_unfused: Kernels = .{
        .module = undefined,
        .fwht_x = undefined,
        .gu = undefined,
        .down = undefined,
        .group = undefined,
        .gp_gu = undefined,
        .gp_down = undefined,
        .combine = undefined,
        .dw = .{ .prep = undefined, .gu = .{ undefined, undefined, undefined }, .down = .{ undefined, undefined, undefined } },
    };
    const eng_no_fused_k: Engine = .{
        .k = &k_unfused,
        .tables = 0,
        .slot_rows = 16,
        .sc = std.mem.zeroes(Scratch),
        .dw = .{
            .rows = 128,
            .place_expert = 0,
            .place_count = 0,
            .place_members = 0,
            .n_places = 0,
            .row_need = 0,
            .raw = 0,
            .ready_gu = 0,
            .ready_dn = 0,
            .fused_shared = true,
        },
    };
    const lay_fused: Layer = .{ .words = 0, .scales = 0, .metas = 0, .experts = 384, .dims = 5120, .inter = 1152, .has_fused_shared = true };
    try std.testing.expectError(error.Tfq3DwFusedNotLoaded, dwFused(&eng_no_fused_k, undefined, lay_fused, 0, 5120, 0, 0, 0, 1, 10.0));

    const k_fused: Kernels = .{
        .module = undefined,
        .fwht_x = undefined,
        .gu = undefined,
        .down = undefined,
        .group = undefined,
        .gp_gu = undefined,
        .gp_down = undefined,
        .combine = undefined,
        .dw = .{
            .prep = undefined,
            .gu = .{ undefined, undefined, undefined },
            .down = .{ undefined, undefined, undefined },
            .prep_v3 = .{ .d = undefined, .handle = null },
            .gu_fused = .{ .d = undefined, .handle = null },
            .down_fused = .{ .d = undefined, .handle = null },
        },
    };
    var eng_unfused_sc = eng_no_fused_k;
    eng_unfused_sc.k = &k_fused;
    try std.testing.expect(!canUseDwFusedAdapted(&eng_unfused_sc, lay_fused, true, 1));
    var k_adapted = k_fused;
    k_adapted.dw.?.gu_fused_adapted = .{ .d = undefined, .handle = null };
    eng_unfused_sc.k = &k_adapted;
    try std.testing.expect(canUseDwFusedAdapted(&eng_unfused_sc, lay_fused, true, 16));
    try std.testing.expect(!canUseDwFusedAdapted(&eng_unfused_sc, lay_fused, false, 1));
    try std.testing.expect(!canUseDwFusedAdapted(&eng_unfused_sc, lay_fused, true, 129));
    eng_unfused_sc.dw.?.fused_shared = false;
    try std.testing.expect(!canUseDwFusedAdapted(&eng_unfused_sc, lay_fused, true, 1));
    try std.testing.expectError(error.Tfq3DwScratchNotFused, dwFused(&eng_unfused_sc, undefined, lay_fused, 0, 5120, 0, 0, 0, 1, 10.0));
}

test "ordered grouped prefill overlaps dense shared projections and shared LoRA with exact output" {
    try @import("tfq3_adapted_test.zig").run(.prefill, sharedDense, dwFusedDown);
}

test "adapted decode window against dense adapted MoE with a single input band" {
    try @import("tfq3_adapted_test.zig").run(.single_band, sharedDense, dwFusedDown);
}

test "adapted decode window against dense adapted MoE with general inputs and block scales" {
    try @import("tfq3_adapted_test.zig").run(.random, sharedDense, dwFusedDown);
}

test "prefill accumulation controls and disjoint side scratch" {
    const cfg: Config = .{ .dir = ".", .layers = 1 };
    try std.testing.expect(cfg.pf_acc and try parsePfAcc("1") and !try parsePfAcc("0"));
    for ([_][]const u8{ "", "2", "true", " 1" }) |bad| try std.testing.expectError(error.BadTfq3PrefillAcc, parsePfAcc(bad));
    var p: PrefillSide = undefined;
    p.dense_bytes = sharedFastScratchBytes(2048, 5120, 1152).total;
    p.act_bytes = 8 * 2048 * 1152;
    try std.testing.expect(p.fits(true, 2048, 5120, 1152));
    p.act_bytes -= 1;
    try std.testing.expect(!p.fits(true, 2048, 5120, 1152) and p.fits(false, 2048, 5120, 1152));
    p.dense_bytes -= 1;
    try std.testing.expect(!p.fits(false, 2048, 5120, 1152));
}

test "prefill shared overlap flag parsing, row thresholds, and prefork eligibility" {
    const cfg: Config = .{ .dir = ".", .layers = 1 };
    try std.testing.expect(!cfg.pf_shared_overlap);
    try std.testing.expect(!try parsePfSharedOverlap(""));
    try std.testing.expect(!try parsePfSharedOverlap("0"));
    try std.testing.expect(try parsePfSharedOverlap("1"));
    for ([_][]const u8{ "2", "true", " 1", "yes" }) |bad|
        try std.testing.expectError(error.BadTfq3PrefillSharedOverlap, parsePfSharedOverlap(bad));

    const dummy_fn: cuda.Function = .{ .d = undefined, .handle = null };
    const dummy_blas: cublas.Blas = undefined;
    var k: Kernels = undefined;
    k.acc = null;
    k.dequant_f16 = dummy_fn;
    k.shared_glu_fwht = dummy_fn;
    k.shared_down_fwht = dummy_fn;
    k.direct_fp8 = .{
        .fwht_x_fp8 = dummy_fn,
        .gp_gu_8k = dummy_fn,
        .gp_down_8k = dummy_fn,
        .gp_down_8k_acc = null,
        .gp_down_8k_bf16 = dummy_fn,
        .shared_combine_bf16 = dummy_fn,
        .add_shared = null,
        .slot_gu = dummy_fn,
        .slot_down = dummy_fn,
    };
    const lay: Layer = .{
        .words = 0,
        .scales = 0,
        .metas = 0,
        .experts = 384,
        .dims = 5120,
        .inter = 1152,
        .index = 0,
        .has_fused_shared = true,
        .is_direct_fp8 = true,
    };
    const side: Side = .{
        .s = .{ .d = undefined, .handle = null },
        .fork = .{ .d = undefined, .handle = null },
        .join = .{ .d = undefined, .handle = null },
        .pre_fork = .{ .d = undefined, .handle = null },
    };
    var eng: Engine = .{
        .pf_acc = true,
        .pf_shared_overlap = false,
        .prefill_side = .{
            .side = side,
            .blas = &dummy_blas,
            .dense = 0x1000,
            .dense_bytes = 2 * 2048 * 5120 * 4,
            .act = 0x2000,
            .act_bytes = 2048 * 32 * 512 * 2,
        },
        .k = &k,
        .tables = 0,
        .slot_rows = default_slot_rows,
        .sc = .{
            .rows = 2048,
            .xrot = 0,
            .act = 0,
            .ey = 0,
            .shared = 0,
            .pick1 = 0,
            .wts1 = 0,
            .pair_src = 0,
            .expert_off = 0,
            .tiles = 0,
            .n_tiles = 0,
        },
        .blas = &dummy_blas,
    };
    // Default OFF preserves exact 256-row threshold and disables prefork.
    try std.testing.expectEqual(@as(usize, shared_fast_min_rows), sideOverlapMinRows(&eng));
    try std.testing.expect(!canPreforkSharedGateUp(&eng, lay, false, false, 2048));
    try std.testing.expect(!canPreforkSharedGateUp(&eng, lay, true, false, 128));
    // Opt-in ON lowers adapted threshold to 128 and enables prefork on 2048-row encoder & 128-row adapted tail.
    eng.pf_shared_overlap = true;
    try std.testing.expectEqual(@as(usize, shared_overlap_min_rows), sideOverlapMinRows(&eng));
    try std.testing.expect(canPreforkSharedGateUp(&eng, lay, false, false, 2048));
    try std.testing.expect(canPreforkSharedGateUp(&eng, lay, false, false, 1465));
    try std.testing.expect(!canPreforkSharedGateUp(&eng, lay, false, false, 128));
    try std.testing.expect(canPreforkSharedGateUp(&eng, lay, true, false, 128));
    try std.testing.expect(!canPreforkSharedGateUp(&eng, lay, true, false, 64));
    try std.testing.expect(!canPreforkSharedGateUp(&eng, lay, false, true, 2048));
    // Direct-down atomic mode must disable prefork so borrow_ey stays valid.
    k.direct_fp8.?.gp_down_8k_acc = dummy_fn;
    k.direct_fp8.?.add_shared = dummy_fn;
    try std.testing.expect(!canPreforkSharedGateUp(&eng, lay, false, false, 2048));
}

test "FP8 GU_OPT strict parsing and canonical rank digest" {
    const Env = struct {
        gu_opt: ?[]const u8 = null,

        fn get(self: @This(), key: []const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, env_fp8_gu_opt)) self.gu_opt else null;
        }

        fn hash(self: @This()) !u64 {
            var h = std.hash.Wyhash.init(0x7466_7133);
            (try resolveFp8DwOpt(self)).digest(&h);
            return h.final();
        }
    };
    var legacy = std.hash.Wyhash.init(0x7466_7133);
    try std.testing.expectEqual(legacy.final(), try (Env{}).hash());
    try std.testing.expectEqual(legacy.final(), try (Env{ .gu_opt = "0" }).hash());
    try std.testing.expect(!(try resolveFp8DwOpt(Env{})).gu_opt);
    try std.testing.expect(!(try resolveFp8DwOpt(Env{ .gu_opt = "0" })).gu_opt);
    try std.testing.expect((try resolveFp8DwOpt(Env{ .gu_opt = "1" })).gu_opt);
    try std.testing.expect(try (Env{ .gu_opt = "1" }).hash() != legacy.final());
    try std.testing.expectEqualStrings("", (Fp8DwOptConfig{}).guSuffix());
    try std.testing.expectEqualStrings("_dw_opt", (Fp8DwOptConfig{ .gu_opt = true }).guSuffix());
    for ([_][]const u8{ "", "true", "2", " 1" }) |bad| {
        try std.testing.expectError(error.BadTfq3Fp8GuOpt, resolveFp8DwOpt(Env{ .gu_opt = bad }));
    }
}

test "FP8 DW legacy fatbin resolves only the baseline and fails closed on opt-in" {
    const Mock = struct {
        fn lookup(out: *cuda.abi.Function, _: cuda.abi.Module, symbol: [*:0]const u8) callconv(.c) cuda.abi.Result {
            const name = std.mem.span(symbol);
            if (std.mem.eql(u8, name, "tf_tfq3d_direct_fp8_gu_fused")) {
                out.* = @ptrFromInt(1);
                return cuda.abi.success;
            }
            if (!std.mem.eql(u8, name, "tf_tfq3d_direct_fp8_gu_fused_dw_opt") and
                !std.mem.eql(u8, name, "tf_tfq3d_direct_fp8_gu_fused_adapted")) unreachable;
            return cuda.abi.error_not_found;
        }
    };
    var driver: cuda.Driver = undefined;
    driver.api.cuModuleGetFunction = Mock.lookup;
    const m: cuda.Module = .{ .d = &driver, .handle = null };
    const gu = "tf_tfq3d_direct_fp8_gu_fused";
    const off: Fp8DwOptConfig = .{};
    try std.testing.expect(try Kernels.fp8DwFunction(m, gu, off.guSuffix(), false) != null);
    try std.testing.expect(try Kernels.fp8DwFunction(m, gu ++ "_adapted", "", false) == null);
    const on: Fp8DwOptConfig = .{ .gu_opt = true };
    try std.testing.expectError(error.MissingTfq3Fp8DwKernel, Kernels.fp8DwFunction(m, gu, on.guSuffix(), true));
}
