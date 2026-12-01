//! Optional TP2 draft projection. Weights and scratch share the target weight
//! owner's lifetime. CUDA graphs hold only stable addresses and shape arguments.
const std = @import("std");
const cuda = @import("cuda");
const st = @import("core").safetensors;
const Weights = @import("weights.zig").Weights;
const run = @import("mxfp4.zig").run;

const hidden = 5120;
const full_vocab_rank = 64640;
const full_vocab = 2 * full_vocab_rank;
const blocks = 96;
const max_batch = 5;
const max_rescore_k = 64;

fn getenv(name: [:0]const u8) ?[]const u8 {
    return std.mem.span(std.c.getenv(name) orelse return null);
}

fn parsePrefix(raw: ?[]const u8) ![]const u8 {
    const val = raw orelse return "head";
    if (val.len == 0) return error.BadHeadPrefix;
    if (std.mem.indexOfAny(u8, val, "/\\") != null or std.mem.indexOf(u8, val, "..") != null)
        return error.BadHeadPrefix;
    return val;
}

fn parseKOverride(raw: ?[]const u8, fallback: i32) !i32 {
    const val = raw orelse return fallback;
    const trimmed = std.mem.trim(u8, val, " \t");
    if (trimmed.len == 0) return fallback;
    const parsed = std.fmt.parseInt(i32, trimmed, 10) catch return error.BadHeadFormat;
    if (parsed != 16 and parsed != 32 and parsed != 64) return error.BadHeadFormat;
    return parsed;
}

fn parseSkipMargin(raw: ?[]const u8) !f32 {
    const val = raw orelse return 0.0;
    const trimmed = std.mem.trim(u8, val, " \t");
    if (trimmed.len == 0) return 0.0;
    const parsed = std.fmt.parseFloat(f32, trimmed) catch return error.BadHeadFormat;
    if (!std.math.isFinite(parsed) or parsed < 0.0) return error.BadHeadFormat;
    return parsed;
}

fn rescoreGrid(k: i32) u32 {
    return @intCast(@min(k, 16));
}

fn validateTokenIds(bytes: []const u8, count: usize) !void {
    if (count == 0 or count > full_vocab_rank or bytes.len != count * 4) return error.BadHeadTensor;
    for (0..count) |i| {
        const id = std.mem.readInt(i32, bytes[i * 4 ..][0..4], .little);
        if (id < 0 or id >= full_vocab) return error.BadHeadTensor;
    }
}

pub const Head = struct {
    module: cuda.Module,
    scan: [max_batch]cuda.Function,
    rescore_fn: cuda.Function,
    low: u64,
    high: u64,
    scale: u64,
    fine: u64,
    fine_scale: u64,
    token_ids: u64,
    partial: u64,
    scratch_scores: u64,
    arrive_count: u64,
    vocab_rank: i32,
    base: i32,
    bits: i32,
    k: i32,
    rescore_ctas: u32,
    skip_margin: f32,
    digest: u64,

    pub fn load(owner: *Weights, d: *const cuda.Driver, io: std.Io, dir: []const u8, rank: u32, fatbin: []const u8) !Head {
        if (rank > 1 or owner.vocab_lo != rank * full_vocab_rank or owner.vocab_hi != (rank + 1) * full_vocab_rank)
            return error.BadHeadPartition;
        const prefix = try parsePrefix(getenv("TF_DS_DFLY2_HEAD_PREFIX"));
        const path = try std.fmt.allocPrint(owner.gpa, "{s}/{s}_rank{d}.safetensors", .{ dir, prefix, rank });
        defer owner.gpa.free(path);
        var file = try st.File.open(owner.gpa, io, path);
        defer file.close(io);
        const Meta = struct { format: []const u8, rank: []const u8, bits: []const u8, k: []const u8, stage2: []const u8, pair_id: []const u8 };
        var parsed = try std.json.parseFromSlice(struct { __metadata__: Meta }, owner.gpa, file.map.memory[8..file.data], .{ .ignore_unknown_fields = true });
        defer parsed.deinit();
        const meta = parsed.value.__metadata__;
        const is_v1 = std.mem.eql(u8, meta.format, "dfly2-twostage-v1");
        const is_v2 = std.mem.eql(u8, meta.format, "dfly2-twostage-v2");
        const bits = try std.fmt.parseInt(i32, meta.bits, 10);
        const meta_k = try std.fmt.parseInt(i32, meta.k, 10);
        const w8 = std.mem.eql(u8, meta.stage2, "w8");
        if ((!is_v1 and !is_v2) or
            try std.fmt.parseInt(u32, meta.rank, 10) != rank or (bits != 2 and bits != 3) or
            (meta_k != 16 and meta_k != 32 and meta_k != 64) or (!w8 and !std.mem.eql(u8, meta.stage2, "bf16")) or meta.pair_id.len != 32)
            return error.BadHeadFormat;
        const k = try parseKOverride(getenv("TF_DS_DFLY2_HEAD_K"), meta_k);
        const skip_margin = try parseSkipMargin(getenv("TF_DS_DFLY2_HEAD_SKIP_MARGIN"));
        const rescore_ctas = rescoreGrid(k);

        var vocab_rank: usize = full_vocab_rank;
        var token_ids_tensor: ?st.Tensor = null;
        if (is_v2) {
            const tids = file.get("token_ids") orelse return error.MissingHeadTensor;
            if (tids.dtype != .i32 or tids.shape.len != 1) return error.BadHeadTensor;
            vocab_rank = @intCast(tids.shape[0]);
            try validateTokenIds(tids.bytes, vocab_rank);
            token_ids_tensor = tids;
        }

        var module = try cuda.Module.load(d, fatbin);
        errdefer module.unload();
        const staging = try owner.gpa.alloc(u8, 4 << 20);
        defer owner.gpa.free(staging);
        const start = owner.buffers.items.len;
        const bytes = owner.bytes;
        errdefer {
            while (owner.buffers.items.len > start) {
                var buf = owner.buffers.pop().?;
                buf.free();
            }
            owner.bytes = bytes;
        }
        const l = Loader{ .owner = owner, .d = d, .file = &file, .staging = staging, .rows = vocab_rank };
        const token_ids_ptr: u64 = if (token_ids_tensor) |tids| try l.uploadBytes(tids.bytes) else 0;
        var arrive_buf = try l.buffer(max_batch * 4);
        const zeroes: [max_batch * 4]u8 = @splat(0);
        try arrive_buf.upload(0, &zeroes);

        var hasher = std.hash.Wyhash.init(0);
        hasher.update(meta.pair_id);
        hasher.update(prefix);
        hasher.update(std.mem.asBytes(&@as(u8, @intFromBool(is_v2))));
        hasher.update(std.mem.asBytes(&@as(u32, @intCast(vocab_rank))));
        hasher.update(std.mem.asBytes(&bits));
        hasher.update(std.mem.asBytes(&k));
        hasher.update(std.mem.asBytes(&@as(u8, @intFromBool(w8))));
        const margin_bits: u32 = @bitCast(skip_margin);
        hasher.update(std.mem.asBytes(&margin_bits));
        hasher.update(std.mem.asBytes(&rescore_ctas));
        hasher.update(std.mem.asBytes(&@as(u32, blocks)));

        std.log.info(
            "dfly2 head: rank {d} loaded {s}_rank{d}.safetensors ({s}, vocab_rank={d}, bits={d}, k={d}, rescore_ctas={d}, stage2={s}, skip_margin={d:.2})",
            .{ rank, prefix, rank, meta.format, vocab_rank, bits, k, rescore_ctas, meta.stage2, skip_margin },
        );

        return .{
            .module = module,
            .scan = .{
                try module.function("tf_dfly_head_stage1_m1"),
                try module.function("tf_dfly_head_stage1_m2"),
                try module.function("tf_dfly_head_stage1_m3"),
                try module.function("tf_dfly_head_stage1_m4"),
                try module.function("tf_dfly_head_stage1_m5"),
            },
            .rescore_fn = try module.function("tf_dfly_head_rescore_top1_v2_kernel"),
            .low = try l.tensor("low", .u8, hidden / 4),
            .high = if (bits == 3) try l.tensor("high", .u8, hidden / 8) else 0,
            .scale = try l.tensor("scale", .f16, if (bits == 2) hidden / 64 else hidden / 32),
            .fine = try l.tensor("rescore", if (w8) .i8 else .bf16, hidden),
            .fine_scale = if (w8) try l.tensor("rescale", .f32, hidden / 128) else 0,
            .token_ids = token_ids_ptr,
            .partial = (try l.buffer(max_batch * blocks * 20)).ptr,
            .scratch_scores = (try l.buffer(max_batch * max_rescore_k * 4)).ptr,
            .arrive_count = arrive_buf.ptr,
            .vocab_rank = @intCast(vocab_rank),
            .base = if (is_v2) 0 else @intCast(rank * full_vocab_rank),
            .bits = bits,
            .k = k,
            .rescore_ctas = rescore_ctas,
            .skip_margin = skip_margin,
            .digest = hasher.final(),
        };
    }

    fn runBatch(h: *const Head, s: cuda.Stream, x: u64, m: usize, out_top1: u64, out_topk: u64, topk_stream: i32, top_k: i32) !void {
        try run(h.scan[m - 1], s, blocks, 1, 256, 0, .{ x, h.low, h.high, h.scale, h.partial, h.vocab_rank, h.bits });
        try run(h.rescore_fn, s, h.rescore_ctas, m, 256, 0, .{
            x,
            h.fine,
            h.fine_scale,
            h.partial,
            h.token_ids,
            h.scratch_scores,
            h.arrive_count,
            out_top1,
            out_topk,
            h.base,
            h.k,
            h.skip_margin,
            topk_stream,
            top_k,
        });
    }

    pub fn evalTop1(h: *const Head, s: cuda.Stream, x: u64, n: usize, out_top1: u64) !void {
        var first: usize = 0;
        while (first < n) : (first += max_batch) {
            const m: usize = @min(max_batch, n - first);
            try h.runBatch(s, x + first * hidden * 2, m, out_top1 + first * 16, 0, -1, 0);
        }
    }

    /// Evaluates 1 row `x_row` ([5120] BF16) and writes `top_k` (1..=4) descending
    /// 16-byte Top1 structs `{ f32 score, i32 global_id, f32 lse, i32 pad }` to `out_topk`.
    pub fn evalTopK(h: *const Head, s: cuda.Stream, x_row: u64, top_k: usize, out_topk: u64) !void {
        if (top_k < 1 or top_k > 4) return error.BadHeadTopK;
        try h.runBatch(s, x_row, 1, 0, out_topk, 0, @intCast(top_k));
    }

    /// Evaluates `n` rows (`n >= 2`) in a single batched pass (for `n <= 5`), writing
    /// `n` Top1 structs to `out_top1` and `top_k` (1..=4) descending Top1 structs for row 1
    /// to `out_row1_topk` with zero extra stage-1 or stage-2 DRAM reads.
    pub fn evalTop1WithRow1TopK(h: *const Head, s: cuda.Stream, x: u64, n: usize, out_top1: u64, top_k: usize, out_row1_topk: u64) !void {
        if (n < 2 or top_k < 1 or top_k > 4) return error.BadHeadTopK;
        const first_m: usize = @min(max_batch, n);
        try h.runBatch(s, x, first_m, out_top1, out_row1_topk, 1, @intCast(top_k));
        if (n > first_m) {
            try h.evalTop1(s, x + first_m * hidden * 2, n - first_m, out_top1 + first_m * 16);
        }
    }
};

const Loader = struct {
    owner: *Weights,
    d: *const cuda.Driver,
    file: *const st.File,
    staging: []u8,
    rows: usize,

    fn buffer(l: Loader, size: usize) !cuda.DeviceBuffer {
        var b = try cuda.DeviceBuffer.alloc(l.d, size);
        errdefer b.free();
        try l.owner.buffers.append(l.owner.gpa, b);
        l.owner.bytes += size;
        return b;
    }

    fn uploadBytes(l: Loader, data: []const u8) !u64 {
        var b = try l.buffer(data.len);
        var pos: usize = 0;
        while (pos < data.len) {
            const piece = l.staging[0..@min(l.staging.len, data.len - pos)];
            @memcpy(piece, data[pos..][0..piece.len]);
            try b.upload(pos, piece);
            pos += piece.len;
        }
        return b.ptr;
    }

    fn tensor(l: Loader, name: []const u8, dtype: st.DType, cols: usize) !u64 {
        const t = l.file.get(name) orelse return error.MissingHeadTensor;
        if (!t.is(dtype, &.{ l.rows, cols })) return error.BadHeadTensor;
        return l.uploadBytes(t.bytes);
    }
};

test "dfly2_head env parsing and validation" {
    try std.testing.expectEqualStrings("head", try parsePrefix(null));
    try std.testing.expectEqualStrings("head_s32k", try parsePrefix("head_s32k"));
    try std.testing.expectError(error.BadHeadPrefix, parsePrefix(""));
    try std.testing.expectError(error.BadHeadPrefix, parsePrefix("../evil"));
    try std.testing.expectError(error.BadHeadPrefix, parsePrefix("sub/head"));

    try std.testing.expectEqual(@as(i32, 64), try parseKOverride(null, 64));
    try std.testing.expectEqual(@as(i32, 16), try parseKOverride("16", 64));
    try std.testing.expectEqual(@as(i32, 32), try parseKOverride(" 32 ", 64));
    try std.testing.expectEqual(@as(i32, 64), try parseKOverride("64", 16));
    try std.testing.expectError(error.BadHeadFormat, parseKOverride("24", 64));
    try std.testing.expectError(error.BadHeadFormat, parseKOverride("abc", 64));

    try std.testing.expectEqual(@as(f32, 0.0), try parseSkipMargin(null));
    try std.testing.expectEqual(@as(f32, 0.0), try parseSkipMargin("0"));
    try std.testing.expectEqual(@as(f32, 3.5), try parseSkipMargin("3.5"));
    try std.testing.expectError(error.BadHeadFormat, parseSkipMargin("-0.1"));
    try std.testing.expectError(error.BadHeadFormat, parseSkipMargin("nan"));
    try std.testing.expectError(error.BadHeadFormat, parseSkipMargin("inf"));

    try std.testing.expectEqual(@as(u32, 16), rescoreGrid(16));
    try std.testing.expectEqual(@as(u32, 16), rescoreGrid(32));
    try std.testing.expectEqual(@as(u32, 16), rescoreGrid(64));

    var good_ids: [8]u8 = undefined;
    std.mem.writeInt(i32, good_ids[0..4], 0, .little);
    std.mem.writeInt(i32, good_ids[4..8], full_vocab - 1, .little);
    try validateTokenIds(&good_ids, 2);

    var neg_id: [4]u8 = undefined;
    std.mem.writeInt(i32, &neg_id, -1, .little);
    try std.testing.expectError(error.BadHeadTensor, validateTokenIds(&neg_id, 1));

    var oob_id: [4]u8 = undefined;
    std.mem.writeInt(i32, &oob_id, full_vocab, .little);
    try std.testing.expectError(error.BadHeadTensor, validateTokenIds(&oob_id, 1));
    try std.testing.expectError(error.BadHeadTensor, validateTokenIds(&.{}, 0));
}
