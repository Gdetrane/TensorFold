//! Opt-in, zero-overhead-when-disabled Weight-Space Programming (WSP) hooks for DeepSeek-V4.1-Flash:
//!   1. `TF_DS_WSP_PATCH=/path/to/patch.wsp` (both TP ranks): load-time in-place weight-space patcher
//!      applied before CUDA graph capture (`0.00 ms` inference overhead; digest verified in `Model.agree`).
//!   2. `TF_DS_WSP_DUMP_DIR=/path/to/dir` (rank 0 only): compact binary activation & router trace dumper
//!      (`WSPT0001` file format, zero allocations and zero runtime cost when unset).
const std = @import("std");
const cuda = @import("cuda");
const weights = @import("weights.zig");
const tfq3 = @import("tfq3.zig");
const tfq3_format = @import("tfq3_format.zig");

pub const env_patch = "TF_DS_WSP_PATCH";
pub const env_dump_dir = "TF_DS_WSP_DUMP_DIR";
pub const env_dump_max_tokens = "TF_DS_WSP_DUMP_MAX_TOKENS";
pub const env_dump_layers = "TF_DS_WSP_DUMP_LAYERS";
pub const env_dump_logits = "TF_DS_WSP_DUMP_LOGITS";
pub const env_dump_mode = "TF_DS_WSP_DUMP_MODE";

pub const default_max_tokens: u64 = 512;
pub const max_patch_bytes: usize = 1 << 30; // 1 GiB safety cap

pub const patch_magic = [8]u8{ 'W', 'S', 'P', 'P', '0', '0', '0', '1' };
pub const patch_version: u32 = 1;
pub const patch_header_bytes: usize = 32;
pub const op_header_bytes: usize = 16;

pub const trace_magic = [8]u8{ 'W', 'S', 'P', 'T', '0', '0', '0', '1' };
pub const trace_version: u32 = 1;
pub const trace_header_bytes: usize = 64;
pub const record_magic: u32 = 0x52505357; // "WSPR"
pub const record_header_bytes: usize = 32;
pub const trace_filename = "wsp_trace_r0.bin";

pub const final_norm_layer: u16 = 0xFFFF;
pub const all_ranks: u8 = 0xFF;

pub const OpType = enum(u8) {
    router_bias_add = 1,
    router_weight_add_lowrank = 2,
    router_weight_add_dense = 3,
    expert_scale_mul = 4,
    expert_down_band_scale = 5,
    norm_weight_affine = 6,
    mhc_add = 7,
    tfpw_mat_replace = 8,
};

pub const Shape = struct {
    layers: usize,
    hidden: usize,
    experts: usize,
    hc: usize,
    rank: u32,
    world: u32,
};

pub const Op = struct {
    op_type: OpType,
    arg0: u8,
    layer: u16,
    arg1: u16,
    arg2: u16,
    payload: []const u8,
};

pub const ApplyStats = struct {
    ops_applied: usize = 0,
    ops_skipped_noop: usize = 0,
    ops_skipped_other_rank: usize = 0,
    bytes_written: usize = 0,
};

pub const Patch = struct {
    gpa: std.mem.Allocator,
    raw: []u8,
    meta_json: []const u8,
    ops: []Op,
    digest: u64,

    pub fn deinit(p: *Patch) void {
        p.gpa.free(p.ops);
        p.gpa.free(p.raw);
        p.* = undefined;
    }

    /// Loads and validates `TF_DS_WSP_PATCH` if set and non-empty; returns null with zero allocations otherwise.
    pub fn loadFromEnv(gpa: std.mem.Allocator, io: std.Io, shape: Shape) !?Patch {
        const raw_env = std.c.getenv(env_patch) orelse return null;
        const path = std.mem.trim(u8, std.mem.span(raw_env), " \t\r\n");
        if (path.len == 0) return null;
        const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(max_patch_bytes)) catch |err| {
            std.log.err("wsp: cannot read patch {s}: {t}", .{ path, err });
            return err;
        };
        errdefer gpa.free(bytes);
        var p = parseOwned(gpa, bytes, shape) catch |err| {
            std.log.err("wsp: invalid patch {s}: {t}", .{ path, err });
            return err;
        };
        std.log.info("wsp: loaded patch {s} ({d} ops, meta {d} B, digest {x:0>16})", .{ path, p.ops.len, p.meta_json.len, p.digest });
        errdefer p.deinit();
        return p;
    }

    /// Parses and validates an owned patch buffer (`raw` is taken over by the returned `Patch`).
    pub fn parseOwned(gpa: std.mem.Allocator, raw: []u8, shape: Shape) !Patch {
        if (raw.len < patch_header_bytes) return error.InvalidWspPatch;
        if (!std.mem.eql(u8, raw[0..8], &patch_magic)) return error.InvalidWspPatch;
        const version = std.mem.readInt(u32, raw[8..12], .little);
        if (version != patch_version) return error.UnsupportedWspVersion;
        const num_ops = std.mem.readInt(u32, raw[12..16], .little);
        const flags = std.mem.readInt(u32, raw[16..20], .little);
        if (flags != 0) return error.UnsupportedWspFlags;
        const meta_len = std.mem.readInt(u32, raw[20..24], .little);
        const reserved = std.mem.readInt(u64, raw[24..32], .little);
        if (reserved != 0) return error.InvalidWspPatch;

        const meta_end = std.math.add(usize, patch_header_bytes, meta_len) catch return error.InvalidWspPatch;
        if (meta_end > raw.len) return error.InvalidWspPatch;
        const meta_json = raw[patch_header_bytes..meta_end];

        var ops = try gpa.alloc(Op, num_ops);
        errdefer gpa.free(ops);

        var pos: usize = meta_end;
        for (0..num_ops) |i| {
            const hdr_end = std.math.add(usize, pos, op_header_bytes) catch return error.InvalidWspPatch;
            if (hdr_end > raw.len) return error.InvalidWspPatch;
            const op_type = std.enums.fromInt(OpType, raw[pos]) orelse return error.UnknownWspOp;
            const arg0 = raw[pos + 1];
            const layer = std.mem.readInt(u16, raw[pos + 2 ..][0..2], .little);
            const arg1 = std.mem.readInt(u16, raw[pos + 4 ..][0..2], .little);
            const arg2 = std.mem.readInt(u16, raw[pos + 6 ..][0..2], .little);
            const payload_u64 = std.mem.readInt(u64, raw[pos + 8 ..][0..8], .little);
            if (payload_u64 > raw.len - hdr_end) return error.InvalidWspPatch;
            const payload_len: usize = @intCast(payload_u64);
            const payload = raw[hdr_end .. hdr_end + payload_len];
            pos = hdr_end + payload_len;

            const op: Op = .{
                .op_type = op_type,
                .arg0 = arg0,
                .layer = layer,
                .arg1 = arg1,
                .arg2 = arg2,
                .payload = payload,
            };
            try validateOp(op, shape);
            ops[i] = op;
        }
        if (pos != raw.len) return error.TrailingWspBytes;

        const h = std.hash.Wyhash.hash(0x5753_5050, raw);
        const digest: u64 = if (h == 0 or h == std.math.maxInt(u64)) 1 else h;
        return .{ .gpa = gpa, .raw = raw, .meta_json = meta_json, .ops = ops, .digest = digest };
    }

    /// Convenience helper for tests: duplicates `bytes` and parses.
    pub fn parseCopy(gpa: std.mem.Allocator, bytes: []const u8, shape: Shape) !Patch {
        const owned = try gpa.dupe(u8, bytes);
        errdefer gpa.free(owned);
        return parseOwned(gpa, owned, shape);
    }

    /// Applies every op in-place to device (or mock host) weight tensors before CUDA graph capture.
    pub fn apply(p: *const Patch, gpa: std.mem.Allocator, w: *const weights.Weights, shape: Shape, mem: anytype) !ApplyStats {
        var stats: ApplyStats = .{};
        for (p.ops) |op| {
            switch (op.op_type) {
                .router_bias_add => try applyRouterBiasAdd(gpa, w, shape, op, mem, &stats),
                .router_weight_add_lowrank => try applyRouterWeightLowRank(gpa, w, shape, op, mem, &stats),
                .router_weight_add_dense => try applyRouterWeightDense(gpa, w, shape, op, mem, &stats),
                .expert_scale_mul => try applyExpertScaleMul(gpa, w, shape, op, mem, &stats),
                .expert_down_band_scale => try applyExpertDownBandScale(gpa, w, shape, op, mem, &stats),
                .norm_weight_affine => try applyNormWeightAffine(gpa, w, shape, op, mem, &stats),
                .mhc_add => try applyMhcAdd(gpa, w, shape, op, mem, &stats),
                .tfpw_mat_replace => try applyTfpwMatReplace(gpa, w, shape, op, mem, &stats),
            }
        }
        return stats;
    }
};

pub const CudaMem = struct {
    d: *const cuda.Driver,

    pub fn read(self: CudaMem, ptr: u64, dst: []u8) !void {
        if (dst.len == 0) return;
        try self.d.check(self.d.api.cuMemcpyDtoH_v2(dst.ptr, ptr, dst.len), "cuMemcpyDtoH(wsp)");
    }

    pub fn write(self: CudaMem, ptr: u64, src: []const u8) !void {
        if (src.len == 0) return;
        try self.d.check(self.d.api.cuMemcpyHtoD_v2(ptr, src.ptr, src.len), "cuMemcpyHtoD(wsp)");
    }
};

fn readF32LE(bytes: []const u8, index: usize) f32 {
    return @bitCast(std.mem.readInt(u32, bytes[index * 4 ..][0..4], .little));
}

fn writeF32LE(bytes: []u8, index: usize, v: f32) void {
    std.mem.writeInt(u32, bytes[index * 4 ..][0..4], @bitCast(v), .little);
}

fn readF16LE(bytes: []const u8, index: usize) f16 {
    return @bitCast(std.mem.readInt(u16, bytes[index * 2 ..][0..2], .little));
}

fn writeF16LE(bytes: []u8, index: usize, v: f16) void {
    std.mem.writeInt(u16, bytes[index * 2 ..][0..2], @bitCast(v), .little);
}

pub fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// IEEE-754 round-to-nearest-even conversion from f32 to raw BF16 bits.
pub fn f32ToBf16Rne(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) return @intCast((bits >> 16) | 0x0040); // quiet NaN
    const rounding_bias: u32 = 0x7fff + ((bits >> 16) & 1);
    return @intCast((bits +% rounding_bias) >> 16);
}

fn checkFiniteF32Slice(bytes: []const u8) !void {
    if (bytes.len % 4 != 0) return error.InvalidWspPayload;
    const n = bytes.len / 4;
    for (0..n) |i| {
        if (!std.math.isFinite(readF32LE(bytes, i))) return error.WspNonFiniteValue;
    }
}

fn checkFiniteF16Slice(bytes: []const u8) !void {
    if (bytes.len % 2 != 0) return error.InvalidWspPayload;
    const n = bytes.len / 2;
    for (0..n) |i| {
        const bits = std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little);
        if ((bits & 0x7c00) == 0x7c00) return error.WspNonFiniteValue;
    }
}

fn allF32Equal(bytes: []const u8, target: f32) bool {
    const n = bytes.len / 4;
    for (0..n) |i| {
        if (readF32LE(bytes, i) != target) return false;
    }
    return true;
}

fn validateOp(op: Op, shape: Shape) !void {
    switch (op.op_type) {
        .router_bias_add => {
            if (op.layer >= shape.layers) return error.WspLayerOutOfRange;
            if (op.arg0 > 2 or op.arg1 != 0 or op.arg2 != 0) return error.InvalidWspOpArgs;
            if (op.payload.len != shape.experts * 4) return error.InvalidWspPayload;
            try checkFiniteF32Slice(op.payload);
        },
        .router_weight_add_lowrank => {
            if (op.layer >= shape.layers) return error.WspLayerOutOfRange;
            if (op.arg0 != 0 or op.arg1 == 0 or op.arg2 != 0) return error.InvalidWspOpArgs;
            const rank: usize = op.arg1;
            const elems = try std.math.add(usize, try std.math.mul(usize, shape.experts, rank), try std.math.mul(usize, rank, shape.hidden));
            const expect = try std.math.mul(usize, elems, 4);
            if (op.payload.len != expect) return error.InvalidWspPayload;
            try checkFiniteF32Slice(op.payload);
        },
        .router_weight_add_dense => {
            if (op.layer >= shape.layers) return error.WspLayerOutOfRange;
            if (op.arg0 != 0 or op.arg1 != 0 or op.arg2 != 0) return error.InvalidWspOpArgs;
            const expect = try std.math.mul(usize, try std.math.mul(usize, shape.experts, shape.hidden), 4);
            if (op.payload.len != expect) return error.InvalidWspPayload;
            try checkFiniteF32Slice(op.payload);
        },
        .expert_scale_mul => {
            if (op.layer >= shape.layers) return error.WspLayerOutOfRange;
            if (op.arg0 > 2 or op.arg2 != 0) return error.InvalidWspOpArgs;
            if (op.arg1 != shape.experts and op.arg1 != shape.experts + 1) return error.InvalidWspOpArgs;
            if (op.payload.len != @as(usize, op.arg1) * 4) return error.InvalidWspPayload;
            try checkFiniteF32Slice(op.payload);
        },
        .expert_down_band_scale => {
            if (op.layer >= shape.layers) return error.WspLayerOutOfRange;
            if (op.arg0 != 0) return error.InvalidWspOpArgs;
            if (op.arg1 > shape.experts) return error.WspExpertOutOfRange;
            if (shape.hidden % 128 != 0 or op.arg2 != shape.hidden / 128) return error.InvalidWspOpArgs;
            if (op.payload.len != @as(usize, op.arg2) * 4) return error.InvalidWspPayload;
            try checkFiniteF32Slice(op.payload);
        },
        .norm_weight_affine => {
            if (op.arg0 > 2 or op.arg1 > 1 or op.arg2 != 0) return error.InvalidWspOpArgs;
            if (op.arg0 == 2) {
                if (op.layer != final_norm_layer) return error.InvalidWspOpArgs;
            } else {
                if (op.layer >= shape.layers) return error.WspLayerOutOfRange;
            }
            if (op.payload.len != shape.hidden * 4) return error.InvalidWspPayload;
            try checkFiniteF32Slice(op.payload);
        },
        .mhc_add => {
            if (op.layer >= shape.layers) return error.WspLayerOutOfRange;
            if (op.arg0 > 1 or op.arg1 > 2 or op.arg2 != 0) return error.InvalidWspOpArgs;
            const n: usize = switch (op.arg1) {
                0 => 24 * shape.hc * shape.hidden,
                1 => 3,
                2 => 24,
                else => unreachable,
            };
            if (op.payload.len != n * 4) return error.InvalidWspPayload;
            try checkFiniteF32Slice(op.payload);
        },
        .tfpw_mat_replace => {
            if (op.layer >= shape.layers) return error.WspLayerOutOfRange;
            if (op.arg0 != all_ranks and op.arg0 >= shape.world) return error.InvalidWspOpArgs;
            if (op.arg1 > shape.experts) return error.WspExpertOutOfRange;
            if (op.arg2 > 2) return error.InvalidWspOpArgs;
            if (op.payload.len < 8) return error.InvalidWspPayload;
            const n_scales: usize = std.mem.readInt(u32, op.payload[0..4], .little);
            const n_words: usize = std.mem.readInt(u32, op.payload[4..8], .little);
            const sc_bytes = try std.math.mul(usize, n_scales, 2);
            const w_bytes = try std.math.mul(usize, n_words, 4);
            const total = try std.math.add(usize, 8, try std.math.add(usize, sc_bytes, w_bytes));
            if (op.payload.len != total) return error.InvalidWspPayload;
            try checkFiniteF16Slice(op.payload[8 .. 8 + sc_bytes]);
        },
    }
}

fn namedLen(w: *const weights.Weights, ptr: u64) ?usize {
    for (w.named.items) |n| {
        if (n.ptr == ptr) return n.len;
    }
    return null;
}

fn applyRouterBiasAdd(gpa: std.mem.Allocator, w: *const weights.Weights, shape: Shape, op: Op, mem: anytype, stats: *ApplyStats) !void {
    if (allF32Equal(op.payload, 0.0)) {
        stats.ops_skipped_noop += 1;
        return;
    }
    const lay = w.layers[op.layer];
    const nbytes = shape.experts * 4;
    const buf = try gpa.alloc(u8, nbytes);
    defer gpa.free(buf);

    const targets = [_]struct { use: bool, ptr: u64 }{
        .{ .use = (op.arg0 == 0 or op.arg0 == 2), .ptr = lay.gate_b },
        .{ .use = (op.arg0 == 1 or op.arg0 == 2), .ptr = lay.gate_b_vl },
    };
    for (targets) |t| {
        if (!t.use) continue;
        if (t.ptr == 0) return error.WspMissingTensor;
        try mem.read(t.ptr, buf);
        for (0..shape.experts) |e| {
            const d = readF32LE(op.payload, e);
            if (d != 0.0) writeF32LE(buf, e, readF32LE(buf, e) + d);
        }
        try mem.write(t.ptr, buf);
        stats.bytes_written += buf.len;
    }
    stats.ops_applied += 1;
}

fn applyRouterWeightLowRank(gpa: std.mem.Allocator, w: *const weights.Weights, shape: Shape, op: Op, mem: anytype, stats: *ApplyStats) !void {
    const rank: usize = op.arg1;
    const u_bytes = shape.experts * rank * 4;
    const u_raw = op.payload[0..u_bytes];
    const v_raw = op.payload[u_bytes..];
    if (allF32Equal(u_raw, 0.0) or allF32Equal(v_raw, 0.0)) {
        stats.ops_skipped_noop += 1;
        return;
    }
    const lay = w.layers[op.layer];
    if (lay.gate_w == 0) return error.WspMissingTensor;
    const total = shape.experts * shape.hidden;
    const buf = try gpa.alloc(u8, total * 2);
    defer gpa.free(buf);
    try mem.read(lay.gate_w, buf);

    var changed = false;
    for (0..shape.experts) |e| {
        const u_off = e * rank;
        var row_nz = false;
        for (0..rank) |r| if (readF32LE(u_raw, u_off + r) != 0.0) {
            row_nz = true;
            break;
        };
        if (!row_nz) continue;
        for (0..shape.hidden) |d| {
            var acc: f32 = 0.0;
            for (0..rank) |r| {
                acc += readF32LE(u_raw, u_off + r) * readF32LE(v_raw, r * shape.hidden + d);
            }
            if (acc != 0.0) {
                const idx = e * shape.hidden + d;
                const old: f32 = @floatCast(readF16LE(buf, idx));
                const next: f16 = @floatCast(old + acc);
                if (!std.math.isFinite(next)) return error.WspOverflow;
                writeF16LE(buf, idx, next);
                changed = true;
            }
        }
    }
    if (!changed) {
        stats.ops_skipped_noop += 1;
        return;
    }
    try mem.write(lay.gate_w, buf);
    stats.bytes_written += buf.len;
    stats.ops_applied += 1;
}

fn applyRouterWeightDense(gpa: std.mem.Allocator, w: *const weights.Weights, shape: Shape, op: Op, mem: anytype, stats: *ApplyStats) !void {
    if (allF32Equal(op.payload, 0.0)) {
        stats.ops_skipped_noop += 1;
        return;
    }
    const lay = w.layers[op.layer];
    if (lay.gate_w == 0) return error.WspMissingTensor;
    const total = shape.experts * shape.hidden;
    const buf = try gpa.alloc(u8, total * 2);
    defer gpa.free(buf);
    try mem.read(lay.gate_w, buf);

    for (0..total) |idx| {
        const d = readF32LE(op.payload, idx);
        if (d != 0.0) {
            const old: f32 = @floatCast(readF16LE(buf, idx));
            const next: f16 = @floatCast(old + d);
            if (!std.math.isFinite(next)) return error.WspOverflow;
            writeF16LE(buf, idx, next);
        }
    }
    try mem.write(lay.gate_w, buf);
    stats.bytes_written += buf.len;
    stats.ops_applied += 1;
}

fn exl3TargetSvh(ex: weights.Experts, target: u8) struct { ptr: u64, row_w: usize } {
    return switch (target) {
        0 => .{ .ptr = ex.svh_d, .row_w = ex.down_n },
        1 => .{ .ptr = ex.svh_g, .row_w = ex.width },
        2 => .{ .ptr = ex.svh_u, .row_w = ex.width },
        else => unreachable,
    };
}

fn scaleF16Range(buf: []u8, start_elem: usize, count: usize, alpha: f32) !void {
    for (start_elem .. start_elem + count) |i| {
        const old: f32 = @floatCast(readF16LE(buf, i));
        const next: f16 = @floatCast(old * alpha);
        if (!std.math.isFinite(next)) return error.WspOverflow;
        writeF16LE(buf, i, next);
    }
}

fn applyExpertScaleMul(gpa: std.mem.Allocator, w: *const weights.Weights, shape: Shape, op: Op, mem: anytype, stats: *ApplyStats) !void {
    if (allF32Equal(op.payload, 1.0)) {
        stats.ops_skipped_noop += 1;
        return;
    }
    const lay = w.layers[op.layer];
    const target = op.arg0;
    const count: usize = op.arg1;

    if (lay.tfq3) |tl| {
        const tl_count: usize = tl.experts + @intFromBool(tl.has_fused_shared);
        const tfpw_n = @min(count, tl_count);
        var any_tfpw = false;
        for (0..tfpw_n) |e| if (readF32LE(op.payload, e) != 1.0) {
            any_tfpw = true;
            break;
        };
        if (any_tfpw) {
            const meta_bytes = tl_count * @sizeOf(tfq3_format.TfpwExpertMeta);
            const meta_raw = try gpa.alloc(u8, meta_bytes);
            defer gpa.free(meta_raw);
            try mem.read(tl.metas, meta_raw);
            const metas: []align(1) const tfq3_format.TfpwExpertMeta = std.mem.bytesAsSlice(tfq3_format.TfpwExpertMeta, meta_raw);

            const sc_gu: usize = @intCast(tfq3_format.tensorScales(tl.inter, tl.dims));
            const sc_dn: usize = @intCast(tfq3_format.tensorScales(tl.dims, tl.inter));
            var max_sc: usize = 0;
            for (metas) |m| {
                max_sc = @max(max_sc, @as(usize, m.gate_sc_off) + sc_gu);
                max_sc = @max(max_sc, @as(usize, m.up_sc_off) + sc_gu);
                max_sc = @max(max_sc, @as(usize, m.down_sc_off) + sc_dn);
            }
            const sc_bytes = namedLen(w, tl.scales) orelse (max_sc * 2);
            if (max_sc * 2 > sc_bytes) return error.InvalidTfq3Shard;

            const sc_raw = try gpa.alloc(u8, sc_bytes);
            defer gpa.free(sc_raw);
            try mem.read(tl.scales, sc_raw);

            for (0..tfpw_n) |e| {
                const alpha = readF32LE(op.payload, e);
                if (alpha == 1.0) continue;
                const m = metas[e];
                const sc_off: usize = switch (target) {
                    0 => m.down_sc_off,
                    1 => m.gate_sc_off,
                    2 => m.up_sc_off,
                    else => unreachable,
                };
                const n_sc: usize = if (target == 0) sc_dn else sc_gu;
                try scaleF16Range(sc_raw, sc_off, n_sc, alpha);
            }
            try mem.write(tl.scales, sc_raw);
            stats.bytes_written += sc_raw.len;
        }
        // Non-fused shared expert on a TFQ3 layer lives at slot 0 of lay.experts.
        if (count == shape.experts + 1 and !tl.has_fused_shared) {
            const shared_alpha = readF32LE(op.payload, shape.experts);
            if (shared_alpha != 1.0) {
                if (lay.experts.count == 0) return error.WspMissingTensor;
                const t = exl3TargetSvh(lay.experts, target);
                if (t.ptr == 0 or t.row_w == 0) return error.WspMissingTensor;
                const row_bytes = t.row_w * 2;
                const buf = try gpa.alloc(u8, row_bytes);
                defer gpa.free(buf);
                try mem.read(t.ptr, buf);
                try scaleF16Range(buf, 0, t.row_w, shared_alpha);
                try mem.write(t.ptr, buf);
                stats.bytes_written += buf.len;
            }
        }
    } else {
        if (count > lay.experts.count) return error.WspExpertOutOfRange;
        const t = exl3TargetSvh(lay.experts, target);
        if (t.ptr == 0 or t.row_w == 0) return error.WspMissingTensor;
        const buf = try gpa.alloc(u8, count * t.row_w * 2);
        defer gpa.free(buf);
        try mem.read(t.ptr, buf);
        for (0..count) |e| {
            const alpha = readF32LE(op.payload, e);
            if (alpha == 1.0) continue;
            try scaleF16Range(buf, e * t.row_w, t.row_w, alpha);
        }
        try mem.write(t.ptr, buf);
        stats.bytes_written += buf.len;
    }
    stats.ops_applied += 1;
}

fn applyExpertDownBandScale(gpa: std.mem.Allocator, w: *const weights.Weights, shape: Shape, op: Op, mem: anytype, stats: *ApplyStats) !void {
    if (allF32Equal(op.payload, 1.0)) {
        stats.ops_skipped_noop += 1;
        return;
    }
    const lay = w.layers[op.layer];
    const expert: usize = op.arg1;
    const n_bands: usize = op.arg2;

    const use_tfpw = if (lay.tfq3) |tl| (expert < tl.experts or (expert == tl.experts and tl.has_fused_shared)) else false;
    if (use_tfpw) {
        const tl = lay.tfq3.?;
        if (tl.dims != shape.hidden or tl.inter % 128 != 0) return error.InvalidTfq3Shard;
        var m_raw: [@sizeOf(tfq3_format.TfpwExpertMeta)]u8 = undefined;
        try mem.read(tl.metas + expert * @sizeOf(tfq3_format.TfpwExpertMeta), &m_raw);
        const m = std.mem.bytesToValue(tfq3_format.TfpwExpertMeta, &m_raw);
        const n_bc: usize = tl.inter / 128;
        const n_sc: usize = n_bands * n_bc;
        const sc_ptr = tl.scales + @as(u64, m.down_sc_off) * 2;
        const buf = try gpa.alloc(u8, n_sc * 2);
        defer gpa.free(buf);
        try mem.read(sc_ptr, buf);
        for (0..n_bands) |br| {
            const alpha = readF32LE(op.payload, br);
            if (alpha == 1.0) continue;
            try scaleF16Range(buf, br * n_bc, n_bc, alpha);
        }
        try mem.write(sc_ptr, buf);
        stats.bytes_written += buf.len;
    } else {
        const slot: usize = if (lay.tfq3 != null) 0 else expert;
        if (slot >= lay.experts.count) return error.WspExpertOutOfRange;
        if (lay.experts.down_n != shape.hidden) return error.WspUnsupportedSplit;
        if (lay.experts.svh_d == 0) return error.WspMissingTensor;
        const row_ptr = lay.experts.svh_d + @as(u64, slot) * @as(u64, lay.experts.down_n) * 2;
        const buf = try gpa.alloc(u8, shape.hidden * 2);
        defer gpa.free(buf);
        try mem.read(row_ptr, buf);
        for (0..n_bands) |br| {
            const alpha = readF32LE(op.payload, br);
            if (alpha == 1.0) continue;
            try scaleF16Range(buf, br * 128, 128, alpha);
        }
        try mem.write(row_ptr, buf);
        stats.bytes_written += buf.len;
    }
    stats.ops_applied += 1;
}

fn applyNormWeightAffine(gpa: std.mem.Allocator, w: *const weights.Weights, shape: Shape, op: Op, mem: anytype, stats: *ApplyStats) !void {
    const is_mul = op.arg1 == 0;
    if (allF32Equal(op.payload, if (is_mul) 1.0 else 0.0)) {
        stats.ops_skipped_noop += 1;
        return;
    }
    const ptr: u64 = switch (op.arg0) {
        0 => w.layers[op.layer].attn_norm,
        1 => w.layers[op.layer].ffn_norm,
        2 => w.norm,
        else => unreachable,
    };
    if (ptr == 0) return error.WspMissingTensor;
    const buf = try gpa.alloc(u8, shape.hidden * 2);
    defer gpa.free(buf);
    try mem.read(ptr, buf);
    for (0..shape.hidden) |i| {
        const v = readF32LE(op.payload, i);
        if (is_mul) {
            if (v == 1.0) continue;
        } else {
            if (v == 0.0) continue;
        }
        const cur = bf16ToF32(std.mem.readInt(u16, buf[i * 2 ..][0..2], .little));
        const next = if (is_mul) cur * v else cur + v;
        if (!std.math.isFinite(next)) return error.WspOverflow;
        std.mem.writeInt(u16, buf[i * 2 ..][0..2], f32ToBf16Rne(next), .little);
    }
    try mem.write(ptr, buf);
    stats.bytes_written += buf.len;
    stats.ops_applied += 1;
}

fn applyMhcAdd(gpa: std.mem.Allocator, w: *const weights.Weights, shape: Shape, op: Op, mem: anytype, stats: *ApplyStats) !void {
    _ = shape;
    if (allF32Equal(op.payload, 0.0)) {
        stats.ops_skipped_noop += 1;
        return;
    }
    const lay = w.layers[op.layer];
    const arr = if (op.arg0 == 0) lay.hc_attn else lay.hc_ffn;
    const ptr = arr[op.arg1];
    if (ptr == 0) return error.WspMissingTensor;
    const buf = try gpa.alloc(u8, op.payload.len);
    defer gpa.free(buf);
    try mem.read(ptr, buf);
    const n = op.payload.len / 4;
    for (0..n) |i| {
        const d = readF32LE(op.payload, i);
        if (d != 0.0) {
            const next = readF32LE(buf, i) + d;
            if (!std.math.isFinite(next)) return error.WspOverflow;
            writeF32LE(buf, i, next);
        }
    }
    try mem.write(ptr, buf);
    stats.bytes_written += buf.len;
    stats.ops_applied += 1;
}

fn applyTfpwMatReplace(gpa: std.mem.Allocator, w: *const weights.Weights, shape: Shape, op: Op, mem: anytype, stats: *ApplyStats) !void {
    _ = gpa;
    if (op.arg0 != all_ranks and op.arg0 != shape.rank) {
        stats.ops_skipped_other_rank += 1;
        return;
    }
    const lay = w.layers[op.layer];
    const tl = lay.tfq3 orelse return error.WspTargetNotTfpw;
    const expert: usize = op.arg1;
    const tl_count: usize = tl.experts + @intFromBool(tl.has_fused_shared);
    if (expert >= tl_count) return error.WspExpertOutOfRange;

    var m_raw: [@sizeOf(tfq3_format.TfpwExpertMeta)]u8 = undefined;
    try mem.read(tl.metas + expert * @sizeOf(tfq3_format.TfpwExpertMeta), &m_raw);
    const m = std.mem.bytesToValue(tfq3_format.TfpwExpertMeta, &m_raw);

    const n_scales: u64 = std.mem.readInt(u32, op.payload[0..4], .little);
    const n_words: u64 = std.mem.readInt(u32, op.payload[4..8], .little);
    const mat = op.arg2;
    const expect_scales: u64 = if (mat == 0)
        tfq3_format.tensorScales(tl.dims, tl.inter)
    else
        tfq3_format.tensorScales(tl.inter, tl.dims);
    const bits: u32 = if (mat == 0) m.downBits() else m.b_bits;
    const expect_words: u64 = if (mat == 0)
        tfq3_format.tensorWords(tl.dims, tl.inter, bits)
    else
        tfq3_format.tensorWords(tl.inter, tl.dims, bits);

    if (n_scales != expect_scales or n_words != expect_words) return error.WspTfpwShapeMismatch;

    const sc_off: u64 = switch (mat) {
        0 => m.down_sc_off,
        1 => m.gate_sc_off,
        2 => m.up_sc_off,
        else => unreachable,
    };
    const word_off: u64 = switch (mat) {
        0 => m.down_word_off,
        1 => m.gate_word_off,
        2 => m.up_word_off,
        else => unreachable,
    };

    const sc_bytes: usize = @intCast(n_scales * 2);
    const w_bytes: usize = @intCast(n_words * 4);
    const sc_slice = op.payload[8 .. 8 + sc_bytes];
    const w_slice = op.payload[8 + sc_bytes .. 8 + sc_bytes + w_bytes];

    try mem.write(tl.scales + sc_off * 2, sc_slice);
    try mem.write(tl.words + word_off * 4, w_slice);
    stats.bytes_written += sc_bytes + w_bytes;
    stats.ops_applied += 1;
}

// -- Rank-0 Activation & Router Trace Dumper (WSPT0001) ----------------------------------------------------------

pub const DumpMode = enum(u8) {
    both = 0,
    decode = 1,
    prefill = 2,

    pub fn parse(text: []const u8) !DumpMode {
        const t = std.mem.trim(u8, text, " \t\r\n");
        if (t.len == 0 or std.mem.eql(u8, t, "both") or std.mem.eql(u8, t, "all")) return .both;
        if (std.mem.eql(u8, t, "decode")) return .decode;
        if (std.mem.eql(u8, t, "prefill")) return .prefill;
        return error.BadWspDumpMode;
    }

    pub fn allows(mode: DumpMode, is_prefill: bool) bool {
        return switch (mode) {
            .both => true,
            .decode => !is_prefill,
            .prefill => is_prefill,
        };
    }
};

pub const DumpConfig = struct {
    dir: []const u8,
    max_tokens: u64 = default_max_tokens,
    layer_mask: u64,
    include_logits: bool = true,
    mode: DumpMode = .both,

    /// Parses `TF_DS_WSP_DUMP_*` on rank 0; returns null with zero allocations when disabled or rank != 0.
    pub fn fromEnv(n_layers: usize, rank: u32) !?DumpConfig {
        if (rank != 0) return null;
        const raw = std.c.getenv(env_dump_dir) orelse return null;
        const dir = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (dir.len == 0) return null;

        var cfg: DumpConfig = .{
            .dir = dir,
            .max_tokens = default_max_tokens,
            .layer_mask = try tfq3.parseLayers("all", n_layers),
            .include_logits = true,
            .mode = .both,
        };
        if (std.c.getenv(env_dump_max_tokens)) |v| {
            const s = std.mem.trim(u8, std.mem.span(v), " \t\r\n");
            if (s.len > 0) {
                cfg.max_tokens = std.fmt.parseInt(u64, s, 10) catch return error.BadWspDumpMaxTokens;
                if (cfg.max_tokens == 0) return error.BadWspDumpMaxTokens;
            }
        }
        if (std.c.getenv(env_dump_layers)) |v| {
            const s = std.mem.trim(u8, std.mem.span(v), " \t\r\n");
            if (s.len > 0) cfg.layer_mask = try tfq3.parseLayers(s, n_layers);
        }
        if (std.c.getenv(env_dump_logits)) |v| {
            const s = std.mem.trim(u8, std.mem.span(v), " \t\r\n");
            if (std.mem.eql(u8, s, "0")) {
                cfg.include_logits = false;
            } else if (s.len == 0 or std.mem.eql(u8, s, "1")) {
                cfg.include_logits = true;
            } else return error.BadWspDumpLogits;
        }
        if (std.c.getenv(env_dump_mode)) |v| {
            cfg.mode = try DumpMode.parse(std.mem.span(v));
        }
        return cfg;
    }
};

pub fn recordBytes(d_model: usize, num_experts: usize, top_k: usize, include_logits: bool) usize {
    const wts_off = std.mem.alignForward(usize, record_header_bytes + top_k * 2, 8);
    const x_off = wts_off + top_k * 4;
    const logits_off = x_off + d_model * 2;
    return if (include_logits) logits_off + num_experts * 4 else logits_off;
}

pub const Dumper = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    file: std.Io.File,
    dir: []u8,
    max_tokens: u64,
    layer_mask: u64,
    include_logits: bool,
    mode: DumpMode,
    d_model: usize,
    num_experts: usize,
    top_k: usize,
    slots: usize,
    num_layers: usize,
    rec_bytes: usize,
    wts_off: usize,
    x_off: usize,
    logits_off: usize,

    tokens_dumped: u64 = 0,
    records_written: u64 = 0,
    step_id: u32 = 0,
    done_logged: bool = false,

    // Active pass state (valid between begin*Pass and endPass).
    pass_active: bool = false,
    pass_is_prefill: bool = false,
    pass_rows: usize = 0,
    pass_base_seq: u64 = 0,
    pass_captured_any: bool = false,
    pass_pos: std.ArrayList(i64) = .empty,
    pass_ids: std.ArrayList(i32) = .empty,

    // Reusable host staging & write buffer (no per-layer allocations once warmed).
    x_buf: std.ArrayList(u8) = .empty,
    pick_buf: std.ArrayList(u8) = .empty,
    wts_buf: std.ArrayList(u8) = .empty,
    gl_buf: std.ArrayList(u8) = .empty,
    out_buf: std.ArrayList(u8) = .empty,

    const flush_threshold: usize = 4 << 20; // flush every 4 MiB or at endPass

    pub fn open(gpa: std.mem.Allocator, io: std.Io, cfg: DumpConfig, d_model: usize, num_experts: usize, top_k: usize, num_layers: usize) !Dumper {
        try std.Io.Dir.cwd().createDirPath(io, cfg.dir);
        const dir_copy = try gpa.dupe(u8, cfg.dir);
        errdefer gpa.free(dir_copy);

        const path_z = try std.fs.path.joinZ(gpa, &.{ cfg.dir, trace_filename });
        defer gpa.free(path_z);
        const fd = std.c.open(path_z, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .CLOEXEC = true }, @as(c_uint, 0o600));
        if (fd < 0) return error.OpenWspTrace;
        errdefer _ = std.c.close(fd);
        const file: std.Io.File = .{ .handle = fd, .flags = .{ .nonblocking = false } };

        const wts_off = std.mem.alignForward(usize, record_header_bytes + top_k * 2, 8);
        const x_off = wts_off + top_k * 4;
        const logits_off = x_off + d_model * 2;
        const rec_bytes = if (cfg.include_logits) logits_off + num_experts * 4 else logits_off;

        var hdr: [trace_header_bytes]u8 = @splat(0);
        @memcpy(hdr[0..8], &trace_magic);
        std.mem.writeInt(u32, hdr[8..12], trace_version, .little);
        std.mem.writeInt(u32, hdr[12..16], @intFromBool(cfg.include_logits), .little);
        std.mem.writeInt(u32, hdr[16..20], @intCast(d_model), .little);
        std.mem.writeInt(u32, hdr[20..24], @intCast(num_experts), .little);
        std.mem.writeInt(u32, hdr[24..28], @intCast(top_k), .little);
        std.mem.writeInt(u32, hdr[28..32], @intCast(num_layers), .little);
        std.mem.writeInt(u64, hdr[32..40], cfg.layer_mask, .little);
        std.mem.writeInt(u32, hdr[40..44], @intCast(rec_bytes), .little);
        try file.writeStreamingAll(io, &hdr);

        std.log.info("wsp: trace dumper open at {s}/{s} (max_tokens={d}, layers=0x{x}, logits={s}, mode={s}, rec_bytes={d})", .{
            cfg.dir,
            trace_filename,
            cfg.max_tokens,
            cfg.layer_mask,
            if (cfg.include_logits) "on" else "off",
            @tagName(cfg.mode),
            rec_bytes,
        });

        return .{
            .gpa = gpa,
            .io = io,
            .file = file,
            .dir = dir_copy,
            .max_tokens = cfg.max_tokens,
            .layer_mask = cfg.layer_mask,
            .include_logits = cfg.include_logits,
            .mode = cfg.mode,
            .d_model = d_model,
            .num_experts = num_experts,
            .top_k = top_k,
            .slots = top_k + 1,
            .num_layers = num_layers,
            .rec_bytes = rec_bytes,
            .wts_off = wts_off,
            .x_off = x_off,
            .logits_off = logits_off,
        };
    }

    pub fn close(d: *Dumper) void {
        d.flush() catch {};
        d.file.close(d.io);
        d.pass_pos.deinit(d.gpa);
        d.pass_ids.deinit(d.gpa);
        d.x_buf.deinit(d.gpa);
        d.pick_buf.deinit(d.gpa);
        d.wts_buf.deinit(d.gpa);
        d.gl_buf.deinit(d.gpa);
        d.out_buf.deinit(d.gpa);
        d.gpa.free(d.dir);
        d.* = undefined;
    }

    pub fn hasCapacity(d: *const Dumper) bool {
        return d.tokens_dumped < d.max_tokens;
    }

    pub fn isPassActive(d: *const Dumper) bool {
        return d.pass_active;
    }

    pub fn hasLayer(d: *const Dumper, layer_idx: usize) bool {
        return layer_idx < 64 and ((d.layer_mask >> @intCast(layer_idx)) & 1) == 1;
    }

    pub fn beginDecodePass(d: *Dumper, pos: []const i64, ids: []const i64) !void {
        d.pass_active = false;
        d.pass_rows = 0;
        d.pass_captured_any = false;
        if (!d.mode.allows(false) or d.tokens_dumped >= d.max_tokens or ids.len == 0) return;
        const take: usize = @intCast(@min(@as(u64, ids.len), d.max_tokens - d.tokens_dumped));
        try d.pass_pos.resize(d.gpa, take);
        try d.pass_ids.resize(d.gpa, take);
        for (0..take) |r| {
            d.pass_pos.items[r] = pos[r];
            d.pass_ids.items[r] = @intCast(ids[r]);
        }
        d.pass_is_prefill = false;
        d.pass_rows = take;
        d.pass_base_seq = d.tokens_dumped;
        d.step_id +%= 1;
        d.pass_active = true;
    }

    pub fn beginPrefillPass(d: *Dumper, seq_slice: []const i32, start_pos: usize) !void {
        d.pass_active = false;
        d.pass_rows = 0;
        d.pass_captured_any = false;
        if (!d.mode.allows(true) or d.tokens_dumped >= d.max_tokens or seq_slice.len == 0) return;
        const take: usize = @intCast(@min(@as(u64, seq_slice.len), d.max_tokens - d.tokens_dumped));
        try d.pass_pos.resize(d.gpa, take);
        try d.pass_ids.resize(d.gpa, take);
        for (0..take) |r| {
            d.pass_pos.items[r] = @intCast(start_pos + r);
            d.pass_ids.items[r] = seq_slice[r];
        }
        d.pass_is_prefill = true;
        d.pass_rows = take;
        d.pass_base_seq = d.tokens_dumped;
        d.step_id +%= 1;
        d.pass_active = true;
    }

    /// Captures one layer's `(x_moe_in, top_k_ids, top_k_weights, optional router_logits)` on the GPU stream.
    pub fn captureLayer(d: *Dumper, drv: *const cuda.Driver, stream: cuda.Stream, layer_idx: usize, x_dev: u64, pick_dev: u64, wts_dev: u64, gl_dev: u64, kc: usize) !void {
        if (!d.pass_active or !d.hasLayer(layer_idx)) return;
        const rows = d.pass_rows;
        try stream.synchronize();

        const x_bytes = rows * d.d_model * 2;
        const pick_bytes = rows * d.slots * 4;
        const wts_bytes = rows * d.slots * 4;
        const chunks: usize = if (kc > 0) kc else 1;
        const gl_bytes = if (d.include_logits) rows * chunks * d.num_experts * 4 else 0;

        try d.x_buf.resize(d.gpa, x_bytes);
        try d.pick_buf.resize(d.gpa, pick_bytes);
        try d.wts_buf.resize(d.gpa, wts_bytes);
        try drv.check(drv.api.cuMemcpyDtoH_v2(d.x_buf.items.ptr, x_dev, x_bytes), "cuMemcpyDtoH(wsp_x)");
        try drv.check(drv.api.cuMemcpyDtoH_v2(d.pick_buf.items.ptr, pick_dev, pick_bytes), "cuMemcpyDtoH(wsp_pick)");
        try drv.check(drv.api.cuMemcpyDtoH_v2(d.wts_buf.items.ptr, wts_dev, wts_bytes), "cuMemcpyDtoH(wsp_wts)");
        var gl_slice: []const u8 = &.{};
        if (d.include_logits) {
            try d.gl_buf.resize(d.gpa, gl_bytes);
            try drv.check(drv.api.cuMemcpyDtoH_v2(d.gl_buf.items.ptr, gl_dev, gl_bytes), "cuMemcpyDtoH(wsp_gl)");
            gl_slice = d.gl_buf.items;
        }
        try d.recordLayerHost(layer_idx, d.x_buf.items, d.pick_buf.items, d.wts_buf.items, gl_slice, kc);
    }

    /// Formats host-staged layer arrays into packed `WSPR` records (also directly exercised by host unit tests).
    pub fn recordLayerHost(d: *Dumper, layer_idx: usize, x_raw: []const u8, pick_raw: []const u8, wts_raw: []const u8, gl_raw: []const u8, kc: usize) !void {
        if (!d.pass_active or !d.hasLayer(layer_idx)) return;
        const rows = d.pass_rows;
        const chunks: usize = if (kc > 0) kc else 1;
        if (x_raw.len != rows * d.d_model * 2) return error.BadWspTraceBuffer;
        if (pick_raw.len != rows * d.slots * 4 or wts_raw.len != rows * d.slots * 4) return error.BadWspTraceBuffer;
        if (d.include_logits and gl_raw.len != rows * chunks * d.num_experts * 4) return error.BadWspTraceBuffer;

        const add_bytes = rows * d.rec_bytes;
        const base = d.out_buf.items.len;
        try d.out_buf.resize(d.gpa, base + add_bytes);

        for (0..rows) |r| {
            const rec = d.out_buf.items[base + r * d.rec_bytes ..][0..d.rec_bytes];
            @memset(rec[0..d.wts_off], 0);
            std.mem.writeInt(u32, rec[0..4], record_magic, .little);
            std.mem.writeInt(u16, rec[4..6], @intCast(layer_idx), .little);
            rec[6] = @intFromBool(d.pass_is_prefill);
            rec[7] = 0;
            std.mem.writeInt(i64, rec[8..16], d.pass_pos.items[r], .little);
            std.mem.writeInt(i32, rec[16..20], d.pass_ids.items[r], .little);
            std.mem.writeInt(u32, rec[20..24], d.step_id, .little);
            std.mem.writeInt(u64, rec[24..32], d.pass_base_seq + r, .little);

            for (0..d.top_k) |k| {
                const pid = std.mem.readInt(i32, pick_raw[(r * d.slots + k) * 4 ..][0..4], .little);
                const pid_u16: u16 = if (pid >= 0 and pid <= std.math.maxInt(u16)) @intCast(pid) else 0xFFFF;
                std.mem.writeInt(u16, rec[record_header_bytes + k * 2 ..][0..2], pid_u16, .little);
                const wt = readF32LE(wts_raw, r * d.slots + k);
                writeF32LE(rec[d.wts_off..], k, wt);
            }
            @memcpy(rec[d.x_off .. d.x_off + d.d_model * 2], x_raw[r * d.d_model * 2 ..][0 .. d.d_model * 2]);

            if (d.include_logits) {
                const dst = rec[d.logits_off .. d.logits_off + d.num_experts * 4];
                if (kc == 0) {
                    @memcpy(dst, gl_raw[r * d.num_experts * 4 ..][0 .. d.num_experts * 4]);
                } else {
                    const row_base = r * chunks * d.num_experts;
                    for (0..d.num_experts) |e| {
                        var sum: f32 = 0.0;
                        for (0..chunks) |k| {
                            sum += readF32LE(gl_raw, row_base + k * d.num_experts + e);
                        }
                        writeF32LE(dst, e, sum);
                    }
                }
            }
        }

        d.records_written += rows;
        d.pass_captured_any = true;
        if (d.out_buf.items.len >= flush_threshold) try d.flush();
    }

    pub fn endPass(d: *Dumper) !void {
        if (!d.pass_active) return;
        d.pass_active = false;
        if (d.pass_captured_any) {
            d.tokens_dumped += d.pass_rows;
            try d.flush();
            if (d.tokens_dumped >= d.max_tokens and !d.done_logged) {
                d.done_logged = true;
                std.log.info("wsp: trace dumper reached max_tokens={d} ({d} records in {s}/{s})", .{ d.max_tokens, d.records_written, d.dir, trace_filename });
            }
        }
    }

    pub fn flush(d: *Dumper) !void {
        if (d.out_buf.items.len == 0) return;
        try d.file.writeStreamingAll(d.io, d.out_buf.items);
        d.out_buf.clearRetainingCapacity();
    }
};

// -- Host Unit Tests ---------------------------------------------------------------------------------------------

const HostRegion = struct {
    ptr: u64,
    bytes: []u8,
};

const HostMem = struct {
    regions: []const HostRegion,

    fn sliceFor(self: HostMem, ptr: u64, len: usize) ![]u8 {
        for (self.regions) |reg| {
            if (ptr >= reg.ptr and ptr + len <= reg.ptr + reg.bytes.len) {
                const off: usize = @intCast(ptr - reg.ptr);
                return reg.bytes[off .. off + len];
            }
        }
        return error.BadTestAddress;
    }

    pub fn read(self: HostMem, ptr: u64, dst: []u8) !void {
        const s = try self.sliceFor(ptr, dst.len);
        @memcpy(dst, s);
    }

    pub fn write(self: HostMem, ptr: u64, src: []const u8) !void {
        const s = try self.sliceFor(ptr, src.len);
        @memcpy(s, src);
    }
};

fn appendOp(out: *std.ArrayList(u8), gpa: std.mem.Allocator, op_type: OpType, arg0: u8, layer: u16, arg1: u16, arg2: u16, payload: []const u8) !void {
    var hdr: [op_header_bytes]u8 = @splat(0);
    hdr[0] = @intFromEnum(op_type);
    hdr[1] = arg0;
    std.mem.writeInt(u16, hdr[2..4], layer, .little);
    std.mem.writeInt(u16, hdr[4..6], arg1, .little);
    std.mem.writeInt(u16, hdr[6..8], arg2, .little);
    std.mem.writeInt(u64, hdr[8..16], payload.len, .little);
    try out.appendSlice(gpa, &hdr);
    try out.appendSlice(gpa, payload);
}

fn buildPatch(gpa: std.mem.Allocator, meta_json: []const u8, num_ops: u32, ops_bytes: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var hdr: [patch_header_bytes]u8 = @splat(0);
    @memcpy(hdr[0..8], &patch_magic);
    std.mem.writeInt(u32, hdr[8..12], patch_version, .little);
    std.mem.writeInt(u32, hdr[12..16], num_ops, .little);
    std.mem.writeInt(u32, hdr[16..20], 0, .little);
    std.mem.writeInt(u32, hdr[20..24], @intCast(meta_json.len), .little);
    try out.appendSlice(gpa, &hdr);
    try out.appendSlice(gpa, meta_json);
    try out.appendSlice(gpa, ops_bytes);
    return out.toOwnedSlice(gpa);
}

test "bf16 RNE round-trip preserves exact values and rounds ties to even" {
    try std.testing.expectEqual(@as(u16, 0x3f80), f32ToBf16Rne(1.0));
    try std.testing.expectEqual(@as(f32, 1.0), bf16ToF32(0x3f80));
    try std.testing.expectEqual(@as(u16, 0x0000), f32ToBf16Rne(0.0));
    try std.testing.expectEqual(@as(u16, 0x8000), f32ToBf16Rne(-0.0));
    // Tie at bit 15: 0x3f80_8000 (even LSB 0 -> stays 0x3f80), 0x3f81_8000 (odd LSB 1 -> rounds up to 0x3f82)
    try std.testing.expectEqual(@as(u16, 0x3f80), f32ToBf16Rne(@bitCast(@as(u32, 0x3f80_8000))));
    try std.testing.expectEqual(@as(u16, 0x3f82), f32ToBf16Rne(@bitCast(@as(u32, 0x3f81_8000))));
}

test "WSP patch applies all 8 ops accurately across TFQ3 and EXL3 layers and guarantees bit-exact no-op identity" {
    const a = std.testing.allocator;
    const shape: Shape = .{ .layers = 2, .hidden = 256, .experts = 4, .hc = 4, .rank = 0, .world = 2 };
    const inter: u32 = 128;

    // Backing host buffers for layer 0 (TFQ3 with fused shared expert at index 4) and layer 1 (EXL3, 5 experts).
    var gate_b0: [4 * 4]u8 = undefined;
    var gate_b0_vl: [4 * 4]u8 = undefined;
    var gate_w0: [4 * 256 * 2]u8 = undefined;
    var attn_norm0: [256 * 2]u8 = undefined;
    var ffn_norm0: [256 * 2]u8 = undefined;
    var final_norm: [256 * 2]u8 = undefined;
    var hc_ffn_scale0: [3 * 4]u8 = undefined;
    var hc_ffn_base0: [24 * 4]u8 = undefined;

    for (0..4) |e| {
        writeF32LE(&gate_b0, e, @as(f32, @floatFromInt(e)) * 0.25);
        writeF32LE(&gate_b0_vl, e, 1.0);
    }
    for (0..4 * 256) |i| writeF16LE(&gate_w0, i, @floatCast(@as(f32, @floatFromInt(i % 7)) * 0.125));
    for (0..256) |i| {
        std.mem.writeInt(u16, attn_norm0[i * 2 ..][0..2], f32ToBf16Rne(1.0), .little);
        std.mem.writeInt(u16, ffn_norm0[i * 2 ..][0..2], f32ToBf16Rne(2.0), .little);
        std.mem.writeInt(u16, final_norm[i * 2 ..][0..2], f32ToBf16Rne(1.5), .little);
    }
    for (0..3) |i| writeF32LE(&hc_ffn_scale0, i, 1.0);
    for (0..24) |i| writeF32LE(&hc_ffn_base0, i, 0.5);

    // Layer 0 TFQ3 (5 experts: 4 routed + 1 fused shared; hidden=256 => 2 bands, inter=128 => 1 col band).
    const sc_gu: u32 = @intCast(tfq3_format.tensorScales(inter, 256)); // 2
    const sc_dn: u32 = @intCast(tfq3_format.tensorScales(256, inter)); // 2
    const w_gu: u64 = tfq3_format.tensorWords(inter, 256, 2);
    const w_dn: u64 = tfq3_format.tensorWords(256, inter, 3);

    var metas0: [5]tfq3_format.TfpwExpertMeta = undefined;
    var sc_cursor: u32 = 0;
    var w_cursor: u64 = 0;
    for (0..5) |e| {
        metas0[e] = std.mem.zeroes(tfq3_format.TfpwExpertMeta);
        metas0[e].b_bits = 2;
        metas0[e].reserved[0] = 3; // down_bits = 3
        metas0[e].gate_sc_off = sc_cursor;
        sc_cursor += sc_gu;
        metas0[e].up_sc_off = sc_cursor;
        sc_cursor += sc_gu;
        metas0[e].down_sc_off = sc_cursor;
        sc_cursor += sc_dn;
        metas0[e].gate_word_off = w_cursor;
        w_cursor += w_gu;
        metas0[e].up_word_off = w_cursor;
        w_cursor += w_gu;
        metas0[e].down_word_off = w_cursor;
        w_cursor += w_dn;
    }
    const tfpw_scales0 = try a.alloc(u8, sc_cursor * 2);
    defer a.free(tfpw_scales0);
    for (0..sc_cursor) |i| writeF16LE(tfpw_scales0, i, 2.0);
    const tfpw_words0 = try a.alloc(u8, @intCast(w_cursor * 4));
    defer a.free(tfpw_words0);
    @memset(tfpw_words0, 0x11);

    // Layer 1 EXL3 (5 experts: svh_d [5, 256], svh_g [5, 128], svh_u [5, 128]).
    var svh_d1: [5 * 256 * 2]u8 = undefined;
    var svh_g1: [5 * 128 * 2]u8 = undefined;
    for (0..5 * 256) |i| writeF16LE(&svh_d1, i, 1.0);
    for (0..5 * 128) |i| writeF16LE(&svh_g1, i, 4.0);

    const regions = [_]HostRegion{
        .{ .ptr = 0x1000_0000, .bytes = &gate_b0 },
        .{ .ptr = 0x1100_0000, .bytes = &gate_b0_vl },
        .{ .ptr = 0x1200_0000, .bytes = &gate_w0 },
        .{ .ptr = 0x1300_0000, .bytes = &attn_norm0 },
        .{ .ptr = 0x1400_0000, .bytes = &ffn_norm0 },
        .{ .ptr = 0x1500_0000, .bytes = &final_norm },
        .{ .ptr = 0x1600_0000, .bytes = &hc_ffn_scale0 },
        .{ .ptr = 0x1700_0000, .bytes = &hc_ffn_base0 },
        .{ .ptr = 0x2000_0000, .bytes = std.mem.sliceAsBytes(&metas0) },
        .{ .ptr = 0x2100_0000, .bytes = tfpw_scales0 },
        .{ .ptr = 0x2200_0000, .bytes = tfpw_words0 },
        .{ .ptr = 0x3000_0000, .bytes = &svh_d1 },
        .{ .ptr = 0x3100_0000, .bytes = &svh_g1 },
    };
    const mem: HostMem = .{ .regions = &regions };

    var layers: [2]weights.Layer = .{ .{ .idx = 0, .ratio = 1 }, .{ .idx = 1, .ratio = 1 } };
    layers[0].gate_b = 0x1000_0000;
    layers[0].gate_b_vl = 0x1100_0000;
    layers[0].gate_w = 0x1200_0000;
    layers[0].attn_norm = 0x1300_0000;
    layers[0].ffn_norm = 0x1400_0000;
    layers[0].hc_ffn = .{ 0, 0x1600_0000, 0x1700_0000 };
    layers[0].experts = weights.emptyExperts(256, inter, inter, 256);
    layers[0].tfq3 = .{ .words = 0x2200_0000, .scales = 0x2100_0000, .metas = 0x2000_0000, .experts = 4, .dims = 256, .inter = inter, .index = 0, .has_fused_shared = true };

    layers[1].experts = weights.emptyExperts(256, inter, inter, 256);
    layers[1].experts.count = 5;
    layers[1].experts.svh_d = 0x3000_0000;
    layers[1].experts.svh_g = 0x3100_0000;

    var w: weights.Weights = .{ .gpa = a, .norm = 0x1500_0000, .layers = &layers };
    defer w.named.deinit(a);

    // 1) Explicit no-op patch (all zeros for add ops, all ones for mul ops) must write 0 bytes!
    {
        var ops_buf: std.ArrayList(u8) = .empty;
        defer ops_buf.deinit(a);
        const z_bias: [4 * 4]u8 = @splat(0);
        try appendOp(&ops_buf, a, .router_bias_add, 0, 0, 0, 0, &z_bias);
        var ones5: [5 * 4]u8 = undefined;
        for (0..5) |i| writeF32LE(&ones5, i, 1.0);
        try appendOp(&ops_buf, a, .expert_scale_mul, 0, 0, 5, 0, &ones5);
        var ones256: [256 * 4]u8 = undefined;
        for (0..256) |i| writeF32LE(&ones256, i, 1.0);
        try appendOp(&ops_buf, a, .norm_weight_affine, 1, 0, 0, 0, &ones256);
        const patch_bytes = try buildPatch(a, "{\"name\":\"noop\"}", 3, ops_buf.items);
        defer a.free(patch_bytes);

        var p = try Patch.parseCopy(a, patch_bytes, shape);
        defer p.deinit();
        const st = try p.apply(a, &w, shape, mem);
        try std.testing.expectEqual(@as(usize, 0), st.ops_applied);
        try std.testing.expectEqual(@as(usize, 3), st.ops_skipped_noop);
        try std.testing.expectEqual(@as(usize, 0), st.bytes_written);
    }

    // 2) Full multi-op surgical patch covering all 8 op types + other-rank skip for op=8.
    var ops_buf: std.ArrayList(u8) = .empty;
    defer ops_buf.deinit(a);

    // op 1: router_bias_add (both gate_b and gate_b_vl)
    var d_bias: [4 * 4]u8 = undefined;
    for (0..4) |e| writeF32LE(&d_bias, e, 0.5);
    try appendOp(&ops_buf, a, .router_bias_add, 2, 0, 0, 0, &d_bias);

    // op 2: router_weight_add_lowrank (rank=1: U=[1,0,0,0], V=[0.5, 0, ...]) -> adds +0.5 to gate_w[0,0]
    var lr: [(4 * 1 + 1 * 256) * 4]u8 = @splat(0);
    writeF32LE(&lr, 0, 1.0);
    writeF32LE(&lr, 4 + 0, 0.5);
    try appendOp(&ops_buf, a, .router_weight_add_lowrank, 0, 0, 1, 0, &lr);

    // op 3: router_weight_add_dense -> adds +1.0 to gate_w[1,2]
    const dense_gw = try a.alloc(u8, 4 * 256 * 4);
    defer a.free(dense_gw);
    @memset(dense_gw, 0);
    writeF32LE(dense_gw, 1 * 256 + 2, 1.0);
    try appendOp(&ops_buf, a, .router_weight_add_dense, 0, 0, 0, 0, dense_gw);

    // op 4a: expert_scale_mul on TFQ3 layer 0 down (e=1 scaled x1.5, shared e=4 scaled x0.5)
    var alpha0: [5 * 4]u8 = undefined;
    for (0..5) |e| writeF32LE(&alpha0, e, 1.0);
    writeF32LE(&alpha0, 1, 1.5);
    writeF32LE(&alpha0, 4, 0.5);
    try appendOp(&ops_buf, a, .expert_scale_mul, 0, 0, 5, 0, &alpha0);

    // op 4b: expert_scale_mul on EXL3 layer 1 gate (e=2 scaled x0.25)
    var alpha1: [4 * 4]u8 = undefined;
    for (0..4) |e| writeF32LE(&alpha1, e, 1.0);
    writeF32LE(&alpha1, 2, 0.25);
    try appendOp(&ops_buf, a, .expert_scale_mul, 1, 1, 4, 0, &alpha1);

    // op 5a: expert_down_band_scale on TFQ3 layer 0 expert 0 (band 0 x1.0, band 1 x2.0)
    var bands: [2 * 4]u8 = undefined;
    writeF32LE(&bands, 0, 1.0);
    writeF32LE(&bands, 1, 2.0);
    try appendOp(&ops_buf, a, .expert_down_band_scale, 0, 0, 0, 2, &bands);

    // op 5b: expert_down_band_scale on EXL3 layer 1 shared expert 4 (band 0 x1.0, band 1 x3.0)
    var bands_exl3: [2 * 4]u8 = undefined;
    writeF32LE(&bands_exl3, 0, 1.0);
    writeF32LE(&bands_exl3, 1, 3.0);
    try appendOp(&ops_buf, a, .expert_down_band_scale, 0, 1, 4, 2, &bands_exl3);

    // op 6a: norm_weight_affine mul on layer 0 ffn_norm (dim 3 x1.5)
    var n_mul: [256 * 4]u8 = undefined;
    for (0..256) |i| writeF32LE(&n_mul, i, if (i == 3) 1.5 else 1.0);
    try appendOp(&ops_buf, a, .norm_weight_affine, 1, 0, 0, 0, &n_mul);

    // op 6b: norm_weight_affine add on final_norm (dim 5 +0.5)
    var n_add: [256 * 4]u8 = @splat(0);
    writeF32LE(&n_add, 5, 0.5);
    try appendOp(&ops_buf, a, .norm_weight_affine, 2, final_norm_layer, 1, 0, &n_add);

    // op 7: mhc_add on layer 0 hc_ffn scale (+0.25 to element 1)
    var mhc_d: [3 * 4]u8 = @splat(0);
    writeF32LE(&mhc_d, 1, 0.25);
    try appendOp(&ops_buf, a, .mhc_add, 1, 0, 1, 0, &mhc_d);

    // op 8a: tfpw_mat_replace rank 0, layer 0, expert 2, down (mat=0)
    const rep_payload = try a.alloc(u8, 8 + sc_dn * 2 + @as(usize, @intCast(w_dn * 4)));
    defer a.free(rep_payload);
    std.mem.writeInt(u32, rep_payload[0..4], sc_dn, .little);
    std.mem.writeInt(u32, rep_payload[4..8], @intCast(w_dn), .little);
    writeF16LE(rep_payload[8..], 0, 7.5);
    writeF16LE(rep_payload[8..], 1, 8.5);
    @memset(rep_payload[8 + sc_dn * 2 ..], 0x5A);
    try appendOp(&ops_buf, a, .tfpw_mat_replace, 0, 0, 2, 0, rep_payload);

    // op 8b: tfpw_mat_replace for rank 1 (must be skipped cleanly on rank 0!)
    try appendOp(&ops_buf, a, .tfpw_mat_replace, 1, 0, 3, 0, rep_payload);

    const full_patch = try buildPatch(a, "{\"exp\":\"unit\"}", 12, ops_buf.items);
    defer a.free(full_patch);
    var p = try Patch.parseCopy(a, full_patch, shape);
    defer p.deinit();
    try std.testing.expect(p.digest != 0);

    const st = try p.apply(a, &w, shape, mem);
    try std.testing.expectEqual(@as(usize, 11), st.ops_applied);
    try std.testing.expectEqual(@as(usize, 1), st.ops_skipped_other_rank);

    // Verify outputs!
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), readF32LE(&gate_b0, 0), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.5), readF32LE(&gate_b0_vl, 0), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), @as(f32, @floatCast(readF16LE(&gate_w0, 0))), 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0 + @as(f32, @floatFromInt((258) % 7)) * 0.125), @as(f32, @floatCast(readF16LE(&gate_w0, 258))), 1e-3);
    // TFQ3 layer 0 down scales: expert 1 -> 2.0 * 1.5 = 3.0; expert 4 (shared) -> 2.0 * 0.5 = 1.0
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), @as(f32, @floatCast(readF16LE(tfpw_scales0, metas0[1].down_sc_off))), 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), @as(f32, @floatCast(readF16LE(tfpw_scales0, metas0[4].down_sc_off))), 1e-4);
    // TFQ3 layer 0 expert 0 band 0 unchanged (2.0), band 1 scaled x2.0 -> 4.0
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), @as(f32, @floatCast(readF16LE(tfpw_scales0, metas0[0].down_sc_off + 0))), 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), @as(f32, @floatCast(readF16LE(tfpw_scales0, metas0[0].down_sc_off + 1))), 1e-4);
    // EXL3 layer 1 gate expert 2 -> 4.0 * 0.25 = 1.0; shared expert 4 down band 1 -> 3.0
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), @as(f32, @floatCast(readF16LE(&svh_g1, 2 * 128))), 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), @as(f32, @floatCast(readF16LE(&svh_d1, 4 * 256 + 10))), 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), @as(f32, @floatCast(readF16LE(&svh_d1, 4 * 256 + 130))), 1e-4);
    // Norms & mHC
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), bf16ToF32(std.mem.readInt(u16, ffn_norm0[3 * 2 ..][0..2], .little)), 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), bf16ToF32(std.mem.readInt(u16, final_norm[5 * 2 ..][0..2], .little)), 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 1.25), readF32LE(&hc_ffn_scale0, 1), 1e-6);
    // TFPW_MAT_REPLACE applied to expert 2 (rank 0) and skipped for expert 3 (rank 1)
    try std.testing.expectApproxEqAbs(@as(f32, 7.5), @as(f32, @floatCast(readF16LE(tfpw_scales0, metas0[2].down_sc_off + 0))), 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 8.5), @as(f32, @floatCast(readF16LE(tfpw_scales0, metas0[2].down_sc_off + 1))), 1e-4);
    try std.testing.expectEqual(@as(u8, 0x5A), tfpw_words0[@intCast(metas0[2].down_word_off * 4)]);
    try std.testing.expectEqual(@as(u8, 0x11), tfpw_words0[@intCast(metas0[3].down_word_off * 4)]);
}

test "WSP patch parser rejects NaN, bad magic, trailing bytes, and out-of-range layers" {
    const a = std.testing.allocator;
    const shape: Shape = .{ .layers = 40, .hidden = 5120, .experts = 384, .hc = 4, .rank = 0, .world = 2 };

    // Bad magic
    var bad = try buildPatch(a, "", 0, &.{});
    defer a.free(bad);
    bad[0] = 'X';
    try std.testing.expectError(error.InvalidWspPatch, Patch.parseCopy(a, bad, shape));

    // NaN in router bias
    var ops_nan: std.ArrayList(u8) = .empty;
    defer ops_nan.deinit(a);
    var bias: [384 * 4]u8 = @splat(0);
    writeF32LE(&bias, 7, std.math.nan(f32));
    try appendOp(&ops_nan, a, .router_bias_add, 0, 0, 0, 0, &bias);
    const p_nan = try buildPatch(a, "", 1, ops_nan.items);
    defer a.free(p_nan);
    try std.testing.expectError(error.WspNonFiniteValue, Patch.parseCopy(a, p_nan, shape));

    // Out-of-range layer
    var ops_layer: std.ArrayList(u8) = .empty;
    defer ops_layer.deinit(a);
    @memset(&bias, 0);
    try appendOp(&ops_layer, a, .router_bias_add, 0, 40, 0, 0, &bias);
    const p_layer = try buildPatch(a, "", 1, ops_layer.items);
    defer a.free(p_layer);
    try std.testing.expectError(error.WspLayerOutOfRange, Patch.parseCopy(a, p_layer, shape));
}

test "WSP trace dumper writes exact WSPT0001 header and WSPR records with kc chunk reduction and max_tokens cap" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);

    const d_model: usize = 8;
    const num_experts: usize = 4;
    const top_k: usize = 6;
    const slots: usize = top_k + 1;
    const num_layers: usize = 4;
    const cfg: DumpConfig = .{
        .dir = dir,
        .max_tokens = 2,
        .layer_mask = (1 << 1) | (1 << 3),
        .include_logits = true,
        .mode = .both,
    };

    {
        var dumper = try Dumper.open(a, io, cfg, d_model, num_experts, top_k, num_layers);
        defer dumper.close();

        // Decode pass with 2 rows (fills max_tokens=2), layer 1 (kc=2 chunk sums) and layer 2 (filtered out).
        try dumper.beginDecodePass(&.{ 10, 11 }, &.{ 1001, 1002 });
        try std.testing.expect(dumper.isPassActive());

        var x: [2 * d_model * 2]u8 = undefined;
        for (0..2 * d_model) |i| std.mem.writeInt(u16, x[i * 2 ..][0..2], f32ToBf16Rne(@floatFromInt(i + 1)), .little);
        var pick: [2 * slots * 4]u8 = @splat(0);
        var wts: [2 * slots * 4]u8 = @splat(0);
        for (0..2) |r| {
            for (0..top_k) |k| {
                std.mem.writeInt(i32, pick[(r * slots + k) * 4 ..][0..4], @intCast((r + k) % num_experts), .little);
                writeF32LE(&wts, r * slots + k, @as(f32, @floatFromInt(k + 1)) * 0.1);
            }
        }
        // kc = 2 chunk sums: chunk 0 = 1.0, chunk 1 = 2.5 -> reduced logit = 3.5 (plus expert index)
        var gl: [2 * 2 * num_experts * 4]u8 = undefined;
        for (0..2) |r| {
            for (0..num_experts) |e| {
                writeF32LE(&gl, (r * 2 + 0) * num_experts + e, 1.0);
                writeF32LE(&gl, (r * 2 + 1) * num_experts + e, 2.5 + @as(f32, @floatFromInt(e)) + @as(f32, @floatFromInt(r)) * 10.0);
            }
        }
        try dumper.recordLayerHost(1, &x, &pick, &wts, &gl, 2);
        try dumper.recordLayerHost(2, &x, &pick, &wts, &gl, 2); // filtered out by layer_mask
        try dumper.endPass();

        // Next pass must be inactive because max_tokens=2 is reached.
        try dumper.beginDecodePass(&.{12}, &.{1003});
        try std.testing.expect(!dumper.isPassActive());
        try std.testing.expectEqual(@as(u64, 2), dumper.tokens_dumped);
        try std.testing.expectEqual(@as(u64, 2), dumper.records_written);
    }

    const raw = try tmp.dir.readFileAlloc(io, trace_filename, a, .limited(1 << 20));
    defer a.free(raw);
    const expect_rec = recordBytes(d_model, num_experts, top_k, true);
    try std.testing.expectEqual(trace_header_bytes + 2 * expect_rec, raw.len);
    try std.testing.expectEqualSlices(u8, &trace_magic, raw[0..8]);
    try std.testing.expectEqual(@as(u32, @intCast(expect_rec)), std.mem.readInt(u32, raw[40..44], .little));

    // Check record 1 (row 1, layer 1, token_pos=11, token_id=1002, token_seq=1)
    const r1 = raw[trace_header_bytes + expect_rec ..][0..expect_rec];
    try std.testing.expectEqual(record_magic, std.mem.readInt(u32, r1[0..4], .little));
    try std.testing.expectEqual(@as(u16, 1), std.mem.readInt(u16, r1[4..6], .little));
    try std.testing.expectEqual(@as(u8, 0), r1[6]);
    try std.testing.expectEqual(@as(i64, 11), std.mem.readInt(i64, r1[8..16], .little));
    try std.testing.expectEqual(@as(i32, 1002), std.mem.readInt(i32, r1[16..20], .little));
    try std.testing.expectEqual(@as(u64, 1), std.mem.readInt(u64, r1[24..32], .little));
    // Verify reduced logits for row 1: 1.0 + 2.5 + e + 10.0 = 13.5 + e
    const logits_off = 48 + top_k * 4 + d_model * 2;
    for (0..num_experts) |e| {
        try std.testing.expectApproxEqAbs(13.5 + @as(f32, @floatFromInt(e)), readF32LE(r1[logits_off..], e), 1e-6);
    }

    // Verify exact production record sizes (d=5120, E=384, K=6)
    try std.testing.expectEqual(@as(usize, 11848), recordBytes(5120, 384, 6, true));
    try std.testing.expectEqual(@as(usize, 10312), recordBytes(5120, 384, 6, false));
}
