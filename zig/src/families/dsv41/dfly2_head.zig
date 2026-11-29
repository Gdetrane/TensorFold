//! Optional TP2 draft projection. Weights and scratch share the target weight
//! owner's lifetime. CUDA graphs hold only stable addresses and shape arguments.
const std = @import("std");
const cuda = @import("cuda");
const st = @import("core").safetensors;
const Weights = @import("weights.zig").Weights;
const run = @import("mxfp4.zig").run;

const hidden = 5120;
const vocab = 64640;
const blocks = 96;

pub const Head = struct {
    module: cuda.Module,
    scan: [4]cuda.Function,
    rescore_fn: cuda.Function,
    low: u64,
    high: u64,
    scale: u64,
    fine: u64,
    fine_scale: u64,
    partial: u64,
    base: i32,
    bits: i32,
    k: i32,
    digest: u64,

    pub fn load(owner: *Weights, d: *const cuda.Driver, io: std.Io, dir: []const u8, rank: u32, fatbin: []const u8) !Head {
        if (rank > 1 or owner.vocab_lo != rank * vocab or owner.vocab_hi != (rank + 1) * vocab)
            return error.BadHeadPartition;
        const path = try std.fmt.allocPrint(owner.gpa, "{s}/head_rank{d}.safetensors", .{ dir, rank });
        defer owner.gpa.free(path);
        var file = try st.File.open(owner.gpa, io, path);
        defer file.close(io);
        const Meta = struct { format: []const u8, rank: []const u8, bits: []const u8, k: []const u8, stage2: []const u8, pair_id: []const u8 };
        var parsed = try std.json.parseFromSlice(struct { __metadata__: Meta }, owner.gpa, file.map.memory[8..file.data], .{ .ignore_unknown_fields = true });
        defer parsed.deinit();
        const meta = parsed.value.__metadata__;
        const bits = try std.fmt.parseInt(i32, meta.bits, 10);
        const k = try std.fmt.parseInt(i32, meta.k, 10);
        const w8 = std.mem.eql(u8, meta.stage2, "w8");
        if (!std.mem.eql(u8, meta.format, "dfly2-twostage-v1") or
            try std.fmt.parseInt(u32, meta.rank, 10) != rank or (bits != 2 and bits != 3) or
            (k != 16 and k != 32 and k != 64) or (!w8 and !std.mem.eql(u8, meta.stage2, "bf16")) or meta.pair_id.len != 32)
            return error.BadHeadFormat;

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
        const l = Loader{ .owner = owner, .d = d, .file = &file, .staging = staging };
        const digest = std.hash.Wyhash.hash(0, meta.pair_id);
        return .{
            .module = module,
            .scan = .{
                try module.function("tf_dfly_head_stage1_m1"),
                try module.function("tf_dfly_head_stage1_m2"),
                try module.function("tf_dfly_head_stage1_m3"),
                try module.function("tf_dfly_head_stage1_m4"),
            },
            .rescore_fn = try module.function("tf_dfly_head_rescore_top1_kernel"),
            .low = try l.tensor("low", .u8, hidden / 4),
            .high = if (bits == 3) try l.tensor("high", .u8, hidden / 8) else 0,
            .scale = try l.tensor("scale", .f16, if (bits == 2) hidden / 64 else hidden / 32),
            .fine = try l.tensor("rescore", if (w8) .i8 else .bf16, hidden),
            .fine_scale = if (w8) try l.tensor("rescale", .f32, hidden / 128) else 0,
            .partial = (try l.buffer(4 * blocks * 20)).ptr,
            .base = @intCast(rank * vocab),
            .bits = bits,
            .k = k,
            .digest = std.hash.Wyhash.hash(digest, &.{ @intCast(bits), @intCast(k), @intFromBool(w8), blocks }),
        };
    }

    pub fn evalTop1(h: *const Head, s: cuda.Stream, x: u64, n: usize, out_top1: u64) !void {
        var first: usize = 0;
        while (first < n) : (first += 4) {
            const m: usize = @min(4, n - first);
            const input = x + first * hidden * 2;
            try run(h.scan[m - 1], s, blocks, 1, 256, 0, .{ input, h.low, h.high, h.scale, h.partial, @as(i32, vocab), h.bits });
            try run(h.rescore_fn, s, m, 1, 256, 0, .{ input, h.fine, h.fine_scale, h.partial, out_top1 + first * 16, h.base, h.k });
        }
    }
};

const Loader = struct {
    owner: *Weights,
    d: *const cuda.Driver,
    file: *const st.File,
    staging: []u8,

    fn buffer(l: Loader, size: usize) !cuda.DeviceBuffer {
        var b = try cuda.DeviceBuffer.alloc(l.d, size);
        errdefer b.free();
        try l.owner.buffers.append(l.owner.gpa, b);
        l.owner.bytes += size;
        return b;
    }

    fn tensor(l: Loader, name: []const u8, dtype: st.DType, cols: usize) !u64 {
        const t = l.file.get(name) orelse return error.MissingHeadTensor;
        if (!t.is(dtype, &.{ vocab, cols })) return error.BadHeadTensor;
        var b = try l.buffer(t.bytes.len);
        var pos: usize = 0;
        while (pos < t.bytes.len) {
            const piece = l.staging[0..@min(l.staging.len, t.bytes.len - pos)];
            @memcpy(piece, t.bytes[pos..][0..piece.len]);
            try b.upload(pos, piece);
            pos += piece.len;
        }
        return b.ptr;
    }
};
