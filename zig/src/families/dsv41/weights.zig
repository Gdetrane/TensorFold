//! One rank's weights on the GPU in the served engine's layouts (weights.py, exl3/linear.py, exl3/experts.py): EXL3
//! linears in strips, each layer's experts in one trellis buffer with pointer, width and scale tables, the rest as the
//! loader keeps it. Every device tensor is listed by the Python engine's name for digests against its weights.
const std = @import("std");
const cuda = @import("cuda");
const dense3 = @import("exl3_dense3.zig");
const exl3_linear = @import("exl3_linear.zig");
const Config = @import("config.zig").Config;
const plan = @import("plan.zig");
const rank_cache = @import("rank_cache.zig");
const checkpoint = @import("checkpoint.zig");
const dio = @import("core").direct_io;
const tfq3 = @import("tfq3.zig");

/// The largest stretch of the rank cache read whole for one layer's experts.
const max_span = 4 << 30;
/// The size of one direct read within such a stretch.
const span_piece = 64 << 20;

/// An EXL3 linear in strips (or the size-preserving dense3 layout when lanes is true): words int32 [N/128, K/16, 8, 8 * bits], fp16 suh [K] and svh [N].
/// plan_n: the N its decode plan is made for, when not n: a 2D node's column part of a TP2 slice keeps that slice's
/// plan (linear.py pinned plans), so its columns sum in the slice's K order.
/// plain: a mixed pack's float linear (EAQ v1.1 stores 27 indexer/compressor linears as BF16 `.weight`): its BF16
/// [N, K] bytes, with words, suh and svh 0. A plain linear runs through cuBLAS (`cublas.Blas.linearBf16`) instead of
/// the EXL3 kernels; the same image still serves packs whose every linear is EXL3.
pub const Linear = struct { words: u64, suh: u64, svh: u64, k: u32, n: u32, k2: u32, plan_n: u32 = 0, plain: u64 = 0, lanes: bool = false };

/// A layer's routed experts and its shared expert (the last entry), as exl3_experts.prepare lays them out. On a 2D node
/// (exl3/experts2d.py prepare) gate / up hold its intermediate blocks (width of the half's down_k) and down its
/// output columns (down_n of dims) over the half's whole intermediate.
pub const Experts = struct {
    trellis: u64, // gate trellises of every expert, then up, then down (pack_trellises)
    gate_ptr: u64, // int64 [E]
    up_ptr: u64,
    down_ptr: u64,
    gate_k2: u64, // int32 [E]: half-bits a value
    up_k2: u64,
    down_k2: u64,
    suh_g: u64, // fp16 [E, D]
    suh_u: u64,
    svh_g: u64, // fp16 [E, I]
    svh_u: u64,
    suh_d: u64, // fp16 [E, I]: down's input signs on the gate / up blocks here
    svh_d: u64, // fp16 [E, down_n]
    count: u32,
    dims: u32,
    width: u32,
    k2_gu: [2]u32,
    k2_d: [2]u32,
    down_k: u32, // down's K: the rank's whole intermediate (width but on a 2D node)
    down_n: u32, // down's output columns here (dims but on a 2D node)
    shared_gate: [2]u64 = .{ 0, 0 }, // the shared expert's gate trellis: its first byte and length (the paced L2 prefetch)
    shared_up: [2]u64 = .{ 0, 0 }, // its up and down trellises the same way (the served "moe" fork reads all three)
    shared_down: [2]u64 = .{ 0, 0 },
};

pub fn emptyExperts(dims: usize, width: usize, down_k: usize, down_n: usize) Experts {
    return .{
        .trellis = 0,
        .gate_ptr = 0,
        .up_ptr = 0,
        .down_ptr = 0,
        .gate_k2 = 0,
        .up_k2 = 0,
        .down_k2 = 0,
        .suh_g = 0,
        .suh_u = 0,
        .svh_g = 0,
        .svh_u = 0,
        .suh_d = 0,
        .svh_d = 0,
        .count = 0,
        .dims = @intCast(dims),
        .width = @intCast(width),
        .k2_gu = .{ 0, 0 },
        .k2_d = .{ 0, 0 },
        .down_k = @intCast(down_k),
        .down_n = @intCast(down_n),
    };
}

pub const Layer = struct {
    idx: u32,
    ratio: u8,
    hc_attn: [3]u64 = .{ 0, 0, 0 }, // fn [24, hc * d] f32, scale [3], base [24]
    hc_ffn: [3]u64 = .{ 0, 0, 0 },
    attn_norm: u64 = 0,
    ffn_norm: u64 = 0,
    wq_a: Linear = undefined,
    q_norm: u64 = 0,
    wq_b: Linear = undefined, // this rank's heads' columns
    wkv: Linear = undefined,
    kv_norm: u64 = 0,
    sink: u64 = 0, // this rank's heads, f32
    wo_a: [4]Linear = undefined, // this rank's groups
    groups: u32 = 4, // wo_a's entries loaded: the rank's groups, its pair's half of them on a 2D node
    wo_b: Linear = undefined, // this rank's groups' input rows (a 2D node: its pair's output columns of them)
    comp_wkv: ?Linear = null,
    comp_wgate: ?Linear = null,
    comp_norm: u64 = 0,
    idx_wq_b: ?Linear = null,
    idx_proj: u64 = 0, // [idx_heads, d] f32
    idx_proj_h: u64 = 0, // the same in fp16 (Model.__init__)
    idx_wk: ?Linear = null,
    idx_k_norm: u64 = 0,
    gate_w: u64 = 0, // [E, d] f16
    gate_b: u64 = 0, // [E] f32
    gate_b_vl: u64 = 0, // [E] f32: the routing bias of image-span tokens (the checkpoint's extra gate_bias_vl)
    experts: Experts = undefined, // a TFQ3 layer (tfq3 set): its shared expert alone, count 1
    tfq3: ?tfq3.Layer = null, // arm T: the routed experts from the layer's TFPW file (TF_DS_TFQ3_DIR)
    engram_wkv: ?Linear = null, // this rank's hash columns' input rows
    engram_qk: u64 = 0, // q_weight * k_weight [hc, d] f32
};

pub const DSpark = struct { blocks: []Layer, main_proj: Linear, main_norm: u64, norm: u64, markov_embed: u64, markov_head: u64, conf: u64 };

/// A device tensor by the Python engine's dotted name.
pub const Named = struct { name: []u8, ptr: u64, len: usize };

pub const Weights = struct {
    gpa: std.mem.Allocator,
    embed: u64 = 0, // [V, d] bf16
    norm: u64 = 0,
    head: Linear = undefined, // this rank's vocabulary columns
    vocab_lo: usize = 0,
    vocab_hi: usize = 0,
    layers: []Layer = &.{},
    dspark: ?DSpark = null,
    buffers: std.ArrayList(cuda.DeviceBuffer) = .empty,
    named: std.ArrayList(Named) = .empty,
    bytes: u64 = 0,

    pub fn deinit(w: *Weights) void {
        for (w.buffers.items) |*b| b.free();
        for (w.named.items) |n| w.gpa.free(n.name);
        w.buffers.deinit(w.gpa);
        w.named.deinit(w.gpa);
        if (w.dspark) |d| w.gpa.free(d.blocks);
        w.gpa.free(w.layers);
        w.* = undefined;
    }
};

/// Where entries come from: the lane's rank cache file, or the checkpoint read by the split.
pub const Source = union(enum) {
    cache: struct { file: std.Io.File, index: *const rank_cache.Index, io: std.Io, pf: ?*Prefetch = null },
    shards: *const checkpoint.Shards,

    pub fn size(s: Source, key: []const u8) !usize {
        return switch (s) {
            .cache => |c| (c.index.get(key) orelse return error.MissingEntry).bytes,
            .shards => |sh| (try checkpoint.describe(sh, key)).bytes,
        };
    }

    pub fn read(s: Source, key: []const u8, out: []u8) !void {
        switch (s) {
            .cache => |c| {
                const e = c.index.get(key) orelse return error.MissingEntry;
                if (e.bytes != out.len) return error.BadSize;
                if (try c.file.readPositionalAll(c.io, out, e.offset) != out.len) return error.ShortRead;
                if (c.pf) |pf| _ = pf.pos.fetchMax(e.offset + e.bytes, .monotonic);
            },
            .shards => |sh| try checkpoint.read(sh, key, out),
        }
    }
};

/// Trellis int16 [kt, nt, w16] as int32 words [nt / 8, kt, 8, w16 / 2] (linear.py strips): each 128-column block's
/// tiles in k order. `tile` is one tile's bytes (w16 * 2).
pub fn strips(src: []const u8, out: []u8, kt: usize, nt: usize, tile: usize) void {
    for (0..nt / 8) |j| for (0..kt) |i| {
        const from = (i * nt + j * 8) * tile;
        const to = (j * kt + i) * 8 * tile;
        @memcpy(out[to..][0 .. 8 * tile], src[from..][0 .. 8 * tile]);
    };
}

/// Fills `buf` from `f` at the aligned offset `base`, in direct reads of at most `piece` (aligned) bytes.
fn readWhole(f: dio.File, buf: dio.Buffer, base: u64, piece: usize) !void {
    var done: usize = 0;
    while (done < buf.len) {
        const n = @min(buf.len - done, piece);
        _ = try f.read(@alignCast(buf[done..][0..n]), base + done, n);
        done += n;
    }
}

/// The rank cache read ahead of the loader (TF_DS_LOAD_PREFETCH=0 turns it off; `0046` of the 4-Spark recipe, by
/// shalk3). The loader reads the entries it does not read as a span one at a time, in file order, each read waiting on
/// the disk. A few threads pread those parts of the file in chunks up to `lead` bytes past the loader's furthest read
/// and drop the bytes, so the loader's own reads come from the page cache; the weights are unchanged. A layer's expert
/// entries are skipped: the loader reads them whole with direct reads, which the page cache does not serve. A pread cannot
/// be interrupted, so on a hard-mounted NFS file an outage holds the load's end until the read returns; the recipe reads
/// its weight files from local disk.
const Prefetch = struct {
    io: std.Io,
    fd: std.posix.fd_t,
    chunks: []const [2]u64, // [offset, end) of each chunk to read ahead, in file order
    pos: std.atomic.Value(u64) = .init(0), // the end of the loader's furthest read
    next: std.atomic.Value(usize) = .init(0), // the next chunk to read ahead
    stop: std.atomic.Value(bool) = .init(false),
    lead: u64 = default_lead, // how far past the loader's furthest read the threads may read
    warmed: std.atomic.Value(u64) = .init(0), // the bytes the threads read
    threads: [threads_n]std.Thread = undefined,
    started: usize = 0,

    const threads_n = 8;
    const chunk: u64 = 32 << 20;
    const default_lead: u64 = 4 << 30;

    fn on() bool {
        const v = std.c.getenv("TF_DS_LOAD_PREFETCH") orelse return true;
        return !std.mem.eql(u8, std.mem.span(v), "0");
    }

    /// The chunks of the bytes the loader reads one entry at a time: every entry but a layer's experts, adjacent
    /// entries joined, each run cut into pieces of at most `size` bytes.
    fn plan(gpa: std.mem.Allocator, index: *const rank_cache.Index, size: u64) ![][2]u64 {
        var out: std.ArrayList([2]u64) = .empty;
        errdefer out.deinit(gpa);
        var stretch: ?[2]u64 = null;
        for (index.entries.keys(), index.entries.values()) |key, e| {
            if (e.bytes == 0) continue;
            if (spanned(key)) continue;
            if (stretch) |*r| if (r[1] == e.offset) {
                r[1] = e.offset + e.bytes;
                continue;
            };
            if (stretch) |r| try cut(gpa, &out, r, size);
            stretch = .{ e.offset, e.offset + e.bytes };
        }
        if (stretch) |r| try cut(gpa, &out, r, size);
        return out.toOwnedSlice(gpa);
    }

    fn spanned(key: []const u8) bool {
        return std.mem.indexOf(u8, key, ".ffn.experts.") != null or std.mem.indexOf(u8, key, ".ffn.shared_experts.") != null;
    }

    fn cut(gpa: std.mem.Allocator, out: *std.ArrayList([2]u64), r: [2]u64, size: u64) !void {
        var at = r[0];
        while (at < r[1]) : (at += size) try out.append(gpa, .{ at, @min(at + size, r[1]) });
    }

    fn start(p: *Prefetch) void {
        for (&p.threads) |*th| {
            th.* = std.Thread.spawn(.{}, run, .{p}) catch break;
            p.started += 1;
        }
    }

    fn finish(p: *Prefetch) void {
        p.stop.store(true, .monotonic);
        p.join();
    }

    fn join(p: *Prefetch) void {
        for (p.threads[0..p.started]) |th| th.join();
        p.started = 0;
    }

    fn run(p: *Prefetch) void {
        const buf = std.heap.page_allocator.alloc(u8, chunk) catch return;
        defer std.heap.page_allocator.free(buf);
        while (!p.stop.load(.monotonic)) {
            const i = p.next.fetchAdd(1, .monotonic);
            if (i >= p.chunks.len) return;
            const c = p.chunks[i];
            while (c[0] > p.pos.load(.monotonic) + p.lead) {
                if (p.stop.load(.monotonic)) return;
                std.Io.sleep(p.io, .fromMilliseconds(2), .awake) catch {};
            }
            const n: usize = @intCast(@min(c[1] - c[0], chunk));
            var done: usize = 0;
            while (done < n) {
                const r = std.c.pread(p.fd, buf.ptr + done, n - done, @intCast(c[0] + done));
                if (r < 0) {
                    if (std.c.errno(r) == .INTR) continue;
                    return; // the loader reads it itself
                }
                if (r == 0) return;
                done += @intCast(r);
                _ = p.warmed.fetchAdd(@intCast(r), .monotonic);
            }
        }
    }
};

const Loader = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    src: Source,
    w: *Weights,
    dense: ?*const dense3.Kernels = null,
    host: std.ArrayList(u8) = .empty,
    aux: std.ArrayList(u8) = .empty,
    // A layer's expert entries read whole: experts() visits them out of file order, which defeats kernel readahead.
    span: []u8 = &.{},
    span_lo: u64 = 0,
    span_buf: ?dio.Buffer = null, // page_allocator's, so its pages go back to the system before the pool is sized
    direct: ?dio.File = null, // the cache reopened for direct reads (no page cache to fill and then reclaim)
    span_bytes: u64 = 0, // bytes read as spans and the time they took, for the load's log line
    span_ns: u64 = 0,
    plain_count: usize = 0, // mixed pack float linears loaded (the model card's "mixed pack: N float linears")

    fn deinit(L: *Loader) void {
        L.host.deinit(L.gpa);
        L.aux.deinit(L.gpa);
        if (L.span_buf) |b| std.heap.page_allocator.free(b);
        if (L.direct) |*f| f.close();
    }

    fn upload(L: *Loader, name: []const u8, bytes: []const u8) !u64 {
        var b = try cuda.DeviceBuffer.alloc(L.d, bytes.len);
        errdefer b.free();
        try b.upload(0, bytes);
        try L.w.buffers.append(L.gpa, b);
        try L.w.named.append(L.gpa, .{ .name = try L.gpa.dupe(u8, name), .ptr = b.ptr, .len = bytes.len });
        L.w.bytes += bytes.len;
        return b.ptr;
    }

    /// The entry's bytes, valid until the next entry() (a view into the span until endSpan).
    fn entry(L: *Loader, key: []const u8) ![]u8 {
        if (L.spanned(key)) |bytes| return bytes;
        try L.host.resize(L.gpa, try L.src.size(key));
        try L.src.read(key, L.host.items);
        return L.host.items;
    }

    /// The entry's bytes in the span, when it lies inside it.
    fn spanned(L: *const Loader, key: []const u8) ?[]u8 {
        if (L.span.len == 0) return null;
        const c = switch (L.src) {
            .cache => |c| c,
            .shards => return null,
        };
        const e = c.index.get(key) orelse return null;
        if (e.offset < L.span_lo or e.offset + e.bytes > L.span_lo + L.span.len) return null;
        return L.span[@intCast(e.offset - L.span_lo)..][0..@intCast(e.bytes)];
    }

    /// The cache bytes [lo, hi) holding every part experts() reads of a layer; null without a cache or an entry.
    fn expertSpan(L: *const Loader, prefixes: []const [3][]u8, pq: anytype) !?[2]u64 {
        const c = switch (L.src) {
            .cache => |c| c,
            .shards => return null,
        };
        var kb: [256]u8 = undefined;
        var lo: u64 = std.math.maxInt(u64);
        var hi: u64 = 0;
        for (prefixes) |pp| for (0..3) |j| for ([_][]const u8{ "tr", "suh", "svh" }) |part| {
            const e = c.index.get(try plan.partKey(&kb, pp[j], pq.cols(j), pq.rows(j), part)) orelse return null;
            lo = @min(lo, e.offset);
            hi = @max(hi, e.offset + e.bytes);
        };
        return if (hi > lo) .{ lo, hi } else null;
    }

    /// Serves the entries in the cache bytes [lo, hi) from one whole read until endSpan; on failure each is read alone.
    fn beginSpan(L: *Loader, lo: u64, hi: u64) void {
        L.readSpan(lo, hi) catch |err| {
            std.log.warn("rank cache: reading bytes {d}..{d} whole failed ({t}); their entries are read one by one", .{ lo, hi, err });
            L.span = &.{};
        };
    }

    fn readSpan(L: *Loader, lo: u64, hi: u64) !void {
        const c = switch (L.src) {
            .cache => |c| c,
            .shards => return,
        };
        if (hi <= lo or hi - lo > max_span) return;
        if (L.direct == null) {
            var path: [64]u8 = undefined;
            L.direct = try dio.File.open(try std.fmt.bufPrintSentinel(&path, "/proc/self/fd/{d}", .{c.file.handle}, 0));
        }
        const base = std.mem.alignBackward(u64, lo, dio.alignment);
        const need = dio.span(lo, @intCast(hi - lo));
        if (L.span_buf == null or L.span_buf.?.len < need) {
            if (L.span_buf) |b| std.heap.page_allocator.free(b);
            L.span_buf = null;
            L.span_buf = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(dio.alignment), need);
        }
        const t0 = std.Io.Timestamp.now(c.io, .awake);
        try readWhole(L.direct.?, L.span_buf.?[0..need], base, span_piece);
        L.span_ns += @intCast(t0.durationTo(std.Io.Timestamp.now(c.io, .awake)).nanoseconds);
        L.span_bytes += need;
        L.span = L.span_buf.?[@intCast(lo - base)..][0..@intCast(hi - lo)];
        L.span_lo = lo;
        if (c.pf) |pf| _ = pf.pos.fetchMax(hi, .monotonic);
    }

    fn endSpan(L: *Loader) void {
        L.span = &.{};
    }

    /// plain(name, dtype).cuda(): the entry as it is.
    fn plain(L: *Loader, tensor: []const u8, dtype: ?rank_cache.DType) !u64 {
        var kb: [256]u8 = undefined;
        return L.upload(tensor, try L.entry(try plan.plainKey(&kb, tensor, dtype)));
    }

    /// Whether the source holds `key` (the cache's index, or the checkpoint's header by the tensor's name).
    fn has(L: *const Loader, key: []const u8, name: []const u8) bool {
        return switch (L.src) {
            .cache => |c| c.index.get(key) != null,
            .shards => |sh| sh.get(name) != null,
        };
    }

    /// A plain entry's dtype and [n, k] (rank 2).
    fn shape2(L: *Loader, key: []const u8) !struct { dtype: rank_cache.DType, shape: [2]usize } {
        return switch (L.src) {
            .cache => |c| blk: {
                const e = c.index.get(key) orelse return error.MissingEntry;
                if (e.rank != 2) return error.UnexpectedTensor;
                break :blk .{ .dtype = e.dtype, .shape = .{ e.shape[0], e.shape[1] } };
            },
            .shards => |sh| blk: {
                const s = try checkpoint.describe(sh, key);
                if (s.rank != 2) return error.UnexpectedTensor;
                break :blk .{ .dtype = s.dtype, .shape = .{ s.shape[0], s.shape[1] } };
            },
        };
    }

    /// A mixed pack's float linear: the checkpoint's BF16 `.weight` [n, k], uploaded whole.
    fn plainLinear(L: *Loader, name: []const u8, key: []const u8) !Linear {
        const s = try L.shape2(key);
        if (s.dtype != .bf16) return error.UnsupportedPlainLinear;
        const ptr = try L.upload(name, try L.entry(key));
        L.plain_count += 1;
        return .{ .words = 0, .suh = 0, .svh = 0, .k = @intCast(s.shape[1]), .n = @intCast(s.shape[0]), .k2 = 0, .plain = ptr };
    }

    /// linear(prefix, cols, rows): Exl3Linear.from_tensors in strips, or a mixed pack's plain BF16 `.weight` when the
    /// checkpoint has one for a whole, replicated linear (the 27 EAQ v1.1 indexer/compressor linears). A split linear
    /// (cols or rows set) keeps its EXL3 parts: the mixed pack's float linears are all replicated.
    fn linear(L: *Loader, prefix: []const u8, cols: ?[2]usize, rows: ?[2]usize) !Linear {
        var kb: [256]u8 = undefined;
        var nb: [256]u8 = undefined;
        if (cols == null and rows == null) {
            var pb: [256]u8 = undefined;
            var pbk: [256]u8 = undefined;
            const name = try std.fmt.bufPrint(&pb, "{s}.weight", .{prefix});
            const key = try plan.plainKey(&pbk, name, null);
            if (L.has(key, name)) return L.plainLinear(name, key);
        }
        const tr = try L.entry(try plan.partKey(&kb, prefix, cols, rows, "tr"));
        const t = try L.shape(try plan.partKey(&kb, prefix, cols, rows, "tr"));
        const kt = t[0];
        const nt = t[1];
        const w16 = t[2];
        if (w16 % 8 != 0 or nt % 8 != 0) return error.UnexpectedTensor;
        try L.aux.resize(L.gpa, tr.len);
        strips(tr, L.aux.items, kt, nt, w16 * 2);
        const words = try L.upload(try std.fmt.bufPrint(&nb, "{s}.words", .{prefix}), L.aux.items);
        const k2: u32 = @intCast(w16 / 8);
        const lanes = if (L.dense) |d| convert: {
            const p = exl3_linear.plan(kt * 16, nt * 16);
            if (!dense3.canPack(k2, kt, p.sk, p.wk)) break :convert false;
            try d.packWords(words, tr.len, k2);
            break :convert true;
        } else false;
        const suh = try L.upload(try std.fmt.bufPrint(&nb, "{s}.suh", .{prefix}), try L.entry(try plan.partKey(&kb, prefix, cols, rows, "suh")));
        const svh = try L.upload(try std.fmt.bufPrint(&nb, "{s}.svh", .{prefix}), try L.entry(try plan.partKey(&kb, prefix, cols, rows, "svh")));
        return .{ .words = words, .suh = suh, .svh = svh, .k = @intCast(kt * 16), .n = @intCast(nt * 16), .k2 = k2, .lanes = lanes };
    }

    /// A trellis entry's [kt, nt, w16].
    fn shape(L: *Loader, key: []const u8) ![3]usize {
        return switch (L.src) {
            .cache => |c| blk: {
                const e = c.index.get(key) orelse return error.MissingEntry;
                if (e.rank != 3) return error.UnexpectedTensor;
                break :blk .{ e.shape[0], e.shape[1], e.shape[2] };
            },
            .shards => |sh| blk: {
                const s = try checkpoint.describe(sh, key);
                if (s.rank != 3) return error.UnexpectedTensor;
                break :blk .{ s.shape[0], s.shape[1], s.shape[2] };
            },
        };
    }

    /// load_block's experts: exl3_parts of w1 / w3 by output columns and w2 by input rows for every expert and the
    /// shared one, packed as pack_trellises packs them, with prepare's tables. `half`: the rank's intermediate; `gu`:
    /// gate / up's columns of it here (the half, or a 2D node's blocks); `dcols`: down's output columns (null: all).
    fn experts(L: *Loader, p: []const u8, n: usize, half: [2]usize, gu: [2]usize, dcols: ?[2]usize, d: usize) !Experts {
        const e_count = n + 1;
        const width = gu[1] - gu[0];
        const down_k = half[1] - half[0];
        const down_n = if (dcols) |dc| dc[1] - dc[0] else d;
        var kb: [256]u8 = undefined;
        var nb: [256]u8 = undefined;
        const prefixes = try L.gpa.alloc([3][]u8, e_count);
        defer {
            for (prefixes) |pp| for (pp) |x| L.gpa.free(x);
            L.gpa.free(prefixes);
        }
        for (0..e_count) |e| {
            const ep = if (e < n) try std.fmt.bufPrint(&nb, "{s}.ffn.experts.{d}", .{ p, e }) else try std.fmt.bufPrint(&nb, "{s}.ffn.shared_experts", .{p});
            for ([_][]const u8{ "w1", "w3", "w2" }, 0..) |proj, j| prefixes[e][j] = try std.fmt.allocPrint(L.gpa, "{s}.{s}", .{ ep, proj });
        }
        // exl3_parts' (cols, rows) of projection j: gate / up by output columns, down by input rows (and on a 2D
        // node by its output columns too)
        const Parts = struct {
            gu: [2]usize,
            half: [2]usize,
            dcols: ?[2]usize,
            fn cols(q: @This(), j: usize) ?[2]usize {
                return if (j < 2) q.gu else q.dcols;
            }
            fn rows(q: @This(), j: usize) ?[2]usize {
                return if (j == 2) q.half else null;
            }
        };
        const pq: Parts = .{ .gu = gu, .half = half, .dcols = dcols };
        // the parts below sit together in the cache, expert by expert: read them whole, then visit them in memory
        if (try L.expertSpan(prefixes, pq)) |extent| L.beginSpan(extent[0], extent[1]);
        defer L.endSpan();
        // sizes first: one buffer, gate trellises of every expert, then up, then down
        const sizes = try L.gpa.alloc(usize, 3 * e_count);
        defer L.gpa.free(sizes);
        var total: usize = 0;
        for (0..3) |j| for (0..e_count) |e| {
            const key = try plan.partKey(&kb, prefixes[e][j], pq.cols(j), pq.rows(j), "tr");
            sizes[j * e_count + e] = try L.src.size(key);
            total += sizes[j * e_count + e];
        };
        var buf = try cuda.DeviceBuffer.alloc(L.d, total);
        errdefer buf.free();
        const ptrs = try L.gpa.alloc(u64, 3 * e_count);
        defer L.gpa.free(ptrs);
        const k2s = try L.gpa.alloc(i32, 3 * e_count);
        defer L.gpa.free(k2s);
        var at: usize = 0;
        for (0..3) |j| for (0..e_count) |e| {
            const key = try plan.partKey(&kb, prefixes[e][j], pq.cols(j), pq.rows(j), "tr");
            const tr = try L.entry(key);
            try buf.upload(at, tr);
            const t = try L.shape(key);
            ptrs[j * e_count + e] = buf.ptr + at;
            k2s[j * e_count + e] = @intCast(t[2] / 8);
            at += sizes[j * e_count + e];
        };
        try L.w.buffers.append(L.gpa, buf);
        try L.w.named.append(L.gpa, .{ .name = try std.fmt.allocPrint(L.gpa, "{s}.ffn.experts.trellis", .{p}), .ptr = buf.ptr, .len = total });
        L.w.bytes += total;
        var x: Experts = undefined;
        x.trellis = buf.ptr;
        x.shared_gate = .{ ptrs[n], sizes[n] }; // j = 0 (gate), e = n (the shared expert)
        x.shared_up = .{ ptrs[e_count + n], sizes[e_count + n] };
        x.shared_down = .{ ptrs[2 * e_count + n], sizes[2 * e_count + n] };
        x.count = @intCast(e_count);
        x.dims = @intCast(d);
        x.width = @intCast(width);
        x.down_k = @intCast(down_k);
        x.down_n = @intCast(down_n);
        const tables = [_]*u64{ &x.gate_ptr, &x.up_ptr, &x.down_ptr };
        const k2t = [_]*u64{ &x.gate_k2, &x.up_k2, &x.down_k2 };
        for (0..3) |j| {
            tables[j].* = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.experts.ptr{d}", .{ p, j }), std.mem.sliceAsBytes(ptrs[j * e_count ..][0..e_count]));
            k2t[j].* = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.experts.k2{d}", .{ p, j }), std.mem.sliceAsBytes(k2s[j * e_count ..][0..e_count]));
        }
        x.k2_gu = .{ std.math.maxInt(u32), 0 };
        x.k2_d = .{ std.math.maxInt(u32), 0 };
        for (k2s[0 .. 2 * e_count]) |v| x.k2_gu = .{ @min(x.k2_gu[0], @as(u32, @intCast(v))), @max(x.k2_gu[1], @as(u32, @intCast(v))) };
        for (k2s[2 * e_count ..]) |v| x.k2_d = .{ @min(x.k2_d[0], @as(u32, @intCast(v))), @max(x.k2_d[1], @as(u32, @intCast(v))) };
        // stack(mats, j, n): every expert's scale row in order; suh_d is down's input signs on gate / up's blocks
        // (experts2d.prepare: the half's [gu - half), all of it but on a 2D node)
        const off = gu[0] - half[0];
        const stacks = [_]struct { dst: *u64, proj: usize, part: []const u8, len: usize, src_len: usize, off: usize, name: []const u8 }{
            .{ .dst = &x.suh_g, .proj = 0, .part = "suh", .len = d, .src_len = d, .off = 0, .name = "suh_g" },
            .{ .dst = &x.suh_u, .proj = 1, .part = "suh", .len = d, .src_len = d, .off = 0, .name = "suh_u" },
            .{ .dst = &x.svh_g, .proj = 0, .part = "svh", .len = width, .src_len = width, .off = 0, .name = "svh_g" },
            .{ .dst = &x.svh_u, .proj = 1, .part = "svh", .len = width, .src_len = width, .off = 0, .name = "svh_u" },
            .{ .dst = &x.suh_d, .proj = 2, .part = "suh", .len = width, .src_len = down_k, .off = off, .name = "suh_d" },
            .{ .dst = &x.svh_d, .proj = 2, .part = "svh", .len = down_n, .src_len = down_n, .off = 0, .name = "svh_d" },
        };
        for (stacks) |s| {
            try L.aux.resize(L.gpa, e_count * s.len * 2);
            for (0..e_count) |e| {
                const j = s.proj;
                const row = try L.entry(try plan.partKey(&kb, prefixes[e][j], pq.cols(j), pq.rows(j), s.part));
                if (row.len != s.src_len * 2) return error.UnexpectedTensor;
                @memcpy(L.aux.items[e * s.len * 2 ..][0 .. s.len * 2], row[s.off * 2 ..][0 .. s.len * 2]);
            }
            s.dst.* = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.experts.{s}", .{ p, s.name }), L.aux.items);
        }
        return x;
    }

    /// A TFQ3 layer's shared-only group takes the K2 range of the layer's whole EXL3 group (its 384 routed experts read
    /// from the index only, nothing loaded), so its decode and prompt calls pick production's kernel templates.
    fn widenK2(L: *Loader, p: []const u8, n: usize, half: [2]usize, gu: [2]usize, dcols: ?[2]usize, x: *Experts) !void {
        var kb: [256]u8 = undefined;
        var nb: [256]u8 = undefined;
        for (0..n) |e| for ([_][]const u8{ "w1", "w3", "w2" }, 0..) |proj, j| {
            const prefix = try std.fmt.bufPrint(&nb, "{s}.ffn.experts.{d}.{s}", .{ p, e, proj });
            const cols: ?[2]usize = if (j < 2) gu else dcols;
            const rows: ?[2]usize = if (j == 2) half else null;
            const k2: u32 = @intCast((try L.shape(try plan.partKey(&kb, prefix, cols, rows, "tr")))[2] / 8);
            if (j < 2) {
                x.k2_gu = .{ @min(x.k2_gu[0], k2), @max(x.k2_gu[1], k2) };
            } else {
                x.k2_d = .{ @min(x.k2_d[0], k2), @max(x.k2_d[1], k2) };
            }
        };
    }

    /// One layer or draft block from `p` (layers.<i> or mtp.<j>). `n_experts == null` skips EXL3 experts completely
    /// (used when a TFQ3 layer carries its fused shared expert in TFPW).
    fn block(L: *Loader, c: Config, s: plan.Split, p: []const u8, i: usize, n_experts: ?usize) !Layer {
        var nb: [256]u8 = undefined;
        const gl = s.groups(c);
        var lay: Layer = .{ .idx = @intCast(i), .ratio = c.ratios[i] };
        for ([_][]const u8{ "fn", "scale", "base" }, 0..) |part, k| {
            lay.hc_attn[k] = try L.plain(try std.fmt.bufPrint(&nb, "{s}.hc_attn_{s}", .{ p, part }), .f32);
            lay.hc_ffn[k] = try L.plain(try std.fmt.bufPrint(&nb, "{s}.hc_ffn_{s}", .{ p, part }), .f32);
        }
        lay.attn_norm = try L.plain(try std.fmt.bufPrint(&nb, "{s}.attn_norm.weight", .{p}), null);
        lay.ffn_norm = try L.plain(try std.fmt.bufPrint(&nb, "{s}.ffn_norm.weight", .{p}), null);
        lay.wq_a = try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.wq_a", .{p}), null, null);
        lay.q_norm = try L.plain(try std.fmt.bufPrint(&nb, "{s}.attn.q_norm.weight", .{p}), null);
        lay.wq_b = try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.wq_b", .{p}), s.wqB(c), null);
        lay.wkv = try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.wkv", .{p}), null, null);
        lay.kv_norm = try L.plain(try std.fmt.bufPrint(&nb, "{s}.attn.kv_norm.weight", .{p}), null);
        {
            var kb: [256]u8 = undefined;
            const name = try std.fmt.bufPrint(&nb, "{s}.attn.attn_sink", .{p});
            const all = try L.entry(try plan.plainKey(&kb, name, .f32));
            const hs = s.headSpan(c);
            lay.sink = try L.upload(name, all[hs[0] * 4 ..][0 .. hs[1] * 4]);
        }
        const ga = s.woAGroups(c);
        for (0..ga[1]) |g| lay.wo_a[g] = try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.wo_a.slice.{d}", .{ p, ga[0] + g }), null, null);
        lay.groups = @intCast(ga[1]);
        lay.wo_b = try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.wo_b", .{p}), s.woBCols(c), s.range(gl * c.o_lora));
        if (s.pair != null) {
            // the 2D column parts keep their TP2 slices' decode plans
            lay.wq_b.plan_n = @intCast(s.heads(c) * c.head_dim);
            lay.wo_b.plan_n = @intCast(c.hidden);
        }
        if (c.kv_sources.has(i)) {
            lay.comp_wkv = try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.compressor.wkv", .{p}), null, null);
            lay.comp_norm = try L.plain(try std.fmt.bufPrint(&nb, "{s}.attn.compressor.norm.weight", .{p}), null);
            if (c.ratios[i] > 1) lay.comp_wgate = try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.compressor.wgate", .{p}), null, null);
        }
        if (c.index_sources.has(i)) {
            lay.idx_wq_b = try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.indexer.wq_b", .{p}), null, null);
            const name = try std.fmt.bufPrint(&nb, "{s}.attn.indexer.weights_proj.weight", .{p});
            var kb: [256]u8 = undefined;
            const f32s = try L.entry(try plan.plainKey(&kb, name, .f32));
            lay.idx_proj = try L.upload(name, f32s);
            // Model.__init__: idx_proj.to(float16), the stored f16 values back (the f32 copy widened them exactly)
            try L.aux.resize(L.gpa, f32s.len / 2);
            for (0..f32s.len / 4) |k| {
                const v: f32 = @bitCast(std.mem.readInt(u32, f32s[4 * k ..][0..4], .little));
                std.mem.writeInt(u16, L.aux.items[2 * k ..][0..2], @bitCast(@as(f16, @floatCast(v))), .little);
            }
            lay.idx_proj_h = try L.upload(try std.fmt.bufPrint(&nb, "{s}.attn.indexer.weights_proj_h", .{p}), L.aux.items);
            if (c.kv_sources.has(i)) {
                lay.idx_wk = try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.indexer.wk", .{p}), null, null);
                lay.idx_k_norm = try L.plain(try std.fmt.bufPrint(&nb, "{s}.attn.indexer.k_norm.weight", .{p}), null);
            }
        }
        lay.gate_w = try L.plain(try std.fmt.bufPrint(&nb, "{s}.ffn.gate.weight", .{p}), .f16);
        lay.gate_b = try L.plain(try std.fmt.bufPrint(&nb, "{s}.ffn.gate.bias", .{p}), .f32);
        const xp = s.expertParts(c);
        lay.experts = if (n_experts) |ne|
            try L.experts(p, ne, xp.half, xp.gu, xp.dcols, c.hidden)
        else
            emptyExperts(c.hidden, xp.gu[1] - xp.gu[0], xp.half[1] - xp.half[0], if (xp.dcols) |dc| dc[1] - dc[0] else c.hidden);
        if (c.engram_layers.has(i)) {
            lay.engram_wkv = try L.linear(try std.fmt.bufPrint(&nb, "{s}.engram.wkv", .{p}), s.engramCols(c), s.range(s.engramRows(c)));
            if (s.pair != null) lay.engram_wkv.?.plan_n = @intCast((c.hc + 1) * c.hidden);
            var kb: [256]u8 = undefined;
            const q = try L.gpa.dupe(u8, try L.entry(try plan.plainKey(&kb, try std.fmt.bufPrint(&nb, "{s}.engram.q_weight", .{p}), .f32)));
            defer L.gpa.free(q);
            const k = try L.entry(try plan.plainKey(&kb, try std.fmt.bufPrint(&nb, "{s}.engram.k_weight", .{p}), .f32));
            if (q.len != k.len) return error.UnexpectedTensor;
            // q * k on the GPU in f32: one rounding a product, the same on the host
            for (0..q.len / 4) |j| {
                const a: f32 = @bitCast(std.mem.readInt(u32, q[4 * j ..][0..4], .little));
                const b: f32 = @bitCast(std.mem.readInt(u32, k[4 * j ..][0..4], .little));
                std.mem.writeInt(u32, q[4 * j ..][0..4], @bitCast(a * b), .little);
            }
            lay.engram_qk = try L.upload(try std.fmt.bufPrint(&nb, "{s}.engram.qk", .{p}), q);
        }
        return lay;
    }
};

/// tf-dsv41-tfq3-check's seam mode: layer `i`'s whole EXL3 expert group (production's, count 385) and the same layer's
/// shared expert alone as a TFQ3 layer loads it (count 1, K2 range widened), their buffers kept in `w`.
pub fn loadExpertGroups(gpa: std.mem.Allocator, d: *const cuda.Driver, src: Source, c: Config, s: plan.Split, i: usize, w: *Weights) !struct { full: Experts, shared: Experts } {
    var L: Loader = .{ .gpa = gpa, .d = d, .src = src, .w = w };
    defer L.deinit();
    var nb: [64]u8 = undefined;
    const p = try std.fmt.bufPrint(&nb, "layers.{d}", .{i});
    const xp = s.expertParts(c);
    const full = try L.experts(p, c.experts, xp.half, xp.gu, xp.dcols, c.hidden);
    var shared = try L.experts(p, 0, xp.half, xp.gu, xp.dcols, c.hidden);
    try L.widenK2(p, c.experts, xp.half, xp.gu, xp.dcols, &shared);
    return .{ .full = full, .shared = shared };
}

/// Every tensor of rank `s` on device `d`, from `src` (weights.py _load, in its order).
pub fn load(gpa: std.mem.Allocator, d: *const cuda.Driver, src: Source, c: Config, s: plan.Split, dspark: bool) !Weights {
    return loadWith(gpa, d, src, c, s, dspark, null, null);
}

/// load, with arm T's layers (tq: TF_DS_TFQ3_*): a layer tq has takes its shared expert alone from the rank cache and
/// its routed experts from <dir>/layer_XX.rank<r>.tffpw; `got` records what was loaded. TP2 only.
pub fn loadWith(gpa: std.mem.Allocator, d: *const cuda.Driver, src: Source, c: Config, s: plan.Split, dspark: bool, tq: ?tfq3.Config, got: ?*tfq3.Loaded) !Weights {
    return loadDense(gpa, d, src, c, s, dspark, tq, got, null);
}

pub fn loadDense(gpa: std.mem.Allocator, d: *const cuda.Driver, src: Source, c: Config, s: plan.Split, dspark: bool, tq: ?tfq3.Config, got: ?*tfq3.Loaded, dense: ?*const dense3.Kernels) !Weights {
    if (tq != null and (s.world != 2 or s.pair != null)) return error.Tfq3NeedsTp2;
    if (dense != null and (s.world != 2 or s.pair != null)) return error.Dense3NeedsTp2;
    var w: Weights = .{ .gpa = gpa };
    errdefer w.deinit();
    var L: Loader = .{ .gpa = gpa, .d = d, .src = src, .w = &w, .dense = dense };
    defer L.deinit();
    var pf: Prefetch = undefined;
    var pf_chunks: [][2]u64 = &.{};
    defer gpa.free(pf_chunks);
    var pf_on = false;
    defer if (pf_on) pf.finish();
    if (src == .cache and Prefetch.on()) {
        const rc = src.cache;
        pf_chunks = try Prefetch.plan(gpa, rc.index, Prefetch.chunk);
        pf = .{ .io = rc.io, .fd = rc.file.handle, .chunks = pf_chunks };
        L.src.cache.pf = &pf;
        pf.start();
        pf_on = true;
    }
    w.embed = try L.plain("embed.weight", null);
    w.norm = try L.plain("norm.weight", null);
    const vr = s.headCols(c);
    w.head = try L.linear("head", vr, null);
    if (s.pair != null) w.head.plan_n = @intCast(s.vocab(c)); // the vocabulary half's plan
    w.vocab_lo = vr[0];
    w.vocab_hi = vr[1];
    w.layers = try gpa.alloc(Layer, c.layers);
    var nb: [64]u8 = undefined;
    var tq_host: ?dio.Buffer = null;
    defer if (tq_host) |b| std.heap.page_allocator.free(b);
    for (0..c.layers) |i| {
        const on = if (tq) |t| t.has(i) else false;
        const p = try std.fmt.bufPrint(&nb, "layers.{d}", .{i});
        if (!on) {
            w.layers[i] = try L.block(c, s, p, i, c.experts);
            continue;
        }
        const xp = s.expertParts(c);
        const tl = try tfq3.loadLayer(gpa, d, &w, tq.?.dir, i, s.rank, @intCast(c.experts), @intCast(c.hidden), @intCast(xp.gu[1] - xp.gu[0]), &tq_host, got.?);
        w.layers[i] = try L.block(c, s, p, i, if (tl.has_fused_shared) null else @as(?usize, 0));
        if (!tl.has_fused_shared) try L.widenK2(p, c.experts, xp.half, xp.gu, xp.dcols, &w.layers[i].experts);
        w.layers[i].tfq3 = tl;
    }
    if (dspark and c.dspark_block > 0) {
        const blocks = try gpa.alloc(Layer, c.draft_layers);
        errdefer gpa.free(blocks);
        // DSpark stays TP2 inside the pair on a 2D node (weights.py _load_2d)
        const tp2: plan.Split = .{ .rank = s.rank, .world = s.world };
        for (0..c.draft_layers) |j| blocks[j] = try L.block(c, tp2, try std.fmt.bufPrint(&nb, "mtp.{d}", .{j}), c.layers + j, c.draft_experts);
        var lb: [64]u8 = undefined;
        const last = try std.fmt.bufPrint(&lb, "mtp.{d}", .{c.draft_layers - 1});
        var tb: [128]u8 = undefined;
        w.dspark = .{
            .blocks = blocks,
            .main_proj = try L.linear("mtp.0.main_proj", null, null),
            .main_norm = try L.plain("mtp.0.main_norm.weight", null),
            .norm = try L.plain(try std.fmt.bufPrint(&tb, "{s}.norm.weight", .{last}), null),
            .markov_embed = try L.plain(try std.fmt.bufPrint(&tb, "{s}.markov_head.embed.weight", .{last}), null),
            .markov_head = try L.plain(try std.fmt.bufPrint(&tb, "{s}.markov_head.head.weight", .{last}), null),
            .conf = try L.plain(try std.fmt.bufPrint(&tb, "{s}.confidence_head.proj.weight", .{last}), null),
        };
    }
    if (L.plain_count > 0) std.log.info("mixed pack: {d} float linears", .{L.plain_count});
    if (L.span_bytes > 0) std.log.info("rank cache: {d:.1} GiB of expert entries read whole in {d:.1} s", .{ @as(f64, @floatFromInt(L.span_bytes)) / (1 << 30), @as(f64, @floatFromInt(L.span_ns)) / 1e9 });
    return w;
}

test "strips: each 128-column block's tiles in k order" {
    // kt 2, nt 16 (two blocks of 8 tiles), one byte a tile
    var src: [32]u8 = undefined;
    for (&src, 0..) |*x, i| x.* = @intCast(i);
    var out: [32]u8 = undefined;
    strips(&src, &out, 2, 16, 1);
    // block 0: k row 0 tiles 0..7, k row 1 tiles 16..23; block 1: tiles 8..15, then 24..31
    const want = [_]u8{ 0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23, 8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31 };
    try std.testing.expectEqualSlices(u8, &want, &out);
}

test "rank cache span: entries read whole come back byte for byte, the rest one by one" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    // every boundary off the 4 KiB grid; "after" keeps the aligned end of [first, last] inside the file
    const name = "rank0of1-span.bin";
    try rank_cache.writeFake(a, io, tmp.dir, name, &.{
        .{ .key = "before", .dtype = "uint8", .shape = &.{5000}, .fill = 1 },
        .{ .key = "first", .dtype = "uint8", .shape = &.{3000}, .fill = 2 },
        .{ .key = "middle", .dtype = "uint8", .shape = &.{70001}, .fill = 3 },
        .{ .key = "last", .dtype = "uint8", .shape = &.{4096}, .fill = 4 },
        .{ .key = "after", .dtype = "uint8", .shape = &.{9000}, .fill = 5 },
    });
    var ix = try rank_cache.open(std.testing.allocator, io, tmp.dir, name);
    defer ix.deinit();
    var file = try tmp.dir.openFile(io, name, .{});
    defer file.close(io);
    var L: Loader = .{ .gpa = std.testing.allocator, .d = undefined, .src = .{ .cache = .{ .file = file, .index = &ix, .io = io } }, .w = undefined };
    defer L.deinit();

    const first = ix.get("first").?;
    const last = ix.get("last").?;
    L.beginSpan(first.offset, last.offset + last.bytes);
    try std.testing.expect(L.span.len > 0);
    for ([_]struct { key: []const u8, len: usize, fill: u8 }{
        .{ .key = "first", .len = 3000, .fill = 2 },
        .{ .key = "middle", .len = 70001, .fill = 3 },
        .{ .key = "last", .len = 4096, .fill = 4 },
    }) |want| {
        const got = L.spanned(want.key).?;
        try std.testing.expectEqual(want.len, got.len);
        for (got) |b| try std.testing.expectEqual(want.fill, b);
    }
    try std.testing.expect(L.spanned("before") == null);
    try std.testing.expect(L.spanned("after") == null);
    const before = try L.entry("before");
    try std.testing.expectEqual(@as(usize, 5000), before.len);
    for (before) |b| try std.testing.expectEqual(@as(u8, 1), b);
    L.endSpan();
    try std.testing.expect(L.spanned("first") == null);

    // reads in pieces smaller than the span: the file's bytes, as a buffered read sees them
    const pieces = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(dio.alignment), 12 * dio.alignment);
    defer std.heap.page_allocator.free(pieces);
    try readWhole(L.direct.?, pieces, 0, dio.alignment);
    var buffered: [12 * dio.alignment]u8 = undefined;
    try std.testing.expectEqual(@as(usize, buffered.len), try file.readPositionalAll(io, &buffered, 0));
    try std.testing.expectEqualSlices(u8, &buffered, pieces);

    // a span that runs past the end of the file is given up, and its entries are still read one by one
    const after = ix.get("after").?;
    L.beginSpan(after.offset, after.offset + after.bytes + (1 << 20));
    try std.testing.expectEqual(@as(usize, 0), L.span.len);
    const tail = try L.entry("after");
    try std.testing.expectEqual(@as(usize, 9000), tail.len);
    for (tail) |b| try std.testing.expectEqual(@as(u8, 5), b);
}

test "load read-ahead: the entries read one at a time in file order, without a layer's experts, in chunks" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const name = "rank0of1-prefetch.bin";
    try rank_cache.writeFake(a, io, tmp.dir, name, &.{
        .{ .key = "embed.weight|None", .dtype = "uint8", .shape = &.{100}, .fill = 1 },
        .{ .key = "layers.0.attn.wq|None", .dtype = "uint8", .shape = &.{50}, .fill = 2 },
        .{ .key = "layers.0.ffn.experts.0.w1|None|None|tr", .dtype = "uint8", .shape = &.{300}, .fill = 3 },
        .{ .key = "layers.0.ffn.shared_experts.w2|None|None|suh", .dtype = "uint8", .shape = &.{20}, .fill = 4 },
        .{ .key = "layers.1.attn.wq|None", .dtype = "uint8", .shape = &.{70}, .fill = 5 },
        .{ .key = "norm.weight|None", .dtype = "uint8", .shape = &.{30}, .fill = 6 },
    });
    var ix = try rank_cache.open(std.testing.allocator, io, tmp.dir, name);
    defer ix.deinit();
    // [0, 150) before the experts, [470, 570) after them, in chunks of at most 64 bytes
    const chunks = try Prefetch.plan(std.testing.allocator, &ix, 64);
    defer std.testing.allocator.free(chunks);
    try std.testing.expectEqualSlices([2]u64, &.{ .{ 0, 64 }, .{ 64, 128 }, .{ 128, 150 }, .{ 470, 534 }, .{ 534, 570 } }, chunks);
}

test "load read-ahead: the loader reads the same bytes with the threads running, and they stop" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const name = "rank0of1-prefetch-read.bin";
    try rank_cache.writeFake(a, io, tmp.dir, name, &.{
        .{ .key = "a|None", .dtype = "uint8", .shape = &.{300000}, .fill = 7 },
        .{ .key = "layers.0.ffn.experts.0.w1|None|None|tr", .dtype = "uint8", .shape = &.{200000}, .fill = 8 },
        .{ .key = "b|None", .dtype = "uint8", .shape = &.{123457}, .fill = 9 },
    });
    var ix = try rank_cache.open(std.testing.allocator, io, tmp.dir, name);
    defer ix.deinit();
    var file = try tmp.dir.openFile(io, name, .{});
    defer file.close(io);
    const chunks = try Prefetch.plan(std.testing.allocator, &ix, 4096);
    defer std.testing.allocator.free(chunks);
    var pf: Prefetch = .{ .io = io, .fd = file.handle, .chunks = chunks };
    const src: Source = .{ .cache = .{ .file = file, .index = &ix, .io = io, .pf = &pf } };
    pf.start();
    defer pf.finish();
    // the threads read every planned byte before the loader starts (the lead allows it all): they did the reading
    try waitWarmed(&pf, planned(chunks));
    for ([_]struct { key: []const u8, len: usize, fill: u8 }{
        .{ .key = "a|None", .len = 300000, .fill = 7 },
        .{ .key = "layers.0.ffn.experts.0.w1|None|None|tr", .len = 200000, .fill = 8 },
        .{ .key = "b|None", .len = 123457, .fill = 9 },
    }) |want| {
        const out = try std.testing.allocator.alloc(u8, want.len);
        defer std.testing.allocator.free(out);
        try src.read(want.key, out);
        for (out) |x| try std.testing.expectEqual(want.fill, x);
    }
    try std.testing.expectEqual(ix.get("b|None").?.offset + 123457, pf.pos.load(.monotonic));
    pf.finish();
    try std.testing.expectEqual(@as(usize, 0), pf.started);
}

fn planned(chunks: []const [2]u64) u64 {
    var n: u64 = 0;
    for (chunks) |c| n += c[1] - c[0];
    return n;
}

/// Waits (up to 10 s) until the threads have read `want` bytes.
fn waitWarmed(pf: *Prefetch, want: u64) !void {
    var waited: usize = 0;
    while (pf.warmed.load(.monotonic) < want) : (waited += 1) {
        if (waited == 10_000) return error.TestTimedOut;
        std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
    }
}

fn prefetchFile(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, name: []const u8) !void {
    try rank_cache.writeFake(a, io, dir, name, &.{.{ .key = "a|None", .dtype = "uint8", .shape = &.{40000}, .fill = 7 }});
}

test "load read-ahead: the lead holds the threads back until the loader's reads move it" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try prefetchFile(arena.allocator(), io, tmp.dir, "rank0of1-lead.bin");
    var ix = try rank_cache.open(std.testing.allocator, io, tmp.dir, "rank0of1-lead.bin");
    defer ix.deinit();
    var file = try tmp.dir.openFile(io, "rank0of1-lead.bin", .{});
    defer file.close(io);
    const chunks = try Prefetch.plan(std.testing.allocator, &ix, 4096);
    defer std.testing.allocator.free(chunks);
    const base = chunks[0][0];
    // the loader has read nothing past the entry's start: only the chunks that start within the lead are read
    var pf: Prefetch = .{ .io = io, .fd = file.handle, .chunks = chunks, .lead = 4096 };
    pf.pos.store(base, .monotonic);
    pf.start();
    defer pf.finish();
    try waitWarmed(&pf, 8192);
    std.Io.sleep(io, .fromMilliseconds(50), .awake) catch {};
    try std.testing.expectEqual(@as(u64, 8192), pf.warmed.load(.monotonic));
    // the loader's read moves past the entry: the rest is read
    _ = pf.pos.fetchMax(chunks[chunks.len - 1][1], .monotonic);
    try waitWarmed(&pf, planned(chunks));
    try std.testing.expectEqual(planned(chunks), pf.warmed.load(.monotonic));
}

test "load read-ahead: finish stops threads held back by the lead" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try prefetchFile(arena.allocator(), io, tmp.dir, "rank0of1-park.bin");
    var ix = try rank_cache.open(std.testing.allocator, io, tmp.dir, "rank0of1-park.bin");
    defer ix.deinit();
    var file = try tmp.dir.openFile(io, "rank0of1-park.bin", .{});
    defer file.close(io);
    const chunks = try Prefetch.plan(std.testing.allocator, &ix, 4096);
    defer std.testing.allocator.free(chunks);
    var pf: Prefetch = .{ .io = io, .fd = file.handle, .chunks = chunks, .lead = 4096 };
    pf.pos.store(chunks[0][0], .monotonic);
    pf.start();
    defer pf.finish(); // a failed check below still stops the threads before chunks and pf go away
    try std.testing.expect(pf.started > 0);
    try waitWarmed(&pf, 8192);
    pf.finish();
    try std.testing.expectEqual(@as(usize, 0), pf.started);
    try std.testing.expect(pf.warmed.load(.monotonic) < planned(chunks));
}

test "load read-ahead: a chunk past the file's end is read as far as the file goes, and an unreadable file is left to the loader" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try prefetchFile(arena.allocator(), io, tmp.dir, "rank0of1-short.bin");
    var ix = try rank_cache.open(std.testing.allocator, io, tmp.dir, "rank0of1-short.bin");
    defer ix.deinit();
    var file = try tmp.dir.openFile(io, "rank0of1-short.bin", .{});
    defer file.close(io);
    const size = (try file.stat(io)).size;
    // a short read (the chunk runs 4000 bytes past the end) and a chunk wholly past the end (end of file at once)
    const past = [_][2]u64{ .{ size - 100, size + 4000 }, .{ size + 10, size + 20 } };
    var pf: Prefetch = .{ .io = io, .fd = file.handle, .chunks = &past };
    pf.start();
    pf.join();
    try std.testing.expectEqual(@as(u64, 100), pf.warmed.load(.monotonic));
    // a read that fails (here the descriptor is a directory's): the threads stop, and the loader's own read is unchanged
    var bad: Prefetch = .{ .io = io, .fd = tmp.dir.handle, .chunks = &past };
    bad.start();
    bad.join();
    try std.testing.expectEqual(@as(u64, 0), bad.warmed.load(.monotonic));
    const src: Source = .{ .cache = .{ .file = file, .index = &ix, .io = io, .pf = &bad } };
    const out = try std.testing.allocator.alloc(u8, 40000);
    defer std.testing.allocator.free(out);
    try src.read("a|None", out);
    for (out) |x| try std.testing.expectEqual(@as(u8, 7), x);
}

pub const QuantW8A16 = enum {
    none,
    hc_g128,
    hc_g32,
    hc_row,
    all_g128,
    all_g32,
    all_row,

    fn groupSize(mode: QuantW8A16) u32 {
        return switch (mode) {
            .hc_g128, .all_g128 => 128,
            .hc_g32, .all_g32 => 32,
            .hc_row, .all_row => 0,
            .none => unreachable,
        };
    }

    pub fn backbone(mode: QuantW8A16) QuantW8A16 {
        return switch (mode) {
            .all_g128, .all_g32, .all_row => mode,
            else => .none,
        };
    }
};

pub const QuantEhProj = enum {
    none,
    w8_g128_tp2_out,
};

pub const DenseWeight = union(enum) {
    bf16: u64,
    w8a16: @import("mxfp4.zig").W8A16,

    /// In prebatch layout W_e follows W_h. Row scales cover both halves.
    pub fn embeddingHalf(w: DenseWeight, rows: usize, half_k: usize) DenseWeight {
        const elements = rows * half_k;
        return switch (w) {
            .bf16 => |base| .{ .bf16 = base + elements * 2 },
            .w8a16 => |q| .{ .w8a16 = .{
                .qweight = q.qweight + elements,
                .scale = q.scale + if (q.group_size == 0) 0 else elements / q.group_size * 4,
                .group_size = q.group_size,
            } },
        };
    }
};

pub const DFlyAttention = struct {
    q_in: DenseWeight,
    q_norm: u64,
    wq_b: DenseWeight,
    kv_in: DenseWeight,
    kv_norm: u64,
    wo_a: DenseWeight,
    wo_b: DenseWeight,
    sink: u64,
};
pub const DFlySharedExpert = struct { gate: DenseWeight, up: DenseWeight, down: DenseWeight };

pub const DFlyLayer = struct {
    attn: DFlyAttention,
    attn_norm: u64,
    ffn_norm: u64,
    hc_attn: [3]u64,
    hc_ffn: [3]u64,
    router: u64,
    bias: u64,
    bias_vl: u64,
    shared_expert: DFlySharedExpert,
    experts: @import("mxfp4.zig").Packed,
};
pub const DFlyWeights = struct {
    // On device, correction input projections are [out,2*hidden] or two
    // contiguous [out,hidden] matrices. The other projections are unchanged.
    prebatch: bool,
    layers: [3]DFlyLayer,
    final_norm: u64,
    enorm: u64,
    hnorm: u64,
    fusion_proj: u64,
    // Optional TP2 output-row-sharded W8A16 G128 fusion projection ([2560, 10240] I8 + [2560, 80] F32).
    // When non-null, fusion_proj is 0 and rank 0 owns rows [0..2560), rank 1 owns rows [2560..5120).
    fusion_proj_w8a16: ?@import("mxfp4.zig").W8A16 = null,
    fusion_gate: u64,
    hidden_norm: u64,
    embed_norm: u64,
    gate_proj: DenseWeight,
    up_proj: DenseWeight,
    down_proj: DenseWeight,
    attention: DFlyAttention,
    block_gate: u64,
    block_gate_bias: u64,
    block_rel_bias: u64,
    block_sink: u64,
};

const st = @import("core").safetensors;
pub const DFlyLoader = struct {
    file: *const st.File,
    owner: ?*Weights,
    driver: ?*const cuda.Driver,
    staging: []u8,
    prefix: []const u8,

    quant: QuantW8A16,
    split_file: bool,
    prebatch: bool,

    pub fn init(shard: *const DFlyShard, owner: ?*Weights, driver: ?*const cuda.Driver, staging: []u8, prebatch: bool) DFlyLoader {
        return .{ .file = &shard.file, .owner = owner, .driver = driver, .staging = staging, .prefix = "model.", .quant = shard.quant_w8a16, .split_file = shard.split_wh_we, .prebatch = prebatch };
    }

    fn view(l: DFlyLoader, suffix: []const u8, dtype: st.DType, shape: []const usize) !st.Tensor {
        var name_buf: [160]u8 = undefined;
        const name = try std.fmt.bufPrint(&name_buf, "{s}{s}", .{ l.prefix, suffix });
        const t = l.file.get(name) orelse {
            std.log.err("DFly2 weight missing: {s}", .{name});
            return error.MissingTensor;
        };
        if (!t.is(dtype, shape)) {
            std.log.err("DFly2 weight {s} expected {s} {any}, found {s} {any}", .{ name, @tagName(dtype), shape, @tagName(t.dtype), t.shape[0..t.rank] });
            return error.BadDFlyTensor;
        }
        return t;
    }

    fn tensor(l: DFlyLoader, suffix: []const u8, dtype: st.DType, shape: []const usize) !u64 {
        const t = try l.view(suffix, dtype, shape);
        const owner = l.owner orelse return 0;
        var b = try cuda.DeviceBuffer.alloc(l.driver.?, t.bytes.len);
        errdefer b.free();
        // GB10 DMA from the shard mapping is slow. Stage bounded chunks as
        // ordinary host memory and release them before the next rank loads.
        var offset: usize = 0;
        while (offset < t.bytes.len) {
            const piece = l.staging[0..@min(l.staging.len, t.bytes.len - offset)];
            @memcpy(piece, t.bytes[offset..][0..piece.len]);
            try b.upload(offset, piece);
            offset += piece.len;
        }
        try owner.buffers.append(owner.gpa, b);
        owner.bytes += b.len;
        return b.ptr;
    }

    pub fn dense(l: DFlyLoader, comptime name: []const u8, rows: usize, k: usize) !DenseWeight {
        if (l.quant == .none) return .{ .bf16 = try l.tensor(name ++ ".weight", .bf16, &.{ rows, k }) };
        const group = l.quant.groupSize();
        const shape: []const usize = if (group == 0) &.{rows} else &.{ rows, k / group };
        return .{ .w8a16 = .{
            .qweight = try l.tensor(name ++ ".qweight", .i8, &.{ rows, k }),
            .scale = try l.tensor(name ++ ".scale", .f32, shape),
            .group_size = group,
        } };
    }

    pub fn projection(l: DFlyLoader, comptime name: []const u8, rows: usize) !DenseWeight {
        if (l.quant == .none) return .{ .bf16 = try l.projectionPlane(name ++ ".weight", name ++ ".weight.wh", name ++ ".weight.we", .bf16, rows, 5120) };
        const group = l.quant.groupSize();
        const scale = if (group != 0)
            try l.projectionPlane(name ++ ".scale", name ++ ".wh.scale", name ++ ".we.scale", .f32, rows, 5120 / group)
        else if (!l.split_file)
            try l.tensor(name ++ ".scale", .f32, &.{rows})
        else blk: {
            const wh = try l.view(name ++ ".wh.scale", .f32, &.{rows});
            const we = try l.view(name ++ ".we.scale", .f32, &.{rows});
            if (!std.mem.eql(u8, wh.bytes, we.bytes)) return error.BadDFlyTensor;
            break :blk try l.tensor(name ++ ".wh.scale", .f32, &.{rows});
        };
        return .{ .w8a16 = .{
            .qweight = try l.projectionPlane(name ++ ".qweight", name ++ ".wh.qweight", name ++ ".we.qweight", .i8, rows, 5120),
            .scale = scale,
            .group_size = group,
        } };
    }

    fn projectionPlane(l: DFlyLoader, name: []const u8, wh: []const u8, we: []const u8, dtype: st.DType, rows: usize, half_k: usize) !u64 {
        const half_bytes = half_k * dtype.size();
        if (!l.prebatch and !l.split_file) return l.tensor(name, dtype, &.{ rows, 2 * half_k });
        var halves: [2][]const u8 = undefined;
        if (l.split_file) {
            halves[0] = (try l.view(wh, dtype, &.{ rows, half_k })).bytes;
            halves[1] = (try l.view(we, dtype, &.{ rows, half_k })).bytes;
        } else {
            const fused = (try l.view(name, dtype, &.{ rows, 2 * half_k })).bytes;
            halves = .{ fused, fused[half_bytes..] };
        }
        const owner = l.owner orelse return 0;
        var b = try cuda.DeviceBuffer.alloc(l.driver.?, rows * half_bytes * 2);
        errdefer b.free();
        const src_stride: usize = if (l.split_file) half_bytes else 2 * half_bytes;
        var first: usize = 0;
        while (first < rows) {
            const count = @min(rows - first, l.staging.len / (2 * half_bytes));
            const bytes = count * half_bytes;
            stageProjection(l.staging[0 .. 2 * bytes], halves, first, count, half_bytes, src_stride, l.prebatch);
            if (l.prebatch) {
                try b.upload(first * half_bytes, l.staging[0..bytes]);
                try b.upload((rows + first) * half_bytes, l.staging[bytes..][0..bytes]);
            } else try b.upload(first * 2 * half_bytes, l.staging[0 .. 2 * bytes]);
            first += count;
        }
        try owner.buffers.append(owner.gpa, b);
        owner.bytes += b.len;
        return b.ptr;
    }

    fn correctionAttentionInput(l: DFlyLoader, comptime name: []const u8, rows: usize) !DenseWeight {
        // Both Q/K paths use [out,10240] on device. A shard can split the MLP
        // while storing one or both attention matrices in their original layout.
        var buf: [160]u8 = undefined;
        const fused = try std.fmt.bufPrint(&buf, "{s}{s}.{s}", .{ l.prefix, name, if (l.quant == .none) "weight" else "qweight" });
        if (l.file.names.contains(fused)) return l.dense(name, rows, 10240);
        var joined = l;
        joined.prebatch = false;
        return joined.projection(name, rows);
    }

    fn attention(l: DFlyLoader, corr: bool) !DFlyAttention {
        return .{
            .q_in = if (corr) try l.correctionAttentionInput("q_in", 1280) else try l.dense("wq_a", 1280, 5120),
            .q_norm = try l.tensor("q_norm.weight", .bf16, &.{1280}),
            .wq_b = try l.dense("wq_b", 16384, 1280),
            .kv_in = if (corr) try l.correctionAttentionInput("kv_in", 512) else try l.dense("wkv", 512, 5120),
            .kv_norm = try l.tensor("kv_norm.weight", .bf16, &.{512}),
            .wo_a = try l.dense("wo_a", 4096, 4096),
            .wo_b = try l.dense("wo_b", 5120, 4096),
            .sink = try l.tensor("attn_sink", .f32, &.{32}),
        };
    }

    pub fn sharedExpert(l: DFlyLoader) !DFlySharedExpert {
        return .{
            .gate = try l.dense("ffn.shared_experts.w1", 1152, 5120),
            .up = try l.dense("ffn.shared_experts.w3", 1152, 5120),
            .down = try l.dense("ffn.shared_experts.w2", 5120, 1152),
        };
    }

    pub fn fusionProj(l: DFlyLoader, mode: QuantEhProj, rows: usize, k: usize) !struct { bf16: u64, w8a16: ?@import("mxfp4.zig").W8A16 } {
        return switch (mode) {
            .none => .{ .bf16 = try l.tensor("mtp_fusion.eh_proj.weight", .bf16, &.{ rows, k }), .w8a16 = null },
            .w8_g128_tp2_out => .{
                .bf16 = 0,
                .w8a16 = .{
                    .qweight = try l.tensor("mtp_fusion.eh_proj.qweight", .i8, &.{ rows / 2, k }),
                    .scale = try l.tensor("mtp_fusion.eh_proj.scale", .f32, &.{ rows / 2, k / 128 }),
                    .group_size = 128,
                },
            },
        };
    }

    fn mix(l: DFlyLoader, comptime prefix: []const u8) ![3]u64 {
        return .{ try l.tensor(prefix ++ "_fn", .f32, &.{ 24, 20480 }), try l.tensor(prefix ++ "_scale", .f32, &.{3}), try l.tensor(prefix ++ "_base", .f32, &.{24}) };
    }
};

pub const DFlyShard = struct {
    file: st.File,
    split_wh_we: bool,
    quant_w8a16: QuantW8A16,
    quant_eh_proj: QuantEhProj = .none,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, path: []const u8, rank: u32) !DFlyShard {
        var file = try st.File.open(gpa, io, path);
        errdefer file.close(io);
        const layout = try shardLayout(gpa, file.map.memory[8..file.data], rank);
        return .{ .file = file, .split_wh_we = layout.split, .quant_w8a16 = layout.quant, .quant_eh_proj = layout.eh_proj };
    }
};

const ShardLayout = struct { split: bool, quant: QuantW8A16, eh_proj: QuantEhProj };

fn shardLayout(gpa: std.mem.Allocator, json: []const u8, rank: u32) !ShardLayout {
    const Header = struct { __metadata__: struct { model: []const u8, tp_rank: []const u8, tp_size: []const u8, split_wh_we: []const u8, quant_w8a16: []const u8 = "none", w8a16_group_size: ?[]const u8 = null, quant_eh_proj: []const u8 = "none" } };
    var header = try std.json.parseFromSlice(Header, gpa, json, .{ .ignore_unknown_fields = true });
    defer header.deinit();
    const meta = header.value.__metadata__;
    if (rank >= 2 or !std.mem.eql(u8, meta.tp_rank, if (rank == 0) "0" else "1") or
        !std.mem.eql(u8, meta.tp_size, "2") or !std.mem.eql(u8, meta.model, "DFly2-B6")) return error.BadDFlyShard;
    const split_file = std.mem.eql(u8, meta.split_wh_we, "true");
    if (!split_file and !std.mem.eql(u8, meta.split_wh_we, "false")) return error.BadDFlyShard;
    const quant = std.meta.stringToEnum(QuantW8A16, meta.quant_w8a16) orelse return error.BadDFlyShard;
    if (meta.w8a16_group_size) |text| {
        const group = std.fmt.parseUnsigned(u32, text, 10) catch return error.BadDFlyShard;
        if (quant != .none and group != quant.groupSize()) return error.BadDFlyShard;
    }
    const eh_proj = std.meta.stringToEnum(QuantEhProj, meta.quant_eh_proj) orelse return error.BadDFlyShard;
    return .{ .split = split_file, .quant = quant, .eh_proj = eh_proj };
}

test "prebatch default comes from the validated rank shard header" {
    const prefix = "{\"__metadata__\":{\"model\":\"DFly2-B6\",\"tp_rank\":\"1\",\"tp_size\":\"2\",\"split_wh_we\":";
    const split = prefix ++ "\"true\"}}";
    try std.testing.expect((try shardLayout(std.testing.allocator, split, 1)).split);
    try std.testing.expect(!(try shardLayout(std.testing.allocator, prefix ++ "\"false\"}}", 1)).split);
    try std.testing.expectError(error.BadDFlyShard, shardLayout(std.testing.allocator, split, 0));
    try std.testing.expectError(error.BadDFlyShard, shardLayout(std.testing.allocator, prefix ++ "\"1\"}}", 1));
}

test "DFly shard metadata selects the BF16 or W8A16 dense tensors in each scope" {
    const io = std.testing.io;
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(path);
    const filename = try std.fs.path.join(a, &.{ path, "rank0.safetensors" });
    defer a.free(filename);
    const prefix =
        \\{"__metadata__":{"model":"DFly2-B6","tp_rank":"0","tp_size":"2","split_wh_we":"false",
    ;
    const entries =
        \\},"a.weight":{"dtype":"BF16","shape":[1,10240],"data_offsets":[0,20480]},
        \\"a.qweight":{"dtype":"I8","shape":[1,10240],"data_offsets":[20480,30720]},
        \\"a.scale":{"dtype":"F32","shape":[1,80],"data_offsets":[30720,31040]}}
    ;
    inline for (.{ QuantW8A16.none, QuantW8A16.hc_g128, QuantW8A16.all_g128 }) |mode| {
        const header = prefix ++ "\"quant_w8a16\":\"" ++ @tagName(mode) ++ "\"" ++ entries;
        var file: [8 + header.len + 31040]u8 = @splat(0);
        std.mem.writeInt(u64, file[0..8], header.len, .little);
        @memcpy(file[8..][0..header.len], header);
        try tmp.dir.writeFile(io, .{ .sub_path = "rank0.safetensors", .data = &file });
        var shard_file = try DFlyShard.open(a, io, filename, 0);
        defer shard_file.file.close(io);
        try std.testing.expectEqual(mode, shard_file.quant_w8a16);
        var loader = DFlyLoader.init(&shard_file, null, null, &.{}, false);
        loader.prefix = "";
        const correction = try loader.dense("a", 1, 10240);
        try std.testing.expectEqual(mode != .none, correction == .w8a16);
        loader.split_file = true;
        loader.prebatch = true;
        try std.testing.expectEqual(correction, try loader.correctionAttentionInput("a", 1));
        loader.quant = mode.backbone();
        const layer = try loader.dense("a", 1, 10240);
        try std.testing.expectEqual(mode == .all_g128, layer == .w8a16);
    }
    try std.testing.expectError(error.BadDFlyShard, shardLayout(a, prefix ++ "\"quant_w8a16\":\"hc_g128\",\"w8a16_group_size\":\"32\"}}", 0));
    try std.testing.expectError(error.BadDFlyShard, shardLayout(a, prefix ++ "\"quant_w8a16\":\"all_g64\"}}", 0));
}

test "DFly shard metadata and loader support optional TP2 output-sharded W8A16 eh_proj" {
    const io = std.testing.io;
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(path);
    const filename = try std.fs.path.join(a, &.{ path, "rank0.safetensors" });
    defer a.free(filename);

    const legacy_hdr =
        \\{"__metadata__":{"model":"DFly2-B6","tp_rank":"0","tp_size":"2","split_wh_we":"false"},
        \\"model.mtp_fusion.eh_proj.weight":{"dtype":"BF16","shape":[4,256],"data_offsets":[0,2048]}}
    ;
    {
        var file: [8 + legacy_hdr.len + 2048]u8 = @splat(0);
        std.mem.writeInt(u64, file[0..8], legacy_hdr.len, .little);
        @memcpy(file[8..][0..legacy_hdr.len], legacy_hdr);
        try tmp.dir.writeFile(io, .{ .sub_path = "rank0.safetensors", .data = &file });
        var shard_file = try DFlyShard.open(a, io, filename, 0);
        defer shard_file.file.close(io);
        try std.testing.expectEqual(QuantEhProj.none, shard_file.quant_eh_proj);
        const loader = DFlyLoader.init(&shard_file, null, null, &.{}, false);
        const fp = try loader.fusionProj(shard_file.quant_eh_proj, 4, 256);
        try std.testing.expectEqual(@as(u64, 0), fp.bf16);
        try std.testing.expect(fp.w8a16 == null);
    }

    const quant_hdr =
        \\{"__metadata__":{"model":"DFly2-B6","tp_rank":"0","tp_size":"2","split_wh_we":"false","quant_eh_proj":"w8_g128_tp2_out"},
        \\"model.mtp_fusion.eh_proj.qweight":{"dtype":"I8","shape":[2,256],"data_offsets":[0,512]},
        \\"model.mtp_fusion.eh_proj.scale":{"dtype":"F32","shape":[2,2],"data_offsets":[512,528]}}
    ;
    {
        var file: [8 + quant_hdr.len + 528]u8 = @splat(0);
        std.mem.writeInt(u64, file[0..8], quant_hdr.len, .little);
        @memcpy(file[8..][0..quant_hdr.len], quant_hdr);
        try tmp.dir.writeFile(io, .{ .sub_path = "rank0.safetensors", .data = &file });
        var shard_file = try DFlyShard.open(a, io, filename, 0);
        defer shard_file.file.close(io);
        try std.testing.expectEqual(QuantEhProj.w8_g128_tp2_out, shard_file.quant_eh_proj);
        const loader = DFlyLoader.init(&shard_file, null, null, &.{}, false);
        const fp = try loader.fusionProj(shard_file.quant_eh_proj, 4, 256);
        try std.testing.expectEqual(@as(u64, 0), fp.bf16);
        try std.testing.expectEqual(@as(u32, 128), fp.w8a16.?.group_size);
    }

    const bad_meta = "{\"__metadata__\":{\"model\":\"DFly2-B6\",\"tp_rank\":\"0\",\"tp_size\":\"2\",\"split_wh_we\":\"false\",\"quant_eh_proj\":\"w8_col\"}}";
    try std.testing.expectError(error.BadDFlyShard, shardLayout(a, bad_meta, 0));
}

test "prebatched embedding matrix offsets preserve per-row and grouped scales" {
    for ([_]QuantW8A16{ .hc_row, .all_row, .hc_g32, .all_g32, .hc_g128, .all_g128 }, [_]usize{ 0, 0, 32, 32, 128, 128 }) |mode, group| {
        try std.testing.expectEqual(group, mode.groupSize());
        const w: DenseWeight = .{ .w8a16 = .{ .qweight = 80, .scale = 16, .group_size = mode.groupSize() } };
        const e = w.embeddingHalf(3, 5120).w8a16;
        try std.testing.expectEqual(80 + 3 * 5120, e.qweight);
        try std.testing.expectEqual(16 + (if (group == 0) 0 else 4 * 3 * 5120 / group), e.scale);
    }
    const w: DenseWeight = .{ .bf16 = 80 };
    try std.testing.expectEqual(80 + 3 * 5120 * 2, w.embeddingHalf(3, 5120).bf16);
}

pub fn checkDFly(gpa: std.mem.Allocator, io: std.Io, path: []const u8, rank: u32) !void {
    var shard = try DFlyShard.open(gpa, io, path, rank);
    defer shard.file.close(io);
    _ = try loadDFly(&shard, null, null, false);
}

pub fn loadDFly(shard: *const DFlyShard, owner: ?*Weights, d: ?*const cuda.Driver, prebatch: bool) !DFlyWeights {
    const staging = try std.heap.page_allocator.alloc(u8, if (owner != null) 8 << 20 else 0);
    defer std.heap.page_allocator.free(staging);
    const l = DFlyLoader.init(shard, owner, d, staging, prebatch);
    var w: DFlyWeights = undefined;
    w.prebatch = prebatch;
    for (&w.layers, 0..) |*layer, j| {
        var buf: [64]u8 = undefined;
        var p = l;
        p.quant = l.quant.backbone();
        p.prefix = try std.fmt.bufPrint(&buf, "model.layers.{d}.", .{j});
        var abuf: [64]u8 = undefined;
        var a = p;
        a.prefix = try std.fmt.bufPrint(&abuf, "{s}attn.", .{p.prefix});
        layer.* = .{
            .attn = try a.attention(false),
            .attn_norm = try p.tensor("attn_norm.weight", .bf16, &.{5120}),
            .ffn_norm = try p.tensor("ffn_norm.weight", .bf16, &.{5120}),
            .hc_attn = try p.mix("hc_attn"),
            .hc_ffn = try p.mix("hc_ffn"),
            .router = try p.tensor("ffn.gate.weight", .bf16, &.{ 128, 5120 }),
            .bias = try p.tensor("ffn.gate.bias", .f32, &.{128}),
            .bias_vl = try p.tensor("ffn.gate.bias_vl", .f32, &.{128}),
            .shared_expert = try p.sharedExpert(),
            .experts = .{
                .gu_codes = try p.tensor("ffn.experts.gate_up.weight", .u8, &.{ 128, 1152, 20, 256 }),
                .gu_scales = try p.tensor("ffn.experts.gate_up.scale", .u8, &.{ 128, 1152, 20, 16 }),
                .down_codes = try p.tensor("ffn.experts.down.weight", .u8, &.{ 128, 5120, 576 }),
                .down_scales = try p.tensor("ffn.experts.down.scale", .u8, &.{ 128, 5120, 36 }),
            },
        };
    }
    w.final_norm = try l.tensor("final_norm.weight", .bf16, &.{5120});
    w.enorm = try l.tensor("mtp_fusion.enorm.weight", .bf16, &.{5120});
    w.hnorm = try l.tensor("mtp_fusion.hnorm.weight", .bf16, &.{5120});
    w.fusion_gate = try l.tensor("mtp_fusion.gate", .bf16, &.{5120});
    const fp = try l.fusionProj(shard.quant_eh_proj, 5120, 10240);
    w.fusion_proj = fp.bf16;
    w.fusion_proj_w8a16 = fp.w8a16;
    var p = l;
    p.prefix = "model.hidden_correction.";
    w.hidden_norm = try p.tensor("hidden_norm.weight", .bf16, &.{5120});
    w.embed_norm = try p.tensor("embed_norm.weight", .bf16, &.{5120});
    w.gate_proj = try p.projection("gate_proj", 2560);
    w.up_proj = try p.projection("up_proj", 2560);
    w.down_proj = try p.dense("down_proj", 5120, 2560);
    p.prefix = "model.hidden_correction.attention.";
    w.attention = try p.attention(true);
    w.block_gate = try p.projectionPlane("block_gate.weight", "block_gate.weight.wh", "block_gate.weight.we", .bf16, 32, 5120);
    w.block_gate_bias = try p.tensor("block_gate_bias", .f32, &.{ 32, 16 });
    w.block_rel_bias = try p.tensor("block_rel_bias", .f32, &.{ 32, 16 });
    w.block_sink = try p.tensor("block_sink", .f32, &.{32});
    return w;
}

fn stageProjection(dst: []u8, halves: [2][]const u8, first: usize, count: usize, half_bytes: usize, src_stride: usize, split: bool) void {
    for (halves, 0..) |src, half| {
        for (0..count) |i| {
            const at = if (split) half * count + i else 2 * i + half;
            @memcpy(dst[at * half_bytes ..][0..half_bytes], src[(first + i) * src_stride ..][0..half_bytes]);
        }
    }
}

test "correction shards split and interleave across staging chunk boundaries" {
    const fused = "aAbBcC";
    const halves: [2][]const u8 = .{ "abc", "ABC" };
    var dst: [4]u8 = undefined;
    for ([_]bool{ false, true }) |split| {
        stageProjection(&dst, .{ fused, fused[1..] }, 1, 2, 1, 2, split);
        try std.testing.expectEqualStrings(if (split) "bcBC" else "bBcC", &dst);
        stageProjection(&dst, halves, 1, 2, 1, 1, split);
        try std.testing.expectEqualStrings(if (split) "bcBC" else "bBcC", &dst);
    }
}
