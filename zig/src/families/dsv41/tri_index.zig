//! kernels.py's indexer launches: the compressed keys' scores (a row a program in decode windows, row tiles in prompt
//! chunks), their top-k keys and tile maxima, the pool-only keys and the selection, each as its Python wrapper does.
const std = @import("std");
const cuda = @import("cuda");
const tri = @import("tri.zig");
const aot = cuda.aot;
const Tri = tri.Tri;
const Engine = @import("prompt.zig").Engine;
const ops = @import("ops.zig");
const u = tri.u;
const p = aot.ptr;

/// kernels.DECODE_ROWS (TF_DS_DECODE_ROWS unset): calls of at most this many rows take the row-invariant kernels.
pub const decode_rows = 16;
/// The score kernels' key tile: index_score's bn and TOPK_PRUNE_BN (the tile maxima's).
pub const tile = 64;
/// kernels.TOPK_FUSED_MAX (TF_DS_TOPK_FUSED_MAX unset): keys a row the fused selection takes at most.
pub const topk_fused_max = 4096;
/// kernels.IDX_RB with IDX_TREE on (TF_DS_IDX_TREE / TF_DS_IDX_RB unset): prompt chunks' scores one row a program.
const idx_rb = 1;
/// What topk_select_pruned's `every` holds in each row: a visible count past every tile position.
pub const every_vis: i64 = 1 << 40;

fn ci(name: []const u8, v: usize) aot.Const {
    return aot.ci(name, @intCast(v));
}

fn cb(name: []const u8, v: bool) aot.Const {
    return aot.ci(name, @intFromBool(v));
}

fn int(name: []const u8, v: usize) aot.Arg {
    return aot.int(name, @intCast(v));
}

/// kernels._pow2.
fn pow2(n: usize) bool {
    return n > 0 and n & (n - 1) == 0;
}

/// index_score's k: the indexer's keys, a packed FP4 pair (codes u8 [N, ID/2], E8M0 scales u8 [N, ID/32]) or bf16 [N, ID].
pub const IndexK = union(enum) {
    fp4: struct { codes: u64, scales: u64 },
    bf16: u64,

    fn ty(k: IndexK) []const u8 {
        return if (k == .fp4) "*u8" else "*bf16";
    }

    fn codes(k: IndexK) u64 {
        return switch (k) {
            .fp4 => |f| f.codes,
            .bf16 => |a| a,
        };
    }

    fn scales(k: IndexK) u64 {
        return switch (k) {
            .fp4 => |f| f.scales,
            .bf16 => |a| a,
        };
    }
};

/// index_keys' cand: the candidate pool's block mask (bool [R, >= cdiv(n, cand_block)], read as u8) and its row stride.
pub const Cand = struct { mask: u64, stride: usize };

/// index_score: q [R, IH, ID], k, w [R, IH], vis [R] -> out [R, n] fp32 scores; `keys`: int64 keys; `tmax`: tile maxima.
pub fn indexScore(t: Tri, q: u64, k: IndexK, w: u64, vis: u64, n: usize, out: u64, base: ?u64, keys: bool, tmax: ?u64, rowwise: bool, rows: usize, ih: usize, id: usize) !void {
    const nt = tri.cdiv(n, tile);
    const ot: []const u8 = if (keys) "*i64" else "*fp32";
    // tmax [R, cdiv(n, 64)] int64 (its maxima only with keys); without it the kernel gets out there
    const tm = p("TMAX", if (tmax != null) "*i64" else ot, tmax orelse out);
    if (rows <= tri.decode_rows or rowwise) {
        // base [R]: each row's first pool row (concurrent rounds); vis stands in for it and for the candidate mask
        // HAS_CAND, CB and DEAD_PAD at the kernel's defaults (index_score passes none of them)
        // SKIP_DEAD: switch "tile_skip" (served on), a tile wholly at or past vis skips its dots
        return t.run("_index_score", .{ u(rows), nt, 1 }, &.{
            p("Q", "*bf16", q),     p("K", k.ty(), k.codes()), p("KS", k.ty(), k.scales()), p("Wt", "*bf16", w),
            p("VIS", "*i64", vis),  p("OUT", ot, out),         int("n", n),                 p("KB", "*i64", base orelse vis),
            p("CAND", "*i64", vis), int("cs", 0),              tm,                          int("nt", nt),
        }, &.{
            ci("IH", ih),          ci("ID", id), ci("BN", tile),   cb("PACKED", k == .fp4),               cb("HAS_BASE", base != null), t.pdlConst(),
            cb("HAS_CAND", false), ci("CB", 8),  cb("KEYS", keys), cb("HAS_TMAX", tmax != null and keys), cb("SKIP_DEAD", true),        cb("DEAD_PAD", false),
        });
    }
    std.debug.assert(base == null);
    try t.run("_index_score_rows", .{ tri.cdiv(rows, idx_rb), nt, 1 }, &.{
        p("Q", "*bf16", q),    p("K", k.ty(), k.codes()), p("KS", k.ty(), k.scales()), p("Wt", "*bf16", w),
        p("VIS", "*i64", vis), p("OUT", ot, out),         int("n", n),                 int("rows", rows),
        tm,                    int("nt", nt),
    }, &.{
        ci("IH", ih),     ci("ID", id),                          ci("BN", tile),   ci("RB", idx_rb), cb("PACKED", k == .fp4),
        cb("KEYS", keys), cb("HAS_TMAX", tmax != null and keys), cb("TREE", true),
    });
}

/// Native packed prefill scores. Tag the existing prompt agreement word so the off
/// case preserves the wire protocol, including an independently enabled sparse MLA.
pub const NativeScore = struct {
    module: cuda.Module,
    function: cuda.Function,
    compact: ?cuda.Function = null,
    digest: u64,
    flags: Flags,

    pub const Flags = struct { legacy: bool, r8: bool };

    pub fn load(d: *const cuda.Driver, image: []const u8, flags: Flags) !NativeScore {
        var module = try cuda.Module.load(d, image);
        errdefer module.unload();
        return .{
            .module = module,
            .function = try module.function(if (flags.r8) "dsv41_index_score_r8" else "dsv41_index_score"),
            .compact = if (ops.enabled("TF_DS_INDEX_SCORE_U32"))
                try module.function(if (flags.r8) "dsv41_index_score_r8_u32" else "dsv41_index_score_u32")
            else
                null,
            .digest = std.hash.Wyhash.hash(0, image),
            .flags = flags,
        };
    }

    const tag: u64 = (@as(u64, 1) << 63) | 1;
    const failed: u64 = std.math.maxInt(u64) - 2;

    pub fn promptAgreement(previous: anyerror!u64, result: anyerror!?NativeScore) !u64 {
        const word = try previous;
        const optional = result catch return failed;
        const loaded = optional orelse {
            if (!ops.enabled("TF_DS_INDEX_SCORE_U32")) return word;
            return (std.hash.Wyhash.hash(word, "embedded-index-u32") | tag) & ~@as(u64, 4);
        };
        // Sparse MLA uses an even high-bit tag. Clear bit 2 to reserve both failure sentinels.
        const seed = if (loaded.compact != null) std.hash.Wyhash.hash(word, "index-u32") else word;
        const legacy = (std.hash.Wyhash.hash(seed, std.mem.asBytes(&loaded.digest)) | tag) & ~@as(u64, 4);
        // R8 has bit 2 set and bit 3 clear. Both failure sentinels have bit 3 set.
        if (!loaded.flags.r8) return legacy;
        // Bit 1 explicitly agrees TF_DS_INDEX_SCORE_CUDA even when R8 takes precedence.
        return ((legacy | 4) & ~@as(u64, 10)) | (@as(u64, @intFromBool(loaded.flags.legacy)) << 1);
    }

    pub fn checkAgreement(mine: u64, peer: u64) !void {
        if (mine == failed or peer == failed) return error.IndexScoreLoadFailed;
        if (mine != peer and (mine & tag == tag or peer & tag == tag)) return error.IndexScoreConfigMismatch;
    }
};

/// The public i64 scoring hook always produces packed keys.
pub fn prefillKeys(t: Tri, native: ?*const NativeScore, q: u64, k: IndexK, w: u64, vis: u64, n: usize, out: u64, tmax: ?u64, rows: usize, ih: usize, id: usize) !void {
    _ = try prefillScore(t, native, null, q, k, w, vis, n, out, tmax, rows, ih, id);
}

/// Return the format actually written for this sub-block. A tail falling back
/// to AOT always produces i64, even after a compact native sub-block.
pub fn prefillScore(t: Tri, native: ?*const NativeScore, available_compact: ?ops.Compact, q: u64, k: IndexK, w: u64, vis: u64, n: usize, out: u64, tmax: ?u64, rows: usize, ih: usize, id: usize) !ops.KeyFormat {
    // The embedded scorer only writes u32. Without a native i64 scorer, small rows use AOT.
    const compact = if (n >= ops.topk_min_width) available_compact else null;
    const r8 = if (native) |scorer| scorer.flags.r8 else false;
    const block_rows: usize = if (r8) 8 else 16;
    const block_keys: usize = if (r8) 128 else tile;
    const fits_grid = rows >= 64 and rows <= 65535 * block_rows and n > 0 and n <= std.math.maxInt(i32);
    const aligned_keys = k == .fp4 and k.fp4.codes % 8 == 0 and k.fp4.scales % 4 == 0;
    if ((native == null and compact == null) or !fits_grid or ih != 32 or id != 128 or !aligned_keys or q % 16 != 0 or w % 4 != 0) {
        try indexScore(t, q, k, w, vis, n, out, null, true, tmax, false, rows, ih, id);
        return .signed_keys;
    }
    const narrow = if (compact) |c| (if (native) |scorer| scorer.compact else c.score) else null;
    const function = narrow orelse native.?.function;

    var args: cuda.Args = .{};
    args.add(q);
    args.add(k.fp4.codes);
    args.add(k.fp4.scales);
    args.add(w);
    args.add(vis);
    args.add(out);
    args.add(tmax orelse @as(u64, 0));
    args.add(@as(c_int, @intCast(rows)));
    args.add(@as(c_int, @intCast(n)));
    try cuda.launch.launch(function, .{ .grid = .{ .x = tri.cdiv(n, block_keys), .y = tri.cdiv(rows, block_rows) }, .block = .{ .x = 256 } }, t.stream, &args);
    return if (narrow != null) .ordered_u32 else .signed_keys;
}

/// index_keys: index_score's int64 keys (decode windows), apply_candidates' mask folded in; pruned_k: topk_select_pruned's k.
pub fn indexKeys(t: Tri, q: u64, k: IndexK, w: u64, vis: u64, n: usize, base: ?u64, cand: ?Cand, cand_block: usize, tmax: ?u64, pruned_k: usize, out: u64, rows: usize, ih: usize, id: usize) !void {
    std.debug.assert(rows <= tri.decode_rows);
    const nt = tri.cdiv(n, tile);
    // switch "tile_skip" (served on): dead tiles skip their dots, and write no keys when only the pruned selection reads
    const skip = true;
    // the mask as u8 (cand.view(torch.uint8)), its row stride; without one vis stands in, stride 0
    const cv = if (cand) |m| p("CAND", "*u8", m.mask) else p("CAND", "*i64", vis);
    const cs: usize = if (cand) |m| m.stride else 0;
    try t.run("_index_score", .{ u(rows), nt, 1 }, &.{
        p("Q", "*bf16", q),    p("K", k.ty(), k.codes()), p("KS", k.ty(), k.scales()),        p("Wt", "*bf16", w),
        p("VIS", "*i64", vis), p("OUT", "*i64", out),     int("n", n),                        p("KB", "*i64", base orelse vis),
        cv,                    int("cs", cs),             p("TMAX", "*i64", tmax orelse out), int("nt", nt),
    }, &.{
        ci("IH", ih),                 ci("ID", id),         ci("BN", tile),   cb("PACKED", k == .fp4),      cb("HAS_BASE", base != null), t.pdlConst(),
        cb("HAS_CAND", cand != null), ci("CB", cand_block), cb("KEYS", true), cb("HAS_TMAX", tmax != null), cb("SKIP_DEAD", skip),        cb("DEAD_PAD", skip and tmax != null and prunes(n, pruned_k)),
    });
}

/// index_keys_cand: the keys of the pool's blocks only, cblk [R, nblk] i32 (-1: none; row stride cbs) -> out [R, nblk * CB].
pub fn indexKeysCand(t: Tri, q: u64, k: IndexK, w: u64, vis: u64, n: usize, cblk: u64, cbs: usize, nblk: usize, cand_block: usize, base: ?u64, out: u64, rows: usize, ih: usize, id: usize) !void {
    std.debug.assert(rows <= tri.decode_rows);
    const nout = nblk * cand_block;
    try t.run("_index_score_cand", .{ u(rows), tri.cdiv(nout, tile), 1 }, &.{
        p("Q", "*bf16", q),               p("K", k.ty(), k.codes()), p("KS", k.ty(), k.scales()), p("Wt", "*bf16", w),
        p("VIS", "*i64", vis),            p("OUT", "*i64", out),     int("n", n),                 int("nout", nout),
        p("KB", "*i64", base orelse vis), p("CBLK", "*i32", cblk),   int("cbs", cbs),
    }, &.{ ci("IH", ih), ci("ID", id), ci("BN", tile), cb("PACKED", k == .fp4), cb("HAS_BASE", base != null), ci("CB", cand_block), t.pdlConst() });
}

/// torch's top-k, topk_select's one step that is no Triton launch: keys.topk(k, sorted=False).values into top [R, k] int64.
pub const TopK = struct {
    top: u64,
    format: ops.KeyFormat = .signed_keys,
    prefill512: ?cuda.Function = null,
    all_widths: bool = false,
    ctx: ?*const Engine = null,
    run: *const fn (ctx: ?*const Engine, t: Tri, keys: u64, ks: usize, rows: usize, n: usize, k: usize, top: u64) anyerror!void,
};

/// True when `dsv41_prefill_topk512` (register-cached single-pass radix select) handles `(k, n)`.
pub fn canUsePrefillTopk512(top: TopK, k: usize, n: usize) bool {
    const min_n: usize = if (top.all_widths) 512 else 16384;
    return top.prefill512 != null and k == 512 and n >= min_n and n <= 32768;
}

/// topk_select: keys int64 [R, n] (row stride ks) -> out [R, k] int64, the k largest keys' indices sorted, -1 past vis[r].
pub fn topkSelect(t: Tri, keys: u64, ks: usize, k: usize, vis: u64, out: u64, top: TopK, rows: usize, n: usize) !void {
    // switch "topk_fused" (served on): one launch a row for power-of-two k <= n <= TOPK_FUSED_MAX, contiguous int64 keys
    if (pow2(n) and pow2(k) and k <= n and n <= topk_fused_max and (ks == n or rows <= 1)) {
        return t.run("_topk_sel", .{ u(rows), 1, 1 }, &.{ p("KEYS", "*i64", keys), p("VIS", "*i64", vis), p("OUT", "*i64", out) }, &.{ ci("N", n), ci("KK", k), t.pdlConst() });
    }
    if (canUsePrefillTopk512(top, k, n)) {
        var args: cuda.Args = .{};
        args.add(keys);
        args.add(@as(i64, @intCast(ks)));
        args.add(@as(c_int, @intCast(n)));
        args.add(top.top);
        try cuda.launch.launch(top.prefill512.?, .{ .grid = .{ .x = u(rows) }, .block = .{ .x = 1024 } }, t.stream, &args);
    } else try top.run(top.ctx, t, keys, ks, rows, n, k, top.top);
    try t.run("_topk_finish", .{ u(rows), 1, 1 }, &.{ p("TOP", "*i64", top.top), p("VIS", "*i64", vis), p("OUT", "*i64", out) }, &.{ ci("KK", k), t.pdlConst() });
}

/// prunes: topk_select_pruned searches tiles for rows of n keys (more than TOPK_FUSED_MAX keys and more than k tiles).
pub fn prunes(n: usize, k: usize) bool {
    // switch "topk_prune" (served on)
    return k > 0 and n > topk_fused_max and tri.cdiv(n, tile) > k;
}

/// topk_select_pruned's buffers: tpos [R, k], cand [R, k * 64], every [>= R] all every_vis (constant: filled once).
pub const PrunedBufs = struct { tpos: u64, cand: u64, every: u64 };

/// topk_select_pruned: topk_select(keys, k, vis) from the k 64-key tiles whose maxima tmax [R, cdiv(n, 64)] are largest.
pub fn topkSelectPruned(t: Tri, keys: u64, ks: usize, tmax: u64, k: usize, vis: u64, out: u64, bufs: PrunedBufs, top: TopK, rows: usize, n: usize) !void {
    if (k == 0 or rows == 0) return;
    // kernels.py also falls back to topk_select when keys.stride(1) != 1: every caller's keys have unit column stride
    if (!prunes(n, k)) {
        if (top.format == .ordered_u32)
            return top.ctx.?.ops.selectKeys(t.stream, top.format, keys, ks, n, k, null, vis, out, rows);
        return topkSelect(t, keys, ks, k, vis, out, top, rows, n);
    }
    const nt = tri.cdiv(n, tile);
    try topkSelect(t, tmax, nt, k, bufs.every, bufs.tpos, top, rows, nt);
    if (top.ctx) |e| {
        if (e.ops.topk_gather != null and k <= 2048)
            return e.ops.selectKeys(t.stream, top.format, keys, ks, n, k, bufs.tpos, vis, out, rows);
    }
    if (top.format == .ordered_u32) {
        try top.ctx.?.ops.selectKeys(t.stream, top.format, keys, ks, n, k, bufs.tpos, vis, bufs.cand, rows);
    } else try t.run("_gather_tiles", .{ u(rows), u(k), 1 }, &.{
        p("KEYS", "*i64", keys), p("TPOS", "*i64", bufs.tpos), p("OUT", "*i64", bufs.cand), int("n", n), int("ks", ks),
    }, &.{ ci("BN", tile), ci("KK", k), t.pdlConst() });
    try topkSelect(t, bufs.cand, k * tile, k, vis, out, top, rows, k * tile);
}

/// score_keys: fp32 scores [R, n] (contiguous) -> out [R, n] int64 keys; tmax: each 64-key tile's largest [R, cdiv(n, 64)].
pub fn scoreKeys(t: Tri, score: u64, tmax: ?u64, out: u64, rows: usize, n: usize) !void {
    try t.run("_score_keys", .{ u(rows), tri.cdiv(n, 1024), 1 }, &.{
        p("S", "*fp32", score), p("OUT", "*i64", out), int("n", n), p("TMAX", "*i64", tmax orelse out), int("nt", tri.cdiv(n, tile)),
    }, &.{ ci("BN", 1024), cb("HAS_TMAX", tmax != null), ci("TB", tile), t.pdlConst() });
}

// -- conformance with the recorded launches ----------------------------------------------------------------------

const Case = tri.Case;

/// config.json's index_topk: rounds.py's k (and index_keys' pruned_k) is min(index_topk, n).
const index_topk = 512;

/// The recorded key cache: FP4 codes [N, ID/2] with their scales, or bf16 rows [N, ID].
fn caseK(c: Case) IndexK {
    if (2 * c.dim("K", 1) == c.dim("Q", 2)) return .{ .fp4 = .{ .codes = c.ptr("K"), .scales = c.ptr("KS") } };
    return .{ .bf16 = c.ptr("K") };
}

/// A launch of a decode round (rounds.py passes the pool's per-row bases), not of the prompt forward (attention_k: none).
fn inRound(c: Case) bool {
    return std.mem.startsWith(u8, c.v.get("phase").?.string, "round:");
}

/// A recorded int argument, passed or folded by Triton (the value 1) into a constexpr.
fn num(c: Case, name: []const u8) usize {
    return @intCast(if (c.hasConst(name)) c.constInt(name) else c.int(name));
}

/// The tests' torch top-k: nothing (no Triton launch to check).
fn noTopK(_: ?*const Engine, _: Tri, _: u64, _: usize, _: usize, _: usize, _: usize, _: u64) anyerror!void {}

test "index_score and index_keys launch _index_score as recorded" {
    try tri.conform("_index_score", struct {
        fn call(t: Tri, c: Case) !void {
            const rows = c.dim("Q", 0);
            const n = c.dim("OUT", 1);
            const keys = c.constInt("KEYS") != 0;
            const tmax: ?u64 = if (c.constInt("HAS_TMAX") != 0) c.ptr("TMAX") else null;
            const base: ?u64 = if (inRound(c)) c.ptr("KB") else null;
            if (keys and inRound(c)) {
                // rounds.py's index_keys: a pool mask is [R, blocks] (vis [R] stands in without one)
                const cand: ?Cand = if (c.rank("CAND") == 2) .{ .mask = c.ptr("CAND"), .stride = c.stride("CAND", 0) } else null;
                return indexKeys(t, c.ptr("Q"), caseK(c), c.ptr("Wt"), c.ptr("VIS"), n, base, cand, @intCast(c.constInt("CB")), tmax, @min(index_topk, n), c.ptr("OUT"), rows, c.dim("Q", 1), c.dim("Q", 2));
            }
            try indexScore(t, c.ptr("Q"), caseK(c), c.ptr("Wt"), c.ptr("VIS"), n, c.ptr("OUT"), base, keys, tmax, false, rows, c.dim("Q", 1), c.dim("Q", 2));
        }
    }.call);
}

test "index_score (prompt chunks) launches _index_score_rows as recorded" {
    try tri.conform("_index_score_rows", struct {
        fn call(t: Tri, c: Case) !void {
            const tmax: ?u64 = if (c.constInt("HAS_TMAX") != 0) c.ptr("TMAX") else null;
            try indexScore(t, c.ptr("Q"), caseK(c), c.ptr("Wt"), c.ptr("VIS"), c.dim("OUT", 1), c.ptr("OUT"), null, c.constInt("KEYS") != 0, tmax, false, c.dim("Q", 0), c.dim("Q", 1), c.dim("Q", 2));
        }
    }.call);
}

test "index_keys_cand launches _index_score_cand as recorded" {
    try tri.conform("_index_score_cand", struct {
        fn call(t: Tri, c: Case) !void {
            const base: ?u64 = if (inRound(c)) c.ptr("KB") else null;
            try indexKeysCand(t, c.ptr("Q"), caseK(c), c.ptr("Wt"), c.ptr("VIS"), num(c, "n"), c.ptr("CBLK"), c.stride("CBLK", 0), c.dim("CBLK", 1), @intCast(c.constInt("CB")), base, c.ptr("OUT"), c.dim("Q", 0), c.dim("Q", 1), c.dim("Q", 2));
        }
    }.call);
}

test "topk_select (fused) launches _topk_sel as recorded" {
    try tri.conform("_topk_sel", struct {
        fn call(t: Tri, c: Case) !void {
            const top: TopK = .{ .top = 0x7e00_0000_0000, .run = noTopK };
            try topkSelect(t, c.ptr("KEYS"), c.stride("KEYS", 0), c.dim("OUT", 1), c.ptr("VIS"), c.ptr("OUT"), top, c.dim("KEYS", 0), c.dim("KEYS", 1));
        }
    }.call);
}

test "topk_select (torch's top-k) launches _topk_finish as recorded" {
    try tri.conform("_topk_finish", struct {
        fn call(t: Tri, c: Case) !void {
            // the keys are not in the launch (torch's top-k read them): a width past the fused selection's stands in
            const n = 2 * topk_fused_max;
            const top: TopK = .{ .top = c.ptr("TOP"), .run = noTopK };
            try topkSelect(t, 0x7e00_0000_0000, n, c.dim("TOP", 1), c.ptr("VIS"), c.ptr("OUT"), top, c.dim("TOP", 0), n);
        }
    }.call);
}

test "topk_select_pruned launches _gather_tiles as recorded" {
    try tri.conform("_gather_tiles", struct {
        fn call(t: Tri, c: Case) !void {
            const bufs: PrunedBufs = .{ .tpos = c.ptr("TPOS"), .cand = c.ptr("OUT"), .every = 0x7e00_0000_0000 };
            const top: TopK = .{ .top = 0x7e00_0000_0100, .run = noTopK };
            try topkSelectPruned(t, c.ptr("KEYS"), c.stride("KEYS", 0), 0x7e00_0000_0200, c.dim("TPOS", 1), 0x7e00_0000_0300, 0x7e00_0000_0400, bufs, top, c.dim("KEYS", 0), c.dim("KEYS", 1));
        }
    }.call);
}

test "score_keys launches _score_keys as recorded" {
    try tri.conform("_score_keys", struct {
        fn call(t: Tri, c: Case) !void {
            const tmax: ?u64 = if (c.constInt("HAS_TMAX") != 0) c.ptr("TMAX") else null;
            try scoreKeys(t, c.ptr("S"), tmax, c.ptr("OUT"), c.dim("S", 0), c.dim("S", 1));
        }
    }.call);
}

test "prefill topk512 width gate preserves default range and enables mid-context widths when opt-in" {
    const dummy_fn: cuda.Function = .{ .d = undefined, .handle = null };
    const default_top: TopK = .{ .top = 0, .prefill512 = dummy_fn, .run = noTopK };
    try std.testing.expect(!canUsePrefillTopk512(default_top, 512, 4096));
    try std.testing.expect(!canUsePrefillTopk512(default_top, 512, 16383));
    try std.testing.expect(canUsePrefillTopk512(default_top, 512, 16384));
    try std.testing.expect(canUsePrefillTopk512(default_top, 512, 32768));
    try std.testing.expect(!canUsePrefillTopk512(default_top, 512, 32769));
    var all_top = default_top;
    all_top.all_widths = true;
    try std.testing.expect(!canUsePrefillTopk512(all_top, 512, 511));
    try std.testing.expect(canUsePrefillTopk512(all_top, 512, 512));
    try std.testing.expect(canUsePrefillTopk512(all_top, 512, 3072));
    try std.testing.expect(canUsePrefillTopk512(all_top, 512, 12288));
    try std.testing.expect(canUsePrefillTopk512(all_top, 512, 32768));
    try std.testing.expect(!canUsePrefillTopk512(all_top, 512, 32769));
    try std.testing.expect(!canUsePrefillTopk512(all_top, 256, 8192));
}

const dispatch_widths = [_]usize{ 2048, 2305, 4095, 4096, 8192, 32768, 46592, 131072 };

// Record the CUDA launches alongside tri.Log's Triton calls without loading a driver.
const TopkTrace = struct {
    const Id = enum(usize) { keys = 1, keys_v2, indices, indices_v2, score, score_u32, prefill512, direct_u32, gather, gather_u32 };
    const Params = ?[*]?*anyopaque;
    driver: cuda.Driver = undefined,
    last: ?Id = null,
    pdl: bool = false,

    fn stream(self: *TopkTrace) cuda.Stream {
        self.driver.api.cuLaunchKernel = launch;
        self.driver.api.cuLaunchKernelEx = launchEx;
        return .{ .d = &self.driver, .handle = @ptrCast(self) };
    }

    fn kernel(self: *TopkTrace, id: Id) cuda.Function {
        return .{ .d = &self.driver, .handle = @ptrFromInt(@backingInt(id)) };
    }

    fn launch(f: cuda.abi.Function, _: u32, _: u32, _: u32, _: u32, _: u32, _: u32, _: u32, s: cuda.abi.Stream, _: Params, _: Params) callconv(.c) c_int {
        const self: *TopkTrace = @ptrCast(@alignCast(s.?));
        self.last = @fromBackingInt(@intFromPtr(f));
        self.pdl = false;
        return 0;
    }

    fn launchEx(cfg: *const cuda.abi.LaunchConfig, f: cuda.abi.Function, _: Params, _: Params) callconv(.c) c_int {
        const self: *TopkTrace = @ptrCast(@alignCast(cfg.stream.?));
        self.last = @fromBackingInt(@intFromPtr(f));
        self.pdl = false;
        for (cfg.attrs.?[0..cfg.num_attrs]) |attr| {
            if (attr.id == .programmatic_stream_serialization) self.pdl = attr.value.int == 1;
        }
        return 0;
    }

    fn expect(self: *TopkTrace, id: ?Id, pdl: bool) !void {
        try std.testing.expectEqual(id, self.last);
        try std.testing.expectEqual(pdl, self.pdl);
        self.last = null;
        self.pdl = false;
    }
};

test "radix V2 and PDL start at 4096 columns for both keys and indices" {
    var trace: TopkTrace = .{};
    const s = trace.stream();
    var o: ops.Ops = undefined;
    o.topk_i64 = trace.kernel(.keys);
    o.topk_indices = trace.kernel(.indices);
    o.topk_pdl = true;
    for ([_]bool{ false, true }) |enabled| {
        o.topk_i64_v2 = if (enabled) trace.kernel(.keys_v2) else null;
        o.topk_indices_v2 = if (enabled) trace.kernel(.indices_v2) else null;
        for (dispatch_widths) |n| {
            const v2 = enabled and n >= 4096;
            for ([_]usize{ 1, 4 }) |rows| {
                try o.topkI64(s, 16, 131072, rows, n, 2048, 32);
                try trace.expect(if (v2) .keys_v2 else .keys, v2);
                try o.topkIndices(s, 16, 131072, rows, n, 2048, 32, 48);
                try trace.expect(if (v2) .indices_v2 else .indices, v2);
            }
        }
    }
    try o.topkI64(s, 16, 8192, 1, 8192, 2049, 32);
    try trace.expect(.keys, false);
}

test "prefill score writer and direct or pruned top-k reader agree across 4096 columns" {
    var trace: TopkTrace = .{};
    var log: tri.Log = .{ .gpa = std.testing.allocator };
    defer log.deinit();
    const t: Tri = .{ .stream = trace.stream(), .log = &log };
    var o: ops.Ops = undefined;
    o.topk_pdl = false;
    o.topk_gather = trace.kernel(.gather);
    var e: Engine = undefined;
    e.ops = &o;
    e.s = t.stream;
    var top: TopK = .{ .top = 96, .prefill512 = trace.kernel(.prefill512), .all_widths = true, .ctx = &e, .run = @import("prompt.zig").torchTopk };
    const bufs: PrunedBufs = .{ .cand = 112, .tpos = 128, .every = 144 };
    const cache: IndexK = .{ .fp4 = .{ .codes = 160, .scales = 176 } };
    for ([_]bool{ false, true }) |enabled| {
        o.compact = if (enabled) .{ .score = trace.kernel(.score_u32), .direct = trace.kernel(.direct_u32), .gather = trace.kernel(.gather_u32) } else null;
        for ([_]enum { legacy, r8, embedded }{ .legacy, .r8, .embedded }) |layout| {
            const native: NativeScore = .{
                .module = undefined,
                .function = trace.kernel(.score),
                .compact = if (enabled) trace.kernel(.score_u32) else null,
                .digest = 0,
                .flags = .{ .legacy = layout == .legacy, .r8 = layout == .r8 },
            };
            const scorer = if (layout == .embedded) null else &native;
            for (dispatch_widths) |n| {
                const narrow = enabled and n >= 4096;
                top.format = try prefillScore(t, scorer, o.compact, 16, cache, 32, 48, n, 64, 80, 64, 32, 128);
                if (scorer == null and !narrow) {
                    try trace.expect(null, false);
                    const score = log.items.getLast();
                    try std.testing.expectEqualStrings("_index_score_rows", score.name);
                    try std.testing.expectEqualStrings("*i64", score.args[5].value.ptr.ty);
                } else try trace.expect(if (narrow) .score_u32 else .score, false);
                try std.testing.expectEqual(if (narrow) ops.KeyFormat.ordered_u32 else ops.KeyFormat.signed_keys, top.format);
                try topkSelectPruned(t, 64, n, 80, 512, 48, 192, bufs, top, 64, n);
                if (n > 32768) {
                    try trace.expect(if (narrow) .gather_u32 else .gather, false);
                } else if (narrow) {
                    try trace.expect(.direct_u32, false);
                } else if (n == 2048 or n == 4096) {
                    try trace.expect(null, false);
                    const sel = log.items.getLast();
                    try std.testing.expectEqualStrings("_topk_sel", sel.name);
                    try std.testing.expectEqualStrings("*i64", sel.args[0].value.ptr.ty);
                } else try trace.expect(.prefill512, false);
            }
        }
    }
}

test "compact score tails and unaligned views always return signed AOT keys" {
    const f: cuda.Function = .{ .d = undefined, .handle = null };
    const compact: ops.Compact = .{ .score = f, .direct = f, .gather = f };
    var log: tri.Log = .{ .gpa = std.testing.allocator };
    defer log.deinit();
    const t: Tri = .{ .log = &log };
    const cache: IndexK = .{ .fp4 = .{ .codes = 128, .scales = 256 } };
    for ([_]usize{ 1, 4, 63, 64 }, 0..) |rows, i| {
        const q: u64 = if (rows == 64) 18 else 16;
        const format = try prefillScore(t, null, compact, q, cache, 32, 48, 32769, 64, 80, rows, 32, 128);
        try std.testing.expectEqual(ops.KeyFormat.signed_keys, format);
        try std.testing.expectEqualStrings(if (rows <= tri.decode_rows) "_index_score" else "_index_score_rows", log.items.items[i].name);
    }
}

test "index agreement distinguishes compact and signed keys in both native layouts" {
    const f: cuda.Function = .{ .d = undefined, .handle = null };
    for ([_]bool{ false, true }) |r8| {
        var native: NativeScore = .{ .module = undefined, .function = f, .digest = 121, .flags = .{ .legacy = !r8, .r8 = r8 } };
        const legacy = try NativeScore.promptAgreement(16, native);
        native.compact = f;
        const compact = try NativeScore.promptAgreement(16, native);
        try NativeScore.checkAgreement(compact, compact);
        try std.testing.expectError(error.IndexScoreConfigMismatch, NativeScore.checkAgreement(legacy, compact));
    }
}

test "empty compact selections skip launches and pruning requires more than k tiles" {
    const top: TopK = .{ .format = .ordered_u32, .top = 0, .run = noTopK };
    const bufs: PrunedBufs = .{ .cand = 0, .tpos = 0, .every = 0 };
    try topkSelectPruned(.{}, 0, 0, 0, 0, 0, 0, bufs, top, 4, 0);
    try topkSelectPruned(.{}, 0, 32769, 0, 512, 0, 0, bufs, top, 0, 32769);
    try std.testing.expect(!prunes(32768, 512));
    try std.testing.expect(prunes(32769, 512));
}
