//! tf-dsv41-tfq3-check: arm T's TFQ3 path on one GPU, two modes.
//!
//! kernels: the TFQ3 kernels (the image dsv41_tfq3.fatbin) on the first N experts of one rank's TFPW file: random rows
//!   (bf16, RMS 1) routed to six of them, both routed paths (per (row, slot) and grouped) into ey, their dumps for
//!   tools/tfq3_engine_verify.py (float64 reference from the decoded weights), the per-slot / grouped agreement, the
//!   combine against a host fma replay (bit for bit, an unrouted slot skipped), a CUDA graph replay against direct
//!   launches (bit for bit, new inputs after capture) and the paths' times. No model, no kit; GPU memory ~ N * 6.6 MB
//!   plus the scratch of the largest row count.
//!     tf-dsv41-tfq3-check kernels --tfpw FILE --tables FILE --image FATBIN --experts N --rows 1,4,16,64,256
//!         --out DIR [--seed S] [--iters K]
//!
//! seam: the integration on the installed kit (DESIGN 3.2 for this seam), one layer of one rank, production stopped:
//!   production's 385-expert EXL3 call (out_P) and its slot outputs y_q (seven calls with the weight 1 on slot q
//!   alone), the TFQ3 layer's shared-only EXL3 call (must equal y_6 bit for bit: the widened K2 range picks
//!   production's template), the TFQ3 combine of y_0..y_5 and the shared output (must equal out_P bit for bit:
//!   production's slot order and fma chain), then the TFQ3 layer's whole MoE (its SNR against out_P, a graph replay
//!   against direct launches) and the times of both arms; decode-window rows (< 128) and prompt rows (>= 128).
//!     tf-dsv41-tfq3-check seam --model DIR --kit DIR --cache DIR --tfq3-dir DIR --rank R --layer L
//!         [--rows 1,4,16,127,128,2048] [--iters K] [--seed S]
//! Exit 0: every bitwise check equal and every kernel output finite; 1: a check failed (named on stdout).
const std = @import("std");
const cuda = @import("cuda");
const dio = @import("core").direct_io;
const ds = @import("dsv41");
const tfq3 = ds.tfq3;
const fmt = ds.tfq3_format;
const weights = ds.weights;
const exl3_experts = ds.exl3_experts;
const exl3_linear = ds.exl3_linear;
const rank_cache = ds.rank_cache;
const Config = ds.Config;

const D: usize = 5120;
const slots = tfq3.routed_slots + 1;
const limit: f32 = 10.0;

const Args = struct {
    map: std.StringHashMap([]const u8),

    fn get(a: *const Args, k: []const u8) ?[]const u8 {
        return a.map.get(k);
    }
    fn need(a: *const Args, k: []const u8) ![]const u8 {
        return a.map.get(k) orelse {
            std.debug.print("missing --{s}\n", .{k});
            return error.MissingArgument;
        };
    }
    fn int(a: *const Args, k: []const u8, default: usize) !usize {
        return if (a.map.get(k)) |v| try std.fmt.parseInt(usize, v, 10) else default;
    }
    fn rows(a: *const Args, gpa: std.mem.Allocator, default: []const u8) ![]usize {
        var list: std.ArrayList(usize) = .empty;
        var it = std.mem.splitScalar(u8, a.map.get("rows") orelse default, ',');
        while (it.next()) |r| try list.append(gpa, try std.fmt.parseInt(usize, r, 10));
        return list.toOwnedSlice(gpa);
    }
};

/// Device buffers freed together.
const Pool = struct {
    d: *const cuda.Driver,
    gpa: std.mem.Allocator,
    bufs: std.ArrayList(cuda.DeviceBuffer) = .empty,

    fn take(p: *Pool, bytes: usize) !u64 {
        var b = try cuda.DeviceBuffer.alloc(p.d, @max(bytes, 4));
        errdefer b.free();
        try p.bufs.append(p.gpa, b);
        return b.ptr;
    }
    fn deinit(p: *Pool) void {
        for (p.bufs.items) |*b| b.free();
        p.bufs.deinit(p.gpa);
    }
};

// every copy and fill in the check stream's order (it is non-blocking: the legacy stream's calls would not wait for
// its kernels), a download waited for
var the_stream: cuda.Stream = undefined;

fn up(d: *const cuda.Driver, dst: u64, bytes: []const u8) !void {
    try d.check(d.api.cuMemcpyHtoDAsync_v2(dst, bytes.ptr, bytes.len, the_stream.handle), "cuMemcpyHtoDAsync");
    try the_stream.synchronize();
}
fn down(d: *const cuda.Driver, out: []u8, src: u64) !void {
    try d.check(d.api.cuMemcpyDtoHAsync_v2(out.ptr, src, out.len, the_stream.handle), "cuMemcpyDtoHAsync");
    try the_stream.synchronize();
}
fn memset32(d: *const cuda.Driver, dst: u64, v: u32, words: usize) !void {
    try d.check(d.api.cuMemsetD32Async(dst, v, words, the_stream.handle), "cuMemsetD32Async");
}
fn memset8(d: *const cuda.Driver, dst: u64, v: u8, bytes: usize) !void {
    try d.check(d.api.cuMemsetD8Async(dst, v, bytes, the_stream.handle), "cuMemsetD8Async");
}

fn bf16(x: f32) u16 {
    const b: u32 = @bitCast(x);
    return @intCast((b + 0x7FFF + ((b >> 16) & 1)) >> 16);
}

/// x bf16 [r, D] with RMS 1, picks int32 [r, 7] (six distinct of [0, n), the shared id in slot 6), wts fp32 [r, 7]
/// (routed weights in (0.05, 0.5), the shared slot 1).
fn inputs(rnd: std.Random, x: []u16, pick: []i32, wts: []f32, r: usize, n: usize, shared_id: i32) void {
    for (x[0 .. r * D]) |*v| v.* = bf16(@floatCast(rnd.floatNorm(f64)));
    for (0..r) |row| {
        var q: usize = 0;
        while (q < tfq3.routed_slots) {
            const e: i32 = @intCast(rnd.uintLessThan(usize, n));
            var dup = false;
            for (pick[row * slots ..][0..q]) |p| dup = dup or p == e;
            if (dup and n >= tfq3.routed_slots) continue;
            pick[row * slots + q] = e;
            wts[row * slots + q] = 0.05 + 0.45 * rnd.float(f32);
            q += 1;
        }
        pick[row * slots + 6] = shared_id;
        wts[row * slots + 6] = 1.0;
    }
}

fn finite(v: []const f32) bool {
    for (v) |x| if (!std.math.isFinite(x)) return false;
    return true;
}

/// Bitwise equal, +0 and -0 taken as equal; the first differing index, else null.
fn firstDiff(a: []const f32, b: []const f32) ?usize {
    for (a, b, 0..) |x, y, i| {
        const bx: u32 = @bitCast(x);
        const by: u32 = @bitCast(y);
        if (bx != by and !(x == 0 and y == 0)) return i;
    }
    return null;
}

fn snrDb(ref: []const f32, x: []const f32) f64 {
    var s: f64 = 0;
    var n: f64 = 0;
    for (ref, x) |a, b| {
        s += @as(f64, a) * a;
        n += (@as(f64, a) - b) * (@as(f64, a) - b);
    }
    return 10 * std.math.log10(s / @max(n, 1e-300));
}

var failures: usize = 0;

fn check(ok: bool, comptime what: []const u8, args: anytype) void {
    if (!ok) failures += 1;
    std.debug.print("{s} " ++ what ++ "\n", .{if (ok) "ok  " else "FAIL"} ++ args);
}

pub fn main(init: std.process.Init) !u8 {
    const gpa = init.gpa;
    const argv = try init.minimal.args.toSlice(init.arena.allocator());
    if (argv.len < 2) {
        std.debug.print("usage: tf-dsv41-tfq3-check kernels|seam --key value ... (see the file's header)\n", .{});
        return 2;
    }
    var a: Args = .{ .map = .init(init.arena.allocator()) };
    var i: usize = 2;
    while (i + 1 < argv.len) : (i += 2) {
        if (!std.mem.startsWith(u8, argv[i], "--")) return error.BadArgument;
        try a.map.put(argv[i][2..], argv[i + 1]);
    }
    if (i != argv.len) return error.BadArgument;
    const mode = argv[1];
    if (std.mem.eql(u8, mode, "kernels")) {
        try kernels(gpa, init.io, &a);
    } else if (std.mem.eql(u8, mode, "seam")) {
        try seam(gpa, init.io, &a);
    } else return error.BadMode;
    std.debug.print("{s}: {d} failed checks\n", .{ if (failures == 0) "PASS" else "FAIL", failures });
    return if (failures == 0) 0 else 1;
}

fn readFile(gpa: std.mem.Allocator, io: std.Io, path: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAllocOptions(io, path, gpa, .limited(1 << 28), .@"16", null);
}

fn writeFile(io: std.Io, dir: []const u8, name: []const u8, bytes: []const u8) !void {
    var pb: [1024]u8 = undefined;
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&pb, "{s}/{s}", .{ dir, name }), .data = bytes });
}

/// The first `n` experts of one rank's TFPW file on the device (every meta, the words and scales the n experts use).
fn loadSubset(gpa: std.mem.Allocator, pool: *Pool, path: []const u8, rank: usize, n: usize) !struct { lay: tfq3.Layer, layer: u32 } {
    const pz = try std.fs.path.joinZ(gpa, &.{path});
    defer gpa.free(pz);
    var f = try dio.File.open(pz);
    defer f.close();
    const end = std.c.lseek(f.fd, 0, std.c.SEEK.END);
    if (end < 0) return error.ReadFailed;
    const buf = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(dio.alignment), (64 << 20) + 2 * dio.alignment);
    defer std.heap.page_allocator.free(buf);
    const h = std.mem.bytesToValue(fmt.TfpwHeader, (try f.read(buf, 0, @sizeOf(fmt.TfpwHeader)))[0..@sizeOf(fmt.TfpwHeader)]);
    try tfq3.checkHeader(h, @intCast(end), h.layer_idx, rank, h.num_experts, h.hidden_size, h.moe_inter);
    if (n == 0 or n > h.num_experts) return error.BadExperts;
    const small = try f.read(buf, h.off_meta, @intCast(h.off_weights - h.off_meta));
    const meta_bytes = @as(usize, h.num_experts) * @sizeOf(fmt.TfpwExpertMeta);
    const metas: []align(1) const fmt.TfpwExpertMeta = std.mem.bytesAsSlice(fmt.TfpwExpertMeta, small[0..meta_bytes]);
    var lay: tfq3.Layer = .{ .words = 0, .scales = 0, .metas = 0, .experts = h.num_experts, .dims = h.hidden_size, .inter = h.moe_inter };
    try tfq3.checkMetas(h, metas, &lay.bits_hist);
    var w_end: u64 = 0;
    var s_end: u64 = 0;
    for (metas[0..n]) |m| {
        const gu = fmt.tensorWords(h.moe_inter, h.hidden_size, m.b_bits);
        const dn = fmt.tensorWords(h.hidden_size, h.moe_inter, m.b_bits);
        w_end = @max(w_end, @max(m.gate_word_off + gu, @max(m.up_word_off + gu, m.down_word_off + dn)));
        s_end = @max(s_end, @max(m.gate_sc_off + fmt.tensorScales(h.moe_inter, h.hidden_size), @max(m.up_sc_off + fmt.tensorScales(h.moe_inter, h.hidden_size), m.down_sc_off + fmt.tensorScales(h.hidden_size, h.moe_inter))));
    }
    lay.metas = try pool.take(meta_bytes);
    try up(pool.d, lay.metas, small[0..meta_bytes]);
    lay.scales = try pool.take(h.scale_halfs * 2);
    const sc_at: usize = @intCast(h.off_scales - h.off_meta);
    try up(pool.d, lay.scales, small[sc_at..][0..@intCast(s_end * 2)]);
    lay.words = try pool.take(@intCast(w_end * 4));
    var done: u64 = 0;
    while (done < w_end * 4) {
        const k: usize = @intCast(@min(64 << 20, w_end * 4 - done));
        try up(pool.d, lay.words + done, try f.read(buf, h.off_weights + done, k));
        done += k;
    }
    std.debug.print("{s}: layer {d}, experts 0..{d} of {d} ({d:.1} MB of words), bits 3/4/5: {d}/{d}/{d}\n", .{ path, h.layer_idx, n - 1, h.num_experts, @as(f64, @floatFromInt(w_end * 4)) / 1e6, lay.bits_hist[3], lay.bits_hist[4], lay.bits_hist[5] });
    return .{ .lay = lay, .layer = h.layer_idx };
}

fn kernels(gpa: std.mem.Allocator, io: std.Io, a: *const Args) !void {
    const n_experts = try a.int("experts", 24);
    const rows = try a.rows(gpa, "1,4,16,17,64,256");
    defer gpa.free(rows);
    const iters = try a.int("iters", 20);
    const out_dir = try a.need("out");
    const tfpw = try a.need("tfpw");
    const rank: usize = if (a.get("rank")) |v| try std.fmt.parseInt(usize, v, 10) else if (std.mem.indexOf(u8, tfpw, "rank1") != null) 1 else 0;
    var max_r: usize = 0;
    for (rows) |r| max_r = @max(max_r, r);

    var driver = try cuda.Driver.open();
    defer driver.close();
    var ctx = try cuda.Context.init(&driver, 0);
    defer ctx.deinit();
    const d = &driver;
    var stream = try cuda.Stream.init(d, true);
    defer stream.deinit();
    the_stream = stream;
    var pool: Pool = .{ .d = d, .gpa = gpa };
    defer pool.deinit();

    const sub = try loadSubset(gpa, &pool, tfpw, rank, n_experts);
    const lay = sub.lay;
    const tbl = try readFile(gpa, io, try a.need("tables"));
    defer gpa.free(tbl);
    try fmt.validateTables(tbl);
    const tables = try pool.take(tbl.len);
    try up(d, tables, tbl);
    const image = try readFile(gpa, io, try a.need("image"));
    defer gpa.free(image);
    var k = try tfq3.Kernels.load(d, image);
    defer k.unload();
    var sbufs: [10]cuda.DeviceBuffer = undefined;
    const sc = try tfq3.allocScratch(d, max_r, lay.dims, lay.inter, lay.experts, &sbufs);
    defer for (&sbufs) |*b| b.free();
    var t: tfq3.Engine = .{ .k = &k, .tables = tables, .slot_rows = tfq3.default_slot_rows, .sc = sc };

    const x_d = try pool.take(max_r * D * 2);
    const pick_d = try pool.take(max_r * slots * 4);
    const wts_d = try pool.take(max_r * slots * 4);
    const out_d = try pool.take(max_r * D * 4);
    const x = try gpa.alloc(u16, max_r * D);
    defer gpa.free(x);
    const pick = try gpa.alloc(i32, max_r * slots);
    defer gpa.free(pick);
    const wts = try gpa.alloc(f32, max_r * slots);
    defer gpa.free(wts);
    const ey_a = try gpa.alloc(f32, max_r * tfq3.routed_slots * D);
    defer gpa.free(ey_a);
    const ey_b = try gpa.alloc(f32, max_r * tfq3.routed_slots * D);
    defer gpa.free(ey_b);
    const shared = try gpa.alloc(f32, max_r * D);
    defer gpa.free(shared);
    const out = try gpa.alloc(f32, max_r * D);
    defer gpa.free(out);
    const out2 = try gpa.alloc(f32, max_r * D);
    defer gpa.free(out2);
    var prng = std.Random.DefaultPrng.init(try a.int("seed", 20261125));
    const rnd = prng.random();
    var ev0 = try cuda.Event.init(d, true);
    defer ev0.deinit();
    var ev1 = try cuda.Event.init(d, true);
    defer ev1.deinit();

    var meta: std.ArrayList(u8) = .empty;
    defer meta.deinit(gpa);
    try meta.print(gpa, "{{\"tfpw\": \"{s}\", \"rank\": {d}, \"layer\": {d}, \"experts\": {d}, \"rows\": [", .{ tfpw, rank, sub.layer, n_experts });

    for (rows, 0..) |r, ri| {
        inputs(rnd, x, pick, wts, r, n_experts, @intCast(lay.experts));
        try up(d, x_d, std.mem.sliceAsBytes(x[0 .. r * D]));
        try up(d, pick_d, std.mem.sliceAsBytes(pick[0 .. r * slots]));
        try up(d, wts_d, std.mem.sliceAsBytes(wts[0 .. r * slots]));
        const ne = r * tfq3.routed_slots * D;
        // per (row, slot) and grouped, ey poisoned with NaN before each so an unwritten slot shows
        t.slot_rows = std.math.maxInt(usize);
        try memset32(d, t.sc.ey, 0x7fc00000, ne);
        try tfq3.routed(&t, stream, lay, x_d, D, pick_d, r, limit);
        try stream.synchronize();
        try down(d, std.mem.sliceAsBytes(ey_a[0..ne]), t.sc.ey);
        t.slot_rows = 0;
        try memset32(d, t.sc.ey, 0x7fc00000, ne);
        try tfq3.routed(&t, stream, lay, x_d, D, pick_d, r, limit);
        try stream.synchronize();
        try down(d, std.mem.sliceAsBytes(ey_b[0..ne]), t.sc.ey);
        check(finite(ey_a[0..ne]) and finite(ey_b[0..ne]), "rows {d}: every routed slot written and finite on both paths", .{r});
        check(snrDb(ey_a[0..ne], ey_b[0..ne]) > 60, "rows {d}: per-slot vs grouped SNR {d:.1} dB (> 60: the same values up to fp32 summation order)", .{ r, snrDb(ey_a[0..ne], ey_b[0..ne]) });
        var dn: [512]u8 = undefined;
        const sub_dir = try std.fmt.bufPrint(&dn, "{s}/r{d}", .{ out_dir, r });
        try std.Io.Dir.cwd().createDirPath(io, sub_dir);
        try writeFile(io, sub_dir, "x.bf16", std.mem.sliceAsBytes(x[0 .. r * D]));
        try writeFile(io, sub_dir, "picks.i32", std.mem.sliceAsBytes(pick[0 .. r * slots]));
        try writeFile(io, sub_dir, "ey_slot.f32", std.mem.sliceAsBytes(ey_a[0..ne]));
        try writeFile(io, sub_dir, "ey_grouped.f32", std.mem.sliceAsBytes(ey_b[0..ne]));
        try meta.print(gpa, "{s}{d}", .{ if (ri == 0) "" else ", ", r });

        // combine: ey (grouped's, on the device), a random shared output, row 0's slot 2 unrouted
        for (shared[0 .. r * D]) |*v| v.* = @floatCast(rnd.floatNorm(f64) * 0.1);
        try up(d, t.sc.shared, std.mem.sliceAsBytes(shared[0 .. r * D]));
        pick[2] = -1;
        try up(d, pick_d, std.mem.sliceAsBytes(pick[0 .. r * slots]));
        try tfq3.combine(&t, stream, D, lay.experts, pick_d, wts_d, out_d, r);
        try stream.synchronize();
        try down(d, std.mem.sliceAsBytes(out[0 .. r * D]), out_d);
        for (0..r) |row| for (0..D) |c| {
            var acc: f32 = 0;
            for (0..tfq3.routed_slots) |q| {
                const e = pick[row * slots + q];
                if (e >= 0 and e < lay.experts) acc = @mulAdd(f32, wts[row * slots + q], ey_b[(row * tfq3.routed_slots + q) * D + c], acc);
            }
            out2[row * D + c] = @mulAdd(f32, wts[row * slots + 6], shared[row * D + c], acc);
        };
        const cd = firstDiff(out[0 .. r * D], out2[0 .. r * D]);
        check(cd == null, "rows {d}: combine equals the host fma replay bit for bit (row 0 slot 2 unrouted){s}", .{ r, if (cd != null) " -- differs" else "" });

        // a CUDA graph of the layer's routed launches and the combine, replayed on new inputs, against direct launches
        t.slot_rows = tfq3.default_slot_rows;
        try cuda.graph.beginCapture(stream, .thread_local);
        const cap_err: ?anyerror = blk: {
            tfq3.routed(&t, stream, lay, x_d, D, pick_d, r, limit) catch |e| break :blk e;
            tfq3.combine(&t, stream, D, lay.experts, pick_d, wts_d, out_d, r) catch |e| break :blk e;
            break :blk null;
        };
        var g = try cuda.graph.endCapture(stream);
        defer g.deinit();
        if (cap_err) |e| return e;
        var exec = try g.instantiate();
        defer exec.deinit();
        inputs(rnd, x, pick, wts, r, n_experts, @intCast(lay.experts));
        try up(d, x_d, std.mem.sliceAsBytes(x[0 .. r * D]));
        try up(d, pick_d, std.mem.sliceAsBytes(pick[0 .. r * slots]));
        try up(d, wts_d, std.mem.sliceAsBytes(wts[0 .. r * slots]));
        try exec.launchOn(stream);
        try stream.synchronize();
        try down(d, std.mem.sliceAsBytes(out[0 .. r * D]), out_d);
        try memset32(d, out_d, 0x7fc00000, r * D);
        try tfq3.routed(&t, stream, lay, x_d, D, pick_d, r, limit);
        try tfq3.combine(&t, stream, D, lay.experts, pick_d, wts_d, out_d, r);
        try stream.synchronize();
        try down(d, std.mem.sliceAsBytes(out2[0 .. r * D]), out_d);
        const gd = firstDiff(out[0 .. r * D], out2[0 .. r * D]);
        check(gd == null and finite(out[0 .. r * D]), "rows {d}: graph replay on new inputs equals direct launches bit for bit ({s} path)", .{ r, if (r <= t.slot_rows) "per-slot" else "grouped" });

        // times: each path alone, `iters` calls
        var ms: [2]f32 = undefined;
        for ([_]usize{ std.math.maxInt(usize), 0 }, 0..) |sr, j| {
            t.slot_rows = sr;
            try tfq3.routed(&t, stream, lay, x_d, D, pick_d, r, limit);
            try ev0.record(stream);
            for (0..iters) |_| try tfq3.routed(&t, stream, lay, x_d, D, pick_d, r, limit);
            try ev1.record(stream);
            try ev1.synchronize();
            ms[j] = try cuda.Event.elapsedMs(ev0, ev1) / @as(f32, @floatFromInt(iters));
        }
        std.debug.print("time rows {d}: per-slot {d:.3} ms, grouped {d:.3} ms (this GPU, experts 0..{d})\n", .{ r, ms[0], ms[1], n_experts - 1 });
    }
    try meta.print(gpa, "]}}\n", .{});
    try writeFile(io, out_dir, "meta.json", meta.items);
}

fn seam(gpa: std.mem.Allocator, io: std.Io, a: *const Args) !void {
    const rows = try a.rows(gpa, "1,4,16,127,128,2048");
    defer gpa.free(rows);
    const iters = try a.int("iters", 10);
    const rank = try a.int("rank", 0);
    const layer = try a.int("layer", 0);
    const tq_dir = try a.need("tfq3-dir");
    const kit = try a.need("kit");
    var max_r: usize = 0;
    for (rows) |r| max_r = @max(max_r, r);
    if (max_r > 2048) return error.TooManyRows;

    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const aa = arena.allocator();
    const c = try Config.read(aa, io, try a.need("model"));
    var driver = try cuda.Driver.open();
    defer driver.close();
    var ctx = try cuda.Context.init(&driver, 0);
    defer ctx.deinit();
    const d = &driver;
    var stream = try cuda.Stream.init(d, true);
    defer stream.deinit();
    the_stream = stream;
    var pool: Pool = .{ .d = d, .gpa = gpa };
    defer pool.deinit();

    // layer `layer` of rank `rank`: the 385-expert group, the shared-only group, the TFPW layer
    var cdir = try std.Io.Dir.cwd().openDir(io, try a.need("cache"), .{ .iterate = true });
    defer cdir.close(io);
    const cname = try rank_cache.find(aa, io, cdir, @intCast(rank), 2);
    var ix = try rank_cache.open(gpa, io, cdir, cname);
    defer ix.deinit();
    var cfile = try cdir.openFile(io, cname, .{});
    defer cfile.close(io);
    var w: weights.Weights = .{ .gpa = gpa, .layers = try gpa.alloc(weights.Layer, 0) };
    defer w.deinit();
    const sp: ds.plan.Split = .{ .rank = @intCast(rank), .world = 2 };
    const groups = try weights.loadExpertGroups(gpa, d, .{ .cache = .{ .file = cfile, .index = &ix, .io = io } }, c, sp, layer, &w);
    const full = groups.full;
    const sh = groups.shared;
    std.debug.print("layer {d} rank {d}: EXL3 group {d} experts, K2 gate/up {d}..{d}, down {d}..{d}; shared-only group {d}, K2 {d}..{d} / {d}..{d}\n", .{ layer, rank, full.count, full.k2_gu[0], full.k2_gu[1], full.k2_d[0], full.k2_d[1], sh.count, sh.k2_gu[0], sh.k2_gu[1], sh.k2_d[0], sh.k2_d[1] });
    check(full.k2_gu[0] == sh.k2_gu[0] and full.k2_gu[1] == sh.k2_gu[1] and full.k2_d[0] == sh.k2_d[0] and full.k2_d[1] == sh.k2_d[1], "the shared-only group's K2 ranges are the full group's", .{});
    var host: ?dio.Buffer = null;
    defer if (host) |b| std.heap.page_allocator.free(b);
    var got: tfq3.Loaded = .{};
    const lay = try tfq3.loadLayer(gpa, d, &w, tq_dir, layer, rank, @intCast(c.experts), @intCast(c.hidden), sh.width, &host, &got);
    std.debug.print("TFPW layer {d} rank {d}: {d:.2} GiB, bits 3/4/5: {d}/{d}/{d}\n", .{ layer, rank, @as(f64, @floatFromInt(got.bytes)) / (1 << 30), lay.bits_hist[3], lay.bits_hist[4], lay.bits_hist[5] });

    // kernels: production's EXL3 experts from the kit, the TFQ3 image and codebook from the TFQ3 directory
    const cub = try std.fs.path.join(aa, &.{ kit, "cubins", "experts.cubin" });
    const cub_cb = try std.fs.path.join(aa, &.{ kit, "cubins", "experts_cb.cubin" });
    var exk = try exl3_experts.Kernels.load(d, try readFile(aa, io, cub), try readFile(aa, io, cub_cb), exl3_linear.codebook_mul1);
    defer exk.unload();
    const tbl = try readFile(aa, io, try std.fs.path.join(aa, &.{ tq_dir, tfq3.tables_name }));
    try fmt.validateTables(tbl);
    const tables = try pool.take(tbl.len);
    try up(d, tables, tbl);
    var k = try tfq3.Kernels.load(d, try readFile(aa, io, a.get("image") orelse try std.fs.path.join(aa, &.{ tq_dir, tfq3.image_name })));
    defer k.unload();
    var sbufs: [10]cuda.DeviceBuffer = undefined;
    const tsc = try tfq3.allocScratch(d, max_r, lay.dims, lay.inter, lay.experts, &sbufs);
    defer for (&sbufs) |*b| b.free();
    var t: tfq3.Engine = .{ .k = &k, .tables = tables, .slot_rows = tfq3.default_slot_rows, .sc = tsc };

    // the chunk's EXL3 scratches as prompt.Chunk makes them: the decode window's at 128 rows, the prompt's at 2048
    const window_rows = 128;
    var xsd: exl3_experts.DecodeScratch = undefined;
    xsd.rows = window_rows;
    xsd.slots = slots;
    const dsz = try exl3_experts.DecodeScratch.sizes(window_rows, slots, full.dims, full.width, full.count);
    inline for (.{ "xg", "xu", "xd", "z", "y", "cnt_gu", "cnt_d", "epoch", "ready", "ready_cnt", "ids", "count", "members" }, 0..) |f, j| {
        const p = try pool.take(dsz[j]);
        @field(xsd, f) = p;
        try memset8(d, p, 0, dsz[j]);
        if (j == 12) try memset32(d, p, 0xffffffff, dsz[j] / 4);
    }
    var xs: exl3_experts.Scratch = undefined;
    xs.rows = 2048;
    xs.slots = slots;
    const psz = exl3_experts.Scratch.sizes(2048, slots, full.dims, full.width, full.count);
    inline for (.{ "xg", "xu", "xd", "z", "no_y", "ids", "count", "counts", "members", "work_gu", "work_d" }, 0..) |f, j| {
        const p = try pool.take(psz[j]);
        @field(xs, f) = p;
        try memset8(d, p, 0, psz[j]);
        if (j == 8) try memset32(d, p, 0xffffffff, psz[j] / 4);
    }

    const x_d = try pool.take(max_r * D * 2);
    const pick_d = try pool.take(max_r * slots * 4);
    const wts_d = try pool.take(max_r * slots * 4);
    const w1_d = try pool.take(max_r * slots * 4);
    const out_p = try pool.take(max_r * D * 4);
    const out_t = try pool.take(max_r * D * 4);
    const x = try gpa.alloc(u16, max_r * D);
    defer gpa.free(x);
    const pick = try gpa.alloc(i32, max_r * slots);
    defer gpa.free(pick);
    const wts = try gpa.alloc(f32, max_r * slots);
    defer gpa.free(wts);
    const hot = try gpa.alloc(f32, max_r * slots);
    defer gpa.free(hot);
    const ref = try gpa.alloc(f32, max_r * D);
    defer gpa.free(ref);
    const got_out = try gpa.alloc(f32, max_r * D);
    defer gpa.free(got_out);
    const ys = try gpa.alloc(f32, slots * max_r * D);
    defer gpa.free(ys);
    const ey = try gpa.alloc(f32, max_r * tfq3.routed_slots * D);
    defer gpa.free(ey);
    var prng = std.Random.DefaultPrng.init(try a.int("seed", 20261125));
    const rnd = prng.random();
    var ev0 = try cuda.Event.init(d, true);
    defer ev0.deinit();
    var ev1 = try cuda.Event.init(d, true);
    defer ev1.deinit();

    for (rows) |r| {
        const window = r < window_rows;
        const kind = if (window) "decode window" else "prompt";
        inputs(rnd, x, pick, wts, r, c.experts, @intCast(c.experts));
        try up(d, x_d, std.mem.sliceAsBytes(x[0 .. r * D]));
        try up(d, pick_d, std.mem.sliceAsBytes(pick[0 .. r * slots]));
        try up(d, wts_d, std.mem.sliceAsBytes(wts[0 .. r * slots]));
        const P = struct {
            fn call(ex: *const exl3_experts.Kernels, s: cuda.Stream, g: weights.Experts, win: bool, sd: exl3_experts.DecodeScratch, sp_: exl3_experts.Scratch, xx: u64, pk: u64, ww: u64, o: u64, rr: usize) !void {
                if (win) return exl3_experts.decode(ex, s, g, sd, xx, D, pk, ww, o, rr, limit);
                return exl3_experts.prompt(ex, s, g, sp_, xx, D, pk, ww, o, rr, limit);
            }
        };
        // arm P: the router's weights, then the weight 1 on one slot at a time (out = y_q exactly)
        try P.call(&exk, stream, full, window, xsd, xs, x_d, pick_d, wts_d, out_p, r);
        try stream.synchronize();
        try down(d, std.mem.sliceAsBytes(ref[0 .. r * D]), out_p);
        for (0..slots) |q| {
            @memset(hot[0 .. r * slots], 0);
            for (0..r) |row| hot[row * slots + q] = 1;
            try up(d, w1_d, std.mem.sliceAsBytes(hot[0 .. r * slots]));
            try P.call(&exk, stream, full, window, xsd, xs, x_d, pick_d, w1_d, out_t, r);
            try stream.synchronize();
            try down(d, std.mem.sliceAsBytes(ys[q * r * D ..][0 .. r * D]), out_t);
        }
        // the shared expert alone (T's call) must be y_6
        if (window) try tfq3.sharedDecode(&t, &exk, stream, sh, xsd, x_d, D, r, limit) else try tfq3.sharedPrompt(&t, &exk, stream, sh, xs, x_d, D, r, limit);
        try stream.synchronize();
        try down(d, std.mem.sliceAsBytes(got_out[0 .. r * D]), t.sc.shared);
        const s6 = firstDiff(got_out[0 .. r * D], ys[6 * r * D ..][0 .. r * D]);
        check(s6 == null and finite(got_out[0 .. r * D]), "rows {d} ({s}): the shared-only call equals production's slot 6 bit for bit", .{ r, kind });
        // the TFQ3 combine of production's y_0..y_5 and the shared output must be out_P
        for (0..r) |row| for (0..tfq3.routed_slots) |q| @memcpy(ey[(row * tfq3.routed_slots + q) * D ..][0..D], ys[q * r * D + row * D ..][0..D]);
        try up(d, t.sc.ey, std.mem.sliceAsBytes(ey[0 .. r * tfq3.routed_slots * D]));
        try tfq3.combine(&t, stream, D, lay.experts, pick_d, wts_d, out_t, r);
        try stream.synchronize();
        try down(d, std.mem.sliceAsBytes(got_out[0 .. r * D]), out_t);
        const cdiff = firstDiff(got_out[0 .. r * D], ref[0 .. r * D]);
        check(cdiff == null, "rows {d} ({s}): TFQ3's combine of production's slot outputs equals production's out bit for bit", .{ r, kind });
        // arm T's whole MoE for this layer
        try tfq3.moe(&t, &exk, stream, lay, sh, window, xsd, xs, x_d, D, pick_d, wts_d, out_t, r, limit);
        try stream.synchronize();
        try down(d, std.mem.sliceAsBytes(got_out[0 .. r * D]), out_t);
        const snr_tp = snrDb(ref[0 .. r * D], got_out[0 .. r * D]);
        check(finite(got_out[0 .. r * D]) and snr_tp > 5, "rows {d} ({s}): arm T's MoE vs arm P's: SNR {d:.2} dB (two 3-bit codes of one layer; > 5 dB rules out a wiring error)", .{ r, kind, snr_tp });
        // its graph replay on new picks against direct launches
        if (r <= 128) {
            try cuda.graph.beginCapture(stream, .thread_local);
            const cap_err: ?anyerror = blk: {
                tfq3.moe(&t, &exk, stream, lay, sh, window, xsd, xs, x_d, D, pick_d, wts_d, out_t, r, limit) catch |e| break :blk e;
                break :blk null;
            };
            var g = try cuda.graph.endCapture(stream);
            defer g.deinit();
            if (cap_err) |e| return e;
            var exec = try g.instantiate();
            defer exec.deinit();
            inputs(rnd, x, pick, wts, r, c.experts, @intCast(c.experts));
            try up(d, x_d, std.mem.sliceAsBytes(x[0 .. r * D]));
            try up(d, pick_d, std.mem.sliceAsBytes(pick[0 .. r * slots]));
            try up(d, wts_d, std.mem.sliceAsBytes(wts[0 .. r * slots]));
            try exec.launchOn(stream);
            try stream.synchronize();
            try down(d, std.mem.sliceAsBytes(ref[0 .. r * D]), out_t);
            try memset32(d, out_t, 0x7fc00000, r * D);
            try tfq3.moe(&t, &exk, stream, lay, sh, window, xsd, xs, x_d, D, pick_d, wts_d, out_t, r, limit);
            try stream.synchronize();
            try down(d, std.mem.sliceAsBytes(got_out[0 .. r * D]), out_t);
            check(firstDiff(ref[0 .. r * D], got_out[0 .. r * D]) == null, "rows {d} ({s}): arm T's MoE as a CUDA graph on new inputs equals direct launches bit for bit", .{ r, kind });
        }
        // times of one layer's MoE on this rank: P's call, T's (routed + shared + combine) and T's routed part alone
        var ms: [3]f32 = undefined;
        for (0..3) |j| {
            try ev0.record(stream);
            for (0..iters) |_| switch (j) {
                0 => try P.call(&exk, stream, full, window, xsd, xs, x_d, pick_d, wts_d, out_p, r),
                1 => try tfq3.moe(&t, &exk, stream, lay, sh, window, xsd, xs, x_d, D, pick_d, wts_d, out_t, r, limit),
                else => try tfq3.routed(&t, stream, lay, x_d, D, pick_d, r, limit),
            };
            try ev1.record(stream);
            try ev1.synchronize();
            ms[j] = try cuda.Event.elapsedMs(ev0, ev1) / @as(f32, @floatFromInt(iters));
        }
        std.debug.print("time rows {d} ({s}): P {d:.3} ms, T {d:.3} ms (routed {d:.3} ms), T/P {d:.2}\n", .{ r, kind, ms[0], ms[1], ms[2], ms[1] / ms[0] });
    }
}
