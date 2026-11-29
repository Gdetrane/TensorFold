//! tf-dsv41-tfq3-check: arm T's TFQ3 path on one GPU, two modes.
//!
//! kernels: the TFQ3 kernels (the image dsv41_tfq3.fatbin) on the first N experts of one rank's TFPW file: random rows
//!   (bf16, RMS 1) routed to six of them, both routed paths (per (row, slot) and grouped) into ey, their dumps for
//!   tools/tfq3_engine_verify.py (float64 reference from the decoded weights), the per-slot / grouped agreement, the
//!   combine against a host fma replay (bit for bit, an unrouted slot skipped), a CUDA graph replay against direct
//!   launches (bit for bit, new inputs after capture) and the paths' times. No model, no kit; GPU memory ~ N * 6.6 MB
//!   plus the scratch of the largest row count.
//!     tf-dsv41-tfq3-check kernels --tfpw FILE --tables FILE --image FATBIN --experts N --rows 1,4,16,64,256
//!         --out DIR [--seed S] [--iters K] [--dw 1]
//!   --dw 1 adds the decode-window kernels (TF_DS_TFQ3_DW) at rows <= 128: a random shared output in place of the
//!   shared expert's, row 0 without a valid pick and row 1 with five; ey against the per-slot path (SNR > 60 dB over the
//!   valid slots), out against a host fma replay of their own ey (bit for bit), a graph replay on new inputs against
//!   direct launches (bit for bit); then every pick valid again: both paths' ey dumped for the float64 judge
//!   (dw_x.bf16, dw_picks.i32, ey_dw_slot.f32, ey_dw.f32) and their times (routed + combine) on those inputs.
//!
//! seam: the integration on the installed kit (DESIGN 3.2 for this seam), one layer of one rank, production stopped:
//!   production's 385-expert EXL3 call (out_P) and its slot outputs y_q (seven calls with the weight 1 on slot q
//!   alone), the TFQ3 layer's shared-only EXL3 call (must equal y_6 bit for bit: the widened K2 range picks
//!   production's template), the TFQ3 combine of y_0..y_5 and the shared output (must equal out_P bit for bit:
//!   production's slot order and fma chain), then the TFQ3 layer's whole MoE (its SNR against out_P, a graph replay
//!   against direct launches) and the times of both arms; decode-window rows (< 128) and prompt rows (>= 128).
//!     tf-dsv41-tfq3-check seam --model DIR --kit DIR --cache DIR --tfq3-dir DIR --rank R --layer L
//!         [--rows 1,4,16,48,127,128,2048] [--iters K] [--seed S] [--dw 0|1] [--side 0|1] [--share S] [--sets N]
//!   --dw 1: the TFQ3 layer's MoE takes the decode-window kernels at decode-window rows, as TF_DS_TFQ3_DW=1 serves it
//!   (anything but 0 or 1 is refused, as the engine refuses it). --side (round 20, with --dw 1; default 1, as the
//!   server's TF_DS_TFQ3_DW_SIDE): 1 the shared expert on a stream of its own (tfq3.Side), 0 on the caller's.
//!   Round 18 adds: two more ordered replays of the captured MoE on changed inputs (rows without a valid routed pick
//!   among rows with six, then no row with one: ids -1, slot 6 valid), each judged against production and against
//!   direct launches; rows 0, 1, R/2, R-1 alone against the batch at decode-window rows; times on N pick sets (default
//!   8) of share S (default 0, consecutive rows in groups of 4 sharing experts), the same sets for both arms, cycled.
//!   Round 20: a decode-window row alone must equal the batch's row bit for bit, routed slots and out (production's
//!   and the shared output's own differences are printed, never an excuse); times and T/P printed to 4 decimals.
//! Exit 0: every bitwise check equal and every kernel output finite; 1: a check failed (named on stdout).
const std = @import("std");
const cuda = @import("cuda");
const dio = @import("core").direct_io;
const ds = @import("dsv41");
const tfq3 = ds.tfq3;
const fmt = ds.tfq3_format;
const cublas = ds.cublas;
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
    fn float(a: *const Args, k: []const u8, default: f64) !f64 {
        return if (a.map.get(k)) |v| try std.fmt.parseFloat(f64, v) else default;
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

/// Round 19 (Codex): --dw on the command line: omitted is off; a value must be exactly "0" or "1" (the engine's
/// TF_DS_TFQ3_DW keeps its empty-as-off reading; a script that expands an empty variable into --dw is refused here).
fn cliDw(v: ?[]const u8) !bool {
    const text = v orelse return false;
    if (text.len == 0) return error.BadTfq3Dw;
    return tfq3.parseDw(text);
}

/// --side (round 20): omitted = 1 (the server's default); given: exactly 0 or 1.
fn cliSide(v: ?[]const u8) !bool {
    const text = v orelse return true;
    if (text.len == 0) return error.BadTfq3DwSide;
    return tfq3.parseDwSide(text);
}

test "cliSide: omitted on, 0 / 1, empty and others refused" {
    try std.testing.expect(try cliSide(null));
    try std.testing.expect(try cliSide("1"));
    try std.testing.expect(!(try cliSide("0")));
    for ([_][]const u8{ "", "2", "on", " 1" }) |bad| try std.testing.expectError(error.BadTfq3DwSide, cliSide(bad));
}

test "cliDw: omitted off, 0 / 1, empty and others refused" {
    try std.testing.expect(!(try cliDw(null)));
    try std.testing.expect(!(try cliDw("0")));
    try std.testing.expect(try cliDw("1"));
    try std.testing.expectError(error.BadTfq3Dw, cliDw(""));
    try std.testing.expectError(error.BadTfq3Dw, cliDw("2"));
    try std.testing.expectError(error.BadTfq3Dw, cliDw("true"));
}

/// Round 19 (Codex): production's reference calls never see a -1 routed id (its decode combine reads the slot's payload
/// left in its scratch for one): each invalid routed slot of a row gets a valid expert < n that the row does not hold,
/// with weight 0. fma(0, y, acc) = acc for a finite y, so production's out is the chain over the valid slots; y_q of such
/// a slot is a real expert's output, never judged (validate skips T's invalid picks). T's call under test keeps the -1.
fn refPicks(pick: []const i32, wts: []const f32, pp: []i32, pw: []f32, r: usize, n: usize) void {
    @memcpy(pp[0 .. r * slots], pick[0 .. r * slots]);
    @memcpy(pw[0 .. r * slots], wts[0 .. r * slots]);
    for (0..r) |row| {
        const cur = pp[row * slots ..][0..slots];
        var next: usize = 0;
        for (0..tfq3.routed_slots) |q| {
            if (cur[q] >= 0 and cur[q] < n) continue;
            while (true) : (next += 1) {
                var held = false;
                for (cur[0..tfq3.routed_slots]) |p| held = held or p == @as(i32, @intCast(next));
                if (!held) break;
            }
            cur[q] = @intCast(next);
            pw[row * slots + q] = 0;
            next += 1;
        }
    }
}

fn upRefPicks(d: *const cuda.Driver, pick: []const i32, wts: []const f32, pp: []i32, pw: []f32, pp_d: u64, pw_d: u64, r: usize, n: usize) !void {
    refPicks(pick, wts, pp, pw, r, n);
    try up(d, pp_d, std.mem.sliceAsBytes(pp[0 .. r * slots]));
    try up(d, pw_d, std.mem.sliceAsBytes(pw[0 .. r * slots]));
}

test "refPicks: invalid routed slots get distinct valid experts the row does not hold, weight 0; valid ones unchanged" {
    const pick = [_]i32{ 3, -1, 0, -1, 7, -1, 16 } ++ [_]i32{ -1, -1, -1, -1, -1, -1, 16 } ++ [_]i32{ 1, 2, 3, 4, 5, 6, 16 };
    const wts: [3 * slots]f32 = @splat(0.25);
    var pp: [3 * slots]i32 = undefined;
    var pw: [3 * slots]f32 = undefined;
    refPicks(&pick, &wts, &pp, &pw, 3, 16);
    try std.testing.expectEqualSlices(i32, &.{ 3, 1, 0, 2, 7, 4, 16 }, pp[0..slots]);
    try std.testing.expectEqualSlices(f32, &.{ 0.25, 0, 0.25, 0, 0.25, 0, 0.25 }, pw[0..slots]);
    try std.testing.expectEqualSlices(i32, &.{ 0, 1, 2, 3, 4, 5, 16 }, pp[slots..][0..slots]);
    try std.testing.expectEqualSlices(f32, &.{ 0, 0, 0, 0, 0, 0, 0.25 }, pw[slots..][0..slots]);
    try std.testing.expectEqualSlices(i32, pick[2 * slots ..][0..slots], pp[2 * slots ..][0..slots]);
    try std.testing.expectEqualSlices(f32, wts[2 * slots ..][0..slots], pw[2 * slots ..][0..slots]);
    try std.testing.expectEqual(@as(i32, -1), pick[1]); // the caller's picks (T's) untouched
}

/// One sampled row of the rows-alone check, judged on its own (round 19: never by totals across rows). Round 20
/// (Codex): the published requirement, strictly: the routed slots and T's out row equal the batch's bit for bit.
/// Whether the shared output and production's out row equal theirs is printed beside it as a diagnostic only.
fn soloRowOk(routed_bad: usize, out_eq: bool) bool {
    return routed_bad == 0 and out_eq;
}

test "soloRowOk: routed slots and out bit for bit, nothing excused" {
    try std.testing.expect(soloRowOk(0, true));
    try std.testing.expect(!soloRowOk(1, true)); // a routed slot differs
    try std.testing.expect(!soloRowOk(0, false)); // out differs: whatever production's or the shared output did
    try std.testing.expect(!soloRowOk(2, false));
}

/// Routed picks of a decode round whose consecutive rows share experts (results/s6-decode/bench/share_picks.h's rule,
/// another generator): rows in groups of 4 (one reply's token and drafts); row 0 of a group draws six distinct experts;
/// row r > 0 takes, for each slot, with probability `share` an expert of row r-1 it does not hold yet, else a uniform
/// one it does not hold yet. Slot 6 is the shared expert, weights as `inputs`.
fn sharePicks(rnd: std.Random, pick: []i32, wts: []f32, r: usize, n: usize, shared_id: i32, share: f64) void {
    for (0..r) |row| {
        const cur = pick[row * slots ..][0..slots];
        const prev: ?[]const i32 = if (row % 4 == 0) null else pick[(row - 1) * slots ..][0..tfq3.routed_slots];
        for (0..tfq3.routed_slots) |q| {
            const Held = struct {
                fn has(c: []const i32, e: i32, k: usize) bool {
                    for (c[0..k]) |v| if (v == e) return true;
                    return false;
                }
            };
            var e: i32 = -1;
            if (prev) |pv| if (rnd.float(f64) < share) {
                var cand: [tfq3.routed_slots]i32 = undefined;
                var nc: usize = 0;
                for (pv) |v| if (!Held.has(cur, v, q)) {
                    cand[nc] = v;
                    nc += 1;
                };
                if (nc > 0) e = cand[rnd.uintLessThan(usize, nc)];
            };
            while (e < 0 or Held.has(cur, e, q)) e = @intCast(rnd.uintLessThan(usize, n));
            cur[q] = e;
            wts[row * slots + q] = 0.05 + 0.45 * rnd.float(f32);
        }
        cur[6] = shared_id;
        wts[row * slots + 6] = 1.0;
    }
}

test "sharePicks: six distinct experts a row, slot 6 shared; share 1 keeps a group's rows on the first row's experts" {
    var prng = std.Random.DefaultPrng.init(3);
    const rnd = prng.random();
    var pick: [8 * slots]i32 = undefined;
    var wts: [8 * slots]f32 = undefined;
    for ([_]f64{ 0, 0.5, 1 }) |sh| {
        sharePicks(rnd, &pick, &wts, 8, 384, 384, sh);
        for (0..8) |row| {
            for (0..6) |q| {
                try std.testing.expect(pick[row * slots + q] >= 0 and pick[row * slots + q] < 384);
                for (0..q) |j| try std.testing.expect(pick[row * slots + j] != pick[row * slots + q]);
            }
            try std.testing.expectEqual(@as(i32, 384), pick[row * slots + 6]);
            if (sh == 1 and row % 4 != 0) for (0..6) |q| {
                var found = false;
                for (0..6) |j| found = found or pick[(row - 1) * slots + j] == pick[row * slots + q];
                try std.testing.expect(found);
            };
        }
    }
}

fn finite(v: []const f32) bool {
    for (v) |x| if (!std.math.isFinite(x)) return false;
    return true;
}

/// Bitwise equal (every bit: +0 and -0 differ, NaN payloads count); the first differing index, else null.
fn firstDiff(a: []const f32, b: []const f32) ?usize {
    for (a, b, 0..) |x, y, i| {
        const bx: u32 = @bitCast(x);
        const by: u32 = @bitCast(y);
        if (bx != by) return i;
    }
    return null;
}

test "firstDiff tells signed zeros and NaN payloads apart" {
    const nz: f32 = -0.0;
    try std.testing.expectEqual(@as(?usize, 1), firstDiff(&.{ 1.0, 0.0 }, &.{ 1.0, nz }));
    try std.testing.expectEqual(@as(?usize, null), firstDiff(&.{ 1.0, nz }, &.{ 1.0, nz }));
    const n1: f32 = @bitCast(@as(u32, 0x7fc00000));
    const n2: f32 = @bitCast(@as(u32, 0x7fc00001));
    try std.testing.expectEqual(@as(?usize, 0), firstDiff(&.{n1}, &.{n2}));
}

/// Arm T's three outputs for `r` rows, downloaded: ey [r, 6, D] (routed slots, unweighted), shared [r, D], out [r, D].
const TOut = struct { ey: []f32, shared: []f32, out: []f32 };

const Verdict = struct { ok: bool, min_db: f64, why: []const u8 };

/// Arm T's outputs against production's per-slot outputs ys ([7][r][D], each y_q computed with the weight 1 on slot q
/// alone): every routed slot finite and within `min_db` of production's slot q (the same expert in another 3-bit code;
/// a missing write is NaN, a wrong expert or slot ~ -3 dB); the shared output equal to production's slot 6 bit for bit;
/// the final output equal bit for bit to the fma chain over T's own slots and shared output (host replay, the kernel's
/// order). The same function judges the real runs and the negative controls.
fn validate(o: TOut, ys: []const f32, pick: []const i32, wts: []const f32, r: usize, experts: usize, min_db: f64) Verdict {
    return validateFused(o, ys, pick, wts, r, experts, min_db, false);
}

fn validateFused(o: TOut, ys: []const f32, pick: []const i32, wts: []const f32, r: usize, experts: usize, min_db: f64, fused_shared: bool) Verdict {
    var lo: f64 = std.math.inf(f64);
    for (0..r) |row| for (0..tfq3.routed_slots) |q| {
        const e = pick[row * slots + q];
        if (e < 0 or e >= experts) continue;
        const got = o.ey[(row * tfq3.routed_slots + q) * D ..][0..D];
        if (!finite(got)) return .{ .ok = false, .min_db = lo, .why = "a routed slot is not finite (not written)" };
        lo = @min(lo, snrDb(ys[q * r * D + row * D ..][0..D], got));
    };
    if (!(lo > min_db)) return .{ .ok = false, .min_db = lo, .why = "a routed slot is far from production's slot (wrong expert, slot or rank half)" };
    if (fused_shared) {
        if (!finite(o.shared[0 .. r * D])) return .{ .ok = false, .min_db = lo, .why = "the fused shared output is not finite (not written)" };
        for (0..r) |row| {
            const sh_db = snrDb(ys[6 * r * D + row * D ..][0..D], o.shared[row * D ..][0..D]);
            lo = @min(lo, sh_db);
            if (!(sh_db > min_db)) return .{ .ok = false, .min_db = lo, .why = "the fused shared output is far from production's slot 6" };
        }
    } else if (firstDiff(o.shared[0 .. r * D], ys[6 * r * D ..][0 .. r * D]) != null) {
        return .{ .ok = false, .min_db = lo, .why = "the shared output differs from production's slot 6" };
    }
    for (0..r) |row| for (0..D) |c| {
        var acc: f32 = 0;
        for (0..tfq3.routed_slots) |q| {
            const e = pick[row * slots + q];
            if (e >= 0 and e < experts) acc = @mulAdd(f32, wts[row * slots + q], o.ey[(row * tfq3.routed_slots + q) * D + c], acc);
        }
        acc = @mulAdd(f32, wts[row * slots + 6], o.shared[row * D + c], acc);
        if (@as(u32, @bitCast(acc)) != @as(u32, @bitCast(o.out[row * D + c]))) return .{ .ok = false, .min_db = lo, .why = "the final output is not the fma chain over T's slots" };
    };
    return .{ .ok = true, .min_db = lo, .why = "" };
}

test "validate: a consistent T output passes; a skipped slot, a shuffled expert, a changed shared bit or a wrong chain fail" {
    const gpa = std.testing.allocator;
    const r: usize = 2;
    const n_exp: usize = 8;
    var prng = std.Random.DefaultPrng.init(7);
    const rnd = prng.random();
    // "production's" slot outputs per expert: one random vector per (expert, row); T's slots are them plus small noise
    const per_e = try gpa.alloc(f32, n_exp * r * D);
    defer gpa.free(per_e);
    for (per_e) |*v| v.* = @floatCast(rnd.floatNorm(f64));
    const pick = try gpa.alloc(i32, r * slots);
    defer gpa.free(pick);
    const wts = try gpa.alloc(f32, r * slots);
    defer gpa.free(wts);
    const xin = try gpa.alloc(u16, r * D);
    defer gpa.free(xin);
    inputs(rnd, xin, pick, wts, r, n_exp, @intCast(n_exp));
    const ys = try gpa.alloc(f32, slots * r * D);
    defer gpa.free(ys);
    for (0..r) |row| for (0..slots) |q| {
        const e: usize = if (q < 6) @intCast(pick[row * slots + q]) else 0;
        @memcpy(ys[q * r * D + row * D ..][0..D], per_e[(e * r + row) * D ..][0..D]);
    };
    const ey = try gpa.alloc(f32, r * 6 * D);
    defer gpa.free(ey);
    const shared = try gpa.alloc(f32, r * D);
    defer gpa.free(shared);
    const out = try gpa.alloc(f32, r * D);
    defer gpa.free(out);
    const Fill = struct {
        fn run(ys_: []const f32, ey_: []f32, sh_: []f32, out_: []f32, pk: []const i32, w: []const f32, rr: usize, rn: std.Random, noise: f32) void {
            for (0..rr) |row| for (0..6) |q| for (0..D) |cc| {
                ey_[(row * 6 + q) * D + cc] = ys_[q * rr * D + row * D + cc] + noise * @as(f32, @floatCast(rn.floatNorm(f64)));
            };
            @memcpy(sh_, ys_[6 * rr * D ..][0 .. rr * D]);
            for (0..rr) |row| for (0..D) |cc| {
                var acc: f32 = 0;
                for (0..6) |q| if (pk[row * slots + q] >= 0) {
                    acc = @mulAdd(f32, w[row * slots + q], ey_[(row * 6 + q) * D + cc], acc);
                };
                out_[row * D + cc] = @mulAdd(f32, w[row * slots + 6], sh_[row * D + cc], acc);
            };
        }
    };
    const o: TOut = .{ .ey = ey, .shared = shared, .out = out };
    Fill.run(ys, ey, shared, out, pick, wts, r, rnd, 0.2); // ~14 dB from production's slots
    try std.testing.expect(validate(o, ys, pick, wts, r, n_exp, 5).ok);
    // a routed slot never written (NaN poison left in place)
    ey[3 * D + 17] = std.math.nan(f32);
    try std.testing.expect(!validate(o, ys, pick, wts, r, n_exp, 5).ok);
    // T computed every slot with the next expert
    const pick2 = try gpa.dupe(i32, pick);
    defer gpa.free(pick2);
    for (0..r) |row| for (0..6) |q| {
        pick2[row * slots + q] = @intCast(@mod(pick[row * slots + q] + 1, @as(i32, @intCast(n_exp))));
    };
    const ys2 = try gpa.dupe(f32, ys);
    defer gpa.free(ys2);
    for (0..r) |row| for (0..6) |q| {
        @memcpy(ys2[q * r * D + row * D ..][0..D], per_e[(@as(usize, @intCast(pick2[row * slots + q])) * r + row) * D ..][0..D]);
    };
    Fill.run(ys2, ey, shared, out, pick, wts, r, rnd, 0.2);
    const sv = validate(o, ys, pick, wts, r, n_exp, 5);
    try std.testing.expect(!sv.ok and sv.min_db < 5);
    // one bit of the shared output (a signed zero), and one bit of the final output
    Fill.run(ys, ey, shared, out, pick, wts, r, rnd, 0.2);
    try std.testing.expect(validate(o, ys, pick, wts, r, n_exp, 5).ok);
    shared[5] = -shared[5];
    try std.testing.expect(!validate(o, ys, pick, wts, r, n_exp, 5).ok);
    shared[5] = -shared[5];
    out[D + 9] = @bitCast(@as(u32, @bitCast(out[D + 9])) ^ 1);
    try std.testing.expect(!validate(o, ys, pick, wts, r, n_exp, 5).ok);
    // fused_shared: non-identical shared output within SNR > min_db passes, NaN or wrong shared fails
    Fill.run(ys, ey, shared, out, pick, wts, r, rnd, 0.2);
    for (shared) |*s| s.* += 0.1 * @as(f32, @floatCast(rnd.floatNorm(f64)));
    for (0..r) |row| for (0..D) |cc| {
        var acc: f32 = 0;
        for (0..6) |q| if (pick[row * slots + q] >= 0) {
            acc = @mulAdd(f32, wts[row * slots + q], ey[(row * 6 + q) * D + cc], acc);
        };
        out[row * D + cc] = @mulAdd(f32, wts[row * slots + 6], shared[row * D + cc], acc);
    };
    try std.testing.expect(!validate(o, ys, pick, wts, r, n_exp, 5).ok);
    try std.testing.expect(validateFused(o, ys, pick, wts, r, n_exp, 5, true).ok);
    const saved_sh = shared[0];
    shared[0] = std.math.nan(f32);
    try std.testing.expect(!validateFused(o, ys, pick, wts, r, n_exp, 5, true).ok);
    shared[0] = -saved_sh * 100.0;
    try std.testing.expect(!validateFused(o, ys, pick, wts, r, n_exp, 5, true).ok);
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

/// The whole file, 16-byte aligned (free with freeFile).
fn readFile(gpa: std.mem.Allocator, io: std.Io, path: []const u8) ![]align(16) u8 {
    return std.Io.Dir.cwd().readFileAllocOptions(io, path, gpa, .limited(1 << 28), .@"16", null);
}

/// Round 19 (Codex): kernels mode writes into a new or empty directory only.
fn freshOutDir(io: std.Io, path: []const u8) !void {
    var dir = std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true }) catch |e| switch (e) {
        error.FileNotFound => return std.Io.Dir.cwd().createDirPath(io, path),
        else => return e,
    };
    defer dir.close(io);
    var it = dir.iterate();
    if (try it.next(io)) |entry| {
        std.debug.print("--out {s} is not empty ({s}): give a new or empty directory\n", .{ path, entry.name });
        return error.OutDirNotEmpty;
    }
}

fn writeFile(io: std.Io, dir: []const u8, name: []const u8, bytes: []const u8) !void {
    var pb: [1024]u8 = undefined;
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&pb, "{s}/{s}", .{ dir, name }), .data = bytes });
}

/// The first `n` routed experts (plus expert `n` when `fused_shared` is true) of one rank's TFPW file on the device.
fn loadSubset(gpa: std.mem.Allocator, pool: *Pool, path: []const u8, rank: usize, n: usize, fused_shared: bool) !struct { lay: tfq3.Layer, layer: u32 } {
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
    const load_n = n + @intFromBool(fused_shared);
    if (n == 0 or load_n > h.num_experts) return error.BadExperts;
    const small = try f.read(buf, h.off_meta, @intCast(h.off_weights - h.off_meta));
    const meta_bytes = @as(usize, h.num_experts) * @sizeOf(fmt.TfpwExpertMeta);
    const metas: []align(1) const fmt.TfpwExpertMeta = std.mem.bytesAsSlice(fmt.TfpwExpertMeta, small[0..meta_bytes]);
    var lay: tfq3.Layer = .{ .words = 0, .scales = 0, .metas = 0, .experts = @intCast(n), .dims = h.hidden_size, .inter = h.moe_inter, .has_fused_shared = fused_shared };
    try tfq3.checkMetasDetailed(h, metas, @intCast(n), &lay.bits_hist, &lay.down_bits_hist, &lay.routed_bits_hist, &lay.routed_down_bits_hist);
    var w_end: u64 = 0;
    var s_end: u64 = 0;
    for (metas[0..load_n]) |m| {
        const gu = fmt.tensorWords(h.moe_inter, h.hidden_size, m.b_bits);
        const dn = fmt.tensorWords(h.hidden_size, h.moe_inter, m.downBits());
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
    std.debug.print("{s}: layer {d}, experts 0..{d} of {d} ({d:.1} MB of words), bits 2/3/4/5: {d}/{d}/{d}/{d}\n", .{ path, h.layer_idx, n - 1, h.num_experts, @as(f64, @floatFromInt(w_end * 4)) / 1e6, lay.bits_hist[2], lay.bits_hist[3], lay.bits_hist[4], lay.bits_hist[5] });
    return .{ .lay = lay, .layer = h.layer_idx };
}

fn kernels(gpa: std.mem.Allocator, io: std.Io, a: *const Args) !void {
    const n_experts = try a.int("experts", 24);
    const fused_shared = try cliDw(a.get("fused-shared"));
    const rows = try a.rows(gpa, "1,4,16,17,64,256");
    defer gpa.free(rows);
    const iters = try a.int("iters", 20);
    if (iters == 0) return error.BadIters; // round 19: a run that times nothing is refused
    const out_dir = try a.need("out");
    try freshOutDir(io, out_dir); // round 19: no dump of an earlier run can stand in for this one's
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

    const sub = try loadSubset(gpa, &pool, tfpw, rank, n_experts, fused_shared);
    const lay = sub.lay;
    const tbl = try readFile(gpa, io, try a.need("tables"));
    defer gpa.free(tbl); // []align(16) u8: freed with its alignment
    try fmt.validateTables(tbl);
    const tables = try pool.take(tbl.len);
    try up(d, tables, tbl);
    const image = try readFile(gpa, io, try a.need("image"));
    defer gpa.free(image);
    var k = try tfq3.Kernels.load(d, image);
    defer k.unload();
    var sbufs: [10]cuda.DeviceBuffer = undefined;
    const sc = try tfq3.allocScratchFor(d, max_r, lay.dims, lay.inter, lay.experts, lay.has_fused_shared, &sbufs);
    defer for (&sbufs) |*b| b.free();
    var t: tfq3.Engine = .{ .k = &k, .tables = tables, .slot_rows = tfq3.default_slot_rows, .sc = sc };
    const want_dw = try cliDw(a.get("dw")); // round 19: omitted = 0; given: exactly 0 or 1 (an empty value is refused)
    var dbufs: [8]cuda.DeviceBuffer = undefined;
    if (want_dw) {
        try k.loadDw();
        if (lay.has_fused_shared) try k.loadDwFused();
        t.dw = try tfq3.allocDwScratchFor(d, @min(tfq3.dw_rows, max_r), lay.dims, lay.inter, lay.experts, lay.has_fused_shared, &dbufs);
    }
    defer if (want_dw) for (&dbufs) |*b| b.free();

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
    var dw_rows: std.ArrayList(usize) = .empty;
    defer dw_rows.deinit(gpa);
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

        if (t.dw != null and r <= t.dw.?.rows) try dw_rows.append(gpa, r);
        if (t.dw != null and r <= t.dw.?.rows) try kernelsDw(d, io, sub_dir, stream, &t, lay, rnd, r, n_experts, iters, x, pick, wts, shared, ey_a, ey_b, out, out2, x_d, pick_d, wts_d, out_d, &ev0, &ev1);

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
    // round 19: the judge requires the decode-window dumps of exactly these rows when "dw" is true
    try meta.print(gpa, "], \"dw\": {}, \"fused_shared\": {}, \"dw_rows\": [", .{ t.dw != null, lay.has_fused_shared });
    for (dw_rows.items, 0..) |r, i| try meta.print(gpa, "{s}{d}", .{ if (i == 0) "" else ", ", r });
    try meta.print(gpa, "]}}\n", .{});
    try writeFile(io, out_dir, "meta.json", meta.items);
}

/// kernels --dw 1 at `r` rows: see the header.
fn kernelsDw(d: *const cuda.Driver, io: std.Io, sub_dir: []const u8, stream: cuda.Stream, t: *tfq3.Engine, lay: tfq3.Layer, rnd: std.Random, r: usize, n_experts: usize, iters: usize, x: []u16, pick: []i32, wts: []f32, shared: []f32, ey_a: []f32, ey_b: []f32, out: []f32, out2: []f32, x_d: u64, pick_d: u64, wts_d: u64, out_d: u64, ev0: *cuda.Event, ev1: *cuda.Event) !void {
    const ne = r * tfq3.routed_slots * D;
    const nan: u32 = 0x7fc00000;
    const H = struct {
        fn valid(e: i32, experts: u32) bool {
            return e >= 0 and e < experts;
        }
        fn setInputs(dd: *const cuda.Driver, rn: std.Random, xx: []u16, pk: []i32, ww: []f32, sh: []f32, rr: usize, n: usize, experts: u32, xd: u64, pd: u64, wd: u64, shd: u64) !void {
            inputs(rn, xx, pk, ww, rr, n, @intCast(experts));
            for (0..tfq3.routed_slots) |q| pk[q] = if (q % 2 == 0) -1 else @intCast(experts); // row 0: no valid pick
            if (rr > 1) pk[slots + 2] = -1; // row 1: five
            for (sh[0 .. rr * D]) |*v| v.* = @floatCast(rn.floatNorm(f64) * 0.1);
            try up(dd, xd, std.mem.sliceAsBytes(xx[0 .. rr * D]));
            try up(dd, pd, std.mem.sliceAsBytes(pk[0 .. rr * slots]));
            try up(dd, wd, std.mem.sliceAsBytes(ww[0 .. rr * slots]));
            try up(dd, shd, std.mem.sliceAsBytes(sh[0 .. rr * D]));
        }
        fn dw(tt: *const tfq3.Engine, s: cuda.Stream, l: tfq3.Layer, xd: u64, pd: u64, wd: u64, od: u64, rr: usize) !void {
            if (l.has_fused_shared) return tfq3.dwFused(tt, s, l, xd, D, pd, wd, od, rr, limit);
            try tfq3.dwGateUp(tt, s, l, xd, D, pd, rr, limit);
            try tfq3.dwDown(tt, s, l, pd, wd, od, rr, true);
        }
    };
    try H.setInputs(d, rnd, x, pick, wts, shared, r, n_experts, lay.experts, x_d, pick_d, wts_d, t.sc.shared);
    // the per-slot path's ey (the reference), then the decode-window kernels' ey and out on poisoned buffers
    t.slot_rows = std.math.maxInt(usize);
    try memset32(d, t.sc.ey, nan, ne);
    try tfq3.routed(t, stream, lay, x_d, D, pick_d, r, limit);
    if (lay.has_fused_shared) try tfq3.sharedTfq3(t, stream, lay, pick_d, r, limit);
    try stream.synchronize();
    try down(d, std.mem.sliceAsBytes(ey_a[0..ne]), t.sc.ey);
    if (lay.has_fused_shared) try down(d, std.mem.sliceAsBytes(shared[0 .. r * D]), t.sc.shared);
    t.slot_rows = tfq3.default_slot_rows;
    try memset32(d, t.sc.ey, nan, ne);
    if (lay.has_fused_shared) try memset32(d, t.sc.shared, nan, r * D);
    try memset32(d, out_d, nan, r * D);
    try H.dw(t, stream, lay, x_d, pick_d, wts_d, out_d, r);
    try stream.synchronize();
    try down(d, std.mem.sliceAsBytes(ey_b[0..ne]), t.sc.ey);
    if (lay.has_fused_shared) try down(d, std.mem.sliceAsBytes(shared[0 .. r * D]), t.sc.shared);
    try down(d, std.mem.sliceAsBytes(out[0 .. r * D]), out_d);
    var s2: f64 = 0;
    var e2: f64 = 0;
    var fin = true;
    var nv: usize = 0;
    for (0..r) |row| for (0..tfq3.routed_slots) |q| {
        if (!H.valid(pick[row * slots + q], lay.experts)) continue;
        nv += 1;
        const o = (row * tfq3.routed_slots + q) * D;
        fin = fin and finite(ey_b[o..][0..D]);
        for (0..D) |c| {
            const ref: f64 = ey_a[o + c];
            const df: f64 = @as(f64, ey_b[o + c]) - ref;
            s2 += ref * ref;
            e2 += df * df;
        }
    };
    const snr = if (nv == 0) std.math.inf(f64) else 10 * std.math.log10(s2 / @max(e2, 1e-300));
    check(fin and snr > 60, "rows {d} (decode-window kernels): every valid slot written and finite, SNR {d:.1} dB vs the per-slot path over {d} valid slots (> 60; none: nothing to judge)", .{ r, snr, nv });
    for (0..r) |row| for (0..D) |c| {
        var acc: f32 = 0;
        for (0..tfq3.routed_slots) |q| {
            if (H.valid(pick[row * slots + q], lay.experts)) acc = @mulAdd(f32, wts[row * slots + q], ey_b[(row * tfq3.routed_slots + q) * D + c], acc);
        }
        out2[row * D + c] = @mulAdd(f32, wts[row * slots + 6], shared[row * D + c], acc);
    };
    const cd = firstDiff(out[0 .. r * D], out2[0 .. r * D]);
    check(cd == null, "rows {d} (decode-window kernels): out equals the host fma replay of their ey bit for bit (row 0 without a valid pick, row 1 with five){s}", .{ r, if (cd != null) " -- differs" else "" });
    // a CUDA graph of the two stages, replayed on new inputs, against direct launches
    try cuda.graph.beginCapture(stream, .thread_local);
    const cap_err: ?anyerror = blk: {
        H.dw(t, stream, lay, x_d, pick_d, wts_d, out_d, r) catch |e| break :blk e;
        break :blk null;
    };
    var g = try cuda.graph.endCapture(stream);
    defer g.deinit();
    if (cap_err) |e| return e;
    var exec = try g.instantiate();
    defer exec.deinit();
    try H.setInputs(d, rnd, x, pick, wts, shared, r, n_experts, lay.experts, x_d, pick_d, wts_d, t.sc.shared);
    try memset32(d, out_d, nan, r * D);
    try exec.launchOn(stream);
    try exec.launchOn(stream);
    try stream.synchronize();
    try down(d, std.mem.sliceAsBytes(out[0 .. r * D]), out_d);
    try memset32(d, out_d, nan, r * D);
    try H.dw(t, stream, lay, x_d, pick_d, wts_d, out_d, r);
    try stream.synchronize();
    try down(d, std.mem.sliceAsBytes(out2[0 .. r * D]), out_d);
    const gd = firstDiff(out[0 .. r * D], out2[0 .. r * D]);
    check(gd == null and finite(out[0 .. r * D]), "rows {d} (decode-window kernels): two graph replays on new inputs equal direct launches bit for bit", .{r});
    // round 18: every pick valid again (the timings below, and the caller's, run on these): the per-slot path's and the
    // decode-window kernels' ey for tools/tfq3_engine_verify.py's float64 judge (dw_*.{bf16,i32}, ey_dw*.f32 in the
    // rows' directory), and the two against each other once more
    inputs(rnd, x, pick, wts, r, n_experts, @intCast(lay.experts));
    try up(d, x_d, std.mem.sliceAsBytes(x[0 .. r * D]));
    try up(d, pick_d, std.mem.sliceAsBytes(pick[0 .. r * slots]));
    try up(d, wts_d, std.mem.sliceAsBytes(wts[0 .. r * slots]));
    t.slot_rows = std.math.maxInt(usize);
    try memset32(d, t.sc.ey, nan, ne);
    try tfq3.routed(t, stream, lay, x_d, D, pick_d, r, limit);
    if (lay.has_fused_shared) try tfq3.sharedTfq3(t, stream, lay, pick_d, r, limit);
    try stream.synchronize();
    try down(d, std.mem.sliceAsBytes(ey_a[0..ne]), t.sc.ey);
    if (lay.has_fused_shared) try down(d, std.mem.sliceAsBytes(shared[0 .. r * D]), t.sc.shared);
    t.slot_rows = tfq3.default_slot_rows;
    try memset32(d, t.sc.ey, nan, ne);
    if (lay.has_fused_shared) try memset32(d, t.sc.shared, nan, r * D);
    try H.dw(t, stream, lay, x_d, pick_d, wts_d, out_d, r);
    try stream.synchronize();
    try down(d, std.mem.sliceAsBytes(ey_b[0..ne]), t.sc.ey);
    const snr_v = snrDb(ey_a[0..ne], ey_b[0..ne]);
    check(finite(ey_b[0..ne]) and snr_v > 60, "rows {d} (decode-window kernels): all six picks valid: every slot written and finite, SNR {d:.1} dB vs the per-slot path (> 60); dumped for the float64 judge", .{ r, snr_v });
    try writeFile(io, sub_dir, "dw_x.bf16", std.mem.sliceAsBytes(x[0 .. r * D]));
    try writeFile(io, sub_dir, "dw_picks.i32", std.mem.sliceAsBytes(pick[0 .. r * slots]));
    try writeFile(io, sub_dir, "ey_dw_slot.f32", std.mem.sliceAsBytes(ey_a[0..ne]));
    try writeFile(io, sub_dir, "ey_dw.f32", std.mem.sliceAsBytes(ey_b[0..ne]));
    if (lay.has_fused_shared) {
        try writeFile(io, sub_dir, "dw_shared_slot.f32", std.mem.sliceAsBytes(shared[0 .. r * D]));
        try down(d, std.mem.sliceAsBytes(shared[0 .. r * D]), t.sc.shared);
        try writeFile(io, sub_dir, "dw_shared.f32", std.mem.sliceAsBytes(shared[0 .. r * D]));
    }
    // times (every pick valid): the decode-window kernels' two stages against the per-slot path's routed launches and combine
    var ms: [2]f32 = undefined;
    for (0..2) |j| {
        try ev0.record(stream);
        for (0..iters) |_| {
            if (j == 0) {
                try H.dw(t, stream, lay, x_d, pick_d, wts_d, out_d, r);
            } else {
                t.slot_rows = std.math.maxInt(usize);
                try tfq3.routed(t, stream, lay, x_d, D, pick_d, r, limit);
                if (lay.has_fused_shared) try tfq3.sharedTfq3(t, stream, lay, pick_d, r, limit);
                try tfq3.combine(t, stream, D, lay.experts, pick_d, wts_d, out_d, r);
                t.slot_rows = tfq3.default_slot_rows;
            }
        }
        try ev1.record(stream);
        try ev1.synchronize();
        ms[j] = try cuda.Event.elapsedMs(ev0.*, ev1.*) / @as(f32, @floatFromInt(iters));
    }
    std.debug.print("time rows {d}: decode-window kernels {d:.3} ms, per-slot routed + combine {d:.3} ms (this GPU, experts 0..{d})\n", .{ r, ms[0], ms[1], n_experts - 1 });
}

fn seam(gpa: std.mem.Allocator, io: std.Io, a: *const Args) !void {
    const rows = try a.rows(gpa, "1,4,16,48,127,128,2048");
    defer gpa.free(rows);
    const iters = try a.int("iters", 10);
    if (iters == 0) return error.BadIters; // round 19: a run that times nothing is refused
    // round 18: the timing's pick sets (--share S: rows in groups of 4 sharing experts, --sets N cycled call by call);
    // round 20: both checked before anything loads
    const share = try a.float("share", 0);
    if (!(share >= 0 and share <= 1)) return error.BadShare;
    const max_sets = 8;
    const sets = try a.int("sets", max_sets);
    if (sets == 0 or sets > max_sets) return error.BadSets; // round 19: 1..8, never capped quietly
    const want_dw = try cliDw(a.get("dw")); // round 19: omitted = 0; given: exactly 0 or 1 (an empty value is refused)
    const want_side = try cliSide(a.get("side")); // round 20: omitted = 1; given: exactly 0 or 1
    if (a.get("side") != null and !want_dw) return error.SideWithoutDw;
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
    std.debug.print("TFPW layer {d} rank {d}: {d:.2} GiB, bits 2/3/4/5: {d}/{d}/{d}/{d}\n", .{ layer, rank, @as(f64, @floatFromInt(got.bytes)) / (1 << 30), lay.bits_hist[2], lay.bits_hist[3], lay.bits_hist[4], lay.bits_hist[5] });

    // kernels: production's EXL3 experts from the kit, the TFQ3 image and codebook from the TFQ3 directory
    const cub = try std.fs.path.join(aa, &.{ kit, "cubins", "experts.cubin" });
    const cub_cb = try std.fs.path.join(aa, &.{ kit, "cubins", "experts_cb.cubin" });
    var exk = try exl3_experts.Kernels.load(d, try readFile(aa, io, cub), try readFile(aa, io, cub_cb), exl3_linear.codebook_mul1);
    defer exk.unload();
    const tbl = try readFile(aa, io, try std.fs.path.join(aa, &.{ tq_dir, tfq3.tables_name }));
    try fmt.validateTables(tbl);
    if (lay.has2Bit() and !fmt.tablesHave2Bit(tbl)) return error.Tfq3TablesMissing2Bit;
    const tables = try pool.take(tbl.len);
    try up(d, tables, tbl);
    var k = try tfq3.Kernels.load(d, try readFile(aa, io, a.get("image") orelse try std.fs.path.join(aa, &.{ tq_dir, tfq3.image_name })));
    defer k.unload();
    var sbufs: [10]cuda.DeviceBuffer = undefined;
    const tsc = try tfq3.allocScratchFor(d, max_r, lay.dims, lay.inter, lay.experts, lay.has_fused_shared, &sbufs);
    defer for (&sbufs) |*b| b.free();
    const blas_ws = try pool.take(cublas.Blas.workspace_bytes);
    var blas = try cublas.Blas.open(stream, blas_ws);
    defer blas.close();
    var t: tfq3.Engine = .{ .k = &k, .tables = tables, .slot_rows = tfq3.default_slot_rows, .sc = tsc, .blas = &blas };
    // --dw 1: the decode-window kernels at decode-window rows, as the server with TF_DS_TFQ3_DW=1 (128 rows of scratch)
    var dbufs: [8]cuda.DeviceBuffer = undefined;
    if (want_dw) {
        if (!tfq3.dwShapeOk(lay.dims, lay.inter, lay.experts + @intFromBool(lay.has_fused_shared))) return error.Tfq3DwShape;
        try k.loadDw();
        if (lay.has_fused_shared) try k.loadDwFused();
        t.dw = try tfq3.allocDwScratchFor(d, @min(tfq3.dw_rows, max_r), lay.dims, lay.inter, lay.experts, lay.has_fused_shared, &dbufs);
    }
    defer if (want_dw) for (&dbufs) |*b| b.free();
    // --side (round 20): the shared expert's own stream, as the server's TF_DS_TFQ3_DW_SIDE (default on)
    var side: ?tfq3.Side = if (want_dw and want_side and !lay.has_fused_shared) try tfq3.Side.init(d) else null;
    defer if (side) |*x| x.deinit();
    t.side = side;
    std.debug.print("decode-window kernels: {s}\n", .{if (want_dw) "on (TF_DS_TFQ3_DW=1)" else "off"});
    std.debug.print("shared expert stream: {s}\n", .{if (!want_dw) "the caller's (decode-window kernels off)" else if (want_side) "its own (TF_DS_TFQ3_DW_SIDE=1)" else "the caller's (TF_DS_TFQ3_DW_SIDE=0)"});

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
    const pick_pd = try pool.take(max_r * slots * 4); // round 19: production's reference picks (pRefPicks)
    const wts_pd = try pool.take(max_r * slots * 4);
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
    const pick_p = try gpa.alloc(i32, max_r * slots);
    defer gpa.free(pick_p);
    const wts_p = try gpa.alloc(f32, max_r * slots);
    defer gpa.free(wts_p);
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

    const set_pick_d = try pool.take(max_sets * max_r * slots * 4);
    const set_wts_d = try pool.take(max_sets * max_r * slots * 4);
    const out_s = try pool.take(max_r * D * 4); // the shared-alone, combine and rows-alone checks' output (not T's out_t)
    const pick_s_d = try pool.take(max_r * slots * 4);
    const pick_s = try gpa.alloc(i32, max_r * slots);
    defer gpa.free(pick_s);
    const t_ey = try gpa.alloc(f32, max_r * tfq3.routed_slots * D);
    defer gpa.free(t_ey);
    const t_sh = try gpa.alloc(f32, max_r * D);
    defer gpa.free(t_sh);
    const t_out = try gpa.alloc(f32, max_r * D);
    defer gpa.free(t_out);
    const g_ey = try gpa.alloc(f32, max_r * tfq3.routed_slots * D);
    defer gpa.free(g_ey);
    const g_sh = try gpa.alloc(f32, max_r * D);
    defer gpa.free(g_sh);
    const g_out = try gpa.alloc(f32, max_r * D);
    defer gpa.free(g_out);
    const nan: u32 = 0x7fc00000;
    const min_db: f64 = if (lay.has2Bit()) 3.5 else 5;

    for (rows) |r| {
        const window = r < window_rows;
        const kind = if (window) (if (tfq3.useDw(&t, true, r)) "decode window, decode-window kernels" else "decode window") else "prompt";
        const H = struct {
            fn pcall(ex: *const exl3_experts.Kernels, s: cuda.Stream, g: weights.Experts, win: bool, sd: exl3_experts.DecodeScratch, sp_: exl3_experts.Scratch, xx: u64, pk: u64, ww: u64, o: u64, rr: usize) !void {
                if (win) return exl3_experts.decode(ex, s, g, sd, xx, D, pk, ww, o, rr, limit);
                return exl3_experts.prompt(ex, s, g, sp_, xx, D, pk, ww, o, rr, limit);
            }
        };
        const P = H;
        // arm P on the current inputs: out_P (router weights) into `ref_`, and y_q (the weight 1 on slot q alone) into ys
        const Ref = struct {
            fn run(dd: *const cuda.Driver, ex: *const exl3_experts.Kernels, s: cuda.Stream, g: weights.Experts, win: bool, sd: exl3_experts.DecodeScratch, sp_: exl3_experts.Scratch, xx: u64, pk: u64, ww: u64, w1: u64, o: u64, rr: usize, ref_: []f32, ys_: []f32, hot_: []f32) !void {
                try H.pcall(ex, s, g, win, sd, sp_, xx, pk, ww, o, rr);
                try s.synchronize();
                try down(dd, std.mem.sliceAsBytes(ref_[0 .. rr * D]), o);
                for (0..slots) |q| {
                    @memset(hot_[0 .. rr * slots], 0);
                    for (0..rr) |row| hot_[row * slots + q] = 1;
                    try up(dd, w1, std.mem.sliceAsBytes(hot_[0 .. rr * slots]));
                    try H.pcall(ex, s, g, win, sd, sp_, xx, pk, w1, o, rr);
                    try s.synchronize();
                    try down(dd, std.mem.sliceAsBytes(ys_[q * rr * D ..][0 .. rr * D]), o);
                }
            }
        };
        // T's buffers poisoned (quiet NaN) before every run that is judged, so a missing write cannot pass on stale data
        const Poison = struct {
            fn all(dd: *const cuda.Driver, tt: *const tfq3.Engine, o: u64, rr: usize) !void {
                try memset32(dd, tt.sc.ey, nan, rr * tfq3.routed_slots * D);
                try memset32(dd, tt.sc.shared, nan, rr * D);
                try memset32(dd, o, nan, rr * D);
            }
            fn get(dd: *const cuda.Driver, tt: *const tfq3.Engine, o: u64, rr: usize, e_: []f32, s_: []f32, out_: []f32) !TOut {
                try down(dd, std.mem.sliceAsBytes(e_[0 .. rr * tfq3.routed_slots * D]), tt.sc.ey);
                try down(dd, std.mem.sliceAsBytes(s_[0 .. rr * D]), tt.sc.shared);
                try down(dd, std.mem.sliceAsBytes(out_[0 .. rr * D]), o);
                return .{ .ey = e_[0 .. rr * tfq3.routed_slots * D], .shared = s_[0 .. rr * D], .out = out_[0 .. rr * D] };
            }
        };
        const callers = [_]tfq3.Caller{ .prompt, .round };
        const caller = callers[@intFromBool(window)];

        inputs(rnd, x, pick, wts, r, c.experts, @intCast(c.experts));
        try up(d, x_d, std.mem.sliceAsBytes(x[0 .. r * D]));
        try up(d, pick_d, std.mem.sliceAsBytes(pick[0 .. r * slots]));
        try up(d, wts_d, std.mem.sliceAsBytes(wts[0 .. r * slots]));
        try upRefPicks(d, pick, wts, pick_p, wts_p, pick_pd, wts_pd, r, c.experts);
        try Ref.run(d, &exk, stream, full, window, xsd, xs, x_d, pick_pd, wts_pd, w1_d, out_p, r, ref, ys, hot);

        // 1. the shared expert alone (T's call) must be y_6 (bit for bit for EXL3, or > min_db SNR for fused TFQ3)
        try memset32(d, t.sc.shared, nan, r * D);
        if (lay.has_fused_shared) {
            try tfq3.routed(&t, stream, lay, x_d, D, pick_d, r, limit);
            try tfq3.sharedTfq3(&t, stream, lay, pick_d, r, limit);
        } else if (window) try tfq3.sharedDecode(&t, &exk, stream, sh, xsd, x_d, D, r, limit) else try tfq3.sharedPrompt(&t, &exk, stream, sh, xs, x_d, D, r, limit);
        try stream.synchronize();
        try down(d, std.mem.sliceAsBytes(got_out[0 .. r * D]), t.sc.shared);
        if (lay.has_fused_shared) {
            const sh_snr = snrDb(ys[6 * r * D ..][0 .. r * D], got_out[0 .. r * D]);
            check(finite(got_out[0 .. r * D]) and sh_snr > min_db, "rows {d} ({s}): the fused TFQ3 shared call matches production's slot 6 (SNR {d:.2} dB > {d})", .{ r, kind, sh_snr, min_db });
        } else {
            const s6 = firstDiff(got_out[0 .. r * D], ys[6 * r * D ..][0 .. r * D]);
            check(s6 == null, "rows {d} ({s}): the shared-only call equals production's slot 6 bit for bit", .{ r, kind });
        }
        // 2. T's combine of production's y_0..y_5 and y_6 must be out_P, bit for bit (production's slot order and chain)
        for (0..r) |row| for (0..tfq3.routed_slots) |q| @memcpy(ey[(row * tfq3.routed_slots + q) * D ..][0..D], ys[q * r * D + row * D ..][0..D]);
        try up(d, t.sc.ey, std.mem.sliceAsBytes(ey[0 .. r * tfq3.routed_slots * D]));
        try up(d, t.sc.shared, std.mem.sliceAsBytes(ys[6 * r * D ..][0 .. r * D]));
        try memset32(d, out_s, nan, r * D);
        try tfq3.combine(&t, stream, D, lay.experts, pick_d, wts_d, out_s, r);
        try stream.synchronize();
        try down(d, std.mem.sliceAsBytes(got_out[0 .. r * D]), out_s);
        check(firstDiff(got_out[0 .. r * D], ref[0 .. r * D]) == null, "rows {d} ({s}): TFQ3's combine of production's slot outputs equals production's out bit for bit", .{ r, kind });

        // 3. arm T's whole MoE, eager, on poisoned buffers: routed slots vs production's, shared, final output
        try Poison.all(d, &t, out_t, r);
        try tfq3.moe(&t, caller, &exk, stream, lay, sh, window, xsd, xs, x_d, D, pick_d, wts_d, out_t, r, limit);
        try stream.synchronize();
        const te = try Poison.get(d, &t, out_t, r, t_ey, t_sh, t_out);
        const v = validateFused(te, ys, pick, wts, r, c.experts, min_db, lay.has_fused_shared);
        const snr_tp = snrDb(ref[0 .. r * D], te.out);
        check(v.ok and snr_tp > min_db, "rows {d} ({s}): arm T's MoE (eager): routed slots vs production's min SNR {d:.2} dB (> {d}), shared = slot 6, out = fma chain of T's slots, out vs production's {d:.2} dB {s}", .{ r, kind, v.min_db, min_db, snr_tp, v.why });

        // 4. negative controls: the same judge must fail them
        //    a skipped routed write: shared and combine only, the routed slots left poisoned
        try Poison.all(d, &t, out_t, r);
        if (lay.has_fused_shared) {
            try tfq3.routed(&t, stream, lay, x_d, D, pick_d, r, limit);
            try memset32(d, t.sc.ey, nan, r * tfq3.routed_slots * D);
            try tfq3.sharedTfq3(&t, stream, lay, pick_d, r, limit);
        } else if (window) try tfq3.sharedDecode(&t, &exk, stream, sh, xsd, x_d, D, r, limit) else try tfq3.sharedPrompt(&t, &exk, stream, sh, xs, x_d, D, r, limit);
        try tfq3.combine(&t, stream, D, lay.experts, pick_d, wts_d, out_t, r);
        try stream.synchronize();
        const ca = validateFused(try Poison.get(d, &t, out_t, r, g_ey, g_sh, g_out), ys, pick, wts, r, c.experts, min_db, lay.has_fused_shared);
        check(!ca.ok, "rows {d} ({s}): control, routed write skipped: the judge fails it ({s})", .{ r, kind, ca.why });
        //    a shuffled expert: every routed pick moved to the next expert, judged against the true picks' slots
        @memcpy(pick_s[0 .. r * slots], pick[0 .. r * slots]);
        for (0..r) |row| for (0..tfq3.routed_slots) |q| {
            pick_s[row * slots + q] = @intCast(@mod(pick[row * slots + q] + 1, @as(i32, @intCast(c.experts))));
        };
        try up(d, pick_s_d, std.mem.sliceAsBytes(pick_s[0 .. r * slots]));
        try Poison.all(d, &t, out_t, r);
        try tfq3.moe(&t, caller, &exk, stream, lay, sh, window, xsd, xs, x_d, D, pick_s_d, wts_d, out_t, r, limit);
        try stream.synchronize();
        const cb = validateFused(try Poison.get(d, &t, out_t, r, g_ey, g_sh, g_out), ys, pick, wts, r, c.experts, min_db, lay.has_fused_shared);
        check(!cb.ok, "rows {d} ({s}): control, shuffled experts: the judge fails it (min SNR {d:.2} dB; {s})", .{ r, kind, cb.min_db, cb.why });

        // 5. the MoE as a CUDA graph on new inputs: poisoned before the replay and before the eager run, all three outputs
        //    bit for bit, and the replay judged against production on those inputs
        if (r <= 128) {
            try cuda.graph.beginCapture(stream, .thread_local);
            const cap_err: ?anyerror = blk: {
                tfq3.moe(&t, caller, &exk, stream, lay, sh, window, xsd, xs, x_d, D, pick_d, wts_d, out_t, r, limit) catch |e| break :blk e;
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
            try upRefPicks(d, pick, wts, pick_p, wts_p, pick_pd, wts_pd, r, c.experts);
            try Ref.run(d, &exk, stream, full, window, xsd, xs, x_d, pick_pd, wts_pd, w1_d, out_p, r, ref, ys, hot);
            try Poison.all(d, &t, out_t, r);
            try exec.launchOn(stream);
            try stream.synchronize();
            const ge = try Poison.get(d, &t, out_t, r, g_ey, g_sh, g_out);
            const gv = validateFused(ge, ys, pick, wts, r, c.experts, min_db, lay.has_fused_shared);
            try Poison.all(d, &t, out_t, r);
            try tfq3.moe(&t, caller, &exk, stream, lay, sh, window, xsd, xs, x_d, D, pick_d, wts_d, out_t, r, limit);
            try stream.synchronize();
            const ee = try Poison.get(d, &t, out_t, r, t_ey, t_sh, t_out);
            const same = firstDiff(ge.ey, ee.ey) == null and firstDiff(ge.shared, ee.shared) == null and firstDiff(ge.out, ee.out) == null;
            check(gv.ok and same, "rows {d} ({s}): arm T's MoE as a CUDA graph on new inputs: judged ok (min SNR {d:.2} dB {s}) and routed, shared and out equal direct launches bit for bit", .{ r, kind, gv.min_db, gv.why });
            // round 18: the same graph replayed twice more, in order, on changed inputs (new x, so the shared output
            // changes too): rows 1, 5, 9, ... without a valid routed pick between rows with six (ids -1, slot 6 valid),
            // then no row with a valid routed pick; each replay judged against production and equal to direct launches
            for ([_][]const u8{ "rows 1, 5, 9, ... without a valid routed pick", "no row with a valid routed pick" }, 0..) |what, vi| {
                inputs(rnd, x, pick, wts, r, c.experts, @intCast(c.experts));
                for (0..r) |row| if (vi == 1 or row % 4 == 1) {
                    for (0..tfq3.routed_slots) |q| pick[row * slots + q] = -1;
                };
                try up(d, x_d, std.mem.sliceAsBytes(x[0 .. r * D]));
                try up(d, pick_d, std.mem.sliceAsBytes(pick[0 .. r * slots]));
                try up(d, wts_d, std.mem.sliceAsBytes(wts[0 .. r * slots]));
                try upRefPicks(d, pick, wts, pick_p, wts_p, pick_pd, wts_pd, r, c.experts);
                try Ref.run(d, &exk, stream, full, window, xsd, xs, x_d, pick_pd, wts_pd, w1_d, out_p, r, ref, ys, hot);
                try Poison.all(d, &t, out_t, r);
                try exec.launchOn(stream);
                try stream.synchronize();
                const ge2 = try Poison.get(d, &t, out_t, r, g_ey, g_sh, g_out);
                const gv2 = validateFused(ge2, ys, pick, wts, r, c.experts, min_db, lay.has_fused_shared);
                try Poison.all(d, &t, out_t, r);
                try tfq3.moe(&t, caller, &exk, stream, lay, sh, window, xsd, xs, x_d, D, pick_d, wts_d, out_t, r, limit);
                try stream.synchronize();
                const ee2 = try Poison.get(d, &t, out_t, r, t_ey, t_sh, t_out);
                const same2 = firstDiff(ge2.ey, ee2.ey) == null and firstDiff(ge2.shared, ee2.shared) == null and firstDiff(ge2.out, ee2.out) == null;
                check(gv2.ok and same2 and finite(ge2.out), "rows {d} ({s}): graph replay {d} on changed inputs ({s}): judged ok (min SNR {d:.2} dB {s}), shared output and out equal direct launches bit for bit", .{ r, kind, vi + 2, what, gv2.min_db, gv2.why });
            }
        }

        // 6. (round 18) rows alone against the batch, at decode-window rows: T's routed slots, shared output and out for
        //    rows 0, 1, r/2 and r-1 run as 1-row calls (row 1 without a valid routed pick); judged where the 1-row call
        //    takes the batch's routed path (else reported only). Round 19 (Codex): judged row by row (soloRowOk), never
        //    by totals: on every sampled row the routed slots equal the batch's bit for bit, and T's out row equals the
        //    batch's unless production itself differs there (its shared output alone, an EXL3 call, differs from the
        //    batch's AND production's own out row alone differs from its batch's): T is held to production's own row
        //    invariance, row by row
        if (window and r > 1) {
            inputs(rnd, x, pick, wts, r, c.experts, @intCast(c.experts));
            for (0..tfq3.routed_slots) |q| pick[1 * slots + q] = -1;
            try up(d, x_d, std.mem.sliceAsBytes(x[0 .. r * D]));
            try up(d, pick_d, std.mem.sliceAsBytes(pick[0 .. r * slots]));
            try up(d, wts_d, std.mem.sliceAsBytes(wts[0 .. r * slots]));
            try upRefPicks(d, pick, wts, pick_p, wts_p, pick_pd, wts_pd, r, c.experts);
            try Poison.all(d, &t, out_t, r);
            try tfq3.moe(&t, caller, &exk, stream, lay, sh, window, xsd, xs, x_d, D, pick_d, wts_d, out_t, r, limit);
            try P.pcall(&exk, stream, full, window, xsd, xs, x_d, pick_pd, wts_pd, out_p, r);
            try stream.synchronize();
            const tb = try Poison.get(d, &t, out_t, r, t_ey, t_sh, t_out);
            try down(d, std.mem.sliceAsBytes(ref[0 .. r * D]), out_p);
            const same_path = tfq3.routedPath(&t, true, 1) == tfq3.routedPath(&t, window, r);
            var bad = [4]usize{ 0, 0, 0, 0 }; // routed slots, shared, out (T), out (P)
            var rows_failed: usize = 0; // rows soloRowOk refuses
            const solo_rows = [_]usize{ 0, 1, r / 2, r - 1 };
            for (solo_rows) |sr| {
                const xo = x_d + sr * D * 2;
                const po = pick_d + sr * slots * 4;
                const wo = wts_d + sr * slots * 4;
                try Poison.all(d, &t, out_s, 1);
                try tfq3.moe(&t, .round, &exk, stream, lay, sh, true, xsd, xs, xo, D, po, wo, out_s, 1, limit);
                try stream.synchronize();
                const t1 = try Poison.get(d, &t, out_s, 1, g_ey, g_sh, g_out);
                var routed_bad: usize = 0;
                for (0..tfq3.routed_slots) |q| {
                    const e = pick[sr * slots + q];
                    if (e < 0 or e >= c.experts) continue;
                    if (firstDiff(t1.ey[q * D ..][0..D], tb.ey[(sr * tfq3.routed_slots + q) * D ..][0..D]) != null) routed_bad += 1;
                }
                const shared_eq = firstDiff(t1.shared[0..D], tb.shared[sr * D ..][0..D]) == null;
                const out_eq = firstDiff(t1.out[0..D], tb.out[sr * D ..][0..D]) == null;
                try P.pcall(&exk, stream, full, true, xsd, xs, xo, pick_pd + sr * slots * 4, wts_pd + sr * slots * 4, out_s, 1);
                try stream.synchronize();
                try down(d, std.mem.sliceAsBytes(got_out[0..D]), out_s);
                const p_out_eq = firstDiff(got_out[0..D], ref[sr * D ..][0..D]) == null;
                bad[0] += routed_bad;
                bad[1] += @intFromBool(!shared_eq);
                bad[2] += @intFromBool(!out_eq);
                bad[3] += @intFromBool(!p_out_eq);
                const row_ok = soloRowOk(routed_bad, out_eq);
                rows_failed += @intFromBool(!row_ok);
                std.debug.print("rows {d} ({s}): row {d} alone vs the batch: T routed slots differing {d}, shared {s}, out {s}; production's out {s}: {s}\n", .{ r, kind, sr, routed_bad, if (shared_eq) "equal" else "differs", if (out_eq) "equal" else "differs", if (p_out_eq) "equal" else "differs", if (row_ok) "ok" else "NOT row-invariant" });
            }
            std.debug.print("rows {d} ({s}): rows 0, 1, {d}, {d} alone vs the batch: T routed slots differing {d}, shared outputs {d}, out rows {d}; production's out rows {d}; rows failing {d}{s}\n", .{ r, kind, r / 2, r - 1, bad[0], bad[1], bad[2], bad[3], rows_failed, if (same_path) "" else " (the 1-row call takes another routed path: reported only)" });
            if (same_path) check(rows_failed == 0, "rows {d} ({s}): rows alone equal the batch, row by row: routed slots and out bit for bit", .{ r, kind });
        }
        // times of one layer's MoE on this rank (round 18: on `sets` pick sets of the same share for both arms, cycled
        // call by call; the mean of `iters` calls between two events): P's call, T's (routed + shared + combine), and
        // T's routed part without the shared expert (the decode-window kernels' two stages with their combine, or the
        // per-slot / grouped routed launches alone)
        const n_sets = sets;
        for (0..n_sets) |si| {
            sharePicks(rnd, pick, wts, r, c.experts, @intCast(c.experts), share);
            try up(d, set_pick_d + si * max_r * slots * 4, std.mem.sliceAsBytes(pick[0 .. r * slots]));
            try up(d, set_wts_d + si * max_r * slots * 4, std.mem.sliceAsBytes(wts[0 .. r * slots]));
        }
        const dw_path = window and tfq3.useDw(&t, true, r);
        var ms: [3]f32 = undefined;
        for (0..3) |j| {
            try ev0.record(stream);
            for (0..iters) |it| {
                const pk = set_pick_d + (it % n_sets) * max_r * slots * 4;
                const wt = set_wts_d + (it % n_sets) * max_r * slots * 4;
                switch (j) {
                    0 => try P.pcall(&exk, stream, full, window, xsd, xs, x_d, pk, wt, out_p, r),
                    1 => try tfq3.moe(&t, caller, &exk, stream, lay, sh, window, xsd, xs, x_d, D, pk, wt, out_t, r, limit),
                    else => if (dw_path) {
                        if (lay.has_fused_shared) {
                            try tfq3.dwFused(&t, stream, lay, x_d, D, pk, wt, out_t, r, limit);
                        } else {
                            try tfq3.dwGateUp(&t, stream, lay, x_d, D, pk, r, limit);
                            try tfq3.dwDown(&t, stream, lay, pk, wt, out_t, r, true);
                        }
                    } else try tfq3.routed(&t, stream, lay, x_d, D, pk, r, limit),
                }
            }
            try ev1.record(stream);
            try ev1.synchronize();
            ms[j] = try cuda.Event.elapsedMs(ev0, ev1) / @as(f32, @floatFromInt(iters));
        }
        std.debug.print("time rows {d} ({s}), share {d:.2}, {d} pick sets, mean of {d} calls: P {d:.4} ms, T {d:.4} ms ({s} {d:.4} ms), T/P {d:.4}\n", .{ r, kind, share, n_sets, iters, ms[0], ms[1], if (dw_path) "routed + combine, decode-window kernels, without the shared expert" else "routed launches alone", ms[2], ms[1] / ms[0] });
    }
}
