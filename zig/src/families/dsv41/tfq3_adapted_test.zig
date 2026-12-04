//! Single-GPU integration check for the shared LoRA decode window. Set
//! TF_DS_LOOP_DIR, TF_DS_LOOP_TEST_FATBIN, TF_DS_TFQ3_TEST_FATBIN and
//! TF_DS_TFQ3_TEST_TABLES to opt in. Both images must target the local GPU.
const std = @import("std");
const cuda = @import("cuda");
const tfq3 = @import("tfq3.zig");
const fmt = @import("tfq3_format.zig");
const loop = @import("loop.zig");
const Blas = @import("cublas.zig").Blas;
const D = 5120;
const I = 1152;
const rows_max = 16;
const experts = 6;
const slots = experts + 1;
const alloc = std.testing.allocator;

fn image(path: [*:0]const u8) ![]align(16) u8 {
    return std.Io.Dir.cwd().readFileAllocOptions(std.testing.io, std.mem.span(path), alloc, .limited(8 << 20), .@"16", null);
}

fn ordered(bits: u16) i32 {
    const magnitude: i32 = bits & 0x7fff;
    return if (bits & 0x8000 != 0) -magnitude else magnitude;
}

fn bf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    return @intCast((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

// Replay the trainer epilogue one operation at a time on the same decode
// matmul results. This isolates injection, rotation, and combine order from
// the dense reference's different weight rounding and matmul reductions.
fn staged(t: *const tfq3.Engine, s: cuda.Stream, l: tfq3.SharedLora, scratch: u64, pick: u64, wt: u64, out: u64, rows: usize) !void {
    const act = scratch + 4 * rows * I;
    for (0..rows) |row| {
        var a: cuda.Args = .{};
        a.add(t.dw.?.raw + (row * slots + experts) * 2 * I * 4);
        a.add(scratch + row * 2 * I * 2);
        for ([_]u32{ 1, 2 * I, 2 * I, I, 0, 1, 0 }) |v| a.add(v);
        try cuda.launch.launch(l.ep.inv, .{ .grid = .{ .x = 2 * I / 128 }, .block = .{ .x = 32 } }, s, &a);
    }
    try l.gateUp(s, rows, I, scratch);
    try l.ep.activate(s, scratch, act, rows, I, 10);
    try tfq3.fwhtX(t, s, I, act, I, rows);
    try l.down(s, rows, act, t.sc.shared);
    try tfq3.combine(t, s, D, experts, pick, wt, out, rows);
}

fn maxDiff(lhs: []const f32, rhs: []const f32) !f32 {
    var diff: f32 = 0;
    for (lhs, rhs) |v, w| {
        try std.testing.expect(std.math.isFinite(v) and std.math.isFinite(w));
        diff = @max(diff, @abs(v - w));
    }
    return diff;
}

pub const Fixture = enum { single_band, random, prefill };

pub fn run(fixture: Fixture, comptime sharedDense: anytype, comptime fusedDown: anytype) !void {
    const tf_image = std.c.getenv(if (fixture == .prefill) "TF_DS_TFQ3_PREFILL_TEST_FATBIN" else "TF_DS_TFQ3_TEST_FATBIN") orelse return error.SkipZigTest;
    const table_path = std.c.getenv("TF_DS_TFQ3_TEST_TABLES") orelse return error.MissingTestTables;
    const loop_image = std.c.getenv("TF_DS_LOOP_TEST_FATBIN") orelse return error.MissingLoopImage;
    const adapter_dir = std.c.getenv("TF_DS_LOOP_DIR") orelse return error.MissingLoopAdapter;
    const ti = try image(tf_image);
    defer alloc.free(ti);
    const li = try image(loop_image);
    defer alloc.free(li);
    const codebook = try image(table_path);
    defer alloc.free(codebook);
    try fmt.validateTables(codebook);

    var driver = try cuda.Driver.open();
    defer driver.close();
    const d = &driver;
    var ctx = try cuda.Context.init(d, 0);
    defer ctx.deinit();
    var s = try cuda.Stream.init(d, true);
    defer s.deinit();
    var k = try tfq3.Kernels.load(d, ti);
    defer k.unload();
    try k.loadDwFused();
    var ad = try loop.loadDir(alloc, std.testing.io, d, std.mem.span(adapter_dir), 0, 2, .{}, li);
    defer ad.deinit();
    var lsc = try loop.Scratch.init(d, rows_max);
    defer lsc.deinit();
    var tables = try cuda.DeviceBuffer.fromHost(d, codebook);
    defer tables.free();
    var workspace = try cuda.DeviceBuffer.alloc(d, Blas.workspace_bytes);
    defer workspace.free();
    var blas = try Blas.open(s, workspace.ptr);
    defer blas.close();

    var rng = std.Random.DefaultPrng.init(1017);
    const rand = rng.random();
    var meta = std.mem.zeroes([slots]fmt.TfpwExpertMeta);
    var nwords: usize = 0;
    var nscales: usize = 0;
    for (&meta, 0..) |*m, e| {
        m.b_bits = @intCast(3 + e % 3);
        m.reserved[0] = @intCast(3 + (e + 1) % 3);
        if (e == experts) m.b_bits = 4;
        inline for (.{ "gate", "up", "down" }) |proj| {
            @field(m, proj ++ "_word_off") = nwords;
            @field(m, proj ++ "_sc_off") = @intCast(nscales);
            nwords += fmt.tensorWords(I, D, if (comptime std.mem.eql(u8, proj, "down")) m.downBits() else m.b_bits);
            nscales += fmt.tensorScales(I, D);
        }
    }
    const packed_words = try alloc.alloc(u32, nwords);
    defer alloc.free(packed_words);
    rand.bytes(std.mem.sliceAsBytes(packed_words));
    const scale = try alloc.alloc(f16, nscales);
    defer alloc.free(scale);
    for (scale) |*v| v.* = switch (fixture) {
        .single_band => 1.0 / 128.0,
        .random, .prefill => @floatCast((1 + rand.float(f32)) / 128),
    };
    // Exercise a different down scale in the shared expert. Its projection
    // is also checked with identical dense activations and zero routed weights.
    for (scale[meta[experts].down_sc_off..]) |*v| v.* *= 2;
    var words = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(packed_words));
    defer words.free();
    var scales = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(scale));
    defer scales.free();
    var metas = try cuda.DeviceBuffer.fromHost(d, std.mem.asBytes(&meta));
    defer metas.free();
    const lay: tfq3.Layer = .{ .words = words.ptr, .scales = scales.ptr, .metas = metas.ptr, .experts = experts, .dims = D, .inter = I, .has_fused_shared = true };

    var bufs: [10]cuda.DeviceBuffer = undefined;
    // The fallback borrows ey for a dense FP16 weight and a cuBLAS result.
    const sc = try tfq3.allocScratchFor(d, 256, D, I, experts, true, &bufs);
    defer for (&bufs) |*b| b.free();
    var dbufs: [8]cuda.DeviceBuffer = undefined;
    const dw = try tfq3.allocDwScratchFor(d, rows_max, D, I, experts, true, &dbufs);
    defer for (&dbufs) |*b| b.free();
    const t: tfq3.Engine = .{ .k = &k, .sc = sc, .dw = dw, .tables = tables.ptr, .slot_rows = rows_max, .blas = &blas };
    try std.testing.expect(tfq3.canUseDwFusedAdapted(&t, lay, true, rows_max));
    try std.testing.expect(!tfq3.canUseDwFusedAdapted(&t, lay, false, 1));
    try std.testing.expect(!tfq3.canUseDwFusedAdapted(&t, lay, true, rows_max + 1));

    var x = try cuda.DeviceBuffer.alloc(d, rows_max * D * 2);
    defer x.free();
    var pick = try cuda.DeviceBuffer.alloc(d, rows_max * slots * 4);
    defer pick.free();
    var wt = try cuda.DeviceBuffer.alloc(d, rows_max * slots * 4);
    defer wt.free();
    var wt_routed = try cuda.DeviceBuffer.alloc(d, rows_max * slots * 4);
    defer wt_routed.free();
    var out = try cuda.DeviceBuffer.alloc(d, rows_max * D * 4);
    defer out.free();
    var scratch = try cuda.DeviceBuffer.alloc(d, rows_max * 3 * I * 2);
    defer scratch.free();
    const l: tfq3.SharedLora = .{ .ad = &ad, .sc = lsc, .ep = try .init(k.module), .layer = &ad.layers[24], .x = x.ptr };
    if (fixture == .prefill) return checkPrefillSide(t, s, lay, l, workspace.ptr);
    var passed = true;
    for ([_]usize{ 1, 2, 3, 4, 8, 16 }) |r| {
        try cuda.graph.beginCapture(s, .global);
        try tfq3.dwFusedAdapted(&t, s, lay, l, scratch.ptr, pick.ptr, wt.ptr, out.ptr, r, 10);
        var graph = try cuda.graph.endCapture(s);
        defer graph.deinit();
        try std.testing.expectEqual(@as(usize, 7), try graph.nodeCount());
        var replay = try graph.instantiate();
        defer replay.deinit();

        const ref = try alloc.alloc(f32, r * D);
        defer alloc.free(ref);
        const got = try alloc.alloc(f32, r * D);
        defer alloc.free(got);
        const act_ref = try alloc.alloc(u16, r * I);
        defer alloc.free(act_ref);
        const act_got = try alloc.alloc(u16, r * I);
        defer alloc.free(act_got);
        const route_ref = try alloc.alloc(f32, r * D);
        defer alloc.free(route_ref);
        const other = try alloc.alloc(f32, r * D);
        defer alloc.free(other);
        const dense_shared = try alloc.alloc(f32, r * D);
        defer alloc.free(dense_shared);
        const dense_rot = try alloc.alloc(u16, r * I);
        defer alloc.free(dense_rot);
        const dense_act = try alloc.alloc(u16, r * I);
        defer alloc.free(dense_act);
        var max_down: f32 = 0;
        var max_routed: f32 = 0;
        var max_staged: f32 = 0;
        var max_abs: f32 = 0;
        var max_ulp: u32 = 0;
        // The second replay changes both activations and routing (incl. holes).
        for (0..2) |iteration| {
            var hx: [rows_max * D]u16 = undefined;
            var ids: [rows_max * slots]i32 = undefined;
            var weights: [rows_max * slots]f32 = undefined;
            switch (fixture) {
                .random, .prefill => for (hx[0 .. r * D]) |*v| {
                    v.* = bf16(rand.floatNorm(f32));
                },
                .single_band => {
                    // A signed Walsh basis vector produces one nonzero rotated
                    // input. Power-of-two scales make dense weight scaling exact.
                    @memset(hx[0 .. r * D], 0);
                    for (0..r) |row| {
                        const band = (row * 5 + iteration * 11) % (D / 128);
                        const basis = (row + iteration + 1) % 128;
                        for (0..128) |j| {
                            const col: u32 = @intCast(band * 128 + j);
                            const neg = ((0x12345678 ^ col) *% @as(u32, 2654435761)) >> 31 != 0;
                            const odd = @popCount(j & basis) % 2 != 0;
                            hx[row * D + col] = bf16(if (neg != odd) -1 else 1);
                        }
                    }
                },
            }
            for (0..r) |row| {
                for (0..experts) |slot| {
                    ids[row * slots + slot] = if (iteration == 1 and (row + slot) % 3 == 0) -1 else @intCast((row + slot) % experts);
                    weights[row * slots + slot] = 0.05 + rand.float(f32) * 0.45;
                }
                ids[row * slots + experts] = experts;
                weights[row * slots + experts] = 1;
            }
            try x.upload(0, std.mem.sliceAsBytes(hx[0 .. r * D]));
            try pick.upload(0, std.mem.sliceAsBytes(ids[0 .. r * slots]));
            try wt.upload(0, std.mem.sliceAsBytes(weights[0 .. r * slots]));
            for (0..r) |row| weights[row * slots + experts] = 0;
            try wt_routed.upload(0, std.mem.sliceAsBytes(weights[0 .. r * slots]));
            try tfq3.adaptedMoe(&t, s, lay, l, x.ptr, pick.ptr, wt.ptr, out.ptr, r, 10);
            try s.synchronize();
            try out.download(0, std.mem.sliceAsBytes(ref));
            try tfq3.combine(&t, s, D, experts, pick.ptr, wt_routed.ptr, out.ptr, r);
            try s.synchronize();
            try out.download(0, std.mem.sliceAsBytes(route_ref));
            // routedNoFwht reuses act. Re-run the oracle's shared stage on the
            // same rotated x to read its unrotated activation before reuse.
            try sharedDense(true, &t, s, lay, r, 10, l);
            try s.synchronize();
            try bufs[1].download(6 * r * I, std.mem.sliceAsBytes(act_ref));
            @memcpy(dense_act, act_ref);
            try bufs[1].download(0, std.mem.sliceAsBytes(dense_rot));
            try bufs[3].download(0, std.mem.sliceAsBytes(dense_shared));
            try scratch.fill8(0xff, s.handle);
            try out.fill8(0xff, s.handle);
            try replay.launchOn(s);
            try s.synchronize();
            try out.download(0, std.mem.sliceAsBytes(got));
            // A poisoned or identically zero LoRA plane must not pass parity.
            for (0..2) |projection| {
                try scratch.download(projection * I * 2, std.mem.sliceAsBytes(act_got[0..I]));
                try std.testing.expect(for (act_got[0..I]) |v| {
                    if (v & 0x7fff != 0 and v & 0x7f80 != 0x7f80) break true;
                } else false);
            }
            try scratch.download(4 * r * I, std.mem.sliceAsBytes(act_got));
            max_abs = @max(max_abs, try maxDiff(got, ref));
            for (act_got, act_ref) |v, w| {
                try std.testing.expect(v & 0x7f80 != 0x7f80 and w & 0x7f80 != 0x7f80);
                max_ulp = @max(max_ulp, @abs(ordered(v) - ordered(w)));
            }
            try tfq3.combine(&t, s, D, experts, pick.ptr, wt_routed.ptr, out.ptr, r);
            try s.synchronize();
            try out.download(0, std.mem.sliceAsBytes(other));
            max_routed = @max(max_routed, try maxDiff(route_ref, other));
            @memcpy(route_ref, other); // fused routed sum for the stock decode comparison below

            try bufs[3].download(0, std.mem.sliceAsBytes(other));
            try staged(&t, s, l, scratch.ptr, pick.ptr, wt.ptr, out.ptr, r);
            try s.synchronize();
            try bufs[3].download(0, std.mem.sliceAsBytes(ref));
            try std.testing.expect(try maxDiff(ref, other) > 0); // nonzero down LoRA
            try out.download(0, std.mem.sliceAsBytes(other));
            max_staged = @max(max_staged, try maxDiff(got, other));
            try scratch.download(4 * r * I, std.mem.sliceAsBytes(act_ref));
            try std.testing.expectEqualSlices(u16, act_got, act_ref);
            try bufs[0].download(0, std.mem.sliceAsBytes(act_ref));
            for (0..r) |row| try bufs[1].download((row * slots + experts) * I * 2, std.mem.sliceAsBytes(act_got[row * I ..][0..I]));
            try std.testing.expectEqualSlices(u16, act_got, act_ref);
            try tfq3.dwFused(&t, s, lay, x.ptr, D, pick.ptr, wt.ptr, out.ptr, r, 10);
            try tfq3.combine(&t, s, D, experts, pick.ptr, wt_routed.ptr, out.ptr, r);
            try s.synchronize();
            try out.download(0, std.mem.sliceAsBytes(other));
            try std.testing.expectEqualSlices(f32, route_ref, other);
            for (0..r) |row| {
                try bufs[1].upload((row * slots + experts) * I * 2, std.mem.sliceAsBytes(dense_rot[row * I ..][0..I]));
                @memset(weights[row * slots ..][0..experts], 0);
                weights[row * slots + experts] = 1;
            }
            try scratch.upload(0, std.mem.sliceAsBytes(dense_act));
            try wt_routed.upload(0, std.mem.sliceAsBytes(weights[0 .. r * slots]));
            try fusedDown(&t, s, lay, pick.ptr, wt_routed.ptr, out.ptr, r, k.dw.?.down_fused.?);
            try l.down(s, r, scratch.ptr, out.ptr);
            try s.synchronize();
            try out.download(0, std.mem.sliceAsBytes(other));
            max_down = @max(max_down, try maxDiff(other, dense_shared));
        }
        std.debug.print("R={d} max_abs={e} activation_ulp={d} routed_abs={e} staged_abs={e} down_only={e}\n", .{ r, max_abs, max_ulp, max_routed, max_staged, max_down });
        try std.testing.expect(max_staged < 1e-4);
        passed = passed and max_abs < 5e-4 and max_ulp <= 1;
    }
    try std.testing.expect(passed);
}

/// Exercise both normal MoE entry points with missing picks and nonunit weights.
fn checkPrefillSide(engine: tfq3.Engine, s: cuda.Stream, lay: tfq3.Layer, adapter: tfq3.SharedLora, workspace: u64) !void {
    const rows = 256;
    const d = s.d;
    var sd = try tfq3.Side.init(d);
    defer sd.deinit();
    var blas = try Blas.open(sd.s, workspace);
    defer blas.close();
    const dense_bytes = tfq3.sharedFastScratchBytes(rows, D, I).total;
    var dense = try cuda.DeviceBuffer.alloc(d, dense_bytes);
    defer dense.free();
    var act = try cuda.DeviceBuffer.alloc(d, rows * I * 8);
    defer act.free();
    var lsc = try loop.Scratch.init(d, rows);
    defer lsc.deinit();
    const x = try alloc.alloc(u16, rows * D);
    defer alloc.free(x);
    var rng = std.Random.DefaultPrng.init(982);
    for (x) |*v| v.* = bf16(2 * rng.random().float(f32) - 1);
    var input = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(x));
    defer input.free();
    var ids: [rows][slots]i32 = undefined;
    var w: [rows][slots]f32 = undefined;
    for (&ids, &w, 0..) |*picks, *wts, row| {
        for (0..experts) |slot| {
            picks[slot] = if ((row + slot) % 4 == 0) -1 else @intCast((row + slot) % experts);
            wts[slot] = rng.random().float(f32);
        }
        picks[experts] = experts;
        wts[experts] = 0.75;
    }
    var picks = try cuda.DeviceBuffer.fromHost(d, std.mem.asBytes(&ids));
    defer picks.free();
    var wts = try cuda.DeviceBuffer.fromHost(d, std.mem.asBytes(&w));
    defer wts.free();
    var out = try cuda.DeviceBuffer.alloc(d, rows * D * 4);
    defer out.free();
    const ref = try alloc.alloc(f32, rows * D);
    defer alloc.free(ref);
    const got = try alloc.alloc(f32, rows * D);
    defer alloc.free(got);
    var l = adapter;
    l.sc = lsc;
    l.x = input.ptr;
    var exact = true;
    for ([_]bool{ false, true }) |adapted| {
        var t = engine;
        for ([_]bool{ false, true }) |overlap| {
            t.pf_acc = overlap;
            if (overlap) t.prefill_side = .{ .side = sd, .blas = &blas, .dense = dense.ptr, .dense_bytes = dense.len, .act = act.ptr, .act_bytes = act.len };
            try out.fill8(0xff, s.handle);
            if (adapted) {
                try tfq3.adaptedMoe(&t, s, lay, l, input.ptr, picks.ptr, wts.ptr, out.ptr, rows, 10);
            } else {
                try tfq3.moe(&t, .prompt, undefined, s, lay, undefined, false, undefined, null, input.ptr, D, picks.ptr, wts.ptr, out.ptr, rows, 10);
            }
            try s.synchronize();
            try out.download(0, std.mem.sliceAsBytes(if (overlap) got else ref));
        }
        const abs = try maxDiff(ref, got);
        var ulp: u32 = 0;
        var mismatches: usize = 0;
        for (ref, got) |x0, x1| {
            const diff = @abs(ordered(bf16(x0)) - ordered(bf16(x1)));
            ulp = @max(ulp, diff);
            mismatches += @intFromBool(diff != 0);
        }
        std.debug.print("prefill adapted={} rows={d} max_abs={e} max_bf16_ulp={d} bf16_diff={d} finite={d}\n", .{ adapted, rows, abs, ulp, mismatches, got.len });
        try std.testing.expect(!std.mem.allEqual(f32, got, 0));
        exact = exact and std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(got));
    }
    try std.testing.expect(exact);
}
