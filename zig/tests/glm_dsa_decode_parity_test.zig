//! GLM-5.3 Metal decode 0-bit parity regression tests: R=1 vs R=2..8, straddle-256, trees, FP8 GEMV, and DFlash2.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const g = tf.glm_dsa;
const kn = g.kernels;

fn bf16(f: f32) u16 {
    return @truncate(@as(u32, @bitCast(f)) >> 16);
}

fn bf16rne(f: f32) f32 {
    const u: u32 = @bitCast(f);
    const r = u +% 0x7FFF +% ((u >> 16) & 1);
    return @bitCast(r & 0xFFFF0000);
}

fn ref(b: mtl.Buffer) kn.Ref {
    return .{ .buf = b };
}

fn refAt(b: mtl.Buffer, off: usize) kn.Ref {
    return .{ .buf = b, .off = off };
}

fn shBuf(dev: mtl.Device, sz: usize) !mtl.Buffer {
    return dev.buffer(sz, mtl.ResourceOptions.shared);
}

fn deinitAll(bufs: []const mtl.Buffer) void {
    for (bufs) |b| b.deinit();
}

fn expectZeroBitDiffs(a: []const u32, b: []const u32) !void {
    try std.testing.expectEqual(a.len, b.len);
    for (a, b) |x, y| try std.testing.expectEqual(x, y);
}

fn submitAndWait(cb: mtl.CommandBuffer) !void {
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GpuFailure;
}

test "glm_dsa Metal decode: FP8 GEMV, GEMV3, and O_PACK have 0-bit parity across R=1..8" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var c: g.config.Config = .{};
    var K = try g.layer.Kernels.load(std.testing.allocator, device, &c);
    defer K.deinit();

    const ins: u32 = 1024;
    const outs: u32 = 256;
    const w_sz: usize = @as(usize, outs) * ins;
    const s_sz: usize = @as(usize, outs / 128) * (ins / 128) * 4;
    const slot_u2: u32 = 8 * (outs / 4);
    const W = try shBuf(device, w_sz + s_sz + 256);
    const Xh = try shBuf(device, 8 * ins * 2);
    const Y1 = try shBuf(device, 8 * outs * 4);
    const YR = try shBuf(device, 8 * outs * 4);
    const P1 = try shBuf(device, 4 * @as(usize, slot_u2) * 8);
    const PR = try shBuf(device, 4 * @as(usize, slot_u2) * 8);
    defer deinitAll(&.{ W, Xh, Y1, YR, P1, PR });

    var prng = std.Random.DefaultPrng.init(2026);
    const rnd = prng.random();
    for (W.slice(u8, w_sz)) |*b| b.* = rnd.int(u8) & 0x7F;
    const sc: [*]f32 = @ptrCast(@alignCast(W.slice(u8, w_sz + s_sz).ptr + w_sz));
    for (0..s_sz / 4) |i| sc[i] = 0.002 + 0.0002 * @as(f32, @floatFromInt(i % 7));
    for (Xh.slice(f16, 8 * ins)) |*x| x.* = @floatCast(rnd.floatNorm(f32) * 0.25);

    const a1: kn.fast.Fp8MatArgs = .{ .outs = outs, .ins = ins, .rows = 1, .x_stride = ins, .y_stride = outs, .y_col = 0, .sb_cols = ins / 128, .w_off = 0, .s_off = w_sz };
    for (0..8) |r| {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        kn.fast.fp8Gemv(&K.k.fast_p, e, refAt(Xh, r * ins * 2), W, a1, refAt(Y1, r * outs * 4), null, 2);
        e.end();
        try submitAndWait(cb);
    }
    for (2..9) |R_usize| {
        const R: u32 = @intCast(R_usize);
        var ar = a1;
        ar.rows = R;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        kn.fast.fp8Gemv(&K.k.fast_p, e, ref(Xh), W, ar, ref(YR), null, 2);
        e.end();
        try submitAndWait(cb);
        try expectZeroBitDiffs(Y1.slice(u32, R * outs), YR.slice(u32, R * outs));
    }

    // O_PACK peer BF16 uint2 pack R=1 vs R=8 row 0
    @memset(P1.slice(u8, P1.length()), 0);
    @memset(PR.slice(u8, PR.length()), 0);
    const pk: [4]u32 = .{ 1, 4, slot_u2, 0 };
    var a8 = a1;
    a8.rows = 8;
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        kn.fast.fp8OPack(&K.k.fast_p, e, ref(Xh), W, a1, ref(Y1), pk, ref(P1), null);
        e.barrier();
        kn.fast.fp8OPack(&K.k.fast_p, e, ref(Xh), W, a8, ref(YR), pk, ref(PR), null);
        e.end();
        try submitAndWait(cb);
    }
    try expectZeroBitDiffs(Y1.slice(u32, outs), YR.slice(u32, outs));
    for (0..4) |p| if (p != pk[0]) {
        const off = p * slot_u2 * 2;
        try expectZeroBitDiffs(P1.slice(u32, P1.length() / 4)[off .. off + outs / 2], PR.slice(u32, PR.length() / 4)[off .. off + outs / 2]);
    };

    // GEMV3 fused 3-way projection R=1 vs R=8 row 0
    const m3_1: kn.fast.Fp8Mat3Args = .{ .o0 = 128, .o1 = 64, .o2 = 64, .ins = ins, .rows = 1, .x_stride = ins, .y_stride = outs, .sb_cols = ins / 128, .yc0 = 0, .yc1 = 128, .yc2 = 192, .g0 = 32, .g1 = 16, .g2 = 16, .w0 = 0, .s0 = w_sz, .w1 = 128 * ins, .s1 = w_sz, .w2 = 192 * ins, .s2 = w_sz };
    var m3_8 = m3_1;
    m3_8.rows = 8;
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        kn.fast.fp8Gemv3(&K.k.fast_p, e, ref(Xh), W, m3_1, ref(Y1), null);
        e.barrier();
        kn.fast.fp8Gemv3(&K.k.fast_p, e, ref(Xh), W, m3_8, ref(YR), null);
        e.end();
        try submitAndWait(cb);
    }
    try expectZeroBitDiffs(Y1.slice(u32, outs), YR.slice(u32, outs));
}

test "glm_dsa Metal decode: 128x256t router GEMV has 0-bit parity across R=1..8" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var c: g.config.Config = .{};
    var K = try g.layer.Kernels.load(std.testing.allocator, device, &c);
    defer K.deinit();

    const hid: u32 = 2048;
    const exp: u32 = 256;
    const X = try shBuf(device, 8 * hid * 4);
    const W = try shBuf(device, exp * hid * 2);
    const L1 = try shBuf(device, 8 * exp * 4);
    const LR = try shBuf(device, 8 * exp * 4);
    defer deinitAll(&.{ X, W, L1, LR });

    var prng = std.Random.DefaultPrng.init(31);
    const rnd = prng.random();
    for (X.slice(f32, 8 * hid)) |*v| v.* = rnd.floatNorm(f32) * 0.3;
    for (W.slice(u16, exp * hid)) |*v| v.* = bf16(rnd.floatNorm(f32) * 0.3);

    const ra1: kn.fast.RouterFusedArgs = .{ .rows = 1, .experts = exp, .hidden = hid, .topk = 8, .loc = 512, .slots = 9, .scale = 2.5 };
    for (0..8) |r| {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        kn.fast.routerGemv(&K.k.fast_p, e, refAt(X, r * hid * 4), ref(W), ra1, refAt(L1, r * exp * 4));
        e.end();
        try submitAndWait(cb);
    }
    for (2..9) |R_usize| {
        var rar = ra1;
        rar.rows = @intCast(R_usize);
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        kn.fast.routerGemv(&K.k.fast_p, e, ref(X), ref(W), rar, ref(LR));
        e.end();
        try submitAndWait(cb);
        try expectZeroBitDiffs(L1.slice(u32, R_usize * exp), LR.slice(u32, R_usize * exp));
    }
}

test "glm_dsa Metal decode: attendDecode has 0-bit parity across short, straddle-256, and trees" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var c: g.config.Config = .{};
    var K = try g.layer.Kernels.load(std.testing.allocator, device, &c);
    defer K.deinit();

    const heads: u32 = 16;
    const slot_keys: u32 = 320;
    const kvb_rows: u32 = 448 * heads;
    const kvb_bytes: usize = @as(usize, kvb_rows) * 512;
    const kvb_sb: usize = ((kvb_rows + 127) / 128) * 4;
    const W = try shBuf(device, kvb_bytes + kvb_sb * 4 + 256);
    const qlat = try shBuf(device, 8 * heads * 512 * 4);
    const qrope = try shBuf(device, 8 * heads * 64 * 4);
    const cache = try shBuf(device, slot_keys * 576 * 2);
    const keys = try shBuf(device, 8 * 2048 * 4);
    const rows_buf = try shBuf(device, 8 * @sizeOf(kn.Row));
    const partial = try shBuf(device, 8 * heads * 16 * 514 * 4);
    const olat = try shBuf(device, 8 * heads * 512 * 4);
    const o1 = try shBuf(device, 24 * heads * 256 * 6);
    const o8 = try shBuf(device, 24 * heads * 256 * 6);
    const p8_buf = try shBuf(device, 8 * heads * 16 * 514 * 4);
    const p16_buf = try shBuf(device, 8 * heads * 16 * 514 * 4);
    defer deinitAll(&.{ W, qlat, qrope, cache, keys, rows_buf, partial, olat, o1, o8, p8_buf, p16_buf });

    var prng = std.Random.DefaultPrng.init(99);
    const rnd = prng.random();
    for (W.slice(u8, kvb_bytes)) |*b| b.* = rnd.int(u8) & 0x7F;
    const sc: [*]f32 = @ptrCast(@alignCast(W.slice(u8, kvb_bytes + kvb_sb * 4).ptr + kvb_bytes));
    for (0..kvb_sb) |i| sc[i] = 0.002 + 0.0001 * @as(f32, @floatFromInt(i % 7));
    for (qlat.slice(f32, 8 * heads * 512)) |*v| v.* = rnd.floatNorm(f32) * 0.25;
    for (qrope.slice(f32, 8 * heads * 64)) |*v| v.* = rnd.floatNorm(f32) * 0.25;
    for (cache.slice(u16, slot_keys * 576)) |*v| v.* = bf16(rnd.floatNorm(f32) * 0.2);

    // Case 1: short context (<256) and Case 2: straddle-256 (pos = 252..259)
    for ([_]u32{ 100, 252 }) |base_pos| {
        const rs = rows_buf.slice(kn.Row, 8);
        for (0..8) |r| rs[r] = .{ .slot = 0, .pos = base_pos + @as(u32, @intCast(r)), .list = 0, .nkeys = 0 };
        for (0..8) |r| {
            const ma1: kn.MlaArgs = .{ .rows = 1, .heads = heads, .slot_keys = slot_keys, .proj_stride = 0, .q_stride = 0, .pad1 = 1.0, .kvb = 0, .kvb_scale = kvb_bytes };
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            try std.testing.expect(kn.attendDecode(&K.k, e, refAt(qlat, r * heads * 512 * 4), refAt(qrope, r * heads * 64 * 4), refAt(rows_buf, r * @sizeOf(kn.Row)), ref(keys), ref(cache), ma1, ref(partial), ref(olat), base_pos + @as(u32, @intCast(r)), W, refAt(o1, r * heads * 256 * 4), null));
            e.end();
            try submitAndWait(cb);
        }
        const ma8: kn.MlaArgs = .{ .rows = 8, .heads = heads, .slot_keys = slot_keys, .proj_stride = 0, .q_stride = 0, .pad1 = 1.0, .kvb = 0, .kvb_scale = kvb_bytes };
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        try std.testing.expect(kn.attendDecode(&K.k, e, ref(qlat), ref(qrope), ref(rows_buf), ref(keys), ref(cache), ma8, ref(partial), ref(olat), base_pos + 7, W, ref(o8), null));
        e.end();
        try submitAndWait(cb);
        try expectZeroBitDiffs(o1.slice(u32, 8 * heads * 256), o8.slice(u32, 8 * heads * 256));
    }

    // Case 3: 16h decode kernel vs 8h decode kernel on branching tree at pos=280
    const rs = rows_buf.slice(kn.Row, 8);
    const parents = [_]i32{ -1, 0, 1, 0, 3, 1, 4, 2 };
    var depths: [8]u32 = undefined;
    const tree = try g.engine.tr.packAnc(280, &parents, &depths);
    for (0..8) |r| rs[r] = .{ .slot = 0, .pos = 280 + depths[r], .list = 0, .nkeys = 0 };
    const ma_t: kn.MlaArgs = .{ .rows = 8, .heads = heads, .slot_keys = slot_keys, .proj_stride = 0, .q_stride = 0, .pad2 = 16, .kvb = 0, .kvb_scale = kvb_bytes, .tree = tree };
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        e.setPipeline(K.k.attend_flash_decode);
        inline for (.{ qlat, qrope, rows_buf, keys, cache }, 0..) |b, idx| e.setBuffer(b, 0, idx);
        e.setValue(ma_t, 5);
        e.setBuffer(p8_buf, 0, 6);
        e.dispatchGroups(.{ .width = heads / 8, .height = 16, .depth = 8 }, .{ .width = 256 });
        e.setPipeline(K.k.attend_flash_decode_16h);
        inline for (.{ qlat, qrope, rows_buf, keys, cache }, 0..) |b, idx| e.setBuffer(b, 0, idx);
        e.setValue(ma_t, 5);
        e.setBuffer(p16_buf, 0, 6);
        e.dispatchGroups(.{ .width = heads / 16, .height = 16, .depth = 8 }, .{ .width = 256 });
        e.end();
        try submitAndWait(cb);
    }
    try expectZeroBitDiffs(p8_buf.slice(u32, 8 * heads * 16 * 514), p16_buf.slice(u32, 8 * heads * 16 * 514));
}

test "glm_dsa Metal decode: FP8 MoE half-act down R=1 vs R=2,4,8 has 0-bit parity" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var c: g.config.Config = .{};
    var K = try g.layer.Kernels.load(std.testing.allocator, device, &c);
    defer K.deinit();

    const hidden: u32 = 1024;
    const loc: u32 = 512;
    const topk: u32 = 8;
    const slots: u32 = 9;
    const experts: u32 = 16;
    const total_e: u32 = 257; // shared expert sits at index 256 (FP8_SHARED)
    const gw_sz: usize = @as(usize, total_e) * loc * hidden;
    const gs_sz: usize = @as(usize, total_e) * (loc / 128) * (hidden / 128) * 4;
    const gw = try shBuf(device, gw_sz);
    const gs = try shBuf(device, gs_sz);
    const uw = try shBuf(device, gw_sz);
    const us = try shBuf(device, gs_sz);
    const dw = try shBuf(device, gw_sz);
    const ds = try shBuf(device, gs_sz);
    const X = try shBuf(device, 8 * hidden * 4);
    const Xh = try shBuf(device, 8 * hidden * 2);
    const pick = try shBuf(device, 8 * topk * 4);
    const wts = try shBuf(device, 8 * topk * 4);
    const act = try shBuf(device, 8 * slots * loc * 2);
    const z = try shBuf(device, 8 * slots * hidden * 4);
    const groups = try shBuf(device, 257 * 16);
    const members = try shBuf(device, 257 * 16 * 4);
    const wts9 = try shBuf(device, 8 * slots * 4);
    const disp = try shBuf(device, 64);
    const Y1 = try shBuf(device, 8 * hidden * 4);
    const YR = try shBuf(device, 8 * hidden * 4);
    const pack_dummy = try shBuf(device, 64);
    const pick1 = try shBuf(device, topk * 4);
    const wts1 = try shBuf(device, topk * 4);
    defer deinitAll(&.{ gw, gs, uw, us, dw, ds, X, Xh, pick, wts, act, z, groups, members, wts9, disp, Y1, YR, pack_dummy, pick1, wts1 });

    var prng = std.Random.DefaultPrng.init(777);
    const rnd = prng.random();
    const ew = loc * hidden;
    const es = (loc / 128) * (hidden / 128);
    for ([_]usize{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 256 }) |ex| {
        inline for (.{ gw, uw, dw }) |wb| for (wb.slice(u8, gw_sz)[ex * ew ..][0..ew]) |*b| {
            b.* = rnd.int(u8) & 0x7F;
        };
        inline for (.{ gs, us, ds }) |sb| for (sb.slice(f32, gs_sz / 4)[ex * es ..][0..es]) |*s| {
            s.* = 0.002 + 0.0003 * rnd.float(f32);
        };
    }
    for (X.slice(f32, 8 * hidden), Xh.slice(f16, 8 * hidden)) |*a_v, *h_v| {
        const v: f16 = @floatCast(rnd.floatNorm(f32) * 0.25);
        h_v.* = v;
        a_v.* = @floatCast(v);
    }
    const pk_i = pick.slice(i32, 8 * topk);
    const wt_f = wts.slice(f32, 8 * topk);
    for (0..8) |r| for (0..topk) |k| {
        pk_i[r * topk + k] = @intCast((k + (if (k < 4) @as(usize, 0) else r)) % experts);
        wt_f[r * topk + k] = 0.1 + 0.03 * @as(f32, @floatFromInt(k));
    };

    const dummy_pack: [4]u32 = .{ 0, 1, 0, 0 };
    const base_a: kn.Fp8MoeArgs = .{ .rows = 1, .loc = loc, .hidden = hidden, .topk = topk, .slots = slots, .experts = 256, .loc_blocks = loc / 128, .hid_blocks = hidden / 128 };
    const ro1: [9]mtl.Buffer = .{ pick1, wts1, pick1, pick1, pick1, pick1, pick1, pick1, pick1 };
    for (0..8) |r| {
        @memcpy(pick1.slice(i32, topk), pk_i[r * topk ..][0..topk]);
        @memcpy(wts1.slice(f32, topk), wt_f[r * topk ..][0..topk]);
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        kn.fp8MoeDecode(&K.k, e, ro1, refAt(X, r * hidden * 4), refAt(Xh, r * hidden * 2), gw, gs, uw, us, dw, ds, base_a, ref(groups), ref(members), ref(wts9), ref(disp), ref(act), ref(z), refAt(Y1, r * hidden * 4), dummy_pack, ref(pack_dummy), false, null);
        e.end();
        try submitAndWait(cb);
    }
    const ro_all: [9]mtl.Buffer = .{ pick, wts, pick, pick, pick, pick, pick, pick, pick };
    for ([_]u32{ 2, 4, 8 }) |R| {
        var ar = base_a;
        ar.rows = R;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        kn.fp8MoeDecode(&K.k, e, ro_all, ref(X), ref(Xh), gw, gs, uw, us, dw, ds, ar, ref(groups), ref(members), ref(wts9), ref(disp), ref(act), ref(z), ref(YR), dummy_pack, ref(pack_dummy), false, null);
        e.end();
        try submitAndWait(cb);
        try expectZeroBitDiffs(Y1.slice(u32, R * hidden), YR.slice(u32, R * hidden));
    }
}

test "glm_dsa Metal decode: BF16 LM-head argmax R=1 vs R=2..8 has 0-bit parity" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var c: g.config.Config = .{};
    var K = try g.layer.Kernels.load(std.testing.allocator, device, &c);
    defer K.deinit();

    const V: u32 = 1024;
    const H: u32 = 1024;
    const X = try shBuf(device, 8 * H * 4);
    const W = try shBuf(device, V * H * 2);
    const part = try shBuf(device, 8 * ((V + 7) / 8) * 8);
    const out1 = try shBuf(device, 8 * 8);
    const outR = try shBuf(device, 8 * 8);
    defer deinitAll(&.{ X, W, part, out1, outR });

    var prng = std.Random.DefaultPrng.init(5546);
    const rnd = prng.random();
    for (X.slice(f32, 8 * H)) |*v| v.* = rnd.floatNorm(f32) * 0.25;
    for (W.slice(u16, V * H)) |*v| v.* = bf16(rnd.floatNorm(f32) * 0.25);

    const n1 = (V + 15) / 16;
    for (0..8) |r| {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        kn.fast.lmBf16Argmax(&K.k.fast_p, e, refAt(X, r * H * 4), ref(W), .{ V, H, 100, 1 }, ref(part), n1);
        e.barrier();
        kn.fast.lmArgmaxReduce(&K.k.fast_p, e, ref(part), n1, refAt(out1, r * 8), 1);
        e.end();
        try submitAndWait(cb);
    }
    for (2..9) |R_usize| {
        const R: u32 = @intCast(R_usize);
        const nR: u32 = if (R <= 7) (V + 7) / 8 else (V + 15) / 16;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        kn.fast.lmBf16Argmax(&K.k.fast_p, e, ref(X), ref(W), .{ V, H, 100, R }, ref(part), nR);
        e.barrier();
        kn.fast.lmArgmaxReduce(&K.k.fast_p, e, ref(part), nR, ref(outR), R);
        e.end();
        try submitAndWait(cb);
        try expectZeroBitDiffs(out1.slice(u32, R * 2), outR.slice(u32, R * 2));
    }
}

test "glm_dsa Metal decode: DFlash2 4-pass Q8, seq GU, vec32 LM-Q8, and MMA attend parity" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var pipes = try g.dflash2_load.Pipes.load(device);
    defer pipes.deinit();

    const rows: u32 = 8;
    const K_dim: u32 = 1024;
    const N_dim: u32 = 256;
    const nkeys: u32 = 40;
    const Rbuf = try shBuf(device, rows * K_dim * 4);
    const Nw = try shBuf(device, K_dim * 2);
    const X = try shBuf(device, rows * K_dim * 6);
    const W = try shBuf(device, N_dim * K_dim);
    const S = try shBuf(device, N_dim * (K_dim / 64) * 2);
    const meta = try shBuf(device, 64);
    const Ya = try shBuf(device, rows * N_dim * 4);
    const Yb = try shBuf(device, rows * N_dim * 4);
    const Act = try shBuf(device, rows * N_dim * 2);
    const Tv = try shBuf(device, 7 * (N_dim / 32) * 16 * 4);
    const Ti = try shBuf(device, 7 * (N_dim / 32) * 16 * 4);
    const Qbf = try shBuf(device, rows * 8 * 128 * 2);
    const Kbf = try shBuf(device, 64 * 128 * 2);
    const Vbf = try shBuf(device, 64 * 128 * 2);
    const Pm = try shBuf(device, rows * 8 * 2 * 4);
    const Pl = try shBuf(device, rows * 8 * 2 * 4);
    const Po = try shBuf(device, rows * 8 * 2 * 128 * 4);
    const Ao = try shBuf(device, rows * 8 * 128 * 2);
    defer deinitAll(&.{ Rbuf, Nw, X, W, S, meta, Ya, Yb, Act, Tv, Ti, Qbf, Kbf, Vbf, Pm, Pl, Po, Ao });

    var prng = std.Random.DefaultPrng.init(8080);
    const rnd = prng.random();
    for (Rbuf.slice(f32, rows * K_dim)) |*v| v.* = rnd.floatNorm(f32) * 0.5;
    for (Nw.slice(u16, K_dim)) |*v| v.* = bf16(0.5 + 0.5 * rnd.float(f32));
    for (W.slice(u8, N_dim * K_dim)) |*b| b.* = @bitCast(@as(i8, @intCast(rnd.intRangeAtMost(i32, -120, 120))));
    for (S.slice(f16, N_dim * (K_dim / 64))) |*s| s.* = @floatCast(0.01 + 0.01 * rnd.float(f32));
    for (Qbf.slice(u16, rows * 8 * 128)) |*v| v.* = bf16(rnd.floatNorm(f32) * 0.25);
    for (Kbf.slice(u16, 64 * 128)) |*v| v.* = bf16(rnd.floatNorm(f32) * 0.25);
    for (Vbf.slice(u16, 64 * 128)) |*v| v.* = bf16(rnd.floatNorm(f32) * 0.25);
    meta.slice(u32, 4)[0] = 2;

    const NormArgs = extern struct { rows: u32, width: u32, add: u32, eps: f32 };
    const GemvArgs = extern struct { rows: u32, K: u32, N: u32, out_stride: u32, in_bf16: u32, pack_rank: u32, pack_tp: u32, pack_slot_u2: u32 };
    const LmArgs = extern struct { vocab_loc: u32, K: u32, vocab_lo: u32, rows: u32, n_tgs: u32, p0: u32 = 0, p1: u32 = 0, p2: u32 = 0 };
    const AttArgs = extern struct { rows: u32, heads: u32, kv_heads: u32, gqa: u32, lo: u32, hi: u32, ring: u32, n_splits: u32, scale: f32, dyn_meta: u32 = 0, window: u32 = 0, sl_from: u32 = 0, split_sz: u32 = 32, p0: u32 = 0, p1: u32 = 0, p2: u32 = 0 };
    const xh_off: usize = rows * K_dim * 4;
    const aa: AttArgs = .{ .rows = rows, .heads = 8, .kv_heads = 1, .gqa = 8, .lo = 3, .hi = 3 + nkeys, .ring = 64, .n_splits = 2, .scale = 1.0 / @sqrt(128.0) };
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        e.setPipeline(pipes.norm);
        inline for (.{ Rbuf, Rbuf, Nw }, 0..) |b, i| e.setBuffer(b, 0, i);
        e.setValue(NormArgs{ .rows = rows, .width = K_dim, .add = 0, .eps = 1e-5 }, 3);
        e.setBuffer(X, 0, 4);
        e.dispatchGroups(.{ .width = rows }, .{ .width = 256 });
        e.barrier();
        // 1. 4-pass 128t zero-barrier q8_gemv_q2_xh vs q8_gemv_n: 0-bit exact!
        e.setPipeline(pipes.q8_gemv);
        inline for (.{ X, W, S }, 0..) |b, i| e.setBuffer(b, 0, i);
        e.setValue(GemvArgs{ .rows = rows, .K = K_dim, .N = N_dim, .out_stride = N_dim, .in_bf16 = 0, .pack_rank = 0, .pack_tp = 1, .pack_slot_u2 = 0 }, 3);
        inline for (.{ Ya, Ya, meta }, 4..) |b, i| e.setBuffer(b, 0, i);
        e.dispatchGroups(.{ .width = N_dim / 16 }, .{ .width = 256 });
        e.setPipeline(pipes.q8_gemv_q2_xh);
        e.setBuffer(X, xh_off, 0);
        inline for (.{ W, S }, 1..) |b, i| e.setBuffer(b, 0, i);
        e.setValue(GemvArgs{ .rows = rows, .K = K_dim, .N = N_dim, .out_stride = N_dim, .in_bf16 = 2, .pack_rank = 0, .pack_tp = 1, .pack_slot_u2 = 0 }, 3);
        inline for (.{ Yb, Yb }, 4..) |b, i| e.setBuffer(b, 0, i);
        e.dispatchGroups(.{ .width = N_dim / 16 }, .{ .width = 128 });
        // 2. Sequential gate-then-up q8_gu_silu_n (W as both gate and up).
        e.setPipeline(pipes.q8_gu_silu);
        e.setBuffer(X, xh_off, 0);
        inline for (.{ W, S, W, S }, 1..) |b, i| e.setBuffer(b, 0, i);
        e.setValue(GemvArgs{ .rows = rows, .K = K_dim, .N = N_dim, .out_stride = N_dim, .in_bf16 = 2, .pack_rank = 0, .pack_tp = 1, .pack_slot_u2 = 0 }, 5);
        e.setBuffer(Act, 0, 6);
        e.dispatchGroups(.{ .width = N_dim / 8 }, .{ .width = 256 });
        // 3. Vector LM-Q8 vec32_256 reading companion Xh rows 1..7.
        e.setPipeline(pipes.lm_q8_topk);
        e.setBuffer(X, xh_off + K_dim * 2, 0);
        inline for (.{ W, S }, 1..) |b, i| e.setBuffer(b, 0, i);
        e.setValue(LmArgs{ .vocab_loc = N_dim, .K = K_dim, .vocab_lo = 10, .rows = 7, .n_tgs = N_dim / 32 }, 3);
        inline for (.{ Tv, Ti }, 4..) |b, i| e.setBuffer(b, 0, i);
        e.dispatchGroups(.{ .width = N_dim / 32 }, .{ .width = 256 });
        // 4. Hardware BF16 MMA df2_attend_split + df2_attend_merge.
        e.setPipeline(pipes.attend);
        inline for (.{ Qbf, Kbf, Vbf }, 0..) |b, i| e.setBuffer(b, 0, i);
        e.setValue(aa, 3);
        inline for (.{ Pm, Pl, Po, meta }, 4..) |b, i| e.setBuffer(b, 0, i);
        e.dispatchGroups(.{ .width = 1, .height = 1, .depth = 2 }, .{ .width = 256 });
        e.barrier();
        e.setPipeline(pipes.merge);
        inline for (.{ Pm, Pl, Po }, 0..) |b, i| e.setBuffer(b, 0, i);
        e.setValue(aa, 3);
        inline for (.{ Ao, meta }, 4..) |b, i| e.setBuffer(b, 0, i);
        e.dispatchGroups(.{ .width = 8, .height = rows }, .{ .width = 32 });
        e.end();
        try submitAndWait(cb);
    }
    try expectZeroBitDiffs(Ya.slice(u32, rows * N_dim), Yb.slice(u32, rows * N_dim));
    const ya_f = Ya.slice(f32, rows * N_dim);
    const act_h = Act.slice(f16, rows * N_dim);
    for (0..rows * N_dim) |idx| {
        const g0 = ya_f[idx];
        const s0: f32 = 1.0 / (1.0 + @exp(-g0));
        const v_bf = bf16rne(bf16rne(g0 * s0) * bf16rne(g0));
        const exp_h: f16 = @floatCast(std.math.clamp(v_bf * 0.03125, -65504.0, 65504.0));
        try std.testing.expect(@abs(@as(f32, act_h[idx]) - @as(f32, exp_h)) <= 1e-2 + 1e-3 * @abs(@as(f32, exp_h)));
    }
    const tv_f = Tv.slice(f32, 7 * (N_dim / 32) * 16);
    const ti_u = Ti.slice(u32, 7 * (N_dim / 32) * 16);
    for (0..7) |r| {
        var best_v: f32 = -std.math.inf(f32);
        var best_i: u32 = 0;
        for (0..N_dim) |c| if (ya_f[(r + 1) * N_dim + c] > best_v) {
            best_v = ya_f[(r + 1) * N_dim + c];
            best_i = @intCast(10 + c);
        };
        var gpu_v: f32 = -std.math.inf(f32);
        var gpu_i: u32 = 0;
        for (0..(N_dim / 32) * 16) |k| if (tv_f[r * (N_dim / 32) * 16 + k] > gpu_v) {
            gpu_v = tv_f[r * (N_dim / 32) * 16 + k];
            gpu_i = ti_u[r * (N_dim / 32) * 16 + k];
        };
        try std.testing.expectEqual(best_i, gpu_i);
        try std.testing.expectEqual(@as(u32, @bitCast(best_v)), @as(u32, @bitCast(gpu_v)));
    }
    // 5. Verify dyn_meta (rows | 0x100, meta[0]=2) in df2_q8_gemv_n.
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        e.setPipeline(pipes.q8_gemv);
        inline for (.{ X, W, S }, 0..) |b, i| e.setBuffer(b, 0, i);
        e.setValue(GemvArgs{ .rows = rows | 0x100, .K = K_dim, .N = N_dim, .out_stride = N_dim, .in_bf16 = 0, .pack_rank = 0, .pack_tp = 1, .pack_slot_u2 = 0 }, 3);
        inline for (.{ Yb, Yb, meta }, 4..) |b, i| e.setBuffer(b, 0, i);
        e.dispatchGroups(.{ .width = N_dim / 16 }, .{ .width = 256 });
        e.end();
        try submitAndWait(cb);
    }
    try expectZeroBitDiffs(Ya.slice(u32, 2 * N_dim), Yb.slice(u32, 2 * N_dim));
    for (Yb.slice(u32, rows * N_dim)[2 * N_dim ..]) |v| try std.testing.expectEqual(@as(u32, 0), v);
    const q_u = Qbf.slice(u16, rows * 8 * 128);
    const k_u = Kbf.slice(u16, 64 * 128);
    const v_u = Vbf.slice(u16, 64 * 128);
    const ao_h = Ao.slice(f16, rows * 8 * 128);
    for (0..rows) |r| {
        var sc: [40]f32 = undefined;
        var mx: f32 = -std.math.inf(f32);
        for (0..nkeys) |j| {
            var dot_v: f32 = 0;
            const sl = (3 + j) % 64;
            for (0..128) |d| dot_v += @as(f32, @bitCast(@as(u32, q_u[(r * 8) * 128 + d]) << 16)) * @as(f32, @bitCast(@as(u32, k_u[sl * 128 + d]) << 16));
            sc[j] = dot_v * aa.scale;
            mx = @max(mx, sc[j]);
        }
        var sum_e: f32 = 0;
        for (0..nkeys) |j| {
            sc[j] = @exp(sc[j] - mx);
            sum_e += sc[j];
        }
        var ref_d0: f32 = 0;
        for (0..nkeys) |j| ref_d0 += (sc[j] / sum_e) * @as(f32, @bitCast(@as(u32, v_u[((3 + j) % 64) * 128]) << 16));
        try std.testing.expect(@abs(@as(f32, ao_h[(r * 8) * 128]) * 32.0 - ref_d0) < 3e-3);
    }
}

comptime {
    _ = @import("glm_dsa_sp_prefill_parity_test.zig");
}
