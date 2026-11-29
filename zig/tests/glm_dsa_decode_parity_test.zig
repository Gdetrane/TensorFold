//! GLM-5.3 Metal decode 0-bit parity regression tests: R=1 vs R=2..8, straddle-256, trees, FP8 GEMV, and router.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const g = tf.glm_dsa;
const kn = g.kernels;

fn bf16(f: f32) u16 {
    return @truncate(@as(u32, @bitCast(f)) >> 16);
}

fn ref(b: mtl.Buffer) kn.Ref {
    return .{ .buf = b };
}

fn refAt(b: mtl.Buffer, off: usize) kn.Ref {
    return .{ .buf = b, .off = off };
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
    const W = try device.buffer(w_sz + s_sz + 256, mtl.ResourceOptions.shared);
    defer W.deinit();
    const Xh = try device.buffer(8 * ins * 2, mtl.ResourceOptions.shared);
    defer Xh.deinit();
    const Y1 = try device.buffer(8 * outs * 4, mtl.ResourceOptions.shared);
    defer Y1.deinit();
    const YR = try device.buffer(8 * outs * 4, mtl.ResourceOptions.shared);
    defer YR.deinit();
    const slot_u2: u32 = 8 * (outs / 4);
    const P1 = try device.buffer(4 * @as(usize, slot_u2) * 8, mtl.ResourceOptions.shared);
    defer P1.deinit();
    const PR = try device.buffer(4 * @as(usize, slot_u2) * 8, mtl.ResourceOptions.shared);
    defer PR.deinit();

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
    const g0: u32 = 128 / 4;
    const g1: u32 = 64 / 4;
    const g2: u32 = 64 / 4;
    const m3_1: kn.fast.Fp8Mat3Args = .{
        .o0 = 128,
        .o1 = 64,
        .o2 = 64,
        .ins = ins,
        .rows = 1,
        .x_stride = ins,
        .y_stride = outs,
        .sb_cols = ins / 128,
        .yc0 = 0,
        .yc1 = 128,
        .yc2 = 192,
        .g0 = g0,
        .g1 = g1,
        .g2 = g2,
        .w0 = 0,
        .s0 = w_sz,
        .w1 = 128 * ins,
        .s1 = w_sz,
        .w2 = 192 * ins,
        .s2 = w_sz,
    };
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
    const X = try device.buffer(8 * hid * 4, mtl.ResourceOptions.shared);
    defer X.deinit();
    const W = try device.buffer(exp * hid * 2, mtl.ResourceOptions.shared);
    defer W.deinit();
    const L1 = try device.buffer(8 * exp * 4, mtl.ResourceOptions.shared);
    defer L1.deinit();
    const LR = try device.buffer(8 * exp * 4, mtl.ResourceOptions.shared);
    defer LR.deinit();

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
    const W = try device.buffer(kvb_bytes + kvb_sb * 4 + 256, mtl.ResourceOptions.shared);
    defer W.deinit();
    const qlat = try device.buffer(8 * heads * 512 * 4, mtl.ResourceOptions.shared);
    defer qlat.deinit();
    const qrope = try device.buffer(8 * heads * 64 * 4, mtl.ResourceOptions.shared);
    defer qrope.deinit();
    const cache = try device.buffer(slot_keys * 576 * 2, mtl.ResourceOptions.shared);
    defer cache.deinit();
    const keys = try device.buffer(8 * 2048 * 4, mtl.ResourceOptions.shared);
    defer keys.deinit();
    const rows_buf = try device.buffer(8 * @sizeOf(kn.Row), mtl.ResourceOptions.shared);
    defer rows_buf.deinit();
    const partial = try device.buffer(8 * heads * 16 * 514 * 4, mtl.ResourceOptions.shared);
    defer partial.deinit();
    const olat = try device.buffer(8 * heads * 512 * 4, mtl.ResourceOptions.shared);
    defer olat.deinit();
    const o1 = try device.buffer(24 * heads * 256 * 6, mtl.ResourceOptions.shared);
    defer o1.deinit();
    const o8 = try device.buffer(24 * heads * 256 * 6, mtl.ResourceOptions.shared);
    defer o8.deinit();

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
            const fused = kn.attendDecode(&K.k, e, refAt(qlat, r * heads * 512 * 4), refAt(qrope, r * heads * 64 * 4), refAt(rows_buf, r * @sizeOf(kn.Row)), ref(keys), ref(cache), ma1, ref(partial), ref(olat), base_pos + @as(u32, @intCast(r)), W, refAt(o1, r * heads * 256 * 4), null);
            try std.testing.expect(fused);
            e.end();
            try submitAndWait(cb);
        }
        const ma8: kn.MlaArgs = .{ .rows = 8, .heads = heads, .slot_keys = slot_keys, .proj_stride = 0, .q_stride = 0, .pad1 = 1.0, .kvb = 0, .kvb_scale = kvb_bytes };
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        const fused = kn.attendDecode(&K.k, e, ref(qlat), ref(qrope), ref(rows_buf), ref(keys), ref(cache), ma8, ref(partial), ref(olat), base_pos + 7, W, ref(o8), null);
        try std.testing.expect(fused);
        e.end();
        try submitAndWait(cb);
        try expectZeroBitDiffs(o1.slice(u32, 8 * heads * 256), o8.slice(u32, 8 * heads * 256));
    }

    // Case 3: 16h decode kernel vs 8h decode kernel on pos=256..263 and branching tree at pos=280
    const rs = rows_buf.slice(kn.Row, 8);
    const parents = [_]i32{ -1, 0, 1, 0, 3, 1, 4, 2 };
    var depths: [8]u32 = undefined;
    const tree = try g.engine.tr.packAnc(280, &parents, &depths);
    for (0..8) |r| rs[r] = .{ .slot = 0, .pos = 280 + depths[r], .list = 0, .nkeys = 0 };
    const p8_buf = try device.buffer(8 * heads * 16 * 514 * 4, mtl.ResourceOptions.shared);
    defer p8_buf.deinit();
    const p16_buf = try device.buffer(8 * heads * 16 * 514 * 4, mtl.ResourceOptions.shared);
    defer p16_buf.deinit();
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
    const gw = try device.buffer(gw_sz, mtl.ResourceOptions.shared);
    defer gw.deinit();
    const gs = try device.buffer(gs_sz, mtl.ResourceOptions.shared);
    defer gs.deinit();
    const uw = try device.buffer(gw_sz, mtl.ResourceOptions.shared);
    defer uw.deinit();
    const us = try device.buffer(gs_sz, mtl.ResourceOptions.shared);
    defer us.deinit();
    const dw = try device.buffer(gw_sz, mtl.ResourceOptions.shared);
    defer dw.deinit();
    const ds = try device.buffer(gs_sz, mtl.ResourceOptions.shared);
    defer ds.deinit();
    const X = try device.buffer(8 * hidden * 4, mtl.ResourceOptions.shared);
    defer X.deinit();
    const Xh = try device.buffer(8 * hidden * 2, mtl.ResourceOptions.shared);
    defer Xh.deinit();
    const pick = try device.buffer(8 * topk * 4, mtl.ResourceOptions.shared);
    defer pick.deinit();
    const wts = try device.buffer(8 * topk * 4, mtl.ResourceOptions.shared);
    defer wts.deinit();
    const act = try device.buffer(8 * slots * loc * 2, mtl.ResourceOptions.shared);
    defer act.deinit();
    const z = try device.buffer(8 * slots * hidden * 4, mtl.ResourceOptions.shared);
    defer z.deinit();
    const groups = try device.buffer(257 * 16, mtl.ResourceOptions.shared);
    defer groups.deinit();
    const members = try device.buffer(257 * 16 * 4, mtl.ResourceOptions.shared);
    defer members.deinit();
    const wts9 = try device.buffer(8 * slots * 4, mtl.ResourceOptions.shared);
    defer wts9.deinit();
    const disp = try device.buffer(64, mtl.ResourceOptions.shared);
    defer disp.deinit();
    const Y1 = try device.buffer(8 * hidden * 4, mtl.ResourceOptions.shared);
    defer Y1.deinit();
    const YR = try device.buffer(8 * hidden * 4, mtl.ResourceOptions.shared);
    defer YR.deinit();
    const pack_dummy = try device.buffer(64, mtl.ResourceOptions.shared);
    defer pack_dummy.deinit();

    var prng = std.Random.DefaultPrng.init(777);
    const rnd = prng.random();
    const active_e = [_]usize{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 256 };
    const ew = loc * hidden;
    const es = (loc / 128) * (hidden / 128);
    for (active_e) |ex| {
        for (gw.slice(u8, gw_sz)[ex * ew ..][0..ew]) |*b| b.* = rnd.int(u8) & 0x7F;
        for (uw.slice(u8, gw_sz)[ex * ew ..][0..ew]) |*b| b.* = rnd.int(u8) & 0x7F;
        for (dw.slice(u8, gw_sz)[ex * ew ..][0..ew]) |*b| b.* = rnd.int(u8) & 0x7F;
        for (gs.slice(f32, gs_sz / 4)[ex * es ..][0..es]) |*s| s.* = 0.002 + 0.0003 * rnd.float(f32);
        for (us.slice(f32, gs_sz / 4)[ex * es ..][0..es]) |*s| s.* = 0.002 + 0.0003 * rnd.float(f32);
        for (ds.slice(f32, gs_sz / 4)[ex * es ..][0..es]) |*s| s.* = 0.002 + 0.0003 * rnd.float(f32);
    }
    const xf = X.slice(f32, 8 * hidden);
    const xhf = Xh.slice(f16, 8 * hidden);
    for (xf, xhf) |*a_v, *h_v| {
        const v: f16 = @floatCast(rnd.floatNorm(f32) * 0.25);
        h_v.* = v;
        a_v.* = @floatCast(v);
    }
    const pk_i = pick.slice(i32, 8 * topk);
    const wt_f = wts.slice(f32, 8 * topk);
    for (0..8) |r| for (0..topk) |k| {
        // Mix shared experts (cnt > 1) and unique experts (cnt == 1) across rows.
        pk_i[r * topk + k] = @intCast((k + (if (k < 4) @as(usize, 0) else r)) % experts);
        wt_f[r * topk + k] = 0.1 + 0.03 * @as(f32, @floatFromInt(k));
    };

    const dummy_pack: [4]u32 = .{ 0, 1, 0, 0 };
    const base_a: kn.Fp8MoeArgs = .{ .rows = 1, .loc = loc, .hidden = hidden, .topk = topk, .slots = slots, .experts = 256, .loc_blocks = loc / 128, .hid_blocks = hidden / 128 };
    for (0..8) |r| {
        const pick1 = try device.buffer(topk * 4, mtl.ResourceOptions.shared);
        defer pick1.deinit();
        const wts1 = try device.buffer(topk * 4, mtl.ResourceOptions.shared);
        defer wts1.deinit();
        @memcpy(pick1.slice(i32, topk), pk_i[r * topk ..][0..topk]);
        @memcpy(wts1.slice(f32, topk), wt_f[r * topk ..][0..topk]);
        const ro: [9]mtl.Buffer = .{ pick1, wts1, pick1, pick1, pick1, pick1, pick1, pick1, pick1 };
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        kn.fp8MoeDecode(&K.k, e, ro, refAt(X, r * hidden * 4), refAt(Xh, r * hidden * 2), gw, gs, uw, us, dw, ds, base_a, ref(groups), ref(members), ref(wts9), ref(disp), ref(act), ref(z), refAt(Y1, r * hidden * 4), dummy_pack, ref(pack_dummy), false, null);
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
    const X = try device.buffer(8 * H * 4, mtl.ResourceOptions.shared);
    defer X.deinit();
    const W = try device.buffer(V * H * 2, mtl.ResourceOptions.shared);
    defer W.deinit();
    const part = try device.buffer(8 * ((V + 7) / 8) * 8, mtl.ResourceOptions.shared);
    defer part.deinit();
    const out1 = try device.buffer(8 * 8, mtl.ResourceOptions.shared);
    defer out1.deinit();
    const outR = try device.buffer(8 * 8, mtl.ResourceOptions.shared);
    defer outR.deinit();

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
    const nR = (V + 7) / 8;
    for (2..9) |R_usize| {
        const R: u32 = @intCast(R_usize);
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

test "glm_dsa Metal decode: DFlash2 hoisted Q8, pre-Xh norm, and dyn-meta kept have 0-bit parity" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var pipes = try g.dflash2_load.Pipes.load(device);
    defer pipes.deinit();

    const rows: u32 = 8;
    const K_dim: u32 = 1024;
    const N_dim: u32 = 256;
    const Rbuf = try device.buffer(rows * K_dim * 4, mtl.ResourceOptions.shared);
    defer Rbuf.deinit();
    const Nw = try device.buffer(K_dim * 2, mtl.ResourceOptions.shared);
    defer Nw.deinit();
    const X = try device.buffer(rows * K_dim * 6, mtl.ResourceOptions.shared);
    defer X.deinit();
    const W = try device.buffer(N_dim * K_dim, mtl.ResourceOptions.shared);
    defer W.deinit();
    const S = try device.buffer(N_dim * (K_dim / 64) * 2, mtl.ResourceOptions.shared);
    defer S.deinit();
    const meta = try device.buffer(64, mtl.ResourceOptions.shared);
    defer meta.deinit();
    const Ya = try device.buffer(rows * N_dim * 4, mtl.ResourceOptions.shared);
    defer Ya.deinit();
    const Yb = try device.buffer(rows * N_dim * 4, mtl.ResourceOptions.shared);
    defer Yb.deinit();

    var prng = std.Random.DefaultPrng.init(8080);
    const rnd = prng.random();
    for (Rbuf.slice(f32, rows * K_dim)) |*v| v.* = rnd.floatNorm(f32) * 0.5;
    for (Nw.slice(u16, K_dim)) |*v| v.* = bf16(0.5 + 0.5 * rnd.float(f32));
    for (W.slice(u8, N_dim * K_dim)) |*b| b.* = @bitCast(@as(i8, @intCast(rnd.intRangeAtMost(i32, -120, 120))));
    for (S.slice(f16, N_dim * (K_dim / 64))) |*s| s.* = @floatCast(0.01 + 0.01 * rnd.float(f32));
    meta.slice(u32, 4)[0] = 2;

    const NormArgs = extern struct { rows: u32, width: u32, add: u32, eps: f32 };
    const GemvArgs = extern struct { rows: u32, K: u32, N: u32, out_stride: u32, in_bf16: u32, pack_rank: u32, pack_tp: u32, pack_slot_u2: u32 };
    const xh_off: usize = rows * K_dim * 4;
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        // 1. df2_rms_norm writes both f32 out4 and pre-scaled companion half4 Xh.
        e.setPipeline(pipes.norm);
        inline for (.{ Rbuf, Rbuf, Nw }, 0..) |b, i| e.setBuffer(b, 0, i);
        e.setValue(NormArgs{ .rows = rows, .width = K_dim, .add = 0, .eps = 1e-5 }, 3);
        e.setBuffer(X, 0, 4);
        e.dispatchGroups(.{ .width = rows }, .{ .width = 256 });
        e.barrier();
        // 2. Compare df2_q8_gemv_n (f32 X) vs df2_q8_gemv_q2_xh (pre-scaled companion Xh): 0-bit exact!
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
        e.dispatchGroups(.{ .width = N_dim / 16 }, .{ .width = 256 });
        e.end();
        try submitAndWait(cb);
    }
    try expectZeroBitDiffs(Ya.slice(u32, rows * N_dim), Yb.slice(u32, rows * N_dim));

    // 3. Verify dyn_meta (rows | 0x100, meta[0]=2) in df2_q8_gemv_n and df2_q8_gemv_q1 matches full rows 0..1!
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
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        e.setPipeline(pipes.q8_gemv_q1);
        inline for (.{ X, W, S }, 0..) |b, i| e.setBuffer(b, 0, i);
        e.setValue(GemvArgs{ .rows = rows, .K = K_dim, .N = N_dim, .out_stride = N_dim, .in_bf16 = 0, .pack_rank = 0, .pack_tp = 1, .pack_slot_u2 = 0 }, 3);
        inline for (.{ Ya, meta }, 4..) |b, i| e.setBuffer(b, 0, i);
        e.dispatchGroups(.{ .width = N_dim / 2 }, .{ .width = 256 });
        e.barrier();
        e.setPipeline(pipes.q8_gemv_q1);
        inline for (.{ X, W, S }, 0..) |b, i| e.setBuffer(b, 0, i);
        e.setValue(GemvArgs{ .rows = rows | 0x100, .K = K_dim, .N = N_dim, .out_stride = N_dim, .in_bf16 = 0, .pack_rank = 0, .pack_tp = 1, .pack_slot_u2 = 0 }, 3);
        inline for (.{ Yb, meta }, 4..) |b, i| e.setBuffer(b, 0, i);
        e.dispatchGroups(.{ .width = N_dim / 2 }, .{ .width = 256 });
        e.end();
        try submitAndWait(cb);
    }
    try expectZeroBitDiffs(Ya.slice(u32, 2 * N_dim), Yb.slice(u32, 2 * N_dim));
}
