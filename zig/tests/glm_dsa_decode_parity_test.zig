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
