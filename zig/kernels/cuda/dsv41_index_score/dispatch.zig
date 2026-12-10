// Exercise the public prefill hook, exact driver ABI and rank word on the local CUDA stream.
const std = @import("std");
const cuda = @import("cuda");
const ds = @import("ds");
const idx = ds.tri_index;
const Buffer = cuda.DeviceBuffer;
const expect = std.testing.expectEqual;

pub fn main(init: std.process.Init) !void {
    const r8 = std.mem.eql(u8, std.mem.span(std.c.getenv("TF_DS_INDEX_SCORE_R8") orelse "0"), "1");
    const path = (if (r8) std.c.getenv("TF_DS_INDEX_SCORE_R8_FATBIN") else std.c.getenv("TF_DS_INDEX_SCORE_FATBIN")) orelse return error.MissingTestFatbin;
    const image = try std.Io.Dir.cwd().readFileAllocOptions(init.io, std.mem.span(path), init.gpa, .limited(1 << 26), .@"16", null);
    defer init.gpa.free(image);
    var d = try cuda.Driver.open();
    defer d.close();
    var ctx = try cuda.Context.init(&d, 0);
    defer ctx.deinit();
    var stream = try cuda.Stream.init(&d, true);
    defer stream.deinit();
    var module = try idx.NativeScore.load(&d, image, .{ .legacy = !r8, .r8 = r8 });
    defer module.module.unload();

    // Plain prompt rows and an existing sparse MLA tag both survive opt-out byte-for-byte.
    for ([_]u64{ 16, 0xa151000000000022 }) |old| {
        try expect(old, try idx.NativeScore.promptAgreement(old, null));
        const active = try idx.NativeScore.promptAgreement(old, module);
        try idx.NativeScore.checkAgreement(active, active);
        try std.testing.expectError(error.IndexScoreConfigMismatch, idx.NativeScore.checkAgreement(old, active));
        var different = module;
        different.flags.r8 = !module.flags.r8;
        try std.testing.expectError(error.IndexScoreConfigMismatch, idx.NativeScore.checkAgreement(active, try idx.NativeScore.promptAgreement(old, different)));
        different.flags.r8 = module.flags.r8;
        if (r8) {
            different.flags.legacy = !module.flags.legacy;
            try std.testing.expectError(error.IndexScoreConfigMismatch, idx.NativeScore.checkAgreement(active, try idx.NativeScore.promptAgreement(old, different)));
            different.flags.legacy = module.flags.legacy;
        } else {
            const tagged = std.hash.Wyhash.hash(old, std.mem.asBytes(&module.digest)) | (@as(u64, 1) << 63) | 1;
            try expect(tagged & ~@as(u64, 4), active);
        }
        different.digest ^= 1;
        try std.testing.expectError(error.IndexScoreConfigMismatch, idx.NativeScore.checkAgreement(active, try idx.NativeScore.promptAgreement(old, different)));
        try std.testing.expectError(error.IndexScoreConfigMismatch, idx.NativeScore.checkAgreement(active, try idx.NativeScore.promptAgreement(old + 2, module)));
        const failed = try idx.NativeScore.promptAgreement(old, error.FileNotFound);
        try std.testing.expectError(error.IndexScoreLoadFailed, idx.NativeScore.checkAgreement(active, failed));
        try std.testing.expectError(error.IndexScoreLoadFailed, idx.NativeScore.checkAgreement(failed, old));
    }
    const rows = 131;
    const n = 1025;
    const nt = (n + 63) / 64;
    var q = try Buffer.alloc(&d, rows * 32 * 128 * 2);
    defer q.free();
    try q.fill32(0x3f803f80, stream.handle);
    var w = try Buffer.alloc(&d, rows * 32 * 2);
    defer w.free();
    try w.fill32(0x3f803f80, stream.handle);
    var codes = try Buffer.alloc(&d, n * 64);
    defer codes.free();
    try codes.fill8(0x22, stream.handle);
    var scales = try Buffer.alloc(&d, n * 4);
    defer scales.free();
    try scales.fill8(127, stream.handle);
    var visible: [rows]i64 = undefined;
    for (&visible, 0..) |*x, r| x.* = @intCast(10 * r);
    var vis = try Buffer.fromHost(&d, std.mem.asBytes(&visible));
    defer vis.free();
    var out = try Buffer.alloc(&d, rows * n * 8);
    defer out.free();
    var tm = try Buffer.alloc(&d, rows * nt * 8);
    defer tm.free();

    var log: ds.tri.Log = .{ .gpa = init.gpa };
    defer log.deinit();
    const t: ds.tri.Tri = .{ .stream = stream, .log = &log, .pdl = false };
    const k: idx.IndexK = .{ .fp4 = .{ .codes = codes.ptr, .scales = scales.ptr } };
    const Case = struct { rows: usize = 64, off: bool = false, bf16: bool = false, ih: usize = 32, id: usize = 128, q_offset: usize = 0, w_offset: usize = 0, codes_offset: usize = 0, scales_offset: usize = 0 };
    const fallbacks = [_]Case{
        .{ .rows = 1 },          .{ .rows = 2 },    .{ .rows = 4 }, .{ .rows = 8 }, .{ .rows = 16 },    .{ .rows = 17 },    .{ .rows = 63 },
        .{ .off = true },        .{ .bf16 = true }, .{ .ih = 16 },  .{ .id = 64 },  .{ .q_offset = 2 }, .{ .w_offset = 2 }, .{ .codes_offset = 1 },
        .{ .scales_offset = 1 },
    };
    for (fallbacks, 0..) |case, i| {
        const cache: idx.IndexK = if (case.bf16) .{ .bf16 = 0 } else .{ .fp4 = .{ .codes = codes.ptr + case.codes_offset, .scales = scales.ptr + case.scales_offset } };
        try idx.prefillKeys(t, if (case.off) null else &module, q.ptr + case.q_offset, cache, w.ptr + case.w_offset, vis.ptr, n, out.ptr, null, case.rows, case.ih, case.id);
        try expect(i + 1, log.items.items.len);
        try std.testing.expectEqualStrings(if (case.rows <= 16) "_index_score" else "_index_score_rows", log.items.items[i].name);
    }
    // Existing FP32 prompt, and the rowwise/based path used for small decode rounds.
    try idx.indexScore(t, q.ptr, k, w.ptr, vis.ptr, n, out.ptr, null, false, null, false, rows, 32, 128);
    try idx.indexScore(t, q.ptr, k, w.ptr, vis.ptr, n, out.ptr, vis.ptr, true, null, true, 4, 32, 128);
    try std.testing.expectEqualStrings("_index_score_rows", log.items.items[fallbacks.len].name);
    try std.testing.expectEqualStrings("_index_score", log.items.items[fallbacks.len + 1].name);

    for ([_]bool{ false, true }) |with_max| {
        try out.fill8(0xa5, stream.handle);
        try tm.fill8(0xa5, stream.handle);
        // The two views of a real balanced plan (64 + 67) run consecutively on
        // this GPU. Both start row indices at zero and keep the 64-key tmax stride.
        const split = ds.prompt.indexSplitPlan(rows, n, rows, 512, 1 << 24, 65536, true, true).?;
        for ([_][2]usize{ .{ 0, split.h0 }, .{ split.h0, rows } }) |range| {
            const start = range[0];
            try idx.prefillKeys(t, &module, q.ptr + start * 32 * 128 * 2, k, w.ptr + start * 32 * 2, vis.ptr + start * 8, n, out.ptr + start * n * 8, if (with_max) tm.ptr + start * nt * 8 else null, range[1] - start, 32, 128);
        }
        try stream.synchronize();
        try expect(fallbacks.len + 2, log.items.items.len);
        var keys: [rows][n]i64 = undefined;
        var maxima: [rows][nt]i64 = undefined;
        try out.download(0, std.mem.asBytes(&keys));
        try tm.download(0, std.mem.asBytes(&maxima));
        for (0..rows) |r| {
            for (0..n) |c| {
                const hi: u64 = if (c < visible[r]) 0x45800000 else 0x807fffff; // 32*128, or masked -inf
                try expect(@as(i64, @bitCast((hi << 32) | (0xffffffff - c))), keys[r][c]);
            }
            for (0..nt) |b| try expect(if (with_max) keys[r][b * 64] else @as(i64, @bitCast(@as(u64, 0xa5a5a5a5a5a5a5a5))), maxima[r][b]);
        }
    }
    std.debug.print("{d} AOT fallbacks, {d} native keys, {d} maxima, digest agreement passed\n", .{ fallbacks.len + 2, 2 * rows * n, rows * nt });
}
