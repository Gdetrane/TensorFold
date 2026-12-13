// Exercise the real Zig loader, parameter packing and launches on an isolated GPU.
// Run both the original and the combined image with the toggle off, then switch it on.
const std = @import("std");
const cuda = @import("cuda");
const ds = @import("ds");
const pf = ds.exl3_prefill;
const Buffer = cuda.DeviceBuffer;
const K = 4096;
const N = 1024;
const max_rows = 384;
const pitch = max_rows * (K + 4);
const guard = 256;

fn checkGuard(bytes: []const u8) !void {
    for (bytes) |b| if (b != 0xa5) return error.GuardOverwritten;
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const argv = try init.minimal.args.toSlice(arena);
    if (argv.len < 2 or argv.len > 3) return error.ExpectedFatbinAndOptionalRowCount;
    const image = try std.Io.Dir.cwd().readFileAllocOptions(init.io, argv[1], arena, .limited(1 << 26), .@"16", null);
    var d = try cuda.Driver.open();
    defer d.close();
    var ctx = try cuda.Context.init(&d, 0);
    defer ctx.deinit();
    var stream = try cuda.Stream.init(&d, true);
    defer stream.deinit();
    var k: pf.Kernels = .{ .module = try cuda.Module.load(&d, image), .rot_in = undefined };
    defer k.unload();
    try k.loadFused(image, true);
    const enabled = pf.woa4Requested();
    if (k.v4 == null or k.packed_fp8 != null or (k.woa4 != null) != enabled) return error.BadSelection;

    // Independent lane data, signs and gains for every view. Row zero checks
    // the zero peak branch, other rows mix signs, magnitudes and subgroups.
    var prng = std.Random.DefaultPrng.init(0x121_352);
    const rng = prng.random();
    const input = try arena.alloc(u16, 4 * max_rows * K);
    for (input, 0..) |*v, i| v.* = if (i < 4 * K) 0 else 0x3c00 | (rng.int(u16) & 0x83ff);
    var x = try Buffer.fromHost(&d, std.mem.sliceAsBytes(input));
    defer x.free();
    const word_bytes = K * N * 5 / 8;
    const bits = try arena.alloc(u8, 4 * word_bytes);
    rng.bytes(bits);
    var w = try Buffer.fromHost(&d, bits);
    defer w.free();
    const signs = try arena.alloc(f16, 4 * (K + N));
    for (signs) |*v| v.* = if (rng.boolean()) 1 else -0.5;
    var sv = try Buffer.fromHost(&d, std.mem.sliceAsBytes(signs));
    defer sv.free();
    var layers: [4]ds.weights.Linear = undefined;
    for (&layers, 0..) |*l, g| {
        const su = sv.ptr + g * 2 * (K + N);
        l.* = .{ .words = w.ptr + g * word_bytes, .suh = su, .svh = su + K * 2, .k = K, .n = N, .k2 = 10, .lanes = true };
    }
    var xh = try Buffer.alloc(&d, pitch);
    defer xh.free();
    var scratch = try Buffer.alloc(&d, 4 * pitch + 2 * guard);
    defer scratch.free();
    var out = try Buffer.alloc(&d, max_rows * 4 * N * 2 + 2 * guard);
    defer out.free();
    try ctx.synchronize(); // complete all pageable uploads before the non-blocking stream
    const ws: pf.Workspace = .{ .xh = xh.ptr, .w = scratch.ptr + guard, .h = 0 };
    const t: ds.tri.Tri = .{ .stream = stream };
    const ref = try arena.alloc(u8, out.len);
    const got = try arena.alloc(u8, out.len);
    const staged = try arena.alloc(u8, scratch.len);
    const expected = try arena.alloc(u8, 4 * pitch);
    const single = [_]usize{if (argv.len == 3) try std.fmt.parseInt(usize, argv[2], 10) else 0};
    const sizes: []const usize = if (argv.len == 3) &single else &.{ 256, 257, 288, 319, 351, 352, 353, 383, 384 };
    for (sizes) |m| {
        if (m < 256 or m > max_rows) return error.InvalidHeight;
        const active = m * 4 * N * 2;
        const payload = m * (K + 4);
        try out.fill8(0xa5, stream.handle);
        const before = cuda.launch.count;
        for (layers, 0..) |l, g| {
            try pf.matmul(&k, t, ws, l, x.ptr + g * K * 2, .bf16, K * 4, out.ptr + guard + g * N * 2, .bf16, N * 4, m);
            try stream.synchronize();
            try xh.download(0, expected[g * pitch ..][0..payload]);
        }
        if (cuda.launch.count != before + 8) return error.WrongSerialCount;
        try out.download(0, ref);
        try checkGuard(ref[0..guard]);
        try checkGuard(ref[guard + active ..]);
        const bf = std.mem.bytesAsSlice(u16, ref[guard..][0..active]);
        var nonzero: usize = 0;
        for (bf, 0..) |v, j| {
            if (v & 0x7f80 == 0x7f80) return error.NonFinite;
            if (v & 0x7fff != 0) {
                if (j < 4 * N) return error.ZeroRow;
                nonzero += 1;
            }
        }
        if (nonzero < bf.len / 2) return error.DegenerateInput;
        try out.fill8(0x5a, stream.handle);
        try scratch.fill8(0xa5, stream.handle);
        const used = try pf.woa4(&k, stream, ws, &layers, x.ptr, K * 4, out.ptr + guard, N * 4, m);
        if (used != enabled or cuda.launch.count != before + @as(u64, if (enabled) 10 else 8)) return error.WrongDispatch;
        try stream.synchronize();
        try out.download(0, got);
        try scratch.download(0, staged);
        if (enabled) {
            if (!std.mem.eql(u8, got[guard..][0..active], ref[guard..][0..active])) return error.OutputMismatch;
            for (0..4) |g| {
                const slot = staged[guard + pitch * g ..][0..pitch];
                if (!std.mem.eql(u8, expected[g * pitch ..][0..payload], slot[0..payload])) return error.RotationMismatch;
                try checkGuard(slot[payload..]);
            }
        } else try checkGuard(staged);
        for (got, 0..) |v, j| if ((!enabled or j < guard or j >= guard + active) and v != 0x5a) return error.OutputGuard;
        try checkGuard(staged[0..guard]);
        try checkGuard(staged[guard + 4 * pitch ..]);
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(ref[guard..][0..active], &digest, .{});
        std.debug.print("rows={d} bf16={d} sha256={x} batch_launches={d} PASS\n", .{ m, bf.len, digest, cuda.launch.count - before - 8 });
    }
}
