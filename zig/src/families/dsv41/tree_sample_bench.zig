//! Local CPU cost of drawing the full tree vs only its realized rows.
//! Run with zig run -OReleaseFast -lc tree_sample_bench.zig.
const std = @import("std");
const tree = @import("tree_spec.zig");
const sampling = @import("sampling.zig");

const vocab: usize = 129280;
const rounds = 64;

fn run(t: *const tree.Tree, logits: []const f32, comptime lazy: bool) !u64 {
    var hash: u64 = 0;
    for (0..rounds) |i| {
        var picks: [tree.max_rows]u32 = undefined;
        const sm: sampling.Sampling = .{ .seed = i, .temperature = 0.7 };
        if (!lazy) {
            for (0..t.len) |r| picks[r] = @intCast(try sampling.sampleRow(logits[r * vocab ..][0..vocab], t.pos[r] + 1, sm));
        }
        var path: tree.Path = .{};
        var r: u8 = 0;
        while (true) {
            if (lazy) picks[r] = @intCast(try sampling.sampleRow(logits[r * vocab ..][0..vocab], t.pos[r] + 1, sm));
            hash = hash *% 31 +% picks[r] +% r;
            r = path.advance(t, r, picks[r], tree.max_commit) orelse break;
        }
    }
    return hash;
}

pub fn main(init: std.process.Init) !void {
    const logits = try init.gpa.alloc(f32, 7 * vocab);
    defer init.gpa.free(logits);
    var rng = std.Random.DefaultPrng.init(53);
    for (logits) |*x| x.* = rng.random().float(f32);
    var t: tree.Tree = .{};
    t.tokens[0..7].* = .{ 99, 0, 1, 0, 1, 0, 1 };
    t.parents[0..7].* = .{ -1, 0, 0, 1, 1, 2, 2 };
    t.ranks[0..7].* = .{ 0, 0, 1, 0, 1, 0, 1 };
    t.pos[0..7].* = .{ 300, 301, 301, 302, 302, 302, 302 };
    for (0..7) |r| @memset(logits[r * vocab ..][0..2], 20);
    for ([_]usize{ 1, 3, 7 }) |n| {
        t.len = n;
        const expected = try run(&t, logits, false);
        var times: [2][7]i64 = undefined;
        for (0..7) |i| {
            for (0..2) |j| {
                const arm = (i + j) % 2;
                const start = std.Io.Clock.awake.now(init.io).toNanoseconds();
                const hash = if (arm == 0) try run(&t, logits, false) else try run(&t, logits, true);
                const elapsed = std.Io.Clock.awake.now(init.io).toNanoseconds() - start;
                if (hash != expected) return error.MismatchedPicks;
                times[arm][i] = @intCast(@divTrunc(elapsed, rounds));
            }
        }
        for (&times) |*series| std.mem.sort(i64, series, {}, std.sort.asc(i64));
        std.debug.print("rows={d} eager_ns={d} path_ns={d} hash={x}\n", .{ n, times[0][3], times[1][3], expected });
    }
}
