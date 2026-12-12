//! Companion to replay_governor.py. Use the actual tokenizer, deadlines and lane preflight.
const std = @import("std");
const tokenizer = @import("tokenizer");
const sm = @import("lanes").stream;

const Case = struct {
    cap: u32,
    // Prefix strictly before the natural end marker, or all generated tokens on an open cap.
    n: u32,
    text: ?[]const u8 = null,
    ids: ?[]const u32 = null,
};

fn first(s: *sm.Stream, tokens: []const u32, pct: u8) usize {
    s.stall.?.thresh_pct = pct;
    return if (sm.loopCut(s, tokens)) |i| i + 1 else 0;
}

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    var tok = try tokenizer.loadTokenizer(init.io, init.gpa, args[1]);
    defer tok.deinit();
    const end = tok.specialTokenId("</think>") orelse return error.NoThinkEnd;
    const close = try std.mem.concat(a, u32, &.{ try tok.encode(a, "\n"), &.{end}, try tok.encode(a, "\n\n") });
    const data = try std.Io.Dir.cwd().readFileAlloc(init.io, args[2], a, .limited(1 << 29));
    var lines = std.mem.tokenizeScalar(u8, data, '\n');
    var results: std.ArrayList(u8) = .empty;
    var scratch = std.heap.ArenaAllocator.init(init.gpa);
    defer scratch.deinit();
    while (lines.next()) |line| {
        defer _ = scratch.reset(.retain_capacity);
        const gpa = scratch.allocator();
        const row = try std.json.parseFromSliceLeaky(Case, gpa, line, .{});
        const stall: sm.governor.Stall = .{};
        var s = try sm.Stream.init(gpa, .{ .id = "offline", .prompt = &.{}, .max_new = row.cap, .stall = stall, .think_close = close, .think_end = end });
        const deadline = (sm.governor.Reserve{}).deadline(row.cap).?;
        const observed = if (row.text) |text| try tok.encode(gpa, text) else row.ids;
        if (observed) |ids| {
            if (std.mem.indexOfScalar(u32, ids, end) != null) return error.UnexpectedEndInReasoning;
            try results.print(a, "{d} {d} {d} {d} {d} {d}\n", .{ deadline, ids.len, first(&s, ids, stall.thresh_pct), first(&s, ids, 60), first(&s, ids, 70), close.len });
        } else {
            // Length-only receipts. Two counterexamples of identical length bound
            // the unknown decision. Never impute a measured trigger from either.
            const ids = try gpa.alloc(u32, row.n);
            for (ids, 0..) |*id, i| id.* = @intCast(i);
            if (first(&s, ids, stall.thresh_pct) != 0) return error.UniquePrefixFired;
            for (ids, 0..) |*id, i| id.* = @intCast((i + 17 * (i / stall.window)) % stall.window);
            const possible = first(&s, ids, stall.thresh_pct);
            try results.print(a, "{d} -1 {d} 0 0 {d}\n", .{ deadline, possible, close.len });
        }
    }
    try std.Io.Dir.cwd().writeFile(init.io, .{ .sub_path = args[3], .data = results.items });
}
