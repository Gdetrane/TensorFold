//! C entry point for the offline frame replay. The callback scores the recorded base row.
const tree = @import("tree_spec.zig");
const Callback = *const fn (u8, u32, *tree.Top) callconv(.c) bool;
const Source = struct {
    callback: Callback,
    pub fn expand(s: @This(), depth: u8, tok: u32) !tree.Top {
        var top: tree.Top = undefined;
        if (!s.callback(depth, tok, &top)) return error.ReplayScores;
        return top;
    }
};
export fn replayTree(callback: Callback, tau: f32, budget: u8, prev: u32, future: *const [5]u32, result: *[3]u32) bool {
    const t = tree.build(Source{ .callback = callback }, .{ .tau = tau, .max_draft = budget }, prev, 0, 5, 128, 144) catch return false;
    var picks: [tree.max_rows]u32 = undefined;
    for (0..t.len) |r| picks[r] = if (t.depths[r] < 5) future[t.depths[r]] else 0;
    result.* = .{ @intCast(t.len), @intCast(t.walk(picks[0..t.len], 6).len), @intCast(t.walk(picks[0..t.len], 5).len) };
    return true;
}
