//! OpenAI Predicted Outputs. All returned slices live in the request arena.
const std = @import("std");
const Value = @import("json.zig").Value;

const max_bytes = 4 << 20;
const max_tokens = 65536;

pub fn enabled(value: ?[]const u8) !bool {
    const s = value orelse return false;
    if (std.mem.eql(u8, s, "0")) return false;
    if (std.mem.eql(u8, s, "1")) return true;
    return error.BadCopyPrediction;
}

fn textPart(part: Value) ?[]const u8 {
    if (!part.typeIs("text")) return null;
    return part.strField("text");
}

pub const Content = struct {
    value: Value,
    size: usize,

    /// Validate the complete value before reserving memory or encoding a prefix.
    pub fn parse(v: Value) ?Content {
        if (!v.typeIs("content")) return null;
        const c = v.get("content") orelse return null;
        if (c == .string) return if (valid(c.string, max_bytes)) .{ .value = c, .size = c.string.len } else null;
        if (c != .array) return null;
        var size: usize = 0;
        for (c.array) |part| {
            const s = textPart(part) orelse return null;
            if (!valid(s, max_bytes - size)) return null;
            size += s.len;
        }
        return if (size != 0) .{ .value = c, .size = size } else null;
    }

    fn valid(s: []const u8, room: usize) bool {
        return s.len > 0 and s.len <= room and std.unicode.utf8ValidateSlice(s);
    }

    pub fn tokens(c: Content, gpa: std.mem.Allocator, request: std.mem.Allocator, tokenizer: anytype) error{OutOfMemory}![]const u32 {
        var scratch = std.heap.ArenaAllocator.init(gpa);
        defer scratch.deinit();
        const a = scratch.allocator();
        const text = if (c.value == .string) c.value.string else blk: {
            const joined = try a.alloc(u8, c.size);
            var at: usize = 0;
            for (c.value.array) |part| {
                const s = textPart(part).?;
                @memcpy(joined[at..][0..s.len], s);
                at += s.len;
            }
            break :blk joined;
        };
        // BPE merges across part boundaries. Only the capped IDs survive admission.
        const ids = tokenizer.encode(a, text, false) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Template => return &.{},
        };
        return request.dupe(u32, ids[0..@min(ids.len, max_tokens)]);
    }
};

test "prediction flag is strict" {
    try std.testing.expect(!try enabled(null));
    try std.testing.expect(!try enabled("0"));
    try std.testing.expect(try enabled("1"));
    for ([_][]const u8{ "", "true", "+1", "01", " 1" }) |v|
        try std.testing.expectError(error.BadCopyPrediction, enabled(v));
}

test "prediction size bounds are inclusive, parts encode together once, and only the capped IDs survive" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const json = @import("json.zig");
    const v = (try json.parse(arena.allocator(),
        \\{"type":"content","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}
    )).ok;
    const Counter = struct {
        calls: usize = 0,
        fn encode(self: *@This(), mem: std.mem.Allocator, s: []const u8, bos: bool) error{ OutOfMemory, Template }![]u32 {
            if (bos or !std.mem.eql(u8, s, "ab")) return error.Template;
            self.calls += 1;
            const ids = try mem.alloc(u32, max_tokens + 13);
            for (ids, 0..) |*id, i| id.* = @intCast(i);
            return ids;
        }
    };
    var tokenizer: Counter = .{};
    const ids = try Content.parse(v).?.tokens(a, a, &tokenizer);
    defer a.free(ids);
    try std.testing.expectEqual(1, tokenizer.calls);
    try std.testing.expectEqual(max_tokens, ids.len);
    try std.testing.expectEqual(max_tokens - 1, ids[ids.len - 1]);

    const large = try a.alloc(u8, max_bytes + 1);
    defer a.free(large);
    @memset(large, 'x');
    const parts = v.get("content").?.array;
    try parts[0].object.put(arena.allocator(), "text", .{ .string = large[0..max_bytes] });
    try std.testing.expect(Content.parse(v) == null);
    try v.object.put(arena.allocator(), "content", .{ .string = large });
    try std.testing.expect(Content.parse(v) == null);
    try v.object.put(arena.allocator(), "content", .{ .string = large[0..max_bytes] });
    try std.testing.expectEqual(max_bytes, Content.parse(v).?.size);
}
