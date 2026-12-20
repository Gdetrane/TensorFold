//! Exercise the wire fragments as well as the completed call and the prose filter.
const std = @import("std");
const testing = std.testing;
const json = @import("json.zig");
const parse = @import("tool_parse.zig").parse;
const stream = @import("tool_stream.zig");
const reply = @import("reply_text.zig");
const Allocator = std.mem.Allocator;

const offered =
    \\[{"type":"function","function":{"name":"write_file"}},{"name":"read"}]
;
const live =
    \\<｜DSML｜ parameter name="x" string="true">hello</｜DSML｜ parameter></｜DSML｜invoke></｜DSML｜tool_calls>
;

fn write(a: Allocator, block: []const u8, invoke_space: []const u8, param_space: []const u8, value: []const u8) ![]const u8 {
    return std.mem.concat(a, u8, &.{
        "<｜DSML｜",
        block,
        ">",
        "<｜DSML｜",
        invoke_space,
        "invoke name=\"write_file\">",
        "<｜DSML｜",
        param_space,
        "parameter name=\"content\" string=\"true\">",
        value,
        "</｜DSML｜",
        param_space,
        "parameter>",
        "<｜DSML｜",
        param_space,
        "parameter name=\"n\" string=\"false\"> 13 </｜DSML｜",
        param_space,
        "parameter>",
        "</｜DSML｜",
        invoke_space,
        "invoke>",
        "</｜DSML｜",
        block,
        ">",
    });
}

fn checkWire(text: []const u8, expected: []const json.Value, step: usize) !void {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var rng = std.Random.DefaultPrng.init(114116);
    var s = try stream.Streamer.init(a, (try json.parse(a, offered)).ok.array);
    var deltas: std.ArrayList(json.Value) = .empty;
    var hidden: std.ArrayList(u8) = .empty;
    var hide_state: reply.Hide = .{};
    var end: usize = 0;
    var shown_len: usize = 0;
    while (end < text.len) {
        end = @min(text.len, end + if (step != 0) step else 1 + rng.random().uintLessThan(usize, 23));
        const prefix = text[0..end];
        const shown = try reply.hideIntoResume(a, &hidden, prefix, &hide_state);
        try testing.expect(shown.len >= shown_len and std.mem.startsWith(u8, "beforeafter", shown));
        shown_len = shown.len;
        try s.feedDsml(prefix, &deltas);
    }
    try s.finishDsml(text, &deltas);
    try testing.expect(stream.parseTakes(s.dsml.streamed(), expected));
    if (s.dsml.deferred) try deltas.appendSlice(a, s.dsml.withheld.items);
    const joined = try a.alloc(std.ArrayList(u8), expected.len);
    @memset(joined, .empty);
    var headers: usize = 0;
    for (deltas.items) |delta| {
        const one = delta.get("tool_calls").?.array[0];
        const index: usize = @intCast(one.get("index").?.int64().?);
        try testing.expect(index < expected.len);
        const f = one.get("function").?;
        if (one.get("id") != null) {
            try testing.expectEqual(headers, index);
            try testing.expectEqualStrings(expected[index].get("function").?.strField("name").?, f.strField("name").?);
            headers += 1;
        }
        try testing.expectEqual(headers, index + 1);
        const bytes = f.strField("arguments").?;
        try testing.expect(std.unicode.utf8ValidateSlice(bytes));
        try joined[index].appendSlice(a, bytes);
    }
    try testing.expectEqual(expected.len, headers);
    for (expected, joined) |call, args| try testing.expectEqualStrings(call.get("function").?.strField("arguments").?, args.items);
}

fn check(a: Allocator, block: []const u8, value: []const u8, n: usize) !void {
    const text = try std.mem.concat(a, u8, &.{ "before", block, "after" });
    const tools = (try json.parse(a, offered)).ok.array;
    const parsed = try parse(a, text, tools, null);
    try testing.expectEqualStrings("beforeafter", parsed.content);
    try testing.expectEqualStrings(parsed.content, try reply.hideToolCalls(a, text, true));
    try testing.expectEqualStrings("before", @import("tool_parse.zig").beforeDsml(text));
    const calls = parsed.calls orelse return error.MissingCall;
    try testing.expectEqual(n, calls.len);
    const f = calls[0].get("function").?;
    try testing.expectEqualStrings("write_file", f.strField("name").?);
    const args = (try json.parse(a, f.strField("arguments").?)).ok;
    try testing.expectEqualStrings(value, args.strField("content").?);
    try testing.expectEqual(13, args.get("n").?.int64().?);
    const single = (try parse(a, text, tools, 1)).calls.?;
    try testing.expectEqual(1, single.len);
    try testing.expectEqualStrings(f.strField("arguments").?, single[0].get("function").?.strField("arguments").?);
    for ([_]usize{ 1, 3, 0, text.len }) |step| try checkWire(text, calls, step);
}

test "nested DSML preserves write_file.content at byte, three-byte and random splits" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    reply.test_nested = true;
    defer reply.test_nested = null;
    const inner = try write(a, "function_calls", "", "", live);
    for ([_][]const u8{ " calls", "tool_calls", "function_calls" }) |block| {
        for ([_][]const u8{ " ", "" }) |space| {
            const inv = if (std.mem.eql(u8, block, " calls")) " " else "";
            for ([_][]const u8{
                live,
                "α 🌊 \\ \" \n" ++ live ++ " after the inner close",
                inner,
                "simple UTF-8 👩‍💻",
                "\\<｜DSML｜parameter name=\"x\" string=\"true\">x\\</｜DSML｜parameter>",
                "unclosed <｜DSML｜ parameter name=\"x\" string=\"true\">hello",
                "unclosed <｜DSML｜invoke name=\"read\"> and <｜DSML｜tool_calls>",
                "partial <｜DSML｜ parameter name=\"x",
                "<｜DSML｜invoke name=\"read\"><｜DSML｜parameter name=\"x\" string=\"true\">hi</｜DSML｜parameter></｜DSML｜invoke>",
            }) |value| {
                errdefer std.debug.print("block {s}, param space '{s}', value {s}\n", .{ block, space, value });
                try check(a, try write(a, block, inv, space, value), value, 1);
            }
        }
    }
    const first = try write(a, " calls", " ", " ", live);
    const next = try write(a, "function_calls", " ", "", inner);
    try check(a, try std.mem.concat(a, u8, &.{ first, next }), live, 2);
    const two = try std.mem.replaceOwned(u8, a, first, "</｜DSML｜ calls>", "<｜DSML｜ invoke name=\"read\"></｜DSML｜ invoke></｜DSML｜ calls>");
    try check(a, two, live, 2);
}

test "disabled nested DSML keeps old spellings and first-closer behavior" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    reply.test_nested = false;
    defer reply.test_nested = null;
    const tools = (try json.parse(a, offered)).ok.array;
    const alt = try write(a, "function_calls", "", "", "x");
    try testing.expect((try parse(a, alt, tools, null)).calls == null);
    try testing.expectEqualStrings(alt, try reply.hideToolCalls(a, alt, true));
    const nested = try write(a, " calls", " ", " ", live);
    const call = (try parse(a, nested, tools, null)).calls.?[0];
    const args = (try json.parse(a, call.get("function").?.strField("arguments").?)).ok;
    try testing.expectEqualStrings("<｜DSML｜ parameter name=\"x\" string=\"true\">hello", args.strField("content").?);
}

test "no complete call when the reply stops after a nested block or before its outer close" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    reply.test_nested = true;
    defer reply.test_nested = null;
    const tools = (try json.parse(a, offered)).ok.array;
    for ([_][]const u8{ " calls", "tool_calls", "function_calls" }) |block| {
        const space = if (block[0] == ' ') " " else "";
        const inner = try write(a, block, space, space, "👩‍💻");
        const outer = try write(a, block, space, space, inner);
        const cut = std.mem.indexOf(u8, outer, inner).? + inner.len;
        for ([_]usize{ cut, outer.len - 1 }) |len| {
            const text = outer[0..len];
            const whole = try parse(a, text, tools, null);
            try testing.expect(whole.calls == null);
            try testing.expectEqualStrings(text, whole.content);
            try testing.expectEqualStrings("", try reply.hideToolCalls(a, text, false));
            var s = try stream.Streamer.init(a, tools);
            var deltas: std.ArrayList(json.Value) = .empty;
            for (1..len + 1) |i| try s.feedDsml(text[0..i], &deltas);
            try s.finishDsml(text, &deltas);
            for (s.dsml.streamed()) |c| {
                try testing.expect(!c.closed);
                try testing.expect((try json.parse(a, c.arguments.items)) == .err);
            }
        }
    }
}

const open_write =
    \\<｜DSML｜ calls><｜DSML｜ invoke name="write_file"><｜DSML｜ parameter name="content" string="true">
;
pub const cut_nested_call = open_write ++
    \\<｜DSML｜ calls><｜DSML｜ invoke name="read"></｜DSML｜ invoke></｜DSML｜ calls>
;
pub const cut_bare_closers = open_write ++ "example </｜DSML｜ invoke></｜DSML｜ calls>";

fn checkTruncated(text: []const u8) !void {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    reply.test_nested = true;
    defer reply.test_nested = null;
    const tools = (try json.parse(a, offered)).ok.array;
    for ([_]?usize{ null, 1 }) |limit| {
        const whole = try parse(a, text, tools, limit);
        try testing.expect(whole.calls == null);
        try testing.expectEqualStrings(text, whole.content);
    }
    // Trailing bytes after a quoted closer still belong to the unclosed value.
    const tail = try std.mem.concat(a, u8, &.{ text, "still inside" });
    for ([_]bool{ false, true }) |finished| {
        try testing.expectEqualStrings("", try reply.hideToolCalls(a, text, finished));
        try testing.expectEqualStrings("", try reply.hideToolCalls(a, tail, finished));
    }
    var s = try stream.Streamer.init(a, tools);
    var deltas: std.ArrayList(json.Value) = .empty;
    var hidden: std.ArrayList(u8) = .empty;
    var hide: reply.Hide = .{};
    for (1..text.len + 1) |i| {
        try testing.expectEqualStrings("", try reply.hideIntoResume(a, &hidden, text[0..i], &hide));
        try s.feedDsml(text[0..i], &deltas);
    }
    try s.finishDsml(text, &deltas);
    // At one byte per round the live header has gone out. EOF must leave the JSON open.
    var args: std.ArrayList(u8) = .empty;
    for (deltas.items) |delta| for (delta.get("tool_calls").?.array) |call| {
        try testing.expectEqual(0, call.get("index").?.int64().?);
        const f = call.get("function").?;
        if (f.strField("name")) |name| try testing.expectEqualStrings("write_file", name);
        try args.appendSlice(a, f.strField("arguments").?);
    };
    try testing.expect(std.mem.startsWith(u8, args.items, "{\"content\":\""));
    try testing.expect((try json.parse(a, args.items)) == .err);
    try testing.expectEqual(1, s.dsml.streamed().len);
    const sent = s.dsml.streamed()[0];
    try testing.expect(!sent.closed);
    try testing.expectEqualStrings(args.items, sent.arguments.items);
}

test "truncated write_file cannot end at a nested zero-parameter call" {
    try checkTruncated(cut_nested_call);
}

test "truncated write_file cannot end at bare invoke and block closers" {
    try checkTruncated(cut_bare_closers);
}

test "truncated write_file keeps a lone block closer inside the value" {
    try checkTruncated(open_write ++ "example </｜DSML｜ calls>");
}

test "deeply nested mixed parameter spellings use bounded stack space" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    reply.test_nested = true;
    defer reply.test_nested = null;
    var value: std.ArrayList(u8) = .empty;
    for (0..256) |_| try value.appendSlice(a, "<｜DSML｜parameter name=\"x\" string=\"true\">");
    try value.appendSlice(a, "γ");
    for (0..256) |_| try value.appendSlice(a, "</｜DSML｜ parameter>");
    const block = try write(a, "tool_calls", "", " ", value.items);
    try check(a, block, value.items, 1);
}
