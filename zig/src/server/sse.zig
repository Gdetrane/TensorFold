//! Server-sent events as the Python server frames them: the head, ``data:`` frames, typed ``event:`` frames, ``[DONE]``.
const std = @import("std");
const json = @import("json.zig");
const Conn = @import("http_conn.zig").Conn;
const Allocator = std.mem.Allocator;
const fastEnabled = @import("json_parse.zig").fastEnabled;

// Use json.write itself so float formatting, WTF-8 and escaping stay
// identical to stringify. A typical event takes one write. Large strings
// drain the stack buffer and go straight to the connection.
fn Buffered(comptime Sink: type) type {
    return struct {
        sink: Sink,
        writer: std.Io.Writer,

        fn drain(w: *std.Io.Writer, chunks: []const []const u8, splat: usize) std.Io.Writer.Error!usize {
            const self: *@This() = @fieldParentPtr("writer", w);
            if (w.end != 0) {
                self.sink.writeAll(w.buffered()) catch return error.WriteFailed;
                w.end = 0;
            }
            const n = std.Io.Writer.countSplat(chunks, splat);
            if (n <= w.buffer.len) return w.writeSplat(chunks, splat);
            for (chunks, 0..) |chunk, i| {
                const count = if (i + 1 == chunks.len) splat else 1;
                for (0..count) |_| self.sink.writeAll(chunk) catch return error.WriteFailed;
            }
            return n;
        }
    };
}

fn frame(conn: anytype, a: Allocator, kind: ?[]const u8, payload: json.Value, fast: bool) error{Closed}!void {
    if (!fast) {
        const text = json.stringify(a, payload, .{}) catch return error.Closed;
        if (kind) |name| return conn.writeAll(std.fmt.allocPrint(a, "event: {s}\ndata: {s}\n\n", .{ name, text }) catch return error.Closed);
        return conn.writeAll(std.mem.concat(a, u8, &.{ "data: ", text, "\n\n" }) catch return error.Closed);
    }
    const Stream = Buffered(@TypeOf(conn));
    var buf: [4096]u8 = undefined;
    var stream: Stream = .{ .sink = conn, .writer = .{ .buffer = &buf, .vtable = &.{ .drain = Stream.drain } } };
    const w = &stream.writer;
    if (kind) |name| w.print("event: {s}\n", .{name}) catch return error.Closed;
    w.writeAll("data: ") catch return error.Closed;
    json.write(w, payload, .{}) catch return error.Closed;
    w.writeAll("\n\n") catch return error.Closed;
    w.flush() catch return error.Closed;
}

/// 200 with text/event-stream; the connection closes after the stream.
pub fn open(conn: *Conn) error{Closed}!void {
    conn.startResponse(200, null) catch return error.Closed;
    conn.addHeader("Content-Type", "text/event-stream") catch return error.Closed;
    conn.addHeader("Cache-Control", "no-cache") catch return error.Closed;
    conn.addHeader("Connection", "close") catch return error.Closed;
    return conn.finish("");
}

/// ``data: {json}`` and a blank line, sent at once.
pub fn data(conn: *Conn, a: Allocator, payload: json.Value) error{Closed}!void {
    return frame(conn, a, null, payload, fastEnabled());
}

pub fn done(conn: *Conn) error{Closed}!void {
    return conn.writeAll("data: [DONE]\n\n");
}

/// ``: text`` and a blank line: a keep-alive comment no client parses.
pub fn comment(conn: *Conn, text: []const u8) error{Closed}!void {
    conn.writeAll(": ") catch return error.Closed;
    conn.writeAll(text) catch return error.Closed;
    return conn.writeAll("\n\n");
}

/// ``event: KIND`` then its data line (Responses and Messages events).
pub fn event(conn: *Conn, a: Allocator, kind: []const u8, payload: json.Value) error{Closed}!void {
    return frame(conn, a, kind, payload, fastEnabled());
}

const Capture = struct {
    bytes: []u8,
    len: usize = 0,

    fn writeAll(c: *Capture, text: []const u8) error{Closed}!void {
        if (text.len > c.bytes.len - c.len) return error.Closed;
        @memcpy(c.bytes[c.len..][0..text.len], text);
        c.len += text.len;
    }
};

test "SSE wire parity without allocations, including stack buffer crossings" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var rng = std.Random.DefaultPrng.init(714);
    const r = rng.random();
    var input: [10000]u8 = undefined;
    var want: [32768]u8 = undefined;
    var got: [32768]u8 = undefined;
    for (0..1024) |i| {
        _ = arena.reset(.retain_capacity);
        const len = if (i < 128) 4010 + i else r.uintLessThan(usize, input.len);
        const s = input[0..len];
        @memset(s, 'v');
        if (i % 3 == 0) for (0..len / 16) |_| {
            s[r.uintLessThan(usize, len)] = r.uintLessThan(u8, 128);
        };
        var parts = [_]json.Value{ .{ .string = s }, .{ .float = -3.2e-6 }, .{ .string = "😀中文\xed\xa0\x80\n" }, .null };
        const payload: json.Value = .{ .array = &parts };
        const kind: ?[]const u8 = if (i % 2 == 0) null else "message.delta";
        var slow: Capture = .{ .bytes = &want };
        var fast: Capture = .{ .bytes = &got };
        try frame(&slow, arena.allocator(), kind, payload, false);
        try frame(&fast, std.testing.failing_allocator, kind, payload, true);
        try std.testing.expectEqualStrings(want[0..slow.len], got[0..fast.len]);
    }
    var closed: Capture = .{ .bytes = got[0..0] };
    try std.testing.expectError(error.Closed, frame(&closed, std.testing.failing_allocator, null, .null, true));
}

test "W1-F benchmark 100000 buffered SSE events" {
    if (@import("builtin").mode != .fast) return;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var buf: [1024]u8 = undefined;
    const payload = (try json.parse(arena.allocator(), "{\"choices\":[{\"index\":0,\"delta\":{\"content\":\"next\"}}]}")).ok;
    var scratch = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer scratch.deinit();
    for ([_]bool{ false, true }) |fast| {
        const begin = std.Io.Clock.awake.now(std.testing.io);
        for (0..100000) |_| {
            _ = scratch.reset(.retain_capacity);
            var sink: Capture = .{ .bytes = &buf };
            try frame(&sink, scratch.allocator(), "delta", payload, fast);
            std.mem.doNotOptimizeAway(buf[0..sink.len]);
        }
        const ns = begin.durationTo(std.Io.Clock.awake.now(std.testing.io)).nanoseconds;
        std.debug.print("SSE fast={} {d} ns\n", .{ fast, ns });
    }
}
