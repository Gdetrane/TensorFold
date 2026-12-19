//! A later system message is re-roled to user on Messages when the template cannot keep it, matching chat.
const std = @import("std");
const api = @import("engine_api");
const server = @import("root.zig");
const json = server.json;
const model_text = @import("model_text.zig");
const routes = @import("routes.zig");
const Conn = @import("http_conn.zig").Conn;

const openai_body =
    \\{"model":"m","max_tokens":4,"messages":[{"role":"system","content":"lead"},{"role":"user","content":"hi"},{"role":"system","content":"be brief"},{"role":"assistant","content":"ok"},{"role":"user","content":"go"}]}
;
const messages_body =
    \\{"model":"m","max_tokens":4,"system":"lead","messages":[{"role":"user","content":"hi"},{"role":"system","content":"be brief"},{"role":"assistant","content":"ok"},{"role":"user","content":"go"}]}
;
const count_body =
    \\{"model":"m","system":"lead","messages":[{"role":"user","content":"hi"},{"role":"system","content":"be brief"},{"role":"assistant","content":"ok"},{"role":"user","content":"go"}]}
;
const misplaced_body =
    \\{"model":"m","max_tokens":4,"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"ok"},{"role":"system","content":"be brief"}]}
;

const before_user_body =
    \\{"model":"m","max_tokens":4,"messages":[{"role":"user","content":"hi"},{"role":"system","content":"be brief"},{"role":"user","content":"go"}]}
;
const scoped_body =
    \\{"model":"m","max_tokens":4,"messages":[{"role":"user","content":"hi"},{"role":"system","content":"be brief","clear_at":"next_turn"},{"role":"assistant","content":"ok"}]}
;

/// Drops a system message after the first, so the late-system probe comes back as user.
pub const DropLate = struct {
    probe: ?[]const u8 = null,
    encodes: usize = 0,
    pub fn text(t: *@This()) model_text.Text {
        return .{ .ctx = t, .vtable = &.{ .encode = encode, .decode = decode, .token_id = tokenId, .token_string = tokenString, .vocab_size = vocabSize, .eos_ids = eosIds, .render = render, .template_source = templateSource } };
    }

    fn encode(ctx: *anyopaque, a: std.mem.Allocator, input: []const u8, special: bool) model_text.Error![]u32 {
        const self: *DropLate = @ptrCast(@alignCast(ctx));
        if (self.probe) |s| if (!special and std.mem.eql(u8, input, s)) {
            self.encodes += 1;
        };
        const ids = try a.alloc(u32, input.len);
        for (input, ids) |byte, *id| id.* = byte;
        return ids;
    }

    fn decode(_: *anyopaque, a: std.mem.Allocator, ids: []const u32) std.mem.Allocator.Error![]u8 {
        const decoded = try a.alloc(u8, ids.len);
        for (ids, decoded) |id, *byte| byte.* = @intCast(id);
        return decoded;
    }

    fn tokenId(_: *anyopaque, _: []const u8) ?u32 {
        return null;
    }

    fn tokenString(_: *anyopaque, a: std.mem.Allocator, id: u32) std.mem.Allocator.Error![]u8 {
        return std.fmt.allocPrint(a, "{d}", .{id});
    }

    fn vocabSize(_: *anyopaque) u32 {
        return 256;
    }

    fn eosIds(_: *anyopaque) []const u32 {
        return &.{};
    }

    fn render(_: *anyopaque, a: std.mem.Allocator, messages: json.Value, _: model_text.RenderOptions, _: *[]const u8) model_text.Error![]u8 {
        var out: std.ArrayList(u8) = .empty;
        if (messages != .array) return out.items;
        var first = true;
        for (messages.array) |m| {
            const role = textOf(m, "role");
            const drop = !first and std.mem.eql(u8, role, "system");
            first = false;
            if (drop) continue;
            try out.print(a, "[{s}]{s}\n", .{ role, textOf(m, "content") });
        }
        return out.items;
    }

    fn templateSource(_: *anyopaque) []const u8 {
        return "";
    }
};

fn textOf(v: json.Value, key: []const u8) []const u8 {
    const x = v.get(key) orelse return "";
    return if (x == .string) x.string else "";
}

/// Copies the prompt the server submits, then finishes at once.
pub const Capture = struct {
    prompt: []u32 = &.{},
    loop_depth: ?u8 = null,
    loop_auto: bool = false,
    think_end: ?u32 = null,
    guarded: bool = false,
    predicted: [8]u32 = undefined,
    prediction_len: usize = 0,
    cached: u32 = 0, // the tokens the backend says it restored from a kept state
    window: u32 = 0, // its context window
    keeps: bool = false, // it keeps prompt states (Info.prompt_cache)

    pub fn engine(e: *@This()) api.Engine {
        return .{ .ctx = e, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }

    fn info(ctx: *anyopaque) api.Info {
        const e: *Capture = @ptrCast(@alignCast(ctx));
        return .{ .context_window = e.window, .prompt_cache = e.keeps };
    }

    fn submit(ctx: *anyopaque, id: api.Id, request: *const api.Request, sink: api.Sink) api.SubmitError!void {
        const e: *Capture = @ptrCast(@alignCast(ctx));
        e.loop_depth = request.loop_params.depth;
        e.loop_auto = request.loop_auto;
        e.think_end = request.think_end;
        e.guarded = request.loop_guard or request.think_collapse_guard or request.budget_guard or
            request.think_budget != 0 or request.stall != null or request.hesitation != null or request.think_close.len != 0;
        e.prediction_len = request.prediction.len;
        const n = @min(e.predicted.len, request.prediction.len);
        @memcpy(e.predicted[0..n], request.prediction[0..n]);
        std.testing.allocator.free(e.prompt);
        e.prompt = std.testing.allocator.dupe(u32, request.prompt) catch return error.Busy;
        sink.event(sink.ctx, id, &.{ .prefilled = e.cached });
        sink.event(sink.ctx, id, &.{ .tokens = &.{ 'h', 'i' } });
        sink.event(sink.ctx, id, &.{ .finished = .{ .reason = .stop } });
    }

    fn cancel(_: *anyopaque, _: api.Id) void {}

    fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }

    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
};

pub const Reply = struct { status: u16, body: []u8 };

pub fn exchange(srv: *server.Server, path: []const u8, body: []const u8) !Reply {
    return send(srv, "POST", path, body);
}

pub fn get(srv: *server.Server, path: []const u8) !Reply {
    return send(srv, "GET", path, "");
}

fn send(srv: *server.Server, method: []const u8, path: []const u8, body: []const u8) !Reply {
    var pair: [2]std.c.fd_t = undefined;
    if (std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &pair) != 0) return error.SocketPair;
    defer _ = std.c.close(pair[0]);
    defer _ = std.c.close(pair[1]);
    const head = try std.fmt.allocPrint(std.testing.allocator, "{s} {s} HTTP/1.1\r\nHost: t\r\nContent-Length: {d}\r\n\r\n", .{ method, path, body.len });
    defer std.testing.allocator.free(head);
    try writeAll(pair[0], head);
    // Large prediction fixtures exceed a socket's write buffer.
    const writer = if (body.len > 64 * 1024) try std.Thread.spawn(.{}, writeBody, .{ pair[0], body }) else null;
    defer if (writer) |thread| {
        // A refusal can leave part of the body unread.
        _ = std.posix.system.shutdown(pair[1], std.posix.SHUT.RD);
        thread.join();
    };
    if (writer == null) try writeAll(pair[0], body);
    var conn = try Conn.init(std.testing.allocator, pair[1], "test");
    defer conn.deinit();
    conn.timeouts = .{ .idle_ms = 2000, .read_ms = 2000, .write_ms = 2000 };
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    if (try conn.readRequest(a, false) != .ready) return error.BadRequest;
    routes.dispatch(srv, &conn, a);
    const raw = try readReady(std.testing.allocator, pair[0]);
    errdefer std.testing.allocator.free(raw);
    const split = std.mem.indexOf(u8, raw, "\r\n\r\n") orelse return error.BadReply;
    const status = std.fmt.parseInt(u16, raw["HTTP/1.1 ".len..][0..3], 10) catch return error.BadReply;
    const payload = try std.testing.allocator.dupe(u8, raw[split + 4 ..]);
    std.testing.allocator.free(raw);
    return .{ .status = status, .body = payload };
}

fn writeBody(fd: std.c.fd_t, data: []const u8) void {
    writeAll(fd, data) catch {};
}

fn writeAll(fd: std.c.fd_t, data: []const u8) !void {
    var sent: usize = 0;
    while (sent < data.len) {
        const n = std.c.send(fd, data[sent..].ptr, data.len - sent, std.posix.MSG.NOSIGNAL);
        if (n <= 0) return error.Closed;
        sent += @intCast(n);
    }
}

fn readReady(a: std.mem.Allocator, fd: std.c.fd_t) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var tmp: [4096]u8 = undefined;
    while (true) {
        var pollfd = [_]std.posix.pollfd{.{ .fd = fd, .events = std.posix.POLL.IN, .revents = 0 }};
        if (try std.posix.poll(&pollfd, 200) == 0) break;
        const n = std.posix.read(fd, &tmp) catch |e| return e;
        if (n == 0) break;
        try out.appendSlice(a, tmp[0..n]);
    }
    return out.toOwnedSlice(a);
}

fn promptText(ids: []const u32) ![]u8 {
    const text = try std.testing.allocator.alloc(u8, ids.len);
    for (ids, text) |id, *byte| byte.* = @intCast(id);
    return text;
}

test "a mid-conversation system message renders the same prompt on Messages and on chat" {
    var text: DropLate = .{};
    var backend: Capture = .{};
    defer std.testing.allocator.free(backend.prompt);
    var srv = try server.Server.init(std.testing.allocator, std.testing.io, backend.engine(), text.text(), .{
        .served_name = "m",
        .model_ids = &.{"m"},
        .enable_thinking = false,
        .use_drafts = false,
    }, null);
    defer srv.deinit();
    try std.testing.expectEqualStrings("user", srv.late_system);

    const chat = try exchange(srv, "/v1/chat/completions", openai_body);
    defer std.testing.allocator.free(chat.body);
    try std.testing.expectEqual(@as(u16, 200), chat.status);
    const chat_ids = try std.testing.allocator.dupe(u32, backend.prompt);
    defer std.testing.allocator.free(chat_ids);

    const messages = try exchange(srv, "/v1/messages", messages_body);
    defer std.testing.allocator.free(messages.body);
    try std.testing.expectEqual(@as(u16, 200), messages.status);
    try std.testing.expectEqualSlices(u32, chat_ids, backend.prompt);

    const rendered = try promptText(backend.prompt);
    defer std.testing.allocator.free(rendered);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "[user]be brief\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "[system]be brief") == null);

    const counted = try exchange(srv, "/v1/messages/count_tokens", count_body);
    defer std.testing.allocator.free(counted.body);
    try std.testing.expectEqual(@as(u16, 200), counted.status);
    const want = try std.fmt.allocPrint(std.testing.allocator, "\"input_tokens\": {d}", .{backend.prompt.len});
    defer std.testing.allocator.free(want);
    try std.testing.expect(std.mem.indexOf(u8, counted.body, want) != null);

    // A system turn may sit anywhere: after an assistant turn, last, or before the newest user turn.
    for ([_][]const u8{ misplaced_body, before_user_body }) |body| {
        const placed = try exchange(srv, "/v1/messages", body);
        defer std.testing.allocator.free(placed.body);
        try std.testing.expectEqual(@as(u16, 200), placed.status);
    }
    // A turn-scoped system message is still refused.
    const scoped = try exchange(srv, "/v1/messages", scoped_body);
    defer std.testing.allocator.free(scoped.body);
    try std.testing.expectEqual(@as(u16, 400), scoped.status);
    try std.testing.expect(std.mem.indexOf(u8, scoped.body, "turn-scoped system messages and per-message output_config are unsupported") != null);
}

const clear_old_body =
    \\{"model":"m","max_tokens":4,"messages":[{"role":"user","content":"hi"}],"context_management":{"edits":[{"type":"clear_thinking_20250929","keep":"none"}]}}
;
const clear_new_body =
    \\{"model":"m","max_tokens":4,"messages":[{"role":"user","content":"hi"}],"context_management":{"edits":[{"type":"clear_thinking_20251015","keep":"all"}]}}
;
const clear_bogus_body =
    \\{"model":"m","max_tokens":4,"messages":[{"role":"user","content":"hi"}],"context_management":{"edits":[{"type":"clear_tool_uses_20250919"}]}}
;

test "context_management takes any clear_thinking edit and still refuses other edits" {
    var text: DropLate = .{};
    var backend: Capture = .{};
    defer std.testing.allocator.free(backend.prompt);
    var srv = try server.Server.init(std.testing.allocator, std.testing.io, backend.engine(), text.text(), .{
        .served_name = "m",
        .model_ids = &.{"m"},
        .enable_thinking = false,
        .use_drafts = false,
    }, null);
    defer srv.deinit();

    for ([_][]const u8{ clear_old_body, clear_new_body }) |body| {
        const ok = try exchange(srv, "/v1/messages", body);
        defer std.testing.allocator.free(ok.body);
        try std.testing.expectEqual(@as(u16, 200), ok.status);
    }
    const bogus = try exchange(srv, "/v1/messages", clear_bogus_body);
    defer std.testing.allocator.free(bogus.body);
    try std.testing.expectEqual(@as(u16, 400), bogus.status);
    try std.testing.expect(std.mem.indexOf(u8, bogus.body, "context_management supports clear_thinking edits only") != null);
}

test "chat predictions reach the engine in either shape and invalid predictions keep HTTP 200" {
    const a = std.testing.allocator;
    var text: DropLate = .{};
    var backend: Capture = .{};
    defer a.free(backend.prompt);
    var srv = try server.Server.init(a, std.testing.io, backend.engine(), text.text(), .{
        .served_name = "m",
        .model_ids = &.{"m"},
        .enable_thinking = false,
    }, null);
    defer srv.deinit();
    text.probe = "abc";
    const prefix = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"prediction\":";
    for ([_]struct { field: []const u8, want: []const u32 }{
        .{ .field = "{\"type\":\"content\",\"content\":\"abc\"}", .want = &.{ 'a', 'b', 'c' } },
        .{ .field = "{\"type\":\"content\",\"content\":[{\"type\":\"text\",\"text\":\"a\"},{\"type\":\"text\",\"text\":\"bc\"}]}", .want = &.{ 'a', 'b', 'c' } },
        .{ .field = "null", .want = &.{} },
        .{ .field = "\"abc\"", .want = &.{} },
        .{ .field = "{}", .want = &.{} },
        .{ .field = "{\"type\":3,\"content\":\"a\"}", .want = &.{} },
        .{ .field = "{\"type\":\"text\",\"content\":\"a\"}", .want = &.{} },
        .{ .field = "{\"type\":\"content\",\"content\":0}", .want = &.{} },
        .{ .field = "{\"type\":\"content\",\"content\":\"\"}", .want = &.{} },
        .{ .field = "{\"type\":\"content\",\"content\":[]}", .want = &.{} },
        .{ .field = "{\"type\":\"content\",\"content\":[{\"type\":\"text\",\"text\":\"a\"},42]}", .want = &.{} },
        .{ .field = "{\"type\":\"content\",\"content\":[{\"type\":\"image\",\"text\":\"a\"}]}", .want = &.{} },
        .{ .field = "{\"type\":\"content\",\"content\":[{\"type\":\"text\",\"text\":4}]}", .want = &.{} },
    }) |case| {
        const body = try std.mem.concat(a, u8, &.{ prefix, case.field, "}" });
        defer a.free(body);
        for ([_]bool{ false, true }) |on| {
            srv.config.copy_prediction = on;
            const before = text.encodes;
            const reply = try exchange(srv, "/v1/chat/completions", body);
            defer a.free(reply.body);
            try std.testing.expectEqual(200, reply.status);
            try std.testing.expectEqual(before + @intFromBool(on and case.want.len != 0), text.encodes);
            try std.testing.expectEqualSlices(u32, if (on) case.want else &.{}, backend.predicted[0..backend.prediction_len]);
        }
    }
    const large = try a.alloc(u8, (4 << 20) + 1);
    defer a.free(large);
    @memset(large, 'x');
    for ([_]usize{ 65537, large.len }) |size| {
        text.probe = large[0..size];
        const before = text.encodes;
        const body = try std.mem.concat(a, u8, &.{ prefix, "{\"type\":\"content\",\"content\":\"", large[0..size], "\"}}" });
        defer a.free(body);
        const reply = try exchange(srv, "/v1/chat/completions", body);
        defer a.free(reply.body);
        try std.testing.expectEqual(200, reply.status);
        try std.testing.expectEqual(if (size == 65537) @as(usize, 65536) else 0, backend.prediction_len);
        try std.testing.expectEqual(before + @intFromBool(size == 65537), text.encodes);
    }
    text.probe = "abc";
    const Picture = struct {
        fn prepare(_: *anyopaque, _: std.mem.Allocator, bytes: []const u8, _: *[]const u8) api.Vision.PrepareError!api.Vision.Prepared {
            return .{ .tokens = 1, .payload = bytes };
        }
    };
    srv.info.vision = .{ .ctx = &text, .placeholder = "@", .token = '@', .prepare = Picture.prepare };
    const image_body =
        \\{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,aGVsbG8="}}]}],"prediction":{"type":"content","content":"abc"}}
    ;
    const before = text.encodes;
    const image_reply = try exchange(srv, "/v1/chat/completions", image_body);
    defer a.free(image_reply.body);
    try std.testing.expectEqual(200, image_reply.status);
    try std.testing.expectEqual(0, backend.prediction_len);
    try std.testing.expectEqual(before, text.encodes);
}

test "per-request loop_mode reaches the engine or returns 400 before submission" {
    const a = std.testing.allocator;
    var backend: Capture = .{};
    defer a.free(backend.prompt);
    var text: DropLate = .{};
    const srv = try server.Server.init(a, std.testing.io, backend.engine(), text.text(), .{ .served_name = "m", .model_ids = &.{"m"} }, null);
    defer srv.deinit();
    srv.think_close = &.{ 90, 91, 92 };
    srv.think_close_end = 91;
    const Case = struct {
        mode: api.LoopMode = .off,
        depth: u8 = 1,
        max_depth: u8 = 3,
        fields: []const u8 = "",
        want: ?u8, // null means refusal
        auto: bool = false,
    };
    for ([_]Case{
        .{ .want = 1 },
        .{ .mode = .auto, .want = 1 },
        .{ .mode = .always, .depth = 3, .want = 3 },
        .{ .fields = ",\"loop_mode\":\"auto\"", .want = 2, .auto = true },
        .{ .mode = .auto, .depth = 2, .want = 2, .auto = true },
        .{ .mode = .auto, .fields = ",\"loop_depth\":2", .want = 2 },
        .{ .mode = .auto, .fields = ",\"loop_depth\":3", .want = 3 },
        .{ .mode = .auto, .fields = ",\"loop_mode\":\"always\"", .want = 2 },
        .{ .fields = ",\"loop_mode\":\"auto\",\"loop_depth\":2", .want = 2 },
        .{ .fields = ",\"loop_mode\":\"auto\",\"chat_template_kwargs\":{\"loop_depth\":3}", .want = 3 },
        .{ .fields = ",\"loop_mode\":\"auto\",\"chat_template_kwargs\":{\"enable_thinking\":false}", .want = 1 },
        .{ .fields = ",\"chat_template_kwargs\":{\"loop_mode\":\"always\",\"enable_thinking\":false}", .want = 2 },
        .{ .depth = 3, .fields = ",\"chat_template_kwargs\":{\"loop_mode\":\"auto\"}", .want = 3, .auto = true },
        .{ .mode = .always, .depth = 3, .fields = ",\"loop_mode\":\"off\",\"chat_template_kwargs\":{\"loop_mode\":\"always\"}", .want = 1 },
        .{ .fields = ",\"loop_mode\":\"off\",\"chat_template_kwargs\":{\"loop_depth\":3}", .want = 3 },
        .{ .fields = ",\"loop_mode\":\"always\",\"loop_depth\":1", .want = 1 },
        .{ .fields = ",\"loop_mode\":true,\"stream\":true", .want = null },
        .{ .fields = ",\"loop_mode\":null,\"loop_depth\":1", .want = null },
        .{ .fields = ",\"chat_template_kwargs\":{\"loop_mode\":\"sometimes\"}", .want = null },
        .{ .max_depth = 1, .fields = ",\"loop_mode\":\"auto\"", .want = null },
        .{ .max_depth = 1, .fields = ",\"loop_mode\":\"auto\",\"reasoning_effort\":\"none\"", .want = 1 },
        .{ .max_depth = 1, .fields = ",\"loop_mode\":\"always\",\"reasoning_effort\":\"none\"", .want = null },
    }) |case| {
        srv.config.loop = .{ .mode = case.mode, .defaults = .{ .depth = case.depth }, .max_depth = case.max_depth };
        backend.loop_depth = null;
        const body = try std.mem.concat(a, u8, &.{ "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]", case.fields, "}" });
        defer a.free(body);
        const reply = try exchange(srv, "/v1/chat/completions", body);
        defer a.free(reply.body);
        try std.testing.expectEqual(@as(u16, if (case.want != null) 200 else 400), reply.status);
        try std.testing.expectEqual(case.want, backend.loop_depth);
        if (case.want == null) {
            try std.testing.expect(std.mem.indexOf(u8, reply.body, "invalid_request_error") != null);
        } else {
            try std.testing.expectEqual(case.auto, backend.loop_auto);
            try std.testing.expectEqual(if (case.auto) srv.think_close_end else null, backend.think_end);
            try std.testing.expect(!backend.guarded);
        }
    }

    srv.config.loop = .{ .defaults = .{ .depth = 1 }, .max_depth = 3 };
    backend.loop_depth = null;
    const response = try exchange(srv, "/v1/responses",
        \\{"input":"hi","store":false,"loop_mode":"always"}
    );
    defer a.free(response.body);
    try std.testing.expectEqual(200, response.status);
    try std.testing.expectEqual(2, backend.loop_depth.?);
    try std.testing.expect(!backend.loop_auto);

    srv.config.loop = .{ .mode = .auto, .max_depth = 3 };
    for ([_]struct { route: []const u8, body: []const u8 }{
        .{ .route = "/v1/responses", .body =
        \\{"input":"hi","store":false,"loop_mode":"auto"}
        },
        .{ .route = "/v1/messages", .body =
        \\{"model":"m","max_tokens":4,"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"enabled"}}
        },
    }) |case| {
        backend.loop_depth = null;
        const reply = try exchange(srv, case.route, case.body);
        defer a.free(reply.body);
        try std.testing.expectEqual(200, reply.status);
        try std.testing.expectEqual(2, backend.loop_depth.?);
        try std.testing.expect(backend.loop_auto and !backend.guarded);
        try std.testing.expectEqual(srv.think_close_end, backend.think_end);
    }
}
