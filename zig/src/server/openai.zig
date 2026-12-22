//! POST /v1/chat/completions and /v1/completions, JSON or SSE, as ``server.http`` answers them.
const std = @import("std");
const json = @import("json.zig");
const errors = @import("errors.zig");
const fields = @import("fields.zig");
const chat = @import("chat.zig");
const compact = @import("compact.zig");
const grammar = @import("grammar.zig");
const messages = @import("messages.zig");
const tool_specs = @import("tool_specs.zig");
const tool_parse = @import("tool_parse.zig");
const tool_stream = @import("tool_stream.zig");
const reply_text = @import("reply_text.zig");
const ids = @import("ids.zig");
const log = @import("log.zig");
const request_log = @import("request_log.zig");
const sse = @import("sse.zig");
const http_body = @import("http_body.zig");
const routes = @import("routes.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Value = json.Value;
const Cx = errors.Cx;
const Allocator = std.mem.Allocator;

/// Where a chat reply goes: the client's socket, or a Responses or Messages translation of it.
pub const Out = struct {
    ctx: *anyopaque,
    vt: *const VTable,

    pub const VTable = struct {
        /// 200 with text/event-stream: the stream's head.
        open: *const fn (ctx: *anyopaque) error{Closed}!void,
        /// One ``data:`` payload; null is ``[DONE]``.
        event: *const fn (ctx: *anyopaque, payload: ?Value) error{Closed}!void,
        /// A whole JSON reply.
        reply: *const fn (ctx: *anyopaque, status: u16, payload: Value) void,
        /// A keep-alive the stream sends while nothing else is; optional.
        ping: ?*const fn (ctx: *anyopaque) error{Closed}!void = null,
        /// Only a direct chat client understands an empty chat delta as a ping.
        data_keepalive: bool = false,
    };
};

/// POST /v1/chat/completions or /v1/completions, read from the client and answered to it.
pub fn post(srv: *Server, conn: *Conn, a: Allocator, is_chat: bool) void {
    var cx: Cx = .{ .a = a };
    const body = http_body.readJson(conn, &cx) catch {
        const err = errorBody(a, &cx, if (is_chat) "messages" else "prompt") catch return;
        return routes.sendValue(conn, a, cx.status(), wrapError(a, err) catch return);
    };
    var client: ClientOut = .{ .conn = conn, .a = a };
    run(srv, a, client.out(), .{ .conn = conn }, is_chat, body);
}

/// A chat reply written straight to the client.
const ClientOut = struct {
    conn: *Conn,
    a: Allocator,

    fn out(c: *ClientOut) Out {
        return .{ .ctx = c, .vt = &.{ .open = open, .event = event, .reply = reply, .ping = ping, .data_keepalive = true } };
    }

    fn open(ctx: *anyopaque) error{Closed}!void {
        const c: *ClientOut = @ptrCast(@alignCast(ctx));
        return sse.open(c.conn);
    }

    fn ping(ctx: *anyopaque) error{Closed}!void {
        const c: *ClientOut = @ptrCast(@alignCast(ctx));
        return sse.comment(c.conn, "ping");
    }

    fn event(ctx: *anyopaque, payload: ?Value) error{Closed}!void {
        const c: *ClientOut = @ptrCast(@alignCast(ctx));
        return if (payload) |p| sse.data(c.conn, c.a, p) else sse.done(c.conn);
    }

    fn reply(ctx: *anyopaque, status: u16, payload: Value) void {
        const c: *ClientOut = @ptrCast(@alignCast(ctx));
        routes.sendValue(c.conn, c.a, status, payload);
    }
};

/// Whether the client has gone, read between rounds (Python's socket_cancellation).
pub const Gone = struct {
    conn: *Conn,
    pub fn check(g: Gone) bool {
        return g.conn.peerGone();
    }
};

/// ``error_body``: OpenAI's error object, with param and code where clients key on them.
pub fn errorBody(a: Allocator, cx: *const Cx, param: ?[]const u8) Allocator.Error!Value {
    const o = try json.newObject(a);
    try o.put(a, "message", .{ .string = cx.message });
    if (cx.kind == .other or cx.kind == .server) return .{ .object = o };
    try o.put(a, "type", .{ .string = "invalid_request_error" });
    if (cx.kind == .context_length) {
        try o.put(a, "param", if (param) |p| .{ .string = p } else .null);
        try o.put(a, "code", .{ .string = "context_length_exceeded" });
    }
    return .{ .object = o };
}

pub fn wrapError(a: Allocator, body: Value) Allocator.Error!Value {
    const o = try json.newObject(a);
    try o.put(a, "error", body);
    return .{ .object = o };
}

/// The id a reply names: the one asked for when this endpoint answers to it, else the served name.
pub fn replyModel(srv: *const Server, body: Value) []const u8 {
    if (body.get("model")) |m| if (m == .string) for (srv.config.model_ids) |known| if (std.mem.eql(u8, known, m.string)) return m.string;
    return srv.config.served_name;
}

const Plan = struct {
    input: chat.Input,
    prediction: ?@import("prediction.zig").Content,
    stream: bool,
    separate_usage: bool,
    policy: tool_stream.Policy,
    named: []const u8,
};

/// Everything checked before a reply starts (a refusal here is a 400 with no stream opened).
fn plan(srv: *Server, cx: *Cx, is_chat: bool, raw: Value) errors.Refused!Plan {
    const body = try fields.parseNumbers(cx, raw);
    try fields.validateModalities(cx, body);
    const logprobs = try fields.probabilityOptions(cx, body, is_chat, srv.info.logprobs);
    if (srv.config.request_log) |path| request_log.append(cx.a, path, body);
    var input: chat.Input = .{ .fields = undefined, .logprobs = logprobs };
    // an engine with vision takes image parts: their placeholders in the text, their bytes in input.images
    var images: messages.Images = .{ .placeholder = if (srv.info.vision) |v| v.placeholder else "" };
    const take: ?*messages.Images = if (srv.info.vision != null) &images else null;
    // the client's text stays text: a control token's spelling in it does not become the token (issue #21)
    if (is_chat) {
        input.messages = try messages.normalizeImages(cx, try messages.maskControls(cx.a, srv.text, body.get("messages")), "system", srv.needs_user_after_tool, take);
        const choice = body.get("tool_choice");
        const specs = try tool_specs.rendered(cx, try messages.maskControls(cx.a, srv.text, body.get("tools")), choice);
        if (tool_specs.choiceDisables(choice)) input.prompt_tools = specs else input.tools = specs;
    } else if (body.get("messages")) |m| if (m == .array and m.array.len > 0) {
        input.messages = try messages.normalizeImages(cx, (try messages.maskControls(cx.a, srv.text, m)).?, "system", srv.needs_user_after_tool, take);
    };
    input.images = images.list.items;
    const prediction = if (is_chat and srv.config.copy_prediction and input.images.len == 0)
        @import("prediction.zig").Content.parse(body.get("prediction") orelse .null)
    else
        null;
    if (!is_chat and input.messages.array.len == 0) input.prompt = try legacyPrompt(srv, cx, body.get("prompt"));
    input.token_ids = if (body.get("return_token_ids")) |v| v.truthy() else false;
    // ``body.get("max_tokens") or body.get("max_completion_tokens")``: both are ints or None by now
    const first = body.get("max_tokens");
    const max = if (first != null and first.?.truthy()) first else body.get("max_completion_tokens");
    input.max_tokens = if (max) |m| switch (m) {
        .int => |t| m.int64() orelse (if (t[0] == '-') @as(i64, -1) else std.math.maxInt(i32)),
        .null => null,
        else => 0,
    } else null;
    if (body.get("temperature")) |t| if (t.truthy()) {
        input.temperature = if (t == .float) t.float else std.fmt.parseFloat(f64, t.int) catch 0;
    };
    const sampling = try json.newObject(cx.a);
    for ([_][]const u8{ "temperature", "top_p", "top_k", "min_p", "seed", "priority", "draft", "thinking_budget", "ignore_eos", "stop", "chat_template_kwargs" } ++ grammar.fields ++ fields.control_fields ++ @import("server.zig").loop_fields) |k| if (body.get(k)) |v| try sampling.put(cx.a, k, v);
    if (body.get("r63b")) |v| try sampling.put(cx.a, "r63b", v);
    try grammar.refusal(cx, body);
    if (input.tools.len > 0 and try tool_specs.choiceRequiresCall(cx.a, body.get("tool_choice"))) try sampling.put(cx.a, "tool_call_required", .{ .bool = true });
    const thinking = try fields.thinkingFields(cx, body, srv.effort_levels);
    if (thinking.effort) |e| try sampling.put(cx.a, "reasoning_effort", .{ .string = e });
    if (thinking.enable) |on| try sampling.put(cx.a, "enable_thinking", .{ .bool = on });
    input.fields = .{ .object = sampling };
    var policy: tool_stream.Policy = .{};
    if (body.field("parallel_tool_calls")) |p| {
        if (p != .bool) return cx.refuse("parallel_tool_calls must be a boolean");
        policy.single = !p.bool;
    }
    const options = body.get("stream_options");
    return .{
        .input = input,
        .prediction = prediction,
        .stream = if (body.get("stream")) |s| s.truthy() else false,
        .separate_usage = options != null and options.? == .object and json.truthyField(options.?, "include_usage"),
        .policy = policy,
        .named = replyModel(srv, body),
    };
}

/// A completion's prompt as the model reads it: token ids as given, anything else as text.
fn legacyPrompt(srv: *Server, cx: *Cx, prompt: ?Value) errors.Refused!chat.Prompt {
    const p = prompt orelse return .{ .text = "" };
    if (p == .array and p.array.len > 0 and allInts(p.array)) {
        const vocab = srv.text.vocabSize();
        const out = try cx.a.alloc(u32, p.array.len);
        for (p.array, out) |t, *slot| {
            const n = if (t == .int) t.int64() else null;
            if (n == null or n.? < 0 or n.? >= vocab) return cx.fail(.request, "prompt token ids must be integers in the valid range 0 to {d}", .{@as(i64, vocab) - 1});
            slot.* = @intCast(n.?);
        }
        return .{ .ids = out };
    }
    return .{ .text = try promptText(srv, cx, p) };
}

fn allInts(items: []const Value) bool {
    for (items) |t| if (t != .int and t != .bool) return false;
    return true;
}

fn promptText(srv: *Server, cx: *Cx, p: Value) errors.Refused![]const u8 {
    switch (p) {
        .string => |s| return s,
        .null => return "",
        .array => |items| {
            if (allInts(items)) {
                const toks = try cx.a.alloc(u32, items.len);
                for (items, toks) |t, *slot| slot.* = if (t == .bool) @intFromBool(t.bool) else @intCast(@max(0, t.int64() orelse 0));
                return srv.text.decode(cx.a, toks) catch return error.OutOfMemory;
            }
            var parts: std.ArrayList([]const u8) = .empty;
            for (items) |item| try parts.append(cx.a, try promptText(srv, cx, item));
            return std.mem.join(cx.a, "\n", parts.items);
        },
        else => return tool_specs.pyStr(cx.a, p),
    }
}

/// The chat or completion reply to ``raw`` (already decoded), written to ``out``.
pub fn run(srv: *Server, a: Allocator, out: Out, gone: Gone, is_chat: bool, raw: Value) void {
    const field: []const u8 = if (is_chat) "messages" else "prompt";
    const id = ids.make(a, if (is_chat) "chatcmpl-" else "cmpl-", 32) catch return;
    var cx: Cx = .{ .a = a };
    var p = plan(srv, &cx, is_chat, raw) catch |e| {
        if (e == error.OutOfMemory) cx.message = "out of memory";
        logRefused(id, cx.message);
        const body = (if (cx.kind == .other) errorOther(a, cx.message) else errorBody(a, &cx, field)) catch return;
        out.vt.reply(out.ctx, cx.status(), wrapError(a, body) catch return);
        return;
    };
    if (p.prediction) |prediction| {
        const ticket = srv.gate.enter(srv.io, srv.gate.need(prediction.size), gone) catch return;
        defer srv.gate.leave(srv.io, ticket);
        p.input.prediction = prediction.tokens(srv.gpa, a, srv.text) catch {
            cx.message = "out of memory";
            out.vt.reply(out.ctx, 500, wrapError(a, errorOther(a, cx.message) catch return) catch return);
            return;
        };
    }
    p.input.id = id;
    var r: Run = .{ .srv = srv, .a = a, .out = out, .is_chat = is_chat, .plan = p, .id = id, .created = std.Io.Clock.real.now(srv.io).toSeconds() };
    if (p.stream) r.stream(gone, field) else r.whole(gone, field);
}

/// Why a request got an error reply, logged before it: its access line shows only the status.
fn logRefused(id: []const u8, message: []const u8) void {
    var buf: [1400]u8 = undefined;
    log.line("{s}", .{log.refused(&buf, id, message)});
}

fn errorOther(a: Allocator, message: []const u8) Allocator.Error!Value {
    const o = try json.newObject(a);
    try o.put(a, "message", .{ .string = message });
    return .{ .object = o };
}

const TokenLogprob = @import("engine_api").TokenLogprob;
const Run = struct {
    srv: *Server,
    a: Allocator,
    out: Out,
    is_chat: bool,
    plan: Plan,
    id: []const u8,
    created: i64,
    streamed_prose: bool = false,
    prose_sent: std.ArrayList(u8) = .empty, // the content a tool stream sent

    pending_probs: []const TokenLogprob = &.{},
    sent_probs: usize = 0,
    text_offset: usize = 0,

    fn tokenBytes(r: *Run, id: u32) ?[]const u8 {
        const vocab = &r.srv.vocab.?;
        if (id >= vocab.tokens.len or vocab.tokens[id].len == 0) return null;
        return vocab.tokens[id];
    }

    fn tokenEntry(r: *Run, id: u32, lp: f64) Allocator.Error!*json.Object {
        const a = r.a;
        const obj = try json.newObject(a);
        try obj.put(a, "token", .{ .string = try r.srv.text.decode(a, &.{id}) });
        try obj.put(a, "logprob", .{ .float = lp });
        if (r.tokenBytes(id)) |bytes| {
            const list = try a.alloc(Value, bytes.len);
            for (list, bytes) |*v, b| v.* = try json.intValue(a, b);
            try obj.put(a, "bytes", .{ .array = list });
        } else try obj.put(a, "bytes", .null);
        return obj;
    }

    fn probabilities(r: *Run, rows: []const TokenLogprob) Allocator.Error!Value {
        const a = r.a;
        const result = try json.newObject(a);
        if (r.is_chat) {
            const content = try a.alloc(Value, rows.len);
            for (rows, content) |*p, *slot| {
                const obj = try r.tokenEntry(p.token, p.logprob);
                const top = try a.alloc(Value, p.top_len);
                for (top, 0..) |*entry, i| entry.* = .{ .object = try r.tokenEntry(p.top_tokens[i], p.top_logprobs[i]) };
                try obj.put(a, "top_logprobs", .{ .array = top });
                slot.* = .{ .object = obj };
            }
            try result.put(a, "content", .{ .array = content });
        } else {
            const offsets = try a.alloc(Value, rows.len);
            const lps = try a.alloc(Value, rows.len);
            const tokens = try a.alloc(Value, rows.len);
            const alternatives = r.plan.input.logprobs.top_k > 0;
            const top = try a.alloc(Value, if (alternatives) rows.len else 0);
            for (rows, 0..) |*p, i| {
                const token = try r.srv.text.decode(a, &.{p.token});
                offsets[i] = try json.intValue(a, r.text_offset);
                r.text_offset += (r.tokenBytes(p.token) orelse token).len;
                tokens[i] = .{ .string = token };
                lps[i] = .{ .float = p.logprob };
                if (alternatives) {
                    const map = try json.newObject(a);
                    for (0..p.top_len) |j| {
                        const key = try r.srv.text.decode(a, &.{p.top_tokens[j]});
                        if (!map.contains(key)) try map.put(a, key, .{ .float = p.top_logprobs[j] });
                    }
                    top[i] = .{ .object = map };
                }
            }
            try result.put(a, "text_offset", .{ .array = offsets });
            try result.put(a, "token_logprobs", .{ .array = lps });
            try result.put(a, "tokens", .{ .array = tokens });
            try result.put(a, "top_logprobs", if (alternatives) .{ .array = top } else .null);
        }
        return .{ .object = result };
    }

    fn visibleRows(r: *Run, rows: []const TokenLogprob, text: []const u8) Allocator.Error![]const TokenLogprob {
        var n: usize = 0;
        var bytes: usize = 0;
        while (n < rows.len and bytes < text.len) : (n += 1) {
            const id = rows[n].token;
            bytes += (r.tokenBytes(id) orelse try r.srv.text.decode(r.a, &.{id})).len;
        }
        return rows[0..n];
    }

    fn chunk(r: *Run, delta: ?Value, finish: ?[]const u8) Allocator.Error!Value {
        return r.buildChunk(delta, finish, r.plan.input.logprobs.enabled);
    }

    fn buildChunk(r: *Run, delta: ?Value, finish: ?[]const u8, with_probs: bool) Allocator.Error!Value {
        const a = r.a;
        const o = try json.newObject(a);
        try o.put(a, "id", .{ .string = r.id });
        try o.put(a, "object", .{ .string = if (r.is_chat) "chat.completion.chunk" else "text_completion" });
        try o.put(a, "created", try json.intValue(a, r.created));
        try o.put(a, "model", .{ .string = r.plan.named });
        const choice = try json.newObject(a);
        try choice.put(a, "index", .{ .int = "0" });
        if (r.is_chat) {
            const d: Value = if (delta) |v| (if (v == .object) v else if (v.string.len > 0) try chat.deltaOf(a, "content", v.string) else .{ .object = try json.newObject(a) }) else .{ .object = try json.newObject(a) };
            try choice.put(a, "delta", d);
            try choice.put(a, "finish_reason", if (finish) |f| .{ .string = f } else .null);
        } else {
            try choice.put(a, "text", delta orelse .{ .string = "" });
            try choice.put(a, "finish_reason", if (finish) |f| .{ .string = f } else .null);
            try choice.put(a, "logprobs", .null);
        }
        if (with_probs) {
            const text = if (delta) |d| d.str() orelse d.strField("content") orelse "" else "";
            const rows = try r.visibleRows(r.pending_probs[r.sent_probs..], text);
            try choice.put(a, "logprobs", if (text.len == 0) .null else try r.probabilities(rows));
            r.sent_probs += rows.len;
        }
        const list = try a.alloc(Value, 1);
        list[0] = .{ .object = choice };
        try o.put(a, "choices", .{ .array = list });
        return .{ .object = o };
    }

    fn emit(r: *Run, payload: Value) error{Closed}!void {
        return r.out.vt.event(r.out.ctx, payload);
    }

    fn usage(r: *Run, reply: *const chat.Reply) Allocator.Error!Value {
        const a = r.a;
        const o = try json.newObject(a);
        try o.put(a, "prompt_tokens", try json.intValue(a, reply.prompt_tokens));
        try o.put(a, "completion_tokens", try json.intValue(a, reply.completion_tokens));
        try o.put(a, "total_tokens", try json.intValue(a, reply.prompt_tokens + reply.completion_tokens));
        const cached = try json.newObject(a);
        try cached.put(a, "cached_tokens", try json.intValue(a, reply.cached_tokens));
        try o.put(a, "prompt_tokens_details", .{ .object = cached });
        const thought = try json.newObject(a);
        try thought.put(a, "reasoning_tokens", try json.intValue(a, reply.reasoning_tokens));
        try o.put(a, "completion_tokens_details", .{ .object = thought });
        return .{ .object = o };
    }

    /// ``response_extras``: exact_mode, the matched stop, the runtime and the draft counters.
    fn extras(r: *Run, o: *json.Object, reply: *const chat.Reply) Allocator.Error!void {
        try o.put(r.a, "exact_mode", .{ .string = "exact" });
        if (reply.stop_sequence) |s| try o.put(r.a, "stop_sequence", .{ .string = s });
        try o.put(r.a, "tensorfold", reply.runtime);
        try o.put(r.a, "speculative", reply.speculative);
    }

    /// ``ToolCallPolicy.finish``: the reply's calls parsed out of its content.
    fn attachCalls(r: *Run, reply: *chat.Reply) Allocator.Error!?[]Value {
        const tools = r.plan.input.tools;
        if (tools.len == 0 or reply.structured) return null;
        const parsed = try tool_parse.parseExcept(r.a, reply.content, tools, r.plan.policy.maxCalls(), reply.literals);
        const calls = parsed.calls orelse {
            if (r.plan.policy.single) reply.content = try r.plan.policy.parsedContent(r.a, parsed.content);
            return null;
        };
        reply.content = try r.plan.policy.parsedContent(r.a, parsed.content);
        reply.finish_reason = "tool_calls";
        if (r.plan.policy.single) reply.tool_calls_streamed = false;
        return if (r.plan.policy.single and calls.len > 1) calls[0..1] else calls;
    }

    fn fail(r: *Run, cx: *const Cx, field: []const u8) void {
        const a = r.a;
        const kind_ok = cx.kind != .other and cx.kind != .server;
        const body = (if (kind_ok) errorBody(a, cx, field) else errorOther(a, cx.message)) catch return;
        r.out.vt.reply(r.out.ctx, if (kind_ok) 400 else 500, wrapError(a, body) catch return);
    }

    /// A reply that ended before anything was sent: a refusal's 400, a failure's 500, nothing when the client left.
    fn unsent(r: *Run, cx: *Cx, e: chat.Failure, field: []const u8) void {
        switch (e) {
            error.Cancelled => {},
            error.OutOfMemory => r.fail(&.{ .a = r.a, .kind = .server, .message = "out of memory" }, field),
            error.Failed => r.fail(&.{ .a = r.a, .kind = .server, .message = "the reply failed" }, field),
            error.Refused => {
                if (cx.kind == .other) cx.kind = .server;
                if (cx.kind != .server) logRefused(r.id, cx.message); // a 500 is a failure, not a refusal
                r.fail(cx, field);
            },
        }
    }

    /// A context-window refusal on a stream: the role chunk when there are no tools, then the error event and [DONE].
    fn streamedContext(r: *Run, cx: *const Cx, tools: bool, field: []const u8) void {
        const a = r.a;
        r.out.vt.open(r.out.ctx) catch return;
        if (!tools and r.is_chat) r.emit(r.chunk(roleDelta(a) catch return, null) catch return) catch return;
        logRefused(r.id, cx.message);
        const body = errorBody(a, cx, field) catch return;
        r.emit(wrapError(a, body) catch return) catch return;
        r.out.vt.event(r.out.ctx, null) catch {};
    }

    fn whole(r: *Run, gone: Gone, field: []const u8) void {
        const a = r.a;
        var cx: Cx = .{ .a = a };
        var reply = chat.run(r.srv, &cx, r.plan.input, null, gone) catch |e| return r.unsent(&cx, e, field);
        const calls = r.attachCalls(&reply) catch return;
        const o = json.newObject(a) catch return;
        r.wholeBody(o, &reply, calls) catch return;
        r.out.vt.reply(r.out.ctx, 200, .{ .object = o });
    }

    fn wholeBody(r: *Run, o: *json.Object, reply: *const chat.Reply, calls: ?[]Value) Allocator.Error!void {
        const a = r.a;
        try o.put(a, "id", .{ .string = r.id });
        try o.put(a, "object", .{ .string = if (r.is_chat) "chat.completion" else "text_completion" });
        try o.put(a, "created", try json.intValue(a, r.created));
        try o.put(a, "model", .{ .string = r.plan.named });
        const choice = try json.newObject(a);
        try choice.put(a, "index", .{ .int = "0" });
        if (r.is_chat) {
            const message = try json.newObject(a);
            try message.put(a, "role", .{ .string = "assistant" });
            // the text before the calls is the reply's too (DeepSeek-V4.1's reference parser keeps it as the content)
            try message.put(a, "content", if (calls != null and reply.content.len == 0) .null else .{ .string = reply.content });
            if (reply.reasoning) |t| if (t.len > 0) try message.put(a, "reasoning_content", .{ .string = t });
            if (calls) |c| try message.put(a, "tool_calls", .{ .array = c });
            try choice.put(a, "message", .{ .object = message });
            try choice.put(a, "finish_reason", .{ .string = reply.finish_reason });
        } else {
            try choice.put(a, "text", .{ .string = reply.content });
            try choice.put(a, "finish_reason", .{ .string = reply.finish_reason });
            try choice.put(a, "logprobs", .null);
        }
        const list = try a.alloc(Value, 1);
        list[0] = .{ .object = choice };
        try o.put(a, "choices", .{ .array = list });
        if (r.plan.input.logprobs.enabled) try choice.put(a, "logprobs", try r.probabilities(try r.visibleRows(reply.logprobs, reply.content)));
        try o.put(a, "usage", try r.usage(reply));
        try r.extras(o, reply);
    }

    const StreamSink = struct {
        run: *Run,
        tools: bool,

        fn noteProbs(ctx: *anyopaque, rows: []const TokenLogprob) void {
            const s: *StreamSink = @ptrCast(@alignCast(ctx));
            s.run.pending_probs = rows;
        }
        fn ping(ctx: *anyopaque) error{Closed}!void {
            const s: *StreamSink = @ptrCast(@alignCast(ctx));
            const r = s.run;
            // Bypass prose, the tool policy and probability accounting, even before the role.
            if (r.is_chat and r.srv.config.sse_data_keepalive_s > 0 and r.out.vt.data_keepalive)
                return r.emit(r.buildChunk(null, null, false) catch return error.Closed);
            if (s.run.out.vt.ping) |p| return p(s.run.out.ctx);
        }

        fn call(ctx: *anyopaque, delta: Value) error{Closed}!bool {
            const s: *StreamSink = @ptrCast(@alignCast(ctx));
            const r = s.run;
            if (!s.tools) {
                if (!r.is_chat and delta != .string) return false; // completions stream text only
                try r.emit(r.chunk(delta, null) catch return error.Closed);
                return true;
            }
            const filtered = r.policyDelta(delta) catch return error.Closed;
            const d = filtered orelse return false;
            return s.send(d);
        }

        fn literal(ctx: *anyopaque, delta: Value) error{Closed}!bool {
            const s: *StreamSink = @ptrCast(@alignCast(ctx));
            const pending = s.run.plan.policy.flush();
            if (pending.len > 0) _ = try s.send(.{ .string = pending });
            return s.send(delta);
        }

        fn send(s: *StreamSink, d: Value) error{Closed}!bool {
            const r = s.run;
            try r.prose();
            r.prose_sent.appendSlice(r.a, if (d == .string) d.string else d.strField("content") orelse "") catch return error.Closed;
            try r.emit(r.chunk(d, null) catch return error.Closed);
            return true;
        }
    };

    /// The one-call policy on a streamed delta: text filtered, tool_calls dropped; null when nothing is left.
    fn policyDelta(r: *Run, delta: Value) Allocator.Error!?Value {
        if (!r.plan.policy.single) return if (delta.truthy()) delta else null;
        if (delta == .string) {
            const t = try r.plan.policy.text(r.a, delta.string);
            return if (t.len > 0) Value{ .string = t } else null;
        }
        const o = try json.newObject(r.a);
        var content: ?[]const u8 = null;
        for (delta.object.keys(), delta.object.values()) |k, v| {
            if (std.mem.eql(u8, k, "tool_calls")) continue;
            if (std.mem.eql(u8, k, "content") and v == .string) {
                content = v.string;
                continue;
            }
            try o.put(r.a, k, v);
        }
        if (content) |c| {
            const t = try r.plan.policy.text(r.a, c);
            if (t.len > 0) try o.put(r.a, "content", .{ .string = t });
        }
        return if (o.count() > 0) Value{ .object = o } else null;
    }

    /// ``stands``: the client has a call it can read whole; ``matched``: every call that went out is the parse's.
    const Settled = struct { stands: bool, matched: bool };

    /// The DSML calls a stream sent as they decoded, checked against the reply's parse. When the sent
    /// calls are the parse's first ones (same names, the same arguments byte for byte, each closed), the parse's other calls
    /// (another call form after the blocks) follow under the next indexes. Otherwise the parse dropped or changed what went
    /// out (the reply ended inside a block, the parse rejects an invoke, a repeated parameter): nothing more of the calls
    /// goes out, no brace closes what the parse rejects, and the content goes on to the parse's content.
    fn settle(r: *Run, reply: *const chat.Reply, sent: []const tool_stream.SentCall, calls: ?[]Value) Allocator.Error!Settled {
        const a = r.a;
        const parsed = calls orelse &.{};
        var stands = false;
        for (sent) |c| if (c.closed and !c.held) {
            if (try json.parseText(a, c.arguments.items) == .ok) stands = true;
        };
        const matched = tool_stream.matchedPrefix(sent, parsed);
        const k = matched.sent;
        if (k == sent.len) {
            for (try tool_parse.deltas(a, parsed[matched.parsed..])) |d| {
                const one = d.get("tool_calls").?.array[0];
                try one.object.put(a, "index", try json.intValue(a, k + @as(usize, @intCast(one.get("index").?.int64().?))));
                r.emit(try r.chunk(d, null)) catch return .{ .stands = true, .matched = true };
                stands = true;
            }
            return .{ .stands = stands, .matched = true };
        }
        log.line("warning: {s}: the streamed tool call {d} is not the reply's parse ({d} sent, {d} parsed); its content follows the parse", .{ r.id, k, sent.len, parsed.len });
        try r.contentRest(reply);
        return .{ .stands = stands, .matched = false };
    }

    /// The parse's content past the prose that streamed, when it starts with that prose: a block the stream hid that the
    /// parse keeps as text (one the reply never closed).
    fn contentRest(r: *Run, reply: *const chat.Reply) Allocator.Error!void {
        const sent = r.prose_sent.items;
        const shown = reply_text.pyLstrip(sent); // a parsed content starts stripped
        const rest = if (std.mem.startsWith(u8, reply.content, sent))
            reply.content[sent.len..]
        else if (std.mem.startsWith(u8, reply.content, shown))
            reply.content[shown.len..]
        else
            return;
        if (reply_text.pyStrip(rest).len == 0) return;
        r.prose() catch return;
        try r.prose_sent.appendSlice(r.a, rest);
        r.emit(try r.chunk(.{ .string = rest }, null)) catch return;
    }

    /// The assistant role before the first prose of a tool-using stream.
    fn prose(r: *Run) error{Closed}!void {
        if (r.streamed_prose) return;
        r.streamed_prose = true;
        const role = roleDelta(r.a) catch return error.Closed;
        return r.emit(r.chunk(role, null) catch return error.Closed);
    }

    fn stream(r: *Run, gone: Gone, field: []const u8) void {
        const a = r.a;
        const tools = r.plan.input.tools.len > 0;
        var cx: Cx = .{ .a = a };
        // a context-window refusal is reported inside the stream; every other refusal is still a 400 before it opens
        var compaction: ?compact.Stamp = null;
        const prepared = if (r.srv.config.compact_at == null) chat.prepare(r.srv, &cx, r.plan.input, gone) catch |e| {
            if (e == error.Refused and cx.kind == .context_length) return r.streamedContext(&cx, tools, field);
            return r.unsent(&cx, e, field);
        } else blk: {
            const ready = compact.prepare(r.srv, &cx, r.plan.input, gone) catch |e| {
                if (e == error.Refused and cx.kind == .context_length) return r.streamedContext(&cx, tools, field);
                return r.unsent(&cx, e, field);
            };
            compaction = ready.stamp;
            break :blk ready.prepared;
        };
        var handed = false; // generate gives the preparing count back from here on
        defer if (!handed) chat.release(r.srv, prepared.preparing);
        r.out.vt.open(r.out.ctx) catch return;
        if (!tools and r.is_chat) r.emit(r.chunk(roleDelta(a) catch return, null) catch return) catch return;
        var sink_state: StreamSink = .{ .run = r, .tools = tools };
        handed = true;
        var reply = chat.generate(r.srv, &cx, prepared, .{
            .ctx = &sink_state,
            .call = StreamSink.call,
            .literal = if (r.plan.policy.single) StreamSink.literal else null,
            .probabilities = if (r.plan.input.logprobs.enabled) StreamSink.noteProbs else null,
            .ping = StreamSink.ping,
            .calls_live = !r.plan.policy.single,
        }, gone) catch |e| {
            switch (e) {
                error.Cancelled => return,
                error.Refused => if (cx.kind != .other and cx.kind != .server) {
                    logRefused(r.id, cx.message);
                    const body = errorBody(a, &cx, field) catch return;
                    r.emit(wrapError(a, body) catch return) catch return;
                    r.out.vt.event(r.out.ctx, null) catch {};
                    return;
                },
                else => {},
            }
            const message = if (e == error.Refused) cx.message else if (e == error.OutOfMemory) "out of memory" else "the reply failed";
            log.line("stream error: {s}", .{message});
            const err = json.newObject(a) catch return;
            err.put(a, "message", .{ .string = message }) catch return;
            err.put(a, "type", .{ .string = "server_error" }) catch return;
            r.emit(wrapError(a, .{ .object = err }) catch return) catch return;
            r.out.vt.event(r.out.ctx, null) catch {};
            return;
        };
        r.pending_probs = reply.logprobs;
        if (tools and reply.answer_deferred and r.srv.config.tool_stream == .live) {
            // a block read past a closer inside a value: its calls complete, and the parse's later calls follow, only when
            // the parse takes what went out; the rest of the answer as the live stream shows it, between the two
            const ended = reply.finish_reason;
            const raw = reply.content;
            const calls = r.attachCalls(&reply) catch return;
            const takes = tool_stream.parseTakes(reply.streamed_calls, calls orelse &.{});
            if (takes) for (reply.withheld) |d| r.emit(r.chunk(d, null) catch return) catch return;
            const view = reply_text.hideExcept(a, raw, reply.literals, true) catch return;
            const shown = r.prose_sent.items;
            // whitespace alone, before any prose and with calls made, stays held, as the live finish holds it
            const blank = shown.len == 0 and reply_text.pyStrip(view).len == 0;
            if (!blank and std.mem.startsWith(u8, view, shown) and view.len > shown.len) {
                r.prose() catch return;
                r.prose_sent.appendSlice(a, view[shown.len..]) catch return;
                r.emit(r.chunk(.{ .string = view[shown.len..] }, null) catch return) catch return;
            }
            const settled = r.settle(&reply, if (takes) reply.streamed_calls else reply.wire_calls, calls) catch return;
            if (!settled.stands or (!settled.matched and std.mem.eql(u8, ended, "length"))) reply.finish_reason = ended;
            if (std.mem.eql(u8, ended, "length")) {
                r.contentRest(&reply) catch return;
                reply.finish_reason = ended;
            }
        } else if (tools and reply.answer_deferred) {
            // the answer from its first call's opener on, held while the reply decoded, and its calls: the content and
            // calls a whole reply gets, after the prose that streamed
            const raw = reply.content; // the answer as the model wrote it; attachCalls makes it the parse's content
            const calls = r.attachCalls(&reply) catch return;
            const sent = r.prose_sent.items;
            const shown = reply_text.pyLstrip(sent); // a parsed content starts stripped
            const rest: ?[]const u8 = if (std.mem.startsWith(u8, reply.content, sent))
                reply.content[sent.len..]
            else if (std.mem.startsWith(u8, reply.content, shown))
                reply.content[shown.len..]
            else if (std.mem.startsWith(u8, shown, reply.content) and reply_text.pyStrip(shown[reply.content.len..]).len == 0)
                "" // and ends stripped: the stream sent the whitespace it ends in
            else
                null;
            // otherwise prose the content does not start with went out (markup the stream filter does not hide, or thinking
            // off, a Harmony split of the text): the rest as the filter shows the answer, as such a stream went on before
            const tail = rest orelse blk: {
                const view = r.plan.policy.content(a, reply_text.hideExcept(a, raw, reply.literals, false) catch return) catch return;
                log.line("warning: {s}: the streamed prose is not the start of the reply's content; the rest goes out as the stream filter shows it", .{r.id});
                break :blk if (std.mem.startsWith(u8, view, sent)) view[sent.len..] else "";
            };
            if (tail.len > 0) {
                r.prose() catch return;
                r.prose_sent.appendSlice(a, tail) catch return;
                r.emit(r.chunk(.{ .string = tail }, null) catch return) catch return;
            }
            if (calls) |cs| {
                // the role first, as before calls streamed: a stream's calls are the same events at the reply's end
                r.emit(r.chunk(roleDelta(a) catch return, null) catch return) catch return;
                const deltas = tool_parse.deltas(a, cs) catch return;
                for (deltas) |d| r.emit(r.chunk(d, null) catch return) catch return;
            }
        } else if (tools) {
            const ended = reply.finish_reason;
            // hold mode finishes as 0065 first did; live, a reply the length cut ends as cut, whatever calls it made
            const live = r.srv.config.tool_stream == .live;
            const cut = live and std.mem.eql(u8, ended, "length");
            const calls = r.attachCalls(&reply) catch return;
            const tail = r.plan.policy.flush();
            if (tail.len > 0) {
                r.prose() catch return;
                r.prose_sent.appendSlice(a, tail) catch return;
                r.emit(r.chunk(.{ .string = tail }, null) catch return) catch return;
            }
            if (!r.plan.policy.single and reply.streamed_calls.len > 0) {
                // the reply's own reason stands when the client has no whole call, or holds a call the parse rejects
                // in a reply cut by the length
                const settled = r.settle(&reply, reply.streamed_calls, calls) catch return;
                if (live and (!settled.stands or (!settled.matched and std.mem.eql(u8, ended, "length")))) reply.finish_reason = ended;
            } else if (calls != null and !reply.tool_calls_streamed) {
                r.emit(r.chunk(roleDelta(a) catch return, null) catch return) catch return;
                const deltas = tool_parse.deltas(a, calls.?) catch return;
                for (deltas) |d| r.emit(r.chunk(d, null) catch return) catch return;
            } else if (reply.content.len > 0 and !r.streamed_prose) {
                r.prose_sent.appendSlice(a, reply.content) catch return; // so the cut's recovery below sends none of it again
                r.emit(r.chunk(.{ .string = reply.content }, null) catch return) catch return;
            } else if (r.plan.policy.kept(reply.content, r.prose_sent.items)) |rest| {
                r.prose_sent.appendSlice(a, rest) catch return;
                r.emit(r.chunk(.{ .string = rest }, null) catch return) catch return;
            }
            if (cut) {
                r.contentRest(&reply) catch return;
                reply.finish_reason = ended;
            }
        }
        const last = r.chunk(.{ .string = "" }, if (reply.finish_reason.len > 0) reply.finish_reason else "length") catch return;
        if (compaction) |s| compact.stamp(&cx, &reply, s) catch return;
        r.extras(last.object, &reply) catch return;
        const use = r.usage(&reply) catch return;
        if (!r.plan.separate_usage) last.object.put(a, "usage", use) catch return;
        r.emit(last) catch return;
        if (r.plan.separate_usage) {
            const u = r.chunk(null, null) catch return;
            u.object.put(a, "choices", .{ .array = &.{} }) catch return;
            u.object.put(a, "usage", use) catch return;
            r.emit(u) catch return;
        }
        r.out.vt.event(r.out.ctx, null) catch {};
    }
};

fn roleDelta(a: Allocator) Allocator.Error!Value {
    return chat.deltaOf(a, "role", "assistant");
}

const GuardCapture = struct {
    const api = @import("engine_api");
    budget: u32 = 0,
    automatic: bool = false,
    stall: ?api.governor.Stall = null,
    hesitation: ?api.governor.Hesitation = null,
    fire: api.governor.Fire = .none,
    params: ?api.LoopRunParams = null,
    guard: bool = false,
    close: []const u32 = &.{},
    end: ?u32 = null,

    fn tokenId(_: *anyopaque, piece: []const u8) ?u32 {
        return if (std.mem.eql(u8, piece, "</think>")) 128822 else null;
    }

    fn submit(ctx: *anyopaque, id: api.Id, request: *const api.Request, sink: api.Sink) api.SubmitError!void {
        const c: *@This() = @ptrCast(@alignCast(ctx));
        c.budget = request.think_budget;
        c.automatic = request.budget_guard;
        c.stall = request.stall;
        c.hesitation = request.hesitation;
        c.params = request.loop_params;
        c.guard = request.think_collapse_guard;
        c.close = request.think_close; // owned by the server
        c.end = request.think_end;
        sink.event(sink.ctx, id, &.{ .prefilled = 0 });
        sink.event(sink.ctx, id, &.{ .tokens = &.{'x'} });
        sink.event(sink.ctx, id, &.{ .finished = .{ .reason = .stop, .stats = .{ .governor_fire = c.fire } } });
    }
    fn cancel(_: *anyopaque, _: api.Id) void {}
    fn info(_: *anyopaque) api.Info {
        return .{ .loop_max_depth = 4 };
    }
    fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }
    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
};

test "OpenAI routes submit the effective loop tuple and refuse invalid controls before streaming" {
    const harness = @import("late_system_test.zig");
    const api = @import("engine_api");
    var capture: GuardCapture = .{};
    const engine: api.Engine = .{ .ctx = &capture, .vtable = &.{ .submit = GuardCapture.submit, .cancel = GuardCapture.cancel, .info = GuardCapture.info, .status = GuardCapture.status, .memory = GuardCapture.memory } };
    var text: harness.DropLate = .{};
    var vocab = text.text().vtable.*;
    vocab.token_id = GuardCapture.tokenId;
    const gpa = std.testing.allocator;
    const srv = try Server.init(gpa, std.testing.io, engine, .{ .ctx = &text, .vtable = &vocab }, .{
        .served_name = "m",
        .model_ids = &.{"m"},
    }, null);
    defer srv.deinit();
    const chat_input = "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]";
    const close = [_]u32{ 10, 128822, 10, 10 };
    var env: std.process.Environ.Map = .init(gpa);
    defer env.deinit();
    for ([_]struct { escape: bool, fields: []const u8, want: bool }{
        .{ .escape = true, .fields = "\"loop_depth\":2", .want = true },
        .{ .escape = false, .fields = "\"loop_depth\":2", .want = false },
        .{ .escape = true, .fields = "\"loop_depth\":1", .want = false },
        .{ .escape = true, .fields = "\"loop_depth\":2,\"chat_template_kwargs\":{\"enable_thinking\":false}", .want = false },
    }) |case| {
        try env.put("TF_DS_LOOP_THINK_ESCAPE", if (case.escape) "1" else "0");
        srv.config.loop = try @import("serve.zig").configuredLoop(.{ .loop_dir = "/adapter", .loop_depth = "3", .loop_cd_omega = "0.3" }, &env, 4);
        const body = try std.fmt.allocPrint(gpa, "{{{s},\"thinking_budget\":0,{s}}}", .{ chat_input, case.fields });
        defer gpa.free(body);
        const got = try harness.exchange(srv, "/v1/chat/completions", body);
        defer gpa.free(got.body);
        try std.testing.expectEqual(@as(u16, 200), got.status);
        try std.testing.expectEqual(case.want, capture.guard);
        try std.testing.expectEqualSlices(u32, if (case.want) &close else &.{}, capture.close);
        try std.testing.expectEqual(@as(?u32, if (case.want) 128822 else null), capture.end);
    }
    const C = struct { path: []const u8 = "/v1/chat/completions", fields: []const u8, want: ?api.LoopRunParams };
    for ([_]C{
        .{ .fields = chat_input ++ ",\"loop_cd_space\":\"logits\",\"chat_template_kwargs\":{\"loop_cd_margin\":0.125}", .want = .{ .depth = 3, .cd_omega = 0.3, .cd_space = .logits, .cd_margin = 0.125 } },
        .{ .fields = chat_input ++ ",\"loop_depth\":1,\"loop_cd_space\":\"logits\",\"loop_cd_margin\":0.9", .want = .{} },
        .{ .fields = chat_input ++ ",\"loop_cd_omega\":0,\"loop_cd_space\":\"logits\",\"loop_cd_margin\":1", .want = .{ .depth = 3 } },
        .{ .fields = chat_input ++ ",\"loop_cd_space\":\"other\"", .want = null },
        .{ .path = "/v1/responses", .fields = "\"input\":\"hi\",\"store\":false,\"loop_cd_margin\":1.1", .want = null },
        .{ .fields = chat_input, .want = .{ .depth = 3, .cd_omega = 0.3 } },
        .{ .fields = chat_input ++ ",\"reasoning_effort\":\"none\"", .want = .{} },
        .{ .fields = chat_input ++ ",\"chat_template_kwargs\":{\"enable_thinking\":false}", .want = .{} },
        .{ .fields = chat_input ++ ",\"chat_template_kwargs\":{\"enable_thinking\":false,\"loop_depth\":4,\"loop_cd_omega\":0.8,\"loop_cd_ref\":\"first\"}", .want = .{ .depth = 4, .cd_omega = 0.8, .cd_ref = .first } },
        .{ .fields = chat_input ++ ",\"loop_depth\":2,\"loop_cd_ref\":\"prev\",\"chat_template_kwargs\":{\"loop_depth\":4,\"loop_cd_ref\":\"first\",\"loop_cd_omega\":0.2}", .want = .{ .depth = 2, .cd_omega = 0.2 } },
        .{ .path = "/v1/completions", .fields = "\"prompt\":\"hi\"", .want = .{} },
        .{ .path = "/v1/responses", .fields = "\"input\":\"hi\",\"store\":false,\"loop_depth\":2,\"loop_cd_omega\":0", .want = .{ .depth = 2 } },
        .{ .fields = chat_input ++ ",\"stream\":true,\"loop_depth\":0", .want = null },
        .{ .fields = chat_input ++ ",\"stream\":true,\"chat_template_kwargs\":{\"loop_cd_omega\":5}", .want = null },
    }) |case| {
        capture.params = null;
        const body = try std.fmt.allocPrint(gpa, "{{{s}}}", .{case.fields});
        defer gpa.free(body);
        const got = try harness.exchange(srv, case.path, body);
        defer gpa.free(got.body);
        try std.testing.expectEqual(@as(u16, if (case.want != null) 200 else 400), got.status);
        try std.testing.expectEqual(case.want, capture.params);
        if (case.want == null) try std.testing.expect(std.mem.indexOf(u8, got.body, "invalid_request_error") != null);
    }
    srv.config.loop = .{};
    const got = try harness.exchange(srv, "/v1/chat/completions", "{" ++ chat_input ++ ",\"loop_depth\":2}");
    defer gpa.free(got.body);
    try std.testing.expectEqual(@as(u16, 400), got.status);
    try std.testing.expect(std.mem.indexOf(u8, got.body, "loaded loop adapter") != null);
}

test "chat, Responses and Messages use the same effective thinking policy" {
    const harness = @import("late_system_test.zig");
    const api = @import("engine_api");
    var capture: GuardCapture = .{};
    const engine: api.Engine = .{ .ctx = &capture, .vtable = &.{ .submit = GuardCapture.submit, .cancel = GuardCapture.cancel, .info = GuardCapture.info, .status = GuardCapture.status, .memory = GuardCapture.memory } };
    var text: harness.DropLate = .{ .probe = " Wait" };
    var vocab = text.text().vtable.*;
    vocab.token_id = GuardCapture.tokenId;
    const gpa = std.testing.allocator;
    const srv = try Server.init(gpa, std.testing.io, engine, .{ .ctx = &text, .vtable = &vocab }, .{
        .governor = .{ .reserve = .{}, .stall = .{}, .hesitation = .{} },
        .served_name = "m",
        .model_ids = &.{"m"},
    }, null);
    defer srv.deinit();
    const chat_input = "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]";
    const msg = chat_input ++ ",\"model\":\"m\",\"max_tokens\":12288";
    const C = struct {
        path: []const u8 = "/v1/chat/completions",
        fields: []const u8,
        budget: u32 = 0,
        automatic: bool = false,
        stall: bool = false,
        hesitation: bool = false,
        fire: api.governor.Fire = .none,
    };
    for ([_]C{
        .{ .fields = chat_input ++ ",\"max_tokens\":1023" },
        .{ .fields = chat_input ++ ",\"max_tokens\":1024", .budget = 512, .automatic = true },
        .{ .fields = msg, .budget = 11059, .automatic = true, .stall = true, .hesitation = true, .fire = .budget },
        .{ .fields = chat_input ++ ",\"max_tokens\":6144", .budget = 5529, .automatic = true, .stall = true },
        .{ .fields = msg ++ ",\"thinking_budget\":4000", .budget = 4000 },
        .{ .fields = msg ++ ",\"thinking_budget\":-1" },
        .{ .fields = msg ++ ",\"thinking_budget\":0" },
        .{ .fields = msg ++ ",\"thinking_budget\":-9223372036854775809" },
        .{ .fields = msg ++ ",\"thinking_budget\":9223372036854775808" },
        .{ .fields = msg ++ ",\"thinking_budget\":4294967296", .budget = std.math.maxInt(u32) },
        .{ .fields = msg ++ ",\"reasoning_effort\":\"none\"" },
        .{ .fields = msg ++ ",\"chat_template_kwargs\":{\"enable_thinking\":false}" },
        .{ .path = "/v1/completions", .fields = "\"prompt\":\"hi\",\"max_tokens\":16384" },
        .{ .path = "/v1/responses", .fields = "\"input\":\"hi\",\"store\":false,\"max_output_tokens\":16384", .budget = 14745, .automatic = true, .stall = true, .hesitation = true, .fire = .stall },
        .{ .path = "/v1/responses", .fields = "\"input\":\"hi\",\"store\":false,\"max_output_tokens\":16384,\"thinking_budget\":1000", .budget = 1000 },
        .{ .path = "/v1/messages", .fields = msg },
        .{ .path = "/v1/messages", .fields = msg ++ ",\"thinking\":{\"type\":\"enabled\"}", .budget = 11059, .automatic = true, .stall = true, .hesitation = true, .fire = .hesitation },
        .{ .path = "/v1/messages", .fields = msg ++ ",\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":2048}", .budget = 2048 },
    }) |case| {
        capture = .{ .fire = case.fire };
        const body = try std.fmt.allocPrint(gpa, "{{{s}}}", .{case.fields});
        defer gpa.free(body);
        const got = try harness.exchange(srv, case.path, body);
        defer gpa.free(got.body);
        try std.testing.expectEqual(@as(u16, 200), got.status);
        try std.testing.expectEqual(case.budget, capture.budget);
        try std.testing.expectEqual(case.automatic, capture.automatic);
        try std.testing.expectEqual(case.stall, capture.stall != null);
        try std.testing.expectEqual(case.hesitation, capture.hesitation != null);
        if (capture.hesitation) |h| {
            try std.testing.expectEqual(api.governor.Hesitation.phrases.len, h.cues.len);
            try std.testing.expect(h.cues.ptr == srv.config.governor.hesitation.?.cues.ptr);
            try std.testing.expectEqualSlices(u32, &.{ ' ', 'W', 'a', 'i', 't' }, h.cues[1]);
        }
        try std.testing.expectEqual(case.budget != 0, capture.close.len > 0);
    }
    try std.testing.expectEqual(1, text.encodes);
    const invalid = try harness.exchange(srv, "/v1/chat/completions", "{" ++ msg ++ ",\"thinking_budget\":1e9999}");
    defer gpa.free(invalid.body);
    try std.testing.expectEqual(@as(u16, 400), invalid.status);
    const scrape = try harness.get(srv, "/metrics");
    defer gpa.free(scrape.body);
    for ([_][]const u8{ "think_budget_guard_fires", "stall_excision_fires", "hesitation_excision_fires" }) |name| {
        const sample = try std.fmt.allocPrint(gpa, "tensorfold:{s} 1\n", .{name});
        defer gpa.free(sample);
        try std.testing.expect(std.mem.indexOf(u8, scrape.body, sample) != null);
    }
}

test "none keeps reply tools empty even with a schema preamble" {
    const fixtures = @import("late_system_test.zig");
    var backend: fixtures.Capture = .{};
    var text: fixtures.DropLate = .{};
    const srv = try Server.init(std.testing.allocator, std.testing.io, backend.engine(), text.text(), .{ .served_name = "m", .model_ids = &.{"m"} }, null);
    defer srv.deinit();
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var cx: Cx = .{ .a = arena.allocator() };
    tool_specs.test_keep_none = true;
    defer tool_specs.test_keep_none = null;
    const raw = (try json.parse(cx.a,
        \\{"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"run"}}],"tool_choice":"none"}
    )).ok;
    const translated = try @import("anthropic_translate.zig").translate(&cx, (try json.parse(cx.a,
        \\{"model":"m","max_tokens":4,"messages":[{"role":"user","content":"hi"}],"tools":[{"name":"run","input_schema":{"type":"object"}}],"tool_choice":{"type":"none"}}
    )).ok, false);
    for ([_]Value{ raw, translated }) |body| {
        const input = (try plan(srv, &cx, true, body)).input;
        try std.testing.expectEqual(1, input.renderTools().len);
        try std.testing.expectEqual(0, input.tools.len);
        try std.testing.expect(!input.fields.has("tool_call_required"));
        try std.testing.expect((try tool_parse.parse(cx.a, "<tool_call>{\"name\":\"run\"}</tool_call>", input.tools, null)).calls == null);
    }
}
