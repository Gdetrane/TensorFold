//! Real route, mailbox and serializers with a byte-token target on the CPU.
const std = @import("std");
const api = @import("engine_api");
const server = @import("root.zig");
const fixtures = @import("late_system_test.zig");
const testing = std.testing;
const lp = api.logits_processor;

const Target = struct {
    text: fixtures.DropLate = .{},
    vt: server.model_text.Text.VTable = undefined,
    output: []const u8 = "hi",
    enabled: bool = true,
    submitted: usize = 0,
    last_drafts: bool = false,
    last_grammar: [2]bool = @splat(false),
    last_rep_guard: ?api.RepGuardConfig = null,
    rep_guard_hit: ?api.RepGuardHit = null,
    fn start(t: *Target) !*server.Server {
        t.vt = t.text.text().vtable.*;
        t.vt.token_id = tokenId;
        t.vt.eos_ids = eos;
        t.vt.decode = decode;
        t.vt.special = special;
        return server.Server.init(testing.allocator, testing.io, .{ .ctx = t, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .memory = memory, .status = status } }, .{ .ctx = &t.text, .vtable = &t.vt }, .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false }, null);
    }
    fn tokenId(_: *anyopaque, piece: []const u8) ?u32 {
        return if (std.mem.eql(u8, piece, "</think>")) 1 else null;
    }
    fn special(_: *anyopaque, id: u32) bool {
        return id < 2;
    }
    fn eos(_: *anyopaque) []const u32 {
        return &.{0};
    }
    fn decode(_: *anyopaque, a: std.mem.Allocator, ids: []const u32) std.mem.Allocator.Error![]u8 {
        var b: std.ArrayList(u8) = .empty;
        for (ids) |id| if (id == 1) {
            try b.appendSlice(a, "</think>");
        } else try b.append(a, @intCast(id));
        return b.toOwnedSlice(a);
    }
    fn info(ctx: *anyopaque) api.Info {
        const t: *Target = @ptrCast(@alignCast(ctx));
        return .{ .logprobs = t.enabled, .structures = t.enabled };
    }
    fn submit(ctx: *anyopaque, id: api.Id, r: *const api.Request, sink: api.Sink) api.SubmitError!void {
        const t: *Target = @ptrCast(@alignCast(ctx));
        t.submitted += 1;
        t.last_drafts = r.drafts;
        t.last_grammar = .{ r.grammar_spec, r.grammar_spec_prune };
        t.last_rep_guard = r.rep_guard;
        sink.event(sink.ctx, id, &.{ .prefilled = 0 });
        const session = if (r.logit_control) |c| lp.Session.init(testing.allocator, c, r.max_tokens) catch return error.Busy else null;
        defer if (session) |c| c.deinit();
        var ids: [128]u32 = undefined;
        for (0..t.output.len + 1) |i| {
            const desired = if (i < t.output.len) t.output[i] else 0;
            var row: [256]f32 = @splat(-5);
            row[desired] = 5;
            if (session) |c| {
                if (!r.grammar_spec) std.debug.assert(!r.drafts);
                if (c.waiting_for_after != null) {
                    std.debug.assert(r.think_budget > 0 and r.think_end == 1 and r.budget_guard);
                    row[0] = 100;
                }
                c.apply(ids[0..i], &row) catch return error.Busy;
                c.record(10000);
            }
            const token: u32 = @intCast(std.mem.indexOfMax(f32, &row));
            ids[i] = token;
            if (session) |c| c.commit(token) catch return error.Busy;
            if (r.logprobs.enabled) {
                const prob = lp.extractLogprob(&row, token, r.logprobs.top_k) catch return error.Busy;
                sink.tokens_with_logprobs.?(sink.ctx, id, &.{token}, &.{prob});
            } else sink.event(sink.ctx, id, &.{ .tokens = &.{token} });
            if (t.rep_guard_hit) |hit| {
                if (r.rep_guard != null and i + 1 == hit.total_tokens) {
                    sink.event(sink.ctx, id, &.{ .finished = .{ .reason = .length, .stats = .{ .rep_guard_hit = hit } } });
                    return;
                }
            }
            if (i + 1 >= r.max_tokens and session != null and !session.?.accepting()) {
                sink.event(sink.ctx, id, &.{ .finished = .{ .reason = .failed, .message = "logit constraint left no legal tokens" } });
                return;
            }
            if (token == 0) break;
        }
        sink.event(sink.ctx, id, &.{ .finished = .{ .reason = .stop, .stats = .{ .mask_stats = if (session) |c| c.stats() else .{} } } });
    }
    fn cancel(_: *anyopaque, _: api.Id) void {}
    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
    fn status(_: *anyopaque, s: *api.Status, _: []u32) void {
        s.* = .{};
    }
};
const chat = "/v1/chat/completions";
const legacy = "/v1/completions";
const prefix = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],";
const prompt = "{\"model\":\"m\",\"prompt\":\"hi\",";
fn expectBody(s: *server.Server, path: []const u8, body: []const u8, status: u16, parts: []const []const u8) !void {
    const reply = try fixtures.exchange(s, path, body);
    defer testing.allocator.free(reply.body);
    errdefer std.debug.print("request {s}\nreply {s}\n", .{ body, reply.body });
    try testing.expectEqual(status, reply.status);
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var lines = std.mem.tokenizeAny(u8, reply.body, "\r\n");
    var compact: std.ArrayList(u8) = .empty;
    while (lines.next()) |line| {
        const payload = if (std.mem.startsWith(u8, line, "data: ")) line[6..] else line;
        if (std.mem.eql(u8, payload, "[DONE]")) {
            try compact.appendSlice(a, payload);
            continue;
        }
        if (payload[0] != '{') continue;
        const obj = (try server.json.parse(a, payload)).ok;
        try compact.appendSlice(a, try server.json.stringify(a, obj, .{ .compact = true }));
    }
    for (parts) |part| {
        try testing.expect(std.mem.indexOf(u8, compact.items, part) != null);
    }
}
test "rep guard reaches thinking and non-thinking requests and bypasses every logit constraint" {
    var t: Target = .{};
    const s = try t.start();
    defer s.deinit();
    try expectBody(s, chat, prefix ++ "\"max_tokens\":128}", 200, &.{"\"content\":\"hi\""});
    try testing.expectEqual(null, t.last_rep_guard);

    s.config.governor.rep_guard = .{ .min_tokens = 80, .min_reps = 5 };
    try expectBody(s, chat, prefix ++ "\"chat_template_kwargs\":{\"enable_thinking\":false},\"logprobs\":true}", 200, &.{ "\"enable_thinking\":false", "\"content\":\"hi\"" });
    try testing.expectEqual(s.config.governor.rep_guard, t.last_rep_guard);
    t.output = "think\x01hi";
    try expectBody(s, chat, prefix ++ "\"chat_template_kwargs\":{\"enable_thinking\":true},\"thinking_budget\":128}", 200, &.{ "\"enable_thinking\":true", "\"reasoning_content\":\"think\"" });
    try testing.expectEqual(s.config.governor.rep_guard, t.last_rep_guard);

    t.output = "{}";
    for ([_][]const u8{
        "\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"schema\":{\"type\":\"object\"}}}",
        "\"response_format\":{\"type\":\"json_object\"}",
        "\"guided_regex\":\"\\\\{\\\\}\"",
        "\"guided_choice\":[\"{}\"]",
        "\"allowed_token_ids\":[0,123,125]",
    }) |constraint| {
        const body = try std.mem.concat(testing.allocator, u8, &.{ prefix, constraint, "}" });
        defer testing.allocator.free(body);
        try expectBody(s, chat, body, 200, &.{ "\"content\":\"{}\"", "\"logit_mask_ms\"" });
        try testing.expectEqual(null, t.last_rep_guard);
    }
}

test "rep guard length reaches JSON, SSE, Responses and Messages and leaves the next reply intact" {
    var t: Target = .{
        .output = "ababababmore",
        .rep_guard_hit = .{ .period = 2, .reps = 4, .repeated_tokens = 8, .total_tokens = 8 },
    };
    const s = try t.start();
    defer s.deinit();
    s.config.governor.rep_guard = .{ .min_tokens = 8, .min_reps = 4 };
    const length = "\"finish_reason\":\"length\"";
    try expectBody(s, chat, prefix ++ "\"max_tokens\":128}", 200, &.{ length, "\"content\":\"abababab\"", "\"completion_tokens\":8" });
    try expectBody(s, chat, prefix ++ "\"stream\":true}", 200, &.{ length, "[DONE]" });
    try expectBody(s, legacy, prompt ++ "\"max_tokens\":128}", 200, &.{ length, "\"text\":\"abababab\"" });
    try expectBody(s, legacy, prompt ++ "\"stream\":true}", 200, &.{ length, "[DONE]" });
    try expectBody(s, "/v1/responses", "{\"model\":\"m\",\"input\":\"hi\",\"store\":false}", 200, &.{ "\"status\":\"incomplete\"", "\"reason\":\"max_output_tokens\"" });
    try expectBody(s, "/v1/messages", prefix ++ "\"max_tokens\":128}", 200, &.{"\"stop_reason\":\"max_tokens\""});
    t.output = "ok";
    t.rep_guard_hit = null;
    try expectBody(s, chat, prefix ++ "\"max_tokens\":128}", 200, &.{ "\"finish_reason\":\"stop\"", "\"content\":\"ok\"" });
    try testing.expectEqual(s.config.governor.rep_guard, t.last_rep_guard);
}

test "grammar speculation propagates request flags, opt-outs, logprob safety and truncation" {
    var t: Target = .{ .output = "{}" };
    const s = try t.start();
    defer s.deinit();
    s.config.grammar_spec = true;
    s.config.grammar_spec_prune = true;
    const object = "\"response_format\":{\"type\":\"json_object\"}}";
    try expectBody(s, chat, prefix ++ "\"logprobs\":true," ++ object, 200, &.{ "\"drafts\":true", "\"content\":\"{}\"" });
    try testing.expect(t.last_drafts);
    try testing.expectEqual([2]bool{ true, true }, t.last_grammar);
    s.config.grammar_spec_prune = false;
    try expectBody(s, chat, prefix ++ "\"draft\":false," ++ object, 200, &.{"\"drafts\":false"});
    try testing.expect(!t.last_drafts);
    try testing.expectEqual([2]bool{ true, false }, t.last_grammar);
    s.config.grammar_spec_prune = true;
    t.output = "think\x01{}";
    const thinking = "\"chat_template_kwargs\":{\"enable_thinking\":true},";
    try expectBody(s, chat, prefix ++ thinking ++ "\"logprobs\":true," ++ object, 200, &.{"\"drafts\":false"});
    try testing.expect(!t.last_drafts);
    try expectBody(s, chat, prefix ++ thinking ++ object, 200, &.{"\"drafts\":true"});
    t.output = "{";
    try expectBody(s, chat, prefix ++ "\"max_tokens\":1," ++ object, 500, &.{"logit constraint left no legal tokens"});
    try testing.expect(t.last_drafts);
    t.output = "a";
    inline for (.{
        "\"guided_regex\":\"a\"",
        "\"guided_choice\":[\"a\",\"b\"],\"soareverix\":{\"choice_weights\":[1,1]}",
        "\"allowed_token_ids\":[0,97]",
        "\"logit_bias\":{\"97\":1}",
        "\"guided_json\":{\"type\":\"object\"}",
    }, 0..) |control, i| {
        if (i == 4) t.output = "{}";
        try expectBody(s, chat, prefix ++ control ++ "}", 200, &.{"\"drafts\":true"});
        try testing.expect(t.last_drafts);
    }
}

test "A2 chat and legacy logprobs JSON and SSE" {
    var t: Target = .{};
    const s = try t.start();
    defer s.deinit();
    try expectBody(s, chat, prefix ++ "\"logprobs\":true,\"top_logprobs\":2}", 200, &.{ "\"content\":\"hi\"", "\"logprobs\":{\"content\":[", "\"token\":\"h\"", "\"bytes\":[104]", "\"top_logprobs\":[{" });
    try expectBody(s, chat, prefix ++ "\"logprobs\":true,\"stream\":true}", 200, &.{ "\"logprobs\":null", "\"bytes\":[104]", "\"bytes\":[105]", "\"top_logprobs\":[]", "[DONE]" });
    try expectBody(s, legacy, prompt ++ "\"logprobs\":2}", 200, &.{ "\"text_offset\":[0,1]", "\"tokens\":[\"h\",\"i\"]", "\"top_logprobs\":[{", "\"token_logprobs\":[" });
    try expectBody(s, legacy, prompt ++ "\"logprobs\":true,\"top_logprobs\":0,\"stream\":true}", 200, &.{ "\"text_offset\":[1]", "\"tokens\":[\"i\"]", "\"top_logprobs\":null", "[DONE]" });
}
test "A2 masked chat and legacy controls, thinking and telemetry" {
    var t: Target = .{ .output = "think\x01\n\n{}" };
    const s = try t.start();
    defer s.deinit();
    try expectBody(s, chat, prefix ++ "\"chat_template_kwargs\":{\"enable_thinking\":true},\"logprobs\":true,\"response_format\":{\"type\":\"json_object\"}}", 200, &.{ "\"content\":\"{}\"", "\"reasoning_content\":\"think\"", "\"logit_mask_ms\":{", "\"logprobs\":{\"content\":[{\"token\":\"{\"" });
    t.output = "literal </think> remains\x01{\"x\":\"<|channel|>\"}";
    try expectBody(s, chat, prefix ++ "\"chat_template_kwargs\":{\"enable_thinking\":true},\"response_format\":{\"type\":\"json_object\"}}", 200, &.{ "\"content\":\"{\\\"x\\\":\\\"<|channel|>\\\"}\"", "\"reasoning_content\":\"literal </think> remains\"" });
    t.output = "{";
    try expectBody(s, chat, prefix ++ "\"max_tokens\":1,\"response_format\":{\"type\":\"json_object\"}}", 500, &.{"logit constraint left no legal tokens"});
    t.output = "{\"x\":1}";
    try expectBody(s, chat, prefix ++ "\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"x\",\"strict\":true,\"schema\":{\"type\":\"object\",\"properties\":{\"x\":{\"const\":1}},\"required\":[\"x\"],\"additionalProperties\":false}}}}", 200, &.{ "\"content\":\"{\\\"x\\\":1}\"", "\"p99\":" });
    t.output = "r2c3=1";
    try expectBody(s, chat, prefix ++ "\"guided_regex\":\"r[1-6]c[1-6]=[1-6]\",\"logprobs\":true,\"top_logprobs\":5}", 200, &.{ "\"content\":\"r2c3=1\"", "\"drafts\":false" });
    try expectBody(s, chat, prefix ++ "\"guided_choice\":[\"r2c3=1\",\"r2c3=6\"],\"soareverix\":{\"choice_weights\":[0,0.5],\"alpha\":1,\"beta\":1},\"stream\":true,\"logprobs\":true}", 200, &.{ "\"token\":\"6\"", "\"logit_mask_ms\"", "[DONE]" });
    t.output = "xx";
    try expectBody(s, legacy, prompt ++ "\"allowed_token_ids\":[0,97,98,97],\"logit_bias\":{\"97\":1},\"soareverix\":{\"step_allowed_token_ids\":[[97],[97,98]],\"step_logit_biases\":[{},{\"98\":10}]},\"logprobs\":0}", 200, &.{ "\"text\":\"ab\"", "\"tokens\":[\"a\",\"b\"]" });
}
test "A2 invalid controls fail with 400 before opening any stream" {
    var t: Target = .{};
    const s = try t.start();
    defer s.deinit();
    inline for (.{
        "\"logprobs\":1",               "\"logprobs\":\"yes\"",     "\"top_logprobs\":0",          "\"logprobs\":false,\"top_logprobs\":1", "\"logprobs\":true,\"top_logprobs\":-1",                       "\"logprobs\":true,\"top_logprobs\":21",                             "\"logprobs\":true,\"top_logprobs\":1.0",
        "\"guided_regex\":\"(?=foo)\"", "\"guided_choice\":[]",     "\"guided_grammar\":\"root\"", "\"guided_json\":{\"type\":\"bad\"}",    "\"structured_outputs\":{\"regex\":\"a\",\"choice\":[\"a\"]}", "\"guided_regex\":\"a\",\"tool_choice\":\"required\"",               "\"logit_bias\":{\"0\":101}",
        "\"logit_bias\":{\"-1\":0}",    "\"allowed_token_ids\":[]", "\"allowed_token_ids\":[256]", "\"soareverix\":{\"alpha\":0}",          "\"soareverix\":{\"choice_weights\":[1]}",                     "\"guided_choice\":[\"a\"],\"soareverix\":{\"choice_weights\":[0]}", "\"guided_choice\":[\"a\"],\"soareverix\":{\"choice_weights\":[1,1]}",
    }) |bad| try expectBody(s, chat, prefix ++ "\"stream\":true," ++ bad ++ "}", 400, &.{"\"error\""});
    inline for (.{ "21", "-1", "\"x\"", "0.1" }) |bad| try expectBody(s, legacy, prompt ++ "\"stream\":true,\"logprobs\":" ++ bad ++ "}", 400, &.{"\"error\""});
    try testing.expectEqual(0, t.submitted);
}
test "A2 unsupported backend keeps frozen refusals without a vocabulary index" {
    var t: Target = .{ .enabled = false };
    const s = try t.start();
    defer s.deinit();
    try testing.expect(s.vocab == null);
    try expectBody(s, chat, prefix ++ "\"logprobs\":true}", 400, &.{"logprobs are not supported by this model or backend"});
    try expectBody(s, chat, prefix ++ "\"guided_regex\":\"a\"}", 400, &.{"structured output"});
}

test "A2 ByteLevel pieces preserve raw split UTF-8 bytes and skip special tokens" {
    const a = testing.allocator;
    var hf: server.hf_text.HfText = undefined;
    hf.tok = try @import("tokenizer").parse(a,
        \\{"added_tokens":[{"id":4,"content":"<end>","special":true}],
        \\ "decoder":{"type":"ByteLevel"},
        \\ "model":{"type":"BPE","vocab":{"Ã":0,"©":1,"Ġ":2,"Ċ":3},"merges":[]}}
    );
    defer hf.tok.deinit();
    const text = hf.text();
    for ([_]u8{ 0xc3, 0xa9, ' ', '\n' }, 0..) |b, id| {
        const piece = (try text.rawTokenBytes(a, @intCast(id))).?;
        defer a.free(piece);
        try testing.expectEqualSlices(u8, &.{b}, piece);
    }
    try testing.expect(try text.rawTokenBytes(a, 4) == null);
    const joined = try text.decode(a, &.{ 0, 1 });
    defer a.free(joined);
    try testing.expectEqualStrings("é", joined);
}

test "A2 structured_outputs aliases and guided_json reach the active processor" {
    var t: Target = .{ .output = "{}" };
    const s = try t.start();
    defer s.deinit();
    inline for (.{
        "\"structured_outputs\":{\"json_object\":true}",
        "\"structured_outputs\":{\"json\":{\"type\":\"object\"}}",
        "\"guided_json\":{\"type\":\"object\"}",
        "\"structured_outputs\":{\"choice\":[\"{}\"]}",
        "\"structured_outputs\":{\"regex\":\"\\\\{\\\\}\"}",
    }) |constraint| try expectBody(s, chat, prefix ++ constraint ++ "}", 200, &.{ "\"content\":\"{}\"", "\"logit_mask_ms\"" });
}

test "SSE keepalive leaves pending logprobs and the assistant role untouched" {
    const Clock = struct {
        threadlocal var now: i96 = 0;

        fn tick() i96 {
            defer now += 15 * std.time.ns_per_s;
            return now;
        }
    };
    const generation = @import("chat.zig");
    generation.test_stream_clock = Clock.tick;
    defer generation.test_stream_clock = null;
    var t: Target = .{ .output = "abc" };
    const s = try t.start();
    defer s.deinit();
    s.config.sse_data_keepalive_s = 15;
    const reply = try fixtures.exchange(s, chat, prefix ++ "\"logprobs\":true,\"top_logprobs\":2,\"stream\":true}");
    defer testing.allocator.free(reply.body);
    try testing.expect(std.mem.endsWith(u8, reply.body, "data: [DONE]\n\n"));
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var pings: usize = 0;
    var roles: usize = 0;
    var tokens: std.ArrayList(u8) = .empty;
    var frames = std.mem.splitSequence(u8, reply.body, "\n\n");
    while (frames.next()) |frame| {
        if (!std.mem.startsWith(u8, frame, "data: {")) continue;
        const event = (try server.json.parse(a, frame[6..])).ok;
        const choice = event.get("choices").?.array[0];
        const d = choice.get("delta").?;
        if (d.get("role") != null) roles += 1;
        if (d.object.count() == 0 and choice.get("finish_reason").? == .null) {
            try testing.expect(!choice.has("logprobs"));
            pings += 1;
        }
        if (d.strField("content")) |content| {
            const rows = choice.get("logprobs").?.get("content").?.array;
            try testing.expectEqual(1, rows.len);
            try testing.expectEqual(2, rows[0].get("top_logprobs").?.array.len);
            try testing.expectEqualStrings(content, rows[0].strField("token").?);
            try tokens.appendSlice(a, content);
        }
    }
    try testing.expectEqual(1, roles);
    try testing.expectEqual(3, pings);
    try testing.expectEqualStrings("abc", tokens.items);
}
