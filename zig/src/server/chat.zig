//! One reply, as ``ChatApp.chat`` makes it: render, submit to the engine, stream text, reasoning and calls.
const std = @import("std");
const builtin = @import("builtin");
const api = @import("engine_api");
const json = @import("json.zig");
const errors = @import("errors.zig");
const fields_mod = @import("fields.zig");
const reply_text = @import("reply_text.zig");
const tool_stream = @import("tool_stream.zig");
const tool_parse = @import("tool_parse.zig");
const output_diagnostics = @import("output_diagnostics.zig");
const prompt_mod = @import("prompt.zig");
const log = @import("log.zig");
const ids = @import("ids.zig");
const clock = @import("clock.zig");
const Server = @import("server.zig").Server;
const chunk_plan = @import("chunk_plan.zig");
const prepare_gate = @import("prepare_gate.zig");
const Value = json.Value;
const Cx = errors.Cx;
const Allocator = std.mem.Allocator;

pub const Prompt = union(enum) { text: []const u8, ids: []const u32 };

/// What a route hands the reply: Python's chat() arguments.
pub const Input = struct {
    messages: Value = .{ .array = &.{} },
    tools: []const Value = &.{},
    /// Schema preamble only. Reply parsing, grammar and streaming always use tools.
    prompt_tools: ?[]const Value = null,
    prompt: ?Prompt = null,
    max_tokens: ?i64 = null,
    temperature: f64 = 0,
    /// The sampling fields: the request's own (``k in body``), its thinking switches and ``tool_call_required``.
    fields: Value,
    /// The reply's id as its client gets it, so the server's lines for the request carry the same id.
    id: []const u8 = "",
    /// ``return_token_ids``: the generated ids in the reply's tensorfold block (the Python server's token_ids).
    token_ids: bool = false,
    logprobs: api.LogprobsConfig = .{},
    /// The image parts' bytes in prompt order (their placeholders in the messages' text), for an engine with vision.
    images: []const []const u8 = &.{},
    prediction: []const u32 = &.{},

    pub fn renderTools(input: Input) []const Value {
        return input.prompt_tools orelse input.tools;
    }
};

/// A streamed piece: content text (a string) or a delta object (reasoning or tool calls). ``call`` says whether the
/// client got anything (its route can filter a delta away).
pub const Sink = struct {
    ctx: *anyopaque,
    probabilities: ?*const fn (*anyopaque, []const api.TokenLogprob) void = null,
    call: *const fn (ctx: *anyopaque, delta: Value) error{Closed}!bool,
    literal: ?*const fn (ctx: *anyopaque, delta: Value) error{Closed}!bool = null,
    ping: ?*const fn (ctx: *anyopaque) error{Closed}!void = null,
    calls_live: bool = true, // the route sends DSML call deltas as they come (the one-call policy drops them)
};

/// How long a streaming reply may be silent before a sink that has a ping gets one (a long cold prefill, a call's value
/// waiting past a closer inside it). A test lowers it.
pub var ping_after_ns: i96 = 25 * std.time.ns_per_s;

/// Test only. The reply's timing and throughput measurements always use the real clock.
pub threadlocal var test_stream_clock: ?*const fn () i96 = null;

fn streamTime(now: i96) i96 {
    if (builtin.is_test) if (test_stream_clock) |read| return read();
    return now;
}

pub const Reply = struct {
    literals: []const reply_text.Literal = &.{},
    structured: bool = false,
    logprobs: []const api.TokenLogprob = &.{},
    content: []const u8,
    stop_sequence: ?[]const u8,
    reasoning: ?[]const u8,
    tool_calls_streamed: bool,
    /// The DSML calls a stream sent as they decoded, for the finish to check against the parse.
    streamed_calls: []const tool_stream.SentCall = &.{},
    /// A stream with tools held its answer from the first call's opener on (TENSORFOLD_TOOL_STREAM=hold): the route sends
    /// the rest of the answer and its calls as the reply's parse settles them, the content and calls a whole reply gets.
    /// Live, the answer from the end of a block read past a closer inside a value (``withheld``) waits the same way.
    answer_deferred: bool = false,
    /// Live, a block read past a closer inside a value: what completes its calls, sent only if the parse takes them, and
    /// the calls the client has if it never goes out.
    withheld: []const Value = &.{},
    wire_calls: []const tool_stream.SentCall = &.{},
    finish_reason: []const u8,
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
    reasoning_tokens: usize,
    runtime: Value,
    speculative: Value,
};

pub const Failure = error{ Refused, Cancelled, Failed, OutOfMemory };

/// Events the engine thread hands this request, read by the request's own thread.
const Mailbox = struct {
    io: std.Io,
    gpa: Allocator,
    mutex: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    tokens: std.ArrayList(u32) = .empty,
    logprobs: std.ArrayList(api.TokenLogprob) = .empty,
    lost: bool = false,
    chunks: std.ArrayList(usize) = .empty, // where each round's tokens end
    cached: ?u32 = null,
    prefilled_ns: ?i96 = null,
    finished: bool = false,
    reason: api.Reason = .stop,
    stats: api.Stats = .{},
    widths: []u32 = &.{},
    raised: []bool = &.{},
    telemetry: []u8 = "",
    message: []u8 = "",

    fn onTokens(ctx: *anyopaque, _: api.Id, t: []const u32, probs: []const api.TokenLogprob) void {
        const m: *Mailbox = @ptrCast(@alignCast(ctx));
        m.mutex.lockUncancelable(m.io);
        defer m.mutex.unlock(m.io);
        defer m.cond.signal(m.io);
        if (t.len != probs.len) {
            m.lost = true;
            return;
        }
        m.logprobs.appendSlice(m.gpa, probs) catch {
            m.lost = true;
            return;
        };
        m.tokens.appendSlice(m.gpa, t) catch {
            m.lost = true;
            return;
        };
        m.chunks.append(m.gpa, m.tokens.items.len) catch {
            m.lost = true;
        };
    }

    fn onEvent(ctx: *anyopaque, _: api.Id, event: *const api.Event) void {
        const m: *Mailbox = @ptrCast(@alignCast(ctx));
        m.mutex.lockUncancelable(m.io);
        defer m.mutex.unlock(m.io);
        switch (event.*) {
            .prefilled => |cached| {
                m.cached = cached;
                m.prefilled_ns = std.Io.Clock.awake.now(m.io).toNanoseconds();
            },
            .tokens => |t| {
                m.tokens.appendSlice(m.gpa, t) catch {};
                m.chunks.append(m.gpa, m.tokens.items.len) catch {};
            },
            .finished => |f| {
                m.finished = true;
                m.reason = f.reason;
                m.stats = f.stats;
                m.widths = m.gpa.dupe(u32, f.stats.prefill_widths) catch &.{};
                m.raised = m.gpa.dupe(bool, f.stats.prefill_raised) catch &.{};
                m.telemetry = m.gpa.dupe(u8, f.stats.telemetry_json) catch "";
                m.message = m.gpa.dupe(u8, f.message) catch "";
            },
        }
        m.cond.signal(m.io);
    }

    fn deinit(m: *Mailbox) void {
        m.logprobs.deinit(m.gpa);
        m.tokens.deinit(m.gpa);
        m.chunks.deinit(m.gpa);
        m.gpa.free(m.widths);
        m.gpa.free(m.raised);
        m.gpa.free(m.telemetry);
        m.gpa.free(m.message);
    }
};

const nowNs = clock.nowNs;
const seconds = clock.seconds;

/// Python's ``bool(fields.get(key))`` on the sampling fields.
fn flag(f: Value, key: []const u8) ?bool {
    const v = f.get(key) orelse return null;
    if (v == .null) return null;
    return v.truthy();
}

/// A request rendered and checked but not submitted; it holds the preparing count until generate or release.
pub const Prepared = struct {
    input: Input,
    request: api.Request,
    prompt_len: usize,
    received: i96,
    thinking: bool,
    effort: ?[]const u8,
    sampled: bool, // a sampling config, which the reply labels "exact"; greedy otherwise
    drafts: bool,
    stops: fields_mod.Stops,
    preparing: bool,
};

/// Render ``input`` and run every check that can refuse it, before anything reaches the client or the engine.
pub fn prepare(srv: *Server, cx: *Cx, input: Input, gone: anytype) Failure!Prepared {
    const a = cx.a;
    const io = srv.io;
    const received = nowNs(io);
    const f = input.fields;
    const stops_opt = try fields_mod.stopOptions(cx, f);
    var limit: i64 = @max(1, if (input.max_tokens) |m| (if (m != 0) m else srv.config.default_max_tokens) else srv.config.default_max_tokens);
    const priority = f.get("priority");
    const background = prompt_mod.isTitle(input.messages, input.tools.len > 0) or
        (priority != null and priority.? == .string and std.mem.eql(u8, priority.?.string, "background"));
    const preparing = !background;
    if (preparing) _ = srv.preparing.fetchAdd(1, .acq_rel);
    errdefer release(srv, preparing);
    if (gone.check()) return error.Cancelled;
    var thinking = flag(f, "enable_thinking") orelse srv.config.enable_thinking;
    if (input.prompt != null) thinking = false;
    const effort = srv.effortFor(if (f.get("reasoning_effort")) |e| (if (e == .string) e.string else null) else null);
    // the render and tokenization take memory in proportion to the text (twice: prompt and history); under the memory
    // floor they wait for the ones in flight (prepare_gate), and hold the reservation until prepare returns
    const ticket = try srv.gate.enter(io, srv.gate.need(promptBytes(input)), gone);
    defer srv.gate.leave(io, ticket);
    const rendered = try prompt_mod.prepare(srv, cx, input, thinking, effort);
    if (gone.check()) return error.Cancelled;
    if (rendered.ids.len == 0) return cx.refuse("rendered prompt is empty");
    const window: i64 = srv.info.context_window;
    const n: i64 = @intCast(rendered.ids.len);
    if (window > 0) {
        const room = window - n;
        if (room < 1) return cx.fail(.context_length, "{s} {d} tokens{s}, but the rendered prompt has {d} tokens and leaves no room for a reply, which exceeds the context window. Compact or shorten the conversation.", .{ errors.context_limit, window, if (srv.info.context_fitted) ", the most this server's memory budget fits" else "", n });
        if (input.max_tokens != null and limit > room) return cx.fail(.context_length, "{s} {d} tokens, but the rendered prompt has {d} tokens and requests {d} reply tokens, which exceeds the context window. Reduce the prompt to at most {d} prompt tokens or request at most {d} reply tokens, including chat template and thinking tokens.", .{ errors.context_limit, window, n, limit, @max(0, window - limit), room });
        limit = @min(limit, room);
    }
    const system_len: usize = if (input.prompt != null) 0 else prompt_mod.systemPrefixLen(srv, cx, input.messages, input.renderTools(), rendered.ids, thinking, effort);
    var shared: std.ArrayList(u32) = .empty;
    if (system_len > 0) for ([_]i64{ @as(i64, @intCast(system_len)) - 2048, @as(i64, @intCast(system_len)) - 512, @intCast(system_len) }) |cut| {
        if (cut >= 512) try shared.append(a, @intCast(cut));
    };
    const sampling = try srv.resolveSampling(cx, f, input.temperature, rendered.ids);
    const draft_field = f.get("draft");
    const drafts = srv.config.use_drafts and !(draft_field != null and draft_field.? == .bool and !draft_field.?.bool);
    var request: api.Request = .{
        .prompt = rendered.ids,
        .prediction = input.prediction,
        .images = rendered.images,
        .cache_key = rendered.cache_key,
        .cache_media = rendered.media,
        .max_tokens = @intCast(@min(limit, std.math.maxInt(u32))),
        .sampling = sampling,
        .logprobs = input.logprobs,
        .eos = if (stops_opt.ignore_eos) &.{} else srv.eos,
        .drafts = drafts,
        .background = background,
        .history_len = @intCast(rendered.history_len),
        .shared_prefixes = shared.items,
        // a cut just before the conversation's own text: fresh sessions resume their whole harness
        .chunks = try chunk_plan.withCut(a, try srv.chunks.starts(a, rendered.ids), if (srv.chunks.step > 0) @intCast(@max(system_len, 1) - 1) else 0, rendered.ids.len, srv.chunks.min_chunk),
        .tools_json = if (input.tools.len > 0) try json.stringify(a, .{ .array = @constCast(input.tools) }, .{ .ascii = false }) else "",
    };
    try srv.checkFeatures(cx, f, input.tools.len > 0, thinking, rendered.ids, input.tools, &request);
    // Token allowlists have a logit control even without a grammar.
    request.rep_guard = if (request.structure == null and request.logit_control == null) srv.config.governor.rep_guard else null;
    if (thinking and srv.think_close.len > 0) {
        // Preserve the legacy server fallback for zero. Explicit values, even
        // integers outside i64, must never opt a caller into automatic policies.
        const budget_field = f.field("thinking_budget");
        const budget = if (budget_field != null and budget_field.?.truthy()) budget_field.?.int64() else srv.config.thinking_budget;
        request.loop_guard = srv.config.loop_guard;
        request.think_collapse_guard = srv.config.loop.think_escape and request.loop_params.active();
        if (budget != null and budget.? > 0) {
            request.think_budget = @intCast(@min(budget.?, std.math.maxInt(u32)));
        } else if (budget_field == null and budget == 0 and request.think_budget == 0) {
            const governor = srv.config.governor;
            if (governor.reserve) |reserve| {
                if (reserve.deadline(request.max_tokens)) |deadline| {
                    request.think_budget = deadline;
                    request.budget_guard = true;
                }
            }
            // Ineligible short replies stay on the ordinary lone-driver path.
            const latest = if (request.budget_guard) request.think_budget else request.max_tokens -| 1;
            if (governor.stall) |stall| {
                const earliest: usize = @max(stall.min_think_tokens, 2 * @as(usize, stall.window));
                if (earliest + srv.think_close.len <= latest) request.stall = stall;
            }
            if (governor.hesitation) |h| {
                const earliest = @as(usize, h.min_think) + h.count;
                if (earliest + srv.think_close.len <= latest) request.hesitation = h;
            }
        }
        if (request.think_budget > 0 or request.stall != null or request.hesitation != null or request.loop_guard or request.think_collapse_guard) {
            request.think_close = srv.think_close;
            request.think_end = srv.think_close_end;
        }
    }
    if (request.structure) |structure| if (structure.after) |end| {
        const deadline = @max(1, request.max_tokens - @min(32, request.max_tokens / 4));
        if (request.think_budget == 0 or request.think_budget > deadline) request.think_budget = deadline;
        request.budget_guard = true;
        request.think_end = end;
        request.think_close = try a.dupe(u32, &.{end});
    };
    const can_spec_grammar = srv.config.grammar_spec and (request.logit_control == null or request.logit_control.?.cfg.hook == null);
    request.grammar_spec = can_spec_grammar;
    request.grammar_spec_prune = can_spec_grammar and srv.config.grammar_spec_prune;
    if ((!can_spec_grammar and request.logit_control != null) or (request.logprobs.enabled and (request.think_budget != 0 or request.call != null))) request.drafts = false;
    // Adaptive depth observes a natural close even when no guard can force one.
    if (request.loop_auto and request.think_end == null) request.think_end = srv.think_close_end;
    return .{ .input = input, .request = request, .prompt_len = rendered.ids.len, .received = received, .thinking = thinking, .effort = effort, .sampled = sampling != null, .drafts = request.drafts, .stops = stops_opt, .preparing = preparing };
}

/// Submit a prepared request and collect its reply; ``sink`` hears the stream (null: not streamed).
pub fn generate(srv: *Server, cx: *Cx, prepared: Prepared, sink: ?Sink, gone: anytype) Failure!Reply {
    const a = cx.a;
    const io = srv.io;
    var request = prepared.request;
    const input = prepared.input;
    const received = prepared.received;
    const thinking = prepared.thinking;
    const effort = prepared.effort;
    const stops_opt = prepared.stops;
    var preparing = prepared.preparing;
    defer release(srv, preparing);
    if (request.background) {
        while (true) {
            const now = nowNs(io);
            const waiting = now < received + 150 * std.time.ns_per_ms or (srv.preparing.load(.acquire) > 0 and now < received + 2 * std.time.ns_per_s);
            if (!waiting) break;
            if (gone.check()) return error.Cancelled;
            std.Io.sleep(io, .fromMilliseconds(5), .awake) catch {};
        }
    }
    if (gone.check()) return error.Cancelled;
    var stop_hook: StopHook = .{ .srv = srv, .stops = .{ .strings = stops_opt.strings } };
    if (stops_opt.strings.len > 0) request.stop = .{ .ctx = &stop_hook, .check = StopHook.check };
    var box: Mailbox = .{ .io = io, .gpa = srv.gpa };
    defer box.deinit();
    const id = srv.next_id.fetchAdd(1, .monotonic);
    const submitted = nowNs(io);
    if (srv.keepalive) |k| k.begin(); // the GPU is busy: the idle ticker holds its commits
    defer if (srv.keepalive) |k| k.end();
    srv.engine.submit(id, &request, .{ .ctx = &box, .event = Mailbox.onEvent, .tokens_with_logprobs = if (request.logprobs.enabled) Mailbox.onTokens else null }) catch |e| return switch (e) {
        error.Busy => cx.fail(.capacity, "the engine is busy; retry shortly", .{}),
        error.Closed => cx.fail(.other, "the scheduler is closed", .{}),
    };
    release(srv, preparing); // a background request waits only while a foreground one prepares
    preparing = false;
    var gen: Generation = .{ .last_out_ns = streamTime(submitted), .structure = request.structure, .want_probs = request.logprobs.enabled, .srv = srv, .a = a, .box = &box, .id = id, .reply_id = input.id, .sink = sink, .thinking = thinking or reply_text.isChannel(srv.markers), .stops = .{ .strings = stops_opt.strings }, .ignore_eos = stops_opt.ignore_eos, .max_tokens = request.max_tokens, .tools = if (request.structure != null) &.{} else input.tools, .token_ids = input.token_ids };
    defer srv.noteRequest(prepared.prompt_len, box.cached orelse 0, gen.collected.items.len, box.stats, received, gen.first_ns, gen.last_ns);
    errdefer if (!gen.engine_done) gen.cancel(); // the engine writes to the mailbox until it says finished
    const result: Failure!Reply = blk: {
        if (sink != null and gen.tools.len > 0) gen.calls = tool_stream.Streamer.init(a, gen.tools) catch |e| break :blk e;
        gen.loop(gone) catch |e| break :blk e;
        break :blk gen.finish(cx, prepared.prompt_len, received, submitted, thinking, effort, prepared.sampled, prepared.drafts);
    };
    if (result) |_| {} else |e| logEnded(input.id, e, cx.message, prepared.prompt_len, gen.collected.items.len, seconds(nowNs(io) - received));
    return result;
}

/// The ``ended`` line of a submitted reply that ends without one: its client left, or it failed.
fn logEnded(id: []const u8, e: Failure, message: []const u8, prompt: usize, tokens: usize, after: f64) void {
    const why: ?[]const u8 = switch (e) {
        error.Cancelled => null,
        error.Refused => message, // once submitted, only the engine's own failure refuses
        else => @errorName(e),
    };
    var buf: [1024]u8 = undefined;
    log.line("{s}", .{log.ended(&buf, id, why, prompt, tokens, after)});
}

/// The reply to ``input``; ``sink`` hears the stream (null: not streamed). ``gone`` says the client left.
pub fn run(srv: *Server, cx: *Cx, input: Input, sink: ?Sink, gone: anytype) Failure!Reply {
    if (srv.config.compact_at == null) return generate(srv, cx, try prepare(srv, cx, input, gone), sink, gone);
    return @import("compact.zig").run(srv, cx, input, sink, gone);
}

/// The text a request's prepare renders and tokenizes, in bytes (its reservation's measure).
fn promptBytes(input: Input) usize {
    var n = prepare_gate.textBytes(input.messages);
    for (input.renderTools()) |t| n +|= prepare_gate.textBytes(t);
    if (input.prompt) |p| switch (p) {
        .text => |t| n +|= t.len,
        .ids => |toks| n +|= 4 * toks.len,
    };
    return n;
}

/// Give back a foreground request's preparing count: at its submit, or when it is never generated.
pub fn release(srv: *Server, preparing: bool) void {
    if (preparing) _ = srv.preparing.fetchSub(1, .acq_rel);
}

/// The text a stream has sent: Python's ``streamed = visible``, grown by its delta while it only grows.
const Shown = struct {
    text: std.ArrayList(u8) = .empty,
    chars: usize = 0,
    at: ?[*]const u8 = null, // where the last shown text lay; the decode buffer only grows, so that prefix holds
    extends: bool = false,

    /// Python's ``now[len(shown):]``; ``stable``: ``now`` lies in the append-only decode buffer.
    fn after(s: *Shown, now: []const u8, stable: bool) []const u8 {
        const sent = s.text.items;
        s.extends = (stable and s.at == now.ptr and now.len >= sent.len) or std.mem.startsWith(u8, now, sent);
        if (!s.extends) return reply_text.afterChars(now, s.chars);
        if (stable) s.at = now.ptr; // the buffer moved but kept its bytes: the next check is free again
        return now[sent.len..];
    }

    fn set(s: *Shown, a: Allocator, now: []const u8, delta: []const u8) Allocator.Error!void {
        if (s.extends) {
            try s.text.appendSlice(a, delta);
            s.chars += reply_text.charCount(delta);
        } else {
            s.text = .empty;
            try s.text.appendSlice(a, now);
            s.chars = reply_text.charCount(now);
        }
        s.at = now.ptr;
    }
};

/// The token loop and the text it streams.
const Generation = struct {
    last_out_ns: i96 = 0, // the last byte a streaming sink heard; a ping goes out after ping_after_ns of silence
    srv: *Server,
    a: Allocator,
    box: *Mailbox,
    id: api.Id,
    reply_id: []const u8, // the id the client gets, which the done line prints
    sink: ?Sink,
    thinking: bool,
    stops: reply_text.Stops,
    ignore_eos: bool,
    max_tokens: u32,
    tools: []const Value,
    calls: ?tool_stream.Streamer = null,
    collected: std.ArrayList(u32) = .empty,
    structure: ?api.Structure = null,
    checked_through: usize = 0,
    answer_offset: ?usize = null,
    want_probs: bool = false,
    logprobs: std.ArrayList(api.TokenLogprob) = .empty,
    content_at: ?usize = null,
    token_ids: bool = false, // the request asked for its ids back (Input.token_ids)
    visible: reply_text.Incremental = .{},
    hidden: std.ArrayList(u8) = .empty, // reused for the answer without its call blocks
    hide: reply_text.Hide = .{}, // what the stream filter read of the answer in the rounds before
    literals: std.ArrayList(reply_text.Literal) = .empty,
    reasoning_released: bool = false,
    held_at: usize = 0,
    answer_at: ?[*]const u8 = null, // the answer's buffer last round: the searches below go on only in the same one
    answer_len: usize = 0,
    channel_from: usize = 0, // where the search for a Harmony marker in the answer goes on
    dsml_from: usize = 0, // where the search for the answer's first DSML opener goes on
    dsml_at: ?usize = null, // the answer's first DSML opener, once found
    streamed: Shown = .{}, // what content streamed, kept apart from the decode buffer that grows under slices
    streamed_reasoning: Shown = .{},
    streaming_done: bool = false,
    held: bool = false, // hold mode: the answer from its first call's opener on waits for the reply's end (Reply.answer_deferred)
    first_ns: ?i96 = null,
    last_ns: ?i96 = null,
    reason: ?[]const u8 = null, // the server ended the reply (a stop string, the length) before the engine said so
    engine_done: bool = false,
    consumed: usize = 0,
    chunk_index: usize = 0,

    fn eos(g: *const Generation, t: u32) bool {
        return !g.ignore_eos and std.mem.indexOfScalar(u32, g.srv.eos, t) != null;
    }

    /// What closes a call the model's end token left open (``tool_parse.closeCall``); nothing when a stop string, the length or ``ignore_eos`` ended the reply instead.
    fn closeCall(g: *const Generation, text: []const u8) Allocator.Error![]const u8 {
        const t = g.collected.items;
        if (g.tools.len == 0 or t.len == 0 or !g.eos(t[t.len - 1])) return "";
        if (g.reasoning_released or g.literals.items.len != 0) return "";
        return tool_parse.closeCall(g.a, text, g.tools);
    }

    /// The engine's stop check, here: the newest tokens' text holds a stop string.
    fn stopHit(g: *Generation) Allocator.Error!bool {
        if (g.stops.strings.len == 0) return false;
        const t = g.collected.items;
        const tail = t[t.len -| g.stops.tail()..];
        const text = try g.srv.text.decode(g.a, tail);
        for (g.stops.strings) |s| if (std.mem.indexOf(u8, text, s) != null) return true;
        return false;
    }

    // A structured answer begins at the actual closing token. Literal tags
    // inside either channel are ordinary data and must never move that boundary.
    fn splitChannels(g: *Generation, text: []const u8, finished: bool) Allocator.Error!reply_text.Split {
        const structure = g.structure orelse {
            const cap = if (g.sink != null) g.srv.config.dsml_hold_max_bytes else 0;
            const split = try reply_text.splitThinkingCapped(g.a, text, finished, g.srv.markers, cap);
            if (split.released != 0 and !g.reasoning_released) {
                g.reasoning_released = true;
                g.logCap(split.released);
            }
            return split;
        };
        const end = structure.after orelse return .{ .reasoning = "", .answer = text };
        if (g.answer_offset == null) {
            const pieces = g.collected.items;
            if (std.mem.indexOfScalarPos(u32, pieces, g.checked_through, end)) |i| {
                g.answer_offset = (try g.srv.text.decode(g.a, pieces[0 .. i + 1])).len;
            }
            g.checked_through = pieces.len;
        }
        const offset = g.answer_offset orelse return .{ .reasoning = text, .answer = "" };
        const answer = text[@min(text.len, offset)..];
        return .{
            .reasoning = text[0..@min(text.len, offset -| g.srv.markers.close.len)],
            .answer = if (structure.kind == .json or structure.kind == .json_schema) std.mem.trimStart(u8, answer, "\n") else answer,
        };
    }

    /// Commits a round's tokens as ``LaneStream.commit`` would, then streams what they add.
    fn commit(g: *Generation, chunk: []const u32) Failure!void {
        var landed: usize = 0;
        for (chunk) |t| {
            if (g.reason != null) break;
            try g.collected.append(g.a, t);
            landed += 1;
            if (g.eos(t)) {
                g.reason = "stop";
            } else if (try g.stopHit()) {
                g.reason = "stop";
                g.srv.engine.cancel(g.id); // the engine ends EOS and length itself; a stop string is the server's
            } else if (g.collected.items.len >= g.max_tokens) g.reason = "length";
        }
        if (landed == 0) return;
        const arrived = nowNs(g.srv.io);
        if (g.first_ns == null) g.first_ns = arrived;
        g.last_ns = arrived;
        const sink = g.sink orelse return;
        if (g.streaming_done) return;
        var fresh: std.ArrayList(u32) = .empty;
        for (chunk[0..landed]) |t| {
            if (g.eos(t)) {
                g.streaming_done = true;
                break;
            }
            try fresh.append(g.a, t);
        }
        const all = try g.visible.extend(g.a, g.srv.text, decodeText, fresh.items);
        const text = g.stops.visible(all, true);
        if (g.visible.pending()) return; // a character still split across tokens
        var answer = text;
        if (g.thinking) {
            const split = try g.splitChannels(text, false);
            const piece = g.streamed_reasoning.after(split.reasoning, true);
            if (piece.len > 0) {
                try g.streamed_reasoning.set(g.a, split.reasoning, piece);
                try g.emit(sink, try deltaOf(g.a, "reasoning_content", piece));
            }
            answer = split.answer;
        }
        if (g.calls != null and g.srv.config.dsml_hold_max_bytes != 0) return g.streamCapped(sink, answer);
        if (g.calls != null and (g.held or (g.srv.config.tool_stream == .hold and reply_text.firstCall(answer) != null))) {
            g.held = true;
            return;
        }
        const shown = if (g.calls != null) try reply_text.hideIntoResume(g.a, &g.hidden, answer, &g.hide) else answer;
        try g.streamPrefix(sink, answer, shown);
    }

    fn logCap(g: *Generation, bytes: usize) void {
        log.line("dsml_hold_cap triggered id={s} held_bytes={d} cap={d}", .{ g.reply_id, bytes, g.srv.config.dsml_hold_max_bytes });
    }

    fn failOpen(g: *Generation, tag: reply_text.BlockTag, end: ?usize, visible_at: usize, anchor: usize, len: usize) Failure!void {
        try g.literals.append(g.a, .{
            .start = tag.at,
            .from = tag.at + tag.open.len,
            .close = tag.close,
            .end = end,
            .visible_at = visible_at,
            .held_through = anchor + g.srv.config.dsml_hold_max_bytes,
        });
        g.calls.?.dsml.abandon(tag.at);
        g.held = false;
        g.logCap(len - anchor);
    }

    /// Only search for a new hold after the last literal. Its quoted markup
    /// cannot re-arm hold mode, including when finish revisits the full text.
    fn holdStart(g: *Generation, answer: []const u8) ?usize {
        const from = if (g.literals.getLastOrNull()) |last| last.end orelse return null else 0;
        if (from >= answer.len) return null;
        return from + (reply_text.firstCall(answer[from..]) orelse return null);
    }

    fn streamCapped(g: *Generation, sink: Sink, answer: []const u8) Failure!void {
        const cap = g.srv.config.dsml_hold_max_bytes;
        const d = &g.calls.?.dsml;
        const live = g.srv.config.tool_stream == .live and sink.calls_live;
        while (true) {
            if (g.held and d.deferred) {
                if (answer.len -| g.held_at <= cap) return;
                try g.failOpen(d.tag, d.block_end.? + d.tag.close.len, g.streamed.text.items.len, g.held_at, answer.len);
            }
            if (g.literals.items.len != 0) {
                const last = &g.literals.items[g.literals.items.len - 1];
                if (last.end == null) last.advance(answer);
                if (d.pos < (last.end orelse answer.len)) d.skipLiteral(last.end orelse answer.len);
            }
            var limit: reply_text.HoldLimit = .{ .max_bytes = cap, .read = if (live) g.answer_len else null };
            if (live and d.midCall()) {
                limit.block = d.tag.at;
                limit.anchor = d.hold_anchor;
            }
            const shown = try reply_text.hideCapped(g.a, &g.hidden, answer, &g.hide, g.literals.items, &limit);
            if (limit.through) |end| {
                try g.streamPrefix(sink, answer[0..end], shown);
                continue;
            }
            if (limit.over) |tag| {
                // A single commit may include the whole block and following
                // prose. Give live strings a chance to advance up to N first.
                var safe = limit.anchor + cap;
                while (safe > tag.at and answer[safe] & 0xc0 == 0x80) safe -= 1;
                if (live and safe > g.answer_len) {
                    try g.streamPrefix(sink, answer[0..safe], shown);
                    if (g.held and d.deferred) continue;
                    if (d.midCall() and d.tag.at == tag.at and d.hold_anchor > limit.anchor) continue;
                }
                try g.failOpen(tag, null, limit.visible_at, limit.anchor, answer.len);
                continue;
            }
            if (g.srv.config.tool_stream == .hold) {
                // A short, closed block stays a call even with a long prose
                // tail. Stop withholding that tail once the budget is spent.
                if (g.holdStart(answer)) |at| {
                    g.held_at = at;
                    g.held = true;
                    if (g.literals.items.len == 0 and answer.len - at <= cap) return;
                }
            }
            try g.streamPrefix(sink, answer, shown);
            if (!g.held or !d.deferred or answer.len -| g.held_at <= cap) return;
        }
    }

    fn streamPrefix(g: *Generation, sink: Sink, answer: []const u8, shown: []const u8) Failure!void {
        if (answer.ptr != g.answer_at or answer.len < g.answer_len) {
            g.channel_from = 0;
            g.dsml_from = 0;
            g.dsml_at = null;
        }
        g.answer_at = answer.ptr;
        g.answer_len = answer.len;
        const visible_content = if (g.structure != null or g.literals.items.len != 0) shown else reply_text.streamingVisible(shown);
        // Hold leading whitespace while a tool-only reply is still possible; later prose sends it intact.
        const vis = if (g.calls != null and g.streamed.text.items.len == 0 and
            reply_text.pyStrip(visible_content).len == 0) "" else visible_content;
        const copied = @intFromPtr(vis.ptr) >= @intFromPtr(g.hidden.items.ptr) and @intFromPtr(vis.ptr) <= @intFromPtr(g.hidden.items.ptr) + g.hidden.items.len;
        if (g.calls) |*c| {
            // thinking off, the finish reads Harmony channels out of a text that holds their marker, so its parse no
            // longer reads this answer: the DSML streamer stops, and the finish follows the parse
            if (!g.thinking) {
                if (std.mem.indexOfPos(u8, answer, g.channel_from, "<|channel|>") != null) c.dsml.off = true;
                g.channel_from = @max(g.channel_from, answer.len -| ("<|channel|>".len - 1));
            }
            // a block under way ends before this round's prose, which can only come after it: a text delta between a
            // call's header and its last piece ends that call for a client (LiteLLM's Messages stream, /v1/responses)
            if (c.dsml.midCall()) {
                var early: std.ArrayList(Value) = .empty;
                try c.feedDsmlBlock(answer, &early);
                for (early.items) |d| try g.emit(sink, d);
                if (g.deferCalls(sink)) return;
            }
        }
        const delta = g.streamed.after(vis, !copied);
        if (delta.len > 0) {
            try g.streamed.set(g.a, vis, delta);
            try g.emitProse(sink, vis, vis.len - delta.len);
        }
        if (g.calls) |*c| {
            if (g.srv.config.tool_stream == .hold and g.srv.config.dsml_hold_max_bytes != 0) return;
            var out: std.ArrayList(Value) = .empty;
            try c.feed(g.beforeDsml(answer), &out); // never the reasoning, nor a DSML block's arguments: a call they quote is not made
            try c.feedDsml(answer, &out); // DeepSeek-V4.1's DSML calls as they decode, never the reasoning
            for (out.items) |d| try g.emit(sink, d);
            _ = g.deferCalls(sink);
        }
    }

    /// The one-call policy has a second XML filter. Bypass it only over the
    /// literal bytes, even when one commit also includes ordinary prose.
    fn emitProse(g: *Generation, sink: Sink, vis: []const u8, start: usize) Failure!void {
        var pos = start;
        if (sink.literal) |literal| for (g.literals.items) |span| {
            if (pos >= vis.len or span.visible_at >= vis.len) break;
            const end = if (span.end) |e| @min(vis.len, span.visible_at + (e - span.start)) else vis.len;
            if (end <= pos) continue;
            if (pos < span.visible_at) try g.emit(sink, .{ .string = vis[pos..span.visible_at] });
            var raw = sink;
            raw.call = literal;
            try g.emit(raw, .{ .string = vis[@max(pos, span.visible_at)..end] });
            pos = end;
        };
        if (pos < vis.len) try g.emit(sink, .{ .string = vis[pos..] });
    }

    /// The streamer withheld a block's completion (``Dsml.deferred``): the rest of the answer waits for the reply's end, so
    /// no prose goes out between a call's pieces and what completes it. The one-call policy sends no call deltas.
    fn deferCalls(g: *Generation, sink: Sink) bool {
        const c = &(g.calls orelse return false);
        if (!c.dsml.deferred or !sink.calls_live) return false;
        g.held = true;
        g.held_at = c.dsml.block_end.? + c.dsml.tag.close.len;
        return true;
    }

    /// ``tool_parse.beforeDsml`` of an answer that grows in place round by round: an opener found stays the first one.
    fn beforeDsml(g: *Generation, answer: []const u8) []const u8 {
        if (g.dsml_at == null) {
            if (reply_text.nextBlock(answer, g.dsml_from)) |tag| {
                g.dsml_at = tag.at;
            } else g.dsml_from = answer.len -| (reply_text.functions_open.len - 1);
        }
        return answer[0 .. g.dsml_at orelse answer.len];
    }

    // The content channel starts after the thinking marker and its formatting
    // newlines. Keep pieces of a split character together until text is visible.
    fn contentProbs(g: *Generation) []const api.TokenLogprob {
        if (!g.want_probs) return &.{};
        const tokens = if (g.ignore_eos) g.collected.items else reply_text.stripTrailing(g.collected.items, g.srv.eos);
        if (g.content_at == null) {
            var i: usize = 0;
            if (g.thinking) if (g.srv.text.tokenId(g.srv.markers.close)) |end| {
                i = reply_text.reasoningCount(tokens, end);
                const trim = if (g.structure) |s| s.kind == .json or s.kind == .json_schema else true;
                while (trim and i < tokens.len) : (i += 1) {
                    const id = tokens[i];
                    const pieces = g.srv.vocab.?.tokens;
                    if (id >= pieces.len or pieces[id].len == 0 or std.mem.trim(u8, pieces[id], "\n").len > 0) break;
                }
            };
            if (i == tokens.len) return &.{};
            g.content_at = i;
        }
        return g.logprobs.items[g.content_at.?..tokens.len];
    }

    fn emit(g: *Generation, sink: Sink, delta: Value) Failure!void {
        if (sink.probabilities) |send| if (delta == .string or delta.strField("content") != null) send(sink.ctx, g.contentProbs());
        const sent = sink.call(sink.ctx, delta) catch {
            g.cancel();
            return error.Cancelled;
        };
        // what the client heard last: a delta its route filtered away, and rounds that send nothing (a value waiting past
        // a closer inside it), count as silence
        if (sent) g.last_out_ns = streamTime(nowNs(g.srv.io));
    }

    /// Only actual output resets the deadline, including during prefill and held decode rounds.
    fn keepAlive(g: *Generation) Failure!void {
        const sink = g.sink orelse return;
        const ping = sink.ping orelse return;
        const now = streamTime(nowNs(g.srv.io));
        const interval = @as(i96, g.srv.config.sse_data_keepalive_s) * std.time.ns_per_s;
        if (interval == 0) {
            if (now - g.last_out_ns <= ping_after_ns) return;
        } else {
            if (g.reason != null or g.engine_done or now - g.last_out_ns < interval) return;
            // The engine can finish during the timed wait or the last commit.
            const m = g.box;
            m.mutex.lockUncancelable(m.io);
            const ended = m.finished and g.chunk_index == m.chunks.items.len;
            m.mutex.unlock(m.io);
            if (ended) return;
        }
        ping(sink.ctx) catch {
            g.cancel();
            return error.Cancelled;
        };
        g.last_out_ns = now;
    }

    /// Ends the request and waits for the engine; one it ended unfinished counts as a disconnect, as the Mac scheduler counts it.
    fn cancel(g: *Generation) void {
        if (!g.engine_done) g.srv.engine.cancel(g.id);
        g.drain();
        if (g.box.reason == .cancelled and g.reason == null) g.srv.metrics.disconnected(g.srv.io);
    }

    /// Waits for the engine's own end, so the request it holds may be freed.
    fn drain(g: *Generation) void {
        const m = g.box;
        m.mutex.lockUncancelable(m.io);
        defer m.mutex.unlock(m.io);
        while (!m.finished) m.cond.waitUncancelable(m.io, &m.mutex);
        g.engine_done = true;
    }

    /// Takes rounds until the reply ends; a client that leaves cancels it.
    fn loop(g: *Generation, gone: anytype) Failure!void {
        const m = g.box;
        while (true) {
            m.mutex.lockUncancelable(m.io);
            var chunk: ?[]u32 = null;
            var ended = false;
            if (m.lost) {
                m.mutex.unlock(m.io);
                return error.OutOfMemory;
            }
            if (g.chunk_index < m.chunks.items.len) {
                const end = m.chunks.items[g.chunk_index];
                g.chunk_index += 1;
                if (g.want_probs) {
                    if (end > m.logprobs.items.len) {
                        m.mutex.unlock(m.io);
                        return error.Failed;
                    }
                    g.logprobs.appendSlice(g.a, m.logprobs.items[g.consumed..end]) catch {
                        m.mutex.unlock(m.io);
                        return error.OutOfMemory;
                    };
                }
                chunk = g.a.dupe(u32, m.tokens.items[g.consumed..end]) catch {
                    m.mutex.unlock(m.io);
                    return error.OutOfMemory;
                };
                g.consumed = end;
            } else if (m.finished) {
                ended = true;
            } else {
                m.cond.waitTimeout(m.io, &m.mutex, .{ .duration = .{ .raw = .fromMilliseconds(50), .clock = .awake } }) catch {};
            }
            m.mutex.unlock(m.io);
            if (ended) {
                g.engine_done = true;
                return;
            }
            if (gone.check()) {
                g.cancel();
                return error.Cancelled;
            }
            const tokens = chunk orelse {
                try g.keepAlive();
                continue;
            };
            if (g.reason == null) try g.commit(tokens);
            try g.keepAlive(); // rounds keep coming while a value waits past a closer inside it
        }
    }

    fn finish(g: *Generation, cx: *Cx, prompt_len: usize, received: i96, submitted: i96, thinking: bool, effort: ?[]const u8, exact: bool, drafts: bool) Failure!Reply {
        const a = g.a;
        const m = g.box;
        if (!g.engine_done) g.drain();
        // The last token may reach max_tokens without closing the grammar.
        // A local length/stop observation must not hide that engine failure.
        if (g.structure != null and m.reason == .failed) return cx.other(if (m.message.len > 0) try a.dupe(u8, m.message) else "the reply failed");
        const reason: []const u8 = g.reason orelse switch (m.reason) {
            .stop => "stop",
            .length => "length",
            .cancelled => "cancelled",
            .failed => return cx.other(if (m.message.len > 0) try a.dupe(u8, m.message) else "the reply failed"),
        };
        const finished_ns = nowNs(g.srv.io);
        const content_tokens = if (g.ignore_eos) g.collected.items else reply_text.stripTrailing(g.collected.items, g.srv.eos);
        const raw = try g.srv.text.decode(a, content_tokens);
        const visible = g.stops.visible(raw, false);
        if (g.structure != null and visible.len != raw.len) return cx.other("stop sequence truncated structured output");
        // closed before the think split, so a call ending an unclosed think block is the answer
        const close = try g.closeCall(visible);
        const text = if (close.len > 0) try std.mem.concat(a, u8, &.{ visible, close }) else visible;
        var content: []const u8 = text;
        var reasoning: ?[]const u8 = null;
        if (g.thinking) {
            const split = try g.splitChannels(text, true);
            const r = reply_text.pyStrip(split.reasoning);
            reasoning = if (r.len > 0) r else null;
            content = split.answer;
        } else if (g.structure == null and g.literals.items.len == 0) {
            const h = reply_text.parseHarmony(text);
            content = h.content;
            reasoning = h.reasoning;
        }
        if (g.sink) |sink| emit: {
            const thought = g.streamed_reasoning.text.items;
            if (reasoning) |r| if (std.mem.startsWith(u8, r, thought) and r.len > thought.len)
                try g.emit(sink, try deltaOf(a, "reasoning_content", r[thought.len..]));
            // a call's opener the live rounds did not show (a stop string's start held it back): held as well. Thinking
            // off, the streamers below read the text before the Harmony split, so that text says
            if (g.calls != null and g.srv.config.dsml_hold_max_bytes != 0 and content.len > g.answer_len and
                std.mem.startsWith(u8, content, g.calls.?.dsml.seen.items)) try g.streamCapped(sink, content);
            if (g.calls != null and g.srv.config.tool_stream == .hold and g.holdStart(if (g.thinking) content else text) != null) g.held = true;
            if (g.held) break :emit; // the rest of the answer and its calls: the route, from the parse (Reply.answer_deferred)
            var shown = if (g.calls != null) try reply_text.hideExcept(a, content, g.literals.items, true) else content;
            // Drop held whitespace only after a real call parsed; whitespace-only answers are still sent.
            if (g.calls != null and g.streamed.text.items.len == 0 and reply_text.pyStrip(shown).len == 0) {
                const parsed = try tool_parse.parseExcept(a, content, g.tools, null, g.literals.items);
                if (parsed.calls != null) shown = "";
            }
            const sent = g.streamed.text.items;
            if (g.calls) |*c| if (c.dsml.needsFinish()) {
                // the parse reads `content`: the streamer goes on only where that extends the answer it read (thinking
                // off, the Harmony split can give another text), and a block under way ends before the prose tail
                c.dsml.verify(content);
                if (c.dsml.midCall()) {
                    var early: std.ArrayList(Value) = .empty;
                    try c.finishDsmlBlock(content, &early);
                    for (early.items) |d| try g.emit(sink, d);
                }
            };
            if (g.deferCalls(sink)) break :emit;
            if (std.mem.startsWith(u8, shown, sent) and shown.len > sent.len) try g.emit(sink, .{ .string = shown[sent.len..] });
            // thinking off, the parse reads the final Harmony channel: a call only the text outside it holds is none
            const channels = g.srv.config.tool_stream == .live and !g.thinking and std.mem.indexOf(u8, text, "<|channel|>") != null;
            if (g.calls) |*c| if (close.len > 0 and c.dsml.released == 0 and !channels) {
                // the streamer reads the closers as markup the model wrote, so the call ends with the same deltas (after
                // DSML calls went out, the finish's check sends such a call under the next index instead)
                var out: std.ArrayList(Value) = .empty;
                try c.feed(if (g.thinking) content else text, &out);
                for (out.items) |d| try g.emit(sink, d);
            };
            if (g.calls) |*c| if (c.dsml.needsFinish()) {
                // a stream that sent DSML calls reads the whole answer once more: what its last tokens held back (a stop
                // string's start, a split character) ends the calls they began, as the parse reads them
                var out: std.ArrayList(Value) = .empty;
                try c.finishDsml(content, &out);
                for (out.items) |d| try g.emit(sink, d);
            };
            _ = g.deferCalls(sink);
        }
        const prefilled = m.prefilled_ns;
        const total = seconds(finished_ns - submitted);
        const decode_s: f64 = if (prefilled) |p| @max(0, seconds(finished_ns - p)) else 0;
        const decode_tokens = g.collected.items.len -| 1;
        const runtime = try json.newObject(a);
        const timing = m.stats.mask_stats;
        if (timing.count > 0) {
            const metrics = try json.newObject(a);
            try metrics.put(a, "count", try json.intValue(a, timing.count));
            inline for (.{ "p50", "p95", "p99", "max" }) |name| try metrics.put(a, name, .{ .float = @field(timing, name) });
            try runtime.put(a, "logit_mask_ms", .{ .object = metrics });
        }
        if (g.tools.len > 0 and !(builtin.is_test and output_diagnostics.test_off)) if (output_diagnostics.toolWarning(content)) |warning| {
            const code = @tagName(warning);
            try runtime.put(a, "tool_parse_warning", .{ .string = code });
            log.line("warning: {s} tool_parse_warning={s}", .{ g.reply_id, code });
        };
        try runtime.put(a, "enable_thinking", .{ .bool = thinking });
        try runtime.put(a, "reasoning_effort", if (!thinking) .{ .string = "none" } else if (effort) |e| .{ .string = e } else .null);
        try runtime.put(a, "engine", .{ .string = g.srv.info.name });
        try runtime.put(a, "tokens_per_second", .{ .float = if (decode_s > 0) @as(f64, @floatFromInt(decode_tokens)) / decode_s else 0 });
        try runtime.put(a, "seconds", .{ .float = @max(0, total) });
        try runtime.put(a, "prefill_seconds", if (m.stats.prefill_seconds) |p| .{ .float = p } else .null);
        const widths = try a.alloc(Value, m.widths.len);
        for (m.widths, widths) |w, *slot| slot.* = try json.intValue(a, w);
        try runtime.put(a, "prefill_widths", .{ .array = widths });
        const raised = try a.alloc(Value, m.raised.len);
        for (m.raised, raised) |r, *slot| slot.* = .{ .bool = r };
        try runtime.put(a, "prefill_raised", .{ .array = raised });
        try runtime.put(a, "time_to_first_token", if (g.first_ns) |t| .{ .float = seconds(t - received) } else .null);
        try runtime.put(a, "sampling", .{ .string = if (exact) "exact" else "greedy" });
        try runtime.put(a, "drafts", .{ .bool = drafts });
        const sha = tokenSha(g.collected.items);
        try runtime.put(a, "token_sha", .{ .string = try a.dupe(u8, &sha) });
        if (g.token_ids) {
            const got = try a.alloc(Value, g.collected.items.len);
            for (g.collected.items, got) |t, *slot| slot.* = try json.intValue(a, t);
            try runtime.put(a, "token_ids", .{ .array = got });
        }
        try runtime.put(a, "min_rows", try json.intValue(a, m.stats.min_rows));
        if (m.stats.loop_period) |period| {
            const loop_field = try json.newObject(a);
            try loop_field.put(a, "period", try json.intValue(a, period));
            try runtime.put(a, "loop", .{ .object = loop_field });
        }
        const s = m.stats;
        const spec = try json.newObject(a);
        try spec.put(a, "rounds", try json.intValue(a, s.rounds));
        try spec.put(a, "drafted", try json.intValue(a, s.drafted));
        try spec.put(a, "accepted", try json.intValue(a, s.accepted));
        try spec.put(a, "acceptance_rate", .{ .float = if (s.drafted > 0) @as(f64, @floatFromInt(s.accepted)) / @as(f64, @floatFromInt(s.drafted)) else 0 });
        try spec.put(a, "tokens_per_round", .{ .float = if (s.rounds > 0) @as(f64, @floatFromInt(g.collected.items.len)) / @as(f64, @floatFromInt(s.rounds)) else 0 });
        if (m.telemetry.len > 0) if ((try json.parse(a, m.telemetry)) == .ok) try spec.put(a, "proposer", (try json.parse(a, m.telemetry)).ok);
        const think_end: ?u32 = if (thinking) g.srv.text.tokenId(g.srv.markers.close) else null;
        const reply: Reply = .{
            .literals = g.literals.items,
            .structured = g.structure != null,
            .logprobs = g.contentProbs(),
            .content = content,
            .stop_sequence = g.stops.matched(raw),
            .reasoning = reasoning,
            .tool_calls_streamed = g.calls != null and g.calls.?.streamed,
            .streamed_calls = if (g.calls) |*c| c.dsml.streamed() else &.{},
            .answer_deferred = g.held,
            .withheld = if (g.calls) |*c| c.dsml.withheld.items else &.{},
            .wire_calls = if (g.calls) |*c| try c.dsml.wire(a) else &.{},
            .finish_reason = reason,
            .prompt_tokens = prompt_len,
            .cached_tokens = m.cached orelse 0,
            .completion_tokens = g.collected.items.len,
            .reasoning_tokens = reply_text.reasoningCount(g.collected.items, think_end),
            .runtime = .{ .object = runtime },
            .speculative = .{ .object = spec },
        };
        if (s.rep_guard_hit) |hit| {
            log.line("rep_guard triggered id={s} period={d} reps={d} repeated_tokens={d} total_tokens={d}", .{ g.reply_id, hit.period, hit.reps, hit.repeated_tokens, hit.total_tokens });
        } else if (std.mem.eql(u8, reason, "length") and thinking and reply_text.pyStrip(content).len == 0)
            log.line("warning: a reply reached max_tokens while still thinking, so its content is empty and its text is all in reasoning_content; raise max_tokens, or send chat_template_kwargs {{\"enable_thinking\": false}} (server: --no-thinking)", .{});
        var cycle_text: [32]u8 = undefined;
        const cycle = if (s.loop_period) |period| std.fmt.bufPrint(&cycle_text, " loop=period:{d}", .{period}) catch "" else "";
        log.line("done {s} prompt={d} cached={d} thinking={s} effort={s} tokens={d} sha={s} finish={s}{s} rounds={d} accepted={d}/{d}", .{ g.reply_id, prompt_len, reply.cached_tokens, if (thinking) "True" else "False", if (thinking) effort orelse "none" else "none", g.collected.items.len, sha, reason, cycle, s.rounds, s.accepted, s.drafted });
        return reply;
    }
};

/// The request's stop strings as the engine checks them after each token: the newest tokens' text holds one.
const StopHook = struct {
    srv: *Server,
    stops: reply_text.Stops,

    fn check(ctx: *anyopaque, emitted: []const u32) bool {
        const h: *StopHook = @ptrCast(@alignCast(ctx));
        var arena: std.heap.ArenaAllocator = .init(h.srv.gpa);
        defer arena.deinit();
        const tail = emitted[emitted.len -| h.stops.tail()..];
        const text = h.srv.text.decode(arena.allocator(), tail) catch return false;
        for (h.stops.strings) |stop| if (std.mem.indexOf(u8, text, stop) != null) return true;
        return false;
    }
};

fn decodeText(t: anytype, a: Allocator, tokens: []const u32) ![]u8 {
    return t.decode(a, tokens);
}

/// ``{key: text}``: a streamed delta (role, content or reasoning_content).
pub fn deltaOf(a: Allocator, key: []const u8, text: []const u8) Allocator.Error!Value {
    const o = try json.newObject(a);
    try o.put(a, key, .{ .string = text });
    return .{ .object = o };
}

/// The reply's token ids hashed: drafted and ``"draft": false`` replies must match.
pub fn tokenSha(tokens: []const u32) [12]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    var buf: [16]u8 = undefined;
    for (tokens, 0..) |t, i| {
        if (i > 0) h.update(",");
        h.update(std.fmt.bufPrint(&buf, "{d}", .{t}) catch unreachable);
    }
    var d: [32]u8 = undefined;
    h.final(&d);
    var out: [12]u8 = undefined;
    const hex = std.fmt.bytesToHex(d[0..6].*, .lower);
    @memcpy(&out, &hex);
    return out;
}

test "SSE keepalive covers the prefill wait and stops with generation" {
    const Wait = struct {
        box: *Mailbox,
        pings: usize = 0,
        threadlocal var time: i96 = 0;

        fn read() i96 {
            return time;
        }

        fn check(w: *@This()) bool {
            time += 15 * std.time.ns_per_s;
            if (time == 45 * std.time.ns_per_s)
                Mailbox.onEvent(w.box, 0, &.{ .finished = .{ .reason = .stop } });
            return false;
        }

        fn ping(ctx: *anyopaque) error{Closed}!void {
            const w: *@This() = @ptrCast(@alignCast(ctx));
            w.pings += 1;
        }

        fn call(_: *anyopaque, _: Value) error{Closed}!bool {
            unreachable;
        }
    };
    var srv: Server = undefined;
    srv.io = std.testing.io;
    srv.config = .{ .served_name = "test", .model_ids = &.{}, .sse_data_keepalive_s = 15 };
    var box: Mailbox = .{ .io = srv.io, .gpa = std.testing.allocator };
    defer box.deinit();
    var wait: Wait = .{ .box = &box };
    var g: Generation = .{
        .a = std.testing.allocator,
        .srv = &srv,
        .box = &box,
        .id = 0,
        .reply_id = "test",
        .sink = .{ .ctx = &wait, .call = Wait.call, .ping = Wait.ping },
        .thinking = false,
        .stops = .{ .strings = &.{} },
        .ignore_eos = false,
        .max_tokens = 1,
        .tools = &.{},
    };
    Wait.time = 0;
    test_stream_clock = Wait.read;
    defer test_stream_clock = null;
    try g.loop(&wait);
    try std.testing.expect(g.engine_done and box.prefilled_ns == null);
    Wait.time += 60 * std.time.ns_per_s;
    try g.keepAlive();
    try std.testing.expectEqual(2, wait.pings);
}
