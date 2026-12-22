//! The server: one engine and tokenizer behind the HTTP routes, one thread a connection.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json.zig");
const errors = @import("errors.zig");
const fields = @import("fields.zig");
const auth = @import("auth.zig");
const metrics = @import("metrics.zig");
const model_text = @import("model_text.zig");
const reply_text = @import("reply_text.zig");
const http_conn = @import("http_conn.zig");
const listener_mod = @import("listener.zig");
const routes = @import("routes.zig");
const responses = @import("responses.zig");
const grammar = @import("grammar.zig");
const clock = @import("clock.zig");
const prompt = @import("prompt.zig");
const tool_specs = @import("tool_specs.zig");
const chunk_plan = @import("chunk_plan.zig");
const log = @import("log.zig");
const prepare_gate = @import("prepare_gate.zig");
const tool_streaming = @import("tool_streaming.zig");
const Value = json.Value;
const Cx = errors.Cx;
const Allocator = std.mem.Allocator;

/// A kept-alive connection's arena keeps at most this much between its requests.
const connection_keep: usize = 1 << 20;

/// auto compacts near the window. fraction compacts past that share of it.
pub const CompactAt = union(enum) { auto, fraction: f64 };

pub const loop_fields = [_][]const u8{ "loop_mode", "loop_depth", "loop_cd_omega", "loop_cd_ref", "loop_cd_space", "loop_cd_margin" };
pub const LoopParams = api.LoopRunParams;

pub const LoopConfig = struct {
    dir: []const u8 = "",
    mode: api.LoopMode = .off,
    think_escape: bool = false,
    defaults: LoopParams = .{ .depth = 2 },

    /// Absolute depth limit supported by the loaded backend; one on a stock engine.
    max_depth: u8 = 1,

    pub fn parseDepth(v: []const u8) !u8 {
        const d = std.fmt.parseInt(u8, v, 10) catch return error.BadLoopDepth;
        if (d < 1 or d > 4) return error.BadLoopDepth;
        return d;
    }

    pub fn parseOmega(v: []const u8) !f32 {
        const w = std.fmt.parseFloat(f64, v) catch return error.BadLoopOmega;
        if (!std.math.isFinite(w) or w < 0 or w > 1) return error.BadLoopOmega;
        return @floatCast(w);
    }

    pub fn fromEnv(dir: []const u8, mode: ?[]const u8, depth: ?[]const u8, omega: ?[]const u8, ref: ?[]const u8, max_depth: u8) !LoopConfig {
        if (dir.len == 0) return .{};
        if (max_depth < 2) return error.LoopEngineUnavailable;
        const d = if (depth) |v| try parseDepth(v) else 2;
        const w = if (omega) |v| try parseOmega(v) else 0;
        const m = if (mode) |v| std.meta.stringToEnum(api.LoopMode, v) orelse return error.BadLoopMode else api.LoopMode.auto;
        const r = if (ref) |v| std.meta.stringToEnum(api.CdRef, v) orelse return error.BadLoopRef else api.CdRef.prev;
        if (d > max_depth and m != .off) return error.UnsupportedLoopDepth;
        return .{ .dir = dir, .mode = m, .think_escape = true, .defaults = .{ .depth = d, .cd_omega = w, .cd_ref = r }, .max_depth = max_depth };
    }

    /// The top-level field wins for that field only. Keep explicit JSON null
    /// distinct from an absent field so a malformed override gets a 400.
    fn field(body: Value, kwargs: ?Value, name: []const u8) ?Value {
        return body.get(name) orelse (if (kwargs) |v| v.get(name) else null);
    }

    pub fn resolve(self: LoopConfig, cx: *Cx, body: Value, thinking: bool) errors.Refused!LoopParams {
        var loop_auto: bool = undefined;
        return self.resolveWithMode(cx, body, thinking, &loop_auto);
    }

    fn resolveWithMode(self: LoopConfig, cx: *Cx, body: Value, thinking: bool, loop_auto: *bool) errors.Refused!LoopParams {
        const kwargs = body.get("chat_template_kwargs");
        var p = self.defaults;
        var mode = self.mode;
        if (field(body, kwargs, "loop_mode")) |v| {
            const invalid = "loop_mode must be off, auto or always";
            const name = v.str() orelse return cx.refuse(invalid);
            mode = std.meta.stringToEnum(api.LoopMode, name) orelse return cx.refuse(invalid);
            // Only a request-selected mode raises the active default. Explicit depth still wins.
            p.depth = @max(2, p.depth);
        }
        const depth = field(body, kwargs, "loop_depth");
        if (depth) |d| {
            const n = d.int64() orelse return cx.refuse("loop_depth must be an integer from 1 to 4");
            if (n < 1 or n > 4) return cx.refuse("loop_depth must be an integer from 1 to 4");
            p.depth = @intCast(n);
        } else p.depth = switch (mode) {
            .off => 1,
            .auto => if (thinking) p.depth else 1,
            .always => p.depth,
        };
        if (p.depth > self.max_depth) {
            if (self.max_depth == 1) return cx.refuse("loop_depth greater than 1 requires a loaded loop adapter");
            return cx.fail(.request, "loop_depth exceeds the engine maximum of {d}", .{self.max_depth});
        }
        if (field(body, kwargs, "loop_cd_omega")) |v| {
            const w = switch (v) {
                .int, .float => v.float64() orelse return cx.refuse("loop_cd_omega must be a number from 0 to 1"),
                else => return cx.refuse("loop_cd_omega must be a number from 0 to 1"),
            };
            if (!std.math.isFinite(w) or w < 0 or w > 1) return cx.refuse("loop_cd_omega must be a number from 0 to 1");
            p.cd_omega = @floatCast(w);
        }
        if (field(body, kwargs, "loop_cd_ref")) |v| {
            const name = v.str() orelse return cx.refuse("loop_cd_ref must be prev or first");
            p.cd_ref = std.meta.stringToEnum(api.CdRef, name) orelse return cx.refuse("loop_cd_ref must be prev or first");
        }
        if (field(body, kwargs, "loop_cd_space")) |v| {
            const name = v.str() orelse return cx.refuse("loop_cd_space must be hidden or logits");
            p.cd_space = std.meta.stringToEnum(@FieldType(LoopParams, "cd_space"), name) orelse return cx.refuse("loop_cd_space must be hidden or logits");
        }
        if (field(body, kwargs, "loop_cd_margin")) |v| {
            const margin = switch (v) {
                .int, .float => v.float64() orelse return cx.refuse("loop_cd_margin must be a number from 0 to 1"),
                else => return cx.refuse("loop_cd_margin must be a number from 0 to 1"),
            };
            if (!std.math.isFinite(margin) or margin < 0 or margin > 1) return cx.refuse("loop_cd_margin must be a number from 0 to 1");
            p.cd_margin = @floatCast(margin);
        }
        loop_auto.* = mode == .auto and depth == null and p.active();
        return p.canonical();
    }
};

pub const Governor = struct {
    reserve: ?api.governor.Reserve = null,
    stall: ?api.governor.Stall = null,
    hesitation: ?api.governor.Hesitation = null,
    rep_guard: ?api.RepGuardConfig = null,
};

pub const Config = struct {
    served_name: []const u8,
    /// The served name first, then aliases, without repeats.
    model_ids: []const []const u8,
    default_max_tokens: i64 = 4096,
    enable_thinking: bool = true,
    reasoning_effort: ?[]const u8 = null,
    thinking_budget: i64 = 0,
    governor: Governor = .{},
    loop_guard: bool = false,
    loop: LoopConfig = .{},
    /// The chat template sees no assistant turn's reasoning_content: a client that replays every turn's reasoning
    /// (DeepSeek-V4.1's template keeps it all once tools are present) no longer feeds the model its own earlier thinking.
    drop_reasoning_history: bool = false,
    /// Seconds the idle keepalive runs after the last request ends (0: off).
    keep_warm_s: i64 = 900,
    dashboard: bool = false,
    /// Sampling when a request names none (generation_config.json and the serve flags), or null for greedy.
    default_sampling: ?Value = null,
    use_drafts: bool = true,
    grammar_spec: bool = false,
    grammar_spec_prune: bool = false,
    copy_prediction: bool = false,
    seed_salt: i64 = 0,
    /// TENSORFOLD_REQUEST_LOG: where chat and completion bodies are appended; null: nowhere.
    request_log: ?[]const u8 = null,
    /// Null keeps every reply identical to a server that has no compaction.
    compact_at: ?CompactAt = null,
    /// Tokens of the recent tail kept whole. Null uses min(20000, a quarter of the window).
    compact_keep: ?u32 = null,
    /// Directory of the stored note, or null when notes are not stored.
    compact_memory: ?[]const u8 = null,
    timeouts: http_conn.Timeouts = .{},
    /// TENSORFOLD_PREPARE_FLOOR_GIB: the MemAvailable a prompt's render and tokenization leave at least while others
    /// are in flight (prepare_gate); 0: no gate.
    prepare_floor_gib: f64 = prepare_gate.default_floor_gib,
    /// TENSORFOLD_TOOL_STREAM: how a stream with tools sends its calls.
    tool_stream: tool_streaming.Mode = .live,
    /// Zero keeps unlimited DSML buffering and the legacy comment heartbeat.
    dsml_hold_max_bytes: u32 = 0,
    sse_data_keepalive_s: u32 = 0,
};

pub const Server = struct {
    gpa: Allocator,
    io: std.Io,
    engine: api.Engine,
    info: api.Info,
    text: model_text.Text,
    vocab: ?api.logits_processor.VocabIndex = null,
    config: Config,
    keys: ?*auth.Store,
    late_system: []const u8 = "system",
    needs_user_after_tool: bool = false,
    markers: reply_text.Markers = reply_text.think_markers,
    chunks: chunk_plan.Plan = .{},
    effort_levels: []const []const u8 = &.{},
    /// The engine's numbers for its efforts (Info.efforts); empty: the template hears the names.
    effort_values: []const api.Effort = &.{},
    eos: []const u32 = &.{},
    think_close: []const u32 = &.{},
    think_close_end: ?u32 = null,
    metrics: metrics.Metrics,
    store: responses.Store,
    next_id: std.atomic.Value(u64) = .init(1),
    /// Connections open now; a stop waits for them before freeing what they read.
    open_connections: std.atomic.Value(u32) = .init(0),
    /// The idle keepalive on the engine's queue, armed by --keep-warm; null when off or not Metal.
    keepalive: ?*api.keepalive.Keepalive = null,
    preparing: std.atomic.Value(i64) = .init(0),
    /// Concurrent prompt preparations held under the memory floor (prepare_gate).
    gate: prepare_gate.Gate = .{},
    vision_cache: prompt.VisionCache = .{},
    arena: std.heap.ArenaAllocator,

    /// Reads what the template and tokenizer decide once: late system role, think markers, efforts, the forced close.
    pub fn init(gpa: Allocator, io: std.Io, engine: api.Engine, text: model_text.Text, config: Config, keys: ?*auth.Store) !*Server {
        const srv = try gpa.create(Server);
        srv.* = .{ .gpa = gpa, .io = io, .engine = engine, .info = engine.info(), .text = text, .config = config, .keys = keys, .metrics = .{ .gpa = gpa, .governor_enabled = config.governor.reserve != null or config.governor.stall != null or config.governor.hesitation != null }, .store = .{ .gpa = gpa }, .gate = .init(config.prepare_floor_gib), .arena = .init(gpa) };
        errdefer srv.deinit();
        if (envOn("TF_DS_VISION_PREP_CACHE")) {
            const mib = if (std.c.getenv("TF_DS_VISION_PREP_CACHE_MIB")) |v| std.fmt.parseInt(usize, std.mem.span(v), 10) catch 0 else 256;
            srv.vision_cache.limit = std.math.mul(usize, mib, 1 << 20) catch 0;
        }
        if (config.keep_warm_s > 0) if (engine.keepaliveTarget()) |target| {
            srv.keepalive = api.keepalive.Keepalive.start(gpa, io, target, @as(i64, config.keep_warm_s) * std.time.ns_per_s) catch |e| blk: {
                log.line("idle keepalive off: {s}", .{@errorName(e)});
                break :blk null;
            };
        };
        const a = srv.arena.allocator();
        srv.eos = try a.dupe(u32, text.eosIds());
        if (srv.info.structures or srv.info.logprobs) {
            const tokens = try a.alloc([]const u8, text.vocabSize());
            for (tokens, 0..) |*piece, id| piece.* = try text.rawTokenBytes(a, @intCast(id)) orelse "";
            srv.vocab = try api.logits_processor.VocabIndex.build(a, tokens);
        }
        if (text.tokenId(reply_text.channel_markers.close) != null) srv.markers = reply_text.channel_markers;
        if (srv.info.efforts.len > 0) {
            // a family whose template takes numbers: every name it gives one passes as asked, rendered as that number
            const names = try a.alloc([]const u8, srv.info.efforts.len);
            for (srv.info.efforts, names) |e, *n| n.* = e.name;
            srv.effort_levels = names;
            srv.effort_values = srv.info.efforts;
        } else srv.effort_levels = try fields.effortLevels(a, text.templateSource());
        srv.late_system = try lateSystem(a, text);
        srv.needs_user_after_tool = needsUserAfterTool(text.templateSource());
        if (text.tokenId("</think>")) |end| {
            const lead = try text.encode(a, "\n", false);
            const trail = try text.encode(a, "\n\n", false);
            srv.think_close = try std.mem.concat(a, u32, &.{ lead, &.{end}, trail });
            srv.think_close_end = end;
            if (srv.config.governor.hesitation) |*h| {
                // All requests borrow the same immutable patterns. A direct
                // engine/test caller can supply its own vocabulary instead.
                if (h.cues.len == 0) {
                    const phrases = api.governor.Hesitation.phrases;
                    const cues = try a.alloc([]const u32, phrases.len);
                    for (phrases, cues) |phrase, *cue| cue.* = try srv.text.encode(a, phrase, false);
                    h.cues = cues;
                }
            }
        }
        if (srv.info.prefill_step > 0) {
            srv.chunks = try chunk_plan.markers(srv, a, srv.info.prefill_step);
            log.line("prompt chunks of up to {d},{d:0>3} tokens, cut at replies {d}+ tokens apart", .{ srv.info.prefill_step / 1000, srv.info.prefill_step % 1000, srv.chunks.min_chunk });
        }
        return srv;
    }

    pub fn deinit(srv: *Server) void {
        if (srv.keepalive) |k| k.stop(); // before the engine's queue goes away
        srv.vision_cache.deinit(srv.gpa);
        srv.arena.deinit();
        srv.store.deinit();
        srv.metrics.deinit();
        srv.gpa.destroy(srv);
    }

    fn envOn(name: [*:0]const u8) bool {
        return std.mem.eql(u8, std.mem.span(std.c.getenv(name) orelse return false), "1");
    }

    /// The effort the template hears: the request's name, or this server's default.
    pub fn effortFor(srv: *const Server, explicit: ?[]const u8) ?[]const u8 {
        const e = explicit orelse srv.config.reasoning_effort orelse return null;
        return fields.coerceEffort(e, srv.effort_levels);
    }

    /// The number the engine's family gives an effort name (Info.efforts), else null: the template hears the name.
    pub fn effortValue(srv: *const Server, effort: ?[]const u8) ?i64 {
        const e = effort orelse return null;
        for (srv.effort_values) |v| if (std.mem.eql(u8, v.name, e)) return v.value;
        return null;
    }

    /// ``_resolve_sampling``: omitted or null fields keep the defaults; an omitted seed is keyed to the prompt.
    pub fn resolveSampling(srv: *Server, cx: *Cx, f: Value, temperature: f64, prompt_ids: []const u32) errors.Refused!?api.Sampling {
        _ = temperature; // the request's own temperature field decides, as in the Python server
        const options = try json.newObject(cx.a);
        if (srv.config.default_sampling) |d| try merge(options, cx, try fields.parseNumbers(cx, d));
        try merge(options, cx, try fields.parseNumbers(cx, f));
        const temp = number(options.get("temperature")) orelse 0;
        if (temp <= 0) return null;
        const seed: u64 = if (options.get("seed")) |s| seedBits(s) else api.seedFor(prompt_ids, srv.config.seed_salt);
        return .{
            .r63b = if (f.get("r63b")) |v| std.math.cast(u8, v.int64() orelse 0) orelse 0 else 0,
            .seed = seed,
            .temperature = @floatCast(temp),
            .top_k = @intCast(@min(@max(0, (if (options.get("top_k")) |k| k.int64() else null) orelse 0), std.math.maxInt(u32))),
            .top_p = @floatCast(number(options.get("top_p")) orelse 1.0),
            .min_p = @floatCast(number(options.get("min_p")) orelse 0.0),
        };
    }

    /// The call gate and grammar a request asks for, or its refusal when the engine cannot enforce them.
    pub fn checkFeatures(srv: *Server, cx: *Cx, f: Value, has_tools: bool, thinking: bool, prompt_ids: []const u32, tools: []const Value, request: *api.Request) errors.Refused!void {
        _ = prompt_ids;
        request.loop_params = try srv.config.loop.resolveWithMode(cx, f, thinking, &request.loop_auto);
        const required = if (f.get("tool_call_required")) |r| r.truthy() else false;
        if (has_tools and required) {
            const form = try srv.callForm(cx);
            const opener = if (form) |fm| oneToken(srv, cx.a, fm.opener) else null;
            if (opener == null) return cx.refuse("tool_choice \"required\" or a named function needs a chat template that marks tool calls (<tool_call> or <|tool_call>), and this one does not: send \"auto\"");
            if (!srv.info.call_gates) return cx.refuse("tool_choice \"required\" or a named function is not supported by this engine yet: send \"auto\"");
            var names: std.ArrayList([]const u8) = .empty;
            if (form.?.lead != null) for (tools) |t| try names.append(cx.a, try tool_specs.toolName(cx.a, t));
            const think_open = if (srv.markers.open.len > 0) blk: {
                const ids = srv.text.encode(cx.a, srv.markers.open, false) catch |e| switch (e) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.Template => &[_]u32{},
                };
                break :blk if (ids.len > 0) ids[0] else null;
            } else srv.text.tokenId("<think>");
            request.call = .{
                .opener = opener.?,
                .lead = form.?.lead orelse "",
                .tail = form.?.tail orelse "",
                .names = names.items,
                .think_open = think_open,
                .think_end = srv.text.tokenId(srv.markers.close),
                .lex = .{ .ctx = srv, .blank = callBlank, .text = callText, .encode = callEncode },
            };
        }
        if (try grammar.spec(cx, f)) |s| {
            if (!srv.info.structures) return cx.refuse("structured output (response_format and the guided_* fields) is not supported by this engine yet");
            if (s.kind == .grammar) return cx.refuse("guided_grammar is not supported");
            const after = if (thinking) srv.text.tokenId(srv.markers.close) orelse return cx.refuse("structured thinking needs a closing token") else null;
            request.structure = .{ .kind = s.kind, .text = s.text, .after = after };
        }
        const controls = for (fields.control_fields) |key| {
            if (f.field(key) != null) break true;
        } else false;
        if (controls or request.structure != null) {
            if (!srv.info.structures) return cx.refuse("logit controls are not supported by this model or backend");
            if (required) return cx.refuse("logit controls cannot be combined with a required call");
            const cfg = try fields.logitControl(cx, f, srv.text.vocabSize());
            request.logit_control = api.CompiledControl.init(cx.a, &srv.vocab.?, request.eos, request.structure, cfg) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.InvalidWeights => return cx.refuse("choice_weights must match guided_choice and contain a positive weight"),
                else => return cx.fail(.request, "invalid structured output constraint ({s})", .{@errorName(err)}),
            };
        }
    }

    /// A special token, or any piece that encodes as exactly one id.
    fn oneToken(srv: *Server, a: std.mem.Allocator, piece: []const u8) ?u32 {
        if (srv.text.tokenId(piece)) |id| return id;
        const ids = srv.text.encode(a, piece, false) catch return null;
        return if (ids.len == 1) ids[0] else null;
    }

    fn callBlank(ctx: *anyopaque, token: u32) bool {
        const srv: *Server = @ptrCast(@alignCast(ctx));
        for (srv.text.eosIds()) |e| if (e == token) return false;
        var buf: [256]u8 = undefined;
        var fba = std.heap.FixedBufferAllocator.init(&buf);
        const text = srv.text.decode(fba.allocator(), &.{token}) catch return false;
        return std.mem.trim(u8, text, " \t\r\n").len == 0;
    }

    fn callText(ctx: *anyopaque, a: std.mem.Allocator, token: u32) anyerror![]const u8 {
        const srv: *Server = @ptrCast(@alignCast(ctx));
        return srv.text.decode(a, &.{token});
    }

    fn callEncode(ctx: *anyopaque, a: std.mem.Allocator, text: []const u8) anyerror![]const u32 {
        const srv: *Server = @ptrCast(@alignCast(ctx));
        return srv.text.encode(a, text, false);
    }

    const Form = struct { opener: []const u8, lead: ?[]const u8, tail: ?[]const u8 };

    /// (opener, lead, tail) of this template's tool calls, read from a rendered probe call.
    fn callForm(srv: *Server, cx: *Cx) errors.Refused!?Form {
        const probe = (try json.parse(cx.a, "[{\"role\": \"user\", \"content\": \"x\"}, {\"role\": \"assistant\", \"content\": \"\", \"tool_calls\": [{\"id\": \"call_0\", \"type\": \"function\", \"function\": {\"name\": \"tfprobe_fn\", \"arguments\": {}}}]}]")).ok;
        var scratch: Cx = .{ .a = cx.a };
        const text = if (prompt.renderIds(srv, &scratch, probe, &.{}, false, null, false)) |ids| try srv.text.decode(cx.a, ids) else |_| "";
        if (std.mem.lastIndexOf(u8, text, "tfprobe_fn")) |at| {
            var best: ?usize = null;
            var opener: []const u8 = "";
            for (reply_text.calls) |c| if (std.mem.lastIndexOf(u8, text[0..at], c[0])) |s| {
                if (best == null or s > best.? or (s == best.? and std.mem.order(u8, c[0], opener) == .gt)) {
                    best = s;
                    opener = c[0];
                }
            };
            if (best) |s| {
                // The markup opener is often several tokens (<, ｜DSML｜, " calls"). The gate's first token is the
                // first of that span; the rest, up to the name, is the lead it forces.
                const span = text[s..at];
                const ids = srv.text.encode(cx.a, span, false) catch return null;
                if (ids.len == 0) return null;
                const piece = srv.text.decode(cx.a, ids[0..1]) catch return null;
                if (piece.len == 0 or !std.mem.startsWith(u8, span, piece)) return null;
                const end = at + "tfprobe_fn".len;
                return .{ .opener = piece, .lead = span[piece.len..], .tail = if (end < text.len) text[end .. end + 1] else "" };
            }
        }
        for (reply_text.calls) |c| if (srv.text.tokenId(c[0]) != null) return .{ .opener = c[0], .lead = null, .tail = null };
        return null;
    }

    /// Counts one finished request for /metrics.
    pub fn noteRequest(srv: *Server, prompt_len: usize, cached: usize, generated: usize, stats: api.Stats, received: i96, first: ?i96, last: ?i96) void {
        const now = clock.nowNs(srv.io);
        const tpot = srv.metrics.tpotValue(first, last, generated);
        srv.metrics.note(srv.io, prompt_len, cached, generated, stats, @max(0, clock.seconds(now - received)), if (first) |f| clock.seconds(f - received) else null, if (first) |f| @max(0, clock.seconds(now - f)) else null, tpot);
    }

    /// Accepts connections until ``stop`` is set, each on its own thread.
    pub fn serve(srv: *Server, listener: listener_mod.Listener, stop: *const std.atomic.Value(bool)) void {
        while (listener.accept(stop)) |c| {
            const t = std.Thread.spawn(.{ .stack_size = 8 << 20 }, connection, .{ srv, c }) catch {
                _ = std.posix.system.close(c.fd);
                continue;
            };
            t.detach();
        }
    }

    fn connection(srv: *Server, accepted: listener_mod.Listener.Accepted) void {
        _ = srv.open_connections.fetchAdd(1, .acq_rel);
        defer _ = srv.open_connections.fetchSub(1, .acq_rel);
        defer _ = std.posix.system.close(accepted.fd);
        var peer_buf: [64]u8 = undefined;
        const peer = listener_mod.peerText(&peer_buf, accepted.peer);
        var conn = http_conn.Conn.init(srv.gpa, accepted.fd, peer) catch return;
        defer conn.deinit();
        conn.timeouts = srv.config.timeouts;
        conn.auth_enabled = srv.keys != null and srv.keys.?.enabled();
        if (conn.auth_enabled) conn.hook = .{ .ctx = srv, .call = countReply };
        var arena: std.heap.ArenaAllocator = .init(srv.gpa);
        defer arena.deinit();
        while (true) {
            // a kept-alive connection keeps at most this much of its last request between requests (a long prompt's
            // text and ids are tens of MiB, and retain_capacity held them until the connection closed)
            _ = arena.reset(.{ .retain_with_limit = connection_keep });
            const a = arena.allocator();
            const outcome = conn.readRequest(a, true) catch break;
            switch (outcome) {
                .closed => break,
                .handled => if (conn.close) break else continue,
                .ready => {},
            }
            if (!srv.authenticate(&conn, a)) break;
            if (conn.header("Expect")) |expect| if (std.ascii.eqlIgnoreCase(expect, "100-continue") and std.mem.order(u8, conn.version, "HTTP/1.1") != .lt) conn.sendContinue();
            routes.dispatch(srv, &conn, a);
            if (conn.close or conn.broken) break;
            _ = arena.reset(.{ .retain_with_limit = connection_keep }); // (before waiting for the next request)
        }
    }

    fn countReply(ctx: *anyopaque, conn: *http_conn.Conn, code: u16) void {
        const srv: *Server = @ptrCast(@alignCast(ctx));
        srv.metrics.httpRequest(srv.io, conn.key_label orelse "unauthenticated", code);
    }

    /// The key gate before any route: 401 for a gated path without a valid key (``Authenticated._authenticate``).
    fn authenticate(srv: *Server, conn: *http_conn.Conn, a: Allocator) bool {
        const keys = srv.keys orelse return true;
        if (std.mem.eql(u8, conn.method, "OPTIONS") or !keys.enabled()) return true;
        conn.key_label = keys.match(a, single(conn, "Authorization"), single(conn, "x-api-key"));
        if (!auth.gated(conn.path, keys.metrics_open) or conn.key_label != null) return true;
        const path = auth.routePath(conn.path);
        const messages = for ([_][]const u8{ "/v1/messages", "/v1/messages/count_tokens", "/messages", "/messages/count_tokens" }) |p| {
            if (std.mem.eql(u8, path, p)) break true;
        } else false;
        const body = if (messages)
            "{\"type\": \"error\", \"error\": {\"type\": \"authentication_error\", \"message\": \"A valid API key is required\"}}"
        else
            "{\"error\": {\"message\": \"A valid API key is required\", \"type\": \"invalid_request_error\", \"param\": null, \"code\": \"invalid_api_key\"}}";
        conn.close = true;
        conn.startResponse(401, null) catch return false;
        conn.addHeader("WWW-Authenticate", "Bearer") catch return false;
        conn.addHeader("Content-Type", "application/json") catch return false;
        var len: [24]u8 = undefined;
        conn.addHeader("Content-Length", std.fmt.bufPrint(&len, "{d}", .{body.len}) catch unreachable) catch return false;
        conn.addHeader("Connection", "close") catch return false;
        conn.finish(body) catch {};
        return false;
    }
};

/// A header that appears exactly once; none or several read as absent (as the key match reads them).
fn single(conn: *const http_conn.Conn, name: []const u8) ?[]const u8 {
    if (conn.headerCount(name) != 1) return null;
    return conn.header(name);
}

fn merge(into: *json.Object, cx: *Cx, from: Value) errors.Refused!void {
    for (from.object.keys(), from.object.values()) |k, v| if (v != .null) try into.put(cx.a, k, v);
}

fn number(v: ?Value) ?f64 {
    const x = v orelse return null;
    return if (x == .bool) null else x.float64();
}

/// A request seed as the engine's u64: negative and huge ints wrap as two's complement bits.
fn seedBits(v: Value) u64 {
    if (v != .int) return 0;
    if (std.fmt.parseInt(i128, v.int, 10)) |n| return @truncate(@as(u128, @bitCast(n))) else |_| return 0;
}

/// ``template_late_system``: "system" when the template keeps a later system message in place, else "user".
fn lateSystem(a: Allocator, text: model_text.Text) ![]const u8 {
    const probe_text = "tensorfold-late-system-probe";
    const probe = (try json.parse(a, "[{\"role\": \"system\", \"content\": \"s\"}, {\"role\": \"user\", \"content\": \"u\"}, {\"role\": \"assistant\", \"content\": \"a\"}, {\"role\": \"system\", \"content\": \"tensorfold-late-system-probe\"}, {\"role\": \"user\", \"content\": \"v\"}]")).ok;
    var problem: []const u8 = "";
    const rendered = text.render(a, probe, .{ .add_generation_prompt = false }, &problem) catch return "user";
    return if (std.mem.indexOf(u8, rendered, probe_text) != null) "system" else "user";
}

/// ``needs_user_after_tool``: the template raises "No user query found" when the conversation has no user query, which a conversation whose user turn became tool results no longer has; such templates gain a user turn after a trailing tool message.
fn needsUserAfterTool(source: []const u8) bool {
    return std.mem.indexOf(u8, source, "No user query found") != null;
}
