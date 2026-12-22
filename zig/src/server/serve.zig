//! A server's life: keys, the listening socket, the startup lines, the live line, and a clean stop on SIGTERM or SIGINT.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json.zig");
const auth = @import("auth.zig");
const cli = @import("cli.zig");
const log = @import("log.zig");
const live = @import("live.zig");
const listener_mod = @import("listener.zig");
const model_text = @import("model_text.zig");
const server_mod = @import("server.zig");
const prepare_gate = @import("prepare_gate.zig");
const tool_streaming = @import("tool_streaming.zig");
const Allocator = std.mem.Allocator;
const posix = std.posix;

var stop_requested: std.atomic.Value(bool) = .init(false);

fn onStop(_: posix.SIG) callconv(.c) void {
    stop_requested.store(true, .release);
}

/// SIGTERM and SIGINT stop the server cleanly; SIGHUP rereads the key file; SIGPIPE is ignored, as Python ignores it.
pub fn installSignals(keys: bool) void {
    const stop: posix.Sigaction = .{ .handler = .{ .handler = onStop }, .mask = posix.sigemptyset(), .flags = 0 };
    posix.sigaction(.TERM, &stop, null);
    posix.sigaction(.INT, &stop, null);
    const ignore: posix.Sigaction = .{ .handler = .{ .handler = posix.SIG.IGN }, .mask = posix.sigemptyset(), .flags = 0 };
    posix.sigaction(.PIPE, &ignore, null);
    if (keys) auth.installHangup();
}

pub fn stopping() bool {
    return stop_requested.load(.acquire);
}

/// The hard limit macOS reads as unlimited.
const rlim_infinity: u64 = std.c.RLIM.INFINITY;

/// The targets to try, in order: the hard limit when finite, else the fallbacks 65536 then 10240, first that works; never an unlimited soft limit, since a loop over every descriptor would do absurd work.
fn fillTargets(max: u64, out: *[2]u64) []const u64 {
    if (max != rlim_infinity) {
        out[0] = max;
        return out[0..1];
    }
    out[0] = 65536;
    out[1] = 10240;
    return out;
}

/// Best-effort raise of the soft open-file limit so idle keep-alives cannot exhaust a default 1024; a failure keeps the current limits, and null (caller logs) means nothing moved.
fn raiseOpenFileLimit() ?[2]u64 {
    const limit = posix.getrlimit(.NOFILE) catch return null;
    const cur: u64 = @intCast(limit.cur);
    if (cur == rlim_infinity) return null; // already unlimited
    var buf: [2]u64 = undefined;
    for (fillTargets(@intCast(limit.max), &buf)) |target| {
        if (target <= cur) continue;
        posix.setrlimit(.NOFILE, .{ .cur = @intCast(target), .max = limit.max }) catch continue;
        return .{ cur, target };
    }
    return null;
}

/// What a server needs besides its flags.
pub const Setup = struct {
    engine: api.Engine,
    text: model_text.Text,
    served: []const u8,
    /// Sampling defaults from generation_config.json and the flags, as a JSON object; null: greedy.
    sampling: ?json.Value = null,
    environ: ?*const std.process.Environ.Map = null,
    started: i96 = 0,
    /// Called once the socket listens, with its port (tests read it).
    on_listen: ?*const fn (port: u16) void = null,
};

fn env(environ: ?*const std.process.Environ.Map, name: []const u8) ?[]const u8 {
    const m = environ orelse return null;
    return m.get(name);
}

/// TENSORFOLD_TOOL_STREAM's mode, or null (said on stderr) for a value the server refuses to start with.
fn toolStream(environ: ?*const std.process.Environ.Map) ?tool_streaming.Mode {
    const v = if (environ) |m| m.get("TENSORFOLD_TOOL_STREAM") else null;
    return tool_streaming.mode(v) catch {
        std.debug.print("tensorfold: TENSORFOLD_TOOL_STREAM={s}: use live or hold (lower case); unset, empty or blank means live\n", .{v.?});
        return null;
    };
}

pub fn configuredLoop(args: cli.Args, environ: ?*const std.process.Environ.Map, max_depth: u8) !server_mod.LoopConfig {
    var cfg = try server_mod.LoopConfig.fromEnv(
        args.loop_dir orelse env(environ, "TF_DS_LOOP_DIR") orelse "",
        args.loop_mode orelse env(environ, "TF_DS_LOOP_MODE"),
        args.loop_depth orelse env(environ, "TF_DS_LOOP_DEPTH"),
        args.loop_cd_omega orelse env(environ, "TF_DS_LOOP_CD_OMEGA"),
        args.loop_cd_ref orelse env(environ, "TF_DS_LOOP_CD_REF"),
        max_depth,
    );
    if (args.loop_think_escape orelse env(environ, "TF_DS_LOOP_THINK_ESCAPE")) |v| {
        if (std.mem.eql(u8, v, "0")) {
            cfg.think_escape = false;
        } else if (!std.mem.eql(u8, v, "1")) return error.BadLoopThinkEscape;
    }
    if (args.loop_cd_space orelse env(environ, "TF_DS_LOOP_CD_SPACE")) |v|
        cfg.defaults.cd_space = std.meta.stringToEnum(@FieldType(server_mod.LoopParams, "cd_space"), v) orelse return error.BadLoopSpace;
    if (args.loop_cd_margin orelse env(environ, "TF_DS_LOOP_CD_MARGIN")) |v|
        cfg.defaults.cd_margin = server_mod.LoopConfig.parseOmega(v) catch return error.BadLoopMargin;
    return cfg;
}

const grammar_env = [_][]const u8{ "TF_DS_GRAMMAR_SPEC", "TF_DS_GRAMMAR_SPEC_PRUNE" };

/// Also published by the native launcher so an explicit switch can reach this parser.
pub const governor_env = [_][]const u8{
    "TF_DS_THINK_BUDGET_GUARD", "TF_DS_THINK_RESERVE_MIN",          "TF_DS_THINK_RESERVE_FRAC_BPS",  "TF_DS_THINK_MIN_MAX_TOKENS",
    "TF_DS_STALL_EXCISION",     "TF_DS_STALL_MIN_THINK_TOKENS",     "TF_DS_STALL_WINDOW",            "TF_DS_STALL_THRESH_PCT",
    "TF_DS_STALL_HESITATION",   "TF_DS_STALL_HESITATION_MIN_THINK", "TF_DS_STALL_HESITATION_WINDOW", "TF_DS_STALL_HESITATION_COUNT",
    "TF_DS_REP_GUARD",          "TF_DS_REP_GUARD_MIN_TOKENS",       "TF_DS_REP_GUARD_MIN_REPS",
} ++ grammar_env;

const GrammarSpec = struct {
    enabled: bool = false,
    prune: bool = false,
};

const StreamLimits = struct { hold_bytes: u32, keepalive_s: u32 };

const GovernorEnv = struct {
    map: ?*const std.process.Environ.Map,
    key: []const u8 = "",

    fn streamLimits(e: *GovernorEnv) !StreamLimits {
        return .{
            .hold_bytes = try e.number("TF_SERVER_DSML_HOLD_MAX_BYTES", 0, 0, std.math.maxInt(u32)),
            .keepalive_s = try e.number("TF_SERVER_SSE_DATA_KEEPALIVE_S", 0, 0, std.math.maxInt(u32)),
        };
    }

    fn enabled(e: *GovernorEnv, key: []const u8) !bool {
        const value = env(e.map, key) orelse return false;
        e.key = key;
        if (std.mem.eql(u8, value, "1")) return true;
        if (std.mem.eql(u8, value, "0")) return false;
        return error.ExpectedZeroOrOne;
    }

    fn grammarSpec(e: *GovernorEnv) !GrammarSpec {
        const master = try e.enabled("TF_DS_GRAMMAR_SPEC");
        // Validate both switches even when the master switch is off.
        const prune = env(e.map, "TF_DS_GRAMMAR_SPEC_PRUNE") == null or try e.enabled("TF_DS_GRAMMAR_SPEC_PRUNE");
        return .{ .enabled = master, .prune = master and prune };
    }

    fn number(e: *GovernorEnv, key: []const u8, default: u32, min: u32, max: u32) !u32 {
        e.key = key;
        var value = default;
        if (env(e.map, key)) |raw| {
            if (raw.len == 0) return error.ExpectedDecimalInteger;
            for (raw) |digit| if (!std.ascii.isDigit(digit)) return error.ExpectedDecimalInteger;
            value = try std.fmt.parseInt(u32, raw, 10);
        }
        if (value < min or value > max) return error.OutOfRange;
        return value;
    }

    fn parse(e: *GovernorEnv) !server_mod.Governor {
        var cfg: server_mod.Governor = .{};
        if (try e.enabled("TF_DS_THINK_BUDGET_GUARD")) {
            var r: api.governor.Reserve = .{};
            r.min_tokens = try e.number("TF_DS_THINK_RESERVE_MIN", r.min_tokens, 1, std.math.maxInt(u32));
            r.frac_bps = try e.number("TF_DS_THINK_RESERVE_FRAC_BPS", r.frac_bps, 0, 10000);
            r.min_max_tokens = try e.number("TF_DS_THINK_MIN_MAX_TOKENS", r.min_max_tokens, 2, std.math.maxInt(u32));
            cfg.reserve = r;
        }
        if (try e.enabled("TF_DS_STALL_EXCISION")) {
            const Stall = api.governor.Stall;
            var s: Stall = .{};
            s.min_think_tokens = try e.number("TF_DS_STALL_MIN_THINK_TOKENS", s.min_think_tokens, 1, std.math.maxInt(u32));
            s.window = @intCast(try e.number("TF_DS_STALL_WINDOW", s.window, Stall.min_window, Stall.max_window));
            s.thresh_pct = @intCast(try e.number("TF_DS_STALL_THRESH_PCT", s.thresh_pct, 1, 100));
            cfg.stall = s;
        }
        if (try e.enabled("TF_DS_STALL_HESITATION")) {
            const Hesitation = api.governor.Hesitation;
            var h: Hesitation = .{};
            h.min_think = try e.number("TF_DS_STALL_HESITATION_MIN_THINK", h.min_think, 1, std.math.maxInt(u32));
            h.window = @intCast(try e.number("TF_DS_STALL_HESITATION_WINDOW", h.window, 1, std.math.maxInt(u16)));
            h.count = @intCast(try e.number("TF_DS_STALL_HESITATION_COUNT", h.count, 1, @min(h.window, Hesitation.max_count)));
            cfg.hesitation = h;
        }
        if (try e.enabled("TF_DS_REP_GUARD")) {
            var guard: api.RepGuardConfig = .{};
            guard.min_tokens = try e.number("TF_DS_REP_GUARD_MIN_TOKENS", guard.min_tokens, 2, std.math.maxInt(u32));
            guard.min_reps = try e.number("TF_DS_REP_GUARD_MIN_REPS", guard.min_reps, 2, std.math.maxInt(u32));
            cfg.rep_guard = guard;
        }
        return cfg;
    }
};

/// Serves until a stop signal; the process exit status.
pub fn run(gpa: Allocator, io: std.Io, args: cli.Args, s: Setup) u8 {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var problem: []const u8 = "";
    var store = auth.Store.init(gpa, args.api_key, env(s.environ, "TENSORFOLD_API_KEY") orelse "", args.api_key_file, args.metrics_open, &problem) catch {
        std.debug.print("tensorfold: {s}\n", .{if (problem.len > 0) problem else "API key file cannot be opened safely"});
        return 1;
    };
    defer store.deinit();
    if (!store.enabled() and !auth.loopback(args.host)) log.line("warning: non-loopback server has no API key; requests are open", .{});
    var ids: std.ArrayList([]const u8) = .empty;
    for ([_][]const []const u8{ &.{s.served}, args.alias }) |group| for (group) |raw| {
        const id = std.mem.trim(u8, raw, " \t\r\n");
        if (id.len == 0) continue;
        for (ids.items) |seen| {
            if (std.mem.eql(u8, seen, id)) break;
        } else ids.append(a, id) catch return 1;
    };
    const salt = if (env(s.environ, "TENSORFOLD_SEED_SALT")) |t| std.fmt.parseInt(i64, std.mem.trim(u8, t, " "), 10) catch {
        std.debug.print("tensorfold: TENSORFOLD_SEED_SALT={s}: an integer\n", .{t});
        return 1;
    } else 0;
    const loop = configuredLoop(args, s.environ, s.engine.info().loop_max_depth) catch |err| {
        std.debug.print("tensorfold: invalid loop configuration ({s})\n", .{@errorName(err)});
        return 2;
    };
    const prediction = @import("prediction.zig").enabled(env(s.environ, "TF_DS_COPY_PREDICTION")) catch {
        std.debug.print("tensorfold: TF_DS_COPY_PREDICTION expects 0 or 1\n", .{});
        return 2;
    };
    if (prediction) log.line("OpenAI predicted outputs enabled (65536 tokens maximum)", .{});
    var settings: GovernorEnv = .{ .map = s.environ };
    const limits = settings.streamLimits() catch |err| {
        std.debug.print("tensorfold: invalid {s} ({s})\n", .{ settings.key, @errorName(err) });
        return 2;
    };
    const grammar = settings.grammarSpec() catch {
        std.debug.print("tensorfold: {s} expects 0 or 1\n", .{settings.key});
        return 2;
    };
    if (grammar.enabled) log.line("Grammar speculation enabled (prune={})", .{grammar.prune});
    const governor = settings.parse() catch |err| {
        std.debug.print("tensorfold: invalid {s} ({s})\n", .{ settings.key, @errorName(err) });
        return 2;
    };
    const config: server_mod.Config = .{
        .governor = governor,
        .copy_prediction = prediction,
        .grammar_spec = grammar.enabled,
        .grammar_spec_prune = grammar.prune,
        .served_name = s.served,
        .model_ids = ids.items,
        .default_max_tokens = args.max_tokens,
        .enable_thinking = args.thinking,
        .reasoning_effort = args.reasoning_effort,
        .thinking_budget = args.thinking_budget,
        .loop_guard = args.loop_guard,
        .loop = loop,
        .drop_reasoning_history = args.drop_reasoning_history,
        .keep_warm_s = args.keep_warm,
        .default_sampling = s.sampling,
        .use_drafts = !args.no_drafts,
        .seed_salt = salt,
        .request_log = env(s.environ, "TENSORFOLD_REQUEST_LOG"),
        .dashboard = args.dashboard,
        .compact_at = if (args.compact_auto) .{ .auto = {} } else if (args.compact_fraction) |f| .{ .fraction = f } else null,
        .compact_keep = args.compact_keep,
        .compact_memory = args.compact_memory,
        .prepare_floor_gib = prepare_gate.floorGib(env(s.environ, "TENSORFOLD_PREPARE_FLOOR_GIB")) catch {
            std.debug.print("tensorfold: TENSORFOLD_PREPARE_FLOOR_GIB={s}: a number of GiB, 0 for no gate\n", .{env(s.environ, "TENSORFOLD_PREPARE_FLOOR_GIB").?});
            return 1;
        },
        .tool_stream = toolStream(s.environ) orelse return 1,
        .dsml_hold_max_bytes = limits.hold_bytes,
        .sse_data_keepalive_s = limits.keepalive_s,
    };
    const srv = server_mod.Server.init(gpa, io, s.engine, s.text, config, if (store.enabled()) &store else null) catch {
        std.debug.print("tensorfold: the server could not start\n", .{});
        return 1;
    };
    defer srv.deinit();
    if (args.loop_guard and !srv.info.loop_guard) {
        std.debug.print("tensorfold: --loop-guard is not supported by this native engine\n", .{});
        return 2;
    }
    if (raiseOpenFileLimit()) |r| log.line("open-file limit raised: soft {d} -> {d}", .{ r[0], r[1] });
    const address = resolve(io, args.host, args.port) orelse {
        std.debug.print("tensorfold: cannot resolve --host {s}\n", .{args.host});
        return 1;
    };
    const lis = listener_mod.Listener.open(address) catch |e| {
        std.debug.print("tensorfold: cannot listen on {s}:{d} ({s})\n", .{ args.host, args.port, @errorName(e) });
        return 1;
    };
    installSignals(store.enabled());
    const port = lis.port();
    if (s.on_listen) |f| f(port);
    const window = srv.info.context_window;
    if (srv.info.startup.len > 0) log.line("{s}", .{srv.info.startup});
    const now = std.Io.Clock.awake.now(io).toNanoseconds();
    const loaded = if (s.started > 0) @as(f64, @floatFromInt(now - s.started)) / 1e9 else 0;
    var window_text: [24]u8 = undefined;
    log.line("serving {s} at http://{s}:{d}/v1 (sampling: {s}; drafts: {s}; context: {s}; loaded in {d:.1}s)", .{
        s.served,                            args.host,                                                                                   port,   shownSampling(a, s.sampling),
        if (args.no_drafts) "off" else "on", if (window > 0) std.fmt.bufPrint(&window_text, "{d}", .{window}) catch "?" else "unlimited", loaded,
    });
    log.line("loop_dir={s} loop_mode={s} loop_depth={d} loop_cd_omega={d} loop_cd_ref={s} loop_cd_space={s} loop_cd_margin={d} loop_think_escape={d}", .{
        if (loop.dir.len > 0) loop.dir else "(unset)",                                              @tagName(loop.mode),             if (loop.mode == .off) @as(u8, 1) else loop.defaults.depth,
        if (loop.mode == .off or loop.defaults.depth == 1) @as(f32, 0) else loop.defaults.cd_omega, @tagName(loop.defaults.cd_ref),  @tagName(loop.defaults.cd_space),
        loop.defaults.cd_margin,                                                                    @intFromBool(loop.think_escape),
    });
    if (args.thinking and std.mem.indexOf(u8, s.text.templateSource(), "enable_thinking") != null)
        log.line("thinking on (the chat template's default): replies reason in reasoning_content before the answer in content, and max_tokens counts both. --no-thinking turns it off; a request can send chat_template_kwargs {{\"enable_thinking\": false}}", .{});
    if (args.drop_reasoning_history)
        log.line("reasoning history dropped (--drop-reasoning-history): assistant turns render without their reasoning_content; a reply's own reasoning is streamed and returned as ever", .{});
    live.columns_env = env(s.environ, "COLUMNS");
    var ticker: live.Ticker = .{ .engine = s.engine };
    const drawing = live.wanted(io, if (env(s.environ, "TENSORFOLD_NO_LIVE")) |v| std.mem.eql(u8, v, "1") else false);
    if (drawing) ticker.start();
    const accept = std.Thread.spawn(.{}, server_mod.Server.serve, .{ srv, lis, &stop_requested }) catch return 1;
    accept.join();
    lis.close();
    if (drawing) ticker.finish();
    var waited: u32 = 0;
    while (srv.open_connections.load(.acquire) > 0 and waited < 40) : (waited += 1) std.Io.sleep(io, .fromMilliseconds(50), .awake) catch {};
    if (srv.open_connections.load(.acquire) > 0) std.process.exit(0); // replies still open: end without freeing what they read
    return 0;
}

/// ``--host`` as an address: an IP literal, else a name the resolver knows (localhost first).
fn resolve(io: std.Io, host: []const u8, port: u16) ?std.Io.net.IpAddress {
    if (std.Io.net.IpAddress.parse(host, port)) |ip| return ip else |_| {}
    if (std.ascii.eqlIgnoreCase(host, "localhost")) return .{ .ip4 = .loopback(port) };
    return std.Io.net.IpAddress.resolve(io, host, port) catch null;
}

/// The serving line's sampling: greedy, or each default as ``name value``.
fn shownSampling(a: Allocator, sampling: ?json.Value) []const u8 {
    const v = sampling orelse return "greedy";
    if (v != .object) return "greedy";
    const t = v.get("temperature") orelse return "greedy";
    const temp: f64 = switch (t) {
        .float => |f| f,
        .int => |i| std.fmt.parseFloat(f64, i) catch 0,
        else => 0,
    };
    if (temp <= 0) return "greedy";
    var parts: std.ArrayList([]const u8) = .empty;
    for (v.object.keys(), v.object.values()) |k, x| {
        var buf: [40]u8 = undefined;
        const text = switch (x) {
            .float => |f| json.floatRepr(&buf, f),
            .int => |i| i,
            else => "?",
        };
        parts.append(a, std.fmt.allocPrint(a, "{s} {s}", .{ k, text }) catch return "greedy") catch return "greedy";
    }
    return std.mem.join(a, ", ", parts.items) catch "greedy";
}

test "the targets are the hard limit, or the fallbacks under an unlimited one" {
    var buf: [2]u64 = undefined;
    try std.testing.expectEqualSlices(u64, &.{524288}, fillTargets(524288, &buf));
    try std.testing.expectEqualSlices(u64, &.{ 65536, 10240 }, fillTargets(rlim_infinity, &buf));
}

test "the raise lifts a low soft limit, and a second raise does nothing" {
    const before = try posix.getrlimit(.NOFILE);
    defer posix.setrlimit(.NOFILE, before) catch {};
    if (@as(u64, @intCast(before.max)) <= 256) return error.SkipZigTest;
    try posix.setrlimit(.NOFILE, .{ .cur = 256, .max = before.max });
    const raised = raiseOpenFileLimit() orelse return error.TestExpectedRaise;
    try std.testing.expectEqual(@as(u64, 256), raised[0]);
    try std.testing.expectEqual(raised[1], @as(u64, @intCast((try posix.getrlimit(.NOFILE)).cur)));
    try std.testing.expect(raiseOpenFileLimit() == null);
}

test "TENSORFOLD_TOOL_STREAM: unset is live, hold is hold, another value stops the server from starting" {
    try std.testing.expectEqual(tool_streaming.Mode.live, toolStream(null).?);
    var m: std.process.Environ.Map = .init(std.testing.allocator);
    defer m.deinit();
    try std.testing.expectEqual(tool_streaming.Mode.live, toolStream(&m).?);
    try m.put("TENSORFOLD_TOOL_STREAM", "hold");
    try std.testing.expectEqual(tool_streaming.Mode.hold, toolStream(&m).?);
    try m.put("TENSORFOLD_TOOL_STREAM", "fast");
    try std.testing.expect(toolStream(&m) == null);
}

test "stream limits default to zero and accept only unsigned decimal settings" {
    var settings: GovernorEnv = .{ .map = null };
    const off: StreamLimits = .{ .hold_bytes = 0, .keepalive_s = 0 };
    try std.testing.expectEqual(off, try settings.streamLimits());
    var m = std.process.Environ.Map.init(std.testing.allocator);
    defer m.deinit();
    settings.map = &m;
    for ([_][]const u8{ "TF_SERVER_DSML_HOLD_MAX_BYTES", "TF_SERVER_SSE_DATA_KEEPALIVE_S" }) |key| {
        for ([_][]const u8{ "", "-1", "1.5", "15s" }) |bad| {
            try m.put(key, bad);
            try std.testing.expectError(error.ExpectedDecimalInteger, settings.streamLimits());
        }
        try m.put(key, "4294967296");
        try std.testing.expectError(error.Overflow, settings.streamLimits());
        try m.put(key, "0");
    }
    try std.testing.expectEqual(off, try settings.streamLimits());
    try m.put("TF_SERVER_DSML_HOLD_MAX_BYTES", "131072");
    try std.testing.expectEqual(0, (try settings.streamLimits()).keepalive_s);
    try m.put("TF_SERVER_SSE_DATA_KEEPALIVE_S", "15");
    try std.testing.expectEqual(StreamLimits{ .hold_bytes = 131072, .keepalive_s = 15 }, try settings.streamLimits());
}

test "grammar speculation strictly validates all switches and gates both policies" {
    var map: std.process.Environ.Map = .init(std.testing.allocator);
    defer map.deinit();
    var e = GovernorEnv{ .map = &map };
    try std.testing.expectEqualDeep(GrammarSpec{}, try e.grammarSpec());
    try map.put("TF_DS_GRAMMAR_SPEC", "1");
    try std.testing.expectEqualDeep(GrammarSpec{ .enabled = true, .prune = true }, try e.grammarSpec());
    try map.put("TF_DS_GRAMMAR_SPEC_PRUNE", "0");
    try std.testing.expectEqualDeep(GrammarSpec{ .enabled = true, .prune = false }, try e.grammarSpec());
    try map.put("TF_DS_GRAMMAR_SPEC_PRUNE", "1");
    try map.put("TF_DS_GRAMMAR_SPEC", "0");
    try std.testing.expectEqualDeep(GrammarSpec{}, try e.grammarSpec());
    for (grammar_env) |key| {
        for (cli.env) |name| {
            if (std.mem.eql(u8, key, name)) break;
        } else return error.MissingGrammarSwitch;
        for ([_][]const u8{ "", "true", " 1", "2", "00" }) |invalid| {
            try map.put(key, invalid);
            try std.testing.expectError(error.ExpectedZeroOrOne, e.grammarSpec());
            try std.testing.expectEqualStrings(key, e.key);
        }
        try map.put(key, "0");
    }
}

test "thinking governor parses strict opt-in controls at startup" {
    var map: std.process.Environ.Map = .init(std.testing.allocator);
    defer map.deinit();
    var e = GovernorEnv{ .map = &map };
    try std.testing.expectEqualDeep(server_mod.Governor{}, try e.parse());
    for ([_][]const u8{ "TF_DS_THINK_BUDGET_GUARD", "TF_DS_STALL_EXCISION" }) |key| {
        try map.put(key, "true");
        try std.testing.expectError(error.ExpectedZeroOrOne, e.parse());
        try map.put(key, "0");
    }
    try std.testing.expectEqualDeep(server_mod.Governor{}, try e.parse());
    try map.put("TF_DS_THINK_BUDGET_GUARD", "1");
    try map.put("TF_DS_STALL_EXCISION", "1");
    try std.testing.expectEqualDeep(server_mod.Governor{ .reserve = .{}, .stall = .{} }, try e.parse());
    for ([_][2][]const u8{
        .{ "TF_DS_STALL_WINDOW", "2049" },
        .{ "TF_DS_STALL_WINDOW", "15" },
        .{ "TF_DS_STALL_MIN_THINK_TOKENS", "0" },
        .{ "TF_DS_STALL_THRESH_PCT", "101" },
        .{ "TF_DS_STALL_THRESH_PCT", "0" },
        .{ "TF_DS_THINK_MIN_MAX_TOKENS", "1" },
        .{ "TF_DS_THINK_RESERVE_MIN", "0" },
        .{ "TF_DS_THINK_RESERVE_FRAC_BPS", "10001" },
    }) |pair| {
        try map.put(pair[0], pair[1]);
        try std.testing.expectError(error.OutOfRange, e.parse());
        try std.testing.expectEqualStrings(pair[0], e.key);
        try map.put(pair[0], "32");
    }
    for ([_][]const u8{ "", "-1", "+1", "1_0", "50%", " 1" }) |raw| {
        try map.put("TF_DS_STALL_THRESH_PCT", raw);
        try std.testing.expectError(error.ExpectedDecimalInteger, e.parse());
    }
    try map.put("TF_DS_STALL_THRESH_PCT", "4294967296");
    try std.testing.expectError(error.Overflow, e.parse());
    try map.put("TF_DS_STALL_THRESH_PCT", "83");
    try map.put("TF_DS_STALL_WINDOW", "128");
    try map.put("TF_DS_STALL_MIN_THINK_TOKENS", "300");
    try map.put("TF_DS_THINK_RESERVE_MIN", "64");
    try map.put("TF_DS_THINK_RESERVE_FRAC_BPS", "1250");
    try map.put("TF_DS_THINK_MIN_MAX_TOKENS", "512");
    const cfg = try e.parse();
    try std.testing.expectEqual(1750, cfg.reserve.?.deadline(2001).?);
    try std.testing.expectEqualDeep(api.governor.Stall{ .min_think_tokens = 300, .window = 128, .thresh_pct = 83 }, cfg.stall.?);
}

test "rep guard defaults off and only reads overrides when enabled" {
    var map: std.process.Environ.Map = .init(std.testing.allocator);
    defer map.deinit();
    var e = GovernorEnv{ .map = &map };
    try std.testing.expectEqual(null, (try e.parse()).rep_guard);
    try map.put("TF_DS_REP_GUARD_MIN_TOKENS", "invalid");
    try map.put("TF_DS_REP_GUARD_MIN_REPS", "1");
    try std.testing.expectEqual(null, (try e.parse()).rep_guard);
    try map.put("TF_DS_REP_GUARD", "0");
    try std.testing.expectEqual(null, (try e.parse()).rep_guard);
    map.clearRetainingCapacity();
    try map.put("TF_DS_REP_GUARD", "1");
    try std.testing.expectEqual(api.RepGuardConfig{ .min_tokens = 192, .min_reps = 8, .max_period = 64, .p1_min = 64 }, (try e.parse()).rep_guard.?);
    try map.put("TF_DS_REP_GUARD_MIN_TOKENS", "320");
    try map.put("TF_DS_REP_GUARD_MIN_REPS", "12");
    try std.testing.expectEqual(api.RepGuardConfig{ .min_tokens = 320, .min_reps = 12 }, (try e.parse()).rep_guard.?);
}

test "rep guard rejects invalid switches and thresholds with the offending key" {
    var map: std.process.Environ.Map = .init(std.testing.allocator);
    defer map.deinit();
    var e = GovernorEnv{ .map = &map };
    try map.put("TF_DS_REP_GUARD", "true");
    try std.testing.expectError(error.ExpectedZeroOrOne, e.parse());
    try std.testing.expectEqualStrings("TF_DS_REP_GUARD", e.key);
    try map.put("TF_DS_REP_GUARD", "1");
    for ([_][]const u8{ "TF_DS_REP_GUARD_MIN_TOKENS", "TF_DS_REP_GUARD_MIN_REPS" }) |key| {
        for ([_][]const u8{ "0", "1" }) |raw| {
            try map.put(key, raw);
            try std.testing.expectError(error.OutOfRange, e.parse());
            try std.testing.expectEqualStrings(key, e.key);
        }
        for ([_][]const u8{ "", "-1", "two", "2.5" }) |raw| {
            try map.put(key, raw);
            try std.testing.expectError(error.ExpectedDecimalInteger, e.parse());
            try std.testing.expectEqualStrings(key, e.key);
        }
        try map.put(key, "4294967296");
        try std.testing.expectError(error.Overflow, e.parse());
        try std.testing.expectEqualStrings(key, e.key);
        try map.put(key, "2");
    }
    try std.testing.expectEqual(api.RepGuardConfig{ .min_tokens = 2, .min_reps = 2 }, (try e.parse()).rep_guard.?);
}

test "hesitation count default must fit the configured window" {
    var map: std.process.Environ.Map = .init(std.testing.allocator);
    defer map.deinit();
    var e = GovernorEnv{ .map = &map };
    try map.put("TF_DS_STALL_HESITATION", "1");
    try map.put("TF_DS_STALL_HESITATION_WINDOW", "16");
    try std.testing.expectError(error.OutOfRange, e.parse());
    try std.testing.expectEqualStrings("TF_DS_STALL_HESITATION_COUNT", e.key);
}

test "hesitation settings are independent, bounded, and ignored while disabled" {
    var map: std.process.Environ.Map = .init(std.testing.allocator);
    defer map.deinit();
    var e = GovernorEnv{ .map = &map };
    const flag = "TF_DS_STALL_HESITATION";
    const warmup = flag ++ "_MIN_THINK";
    const window = flag ++ "_WINDOW";
    const count = flag ++ "_COUNT";
    try map.put(flag, "0");
    try map.put(count, "x");
    try std.testing.expectEqualDeep(server_mod.Governor{}, try e.parse());
    try map.put(flag, "yes");
    try std.testing.expectError(error.ExpectedZeroOrOne, e.parse());
    try map.put(flag, "1");
    try std.testing.expectError(error.ExpectedDecimalInteger, e.parse());
    _ = map.swapRemove(count);
    try std.testing.expectEqualDeep(server_mod.Governor{ .hesitation = .{} }, try e.parse());
    for ([_][2][]const u8{
        .{ warmup, "0" }, .{ window, "0" }, .{ window, "65536" }, .{ count, "0" }, .{ count, "129" },
    }) |pair| {
        try map.put(pair[0], pair[1]);
        try std.testing.expectError(error.OutOfRange, e.parse());
        try std.testing.expectEqualStrings(pair[0], e.key);
        _ = map.swapRemove(pair[0]);
    }
    try map.put(window, "16");
    try map.put(count, "17");
    try std.testing.expectError(error.OutOfRange, e.parse());
    try map.put(warmup, "100");
    try map.put(count, "5");
    try std.testing.expectEqualDeep(api.governor.Hesitation{ .min_think = 100, .window = 16, .count = 5 }, (try e.parse()).hesitation.?);
}
