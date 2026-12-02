//! OpenAI JSON overrides and startup policy against the backend's advertised depth.
const std = @import("std");
const server = @import("server");
const LoopConfig = server.server.LoopConfig;
const LoopParams = server.server.LoopParams;
const errors = server.errors;
const Cx = errors.Cx;
const json = server.json;
const Value = json.Value;

test "loop overrides resolve per field from raw OpenAI JSON" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var cx: Cx = .{ .a = arena.allocator() };
    const cfg = try LoopConfig.fromEnv("/adapter", null, "3", "0.3", null, 4);
    const cases = [_]struct { body: []const u8, thinking: bool, want: LoopParams }{
        .{ .body = "{}", .thinking = false, .want = .{} },
        .{ .body = "{}", .thinking = true, .want = .{ .depth = 3, .cd_omega = 0.3 } },
        .{ .body = "{\"loop_depth\":4,\"loop_cd_omega\":1,\"loop_cd_ref\":\"first\"}", .thinking = false, .want = .{ .depth = 4, .cd_omega = 1, .cd_ref = .first } },
        .{ .body = "{\"chat_template_kwargs\":{\"loop_depth\":2,\"loop_cd_omega\":0.4,\"loop_cd_ref\":\"first\"}}", .thinking = false, .want = .{ .depth = 2, .cd_omega = 0.4, .cd_ref = .first } },
        .{ .body = "{\"loop_depth\":4,\"chat_template_kwargs\":{\"loop_depth\":2,\"loop_cd_ref\":\"first\"}}", .thinking = false, .want = .{ .depth = 4, .cd_omega = 0.3, .cd_ref = .first } },
        .{ .body = "{\"loop_depth\":1,\"loop_cd_omega\":1}", .thinking = true, .want = .{} },
    };
    for (cases) |c| try std.testing.expectEqual(c.want, try cfg.resolve(&cx, (try json.parse(cx.a, c.body)).ok, c.thinking));
}

test "auto mode with a first CD reference canonicalizes only inactive CD" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var cx: Cx = .{ .a = arena.allocator() };
    const cfg = try LoopConfig.fromEnv("/adapter", "auto", "2", "0.3", "first", 4);
    try std.testing.expectEqual(LoopParams{}, try cfg.resolve(&cx, .null, false));
    const zero = (try json.parse(cx.a, "{\"loop_cd_omega\":0}")).ok;
    try std.testing.expectEqual(LoopParams{ .depth = 2 }, try cfg.resolve(&cx, zero, true));
    try std.testing.expectEqual(LoopParams{ .depth = 2, .cd_omega = 0.3, .cd_ref = .first }, try cfg.resolve(&cx, .null, true));
}

test "loop modes and the loaded engine's depth limit" {
    var cx: Cx = .{ .a = std.testing.allocator };
    const body: Value = .null;
    for ([_]struct { mode: []const u8, off: u8, on: u8 }{
        .{ .mode = "off", .off = 1, .on = 1 },
        .{ .mode = "auto", .off = 1, .on = 2 },
        .{ .mode = "always", .off = 2, .on = 2 },
    }) |c| {
        const cfg = try LoopConfig.fromEnv("/adapter", c.mode, null, null, null, 4);
        try std.testing.expectEqual(c.off, (try cfg.resolve(&cx, body, false)).depth);
        try std.testing.expectEqual(c.on, (try cfg.resolve(&cx, body, true)).depth);
    }
    const empty = try LoopConfig.fromEnv("", "always", null, null, null, 4);
    try std.testing.expectEqual(@as(u8, 1), (try empty.resolve(&cx, body, true)).depth);
    try std.testing.expectError(error.BadLoopDepth, LoopConfig.fromEnv("/x", null, "5", null, null, 4));
    try std.testing.expectError(error.BadLoopOmega, LoopConfig.fromEnv("/x", null, null, "nan", null, 4));
    try std.testing.expectError(error.BadLoopMode, LoopConfig.fromEnv("/x", "sometimes", null, null, null, 4));
    try std.testing.expectError(error.BadLoopRef, LoopConfig.fromEnv("/x", null, null, null, "all", 4));
}

test "invalid loop controls are OpenAI invalid request errors in either location" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var cx: Cx = .{ .a = arena.allocator() };
    const cfg = try LoopConfig.fromEnv("/adapter", "off", null, null, null, 3);
    for ([_][]const u8{
        "\"loop_depth\":0",       "\"loop_depth\":4",               "\"loop_depth\":5",            "\"loop_depth\":1.5",      "\"loop_depth\":true",       "\"loop_depth\":null",      "\"loop_depth\":\"2\"",
        "\"loop_cd_omega\":-0.1", "\"loop_cd_omega\":1.0000000001", "\"loop_cd_omega\":false",     "\"loop_cd_omega\":null",  "\"loop_cd_omega\":\"0.3\"", "\"loop_cd_ref\":\"last\"", "\"loop_cd_ref\":false",
        "\"loop_cd_ref\":null",   "\"loop_cd_space\":false",        "\"loop_cd_space\":\"other\"", "\"loop_cd_margin\":-0.1", "\"loop_cd_margin\":1.1",    "\"loop_cd_margin\":null",  "\"loop_cd_margin\":\"0.5\"",
    }) |bad| {
        for ([_][]const u8{ "", "\"chat_template_kwargs\":{" }) |prefix| {
            const raw = try std.mem.concat(cx.a, u8, &.{ "{", prefix, bad, if (prefix.len > 0) "}}" else "}" });
            try std.testing.expectError(error.Refused, cfg.resolve(&cx, (try json.parse(cx.a, raw)).ok, false));
            try std.testing.expectEqual(errors.Kind.request, cx.kind);
            try std.testing.expectEqual(@as(u16, 400), cx.status());
        }
    }
    const opt_in = try cfg.resolve(&cx, (try json.parse(cx.a, "{\"loop_depth\":2}")).ok, false);
    try std.testing.expectEqual(@as(u8, 2), opt_in.depth);
    const stock: LoopConfig = .{};
    try std.testing.expectError(error.Refused, stock.resolve(&cx, (try json.parse(cx.a, "{\"loop_depth\":2}")).ok, false));
    try std.testing.expectEqual(@as(u16, 400), cx.status());
    try std.testing.expect(std.mem.indexOf(u8, cx.message, "loaded loop adapter") != null);
}

test "serve loop flags override individual environment defaults" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var env: std.process.Environ.Map = .init(std.testing.allocator);
    defer env.deinit();
    try env.put("TF_DS_LOOP_DIR", "/env");
    try env.put("TF_DS_LOOP_MODE", "always");
    try env.put("TF_DS_LOOP_DEPTH", "4");
    try env.put("TF_DS_LOOP_CD_OMEGA", "0.5");
    try env.put("TF_DS_LOOP_CD_REF", "first");
    try env.put("TF_DS_LOOP_CD_SPACE", "logits");
    try env.put("TF_DS_LOOP_CD_MARGIN", "0.5");
    var usage: server.cli.Usage = .{};
    const flags = try server.cli.parse(arena.allocator(), &.{ "model", "--loop-dir=/cli", "--loop-mode", "auto", "--loop-depth", "3", "--loop-cd-omega=0.25", "--loop-cd-ref", "prev", "--loop-cd-space", "hidden", "--loop-cd-margin", "0", "--loop-round-ms", "23,25" }, &usage);
    try std.testing.expectEqualStrings("23,25", flags.loop_round_ms.?);
    const cfg = try server.serve.configuredLoop(flags, &env, 4);
    try std.testing.expectEqualStrings("/cli", cfg.dir);
    try std.testing.expectEqual(.auto, cfg.mode);
    try std.testing.expectEqual(LoopParams{ .depth = 3, .cd_omega = 0.25 }, cfg.defaults);
    const inherited = try server.serve.configuredLoop(.{}, &env, 4);
    try std.testing.expectEqualStrings("/env", inherited.dir);
    try std.testing.expectEqual(.always, inherited.mode);
    try std.testing.expectEqual(LoopParams{ .depth = 4, .cd_omega = 0.5, .cd_ref = .first, .cd_space = .logits, .cd_margin = 0.5 }, inherited.defaults);
    try env.put("TF_DS_LOOP_CD_MARGIN", "inf");
    try std.testing.expectError(error.BadLoopMargin, server.serve.configuredLoop(.{}, &env, 4));
    try env.put("TF_DS_LOOP_CD_MARGIN", "0");
    try env.put("TF_DS_LOOP_CD_SPACE", "wrong");
    try std.testing.expectError(error.BadLoopSpace, server.serve.configuredLoop(.{}, &env, 4));
    try env.put("TF_DS_LOOP_CD_SPACE", "hidden");
    const disabled = try server.serve.configuredLoop(.{ .loop_dir = "" }, &env, 1);
    try std.testing.expectEqual(.off, disabled.mode);
    for ([_][]const u8{ "--loop-depth=5", "--loop-mode=unknown", "--loop-cd-omega=inf", "--loop-cd-ref=last", "--loop-cd-space=unknown", "--loop-cd-margin=nan", "--loop-cd-margin=1.1", "--loop-round-ms=12,0" }) |bad| {
        try std.testing.expectError(error.Usage, server.cli.parse(arena.allocator(), &.{ "model", bad }, &usage));
    }
}

test "think escape defaults on for adapters and accepts only 0 or 1 from CLI or environment" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    var listed = false;
    for (server.cli.env) |name| if (std.mem.eql(u8, name, "TF_DS_LOOP_THINK_ESCAPE")) {
        listed = true;
        break;
    };
    try std.testing.expect(listed);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var env: std.process.Environ.Map = .init(std.testing.allocator);
    defer env.deinit();
    try std.testing.expect(!(try server.serve.configuredLoop(.{}, &env, 1)).think_escape);
    try env.put("TF_DS_LOOP_DIR", "/adapter");
    try std.testing.expect((try server.serve.configuredLoop(.{}, &env, 4)).think_escape);
    var usage: server.cli.Usage = .{};
    const on = try server.cli.parse(arena.allocator(), &.{ "model", "--loop-think-escape", "1" }, &usage);
    const off = try server.cli.parse(arena.allocator(), &.{ "model", "--loop-think-escape=0" }, &usage);
    try env.put("TF_DS_LOOP_THINK_ESCAPE", "0");
    try std.testing.expect(!(try server.serve.configuredLoop(.{}, &env, 4)).think_escape);
    try std.testing.expect((try server.serve.configuredLoop(on, &env, 4)).think_escape);
    try env.put("TF_DS_LOOP_THINK_ESCAPE", "1");
    try std.testing.expect((try server.serve.configuredLoop(.{}, &env, 4)).think_escape);
    try std.testing.expect(!(try server.serve.configuredLoop(off, &env, 4)).think_escape);
    try env.put("TF_DS_LOOP_THINK_ESCAPE", "2");
    try std.testing.expectError(error.BadLoopThinkEscape, server.serve.configuredLoop(.{}, &env, 4));
    try std.testing.expectError(error.Usage, server.cli.parse(arena.allocator(), &.{ "model", "--loop-think-escape=2" }, &usage));
}

test "resolved request keys distinguish hidden coda histories and share logits readouts" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var cx: Cx = .{ .a = arena.allocator() };
    const cfg = try LoopConfig.fromEnv("/adapter", "auto", "3", null, null, 4);
    const stock = try cfg.resolve(&cx, .null, false);
    const plain = try cfg.resolve(&cx, .null, true);
    try std.testing.expectEqual(0, stock.prefixTag());
    try std.testing.expect(plain.prefixTag() != stock.prefixTag());
    const bodies = [_][]const u8{
        "{\"loop_cd_space\":\"logits\",\"loop_cd_omega\":0.3,\"loop_cd_ref\":\"first\",\"loop_cd_margin\":0.5}",
        "{\"loop_cd_omega\":0.3}",
        "{\"loop_cd_omega\":0.3,\"loop_cd_ref\":\"first\"}",
        "{\"loop_cd_omega\":0.30000004}",
        "{\"loop_depth\":2}",
        "{\"loop_depth\":4}",
    };
    var keys: [bodies.len]u64 = undefined;
    for (bodies, &keys) |body, *key| key.* = (try cfg.resolve(&cx, (try json.parse(cx.a, body)).ok, true)).prefixTag();
    try std.testing.expectEqual(plain.prefixTag(), keys[0]);
    for (keys, 0..) |key, i| {
        try std.testing.expect(key != 0);
        for (keys[0..i]) |earlier| try std.testing.expect(key != earlier);
    }
}
