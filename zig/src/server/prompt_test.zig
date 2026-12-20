//! Server tests with the CPU-only DeepSeek picture pipeline available to the vision hook.
const std = @import("std");
const testing = std.testing;
const api = @import("engine_api");
const picture = @import("picture");
const server = @import("root.zig");
const fixtures = @import("late_system_test.zig");
const prompt = @import("prompt.zig");
const Cx = server.errors.Cx;
const Allocator = std.mem.Allocator;

test {
    _ = server;
}

fn png(comptime encoded: []const u8) [std.base64.standard.Decoder.calcSizeForSlice(encoded) catch unreachable]u8 {
    var bytes: [std.base64.standard.Decoder.calcSizeForSlice(encoded) catch unreachable]u8 = undefined;
    std.base64.standard.Decoder.decode(&bytes, encoded) catch unreachable;
    return bytes;
}

const pictures = [_][]const u8{
    &png("iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAFUlEQVR4nGP4z8DA8P8/Qz2Q0vgPACI5BKRTzHI+AAAAAElFTkSuQmCC"),
    &png("iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAFklEQVR4nGP478PA8P8/Qz0DA4PGfwAlyQTwTcSMXwAAAABJRU5ErkJggg=="),
    &png("iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAFklEQVR4nGP4P4OB4f9/hnoGBgaN/wApWQU8DmS6JQAAAABJRU5ErkJggg=="),
};

const Vision = struct {
    calls: std.atomic.Value(usize) = .init(0),
    cfg: picture.Config = .{ .min_pixels = 0 },

    fn geometry(v: *const Vision) [4]usize {
        return .{ v.cfg.patch, v.cfg.ratio, v.cfg.max_tokens, v.cfg.min_pixels };
    }

    fn hook(v: *Vision) api.Vision {
        return .{ .ctx = v, .placeholder = "@", .token = '@', .prepare = prepare };
    }

    // Same 32-byte grid header and BF16 patch layout as dsv41/vision.zig, without a GPU tower.
    fn prepare(ctx: *anyopaque, a: Allocator, bytes: []const u8, problem: *[]const u8) api.Vision.PrepareError!api.Vision.Prepared {
        const v: *Vision = @ptrCast(@alignCast(ctx));
        _ = v.calls.fetchAdd(1, .monotonic);
        var pic = picture.picture(a, bytes, v.cfg) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            problem.* = try a.dupe(u8, "invalid PNG");
            return error.BadImage;
        };
        defer pic.deinit(a);
        const g = pic.grid;
        const payload = try a.alignedAlloc(u8, .@"16", 32 + pic.patches.len * 2);
        @memset(payload[0..32], 0);
        for ([_]usize{ g.best_h, g.best_w, g.n_vit_h, g.n_vit_w, g.n_llm_h, g.n_llm_w }, 0..) |x, i| std.mem.writeInt(u32, payload[4 * i ..][0..4], @intCast(x), .little);
        @memcpy(payload[32..], std.mem.sliceAsBytes(pic.patches));
        return .{ .tokens = @intCast(g.spanTokens()), .payload = payload };
    }
};

fn initServer(backend: *fixtures.Capture, text: server.model_text.Text, vision: *Vision) !*server.Server {
    const srv = try server.Server.init(testing.allocator, testing.io, backend.engine(), text, .{ .served_name = "m", .model_ids = &.{"m"} }, null);
    srv.info.vision = vision.hook();
    srv.vision_cache.geometry = vision.geometry();
    return srv;
}

fn imagePrompt(srv: *server.Server, cx: *Cx, bytes: []const u8) !prompt.Rendered {
    const messages = (try server.json.parse(cx.a,
        \\[{"role":"user","content":"see @"}]
    )).ok;
    return prompt.prepare(srv, cx, .{ .fields = .null, .messages = messages, .images = &.{bytes} }, true, null);
}

fn parity(expected: prompt.Rendered, actual: prompt.Rendered) !void {
    try testing.expectEqualSlices(u32, expected.ids, actual.ids);
    try testing.expectEqual(expected.history_len, actual.history_len);
    try testing.expectEqualSlices(u32, expected.cache_key, actual.cache_key);
    try testing.expectEqualDeep(expected.media, actual.media);
    try testing.expectEqualDeep(expected.images, actual.images);
    for (actual.images) |img| try testing.expectEqual(0, @intFromPtr(img.bytes.ptr) % 16);
}

test "vision prep cache copies, digest, LRU order, cap, config identity and bad images" {
    const defaults: Vision = .{ .cfg = .{} };
    try testing.expectEqual(defaults.geometry(), (prompt.VisionCache{}).geometry);
    var text: fixtures.DropLate = .{};
    var backend: fixtures.Capture = .{};
    var v: Vision = .{};
    const srv = try initServer(&backend, text.text(), &v);
    defer srv.deinit();
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    var cx: Cx = .{ .a = arena.allocator() };
    const cache = &srv.vision_cache;
    cache.limit = 0;
    const off = try imagePrompt(srv, &cx, pictures[0]);
    const size = off.images[0].bytes.len;
    if (api.prompt_cache.imageCacheOn(if (std.c.getenv("TF_DS_IMAGE_CACHE")) |val| std.mem.span(val) else null)) {
        try testing.expectEqual(1, off.media.len);
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(off.images[0].bytes, &digest, .{});
        try testing.expectEqual(digest, off.media[0].digest);
    }
    cache.limit = size - 1;
    try parity(off, try imagePrompt(srv, &cx, pictures[0]));
    try testing.expectEqual(0, cache.used);
    cache.limit = 1 << 20;
    const miss = try imagePrompt(srv, &cx, pictures[0]);
    try parity(off, miss);
    cache.limit = 2 * cache.used;
    const b = try imagePrompt(srv, &cx, pictures[1]);
    try testing.expect(!std.mem.eql(u8, miss.images[0].bytes, b.images[0].bytes));
    const hit = try imagePrompt(srv, &cx, pictures[0]);
    try testing.expect(hit.images[0].bytes.ptr != miss.images[0].bytes.ptr);
    try testing.expectEqual(4, v.calls.load(.monotonic));
    _ = try imagePrompt(srv, &cx, pictures[2]); // B was least recently used
    try parity(off, try imagePrompt(srv, &cx, pictures[0]));
    try testing.expectEqual(5, v.calls.load(.monotonic));
    try parity(b, try imagePrompt(srv, &cx, pictures[1]));
    try testing.expectEqual(6, v.calls.load(.monotonic));
    try testing.expectEqual(cache.limit, cache.used);

    // Keep even the context pointer identical, changing only the patch geometry.
    v.cfg.patch = 7;
    cache.geometry = v.geometry();
    const changed = try imagePrompt(srv, &cx, pictures[0]);
    try testing.expect(changed.images[0].bytes.len != size);
    try testing.expectEqual(7, v.calls.load(.monotonic));
    try testing.expect(cache.used <= cache.limit);
    try parity(off, hit); // still valid after eviction
    for (0..2) |_| {
        try testing.expectError(error.Refused, imagePrompt(srv, &cx, "bad"));
        try testing.expectEqualStrings("invalid PNG", cx.message);
    }
    try testing.expectEqual(9, v.calls.load(.monotonic));
}

test "vision prep cache four simultaneous readers and evictions" {
    var text: fixtures.DropLate = .{};
    var backend: fixtures.Capture = .{};
    var v: Vision = .{};
    const srv = try initServer(&backend, text.text(), &v);
    defer srv.deinit();
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    var cx: Cx = .{ .a = arena.allocator() };
    srv.vision_cache.limit = 0;
    var originals: [pictures.len]prompt.Rendered = undefined;
    for (&originals, pictures) |*orig, bytes| orig.* = try imagePrompt(srv, &cx, bytes);
    srv.vision_cache.limit = 1 << 20;
    _ = try imagePrompt(srv, &cx, pictures[0]);
    srv.vision_cache.limit = 2 * srv.vision_cache.used;
    const Worker = struct {
        fn run(s: *server.Server, start: *std.Io.Event, expected: []const prompt.Rendered, offset: usize) void {
            start.waitUncancelable(s.io);
            for (0..100) |i| {
                var request: std.heap.ArenaAllocator = .init(testing.allocator);
                defer request.deinit();
                var context: Cx = .{ .a = request.allocator() };
                const n = (i / 2 + offset) % pictures.len;
                const r = imagePrompt(s, &context, pictures[n]) catch unreachable;
                std.Thread.yield() catch {};
                parity(expected[n], r) catch unreachable;
            }
        }
    };
    var start: std.Io.Event = .unset;
    var threads: [4]std.Thread = undefined;
    for (&threads, 0..) |*thread, i| {
        errdefer {
            start.set(srv.io);
            for (threads[0..i]) |t| t.join();
        }
        thread.* = try std.Thread.spawn(.{}, Worker.run, .{ srv, &start, &originals, i });
    }
    start.set(srv.io);
    for (threads) |t| t.join();
    try testing.expect(srv.vision_cache.used <= srv.vision_cache.limit);
    try testing.expectEqual(2, srv.vision_cache.lru.len());
    try testing.expect(v.calls.load(.monotonic) > 6);
}

test "none and auto render identical ids through chat, tokenize, Messages and count_tokens only when enabled" {
    const Template = struct {
        fn render(_: *anyopaque, a: Allocator, messages: server.json.Value, opts: server.model_text.RenderOptions, _: *[]const u8) server.model_text.Error![]u8 {
            const schemas = if (opts.tools) |v| try server.json.stringify(a, v, .{}) else "";
            return std.mem.concat(a, u8, &.{ schemas, try server.json.stringify(a, messages, .{}), if (opts.add_generation_prompt) ">" else "" });
        }
    };
    var text: fixtures.DropLate = .{};
    var model = text.text();
    var vt = model.vtable.*;
    vt.render = Template.render;
    model.vtable = &vt;
    var backend: fixtures.Capture = .{};
    defer testing.allocator.free(backend.prompt);
    const srv = try server.Server.init(testing.allocator, testing.io, backend.engine(), model, .{ .served_name = "m", .model_ids = &.{"m"} }, null);
    defer srv.deinit();
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    defer server.tool_specs.test_keep_none = null;
    for ([_]bool{ false, true }) |anthropic| {
        const base =
            \\{"model":"m","max_tokens":4,"messages":[{"role":"user","content":"test"}],"tools":[
        ;
        const schema = if (anthropic)
            \\{"name":"run","input_schema":{"type":"object"}}],"tool_choice":{"type":"
        else
            \\{"type":"function","function":{"name":"run","parameters":{"type":"object"}}}],"tool_choice":"
        ;
        const auto = try std.mem.concat(a, u8, &.{ base, schema, if (anthropic) "auto\"}}" else "auto\"}" });
        const none = try std.mem.replaceOwned(u8, a, auto, "auto", "none");
        const path = if (anthropic) "/v1/messages" else "/v1/chat/completions";
        const reference = try fixtures.exchange(srv, path, auto);
        defer testing.allocator.free(reference.body);
        try testing.expectEqual(200, reference.status);
        const ids = try a.dupe(u32, backend.prompt);
        for ([_]bool{ false, true }) |on| {
            server.tool_specs.test_keep_none = on;
            const reply = try fixtures.exchange(srv, path, none);
            defer testing.allocator.free(reply.body);
            try testing.expectEqual(200, reply.status);
            if (on) try testing.expectEqualSlices(u32, ids, backend.prompt) else try testing.expect(backend.prompt.len < ids.len);
            const counted = try fixtures.exchange(srv, if (anthropic) "/v1/messages/count_tokens" else "/tokenize", none);
            defer testing.allocator.free(counted.body);
            try testing.expectEqual(200, counted.status);
            const body = (try server.json.parse(a, counted.body)).ok;
            try testing.expectEqual(@as(i64, @intCast(backend.prompt.len)), body.get(if (anthropic) "input_tokens" else "count").?.int64().?);
            if (!anthropic) for (backend.prompt, body.get("tokens").?.array) |id, actual| try testing.expectEqual(id, actual.int64().?);
        }
    }
}
