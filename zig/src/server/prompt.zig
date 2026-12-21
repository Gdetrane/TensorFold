//! Prompt ids from a request, as ``prepare_prompt`` and ``render_prompt_ids`` make them.
const std = @import("std");
const json = @import("json.zig");
const errors = @import("errors.zig");
const messages_mod = @import("messages.zig");
const model_text = @import("model_text.zig");
const chat = @import("chat.zig");
const Server = @import("server.zig").Server;
const api = @import("engine_api");
const Value = json.Value;
const Cx = errors.Cx;
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;
const Digest = [32]u8;

/// With images, `cache_key` is what the prompt cache matches: the ids with each image span spelled by its digest.
/// `media`: with it, each image's span and full payload digest (the durable tier's identity of it; the key's ids derive
/// from the digest, prompt_cache.pictureId).
pub const Rendered = struct { ids: []const u32, history_len: usize = 0, images: []const api.Image = &.{}, cache_key: []const u32 = &.{}, media: []const api.prompt_cache.Media = &.{} };

pub const isTitle = messages_mod.isTitleRequest;

/// ``render_prompt_ids``: messages normalized for this template, rendered, and a dangling ``<think>`` closed.
pub fn renderIds(srv: *Server, cx: *Cx, messages: Value, tools: []const Value, thinking: bool, effort: ?[]const u8, generation: bool) errors.Refused![]const u32 {
    var normalized = try messages_mod.toolArguments(cx, try messages_mod.normalize(cx, messages, srv.late_system, srv.needs_user_after_tool));
    if (srv.config.drop_reasoning_history) normalized = try messages_mod.dropReasoning(cx, normalized);
    var problem: []const u8 = "";
    const options: model_text.RenderOptions = .{
        .tools = if (tools.len > 0) Value{ .array = @constCast(tools) } else null,
        .add_generation_prompt = generation,
        .enable_thinking = thinking,
        .reasoning_effort = if (thinking) effort else null,
        .reasoning_effort_value = if (thinking) srv.effortValue(effort) else null,
    };
    var ids = srv.text.renderIds(cx.a, normalized, options, &problem) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Template => return cx.fail(.server, "{s}", .{problem}),
    };
    if (!thinking and generation and ids.len > 0) {
        const last = try srv.text.decode(cx.a, ids[ids.len - 1 ..]);
        if (std.mem.eql(u8, @import("reply_text.zig").pyStrip(last), "<think>")) {
            const close = srv.text.encode(cx.a, "</think>", false) catch |e| switch (e) {
                error.OutOfMemory => return error.OutOfMemory,
                error.Template => &[_]u32{},
            };
            if (close.len == 1) ids = try std.mem.concat(cx.a, u32, &.{ ids, close });
        }
    }
    return ids;
}

/// A request's prompt: raw text or ids for a completion, else the chat template's, with its history length.
pub fn prepare(srv: *Server, cx: *Cx, input: chat.Input, thinking: bool, effort: ?[]const u8) errors.Refused!Rendered {
    if (input.prompt) |p| switch (p) {
        .text => |t| return .{ .ids = srv.text.encode(cx.a, t, true) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Template => return cx.fail(.server, "the tokenizer cannot encode this prompt", .{}),
        } },
        .ids => |ids| return .{ .ids = ids },
    };
    const prompt = try renderIds(srv, cx, input.messages, input.renderTools(), thinking, effort, true);
    const history = try renderIds(srv, cx, input.messages, input.renderTools(), thinking, effort, false);
    var history_len: usize = 0;
    if (history.len > 0 and history.len < prompt.len and std.mem.eql(u32, prompt[0..history.len], history)) history_len = history.len;
    if (history_len == 0 and prompt.len > 1 and std.mem.eql(u32, history, prompt)) history_len = prompt.len - 1; // a template with no generation suffix
    if (input.images.len > 0) {
        var r = try spans(srv, cx, prompt, history_len, input.images);
        // TF_DS_IMAGE_CACHE=0: pictures keep nothing and resume nothing (no key: LaneHost.cacheable refuses the request)
        if (!api.prompt_cache.imageCacheOn(if (std.c.getenv("TF_DS_IMAGE_CACHE")) |v| std.mem.span(v) else null)) {
            r.cache_key = &.{};
            r.media = &.{};
            r.history_len = 0;
        }
        return r;
    }
    return .{ .ids = prompt, .history_len = history_len };
}

const Picture = struct {
    tokens: u32,
    payload: []align(16) const u8,
    digest: Digest,

    fn copy(a: Allocator, bytes: []const u8) ![]align(16) u8 {
        const out = try a.alignedAlloc(u8, .@"16", bytes.len);
        @memcpy(out, bytes);
        return out;
    }
};

/// One server, one immutable vision hook. Its opaque context owns the decoder and fixed
/// picture.Config. The raw bytes determine the source dimensions and hence the target grid.
pub const VisionCache = struct {
    const Key = struct { raw: Digest, params: Digest };
    const Entry = struct { node: std.DoublyLinkedList.Node = .{}, key: Key, pic: Picture };
    // dsv41/picture.zig defaults, checked against the family in prompt_test.zig.
    geometry: [4]usize = .{ 14, 3, 1024, 544 * 544 }, // patch, ratio, max_tokens, min_pixels
    mutex: std.Io.Mutex = .init,
    lru: std.DoublyLinkedList = .{},
    limit: usize = 0,
    used: usize = 0,

    fn makeKey(c: *const VisionCache, vision: api.Vision, bytes: []const u8) Key {
        var key: Key = undefined;
        Sha256.hash(bytes, &key.raw, .{});
        var params = Sha256.init(.{});
        params.update(std.mem.asBytes(&c.geometry));
        params.update(std.mem.asBytes(&[_]usize{ @intFromPtr(vision.ctx), @intFromPtr(vision.prepare), vision.token }));
        params.update(vision.placeholder);
        params.final(&key.params);
        return key;
    }

    // A few dozen MiB-sized pictures. The list needs no separate index or unbudgeted capacity.
    fn touch(c: *VisionCache, key: Key) ?Picture {
        var it = c.lru.first;
        while (it) |node| : (it = node.next) {
            const e: *Entry = @fieldParentPtr("node", node);
            if (!std.meta.eql(e.key, key)) continue;
            c.lru.remove(node);
            c.lru.prepend(node);
            return e.pic;
        }
        return null;
    }

    fn evict(c: *VisionCache, gpa: Allocator) void {
        const e: *Entry = @fieldParentPtr("node", c.lru.popLast().?);
        c.used -= @sizeOf(Entry) + e.pic.payload.len;
        gpa.free(e.pic.payload);
        gpa.destroy(e);
    }

    pub fn deinit(c: *VisionCache, gpa: Allocator) void {
        while (c.lru.last != null) c.evict(gpa);
    }

    fn get(c: *VisionCache, io: std.Io, a: Allocator, key: Key) !?Picture {
        c.mutex.lockUncancelable(io);
        defer c.mutex.unlock(io);
        var pic = c.touch(key) orelse return null;
        // The request can outlive any eviction, including one by its own next picture.
        pic.payload = try Picture.copy(a, pic.payload);
        return pic;
    }

    fn put(c: *VisionCache, io: std.Io, gpa: Allocator, key: Key, pic: Picture) void {
        const cost = @sizeOf(Entry) + pic.payload.len;
        if (cost > c.limit) return;
        c.mutex.lockUncancelable(io);
        defer c.mutex.unlock(io);
        if (c.touch(key) != null) return; // a concurrent miss finished first
        while (c.used > c.limit - cost) c.evict(gpa);
        const e = gpa.create(Entry) catch return;
        e.* = .{ .key = key, .pic = pic };
        e.pic.payload = Picture.copy(gpa, pic.payload) catch {
            gpa.destroy(e);
            return;
        };
        c.lru.prepend(&e.node);
        c.used += cost;
    }
};

fn prepareImage(srv: *Server, cx: *Cx, vision: api.Vision, scratch: *std.heap.ArenaAllocator, bytes: []const u8) errors.Refused!Picture {
    const cache = &srv.vision_cache;
    const key = if (cache.limit > 0) cache.makeKey(vision, bytes) else null;
    if (key) |k| if (try cache.get(srv.io, cx.a, k)) |hit| return hit;
    const pic = try prepareMiss(cx, vision, scratch, bytes);
    if (key) |k| cache.put(srv.io, srv.gpa, k, pic);
    return pic;
}

fn prepareMiss(cx: *Cx, vision: api.Vision, scratch: *std.heap.ArenaAllocator, bytes: []const u8) errors.Refused!Picture {
    var problem: []const u8 = "";
    _ = scratch.reset(.retain_capacity);
    const prep = vision.prepare(vision.ctx, scratch.allocator(), bytes, &problem) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        error.BadImage => return cx.refuse(try cx.a.dupe(u8, problem)), // the message may live in the scratch
    };
    if (prep.tokens == 0) return cx.refuse("image input: a picture gave no tokens");
    const payload = try Picture.copy(cx.a, prep.payload);
    var digest: Digest = undefined;
    Sha256.hash(payload, &digest, .{});
    return .{ .tokens = prep.tokens, .payload = payload, .digest = digest };
}

// Only the request thread touches the LRU and publishes results. Each worker has its own
// reusable decode arena and each slot has its own refusal. The server's request arena
// (Zig 0.17 ArenaAllocator over the server GPA) supports concurrent allocations.
const ParallelPrep = struct {
    const Slot = struct {
        key: ?VisionCache.Key = null,
        hit: bool = false,
        result: errors.Refused!Picture = undefined,
        message: []const u8 = "",
    };

    srv: *Server,
    a: Allocator,
    vision: api.Vision,
    images: []const []const u8,
    slots: []Slot,
    next: std.atomic.Value(usize) = .init(0),

    fn worker(p: *ParallelPrep) void {
        var scratch: std.heap.ArenaAllocator = .init(p.srv.gpa);
        defer scratch.deinit();
        while (true) {
            const i = p.next.fetchAdd(1, .monotonic);
            if (i >= p.slots.len) return;
            const slot = &p.slots[i];
            if (slot.hit) continue;
            var local: Cx = .{ .a = p.a };
            slot.result = prepareMiss(&local, p.vision, &scratch, p.images[i]);
            slot.message = local.message;
        }
    }

    fn run(srv: *Server, cx: *Cx, vision: api.Vision, images: []const []const u8) errors.Refused![]Slot {
        const slots = try cx.a.alloc(Slot, images.len);
        @memset(slots, .{});
        const cache = &srv.vision_cache;
        var misses = images.len;
        var saw_miss = false;
        if (cache.limit != 0) for (images, slots) |bytes, *slot| {
            const key = cache.makeKey(vision, bytes);
            const hit = cache.get(srv.io, cx.a, key) catch |err| {
                slot.result = err;
                slot.hit = true;
                misses -= 1;
                continue;
            };
            if (hit) |pic| {
                slot.result = pic;
                slot.hit = true;
                misses -= 1;
            } else saw_miss = true;
            // After a miss, replay even the hits in prompt order. An earlier
            // insertion can evict a cached picture before we reach its slot.
            if (saw_miss) slot.key = key;
        };
        if (misses == 0) return slots;
        var p: ParallelPrep = .{ .srv = srv, .a = cx.a, .vision = vision, .images = images, .slots = slots };
        // The caller participates. Under thread pressure the same queue drains with fewer workers.
        var threads: [7]std.Thread = undefined;
        var n: usize = 0;
        while (n < @min(threads.len, misses - 1)) : (n += 1)
            threads[n] = std.Thread.spawn(.{}, worker, .{&p}) catch break;
        p.worker();
        for (threads[0..n]) |thread| thread.join();
        return slots;
    }
};

/// Each image placeholder of the rendered prompt as its image's span (the vision family's prepare: the span's length and
/// the payload the engine reads), the images in prompt order.
fn spans(srv: *Server, cx: *Cx, ids: []const u32, history_len: usize, images: []const []const u8) errors.Refused!Rendered {
    const parallel = images.len >= 2 and if (std.c.getenv("TF_DS_VISION_PAR_PREP")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
    if (parallel) return renderSpans(srv, cx, ids, history_len, images, true);
    return renderSpans(srv, cx, ids, history_len, images, false);
}

fn renderSpans(srv: *Server, cx: *Cx, ids: []const u32, history_len: usize, images: []const []const u8, comptime parallel: bool) errors.Refused!Rendered {
    const vision = srv.info.vision orelse return cx.refuse("this server accepts text only; image, audio and video inputs are unsupported");
    const slots = if (parallel) try ParallelPrep.run(srv, cx, vision, images[0..@min(images.len, std.mem.countScalar(u32, ids, vision.token))]) else null;
    var out: std.ArrayList(u32) = .empty;
    var key: std.ArrayList(u32) = .empty;
    var placed: std.ArrayList(api.Image) = .empty;
    var history_extra: usize = 0;
    var media: std.ArrayList(api.prompt_cache.Media) = .empty;
    // Each picture is prepared in this scratch, emptied before the next one, and only its payload is copied into the
    // request's arena: decoding, resizing and patchifying take ~15 MiB a screenshot that an arena would hold until the
    // request ends (a conversation that carries 200 screenshots took the head under memguard's floor).
    var scratch: std.heap.ArenaAllocator = .init(srv.gpa);
    defer scratch.deinit();
    for (ids, 0..) |id, i| {
        if (id != vision.token) {
            try out.append(cx.a, id);
            try key.append(cx.a, id);
            continue;
        }
        const k = placed.items.len;
        if (k >= images.len) return cx.refuse("image input: the prompt holds more image placeholders than images");
        const prep = if (parallel) blk: {
            const slot = &slots[k];
            const pic = slot.result catch |err| {
                if (err == error.Refused) return cx.refuse(slot.message);
                return err;
            };
            if (slot.key) |ck| srv.vision_cache.put(srv.io, srv.gpa, ck, pic);
            break :blk pic;
        } else try prepareImage(srv, cx, vision, &scratch, images[k]);
        try placed.append(cx.a, .{ .at = @intCast(out.items.len), .tokens = prep.tokens, .bytes = prep.payload });
        try out.appendNTimes(cx.a, vision.token, prep.tokens);
        try media.append(cx.a, .{ .start = @intCast(out.items.len - prep.tokens), .len = prep.tokens, .digest = prep.digest });
        try spellImage(cx.a, &key, &prep.digest, prep.tokens);
        if (i < history_len) history_extra += prep.tokens - 1;
    }
    if (placed.items.len != images.len) return cx.refuse("image input: the prompt holds fewer image placeholders than images");
    return .{ .ids = out.items, .images = placed.items, .cache_key = key.items, .media = media.items, .history_len = if (history_len > 0) history_len + history_extra else 0 };
}

/// An image span as the cache key spells it: ids past every vocabulary's, one a position, from the payload's SHA-256
/// (prompt_cache.pictureId, so the durable tier's mediaKeys check binds them to the full digest a point records).
fn spellImage(a: std.mem.Allocator, key: *std.ArrayList(u32), digest: *const [32]u8, tokens: u32) !void {
    for (0..tokens) |j| try key.append(a, api.prompt_cache.pictureId(digest, @intCast(j)));
}

test "an image span's key depends on the image and the position, never on the vocabulary" {
    const a = std.testing.allocator;
    var one: std.ArrayList(u32) = .empty;
    defer one.deinit(a);
    var same: std.ArrayList(u32) = .empty;
    defer same.deinit(a);
    var other: std.ArrayList(u32) = .empty;
    defer other.deinit(a);
    var d1: [32]u8 = undefined;
    var d2: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash("the same pixels", &d1, .{});
    std.crypto.hash.sha2.Sha256.hash("other pixels", &d2, .{});
    try spellImage(a, &one, &d1, 64);
    try spellImage(a, &same, &d1, 64);
    try spellImage(a, &other, &d2, 64);
    try std.testing.expectEqualSlices(u32, one.items, same.items);
    try std.testing.expect(!std.mem.eql(u32, one.items, other.items));
    for (one.items) |id| try std.testing.expect(id >= 0x8000_0000);
    try std.testing.expect(one.items[0] != one.items[1]);
}

/// A reusable system prefix, found with a probe in place of the first user message; zero below 512 tokens.
pub fn systemPrefixLen(srv: *Server, cx: *Cx, messages: Value, tools: []const Value, prompt_ids: []const u32, thinking: bool, effort: ?[]const u8) usize {
    if (messages != .array) return 0;
    const first_user = for (messages.array, 0..) |m, i| {
        const role = m.get("role") orelse continue;
        if (role == .string and std.mem.eql(u8, role.string, "user")) break i;
    } else return 0;
    const probe = cx.a.alloc(Value, first_user + 1) catch return 0;
    @memcpy(probe[0..first_user], messages.array[0..first_user]);
    const user = json.newObject(cx.a) catch return 0;
    user.put(cx.a, "role", .{ .string = "user" }) catch return 0;
    user.put(cx.a, "content", .{ .string = "\u{2063}probe" }) catch return 0;
    probe[first_user] = .{ .object = user };
    var scratch: Cx = .{ .a = cx.a };
    const other = renderIds(srv, &scratch, .{ .array = probe }, tools, thinking, effort, true) catch return 0;
    var shared: usize = 0;
    while (shared < @min(prompt_ids.len, other.len) and prompt_ids[shared] == other[shared]) shared += 1;
    return if (shared >= 512) shared else 0;
}

test "parallel vision prep: 17 images retain payloads, digests, ordering, cache hits and first refusal" {
    const Fake = struct {
        calls: std.atomic.Value(usize) = .init(0),

        fn prepareFn(ctx: *anyopaque, a: Allocator, bytes: []const u8, problem: *[]const u8) api.Vision.PrepareError!api.Vision.Prepared {
            const f: *@This() = @ptrCast(@alignCast(ctx));
            _ = f.calls.fetchAdd(1, .monotonic);
            if (bytes[0] == '!') {
                problem.* = try a.dupe(u8, bytes);
                return error.BadImage;
            }
            const payload = try a.alloc(u8, 1024 + @as(usize, bytes[0]));
            @memset(payload, bytes[0]);
            return .{ .tokens = bytes[0] % 7 + 4, .payload = payload };
        }
    };
    const t = std.testing;
    var fake: Fake = .{};
    var srv: Server = undefined;
    srv.gpa = t.allocator;
    srv.io = t.io;
    srv.info.vision = .{ .ctx = &fake, .token = '@', .placeholder = "@", .prepare = Fake.prepareFn };
    srv.vision_cache = .{};
    defer srv.vision_cache.deinit(srv.gpa);
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var cx: Cx = .{ .a = arena.allocator() };
    var ids: [34]u32 = undefined;
    var images: [17][]const u8 = undefined;
    for (&images, 0..) |*img, i| {
        img.* = "abcdefghijklmnopq"[i..][0..1];
        ids[i * 2] = @intCast(i);
        ids[i * 2 + 1] = '@';
    }
    const serial = try renderSpans(&srv, &cx, &ids, 21, &images, false);
    try t.expectEqual(17, serial.images.len);
    try t.expectEqualDeep(serial, try renderSpans(&srv, &cx, &ids, 21, &images, true));
    srv.vision_cache.limit = 1 << 20;
    try t.expectEqualDeep(serial, try renderSpans(&srv, &cx, &ids, 21, &images, true));
    try t.expectEqualDeep(serial, try renderSpans(&srv, &cx, &ids, 21, &images, true));
    try t.expectEqual(3 * 17, fake.calls.load(.monotonic));
    try t.expectEqualDeep(serial, try spans(&srv, &cx, &ids, 21, &images));
    // Two new misses followed by a hit in a two-entry cache. Inserting both
    // misses evicts the hit, which is still the newest picture after rendering.
    srv.vision_cache.limit = 2 * (@sizeOf(VisionCache.Entry) + 1200);
    _ = try renderSpans(&srv, &cx, ids[0..6], 0, &.{ "x", "y", "q" }, true);
    const newest: *VisionCache.Entry = @fieldParentPtr("node", srv.vision_cache.lru.first.?);
    try t.expectEqual('q', newest.pic.payload[0]);
    try t.expectEqual(2, srv.vision_cache.lru.len());
    images[8] = "!bad 8";
    inline for ([_]bool{ false, true }) |parallel| {
        cx.message = "";
        try t.expectError(error.Refused, renderSpans(&srv, &cx, &ids, 21, &images, parallel));
        try t.expectEqualStrings("!bad 8", cx.message);
    }
    srv.vision_cache.limit = 0;
    images[2] = "!bad 2";
    cx.message = "";
    try t.expectError(error.Refused, renderSpans(&srv, &cx, &ids, 21, &images, true));
    try t.expectEqualStrings("!bad 2", cx.message);
    try t.expectError(error.Refused, renderSpans(&srv, &cx, ids[0..4], 0, &images, true));
    try t.expectEqualStrings("image input: the prompt holds fewer image placeholders than images", cx.message);
}
