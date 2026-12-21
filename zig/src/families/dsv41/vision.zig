//! Images for the served lane's vision path: an image's bytes into its picture on a request worker
//! (lanes.stream.Vision.prepare: decoded, planned, padded and cut into the ViT's patches as the lane's `decode` makes
//! them, picture.zig), and the picture into its span's rows on the lane host's thread at the prompt pass (the tower's
//! encode and span rows, vit.zig), which lanes.zig then hands to the text model and to the other ranks.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const picture = @import("picture.zig");
const vit = @import("vit.zig");
const fmha = @import("fmha.zig");
const model = @import("model.zig");
const pil = @import("pil.zig");
const Link = @import("link.zig").Link;

/// A prepared image's payload: its grid (six u32, little-endian: best_h, best_w, n_vit_h, n_vit_w, n_llm_h, n_llm_w)
/// then its patches (bf16, picture.patchify's order), the patches 16-byte aligned.
const header_bytes = 32;

/// The span a picture can take at most (picture.Config.max_tokens aligner rows, a newline each row, the delimiters).
const max_span = 4096;
const cfg_default: picture.Config = .{};
pub const max_payload = header_bytes + cfg_default.max_tokens * cfg_default.ratio * cfg_default.ratio * vit.patch_in * 2;

fn enabled(name: [:0]const u8) bool {
    return std.mem.eql(u8, std.mem.span(std.c.getenv(name) orelse return false), "1");
}

// Boot extension outside the lanes step counter. Only the leader initiates it,
// after native.openPair and before serving. A follower with DP2 off still answers.
pub const hello_tag = 0xd2;
const Hello = [33]u8; // tag followed by the digest of the rank-0 tower

fn negotiate(peer: Link, digest: [32]u8) !bool {
    try peer.send(&([_]u8{hello_tag} ++ digest));
    var answer: [1]u8 = undefined;
    const reply = try peer.recvWithin(&answer, 180 * std.time.ns_per_s);
    if (reply.len != 1 or answer[0] > 1) return error.BadFrame;
    return answer[0] == 1;
}

fn replyToHello(peer: Link, frame: []const u8, digest: ?[32]u8) !bool {
    const agreed = if (digest) |id| std.mem.eql(u8, &id, frame[1..]) else false;
    try peer.send(&.{@intFromBool(agreed)});
    return agreed;
}

pub const Vision = struct {
    gpa: std.mem.Allocator,
    m: *model.Model,
    cfg: picture.Config = .{},
    tower: vit.Tower,
    span: cuda.DeviceBuffer, // bf16 [max_span, 5120]: a picture's span rows
    scratch: cuda.DeviceBuffer, // the span's types and rows (Tower.spanRows)
    pil: ?*pil.Pil = null, // the formats picture.zig does not decode (null: no python3 with Pillow here)
    dp2: bool = false,
    digest: [32]u8 = undefined,

    /// The tower on `m`'s stream (its exact kernels and cuBLAS handle, as the tower gate ran them), its weights from
    /// the checkpoint, torch's attention cubin from the kit's vision/, and its workspace for the largest picture.
    pub fn open(gpa: std.mem.Allocator, io: std.Io, m: *model.Model, model_dir: []const u8, kit_dir: []const u8) !*Vision {
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const cubin_path = try std.fmt.bufPrint(&path_buf, "{s}/vision/{s}", .{ kit_dir, fmha.cubin_file });
        const cubin = @import("core").page_cache.readFileAllocAndEvict(io, cubin_path, gpa, .limited(64 << 20)) catch |err| return if (err == error.FileNotFound) error.NoVisionKit else err;
        defer gpa.free(cubin);
        if (m.w.layers.len == 0 or m.w.layers[0].gate_b_vl == 0) return error.NoVisionKit; // (model.zig loads the bias)
        const v = try gpa.create(Vision);
        errdefer gpa.destroy(v);
        v.* = .{ .gpa = gpa, .m = m, .tower = undefined, .span = undefined, .scratch = undefined };
        const d = m.ctx.d;
        const request_dp2 = m.world == 2 and (m.rank == 1 or enabled("TF_DS_VISION_DP2"));
        v.tower = try vit.Tower.openIdentified(gpa, io, d, m.stream, model_dir, cubin, cuda.kernels.dsv41_ops, &m.ex, &m.blas, m.ch.blas_ws, if (request_dp2) &v.digest else null);
        errdefer v.tower.close();
        const patches = v.cfg.max_tokens * v.cfg.ratio * v.cfg.ratio;
        try v.tower.reserve(patches, v.cfg.max_tokens);
        if (enabled("TF_DS_VISION_ASYNC")) try v.tower.stageUploads(patches, max_span);
        v.span = try cuda.DeviceBuffer.alloc(d, max_span * vit.model_dim * 2);
        errdefer v.span.free();
        v.scratch = try cuda.DeviceBuffer.alloc(d, max_span * 8 + 4096);
        errdefer v.scratch.free();
        if (m.rank != 0) return v; // follower consumes prepared patches, never decodes
        if (request_dp2) {
            v.dp2 = try negotiate(m.peer(), v.digest);
            std.log.info("vision DP2 agreed={}", .{v.dp2});
        }
        v.pil = pil.Pil.start(gpa, io) catch |err| blk: {
            std.debug.print("{{\"vision\": \"no Pillow ({s}): images other than PNG are refused\"}}\n", .{@errorName(err)});
            break :blk null;
        };
        if (v.pil) |p| std.debug.print("{{\"vision\": \"Pillow {s} decodes the formats other than PNG\"}}\n", .{p.versionText()});
        return v;
    }

    /// The follower's model options are not retained by Model. Use the serving
    /// container's read-only checkpoint and kit mounts. A metadata-only mount
    /// lacks the indexed vision / aligner / image shards, even with a full rank cache.
    pub fn answer(gpa: std.mem.Allocator, m: *model.Model, frame: []const u8) !?*Vision {
        const kit = if (std.c.getenv("TF_DS_KIT")) |p| std.mem.span(p) else "/kit";
        return answerAt(gpa, m, frame, enabled("TF_DS_VISION_DP2"), "/model", kit);
    }

    fn answerAt(gpa: std.mem.Allocator, m: *model.Model, frame: []const u8, requested: bool, model_dir: []const u8, kit: []const u8) !?*Vision {
        if (frame.len != @sizeOf(Hello) or frame[0] != hello_tag) return error.BadFrame;
        var tower: ?*Vision = null;
        if (m.world == 2 and m.rank == 1 and m.cfg.vision and requested) {
            tower = open(gpa, m.io, m, model_dir, kit) catch |err| blk: {
                std.log.warn("vision DP2 unavailable ({s}), rank 0 encodes all pictures", .{@errorName(err)});
                break :blk null;
            };
        }
        errdefer if (tower) |v| v.close();
        if (try replyToHello(m.peer(), frame, if (tower) |v| v.digest else null)) return tower;
        if (tower) |v| {
            std.log.warn("vision DP2 tower digest mismatch, rank 0 encodes all pictures", .{});
            v.close();
        }
        return null;
    }

    pub fn close(v: *Vision) void {
        if (v.pil) |p| p.stop(v.gpa);
        v.scratch.free();
        v.span.free();
        v.tower.close();
        v.gpa.destroy(v);
    }

    /// The server's view: the placeholder the template renders for each image and the picture it prepares.
    pub fn hook(v: *Vision) lanes.stream.Vision {
        return .{ .ctx = v, .placeholder = placeholder, .token = v.m.cfg.image_token.?, .prepare = prepareFn };
    }

    pub const placeholder = "<\u{ff5c}deepseek_image\u{ff5c}>";

    fn prepareFn(ctx: *anyopaque, a: std.mem.Allocator, bytes: []const u8, problem: *[]const u8) lanes.stream.Vision.PrepareError!lanes.stream.Vision.Prepared {
        const v: *Vision = @ptrCast(@alignCast(ctx));
        var rgb = try v.decode(a, bytes, problem);
        defer rgb.deinit(a);
        var pic = picture.fromRgb(a, rgb, v.cfg) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            problem.* = "image input: the image could not be prepared";
            return error.BadImage;
        };
        defer pic.deinit(a);
        const g = pic.grid;
        const payload = try a.alignedAlloc(u8, .@"16", header_bytes + pic.patches.len * 2);
        @memset(payload[0..header_bytes], 0);
        for ([_]usize{ g.best_h, g.best_w, g.n_vit_h, g.n_vit_w, g.n_llm_h, g.n_llm_w }, 0..) |x, i| std.mem.writeInt(u32, payload[i * 4 ..][0..4], @intCast(x), .little);
        @memcpy(payload[header_bytes..], std.mem.sliceAsBytes(pic.patches));
        return .{ .tokens = @intCast(g.spanTokens()), .payload = payload };
    }

    /// The image's RGB as the lane's Pillow decodes it: picture.zig's PNG, else Pillow's own (the refusal in the lane's
    /// words on BadImage).
    fn decode(v: *Vision, a: std.mem.Allocator, bytes: []const u8, problem: *[]const u8) lanes.stream.Vision.PrepareError!picture.Rgb {
        if (picture.decodePng(a, bytes)) |rgb| return rgb else |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.TooLarge => {
                problem.* = try std.fmt.allocPrint(a, "Image size ({d} pixels) exceeds limit of {d} pixels, could be decompression bomb DOS attack.", .{ picture.pixels(bytes) orelse 0, picture.max_pixels });
                return error.BadImage;
            },
            else => {}, // not a PNG this decoder reads: Pillow's
        }
        const p = v.pil orelse {
            problem.* = "image input: cannot identify image file (no Pillow on this server for formats other than PNG)";
            return error.BadImage;
        };
        const got = p.decode(a, bytes) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            std.debug.print("{{\"vision\": \"Pillow's child failed ({s})\"}}\n", .{@errorName(err)});
            problem.* = "image input: the image decoder failed";
            return error.BadImage;
        };
        switch (got) {
            .rgb => |rgb| return rgb,
            .refused => |m| {
                problem.* = m;
                return error.BadImage;
            },
        }
    }

    /// A prepared picture's span rows bf16 [tokens, 5120] appended to `out` (the tower on the model's stream, then the
    /// rows to the host); its span's tokens.
    pub fn rows(v: *Vision, payload: []const u8, gpa: std.mem.Allocator, out: *std.ArrayList(u8)) !usize {
        if (payload.len < header_bytes) return error.BadImagePayload;
        var x: [6]usize = undefined;
        for (&x, 0..) |*f, i| f.* = std.mem.readInt(u32, payload[i * 4 ..][0..4], .little);
        const g: picture.Grid = .{ .best_h = x[0], .best_w = x[1], .n_vit_h = x[2], .n_vit_w = x[3], .n_llm_h = x[4], .n_llm_w = x[5] };
        // A peer-supplied grid must describe the same 3x3 unfolding and be
        // bounded before multiplying dimensions or addressing the workspace.
        if (v.m.rank != 0 and (g.n_vit_h == 0 or g.n_vit_w == 0 or
            g.n_vit_h > v.cfg.max_tokens * v.cfg.ratio or g.n_vit_w > v.cfg.max_tokens * v.cfg.ratio or
            g.n_llm_h != (g.n_vit_h + 2) / 3 or g.n_llm_w != (g.n_vit_w + 2) / 3 or
            g.best_h != g.n_vit_h * v.cfg.patch or g.best_w != g.n_vit_w * v.cfg.patch or
            g.spanTokens() > v.cfg.max_tokens)) return error.BadImagePayload;
        const n = g.patches();
        if (payload.len != header_bytes + n * vit.patch_in * 2 or g.spanTokens() > max_span) return error.BadImagePayload;
        const body: []align(2) const u8 = @alignCast(payload[header_bytes..]);
        const patches = std.mem.bytesAsSlice(u16, body);
        errdefer if (v.tower.staging != null) v.tower.finishImage() catch {};
        const at = try v.tower.encode(g, patches, null);
        try v.tower.spanRows(g, at, v.span.ptr, v.scratch.ptr);
        const t = g.spanTokens();
        const bytes = t * vit.model_dim * 2;
        try v.tower.finishImage();
        const from = out.items.len;
        try out.resize(gpa, from + bytes);
        const d = v.m.ctx.d;
        try d.check(d.api.cuMemcpyDtoH_v2(out.items[from..].ptr, v.span.ptr, bytes), "cuMemcpyDtoH");
        return t;
    }
};

test "a payload's grid reads back" {
    var buf: [header_bytes]u8 = undefined;
    for ([_]u32{ 462, 644, 33, 46, 11, 16 }, 0..) |x, i| std.mem.writeInt(u32, buf[i * 4 ..][0..4], x, .little);
    try std.testing.expectEqual(@as(u32, 11), std.mem.readInt(u32, buf[16..20], .little));
    const g: picture.Grid = .{ .best_h = 462, .best_w = 644, .n_vit_h = 33, .n_vit_w = 46, .n_llm_h = 11, .n_llm_w = 16 };
    try std.testing.expectEqual(@as(usize, 189), g.spanTokens());
}

test "vision DP2 boot confirms the same tower or declines missing shards, disabled peers and mismatches" {
    const t = std.testing;
    const gpa = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", gpa);
    defer gpa.free(dir);
    try tmp.dir.createDirPath(t.io, "vision");
    try tmp.dir.writeFile(t.io, .{ .sub_path = "vision/" ++ fmha.cubin_file, .data = "mock" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors.index.json", .data =
        \\{"weight_map":{"vision.blocks.0.norm1.weight":"absent.safetensors"}}
    });
    var pair: [2]std.c.fd_t = undefined;
    if (std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &pair) != 0) return error.SocketPair;
    var leader: Link = .{ .fd = pair[0] };
    defer leader.close();
    var follower: Link = .{ .fd = pair[1] };
    defer follower.close();
    var m: model.Model = undefined;
    m.io = t.io;
    m.rank = 1;
    m.world = 2;
    m.cfg.vision = true;
    m.fan = .{ .links = .{ follower, null, null } };
    var layers = [_]@import("weights.zig").Layer{.{ .idx = 0, .ratio = 1, .gate_b_vl = 1 }};
    m.w.layers = &layers;
    var ctx: cuda.Context = undefined;
    var driver: cuda.Driver = undefined;
    ctx.d = &driver;
    m.ctx = &ctx;
    m.stream = .{ .d = &driver, .handle = null };
    m.ch.blas_ws = 0;
    const Probe = struct {
        peer: Link,
        digest: [32]u8 = @splat(1),
        result: anyerror!bool = undefined,

        fn ask(p: *@This()) void {
            p.result = negotiate(p.peer, p.digest);
        }
    };
    var p: Probe = .{ .peer = leader };
    for (0..4) |i| {
        {
            const worker = try std.Thread.spawn(.{}, Probe.ask, .{&p});
            defer worker.join();
            errdefer _ = std.c.shutdown(follower.fd, std.c.SHUT.RDWR);
            var buf: Hello = undefined;
            const frame = try follower.recvWithin(&buf, 5 * std.time.ns_per_s);
            try t.expectEqual(hello_tag, frame[0]);
            if (i < 2) {
                try t.expect(try Vision.answerAt(gpa, &m, frame, i == 1, dir, dir) == null);
            } else {
                const id: [32]u8 = if (i == 2) @splat(2) else p.digest;
                try t.expectEqual(i == 3, try replyToHello(follower, frame, id));
            }
        }
        try t.expectEqual(i == 3, try p.result);
    }
}
