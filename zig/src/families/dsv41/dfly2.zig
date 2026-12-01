//! DFly2-B6 target handoff and TP2 draft pass.
const std = @import("std");
const cuda = @import("cuda");
const C = @import("config.zig").DFlyConfig;
const draft = @import("draft.zig");
const prompt = @import("prompt.zig");
const round = @import("round.zig");

pub const block = C.block_size;
pub const steps_max = block - 1;
const picks = C.index_topk;
const hidden = 5120;
const idx_bytes = picks * @sizeOf(i64);
const h_bytes = hidden * 2;
pub const snapshot_bytes = h_bytes + C.layers.len * idx_bytes;

pub fn layerIndex(layer: usize) ?usize {
    for (C.layers, 0..) |l, i| if (l == layer) return i;
    return null;
}

pub fn capture(e: *const prompt.Engine, src: u64, dst: u64, kk: usize, rows: usize) !void {
    if (kk > picks) return error.BadDFlyIndices;
    if (kk < picks) try prompt.fill(e, dst, 0xff, rows * idx_bytes);
    if (kk != 0) try e.ops.copyRows(e.s, src, kk * 8, dst, idx_bytes, kk * 8, rows);
}

pub fn copy(e: *const prompt.Engine, dst: u64, src: u64, bytes: usize) !void {
    try e.d.check(e.d.api.cuMemcpyDtoDAsync_v2(dst, src, bytes, e.s.handle), "cuMemcpyDtoDAsync");
}

const Window = struct {
    first: i64 = -1,
    count: usize = 0,
    row: usize = 0,
    saved: bool = false,

    fn offset(w: Window, anchor: i64) ?usize {
        if (anchor <= w.first or w.count == 0) return null;
        const i: usize = @intCast(anchor - w.first - 1);
        return if (i < w.count) i else null;
    }
};

pub const Target = struct {
    // A slot's snapshot is one contiguous hidden row followed by its three pick lists.
    // Suffix fill (TF_DS_FILL_LANES) may extend a verified linear window beyond `block` up to `round.max_rows`.
    pub const max_window: usize = round.max_rows;
    data: u64,
    slots: usize,
    previous: u64,
    windows: [draft.max_streams]Window = @splat(.{}),
    pos: [draft.max_streams]i64 = @splat(-1),
    base: [draft.max_streams]usize = @splat(0),

    pub fn init(e: *const prompt.Engine, arena: *prompt.Arena, slots: usize) !Target {
        const data = try arena.take(slots * snapshot_bytes);
        try prompt.fill(e, data, 0, slots * snapshot_bytes);
        return .{ .data = data, .slots = slots, .previous = try arena.take(slots * max_window * snapshot_bytes) };
    }

    pub fn hiddenRow(t: *const Target, slot: usize) u64 {
        return t.data + slot * snapshot_bytes;
    }

    pub fn indices(t: *const Target, slot: usize) u64 {
        return t.hiddenRow(slot) + h_bytes;
    }

    pub fn bind(t: *Target, slot: usize, base: usize) void {
        t.windows[slot] = .{};
        t.pos[slot] = -1;
        t.base[slot] = base;
    }

    fn copyRow(e: *const prompt.Engine, rd: *const round.Round, dst: u64, row: usize) !void {
        try copy(e, dst, rd.xc + row * h_bytes, h_bytes);
        for (rd.dfly_cidx, 0..) |src, j| try copy(e, dst + h_bytes + j * idx_bytes, src + row * idx_bytes, idx_bytes);
    }

    /// A scheduler may verify a different batch before asking for a pass. Only
    /// unconsumed windows need saving when their round scratch is about to be reused.
    pub fn beforeVerify(t: *Target, e: *const prompt.Engine, rd: *const round.Round, replacing: []const i64) !void {
        for (&t.windows, 0..) |*w, s| {
            if (w.count == 0 or w.saved or std.mem.indexOfScalar(i64, replacing, @intCast(s)) != null) continue;
            for (0..w.count) |i| try copyRow(e, rd, t.previous + (s * max_window + i) * snapshot_bytes, w.row + i);
            w.saved = true;
        }
    }

    pub fn verified(t: *Target, rows: round.Rows, drafting: []const bool) !void {
        const wins = rows.windows orelse return error.BadRound;
        const slots = rows.slots orelse return error.BadRound;
        const bases = rows.bases orelse return error.BadRound;
        if (wins.len != drafting.len or slots.len != rows.pos.len or bases.len != rows.pos.len) return error.BadRound;
        var seen: [draft.max_streams]bool = @splat(false);
        for (wins, drafting) |w, active| {
            if (w.n == 0 or w.n > max_window or w.row > slots.len or w.n > slots.len - w.row) return error.BadDFlyWindow;
            const slot = std.math.cast(usize, slots[w.row]) orelse return error.BadSlot;
            if (slot >= t.slots or seen[slot] or bases[w.row] < 0 or rows.pos[w.row] < 0) return error.BadDFlyWindow;
            for (w.row..w.row + w.n, 0..) |r, i| {
                if (slots[r] != slots[w.row] or bases[r] != bases[w.row] or rows.pos[r] != rows.pos[w.row] + @as(i64, @intCast(i))) return error.BadDFlyWindow;
            }
            seen[slot] = true;
            t.bind(slot, @intCast(bases[w.row]));
            if (active) t.windows[slot] = .{ .row = w.row, .count = w.n, .first = rows.pos[w.row] };
        }
    }

    pub fn resolve(t: *Target, e: *const prompt.Engine, rd: *const round.Round, s: usize, anchor: i64) !void {
        if (s >= t.slots or anchor <= 0) return error.MissingDFlyAnchor;
        const w = t.windows[s];
        if (w.offset(anchor)) |i| {
            if (w.saved) try copy(e, t.hiddenRow(s), t.previous + (s * max_window + i) * snapshot_bytes, snapshot_bytes) else try copyRow(e, rd, t.hiddenRow(s), w.row + i);
            t.pos[s] = anchor - 1;
            t.windows[s] = .{};
        }
        if (t.pos[s] != anchor - 1) return error.MissingDFlyAnchor;
    }
};

test "every acceptance length resolves the target row that predicted the anchor" {
    for (1..block + 1) |n| {
        const w: Window = .{ .first = 4093, .count = n, .row = 7 };
        try std.testing.expect(w.offset(4093) == null);
        for (0..n) |i| try std.testing.expectEqual(i, w.offset(4094 + @as(i64, @intCast(i))).?);
        try std.testing.expect(w.offset(4094 + @as(i64, @intCast(n))) == null);
    }
    try std.testing.expectEqual(22 * 1024, snapshot_bytes);
    try std.testing.expect(draft.max_rows >= draft.max_streams * block);
}

test "verify keys include both stream and absolute position across partial acceptance" {
    var t: Target = .{ .slots = 4, .data = 0, .previous = 0 };
    const wins = [_]round.Window{ .{ .row = 0, .n = 3, .seq = &.{} }, .{ .row = 3, .n = 1, .seq = &.{} } };
    var rows: round.Rows = .{ .ids = &.{ 10, 11, 12, 13 }, .pos = &.{ 127, 128, 129, 127 }, .slots = &.{ 2, 2, 2, 1 }, .bases = &.{ 0, 0, 0, 4096 }, .windows = &wins };
    try t.verified(rows, &.{ true, true });
    try std.testing.expectEqual(@as(?usize, 1), t.windows[2].offset(129));
    try std.testing.expectEqual(@as(?usize, null), t.windows[1].offset(129));
    try std.testing.expectEqual(4096, t.base[1]);
    rows.pos = &.{ 127, 130, 129, 127 };
    try std.testing.expectError(error.BadDFlyWindow, t.verified(rows, &.{ true, true }));
    rows.pos = &.{ 127, 128, 129, 127 };
    rows.slots = &.{ 2, 1, 2, 1 };
    try std.testing.expectError(error.BadDFlyWindow, t.verified(rows, &.{ true, true }));
}

test "a deferred draft reads the accepted row after another batch reuses verify scratch" {
    const Host = struct {
        fn d2d(dst: u64, src: u64, len: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            @memcpy(@as([*]u8, @ptrFromInt(dst))[0..len], @as([*]const u8, @ptrFromInt(src))[0..len]);
            return cuda.abi.success;
        }
    };
    var driver: cuda.Driver = undefined;
    driver.api.cuMemcpyDtoDAsync_v2 = Host.d2d;
    var e: prompt.Engine = undefined;
    e.d = &driver;
    e.s = .{ .d = &driver, .handle = null };
    const a = std.testing.allocator;
    const mem = try a.alloc(u8, (1 + block + 3) * snapshot_bytes);
    defer a.free(mem);
    var t: Target = .{ .data = @intFromPtr(mem.ptr), .slots = 1, .previous = @intFromPtr(mem[snapshot_bytes..].ptr) };
    var rd: round.Round = undefined;
    const src = mem[(1 + block) * snapshot_bytes ..];
    rd.xc = @intFromPtr(src.ptr);
    for (&rd.dfly_cidx, 0..) |*buf, j| buf.* = @intFromPtr(src[3 * h_bytes + j * 3 * idx_bytes ..].ptr);
    for (0..3) |r| {
        @memset(src[r * h_bytes ..][0..h_bytes], @intCast(r + 1));
        for (0..3) |j| @memset(src[3 * h_bytes + (j * 3 + r) * idx_bytes ..][0..idx_bytes], @intCast(r + 8 * j));
    }
    const rows: round.Rows = .{ .ids = &.{ 5, 6, 7 }, .pos = &.{ 4094, 4095, 4096 }, .bases = &.{ 0, 0, 0 }, .slots = &.{ 0, 0, 0 }, .windows = &.{.{ .row = 0, .n = 3, .seq = &.{} }} };
    try t.verified(rows, &.{true});
    try t.beforeVerify(&e, &rd, &.{1});
    @memset(src, 0xff);
    try t.resolve(&e, &rd, 0, 4096);
    try std.testing.expect(std.mem.allEqual(u8, mem[0..h_bytes], 2));
    for (0..3) |j| try std.testing.expect(std.mem.allEqual(u8, mem[h_bytes + j * idx_bytes ..][0..idx_bytes], @intCast(1 + 8 * j)));
    try std.testing.expectError(error.MissingDFlyAnchor, t.resolve(&e, &rd, 0, 4097));
}

// Small layout operations between existing engine kernels. Kept separate from
// B1's attention and matrix kernels, whose exported ABI is shared with Track A.
const glue_ptx: [:0]const u8 =
    \\.version 7.0
    \\.target sm_75
    \\.address_size 64
    \\.visible .entry clip_picks(.param .u64 src, .param .u64 dst, .param .u64 positions) {
    \\ .reg .b64 %s,%d,%off,%v,%limit; .reg .b32 %i,%thread,%row,%j; .reg .pred %p;
    \\ ld.param.u64 %s,[src]; ld.param.u64 %d,[dst]; ld.param.u64 %limit,[positions];
    \\ mov.u32 %row,%ctaid.y; mul.wide.u32 %off,%row,48; add.u64 %limit,%limit,%off; ld.global.s64 %limit,[%limit];
    \\ mov.u32 %i,%ctaid.x; mov.u32 %thread,%tid.x; mad.lo.u32 %i,%i,256,%thread;
    \\ mad.lo.u32 %j,%row,2816,%i; mul.wide.u32 %off,%j,8; add.u64 %s,%s,%off; ld.global.s64 %v,[%s];
    \\ mad.lo.u32 %j,%row,512,%i; mul.wide.u32 %off,%j,8; add.u64 %d,%d,%off;
    \\ setp.ge.s64 %p,%v,%limit; @%p mov.s64 %v,-1; st.global.s64 [%d],%v; ret;
    \\ }
    \\ .visible .entry image_routes(.param .u64 flags, .param .u64 vl_ids, .param .u64 vl_weights,
    \\                              .param .u64 ids, .param .u64 weights, .param .u32 width) {
    \\ .reg .b64 %flags,%vi,%vw,%oi,%ow,%off,%flag; .reg .u32 %row,%lane,%w,%j,%v; .reg .pred %p;
    \\ ld.param.u64 %flags,[flags]; ld.param.u32 %w,[width]; mov.u32 %row,%ctaid.x; mov.u32 %lane,%tid.x;
    \\ setp.ge.u32 %p,%lane,%w; @%p ret; mul.wide.u32 %off,%row,8; add.u64 %flags,%flags,%off;
    \\ ld.global.u64 %flag,[%flags]; setp.eq.u64 %p,%flag,0; @%p ret;
    \\ ld.param.u64 %vi,[vl_ids]; ld.param.u64 %vw,[vl_weights]; ld.param.u64 %oi,[ids]; ld.param.u64 %ow,[weights];
    \\ mad.lo.u32 %j,%row,%w,%lane; mul.wide.u32 %off,%j,4; add.u64 %vi,%vi,%off; add.u64 %vw,%vw,%off;
    \\ mul.lo.u32 %j,%row,6; mad.lo.u32 %j,%j,%w,%lane; mul.wide.u32 %off,%j,4; add.u64 %oi,%oi,%off; add.u64 %ow,%ow,%off;
    \\ ld.global.u32 %v,[%vi]; st.global.u32 [%oi],%v; ld.global.u32 %v,[%vw]; st.global.u32 [%ow],%v; ret;
    \\ }
    \\.visible .entry choose_token(.param .u64 best, .param .u64 tokens, .param .u64 ids, .param .u64 probs, .param .u32 steps, .param .u32 streams) {
    \\ .reg .b64 %a,%b,%out,%off,%v; .reg .b32 %i,%n,%ia,%ib; .reg .f32 %x,%y; .reg .pred %p;
    \\ ld.param.u64 %a,[best]; ld.param.u64 %out,[tokens]; ld.param.u32 %n,[streams];
    \\ mov.u32 %i,%tid.x; setp.ge.u32 %p,%i,%n; @%p ret;
    \\ mul.wide.u32 %off,%i,16; add.u64 %a,%a,%off; mul.wide.u32 %off,%n,16; add.u64 %b,%a,%off;
    \\ ld.global.f32 %x,[%a]; ld.global.f32 %y,[%b]; ld.global.s32 %ia,[%a+4]; ld.global.s32 %ib,[%b+4];
    \\ setp.gt.f32 %p,%y,%x; selp.b32 %ia,%ib,%ia,%p; cvt.s64.s32 %v,%ia;
    \\ mul.wide.u32 %off,%i,8; add.u64 %out,%out,%off; st.global.s64 [%out],%v;
    \\ .reg .b64 %ids,%probs; .reg .u32 %stride,%at; .reg .f32 %l0,%l1,%delta,%den,%num;
    \\ ld.param.u64 %ids,[ids]; ld.param.u64 %probs,[probs]; ld.param.u32 %stride,[steps];
    \\ mul.lo.u32 %at,%i,%stride; mul.wide.u32 %off,%at,8; add.u64 %ids,%ids,%off; st.global.s64 [%ids],%v;
    \\ // exp(max - max(l0,l1)) / (1 + exp(-abs(l0-l1))) avoids rounding a large global LSE.
    \\ ld.global.f32 %l0,[%a+8]; ld.global.f32 %l1,[%b+8]; max.f32 %x,%x,%y;
    \\ max.f32 %y,%l0,%l1; sub.rn.f32 %num,%x,%y; mul.rn.f32 %num,%num,0f3FB8AA3B;
    \\ ex2.approx.f32 %num,%num; sub.rn.f32 %delta,%l0,%l1; abs.f32 %delta,%delta;
    \\ mul.rn.f32 %delta,%delta,0fBFB8AA3B; ex2.approx.f32 %den,%delta; add.rn.f32 %den,%den,0f3F800000;
    \\ div.rn.f32 %num,%num,%den; max.f32 %num,%num,0f358637BD; min.f32 %num,%num,0f3F7FFFEF;
    \\ mul.wide.u32 %off,%at,4; add.u64 %probs,%probs,%off; st.global.f32 [%probs],%num; ret;
    \\}
    \\.visible .entry gain(.param .u64 data, .param .u64 weight, .param .u32 stride) {
    \\ .reg .b64 %x,%w,%off; .reg .u32 %c,%r,%s,%i,%a,%b,%lsb; .reg .f32 %v,%g;
    \\ ld.param.u64 %x,[data]; ld.param.u64 %w,[weight]; ld.param.u32 %s,[stride];
    \\ mov.u32 %r,%ctaid.y; mov.u32 %c,%ctaid.x; mov.u32 %i,%tid.x; mad.lo.u32 %c,%c,256,%i;
    \\ mad.lo.u32 %i,%r,%s,%c; mul.wide.u32 %off,%i,2; add.u64 %x,%x,%off;
    \\ mul.wide.u32 %off,%c,2; add.u64 %w,%w,%off;
    \\ ld.global.u16 %a,[%x]; ld.global.u16 %b,[%w]; shl.b32 %a,%a,16; shl.b32 %b,%b,16;
    \\ mov.b32 %v,%a; mov.b32 %g,%b; mul.rn.f32 %v,%v,%g; mov.b32 %a,%v;
    \\ bfe.u32 %lsb,%a,16,1; add.u32 %a,%a,32767; add.u32 %a,%a,%lsb;
    \\ shr.u32 %a,%a,16; st.global.u16 [%x],%a; ret;
    \\}
;

comptime {
    std.debug.assert(snapshot_bytes == 2816 * 8 and block == 6 and picks == 512);
}

const mx = @import("mxfp4.zig");
const weights = @import("weights.zig");
const basic = @import("tri_basic.zig");
const norm = @import("tri_norm.zig");
const attn = @import("tri_attn.zig");
const hc = @import("tri_hc.zig");
const shard = @import("shard.zig");
const Engine = prompt.Engine;
const hd = 512;
const heads = 32;
const inter = 1152;
const splits = attn.attn_splits;

pub const Point = enum { fusion, layer, final_norm, correction, tokens };
pub const Probe = struct {
    ctx: *anyopaque,
    read: *const fn (*anyopaque, Point, usize, u64, usize) anyerror!void,
    fn check(probe: ?Probe, point: Point, index: usize, ptr: u64, bytes: usize) !void {
        if (probe) |p| try p.read(p.ctx, point, index, ptr, bytes);
    }
};

// Optional driver entry points stay out of the mandatory CUDA loader. Capture
// each IF body directly into its CUDA-owned graph (conditional graphs cannot be cloned).
pub const ConditionalGraph = struct {
    const abi = cuda.abi;
    const Node = abi.GraphNode;
    const Params = extern struct {
        kind: c_int = 13, // CU_GRAPH_NODE_TYPE_CONDITIONAL
        reserved0: [3]u32 = @splat(0),
        handle: u64,
        if_type: c_uint = 0,
        size: c_uint = 1,
        bodies: ?[*]abi.Graph = null,
        ctx: abi.Context,
        padding: [25]u64 = @splat(0),
        reserved2: u64 = 0,
    };
    comptime {
        std.debug.assert(@sizeOf(Params) == 256 and @offsetOf(Params, "ctx") == 40);
    }
    create: *const fn (*u64, abi.Graph, abi.Context, c_uint, c_uint) callconv(.c) abi.Result,
    add: *const fn (*Node, abi.Graph, [*]const Node, ?*anyopaque, usize, *Params) callconv(.c) abi.Result,
    begin: *const fn (abi.Stream, abi.Graph, ?[*]const Node, ?*anyopaque, usize, abi.CaptureMode) callconv(.c) abi.Result,
    info: *const fn (abi.Stream, *abi.CaptureStatus, ?*u64, ?*abi.Graph, *[*]const Node, *usize) callconv(.c) abi.Result,
    ctx: abi.Context,

    pub fn detect(ctx: *const cuda.Context) !?ConditionalGraph {
        var lib = ctx.d.lib;
        var api: ConditionalGraph = .{ .ctx = ctx.handle, .create = undefined, .add = undefined, .begin = undefined, .info = undefined };
        inline for (.{ "create", "add", "begin", "info" }, .{ "cuGraphConditionalHandleCreate", "cuGraphAddNode_v2", "cuStreamBeginCaptureToGraph", "cuStreamGetCaptureInfo_v2" }) |field, symbol| {
            @field(api, field) = lib.lookup(@TypeOf(@field(api, field)), symbol) orelse return null;
        }
        var graph = try cuda.graph.Graph.init(ctx.d);
        defer graph.deinit();
        var h: u64 = undefined;
        const rc = api.create(&h, graph.handle, ctx.handle, 0, 1);
        if (rc == 801) return null; // CUDA_ERROR_NOT_SUPPORTED on this device
        try ctx.d.check(rc, "cuGraphConditionalHandleCreate");
        return api;
    }

    fn instantiate(api: ConditionalGraph, s: cuda.Stream, steps: usize, comptime emit: anytype, args: anytype) !cuda.graph.Exec {
        var root = try cuda.graph.Graph.init(s.d);
        defer root.deinit();
        var body = root.handle;
        for (0..steps) |k| {
            // Nest the next IF under this step. Its decision always executes
            // before the IF is reached, including on a replay after a short pass.
            const more = k + 1 < steps;
            var next: u64 = 0;
            if (more) try s.d.check(api.create(&next, body, api.ctx, 0, 0), "cuGraphConditionalHandleCreate");
            var tail: Node = null;
            try s.d.check(api.begin(s.handle, body, null, null, 0, .thread_local), "cuStreamBeginCaptureToGraph");
            {
                errdefer _ = cuda.graph.endCapture(s) catch {};
                try @call(.auto, emit, args ++ .{ k, next });
                if (more) {
                    // The decision kernel is the joined stream's sole frontier.
                    var deps: [*]const Node = undefined;
                    var count: usize = 0;
                    var status: abi.CaptureStatus = .none;
                    try s.d.check(api.info(s.handle, &status, null, null, &deps, &count), "cuStreamGetCaptureInfo");
                    if (count != 1) return error.InvalidDFlyGraph;
                    tail = deps[0];
                }
            }
            _ = try cuda.graph.endCapture(s); // root owns all captured nodes
            if (more) {
                var p: Params = .{ .handle = next, .ctx = api.ctx };
                var node: Node = null;
                try s.d.check(api.add(&node, body, &.{tail}, null, 1, &p), "cuGraphAddNode(IF)");
                body = p.bodies.?[0];
            }
        }
        return root.instantiate();
    }
};

const PassMode = enum { whole, segmented, conditional, jacobi, parallel };

const DFlyPassGraphs = struct {
    const Key = struct {
        streams: u32,
        steps: u32,
        segment: u8,
        shard_mode: u8,
        threshold_bits: u64 = 0,

        fn forPass(n: usize, steps: usize, slot: ?usize, shard_mode: u8, prebatch: bool) Key {
            // Whole-pass readback and W_h prebatch depend on requested depth.
            // A segmented step always writes one column, independent of depth.
            const depth = if (slot == null or (slot.? == 0 and prebatch)) steps else 0;
            return .{ .streams = @intCast(n), .steps = @intCast(depth), .segment = @intCast(slot orelse block), .shard_mode = shard_mode };
        }

        fn forJacobi(slot: usize, m: usize, want_topk: bool, shard_mode: u8) Key {
            return .{
                .streams = 1,
                .steps = @intCast(m),
                .segment = @intCast(16 + slot * 2 + @intFromBool(want_topk)),
                .shard_mode = shard_mode,
            };
        }

        fn forParallel(n: usize, steps: usize, shard_mode: u8) Key {
            return .{
                .streams = @intCast(n),
                .steps = @intCast(steps),
                .segment = 32,
                .shard_mode = shard_mode,
            };
        }
    };
    const Use = enum { hit, miss };
    gpa: std.mem.Allocator,
    map: std.AutoHashMapUnmanaged(Key, cuda.graph.Exec) = .empty,

    fn deinit(g: *DFlyPassGraphs) void {
        var it = g.map.valueIterator();
        while (it.next()) |exec| exec.deinit();
        g.map.deinit(g.gpa);
    }

    fn run(g: *DFlyPassGraphs, stream: cuda.Stream, key: Key, comptime emit: anytype, args: anytype) !Use {
        if (g.map.getPtr(key)) |exec| {
            try exec.launchOn(stream);
            return .hit;
        }
        try g.map.ensureUnusedCapacity(g.gpa, 1);
        try cuda.graph.beginCapture(stream, .thread_local);
        @call(.auto, emit, args) catch |err| {
            if (cuda.graph.endCapture(stream)) |captured| {
                var graph = captured;
                graph.deinit();
            } else |_| {}
            return err;
        };
        var graph = try cuda.graph.endCapture(stream);
        defer graph.deinit();
        var exec = try graph.instantiate();
        errdefer exec.deinit();
        try exec.launchOn(stream);
        g.map.putAssumeCapacity(key, exec);
        return .miss;
    }
};

// External record nodes emit fresh timestamps on every CUDA graph launch.
// Normal records suffice for eager work and the event before the first launch.
const Profile = struct {
    const Fixed = enum(usize) { total_start, backbone_start, backbone_end, seed_end, readback_end };
    const Phase = enum(usize) { correction, head, end };
    const fixed_count = std.enums.values(Fixed).len;
    const phase_count = std.enums.values(Phase).len;
    const Record = *const fn (cuda.abi.Event, cuda.abi.Stream, c_uint) callconv(.c) cuda.abi.Result;
    record_external: Record,
    events: [fixed_count + steps_max * phase_count]cuda.Event,
    rounds: u64 = 0,
    window: struct {
        backbone_ms: f64 = 0,
        correction_ms: f64 = 0,
        head_ms: f64 = 0,
        total_ms: f64 = 0,
        hits: usize = 0,
        misses: usize = 0,
        exits: usize = 0,
        steps: usize = 0,
        phase_rounds: usize = 0,
        jacobi_hits: usize = 0,
        jacobi_skips: usize = 0,
    } = .{},

    fn init(d: *const cuda.Driver) !Profile {
        var lib = d.lib;
        var p: Profile = .{ .record_external = lib.lookup(Record, "cuEventRecordWithFlags") orelse return error.MissingSymbol, .events = undefined };
        var count: usize = 0;
        errdefer for (p.events[0..count]) |*ev| ev.deinit();
        for (&p.events) |*ev| {
            ev.* = try cuda.Event.init(d, true);
            count += 1;
        }
        return p;
    }

    fn deinit(p: *Profile) void {
        for (&p.events) |*ev| ev.deinit();
    }

    fn fixed(p: *const Profile, point: Fixed) cuda.Event {
        return p.events[@backingInt(point)];
    }

    fn stepEvent(p: *const Profile, slot: usize, phase: Phase) cuda.Event {
        return p.events[fixed_count + (slot - 1) * phase_count + @backingInt(phase)];
    }

    fn mark(p: *const Profile, s: cuda.Stream, ev: cuda.Event, capturing: bool) !void {
        if (!capturing) return ev.record(s);
        try s.d.check(p.record_external(ev.handle, s.handle, 1), "cuEventRecordWithFlags(EXTERNAL)");
    }

    fn graph(p: *Profile, use: DFlyPassGraphs.Use) void {
        switch (use) {
            .hit => p.window.hits += 1,
            .miss => p.window.misses += 1,
        }
    }

    fn finish(p: *Profile, ran: usize, requested: usize, mode: PassMode) !void {
        const mask: u8 = if (ran > 0) (@as(u8, 1) << @intCast(ran)) - 1 else 0;
        try p.finishDetailed(ran, ran, requested, mode, mask, ran, 0, 0);
    }

    fn finishJacobi(p: *Profile, ran_steps: usize, produced: usize, requested: usize, ran_mask: u8, last_slot: usize, jacobi_hits: usize, jacobi_skips: usize) !void {
        try p.finishDetailed(ran_steps, produced, requested, .jacobi, ran_mask, last_slot, jacobi_hits, jacobi_skips);
    }

    fn finishDetailed(p: *Profile, ran_steps: usize, produced: usize, requested: usize, mode: PassMode, ran_mask: u8, last_slot: usize, jacobi_hits: usize, jacobi_skips: usize) !void {
        // The caller has already synchronized for the token readback. The total
        // includes gaps between launches. Stage sums cover only the recorded work.
        const elapsed = cuda.Event.elapsedMs;
        const w = &p.window;
        if (mode != .conditional) {
            w.phase_rounds += 1;
            w.backbone_ms += try elapsed(p.fixed(.backbone_start), p.fixed(.backbone_end));
            w.correction_ms += try elapsed(p.fixed(.backbone_end), p.fixed(.seed_end));
            for (1..steps_max + 1) |slot| {
                if ((ran_mask & (@as(u8, 1) << @intCast(slot - 1))) == 0) continue;
                w.correction_ms += try elapsed(p.stepEvent(slot, .correction), p.stepEvent(slot, .head));
                w.head_ms += try elapsed(p.stepEvent(slot, .head), p.stepEvent(slot, .end));
            }
        }
        const end = if (mode == .segmented or mode == .jacobi) p.stepEvent(last_slot, .end) else p.fixed(.readback_end);
        w.total_ms += try elapsed(p.fixed(.total_start), end);
        w.steps += ran_steps;
        w.exits += @intFromBool(produced < requested);
        w.jacobi_hits += jacobi_hits;
        w.jacobi_skips += jacobi_skips;
        p.rounds += 1;
        if (p.rounds % 50 == 0) {
            const phase_n: f64 = if (w.phase_rounds > 0) @floatFromInt(w.phase_rounds) else std.math.nan(f64);
            std.log.info("dfly2 profile rounds={d} window=50 backbone_ms={d:.3} correction_steps_ms={d:.3} lm_head_top1_gather_ms={d:.3} total_draft_ms={d:.3} graph_hits={d} graph_misses={d} early_exits={d} avg_steps_run={d:.2} jacobi_hits={d} jacobi_skips={d} phase_rounds={d}", .{
                p.rounds, w.backbone_ms / phase_n, w.correction_ms / phase_n, w.head_ms / phase_n, w.total_ms / 50, w.hits, w.misses, w.exits, @as(f64, @floatFromInt(w.steps)) / 50, w.jacobi_hits, w.jacobi_skips, w.phase_rounds,
            });
            w.* = .{};
        }
    }
};

const Projection = enum(usize) {
    gate,
    up,
    block_gate,

    fn width(p: Projection) usize {
        return switch (p) {
            .gate, .up => 2560,
            .block_gate => heads,
        };
    }

    fn matrix(p: Projection, w: *const weights.DFlyWeights) weights.DenseWeight {
        return switch (p) {
            .gate => w.gate_proj,
            .up => w.up_proj,
            .block_gate => .{ .bf16 = w.block_gate },
        };
    }
};
const split_projections = std.enums.values(Projection);
const Blas = @import("cublas.zig").Blas;
const Side = struct {
    sync: @import("tfq3.zig").Side,
    blas: Blas,
};

// Q/K use the joined checkpoint rows in both modes. Save an accumulator per
// warp lane, before the reduction in the full-width W8 kernel.
const QkvPrebatch = struct {
    kernel: cuda.Function,
    q_lanes: u64, // [steps,n,1280,32]
    kv_lanes: u64, // [steps+1,n,hd,32]

    fn project(qk: QkvPrebatch, s: cuda.Stream, x: u64, weight: weights.DenseWeight, lanes: u64, out: u64, rows: usize, width: usize) !void {
        const w = weight.w8a16;
        try mx.run(qk.kernel, s, width / 4, (rows + 3) / 4, 128, 0, .{ x, w.qweight, w.scale, lanes, out, @as(i32, @intCast(rows)), @as(i32, @intCast(width)), @as(i32, @intCast(w.group_size)) });
    }
};

pub const GroupedMoe = enum(u8) {
    off,
    on,
    auto,

    pub fn parse(value: ?[]const u8) !GroupedMoe {
        const v = value orelse return .auto;
        if (std.mem.eql(u8, v, "auto")) return .auto;
        if (std.mem.eql(u8, v, "0")) return .off;
        if (std.mem.eql(u8, v, "1")) return .on;
        return error.BadDFlySetting;
    }

    pub fn enabled(mode: GroupedMoe, rows: usize) bool {
        return switch (mode) {
            .auto => rows >= 12,
            .off => false,
            .on => true,
        };
    }
};

pub const EarlyExit = struct {
    pub const Mode = enum { max, mean, expected };

    mode: Mode = .expected,
    solo_p: f64 = 0,
    batch_p: f64 = 0,

    pub fn init(mode: ?[]const u8, solo_p: f64, batch_p: f64) !EarlyExit {
        for ([2]f64{ solo_p, batch_p }) |p| if (!(p >= 0 and p <= 1)) return error.BadDFlySetting;
        return .{
            .mode = std.meta.stringToEnum(Mode, mode orelse "expected") orelse return error.BadDFlySetting,
            .solo_p = solo_p,
            .batch_p = batch_p,
        };
    }

    pub fn enabled(exit: EarlyExit) bool {
        return exit.solo_p > 0 or exit.batch_p > 0;
    }

    pub fn threshold(exit: EarlyExit, streams: usize) f64 {
        return if (streams == 1) exit.solo_p else exit.batch_p;
    }

    // Least binary64 sum for which the host's rounded (sum / n) >= p.
    // Multiplying p by n alone can put an exact boundary one ULP off.
    fn cutoff(exit: EarlyExit, n: usize) u64 {
        const p = exit.threshold(n);
        if (exit.mode == .max or n == 1) return @bitCast(p);
        const rows: f64 = @floatFromInt(n);
        var bits: u64 = @bitCast(p * rows);
        while (@as(f64, @bitCast(bits)) / rows < p) bits += 1;
        while (bits > 0 and @as(f64, @bitCast(bits - 1)) / rows >= p) bits -= 1;
        return bits;
    }

    pub fn digest(exit: EarlyExit, seed: u64) u64 {
        var h = std.hash.Wyhash.init(seed);
        h.update(@tagName(exit.mode));
        h.update(std.mem.asBytes(&exit.solo_p));
        h.update(std.mem.asBytes(&exit.batch_p));
        return h.final();
    }
};

pub fn parseJacobi(value: ?[]const u8) !u8 {
    const k = std.fmt.parseInt(u8, value orelse "0", 10) catch return error.BadDFlySetting;
    return switch (k) {
        0, 1, 2, 3, 4 => k,
        else => error.BadDFlySetting,
    };
}

const jacobi_max = 4;
const JacobiScore = extern struct { score: f32, id: i32, unused: [2]u32 };

// The two local lists are descending by score, then ascending by global ID.
// Read the same rank-ordered gather on both ranks before choosing a branch.
fn mergeGuesses(dst: []i64, lists: []align(1) const JacobiScore) usize {
    var at = [2]usize{ 0, dst.len };
    for (dst, 0..) |*guess, i| {
        const a = lists[at[0]];
        const b = lists[at[1]];
        const rank: usize = @intFromBool(a.id < 0 or (b.id >= 0 and
            (b.score > a.score or (b.score == a.score and b.id < a.id))));
        const id = lists[at[rank]].id;
        if (id < 0) return i;
        guess.* = id;
        at[rank] += 1;
    }
    return dst.len;
}

const JacobiCursor = struct {
    slot: usize = 1,
    prev: i64,
    guesses: [jacobi_max]i64 = undefined,
    num_guesses: usize = 0,

    fn inputs(c: JacobiCursor, steps: usize, ids: *[1 + jacobi_max]i64) usize {
        ids[0] = c.prev;
        if (c.slot == steps) return 1;
        if (c.num_guesses == 0) {
            ids[1] = c.prev;
            return 2;
        }
        @memcpy(ids[1..][0..c.num_guesses], c.guesses[0..c.num_guesses]);
        return c.num_guesses + 1;
    }

    fn winner(predecessors: []const i64, exact: i64) ?usize {
        return 1 + (std.mem.indexOfScalar(i64, predecessors[1..], exact) orelse return null);
    }
};

const Jacobi = struct {
    k: u8,
    gated: cuda.Function,
    half: cuda.Function,
    topk: cuda.Function,
    prebatch: cuda.Function,
    partials: [2]u64,
    gate: u64,
    shortlist: u64,
    gathered: u64,
    host_prev: cuda.HostBuffer,

    const host_offset = 64; // aligned, after at most five IDs (40B) and five probabilities (20B)
};

pub const Drafter = struct {
    cfg: C,
    w: weights.DFlyWeights,
    k: mx.Kernels,
    fast_head: ?@import("dfly2_head.zig").Head = null,
    glue: cuda.Module,
    gain: cuda.Function,
    ones: u64,
    side: ?Side = null,
    clip: cuda.Function,
    choose: cuda.Function,
    conditional: ?ConditionalGraph = null,
    decision: ?cuda.Function = null,
    survival: u64,
    step_overlap: bool = true,
    step_input: ?cuda.Function = null,
    fuse_step: bool = false,
    skip_hc_attn: bool = false,
    parallel_1pass: bool = false,
    parallel_input: ?cuda.Function = null,
    parallel_epilogue: ?cuda.Function = null,
    jacobi: ?Jacobi = null,
    solo_math: bool = false, // active only while emitting a speculative group
    max_steps_x4: usize = steps_max,
    qkv_prebatch: ?QkvPrebatch,
    target: Target,
    // Scratch independent of prompt/verify results. Large temporary linears and
    // mHC buffers borrow the idle chunk; rd.xc and rd.dfly_cidx remain live.
    embedding: u64,
    inputs: u64,
    pred: u64,
    act: u64,
    moe_work: u64,
    moe_partial: u64,
    gate: u64,
    up: u64,
    shared_act: u64,
    normalized_h: u64,
    slot_norm: ?cuda.Function = null,
    pre_h: [split_projections.len]u64,
    keys: u64,
    cache: u64,
    gate_logits: u64,
    parts: attn.Parts,
    logits: u64,
    best: u64,
    gathered: u64,
    result: u64,
    step_result: u64, // device alias of the pinned host readback for segmented graphs
    positions: u64,
    prev: u64,
    alive: u64,
    row_ids: u64,
    indices: u64,
    normalized_idx: u64,
    fc: u64,
    fs: u64,
    host_inputs: cuda.HostBuffer,
    host_result: cuda.HostBuffer,
    snapshots: u64,
    vl_logits: u64,
    vl_ids: u64,
    vl_weights: u64,
    image_routes: cuda.Function,
    graphs: DFlyPassGraphs,
    profile: ?Profile = null,
    use_graphs: bool = true,
    grouped_moe: GroupedMoe = .auto,
    slots: usize,
    drafts: [draft.max_streams][steps_max]i64 = undefined,
    confs: [draft.max_streams][steps_max]f32 = undefined,
    early_exit: EarlyExit = .{},
    counts: [draft.max_streams]usize = undefined,
    calibration_log: ?CalibrationLog = null,
    frame_dumper: ?FrameDumper = null,
    raw_probs: [draft.max_streams][steps_max]f32 = undefined,
    confidence: bool = true,
    conf_a: f64 = 1,
    conf_b: f64 = 0,
    probe: ?Probe = null,

    pub fn init(gpa: std.mem.Allocator, e: *const Engine, a: *prompt.Arena, cfg: C, w: weights.DFlyWeights, slots: usize, early_exit: EarlyExit, jacobi_k: u8, fuse_step: bool, parallel_1pass: bool, moe_image: []const u8, attn_image: []const u8, w8_image: ?[]const u8) !Drafter {
        if (parallel_1pass and slots * steps_max > 32) return error.BadDraftPass;
        var k = try mx.Kernels.load(e.d, moe_image, attn_image, w8_image);
        errdefer k.unload();
        var log: [2048]u8 = undefined;
        var glue = cuda.Module.loadPtx(e.d, glue_ptx, &log) catch |err| {
            std.log.err("DFly2 layout kernels: {s}", .{std.mem.sliceTo(&log, 0)});
            return err;
        };
        errdefer glue.unload();
        const r = slots * block;
        var host_rows: [draft.max_streams * block]i64 = undefined;
        for (host_rows[0..r], 0..) |*id, i| id.* = @intCast(i);
        const row_ids = try a.take(r * 8);
        try prompt.upload(e, row_ids, &host_rows, r * 8);
        const ones = try a.take(h_bytes);
        const unit: [hidden]u16 = @splat(0x3f80);
        try prompt.upload(e, ones, &unit, h_bytes);
        const jm: usize = @as(usize, jacobi_k) + 1;
        const m = @max(@max(slots, jm), if (parallel_1pass) slots * steps_max else 0);
        const gate_bytes = @max(inter * r * 2, 2560 * m * @as(usize, if (w.prebatch) 4 else 2));
        var pre_h: [split_projections.len]u64 = @splat(0);
        if (w.prebatch) {
            for (split_projections) |p| pre_h[@backingInt(p)] = try a.take(steps_max * slots * p.width() * 4);
        }
        var host_inputs = try cuda.HostBuffer.alloc(e.d, @typeInfo(Coord).@"enum".field_names.len * r * 8);
        errdefer host_inputs.free();
        @memset(host_inputs.bytes, 0);
        const mapped = early_exit.enabled() or jacobi_k != 0;
        const result_bytes = @max(slots * steps_max * 12 + (slots + 1) * 4, if (jacobi_k > 0) @as(usize, Jacobi.host_offset + jacobi_max * 2 * @sizeOf(JacobiScore)) else @as(usize, 0));
        var host_result = if (mapped) try cuda.HostBuffer.allocMapped(e.d, result_bytes) else try cuda.HostBuffer.alloc(e.d, slots * steps_max * 12);
        errdefer host_result.free();
        var jacobi_prev = if (jacobi_k != 0) try cuda.HostBuffer.alloc(e.d, (1 + jacobi_max) * 8) else null;
        errdefer if (jacobi_prev) |*b| b.free();
        return .{
            .cfg = cfg,
            .w = w,
            .step_input = if (fuse_step or jacobi_k != 0) try k.attention.function("tf_dfly_step_input_kernel") else null,
            .fuse_step = fuse_step,
            .parallel_1pass = parallel_1pass,
            .parallel_input = if (parallel_1pass) try k.attention.function("tf_dfly_parallel_input_kernel") else null,
            .parallel_epilogue = if (parallel_1pass) try k.attention.function("tf_dfly_parallel_epilogue_kernel") else null,
            .jacobi = if (jacobi_k != 0) .{
                .k = jacobi_k,
                .gated = try k.attention.function("tf_dfly_jacobi_gated_kernel"),
                .half = try k.attention.function("tf_dfly_jacobi_w8_half_kernel"),
                .topk = try k.attention.function("tf_dfly_jacobi_topk_kernel"),
                .prebatch = try k.attention.function("tf_dfly_jacobi_prebatch_kernel"),
                .partials = if (w.prebatch) .{ try a.take(jm * 2560 * 4), try a.take(jm * 2560 * 4) } else .{ 0, 0 },
                .gate = if (w.prebatch) try a.take(jm * heads * 4) else 0,
                .shortlist = try a.take(jacobi_max * 16),
                .gathered = try a.take(2 * jacobi_max * 16),
                .host_prev = jacobi_prev.?,
            } else null,
            .k = k,
            .glue = glue,
            .gain = try glue.function("gain"),
            .ones = ones,
            .clip = try glue.function("clip_picks"),
            .choose = try glue.function("choose_token"),
            .slot_norm = blk: {
                var handle: cuda.abi.Function = null;
                const rc = e.d.api.cuModuleGetFunction(&handle, k.attention.handle, "tf_dfly_dflash_slot_norm_kernel");
                if (rc == cuda.abi.error_not_found) break :blk null;
                try e.d.check(rc, "tf_dfly_dflash_slot_norm_kernel");
                break :blk .{ .d = e.d, .handle = handle };
            },
            .qkv_prebatch = if (w.prebatch and w.attention.q_in == .w8a16 and w.attention.kv_in == .w8a16) .{
                .kernel = try k.attention.function("tf_dfly_correction_w8_half_kernel"),
                .q_lanes = try a.take(steps_max * slots * 1280 * 32 * 4),
                .kv_lanes = try a.take(r * hd * 32 * 4),
            } else null,
            .target = try Target.init(e, a, slots),
            .slots = slots,
            .embedding = try a.take(r * h_bytes),
            .inputs = try a.take(m * 2 * h_bytes),
            .pred = try a.take(r * h_bytes),
            .gate = try a.take(gate_bytes),
            .up = try a.take(gate_bytes),
            .shared_act = try a.take(r * inter * 2),
            .normalized_h = if (w.prebatch) try a.take(r * h_bytes) else 0,
            .act = try a.take(@max(r * cfg.draft_top_k * inter, 2560 * m) * 2),
            .moe_work = try a.take(r * cfg.draft_top_k * 8),
            .moe_partial = try a.take(r * cfg.draft_top_k * hidden * 4),
            .pre_h = pre_h,
            .keys = try a.take(r * hd * 2),
            .cache = try a.take(slots * block * hd * 2),
            .gate_logits = try a.take(m * heads * 2),
            .parts = .{ .pm = try a.take(r * heads * splits * 4), .pl = try a.take(r * heads * splits * 4), .po = try a.take(r * heads * splits * hd * 4) },
            .logits = try a.take(@max(m, if (e.w.head.plain != 0) @min(e.plain_rows, e.round_rows) else 0) * e.w.head.n * 4),
            .best = try a.take(m * 16),
            .gathered = try a.take(m * 2 * 16),
            .survival = if (early_exit.enabled()) try a.take(slots * 8) else 0,
            .result = try a.take(slots * steps_max * 12),
            .positions = try a.take(host_inputs.bytes.len),
            .host_inputs = host_inputs,
            .host_result = host_result,
            .step_result = if (mapped) try host_result.device() else 0,
            .early_exit = early_exit,
            .graphs = .{ .gpa = gpa },
            .snapshots = try a.take(slots * snapshot_bytes),
            .vl_logits = try a.take(slots * 128 * 4),
            .vl_ids = try a.take(slots * (cfg.draft_top_k + 1) * 4),
            .vl_weights = try a.take(slots * (cfg.draft_top_k + 1) * 4),
            .image_routes = try glue.function("image_routes"),
            .prev = try a.take(m * 8),
            .row_ids = row_ids,
            .alive = try a.take(slots),
            .indices = try a.take(r * idx_bytes),
            .normalized_idx = try a.take(slots * idx_bytes),
            .fc = if (e.kv != null) try a.take(2 * slots * picks * hd / 2) else 0,
            .fs = if (e.kv != null) try a.take(2 * slots * picks * hd / 16) else 0,
        };
    }

    pub fn enableProfile(dr: *Drafter, d: *const cuda.Driver) !void {
        dr.profile = try Profile.init(d);
    }

    pub fn enableSide(dr: *Drafter, e: *const Engine, arena: *prompt.Arena) !void {
        var sync = try @import("tfq3.zig").Side.init(e.d);
        errdefer sync.deinit();
        dr.side = .{ .sync = sync, .blas = try Blas.open(sync.s, try arena.take(Blas.workspace_bytes)) };
    }

    pub fn deinit(dr: *Drafter) void {
        dr.graphs.deinit();
        if (dr.fast_head) |*h| h.module.unload();
        if (dr.profile) |*p| p.deinit();
        if (dr.calibration_log) |log| log.close();
        if (dr.frame_dumper) |*dumper| dumper.close();
        if (dr.side) |*side| {
            side.blas.close();
            side.sync.deinit();
        }
        if (dr.jacobi) |*j| j.host_prev.free();
        dr.host_result.free();
        dr.host_inputs.free();
        dr.glue.unload();
        dr.k.unload();
    }

    const Coord = enum(usize) { rope, last, ring, comp, owner, local, fetch_base, step, ids, slots, images };
    fn coord(dr: *const Drafter, which: Coord) u64 {
        return dr.positions + @backingInt(which) * dr.slots * block * 8;
    }

    fn prepare(dr: *Drafter, e: *const Engine, anchors: []const i64, q0: []const i64, slots: []const i64) !void {
        const stride = dr.slots * block;
        const buf = dr.host_inputs.slice(i64);
        const n = slots.len;
        for (anchors, q0, slots, 0..) |token, q, signed_slot, i| {
            const s: usize = @intCast(signed_slot);
            buf[@backingInt(Coord.images) * stride + i] = @intFromBool(if (e.c.image_token) |image| token == image else false);
            buf[@backingInt(Coord.slots) * stride + i] = signed_slot;
            const base = dr.target.base[s];
            const rank = if (e.kv) |kv| kv.sh.owner(base) else 0;
            const local = if (e.kv) |kv| kv.sh.local(base) else base;
            for (0..block) |j| {
                const r = i * block + j;
                buf[@backingInt(Coord.ids) * stride + r] = if (j == 0) token else C.mask_token_id;
                buf[@backingInt(Coord.rope) * stride + r] = q + @as(i64, @intCast(j));
                buf[@backingInt(Coord.last) * stride + r] = q - 1;
                buf[@backingInt(Coord.ring) * stride + r] = @intCast(s * (128 + prompt.ring_extra));
                buf[@backingInt(Coord.comp) * stride + r] = @intCast(base);
                buf[@backingInt(Coord.fetch_base) * stride + r] = @intCast((rank * n + i) * picks);
            }
            buf[@backingInt(Coord.owner) * stride + i] = @intFromBool(rank == e.comm.rank);
            buf[@backingInt(Coord.local) * stride + i] = @intCast(local);
        }
        try prompt.upload(e, dr.positions, buf.ptr, dr.host_inputs.bytes.len);
    }

    fn normalizedPair(dr: *Drafter, e: *const Engine, first: u64, first_stride: usize, wn: u64, second: u64, second_stride: usize, we: u64, rows: usize) !void {
        try dr.dflashNorm(e, first, first_stride, wn, dr.inputs, 2 * hidden, rows);
        try dr.dflashNorm(e, second, second_stride, we, dr.inputs + h_bytes, 2 * hidden, rows);
    }

    fn dflashNorm(dr: *const Drafter, e: *const Engine, x: u64, stride: usize, w: u64, out: u64, ldo: usize, rows: usize) !void {
        try dr.k.dflashNorm(e.s, x, w, out, rows, hidden, stride, ldo, dr.cfg.eps);
    }

    fn fusion(dr: *Drafter, e: *const Engine, ch: *const prompt.Chunk, n: usize) !void {
        const r = n * block;
        try e.ops.gatherRows(e.s, e.w.embed, e.c.vocab, dr.coord(.ids), dr.embedding, h_bytes, r, ch.invalid);
        try e.ops.gatherRows(e.s, dr.target.data, dr.slots, dr.coord(.slots), dr.snapshots, snapshot_bytes, n, ch.invalid);
        if (dr.fuse_step) {
            try dr.normalizedPair(e, dr.embedding, block * hidden, dr.w.enorm, dr.snapshots, snapshot_bytes / 2, dr.w.hnorm, n);
        } else {
            try e.ops.copyRows(e.s, dr.snapshots, snapshot_bytes, ch.x, h_bytes, h_bytes, n);
            try dr.normalizedPair(e, dr.embedding, block * hidden, dr.w.enorm, ch.x, hidden, dr.w.hnorm, n);
        }
        var fused: u64 = ch.x;
        if (@hasField(weights.DFlyWeights, "fusion_proj_w8a16")) {
            if (dr.w.fusion_proj_w8a16) |q| {
                const half = hidden / 2;
                try dr.k.w8a16.?.project(.linear, e.s, dr.inputs, q, 0, ch.pa, n, 2 * hidden, half, false);
                try e.gatherF32(ch.pa, ch.ga, n * (half / 2));
                if (n == 1) {
                    fused = ch.ga;
                } else {
                    const half_bytes = half * 2;
                    try e.ops.copyRows(e.s, ch.ga, half_bytes, ch.x, h_bytes, half_bytes, n);
                    try e.ops.copyRows(e.s, ch.ga + n * half_bytes, half_bytes, ch.x + half_bytes, h_bytes, half_bytes, n);
                }
            } else {
                try e.blas.linearBf16(dr.inputs, dr.w.fusion_proj, ch.x, n, 2 * hidden, hidden);
            }
        } else {
            try e.blas.linearBf16(dr.inputs, dr.w.fusion_proj, ch.x, n, 2 * hidden, hidden);
        }
        try mx.run(dr.k.fuse, e.s, hidden / 256, n, 256, 0, .{ dr.embedding, fused, dr.w.fusion_gate, @as(i32, hidden) });
        try Probe.check(dr.probe, .fusion, 0, dr.embedding, r * h_bytes);
        try basic.embedInit(e.t, dr.embedding, dr.row_ids, ch.h, ch.pre, r, hidden, 4);
    }

    fn context(dr: *Drafter, e: *const Engine, cs: *const prompt.Caches, j: usize, n: usize) !attn.Comp {
        try mx.run(dr.clip, e.s, 2, n, 256, 0, .{ dr.snapshots + h_bytes + j * idx_bytes, dr.normalized_idx, dr.coord(.rope) });
        const src: attn.Comp = .{ .fp4 = .{ .codes = cs.comp_codes[20], .scales = cs.comp_scales[20] } };
        var comp = src;
        var idx = dr.normalized_idx;
        if (e.kv) |kv| {
            idx = dr.indices;
            try round.fetchPicks(e, kv, n, picks, picks, src, dr.normalized_idx, dr.coord(.local), dr.coord(.owner), dr.fc, dr.fs, idx, picks);
            const sl = shard.decodeSlots(kv.sh.rank, n, picks, hd / 2, hd / 16);
            try e.comm.allGatherInPlace2(dr.fc, sl.slot_c, dr.fs, sl.slot_s, e.s);
            comp = .{ .fp4 = .{ .codes = dr.fc, .scales = dr.fs } };
            try copy(e, dr.normalized_idx, idx, n * idx_bytes);
        }
        for (0..block) |jrow| try e.ops.copyRows(e.s, dr.normalized_idx, idx_bytes, dr.indices + jrow * idx_bytes, block * idx_bytes, idx_bytes, n);
        return comp;
    }

    fn linearDense(dr: *const Drafter, s: cuda.Stream, blas: *const Blas, x: u64, w: weights.DenseWeight, out: u64, rows: usize, k: usize, n: usize, out_f32: bool) !void {
        switch (w) {
            .bf16 => |ptr| {
                const batch = if (dr.solo_math) 1 else rows;
                var r: usize = 0;
                while (r < rows) : (r += batch) {
                    const in = x + r*k*2;
                    if (out_f32) try blas.linearBf16ToF32(in, ptr, out+r*n*4, batch,k,n)
                    else try blas.linearBf16(in, ptr, out+r*n*2, batch,k,n);
                }
            },
            .w8a16 => |q| try dr.k.w8a16.?.project(.linear, s, x, q, 0, out, rows, k, n, out_f32),
        }
    }

    /// BF16 GEMM writes the embedding partial in FP32 and leaves the addition
    /// to siluMul. W8A16 folds the hidden partial into its BF16 epilogue.
    fn linearDenseAdd(dr: *const Drafter, s: cuda.Stream, blas: *const Blas, x: u64, w: weights.DenseWeight, pre_h: u64, out: u64, rows: usize, k: usize, n: usize) !u64 {
        switch (w) {
            .bf16 => {
                try dr.linearDense(s, blas, x, w, out, rows, k, n, true);
                return pre_h;
            },
            .w8a16 => |q| {
                try dr.k.w8a16.?.project(.linear_add, s, x, q, pre_h, out, rows, k, n, false);
                return 0;
            },
        }
    }

    fn woAStrided(dr: *const Drafter, s: cuda.Stream, blas: *const Blas, x: u64, w: weights.DenseWeight, out: u64, rows: usize) !void {
        switch (w) {
            .bf16 => |ptr| {
                const batch = if (dr.solo_math) 1 else rows;
                var r: usize = 0;
                while (r < rows) : (r += batch)
                    try blas.linearBf16StridedBatched(x+r*heads*hd*2, ptr, out+r*4096*2,batch,4096,1024,4);
            },
            .w8a16 => |q| try dr.k.w8a16.?.project(.wo_a, s, x, q, 0, out, rows, 4096, 1024, false),
        }
    }

    fn finishQuery(dr: *Drafter, e: *const Engine, ch: *const prompt.Chunk, w: weights.DFlyAttention, pos: u64, rows: usize) !void {
        // The x1 norm's reduction tree can differ at four query rows.
        const batch = if (dr.solo_math) 1 else rows;
        var r: usize = 0;
        while (r < rows) : (r += batch)
            try e.exact.rmsNorm(e.s, ch.qa+r*1280*2, 1280, w.q_norm, ch.qr+r*1280*2, 1280, batch, 1280, dr.cfg.eps);
        try dr.linearDense(e.s, e.blas, ch.qr, w.wq_b, ch.q, rows, 1280, heads * hd, false);
        try norm.ropeHeads(e.t, ch.q, e.compressed.cos, e.compressed.sin, pos, 64, false, rows, heads, hd);
    }

    fn finishKey(dr: *Drafter, e: *const Engine, ch: *const prompt.Chunk, w: weights.DFlyAttention, pos: u64, rows: usize, keys: u64) !void {
        const batch = if (dr.solo_math) 1 else rows;
        var r: usize = 0;
        while (r < rows) : (r += batch)
            try e.exact.rmsNorm(e.s, ch.y + r * hd * 2, hd, w.kv_norm, keys + r * hd * 2, hd, batch, hd, dr.cfg.eps);
        try norm.ropeHeads(e.t, keys, e.compressed.cos, e.compressed.sin, pos, 64, false, rows, 1, hd);
    }

    fn projectOut(dr: *const Drafter, e: *const Engine, ch: *const prompt.Chunk, w: weights.DFlyAttention, pos: u64, rows: usize) !void {
        try norm.ropeHeads(e.t, ch.o, e.compressed.cos, e.compressed.sin, pos, 64, true, rows, heads, hd);
        try dr.woAStrided(e.s, e.blas, ch.o, w.wo_a, ch.u, rows);
        try dr.linearDense(e.s, e.blas, ch.u, w.wo_b, ch.pa, rows, 4096, hidden, true);
    }

    fn gateUpSilu(dr: *const Drafter, s: cuda.Stream, blas: *const Blas, x: u64, gate: weights.DenseWeight, up: weights.DenseWeight, gate_h: u64, up_h: u64, out: u64, rows: usize, k: usize, n: usize, bounded: bool) !void {
        if (gate == .w8a16 and up == .w8a16 and
            try dr.k.w8a16.?.gateUpSilu(s, x, gate.w8a16, up.w8a16, gate_h, up_h, out, rows, k, n, bounded)) return;
        if (gate_h != 0) {
            const g = try dr.linearDenseAdd(s, blas, x, gate, gate_h, dr.gate, rows, k, n);
            const u = try dr.linearDenseAdd(s, blas, x, up, up_h, dr.up, rows, k, n);
            try dr.k.siluMul(s, dr.gate, dr.up, g, u, out, rows, n, bounded);
        } else {
            try dr.linearDense(s, blas, x, gate, dr.gate, rows, k, n, false);
            try dr.linearDense(s, blas, x, up, dr.up, rows, k, n, false);
            try dr.k.siluMul(s, dr.gate, dr.up, 0, 0, out, rows, n, bounded);
        }
    }

    fn sharedExpert(dr: *Drafter, s: cuda.Stream, blas: *const Blas, x: u64, out: u64, w: weights.DFlySharedExpert, rows: usize) !void {
        try dr.gateUpSilu(s, blas, x, w.gate, w.up, 0, 0, dr.shared_act, rows, hidden, inter, true);
        try dr.linearDense(s, blas, dr.shared_act, w.down, out, rows, inter, hidden, true);
    }

    fn moe(dr: *Drafter, e: *const Engine, ch: *const prompt.Chunk, j: usize, n: usize) !void {
        const rows = n * block;
        const w = dr.w.layers[j];
        const k = dr.cfg.draft_top_k;
        const grouped = dr.grouped_moe.enabled(rows);
        const side = if (grouped) dr.side else null;
        if (side) |sd| {
            try sd.sync.fork.record(e.s);
            try sd.sync.s.wait(sd.sync.fork);
            try dr.sharedExpert(sd.sync.s, &sd.blas, ch.x, ch.pa, w.shared_expert, rows);
            try sd.sync.join.record(sd.sync.s);
        }
        try e.blas.linearBf16ToF32(ch.x, w.router, ch.logits, rows, hidden, 128);
        try mx.run(dr.k.route, e.s, rows, 1, 128, 0, .{ ch.logits, w.bias, ch.pick, ch.wts, @as(u32, @intCast(k)) });
        // Only the first slot can carry an image ID. Mask-token rows use the text gate.
        if (e.c.image_token != null) {
            try e.ops.copyRows(e.s, ch.logits, block * 128 * 4, dr.vl_logits, 128 * 4, 128 * 4, n);
            try mx.run(dr.k.route, e.s, n, 1, 128, 0, .{ dr.vl_logits, w.bias_vl, dr.vl_ids, dr.vl_weights, @as(u32, @intCast(k)) });
            try mx.run(dr.image_routes, e.s, n, 1, 32, 0, .{ dr.coord(.images), dr.vl_ids, dr.vl_weights, ch.pick, ch.wts, @as(u32, @intCast(k + 1)) });
        }
        if (side == null) try dr.sharedExpert(e.s, e.blas, ch.x, ch.pa, w.shared_expert, rows);
        if (grouped) {
            try dr.k.expertsGrouped(e.s, w.experts, rows, ch.x, ch.pick, ch.wts, @intCast(k), @intCast(k + 1), dr.act, dr.moe_work, dr.moe_partial, ch.pa, ch.pm, if (side) |sd| sd.sync.join else null);
        } else {
            try dr.k.experts(e.s, w.experts, rows, ch.x, ch.pick, ch.wts, @intCast(k), @intCast(k + 1), dr.act, ch.pa, ch.pm);
        }
    }

    fn mixes(dr: *Drafter, e: *const Engine, ch: *const prompt.Chunk, params: [3]u64, pre_in: u64, nw: u64, pre_out: u64, rows: usize) !void {
        _ = try hc.hcPre2(e.t, ch.h, params[0], params[1], params[2], pre_in, dr.ones, dr.cfg.eps, dr.cfg.hc_eps, dr.cfg.hc_iters, ch.x, pre_out, ch.post, ch.comb, ch.part, null, null, rows, hidden);
        try mx.run(dr.gain, e.s, hidden / 256, rows, 256, 0, .{ ch.x, nw, @as(u32, hidden) });
    }

    fn attentionArgs(dr: *const Drafter, e: *const Engine, ch: *const prompt.Chunk, ring: u64, comp: attn.Comp, sink: u64, rows: usize) attn.Attn {
        return .{ .q = ch.q, .out = ch.o, .rows = rows, .h = heads, .hd = hd, .sink = sink, .wsrc = ring, .wsrc_rows = dr.slots * (128 + prompt.ring_extra), .wlo = ch.wlo, .ring = true, .comp = comp, .idx = dr.indices, .n_idx = picks, .pos = dr.coord(.last), .scale = prompt.scale(hd), .window = 128, .wbase = dr.coord(.ring), .cbase = dr.coord(if (e.kv != null) .fetch_base else .comp), .ring_rows = 128 + prompt.ring_extra, .parts = dr.parts };
    }

    fn backbone(dr: *Drafter, e: *const Engine, ch: *const prompt.Chunk, cs: *const prompt.Caches, rings: []const u64, n: usize) !void {
        const rows = n * block;
        var pre = ch.pre;
        for (dr.w.layers, 0..) |w, j| {
            try dr.mixes(e, ch, w.hc_attn, pre, w.attn_norm, ch.pre_a, rows);
            try dr.linearDense(e.s, e.blas, ch.x, w.attn.q_in, ch.qa, rows, hidden, 1280, false);
            try dr.finishQuery(e, ch, w.attn, dr.coord(.rope), rows);
            try dr.linearDense(e.s, e.blas, ch.x, w.attn.kv_in, ch.y, rows, hidden, hd, false);
            try dr.finishKey(e, ch, w.attn, dr.coord(.rope), rows, dr.keys);
            const comp = try dr.context(e, cs, j, n);
            try attn.sparseAttnParts(e.t, dr.attentionArgs(e, ch, rings[C.layers[j]], comp, w.attn.sink, rows));
            try mx.run(dr.k.reduce, e.s, rows, heads, 128, 0, .{ dr.parts.pm, dr.parts.pl, dr.parts.po, ch.q, dr.keys, w.attn.sink, ch.o, @as(i32, splits) });
            try dr.projectOut(e, ch, w.attn, dr.coord(.rope), rows);
            try e.gatherF32(ch.pa, ch.ga, rows * hidden);
            try basic.hcPost(e.t, ch.ga, ch.h, ch.post, ch.comb, ch.h, 2, rows, hidden);
            try dr.mixes(e, ch, w.hc_ffn, ch.pre_a, w.ffn_norm, ch.pre_f, rows);
            try dr.moe(e, ch, j, n);
            try e.gatherF32(ch.pm, ch.gm, rows * hidden);
            try basic.hcPost(e.t, ch.gm, ch.h, ch.post, ch.comb, ch.h, 2, rows, hidden);
            pre = ch.pre_f;
            if (dr.probe != null or j + 1 == C.layers.len) {
                try basic.collapse(e.t, ch.h, pre, ch.x, rows, hidden);
                try Probe.check(dr.probe, .layer, j, ch.x, rows * h_bytes);
            }
        }
        try dr.dflashNorm(e, ch.x, hidden, dr.w.final_norm, dr.pred, hidden, rows);
        try Probe.check(dr.probe, .final_norm, 0, dr.pred, rows * h_bytes);
    }

    /// Transpose only the requested slots to [slot,stream,hidden]. Each serial
    /// embedding GEMM consumes a contiguous batch of FP32 hidden partials.
    fn precomputeHidden(dr: *Drafter, e: *const Engine, n: usize, steps: usize, side: ?Side) !void {
        if (dr.slot_norm) |kernel| {
            const lanes = @import("exact.zig").rmsLanes(hidden, n);
            try mx.run(kernel, e.s, n, steps + 1, @intCast(lanes), 0, .{ dr.pred, dr.w.hidden_norm, dr.normalized_h, @as(i32, hidden), @as(i32, block * hidden), dr.cfg.eps });
        } else for (0..steps + 1) |slot| {
            try dr.dflashNorm(e, dr.pred + slot * h_bytes, block * hidden, dr.w.hidden_norm, dr.normalized_h + slot * n * h_bytes, hidden, n);
        }
        if (side) |sd| {
            try sd.sync.fork.record(e.s);
            try sd.sync.s.wait(sd.sync.fork);
        }
        const stream = if (side) |sd| sd.sync.s else e.s;
        const blas = if (side) |*sd| &sd.blas else e.blas;
        for (split_projections) |p| {
            if (dr.skip_hc_attn and p == .block_gate) continue;
            try dr.linearDense(stream, blas, dr.normalized_h + n * h_bytes, p.matrix(&dr.w), dr.pre_h[@backingInt(p)], n * steps, hidden, p.width(), true);
        }
        if (side) |sd| try sd.sync.join.record(sd.sync.s);
        if (!dr.skip_hc_attn) if (dr.qkv_prebatch) |qk| {
            try qk.project(e.s, dr.normalized_h, dr.w.attention.kv_in, qk.kv_lanes, 0, n * (steps + 1), hd);
            try qk.project(e.s, dr.normalized_h + n * h_bytes, dr.w.attention.q_in, qk.q_lanes, 0, n * steps, 1280);
        };
    }

    fn partial(dr: *const Drafter, p: Projection, slot: usize, n: usize) u64 {
        return dr.pre_h[@backingInt(p)] + (slot - 1) * n * p.width() * 4;
    }

    fn seed(dr: *Drafter, comptime timed: bool, e: *const Engine, ch: *const prompt.Chunk, cs: *const prompt.Caches, rings: []const u64, n: usize, steps: usize) !void {
        try prompt.fill(e, ch.wlo, 0, 8);
        try prompt.fill(e, dr.alive, 1, n);
        try e.ops.copyRows(e.s, dr.coord(.ids), block * 8, dr.prev, 8, 8, n);
        try dr.fusion(e, ch, n);
        if (timed) try dr.markFixed(e.s, .backbone_start);
        try dr.backbone(e, ch, cs, rings, n);
        if (timed) try dr.markFixed(e.s, .backbone_end);
        const side = if (dr.w.prebatch and dr.step_overlap) dr.side else null;
        if (dr.w.prebatch) try dr.precomputeHidden(e, n, steps, side);
        try e.ops.copyRows(e.s, dr.coord(.last), block * 8, ch.vis, 8, 8, n);
        try e.ops.copyRows(e.s, dr.coord(.ring), block * 8, ch.groups, 8, 8, n);
        try e.ops.copyRows(e.s, dr.coord(if (e.kv != null) .fetch_base else .comp), block * 8, ch.gpos, 8, 8, n);
        try dr.step(timed, e, ch, cs, rings[36], n, 0, steps, .whole);
        // Slot zero only fills the key cache. Join before a correction or a graph boundary.
        if (side) |sd| try e.s.wait(sd.sync.join);
        if (timed) try dr.markFixed(e.s, .seed_end);
    }

    fn stepMlp(dr: *const Drafter, s: cuda.Stream, blas: *const Blas, out: u64, n: usize, slot: usize) !void {
        const w = dr.w;
        if (w.prebatch) {
            try dr.gateUpSilu(s, blas, dr.embedding, w.gate_proj.embeddingHalf(2560, hidden), w.up_proj.embeddingHalf(2560, hidden), if (dr.solo_math) dr.jacobi.?.partials[0] else dr.partial(.gate, slot, n), if (dr.solo_math) dr.jacobi.?.partials[1] else dr.partial(.up, slot, n), dr.act, n, hidden, 2560, false);
        } else {
            try dr.gateUpSilu(s, blas, dr.inputs, w.gate_proj, w.up_proj, 0, 0, dr.act, n, 2 * hidden, 2560, false);
        }
        try dr.linearDense(s, blas, dr.act, w.down_proj, out, n, 2560, hidden, true);
    }

    /// Fuses down_proj FP32 output directly onto `accum` (`ch.pa`) when side-stream overlap is inactive.
    fn stepMlpAdd(dr: *const Drafter, s: cuda.Stream, blas: *const Blas, accum: u64, n: usize, slot: usize) !void {
        const w = dr.w;
        if (w.prebatch) {
            try dr.gateUpSilu(s, blas, dr.embedding, w.gate_proj.embeddingHalf(2560, hidden), w.up_proj.embeddingHalf(2560, hidden), if (dr.solo_math) dr.jacobi.?.partials[0] else dr.partial(.gate, slot, n), if (dr.solo_math) dr.jacobi.?.partials[1] else dr.partial(.up, slot, n), dr.act, n, hidden, 2560, false);
        } else {
            try dr.gateUpSilu(s, blas, dr.inputs, w.gate_proj, w.up_proj, 0, 0, dr.act, n, 2 * hidden, 2560, false);
        }
        try dr.k.w8a16.?.project(.linear_add, s, dr.act, w.down_proj.w8a16, accum, accum, n, 2560, hidden, true);
    }

    fn stepInput(dr: *const Drafter, e: *const Engine, ch: *const prompt.Chunk, pos: u64, rows: usize, slot: usize, jacobi: bool) !void {
        const w = dr.w;
        const need_joined = !w.prebatch or (!dr.skip_hc_attn and dr.qkv_prebatch == null);
        const norm_rows: usize = if (jacobi) 1 else rows;
        const lanes = @import("exact.zig").rmsLanes(hidden, norm_rows);
        try mx.run(dr.step_input.?, e.s, rows, if (need_joined) 2 else 1, @intCast(lanes), 0, .{
            e.w.embed,
            @as(i32, @intCast(e.c.vocab)),
            dr.prev,
            dr.coord(.rope),
            pos,
            dr.pred,
            if (w.prebatch) dr.normalized_h else @as(u64, 0),
            w.hidden_norm,
            w.embed_norm,
            dr.embedding,
            if (need_joined) dr.inputs else @as(u64, 0),
            ch.invalid,
            @as(i32, hidden),
            @as(i32, @intCast(slot)),
            @as(i32, @intFromBool(jacobi)),
            dr.cfg.eps,
        });
    }

    fn step(dr: *Drafter, comptime timed: bool, e: *const Engine, ch: *const prompt.Chunk, cs: *const prompt.Caches, ring: u64, n: usize, slot: usize, steps: usize, output: PassMode) !void {
        const w = dr.w;
        if (dr.skip_hc_attn and slot == 0) return;
        if (timed and slot != 0) try dr.markStep(e.s, slot, .correction);
        const pos = dr.coord(.step);
        const predicted = dr.pred + slot * h_bytes;
        if (dr.fuse_step) {
            try dr.stepInput(e, ch, pos, n, slot, false);
        } else {
            try e.ops.copyRows(e.s, dr.coord(.rope) + slot * 8, block * 8, pos, 8, 8, n);
            try e.ops.gatherRows(e.s, e.w.embed, e.c.vocab, dr.prev, dr.embedding, h_bytes, n, ch.invalid);
            if (w.prebatch) {
                try dr.dflashNorm(e, dr.embedding, hidden, w.embed_norm, dr.embedding, hidden, n);
                if (!dr.skip_hc_attn and dr.qkv_prebatch == null) {
                    try e.ops.copyRows(e.s, dr.normalized_h + slot * n * h_bytes, h_bytes, dr.inputs, 2 * h_bytes, h_bytes, n);
                    try e.ops.copyRows(e.s, dr.embedding, h_bytes, dr.inputs + h_bytes, 2 * h_bytes, h_bytes, n);
                }
            } else try dr.normalizedPair(e, predicted, block * hidden, w.hidden_norm, dr.embedding, hidden, w.embed_norm, n);
        }
        if (dr.skip_hc_attn) {
            try dr.stepMlp(e.s, e.blas, ch.pa, n, slot);
        } else {
            const side = if (slot != 0 and dr.step_overlap) dr.side else null;
            if (side) |sd| {
                try sd.sync.fork.record(e.s);
                try sd.sync.s.wait(sd.sync.fork);
                try dr.stepMlp(sd.sync.s, &sd.blas, ch.pm, n, slot);
                try sd.sync.join.record(sd.sync.s);
            }
            if (dr.qkv_prebatch) |qk| {
                try qk.project(e.s, dr.embedding, w.attention.kv_in, qk.kv_lanes + slot * n * hd * 32 * 4, ch.y, n, hd);
            } else try dr.linearDense(e.s, e.blas, dr.inputs, w.attention.kv_in, ch.y, n, 2 * hidden, hd, false);
            const cache_slot = dr.cache + slot * hd * 2;
            try dr.finishKey(e, ch, w.attention, pos, n, if (n == 1) cache_slot else dr.keys);
            if (n > 1) try e.ops.copyRows(e.s, dr.keys, hd * 2, cache_slot, block * hd * 2, hd * 2, n);
            if (slot == 0) return;
            const comp: attn.Comp = .{ .fp4 = if (e.kv != null) .{ .codes = dr.fc, .scales = dr.fs } else .{ .codes = cs.comp_codes[20], .scales = cs.comp_scales[20] } };
            var a = dr.attentionArgs(e, ch, ring, comp, w.attention.sink, n);
            a.idx = dr.normalized_idx;
            a.pos = ch.vis;
            a.wbase = ch.groups;
            a.cbase = ch.gpos;
            if (dr.qkv_prebatch) |qk| {
                try qk.project(e.s, dr.embedding, w.attention.q_in, qk.q_lanes + (slot - 1) * n * 1280 * 32 * 4, ch.qa, n, 1280);
            } else try dr.linearDense(e.s, e.blas, dr.inputs, w.attention.q_in, ch.qa, n, 2 * hidden, 1280, false);
            try dr.finishQuery(e, ch, w.attention, pos, n);
            try attn.sparseAttn(e.t, a);
            var gate_buf = dr.gate_logits;
            var gate_f32: i32 = 0;
            if (w.prebatch) {
                const gate_logits = dr.partial(.block_gate, slot, n);
                try e.blas.linearBf16AccF32(dr.embedding, w.block_gate + heads * h_bytes, gate_logits, n, hidden, heads, 1);
                if (dr.fuse_step) {
                    gate_buf = gate_logits;
                    gate_f32 = 2;
                } else try e.ops.toBf16(e.s, gate_logits, dr.gate_logits, n * heads);
            } else try e.blas.linearBf16(dr.inputs, w.block_gate, dr.gate_logits, n, 2 * hidden, heads);
            try mx.run(dr.k.gated, e.s, n, heads, 128, 0, .{ ch.q, dr.cache, ch.o, dr.alive, w.block_rel_bias, w.block_sink, gate_buf, w.block_gate_bias, ch.o, @as(i32, block), @as(i32, @intCast(slot)), gate_f32 });
            try dr.projectOut(e, ch, w.attention, pos, n);
            if (side) |sd| {
                try e.s.wait(sd.sync.join);
                try e.blas.addF32(ch.pm, ch.pa, n * hidden);
            } else if (dr.fuse_step and w.down_proj == .w8a16) {
                try dr.stepMlpAdd(e.s, e.blas, ch.pa, n, slot);
            } else {
                try dr.stepMlp(e.s, e.blas, ch.pm, n, slot);
                try e.blas.addF32(ch.pm, ch.pa, n * hidden);
            }
        }
        try e.gatherF32(ch.pa, ch.ga, n * hidden);
        try mx.run(dr.k.correction_epilogue, e.s, hidden / 256, n, 256, 0, .{ ch.ga, ch.ga + n * hidden * 4, predicted, ch.x, @as(i32, hidden), @as(i32, block * hidden) });
        try Probe.check(dr.probe, .correction, slot - 1, ch.x, n * h_bytes);
        if (timed) try dr.markStep(e.s, slot, .head);
        if (dr.fast_head) |*head| {
            try head.evalTop1(e.s, ch.x, n, dr.best);
        } else {
            const vocab = e.w.head.n;
            try prompt.grouped(e, ch, n, &.{e.w.head}, &.{ch.x}, &.{hidden}, &.{dr.logits}, &.{vocab}, &.{.f32});
            try mx.run(dr.k.top1, e.s, n, 1, 256, 0, .{ dr.logits, dr.best, @as(i32, @intCast(vocab)), @as(i32, @intCast(e.comm.rank)) });
        }
        try e.gatherF32(dr.best, dr.gathered, n * 4);
        const stride = if (output == .whole) steps else 1;
        const k = if (output == .whole) slot - 1 else 0;
        const out = if (output == .segmented) dr.step_result else dr.result;
        try mx.run(dr.choose, e.s, 1, 1, 32, 0, .{ dr.gathered, dr.prev, out + k * 8, out + n * stride * 8 + k * 4, @as(u32, @intCast(stride)), @as(u32, @intCast(n)) });
        if (timed) try dr.markStep(e.s, slot, .end);
    }

    fn jacobiStep(dr: *Drafter, comptime timed: bool, e: *const Engine, ch: *const prompt.Chunk, cs: *const prompt.Caches, ring: u64, slot: usize, m: usize, want_topk: bool) !void {
        const j = dr.jacobi.?;
        const w = dr.w;
        dr.solo_math = true;
        defer dr.solo_math = false;
        if (timed) try dr.markStep(e.s, slot, .correction);
        const pos = dr.coord(.step);
        try dr.stepInput(e, ch, pos, m, slot, true);
        if (w.prebatch) {
            try mx.run(j.prebatch, e.s, (2560 + 255) / 256, m, 256, 0, .{
                dr.partial(.gate, slot, 1),
                dr.partial(.up, slot, 1),
                dr.partial(.block_gate, slot, 1),
                j.partials[0],
                j.partials[1],
                j.gate,
                @as(i32, 2560),
                @as(i32, heads),
            });
        }
        if (dr.skip_hc_attn) {
            try dr.stepMlp(e.s, e.blas, ch.pa, m, slot);
        } else {
            const side = if (dr.step_overlap) dr.side else null;
            if (side) |sd| {
                try sd.sync.fork.record(e.s);
                try sd.sync.s.wait(sd.sync.fork);
                try dr.stepMlp(sd.sync.s, &sd.blas, ch.pm, m, slot);
                try sd.sync.join.record(sd.sync.s);
            }
            if (dr.qkv_prebatch) |qk| {
                const kw = w.attention.kv_in.w8a16;
                try mx.run(j.half, e.s, hd / 4, (m + 3) / 4, 128, 0, .{ dr.embedding, kw.qweight, kw.scale, qk.kv_lanes + slot * hd * 32 * 4, ch.y, @as(i32, @intCast(m)), @as(i32, hd), @as(i32, @intCast(kw.group_size)) });
            } else try dr.linearDense(e.s, e.blas, dr.inputs, w.attention.kv_in, ch.y, m, 2 * hidden, hd, false);
            try dr.finishKey(e, ch, w.attention, pos, m, dr.keys);
            // Commit row 0's exact key for `slot`; `dr.keys[1..m]` stay live for gated attn and hit promotion.
            try copy(e, dr.cache + slot * hd * 2, dr.keys, hd * 2);
            const comp: attn.Comp = .{ .fp4 = if (e.kv != null) .{ .codes = dr.fc, .scales = dr.fs } else .{ .codes = cs.comp_codes[20], .scales = cs.comp_scales[20] } };
            const a = dr.attentionArgs(e, ch, ring, comp, w.attention.sink, m);
            if (dr.qkv_prebatch) |qk| {
                const qw = w.attention.q_in.w8a16;
                try mx.run(j.half, e.s, 1280 / 4, (m + 3) / 4, 128, 0, .{ dr.embedding, qw.qweight, qw.scale, qk.q_lanes + (slot - 1) * 1280 * 32 * 4, ch.qa, @as(i32, @intCast(m)), @as(i32, 1280), @as(i32, @intCast(qw.group_size)) });
            } else try dr.linearDense(e.s, e.blas, dr.inputs, w.attention.q_in, ch.qa, m, 2 * hidden, 1280, false);
            try dr.finishQuery(e, ch, w.attention, pos, m);
            try attn.sparseAttn(e.t, a);
            var gate_buf = dr.gate_logits;
            var gate_f32: i32 = 0;
            if (w.prebatch) {
                for (0..m) |r| {
                    try e.blas.linearBf16AccF32(dr.embedding + r * h_bytes, w.block_gate + heads * h_bytes, j.gate + r * heads * 4, 1, hidden, heads, 1);
                }
                gate_buf = j.gate;
                gate_f32 = 2;
            } else {
                for (0..m) |r| {
                    try e.blas.linearBf16(dr.inputs + r * 2 * h_bytes, w.block_gate, dr.gate_logits + r * heads * 2, 1, 2 * hidden, heads);
                }
            }
            try mx.run(j.gated, e.s, m, heads, 128, 0, .{ ch.q, dr.cache, ch.o, dr.alive, w.block_rel_bias, w.block_sink, gate_buf, w.block_gate_bias, ch.o, @as(i32, block), @as(i32, @intCast(slot)), gate_f32, dr.keys });
            try dr.projectOut(e, ch, w.attention, pos, m);
            if (side) |sd| {
                try e.s.wait(sd.sync.join);
                try e.blas.addF32(ch.pm, ch.pa, m * hidden);
            } else if (dr.fuse_step and w.down_proj == .w8a16) {
                try dr.stepMlpAdd(e.s, e.blas, ch.pa, m, slot);
            } else {
                try dr.stepMlp(e.s, e.blas, ch.pm, m, slot);
                try e.blas.addF32(ch.pm, ch.pa, m * hidden);
            }
        }
        try e.gatherF32(ch.pa, ch.ga, m * hidden);
        try mx.run(dr.k.correction_epilogue, e.s, hidden / 256, m, 256, 0, .{ ch.ga, ch.ga + m * hidden * 4, dr.pred + slot * h_bytes, ch.x, @as(i32, hidden), @as(i32, -1) });
        if (timed) try dr.markStep(e.s, slot, .head);
        var produced_topk = false;
        if (dr.fast_head) |*head| {
            if (want_topk and m >= 2 and @hasDecl(@TypeOf(head.*), "evalTop1WithRow1TopK")) {
                try head.evalTop1WithRow1TopK(e.s, ch.x, m, dr.best, j.k, j.shortlist);
                produced_topk = true;
            } else {
                try head.evalTop1(e.s, ch.x, m, dr.best);
                if (want_topk and m >= 2 and @hasDecl(@TypeOf(head.*), "evalTopK")) {
                    try head.evalTopK(e.s, ch.x + h_bytes, j.k, j.shortlist);
                    produced_topk = true;
                }
            }
        } else {
            const vocab = e.w.head.n;
            try prompt.grouped(e, ch, m, &.{e.w.head}, &.{ch.x}, &.{hidden}, &.{dr.logits}, &.{vocab}, &.{.f32});
            try mx.run(dr.k.top1, e.s, m, 1, 256, 0, .{ dr.logits, dr.best, @as(i32, @intCast(vocab)), @as(i32, @intCast(e.comm.rank)) });
            if (want_topk and m >= 2) {
                try mx.run(j.topk, e.s, 1, 1, 256, 0, .{ dr.logits + vocab * 4, j.shortlist, @as(i32, @intCast(vocab)), @as(i32, @intCast(e.comm.rank * vocab)), @as(i32, j.k) });
                produced_topk = true;
            }
        }
        try e.gatherF32(dr.best, dr.gathered, m * 4);
        try mx.run(dr.choose, e.s, 1, 1, 32, 0, .{ dr.gathered, dr.prev, dr.step_result, dr.step_result + m * 8, @as(u32, 1), @as(u32, @intCast(m)) });
        if (produced_topk) {
            try e.gatherF32(j.shortlist, j.gathered, @as(usize, j.k) * 4);
            try copy(e, dr.step_result + Jacobi.host_offset, j.gathered, @as(usize, j.k) * 2 * @sizeOf(JacobiScore));
        }
        if (timed) try dr.markStep(e.s, slot, .end);
    }

    fn launchJacobi(dr: *Drafter, comptime timed: bool, e: *const Engine, ch: *const prompt.Chunk, cs: *const prompt.Caches, ring: u64, slot: usize, m: usize, want_topk: bool) !void {
        if (dr.use_graphs and dr.probe == null) {
            const key = DFlyPassGraphs.Key.forJacobi(slot, m, want_topk, if (e.kv) |kv| @backingInt(kv.mode) else 0);
            const use = try dr.graphs.run(e.s, key, jacobiStep, .{ dr, timed, e, ch, cs, ring, slot, m, want_topk });
            if (timed) dr.profile.?.graph(use);
        } else try dr.jacobiStep(timed, e, ch, cs, ring, slot, m, want_topk);
    }

    /// 1-pass parallel MLP hidden_correction matching Track 4's `parallel-1pass` formulation:
    /// broadcasts `anchor_id` to all `steps` slots (zero serial loop, zero HC attention),
    /// runs one batched `M = n * steps` MLP + epilogue + LM head pass in a single CUDA graph.
    fn parallelBody(dr: *Drafter, comptime timed: bool, e: *const Engine, ch: *const prompt.Chunk, cs: *const prompt.Caches, rings: []const u64, n: usize, steps: usize) !void {
        const w = dr.w;
        const total_rows = n * steps;
        try prompt.fill(e, ch.wlo, 0, 8);
        try dr.fusion(e, ch, n);
        if (timed) try dr.markFixed(e.s, .backbone_start);
        try dr.backbone(e, ch, cs, rings, n);
        if (timed) {
            try dr.markFixed(e.s, .backbone_end);
            try dr.markFixed(e.s, .seed_end);
            try dr.markStep(e.s, 1, .correction);
        }
        const lanes = @import("exact.zig").rmsLanes(hidden, total_rows);
        try mx.run(dr.parallel_input.?, e.s, total_rows, 2, @intCast(lanes), 0, .{
            e.w.embed,
            @as(i32, @intCast(e.c.vocab)),
            dr.coord(.ids),
            @as(i32, block),
            dr.pred,
            w.hidden_norm,
            w.embed_norm,
            if (w.prebatch) dr.normalized_h else @as(u64, 0),
            dr.embedding,
            if (w.prebatch) @as(u64, 0) else dr.inputs,
            ch.invalid,
            @as(i32, hidden),
            @as(i32, @intCast(steps)),
            dr.cfg.eps,
        });
        if (w.prebatch) {
            try dr.linearDense(e.s, e.blas, dr.normalized_h, w.gate_proj, dr.pre_h[@backingInt(Projection.gate)], total_rows, hidden, 2560, true);
            try dr.linearDense(e.s, e.blas, dr.normalized_h, w.up_proj, dr.pre_h[@backingInt(Projection.up)], total_rows, hidden, 2560, true);
            try dr.gateUpSilu(e.s, e.blas, dr.embedding, w.gate_proj.embeddingHalf(2560, hidden), w.up_proj.embeddingHalf(2560, hidden), dr.pre_h[@backingInt(Projection.gate)], dr.pre_h[@backingInt(Projection.up)], dr.act, total_rows, hidden, 2560, false);
        } else {
            try dr.gateUpSilu(e.s, e.blas, dr.inputs, w.gate_proj, w.up_proj, 0, 0, dr.act, total_rows, 2 * hidden, 2560, false);
        }
        try dr.linearDense(e.s, e.blas, dr.act, w.down_proj, ch.pa, total_rows, 2560, hidden, true);
        try e.gatherF32(ch.pa, ch.ga, total_rows * hidden);
        try mx.run(dr.parallel_epilogue.?, e.s, hidden / 256, total_rows, 256, 0, .{
            ch.ga,
            ch.ga + total_rows * hidden * 4,
            dr.pred,
            ch.x,
            @as(i32, hidden),
            @as(i32, @intCast(steps)),
        });
        if (timed) try dr.markStep(e.s, 1, .head);
        if (dr.fast_head) |*head| {
            try head.evalTop1(e.s, ch.x, total_rows, dr.best);
        } else {
            const vocab = e.w.head.n;
            try prompt.grouped(e, ch, total_rows, &.{e.w.head}, &.{ch.x}, &.{hidden}, &.{dr.logits}, &.{vocab}, &.{.f32});
            try mx.run(dr.k.top1, e.s, total_rows, 1, 256, 0, .{ dr.logits, dr.best, @as(i32, @intCast(vocab)), @as(i32, @intCast(e.comm.rank)) });
        }
        try e.gatherF32(dr.best, dr.gathered, total_rows * 4);
        try mx.run(dr.choose, e.s, 1, 1, 32, 0, .{ dr.gathered, dr.prev, dr.result, dr.result + total_rows * 8, @as(u32, 1), @as(u32, @intCast(total_rows)) });
        if (timed) try dr.markStep(e.s, 1, .end);
        try e.d.check(e.d.api.cuMemcpyDtoHAsync_v2(dr.host_result.bytes.ptr, dr.result, total_rows * 12, e.s.handle), "cuMemcpyDtoHAsync");
        if (timed) try dr.markFixed(e.s, .readback_end);
    }

    fn launchParallel(dr: *Drafter, comptime timed: bool, e: *const Engine, ch: *const prompt.Chunk, cs: *const prompt.Caches, rings: []const u64, n: usize, steps: usize) !void {
        if (dr.use_graphs and dr.probe == null) {
            const key = DFlyPassGraphs.Key.forParallel(n, steps, if (e.kv) |kv| @backingInt(kv.mode) else 0);
            const use = try dr.graphs.run(e.s, key, parallelBody, .{ dr, timed, e, ch, cs, rings, n, steps });
            if (timed) dr.profile.?.graph(use);
        } else try dr.parallelBody(timed, e, ch, cs, rings, n, steps);
    }

    fn markFixed(dr: *const Drafter, s: cuda.Stream, point: Profile.Fixed) !void {
        const p = &dr.profile.?;
        try p.mark(s, p.fixed(point), dr.use_graphs and dr.probe == null);
    }

    fn markStep(dr: *const Drafter, s: cuda.Stream, slot: usize, phase: Profile.Phase) !void {
        const p = &dr.profile.?;
        try p.mark(s, p.stepEvent(slot, phase), dr.use_graphs and dr.probe == null);
    }

    // null captures the original entire pass with one readback. Slot zero captures
    // only the backbone and anchor key. Each other graph returns one column to both ranks.
    fn body(dr: *Drafter, comptime timed: bool, e: *const Engine, ch: *const prompt.Chunk, cs: *const prompt.Caches, rings: []const u64, n: usize, steps: usize, slot: ?usize) !void {
        if (slot == null or slot.? == 0) try dr.seed(timed, e, ch, cs, rings, n, steps);
        if (slot) |j| {
            if (j == 0) return;
            try dr.step(timed, e, ch, cs, rings[36], n, j, steps, .segmented);
            return; // choose_token wrote the mapped host buffer directly.
        }
        for (1..steps + 1) |j| try dr.step(timed, e, ch, cs, rings[36], n, j, steps, .whole);
        try Probe.check(dr.probe, .tokens, 0, dr.result, n * steps * 8);
        try e.d.check(e.d.api.cuMemcpyDtoHAsync_v2(dr.host_result.bytes.ptr, dr.result, n * steps * 12, e.s.handle), "cuMemcpyDtoHAsync");
        if (timed) try dr.markFixed(e.s, .readback_end);
    }

    fn launchPass(dr: *Drafter, comptime timed: bool, e: *const Engine, ch: *const prompt.Chunk, cs: *const prompt.Caches, rings: []const u64, n: usize, steps: usize, slot: ?usize) !void {
        if (dr.use_graphs and dr.probe == null) {
            const key = DFlyPassGraphs.Key.forPass(n, steps, slot, if (e.kv) |kv| @backingInt(kv.mode) else 0, dr.w.prebatch);
            const use = try dr.graphs.run(e.s, key, body, .{ dr, timed, e, ch, cs, rings, n, steps, slot });
            if (timed) dr.profile.?.graph(use);
        } else try dr.body(timed, e, ch, cs, rings, n, steps, slot);
    }

    fn decide(dr: *const Drafter, s: cuda.Stream, n: usize, steps: usize, k: usize, next: u64) !void {
        const exit = dr.early_exit;
        try mx.run(dr.decision.?, s, 1, 1, 32, 0, .{
            dr.result,                             dr.survival,    dr.step_result,                            @as(i32, @intCast(n)), @as(i32, @intCast(steps)), @as(i32, @intCast(k)),
            @as(u64, @bitCast(exit.threshold(n))), exit.cutoff(n), @as(i32, @intFromBool(exit.mode != .max)), next,
        });
    }

    fn conditionalStep(dr: *Drafter, e: *const Engine, ch: *const prompt.Chunk, cs: *const prompt.Caches, rings: []const u64, n: usize, steps: usize, k: usize, next: u64) !void {
        if (k == 0) try dr.seed(false, e, ch, cs, rings, n, steps);
        try dr.step(false, e, ch, cs, rings[36], n, k + 1, steps, .conditional);
        try dr.decide(e.s, n, steps, k, next);
    }

    fn launchConditional(dr: *Drafter, e: *const Engine, ch: *const prompt.Chunk, cs: *const prompt.Caches, rings: []const u64, n: usize, steps: usize) !DFlyPassGraphs.Use {
        var key = DFlyPassGraphs.Key.forPass(n, steps, null, if (e.kv) |kv| @backingInt(kv.mode) else 0, dr.w.prebatch);
        key.segment = if (dr.early_exit.mode == .max) block + 1 else block + 2;
        key.threshold_bits = @bitCast(dr.early_exit.threshold(n));
        if (dr.graphs.map.getPtr(key)) |exec| {
            try exec.launchOn(e.s);
            return .hit;
        }
        try dr.graphs.map.ensureUnusedCapacity(dr.graphs.gpa, 1);
        var exec = try dr.conditional.?.instantiate(e.s, steps, conditionalStep, .{ dr, e, ch, cs, rings, n, steps });
        errdefer exec.deinit();
        try exec.launchOn(e.s);
        dr.graphs.map.putAssumeCapacity(key, exec);
        return .miss;
    }

    fn readConditional(dr: *Drafter, n: usize, steps: usize) !usize {
        const host = dr.host_result.bytes;
        const cells = n * steps;
        const ids = std.mem.bytesAsSlice(i64, host[0 .. cells * 8]);
        const probs = std.mem.bytesAsSlice(f32, host[cells * 8 .. cells * 12]);
        const counts = std.mem.bytesAsSlice(u32, host[cells * 12 ..][0 .. (n + 1) * 4]);
        const ran = counts[n];
        if (ran == 0 or ran > steps) return error.DFlyDecisionMismatch;
        for (0..n) |i| {
            const depth = counts[i];
            if (depth == 0 or depth > ran) return error.DFlyDecisionMismatch;
            dr.counts[i] = depth;
            @memset(&dr.confs[i], 0);
            const raw = probs[i * steps ..][0..ran];
            if (dr.calibration_log != null) @memcpy(dr.raw_probs[i][0..ran], raw);
            for (0..depth) |k| dr.saveToken(i, k, ids[i * steps + k], raw[k]);
        }
        return ran;
    }

    fn saveToken(dr: *Drafter, i: usize, k: usize, token: i64, raw: f32) void {
        dr.drafts[i][k] = token;
        const p: f64 = raw;
        dr.confs[i][k] = @floatCast(if (dr.conf_a == 1 and dr.conf_b == 0) p else 1 / (1 + @exp(-(dr.conf_a * @log(p / (1 - p)) + dr.conf_b))));
    }

    pub fn pass(dr: *Drafter, e: *const Engine, ch: *const prompt.Chunk, rd: *const round.Round, cs: *const prompt.Caches, rings: []const u64, tokens: []const i64, q0: []const i64, slots: []const i64, steps: usize, allow_exit: bool) !void {
        if (dr.profile != null) return dr.execute(true, e, ch, rd, cs, rings, tokens, q0, slots, steps, allow_exit);
        return dr.execute(false, e, ch, rd, cs, rings, tokens, q0, slots, steps, allow_exit);
    }

    fn execute(dr: *Drafter, comptime timed: bool, e: *const Engine, ch: *const prompt.Chunk, rd: *const round.Round, cs: *const prompt.Caches, rings: []const u64, tokens: []const i64, q0: []const i64, slots: []const i64, steps: usize, allow_exit: bool) !void {
        const n = slots.len;
        if (n == 0 or n > dr.slots or q0.len != n or tokens.len != n or steps == 0 or steps > steps_max) return error.BadDraftPass;
        if (timed) try dr.profile.?.fixed(.total_start).record(e.s);
        for (slots, q0, tokens) |s, q, t| {
            if (s < 0 or s >= dr.slots or t < 0 or t >= e.c.vocab) return error.BadDraftPass;
            try dr.target.resolve(e, rd, @intCast(s), q);
        }
        errdefer {
            if (dr.side) |sd| sd.sync.s.synchronize() catch {};
            e.s.synchronize() catch {};
        }
        try dr.prepare(e, tokens, q0, slots);
        const host = dr.host_result.bytes;
        var ran = steps;
        // Each conditional body contains two gathers. The RDMA transport uses
        // device kernels. Inter-node NCCL can also capture host proxy callbacks,
        // which CUDA disallows inside an IF body.
        const mode: PassMode = if (dr.parallel_1pass and dr.probe == null)
            .parallel
        else if (n == 1 and dr.jacobi != null and dr.probe == null and steps >= 2)
            .jacobi
        else if (!allow_exit or dr.early_exit.threshold(n) == 0)
            .whole
        else if (dr.conditional != null and dr.use_graphs and dr.probe == null and
            e.ring != null and n * hidden * 4 <= e.ring.?.s.max_bytes)
            .conditional
        else
            .segmented;
        if (mode == .parallel) {
            try dr.launchParallel(timed, e, ch, cs, rings, n, steps);
            try e.s.synchronize();
            if (e.ring) |ring_comm| if (ring_comm.failure() != null) return error.RingFailed;
            const count = n * steps;
            const ids = std.mem.bytesAsSlice(i64, host[0 .. count * 8]);
            const probs = std.mem.bytesAsSlice(f32, host[count * 8 ..][0 .. count * 4]);
            if (allow_exit and dr.early_exit.threshold(n) > 0) {
                var survival: [draft.max_streams]f64 = @splat(1);
                @memset(dr.counts[0..n], 0);
                for (0..n) |i| @memset(&dr.confs[i], 0);
                for (0..steps) |k| {
                    var col_ids: [draft.max_streams]i64 = undefined;
                    var col_probs: [draft.max_streams]f32 = undefined;
                    for (0..n) |i| {
                        col_ids[i] = ids[i * steps + k];
                        col_probs[i] = probs[i * steps + k];
                    }
                    if (dr.recordStep(survival[0..n], col_ids[0..n], col_probs[0..n], k)) break;
                }
            } else {
                if (dr.calibration_log != null) for (0..n) |i| {
                    @memcpy(dr.raw_probs[i][0..steps], probs[i * steps ..][0..steps]);
                };
                @memset(dr.counts[0..n], steps);
                for (0..n) |i| for (0..steps) |k| dr.saveToken(i, k, ids[i * steps + k], probs[i * steps + k]);
            }
            var max_count: usize = 0;
            for (dr.counts[0..n]) |c| max_count = @max(max_count, c);
            if (n == 1) if (dr.frame_dumper) |*dumper| try dumper.record(e, dr.pred, q0[0], tokens[0]);
            if (timed) try dr.profile.?.finishDetailed(1, max_count, steps, .parallel, 1, 1, 0, 0);
            return;
        } else if (mode == .jacobi) {
            try dr.launchPass(timed, e, ch, cs, rings, 1, steps, 0);
            var cursor: JacobiCursor = .{ .prev = tokens[0] };
            var survival: [1]f64 = .{1};
            const do_exit = allow_exit and dr.early_exit.threshold(1) > 0;
            dr.counts[0] = 0;
            @memset(&dr.confs[0], 0);
            var ran_steps: usize = 0;
            var ran_mask: u8 = 0;
            var last_slot: usize = 1;
            var jacobi_hits: usize = 0;
            var jacobi_skips: usize = 0;
            const j = dr.jacobi.?;
            const host_prev = j.host_prev.slice(i64);
            const has_head_topk = if (dr.fast_head) |*head|
                @hasDecl(@TypeOf(head.*), "evalTop1WithRow1TopK") or @hasDecl(@TypeOf(head.*), "evalTopK")
            else
                true;
            while (cursor.slot <= steps) {
                var in_ids: [1 + jacobi_max]i64 = undefined;
                const m = cursor.inputs(steps, &in_ids);
                const slot = cursor.slot;
                const want_topk = slot + 1 < steps and m >= 2;
                @memcpy(host_prev[0..m], in_ids[0..m]);
                try prompt.upload(e, dr.prev, host_prev.ptr, m * 8);
                try dr.launchJacobi(timed, e, ch, cs, rings[36], slot, m, want_topk);
                try e.s.synchronize();
                if (e.ring) |ring_comm| if (ring_comm.failure() != null) return error.RingFailed;
                ran_steps += 1;
                ran_mask |= @as(u8, 1) << @intCast(slot - 1);
                last_slot = slot;

                const out_ids = std.mem.bytesAsSlice(i64, host[0 .. m * 8]);
                const out_probs = std.mem.bytesAsSlice(f32, host[m * 8 ..][0 .. m * 4]);
                const exact_tok = out_ids[0];
                const exact_prob = out_probs[0];
                if (do_exit) {
                    if (dr.recordStep(&survival, &.{exact_tok}, &.{exact_prob}, slot - 1)) break;
                } else {
                    if (dr.calibration_log != null) dr.raw_probs[0][slot - 1] = exact_prob;
                    dr.saveToken(0, slot - 1, exact_tok, exact_prob);
                    dr.counts[0] = slot;
                }

                if (m >= 2) {
                    if (JacobiCursor.winner(in_ids[0..m], exact_tok)) |win_row| {
                        jacobi_hits += 1;
                        jacobi_skips += 1;
                        const tok2 = out_ids[win_row];
                        const prob2 = out_probs[win_row];
                        if (do_exit) {
                            if (dr.recordStep(&survival, &.{tok2}, &.{prob2}, slot)) break;
                        } else {
                            if (dr.calibration_log != null) dr.raw_probs[0][slot] = prob2;
                            dr.saveToken(0, slot, tok2, prob2);
                            dr.counts[0] = slot + 1;
                        }
                        if (!dr.skip_hc_attn and slot + 2 <= steps) {
                            try copy(e, dr.cache + (slot + 1) * hd * 2, dr.keys + win_row * hd * 2, hd * 2);
                        }
                        cursor.slot = slot + 2;
                        cursor.prev = tok2;
                        cursor.num_guesses = 0;
                        continue;
                    }
                }

                cursor.slot = slot + 1;
                cursor.prev = exact_tok;
                if (want_topk) {
                    if (has_head_topk) {
                        const k_len: usize = j.k;
                        const lists = std.mem.bytesAsSlice(JacobiScore, host[Jacobi.host_offset..][0 .. 2 * k_len * @sizeOf(JacobiScore)]);
                        cursor.num_guesses = mergeGuesses(cursor.guesses[0..k_len], lists);
                    } else {
                        cursor.guesses[0] = out_ids[1];
                        cursor.num_guesses = 1;
                    }
                } else {
                    cursor.num_guesses = 0;
                }
            }
            if (dr.frame_dumper) |*dumper| try dumper.record(e, dr.pred, q0[0], tokens[0]);
            if (timed) try dr.profile.?.finishJacobi(ran_steps, dr.counts[0], steps, ran_mask, last_slot, jacobi_hits, jacobi_skips);
            return;
        } else if (mode == .conditional) {
            const use = try dr.launchConditional(e, ch, cs, rings, n, steps);
            if (timed) {
                dr.profile.?.graph(use);
                try dr.profile.?.fixed(.readback_end).record(e.s);
            }
            try e.s.synchronize();
            if (e.ring.?.failure() != null) return error.RingFailed;
            ran = try dr.readConditional(n, steps);
        } else if (mode == .segmented) {
            try dr.launchPass(timed, e, ch, cs, rings, n, steps, 0);
            var survival: [draft.max_streams]f64 = @splat(1);
            @memset(dr.counts[0..n], 0);
            for (0..n) |i| @memset(&dr.confs[i], 0);
            for (0..steps) |k| {
                try dr.launchPass(timed, e, ch, cs, rings, n, steps, k + 1);
                try e.s.synchronize();
                if (e.ring) |ring_comm| if (ring_comm.failure() != null) return error.RingFailed;
                const ids = std.mem.bytesAsSlice(i64, host[0 .. n * 8]);
                const probs = std.mem.bytesAsSlice(f32, host[n * 8 ..][0 .. n * 4]);
                if (dr.recordStep(survival[0..n], ids, probs, k)) {
                    if (timed) ran = k + 1;
                    break;
                }
            }
        } else {
            try dr.launchPass(timed, e, ch, cs, rings, n, steps, null);
            try e.s.synchronize();
            const count = n * steps;
            const ids = std.mem.bytesAsSlice(i64, host[0 .. count * 8]);
            const probs = std.mem.bytesAsSlice(f32, host[count * 8 ..][0 .. count * 4]);
            if (dr.calibration_log != null) for (0..n) |i| {
                @memcpy(dr.raw_probs[i][0..steps], probs[i * steps ..][0..steps]);
            };
            @memset(dr.counts[0..n], steps);
            for (0..n) |i| for (0..steps) |k| dr.saveToken(i, k, ids[i * steps + k], probs[i * steps + k]);
        }
        if (n == 1) if (dr.frame_dumper) |*dumper| try dumper.record(e, dr.pred, q0[0], tokens[0]);
        if (timed) try dr.profile.?.finish(ran, steps, mode);
    }

    // Rank order is fixed by gatherF32. Only raw gathered p_1 controls collectives.
    fn recordStep(dr: *Drafter, survival: []f64, ids: []align(1) const i64, probs: []align(1) const f32, k: usize) bool {
        if (dr.calibration_log != null) for (probs, 0..) |raw, i| {
            dr.raw_probs[i][k] = raw;
        };
        const threshold = dr.early_exit.threshold(survival.len);
        var sum: f64 = 0;
        var peak: f64 = 0;
        for (survival, ids, probs, 0..) |*p, token, raw, i| {
            if (p.* >= threshold) {
                dr.saveToken(i, k, token, raw);
                dr.counts[i] = k + 1;
            }
            // Keep the cumulative probability current even after this row's prefix closes.
            p.* *= raw;
            sum += p.*;
            peak = @max(peak, p.*);
        }
        return switch (dr.early_exit.mode) {
            .max => peak < threshold,
            .mean, .expected => sum / @as(f64, @floatFromInt(survival.len)) < threshold,
        };
    }
};

pub const CalibrationLog = struct {
    io: std.Io,
    file: ?std.Io.File, // null writes the same JSONL to the rank's stderr
    rounds: u64 = 0,

    pub fn open(io: std.Io, path: [*:0]const u8) !CalibrationLog {
        if (std.mem.eql(u8, std.mem.span(path), "stderr")) return .{ .io = io, .file = null };
        const fd = std.c.open(path, .{ .ACCMODE = .WRONLY, .CREAT = true, .APPEND = true, .CLOEXEC = true }, @as(c_uint, 0o600));
        if (fd < 0) return error.OpenCalibrationLog;
        return .{ .io = io, .file = .{ .handle = fd, .flags = .{ .nonblocking = false } } };
    }

    pub fn write(log: CalibrationLog, bytes: []const u8) !void {
        const dest = log.file orelse std.Io.File.stderr();
        try dest.writeStreamingAll(log.io, bytes);
    }

    pub fn close(log: CalibrationLog) void {
        if (log.file) |file| file.close(log.io);
    }

    // A later label is conditional on all earlier proposals matching. A pruned
    // suffix and the suffix after the first rejection have no observed labels.
    pub fn decisions(buf: []u8, round_id: u64, prompt_id: u64, raw: []const f32, drafts: []const u32, sampled: []const u32) ![]const u8 {
        var out: std.Io.Writer = .fixed(buf);
        for (raw, drafts, sampled, 0..) |p, token, target, k| {
            const accepted = token == target;
            try out.print("{{\"round\":{d},\"prompt_id\":\"{x:0>16}\",\"k\":{d},\"p_1\":{d},\"accepted\":{d}}}\n", .{ round_id, prompt_id, k, p, @intFromBool(accepted) });
            if (!accepted) break;
        }
        return out.buffered();
    }
};

/// Rank-0-only binary dumper of real backbone `final_norm` frames (`DFL2`, 61,456 B/record).
/// Format (little-endian, packed):
///   [0..4)     u32 magic = 0x44464C32 ("DFL2")
///   [4..12)    i64 anchor_pos (0-based token index where seq[anchor_pos] == anchor_id)
///   [12..16)   i32 anchor_id
///   [16..61456) bf16[6, 5120] final_norm
pub const FrameDumper = struct {
    pub const magic: u32 = 0x44464C32;
    pub const header_bytes: usize = 16;
    pub const payload_bytes: usize = block * h_bytes;
    pub const record_bytes: usize = header_bytes + payload_bytes;

    comptime {
        std.debug.assert(record_bytes == 61456);
    }

    gpa: std.mem.Allocator,
    io: std.Io,
    file: std.Io.File,
    max_records: u64,
    written: u64 = 0,
    buf: []u8,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, path: [*:0]const u8, max_records: u64) !FrameDumper {
        if (max_records == 0) return error.BadDFlySetting;
        const fd = std.c.open(path, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .CLOEXEC = true }, @as(c_uint, 0o600));
        if (fd < 0) return error.OpenFrameDump;
        errdefer _ = std.c.close(fd);
        const buf = try gpa.alloc(u8, record_bytes);
        return .{ .gpa = gpa, .io = io, .file = .{ .handle = fd, .flags = .{ .nonblocking = false } }, .max_records = max_records, .buf = buf };
    }

    pub fn formatHeader(dst: *[header_bytes]u8, anchor_pos: i64, anchor_id: i32) void {
        std.mem.writeInt(u32, dst[0..4], magic, .little);
        std.mem.writeInt(i64, dst[4..12], anchor_pos, .little);
        std.mem.writeInt(i32, dst[12..16], anchor_id, .little);
    }

    pub fn writeRecord(dumper: *FrameDumper, anchor_pos: i64, anchor_id: i32, payload: []const u8) !void {
        if (dumper.written >= dumper.max_records) return;
        if (payload.len != payload_bytes) return error.BadFramePayload;
        formatHeader(dumper.buf[0..header_bytes], anchor_pos, anchor_id);
        @memcpy(dumper.buf[header_bytes..], payload);
        try dumper.file.writeStreamingAll(dumper.io, dumper.buf);
        dumper.written += 1;
        if (dumper.written == dumper.max_records) {
            std.log.info("dfly2: frame dumper reached max_records={d}", .{dumper.max_records});
        }
    }

    pub fn record(dumper: *FrameDumper, e: *const Engine, pred: u64, anchor_pos: i64, anchor_id: i64) !void {
        if (dumper.written >= dumper.max_records) return;
        formatHeader(dumper.buf[0..header_bytes], anchor_pos, @intCast(anchor_id));
        try e.d.check(e.d.api.cuMemcpyDtoH_v2(dumper.buf[header_bytes..].ptr, pred, payload_bytes), "cuMemcpyDtoH(frame_dump)");
        try dumper.file.writeStreamingAll(dumper.io, dumper.buf);
        dumper.written += 1;
        if (dumper.written == dumper.max_records) {
            std.log.info("dfly2: frame dumper reached max_records={d}", .{dumper.max_records});
        }
    }

    pub fn close(dumper: *FrameDumper) void {
        dumper.file.close(dumper.io);
        dumper.gpa.free(dumper.buf);
    }
};

// Offline fixture runner. Only a fresh, dedicated Model is used for TP2 replay.
const TensorInfo = struct { file: []const u8, shape: []const usize, dtype: []const u8, nbytes: usize, sha256: []const u8 };
const Manifest = struct { format: u32, endian: []const u8, tensors: std.json.ArrayHashMap(TensorInfo) };
const Fixture = struct {
    a: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
    meta: Manifest,

    fn open(a: std.mem.Allocator, io: std.Io, dir: []const u8) !Fixture {
        const json = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ dir, "manifest.json" }), a, .limited(1 << 20));
        const meta = try std.json.parseFromSliceLeaky(Manifest, a, json, .{ .ignore_unknown_fields = true });
        if (meta.format != 1 or !std.mem.eql(u8, meta.endian, "little")) return error.BadFixture;
        return .{ .a = a, .io = io, .dir = dir, .meta = meta };
    }
    fn read(f: Fixture, name: []const u8, dtype: []const u8, shape: []const usize) ![]align(8) u8 {
        const info = f.meta.tensors.map.get(name) orelse return error.MissingFixtureTensor;
        if (!std.mem.eql(usize, info.shape, shape) or !std.mem.eql(u8, info.dtype, dtype)) return error.BadFixtureShape;
        const width: usize = if (std.mem.eql(u8, dtype, "bfloat16")) 2 else if (std.mem.eql(u8, dtype, "int64")) 8 else if (std.mem.eql(u8, dtype, "uint8")) 1 else if (std.mem.eql(u8, dtype, "int32") or std.mem.eql(u8, dtype, "float32")) 4 else return error.BadFixtureType;
        var size = width;
        for (shape) |dim| size = try std.math.mul(usize, size, dim);
        if (size != info.nbytes or size > 256 << 20 or !std.mem.eql(u8, std.fs.path.basename(info.file), info.file)) return error.BadFixture;
        const data = try std.Io.Dir.cwd().readFileAllocOptions(f.io, try std.fs.path.join(f.a, &.{ f.dir, info.file }), f.a, .limited(size + 1), .@"8", null);
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(data, &digest, .{});
        if (data.len != size or !std.mem.eql(u8, &std.fmt.bytesToHex(digest, .lower), info.sha256)) return error.BadFixtureDigest;
        return data;
    }
};

const Comparison = struct {
    max_abs: f64,
    cosine: f64,
    fn pass(c: Comparison) bool {
        return std.math.isFinite(c.cosine) and c.cosine >= 0.9999;
    }
};

fn compareBf16(want: []const u8, got: []const u8) !Comparison {
    return compareFloats(u16, want, got);
}

fn compareFloats(comptime T: type, want: []const u8, got: []const u8) !Comparison {
    if (want.len != got.len or got.len % @sizeOf(T) != 0 or got.len == 0) return error.BadFixtureShape;
    var xx: f64 = 0;
    var yy: f64 = 0;
    var xy: f64 = 0;
    var largest: f64 = 0;
    for (std.mem.bytesAsSlice(T, want), std.mem.bytesAsSlice(T, got)) |a, b| {
        const x: f64 = if (T == u16) @as(f32, @bitCast(@as(u32, a) << 16)) else a;
        const y: f64 = if (T == u16) @as(f32, @bitCast(@as(u32, b) << 16)) else b;
        if (!std.math.isFinite(x) or !std.math.isFinite(y)) return .{ .max_abs = std.math.inf(f64), .cosine = std.math.nan(f64) };
        xx += x * x;
        yy += y * y;
        xy += x * y;
        largest = @max(largest, @abs(x - y));
    }
    return .{ .max_abs = largest, .cosine = if (xx == 0 or yy == 0) @floatFromInt(@intFromBool(xx == yy)) else xy / @sqrt(xx * yy) };
}

const FixtureProbe = struct {
    f: Fixture,
    e: *const Engine,
    batch: usize,
    failed: bool = false,
    count: usize = 0,

    fn check(ctx: *anyopaque, point: Point, index: usize, ptr: u64, size: usize) anyerror!void {
        const p: *FixtureProbe = @ptrCast(@alignCast(ctx));
        const name = switch (point) {
            .fusion => "step_inputs",
            .layer => try std.fmt.allocPrint(p.f.a, "layer_{d}_out", .{index}),
            .final_norm => "final_norm",
            .correction => try std.fmt.allocPrint(p.f.a, "corr_step_{d}_out", .{index}),
            .tokens => "draft_tokens",
        };
        const b = p.batch;
        const shape: []const usize = switch (point) {
            .fusion, .layer, .final_norm => &.{ b, block, hidden },
            .correction => &.{ b, hidden },
            .tokens => &.{ b, steps_max },
        };
        const want = try p.f.read(name, if (point == .tokens) "int64" else "bfloat16", shape);
        if (want.len != size) return error.BadFixtureShape;
        const got = try p.f.a.alloc(u8, size);
        try p.e.s.synchronize();
        try p.e.d.check(p.e.d.api.cuMemcpyDtoH_v2(got.ptr, ptr, size), "cuMemcpyDtoH");
        if (point == .tokens) {
            var hits: usize = 0;
            for (std.mem.bytesAsSlice(i64, got), std.mem.bytesAsSlice(i64, want)) |x, y| hits += @intFromBool(x == y);
            std.debug.print("rank={d} {s} {s} top1={d}/{d}\n", .{ p.e.comm.rank, p.f.dir, name, hits, size / 8 });
            p.failed = p.failed or hits != size / 8;
        } else {
            var max_abs: f64 = 0;
            var min_cos: f64 = 1;
            for (0..size / h_bytes) |r| {
                const c = try compareBf16(want[r * h_bytes ..][0..h_bytes], got[r * h_bytes ..][0..h_bytes]);
                max_abs = @max(max_abs, c.max_abs);
                min_cos = if (std.math.isFinite(c.cosine)) @min(min_cos, c.cosine) else c.cosine;
                p.failed = p.failed or !c.pass();
            }
            std.debug.print("rank={d} {s} {s} max_abs={d:.8} min_row_cosine={d:.9}\n", .{ p.e.comm.rank, p.f.dir, name, max_abs, min_cos });
        }
        p.count += 1;
    }
};

// Fixture rows end at anchor - 1; a shorter stream has padding on the left.
fn fixtureRingSlot(anchor: usize, window: usize, row: usize) ?usize {
    const age = window - row;
    return if (age <= anchor) (anchor - age) % (128 + prompt.ring_extra) else null;
}

test "chronological fixture rows skip left padding and wrap at physical ring slot 144" {
    try std.testing.expectEqual(null, fixtureRingSlot(44, 47, 2));
    try std.testing.expectEqual(0, fixtureRingSlot(44, 47, 3).?);
    try std.testing.expectEqual(43, fixtureRingSlot(44, 47, 46).?);
    try std.testing.expectEqual(18, fixtureRingSlot(146, 128, 0).?);
    try std.testing.expectEqual(143, fixtureRingSlot(146, 128, 125).?);
    try std.testing.expectEqual(0, fixtureRingSlot(146, 128, 126).?);
    try std.testing.expectEqual(1, fixtureRingSlot(146, 128, 127).?);
}

fn replayFixture(m: *@import("model.zig").Model, f: Fixture, b: usize, length: usize) !bool {
    const e = &m.eng;
    const dr = &m.dfly.?;
    const anchors = std.mem.bytesAsSlice(i64, try f.read("anchor_ids", "int64", &.{b}));
    const pos = std.mem.bytesAsSlice(i64, try f.read("anchor_pos", "int64", &.{b}));
    const hs = try f.read("prev_hidden", "bfloat16", &.{ b, hidden });
    const win = @min(length, 128);
    const ring = try f.read("rings", "bfloat16", &.{ 3, b, win, hd });
    const plane = try f.read("plane", "bfloat16", &.{ b, length, hd });
    const kk: usize = if (length > 128) picks else 0;
    const idx = try f.read("indices", "int64", &.{ 3, b, kk });
    const stride = std.mem.alignForward(usize, length, 2048);
    // Reuse each (batch,steps) graph with new physical slot mappings.
    const slots: [4]i64 = if (length > 2048) .{ 3, 2, 1, 0 } else .{ 0, 1, 2, 3 };
    // Mix owners in the B=4 cases, using distinct extents on each rank.
    const rs = 128 + prompt.ring_extra;
    var row_ids = try f.a.alloc(i64, length);
    var tmp = try cuda.DeviceBuffer.alloc(e.d, length * hd * 2);
    defer tmp.free();
    var addresses = try cuda.DeviceBuffer.alloc(e.d, length * 8);
    defer addresses.free();
    defer e.s.synchronize() catch {};
    for (pos, 0..) |q, s| {
        if (q < 1 or q > length or q != length - s or anchors[s] < 0 or anchors[s] >= e.c.vocab) return error.BadFixture;
        const base = if (e.kv) |kv| (s % 2) * kv.sh.part + (s / 2) * stride else s * stride;
        if (base + length > m.pool_cap) return error.BadFixture;
        const slot: usize = @intCast(slots[s]);
        dr.target.bind(slot, base);
        dr.target.pos[slot] = q - 1;
        try prompt.upload(e, dr.target.hiddenRow(slot), hs[s * h_bytes ..].ptr, h_bytes);
        for (C.layers, 0..) |layer, j| {
            const ix = dr.target.indices(slot) + j * idx_bytes;
            try prompt.fill(e, ix, 0xff, idx_bytes);
            if (kk != 0) try prompt.upload(e, ix, idx[(j * b + s) * kk * 8 ..].ptr, kk * 8);
            for (0..win) |t| {
                const ring_row = fixtureRingSlot(@intCast(q), win, t) orelse continue;
                const at = (slot * rs + ring_row) * hd * 2;
                try prompt.upload(e, m.rings[layer] + at, ring[((j * b + s) * win + t) * hd * 2 ..].ptr, hd * 2);
            }
        }
        if (e.kv) |kv| if (kv.sh.owner(base) != m.rank) continue;
        const local = if (e.kv) |kv| kv.sh.local(base) else base;
        for (0..length) |p| row_ids[p] = @intCast(local + p);
        try prompt.upload(e, addresses.ptr, row_ids.ptr, length * 8);
        try prompt.upload(e, tmp.ptr, plane[s * length * hd * 2 ..].ptr, length * hd * 2);
        try attn.fp4Store(e.t, tmp.ptr, hd, m.caches.comp_codes[20], m.caches.comp_scales[20], addresses.ptr, length, hd, 16, true);
    }
    var probe: FixtureProbe = .{ .f = f, .e = e, .batch = b };
    dr.probe = .{ .ctx = &probe, .read = FixtureProbe.check };
    defer dr.probe = null;
    try m.pass(anchors, pos, slots[0..b], steps_max, false);
    dr.probe = null;
    var passed = !probe.failed and probe.count == 11;
    const gold = std.mem.bytesAsSlice(i64, try f.read("draft_tokens", "int64", &.{ b, steps_max }));
    const graphs = dr.use_graphs;
    defer dr.use_graphs = graphs;
    for (1..steps_max + 1) |steps| {
        dr.use_graphs = false;
        {
            // Compare the captured candidate with serial, full-width Q/K on
            // the same resident weights, including every confidence bit.
            const qk = dr.qkv_prebatch;
            const overlap = dr.step_overlap;
            const jac = dr.jacobi;
            const fuse = dr.fuse_step;
            defer dr.qkv_prebatch = qk;
            defer dr.step_overlap = overlap;
            defer dr.jacobi = jac;
            defer dr.fuse_step = fuse;
            if (graphs) {
                dr.qkv_prebatch = null;
                dr.step_overlap = false;
                dr.jacobi = null;
                dr.fuse_step = false;
            }
            try m.pass(anchors, pos, slots[0..b], steps, false);
        }
        const eager_ids = dr.drafts;
        const eager_probs = dr.confs;
        if (graphs) {
            dr.use_graphs = true;
            @memset(dr.host_result.bytes, 0xa5);
            try prompt.fill(e, dr.result, 0xa5, b * steps * 12);
            try m.pass(anchors, pos, slots[0..b], steps, false);
        }
        var hits: usize = 0;
        var identical = true;
        for (0..b) |i| {
            for (0..steps) |k| {
                hits += @intFromBool(dr.drafts[i][k] == gold[i * steps_max + k]);
                identical = identical and dr.drafts[i][k] == eager_ids[i][k] and
                    @as(u32, @bitCast(dr.confs[i][k])) == @as(u32, @bitCast(eager_probs[i][k]));
            }
        }
        if (dr.early_exit.threshold(b) > 0) {
            const conditional = dr.conditional;
            defer dr.conditional = conditional;
            const log = dr.calibration_log;
            defer dr.calibration_log = log;
            dr.calibration_log = .{ .io = m.io, .file = null };
            var reference_counts: @TypeOf(dr.counts) = undefined;
            var reference_raw: @TypeOf(dr.raw_probs) = undefined;
            for ([_]enum { eager, segmented, conditional }{ .eager, .segmented, .conditional }) |mode| {
                if (mode != .eager and !graphs) continue;
                if (mode == .conditional and conditional == null) continue;
                dr.use_graphs = mode != .eager;
                dr.conditional = if (mode == .conditional) conditional else null;
                dr.raw_probs = @splat(@splat(-1));
                @memset(dr.host_result.bytes, 0xa5);
                try m.pass(anchors, pos, slots[0..b], steps, true);
                if (mode == .eager) {
                    @memcpy(reference_counts[0..b], dr.counts[0..b]);
                    @memcpy(reference_raw[0..b], dr.raw_probs[0..b]);
                } else {
                    identical = identical and std.mem.eql(usize, reference_counts[0..b], dr.counts[0..b]) and
                        std.mem.eql(u8, std.mem.sliceAsBytes(reference_raw[0..b]), std.mem.sliceAsBytes(dr.raw_probs[0..b]));
                }
                for (0..b) |i| {
                    const reached = dr.counts[i];
                    identical = identical and reached > 0 and reached <= steps and
                        std.mem.eql(i64, dr.drafts[i][0..reached], eager_ids[i][0..reached]) and
                        std.mem.eql(f32, dr.confs[i][0..reached], eager_probs[i][0..reached]) and
                        std.mem.allEqual(f32, dr.confs[i][reached..], 0);
                }
            }
        }
        passed = passed and identical and hits == b * steps;
        std.debug.print("rank={d} B={d} L={d} steps={d} graphs={} top1={d}/{d} matches_eager={}\n", .{ m.rank, b, length, steps, graphs, hits, b * steps, identical });
    }
    if (graphs and dr.early_exit.threshold(b) > 0) {
        // Compare equal work on a TP2 fixture. Both modes reuse their cached graphs.
        const exit = dr.early_exit;
        defer dr.early_exit = exit;
        const conditional = dr.conditional;
        defer dr.conditional = conditional;
        dr.conditional = null;
        dr.early_exit = try EarlyExit.init(@tagName(exit.mode), std.math.floatMin(f64), std.math.floatMin(f64));
        dr.use_graphs = true;
        var times: [2][5]u64 = undefined;
        for (0..6) |trial| for (0..2) |j| {
            const mode = (j + trial) % 2;
            const start = m.now();
            try m.pass(anchors, pos, slots[0..b], steps_max, mode == 1);
            if (trial != 0) times[mode][trial - 1] = m.now() - start;
            for (0..b) |i| passed = passed and dr.counts[i] == steps_max and
                std.mem.eql(i64, dr.drafts[i][0..steps_max], gold[i * steps_max ..][0..steps_max]);
        };
        for (&times) |*samples| std.mem.sort(u64, samples, {}, std.sort.asc(u64));
        std.debug.print("rank={d} B={d} L={d} five-step fixture median ns whole={d} segmented={d}\n", .{ m.rank, b, length, times[0][2], times[1][2] });
    }
    return passed;
}

// Run the same Zig launch bindings against Track A's single-rank fixtures on an sm_75 workstation.
const Component = struct {
    f: Fixture,
    pool: *prompt.Arena,
    stream: cuda.Stream,
    failed: bool = false,

    fn device(c: *Component, name: []const u8, dtype: []const u8, shape: []const usize) !u64 {
        const data = try c.f.read(name, dtype, shape);
        const ptr = try c.pool.take(data.len);
        const d = c.pool.d;
        try d.check(d.api.cuMemcpyHtoD_v2(ptr, data.ptr, data.len), "cuMemcpyHtoD");
        return ptr;
    }

    fn check(c: *Component, name: []const u8, dtype: []const u8, shape: []const usize, ptr: u64) !void {
        const want = try c.f.read(name, dtype, shape);
        const got = try c.f.a.alignedAlloc(u8, .@"8", want.len);
        try c.stream.synchronize();
        try c.pool.d.check(c.pool.d.api.cuMemcpyDtoH_v2(got.ptr, ptr, got.len), "cuMemcpyDtoH");
        const result = if (std.mem.eql(u8, dtype, "bfloat16")) try compareBf16(want, got) else try compareFloats(f32, want, got);
        std.debug.print("{s} max_abs={d} cosine={d:.17}\n", .{ name, result.max_abs, result.cosine });
        c.failed = c.failed or !result.pass();
    }
};

// The workstation has one GPU. Exercise the graph cache, branch/join and
// the mapped TP2 decision readback locally using rank-ordered Top1 records.
fn checkGraphPieces(comptime rows: usize, c: *Component, kernels: *const mx.Kernels) !void {
    const d = c.pool.d;
    var sync = try @import("tfq3.zig").Side.init(d);
    defer sync.deinit();
    var mapped = try cuda.HostBuffer.allocMapped(d, rows * (12 + hidden * 4));
    defer mapped.free();
    const host = try mapped.device();
    const normalized = host + rows * 12;
    const activated = normalized + rows * h_bytes;
    const data = try c.pool.take(rows * hidden * 4);
    const gathered = try c.pool.take(2 * rows * 16);
    const prev = try c.pool.take(rows * 8);
    var jit_log: [2048]u8 = undefined;
    var glue = try cuda.Module.loadPtx(d, glue_ptx, &jit_log);
    defer glue.unload();
    const choose = try glue.function("choose_token");
    // Feed deterministic TP2 records to the real choose kernel. Both physical
    // ranks obtain p1 ~= 0.3033, so a 0.15 threshold crosses on the second step.
    var dr: Drafter = undefined;
    dr.early_exit = try EarlyExit.init(null, 0.15, 0.15);
    dr.conf_a = 1;
    dr.conf_b = 0;
    dr.probe = null;
    dr.calibration_log = null;
    try dr.enableProfile(d);
    defer dr.profile.?.deinit();
    var graphs: DFlyPassGraphs = .{ .gpa = c.f.a };
    defer graphs.deinit();

    const Emit = struct {
        s: cuda.Stream,
        side: @import("tfq3.zig").Side,
        k: *const mx.Kernels,
        choose: cuda.Function,
        x: u64,
        norm: u64,
        act: u64,
        gathered: u64,
        prev: u64,
        out: u64,

        fn pieces(t: @This(), dr_: *Drafter, steps: usize, slot: ?usize) !void {
            if (slot == null or slot.? == 0) {
                try dr_.markFixed(t.s, .backbone_start);
                try t.s.d.check(t.s.d.api.cuMemsetD32Async(t.x, 0x3f803f80, rows * hidden, t.s.handle), "cuMemsetD32Async");
                try dr_.markFixed(t.s, .backbone_end);
                try t.s.d.check(t.s.d.api.cuMemsetD8Async(t.prev, 0, rows * 8, t.s.handle), "cuMemsetD8Async");
                try dr_.markFixed(t.s, .seed_end);
                if (slot != null) return;
            }
            for ((slot orelse 1)..(slot orelse steps) + 1) |j| {
                try dr_.markStep(t.s, j, .correction);
                try t.side.fork.record(t.s);
                try t.side.s.wait(t.side.fork);
                try t.k.dflashNorm(t.side.s, t.x, t.x, t.norm, rows, hidden, hidden, hidden, 1e-20);
                try t.side.join.record(t.side.s);
                try t.k.siluMul(t.s, t.x, t.x, t.x, t.x, t.act, rows, hidden, false);
                try t.s.wait(t.side.join);
                try dr_.markStep(t.s, j, .head);
                try mx.run(t.choose, t.s, 1, 1, 32, 0, .{ t.gathered, t.prev, t.out, t.out + rows * 8, @as(u32, 1), @as(u32, rows) });
                try dr_.markStep(t.s, j, .end);
            }
            if (slot == null) try dr_.markFixed(t.s, .readback_end);
        }

        fn launch(t: @This(), dr_: *Drafter, cache: *DFlyPassGraphs, steps: usize, slot: ?usize) !void {
            if (!dr_.use_graphs) return t.pieces(dr_, steps, slot);
            dr_.profile.?.graph(try cache.run(t.s, DFlyPassGraphs.Key.forPass(rows, steps, slot, 0, true), pieces, .{ t, dr_, steps, slot }));
        }
    };
    const t: Emit = .{ .s = c.stream, .side = sync, .k = kernels, .choose = choose, .x = data, .norm = normalized, .act = activated, .gathered = gathered, .prev = prev, .out = host };
    var records: [2][rows]extern struct { max: f32, id: i32, lse: f32, reserved: u32 } = undefined;
    const p = &dr.profile.?;
    for (0..50) |trial| {
        for (&records, 0..) |*rank_records, rank| for (rank_records, 0..) |*record, i| {
            record.* = .{ .max = if (rank == (trial + i) % 2) 0 else -1, .id = @intCast(rank * 100 + i), .lse = 0.5, .reserved = 0 };
        };
        try d.check(d.api.cuMemcpyHtoDAsync_v2(gathered, &records, @sizeOf(@TypeOf(records)), c.stream.handle), "cuMemcpyHtoDAsync");
        @memset(mapped.bytes, 0xa5);
        dr.use_graphs = trial != 0;
        const segmented = trial >= 3;
        const steps: usize = if (segmented and trial % 2 == 0) 4 else 5;
        const tokens = mapped.slice(i64)[0..rows];
        const probs = std.mem.bytesAsSlice(f32, mapped.bytes[rows * 8 ..][0 .. rows * 4]);
        try p.fixed(.total_start).record(c.stream);
        var ran = steps;
        if (segmented) {
            var survival: [rows]f64 = @splat(1);
            try t.launch(&dr, &graphs, steps, 0);
            for (0..steps) |k| {
                try t.launch(&dr, &graphs, steps, k + 1);
                try c.stream.synchronize();
                if (dr.recordStep(&survival, tokens, probs, k)) {
                    ran = k + 1;
                    break;
                }
            }
            if (ran != 2 or !std.mem.allEqual(usize, dr.counts[0..rows], 2)) return error.DFlyDecisionMismatch;
        } else {
            try t.launch(&dr, &graphs, steps, null);
            try c.stream.synchronize();
        }
        for (tokens, probs, 0..) |token, prob, i| if (token != (trial + i) % 2 * 100 + i or !(prob > 0.3032 and prob < 0.3034)) return error.DFlyDecisionMismatch;
        const bf16 = std.mem.bytesAsSlice(u16, mapped.bytes[rows * 12 ..]);
        if (!std.mem.allEqual(u16, bf16[0 .. rows * hidden], 0x3f80) or
            !std.mem.allEqual(u16, bf16[rows * hidden ..], 0x4061)) return error.DFlyEpilogueMismatch;
        // A cached graph must overwrite the timestamps *after* this launch's start.
        for ([_]cuda.Event{ p.fixed(.backbone_start), p.fixed(.backbone_end), p.fixed(.seed_end), p.stepEvent(ran, .end) }) |ev| {
            if (try cuda.Event.elapsedMs(p.fixed(.total_start), ev) < 0) return error.StaleDFlyProfile;
        }
        try p.finish(ran, steps, if (segmented) .segmented else .whole);
        if (trial == 48 and (p.window.hits != 135 or p.window.misses != 5 or p.window.exits != 46 or p.window.steps != 107 or
            !(p.window.backbone_ms > 0 and p.window.correction_ms > 0 and p.window.head_ms > 0 and p.window.total_ms > 0))) return error.BadDFlyProfile;
    }
    if (p.rounds != 50 or p.window.steps != 0 or graphs.map.count() != 5) return error.BadDFlyProfile;
    if (rows == 4) {
        // Three weak prefixes and one strong prefix from identical rank-ordered
        // gathers. Replay the same five graph segments with both stop rules.
        for (&records[0], &records[1], 0..) |*left, *right, i| {
            left.* = .{ .max = 0, .id = @intCast(i), .lse = if (i == 3) 0.125 else 2.3, .reserved = 0 };
            right.* = .{ .max = -20, .id = @intCast(100 + i), .lse = -19, .reserved = 0 };
        }
        try d.check(d.api.cuMemcpyHtoDAsync_v2(gathered, &records, @sizeOf(@TypeOf(records)), c.stream.handle), "cuMemcpyHtoDAsync");
        for ([_]EarlyExit.Mode{ .expected, .max }, [_]usize{ 1, 5 }) |mode, want| {
            dr.early_exit = .{ .mode = mode, .batch_p = 0.30 };
            var survival: [rows]f64 = @splat(1);
            try t.launch(&dr, &graphs, steps_max, 0);
            for (0..steps_max) |k| {
                try t.launch(&dr, &graphs, steps_max, k + 1);
                try c.stream.synchronize();
                const ids = mapped.slice(i64)[0..rows];
                for (ids, 0..) |id, i| if (id != i) return error.DFlyDecisionMismatch;
                const probs = std.mem.bytesAsSlice(f32, mapped.bytes[rows * 8 ..][0 .. rows * 4]);
                if (dr.recordStep(&survival, ids, probs, k)) break;
            }
            if (!std.mem.eql(usize, dr.counts[0..rows], &.{ 1, 1, 1, want })) return error.DFlyDecisionMismatch;
        }
        std.debug.print("DFly2 B=4 mixed gathered confidence: expected=1 step, max=5 steps, top1 exact\n", .{});
    }
    std.debug.print("DFly2 B={d} fused epilogues, side stream, profiled eager/capture/replay exact; segmented exit at 2 steps, 138 hits/5 misses in 50 rounds\n", .{rows});
}

fn checkKernels(init: std.process.Init, root: []const u8, moe_path: []const u8, attention_path: []const u8) !bool {
    const a = init.arena.allocator();
    var d = try cuda.Driver.open();
    defer d.close();
    var ctx = try cuda.Context.init(&d, 0);
    defer ctx.deinit();
    var s = try cuda.Stream.init(&d, true);
    defer s.deinit();
    var pool = try prompt.Arena.init(&d, 64 << 20);
    defer pool.deinit();
    var kernels = try mx.Kernels.load(&d, try std.Io.Dir.cwd().readFileAllocOptions(init.io, moe_path, a, .limited(1 << 26), .@"16", null), try std.Io.Dir.cwd().readFileAllocOptions(init.io, attention_path, a, .limited(1 << 26), .@"16", null), null);
    defer kernels.unload();
    var c: Component = .{ .f = try Fixture.open(a, init.io, try std.fs.path.join(a, &.{ root, "mxfp4_moe_fixture" })), .pool = &pool, .stream = s };
    try checkGraphPieces(1, &c, &kernels);
    try checkGraphPieces(4, &c, &kernels);
    const w: mx.Packed = .{
        .gu_codes = try c.device("gate_up_codes", "uint8", &.{ 4, inter, 20, 2, 128 }),
        .gu_scales = try c.device("gate_up_scales", "uint8", &.{ 4, inter, 20, 2, 8 }),
        .down_codes = try c.device("down_codes", "uint8", &.{ 4, hidden, inter / 2 }),
        .down_scales = try c.device("down_scales", "uint8", &.{ 4, hidden, inter / 32 }),
    };
    for ([_]usize{ 6, 24 }) |r| {
        const x = try c.device(try std.fmt.allocPrint(a, "R{d}_x", .{r}), "bfloat16", &.{ r, hidden });
        const ids = try c.device(try std.fmt.allocPrint(a, "R{d}_pick", .{r}), "int32", &.{ r, 3 });
        const prob = try c.device(try std.fmt.allocPrint(a, "R{d}_route", .{r}), "float32", &.{ r, 3 });
        const act = try pool.take(r * 3 * inter * 2);
        const out = try pool.take(r * hidden * 4);
        const work = try pool.take(r * 3 * 8);
        const partial = try pool.take(r * 3 * hidden * 4);
        try kernels.experts(s, w, r, x, ids, prob, 3, 3, act, 0, out);
        try c.check(try std.fmt.allocPrint(a, "R{d}_gate_up_bf16", .{r}), "bfloat16", &.{ r, 3, inter }, act);
        try c.check(try std.fmt.allocPrint(a, "R{d}_down_fp32", .{r}), "float32", &.{ r, hidden }, out);
        try kernels.expertsGrouped(s, w, r, x, ids, prob, 3, 3, act, work, partial, 0, out, null);
        try c.check(try std.fmt.allocPrint(a, "R{d}_gate_up_bf16", .{r}), "bfloat16", &.{ r, 3, inter }, act);
        try c.check(try std.fmt.allocPrint(a, "R{d}_down_fp32", .{r}), "float32", &.{ r, hidden }, out);
    }
    c.f = try Fixture.open(a, init.io, try std.fs.path.join(a, &.{ root, "dfly2_attn_fixture" }));
    const out = try pool.take(6 * heads * hd * 2);
    try mx.run(kernels.reduce, s, 6, heads, 128, 0, .{ try c.device("pm", "float32", &.{ 6, 2, 8, 16 }), try c.device("pl", "float32", &.{ 6, 2, 8, 16 }), try c.device("po", "float32", &.{ 6, 2, 8, 16, hd }), try c.device("q", "bfloat16", &.{ 6, heads, hd }), try c.device("kv_blk", "bfloat16", &.{ 1, 6, hd }), try c.device("attn_sink", "float32", &.{heads}), out, @as(i32, 8) });
    try c.check("merged", "bfloat16", &.{ 6, heads, hd }, out);
    const keys = try c.device("cache", "bfloat16", &.{ 2, 6, hd });
    const alive = try c.device("alive", "uint8", &.{2});
    const rel = try c.device("rel_bias", "float32", &.{ heads, 16 });
    const sink = try c.device("block_sink", "float32", &.{heads});
    const bias = try c.device("gate_bias", "float32", &.{ heads, 16 });
    for (0..steps_max) |i| {
        const q = try c.device(try std.fmt.allocPrint(a, "k{d}_q", .{i}), "bfloat16", &.{ 2, heads, hd });
        const read = try c.device(try std.fmt.allocPrint(a, "k{d}_ctx", .{i}), "bfloat16", &.{ 2, heads, hd });
        const g = try c.device(try std.fmt.allocPrint(a, "k{d}_gate_logits", .{i}), "bfloat16", &.{ 2, heads });
        try mx.run(kernels.gated, s, 2, heads, 128, 0, .{ q, keys, read, alive, rel, sink, g, bias, out, @as(i32, 6), @as(i32, @intCast(i + 1)), @as(i32, 0) });
        try c.check(try std.fmt.allocPrint(a, "k{d}_out", .{i}), "bfloat16", &.{ 2, heads, hd }, out);
    }
    return !c.failed;
}

// Load only the probed matrices on a single GPU. The engine and this check use
// the same shard transforms, output types, stream bindings and graph cache.
const W8Probe = struct {
    dr: *Drafter,
    blas: *const Blas,
    s: cuda.Stream,
    side: @import("tfq3.zig").Side,
    gate: weights.DenseWeight,
    split_gate: weights.DenseWeight,
    shared_expert: ?weights.DFlySharedExpert,
    wo: weights.DenseWeight,
    x: u64,
    h: u64,
    e: u64,
    wo_x: u64,
    pre: u64,
    out: u64,

    const n = 2560;
    const split_offset = 4 * n * 4;
    const wo_offset = split_offset + 4 * n * 2;
    const shared_offset = wo_offset + 4 * 4096 * 2;

    fn emit(t: W8Probe, first: usize, rows: usize, slot: ?usize) !void {
        const pre = t.pre + first * n * 4;
        if (slot == null or slot.? == 0) {
            try t.side.fork.record(t.s);
            try t.side.s.wait(t.side.fork);
            try t.dr.woAStrided(t.side.s, t.blas, t.wo_x + first * 4 * 4096 * 2, t.wo, t.out + wo_offset + first * 4096 * 2, rows);
            if (t.shared_expert) |w| try t.dr.sharedExpert(t.side.s, t.blas, t.h + first * h_bytes, t.out + shared_offset + first * hidden * 4, w, rows);
            try t.side.join.record(t.side.s);
            try t.dr.linearDense(t.s, t.blas, t.x + first * 2 * h_bytes, t.gate, t.out + first * n * 4, rows, 2 * hidden, n, true);
            try t.dr.linearDense(t.s, t.blas, t.h + first * h_bytes, t.split_gate, pre, rows, hidden, n, true);
            try t.s.wait(t.side.join);
        }
        if (slot == null or slot.? == 1) {
            const residual = try t.dr.linearDenseAdd(t.s, t.blas, t.e + first * h_bytes, t.split_gate.embeddingHalf(n, hidden), pre, t.out + split_offset + first * n * 2, rows, hidden, n);
            if (residual != 0) return error.ExpectedW8A16;
        }
    }
};

fn checkW8A16(init: std.process.Init, shard_path: []const u8, fixtures: []const u8, image: []const u8, oracle: ?[]const u8) !bool {
    const a = init.arena.allocator();
    var shard_file = try weights.DFlyShard.open(a, init.io, shard_path, 0);
    defer shard_file.file.close(init.io);
    if (shard_file.quant_w8a16 == .none) return error.ExpectedW8A16;
    var d = try cuda.Driver.open();
    defer d.close();
    var ctx = try cuda.Context.init(&d, 0);
    defer ctx.deinit();
    var s = try cuda.Stream.init(&d, true);
    defer s.deinit();
    var pool = try prompt.Arena.init(&d, 64 << 20);
    defer pool.deinit();
    var blas = try Blas.open(s, try pool.take(Blas.workspace_bytes));
    defer blas.close();
    var side = try @import("tfq3.zig").Side.init(&d);
    defer side.deinit();
    var dr: Drafter = undefined;
    dr.k.w8a16 = try mx.W8A16Kernels.load(&d, try std.Io.Dir.cwd().readFileAllocOptions(init.io, image, a, .limited(1 << 26), .@"16", null));
    defer dr.k.w8a16.?.module.unload();
    const kernels = dr.k.w8a16.?;
    std.debug.print("W8A16 resident blocks/SM linear={d} add={d} wo_a={d}\n", .{ try kernels.linear.occupancy(256, 0), try kernels.linear_add.occupancy(256, 0), try kernels.wo_a.occupancy(256, 0) });

    var owner: weights.Weights = .{ .gpa = a };
    defer owner.deinit();
    var loader = weights.DFlyLoader.init(&shard_file, &owner, &d, try a.alloc(u8, 8 << 20), false);
    loader.prefix = "model.hidden_correction.";
    const gate = try loader.projection("gate_proj", W8Probe.n);
    loader.prebatch = true;
    const split_gate = try loader.projection("gate_proj", W8Probe.n);
    var c: Component = .{ .f = try Fixture.open(a, init.io, try std.fs.path.join(a, &.{ fixtures, "hc_linear_fixture" })), .pool = &pool, .stream = s };
    const x = try c.device("x", "bfloat16", &.{ 4, 2 * hidden });
    c.f = try Fixture.open(a, init.io, try std.fs.path.join(a, &.{ fixtures, "dfly2_e2e_fixture", "B4_L47" }));
    const final_norm = try c.device("final_norm", "bfloat16", &.{ 4, block, hidden });
    var shared_module: ?cuda.Module = null;
    defer if (shared_module) |*m| m.unload();
    const shared_expert: ?weights.DFlySharedExpert = if (loader.quant.backbone() != .none) blk: {
        const path = try std.fs.path.join(a, &.{ std.fs.path.dirname(image) orelse ".", "dsv41_dfly2.fatbin" });
        shared_module = try cuda.Module.load(&d, try std.Io.Dir.cwd().readFileAllocOptions(init.io, path, a, .limited(1 << 26), .@"16", null));
        dr.k.silu_mul_add = try shared_module.?.function("tf_dfly_silu_mul_add_kernel");
        dr.gate = try pool.take(4 * inter * 2);
        dr.up = try pool.take(4 * inter * 2);
        dr.shared_act = try pool.take(4 * inter * 2);
        var layer = loader;
        layer.prefix = "model.layers.0.";
        break :blk try layer.sharedExpert();
    } else null;
    const bytes = W8Probe.shared_offset + @as(usize, if (shared_expert != null) 4 * hidden * 4 else 0);
    const t: W8Probe = .{
        .shared_expert = shared_expert,
        .dr = &dr,
        .blas = &blas,
        .side = side,
        .s = s,
        .gate = gate,
        .split_gate = split_gate,
        .wo = try loader.dense("attention.wo_a", 4096, 4096),
        .x = x,
        .wo_x = try pool.take(4 * 4 * 4096 * 2),
        .h = try pool.take(4 * h_bytes),
        .e = try pool.take(4 * h_bytes),
        .pre = try pool.take(4 * W8Probe.n * 4),
        .out = try pool.take(bytes),
    };
    for (0..4) |i| {
        // Use the first four 4096-wide groups from each stream's frozen backbone output.
        const wo_bytes = 4 * 4096 * 2;
        try d.check(d.api.cuMemcpyDtoDAsync_v2(t.wo_x + i * wo_bytes, final_norm + i * block * h_bytes, wo_bytes, s.handle), "copy wo_a input");
        try d.check(d.api.cuMemcpyDtoDAsync_v2(t.h + i * h_bytes, t.x + i * 2 * h_bytes, h_bytes, s.handle), "copy W_h input");
        try d.check(d.api.cuMemcpyDtoDAsync_v2(t.e + i * h_bytes, t.x + (i * 2 + 1) * h_bytes, h_bytes, s.handle), "copy W_e input");
    }
    var graphs: DFlyPassGraphs = .{ .gpa = a };
    defer graphs.deinit();
    const solo = try a.alloc(u8, bytes);
    const batch = try a.alloc(u8, bytes);
    for (0..6) |trial| {
        try d.check(d.api.cuMemsetD8Async(t.out, @intCast(0xa0 + trial), bytes, s.handle), "clear outputs");
        try d.check(d.api.cuMemsetD8Async(t.pre, 0xff, 4 * W8Probe.n * 4, s.handle), "clear hidden partial");
        const expected: DFlyPassGraphs.Use = if (trial % 2 == 0) .miss else .hit;
        switch (trial) {
            0 => for (0..4) |i| try t.emit(i, 1, null),
            1 => try t.emit(0, 4, null),
            2, 3 => if (try graphs.run(s, .forPass(4, 1, null, 0, true), W8Probe.emit, .{ t, 0, 4, null }) != expected) return error.W8A16GraphCacheMismatch,
            else => for (0..2) |slot| {
                if (try graphs.run(s, .forPass(4, 1, slot, 0, true), W8Probe.emit, .{ t, 0, 4, slot }) != expected) return error.W8A16GraphCacheMismatch;
            },
        }
        try s.synchronize();
        try d.check(d.api.cuMemcpyDtoH_v2(if (trial == 0) solo.ptr else batch.ptr, t.out, bytes), "read W8A16 outputs");
        if (trial != 0 and !std.mem.eql(u8, solo, batch)) return error.W8A16ReplayMismatch;
    }
    if (oracle) |dir| {
        c.f = try Fixture.open(a, init.io, dir);
        try c.check("gate_f32", "float32", &.{ 4, W8Probe.n }, t.out);
        try c.check("gate_split_bf16", "bfloat16", &.{ 4, W8Probe.n }, t.out + W8Probe.split_offset);
        try c.check("wo_bf16", "bfloat16", &.{ 4, 4096 }, t.out + W8Probe.wo_offset);
        if (shared_expert != null) try c.check("shared_f32", "float32", &.{ 4, hidden }, t.out + W8Probe.shared_offset);
    }
    std.debug.print("W8A16 {s} M=1/4 eager, whole and segmented graph capture/replay bitwise equal ({d} bytes)\n", .{ @tagName(shard_file.quant_w8a16), bytes });
    return !c.failed;
}

// RTX control-path replay: inputs are the two rank-ordered Top1 records per
// row and step. Both paths use the serving choose kernel and readback methods.
const ConditionalProbe = struct {
    s: cuda.Stream,
    n: usize,
    dr: *Drafter,
    const Top1 = extern struct { maximum: f32, id: i32, lse: f32, reserved: u32 = 0 };

    fn seed(p: ConditionalProbe) !void {
        try p.s.d.check(p.s.d.api.cuMemsetD8Async(p.dr.prev, 0, p.n * 8, p.s.handle), "cuMemsetD8Async");
    }

    fn choose(p: ConditionalProbe, k: usize, out: u64) !void {
        try mx.run(p.dr.choose, p.s, 1, 1, 32, 0, .{ p.dr.gathered + k * 2 * p.n * @sizeOf(Top1), p.dr.prev, out, out + p.n * 8, @as(u32, 1), @as(u32, @intCast(p.n)) });
    }

    fn segmented(p: ConditionalProbe, slot: usize) !void {
        if (slot == 0) return p.seed();
        try p.choose(slot - 1, p.dr.step_result);
    }

    fn deviceStep(p: ConditionalProbe, k: usize, next: u64) !void {
        if (k == 0) try p.seed();
        try p.choose(k, p.dr.result);
        try p.dr.decide(p.s, p.n, steps_max, k, next);
    }

    fn run(p: ConditionalProbe, exec: cuda.graph.Exec, gpu: bool) !usize {
        const dr = p.dr;
        if (gpu) {
            try exec.launchOn(p.s);
            try p.s.synchronize();
            return dr.readConditional(p.n, steps_max);
        }
        var survival: [4]f64 = @splat(1);
        const bytes = dr.host_result.bytes;
        const ids = std.mem.bytesAsSlice(i64, bytes[0 .. p.n * 8]);
        const probs = std.mem.bytesAsSlice(f32, bytes[p.n * 8 ..][0 .. p.n * 4]);
        for (0..steps_max + 1) |slot| {
            _ = try dr.graphs.run(p.s, .forPass(p.n, steps_max, slot, 0, true), segmented, .{ p, slot });
            if (slot == 0) continue;
            try p.s.synchronize();
            if (dr.recordStep(survival[0..p.n], ids, probs, slot - 1)) return slot;
        }
        return steps_max;
    }

    fn check(p: ConditionalProbe, io: std.Io, input: ?[]const Top1) !void {
        const dr = p.dr;
        var exec = try dr.conditional.?.instantiate(p.s, steps_max, deviceStep, .{p});
        defer exec.deinit();
        // Replay long -> short -> long with unchanged handles, including closed
        // prefixes and nonidentity Platt calibration in a still-running batch.
        for ([_]usize{ 5, 1, 3, 2, 4, 5 }, 0..) |stop, trial| {
            var synthetic: [steps_max * 2 * 4]Top1 = undefined;
            const records = input orelse synthetic[0 .. steps_max * 2 * p.n];
            if (input == null) for (0..steps_max) |k| {
                for (0..p.n) |i| {
                    const weak = k + 1 >= stop or (p.n == 4 and i == 0);
                    const left = (k + trial + i) % 2;
                    for (0..2) |rank| synthetic[(2 * k + rank) * p.n + i] = .{
                        .maximum = if (rank == left) 0 else -20,
                        .id = @intCast(1000 * rank + 10 * k + i),
                        .lse = if (rank != left) -19 else if (weak) 4 else 0.01,
                    };
                }
            };
            try p.s.d.check(p.s.d.api.cuMemcpyHtoD_v2(dr.gathered, records.ptr, records.len * @sizeOf(Top1)), "cuMemcpyHtoD");
            var times: [2][31]i96 = undefined;
            const bench = input == null and (p.n == 1 or p.n == 4) and stop >= 2 and trial != 0 and dr.early_exit.mode == .expected;
            for (0..(if (bench) @as(usize, 32) else 1)) |pair| {
                var ids: [2][4][steps_max]i64 = undefined;
                var confs: [2][4][steps_max]f32 = undefined;
                var raw: [2][4][steps_max]f32 = undefined;
                var counts: [2][4]usize = undefined;
                var ran: [2]usize = undefined;
                for (0..2) |j| {
                    const mode = (pair + j) % 2;
                    dr.drafts = @splat(@splat(-1));
                    dr.raw_probs = @splat(@splat(-1));
                    dr.counts = @splat(0);
                    dr.confs = @splat(@splat(0));
                    @memset(dr.host_result.bytes, 0xa5);
                    const start = std.Io.Timestamp.now(io, .awake);
                    ran[mode] = try p.run(exec, mode == 1);
                    const end = std.Io.Timestamp.now(io, .awake);
                    if (pair > 0) times[mode][pair - 1] = end.nanoseconds - start.nanoseconds;
                    @memcpy(ids[mode][0..p.n], dr.drafts[0..p.n]);
                    @memcpy(confs[mode][0..p.n], dr.confs[0..p.n]);
                    @memcpy(raw[mode][0..p.n], dr.raw_probs[0..p.n]);
                    @memcpy(counts[mode][0..p.n], dr.counts[0..p.n]);
                    if (mode == 1) for (0..p.n) |i| {
                        const tail = dr.host_result.bytes[(i * steps_max + ran[mode]) * 8 .. (i + 1) * steps_max * 8];
                        if (!std.mem.allEqual(u8, tail, 0xa5)) return error.SkippedDFlyStepExecuted;
                    };
                }
                if (ran[0] != ran[1] or (input == null and ran[1] != stop) or
                    !std.mem.eql(u8, std.mem.sliceAsBytes(ids[0][0..p.n]), std.mem.sliceAsBytes(ids[1][0..p.n])) or
                    !std.mem.eql(u8, std.mem.sliceAsBytes(confs[0][0..p.n]), std.mem.sliceAsBytes(confs[1][0..p.n])) or
                    !std.mem.eql(u8, std.mem.sliceAsBytes(raw[0][0..p.n]), std.mem.sliceAsBytes(raw[1][0..p.n])) or
                    !std.mem.eql(usize, counts[0][0..p.n], counts[1][0..p.n])) return error.DFlyDecisionMismatch;
            }
            if (bench) {
                for (&times) |*samples| std.mem.sort(i96, samples, {}, std.sort.asc(i96));
                std.debug.print("RTX control path n={d} steps={d} median_ns segmented={d} conditional={d} pairs=31\n", .{ p.n, stop, times[0][15], times[1][15] });
            }
            const profile = &dr.profile.?;
            const previous = profile.window;
            try profile.fixed(.total_start).record(p.s);
            try exec.launchOn(p.s);
            try profile.fixed(.readback_end).record(p.s);
            try p.s.synchronize();
            const actual = try dr.readConditional(p.n, steps_max);
            try profile.finish(actual, steps_max, .conditional);
            if (profile.rounds % 50 != 0 and (profile.window.total_ms <= previous.total_ms or
                profile.window.steps != previous.steps + actual or profile.window.phase_rounds != 0))
                return error.BadDFlyProfile;
            if (input != null) break;
        }
    }
};

fn checkConditional(init: std.process.Init, image: []const u8, files: []const [:0]const u8) !void {
    const a = init.arena.allocator();
    var d = try cuda.Driver.open();
    defer d.close();
    var ctx = try cuda.Context.init(&d, 0);
    defer ctx.deinit();
    var s = try cuda.Stream.init(&d, true);
    defer s.deinit();
    var module = try cuda.Module.load(&d, try std.Io.Dir.cwd().readFileAllocOptions(init.io, image, a, .limited(1 << 26), .@"16", null));
    defer module.unload();
    var log: [2048]u8 = undefined;
    var glue = try cuda.Module.loadPtx(&d, glue_ptx, &log);
    defer glue.unload();
    var pool = try prompt.Arena.init(&d, 1 << 20);
    defer pool.deinit();
    var dr: Drafter = undefined;
    dr.conditional = try ConditionalGraph.detect(&ctx) orelse return error.ConditionalGraphsUnavailable;
    dr.decision = try module.function("tf_dfly_early_exit_kernel");
    dr.choose = try glue.function("choose_token");
    dr.prev = try pool.take(4 * 8);
    dr.result = try pool.take(4 * 12);
    dr.survival = try pool.take(4 * 8);
    dr.gathered = try pool.take(steps_max * 2 * 4 * @sizeOf(ConditionalProbe.Top1));
    dr.host_result = try cuda.HostBuffer.allocMapped(&d, 4 * steps_max * 12 + 5 * 4);
    defer dr.host_result.free();
    dr.step_result = try dr.host_result.device();
    dr.graphs = .{ .gpa = a };
    defer dr.graphs.deinit();
    try dr.enableProfile(&d);
    defer dr.profile.?.deinit();
    dr.conf_a = 1.25;
    dr.conf_b = -0.2;
    dr.calibration_log = .{ .io = init.io, .file = null }; // enable raw readback
    for ([_]EarlyExit.Mode{ .expected, .max }) |mode| {
        dr.early_exit = .{ .mode = mode, .solo_p = 0.25, .batch_p = 0.25 };
        for (1..5) |n| try (ConditionalProbe{ .s = s, .n = n, .dr = &dr }).check(init.io, null);
        for (files) |path| {
            const bytes = try std.Io.Dir.cwd().readFileAllocOptions(init.io, path, a, .limited(2 * 4 * steps_max * 16 + 1), .@"8", null);
            if (bytes.len == 0 or bytes.len % (2 * steps_max * 16) != 0) return error.BadFixtureShape;
            const p: ConditionalProbe = .{ .s = s, .n = bytes.len / (2 * steps_max * 16), .dr = &dr };
            for ([_]f64{ 0.25, 1e-32 }) |threshold| {
                dr.early_exit = .{ .mode = mode, .solo_p = threshold, .batch_p = threshold };
                try p.check(init.io, std.mem.bytesAsSlice(ConditionalProbe.Top1, bytes));
            }
            const records = std.mem.bytesAsSlice(ConditionalProbe.Top1, bytes);
            var max_abs: f64 = 0;
            var dot: f64 = 0;
            var norm_ref: f64 = 0;
            var norm_got: f64 = 0;
            for (0..p.n) |i| for (0..steps_max) |k| {
                const left = records[2 * k * p.n + i];
                const right = records[(2 * k + 1) * p.n + i];
                const winner = if (right.maximum > left.maximum) right else left;
                if (dr.drafts[i][k] != winner.id) return error.DFlyDecisionMismatch;
                const peak: f64 = @max(left.lse, right.lse);
                const ref = std.math.clamp(@exp(@as(f64, winner.maximum) - peak) /
                    (@exp(@as(f64, left.lse) - peak) + @exp(@as(f64, right.lse) - peak)), 1e-6, 1 - 1e-6);
                const got: f64 = dr.raw_probs[i][k];
                max_abs = @max(max_abs, @abs(got - ref));
                dot += ref * got;
                norm_ref += ref * ref;
                norm_got += got * got;
            };
            if (max_abs > 1e-6) return error.DFlyDecisionMismatch;
            std.debug.print("top1={d}/{d} raw p vs binary64 max_abs={e} cosine={d:.16} ", .{ p.n * steps_max, p.n * steps_max, max_abs, dot / @sqrt(norm_ref * norm_got) });
            std.debug.print("conditional vs segmented exact: {s} mode={s}\n", .{ path, @tagName(mode) });
        }
    }
    std.debug.print("conditional vs segmented dynamic replay exact, n=1..4, stop=1..5, max/expected\n", .{});
}

pub fn fixtureMain(init: std.process.Init) !u8 {
    // Track A exercises empty, padded and full sparse lists.
    const cases = [_][2]usize{ .{ 1, 47 }, .{ 4, 47 }, .{ 2, 300 }, .{ 1, 2113 }, .{ 4, 2113 } };
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    if (args.len >= 3 and std.mem.eql(u8, args[1], "conditional")) {
        try checkConditional(init, args[2], args[3..]);
        return 0;
    }
    if (args.len == 5 and std.mem.eql(u8, args[1], "kernels")) return if (try checkKernels(init, args[2], args[3], args[4])) 0 else 1;
    if ((args.len == 5 or args.len == 6) and std.mem.eql(u8, args[1], "w8a16")) return if (try checkW8A16(init, args[2], args[3], args[4], if (args.len == 6) args[5] else null)) 0 else 1;
    const usage = "tf-dsv41-dfly2-check w8a16 RANK0_SHARD FIXTURES W8A16_IMAGE [PROJECTION_ORACLE]\n" ++
        "tf-dsv41-dfly2-check conditional DFLY2_IMAGE [TRACK_A_TOP1_RECORDS ...]\n" ++
        "tf-dsv41-dfly2-check kernels FIXTURES MXFP4_IMAGE DFLY2_IMAGE\n" ++
        "tf-dsv41-dfly2-check check CONFIG TP2_DIR FIXTURES\n" ++
        "tf-dsv41-dfly2-check replay FIXTURES TARGET_DIR TARGET_RANK_CACHE KIT_DIR RANK MASTER_IP PORT\n" ++
        "replay uses TF_DS_ENGRAM and TF_DS_TOKEN_MAP from the target recipe, with TF_DS_WINDOW=4096\n";
    if (args.len == 5 and std.mem.eql(u8, args[1], "check")) {
        const json = try std.Io.Dir.cwd().readFileAlloc(init.io, args[2], a, .limited(1 << 20));
        const cfg = try C.parse(a, json);
        for (0..2) |rank| try weights.checkDFly(a, init.io, try std.fs.path.join(a, &.{ args[3], try std.fmt.allocPrint(a, "rank{d}.safetensors", .{rank}) }), @intCast(rank));
        var count: usize = 0;
        for (cases) |case| {
            const b, const length = case;
            var arena = std.heap.ArenaAllocator.init(init.gpa);
            defer arena.deinit();
            const alloc = arena.allocator();
            const f = try Fixture.open(alloc, init.io, try std.fmt.allocPrint(alloc, "{s}/dfly2_e2e_fixture/B{d}_L{d}", .{ args[4], b, length }));
            var iter = f.meta.tensors.map.iterator();
            while (iter.next()) |item| {
                _ = try f.read(item.key_ptr.*, item.value_ptr.dtype, item.value_ptr.shape);
                count += 1;
            }
        }
        std.debug.print("DFly2 config top_k={d} eps={e} hc_eps={e} hc_iters={d} valid TP2 shards=2 validated fixture tensors={d}\n", .{ cfg.draft_top_k, cfg.eps, cfg.hc_eps, cfg.hc_iters, count });
        return 0;
    }
    if (args.len != 9 or !std.mem.eql(u8, args[1], "replay")) {
        std.debug.print("{s}", .{usage});
        return 2;
    }
    const engram_dir = init.environ_map.get("TF_DS_ENGRAM") orelse return error.NoEngramTables;
    const token_map = init.environ_map.get("TF_DS_TOKEN_MAP") orelse return error.NoTokenMap;
    const rdma_devices = init.environ_map.get("TF_RDMA_DEVICES") orelse "";
    var driver = try cuda.Driver.open();
    defer driver.close();
    var ctx = try cuda.Context.init(&driver, 0);
    defer ctx.deinit();
    const m = try @import("model.zig").Model.open(init.gpa, init.io, &ctx, .{
        .draft_kind = .dfly2,
        .side = true,
        .model_dir = args[3],
        .cache_dir = args[4],
        .kit_dir = args[5],
        .aot_dir = init.environ_map.get("TENSORFOLD_CUDA_KERNELS"),
        .engram_dir = engram_dir,
        .token_map = token_map,
        .rdma_devices = if (rdma_devices.len != 0) rdma_devices else null,
        .rank = try std.fmt.parseInt(u32, args[6], 10),
        .world = 2,
        .master = try @import("link.zig").parseIp(args[7]),
        .port = try std.fmt.parseInt(u16, args[8], 10),
        .pool = 16384,
        .window = 4096,
        .streams = 4,
    });
    defer m.close();
    var passed = true;
    for (cases) |case| {
        const b, const length = case;
        var arena = std.heap.ArenaAllocator.init(init.gpa);
        defer arena.deinit();
        const alloc = arena.allocator();
        const f = try Fixture.open(alloc, init.io, try std.fmt.allocPrint(alloc, "{s}/dfly2_e2e_fixture/B{d}_L{d}", .{ args[2], b, length }));
        if (!try replayFixture(m, f, b, length)) passed = false;
    }
    return if (passed) 0 else 1;
}

test "dense projection dispatch preserves the BLAS output type and CUDA stream" {
    const blas_api = @import("cublas.zig");
    const Mock = struct {
        var gemm_type: c_int = 0;
        var launched: bool = false;

        fn gemm(_: blas_api.Handle, _: blas_api.Op, _: blas_api.Op, _: c_int, _: c_int, _: c_int, _: *const anyopaque, _: u64, _: c_int, _: c_int, _: u64, _: c_int, _: c_int, _: *const anyopaque, _: u64, dtype: c_int, _: c_int, _: c_int, _: c_int) callconv(.c) c_int {
            gemm_type = dtype;
            return 0;
        }

        fn launch(_: cuda.abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, _: c_uint, _: c_uint, shared: c_uint, stream: cuda.abi.Stream, params: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) c_int {
            const group: *const i32 = @ptrCast(@alignCast(params.?[7].?));
            const fp32: *const i32 = @ptrCast(@alignCast(params.?[8].?));
            launched = gx == 2 and gy == 2 and gz == 1 and bx == 256 and shared == 0 and @intFromPtr(stream) == 42 and group.* == 128 and fp32.* == 1;
            return 0;
        }
    };
    var driver: cuda.Driver = undefined;
    driver.api.cuLaunchKernel = Mock.launch;
    const s: cuda.Stream = .{ .d = &driver, .handle = @ptrFromInt(42) };
    var blas: Blas = undefined;
    blas.handle = null;
    blas.api.cublasGemmEx = Mock.gemm;
    var dr: Drafter = undefined;
    dr.k.w8a16 = null;
    for ([_]bool{ false, true }, [_]c_int{ 14, 0 }) |fp32, dtype| {
        try dr.linearDense(s, &blas, 1, .{ .bf16 = 2 }, 3, 5, 128, 17, fp32);
        try std.testing.expectEqual(dtype, Mock.gemm_type);
    }
    dr.k.w8a16 = @as(mx.W8A16Kernels, undefined);
    dr.k.w8a16.?.linear = .{ .d = &driver, .handle = null };
    try dr.linearDense(s, &blas, 1, .{ .w8a16 = .{ .qweight = 2, .scale = 3, .group_size = 128 } }, 4, 5, 128, 17, true);
    try std.testing.expect(Mock.launched);
}

test "fixture cosine rejects a changed direction and nonfinite inputs" {
    const want = [_]u16{ 0x3f80, 0xbf80 };
    const bytes = std.mem.asBytes(&want);
    const same = try compareBf16(bytes, bytes);
    try std.testing.expect(same.pass() and same.max_abs == 0);
    try std.testing.expect(!(try compareBf16(bytes, std.mem.asBytes(&[_]u16{ 0xbf80, 0x3f80 }))).pass());
    try std.testing.expect(!(try compareBf16(bytes, std.mem.asBytes(&[_]u16{ 0x7fc0, 0x3f80 }))).pass());
}

test "grouped MoE defaults to twelve active rows and honors explicit overrides" {
    try std.testing.expectEqual(GroupedMoe.auto, try GroupedMoe.parse(null));
    const auto = try GroupedMoe.parse("auto");
    const on = try GroupedMoe.parse("1");
    const off = try GroupedMoe.parse("0");
    for ([_]usize{ 6, 11, 12, 24 }, [_]bool{ false, false, true, true }) |rows, expected| {
        try std.testing.expectEqual(expected, auto.enabled(rows));
        try std.testing.expect(on.enabled(rows));
        try std.testing.expect(!off.enabled(rows));
    }
    try std.testing.expectError(error.BadDFlySetting, GroupedMoe.parse("2"));
}

test "graph keys reuse only identical DFly2 launch shapes" {
    const key = DFlyPassGraphs.Key.forPass;
    try std.testing.expectEqual(key(4, 2, 1, 0, true), key(4, 5, 1, 0, true));
    try std.testing.expectEqual(key(4, 2, 0, 0, false), key(4, 5, 0, 0, false));
    const whole = key(4, 5, null, 0, true);
    for ([_]DFlyPassGraphs.Key{ key(1, 5, null, 0, true), key(4, 4, null, 0, true), key(4, 5, 0, 0, true), key(4, 5, null, 1, true) }) |other| {
        try std.testing.expect(!std.meta.eql(whole, other));
    }
    try std.testing.expect(!std.meta.eql(key(4, 2, 0, 0, true), key(4, 5, 0, 0, true)));
    try std.testing.expect(!std.meta.eql(key(4, 5, 1, 0, true), key(4, 5, 2, 0, true)));
}

test "TP2 exit rules preserve exact target prefixes when batch and solo draft lengths differ" {
    // Mix an immediate exit, an exact threshold tie, and two slower streams.
    const probs = [_][4]f32{ .{ 0.125, 0.25, 0.5, 1 }, .{ 1, 0.5, 0.5, 0.75 }, .{ 1, 1, 0.5, 0.5 }, .{ 1, 1, 1, 0.5 } };
    for ([_]EarlyExit.Mode{ .max, .expected }) |mode| {
        const last: usize = if (mode == .max) 4 else 3;
        var ranks: [2]Drafter = undefined;
        var survival: [2][4]f64 = @splat(@splat(1));
        const tokens = [_]i64{ 10, 11, 12, 13 };
        for (&ranks, 0..) |*dr, rank| {
            dr.early_exit = .{ .mode = mode, .solo_p = 0.25, .batch_p = 0.25 };
            dr.calibration_log = null;
            dr.conf_a = 1;
            dr.conf_b = @floatFromInt(rank); // a local Platt setting cannot influence a collective
            dr.confs = @splat(@splat(0));
        }
        for (probs[0..last], 0..) |p, k| {
            const column: [4]i64 = @splat(tokens[k]);
            const stop = ranks[0].recordStep(&survival[0], &column, &p, k);
            try std.testing.expectEqual(stop, ranks[1].recordStep(&survival[1], &column, &p, k));
            try std.testing.expectEqual(k == last - 1, stop);
        }
        try std.testing.expectEqualSlices(usize, &.{ 1, 2, 3, last }, ranks[0].counts[0..4]);
        try std.testing.expectEqualSlices(usize, ranks[0].counts[0..4], ranks[1].counts[0..4]);
        const accept = @import("lanes").accept;
        const a = std.testing.allocator;
        const drafts = [_]u32{ 5, 10, 11, 12, 13 };
        const target = [_]u32{ 10, 11, 99, 17, 18 };
        for (ranks[0].counts[0..4], 0..) |depth, i| {
            var solo = &ranks[1];
            var reach: [1]f64 = .{1};
            for (probs, tokens, 0..) |p, token, k| if (solo.recordStep(&reach, &.{token}, p[i..][0..1], k)) break;
            try std.testing.expectEqual(if (mode == .expected and i == 3) depth + 1 else depth, solo.counts[0]);
            try std.testing.expectEqualSlices(i64, ranks[0].drafts[i][0..depth], solo.drafts[0][0..depth]);
            try std.testing.expect(std.mem.allEqual(f32, ranks[0].confs[i][depth..], 0));
            const parents = try accept.rowParents(a, depth + 1, null);
            defer a.free(parents);
            const path = try accept.acceptPath(a, drafts[0 .. depth + 1], parents, target[0 .. depth + 1]);
            defer a.free(path);
            // All committed proposals and the target bonus token are an exact prefix of solo target draws.
            for (path[1..], 0..) |r, j| try std.testing.expectEqual(target[j], drafts[r]);
            try std.testing.expectEqual(target[@min(depth, 2)], target[path[path.len - 1]]);
        }
    }
}

test "calibration emits raw conditional labels only through the first verified rejection" {
    var buf: [1024]u8 = undefined;
    const bytes = try CalibrationLog.decisions(&buf, 7, 123, &.{ 0.5, 0.25, 0.75 }, &.{ 10, 20, 30 }, &.{ 10, 21, 30 });
    try std.testing.expectEqualStrings(
        "{\"round\":7,\"prompt_id\":\"000000000000007b\",\"k\":0,\"p_1\":0.5,\"accepted\":1}\n" ++
            "{\"round\":7,\"prompt_id\":\"000000000000007b\",\"k\":1,\"p_1\":0.25,\"accepted\":0}\n",
        bytes,
    );
    try std.testing.expectEqualStrings("", try CalibrationLog.decisions(&buf, 8, 123, &.{}, &.{}, &.{}));
}

test "expected and mean stop TP2 together on the full batch survival" {
    const probs = [_][4]f32{
        .{ 0.125, 0.125, 0.25, 0.75 }, // mean > 0.25
        .{ 0.25, 0.25, 0.75, 1 }, // mean == 0.25, including the two closed prefixes
        .{ 0, 0, 1, 1 }, // mean < 0.25 with one strong survivor
    };
    for ([_]?[]const u8{ null, "mean", "expected", "max" }) |mode| {
        const exit = try EarlyExit.init(mode, 0, 0.25);
        try std.testing.expect(exit.enabled());
        try std.testing.expectEqual(@as(f64, 0), exit.threshold(1));
        for (2..5) |n| try std.testing.expectEqual(@as(f64, 0.25), exit.threshold(n));
        var ranks: [2]Drafter = undefined;
        var survival: [2][4]f64 = @splat(@splat(1));
        for (&ranks, 0..) |*dr, rank| {
            dr.early_exit = exit;
            dr.calibration_log = null;
            dr.conf_a = 1;
            dr.conf_b = @floatFromInt(rank);
            dr.counts = @splat(0);
        }
        for (probs, 0..) |p, k| {
            const ids: [4]i64 = .{ 2, 3, 5, 7 };
            const left = ranks[0].recordStep(&survival[0], &ids, &p, k);
            try std.testing.expectEqual(left, ranks[1].recordStep(&survival[1], &ids, &p, k));
            try std.testing.expectEqual(k == 2 and exit.mode != .max, left);
        }
        try std.testing.expectEqualSlices(usize, &.{ 1, 1, 2, 3 }, ranks[0].counts[0..4]);
        try std.testing.expectEqualSlices(usize, ranks[0].counts[0..4], ranks[1].counts[0..4]);
    }
    const default = try EarlyExit.init(null, 0.14, 0.14);
    try std.testing.expectEqual(EarlyExit.Mode.expected, default.mode);
    for ([_]EarlyExit{
        try EarlyExit.init("max", 0.14, 0.14),
        try EarlyExit.init(null, 0.15, 0.14),
        try EarlyExit.init(null, 0.14, 0.35),
    }) |other| try std.testing.expect(default.digest(7) != other.digest(7));
    try std.testing.expectError(error.BadDFlySetting, EarlyExit.init("median", 0, 0));
    try std.testing.expectError(error.BadDFlySetting, EarlyExit.init(null, 0, 1.01));
}

test "calibration stderr is borrowed and path logs append JSONL" {
    const io = std.testing.io;
    const a = std.testing.allocator;
    const stderr = try CalibrationLog.open(io, "stderr");
    try std.testing.expect(stderr.file == null);
    stderr.close();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const path = try std.fmt.allocPrintSentinel(a, "{s}/cal.jsonl", .{dir}, 0);
    defer a.free(path);
    const line = "{\"accepted\":1}\n";
    for (0..2) |_| {
        const log = try CalibrationLog.open(io, path);
        defer log.close();
        try log.write(line);
    }
    const got = try tmp.dir.readFileAlloc(io, "cal.jsonl", a, .limited(100));
    defer a.free(got);
    try std.testing.expectEqualStrings(line ++ line, got);
}

test "conditional sum cutoff matches rounded segmented mean at adjacent binary64 values" {
    for ([_]f64{ std.math.floatTrueMin(f64), 1e-32, 0.14, 0.25, 0.83, 1.0 }) |threshold| {
        const exit = try EarlyExit.init("expected", threshold, threshold);
        for (1..draft.max_streams + 1) |n| {
            const cutoff = exit.cutoff(n);
            const rows: f64 = @floatFromInt(n);
            try std.testing.expect(@as(f64, @bitCast(cutoff)) / rows >= threshold);
            try std.testing.expect(@as(f64, @bitCast(cutoff - 1)) / rows < threshold);
        }
    }
}

test "Target accepts extended suffix-fill verify windows up to max_window" {
    var t: Target = .{ .slots = 2, .data = 0, .previous = 0 };
    const win_len: usize = 12;
    comptime std.debug.assert(win_len > block and win_len <= Target.max_window);
    var ids: [win_len]i64 = undefined;
    var pos: [win_len]i64 = undefined;
    var slots: [win_len]i64 = undefined;
    var bases: [win_len]i64 = undefined;
    for (0..win_len) |i| {
        ids[i] = @intCast(100 + i);
        pos[i] = @intCast(500 + i);
        slots[i] = 1;
        bases[i] = 2048;
    }
    const wins = [_]round.Window{.{ .row = 0, .n = win_len, .seq = &.{} }};
    const rows: round.Rows = .{ .ids = &ids, .pos = &pos, .slots = &slots, .bases = &bases, .windows = &wins };
    try t.verified(rows, &.{true});
    for (0..win_len) |i| {
        try std.testing.expectEqual(@as(?usize, i), t.windows[1].offset(501 + @as(i64, @intCast(i))));
    }
    try std.testing.expectEqual(@as(?usize, null), t.windows[1].offset(500));
    try std.testing.expectEqual(@as(?usize, null), t.windows[1].offset(501 + win_len));
}

test "Self-Jacobi config parsing, TP2 shortlist merge, and graph keys are deterministic" {
    try std.testing.expectEqual(@as(u8, 0), try parseJacobi(null));
    for ([_][]const u8{ "0", "1", "2", "3", "4" }, [_]u8{ 0, 1, 2, 3, 4 }) |text, want| {
        try std.testing.expectEqual(want, try parseJacobi(text));
    }
    for ([_][]const u8{ "5", "-1", "abc", "" }) |bad| {
        try std.testing.expectError(error.BadDFlySetting, parseJacobi(bad));
    }

    // TP2 shortlist merge: descending score, ascending global ID on ties, negative IDs skipped.
    const lists = [_]JacobiScore{
        .{ .score = 5.0, .id = 10, .unused = .{ 0, 0 } },
        .{ .score = 3.0, .id = 20, .unused = .{ 0, 0 } },
        .{ .score = 1.0, .id = 30, .unused = .{ 0, 0 } },
        .{ .score = 5.0, .id = 70000, .unused = .{ 0, 0 } }, // exact tie with id=10 -> id=10 wins
        .{ .score = 4.0, .id = 70001, .unused = .{ 0, 0 } },
        .{ .score = -1.0, .id = -1, .unused = .{ 0, 0 } },
    };
    var dst: [3]i64 = undefined;
    try std.testing.expectEqual(@as(usize, 3), mergeGuesses(&dst, &lists));
    try std.testing.expectEqualSlices(i64, &.{ 10, 70000, 70001 }, &dst);

    // Graph keys for Jacobi never collide with whole/segmented/conditional keys.
    const whole = DFlyPassGraphs.Key.forPass(1, 5, null, 0, true);
    for (1..steps_max + 1) |slot| {
        for (1..jacobi_max + 2) |m| {
            const k0 = DFlyPassGraphs.Key.forJacobi(slot, m, false, 0);
            const k1 = DFlyPassGraphs.Key.forJacobi(slot, m, true, 0);
            try std.testing.expect(!std.meta.eql(k0, k1));
            try std.testing.expect(!std.meta.eql(k0, whole));
            try std.testing.expect(!std.meta.eql(k0, DFlyPassGraphs.Key.forPass(1, 5, slot, 0, true)));
        }
    }
}

test "Self-Jacobi cursor transitions, KV slot writes, and early exit match serial DFly2 bit-for-bit" {
    // Deterministic synthetic token oracle where exact_tok(slot, prev) and raw_prob(slot, prev)
    // depend strictly on (slot, prev) and the cached keys in slots 0..slot-1.
    const Oracle = struct {
        fn eval(slot: usize, prev: i64, cache: *const [block]i64, hit_pattern: u8) struct { tok: i64, prob: f32, key: i64 } {
            var h: i64 = @as(i64, @intCast(slot)) * 131 + prev * 17;
            for (0..slot) |j| h = h * 31 + cache[j];
            const key = h ^ 0x5a5a;
            const tok: i64 = if ((hit_pattern & (@as(u8, 1) << @intCast(slot - 1))) != 0)
                @mod(prev + @as(i64, @intCast(slot)), 7) + 100
            else
                @as(i64, @intCast(@mod(@abs(h), 97))) + 200;
            const prob: f32 = switch (slot) {
                1 => 0.80,
                2 => 0.75,
                3 => 0.50,
                4 => 0.40,
                else => 0.90,
            };
            return .{ .tok = tok, .prob = prob, .key = key };
        }
    };

    for ([_]u8{ 0b00000, 0b00010, 0b01010, 0b11111, 0b00101 }) |pattern| {
        for ([_]f64{ 0.0, 0.25, 0.55 }) |exit_p| {
            for (1..steps_max + 1) |steps| {
                const anchor: i64 = 100;
                // 1) Serial reference
                var ser_dr: Drafter = undefined;
                ser_dr.early_exit = .{ .mode = .expected, .solo_p = exit_p, .batch_p = exit_p };
                ser_dr.calibration_log = null;
                ser_dr.conf_a = 1;
                ser_dr.conf_b = 0;
                ser_dr.counts = @splat(0);
                ser_dr.confs = @splat(@splat(0));
                var ser_cache: [block]i64 = @splat(-1);
                ser_cache[0] = anchor * 7 + 3;
                var ser_prev = anchor;
                var ser_surv = [1]f64{1};
                for (1..steps + 1) |slot| {
                    const r = Oracle.eval(slot, ser_prev, &ser_cache, pattern);
                    ser_cache[slot] = r.key;
                    ser_prev = r.tok;
                    if (exit_p > 0) {
                        if (ser_dr.recordStep(&ser_surv, &.{r.tok}, &.{r.prob}, slot - 1)) break;
                    } else {
                        ser_dr.saveToken(0, slot - 1, r.tok, r.prob);
                        ser_dr.counts[0] = slot;
                    }
                }

                // 2) Self-Jacobi execution across K = 1..4
                for (1..jacobi_max + 1) |k| {
                    var jac_dr: Drafter = undefined;
                    jac_dr.early_exit = .{ .mode = .expected, .solo_p = exit_p, .batch_p = exit_p };
                    jac_dr.calibration_log = null;
                    jac_dr.conf_a = 1;
                    jac_dr.conf_b = 0;
                    jac_dr.counts = @splat(0);
                    jac_dr.confs = @splat(@splat(0));
                    var jac_cache: [block]i64 = @splat(-1);
                    jac_cache[0] = anchor * 7 + 3;
                    var cursor: JacobiCursor = .{ .prev = anchor };
                    var jac_surv = [1]f64{1};
                    var ran_steps: usize = 0;
                    var jac_hits: usize = 0;
                    while (cursor.slot <= steps) {
                        var in_ids: [1 + jacobi_max]i64 = undefined;
                        const m = cursor.inputs(steps, &in_ids);
                        const slot = cursor.slot;
                        ran_steps += 1;

                        // Row 0: exact slot with cache[0..slot-1]
                        const r0 = Oracle.eval(slot, in_ids[0], &jac_cache, pattern);
                        jac_cache[slot] = r0.key;
                        // Rows 1..m-1: speculative slot+1 using cache[0..slot-1] + r0.key at slot
                        var branch_toks: [1 + jacobi_max]i64 = undefined;
                        var branch_probs: [1 + jacobi_max]f32 = undefined;
                        var branch_keys: [1 + jacobi_max]i64 = undefined;
                        branch_toks[0] = r0.tok;
                        branch_probs[0] = r0.prob;
                        branch_keys[0] = r0.key;
                        for (1..m) |row| {
                            const br = Oracle.eval(slot + 1, in_ids[row], &jac_cache, pattern);
                            branch_toks[row] = br.tok;
                            branch_probs[row] = br.prob;
                            branch_keys[row] = br.key;
                        }

                        if (exit_p > 0) {
                            if (jac_dr.recordStep(&jac_surv, &.{r0.tok}, &.{r0.prob}, slot - 1)) break;
                        } else {
                            jac_dr.saveToken(0, slot - 1, r0.tok, r0.prob);
                            jac_dr.counts[0] = slot;
                        }

                        if (m >= 2) {
                            if (JacobiCursor.winner(in_ids[0..m], r0.tok)) |win_row| {
                                jac_hits += 1;
                                if (exit_p > 0) {
                                    if (jac_dr.recordStep(&jac_surv, &.{branch_toks[win_row]}, &.{branch_probs[win_row]}, slot)) break;
                                } else {
                                    jac_dr.saveToken(0, slot, branch_toks[win_row], branch_probs[win_row]);
                                    jac_dr.counts[0] = slot + 1;
                                }
                                if (slot + 2 <= steps) jac_cache[slot + 1] = branch_keys[win_row];
                                cursor.slot = slot + 2;
                                cursor.prev = branch_toks[win_row];
                                cursor.num_guesses = 0;
                                continue;
                            }
                        }

                        cursor.slot = slot + 1;
                        cursor.prev = r0.tok;
                        if (slot + 1 < steps and m >= 2) {
                            // Provide top-K guesses anchored around row 1's prediction (including true hit on pattern bits).
                            cursor.guesses[0] = branch_toks[1];
                            for (1..k) |gi| cursor.guesses[gi] = branch_toks[1] + @as(i64, @intCast(gi));
                            cursor.num_guesses = k;
                        } else {
                            cursor.num_guesses = 0;
                        }
                    }

                    // Bit-exact match on counts, every token, every confidence bit, and step savings invariant!
                    const reached = ser_dr.counts[0];
                    try std.testing.expectEqual(reached, jac_dr.counts[0]);
                    try std.testing.expectEqualSlices(i64, ser_dr.drafts[0][0..reached], jac_dr.drafts[0][0..reached]);
                    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(ser_dr.confs[0][0..steps]), std.mem.sliceAsBytes(jac_dr.confs[0][0..steps]));
                    try std.testing.expect(ran_steps + jac_hits == reached or (jac_hits > 0 and ran_steps < reached));
                    for (0..reached) |slot_idx| {
                        // Every slot consumed by subsequent slots must match serial KV cache key!
                        if (slot_idx < reached - 1) try std.testing.expectEqual(ser_cache[slot_idx + 1], jac_cache[slot_idx + 1]);
                    }
                }
            }
        }
    }
}

test "parallel 1-pass graph keys are distinct and DFL2 frame dumper writes exact 61456-byte packed records" {
    // 1) Parallel graph key uniqueness & non-collision with whole/segmented/jacobi
    for ([_]usize{ 1, 4 }) |n| {
        for ([_]usize{ 3, 5 }) |steps| {
            const pk = DFlyPassGraphs.Key.forParallel(n, steps, 0);
            try std.testing.expect(!std.meta.eql(pk, DFlyPassGraphs.Key.forPass(n, steps, null, 0, true)));
            try std.testing.expect(!std.meta.eql(pk, DFlyPassGraphs.Key.forParallel(n, steps, 1)));
            if (n == 1) try std.testing.expect(!std.meta.eql(pk, DFlyPassGraphs.Key.forJacobi(1, steps, false, 0)));
        }
    }
    try std.testing.expect(!std.meta.eql(DFlyPassGraphs.Key.forParallel(1, 5, 0), DFlyPassGraphs.Key.forParallel(4, 5, 0)));
    try std.testing.expect(!std.meta.eql(DFlyPassGraphs.Key.forParallel(4, 3, 0), DFlyPassGraphs.Key.forParallel(4, 5, 0)));

    // 2) FrameDumper exact 61,456-byte DFL2 record layout & max_records cap
    const io = std.testing.io;
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const path = try std.fmt.allocPrintSentinel(a, "{s}/frames.bin", .{dir}, 0);
    defer a.free(path);

    try std.testing.expectError(error.BadDFlySetting, FrameDumper.open(a, io, path, 0));

    const payload0 = try a.alloc(u8, FrameDumper.payload_bytes);
    defer a.free(payload0);
    const payload1 = try a.alloc(u8, FrameDumper.payload_bytes);
    defer a.free(payload1);
    @memset(payload0, 0x3c);
    @memset(payload1, 0x5a);
    payload0[0] = 0x11;
    payload1[FrameDumper.payload_bytes - 1] = 0x99;

    {
        var dumper = try FrameDumper.open(a, io, path, 2);
        defer dumper.close();
        try dumper.writeRecord(42, 12345, payload0);
        try dumper.writeRecord(47, 67890, payload1);
        // 3rd record must be silently ignored once max_records is reached.
        try dumper.writeRecord(52, 99999, payload0);
        try std.testing.expectEqual(@as(u64, 2), dumper.written);
    }

    const raw = try tmp.dir.readFileAlloc(io, "frames.bin", a, .limited(3 * FrameDumper.record_bytes));
    defer a.free(raw);
    try std.testing.expectEqual(@as(usize, 2 * FrameDumper.record_bytes), raw.len);

    // Check record 0
    try std.testing.expectEqual(FrameDumper.magic, std.mem.readInt(u32, raw[0..4], .little));
    try std.testing.expectEqual(@as(i64, 42), std.mem.readInt(i64, raw[4..12], .little));
    try std.testing.expectEqual(@as(i32, 12345), std.mem.readInt(i32, raw[12..16], .little));
    try std.testing.expectEqualSlices(u8, payload0, raw[16..FrameDumper.record_bytes]);

    // Check record 1
    const r1 = raw[FrameDumper.record_bytes..];
    try std.testing.expectEqual(FrameDumper.magic, std.mem.readInt(u32, r1[0..4], .little));
    try std.testing.expectEqual(@as(i64, 47), std.mem.readInt(i64, r1[4..12], .little));
    try std.testing.expectEqual(@as(i32, 67890), std.mem.readInt(i32, r1[12..16], .little));
    try std.testing.expectEqualSlices(u8, payload1, r1[16..FrameDumper.record_bytes]);
}
