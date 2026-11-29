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
    data: u64,
    slots: usize,
    previous: u64,
    windows: [draft.max_streams]Window = @splat(.{}),
    pos: [draft.max_streams]i64 = @splat(-1),
    base: [draft.max_streams]usize = @splat(0),

    pub fn init(e: *const prompt.Engine, arena: *prompt.Arena, slots: usize) !Target {
        const data = try arena.take(slots * snapshot_bytes);
        try prompt.fill(e, data, 0, slots * snapshot_bytes);
        return .{ .data = data, .slots = slots, .previous = try arena.take(slots * block * snapshot_bytes) };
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
            for (0..w.count) |i| try copyRow(e, rd, t.previous + (s * block + i) * snapshot_bytes, w.row + i);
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
            if (w.n == 0 or w.n > block or w.row > slots.len or w.n > slots.len - w.row) return error.BadDFlyWindow;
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
            if (w.saved) try copy(e, t.hiddenRow(s), t.previous + (s * block + i) * snapshot_bytes, snapshot_bytes) else try copyRow(e, rd, t.hiddenRow(s), w.row + i);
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
    \\.visible .entry pack_gu(.param .u64 gate, .param .u64 up, .param .u64 gu, .param .u32 width, .param .u32 bounded) {
    \\ .reg .b64 %g,%u,%dst,%off; .reg .b32 %r,%c,%i,%w,%b; .reg .b16 %gv,%uv; .reg .pred %p;
    \\ ld.param.u64 %g,[gate]; ld.param.u64 %u,[up]; ld.param.u64 %dst,[gu];
    \\ ld.param.u32 %w,[width]; ld.param.u32 %b,[bounded]; mov.u32 %r,%ctaid.y;
    \\ mov.u32 %c,%ctaid.x; mov.u32 %i,%tid.x; mad.lo.u32 %c,%c,256,%i; setp.ge.u32 %p,%c,%w; @%p ret;
    \\ mad.lo.u32 %i,%r,%w,%c; mul.wide.u32 %off,%i,2;
    \\ add.u64 %g,%g,%off; add.u64 %u,%u,%off; ld.global.b16 %gv,[%g]; ld.global.b16 %uv,[%u];
    \\ setp.eq.u32 %p,%b,0; @%p bra STORE;
    \\ // Monotone BF16 magnitude bits. 0x4120 is +10 and 0xc120 is -10.
    \\ min.s16 %gv,%gv,0x4120;
    \\ min.s16 %uv,%uv,0x4120; setp.lt.s16 %p,%uv,0; @%p min.u16 %uv,%uv,0xc120;
    \\ STORE: mad.lo.u32 %i,%r,%w,%i; mul.wide.u32 %off,%i,2; add.u64 %dst,%dst,%off;
    \\ st.global.b16 [%dst],%gv; mul.wide.u32 %off,%w,2; add.u64 %dst,%dst,%off; st.global.b16 [%dst],%uv; ret;
    \\}
    \\.visible .entry clip_picks(.param .u64 src, .param .u64 dst, .param .s64 limit) {
    \\ .reg .b64 %s,%d,%off,%v,%limit; .reg .b32 %i,%thread; .reg .pred %p;
    \\ ld.param.u64 %s,[src]; ld.param.u64 %d,[dst]; ld.param.s64 %limit,[limit];
    \\ mov.u32 %i,%ctaid.x; mov.u32 %thread,%tid.x; mad.lo.u32 %i,%i,256,%thread; mul.wide.u32 %off,%i,8;
    \\ add.u64 %s,%s,%off; add.u64 %d,%d,%off; ld.global.s64 %v,[%s]; setp.ge.s64 %p,%v,%limit;
    \\ @%p mov.s64 %v,-1; st.global.s64 [%d],%v; ret;
    \\}
    \\.visible .entry choose_token(.param .u64 best, .param .u64 tokens, .param .u32 streams) {
    \\ .reg .b64 %a,%b,%out,%off,%v; .reg .b32 %i,%n,%ia,%ib; .reg .f32 %x,%y; .reg .pred %p;
    \\ ld.param.u64 %a,[best]; ld.param.u64 %out,[tokens]; ld.param.u32 %n,[streams];
    \\ mov.u32 %i,%tid.x; setp.ge.u32 %p,%i,%n; @%p ret;
    \\ mul.wide.u32 %off,%i,16; add.u64 %a,%a,%off; mul.wide.u32 %off,%n,16; add.u64 %b,%a,%off;
    \\ ld.global.f32 %x,[%a]; ld.global.f32 %y,[%b]; ld.global.s32 %ia,[%a+4]; ld.global.s32 %ib,[%b+4];
    \\ setp.gt.f32 %p,%y,%x; selp.b32 %ia,%ib,%ia,%p; cvt.s64.s32 %v,%ia;
    \\ mul.wide.u32 %off,%i,8; add.u64 %out,%out,%off; st.global.s64 [%out],%v; ret;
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
    \\// The target kit specializes its router for the target expert count.
    \\// One CTA handles 128 experts; ties go to the lowest expert ID.
    \\.visible .entry route128(.param .u64 logits, .param .u64 bias, .param .u64 pick,
    \\                        .param .u64 wts, .param .u32 topk) {
    \\ .shared .align 4 .b8 scores[512], ranked[512];
    \\ .reg .b64 %l,%b,%p,%w,%off; .reg .u32 %i,%r,%j,%k,%n,%s,%id,%a,%sa,%ra,%at,%xu,%bit;
    \\ .reg .f32 %x,%z,%bias,%best,%total; .reg .pred %q;
    \\ ld.param.u64 %l,[logits]; ld.param.u64 %b,[bias]; ld.param.u64 %p,[pick];
    \\ ld.param.u64 %w,[wts]; ld.param.u32 %n,[topk]; mov.u32 %r,%ctaid.x; mov.u32 %i,%tid.x;
    \\ shl.b32 %a,%i,2; mul.wide.u32 %off,%i,4; add.u64 %b,%b,%off;
    \\ mad.lo.u32 %j,%r,128,%i; mul.wide.u32 %off,%j,4; add.u64 %l,%l,%off;
    \\ ld.global.f32 %x,[%l]; ld.global.f32 %bias,[%b];
    \\ // Stable softplus(x) = max(x,0) + log1p(exp(-abs(x))).
    \\ abs.f32 %z,%x; mul.f32 %z,%z,0fBFB8AA3B; ex2.approx.f32 %z,%z;
    \\ setp.lt.f32 %q,%z,0f39800000; @%q bra TINY;
    \\ add.f32 %z,%z,0f3f800000; lg2.approx.f32 %z,%z; mul.f32 %z,%z,0f3F317218;
    \\ TINY: max.f32 %x,%x,0f00000000; add.f32 %x,%x,%z; sqrt.rn.f32 %x,%x;
    \\ mov.u32 %sa,scores; mov.u32 %ra,ranked; add.u32 %at,%sa,%a; st.shared.f32 [%at],%x;
    \\ add.f32 %x,%x,%bias; add.u32 %at,%ra,%a; st.shared.f32 [%at],%x; bar.sync 0;
    \\ setp.ne.u32 %q,%i,0; @%q ret;
    \\ add.u32 %s,%n,1; mul.lo.u32 %s,%s,%r; mul.wide.u32 %off,%s,4;
    \\ add.u64 %p,%p,%off; add.u64 %w,%w,%off; mov.u32 %k,0; mov.f32 %total,0f00000000;
    \\ SELECT: mov.f32 %best,0fff800000; mov.u32 %id,0; mov.u32 %i,0;
    \\ SCAN: mad.lo.u32 %at,%i,4,%ra; ld.shared.f32 %x,[%at];
    \\ setp.gt.f32 %q,%x,%best; selp.f32 %best,%x,%best,%q; selp.u32 %id,%i,%id,%q;
    \\ add.u32 %i,%i,1; setp.lt.u32 %q,%i,128; @%q bra SCAN;
    \\ mad.lo.u32 %at,%id,4,%ra; mov.f32 %x,0fff800000; st.shared.f32 [%at],%x;
    \\ mad.lo.u32 %at,%id,4,%sa; ld.shared.f32 %x,[%at]; add.f32 %total,%total,%x;
    \\ mul.wide.u32 %off,%k,4; { .reg .b64 %dst; add.u64 %dst,%p,%off; st.global.u32 [%dst],%id;
    \\ add.u64 %dst,%w,%off; st.global.f32 [%dst],%x; }
    \\ add.u32 %k,%k,1; setp.lt.u32 %q,%k,%n; @%q bra SELECT;
    \\ add.f32 %total,%total,0f1e3ce508; mov.u32 %k,0;
    \\ NORM: ld.global.f32 %x,[%w]; div.rn.f32 %x,%x,%total; mul.f32 %x,%x,0f3fc00000;
    \\ mov.b32 %xu,%x; bfe.u32 %bit,%xu,16,1; add.u32 %xu,%xu,32767; add.u32 %xu,%xu,%bit;
    \\ and.b32 %xu,%xu,0xffff0000; st.global.u32 [%w],%xu;
    \\ add.u64 %w,%w,4; add.u32 %k,%k,1; setp.lt.u32 %q,%k,%n; @%q bra NORM; ret;
    \\}
;

const mx = @import("mxfp4.zig");
const weights = @import("weights.zig");
const basic = @import("tri_basic.zig");
const norm = @import("tri_norm.zig");
const attn = @import("tri_attn.zig");
const tri = @import("tri.zig");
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

/// Force the recorded non-final variant at every batch size. Its partials are
/// physically [row,head_group,split,16] and [row,head_group,split,16,512].
fn partial(t: tri.Tri, a: attn.Attn) !void {
    const p = cuda.aot.ptr;
    const ci = cuda.aot.ci;
    try t.run("_sparse_attn_part", .{ @intCast(a.rows), 2, splits }, &.{
        p("Q", "*bf16", a.q),                             p("WSRC", "*bf16", a.wsrc),         p("WLO", "*i64", a.wlo),
        p("COMP", "*u8", a.comp.fp4.codes),               p("CSC", "*u8", a.comp.fp4.scales), p("IDX", "*i64", a.idx),
        p("POS", "*i64", a.pos),                          p("PM", "*fp32", a.parts.pm),       p("PL", "*fp32", a.parts.pl),
        p("PO", "*fp32", a.parts.po),                     p("SINK", "*fp32", a.sink),         p("OUT", "*bf16", a.out),
        cuda.aot.float("scale", a.scale),                 p("RBASE", "*i64", a.wbase.?),      p("CBASE", "*i64", a.cbase.?),
        cuda.aot.int("ring_size", @intCast(a.ring_rows)), cuda.aot.int("n_idx", picks),
    }, &.{ ci("H", heads), ci("HD", hd), ci("HB", 16), ci("WIN", 128), ci("BN", 32), ci("RING", 1), ci("HAS_COMP", 1), ci("PACKED", 1), ci("SPLITS", splits), ci("NBLK", 20), ci("FINAL", 0), ci("HAS_BASE", 1), t.pdlConst(), ci("WPF", 1) });
}

pub const Drafter = struct {
    cfg: C,
    w: weights.DFlyWeights,
    k: mx.Kernels,
    glue: cuda.Module,
    gain: cuda.Function,
    route: cuda.Function,
    ones: u64,
    pack_gu: cuda.Function,
    clip: cuda.Function,
    choose: cuda.Function,
    silu: cuda.Function,
    add: cuda.Function,
    target: Target,
    // Scratch independent of prompt/verify results. Large temporary linears and
    // mHC buffers borrow the idle chunk; rd.xc and rd.dfly_cidx remain live.
    embedding: u64,
    inputs: u64,
    pred: u64,
    act: u64,
    gate: u64,
    up: u64,
    gu: u64,
    wo_in: u64,
    wo_group: u64,
    keys: u64,
    cache: u64,
    gate_logits: u64,
    parts: attn.Parts,
    logits: u64,
    best: u64,
    gathered: u64,
    result: u64,
    positions: u64,
    prev: u64,
    alive: u64,
    ids: u64,
    row_ids: u64,
    indices: u64,
    normalized_idx: u64,
    fc: u64,
    fs: u64,
    image_anchor: [draft.max_streams]bool = @splat(false),
    slots: usize,
    drafts: [draft.max_streams][steps_max]i64 = undefined,
    probe: ?Probe = null,

    pub fn init(e: *const Engine, a: *prompt.Arena, cfg: C, w: weights.DFlyWeights, slots: usize, moe_image: []const u8, attn_image: []const u8) !Drafter {
        var k = try mx.Kernels.load(e.d, moe_image, attn_image);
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
        const width = @max(inter * r, 2560 * slots);
        return .{
            .cfg = cfg,
            .w = w,
            .k = k,
            .glue = glue,
            .gain = try glue.function("gain"),
            .route = try glue.function("route128"),
            .ones = ones,
            .pack_gu = try glue.function("pack_gu"),
            .clip = try glue.function("clip_picks"),
            .choose = try glue.function("choose_token"),
            .silu = try e.ops.family.function("tf_ds_vsilu_mul_kernel"),
            .add = try e.ops.family.function("tf_ds_add_bf16_kernel"),
            .target = try Target.init(e, a, slots),
            .slots = slots,
            .embedding = try a.take(r * h_bytes),
            .inputs = try a.take(slots * 2 * h_bytes),
            .pred = try a.take(r * h_bytes),
            .gate = try a.take(width * 2),
            .up = try a.take(width * 2),
            .gu = try a.take(width * 4),
            .act = try a.take(@max(r * cfg.draft_top_k * inter, width) * 2),
            .wo_in = try a.take(r * 4096 * 2),
            .wo_group = try a.take(r * 1024 * 2),
            .keys = try a.take(r * hd * 2),
            .cache = try a.take(slots * block * hd * 2),
            .gate_logits = try a.take(slots * heads * 2),
            .parts = .{ .pm = try a.take(r * heads * splits * 4), .pl = try a.take(r * heads * splits * 4), .po = try a.take(r * heads * splits * hd * 4) },
            .logits = try a.take(slots * e.w.head.n * 4),
            .best = try a.take(slots * 16),
            .gathered = try a.take(slots * 2 * 16),
            .result = try a.take(slots * steps_max * 8),
            .positions = try a.take(8 * r * 8),
            .prev = try a.take(slots * 8),
            .ids = try a.take(r * 8),
            .row_ids = row_ids,
            .alive = try a.take(slots),
            .indices = try a.take(r * idx_bytes),
            .normalized_idx = try a.take(slots * idx_bytes),
            .fc = if (e.kv != null) try a.take(2 * slots * picks * hd / 2) else 0,
            .fs = if (e.kv != null) try a.take(2 * slots * picks * hd / 16) else 0,
        };
    }

    pub fn deinit(dr: *Drafter) void {
        dr.glue.unload();
        dr.k.unload();
    }

    const Coord = enum(usize) { rope, last, ring, comp, owner, local, fetch_base, step };
    fn coord(dr: *const Drafter, which: Coord) u64 {
        return dr.positions + @backingInt(which) * dr.slots * block * 8;
    }

    fn prepare(dr: *Drafter, e: *const Engine, anchors: []const i64, q0: []const i64, slots: []const i64) !void {
        var v: [8][draft.max_streams * block]i64 = undefined;
        var ids: [draft.max_streams * block]i64 = undefined;
        const n = slots.len;
        for (anchors, q0, slots, 0..) |token, q, signed_slot, i| {
            const s: usize = @intCast(signed_slot);
            dr.image_anchor[i] = if (e.c.image_token) |image| token == image else false;
            const base = dr.target.base[s];
            const rank = if (e.kv) |kv| kv.sh.owner(base) else 0;
            const local = if (e.kv) |kv| kv.sh.local(base) else base;
            for (0..block) |j| {
                const r = i * block + j;
                ids[r] = if (j == 0) token else C.mask_token_id;
                v[@backingInt(Coord.rope)][r] = q + @as(i64, @intCast(j));
                v[@backingInt(Coord.last)][r] = q - 1;
                v[@backingInt(Coord.ring)][r] = @intCast(s * (128 + prompt.ring_extra));
                v[@backingInt(Coord.comp)][r] = @intCast(base);
                v[@backingInt(Coord.fetch_base)][r] = @intCast((rank * n + i) * picks);
            }
            v[@backingInt(Coord.owner)][i] = @intFromBool(rank == e.comm.rank);
            v[@backingInt(Coord.local)][i] = @intCast(local);
        }
        inline for ([_]Coord{ .rope, .last, .ring, .comp, .fetch_base, .owner, .local }) |c| {
            const rows = if (c == .owner or c == .local) n else n * block;
            try prompt.upload(e, dr.coord(c), &v[@backingInt(c)], rows * 8);
        }
        try prompt.upload(e, dr.ids, &ids, n * block * 8);
        try prompt.upload(e, dr.prev, anchors.ptr, n * 8);
        try prompt.fill(e, dr.alive, 1, n); // resolve requires a real preceding target row in each stream
    }

    fn normalizedPair(dr: *Drafter, e: *const Engine, first: u64, first_stride: usize, wn: u64, second: u64, second_stride: usize, we: u64, rows: usize) !void {
        try dr.dflashNorm(e, first, first_stride, wn, dr.inputs, 2 * hidden, rows);
        try dr.dflashNorm(e, second, second_stride, we, dr.inputs + h_bytes, 2 * hidden, rows);
    }

    fn dflashNorm(dr: *const Drafter, e: *const Engine, x: u64, stride: usize, w: u64, out: u64, ldo: usize, rows: usize) !void {
        try e.exact.rmsNorm(e.s, x, stride, dr.ones, out, ldo, rows, hidden, dr.cfg.eps);
        try mx.run(dr.gain, e.s, hidden / 256, rows, 256, 0, .{ out, w, @as(u32, @intCast(ldo)) });
    }

    fn fusion(dr: *Drafter, e: *const Engine, ch: *const prompt.Chunk, slots: []const i64) !void {
        const n = slots.len;
        const r = n * block;
        try e.ops.gatherRows(e.s, e.w.embed, e.c.vocab, dr.ids, dr.embedding, h_bytes, r, ch.invalid);
        for (slots, 0..) |s, i| try copy(e, ch.x + i * h_bytes, dr.target.hiddenRow(@intCast(s)), h_bytes);
        try dr.normalizedPair(e, dr.embedding, block * hidden, dr.w.enorm, ch.x, hidden, dr.w.hnorm, n);
        try e.blas.linearBf16(dr.inputs, dr.w.fusion_proj, ch.x, n, 2 * hidden, hidden);
        try mx.run(dr.k.fuse, e.s, hidden / 256, n, 256, 0, .{ dr.embedding, ch.x, dr.w.fusion_gate, @as(i32, hidden) });
        try Probe.check(dr.probe, .fusion, 0, dr.embedding, r * h_bytes);
        try basic.embedInit(e.t, dr.embedding, dr.row_ids, ch.h, ch.pre, r, hidden, 4);
    }

    fn context(dr: *Drafter, e: *const Engine, cs: *const prompt.Caches, j: usize, q0: []const i64, slots: []const i64) !attn.Comp {
        const n = slots.len;
        for (slots, q0, 0..) |s, q, i| {
            const src = dr.target.indices(@intCast(s)) + j * idx_bytes;
            // The target selection can include keys inside the raw window.
            try mx.run(dr.clip, e.s, 2, 1, 256, 0, .{ src, dr.normalized_idx + i * idx_bytes, q });
        }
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

    fn qk(dr: *Drafter, e: *const Engine, ch: *const prompt.Chunk, w: weights.DFlyAttention, x: u64, width: usize, pos: u64, rows: usize) !void {
        try e.blas.linearBf16(x, w.q_in, ch.qa, rows, width, 1280);
        try e.exact.rmsNorm(e.s, ch.qa, 1280, w.q_norm, ch.qr, 1280, rows, 1280, dr.cfg.eps);
        try e.blas.linearBf16(ch.qr, w.wq_b, ch.q, rows, 1280, heads * hd);
        try norm.ropeHeads(e.t, ch.q, e.compressed.cos, e.compressed.sin, pos, 64, false, rows, heads, hd);
        try e.blas.linearBf16(x, w.kv_in, ch.y, rows, width, hd);
        try e.exact.rmsNorm(e.s, ch.y, hd, w.kv_norm, dr.keys, hd, rows, hd, dr.cfg.eps);
        try norm.ropeHeads(e.t, dr.keys, e.compressed.cos, e.compressed.sin, pos, 64, false, rows, 1, hd);
    }

    fn projectOut(dr: *Drafter, e: *const Engine, ch: *const prompt.Chunk, w: weights.DFlyAttention, pos: u64, rows: usize) !void {
        try norm.ropeHeads(e.t, ch.o, e.compressed.cos, e.compressed.sin, pos, 64, true, rows, heads, hd);
        for (0..4) |g| {
            try e.ops.copyRows(e.s, ch.o + g * 4096 * 2, heads * hd * 2, dr.wo_in, 4096 * 2, 4096 * 2, rows);
            try e.blas.linearBf16(dr.wo_in, w.wo_a + g * 1024 * 4096 * 2, dr.wo_group, rows, 4096, 1024);
            try e.ops.copyRows(e.s, dr.wo_group, 1024 * 2, ch.u + g * 1024 * 2, 4096 * 2, 1024 * 2, rows);
        }
        try e.blas.linearBf16ToF32(ch.u, w.wo_b, ch.pa, rows, 4096, hidden);
    }

    fn activate(dr: *Drafter, e: *const Engine, rows: usize, width: usize, bounded: bool) !void {
        try mx.run(dr.pack_gu, e.s, (width + 255) / 256, rows, 256, 0, .{ dr.gate, dr.up, dr.gu, @as(u32, @intCast(width)), @as(u32, @intFromBool(bounded)) });
        try mx.run(dr.silu, e.s, (rows * width + 255) / 256, 1, 256, 0, .{ dr.gu, dr.act, @as(i32, @intCast(rows)), @as(i32, @intCast(width)) });
    }

    fn moe(dr: *Drafter, e: *const Engine, ch: *const prompt.Chunk, j: usize, slots: []const i64) !void {
        const rows = slots.len * block;
        const w = dr.w.layers[j];
        const k = dr.cfg.draft_top_k;
        try e.blas.linearBf16ToF32(ch.x, w.router, ch.logits, rows, hidden, 128);
        try mx.run(dr.route, e.s, rows, 1, 128, 0, .{ ch.logits, w.bias, ch.pick, ch.wts, @as(u32, @intCast(k)) });
        // Only the first slot can carry an image ID. Mask-token rows use the text gate.
        for (dr.image_anchor[0..slots.len], 0..) |image, i| if (image) {
            const row = i * block;
            try mx.run(dr.route, e.s, 1, 1, 128, 0, .{ ch.logits + row * 128 * 4, w.bias_vl, ch.pick + row * (k + 1) * 4, ch.wts + row * (k + 1) * 4, @as(u32, @intCast(k)) });
        };
        try e.blas.linearBf16(ch.x, w.shared_gate, dr.gate, rows, hidden, inter);
        try e.blas.linearBf16(ch.x, w.shared_up, dr.up, rows, hidden, inter);
        try dr.activate(e, rows, inter, true);
        try e.blas.linearBf16ToF32(dr.act, w.shared_down, ch.pa, rows, inter, hidden);
        try dr.k.experts(e.s, w.experts, rows, ch.x, ch.pick, ch.wts, @intCast(k), @intCast(k + 1), dr.act, ch.pa, ch.pm);
    }

    fn mixes(dr: *Drafter, e: *const Engine, ch: *const prompt.Chunk, params: [3]u64, pre_in: u64, nw: u64, pre_out: u64, rows: usize) !void {
        _ = try hc.hcPre2(e.t, ch.h, params[0], params[1], params[2], pre_in, dr.ones, dr.cfg.eps, e.c.hc_eps, e.c.hc_iters, ch.x, pre_out, ch.post, ch.comb, ch.part, null, null, rows, hidden);
        try mx.run(dr.gain, e.s, hidden / 256, rows, 256, 0, .{ ch.x, nw, @as(u32, hidden) });
    }

    fn attentionArgs(dr: *const Drafter, e: *const Engine, ch: *const prompt.Chunk, ring: u64, comp: attn.Comp, sink: u64, rows: usize) attn.Attn {
        return .{ .q = ch.q, .out = ch.o, .rows = rows, .h = heads, .hd = hd, .sink = sink, .wsrc = ring, .wsrc_rows = dr.slots * (128 + prompt.ring_extra), .wlo = ch.wlo, .ring = true, .comp = comp, .idx = dr.indices, .n_idx = picks, .pos = dr.coord(.last), .scale = prompt.scale(hd), .window = 128, .wbase = dr.coord(.ring), .cbase = dr.coord(if (e.kv != null) .fetch_base else .comp), .ring_rows = 128 + prompt.ring_extra, .parts = dr.parts };
    }

    fn backbone(dr: *Drafter, e: *const Engine, ch: *const prompt.Chunk, cs: *const prompt.Caches, rings: []const u64, q0: []const i64, slots: []const i64) !attn.Comp {
        const rows = slots.len * block;
        var comp: attn.Comp = .none;
        var pre = ch.pre;
        for (dr.w.layers, 0..) |w, j| {
            try dr.mixes(e, ch, w.hc_attn, pre, w.attn_norm, ch.pre_a, rows);
            try dr.qk(e, ch, w.attn, ch.x, hidden, dr.coord(.rope), rows);
            comp = try dr.context(e, cs, j, q0, slots);
            try partial(e.t, dr.attentionArgs(e, ch, rings[C.layers[j]], comp, w.attn.sink, rows));
            try mx.run(dr.k.reduce, e.s, rows, heads, 128, 0, .{ dr.parts.pm, dr.parts.pl, dr.parts.po, ch.q, dr.keys, w.attn.sink, ch.o, @as(i32, splits) });
            try dr.projectOut(e, ch, w.attn, dr.coord(.rope), rows);
            try e.gatherF32(ch.pa, ch.ga, rows * hidden);
            try basic.hcPost(e.t, ch.ga, ch.h, ch.post, ch.comb, ch.h, 2, rows, hidden);
            try dr.mixes(e, ch, w.hc_ffn, ch.pre_a, w.ffn_norm, ch.pre_f, rows);
            try dr.moe(e, ch, j, slots);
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
        return comp;
    }

    fn correction(dr: *Drafter, e: *const Engine, ch: *const prompt.Chunk, ring: u64, comp: attn.Comp, n: usize, steps: usize) !void {
        const w = dr.w;
        // Convert repeated per-block metadata to one context row per stream.
        try e.ops.copyRows(e.s, dr.coord(.last), block * 8, ch.vis, 8, 8, n);
        try e.ops.copyRows(e.s, dr.coord(.ring), block * 8, ch.groups, 8, 8, n);
        try e.ops.copyRows(e.s, dr.coord(if (e.kv != null) .fetch_base else .comp), block * 8, ch.gpos, 8, 8, n);
        var a = dr.attentionArgs(e, ch, ring, comp, w.attention.sink, n);
        a.idx = dr.normalized_idx;
        a.pos = ch.vis;
        a.wbase = ch.groups;
        a.cbase = ch.gpos;
        for (0..steps + 1) |slot| {
            const pos = dr.coord(.step);
            try e.ops.copyRows(e.s, dr.coord(.rope) + slot * 8, block * 8, pos, 8, 8, n);
            try e.ops.gatherRows(e.s, e.w.embed, e.c.vocab, dr.prev, dr.embedding, h_bytes, n, ch.invalid);
            const predicted = dr.pred + slot * h_bytes;
            try dr.normalizedPair(e, predicted, block * hidden, w.hidden_norm, dr.embedding, hidden, w.embed_norm, n);
            try dr.qk(e, ch, w.attention, dr.inputs, 2 * hidden, pos, n);
            try e.ops.copyRows(e.s, dr.keys, hd * 2, dr.cache + slot * hd * 2, block * hd * 2, hd * 2, n);
            if (slot == 0) continue;
            try attn.sparseAttn(e.t, a);
            try e.blas.linearBf16(dr.inputs, w.block_gate, dr.gate_logits, n, 2 * hidden, heads);
            try mx.run(dr.k.gated, e.s, n, heads, 128, 0, .{ ch.q, dr.cache, ch.o, dr.alive, w.block_rel_bias, w.block_sink, dr.gate_logits, w.block_gate_bias, ch.o, @as(i32, block), @as(i32, @intCast(slot)), @as(i32, 0) });
            try dr.projectOut(e, ch, w.attention, pos, n);
            try e.blas.linearBf16(dr.inputs, w.gate_proj, dr.gate, n, 2 * hidden, 2560);
            try e.blas.linearBf16(dr.inputs, w.up_proj, dr.up, n, 2 * hidden, 2560);
            try dr.activate(e, n, 2560, false);
            try e.blas.linearBf16ToF32(dr.act, w.down_proj, ch.pm, n, 2560, hidden);
            try e.blas.addF32(ch.pm, ch.pa, n * hidden);
            try e.gatherF32(ch.pa, ch.ga, n * hidden);
            try e.ops.add2Bf16(e.s, ch.ga, ch.ga + n * hidden * 4, ch.x, n * hidden);
            try e.ops.copyRows(e.s, predicted, block * h_bytes, dr.embedding, h_bytes, h_bytes, n);
            try mx.run(dr.add, e.s, (n * hidden + 255) / 256, 1, 256, 0, .{ ch.x, dr.embedding, @as(u64, n * hidden) });
            try Probe.check(dr.probe, .correction, slot - 1, ch.x, n * h_bytes);
            const vocab = e.w.head.n;
            try prompt.grouped(e, ch, n, &.{e.w.head}, &.{ch.x}, &.{hidden}, &.{dr.logits}, &.{vocab}, &.{.f32});
            try mx.run(dr.k.top1, e.s, n, 1, 256, 0, .{ dr.logits, dr.best, @as(i32, @intCast(vocab)), @as(i32, @intCast(e.comm.rank)) });
            try e.gatherF32(dr.best, dr.gathered, n * 4);
            try mx.run(dr.choose, e.s, 1, 1, 32, 0, .{ dr.gathered, dr.prev, @as(u32, @intCast(n)) });
            try e.ops.copyRows(e.s, dr.prev, 8, dr.result + (slot - 1) * 8, steps * 8, 8, n);
        }
        try Probe.check(dr.probe, .tokens, 0, dr.result, n * steps * 8);
    }

    pub fn pass(dr: *Drafter, e: *const Engine, ch: *const prompt.Chunk, rd: *const round.Round, cs: *const prompt.Caches, rings: []const u64, tokens: []const i64, q0: []const i64, slots: []const i64, steps: usize) !void {
        const n = slots.len;
        if (n == 0 or n > dr.slots or q0.len != n or tokens.len != n or steps == 0 or steps > steps_max) return error.BadDraftPass;
        for (slots, q0, tokens) |s, q, t| {
            if (s < 0 or s >= dr.slots or t < 0 or t >= e.c.vocab) return error.BadDraftPass;
            try dr.target.resolve(e, rd, @intCast(s), q);
        }
        try prompt.fill(e, ch.wlo, 0, 8);
        try dr.prepare(e, tokens, q0, slots);
        try dr.fusion(e, ch, slots);
        const comp = try dr.backbone(e, ch, cs, rings, q0, slots);
        try dr.correction(e, ch, rings[36], comp, n, steps);
        var host: [draft.max_streams * steps_max]i64 = undefined;
        try e.s.synchronize();
        try e.d.check(e.d.api.cuMemcpyDtoH_v2(&host, dr.result, n * steps * 8), "cuMemcpyDtoH");
        for (0..n) |i| @memcpy(dr.drafts[i][0..steps], host[i * steps ..][0..steps]);
    }
};
