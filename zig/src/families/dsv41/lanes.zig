//! DeepSeek-V4.1-Flash behind TensorFold 1.0's lane core (core/lanes): the round loop picks each round's streams and
//! windows and keeps the accepted rows; this backend runs them on the port's model (model.zig) with the served lane's
//! arithmetic. Each stream has a pool slot (its window rings, positional stores and drafter rings) and an extent of
//! the shared compressed plane (first fit on the cache grid, optionally grown between rounds), and
//! its ids by position on both ranks (Engram's n-grams). verify is one round over every window (round.zig) with each
//! row drawn by the served sampler (sampling.zig) at its keyed position, and the drafting streams' window rows
//! absorbed into their drafter rings at once (the served eager absorb: the rows past the kept ones sit where the
//! drafter never reads, and the next window writes over them); draft is one batched drafter pass (draft.zig) for
//! every stream asked, the drafts held for the next round with their confidences, whose sigmoids are each draft's
//! chance of landing once the earlier ones did (probabilities: their running products, the chance that a draft and
//! every earlier one land; the round loop's allocation trims the windows by them). The caches are
//! positional, so keep only checks that a path is a prefix. Rank 0 runs the core; before each primitive it sends rank
//! 1 the primitive's inputs over the ranks' link, and rank 1 (follow) runs the same primitive: both ranks issue the
//! same kernels and collectives in the same order. The drafted reply is the serial one: every row is drawn with its
//! stream's key at its own position, whatever the round's composition.
const std = @import("std");
const lanes = @import("lanes");
const lp = lanes.logits_processor;
const model = @import("model.zig");
const round = @import("round.zig");
const draft = @import("draft.zig");
const hybrid = @import("hybrid_spark.zig");
const sampling = @import("sampling.zig");
const link = @import("link.zig");
const cuda = @import("cuda");
const spill_tier = @import("spill_tier.zig");
const parts = @import("parts.zig");
const kv_lanes = @import("kv_lanes.zig");
const shard = @import("shard.zig");
const tree_spec = @import("tree_spec.zig");
const tree_gpu = @import("tree_gpu.zig");
const rank_wire = @import("rank_wire.zig");
const fingerprint = @import("fingerprint.zig");

const be = lanes.backend;
const Model = model.Model;
const max_streams = model.max_streams;
const max_rows = round.max_rows;

pub const LoopRunParams = if (@hasDecl(model, "LoopRunParams")) model.LoopRunParams else lanes.stream.LoopRunParams;
pub const CdRef = @FieldType(LoopRunParams, "cd_ref");
pub const LoopMode = lanes.stream.LoopMode;

fn validLoop(p: LoopRunParams) bool {
    return p.depth >= 1 and p.depth <= 4 and std.math.isFinite(p.cd_omega) and p.cd_omega >= 0 and p.cd_omega <= 1 and std.math.isFinite(p.cd_margin) and p.cd_margin >= 0 and p.cd_margin <= 1;
}

fn streamLoopParams(p: lanes.stream.LoopRunParams, max_depth: u8) !LoopRunParams {
    const params: LoopRunParams = .{
        .depth = p.depth,
        .cd_ref = @fromBackingInt(@intCast(@backingInt(p.cd_ref))),
        .cd_omega = p.cd_omega,
        .cd_space = @fromBackingInt(@backingInt(p.cd_space)),
        .cd_margin = p.cd_margin,
    };
    if (!validLoop(params)) return error.BadLoopParams;
    if (params.depth > max_depth) return error.LoopEngineUnavailable;
    return params.canonical();
}

pub fn loopMaxDepth(m: *const Model) u8 {
    if (@hasField(Model, "loop_adapter")) {
        if (m.loop_adapter) |*ad| {
            if (ad.is_zero) return 4;
            return m.loop_state.max_depth;
        }
    }
    return 1;
}

fn fillChunk(m: *Model, seq: []const i32, start: usize, n: usize, replay: usize, p: LoopRunParams) !bool {
    const chunk = seq[0 .. start + n];
    if (@hasDecl(Model, "fillChunkAtFloors")) return m.fillChunkAtFloors(chunk, start, n, replay, seq.len -| @max(m.cfg.window, m.eng.draft_window), p);
    if (@hasDecl(Model, "fillChunkLoop")) return m.fillChunkLoop(chunk, start, n, replay, p);
    if (p.active()) return error.LoopEngineUnavailable;
    return m.fillChunk(chunk, start, n, replay);
}

fn verify(m: *Model, rows: round.Rows, absorb: []const bool, p: LoopRunParams) !void {
    if (@hasDecl(Model, "verifyLoop")) return m.verifyLoop(rows, absorb, p);
    if (p.active()) return error.LoopEngineUnavailable;
    return m.verify(rows, absorb);
}

/// The spill tier on rank 0 (the prompt cache's Tier) and on a follower, over this rank's planes (spill_tier.zig).
pub const SpillTier = spill_tier.Leader(Model.SpillDev);
pub const SpillFollower = spill_tier.Follower(Model.SpillDev);

comptime {
    // parts.zig keeps lanes' block and growth slack (it is self-contained so `zig test` runs it alone)
    std.debug.assert(lanes.copy_index.max_rows <= round.max_rows and lanes.copy_index.max_rows <= draft.max_absorb);
    std.debug.assert(lanes.copy_index.max_rows + 2 <= @import("prompt.zig").raw_rows);
    std.debug.assert(parts.chunk_rows == model.chunk_rows and parts.growth_rows == growth_rows);
}

/// A window of the pending row and the drafter's block: the widest one the gates checked row for row.
pub const window_rows = 6;

const SuffixFill = struct {
    rows: usize = 0,
    match: usize = 8,
    const max_match = 16;
    // Both the target and the drafter scatter ahead into positional rings.
    // Within their slack, a rejected suffix cannot alias any visible past row.
    const max_width = @min(draft.ring_extra, @import("prompt.zig").ring_extra, round.default_rows);

    fn parse(rows: ?[]const u8, match: ?[]const u8) !SuffixFill {
        const n = try std.fmt.parseInt(usize, rows orelse "0", 10);
        if (n == 0) return .{};
        const k = try std.fmt.parseInt(usize, match orelse "8", 10);
        if (n > max_width or k == 0 or k > max_match) return error.BadSuffixFill;
        return .{ .rows = n, .match = k };
    }

    // Match [context suffix ending at pending, entire held DSpark trunk].
    // Return only historical successors. A divergent sibling would alias the
    // trunk's ring slot and the ratio-2 compressor's positional store.
    fn tail(f: SuffixFill, context: []const u32, trunk: []const u32, room: usize) []const u32 {
        const limit = @min(f.rows, room) -| (1 + trunk.len);
        if (limit == 0 or trunk.len == 0 or context.len <= f.match + trunk.len) return &.{};
        var needle: [max_match + draft.max_block]u32 = undefined;
        @memcpy(needle[0..f.match], context[context.len - f.match ..]);
        const len = f.match + trunk.len;
        @memcpy(needle[f.match..len], trunk);
        const at = std.mem.lastIndexOf(u32, context[0 .. context.len - 1], needle[0..len]) orelse return &.{};
        const start = at + len;
        return context[start..][0..@min(limit, context.len - start)];
    }
};

/// The image rows a fill_images frame carries at most.
pub const image_piece = 32 << 10;
const vision_mod = @import("vision.zig");
const ImageSpan = @import("prompt.zig").Span;
const Image = lanes.stream.Image;

fn bulkImages(world: usize) bool {
    return world == 2 and (std.mem.eql(u8, getenv("TF_DS_VISION_DP2") orelse "", "1") or
        std.mem.eql(u8, getenv("TF_DS_VISION_ASYNC") orelse "", "1"));
}

/// A gate's diagnostic (the tools' --logits-sha 1): each prompt's logits' sha256 on stderr.
pub var logits_sha = false;
pub var decode_logits_sha = false;

/// The primitives rank 0 sends rank 1 (each frame: kind u8, step u64, its fields little-endian).
/// fill_resume (TF_FILL_CHUNKS' pieces) is 12: 11 stays unused (a frame of it is BadFrame), both ranks run one build.
/// With the spill tier on: rank_wire's frames (spill_tier: restores' agreement, guards, and the notices of rank 0's
/// write at keep and point metadata: keep/share/touch/forget, tracked like every other command). TF_DS_KV_SHARD adds
/// rank_wire too (rank_wire.zig's frames: the parts' agreement, each plan's ops, each transfer's
/// shard_xfer/shard_finish, the digest checks). Both on together share one rank_wire Leader (Lanes.rw, rank 0) and
/// one Follower a follower (PairFollower): one Tracker sees every frame of the pair. (Kind 11, the untracked spill
/// notes of round 2, is gone: a frame of it is BadFrame.)
pub const Kind = enum(u8) { fill_begin = 1, fill_chunk = 2, verify = 3, pass = 4, snap_save = 5, snap_restore = 6, snap_drop = 7, fill_images = 8, done = 9, rank_wire = 10, fill_resume = 12, copy_verify = 13, tree_verify = 14, tree_commit = 15, tree_pass = 16, tree_commit_pass = 17, extent_copy = 18, vision_pair = 19 };

comptime {
    std.debug.assert(@backingInt(Kind.rank_wire) == @import("rank_wire.zig").lanes_kind);
}

/// A frame being written.
pub const Wire = struct {
    buf: std.ArrayList(u8) = .empty,

    pub fn begin(w: *Wire, gpa: std.mem.Allocator, kind: Kind, step: u64) !void {
        w.buf.clearRetainingCapacity();
        try w.int(gpa, u8, @backingInt(kind));
        try w.int(gpa, u64, step);
    }

    pub fn int(w: *Wire, gpa: std.mem.Allocator, comptime T: type, v: T) !void {
        var b: [@sizeOf(T)]u8 = undefined;
        std.mem.writeInt(T, &b, v, .little);
        try w.buf.appendSlice(gpa, &b);
    }

    pub fn ids(w: *Wire, gpa: std.mem.Allocator, v: []const i32) !void {
        try w.int(gpa, u32, @intCast(v.len));
        try w.buf.ensureUnusedCapacity(gpa, v.len * 4);
        for (v) |x| try w.int(gpa, i32, x);
    }

    /// The stock tuple has an empty suffix, preserving the original frame.
    fn loopParams(w: *Wire, gpa: std.mem.Allocator, p: LoopRunParams) !void {
        if (std.meta.eql(p, LoopRunParams{})) return;
        if (!validLoop(p)) return error.BadLoopParams;
        if (!@hasDecl(rank_wire, "encodeLoopParams")) return error.LoopEngineUnavailable;
        var bytes: [rank_wire.loop_params_bytes]u8 = undefined;
        try w.buf.appendSlice(gpa, rank_wire.encodeLoopParams(p, &bytes));
    }

    pub fn deinit(w: *Wire, gpa: std.mem.Allocator) void {
        w.buf.deinit(gpa);
    }
};

/// A verify frame's window: slot, extent, first position, absorb, ids; TF_DS_KV_SHARD (`sharded`) adds its extent's
/// part (u8) and generation (u64), so a follower refuses a round for a reused extent. Off, the bytes are as ever.
pub fn writeWin(w: *Wire, gpa: std.mem.Allocator, win: Win, sharded: bool) !void {
    try w.int(gpa, u32, @intCast(win.slot));
    try w.int(gpa, u64, win.base);
    try w.int(gpa, u64, win.end);
    try w.int(gpa, u64, win.start);
    try w.int(gpa, u8, @intFromBool(win.absorb));
    try w.ids(gpa, win.ids);
    if (sharded) {
        if (win.part < 0 or win.part >= parts.max_parts) return error.BadPart;
        try w.int(gpa, u8, @intCast(win.part));
        try w.int(gpa, u64, win.gen);
    }
}

/// writeWin's window read back, its ids into `ids` (the window's slice points there).
pub fn readWin(r: *Reader, gpa: std.mem.Allocator, ids: *std.ArrayList(i32), sharded: bool) !Win {
    const slot: usize = try r.int(u32);
    const base: usize = @intCast(try r.int(u64));
    const end: usize = @intCast(try r.int(u64));
    const start: usize = @intCast(try r.int(u64));
    const absorb = try r.int(u8) != 0;
    try r.ids(gpa, ids);
    var win: Win = .{ .slot = slot, .base = base, .end = end, .start = start, .absorb = absorb, .ids = ids.items };
    if (sharded) {
        win.part = try r.int(u8);
        win.gen = try r.int(u64);
    }
    return win;
}

/// A frame being read.
pub const Reader = struct {
    b: []const u8,
    at: usize = 0,

    pub fn int(r: *Reader, comptime T: type) !T {
        const n = @sizeOf(T);
        if (r.at + n > r.b.len) return error.ShortFrame;
        const v = std.mem.readInt(T, r.b[r.at..][0..n], .little);
        r.at += n;
        return v;
    }

    fn loopParams(r: *Reader) !LoopRunParams {
        const suffix = r.rest();
        if (suffix.len == 0) return .{};
        if (!@hasDecl(rank_wire, "decodeLoopParams")) return error.LoopEngineUnavailable;
        const wire_params = try rank_wire.decodeLoopParams(suffix);
        const p = wire_params;
        if (!validLoop(p)) return error.BadLoopParams;
        return p;
    }

    fn fillChunkFields(r: *Reader, len: usize, slot_params: LoopRunParams) !struct { start: usize, n: usize, replay: usize } {
        const start: usize = @intCast(try r.int(u64));
        const n: usize = try r.int(u32);
        const replay: usize = @intCast(try r.int(u64));
        if (!std.meta.eql(slot_params, try r.loopParams())) return error.LoopParamsMismatch;
        if (n == 0 or n > model.chunk_rows or start > len or n > len - start or
            start % 2 != 0 or (n % 2 != 0 and n != len - start)) return error.BadChunk;
        return .{ .start = start, .n = n, .replay = replay };
    }

    /// The frame's bytes after those read.
    pub fn rest(r: *Reader) []const u8 {
        const b = r.b[r.at..];
        r.at = r.b.len;
        return b;
    }

    /// A list of ids written by Wire.ids, into `out` (replacing it).
    pub fn ids(r: *Reader, gpa: std.mem.Allocator, out: *std.ArrayList(i32)) !void {
        const n = try r.int(u32);
        try out.resize(gpa, n);
        for (out.items) |*x| x.* = try r.int(i32);
    }
};

/// A window of a round as both ranks build it: its stream's slot and extent, its first position, whether its rows'
/// taps go into the drafter, its rows' ids; TF_DS_KV_SHARD: its extent's part (the rank holding its compressed rows;
/// -1: its base's, which round.Rows.ownerOf derives and checks) and its extent's generation (parts.zig: a follower
/// refuses a round naming a reused extent).
pub const Win = struct { loop_params: LoopRunParams = .{}, slot: usize, base: usize, end: usize, start: usize, absorb: bool, ids: []const i32, part: i64 = -1, gen: u64 = 0 };

// For graph replay, group multi-stream packs up to 16 rows into widths
// 4/8/12/16. Append at most three causal successors of the LAST window.
// The lane core never sees them and DSpark never absorbs their taps.
const graph_pad_ids: [3]i32 = @splat(0);

fn graphPadding(wins: []const Win, bound: usize, cap: usize) ?Win {
    if (wins.len < 2 or wins.len == max_streams) return null;
    var rows: usize = 0;
    var deepest: usize = 0;
    for (wins) |w| {
        rows += w.ids.len;
        deepest = @max(deepest, w.start + w.ids.len);
    }
    const width = std.mem.alignForward(usize, rows, 4);
    if (width == rows or width > @min(bound, round.default_rows)) return null;
    const last = wins[wins.len - 1];
    const n = width - rows;
    const start = last.start + last.ids.len;
    // Keep every real row's context bucket, the compressor's final scratch
    // pair and the past window read by the earliest row, including ring wrap.
    if (last.ids.len + n > @import("prompt.zig").ring_extra or
        start + n > (last.end - last.base) -| 2 or
        start + n > @min(cap, round.bucketFor(deepest, cap))) return null;
    return .{ .loop_params = last.loop_params, .slot = last.slot, .base = last.base, .end = last.end, .start = start, .ids = graph_pad_ids[0..n], .absorb = false };
}

fn checkVerifyParams(slots: []const LoopRunParams, wins: []const Win, params: LoopRunParams) !void {
    for (wins) |w| {
        if (w.slot >= slots.len) return error.BadSlot;
        // r34 adaptive loop depth: an active recurrent slot may downshift to stock depth=1 on a verify round.
        if (!std.meta.eql(slots[w.slot], params) and !(slots[w.slot].active() and !params.active())) return error.LoopParamsMismatch;
    }
}

/// Keep the common case on the caller's original buffers. For a mixed round,
/// group all windows with the same tuple, retaining their original output slices.
fn verifyGroups(target: anytype, windows: []const be.Window, wins: *[max_streams]Win, out: []be.Verified) !void {
    const real = wins[0..windows.len];
    const first = real[0].loop_params;
    for (real[1..]) |w| {
        if (!std.meta.eql(first, w.loop_params)) break;
    } else return target.verifyGroup(first, windows, wins, out);

    var done: [max_streams]bool = @splat(false);
    var group: [max_streams]Win = undefined;
    var inputs: [max_streams]be.Window = undefined;
    var outputs: [max_streams]be.Verified = undefined;
    for (real, 0..) |w, start| {
        if (done[start]) continue;
        var n: usize = 0;
        for (start..real.len) |i| {
            if (!std.meta.eql(w.loop_params, real[i].loop_params)) continue;
            group[n] = real[i];
            inputs[n] = windows[i];
            outputs[n] = out[i];
            done[i] = true;
            n += 1;
        }
        try target.verifyGroup(w.loop_params, inputs[0..n], &group, outputs[0..n]);
    }
}

/// The rows of a round (round.Rows' slices point here).
pub const Built = struct {
    ids: [max_rows]i64 = undefined,
    pos: [max_rows]i64 = undefined,
    slots: [max_rows]i64 = undefined,
    bases: [max_rows]i64 = undefined,
    ends: [max_rows]i64 = undefined,
    parts: [max_rows]i64 = undefined, // TF_DS_KV_SHARD: each row's part, plain data for the attention (Win.part)
    wins: [max_streams]round.Window = undefined,
    absorb: [max_streams]bool = undefined,
    r: usize = 0,
    n: usize = 0,

    /// Each window's ids written at its positions in its slot's sequence (the rows past them dropped: the rejected
    /// rows of the last round), then the round's rows in window order.
    pub fn build(b: *Built, gpa: std.mem.Allocator, seqs: *[max_streams]std.ArrayList(i32), wins: []const Win) !round.Rows {
        if (wins.len == 0 or wins.len > max_streams) return error.BadRound;
        b.r = 0;
        b.n = wins.len;
        for (wins, 0..) |w, i| {
            if (w.slot >= max_streams or w.ids.len == 0) return error.BadRound;
            if (b.r + w.ids.len > max_rows) return error.WindowTooWide;
            const seq = &seqs[w.slot];
            if (seq.items.len < w.start) return error.SequenceGap;
            try seq.resize(gpa, w.start + w.ids.len);
            @memcpy(seq.items[w.start..], w.ids);
            for (w.ids, 0..) |id, j| {
                b.ids[b.r + j] = id;
                b.pos[b.r + j] = @intCast(w.start + j);
                b.slots[b.r + j] = @intCast(w.slot);
                b.bases[b.r + j] = @intCast(w.base);
                b.ends[b.r + j] = @intCast(w.end);
                b.parts[b.r + j] = w.part;
            }
            b.wins[i] = .{ .row = b.r, .n = w.ids.len, .seq = &.{} };
            b.absorb[i] = w.absorb;
            b.r += w.ids.len;
        }
        // A padding window can grow the preceding stream's allocation.
        // Bind all Engram slices after the last resize, on both ranks.
        for (wins, b.wins[0..wins.len]) |w, *built_win| {
            const end = w.start + w.ids.len;
            if (end > seqs[w.slot].items.len) return error.BadRound;
            built_win.seq = seqs[w.slot].items[0..end];
        }
        const R = b.r;
        return .{ .ids = b.ids[0..R], .pos = b.pos[0..R], .slots = b.slots[0..R], .bases = b.bases[0..R], .ends = b.ends[0..R], .windows = b.wins[0..b.n], .parts = b.parts[0..R] };
    }
};

/// Whether [lo, hi) meets any of `used`.
fn clashes(used: []const [2]usize, lo: usize, hi: usize) bool {
    for (used) |u| if (lo < u[1] and u[0] < hi) return true;
    return false;
}

/// Marks round down to the preceding cache boundary.
fn markEnds(marks: []const u32, at: usize, grid: usize) bool {
    for (marks) |w| if (w / grid * grid == at) return true;
    return false;
}

// -- pictures in a resumed pass (recipe 0006; spill v2 restores take the same path as memory resumes) ------------------

/// A picture's span [at, at + tokens) of the runtime sequence `seq` (the prompt's ids, each the placeholder `image_id`
/// there) made dead: negative, so no Engram n-gram reaches into or across it.
pub fn markPicture(seq: []i32, at: usize, tokens: usize, image_id: u32) !void {
    if (tokens == 0 or at + tokens > seq.len) return error.BadImageSpan;
    for (seq[at..][0..tokens]) |*q| {
        if (q.* != @as(i64, image_id)) return error.BadImageSpan;
        q.* = -1;
    }
}

/// Whether a pass resuming at `resume_at` needs a picture's rows (the tower's run over it): a picture wholly before the
/// cut is in the resumed state's rows and needs none; one straddling or after it gets all of its rows, of which the
/// chunks embed only the positions at or past the cut (prompt.overlap).
pub fn pictureNeedsRows(at: usize, tokens: usize, resume_at: usize) bool {
    return at + tokens > resume_at;
}

/// A resumed sequence checked against its request: `ids` everywhere but the pictures' spans, which are negative
/// (spill_state.checkEngramSeq over the request's own pictures). The tests' oracle for what markPicture builds; a
/// restored resume needs no run of it (the pass's own comment says why).
pub fn checkPictureSeq(gpa: std.mem.Allocator, seq: []const i32, ids: []const u32, images: []const lanes.stream.Image) !void {
    const sp = try gpa.alloc([2]usize, images.len);
    defer gpa.free(sp);
    for (images, sp) |img, *x| x.* = .{ img.at, img.tokens };
    try model.Model.spill.checkEngramSeq(seq, ids, sp);
}

test "pictures in a resumed pass: spans dead in the sequence, rows only for those the cut does not hold, the Engram check" {
    const gpa = std.testing.allocator;
    const ph: u32 = 129264;
    // a prompt of 40 tokens: a picture at [4, 10), one straddling a cut at 16 ([14, 20)), one after it at [30, 34)
    var ids: [40]u32 = undefined;
    for (&ids, 0..) |*x, i| x.* = @intCast(1000 + i);
    const imgs = [_]lanes.stream.Image{ .{ .at = 4, .tokens = 6, .bytes = "" }, .{ .at = 14, .tokens = 6, .bytes = "" }, .{ .at = 30, .tokens = 4, .bytes = "" } };
    for (imgs) |img| @memset(ids[img.at..][0..img.tokens], ph);
    var seq: [40]i32 = undefined;
    for (&seq, ids) |*q, id| q.* = @intCast(id);
    for (imgs) |img| try markPicture(&seq, img.at, img.tokens, ph);
    try checkPictureSeq(gpa, &seq, &ids, &imgs);
    // resuming at 16: the first picture is in the state, the straddling one and the later one run the tower
    try std.testing.expect(!pictureNeedsRows(4, 6, 16));
    try std.testing.expect(pictureNeedsRows(14, 6, 16));
    try std.testing.expect(pictureNeedsRows(30, 4, 16));
    try std.testing.expect(!pictureNeedsRows(14, 2, 16)); // (ending exactly at the cut: wholly before it)
    try std.testing.expect(pictureNeedsRows(4, 6, 0)); // a fresh pass: every picture
    // a sequence whose picture positions were not made dead, or a text id changed: refused
    var live = seq;
    live[15] = @intCast(ph);
    try std.testing.expectError(error.EngramSeqMismatch, checkPictureSeq(gpa, &live, &ids, &imgs));
    var other = seq;
    other[12] += 1;
    try std.testing.expectError(error.EngramSeqMismatch, checkPictureSeq(gpa, &other, &ids, &imgs));
    // a picture span that does not hold the placeholder, or runs past the prompt: refused before anything runs
    var bad = seq;
    try std.testing.expectError(error.BadImageSpan, markPicture(&bad, 10, 3, ph));
    try std.testing.expectError(error.BadImageSpan, markPicture(&bad, 38, 4, ph));
    try std.testing.expectError(error.BadImageSpan, markPicture(&bad, 4, 0, ph));
}

/// A fixed token allowance for the next turn, independent of cache block size.
pub const growth_rows = 16 * model.chunk_rows;

fn fastPlacement() bool {
    return std.mem.eql(u8, getenv("TF_DS_SLAB_FAST_PLACE") orelse "0", "1");
}

// Sort once by start. The three end policies and every eviction probe have
// the same order. Age zero is immovable, other ages retain snapshot order.
const Sweep = struct {
    const Interval = struct {
        start: usize,
        rows: usize,
        extent: usize,
        age: usize,

        fn less(_: void, a: Interval, b: Interval) bool {
            return a.start < b.start;
        }
    };
    const Mode = enum { growth, extent, rows };
    const hard_only = std.math.maxInt(usize);
    const Small = [128]Interval;

    buf: []Interval,
    len: usize = 0,
    kept: usize = 0,

    fn hard(s: *Sweep, start: usize, end: usize) void {
        s.buf[s.len] = .{ .start = start, .rows = end, .extent = end, .age = 0 };
        s.len += 1;
    }

    fn keep(s: *Sweep, start: usize, rows: usize, extent: usize) void {
        s.kept += 1;
        s.buf[s.len] = .{ .start = start, .rows = start + rows, .extent = @max(extent, start + rows), .age = s.kept };
        s.len += 1;
    }

    fn sort(s: Sweep) void {
        const rows = s.buf[0..s.len];
        if (rows.len < 2) return;
        var varying: usize = 0;
        var sorted = true;
        for (rows[1..], rows[0 .. rows.len - 1]) |cur, prev| {
            varying |= cur.start ^ prev.start;
            sorted = sorted and prev.start <= cur.start;
        }
        if (sorted) return;
        // A small fragmented slab often fits in a byte after discarding
        // common alignment bits. Count just the occupied range in that case.
        var tmp: Small = undefined;
        const shift: std.math.Log2Int(usize) = @intCast(@ctz(varying));
        const hi = varying >> shift;
        if (rows.len <= tmp.len and hi < 256) {
            var offsets: [256]u8 = undefined;
            @memset(offsets[0 .. hi + 1], 0);
            for (rows) |u| offsets[(u.start >> shift) & hi] += 1;
            var count: u8 = 0;
            for (offsets[0 .. hi + 1]) |*v| {
                const n = v.*;
                v.* = count;
                count += n;
            }
            for (rows) |u| {
                const off = &offsets[(u.start >> shift) & hi];
                tmp[off.*] = u;
                off.* += 1;
            }
            @memcpy(rows, tmp[0..rows.len]);
        } else std.mem.sortUnstable(Interval, rows, {}, Interval.less);
    }

    fn fit(s: Sweep, size: usize, cap: usize, grid: usize, mode: Mode, skip: usize) ?usize {
        if (size > cap) return null;
        var base: usize = 0;
        for (s.buf[0..s.len]) |u| {
            if (u.start >= base + size) break;
            if (u.age != 0 and u.age <= skip) continue;
            const end = if (u.age == 0) u.rows else switch (mode) {
                .growth => u.extent +| growth_rows,
                .extent => u.extent,
                .rows => u.rows,
            };
            if (end <= base) continue;
            // All lower aligned starts now overlap this interval or a
            // previous one. No later start can repair a fit past the cap.
            if (end > cap - size) return null;
            base = std.mem.alignForward(usize, end, grid);
            if (base > cap - size) return null;
        }
        return base;
    }

    fn soft(s: Sweep, size: usize, cap: usize, grid: usize) ?usize {
        inline for (.{ Mode.growth, Mode.extent, Mode.rows }) |mode| {
            if (s.fit(size, cap, grid, mode, 0)) |b| return b;
        }
        return null;
    }
};

/// The first fit of `size` clear of `live` and of kept extents plus growth_rows, else of their extents, else of their rows.
pub fn placeSoft(gpa: std.mem.Allocator, live: []const [2]usize, kept: []const [3]usize, size: usize, cap: usize, grid: usize) !?usize {
    if (fastPlacement()) {
        // Standalone callers have no lane-owned scratch. Live lanes use
        // placement() below, including for sets larger than the inline buffer.
        var small: Sweep.Small = undefined;
        const n = live.len + kept.len;
        const buf = if (n <= small.len) small[0..n] else try gpa.alloc(Sweep.Interval, n);
        defer if (n > small.len) gpa.free(buf);
        var sweep: Sweep = .{ .buf = buf };
        for (live) |u| sweep.hard(u[0], u[1]);
        for (kept) |k| sweep.keep(k[0], k[1], k[2]);
        sweep.sort();
        return sweep.soft(size, cap, grid);
    }
    return placeSoftScan(gpa, live, kept, size, cap, grid);
}

fn placeSoftScan(gpa: std.mem.Allocator, live: []const [2]usize, kept: []const [3]usize, size: usize, cap: usize, grid: usize) !?usize {
    var used: std.ArrayList([2]usize) = .empty;
    defer used.deinit(gpa);
    try used.appendSlice(gpa, live);
    for (kept) |k| try used.append(gpa, .{ k[0], @max(k[2], k[0] + k[1]) + growth_rows });
    if (placeScan(used.items, size, cap, grid)) |b| return b;
    used.shrinkRetainingCapacity(live.len);
    for (kept) |k| try used.append(gpa, .{ k[0], @max(k[2], k[0] + k[1]) });
    if (placeScan(used.items, size, cap, grid)) |b| return b;
    used.shrinkRetainingCapacity(live.len);
    for (kept) |k| try used.append(gpa, .{ k[0], k[0] + k[1] });
    return placeScan(used.items, size, cap, grid);
}

test "a placement leaves a kept state room to grow while one fits so" {
    const c = model.chunk_rows;
    const gpa = std.testing.allocator;
    const kept = [_][3]usize{.{ 0, 48 * c, 50 * c }}; // rows [0, 48c), its stream's extent to 50c
    try std.testing.expectEqual(@as(?usize, 50 * c + growth_rows), try placeSoft(gpa, &.{}, &kept, 4 * c, 128 * c, c));
    // no room past the growth: flush against the extent, as before
    try std.testing.expectEqual(@as(?usize, 50 * c), try placeSoft(gpa, &.{}, &kept, 4 * c, 50 * c + growth_rows, c));
}

test "a kept state's tail stays free while a placement fits elsewhere" {
    const c = model.chunk_rows;
    const gpa = std.testing.allocator;
    const kept = [_][3]usize{.{ 0, 4 * c, 5 * c }}; // rows [0, 4c), its stream's extent to 5c
    try std.testing.expectEqual(@as(?usize, 5 * c), try placeSoft(gpa, &.{}, &kept, 4 * c, 16 * c, c));
    // no room clear of the tail: the rows alone are held back
    const live = [_][2]usize{.{ 9 * c, 16 * c }};
    try std.testing.expectEqual(@as(?usize, 4 * c), try placeSoft(gpa, &live, &kept, 5 * c, 16 * c, c));
    try std.testing.expectEqual(@as(?usize, null), try placeSoft(gpa, &live, &kept, 6 * c, 16 * c, c));
}

/// Whether, with an extent of `size` at `b` taken besides `used`, another extent of `size` still fits in [0, cap).
pub fn roomAfter(gpa: std.mem.Allocator, used: []const [2]usize, b: usize, size: usize, cap: usize, grid: usize) !bool {
    const all = try gpa.alloc([2]usize, used.len + 1);
    defer gpa.free(all);
    @memcpy(all[0..used.len], used);
    all[used.len] = .{ b, b + size };
    return place(all, size, cap, grid) != null;
}

test "a copy that fills the pool leaves no room for another request of its size" {
    const c = model.chunk_rows;
    // three live extents of 4 chunks in a 16-chunk pool: a fourth fits, and leaves no room for a fifth
    const used = [_][2]usize{ .{ 0, 4 * c }, .{ 4 * c, 8 * c }, .{ 8 * c, 12 * c } };
    const gpa = std.testing.allocator;
    const b = place(&used, 4 * c, 16 * c, c).?;
    try std.testing.expectEqual(@as(usize, 12 * c), b);
    try std.testing.expect(!try roomAfter(gpa, &used, b, 4 * c, 16 * c, c));
    // two live extents: the third leaves room for a fourth
    const b2 = place(used[0..2], 4 * c, 16 * c, c).?;
    try std.testing.expect(try roomAfter(gpa, used[0..2], b2, 4 * c, 16 * c, c));
}

/// First grid-aligned extent of `size` positions in [0, cap) clear of `used`.
pub fn place(used: []const [2]usize, size: usize, cap: usize, grid: usize) ?usize {
    if (!fastPlacement()) return placeScan(used, size, cap, grid);
    var small: Sweep.Small = undefined;
    const a = std.heap.page_allocator;
    const buf = if (used.len <= small.len) small[0..used.len] else a.alloc(Sweep.Interval, used.len) catch return placeScan(used, size, cap, grid);
    defer if (used.len > small.len) a.free(buf);
    var sweep: Sweep = .{ .buf = buf };
    for (used) |u| sweep.hard(u[0], u[1]);
    sweep.sort();
    return sweep.fit(size, cap, grid, .rows, 0);
}

fn placeScan(used: []const [2]usize, size: usize, cap: usize, grid: usize) ?usize {
    var base: usize = 0;
    while (base + size <= cap) {
        var clash: ?usize = null;
        for (used) |u| {
            if (base < u[1] and u[0] < base + size) clash = @max(clash orelse 0, u[1]);
        }
        const past = clash orelse return base;
        base = std.mem.alignForward(usize, past, grid);
    }
    return null;
}

/// The token a row's logits draw at absolute position `position`: greedy without sampling (or at temperature 0),
/// else the served sampler with the stream's key.
pub fn draw(row: []const f32, position: u64, s: ?lanes.Sampling) !u32 {
    const sm = s orelse return @intCast(try sampling.argmax(row));
    if (sm.temperature <= 0) return @intCast(try sampling.argmax(row));
    const t = try sampling.sampleRow(row, position, .{ .seed = sm.seed, .temperature = sm.temperature, .top_k = sm.top_k, .top_p = sm.top_p, .min_p = sm.min_p });
    return @intCast(t);
}

/// Where rank 0's backend calls spend their time (ns, summed; --profile): a round's frame to rank 1, its forward
/// and absorb (synchronized apart), the logits' copy to the host and the draws; the drafter passes; the prefills.
pub const Profile = struct {
    send: u64 = 0,
    enqueue: u64 = 0,
    forward: u64 = 0,
    absorb: u64 = 0,
    logits: u64 = 0,
    sample: u64 = 0,
    pass: u64 = 0,
    prefill: u64 = 0,
    rounds: u64 = 0,
    rows: u64 = 0,
    passes: u64 = 0,
    pass_streams: u64 = 0,
    prefills: u64 = 0,
};

/// A round-cost table "30.0,35.2,..." (TF_DS_ROUND_MS's form): ms by rows from 1.
pub const parseMs = draft.parseRoundMs;

/// A calibration weight ("0.5"): finite, from 0 (off) to 1 (TF_DS_T25_DRAFT_CAL).
pub fn parseCalWeight(text: []const u8) !f64 {
    const v = try std.fmt.parseFloat(f64, std.mem.trim(u8, text, " "));
    if (!std.math.isFinite(v) or v < 0.0 or v > 1.0) return error.BadDraftCal;
    return v;
}

/// A stream's place in the pool and the drafts it holds; TF_DS_KV_SHARD: its planner stream, part and generation
/// (parts.zig's Live), and whether its first decode round ran (planDecode).
const Lane = struct {
    copy_policy: hybrid.Policy = .{},
    loop_params: LoopRunParams = .{},
    slot: usize,
    base: usize,
    end: usize,
    id: u64 = 0,
    part: u8 = 0,
    gen: u64 = 0,
    decoding: bool = false,
    mixed_depth: bool = false,
    first_logprob: ?lp.TokenLogprob = null,
    first: u64 = 0, // the prompt's draw (a handle)
    tree_ready: bool = false,
    adaptive_arm: ?tree_spec.Arm = null,
    held: [draft.max_block]u32 = undefined,
    confs: [draft.max_block]f32 = undefined,
    nheld: usize = 0,
    suffix_count: usize = 0,
    saw_think_end: bool = false,
    think_scan_pos: usize = 0,
    // While a longer trunk-confirmed proposal is queued, a plain copy (which
    // the core considers first) would hide it. Resume that proposer when the
    // window is consumed, the stream is cancelled, or its prompt is replaced.
    deferred_copy: ?lanes.proposer.Proposer = null,

    fn resumeCopy(l: *Lane, s: *lanes.Stream) void {
        if (l.deferred_copy) |copy| {
            s.proposer = copy;
            l.deferred_copy = null;
        }
    }
};

extern "c" fn exp(x: f64) f64;

/// A kept prompt state (the prompt cache's saved state, kept at a chunk end the prompt pass reached before its
/// replay): the slot's own part on the device (Model.snapCopy), and the extent its compressed rows stay in,
/// [base, base + at), held back from placement while it lives. Stale: a placement needed that room (its restore fails
/// and the prompt runs from 0).
pub const Snap = struct {
    prefix_tag: u64 = 0,
    id: u64,
    at: usize,
    base: usize,
    buf: cuda.DeviceBuffer,
    stale: bool = false,
    wanted: u64 = 0, // when a request first waited for the live stream that holds these rows (placeKept; 0: none)
    end: usize = 0, // the extent end of the stream that kept it (placement holds [base, end) back while room allows)
    slot: u32 = 0, // the slot it was kept from (the spill tier's keep note: a follower reads the prompt's ids there)
    loading: bool = false, // a restore's destination: its rows held back, not usable until every rank installed it
    restored: bool = false, // read back from the spill tier
    decoded: bool = false,
    part: u8 = 0, // TF_DS_KV_SHARD: the part holding its rows (parts.zig's Kept; a live move changes it)
};

/// Kept states this long or longer say so in the log when they go stale (their prompts then run again from 0).
const note_rows = 32 * model.chunk_rows;

fn noteStale(sn: *const Snap, why: []const u8) void {
    if (sn.at >= note_rows) std.log.info("dsv41: the kept state of {d} tokens at {d} goes stale: {s}", .{ sn.at, sn.base, why });
}

pub fn parseSlabHeadroom(value: ?[]const u8) !usize {
    const raw = value orelse return 0;
    if (raw.len == 0) return 0;
    for (raw) |c| if (!std.ascii.isDigit(c)) return error.BadSlabHeadroom;
    return std.fmt.parseUnsigned(usize, raw, 10) catch error.BadSlabHeadroom;
}

// Ratio-2 KV sources consume complete pairs at intermediate boundaries. The last
// chunk can still have an odd tail because another prefill chunk never starts there.
fn parseInterleaveChunk(value: ?[]const u8) !usize {
    const raw = value orelse return 0;
    for (raw) |c| if (!std.ascii.isDigit(c)) return error.BadInterleaveChunk;
    const rows = std.fmt.parseUnsigned(usize, raw, 10) catch return error.BadInterleaveChunk;
    if (rows > model.chunk_rows or rows % 2 != 0) return error.BadInterleaveChunk;
    return rows;
}

/// A prompt pass between its pieces: the chunk it runs next and what its chunk loop reads.
const Fill = struct {
    all_chunk_ends: bool = false,
    loop_params: LoopRunParams = .{},
    s: *const lanes.Stream,
    slot: usize,
    len: usize,
    replay: usize,
    grid: usize,
    start: usize,
    head: bool = false,
    base: usize = 0,
    restored: bool = false,
    part: ?u64 = null,

    fn lastEnd(f: *const Fill) usize {
        return @min(f.replay, f.len - 1) / f.grid * f.grid;
    }

    fn keepAt(f: *const Fill, marks: []const u32, at: usize) bool {
        // Intermediate loop/control snapshots stay one per compute chunk.
        const last = f.lastEnd();
        return at > 0 and at % f.grid == 0 and at <= last and
            ((f.all_chunk_ends and at % model.chunk_rows == 0) or at == last or markEnds(marks, at, f.grid));
    }

    // Up to eight cache boundaries can lie in a compute chunk. Split only
    // at a requested checkpoint, including after a resume or interleaved slice.
    fn rowsToCheckpoint(f: *const Fill, rows: usize) usize {
        if (f.s.reuse.hook == null) return rows;
        var cut = f.start + (f.grid - f.start % f.grid);
        while (cut < f.start + rows and cut <= f.replay) : (cut += f.grid) {
            if (f.keepAt(f.s.reuse.marks, cut)) return cut - f.start;
        }
        return rows;
    }
};

/// How long a request waits for the live stream that holds the kept state it resumes from to end (then it resumes
/// in place and every kept state stays) before other kept states give their room for a copy of it.
const held_wait_ns: u64 = 10 * std.time.ns_per_s;

/// First tokens a handle names (each prompt's draw, read back right after its prefill).
const ring = 1024;

const TreePassFrame = struct {
    n: usize = 0,
    budget: u8 = 0,
    depth_limits: u16 = 0,
    steps: u32 = 0,
    tokens: [tree_spec.max_tree_streams]i64 = @splat(0),
    q0: [tree_spec.max_tree_streams]i64 = @splat(0),
    slots: [tree_spec.max_tree_streams]i64 = @splat(0),
};
const TreeCommitFrame = struct {
    n: usize = 0,
    lens: [tree_spec.max_tree_streams]u8 = @splat(0),
    paths: [tree_spec.max_tree_streams][tree_spec.max_commit]u8 = @splat(@splat(0)),
};
const TreeCommitPassFrame = struct {
    commit: TreeCommitFrame = .{},
    pass: TreePassFrame = .{},
};

fn writeTreePass(w: *Wire, gpa: std.mem.Allocator, budget: u8, steps: usize, depth_limits: u16, tokens: []const i64, q0: []const i64, slots: []const i64) !void {
    try w.int(gpa, u8, @intCast(tokens.len));
    try w.int(gpa, u8, budget);
    try w.int(gpa, u32, (@as(u32, depth_limits) << 16) | @as(u32, @intCast(steps)));
    for (tokens, q0, slots) |tok, q, sl| {
        try w.int(gpa, i64, tok);
        try w.int(gpa, i64, q);
        try w.int(gpa, i64, sl);
    }
}

fn writeTreeCommit(w: *Wire, gpa: std.mem.Allocator, paths: []const []const u8) !void {
    try w.int(gpa, u8, @intCast(paths.len));
    for (paths) |p| {
        try w.int(gpa, u8, @intCast(p.len));
        try w.buf.appendSlice(gpa, p);
    }
}

fn decodeTreePass(r: *Reader, setting: tree_spec.Config) !TreePassFrame {
    if (r.b.len - r.at < 2 + 4) return error.BadTreeFrame;
    const ns: usize = try r.int(u8);
    const budget = try r.int(u8);
    if (ns == 0 or ns > setting.max_streams or ns > tree_spec.max_tree_streams) return error.BadTreeFrame;
    if (r.b.len - r.at != 4 + ns * 3 * 8) return error.BadTreeFrame;
    const word = try r.int(u32);
    const limits: u16 = @intCast(word >> 16);
    const cfg = setting.forFrame(limits);
    if (budget == 0 or budget > cfg.streamBudget(ns)) return error.BadTreeFrame;
    const steps: u32 = if (cfg.mvt_delta != 0) word & 0xffff else word;
    if (steps == 0 or steps > draft.max_block) return error.BadTreeFrame;
    if (cfg.mvt_delta != 0) {
        if (steps == 0 or steps > tree_spec.max_depth) return error.BadTreeFrame;
        var largest: u16 = 0;
        var rest = cfg.untag(limits);
        for (0..ns) |_| {
            const d = rest & 15;
            if (d == 0 or d > steps) return error.BadTreeFrame;
            largest = @max(largest, d);
            rest >>= 4;
        }
        if (rest != 0 or largest != steps) return error.BadTreeFrame;
    }
    var out: TreePassFrame = .{ .n = ns, .budget = budget, .steps = steps, .depth_limits = limits };
    var seen: [max_streams]bool = @splat(false);
    for (0..ns) |i| {
        out.tokens[i] = try r.int(i64);
        out.q0[i] = try r.int(i64);
        const tslot = try r.int(i64);
        if (tslot < 0 or tslot >= max_streams) return error.BadTreeFrame;
        const su: usize = @intCast(tslot);
        if (seen[su]) return error.BadTreeFrame;
        seen[su] = true;
        out.slots[i] = tslot;
    }
    return out;
}

fn decodeTreeCommitPrefix(r: *Reader, expected_streams: usize) !TreeCommitFrame {
    if (r.b.len - r.at < 1) return error.BadTreeFrame;
    const ns: usize = try r.int(u8);
    if (ns == 0 or ns != expected_streams or ns > tree_spec.max_tree_streams) return error.BadTreeFrame;
    var out: TreeCommitFrame = .{ .n = ns };
    for (0..ns) |k| {
        if (r.b.len - r.at < 1) return error.BadTreeFrame;
        const plen = try r.int(u8);
        if (plen == 0 or plen > tree_spec.max_commit or r.b.len - r.at < plen) return error.BadTreeFrame;
        out.lens[k] = plen;
        for (0..plen) |i| out.paths[k][i] = try r.int(u8);
    }
    return out;
}

fn decodeTreeCommit(r: *Reader, expected_streams: usize) !TreeCommitFrame {
    const out = try decodeTreeCommitPrefix(r, expected_streams);
    if (r.b.len - r.at != 0) return error.BadTreeFrame;
    return out;
}

fn decodeTreeCommitPass(r: *Reader, expected_commit_streams: usize, cfg: tree_spec.Config) !TreeCommitPassFrame {
    const commit = try decodeTreeCommitPrefix(r, expected_commit_streams);
    const pass = try decodeTreePass(r, cfg);
    return .{ .commit = commit, .pass = pass };
}

const SplitCal = struct {
    const Bucket = struct {
        kept: [draft.max_block]f64 = @splat(0),
        predicted: [draft.max_block]f64 = @splat(0),

        fn chance(b: *const Bucket, j: usize, logit: f32) f64 {
            const factor = std.math.clamp((b.kept[j] + 2) / (b.predicted[j] + 2), 0.2, 3.0);
            return @min(0.995, sigmoid(logit) * factor);
        }
    };
    buckets: [2]Bucket = @splat(.{}),

    fn sigmoid(logit: f32) f64 {
        return 1 / (1 + exp(-@as(f64, logit)));
    }

    fn observe(c: *SplitCal, sampled: bool, conf: []const f32, held: []const u32, picks: []const u32) void {
        const b = &c.buckets[@intFromBool(sampled)];
        for (0..@min(conf.len, held.len, picks.len)) |j| {
            const hit = held[j] == picks[j];
            b.kept[j] = b.kept[j] * 0.97 + @as(f64, @floatFromInt(@intFromBool(hit)));
            b.predicted[j] = b.predicted[j] * 0.97 + sigmoid(conf[j]);
            if (!hit) break;
        }
    }
};

test "SplitCal isolates request regimes and stops at the first rejection" {
    var c: SplitCal = .{};
    for (0..32) |_| {
        c.observe(false, &.{ 0, 0 }, &.{ 1, 2 }, &.{ 1, 2 });
        c.observe(true, &.{ 0, 0 }, &.{ 1, 2 }, &.{ 2, 2 });
    }
    try std.testing.expect(c.buckets[0].chance(0, 0) > 0.8);
    try std.testing.expect(c.buckets[1].chance(0, 0) < 0.2);
    try std.testing.expectEqual(@as(f64, 0.5), c.buckets[1].chance(1, 0));
}

fn writeProposalRows(w: *Wire, gpa: std.mem.Allocator, rows: []const draft.ProposalRow) !void {
    try w.int(gpa, u8, @intCast(rows.len));
    try w.buf.appendSlice(gpa, std.mem.sliceAsBytes(rows));
}

fn readProposalRows(r: *Reader, rows: []draft.ProposalRow) !usize {
    const n = try r.int(u8);
    const bytes = n * @as(usize, @sizeOf(draft.ProposalRow));
    if (n == 0 or n > rows.len or bytes > r.b.len - r.at) return error.BadFrame;
    @memcpy(std.mem.sliceAsBytes(rows[0..n]), r.b[r.at..][0..bytes]);
    r.at += bytes;
    return n;
}

test "mixed request parameters survive fused tree frames and reject truncation" {
    const a = std.testing.allocator;
    var w: Wire = .{};
    defer w.buf.deinit(a);
    const rows = [_]draft.ProposalRow{ .{}, draft.ProposalRow.of(.{ .seed = 42, .temperature = 2 }, 300, 0.7) };
    try writeProposalRows(&w, a, &rows);
    try writeTreeCommit(&w, a, &.{&.{0}});
    try writeTreePass(&w, a, 7, 5, 0, &.{ 1, 2 }, &.{ 300, 301 }, &.{ 0, 1 });
    var out: [2]draft.ProposalRow = undefined;
    var short: Reader = .{ .b = w.buf.items[0..64] };
    try std.testing.expectError(error.BadFrame, readProposalRows(&short, &out));
    var r: Reader = .{ .b = w.buf.items };
    try std.testing.expectEqual(@as(usize, 2), try readProposalRows(&r, &out));
    try std.testing.expectEqualDeep(rows, out);
    const f = try decodeTreeCommitPass(&r, 1, .{ .max_streams = 2 });
    try std.testing.expectEqual(@as(usize, 2), f.pass.n);
}

test "changing draft support preserves every keyed target pick including the rejection bonus" {
    const logits = [_]f32{ 2, 1.5, 1.1, 0, -0.5 };
    for (0..256) |seed| {
        const sm: lanes.Sampling = .{ .seed = seed, .temperature = 2, .top_k = 4, .top_p = 0.93 };
        const expected = try draw(&logits, 301, sm);
        for ([_]f32{ 1, 0.7, 0.5, 0 }) |scale| {
            const row = draft.ProposalRow.of(sm, 300, scale);
            var ds = sm;
            ds.temperature = row.temperature;
            const candidate = try draw(&logits, 301, ds);
            var t: tree_spec.Tree = .{};
            t.len = 2;
            t.tokens[0..2].* = .{ 99, candidate };
            t.parents[0..2].* = .{ -1, 0 };
            t.ranks[0..2].* = .{ 0, 0 };
            const picks = [_]u32{ try draw(&logits, 301, sm), try draw(&logits, 302, sm) };
            const path = t.walk(&picks, 2);
            const first = if (path.len == 2) t.tokens[path.rows[1]] else path.bonus;
            try std.testing.expectEqual(expected, first);
        }
    }
}

fn targetEligible(sm: ?lanes.Sampling) bool {
    const s = sm orelse return false;
    return s.temperature > 0 and s.top_k > 0 and s.top_k <= 20;
}

// The core chooser sorts by value and global id, then uses the same FP64
// pairwise sum and keyed Gumbel draws as sampling.sampleRow. Only its first
// top_k entries matter. The device may return those entries in any order.
fn drawTarget(row: *const tree_gpu.TargetRow, position: u64, sm: lanes.Sampling) !u32 {
    std.debug.assert(row.valid() and targetEligible(sm));
    var values: [64]f64 = undefined;
    var ids: [64]u64 = undefined;
    for (row.items[0..row.count], 0..) |item, i| {
        values[i] = item.value;
        ids[i] = item.id;
    }
    // At most 64 sorted (value,id) pairs and two vectors of 20 doubles.
    var scratch: [2048]u8 align(8) = undefined;
    var fixed = std.heap.FixedBufferAllocator.init(&scratch);
    return @intCast(try lanes.sampling.choose(fixed.allocator(), values[0..row.count], ids[0..row.count], position, sm));
}

const TargetRows = union(enum) {
    dense: struct { logits: []const f32, vocab: usize },
    mapped: []const tree_gpu.TargetRow,
};

// sampleRow is keyed by seed, absolute position and token id. No RNG
// state advances for a sibling. Only realized picks are read by verify.
fn sampleTreePath(t: *const tree_spec.Tree, rows: TargetRows, sm: ?lanes.Sampling, limit: usize, picks: []u32) !tree_spec.Path {
    var path: tree_spec.Path = .{};
    var r: u8 = 0;
    while (true) {
        picks[r] = switch (rows) {
            .dense => |d| try draw(d.logits[r * d.vocab ..][0..d.vocab], t.pos[r] + 1, sm),
            .mapped => |targets| try drawTarget(&targets[r], t.pos[r] + 1, sm.?),
        };
        r = path.advance(t, r, picks[r], limit) orelse break;
    }
    return path;
}

test "sampled tree visits only realized rows with eager keyed picks, cuts and bonus" {
    var t: tree_spec.Tree = .{ .len = 7 };
    t.tokens[0..7].* = .{ 99, 0, 1, 0, 1, 0, 1 };
    t.parents[0..7].* = .{ -1, 0, 0, 1, 1, 2, 2 };
    t.ranks[0..7].* = .{ 0, 0, 1, 0, 1, 0, 1 };
    t.pos[0..7].* = .{ 300, 301, 301, 302, 302, 302, 302 };
    const logits = [_]f32{ 2, 2, 1.8, 0, 1, 2, 2, 0, 2, 1.6, 2, 0, 0, 1, 0, 2, 2, 0, 1, 2, 2, 2, 0, 0, 0, 0, 2, 2 };
    var seen: u8 = 0;
    for (0..256) |seed| {
        for ([_]f64{ 0.7, 2 }) |temp| {
            const sm: lanes.Sampling = .{ .seed = seed, .temperature = temp, .top_k = 4, .top_p = 0.95 };
            var eager: [7]u32 = undefined;
            for (&eager, 0..) |*x, r| x.* = try draw(logits[r * 4 ..][0..4], t.pos[r] + 1, sm);
            for (1..4) |limit| {
                var picks: [7]u32 = @splat(99);
                const path = try sampleTreePath(&t, .{ .dense = .{ .logits = &logits, .vocab = 4 } }, sm, limit, &picks);
                const ref = t.walk(&eager, limit);
                try std.testing.expectEqualSlices(u8, ref.rows[0..ref.len], path.rows[0..path.len]);
                try std.testing.expectEqual(ref.bonus, path.bonus);
                try std.testing.expectEqual(ref.branch_hits, path.branch_hits);
                try std.testing.expectEqual(picks.len - path.len, std.mem.countScalar(u32, &picks, 99));
                for (path.rows[0..path.len]) |r| {
                    seen |= @as(u8, 1) << @intCast(r);
                    try std.testing.expectEqual(eager[r], picks[r]);
                }
            }
        }
    }
    try std.testing.expectEqual(@as(u8, 127), seen);
}

fn streamSampled(s: *const lanes.Stream) bool {
    return if (s.sampling) |sm| sm.temperature > 0 else false;
}

const TreeRound = struct {
    slot: usize,
    base: usize,
    end: usize,
    start: usize,
    row0: usize,
    params: LoopRunParams,
    fn from(w: Win, row0: usize) TreeRound {
        return .{ .slot = w.slot, .base = w.base, .end = w.end, .start = w.start, .row0 = row0, .params = w.loop_params };
    }
};

const TreeBatch = struct {
    count: usize = 0,
    rounds: [tree_spec.max_tree_streams]TreeRound = undefined,
    params: LoopRunParams = .{},

    fn forward(
        tb: *TreeBatch,
        m: *Model,
        gpa: std.mem.Allocator,
        seqs: *[max_streams]std.ArrayList(i32),
        wins: []const Win,
        pendings: []const u32,
        params: LoopRunParams,
    ) !void {
        const cfg = m.tree_config orelse return error.BadTreeFrame;
        const st = &(m.tree_storage orelse return error.BadTreeFrame);
        const ns = wins.len;
        if (ns == 0 or ns > cfg.max_streams or ns > tree_spec.max_tree_streams or pendings.len != ns or params.depth > cfg.maxLoop()) return error.BadTreeFrame;
        var seen: [max_streams]bool = @splat(false);
        var total_rows: usize = 0;
        for (wins, pendings) |w, pending| {
            if (w.slot >= max_streams or seen[w.slot] or w.start > seqs[w.slot].items.len) return error.BadTreeFrame;
            seen[w.slot] = true;
            const source = m.retained_bases[w.slot] orelse return error.BadTreeFrame;
            if (source.q0 != @as(i64, @intCast(w.start)) or source.token != @as(i64, pending) or source.slot != @as(i64, @intCast(w.slot))) return error.BadTreeFrame;
            const t = &(m.proposals[w.slot] orelse return error.BadTreeFrame);
            if (t.len == 0 or total_rows + t.len > st.r_cap or total_rows + t.len > tree_spec.max_rows) return error.BadTreeFrame;
            for (0..t.len) |r| {
                if (t.pos[r] >= m.request_cap or w.base + t.pos[r] >= w.end) return error.BadTreeFrame;
            }
            total_rows += t.len;
        }
        var ids: [tree_spec.max_rows]i64 = undefined;
        var pos: [tree_spec.max_rows]i64 = undefined;
        var slots: [tree_spec.max_rows]i64 = undefined;
        var bases: [tree_spec.max_rows]i64 = undefined;
        var ends: [tree_spec.max_rows]i64 = undefined;
        var r_wins: [tree_spec.max_tree_streams]round.Window = undefined;
        var tr_rows: round.TreeRows = .{ .count = ns, .storage = st };
        var absorb: [tree_spec.max_tree_streams]bool = @splat(false);
        var row0: usize = 0;
        tb.* = .{ .count = ns, .params = params };
        for (wins, 0..) |w, k| {
            m.retained_bases[w.slot] = null;
            const t = &m.proposals[w.slot].?;
            tb.rounds[k] = TreeRound.from(w, row0);
            tr_rows.trees[k] = t;
            tr_rows.row0s[k] = row0;
            for (0..t.len) |r| {
                const gr = row0 + r;
                ids[gr] = t.tokens[r];
                pos[gr] = @intCast(t.pos[r]);
                slots[gr] = @intCast(w.slot);
                bases[gr] = @intCast(w.base);
                ends[gr] = @intCast(w.end);
            }
            try seqs[w.slot].ensureTotalCapacity(gpa, w.start + tree_spec.max_depth + 1);
            r_wins[k] = .{ .row = row0, .n = t.len, .seq = seqs[w.slot].items[0..w.start] };
            row0 += t.len;
        }
        try verify(m, .{
            .ids = ids[0..row0],
            .pos = pos[0..row0],
            .slots = slots[0..row0],
            .bases = bases[0..row0],
            .ends = ends[0..row0],
            .windows = r_wins[0..ns],
            .tree = tr_rows,
        }, absorb[0..ns], params);
    }

    fn commit(tb: *const TreeBatch, m: *Model, seqs: *[max_streams]std.ArrayList(i32), paths: []const []const u8) !void {
        const ns = tb.count;
        if (ns == 0 or ns > tree_spec.max_tree_streams or paths.len != ns) return error.BadTreeFrame;
        const s = &(m.tree_storage orelse return error.BadTreeFrame);
        const dr = &m.dr.?;
        var trees: [tree_spec.max_tree_streams]*const tree_spec.Tree = undefined;
        var slots: [tree_spec.max_tree_streams]usize = undefined;
        var bases: [tree_spec.max_tree_streams]usize = undefined;
        var ends: [tree_spec.max_tree_streams]usize = undefined;
        var row0s: [tree_spec.max_tree_streams]usize = undefined;
        var items: [tree_spec.max_tree_streams]draft.Item = undefined;
        var tap_off: usize = 0;
        for (0..ns) |k| {
            const tr = tb.rounds[k];
            const t = &(m.proposals[tr.slot] orelse return error.BadTreeFrame);
            trees[k] = t;
            slots[k] = tr.slot;
            bases[k] = tr.base;
            ends[k] = tr.end;
            row0s[k] = tr.row0;
            items[k] = .{
                .slot = tr.slot,
                .taps = s.taps + tap_off * dr.taps_w * 2,
                .n = paths[k].len,
                .start = tr.start,
            };
            tap_off += paths[k].len;
        }
        try s.commitMulti(&m.eng, trees[0..ns], paths, slots[0..ns], bases[0..ns], ends[0..ns], row0s[0..ns], tb.params.depth);
        try dr.absorbMany(&m.eng, &m.ch, &m.dpool.?, items[0..ns]);
        // Stream-ordered on m.eng.s: pipelines directly into the next passTrees/verify without a host sync bubble.
        for (0..ns) |k| {
            const tr = tb.rounds[k];
            const t = trees[k];
            seqs[tr.slot].items.len = tr.start;
            for (paths[k]) |r| seqs[tr.slot].appendAssumeCapacity(@intCast(t.tokens[r]));
            m.proposals[tr.slot] = null;
        }
    }
};

// Retire a sample only when the exact pass, verify windows and accepted
// paths match. Never bill a prefill pause or a copy/forced window to an arm.
const Trial = struct {
    arm: tree_spec.Arm,
    n: usize,
    slots: [tree_spec.max_tree_streams]usize = undefined,
    starts: [tree_spec.max_tree_streams]usize = undefined,
    pass_ns: u64,
    verify_start: ?u64 = null,

    fn matches(t: Trial, windows: []const be.Window, wins: []const Win, tree: bool) bool {
        if (t.n != windows.len or tree != (t.arm != .linear) or t.verify_start != null) return false;
        for (windows, wins, 0..) |w, v, i| {
            if (w.tokens.len != 0 or w.indexed_copy or v.slot != t.slots[i] or v.start != t.starts[i]) return false;
        }
        return true;
    }

    fn retire(t: Trial, ln: *Lanes, requests: []const be.DraftRequest) void {
        const start = t.verify_start orelse return;
        if (t.n != requests.len) return;
        var tokens: usize = 0;
        for (requests, 0..) |r, i| {
            const l = ln.streams.getPtr(r.stream) orelse return;
            if (l.slot != t.slots[i] or r.start != t.starts[i]) return;
            const path = r.rows orelse return;
            tokens += path.len;
        }
        const b = &ln.policies[t.n - 1];
        const old = b.choose();
        b.observe(t.arm, tokens, t.pass_ns +| (ln.m.now() -| start));
        if (b.choose() != old) std.log.info("dsv41: adaptive S={d} arm={s} rounds={d}", .{ t.n, @tagName(b.choose()), b.rounds });
    }
};

pub const Lanes = struct {
    fast_place: bool = false,
    placement_buf: std.ArrayList(Sweep.Interval) = .empty,
    decode_cache_commit: bool = false,
    finished: [max_streams]*lanes.Stream = undefined,
    nfinished: usize = 0,
    policies: [tree_spec.max_tree_streams]tree_spec.Adaptive = @splat(.{}),
    trial: ?Trial = null,
    pending_trees: TreeBatch = .{},
    tree_paths: [tree_spec.max_tree_streams]tree_spec.Path = @splat(.{}),
    tree_rounds: u64 = 0,
    tree_rows: u64 = 0,
    tree_accepted: u64 = 0,
    tree_branch_hits: u64 = 0,
    keyed_passes: [tree_spec.max_tree_streams]u64 = @splat(0),
    gpa: std.mem.Allocator,
    m: *Model,
    peer: ?link.Link, // rank 1 (null: one rank); every follower gets each frame (Model.followers)
    vision: ?*@import("vision.zig").Vision = null, // rank 0's tower (a vision checkpoint served with its kit's vision/)
    loop_max_depth: u8 = 1,
    r63b: bool = false,
    tree_path_sample: bool = false, // rank 0 only, no graph or wire change
    target_buffer: ?tree_gpu.TargetBuffer = null,
    target_profile: struct { rounds: u64 = 0, rows: u64 = 0, mapped: u64 = 0, ns: u64 = 0 } = .{},
    loop_think_only: bool = false, // TF_DS_LOOP_THINK_ONLY=1: downshift T>=2 -> T=1 once </think> closes
    loop_min_think_tokens: u32 = 0, // TF_DS_LOOP_MIN_THINK_TOKENS=N: stay T=1 until emitted >= N inside <think>
    loop_auto_only: bool = false, // TF_DS_LOOP_AUTO_ONLY=1: apply both policies independently to auto streams
    step: u64 = 0,
    wire: Wire = .{},
    capture: ?*draft.Capture = null,
    streams: std.AutoHashMapUnmanaged(*const lanes.Stream, Lane) = .empty,
    wc: [window_rows]lanes.config.Cost = undefined, // the window costs (init)
    sc: [max_rows]lanes.config.Cost = undefined, // the shared forwards' costs (init)
    used: [max_streams]bool = @splat(false),
    seqs: [max_streams]std.ArrayList(i32) = @splat(.empty),
    built: Built = .{},
    prof: ?Profile = null,
    fix_k: ?usize = null, // a measurement (tf-dsv41-lanes --fix-k): K drafts a stream, chances 1 to K and 0 past it
    interleave_chunk: usize = 0, // rank 0 only, TF_DS_PREFILL_INTERLEAVE_CHUNK
    slab_init_headroom: usize = 0, // replicated KV only, zero reserves the full output budget
    solo_overhead: bool = false, // TF_DS_SOLO_OVERHEAD=1: a lone drafted stream's head windows cost the fixed draft allowance
    split_cal: ?SplitCal = null,
    draft_cal: f64 = 0.0, // TF_DS_T25_DRAFT_CAL: the weight of a round in each stream's draft-survival calibration (0: off)
    cal_log: u32 = 0, // TF_DS_T25_CAL_LOG: every n-th calibrated verify of a stream prints to stderr (0: off)
    no_copies: bool = false, // TF_DS_NO_COPIES=1: a drafted stream proposes no suffix-lookup copy windows
    suffix_fill: SuffixFill = .{},
    solo_copy: lanes.copy_index.Config = .{},
    copy_prices: ?hybrid.Prices = null,
    drawn: [ring]u32 = undefined,
    next: u64 = 0,
    snaps: std.ArrayList(*Snap) = .empty, // kept prompt states, oldest first
    next_snap: u64 = 1,
    fill: ?Fill = null, // the prompt pass that runs in pieces between rounds, from its next chunk
    paused: ?Fill = null, // the pass a short prompt cut into (lanes' cut_in), resumed by its next piece
    spill: ?*SpillTier = null, // --spill-dir/--spill-gib: the spill tier (native.zig opens it; null: off, nothing changes)
    kv: ?*kv_lanes.Kv = null, // TF_DS_KV_SHARD: the parts' planner (startKv, at open; null: the switch off)
    kv_stats: lanes.kv_parts.Stats = .{}, // the last parts' stats kvPartsFn built (the engine loop reads them every
    kv_stats_at: u64 = 0, //   iteration: rebuilt at most each kv_stats_ns, Model.now; 0: never built)
    /// The pair's one rank_wire Leader (native.openPair: agreed with rank_identity's full fingerprint before anything
    /// spill- or shard-related crosses), shared by the spill tier and the KV parts; owned here (null: neither is on).
    rw: ?*rank_wire.Leader = null,

    pub fn init(gpa: std.mem.Allocator, m: *Model) Lanes {
        const configured_depth = if (getenv("TF_DS_LOOP_DEPTH")) |v| std.fmt.parseInt(u8, v, 10) catch 1 else 2;
        return initDepth(gpa, m, if (std.mem.eql(u8, getenv("TF_DS_LOOP_MODE") orelse "auto", "off")) 1 else configured_depth);
    }

    pub fn initDepth(gpa: std.mem.Allocator, m: *Model, default_depth: u8) Lanes {
        var ln: Lanes = .{ .gpa = gpa, .m = m, .loop_max_depth = loopMaxDepth(m), .peer = if (m.world > 1) m.peer() else null };
        ln.fast_place = fastPlacement();
        ln.decode_cache_commit = decodeCacheOn(getenv("TF_DS_DECODE_CACHE_COMMIT"));
        if (std.mem.eql(u8, getenv("TF_DS_SAMPLED_CAL") orelse "0", "1")) ln.split_cal = .{};
        ln.tree_path_sample = std.mem.eql(u8, getenv("TF_DS_TREE_PATH_SAMPLE") orelse "0", "1");
        ln.loop_think_only = loopFlag(getenv("TF_DS_LOOP_THINK_ONLY"));
        ln.loop_auto_only = loopFlag(getenv("TF_DS_LOOP_AUTO_ONLY"));
        ln.loop_min_think_tokens = if (getenv("TF_DS_LOOP_MIN_THINK_TOKENS")) |v| std.fmt.parseInt(u32, v, 10) catch 0 else 0;
        if (ln.loop_max_depth > 1 and (ln.loop_think_only or ln.loop_min_think_tokens > 0)) {
            std.log.info("dsv41: adaptive loop depth enabled: think_only={} min_think_tokens={d} auto_only={}", .{ ln.loop_think_only, ln.loop_min_think_tokens, ln.loop_auto_only });
        }
        ln.interleave_chunk = parseInterleaveChunk(getenv("TF_DS_PREFILL_INTERLEAVE_CHUNK")) catch blk: {
            std.log.warn("invalid TF_DS_PREFILL_INTERLEAVE_CHUNK (expected 0 or an even decimal integer from 2 through {d}); chunk capping disabled", .{model.chunk_rows});
            break :blk 0;
        };
        ln.r63b = std.mem.eql(u8, getenv("TF_DS_R63B_PROFILE") orelse "0", "1");
        ln.capture = m.capture;
        ln.solo_copy = m.copy_config;
        ln.suffix_fill = SuffixFill.parse(getenv("TF_DS_FILL_LANES"), getenv("TF_DS_FILL_MATCH")) catch blk: {
            std.log.warn("invalid TF_DS_FILL_LANES (0..{d}) or TF_DS_FILL_MATCH (1..{d}); suffix extension disabled", .{ SuffixFill.max_width, SuffixFill.max_match });
            break :blk .{};
        };
        // the round costs by rows: ROUND_MS[min(rows, len) - 1] (the served table, or TF_DS_ROUND_MS)
        const t = m.draft_costs.forDepth(@min(ln.loop_max_depth, default_depth), m.loop_verify_ms).verify;
        if (m.hybrid_spark and ln.solo_copy.rows > 0) {
            // The r39 presets extrapolate past row six. Keep explicit user tables verbatim.
            const preset = t.ptr == draft.r23_round_ms[0..].ptr or t.ptr == draft.r28_t2_round_ms[0..].ptr;
            ln.copy_prices = hybrid.verifyPrices(if (preset) t[0..6] else t);
        }
        // DSpark emits all proposals in one pass. When calibrated, charge it once
        // for a drafted window; shared costs stay verify-only for the live timer.
        const pass_ms = if (m.drafting()) m.draft_costs.pass_ms orelse 0 else 0;
        for (&ln.wc, 0..) |*c, i| c.* = .{ .width = @intCast(i + 1), .ms = t[@min(i, t.len - 1)] + (if (i > 0) pass_ms else 0) };
        for (&ln.sc, 0..) |*c, i| c.* = .{ .width = @intCast(i + 1), .ms = t[@min(i, t.len - 1)] };
        return ln;
    }

    /// Tells rank 1 to stop, then frees the host state (the model is the caller's).
    pub fn deinit(self: *Lanes) void {
        if (self.target_buffer) |*b| b.host.free();
        const tp = self.target_profile;
        if (tp.rounds != 0) std.log.info("r55_target_rounds={d} rows={d} mapped={d} readout_ns={d}", .{ tp.rounds, tp.rows, tp.mapped, tp.ns });
        if (self.prof != null) reportGraphCache(self.m);
        self.stopKv();
        for (self.snaps.items) |sn| {
            sn.buf.free();
            self.gpa.destroy(sn);
        }
        self.snaps.deinit(self.gpa);
        self.placement_buf.deinit(self.gpa);
        if (self.peer != null) self.send(.done) catch {};
        if (self.rw) |l| self.gpa.destroy(l); // (after the tier and the planner that borrowed it)
        self.rw = null;
        self.streams.deinit(self.gpa);
        for (&self.seqs) |*q| q.deinit(self.gpa);
        self.wire.deinit(self.gpa);
    }

    const base_vtable: be.Backend.VTable = .{
        .prepare = prepareFn,
        .copy_room = copyRoom,
        .prefill = prefillFn,
        .prefill_part = prefillPartFn,
        .first = firstFn,
        .first_logprob = firstLogprobFn,
        .queue = queueFn,
        .read = readFn,
        .verify = verifyFn,
        .keep = keepFn,
        .draft = draftFn,
        .probabilities = probabilitiesFn,
        .release = releaseFn,
    };
    const fill_vtable = blk: {
        var v = base_vtable;
        v.tree = suffixFn;
        break :blk v;
    };
    pub fn backend(self: *Lanes) be.Backend {
        return .{ .ptr = self, .vtable = if (self.suffix_fill.rows != 0 or (self.m.tree_config != null and self.m.tree_config.?.adaptive)) &fill_vtable else &base_vtable };
    }

    /// The facts the round loop reads: windows of the pending row and up to the drafter's block, several streams'
    /// windows in one forward of at most 16 rows (four streams), the drafter's chances, the served lane's round ms.
    pub fn facts(self: *const Lanes) lanes.Model {
        const drafting = self.m.drafting();
        const batch_rows = if (self.solo_copy.rows == 0) self.m.eng.round_rows else self.m.batch_rows;
        return .{
            .solo_copy = self.solo_copy,
            .exact_width = window_rows,
            .gpu_tokens = false,
            .mtp = drafting,
            .speculate = drafting,
            .speculate_early = false,
            .drafts = if (self.m.dr) |dr| @intCast(dr.n) else 1,
            .window_costs = self.wc[0..],
            .mtp_step_ms = if (self.m.draft_costs.pass_ms != null) 0 else draft.draft_ms,
            .solo_head_overhead_ms = if (drafting) self.m.draft_costs.pass_ms orelse (if (self.solo_overhead) draft.draft_ms else null) else null,
            .draft_cal = self.draft_cal,
            .cal_log = self.cal_log,
            .copy_proposals = !(drafting and self.no_copies), // opt-in: the draft head proposes; the Python engine makes no copies either
            .streams_exact = true,
            .hidden_rows = true,
            .batch_rows = @intCast(batch_rows),
            .max_streams = @intCast(self.m.streams),
            .shared_costs = self.sc[0..batch_rows],
            .draft_probabilities = drafting,
            .draft_streams = drafting,
        };
    }

    fn copyRoom(ptr: *anyopaque, s: *lanes.Stream) usize {
        const start: usize = @intCast(s.cache_len);
        const self = of(ptr);
        const room = round.bucketFor(start + 1, self.m.request_cap) -| start;
        const prices = if (self.copy_prices) |*v| v else return room;
        const lane = self.streams.getPtr(s) orelse return room;
        const limit = @min(room, @as(usize, @intCast(@max(0, s.draftRoom()))));
        // The core calls Matcher.propose directly after this bound and propagates allocation errors.
        return lane.copy_policy.room(self.gpa, &s.copy_index, self.solo_copy, s.prediction, s.context.items, limit, prices) catch room;
    }

    fn of(ptr: *anyopaque) *Lanes {
        return @ptrCast(@alignCast(ptr));
    }

    fn take(self: *Lanes, token: u32) u64 {
        const h = self.next;
        self.drawn[h % ring] = token;
        self.next += 1;
        return h;
    }

    fn value(self: *const Lanes, feed: be.Feed) u32 {
        return switch (feed) {
            .handle => |h| self.drawn[h % ring],
            .value => |v| v,
        };
    }

    /// The frame being built goes to rank 1 (after `begin` and the fields), or to ranks 1-3 on the four-node split.
    fn flush(self: *Lanes) !void {
        if (self.peer == null) return;
        for (self.m.followers()) |l| try l.?.send(self.wire.buf.items);
    }

    fn begin(self: *Lanes, kind: Kind) !bool {
        if (self.peer == null) return false;
        try self.wire.begin(self.gpa, kind, self.step);
        self.step += 1;
        return true;
    }

    fn send(self: *Lanes, kind: Kind) !void {
        if (try self.begin(kind)) try self.flush();
    }

    // -- TF_DS_KV_SHARD: kv_lanes.zig drives parts.zig's planner (docs/port/shard-lanes.md) ------------------------

    /// TF_DS_KV_SHARD: the parts' planner made and agreed with the followers (hello, shard_layout, shard_set, the
    /// first digest check), once, at open with the Lanes at their final address (the hooks point here): a follower
    /// started with other switches or another pool fails the start, never a request. Replicated pools only
    /// read the initial reservation setting here.
    pub fn startKv(self: *Lanes) !void {
        const m = self.m;
        // Both the native server and the standalone lane driver open their KV pool here.
        const headroom = try parseSlabHeadroom(getenv("TF_DS_SLAB_INIT_HEADROOM"));
        self.slab_init_headroom = if (m.kvs == null) headroom else 0;
        if (m.kvs == null or self.kv != null) return;
        const settings = try kv_lanes.Settings.fromEnv(getenv);
        const k = try self.gpa.create(kv_lanes.Kv);
        errdefer self.gpa.destroy(k);
        k.* = try kv_lanes.Kv.init(self.gpa, kvConfig(m), settings, modelDev(m), .{ .ctx = self, .stale = kvStale, .moved = kvMoved, .stage = kvStage, .bump = kvBump });
        errdefer k.deinit();
        // the pair's one Leader (native.openPair agreed it with the full fingerprint: the spill tier, when on, posts
        // through the same one), so the followers heard one hello and one Tracker sees every frame
        if (self.peer != null) try k.lead(.{ .ctx = self, .rw = kvSendRw }, m.followers(), self.rw orelse return error.PairNotAgreed, 0, undefined);
        // with the spill tier each follower opens its store (every block file scanned, every manifest read) on its own
        // thread from the agreement, and native.openSpill waited for it (awaitFollowers) before this; start's asks
        // keep the hello's bound as a margin, not shard_ns' 10 s
        const l = self.rw;
        const shard_ns = if (l) |x| x.timeouts.shard_ns else 0;
        if (self.spill != null) if (l) |x| {
            x.timeouts.shard_ns = @max(shard_ns, x.timeouts.hello_ns);
        };
        defer if (l) |x| {
            x.timeouts.shard_ns = shard_ns;
        };
        k.start() catch |err| {
            if (self.spill != null) std.log.err("dsv41: the KV parts' start with the spill tier failed ({s}); a follower that logged \"dsv41 spill: rank N could not open its store\" names the cause", .{@errorName(err)});
            return err;
        };
        self.kv = k;
    }

    /// startKv undone (an open that fails after it).
    pub fn stopKv(self: *Lanes) void {
        const k = self.kv orelse return;
        k.deinit();
        self.gpa.destroy(k);
        self.kv = null;
    }

    fn kvSendRw(ctx: *anyopaque, sub: []const u8) anyerror!void {
        const self = of(ctx);
        if (try self.begin(.rank_wire)) {
            try self.wire.buf.appendSlice(self.gpa, sub);
            try self.flush();
        }
    }

    /// A kept state the planner gave up (a stale op): its Snap too; with the spill tier, its unpublished write stages
    /// or cancels here and on every follower (write_staged) before any row changes, as staleOver guards.
    fn kvStale(ctx: *anyopaque, kept: u64) void {
        const self = of(ctx);
        for (self.snaps.items) |sn| if (sn.id == kept) {
            if (!sn.stale) {
                noteStale(sn, "a placement needed its room (its part's oldest first)");
                if (self.spill) |t| t.guardSnap(sn.id, 0);
            }
            sn.stale = true;
        };
    }

    /// A stage op (TF_DS_KV_SHARD with the spill tier): kept state `kept`'s pending write stages its remaining rows
    /// now (or is cancelled) before the stale or move after it in the plan; followers stage their own at the same op.
    fn kvStage(ctx: *anyopaque, kept: u64) void {
        if (of(ctx).spill) |t| t.guardSnap(kept, 0);
    }

    /// A transfer's destination rows are about to change (copy, carry, move): the spill pins over them go stale.
    fn kvBump(ctx: *anyopaque, lo: usize, hi: usize) void {
        if (of(ctx).spill) |t| t.bump(lo, hi);
    }

    /// The planner's pending flags from the spill tier, before a plan (parts.Kept.pending: rank 0's own writes that
    /// still read a kept state's rows; a plan that stales or moves one stages it first).
    fn kvPending(self: *Lanes) void {
        const t = self.spill orelse return;
        const k = self.kv orelse return;
        // (one store lock a batch, not one a kept state: this runs before every plan, beside the store's writer)
        const batch = 64;
        var ids: [batch]u64 = undefined;
        var out: [batch]bool = undefined;
        const kept = k.planner.kept.items;
        var i: usize = 0;
        while (i < kept.len) : (i += batch) {
            const n = @min(batch, kept.len - i);
            for (kept[i..][0..n], ids[0..n]) |x, *id| id.* = x.id;
            t.writesPending(ids[0..n], out[0..n]);
            for (kept[i..][0..n], out[0..n]) |*x, o| x.pending = o;
        }
    }

    /// A live stream moved with its kept states: every Snap's and Lane's rows from the planner again (copyExtent,
    /// usable and the spill tier read them).
    fn kvMoved(ctx: *anyopaque, _: u64) void {
        of(ctx).kvSync();
    }

    fn kvSync(self: *Lanes) void {
        const p = &(self.kv orelse return).planner;
        for (self.snaps.items) |sn| if (p.keptAt(sn.id)) |k| {
            sn.base = k.base;
            sn.end = k.end;
            sn.part = k.part;
        };
        var it = self.streams.valueIterator();
        while (it.next()) |l| if (p.liveIndex(l.id)) |i| {
            const x = p.lives.items[i];
            l.base = x.base;
            l.end = x.base + x.size;
            l.part = x.part;
            l.gen = x.gen;
        };
    }

    const PlacedParts = struct { id: u64, part: u8, gen: u64, base: usize, kept: ?*Snap, moved: bool };

    /// prefillFn's placement with the switch on (kv_lanes.Kv.admit: plan, apply, send, act on the ops in order, the
    /// transfers finished with rank 0's ok): the extent in one part, and the kept state it resumes from when the plan
    /// resumed it (in place, or copied or carried there and finished ok).
    fn placeParts(self: *Lanes, k: *kv_lanes.Kv, s: *lanes.Stream, size: usize, slot: usize, len: usize) !PlacedParts {
        var src: ?*Snap = null;
        if (s.reuse.saved) |p| {
            const sn: *Snap = @ptrCast(@alignCast(p));
            if (self.usable(sn, len, s.loop_params.prefixTag()) and sn.at == s.reuse.at) src = sn else s.reuse_failed = true;
        }
        // (lanes owns the clock, held_wait_ns from the first wait: the planner waits on it for a live stream that holds
        // the state, as placeKept does, and for the streams over a hit's tail, planRoom)
        const waits = if (src) |sn| self.patient(sn) else false;
        self.kvPending();
        const a = try k.admit(@intFromPtr(s), std.hash.Wyhash.hash(0, s.id), @intCast(slot), size, if (src) |sn| sn.id else null, waits);
        if (src) |sn| {
            sn.wanted = 0;
            if (!a.resumed) {
                if (sn.at >= note_rows) std.log.info("dsv41: the kept state of {d} tokens at {d} was not resumed ({s}); the prompt runs from 0", .{ sn.at, sn.base, if (a.dropped) "no room in its part" else "its transfer failed" });
                s.reuse_failed = true;
            }
        }
        const kept = if (a.resumed) src else null;
        return .{ .id = a.id, .part = a.part, .gen = a.gen, .base = a.base, .kept = kept, .moved = if (kept) |sn| a.base != sn.base else false };
    }

    /// verifyFn's planner side: a stream's first round gives its twins back (planDecode), then the planner's clock and
    /// every window's rows with content once this round ran (its cache length plus the round's rows, which it
    /// writes at [cache_len, cache_len + rows): an upper bound, rejected drafts' rows included, so a live move before
    /// the next round copies every row this one wrote), and the periodic digest check.
    fn kvRound(self: *Lanes, k: *kv_lanes.Kv, windows: []const be.Window) !void {
        var vs: [max_streams]kv_lanes.Kv.Valid = undefined;
        for (windows, 0..) |w, i| {
            const l = self.streams.getPtr(w.stream) orelse return error.UnknownStream;
            if (!l.decoding) {
                try k.decodeStart(l.id);
                l.decoding = true;
            }
            vs[i] = .{ .id = l.id, .valid = @as(usize, @intCast(w.stream.cache_len)) + w.rows() };
        }
        try k.round(vs[0..windows.len]);
    }

    /// The parts' stats for /health and /metrics (native.Loaded.kv_parts: the host reads them on its engine thread,
    /// in noteLive, every engine-loop iteration). Rebuilt at most each kv_stats_ns: a rebuild scans the planner and
    /// sorts every part's spans (allocating), which base rounds never pay and a round should not wait for.
    pub fn kvPartsFn(ptr: *anyopaque, out: *lanes.kv_parts.Stats) void {
        const self = of(ptr);
        const k = self.kv orelse return;
        const now = self.m.now();
        if (self.kv_stats_at != 0 and now -| self.kv_stats_at < kv_stats_ns) {
            out.* = self.kv_stats;
            return;
        }
        self.kv_stats_at = now;
        k.stats(out);
        k.wantStats(); // (the followers' rows are asked for again at the next round, at most each stats_ms)
        if (self.m.kvs) |x| {
            const st = x.stats;
            out.prompt_fetches = st.prompt_fetches;
            out.prompt_rows = st.prompt_rows;
            out.prompt_picks = st.prompt_picks;
            out.prompt_bytes = st.prompt_bytes;
            out.prompt_syncs = st.prompt_syncs;
            out.fetch_rounds = st.fetch_rounds;
            out.owner_rounds = st.owner_rounds;
            out.copies = st.carries;
            out.copy_bytes = st.carry_bytes;
            shardRank(self.m, &out.rank[0]); // (rank 0's own row; the followers' ride their stats replies)
        }
        self.kv_stats = out.*;
    }

    /// How stale /health's parts' stats may be (kvPartsFn).
    const kv_stats_ns: u64 = 250 * std.time.ns_per_ms;

    // -- the vtable ---------------------------------------------------------------------------------------------

    /// The lowest free slot, the first extent that fits, the prompt in chunks of at most the served size, the head's draw of the first token.
    fn prefillFn(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
        if (!try of(ptr).prefillPart(s, std.math.maxInt(usize))) return error.FillUnfinished;
    }

    /// The prompt pass in pieces of `chunks` chunks (opened at its first): true once it reached the head and drew the first token.
    fn prefillPartFn(ptr: *anyopaque, s: *lanes.Stream, chunks: usize) anyerror!bool {
        return of(ptr).prefillPart(s, chunks);
    }

    fn prefillPart(self: *Lanes, s: *lanes.Stream, chunks: usize) !bool {
        const m = self.m;
        // TF_DS_KV_SHARD: a pass in pieces keeps its extent and part between them (the planner moves decoding streams
        // only); its twins are pinned only while a chunk runs, so a placement between two pieces may give them back
        // (the pass then fetches: Caches.twinned), and a pass a prompt cut into binds them again as it resumes
        const t0 = m.now();
        defer if (self.prof) |*p| {
            p.prefill += m.now() - t0;
        };
        if (self.fill) |f| if (f.s != s) {
            // a prompt cuts in between this pass's pieces: it waits (one at most; neither pass needs picture rows: a cut-in's
            // pictures wholly before the state it resumes run no tower and set no spans), its next piece resumes it
            if (self.paused != null or f.s.images.len > 0 or lanes.Engine.picturesPast(s.images, s.reuse.at)) return error.FillBusy;
            self.paused = f;
            self.fill = null;
        };
        if (self.fill == null) {
            if (self.paused != null and self.paused.?.s == s) try self.fillResume() else try self.fillOpen(s);
        }
        errdefer self.fill = null;
        const f = &self.fill.?;
        const seq = self.seqs[f.slot].items;
        m.fill_seq = seq;
        // a round may run before the next piece: the read-ahead done and the prompt's ids gone, as rank 1 does at its frame
        defer {
            m.joinAhead();
            m.fill_seq = &.{};
        }
        try self.fillChunks(s, chunks, fillChunk);
        if (f.start < f.len) return false;
        const done = f.*;
        self.fill = null;
        if (self.prof) |*p| p.prefills += 1;
        if (!done.head) return error.NoPromptLogits;
        // The replay must rebuild the drafter's rings before the first draft on a resumed loop or disk hit.
        if ((done.restored or (done.all_chunk_ends and s.cached > 0)) and m.drafting()) try m.spillCheckResumed(done.slot, done.len);
        const logits = try m.promptLogitsHost();
        if (logits_sha) {
            var dg: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(logits), &dg, .{});
            std.debug.print("{{\"prompt_logits\": \"{s}\", \"sha256\": \"{s}\"}}\n", .{ s.id, std.fmt.bytesToHex(dg, .lower) });
        }
        const lane = self.streams.getPtr(s).?;
        const token = if (s.needsFullLogits()) blk: {
            var result: lp.TokenLogprob = undefined;
            const picked = self.processRow(s, m.logits[0..m.vocab], done.len, if (s.wantsLogprobs()) &result else null) catch |err| {
                if (err != error.EmptyLogitSupport) return err;
                s.failLogits();
                return true;
            };
            if (s.wantsLogprobs()) lane.first_logprob = result;
            break :blk picked;
        } else try draw(logits, done.len, s.sampling);
        lane.first = self.take(token);
        return true;
    }

    fn fillChunks(self: *Lanes, s: *lanes.Stream, chunks: usize, comptime forward: anytype) !void {
        if (self.interleave_chunk != 0 and s.images.len == 0 and s.between != null and s.between.?.decode_wanted != null) {
            try self.runFillChunks(s, chunks, true, forward);
        } else {
            try self.runFillChunks(s, chunks, false, forward);
        }
    }

    fn runFillChunks(self: *Lanes, s: *lanes.Stream, chunks: usize, comptime adaptive: bool, comptime forward: anytype) !void {
        const m = self.m;
        const f = &self.fill.?;
        const seq = self.seqs[f.slot].items;
        var contended_chunks: usize = 0;
        var capped: usize = 0;
        var full_idle: usize = 0;
        var ran: usize = 0;
        while (f.start < f.len and ran < chunks) : (ran += 1) {
            const start = f.start;
            const len = f.len;
            if (start > 0 and s.isCancelled()) return error.Cancelled;
            const stock = @min(model.chunk_rows, len - start);
            var n: usize = if (adaptive) blk: {
                const b = s.between.?;
                const contended = b.decode_wanted.?(b.ptr);
                const limit = if (contended) @min(self.interleave_chunk, stock) else stock;
                const rows = f.rowsToCheckpoint(limit);
                contended_chunks += @intFromBool(contended);
                capped += @intFromBool(limit < stock and rows == limit);
                full_idle += @intFromBool(!contended and rows == model.chunk_rows);
                break :blk rows;
            } else if (f.grid != model.chunk_rows) f.rowsToCheckpoint(stock) else stock;
            // A short first or final decoder slice at a stock boundary could
            // use ring mode below the replay floor. Move the split off that
            // boundary (or finish an already tiny slice). Subdivided chunks
            // enforce the floor, and both ranks receive the same n.
            const extra = @import("prompt.zig").ring_extra;
            const end = start + n;
            if (self.decode_cache_commit and s.cached != 0 and end % model.chunk_rows == 0 and end < len) {
                if (n == model.chunk_rows and end > f.replay and end - f.replay <= extra) {
                    n -= extra;
                } else if (len - end <= extra) {
                    n = if (n > extra) n - extra else len - start;
                }
            }
            if (try self.begin(.fill_chunk)) {
                try self.wire.int(self.gpa, u64, start);
                try self.wire.int(self.gpa, u32, @intCast(n));
                try self.wire.int(self.gpa, u64, f.replay);
                try self.wire.loopParams(self.gpa, f.loop_params);
                try self.flush();
            }
            if (self.spill) |t| t.bump(f.base + start, f.base + start + n);
            f.head = blk: {
                // TF_DS_KV_SHARD: the stream's twins pinned while its chunk runs (parts.zig setPartial), not between
                if (f.part) |id| self.kv.?.planner.setPartial(id, true);
                defer if (f.part) |id| self.kv.?.planner.setPartial(id, false);
                break :blk try forward(m, seq, start, n, f.replay, f.loop_params);
            };
            f.start += n;
            if (s.reuse.hook) |k| if (f.keepAt(s.reuse.marks, f.start)) k.at(k.ptr, s, @intCast(f.start));
            // the host's work between this pass's chunks (Stream.between: the prefill interleave's rounds, parked work's
            // service): the read-ahead joined and the prompt's ids gone first, as at a piece's end and on rank 1, which
            // reads ahead again at the next chunk
            if (f.start < len and s.images.len == 0) if (s.between) |b| if (b.wanted(b.ptr)) {
                m.joinAhead();
                m.fill_seq = &.{};
                try b.run(b.ptr);
                m.fill_seq = seq;
            };
        }
        if (adaptive) std.log.info("dsv41: prefill_interleave_chunk={d} chunks={d} contended={d} capped={d} uncontended_full={d}", .{ self.interleave_chunk, ran, contended_chunks, capped, full_idle });
    }

    /// A paused pass resumes: both ranks' model views back on its slot and extent, whose rows, rings and ids it kept.
    fn fillResume(self: *Lanes) !void {
        const f = self.paused.?;
        const l = self.streams.get(f.s) orelse return error.UnknownStream;
        if (try self.begin(.fill_resume)) {
            try self.wire.int(self.gpa, u32, @intCast(f.slot));
            try self.wire.int(self.gpa, u64, l.base);
            try self.wire.loopParams(self.gpa, l.loop_params);
            try self.flush();
        }
        try self.m.fillResume(f.slot, l.base);
        // TF_DS_KV_SHARD: the cut-in's fill bound its own twins' view; the paused pass's comes back as the planner holds
        // it now (given back meanwhile: plain, as Model.fillBegin left it), on the follower at the same frame
        if (f.part) |id| try self.kv.?.fillBegin(id, l.base);
        self.fill = f;
        self.paused = null;
    }

    fn roundSlack(self: *const Lanes) usize {
        // Include graph padding and the ratio-2 compressor's last scratch row.
        return @max(@max(self.m.eng.round_rows, self.m.batch_rows), @max(self.solo_copy.rows, tree_spec.max_depth + 1)) + 4;
    }

    fn maxExtent(self: *const Lanes, s: *const lanes.Stream) usize {
        const max_extent = std.mem.alignForward(usize, s.prompt_len + s.max_new + self.roundSlack(), self.m.cache_grid);
        return @min(self.m.request_cap, max_extent);
    }

    fn initialExtent(self: *const Lanes, s: *const lanes.Stream) !usize {
        const m = self.m;
        const len = s.prompt_len;
        const legacy_slack = (if (self.solo_copy.rows == 0) m.eng.round_rows else m.batch_rows) + 2;
        const max_size = std.mem.alignForward(usize, len + s.max_new + legacy_slack, m.cache_grid);
        if (max_size > m.request_cap) return error.PromptTooLong;
        if (self.slab_init_headroom == 0 or self.kv != null) return max_size;
        const reserve_new = @min(s.max_new, self.slab_init_headroom);
        const init_size = std.mem.alignForward(usize, len + reserve_new + self.roundSlack(), m.cache_grid);
        if (init_size > m.request_cap) return error.PromptTooLong;
        return @min(self.maxExtent(s), init_size);
    }

    /// A prompt pass's start: its slot and extent, its images, rank 1's fill and the kept state it resumes from.
    fn fillOpen(self: *Lanes, s: *lanes.Stream) !void {
        const m = self.m;
        const gpa = self.gpa;
        const params = try streamLoopParams(s.loop_params, self.loop_max_depth);
        const ids = s.prompt();
        const len = ids.len;
        if (len == 0) return error.EmptyPrompt;
        const size = try self.initialExtent(s);
        // TF_DS_KV_SHARD: parts.zig's planner places the extent inside one part (placeParts: part-local placeSoft and
        // eviction, borrowed twins, carries, live moves) and the lane carries its part into every round (Win.part)
        const kv = self.kv;
        if (kv == null and m.kvs != null) return error.KvShardNotStarted; // (startKv at open)
        if (self.streams.fetchRemove(s)) |old| {
            if (old.value.deferred_copy) |copy| s.proposer = copy;
            self.used[old.value.slot] = false;
            if (kv) |k| try k.release(old.value.id);
        }
        const slot = std.mem.indexOfScalar(bool, self.used[0..self.m.streams], false) orelse return error.NoFreeSlot;
        if (self.spill) |t| t.bumpSlot(slot);
        var taken: [max_streams][2]usize = undefined;
        var nt: usize = 0;
        var it = self.streams.valueIterator();
        while (it.next()) |l| {
            taken[nt] = .{ l.base, l.end };
            nt += 1;
        }
        // a kept state of this prompt's prefix: the pass resumes at its chunk end, in its extent, or in one of its own
        // with the kept rows copied there when a live stream holds that extent (a burst's second request on a prompt)
        s.cached = 0;
        const parted: ?PlacedParts = if (kv) |k| try self.placeParts(k, s, size, slot, len) else null;
        errdefer if (parted) |pp| kv.?.release(pp.id) catch |err| std.log.err("dsv41: a failed prompt pass kept its part's extent: {s}", .{@errorName(err)});
        var kept: ?*Snap = if (parted) |pp| pp.kept else null;
        var moved = if (parted) |pp| pp.moved else false;
        if (parted == null) if (s.reuse.saved) |p| {
            const sn: *Snap = @ptrCast(@alignCast(p));
            // (the cache matched the images before its rows by their digests: its image rows are this prompt's)
            if (self.usable(sn, len, s.loop_params.prefixTag()) and sn.at == s.reuse.at) {
                kept = sn;
                // in place unless the extent runs past the pool, a live stream holds it, or another kept state has
                // rows past the kept ones (resuming there would stale it: the rows go to a free extent instead, as
                // the Python lane's _place resumes "here" only in a free extent)
                moved = !self.canResumeInPlace(taken[0..nt], sn, size) or self.keptOver(sn.base + sn.at, sn.base + size, sn);
            } else s.reuse_failed = true;
        };
        const base = if (parted) |pp| pp.base else if (kept != null and !moved) kept.?.base else try self.placeKept(taken[0..nt], size, kept);
        if (kept) |sn| {
            if (!sn.stale and base == sn.base) moved = false;
            if (parted == null and base != sn.base) try m.checkExtent(sn.base, base, sn.at);
        }
        // a cut-in (Stream.cut_in) runs whole between another pass's pieces: where it really resumes is known only
        // now (the state may have gone stale, or found no room to move to), and if it would compute more than its
        // bound, or rows for a picture, it is refused before its extent, the kept state's end, other states' rows, its
        // sequence, rank 1's fill or a chunk change (the placement's own moves and evictions stand, as for any pass
        // that fails past it; a part goes back by the errdefer above)
        if (s.cut_in > 0) {
            const resume_at: usize = if (kept) |sn| (if (moved and sn.stale) 0 else sn.at) else 0;
            if (len - resume_at > s.cut_in or lanes.Engine.picturesPast(s.images, resume_at)) {
                std.log.info("dsv41: a cut-in of {d} tokens resumes at {d}, not at {d} as admitted; it waits for the pass in pieces", .{ len, resume_at, s.reuse.at });
                return error.FillBusy;
            }
        }
        if (kept) |sn| {
            sn.wanted = 0;
            if (!moved) sn.end = @max(sn.end, base + size); // its extent now: the next resume in place finds it held
        }
        if (kept) |sn| if (moved and sn.stale) { // the placement needed the kept rows' room: the prompt runs from 0
            if (sn.at >= note_rows) std.log.info("dsv41: the kept state of {d} tokens at {d} found no room to move to ({d} positions); the prompt runs from 0", .{ sn.at, sn.base, size });
            kept = null;
            s.reuse_failed = true;
        };
        // the rows this stream writes are no other kept state's
        if (parted == null) self.staleOver(if (kept != null and !moved) base + kept.?.at else base, base + size, kept);
        try self.streams.put(gpa, s, .{ .loop_params = params, .slot = slot, .base = base, .end = base + size, .id = if (parted) |pp| pp.id else 0, .part = if (parted) |pp| pp.part else 0, .gen = if (parted) |pp| pp.gen else 0 });
        self.used[slot] = true;
        errdefer {
            _ = self.streams.remove(s);
            self.used[slot] = false;
        }
        const seq = &self.seqs[slot];
        try seq.resize(gpa, len);
        for (seq.items, ids) |*q, id| q.* = @intCast(id);
        // images: each span's positions dead in the sequence (negative: no Engram n-gram reaches into or across one),
        // its rows ready (a gate's) or the tower's. Bulk transfers run after both ranks bind this fill.
        var spans: std.ArrayList(@import("prompt.zig").Span) = .empty;
        defer spans.deinit(gpa);
        var rows: std.ArrayList(u8) = .empty;
        defer rows.deinit(gpa);
        const bulk = s.images.len != 0 and self.peer != null and bulkImages(m.world);
        if (s.images.len > 0) {
            const image_id = m.cfg.image_token orelse return error.NoVision;
            const row_bytes = m.cfg.hidden * 2;
            var at_row: usize = 0;
            // a resumed pass starts at the kept state's end: a picture wholly before it is already in the state (its
            // positions stay dead in the sequence for Engram's n-grams, but it needs no rows, no run of the tower and no
            // fill_images frame; pictureNeedsRows)
            const resume_at: usize = if (kept) |sn| sn.at else 0;
            for (s.images) |img| {
                try markPicture(seq.items, img.at, img.tokens, image_id);
                if (!pictureNeedsRows(img.at, img.tokens, resume_at)) continue;
                if (img.rows) {
                    if (img.bytes.len != img.tokens * row_bytes) return error.BadImageRows;
                    if (!bulk) try rows.appendSlice(gpa, img.bytes);
                } else {
                    // a prepared picture (vision.zig): the tower's span rows, here on rank 0
                    const v = self.vision orelse return error.NoVisionTower;
                    if (!bulk and try v.rows(img.bytes, gpa, &rows) != img.tokens) return error.BadImageSpan;
                }
                try spans.append(gpa, .{ .at = img.at, .len = img.tokens, .row = at_row });
                at_row += img.tokens;
            }
            // a state read back from disk resumes with this request's own sequence, built above from its ids and its
            // pictures' spans (the follower gets it at fill_begin). It is the point's by construction: the tier hit only
            // because the point's media name exactly these spans (lane_host.tierMedia binds Request.cache_media to
            // Request.images) and its keyed ids derive from them (format.mediaIds), so no check here could fail;
            // checkPictureSeq is the tests' oracle for that sequence.
        }
        if (try self.begin(.fill_begin)) {
            try self.wire.int(gpa, u32, @intCast(slot));
            try self.wire.int(gpa, u64, base);
            try self.wire.ids(gpa, seq.items);
            try self.wire.loopParams(gpa, params);
            try self.flush();
        }
        try m.fillBegin(slot, base);
        if (self.capture) |c| c.begin(slot, params.depth, self.step - 1, seq.items);
        // (its twins' view, bound as the follower binds it at fill_begin; it stays the fill on both ranks past the last
        // chunk, until the next fill or its release: the first decode round's untwin unbinds on both)
        if (parted) |pp| try kv.?.fillBegin(pp.id, base);
        if (spans.items.len > 0) {
            // Legacy fill_images repeats the spans every 32 KiB. Bulk mode streams the
            // rows directly and uses the control buffer only for the pair header.
            var off: usize = 0;
            if (bulk) {
                try VisionPair.lead(self, self.vision, s.images, spans.items, &rows, m.cfg.hidden * 2);
            } else while (off < rows.items.len) {
                const n = @min(image_piece, rows.items.len - off);
                if (try self.begin(.fill_images)) {
                    try self.wire.int(gpa, u32, @intCast(spans.items.len));
                    for (spans.items) |sp| {
                        try self.wire.int(gpa, u64, sp.at);
                        try self.wire.int(gpa, u64, sp.len);
                    }
                    try self.wire.int(gpa, u64, off);
                    try self.wire.buf.appendSlice(gpa, rows.items[off..][0..n]);
                    try self.flush();
                }
                off += n;
            }
            try m.setImages(spans.items, rows.items);
        }
        const replay = len -| m.loop_replay.tail(m.cfg.window, params.active());
        var start: usize = 0;
        if (kept) |sn| {
            const from = if (parted != null) base else sn.base; // the parts planner already transferred it
            try self.restoreSnap(sn, slot, from, base, size);
            start = sn.at;
            s.cached = @intCast(sn.at);
        }
        self.fill = .{ .all_chunk_ends = params.active() or (m.loop_adapter != null and m.loop_adapter.?.control), .loop_params = params, .s = s, .slot = slot, .len = len, .replay = replay, .grid = m.cache_grid, .start = start, .base = base, .restored = if (kept) |sn| sn.restored else false, .part = if (parted) |pp| pp.id else null };
    }

    fn restoreSnap(self: *Lanes, sn: *Snap, slot: usize, from: usize, base: usize, size: usize) !void {
        const gpa = self.gpa;
        const m = self.m;
        // A shift can leave the copied prefix disjoint but put the old rows
        // inside the new decode tail. Protect the entire new extent.
        const overlaps_self = from != base and base < from + sn.at and from < base + size;
        if (overlaps_self) if (self.spill) |t| t.guardSnap(sn.id, 0);
        if (try self.begin(.snap_restore)) {
            try self.wire.int(gpa, u64, sn.id);
            try self.wire.int(gpa, u32, @intCast(slot));
            try self.wire.int(gpa, u64, from);
            try self.wire.int(gpa, u64, base);
            try self.wire.int(gpa, u64, sn.at);
            try self.flush();
        }
        if (base != from) {
            if (self.spill) |t| t.bump(base, base + sn.at);
            try m.copyExtent(from, base, sn.at);
            if (overlaps_self) {
                sn.base = base;
                sn.end = @max(base + size, base + sn.at);
            }
        }
        try m.snapCopy(slot, sn.buf.ptr, false);
    }

    fn logDecodeRow(w: be.Window, r: usize, row: []const f32) void {
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(row), &digest, .{});
        std.debug.print("{{\"decode_logits\":\"{s}\",\"position\":{d},\"rows\":{d},\"copy\":{},\"sha256\":\"{s}\"}}\n", .{ w.stream.id, w.positions[r], w.rows(), w.indexed_copy, std.fmt.bytesToHex(digest, .lower) });
    }

    fn firstLogprobFn(ptr: *anyopaque, s: *lanes.Stream) ?lp.TokenLogprob {
        return of(ptr).streams.getPtr(s).?.first_logprob;
    }

    fn processRow(self: *Lanes, s: *lanes.Stream, row: []f32, position: u64, result: ?*lp.TokenLogprob) !u32 {
        if (s.logit_control) |control| {
            const start = self.m.now();
            defer control.record(self.m.now() - start);
            control.apply(s.emitted(), row) catch return error.EmptyLogitSupport;
        }
        return self.drawProcessed(s, row, position, result);
    }

    fn processRowCursor(self: *Lanes, s: *lanes.Stream, cursor: *lp.Cursor, row: []f32, position: u64, result: ?*lp.TokenLogprob) !u32 {
        const control = s.logit_control.?;
        {
            const start = self.m.now();
            defer control.record(self.m.now() - start);
            control.applyCursor(cursor, row) catch return error.EmptyLogitSupport;
        }
        return self.drawProcessed(s, row, position, result);
    }

    fn drawProcessed(self: *Lanes, s: *lanes.Stream, row: []f32, position: u64, result: ?*lp.TokenLogprob) !u32 {
        if (result) |out| {
            try s.saveOverride(self.gpa, row);
            const distribution = try lp.Distribution.measure(row, s.logprobs_cfg.top_k);
            const token = try draw(row, position, s.sampling);
            out.* = try distribution.chosen(row, token);
            return token;
        }
        return draw(row, position, s.sampling);
    }

    fn speculativeStop(s: *const lanes.Stream, tail: []const u32) bool {
        const sc = s.stop_check orelse return false;
        const head = s.emitted();
        var joined: [256]u32 = undefined;
        const n = head.len + tail.len;
        // A longer prefix ends this window conservatively. commitVerified
        // still checks the exact full slice before deciding to end the stream.
        if (n > joined.len) return true;
        @memcpy(joined[0..head.len], head);
        @memcpy(joined[head.len..n], tail);
        return sc.check(sc.ptr, joined[0..n]);
    }

    fn hitsThinkCut(s: *const lanes.Stream, open: bool, n: usize, token: u32) bool {
        return open and s.think_budget > 0 and s.think_close.len > 0 and n >= s.think_budget and
            !(s.budget_guard and @as(i64, token) == s.think_end);
    }

    // Break the equality edge in acceptPath, leaving this row's target draw
    // as the bonus token. Only the local result changes, never the input IDs.
    fn endAt(o: *be.Verified, r: usize, vocab: usize) void {
        o.drafts[r] = if (vocab >= 2) (o.sampled[r] +% 1) % @as(u32, @intCast(vocab)) else 1;
    }

    fn verifyConstrainedWindow(self: *Lanes, w: be.Window, o: *be.Verified, row0: usize, V: usize) !void {
        const s = w.stream;
        const control = s.logit_control.?;
        var cursor = lp.Cursor.fromSession(control);
        const base_len = s.emitted().len;
        std.debug.assert(cursor.step_index == base_len);
        var think_open = s.think_open;
        var trial_hes: ?lanes.stream.governor.Hesitation.Detector = if (s.hesitation) |d| d.* else null;
        var accepted_buf: [window_rows]u32 = undefined;
        std.debug.assert(w.rows() <= accepted_buf.len and w.parents == null);
        @memset(o.sampled, 0);
        for (0..w.rows()) |r| {
            const row = self.m.logits[(row0 + r) * V ..][0..V];
            if (decode_logits_sha) logDecodeRow(w, r, row);
            const tok = self.processRowCursor(s, &cursor, row, w.positions[r], if (o.logprobs) |probs| &probs[r] else null) catch |err| {
                if (err != error.EmptyLogitSupport) return err;
                // Preserve preceding draws. The next verify retries the
                // empty row on a committed prefix, exactly as serial decode.
                if (r == 0) s.failLogits() else endAt(o, r - 1, V);
                break;
            };
            o.sampled[r] = tok;
            if (r + 1 == w.rows() or tok != o.drafts[r]) break;
            accepted_buf[r] = tok;
            const tail = accepted_buf[0 .. r + 1];
            const n = base_len + tail.len;
            const closes = @as(i64, tok) == s.think_end;
            const guard = think_open and !closes and s.speculativeGuardFires(if (trial_hes) |*d| d else null, tail, n);
            // needsLoop is evaluated once per forward. A serial next draw
            // may use a different depth across either adaptive boundary.
            const depth_change = s.loop_params.active() and self.isAdaptiveEligible(s) and
                ((self.loop_think_only and closes) or n == self.loop_min_think_tokens);
            if (s.isEos(tok) or n >= s.max_new or hitsThinkCut(s, think_open, n, tok) or guard or depth_change or
                speculativeStop(s, tail) or !control.advanceCursor(&cursor, tok))
            {
                endAt(o, r, V);
                break;
            }
            if (closes) think_open = false;
        }
    }

    fn firstFn(ptr: *anyopaque, s: *lanes.Stream, position: u64) anyerror!u64 {
        const self = of(ptr);
        const l = self.streams.getPtr(s) orelse return error.UnknownStream;
        if (position != s.prompt_len) return error.PositionMismatch;
        return l.first;
    }

    fn queueFn(ptr: *anyopaque, s: *lanes.Stream, feed: be.Feed, position: u64) anyerror!u64 {
        _ = .{ ptr, s, feed, position };
        return error.NotPipelined;
    }

    fn readFn(ptr: *anyopaque, handle: u64) anyerror!u32 {
        const self = of(ptr);
        if (handle >= self.next or self.next - handle > ring) return error.NoSuchToken;
        return self.drawn[handle % ring];
    }

    fn prepareFn(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
        try of(ptr).ensureExtent(s);
    }

    const OwnSnaps = struct {
        base: usize,
        at: usize,
        tag: u64,

        fn contains(own: OwnSnaps, sn: *const Snap) bool {
            return !sn.stale and !sn.loading and sn.base == own.base and sn.at <= own.at and sn.prefix_tag == own.tag;
        }
    };

    // Reserve alongside snapshots, outside placement. Include the extra
    // tentative copy used to check whether a patient request can be admitted.
    fn reservePlacement(self: *Lanes) !void {
        if (!self.fast_place or self.kv != null) return;
        const n = self.snaps.items.len + max_streams + 2;
        if (n > @typeInfo(Sweep.Small).array.len) try self.placement_buf.ensureTotalCapacity(self.gpa, n);
    }

    fn placement(self: *Lanes, small: *Sweep.Small) Sweep {
        return .{ .buf = if (self.placement_buf.capacity != 0) self.placement_buf.allocatedSlice() else small };
    }

    fn sortedPlacement(self: *Lanes, small: *Sweep.Small, live: []const [2]usize, except: ?*const Snap) Sweep {
        var sweep = self.placement(small);
        for (live) |u| sweep.hard(u[0], u[1]);
        for (self.snaps.items) |sn| if (!sn.stale and sn != except) {
            sweep.keep(sn.base, sn.at, sn.end);
        };
        sweep.sort();
        return sweep;
    }

    const Growth = struct { base: usize, end: usize };

    /// Plan without evicting anything. The old extent can be part of the destination,
    /// but other live lanes and spill reads are immovable, even for the minimum size.
    fn planGrowth(self: *Lanes, l: *Lane, own: OwnSnaps, want: usize, minimum: usize) !Growth {
        const m = self.m;
        const grid = m.cache_grid;
        var small: Sweep.Small = undefined;
        var sweep = self.placement(&small);
        const fast = self.fast_place;
        var right = @min(m.pool_cap, l.base + want);
        var free = right;
        var hard: std.ArrayList([2]usize) = .empty;
        defer hard.deinit(self.gpa);
        var it = self.streams.valueIterator();
        while (it.next()) |other| {
            if (other == l) continue;
            if (other.end > l.base) right = @min(right, other.base);
            if (fast) sweep.hard(other.base, other.end) else try hard.append(self.gpa, .{ other.base, other.end });
        }
        var kept: std.ArrayList([3]usize) = .empty;
        defer kept.deinit(self.gpa);
        for (self.snaps.items) |sn| {
            if (sn.stale or own.contains(sn)) continue;
            if (sn.loading) {
                if (sn.base + sn.at > l.base) right = @min(right, sn.base);
                if (fast) sweep.hard(sn.base, sn.base + sn.at) else try hard.append(self.gpa, .{ sn.base, sn.base + sn.at });
            } else {
                if (sn.base + sn.at > l.end) free = @min(free, sn.base);
                if (fast) sweep.keep(sn.base, sn.at, sn.end) else try kept.append(self.gpa, .{ sn.base, sn.at, sn.end });
            }
        }
        if (fast) sweep.sort();
        const minimum_base = (if (fast) sweep.fit(minimum, m.pool_cap, grid, .rows, Sweep.hard_only) else placeScan(hard.items, minimum, m.pool_cap, grid)) orelse return error.ContextFull;

        // Prefer a full right extension, then the same eviction-free search as placeFree.
        // A shorter extension up to the nearest obstacle can save a second search.
        free = @min(free, right);
        if (free >= l.base + want) return .{ .base = l.base, .end = l.base + want };
        if (if (fast) sweep.soft(want, m.pool_cap, grid) else try placeSoftScan(self.gpa, hard.items, kept.items, want, m.pool_cap, grid)) |b| return .{ .base = b, .end = b + want };
        if (free >= l.base + minimum) return .{ .base = l.base, .end = std.mem.alignBackward(usize, free, grid) };
        if (minimum < want) {
            if (if (fast) sweep.soft(minimum, m.pool_cap, grid) else try placeSoftScan(self.gpa, hard.items, kept.items, minimum, m.pool_cap, grid)) |b| return .{ .base = b, .end = b + minimum };
        }
        if (right >= l.base + minimum) return .{ .base = l.base, .end = std.mem.alignBackward(usize, right, grid) };

        // Drop the oldest constraints first. Only the states actually covered by
        // the winning placement will be guarded and staled, after validation.
        var obs: std.ArrayList([2]usize) = .empty;
        defer obs.deinit(self.gpa);
        for (kept.items) |k| try obs.append(self.gpa, .{ k[0], k[0] + k[1] });
        try obs.appendSlice(self.gpa, hard.items);
        const wanted_base = if (fast) sweep.fit(want, m.pool_cap, grid, .rows, Sweep.hard_only) else placeScan(hard.items, want, m.pool_cap, grid);
        const target = if (wanted_base != null) want else minimum;
        var base = wanted_base orelse minimum_base;
        // Fit is monotone as the ignored prefix grows. Find the shortest such
        // prefix without retrying a first-fit scan for every kept checkpoint.
        var lo: usize = 0;
        var hi = if (fast) sweep.kept else kept.items.len;
        while (lo + 1 < hi) {
            const skip = lo + (hi - lo) / 2;
            if (if (fast) sweep.fit(target, m.pool_cap, grid, .rows, skip) else placeScan(obs.items[skip..], target, m.pool_cap, grid)) |b| {
                hi = skip;
                base = b;
            } else lo = skip;
        }
        return .{ .base = base, .end = base + target };
    }

    fn ensureExtent(self: *Lanes, s: *lanes.Stream) !void {
        if (self.slab_init_headroom == 0 or self.kv != null) return;
        const l = self.streams.getPtr(s) orelse return error.UnknownStream;
        const start: usize = @intCast(s.cache_len);
        const size = l.end - l.base;
        if (size -| start >= self.roundSlack()) return;

        const m = self.m;
        const minimum = std.mem.alignForward(usize, start + self.roundSlack(), m.cache_grid);
        if (minimum > m.request_cap) return error.ContextFull;
        // Bound before alignment so even the largest unsigned environment value is safe.
        const step = std.mem.alignForward(usize, @max(@min(self.slab_init_headroom, m.request_cap), m.cache_grid), m.cache_grid);
        const want = @min(self.maxExtent(s), @max(minimum, size + step));
        const copy_len = std.mem.alignForward(usize, start, m.lcm_ratio);
        if (copy_len > size or copy_len > m.pool_cap) return error.ExtentOutOfPool;
        const own: OwnSnaps = .{ .base = l.base, .at = copy_len, .tag = s.loop_params.prefixTag() };
        const next = try self.planGrowth(l, own, want, minimum);
        if (next.base != l.base) try m.checkExtent(l.base, next.base, copy_len);

        // Commit first, while both ranks still refer to the old rows. A failed
        // capacity or extent preflight above must leave pending trees and frames intact.
        if (self.pending_trees.count > 0) try self.commitPendingDefaults();
        if (next.base == l.base) {
            self.staleOver(l.end, next.end, null);
            l.end = next.end;
            for (self.snaps.items) |sn| {
                if (sn.at <= start and own.contains(sn)) sn.end = @max(sn.end, l.end);
            }
            return;
        }

        const from = l.base;
        if (self.spill) |t| {
            for (self.snaps.items) |sn| if (own.contains(sn)) t.guardSnap(sn.id, 0);
        }
        self.staleOverExcept(next.base, next.end, null, own);
        if (try self.begin(.extent_copy)) {
            try self.wire.int(self.gpa, u64, from);
            try self.wire.int(self.gpa, u64, next.base);
            try self.wire.int(self.gpa, u64, copy_len);
            try self.flush();
        }
        if (self.spill) |t| t.bump(next.base, next.base + copy_len);
        try m.copyExtent(from, next.base, copy_len);
        for (self.snaps.items) |sn| {
            if (!own.contains(sn)) continue;
            sn.base = next.base;
            sn.end = next.end;
        }
        l.base = next.base;
        l.end = next.end;
    }

    /// Every window as one round at its stream's cache length: the pending token, the held drafts (or the host's), each
    /// row drawn at its keyed position.
    fn verifyFn(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const self = of(ptr);
        if (self.capture) |c| try c.confirm(self.m);
        if (self.pending_trees.count > 0) try self.commitPendingDefaults();
        if (windows.len == 0 or windows.len != out.len) return error.BadRound;
        if (windows.len > max_streams) return error.WindowTooWide;
        var ids: [max_streams][max_rows]i32 = undefined;
        var wins: [max_streams]Win = undefined;
        try self.roundWins(windows, &ids, &wins);
        const use_tree = self.canVerifyTreeBatch(windows, wins[0..windows.len]);
        if (self.trial) |*t| {
            if (t.matches(windows, wins[0..windows.len], use_tree)) t.verify_start = self.m.now() else self.trial = null;
        }
        if (use_tree) {
            return self.verifyTreeBatch(wins[0..windows.len], windows, out);
        }
        for (wins[0..windows.len]) |w| self.m.clearTreeSlot(w.slot);
        if (self.loop_max_depth == 1) return self.verifyGroup(.{}, windows, &wins, out);
        try verifyGroups(self, windows, &wins, out);
    }

    fn canVerifyTreeBatch(self: *const Lanes, windows: []const be.Window, wins: []const Win) bool {
        const cfg = self.m.tree_config orelse return false;
        const st = self.m.tree_storage orelse return false;
        if (self.capture != null) return false;
        if (!tree_spec.eligible(cfg, self.streams.count(), windows.len, false, true)) return false;
        var total_rows: usize = 0;
        for (windows, wins) |window, w| {
            if (window.stream.needsFullLogits() or window.indexed_copy or window.tokens.len != 0) return false;
            if (cfg.temp_only and !streamSampled(window.stream)) return false;
            if (w.loop_params.depth > cfg.maxLoop() or !std.meta.eql(w.loop_params, wins[0].loop_params)) return false;
            const l = self.streams.getPtr(window.stream) orelse return false;
            if (!l.tree_ready) return false;
            const t = self.m.proposals[w.slot] orelse return false;
            if (window.held == 0 and (cfg.mvt_delta == 0 or l.adaptive_arm == .uniform or t.len != 1)) return false;
            const retained = self.m.retained_bases[w.slot] orelse return false;
            if (w.slot != retained.slot or w.start != retained.q0 or window.pending != retained.token) return false;
            if (self.m.request_cap -| w.start <= tree_spec.max_depth or w.end -| w.base -| w.start <= tree_spec.max_depth) return false;
            total_rows += t.len;
            if (total_rows > st.r_cap or total_rows > tree_spec.max_rows) return false;
        }
        return true;
    }

    fn verifyTreeBatch(self: *Lanes, wins: []const Win, windows: []const be.Window, out: []be.Verified) !void {
        const m = self.m;
        const ns = wins.len;
        const params = wins[0].loop_params;
        var pendings: [tree_spec.max_tree_streams]u32 = undefined;
        const before = try self.startProbe();
        if (try self.begin(.tree_verify)) {
            try self.wire.int(self.gpa, u8, @intCast(ns));
            for (wins) |w| {
                var root = w;
                root.ids = w.ids[0..1];
                try writeWin(&self.wire, self.gpa, root, false);
            }
            try self.wire.loopParams(self.gpa, params);
            try self.flush();
        }
        for (windows, 0..) |window, k| pendings[k] = window.pending;
        var tb: TreeBatch = .{};
        try tb.forward(m, self.gpa, &self.seqs, wins, pendings[0..ns], params);
        self.endProbe(before, params.depth, ns, true);
        var total_rows: usize = 0;
        var all_greedy = true;
        var eligible = self.tree_path_sample;
        for (windows, 0..) |window, k| {
            total_rows += m.proposals[tb.rounds[k].slot].?.len;
            if (streamSampled(window.stream)) all_greedy = false;
            if (!targetEligible(window.stream.sampling)) eligible = false;
        }
        const storage = &m.tree_storage.?;
        const measure = eligible and self.prof != null;
        const start = if (measure) m.now() else 0;
        var mapped: ?[]const tree_gpu.TargetRow = null;
        if (eligible and storage.k.target != null) {
            if (self.target_buffer == null) self.target_buffer = try tree_gpu.TargetBuffer.init(m.stream.d);
            mapped = try self.target_buffer.?.read(storage, m.stream, m.rd.logits, m.vocab, total_rows);
        }
        const greedy_picks: []const u32 = if (all_greedy) try m.roundArgmax(total_rows) else &.{};
        const logits: []const f32 = if (all_greedy or mapped != null) &.{} else try m.roundLogits(total_rows);
        for (windows, out, 0..) |window, *o, k| {
            const tr = tb.rounds[k];
            const t = &m.proposals[tr.slot].?;
            var picks: [tree_spec.max_rows]u32 = undefined;
            const limit = @min(tree_spec.max_commit, window.rows());
            const path = if (!all_greedy and self.tree_path_sample) blk: {
                const rows: TargetRows = if (mapped) |targets|
                    .{ .mapped = targets[tr.row0..][0..t.len] }
                else
                    .{ .dense = .{ .logits = logits[tr.row0 * m.vocab ..], .vocab = m.vocab } };
                break :blk try sampleTreePath(t, rows, window.stream.sampling, limit, picks[0..t.len]);
            } else blk: {
                if (all_greedy) {
                    @memcpy(picks[0..t.len], greedy_picks[tr.row0..][0..t.len]);
                } else {
                    for (0..t.len) |r| picks[r] = try draw(logits[(tr.row0 + r) * m.vocab ..][0..m.vocab], t.pos[r] + 1, window.stream.sampling);
                }
                break :blk t.walk(picks[0..t.len], limit);
            };
            // Hand the lane core the realized chain. A final unequal proposal marks a bonus.
            // Its normal stop, tool and thinking cuts can shorten this path before commit.
            @memset(o.sampled, 0);
            @memset(o.drafts, 0);
            for (path.rows[0..path.len], 0..) |r, i| {
                o.sampled[i] = picks[r];
                if (i != 0) o.drafts[i - 1] = t.tokens[r];
            }
            if (path.len < window.rows()) o.drafts[path.len - 1] = (path.bonus + 1) % @as(u32, @intCast(m.vocab));
            self.tree_paths[k] = path;
            if (self.r63b) std.log.info("r63b path {d} {d} {d} {d}", .{ params.depth, ns, t.len, path.len - 1 });
            const l = self.streams.getPtr(window.stream).?;
            if (self.split_cal) |*cal| cal.observe(streamSampled(window.stream), l.confs[0..l.nheld], l.held[0..l.nheld], o.sampled[0..path.len]);
            l.tree_ready = false;
            l.nheld = 0;
            l.suffix_count = 0;
        }
        if (measure) {
            self.target_profile.ns += m.now() - start;
            self.target_profile.rounds += 1;
            self.target_profile.rows += total_rows;
            self.target_profile.mapped += @intFromBool(mapped != null);
        }
        self.pending_trees = tb;
        self.tree_rounds += 1;
        self.tree_rows += total_rows;
    }

    fn commitPendingDefaults(self: *Lanes) !void {
        if (self.pending_trees.count == 0) return;
        var lens: [tree_spec.max_tree_streams]usize = undefined;
        for (0..self.pending_trees.count) |k| lens[k] = self.tree_paths[k].len;
        try self.commitTrees(lens[0..self.pending_trees.count]);
    }

    fn commitTreesLocal(self: *Lanes, lens: []const usize) !void {
        const ns = self.pending_trees.count;
        if (ns == 0) return;
        if (lens.len != ns) return error.BadVerifyPath;
        var paths: [tree_spec.max_tree_streams][]const u8 = undefined;
        for (0..ns) |k| {
            const n = lens[k];
            if (n == 0 or n > self.tree_paths[k].len) return error.BadVerifyPath;
            paths[k] = self.tree_paths[k].rows[0..n];
            const tr = self.pending_trees.rounds[k];
            if (self.spill) |sp| sp.bump(tr.base + tr.start, tr.base + tr.start + n);
            const t = &(self.m.proposals[tr.slot] orelse return error.BadTreeFrame);
            for (paths[k][1..]) |r| self.tree_branch_hits += @intFromBool(t.ranks[r] != 0);
            self.tree_accepted += n - 1;
        }
        try self.pending_trees.commit(self.m, &self.seqs, paths[0..ns]);
        self.pending_trees = .{};
        if (std.math.isPowerOfTwo(self.tree_rounds)) std.log.info("r37_tree_rounds={d} r37_tree_rows={d} r37_tree_accepted={d} r37_tree_branch_hits={d}", .{ self.tree_rounds, self.tree_rows, self.tree_accepted, self.tree_branch_hits });
    }

    fn commitTrees(self: *Lanes, lens: []const usize) !void {
        const ns = self.pending_trees.count;
        if (ns == 0) return;
        if (lens.len != ns) return error.BadVerifyPath;
        var paths: [tree_spec.max_tree_streams][]const u8 = undefined;
        for (0..ns) |k| {
            if (lens[k] == 0 or lens[k] > self.tree_paths[k].len) return error.BadVerifyPath;
            paths[k] = self.tree_paths[k].rows[0..lens[k]];
        }
        if (try self.begin(.tree_commit)) {
            try writeTreeCommit(&self.wire, self.gpa, paths[0..ns]);
            try self.flush();
        }
        try self.commitTreesLocal(lens);
    }

    fn startProbe(self: *Lanes) !u64 {
        if (!self.r63b) return 0;
        const g = &(self.m.graphs orelse return error.BadGraphCap);
        const cfg = self.m.tree_config orelse return error.BadTreeConfig;
        const ad = &(self.m.loop_adapter orelse return error.BadLoopConfig);
        if (cfg.prices == null or ad.control or ad.passes != 3 or self.loop_think_only or
            self.loop_min_think_tokens != 0) return error.BadTreeConfig;
        self.m.prof = true;
        return g.lru.count() + g.lru.evicted;
    }

    fn endProbe(self: *Lanes, before: u64, depth: u8, streams: usize, tree: bool) void {
        if (!self.r63b) return;
        const m = self.m;
        const lru = &m.graphs.?.lru;
        std.log.info("r63b verify {d} {d} {d} {d} {d} {d} {d} {d} {d} {d}", .{
            depth,                              streams,     @intFromBool(tree), m.rd.r,  m.rd.bucket, m.t_forward,
            lru.count() + lru.evicted - before, lru.count(), lru.evicted,        lru.cap,
        });
    }

    fn verifyGroup(self: *Lanes, params: LoopRunParams, windows: []const be.Window, wins: *[max_streams]Win, out: []be.Verified) !void {
        const m = self.m;
        const gpa = self.gpa;
        var physical = windows.len;
        if (m.graphs != null and m.graphs.?.x4_opt and self.kv == null and self.spill == null) {
            if (graphPadding(wins[0..physical], m.eng.round_rows, m.request_cap)) |pad| {
                wins[physical] = pad;
                physical += 1;
            }
        }
        const t0 = m.now();
        const copying = windows[0].indexed_copy;
        const before = try self.startProbe();
        if (try self.begin(if (copying) .copy_verify else .verify)) {
            try self.wire.int(gpa, u32, @intCast(physical));
            for (wins[0..physical]) |w| try writeWin(&self.wire, gpa, w, self.kv != null);
            if (self.loop_max_depth > 1) try self.wire.loopParams(gpa, params);
            try self.flush();
        }
        const t1 = m.now();
        if (self.spill) |t| for (wins[0..windows.len]) |w| t.bump(w.base + w.start, w.base + w.start + w.ids.len);
        var rows = try self.built.build(gpa, &self.seqs, wins[0..physical]);
        rows.copy_exact = copying;
        const logical_rows = if (physical == windows.len) rows.ids.len else self.built.wins[windows.len].row;
        try verify(m, rows, self.built.absorb[0..physical], params);
        self.endProbe(before, params.depth, windows.len, false);
        const t2 = m.now();
        // every row greedy: the device's argmax (R tokens back); else the logits for the host's draws
        var greedy = !decode_logits_sha;
        for (windows) |w| {
            if (w.stream.needsFullLogits()) greedy = false;
            if (w.stream.sampling) |sm| if (sm.temperature > 0) {
                greedy = false;
            };
        }
        const tokens: []const u32 = if (greedy) try m.roundArgmax(logical_rows) else &.{};
        const logits: []const f32 = if (greedy) &.{} else try m.roundLogits(logical_rows);
        if (m.ringFailed()) return error.RingFailed; // (robustness: a graph's collect gave up on a dead peer's flags)
        const t3 = m.now();
        defer if (self.prof) |*p| {
            p.send += t1 - t0;
            p.enqueue += m.t_enqueue;
            p.forward += m.t_forward;
            p.absorb += m.t_absorb;
            p.logits += t3 - t2;
            p.sample += m.now() - t3;
            p.rounds += 1;
            p.rows += logical_rows;
        };
        const V = m.vocab;
        for (windows, out, 0..) |w, *o, k| {
            const row0 = self.built.wins[k].row;
            const l = self.streams.getPtr(w.stream).?;
            @memcpy(o.drafts[0..w.held], l.held[0..w.held]);
            @memcpy(o.drafts[w.held..][0..w.tokens.len], w.tokens);
            if (w.stream.isConstrained() and w.stream.grammar_spec) {
                try self.verifyConstrainedWindow(w, o, row0, V);
            } else if (w.stream.needsFullLogits()) {
                for (0..w.rows()) |r| {
                    const row = m.logits[(row0 + r) * V ..][0..V];
                    if (decode_logits_sha and w.stream.isConstrained()) logDecodeRow(w, r, row);
                    o.sampled[r] = self.processRow(w.stream, row, w.positions[r], if (o.logprobs) |probs| &probs[r] else null) catch |err| {
                        if (err != error.EmptyLogitSupport) return err;
                        w.stream.failLogits();
                        @memset(o.sampled, 0);
                        break;
                    };
                }
            } else {
                for (0..w.rows()) |r| o.sampled[r] = if (greedy) tokens[row0 + r] else try draw(logits[(row0 + r) * V ..][0..V], w.positions[r], w.stream.sampling);
            }
            if (w.stream.logit_failed) continue;
            if (self.split_cal) |*cal| {
                if (!w.stream.isConstrained() and !w.indexed_copy and w.parents == null) {
                    const reached = @min(l.nheld, w.held + @intFromBool(w.tokens.len == 0));
                    cal.observe(streamSampled(w.stream), l.confs[0..reached], l.held[0..reached], o.sampled);
                }
            }
            if (w.indexed_copy and self.copy_prices != null) l.copy_policy.observe(w.tokens, o.sampled);
            if (decode_logits_sha and !w.stream.isConstrained()) {
                // Reachable chain prefixes only. EOS and forced cuts can cause a
                // position to be revisited; the qualifier keeps its last visit.
                for (0..w.rows()) |r| {
                    logDecodeRow(w, r, logits[(row0 + r) * V ..][0..V]);
                    if (r < o.drafts.len and o.drafts[r] != o.sampled[r]) break;
                }
            }
            if (self.capture) |c| {
                const win = wins[k];
                try c.record(m, params, self.step - 1, win.slot, win.start, row0, win.ids, .{
                    .stream = w.stream,
                    .picks = o.sampled,
                    .greedy = w.stream.sampling == null or w.stream.sampling.?.temperature <= 0,
                });
            }
            l.nheld = 0;
            l.suffix_count = 0;
        }
    }

    fn updateThinkClosed(l: *Lane, stream: *const lanes.Stream) void {
        if (l.saw_think_end or stream.think_end < 0) return;
        const emitted = stream.emitted();
        if (l.think_scan_pos > emitted.len) l.think_scan_pos = 0;
        const target: u32 = @intCast(stream.think_end);
        if (std.mem.indexOfScalar(u32, emitted[l.think_scan_pos..], target) != null) {
            l.saw_think_end = true;
        }
        l.think_scan_pos = emitted.len;
    }

    fn isAdaptiveEligible(self: *const Lanes, stream: *const lanes.Stream) bool {
        return !self.loop_auto_only or stream.loop_auto;
    }

    // Engine.started drafts before committing the opening token. Later
    // calls already include the entire accepted path in emitted().
    fn needsLoop(self: *const Lanes, l: *Lane, stream: *const lanes.Stream, opening: ?u32) bool {
        if (!l.loop_params.active()) return false;
        if (!self.isAdaptiveEligible(stream)) return true;
        if (self.loop_think_only or self.loop_min_think_tokens > 0) updateThinkClosed(l, stream);
        if (self.loop_think_only) {
            if (l.saw_think_end) return false;
            if (opening) |token| if (stream.think_end >= 0 and token == stream.think_end) return false;
        }
        return self.loop_min_think_tokens == 0 or
            stream.emitted().len + @as(usize, @intFromBool(opening != null)) >= self.loop_min_think_tokens;
    }

    // Draft and verify must agree on both the per-stream decision and the
    // legacy rule that a single active thinker keeps the whole batch deep.
    const LoopBatch = struct {
        keep: [max_streams]bool = undefined,
        keep_all: bool = false,

        fn add(b: *LoopBatch, ln: *const Lanes, i: usize, l: *Lane, stream: *const lanes.Stream, opening: ?u32) void {
            b.keep[i] = ln.needsLoop(l, stream, opening);
            if (!ln.loop_auto_only and b.keep[i]) b.keep_all = true;
        }

        fn effective(b: *const LoopBatch, i: usize, params: LoopRunParams) LoopRunParams {
            return if (b.keep_all or b.keep[i]) params else .{};
        }
    };

    /// verifyFn's windows as both ranks build them (each stream's Lane: slot, extent, part, generation; its pending
    /// row, held drafts and host drafts), then the planner's round (kvRound: its frames go out before the verify's).
    fn roundWins(self: *Lanes, windows: []const be.Window, ids: *[max_streams][max_rows]i32, wins: *[max_streams]Win) !void {
        const adaptive = self.loop_think_only or self.loop_min_think_tokens > 0;
        var batch: LoopBatch = .{};
        for (windows, 0..) |w, k| {
            if (w.parents) |parents| {
                if (parents.len != w.rows() or !lanes.accept.isChain(parents)) return error.NonLinearVerifyWindow;
            }
            const l = self.streams.getPtr(w.stream) orelse return error.UnknownStream;
            l.resumeCopy(w.stream);
            const rows = w.rows();
            if (w.indexed_copy) {
                if (windows.len != 1 or w.held != 0 or w.parents != null or rows > self.solo_copy.rows) return error.BadCopyWindow;
            } else if (rows > @max(window_rows, self.suffix_fill.rows)) return error.WindowTooWide;
            if (w.positions.len != rows) return error.PositionMismatch;
            const start: usize = @intCast(w.stream.cache_len);
            for (w.positions, 0..) |p, r| if (p != start + 1 + r) return error.PositionMismatch;
            if (w.held > l.nheld) return error.HeldMismatch;
            ids[k][0] = @intCast(w.pending);
            for (l.held[0..w.held], 0..) |t, j| ids[k][1 + j] = @intCast(t);
            for (w.tokens, 0..) |t, j| ids[k][1 + w.held + j] = @intCast(t);
            wins[k] = .{ .loop_params = l.loop_params, .slot = l.slot, .base = l.base, .end = l.end, .start = start, .absorb = self.m.drafting() and w.stream.drafts, .ids = ids[k][0..rows], .part = if (self.kv != null) l.part else -1, .gen = l.gen };
            if (adaptive) batch.add(self, k, l, w.stream, null);
        }
        if (adaptive and !batch.keep_all) {
            for (wins[0..windows.len], windows, 0..) |*w, input, i| {
                const params = batch.effective(i, w.loop_params);
                if (std.meta.eql(params, w.loop_params)) continue;
                w.loop_params = params;
                // Later deep rounds cannot restore the original prefix's history.
                self.streams.getPtr(input.stream).?.mixed_depth = true;
                input.stream.can_keep_decoded = false;
            }
        }
        if (self.kv) |kvp| try self.kvRound(kvp, windows);
    }

    /// The caches are positional: the next window starts at the stream's new length and writes over the rows past it.
    fn keepFn(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        const self = of(ptr);
        for (windows, paths) |w, path| {
            if (path.len == 0) return error.EmptyPath;
            if (path.len > w.rows()) return error.BadVerifyPath;
            for (path, 0..) |r, i| if (r != i) return error.NonLinearVerifyWindow;
        }
        if (self.pending_trees.count > 0) {
            if (paths.len != self.pending_trees.count) return error.BadTreeFrame;
            var lens: [tree_spec.max_tree_streams]usize = undefined;
            for (0..self.pending_trees.count) |k| {
                const l = self.streams.getPtr(windows[k].stream) orelse return error.BadTreeFrame;
                if (l.slot != self.pending_trees.rounds[k].slot) return error.BadTreeFrame;
                lens[k] = paths[k].len;
            }
            try self.commitTrees(lens[0..self.pending_trees.count]);
        }
    }

    const AdaptiveChoice = struct {
        arm: tree_spec.Arm,
        measure: bool,
        single_step: bool,
    };

    fn adaptiveChoice(self: *const Lanes, n: usize, requests: []const be.DraftRequest) ?AdaptiveChoice {
        if (n == 0 or n > self.policies.len or n > requests.len) return null;
        const decode = requests[0].rows != null;
        const measure = decode and n == self.streams.count() and n == requests.len;
        const bucket = &self.policies[n - 1];
        const arm = if (measure) bucket.choose() else bucket.activeArm();
        // Engine.started publishes the requested depth directly. Only
        // askDrafts calls suffixFn to publish a shorter linear chain.
        return .{ .arm = arm, .measure = measure, .single_step = decode and arm == .linear };
    }

    fn hedgeRows(requests: []const be.DraftRequest, rows: []draft.ProposalRow, hedge_w: f32) usize {
        var i: usize = 0;
        var active: usize = 0;
        for (requests) |r| {
            if (r.depth == 0) continue;
            rows[i] = draft.ProposalRow.forHedge(r.stream.sampling, r.position - 1, hedge_w);
            if (rows[i].temperature > 0) active += 1;
            i += 1;
        }
        return active;
    }

    // Both ranks must choose the same policy for the whole pooled pass.
    // Reset every key on a mixed cohort, including any already staged.
    fn keyedRows(self: *const Lanes, requests: []const be.DraftRequest, asked: []const *Lane, tokens: []const i64, rows: []draft.ProposalRow) bool {
        var i: usize = 0;
        for (requests) |r| {
            if (r.depth == 0) continue;
            const first: ?u32 = if (r.rows == null) @intCast(tokens[i]) else null;
            if (asked[i].loop_params.depth != 2 or !self.needsLoop(asked[i], r.stream, first)) break;
            rows[i] = draft.ProposalRow.keyed(r.stream.sampling, r.position - 1) orelse break;
            i += 1;
        }
        if (i == rows.len) return true;
        @memset(rows, .{});
        return false;
    }

    const DraftLoops = struct {
        homogeneous: bool = true,
        max_depth: u8 = 1,

        fn fits(d: DraftLoops, cfg: tree_spec.Config) bool {
            return d.homogeneous and d.max_depth <= cfg.maxLoop();
        }

        fn tag(d: DraftLoops, cfg: tree_spec.Config) u16 {
            if (cfg.t3 != null and d.max_depth == 3) return tree_spec.t3_tag;
            return if (d.max_depth >= 2) tree_spec.t2_tag else 0;
        }
    };

    fn draftLoops(self: *const Lanes, requests: []const be.DraftRequest, asked: []const *Lane, tokens: []const i64) DraftLoops {
        var batch: LoopBatch = .{};
        var i: usize = 0;
        for (requests) |r| {
            if (r.depth == 0) continue;
            const opening: ?u32 = if (r.rows == null) @intCast(tokens[i]) else null;
            batch.add(self, i, asked[i], r.stream, opening);
            i += 1;
        }
        var result: DraftLoops = .{};
        const first = batch.effective(0, asked[0].loop_params);
        for (asked, 0..) |l, k| {
            const params = batch.effective(k, l.loop_params);
            if (!std.meta.eql(params, first)) result.homogeneous = false;
            result.max_depth = @max(result.max_depth, params.depth);
        }
        return result;
    }

    /// One drafter pass for every stream asked: its pending token at its new length, `depth` drafts held.
    fn draftFn(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        const self = of(ptr);
        const m = self.m;
        const gpa = self.gpa;
        if (m.dr == null) return error.NoDraftHead;
        const block = m.dr.?.n;
        if (self.trial) |t| {
            t.retire(self, requests);
            self.trial = null;
        }
        var samplers: [max_streams]?lanes.Sampling = undefined;
        var tokens: [max_streams]i64 = undefined;
        var q0: [max_streams]i64 = undefined;
        var slots: [max_streams]i64 = undefined;
        var depths: [max_streams]usize = undefined;
        var asked: [max_streams]*Lane = undefined;
        var all_sampled = true;
        var n: usize = 0;
        var steps: usize = 0;
        const pending_n = self.pending_trees.count;
        var commit_lens: [tree_spec.max_tree_streams]usize = @splat(0);
        for (0..pending_n) |k| {
            commit_lens[k] = self.tree_paths[k].len;
            const pslot = self.pending_trees.rounds[k].slot;
            for (requests) |r| {
                const l = self.streams.getPtr(r.stream) orelse continue;
                if (l.slot == pslot) {
                    if (r.rows) |rows| commit_lens[k] = rows.len;
                    break;
                }
            }
        }
        for (requests) |r| {
            if (r.lanes != null or r.early) return error.TreesNotBuilt;
            const l = self.streams.getPtr(r.stream) orelse return error.UnknownStream;
            l.tree_ready = false;
            l.adaptive_arm = null;
            l.nheld = 0;
            l.suffix_count = 0;
            if (r.depth == 0) continue;
            if (n == max_streams) return error.TooManyStreams;
            if (r.position != r.stream.cache_len + 1) return error.PositionMismatch;
            const token: u32 = if (r.rows == null) self.value(r.first orelse return error.NoFirstToken) else (if (r.follow.len > 0) r.follow[r.follow.len - 1] else return error.NoFollowToken);
            tokens[n] = token;
            q0[n] = @intCast(r.position - 1);
            slots[n] = @intCast(l.slot);
            depths[n] = @min(r.depth, block);
            asked[n] = l;
            if (m.proposal.active()) samplers[n] = r.stream.sampling;
            if (!streamSampled(r.stream)) all_sampled = false;
            steps = @max(steps, depths[n]);
            n += 1;
        }
        if (n == 0) {
            if (pending_n > 0) try self.commitTrees(commit_lens[0..pending_n]);
            return;
        }
        const chain_only = for (requests) |r| {
            if (r.stream.needsFullLogits()) break true;
        } else false;
        const loops = if (!chain_only and tree_spec.eligible(m.tree_config, self.streams.count(), n, false, all_sampled) and
            self.capture == null and (m.tree_config.?.mvt_delta == 0 or steps <= tree_spec.max_depth))
            self.draftLoops(requests, asked[0..n], tokens[0..n])
        else
            null;
        const eligible = if (loops) |d| d.fits(m.tree_config.?) else false;
        const choice = if (eligible and m.tree_config.?.adaptive) self.adaptiveChoice(n, requests) else null;
        const arm: tree_spec.Arm = if (choice) |c| c.arm else if (eligible) .pooled else .linear;
        var probe_price: u32 = 0;
        var tree_pass = arm != .linear;
        if (self.r63b) for (requests) |r| {
            if (r.depth == 0) continue;
            if (r.stream.sampling == null or r.stream.sampling.?.r63b != 2) tree_pass = false;
        };
        if (choice != null and choice.?.single_step) {
            steps = 1;
            @memset(depths[0..n], 1);
        }
        if (m.proposal.active()) for (samplers[0..n], q0[0..n], m.dr.?.sampling_rows[0..n]) |sm, q, *dst| {
            dst.* = draft.ProposalRow.forPass(sm, @intCast(q), m.proposal.scale, tree_pass);
        };
        const t0 = m.now();
        if (tree_pass) {
            const cfg = if (arm == .uniform) m.tree_config.?.forFrame(0) else m.tree_config.?;
            const budget = cfg.streamBudget(if (cfg.mvt_delta != 0) n else @max(self.streams.count(), n));
            var limits: u16 = 0;
            if (cfg.mvt_delta != 0) for (depths[0..n], 0..) |d, i| {
                limits |= @as(u16, @intCast(d)) << @intCast(4 * i);
            };
            if (cfg.keyed) {
                if (self.keyedRows(requests, asked[0..n], tokens[0..n], m.dr.?.sampling_rows[0..n])) {
                    self.keyed_passes[n - 1] += 1;
                    const count = self.keyed_passes[n - 1];
                    if (std.math.isPowerOfTwo(count)) std.log.info("r54_keyed_streams={d} r54_keyed_passes={d}", .{ n, count });
                }
            } else {
                if (cfg.hedge_weight > 0 or cfg.litetree) {
                    const active = hedgeRows(requests, m.dr.?.sampling_rows[0..n], cfg.hedge_weight);
                    if (active > 0) {
                        self.keyed_passes[n - 1] += 1;
                        const count = self.keyed_passes[n - 1];
                        if (std.math.isPowerOfTwo(count)) std.log.info("r66_hedge_streams={d} r66_hedge_active={d} r66_hedge_passes={d} w={d:.2} litetree={}", .{ n, active, count, cfg.hedge_weight, cfg.litetree });
                    }
                }
                if (cfg.mvt_delta != 0 and cfg.prices != null) limits |= loops.?.tag(cfg);
            }
            if (self.r63b) probe_price = cfg.priceFor(limits).packedWord();
            if (pending_n > 0) {
                var cpaths: [tree_spec.max_tree_streams][]const u8 = undefined;
                for (0..pending_n) |k| {
                    if (commit_lens[k] == 0 or commit_lens[k] > self.tree_paths[k].len) return error.BadVerifyPath;
                    cpaths[k] = self.tree_paths[k].rows[0..commit_lens[k]];
                }
                if (try self.begin(.tree_commit_pass)) {
                    if (cfg.usesKeys() or m.proposal.active()) try writeProposalRows(&self.wire, gpa, m.dr.?.sampling_rows[0..n]);
                    try writeTreeCommit(&self.wire, gpa, cpaths[0..pending_n]);
                    try writeTreePass(&self.wire, gpa, budget, steps, limits, tokens[0..n], q0[0..n], slots[0..n]);
                    try self.flush();
                }
                try self.commitTreesLocal(commit_lens[0..pending_n]);
            } else if (try self.begin(.tree_pass)) {
                if (cfg.usesKeys() or m.proposal.active()) try writeProposalRows(&self.wire, gpa, m.dr.?.sampling_rows[0..n]);
                try writeTreePass(&self.wire, gpa, budget, steps, limits, tokens[0..n], q0[0..n], slots[0..n]);
                try self.flush();
            }
            try m.passTrees(tokens[0..n], q0[0..n], slots[0..n], steps, budget, limits);
        } else {
            if (pending_n > 0) try self.commitTrees(commit_lens[0..pending_n]);
            if (try self.begin(.pass)) {
                if (m.proposal.active()) try writeProposalRows(&self.wire, gpa, m.dr.?.sampling_rows[0..n]);
                try self.wire.int(gpa, u32, @intCast(n));
                try self.wire.int(gpa, u32, @intCast(steps));
                for (0..n) |i| {
                    try self.wire.int(gpa, i64, tokens[i]);
                    try self.wire.int(gpa, i64, q0[i]);
                    try self.wire.int(gpa, i64, slots[i]);
                }
                try self.flush();
            }
            try m.pass(tokens[0..n], q0[0..n], slots[0..n], steps);
            if (self.capture) |c| try c.stage(m, self.step - 1, slots[0..n], q0[0..n], tokens[0..n]);
        }
        if (self.r63b) std.log.info("r63b pass {d} {d} {d} {d} {d}", .{ asked[0].loop_params.depth, n, @intFromBool(tree_pass), m.now() - t0, probe_price });
        if (choice != null and choice.?.measure) {
            var t: Trial = .{ .arm = arm, .n = n, .pass_ns = m.now() - t0 };
            for (0..n) |i| {
                t.slots[i] = @intCast(slots[i]);
                t.starts[i] = @intCast(q0[i]);
            }
            self.trial = t;
        }
        if (self.prof) |*p| {
            p.pass += m.now() - t0;
            p.passes += 1;
            p.pass_streams += n;
        }
        const d = &m.dr.?;
        for (asked[0..n], depths[0..n], 0..) |l, k, i| {
            for (0..k) |j| {
                l.held[j] = @intCast(d.drafts[i][j]);
                l.confs[j] = d.confs[i][j];
            }
            l.nheld = k;
            l.tree_ready = tree_pass;
            l.adaptive_arm = if (choice) |c| c.arm else null;
        }
    }

    // Called during allocation, before roundWins copies the held prefix to
    // the local verify and the follower frame. No draft can bypass a draw.
    fn applyGrammarDraftPolicy(s: *lanes.Stream, held: []const u32, out: []f64) void {
        const control = s.logit_control.?;
        var cursor = lp.Cursor.fromSession(control);
        const base_len = s.emitted().len;
        var think_open = s.think_open;
        for (held, 0..) |cand, j| {
            const n = base_len + j + 1;
            if (n >= s.max_new or s.isEos(cand) or hitsThinkCut(s, think_open, n, cand) or !control.advanceCursor(&cursor, cand)) {
                @memset(out[j..], 0);
                break;
            }
            if (@as(i64, cand) == s.think_end) think_open = false;
        }
    }

    /// The chance that each held draft lands with every earlier one, as the round loop's allocation reads it: the
    /// running product of the confidences' sigmoids (multi.py's conf rule: a sigmoid is the draft's survival once
    /// the earlier drafts survived, and the prefix survivals' sum is the expected kept drafts; draft.chooseK).
    fn probabilitiesFn(ptr: *anyopaque, s: *lanes.Stream, out: []f64) anyerror!bool {
        const self = of(ptr);
        const l = self.streams.getPtr(s) orelse return false;
        if (out.len > l.nheld + l.suffix_count) return false;
        if (self.r63b) if (s.sampling) |sm| {
            if (sm.r63b >= 20 and sm.r63b <= 25) {
                for (out, 0..) |*o, j| o.* = if (j < sm.r63b - 20) 1.0 else 0.0;
                return true;
            }
        };
        if (self.fix_k) |k| {
            for (out, 0..) |*o, j| o.* = if (j < k) 1.0 else 0.0;
            return true;
        }
        const head = @min(out.len, l.nheld);
        if (l.tree_ready and l.suffix_count == 0 and tree_spec.eligible(self.m.tree_config, self.streams.count(), 1, false, streamSampled(s)) and self.capture == null) {
            const reachable: usize = if (self.m.tree_config.?.mvt_delta != 0 and l.adaptive_arm != .uniform)
                if (self.m.proposals[l.slot]) |*t| std.mem.max(u8, t.depths[0..t.len]) else return false
            else
                head;
            for (out[0..head], 0..) |*o, j| o.* = if (j < reachable) 1.0 else 0.0;
        } else if (self.split_cal) |*cal| {
            const bucket = &cal.buckets[@intFromBool(streamSampled(s))];
            var p: f64 = 1;
            for (out[0..head], 0..) |*o, j| {
                p *= bucket.chance(j, l.confs[j]);
                o.* = p;
            }
        } else {
            survivals(l.confs[0..head], out[0..head]);
        }
        if (s.isConstrained() and s.grammar_spec and s.grammar_spec_prune) {
            applyGrammarDraftPolicy(s, l.held[0..head], out[0..head]);
        }
        // The planner's copy prior for each historical successor, conditional
        // on the whole preceding chain landing. Preserve the actual head odds.
        var survival: f64 = if (head == 0) 1 else out[head - 1];
        for (out[head..]) |*p| {
            survival *= 0.94;
            p.* = survival;
        }
        return true;
    }

    // The core's host-drafts hook can return a linear chain. It allocates,
    // samples and accounts for these proposals exactly like an ordinary window.
    fn suffixFn(ptr: *anyopaque, s: *lanes.Stream, gpa: std.mem.Allocator) anyerror!?lanes.stream.Held {
        const self = of(ptr);
        if (s.finished or s.force.items.len != 0 or s.pending == null) return null;
        if (s.isConstrained()) return null;
        const l = self.streams.getPtr(s) orelse return error.UnknownStream;
        if (l.adaptive_arm == .linear) return .{ .count = 1 };
        const trunk = l.held[0..l.nheld];
        const context = s.context.items;
        if (context.len == 0 or context[context.len - 1] != s.pending.?) return null;
        const tail = self.suffix_fill.tail(context, trunk, @intCast(@max(0, s.draftRoom())));
        if (tail.len == 0) return null;
        const tokens = try std.mem.concat(gpa, u32, &.{ trunk, tail });
        l.suffix_count = tail.len;
        if (tokens.len >= window_rows and s.proposer != null) {
            l.deferred_copy = s.proposer;
            s.proposer = null;
        }
        return .{ .tokens = tokens, .count = @intCast(tokens.len) };
    }

    /// Whether a kept state still restores for a prompt of `len` tokens: live, not stale, on the grid before the
    /// prompt's replay (the rows before it ran the encoder layers alone, as a fresh pass of this prompt runs them).
    fn usable(self: *const Lanes, sn: *const Snap, len: usize, prefix_tag: u64) bool {
        if (std.mem.indexOfScalar(*Snap, self.snaps.items, @constCast(sn)) == null) return false;
        if (sn.prefix_tag != prefix_tag) return false;
        if (self.kv) |k| if (k.planner.keptIndex(sn.id) == null) return false; // (TF_DS_KV_SHARD: its rows the planner holds)
        const aligned = if (sn.decoded) sn.at % 2 == 0 else sn.at % self.m.cache_grid == 0;
        return !sn.stale and !sn.loading and sn.at > 0 and sn.at < len and aligned and sn.at <= len -| self.m.loop_replay.tail(self.m.cfg.window, prefix_tag != 0);
    }

    /// The first extent that fits around live streams and kept states. Evict oldest first, protecting the
    /// source, loading destinations and states pinned by live streams. When a live stream holds `source`, wait up to
    /// held_wait_ns for that stream to end (error.ContextFull: the host tries it again; it then resumes in place) if
    /// the copy needs another state's room or would leave none for another request of its size: a copy that fills the
    /// pool makes the next prompt evict a kept state (the 5 x 500K check with the duplicate admitted fourth). Kept
    /// states hold their stream's whole extent back while a placement still fits so (placeSoft): its tail stays free
    /// for the resume in place, which then stales nothing.
    fn placeKept(self: *Lanes, live: []const [2]usize, size: usize, source: ?*Snap) !usize {
        const gpa = self.gpa;
        var kept: std.ArrayList([3]usize) = .empty;
        defer kept.deinit(gpa);
        var rows: std.ArrayList([2]usize) = .empty;
        defer rows.deinit(gpa);
        const held = if (source) |sn| !sn.stale and clashes(live, sn.base, sn.base + sn.at) else false;
        const in_place_ok = if (source) |sn| !sn.stale and self.canResumeInPlace(live, sn, size) else false;
        while (true) {
            if (in_place_ok and !self.keptOver(source.?.base + source.?.at, source.?.base + size, source.?)) return source.?.base;
            var small: Sweep.Small = undefined;
            var sweep: Sweep = undefined;
            const got = if (self.fast_place) blk: {
                sweep = self.sortedPlacement(&small, live, null);
                break :blk sweep.soft(size, self.m.pool_cap, self.m.cache_grid);
            } else blk: {
                kept.clearRetainingCapacity();
                rows.clearRetainingCapacity();
                try rows.appendSlice(gpa, live);
                for (self.snaps.items) |sn| if (!sn.stale) {
                    try kept.append(gpa, .{ sn.base, sn.at, sn.end });
                    try rows.append(gpa, .{ sn.base, sn.base + sn.at });
                };
                break :blk try placeSoftScan(gpa, live, kept.items, size, self.m.pool_cap, self.m.cache_grid);
            };
            if (held and self.patient(source.?)) {
                const b = got orelse return error.ContextFull;
                if (self.fast_place) {
                    sweep.hard(b, b + size);
                    sweep.sort();
                    return if (sweep.fit(size, self.m.pool_cap, self.m.cache_grid, .rows, 0) != null) b else error.ContextFull;
                }
                return if (try roomAfter(gpa, rows.items, b, size, self.m.pool_cap, self.m.cache_grid)) b else error.ContextFull;
            }
            if (got) |b| return b;
            const victim = for (self.snaps.items) |sn| {
                if (!sn.stale and !sn.loading and sn != source and !clashes(live, sn.base, sn.base + sn.at)) break sn;
            } else null;
            if (victim) |sn| {
                noteStale(sn, "a placement needed its room (oldest first)");
                if (self.spill) |t| t.guardSnap(sn.id, 0);
                sn.stale = true;
                continue;
            }
            if (in_place_ok) return source.?.base;
            if (source) |sn| {
                if (!sn.stale and !held and self.kv == null) {
                    if (try self.placeOverSource(live, size, sn)) |b| return b;
                }
            }
            return error.ContextFull;
        }
    }

    fn loadingOver(self: *const Lanes, lo: usize, hi: usize) bool {
        for (self.snaps.items) |sn| if (!sn.stale and sn.loading and sn.base < hi and lo < sn.base + sn.at) return true;
        return false;
    }

    fn canResumeInPlace(self: *const Lanes, live: []const [2]usize, sn: *const Snap, size: usize) bool {
        return sn.base + size <= self.m.pool_cap and !clashes(live, sn.base, sn.base + size) and
            !self.loadingOver(sn.base + sn.at, sn.base + size);
    }

    fn placeOverSource(self: *Lanes, live: []const [2]usize, size: usize, source: *const Snap) !?usize {
        if (self.fast_place) {
            var small: Sweep.Small = undefined;
            return self.sortedPlacement(&small, live, source).fit(size, self.m.pool_cap, self.m.cache_grid, .rows, 0);
        }
        var obs: std.ArrayList([2]usize) = .empty;
        defer obs.deinit(self.gpa);
        try obs.appendSlice(self.gpa, live);
        for (self.snaps.items) |sn| {
            if (!sn.stale and sn != source) try obs.append(self.gpa, .{ sn.base, sn.base + sn.at });
        }
        return place(obs.items, size, self.m.pool_cap, self.m.cache_grid);
    }

    /// Whether a kept state other than `except` and its shorter siblings has rows in [lo, hi); a longer one may be another conversation's.
    fn keptOver(self: *const Lanes, lo: usize, hi: usize, except: *const Snap) bool {
        for (self.snaps.items) |sn| if (sn != except and !sn.stale and (sn.base != except.base or sn.at > except.at) and sn.base < hi and lo < sn.base + sn.at) return true;
        return false;
    }

    /// Whether a request still waits for the live stream that holds `sn` (held_wait_ns from its first wait).
    fn patient(self: *const Lanes, sn: *Snap) bool {
        const t = self.m.now();
        if (sn.wanted == 0) sn.wanted = t;
        return t - sn.wanted < held_wait_ns;
    }

    /// Kept states with rows in [lo, hi) go stale (a stream writes there), `except` aside.
    fn staleOver(self: *Lanes, lo: usize, hi: usize, except: ?*Snap) void {
        self.staleOverExcept(lo, hi, except, null);
    }

    fn staleOverExcept(self: *Lanes, lo: usize, hi: usize, except: ?*Snap, own: ?OwnSnaps) void {
        for (self.snaps.items) |sn| if (sn != except and sn.base < hi and lo < sn.base + sn.at) {
            if (own) |o| if (o.contains(sn)) continue;
            if (!sn.stale) {
                noteStale(sn, "a stream writes over its rows");
                if (self.spill) |t| t.guardSnap(sn.id, @intCast(@max(lo, sn.base) - sn.base));
            }
            sn.stale = true;
        };
    }

    /// The prompt cache's Snapshots.usable: a stale, loading or ineligible state is passed over
    /// before lengths are compared, so it never shadows a usable state or a durable point.
    pub fn usableFn(ptr: *anyopaque, saved: *anyopaque, len: u32, prefix_tag: u64) bool {
        return of(ptr).usable(@ptrCast(@alignCast(saved)), len, prefix_tag);
    }

    /// The prompt cache's Snapshots functions (native.zig hands them to the CUDA host).
    pub fn snapBytesFn(ptr: *anyopaque, at: u32) u64 {
        _ = at;
        return of(ptr).m.snapBytes();
    }

    /// fillOpen restores snapCopy's rings and starts at A, not A-W. The first
    /// encoder query needs [A-W+1,A) (prompt.attention). All passes write
    /// p % (W+S), S = eng.swa_extra. Even [A-W,A) and [A,A+S) are disjoint
    /// modulo W+S. Bound the *physical* end (including rejects and padding),
    /// not just cache_len. Tree commit writes only q0+j on the accepted path.
    ///
    /// Raw KV/score use p % 64 per TOKEN (round.setGlue, tf_tree_commit).
    /// Overrun d overwrites [A-64,A-64+d), but at even A no pair is open:
    /// compressed groups [0,A/2) are final, and prompt.kvSourceUpdate forms
    /// all new pairs from the new chunk alone. The >= W suffix rewrites raw
    /// rows and rebuilds drafter taps (Model.fillChunkImpl). Decoder replay
    /// starts at len-tail >= A, never reconstructing the old encoder history.
    fn checkDecode(self: *Lanes, l: *const Lane, s: *const lanes.Stream, at: u32) !void {
        if (l.mixed_depth) return error.LoopParamsMismatch;
        if (at % 2 != 0 or at > s.cache_len or s.cache_len > s.context.items.len or
            (self.kv != null and at % model.chunk_rows != 0)) return error.NotAChunkEnd;
        if (self.pending_trees.count != 0) return error.UncommittedTree;
        const seq = self.seqs[l.slot].items;
        if (seq.len < s.cache_len or seq.len - at > self.m.eng.swa_extra) return error.BadVerifyPath;
        for (seq[s.prompt_len..at], s.context.items[s.prompt_len..at]) |id, accepted| {
            if (id < 0 or id != accepted) return error.BadVerifyPath;
        }
    }

    /// Both saves use the same stream-ordered copy and rank-1 snap_save frame.
    pub fn snapSaveFn(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!*anyopaque {
        const self = of(ptr);
        const s: *const lanes.Stream = @ptrCast(@alignCast(owner orelse return error.NoStream));
        const l = self.streams.getPtr(s) orelse return error.UnknownStream;
        const prefix_tag = lanes.stream.loopPrefixTag(l.loop_params);
        if (prefix_tag != s.loop_params.prefixTag()) return error.LoopParamsMismatch;
        const decoded = self.decode_cache_commit and at > s.prompt_len;
        if (decoded) {
            try self.checkDecode(l, s, at);
        } else {
            const fill = self.fill orelse return error.NotAChunkEnd;
            if (fill.s != s or fill.start != at or at == 0 or at % fill.grid != 0 or at > fill.replay) return error.NotAChunkEnd;
        }
        const sn = try self.gpa.create(Snap);
        errdefer self.gpa.destroy(sn);
        sn.* = .{ .id = self.next_snap, .prefix_tag = prefix_tag, .at = at, .base = l.base, .end = l.end, .part = l.part, .buf = try cuda.DeviceBuffer.alloc(self.m.ctx.d, self.m.snapBytes()), .slot = @intCast(l.slot) };
        sn.decoded = decoded;
        errdefer sn.buf.free();
        try self.reservePlacement();
        try self.snaps.ensureUnusedCapacity(self.gpa, 1);
        self.next_snap += 1;
        try self.m.snapCopy(l.slot, sn.buf.ptr, true);
        if (try self.begin(.snap_save)) {
            try self.wire.int(self.gpa, u64, sn.id);
            try self.wire.int(self.gpa, u32, @intCast(l.slot));
            try self.flush();
        }
        self.snaps.appendAssumeCapacity(sn);
        // TF_DS_KV_SHARD: the planner keeps it too (its rows held in its part); a refused keep leaves the state unusable
        // (usable asks the planner), never one whose rows a placement may take
        if (self.kv) |k| k.keep(sn.id, l.id, at) catch |err| std.log.err("dsv41: the parts' planner did not keep a prompt state: {s}", .{@errorName(err)});
        // (the spill tier's keep follows: spillInfo gives it the planner's part salt, saltOf, for its block lineage;
        // its write's pending flag reaches the planner before each plan, kvPending)
        return sn;
    }

    pub fn snapRestoreFn(_: *anyopaque, _: ?*anyopaque, _: *anyopaque) anyerror!void {
        return error.BackendRestores; // the prompt pass restores, before its first chunk
    }

    pub fn snapDropFn(ptr: *anyopaque, saved: *anyopaque) void {
        const self = of(ptr);
        const sn: *Snap = @ptrCast(@alignCast(saved));
        const i = std.mem.indexOfScalar(*Snap, self.snaps.items, sn) orelse return;
        _ = self.snaps.orderedRemove(i);
        if (self.spill) |t| t.dropSnap(sn.id); // (rule b: a pending small-state capture of its buffer done first)
        if (self.begin(.snap_drop) catch false) {
            self.wire.int(self.gpa, u64, sn.id) catch {};
            self.flush() catch |err| std.log.err("dsv41: rank 1 kept a dropped prompt state: {s}", .{@errorName(err)});
        }
        // TF_DS_KV_SHARD: the planner's record goes too (deferred while a copy or carry still reads its rows)
        if (self.kv) |k| k.drop(sn.id) catch |err| std.log.err("dsv41: the parts' planner kept a dropped prompt state: {s}", .{@errorName(err)});
        sn.buf.free();
        self.gpa.destroy(sn);
    }

    // -- the spill tier's family and wire (spill_tier.Family, spill_tier.Wire) ---------------------------------------

    pub fn spillFamily(self: *Lanes) spill_tier.Family {
        return .{ .ptr = self, .reserve = spillReserve, .install = spillInstall, .discard = spillDiscard, .info = spillInfo };
    }

    pub fn spillWire(self: *Lanes) spill_tier.Wire {
        return .{ .ctx = self, .frame = spillFrame, .links = self.m.followers() };
    }

    /// A restore's destination: an extent placed like a stream's (kept states give their room oldest first, guarded),
    /// a fresh Snap holding it back (loading: not usable until every rank installed it) and its buffer. `room`: the
    /// waiting prompt's length; when an extent of it and a growth margin fits without taking any kept state's room,
    /// the Snap's extent (`end`) holds that much, so the resume runs in place (no copyExtent of the restored rows).
    fn spillReserve(ptr: *anyopaque, at: usize, room: usize, part: ?u8) anyerror!spill_tier.Dest {
        const self = of(ptr);
        if (self.kv) |k| return self.spillReserveParts(k, at, room, part orelse return error.SpillNoPart);
        var taken: [max_streams][2]usize = undefined;
        var nt: usize = 0;
        var it = self.streams.valueIterator();
        while (it.next()) |l| {
            taken[nt] = .{ l.base, l.end };
            nt += 1;
        }
        const want = @min(std.mem.alignForward(usize, @max(room, at) + growth_rows, self.m.cache_grid), self.m.pool_cap);
        const roomy = if (want > at) try self.placeFree(taken[0..nt], want) else null;
        const base = roomy orelse try self.placeKept(taken[0..nt], at, null);
        self.staleOver(base, base + at, null);
        const sn = try self.gpa.create(Snap);
        errdefer self.gpa.destroy(sn);
        sn.* = .{ .id = self.next_snap, .at = at, .base = base, .end = base + (if (roomy != null) want else at), .buf = try cuda.DeviceBuffer.alloc(self.m.ctx.d, self.m.snapBytes()), .loading = true };
        errdefer sn.buf.free();
        try self.reservePlacement();
        try self.snaps.append(self.gpa, sn);
        self.next_snap += 1;
        return .{ .saved = sn, .id = sn.id, .base = base, .buf = sn.buf.ptr };
    }

    /// TF_DS_KV_SHARD: the destination is a planner hold in the point's recorded part (its owner holds the codes
    /// there: Kv.restore over planRestore, on every rank alike), the waiting prompt's room with a growth margin when
    /// that stales nobody, else the point's rows; the hold becomes a kept state at install (restoredOp) or goes at
    /// discard (unholdOp).
    fn spillReserveParts(self: *Lanes, k: *kv_lanes.Kv, at: usize, room: usize, part: u8) !spill_tier.Dest {
        self.kvPending();
        const want = std.mem.alignForward(usize, @max(room, at) + growth_rows, parts.chunk_rows);
        const id = self.next_snap;
        const r = try k.restore(id, want, at, part);
        errdefer k.unhold(id) catch |err| std.log.warn("dsv41: a refused restore kept its part's hold: {s}", .{@errorName(err)});
        // (its generation: rank_wire Reserve.generation, each follower checks its own planner's hold against it)
        const gen = for (k.planner.holds.items) |x| {
            if (x.why == .restore and x.id == id) break x.gen;
        } else return error.UnknownHold;
        const sn = try self.gpa.create(Snap);
        errdefer self.gpa.destroy(sn);
        sn.* = .{ .id = id, .at = at, .base = r.base, .end = r.base + r.size, .part = part, .buf = try cuda.DeviceBuffer.alloc(self.m.ctx.d, self.m.snapBytes()), .loading = true };
        errdefer sn.buf.free();
        try self.snaps.append(self.gpa, sn);
        self.next_snap += 1;
        return .{ .saved = sn, .id = sn.id, .base = sn.base, .buf = sn.buf.ptr, .gen = gen, .size = r.size };
    }

    /// An extent of `size` around the live streams and the kept states' rows (placeSoft's rules: their held extents
    /// first), staling nobody: null when none.
    fn placeFree(self: *Lanes, live: []const [2]usize, size: usize) !?usize {
        if (self.fast_place) {
            var small: Sweep.Small = undefined;
            return self.sortedPlacement(&small, live, null).soft(size, self.m.pool_cap, self.m.cache_grid);
        }
        var kept: std.ArrayList([3]usize) = .empty;
        defer kept.deinit(self.gpa);
        for (self.snaps.items) |sn| if (!sn.stale) try kept.append(self.gpa, .{ sn.base, sn.at, sn.end });
        return placeSoft(self.gpa, live, kept.items, size, self.m.pool_cap, self.m.cache_grid);
    }

    fn spillInstall(ptr: *anyopaque, saved: *anyopaque, prefix_tag: u64) void {
        const self = of(ptr);
        const sn: *Snap = @ptrCast(@alignCast(saved));
        sn.prefix_tag = prefix_tag;
        sn.loading = false;
        sn.restored = true;
        // TF_DS_KV_SHARD: the hold a kept state of the planner too (every rank's at this op); refused, its hold goes
        // and the Snap is stale (no room of its own in placement, never usable; the prompt cache drops it later, and
        // Kv.drop ignores an id the planner never kept)
        if (self.kv) |k| k.restored(sn.id, sn.id, sn.at) catch |err| {
            std.log.err("dsv41: the parts' planner did not keep a restored prompt state: {s}", .{@errorName(err)});
            k.unhold(sn.id) catch {};
            sn.stale = true;
        };
    }

    /// A restore that did not commit: its Snap goes (the followers drop theirs with the abort, no snap_drop).
    fn spillDiscard(ptr: *anyopaque, saved: *anyopaque) void {
        const self = of(ptr);
        const sn: *Snap = @ptrCast(@alignCast(saved));
        if (self.kv) |k| k.unhold(sn.id) catch |err| std.log.warn("dsv41: a discarded restore kept its part's hold: {s}", .{@errorName(err)});
        if (std.mem.indexOfScalar(*Snap, self.snaps.items, sn)) |i| _ = self.snaps.orderedRemove(i);
        sn.buf.free();
        self.gpa.destroy(sn);
    }

    fn spillInfo(ptr: *anyopaque, saved: *anyopaque) spill_tier.SnapInfo {
        const self = of(ptr);
        const sn: *Snap = @ptrCast(@alignCast(saved));
        // TF_DS_KV_SHARD: the part its rows lie in now, as the planner holds it (its block lineage's salt)
        const part: ?u8 = if (self.kv) |k| k.planner.saltOf(sn.id) else null;
        return .{ .prefix_tag = sn.prefix_tag, .id = sn.id, .base = sn.base, .at = sn.at, .buf = sn.buf.ptr, .slot = sn.slot, .part = part };
    }

    /// A spill frame (Kind rank_wire) to every follower, in the ordered stream.
    pub fn spillFrame(ctx: *anyopaque, kind: u8, sub: []const u8) anyerror!void {
        const self = of(ctx);
        const k: Kind = switch (kind) {
            10 => .rank_wire,
            else => return error.BadFrame,
        };
        if (try self.begin(k)) {
            try self.wire.buf.appendSlice(self.gpa, sub);
            try self.flush();
        }
    }

    fn releaseFn(ptr: *anyopaque, s: *lanes.Stream) void {
        const self = of(ptr);
        // Engine.step releases finished streams before returning to the fence.
        // Keep the slot and the planner's live extent until the last cut is saved.
        if (self.decode_cache_commit and s.reuse.hook != null and s.cache_len > s.prompt_len and
            (s.reason == .stop or s.reason == .length))
        {
            self.finished[self.nfinished] = s;
            self.nfinished += 1;
            return;
        }
        self.release(s);
    }

    pub fn endDecodeFn(ptr: *anyopaque) void {
        const self = of(ptr);
        for (self.finished[0..self.nfinished]) |s| self.release(s);
        self.nfinished = 0;
    }

    fn release(self: *Lanes, s: *lanes.Stream) void {
        if (self.capture) |c| if (c.owner == s) {
            c.confirm(self.m) catch |err| std.log.err("rank 0 capture write failed at stream release: {s}", .{@errorName(err)});
        };
        if (self.fill) |f| if (f.s == s) {
            self.m.joinAhead();
            self.m.fill_seq = &.{};
            self.fill = null;
        };
        if (self.paused) |f| if (f.s == s) {
            self.paused = null;
        };
        const kv = self.streams.fetchRemove(s) orelse {
            if (self.kv) |k| k.forgetKey(@intFromPtr(s)); // (a request that never placed: its refusal record goes)
            return;
        };
        self.trial = null;
        var touches_pending = false;
        for (0..self.pending_trees.count) |k| {
            if (self.pending_trees.rounds[k].slot == kv.value.slot) {
                touches_pending = true;
                break;
            }
        }
        if (touches_pending) {
            self.commitPendingDefaults() catch {
                for (0..self.pending_trees.count) |k| self.m.clearTreeSlot(self.pending_trees.rounds[k].slot);
                self.pending_trees = .{};
            };
        }
        self.m.clearTreeSlot(kv.value.slot);
        if (kv.value.deferred_copy) |copy| s.proposer = copy;
        self.used[kv.value.slot] = false;
        if (self.kv) |k| k.release(kv.value.id) catch |err| std.log.err("dsv41: the parts' planner kept a released stream: {s}", .{@errorName(err)});
    }
};

fn loopFlag(value: ?[]const u8) bool {
    const v = value orelse return false;
    return std.mem.eql(u8, v, "1") or std.mem.eql(u8, v, "true");
}

fn decodeCacheOn(value: ?[]const u8) bool {
    return std.mem.eql(u8, value orelse "0", "1");
}

/// Prefix survivals: out[j] = the product of sigmoid(conf[i]) for i <= j, in float64 (libm's exp, as chooseK).
pub fn survivals(conf: []const f32, out: []f64) void {
    var surv: f64 = 1.0;
    for (out, conf[0..out.len]) |*o, cf| {
        surv *= 1.0 / (1.0 + exp(-@as(f64, cf)));
        o.* = surv;
    }
}

fn getenv(name: [:0]const u8) ?[]const u8 {
    return std.mem.span(std.c.getenv(name) orelse return null);
}

/// The parts' planner for this model: its agreed pool in one part a rank, and the owner-only bytes a carried token
/// costs (carryBytes over the model's kv sources).
pub fn kvConfig(m: *const Model) parts.Config {
    var buf: [16]shard.Source = undefined;
    return .{ .cap = m.pool_cap, .parts = @intCast(m.world), .carry_bytes = carryBytes(m.kvSources(&buf)) };
}

/// The bytes a carried token costs, rounded up: every source's compressed codes and scales at its ratio (the owner's
/// rows, shard.planeBytes over a whole number of every ratio's blocks, so no ratio's share truncates; the index
/// keys copy on every rank and are not sent). (3/2 + 1) x 288 = 720 at this checkpoint.
pub fn carryBytes(sources: []const shard.Source) usize {
    var owner: [16]shard.Source = undefined; // (Model.kvSources' bound)
    std.debug.assert(sources.len <= owner.len);
    var tokens: usize = 1;
    for (sources, owner[0..sources.len]) |s, *o| {
        o.* = .{ .ratio = s.ratio, .comp_row = s.comp_row, .idx_row = 0 };
        tokens = tokens / std.math.gcd(tokens, s.ratio) * s.ratio;
    }
    const bytes = shard.planeBytes(owner[0..sources.len], tokens, 1, false);
    return (bytes + tokens - 1) / tokens;
}

/// The device side of the planner's ops on this rank (Model.copyExtent, Model.bindTwin).
/// A rank's attention-side counters (Model.kvs' stats) as its kv_shard row has them.
fn shardRank(m: *Model, out: *lanes.kv_parts.Rank) void {
    const x = m.kvs orelse return;
    const st = x.stats;
    out.prompt_fetches = st.prompt_fetches;
    out.prompt_rows = st.prompt_rows;
    out.prompt_picks = st.prompt_picks;
    out.prompt_bytes = st.prompt_bytes;
    out.prompt_syncs = st.prompt_syncs;
    out.fetch_rounds = st.fetch_rounds;
    out.owner_rounds = st.owner_rounds;
    out.copies = st.carries;
    out.copy_bytes = st.carry_bytes;
}

fn readShardRank(ctx: *anyopaque, out: *lanes.kv_parts.Rank) void {
    shardRank(@ptrCast(@alignCast(ctx)), out);
}

fn modelDev(m: *Model) kv_lanes.Dev {
    return .{ .ctx = m, .check = devCheck, .copy = devCopy, .twin = devTwin, .wait = devWait };
}

fn devCheck(ctx: *anyopaque, from: usize, to: usize, rows: usize) anyerror!void {
    const m: *Model = @ptrCast(@alignCast(ctx));
    try m.checkExtent(from, to, rows);
}

/// The transfers enqueued so far done within `timeout_ns`: an event after them polled (a stream synchronize would
/// wait forever for an NCCL half whose peer never enqueued its own).
fn devWait(ctx: *anyopaque, timeout_ns: u64) anyerror!void {
    const m: *Model = @ptrCast(@alignCast(ctx));
    var ev = try cuda.Event.init(m.ctx.d, false);
    defer ev.deinit();
    try ev.record(m.stream);
    const deadline = m.now() +| timeout_ns;
    while (!try ev.done()) {
        if (m.now() > deadline) return error.TransferTimeout;
        std.atomic.spinLoopHint();
    }
}

fn devCopy(ctx: *anyopaque, from: usize, to: usize, rows: usize) anyerror!void {
    const m: *Model = @ptrCast(@alignCast(ctx));
    try m.copyExtent(from, to, rows);
}

fn devTwin(ctx: *anyopaque, base: usize, on: bool, local: ?usize) anyerror!void {
    const m: *Model = @ptrCast(@alignCast(ctx));
    try m.bindTwin(base, on, local);
}

/// A primitive this rank refused: rank 0 runs the same one on the same inputs and refuses it at the same step (its
/// request ends with the error), so the follower reports it and takes the next frame instead of ending.
fn refused(err: anyerror) void {
    std.debug.print("{{\"follow_refused\": \"{s}\"}}\n", .{@errorName(err)});
}

/// A round or a prompt chunk this rank could not finish: refused as above, unless the error means the ranks cannot go on together
/// (round.pair_ending: the ring's order or rows broken, a sized send or the peer's collect pending, the ring or the
/// communicator dead). Then the follower ends with it (rank 0 ends the pair for the same error, native.pair_fatal, or
/// sees this rank's link go down) instead of taking the next frame.
fn roundRefused(err: anyerror) !void {
    refused(err);
    if (round.endsPair(err)) return err;
}

test "a follower ends on an error that parts the ranks, and refuses the rest" {
    try roundRefused(error.NoFreeSlot);
    try roundRefused(error.ReadFailed); // (a raw read error is made EngramRankFault where it is raised)
    try std.testing.expectError(error.EngramRankFault, roundRefused(error.EngramRankFault));
    try std.testing.expectError(error.CommAborted, roundRefused(error.CommAborted));
}

/// A follower's verify times with Model.prof (a profile on ranks 1-3: rounds, issue and wall ns summed).
pub var follow_prof: struct { rounds: u64 = 0, enqueue: u64 = 0, forward: u64 = 0 } = .{};

/// Rank 1 (each of ranks 1-3 on the four-node split): the primitives rank 0 sends, run in order until it says done.
pub fn follow(gpa: std.mem.Allocator, m: *Model) !void {
    return followWith(gpa, m, null);
}

const FollowerSnap = struct { buf: cuda.DeviceBuffer, prefix_tag: u64 };

/// A follower's kept states as its spill side sees them (spill_tier.FollowerFamily).
const FollowKept = struct {
    gpa: std.mem.Allocator,
    m: *Model,
    kept: *std.AutoHashMapUnmanaged(u64, FollowerSnap),
    loading: std.AutoHashMapUnmanaged(u64, cuda.DeviceBuffer) = .empty, // restores' destinations, not yet installed
    seqs: *[max_streams]std.ArrayList(i32),

    fn family(f: *FollowKept) spill_tier.FollowerFamily {
        return .{ .ptr = f, .reserve = reserve, .install = install, .discard = discard, .buf = buf, .ids = ids };
    }

    fn of(p: *anyopaque) *FollowKept {
        return @ptrCast(@alignCast(p));
    }

    fn reserve(p: *anyopaque, id: u64) anyerror!u64 {
        const f = of(p);
        if (f.kept.contains(id) or f.loading.contains(id)) return error.SnapshotExists;
        try f.loading.ensureUnusedCapacity(f.gpa, 1);
        const b = try cuda.DeviceBuffer.alloc(f.m.ctx.d, f.m.snapBytes());
        f.loading.putAssumeCapacity(id, b);
        return b.ptr;
    }

    fn install(p: *anyopaque, id: u64, prefix_tag: u64) anyerror!void {
        const f = of(p);
        const kv = f.loading.fetchRemove(id) orelse return error.UnknownSnapshot;
        f.kept.put(f.gpa, id, .{ .buf = kv.value, .prefix_tag = prefix_tag }) catch |e| {
            var b = kv.value;
            b.free();
            return e;
        };
    }

    fn discard(p: *anyopaque, id: u64) void {
        const f = of(p);
        var kv = f.loading.fetchRemove(id) orelse return;
        kv.value.free();
    }

    fn buf(p: *anyopaque, id: u64) ?spill_tier.TaggedBuffer {
        const sn = of(p).kept.get(id) orelse return null;
        return .{ .ptr = sn.buf.ptr, .prefix_tag = sn.prefix_tag };
    }

    fn ids(p: *anyopaque, slot: u32) []const i32 {
        const f = of(p);
        return if (slot < max_streams) f.seqs[slot].items else &.{};
    }

    fn deinit(f: *FollowKept) void {
        var it = f.loading.valueIterator();
        while (it.next()) |b| b.free();
        f.loading.deinit(f.gpa);
    }
};

/// A follower's one rank_wire Follower (spill-shard round 3): rank 0's Leader (Lanes.rw) sends the spill tier's and
/// the KV parts' commands in one ordered stream, so one Tracker admits every frame here too; the spill methods go to
/// the spill side, shard* to the planner's Follower, each failing closed (error.Unsupported) when that side is off on
/// this rank (the fingerprint's features should have refused the start already). Heap only (rank_wire.Follower is
/// about 40 KiB).
pub const PairFollower = PairFollowerOf(SpillFollower);

/// PairFollower over a spill follower type `SF` (spill_tier.Follower of the Model's device; the tests' byte array).
pub fn PairFollowerOf(comptime SF: type) type {
    return struct {
        const Self = @This();
        wf: rank_wire.Follower,
        spill: ?*SF,
        kv: ?*kv_lanes.Follower,

        /// `fx`: this rank's full fingerprint (native.rankExchange; the spill side's own when it has one).
        pub fn create(gpa: std.mem.Allocator, rank: u16, fx: fingerprint.Exchange, spill: ?*SF, kv: ?*kv_lanes.Follower) !*Self {
            const p = try gpa.create(Self);
            p.* = .{ .wf = rank_wire.Follower.init(rank, fx), .spill = spill, .kv = kv };
            return p;
        }

        /// A lanes Kind.rank_wire frame: decoded, admitted in order, dispatched; an ask answered on `l`.
        pub fn onFrame(p: *Self, l: link.Link, payload: []const u8) !void {
            try rank_wire.serve(&p.wf, l, payload, p);
            if (p.kv) |k| if (k.diverged) return error.ShardDiverged;
        }

        fn sp(p: *Self) !*SF {
            return p.spill orelse error.Unsupported;
        }

        fn kf(p: *Self) !*kv_lanes.Follower {
            return p.kv orelse error.Unsupported;
        }

        const H = rank_wire.Head;

        pub fn agreed(p: *Self, a: fingerprint.Agreement) !void {
            // (its store opens under its own compat on its own thread: every block file scanned, every manifest read;
            // rank 0's awaitFollowers waits for it)
            if (p.spill) |s| s.agreed(a) catch |err| {
                std.log.err("dsv41 spill: rank {d} could not open its store at the ranks' agreement: {s}", .{ p.wf.rank, @errorName(err) });
                return err;
            };
        }
        pub fn has(p: *Self, h: H, m: rank_wire.Has) !rank_wire.HasReply {
            return (try p.sp()).has(h, m);
        }
        /// owner_sharded (a nonzero generation): the destination must be this rank's planner hold for the kept id, at
        /// that base, size and generation (planRestore's, applied from rank 0's plan just before): a restore never lands
        /// outside the part and the rows the planner reserved for it (a mismatch is a diverged pair: this rank ends).
        pub fn reserve(p: *Self, h: H, m: rank_wire.Reserve) !void {
            const s = try p.sp();
            if (m.generation != 0) {
                const k = try p.kf();
                const pl = &(k.planner orelse return error.NotAgreed);
                const hold = for (pl.holds.items) |x| {
                    if (x.why == .restore and x.id == m.kept) break x;
                } else return error.UnknownHold;
                if (hold.gen != m.generation or hold.base != m.base or hold.part != m.part or hold.size != m.size or hold.size < m.at) return error.StaleExtent;
            }
            return s.reserve(h, m);
        }
        pub fn status(p: *Self, h: H, m: rank_wire.RestoreStatus) !rank_wire.RestoreStatusReply {
            return (try p.sp()).status(h, m);
        }
        pub fn keep(p: *Self, h: H, m: rank_wire.Keep) !void {
            return (try p.sp()).keep(h, m);
        }
        pub fn share(p: *Self, h: H, m: rank_wire.Share) !void {
            return (try p.sp()).share(h, m);
        }
        pub fn touch(p: *Self, h: H, m: rank_wire.Touch) !void {
            return (try p.sp()).touch(h, m);
        }
        pub fn forget(p: *Self, h: H, m: rank_wire.Forget) !void {
            return (try p.sp()).forget(h, m);
        }
        pub fn start(p: *Self, h: H, m: rank_wire.Start) !void {
            return (try p.sp()).start(h, m);
        }
        pub fn progress(p: *Self, h: H, m: rank_wire.Progress) !void {
            return (try p.sp()).progress(h, m);
        }
        pub fn validate(p: *Self, h: H, m: rank_wire.Validate) !rank_wire.ValidateReply {
            return (try p.sp()).validate(h, m);
        }
        pub fn commit(p: *Self, h: H, m: rank_wire.Commit) !void {
            return (try p.sp()).commit(h, m);
        }
        pub fn abort(p: *Self, h: H, m: rank_wire.Abort) !void {
            return (try p.sp()).abort(h, m);
        }
        pub fn writeStaged(p: *Self, h: H, m: rank_wire.WriteStaged) !void {
            return (try p.sp()).writeStaged(h, m);
        }
        pub fn writeCancelled(p: *Self, h: H, m: rank_wire.WriteCancelled) !void {
            return (try p.sp()).writeCancelled(h, m);
        }
        /// Each set to its side: `tier` the spill side's counters, `shard` the planner side's (a side this rank does not
        /// run answers its set empty, as each side alone does for the other's).
        pub fn stats(p: *Self, h: H, m: rank_wire.Stats) !rank_wire.StatsReply {
            return switch (m.set) {
                .tier => if (p.spill) |x| x.stats(h, m) else .{ .set = .tier, .n = 0, .values = @splat(0) },
                .shard => if (p.kv) |x| x.stats(h, m) else .{ .set = .shard, .n = 0, .values = @splat(0) },
                .open => if (p.spill) |x| x.stats(h, m) else .{ .set = .open, .n = 0, .values = @splat(0) },
            };
        }
        pub fn shardLayout(p: *Self, h: H, m: rank_wire.ShardLayout) !rank_wire.ShardLayoutReply {
            return (try p.kf()).shardLayout(h, m);
        }
        pub fn shardSet(p: *Self, h: H, m: rank_wire.ShardSet) !void {
            return (try p.kf()).shardSet(h, m);
        }
        pub fn shardOps(p: *Self, h: H, m: rank_wire.ShardOps) !void {
            return (try p.kf()).shardOps(h, m);
        }
        pub fn shardCheck(p: *Self, h: H, m: rank_wire.ShardCheck) !rank_wire.ShardCheckReply {
            return (try p.kf()).shardCheck(h, m);
        }
        pub fn shardXfer(p: *Self, h: H, m: rank_wire.ShardXfer) !rank_wire.ShardXferReply {
            return (try p.kf()).shardXfer(h, m);
        }
        pub fn shardFinish(p: *Self, h: H, m: rank_wire.ShardFinish) !void {
            return (try p.kf()).shardFinish(h, m);
        }
    };
}

/// The follower's spill side as its planner's ops reach it (kv_lanes.SpillHooks over a spill follower `sd`).
pub fn followerSpillHooks(sd: anytype) kv_lanes.SpillHooks {
    const SF = @typeInfo(@TypeOf(sd)).pointer.child;
    return .{ .ctx = sd, .guard = struct {
        fn f(ctx: *anyopaque, kept: u64, from: u32) void {
            const x: *SF = @ptrCast(@alignCast(ctx));
            x.guard(kept, from);
        }
    }.f, .bump = struct {
        fn f(ctx: *anyopaque, lo: usize, hi: usize) void {
            const x: *SF = @ptrCast(@alignCast(ctx));
            x.bump(lo, hi);
        }
    }.f };
}

/// follow, with this rank's spill side when the tier is on (`spill`: made before the model's pool, its store opened at
/// the startup agreement rank 0 starts; the caller destroys it after this returns).
pub fn followWith(gpa: std.mem.Allocator, m: *Model, spill: ?*SpillFollower) !void {
    return followPair(gpa, m, spill, null);
}

fn reportGraphCache(m: *const Model) void {
    if (m.graphs) |*g| std.log.info("r55_graph_rank={d} cap={d} kept={d} evicted={d}", .{ m.rank, g.lru.cap, g.lru.count(), g.lru.evicted });
}

/// followWith, with `fx` for the pair's one rank_wire Follower's hello instead of its default: the spill side's full
/// fingerprint when the tier is on, else (TF_DS_KV_SHARD alone) round 2's shard-only hello (kv_lanes.Follower.exchange).
pub fn followPair(gpa: std.mem.Allocator, m: *Model, spill: ?*SpillFollower, fx: ?fingerprint.Exchange) !void {
    // Sample the verify-only curve in the profiler's existing synchronized
    // interval. Concurrency alone does not identify a point on this curve.
    const sample_costs = m.prof and std.mem.eql(u8, getenv("TF_DS_DRAFT_OPT") orelse "0", "1");
    var warm_rounds: u64 = 0;
    var warm_enqueue: u64 = 0;
    var graph_rounds: u64 = 0;
    if (m.prof) if (m.graphs) |*g| {
        g.profile_io = m.io;
        g.capture_ns = 0;
        g.captures = 0;
    };
    defer if (m.prof) {
        reportGraphCache(m);
        if (m.graphs) |*g| {
            std.log.info("rank {d} verify graphs: {d}/{d} rounds fully replayed, {d} stretch captures ({d:.2} ms total), warm enqueue {d:.2} ms/round", .{
                m.rank,                                                                                      warm_rounds, graph_rounds, g.captures, @as(f64, @floatFromInt(g.capture_ns)) / 1e6,
                @as(f64, @floatFromInt(warm_enqueue)) / @as(f64, @floatFromInt(@max(1, warm_rounds))) / 1e6,
            });
            if (m.eh) |eh| {
                const ms = @as(f64, @floatFromInt(@max(1, graph_rounds))) * 1e6;
                std.log.info("rank {d} host Engram decode {d:.3} ms/round, direct upload {d:.3} ms/round", .{
                    m.rank, @as(f64, @floatFromInt(eh.t_decode)) / ms, @as(f64, @floatFromInt(eh.t_upload)) / ms,
                });
            }
            g.profile_io = null;
        }
    };
    const peer = m.peer();
    const buf = try gpa.alloc(u8, (m.pool_cap + 1) * 4 + (1 << 16));
    defer gpa.free(buf);
    var seqs: [max_streams]std.ArrayList(i32) = @splat(.empty);
    defer for (&seqs) |*q| q.deinit(gpa);
    var win_ids: [max_streams]std.ArrayList(i32) = @splat(.empty);
    defer for (&win_ids) |*q| q.deinit(gpa);
    // on every exit, before `seqs` goes: the Engram readers (the read-ahead, TF_DS_ENGRAM_LEAD's) may still be reading
    // a prompt's ids, and an exit from a bad frame comes before the join the loop does for the next frame
    defer {
        m.joinAhead();
        m.fill_seq = &.{};
    }
    var built: Built = .{};
    var step: u64 = 0;
    var slot: usize = 0;
    var img_rows: std.ArrayList(u8) = .empty; // a prompt's image rows as their pieces come
    defer img_rows.deinit(gpa);
    var img_spans: std.ArrayList(ImageSpan) = .empty;
    defer img_spans.deinit(gpa);
    var tower: ?*vision_mod.Vision = null;
    defer if (tower) |v| v.close();
    var vision_hello = false;
    var kept: std.AutoHashMapUnmanaged(u64, FollowerSnap) = .empty; // rank 0's kept states, this rank's part
    defer {
        var ki = kept.valueIterator();
        while (ki.next()) |sn| sn.buf.free();
        kept.deinit(gpa);
    }
    var fk: FollowKept = .{ .gpa = gpa, .m = m, .kept = &kept, .seqs = &seqs };
    defer fk.deinit();
    if (spill) |sd| sd.attach(fk.family());
    // on every exit, while fk and kept are alive: open restores ended (their buffers discarded through fk), the
    // family let go, then every copy still on the device waited for (no copy may read a buffer the defers above free)
    defer if (spill) |sd| {
        sd.detach();
        sd.quiesce();
    };
    var fill_base: usize = 0;
    var pending_trees: TreeBatch = .{};
    var slot_params: [max_streams]LoopRunParams = @splat(.{});
    const max_depth = loopMaxDepth(m);
    // TF_DS_KV_SHARD: this rank's copy of the parts' planner, fed rank 0's ops; with the spill tier its stage, stale
    // and move ops guard this rank's own writes and its transfers bump their destinations (kv_lanes.SpillHooks)
    const kvf: ?*kv_lanes.Follower = if (m.kvs != null) try kv_lanes.Follower.init(gpa, m.rank, kvConfig(m), try kv_lanes.Settings.fromEnv(getenv), modelDev(m)) else null;
    defer if (kvf) |k| k.deinit();
    if (kvf) |k| k.counters = .{ .ctx = m, .read = readShardRank }; // (its own row on rank 0's /health)
    if (kvf) |k| if (spill) |sd| {
        k.spill = followerSpillHooks(sd);
    };
    // one rank_wire Follower for both (rank 0's one Leader): the caller's fingerprint, else the spill side's, else
    // the planner's shard-only one (native.openPair's hello for TF_DS_KV_SHARD alone)
    const pair_fx: ?fingerprint.Exchange = fx orelse if (spill) |sd| sd.wf.fx else if (kvf) |k| k.exchange() else null;
    const pf: ?*PairFollower = if (pair_fx) |x| try PairFollower.create(gpa, @intCast(m.rank), x, spill, kvf) else null;
    defer if (pf) |p| gpa.destroy(p);
    while (true) {
        // with spill writes or restores pending, they progress while rank 0 sends nothing (2 ms polls)
        if (spill) |sd| while (sd.busy() and !try peer.readable(2 * std.time.ns_per_ms)) sd.service(std.time.ns_per_ms);
        // the next primitive, polled for 20 ms before the read blocks (rank 0 sends it a fraction of a millisecond
        // after this rank's GPU goes idle in a decode; a sleeping thread would add its core's wake-up to every frame)
        var r: Reader = .{ .b = try peer.recvSpin(buf, 20 * std.time.ns_per_ms) };
        if (r.b.len != 0 and r.b[0] == vision_mod.hello_tag) {
            if (vision_hello) return error.BadFrame;
            vision_hello = true;
            tower = try vision_mod.Vision.answer(gpa, m, r.b);
            continue;
        }
        const kind: Kind = switch (try r.int(u8)) {
            1 => .fill_begin,
            2 => .fill_chunk,
            3 => .verify,
            4 => .pass,
            5 => .snap_save,
            6 => .snap_restore,
            7 => .snap_drop,
            8 => .fill_images,
            9 => .done,
            10 => .rank_wire,
            12 => .fill_resume,
            13 => .copy_verify,
            14 => .tree_verify,
            15 => .tree_commit,
            16 => .tree_pass,
            17 => .tree_commit_pass,
            18 => .extent_copy,
            19 => .vision_pair,
            else => return error.BadFrame,
        };
        if (try r.int(u64) != step) return error.OutOfStep;
        step += 1;
        if (spill) |sd| sd.service(std.time.ns_per_ms); // (rank 0 pumps between its primitives alike)
        // a chunk's read-ahead of the next is done before anything but that chunk (a prompt's ids may change)
        if (kind != .fill_chunk and kind != .snap_save and kind != .snap_restore and kind != .fill_images and kind != .vision_pair and kind != .rank_wire) {
            m.joinAhead();
            m.fill_seq = &.{};
        }
        switch (kind) {
            .fill_begin => {
                slot = try r.int(u32);
                const base = try r.int(u64);
                if (slot >= max_streams) return error.BadSlot;
                img_rows.clearRetainingCapacity();
                img_spans.clearRetainingCapacity();
                try r.ids(gpa, &seqs[slot]);
                slot_params[slot] = try r.loopParams();
                if (slot_params[slot].depth > max_depth) return error.LoopEngineUnavailable;
                fill_base = @intCast(base);
                if (spill) |sd| sd.bumpSlot(slot);
                if (m.fillBegin(slot, @intCast(base))) {
                    if (kvf) |k| try k.fillBegin(slot, @intCast(base)); // (its twins' view, as rank 0 binds it)
                } else |err| refused(err);
                if (m.capture) |c| c.begin(slot, slot_params[slot].depth, step - 1, seqs[slot].items);
                m.fill_seq = seqs[slot].items;
            },
            .fill_resume => {
                slot = try r.int(u32);
                const base = try r.int(u64);
                if (slot >= max_streams) return error.BadSlot;
                if (!std.meta.eql(slot_params[slot], try r.loopParams())) return error.LoopParamsMismatch;
                fill_base = @intCast(base); // the paused pass's extent, for the spill tier's bumps (not a new prompt: no bumpSlot)
                if (m.fillResume(slot, @intCast(base))) {
                    if (kvf) |k| try k.fillBegin(slot, @intCast(base)); // (its twins' view again, as rank 0 binds it at its resume)
                } else |err| refused(err);
                m.fill_seq = seqs[slot].items;
            },
            .fill_chunk => {
                const chunk = try r.fillChunkFields(seqs[slot].items.len, slot_params[slot]);
                if (m.fill_seq.len == 0) m.fill_seq = seqs[slot].items; // a piece after a round: the read-ahead again
                if (spill) |sd| sd.bump(fill_base + chunk.start, fill_base + chunk.start + chunk.n);
                // an error that parts the ranks (an Engram read this rank could not make) ends the follower; rank 0 ends the pair
                if (fillChunk(m, seqs[slot].items, chunk.start, chunk.n, chunk.replay, slot_params[slot])) |_| {} else |err| try roundRefused(err);
            },
            .verify, .copy_verify => {
                const nw = try r.int(u32);
                if (nw == 0 or nw > max_streams or (kind == .copy_verify and nw != 1)) return error.BadFrame;
                var wins: [max_streams]Win = undefined;
                for (0..nw) |k| {
                    wins[k] = try readWin(&r, gpa, &win_ids[k], kvf != null);
                    // TF_DS_KV_SHARD: a round naming a reused extent (its part or generation not the planner's) fails closed
                    if (kvf) |kf| try kf.checkWin(wins[k].slot, wins[k].base, wins[k].end, @intCast(wins[k].part), wins[k].gen);
                }
                const params = try r.loopParams();
                if (max_depth > 1) try checkVerifyParams(&slot_params, wins[0..nw], params);
                for (wins[0..nw]) |w| m.clearTreeSlot(w.slot);
                var rows = try built.build(gpa, &seqs, wins[0..nw]);
                rows.copy_exact = kind == .copy_verify;
                if (spill) |sd| for (wins[0..nw]) |w| sd.bump(w.base + w.start, w.base + w.start + w.ids.len);
                const captures_before = if (m.prof and m.graphs != null) m.graphs.?.captures else 0;
                verify(m, rows, built.absorb[0..nw], params) catch |err| {
                    try roundRefused(err);
                    continue;
                };
                if (m.capture) |c| for (wins[0..nw], built.wins[0..nw]) |win, span| {
                    try c.record(m, params, step - 1, win.slot, win.start, span.row, win.ids, null);
                };
                if (m.prof) {
                    if (m.graphs) |g| {
                        graph_rounds += 1;
                        if (g.captures == captures_before) {
                            warm_rounds += 1;
                            warm_enqueue += m.t_enqueue;
                        }
                    }
                    if (sample_costs and (m.graphs == null or m.graphs.?.captures == captures_before))
                        std.log.info("draft verify cost: rows={d} bucket={d} forward_ns={d} loop_depth={d}", .{ rows.ids.len, m.rd.bucket, m.t_forward, params.depth });
                    follow_prof.rounds += 1;
                    follow_prof.enqueue += m.t_enqueue;
                    follow_prof.forward += m.t_forward;
                }
            },
            .tree_verify => {
                const cfg = m.tree_config orelse return error.BadTreeFrame;
                if (pending_trees.count != 0) return error.BadTreeFrame;
                const ns: usize = try r.int(u8);
                if (ns == 0 or ns > cfg.max_streams or ns > tree_spec.max_tree_streams) return error.BadTreeFrame;
                var tws: [tree_spec.max_tree_streams]Win = undefined;
                var pendings: [tree_spec.max_tree_streams]u32 = undefined;
                for (0..ns) |k| {
                    tws[k] = try readWin(&r, gpa, &win_ids[k], false);
                    if (tws[k].slot >= max_streams or tws[k].ids.len != 1 or tws[k].ids[0] < 0 or tws[k].end < tws[k].base or tws[k].end > m.pool_cap) return error.BadTreeFrame;
                    pendings[k] = @intCast(tws[k].ids[0]);
                }
                const params = try r.loopParams();
                for (0..ns) |k| tws[k].loop_params = params;
                if (max_depth > 1) try checkVerifyParams(&slot_params, tws[0..ns], params);
                var tb: TreeBatch = .{};
                try tb.forward(m, gpa, &seqs, tws[0..ns], pendings[0..ns], params);
                pending_trees = tb;
            },
            .tree_commit => {
                if (pending_trees.count == 0) return error.BadTreeFrame;
                const cf = try decodeTreeCommit(&r, pending_trees.count);
                var cpaths: [tree_spec.max_tree_streams][]const u8 = undefined;
                for (0..cf.n) |k| {
                    cpaths[k] = cf.paths[k][0..cf.lens[k]];
                    const tr = pending_trees.rounds[k];
                    if (spill) |sp| sp.bump(tr.base + tr.start, tr.base + tr.start + cf.lens[k]);
                }
                try pending_trees.commit(m, &seqs, cpaths[0..cf.n]);
                pending_trees = .{};
            },
            .tree_pass => {
                const cfg = m.tree_config orelse return error.BadTreeFrame;
                const pn = if (cfg.usesKeys() or m.proposal.active()) try readProposalRows(&r, &m.dr.?.sampling_rows) else null;
                const f = try decodeTreePass(&r, cfg);
                if (pn != null and pn.? != f.n) return error.BadTreeFrame;
                m.passTrees(f.tokens[0..f.n], f.q0[0..f.n], f.slots[0..f.n], f.steps, f.budget, f.depth_limits) catch |err| {
                    try roundRefused(err);
                    continue;
                };
            },
            .tree_commit_pass => {
                const cfg = m.tree_config orelse return error.BadTreeFrame;
                if (pending_trees.count == 0) return error.BadTreeFrame;
                const pn = if (cfg.usesKeys() or m.proposal.active()) try readProposalRows(&r, &m.dr.?.sampling_rows) else null;
                const f = try decodeTreeCommitPass(&r, pending_trees.count, cfg);
                if (pn != null and pn.? != f.pass.n) return error.BadTreeFrame;
                var cpaths: [tree_spec.max_tree_streams][]const u8 = undefined;
                for (0..f.commit.n) |k| {
                    cpaths[k] = f.commit.paths[k][0..f.commit.lens[k]];
                    const tr = pending_trees.rounds[k];
                    if (spill) |sp| sp.bump(tr.base + tr.start, tr.base + tr.start + f.commit.lens[k]);
                }
                try pending_trees.commit(m, &seqs, cpaths[0..f.commit.n]);
                pending_trees = .{};
                m.passTrees(f.pass.tokens[0..f.pass.n], f.pass.q0[0..f.pass.n], f.pass.slots[0..f.pass.n], f.pass.steps, f.pass.budget, f.pass.depth_limits) catch |err| {
                    try roundRefused(err);
                    continue;
                };
            },
            .pass => {
                const pn = if (m.proposal.active()) try readProposalRows(&r, &m.dr.?.sampling_rows) else null;
                const n = try r.int(u32);
                if (pn != null and pn.? != n) return error.BadFrame;
                const steps = try r.int(u32);
                if (n == 0 or n > max_streams) return error.BadFrame;
                var tokens: [max_streams]i64 = undefined;
                var q0: [max_streams]i64 = undefined;
                var slots: [max_streams]i64 = undefined;
                for (0..n) |i| {
                    tokens[i] = try r.int(i64);
                    q0[i] = try r.int(i64);
                    slots[i] = try r.int(i64);
                }
                m.pass(tokens[0..n], q0[0..n], slots[0..n], steps) catch |err| {
                    try roundRefused(err);
                    continue;
                };
                if (m.capture) |c| try c.stage(m, step - 1, slots[0..n], q0[0..n], tokens[0..n]);
            },
            .vision_pair => {
                if (m.world != 2) return error.BadFrame;
                try VisionPair.follow(gpa, peer, &r, tower, m, seqs[slot].items, &img_spans, &img_rows, m.cfg.hidden * 2);
            },
            .fill_images => {
                const count = try r.int(u32);
                var spans: std.ArrayList(@import("prompt.zig").Span) = .empty;
                defer spans.deinit(gpa);
                var row: usize = 0;
                for (0..count) |_| {
                    const at: usize = @intCast(try r.int(u64));
                    const n: usize = @intCast(try r.int(u64));
                    try spans.append(gpa, .{ .at = at, .len = n, .row = row });
                    row += n;
                }
                const off: usize = @intCast(try r.int(u64));
                const piece = r.rest();
                const total = row * m.cfg.hidden * 2;
                if (off != img_rows.items.len or off + piece.len > total or piece.len == 0) return error.BadFrame;
                try img_rows.appendSlice(gpa, piece);
                if (img_rows.items.len == total) {
                    m.setImages(spans.items, img_rows.items) catch |err| refused(err);
                    img_rows.clearRetainingCapacity();
                }
            },
            .snap_save => {
                const id = try r.int(u64);
                const s: usize = try r.int(u32);
                if (s >= max_streams) return error.BadSlot;
                var b = try cuda.DeviceBuffer.alloc(m.ctx.d, m.snapBytes());
                errdefer b.free();
                try m.snapCopy(s, b.ptr, true);
                try kept.put(gpa, id, .{ .buf = b, .prefix_tag = lanes.stream.loopPrefixTag(slot_params[s]) });
            },
            .extent_copy => {
                const from: usize = @intCast(try r.int(u64));
                const to: usize = @intCast(try r.int(u64));
                const at: usize = @intCast(try r.int(u64));
                if (r.rest().len != 0 or kvf != null) return error.BadFrame;
                try m.checkExtent(from, to, at);
                if (spill) |sd| sd.bump(to, to + at);
                try m.copyExtent(from, to, at);
            },
            .snap_restore => {
                const id = try r.int(u64);
                const s: usize = try r.int(u32);
                if (s >= max_streams) return error.BadSlot;
                const from: usize = @intCast(try r.int(u64));
                const to: usize = @intCast(try r.int(u64));
                const at: usize = @intCast(try r.int(u64));
                const sn = kept.get(id) orelse return error.UnknownSnapshot; // rank 0 restores only states both ranks keep
                if (sn.prefix_tag != lanes.stream.loopPrefixTag(slot_params[s])) return error.LoopParamsMismatch;
                if (from != to) {
                    if (spill) |sd| sd.bump(to, to + at);
                    try m.copyExtent(from, to, at);
                }
                try m.snapCopy(s, sn.buf.ptr, false);
            },
            .snap_drop => {
                const id = try r.int(u64);
                if (spill) |sd| sd.dropSnap(id); // its write guarded, its small-state capture done, before the free
                if (kept.fetchRemove(id)) |kv| {
                    var b = kv.value.buf;
                    b.free();
                }
            },
            // one rank_wire Follower a rank, for the spill tier's and the KV parts' frames alike
            .rank_wire => try (pf orelse return error.SpillNotStarted).onFrame(peer, r.rest()), // (rank 0 runs the spill tier)
            .done => {
                if (spill) |sd| {
                    const left = sd.flush(sd.flush_ns);
                    if (left > 0) std.log.info("dsv41 spill: {d} kept states were still unpublished at the flush deadline", .{left});
                }
                return;
            },
        }
    }
}

test "a calibration weight parses to a finite value in 0..1" {
    try std.testing.expectEqual(@as(f64, 0.5), try parseCalWeight(" 0.5 "));
    try std.testing.expectEqual(@as(f64, 1.0), try parseCalWeight("1"));
    try std.testing.expectEqual(@as(f64, 0.0), try parseCalWeight("0"));
    for ([_][]const u8{ "-0.1", "1.01", "2", "abc", "", "nan", "inf", "-inf" }) |bad| {
        try std.testing.expect(std.meta.isError(parseCalWeight(bad)));
    }
}

test "draft chances are the prefix survivals chooseK sums" {
    var out: [3]f64 = undefined;
    survivals(&.{ 0.0, 0.0, 2.0 }, &out);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), out[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.25), out[1], 1e-12);
    try std.testing.expectApproxEqAbs(0.25 / (1.0 + @exp(@as(f64, -2.0))), out[2], 1e-12);
}

test "extents take the first chunk-aligned gap" {
    const used = [_][2]usize{ .{ 0, 4096 }, .{ 6144, 8192 } };
    try std.testing.expectEqual(@as(?usize, 4096), place(&used, 2048, 1 << 20, model.chunk_rows));
    try std.testing.expectEqual(@as(?usize, 8192), place(&used, 4096, 1 << 20, model.chunk_rows));
    try std.testing.expectEqual(@as(?usize, 0), place(&.{}, 2048, 2048, model.chunk_rows));
    try std.testing.expectEqual(@as(?usize, null), place(&used, 4096, 10240, model.chunk_rows));
}

test "prefill interleave chunk accepts only supported decimal row counts" {
    try std.testing.expectEqual(0, try parseInterleaveChunk(null));
    try std.testing.expectEqual(0, try parseInterleaveChunk("0"));
    for ([_][]const u8{ "2", "256", "384", "512", "768", "2048" }) |v|
        try std.testing.expectEqual(try std.fmt.parseUnsigned(usize, v, 10), try parseInterleaveChunk(v));
    for ([_][]const u8{ "", "1", "3", "511", "2049", "2050", "-2", "+2", "0x20", "2_0", " 2", "2 ", "1.5", "18446744073709551616" }) |v|
        try std.testing.expectError(error.BadInterleaveChunk, parseInterleaveChunk(v));
}

test "prefill interleave chunk follower rejects invalid lengths and incomplete intermediate pairs" {
    const gpa = std.testing.allocator;
    var w: Wire = .{};
    defer w.deinit(gpa);
    const len = 4097;
    for ([_][2]usize{ .{ 0, 0 }, .{ 0, 2049 }, .{ 0, 511 }, .{ 1, 512 }, .{ 4096, 2 }, .{ std.math.maxInt(usize), 2 } }) |range| {
        w.buf.clearRetainingCapacity();
        try w.int(gpa, u64, range[0]);
        try w.int(gpa, u32, @intCast(range[1]));
        try w.int(gpa, u64, 0);
        var r: Reader = .{ .b = w.buf.items };
        try std.testing.expectError(error.BadChunk, r.fillChunkFields(len, .{}));
    }
}

// Exercise the production chunk loop, snapshot and service callbacks, leader send and
// follower parser. Only the GPU forward is replaced with a position-dependent KV ring.
const ChunkProbe = struct {
    const Case = struct {
        grid: usize = model.chunk_rows,
        cap: usize,
        sizes: []const usize,
        yields: []const usize = &.{},
        resume_at: usize = 0,
        decode_cache_commit: bool = false,
        arrives_at: usize = 0,
        finishes_at: usize = std.math.maxInt(usize),
        marks: []const u32 = &.{},
        keeps: []const u32 = &.{},
        all_chunk_ends: bool = false,
        service_only: bool = false,
        image: bool = false,
    };

    const Kv = struct {
        ring: [128]u32 = @splat(0),
        at: usize = 0,

        fn append(k: *Kv, ids: []const i32) void {
            for (ids) |id| {
                const prev = k.ring[(k.at + k.ring.len - 1) % k.ring.len];
                k.ring[k.at % k.ring.len] = prev *% 31 +% @as(u32, @intCast(id));
                k.at += 1;
            }
        }

        fn first(k: *const Kv) !u32 {
            var logits: [128]f32 = undefined;
            for (k.ring, &logits) |row, *score| score.* = @floatFromInt(row);
            return draw(&logits, k.at, null);
        }
    };

    m: Model = undefined,
    follower: link.Link,
    case: Case,
    local: Kv = .{},
    remote: Kv = .{},
    steps: usize = 0,
    rounds: usize = 0,
    saved: usize = 0,
    polls: usize = 0,
    finished: bool = false,

    fn wanted(ptr: *anyopaque) bool {
        const p: *ChunkProbe = @ptrCast(@alignCast(ptr));
        return p.local.at >= p.case.arrives_at and !p.finished;
    }

    fn decodeWanted(ptr: *anyopaque) bool {
        const p: *ChunkProbe = @ptrCast(@alignCast(ptr));
        p.polls += 1;
        return wanted(ptr);
    }

    fn between(ptr: *anyopaque) !void {
        const p: *ChunkProbe = @ptrCast(@alignCast(ptr));
        try std.testing.expectEqual(0, p.m.fill_seq.len); // Engram is fenced before decode
        try std.testing.expect(p.rounds < p.case.yields.len);
        try std.testing.expectEqual(p.case.yields[p.rounds], p.local.at);
        p.rounds += 1;
        p.finished = p.local.at >= p.case.finishes_at;
    }

    fn kept(ptr: *anyopaque, _: *lanes.Stream, at: u32) void {
        const p: *ChunkProbe = @ptrCast(@alignCast(ptr));
        std.debug.assert(p.saved < p.case.keeps.len and p.case.keeps[p.saved] == at);
        p.saved += 1;
    }

    fn forward(m: *Model, seq: []const i32, start: usize, n: usize, replay: usize, params: LoopRunParams) !bool {
        const p: *ChunkProbe = @fieldParentPtr("m", m);
        var buf: [128]u8 = undefined;
        var r: Reader = .{ .b = try p.follower.recvWithin(&buf, std.time.ns_per_s) };
        try std.testing.expectEqual(@backingInt(Kind.fill_chunk), try r.int(u8));
        try std.testing.expectEqual(p.steps, try r.int(u64));
        const chunk = try r.fillChunkFields(seq.len, params);
        try std.testing.expectEqual(start, chunk.start);
        try std.testing.expectEqual(n, chunk.n);
        try std.testing.expectEqual(replay, chunk.replay);
        try std.testing.expect(p.steps < p.case.sizes.len);
        try std.testing.expectEqual(p.case.sizes[p.steps], n);
        try std.testing.expectEqual(p.local.at, start);
        try std.testing.expectEqual(p.remote.at, chunk.start);
        p.local.append(seq[start..][0..n]);
        p.remote.append(seq[chunk.start..][0..chunk.n]);
        p.steps += 1;
        return p.local.at > replay;
    }

    fn run(case: Case) !void {
        const gpa = std.testing.allocator;
        var pair: [2]std.c.fd_t = undefined;
        if (std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &pair) != 0) return error.SocketPair;
        var leader: link.Link = .{ .fd = pair[0] };
        defer leader.close();
        var p: ChunkProbe = .{ .follower = .{ .fd = pair[1] }, .case = case };
        defer p.follower.close();
        p.m.world = 2;
        p.m.fan = .{ .links = .{ leader, null, null } };
        p.m.ahead = null;
        p.m.lead = .{};
        var ln: Lanes = .{ .gpa = gpa, .m = &p.m, .peer = leader, .interleave_chunk = case.cap };
        ln.decode_cache_commit = case.decode_cache_commit;
        defer ln.wire.deinit(gpa);
        var len = case.resume_at;
        for (case.sizes) |rows| len += rows;
        const seq = &ln.seqs[0];
        try seq.resize(gpa, len);
        defer seq.deinit(gpa);
        for (seq.items, 0..) |*id, i| id.* = @intCast(i % 7537 + i / 11);
        p.m.fill_seq = seq.items;
        var s = try lanes.Stream.init(gpa, .{ .id = "probe", .prompt = @ptrCast(seq.items), .max_new = 1 });
        defer s.deinit(gpa);
        s.cached = @intCast(case.resume_at);
        if (case.image) s.images = &.{.{ .at = 0, .tokens = 1, .bytes = "" }};
        s.between = .{ .ptr = &p, .wanted = wanted, .decode_wanted = if (case.service_only) null else decodeWanted, .run = between };
        if (case.keeps.len > 0) s.reuse = .{ .marks = case.marks, .hook = .{ .ptr = &p, .at = kept } };
        const replay = len -| 128;
        ln.fill = .{ .s = &s, .slot = 0, .start = case.resume_at, .len = len, .replay = replay, .grid = case.grid, .all_chunk_ends = case.all_chunk_ends };
        p.local.append(seq.items[0..case.resume_at]);
        p.remote = p.local;
        try ln.fillChunks(&s, std.math.maxInt(usize), forward);
        try std.testing.expect(ln.fill.?.head);
        try std.testing.expectEqual(len, ln.fill.?.start);
        try std.testing.expectEqual(case.yields.len, p.rounds);
        try std.testing.expectEqual(case.sizes.len, p.steps);
        try std.testing.expectEqual(case.keeps.len, p.saved);
        try std.testing.expectEqual(if (case.cap == 0 or case.service_only or case.image) @as(usize, 0) else p.steps, p.polls);
        var reference: Kv = .{};
        reference.append(seq.items);
        try std.testing.expectEqualDeep(reference, p.local);
        try std.testing.expectEqualDeep(reference, p.remote);
        try std.testing.expectEqual(try reference.first(), try p.local.first());
    }
};

test "both ranks stop at fine marks and the final cut without shrinking unrelated compute chunks" {
    for ([_]usize{ 256, 512, 1024, 2048 }) |grid| {
        const c = model.chunk_rows;
        const last = 2 * c + grid;
        // The last eligible cut can lie well inside the last compute chunk.
        try ChunkProbe.run(.{
            .grid = grid,
            .cap = 0,
            .arrives_at = std.math.maxInt(usize),
            .sizes = &.{ c, c, grid, 129 },
            .keeps = &.{@intCast(last)},
        });
        try ChunkProbe.run(.{
            .grid = grid,
            .cap = 0,
            .arrives_at = std.math.maxInt(usize),
            .sizes = &.{ c, c, grid, 129 },
            .keeps = &.{ c, 2 * c, @intCast(last) },
            .all_chunk_ends = true,
        });
        if (grid == c) continue;
        // Without a cache hook there is no split even for a looped pass.
        try ChunkProbe.run(.{ .grid = grid, .cap = 0, .sizes = &.{ c, c, grid + 129 }, .yields = &.{ c, 2 * c }, .all_chunk_ends = true });
        try ChunkProbe.run(.{
            .grid = grid,
            .cap = 0,
            .resume_at = grid,
            .arrives_at = std.math.maxInt(usize),
            .sizes = &.{ c - grid, grid, c - grid, grid, 129 },
            .marks = &.{ @intCast(c + 2 * grid - 1), @intCast(c + grid), 1 },
            .keeps = &.{ c, @intCast(c + grid), 2 * c, @intCast(last) },
            .all_chunk_ends = true,
        });
    }
    // Non-grid-aligned interleave and a marked cut after several unmarked boundaries.
    try ChunkProbe.run(.{
        .grid = 256,
        .cap = 896,
        .sizes = &.{ 896, 640, 896, 384, 129 },
        .marks = &.{ 1600, 1599 },
        .keeps = &.{ 1536, 2816 },
        .yields = &.{ 896, 1536, 2432, 2816 },
    });
}

test "loop checkpoint count stays bounded at 100K and every replay residue rounds down" {
    const c = model.chunk_rows;
    for ([_]usize{ 2048, 1024, 512, 256 }) |grid| {
        var f: Fill = .{ .s = undefined, .slot = 0, .len = 100_000, .start = 0, .replay = 99_872, .grid = grid, .all_chunk_ends = true };
        var saves: usize = 0;
        for (0..f.len + 1) |at| {
            const keep = f.keepAt(&.{}, at);
            try std.testing.expectEqual(at > 0 and at <= f.replay and (at % c == 0 or at == f.replay / grid * grid), keep);
            saves += @intFromBool(keep);
        }
        try std.testing.expectEqual(@as(usize, if (grid == c) 48 else 49), saves);
        for (1..3 * c) |len| {
            f.len = len;
            f.replay = len -| 128;
            try std.testing.expectEqual(f.replay / grid * grid, f.lastEnd());
            try std.testing.expect(markEnds(&.{@intCast(len)}, len / grid * grid, grid));
            try std.testing.expect(!markEnds(&.{@intCast(len)}, len / grid * grid + grid, grid));
        }
        try std.testing.expectEqual(@as(?usize, grid), try placeSoft(std.testing.allocator, &.{.{ 0, grid - 1 }}, &.{}, grid, 2 * grid, grid));
    }
}

test "decode checkpoint keeps the short replay cut off the stale decoder ring on both ranks" {
    const c = model.chunk_rows;
    const extra = @import("prompt.zig").ring_extra;
    for (1..extra + 1) |n| {
        try ChunkProbe.run(.{ .cap = 0, .resume_at = c, .sizes = &.{ c, 128 - n }, .arrives_at = std.math.maxInt(usize) });
        try ChunkProbe.run(.{ .cap = 0, .resume_at = c, .sizes = &.{ c - extra, 128 - n + extra }, .arrives_at = std.math.maxInt(usize), .decode_cache_commit = true });
        try ChunkProbe.run(.{ .cap = 0, .resume_at = c, .sizes = &.{ c - extra, n + extra }, .arrives_at = std.math.maxInt(usize), .decode_cache_commit = true });
    }
    try ChunkProbe.run(.{ .cap = 16, .resume_at = c - 128, .sizes = &.{ 16, 16, 16, 16, 16, 16, 16, 19 }, .yields = &.{ c - 112, c - 96, c - 80, c - 64, c - 48, c - 32, c - 16 }, .decode_cache_commit = true });
}

test "prefill interleave chunk keeps stock widths when off, uncontended or servicing spill alone" {
    try ChunkProbe.run(.{ .cap = 0, .sizes = &.{ 2048, 2048, 3 }, .yields = &.{ 2048, 4096 } });
    try ChunkProbe.run(.{ .cap = 512, .sizes = &.{ 2048, 2048, 3 }, .arrives_at = std.math.maxInt(usize) });
    try ChunkProbe.run(.{ .cap = 512, .sizes = &.{ 2048, 2048, 3 }, .yields = &.{ 2048, 4096 }, .service_only = true });
    try ChunkProbe.run(.{ .cap = 512, .sizes = &.{ 2048, 2048, 3 }, .image = true });
}

test "prefill interleave chunk serves a waiting peer at every interior boundary of a 2048-token prompt" {
    try ChunkProbe.run(.{ .cap = 512, .sizes = &.{ 512, 512, 512, 512 }, .yields = &.{ 512, 1024, 1536 } });
}

test "prefill interleave chunk follows changes in runnable peers on both ranks" {
    try ChunkProbe.run(.{ .cap = 512, .sizes = &.{ 2048, 512, 512, 2048, 1537 }, .yields = &.{ 2048, 2560, 3072 }, .arrives_at = 2048, .finishes_at = 3072 });
}

test "prefill interleave chunk preserves resumed cache cuts and arbitrary prompt tails on both ranks" {
    for ([_]bool{ false, true }) |all| {
        try ChunkProbe.run(.{
            .cap = 768,
            .resume_at = 2048,
            .sizes = &.{ 768, 768, 512, 768, 768, 512, 257 },
            .yields = &.{ 2816, 3584, 4096, 4864, 5632, 6144 },
            .marks = &.{4177},
            .keeps = &.{ 4096, 6144 },
            .all_chunk_ends = all,
        });
    }
    try ChunkProbe.run(.{ .cap = 2, .sizes = &.{ 2, 2, 1 }, .yields = &.{ 2, 4 } });
}

test "a frame's fields read back as written" {
    const gpa = std.testing.allocator;
    var w: Wire = .{};
    defer w.deinit(gpa);
    try w.begin(gpa, .verify, 7);
    try w.int(gpa, u64, 1 << 40);
    try w.ids(gpa, &.{ 1, -2, 129279 });
    var r: Reader = .{ .b = w.buf.items };
    try std.testing.expectEqual(@as(u8, @backingInt(Kind.verify)), try r.int(u8));
    try std.testing.expectEqual(@as(u64, 7), try r.int(u64));
    try std.testing.expectEqual(@as(u64, 1 << 40), try r.int(u64));
    var got: std.ArrayList(i32) = .empty;
    defer got.deinit(gpa);
    try r.ids(gpa, &got);
    try std.testing.expectEqualSlices(i32, &.{ 1, -2, 129279 }, got.items);
    try std.testing.expectError(error.ShortFrame, r.int(u8));
}

test "a round's rows: each window at its positions, its ids written over the rejected rows" {
    const gpa = std.testing.allocator;
    var seqs: [max_streams]std.ArrayList(i32) = @splat(.empty);
    defer for (&seqs) |*q| q.deinit(gpa);
    try seqs[0].appendSlice(gpa, &.{ 10, 11, 12, 13, 99, 98 }); // positions 4.. hold a rejected window
    try seqs[2].appendSlice(gpa, &.{ 20, 21 });
    var b: Built = .{};
    const rows = try b.build(gpa, &seqs, &.{
        .{ .slot = 0, .base = 0, .end = 4096, .start = 4, .absorb = true, .ids = &.{ 14, 15 } },
        .{ .slot = 2, .base = 4096, .end = 8192, .start = 2, .absorb = false, .ids = &.{22} },
    });
    try std.testing.expectEqualSlices(i64, &.{ 14, 15, 22 }, rows.ids);
    try std.testing.expectEqualSlices(i64, &.{ 4, 5, 2 }, rows.pos);
    try std.testing.expectEqualSlices(i64, &.{ 0, 0, 2 }, rows.slots.?);
    try std.testing.expectEqualSlices(i64, &.{ 4096, 4096, 8192 }, rows.ends.?);
    try std.testing.expectEqualSlices(i32, &.{ 10, 11, 12, 13, 14, 15 }, rows.windows.?[0].seq);
    try std.testing.expectEqualSlices(i32, &.{ 20, 21, 22 }, rows.windows.?[1].seq);
    try std.testing.expectEqual(@as(usize, 2), rows.windows.?[1].row);
    try std.testing.expectError(error.SequenceGap, b.build(gpa, &seqs, &.{.{ .slot = 1, .base = 0, .end = 2048, .start = 3, .absorb = false, .ids = &.{1} }}));
}

test "greedy draws take the first largest logit" {
    const row = [_]f32{ 0.5, 2.0, -1.0, 2.0 };
    try std.testing.expectEqual(@as(u32, 1), try draw(&row, 9, null));
    try std.testing.expectEqual(@as(u32, 1), try draw(&row, 9, .{ .seed = 3, .temperature = 0 }));
}

test "retained histories preserve their replay and output reservations (PR #10: eight 100K histories)" {
    var m: Model = undefined;
    m.pool_cap = 1 << 20;
    m.cache_grid = model.chunk_rows;
    var ln: Lanes = .{ .gpa = std.testing.allocator, .m = &m, .peer = null };
    defer ln.snaps.deinit(std.testing.allocator);
    var snapshots: [8]Snap = undefined;
    for (&snapshots, 0..) |*sn, i| {
        const base = try ln.placeKept(&.{}, 102400, null);
        try std.testing.expectEqual(i * (102400 + growth_rows), base); // each with room to grow while the pool allows

        sn.* = .{ .id = i, .at = 98304, .base = base, .end = base + 102400, .buf = undefined };
        try ln.snaps.append(std.testing.allocator, sn);
    }
    // All eight 100K histories can resume within their reservations without invalidating a neighbor.
    for (&snapshots) |*sn| {
        try std.testing.expect(!ln.keptOver(sn.base + sn.at, sn.end, sn));
        ln.staleOver(sn.base + sn.at, sn.end, sn);
    }
    for (snapshots) |sn| try std.testing.expect(!sn.stale);
    // a larger continuation resumes in place within its room to grow
    try std.testing.expect(!ln.keptOver(snapshots[0].at, 104448, &snapshots[0]));
    // past that room it would overwrite the next cached prefix, so it relocates
    try std.testing.expect(ln.keptOver(snapshots[0].at, 102400 + growth_rows + 2048, &snapshots[0]));
    // At genuine capacity pressure, kept states may still be evicted; a live range never is.
    const live = [_][2]usize{.{ 0, 102400 }};
    try std.testing.expectEqual(@as(usize, 102400), try ln.placeKept(&live, 409600, null));
    try std.testing.expect(ln.snaps.items[1].stale and ln.snaps.items[3].stale);
    try std.testing.expect(!ln.snaps.items[4].stale);
    try std.testing.expect(!ln.snaps.items[0].stale); // its rows lie in the live stream: that stream holds the room
}

test "a prefix two conversations share: the second one resuming it in place would stale the first one's later marks" {
    var m: Model = undefined;
    m.pool_cap = 1 << 20;
    m.cache_grid = model.chunk_rows;
    var ln: Lanes = .{ .gpa = std.testing.allocator, .m = &m, .peer = null };
    defer ln.snaps.deinit(std.testing.allocator);
    // the first conversation's extent holds the shared prefix's mark (system prompt and tools) and its own later one
    var shared: Snap = .{ .id = 0, .at = 18432, .base = 0, .end = 430080, .buf = undefined };
    var later: Snap = .{ .id = 1, .at = 395264, .base = 0, .end = 430080, .buf = undefined };
    try ln.snaps.append(std.testing.allocator, &shared);
    try ln.snaps.append(std.testing.allocator, &later);
    try std.testing.expect(ln.keptOver(shared.base + shared.at, shared.base + 55296, &shared)); // the second one moves
    try std.testing.expect(!ln.keptOver(later.base + later.at, later.base + 432128, &later)); // the first one's next turn stays
    try std.testing.expect(try ln.placeKept(&.{}, 55296, &shared) >= later.end);
    try std.testing.expect(!shared.stale and !later.stale);
}

test "a prompt that needs picture rows does not cut in between another pass's pieces, nor any into a pass with pictures" {
    var m: Model = undefined;
    m.io = std.testing.io;
    var ln: Lanes = .{ .gpa = std.testing.allocator, .m = &m, .peer = null };
    var long: lanes.Stream = undefined;
    long.images = &.{};
    var short: lanes.Stream = undefined;
    const image = [_]lanes.stream.Image{.{ .at = 4, .tokens = 6, .bytes = "" }};
    short.images = &image;
    // resuming at 8, the picture [4, 10) straddles the cut: its rows are needed
    short.reuse = .{ .at = 8 };
    ln.fill = .{ .s = &long, .slot = 0, .len = 16, .replay = 0, .grid = model.chunk_rows, .start = 8 };
    try std.testing.expectError(error.FillBusy, ln.prefillPart(&short, 1));
    try std.testing.expect(ln.paused == null and ln.fill.?.s == &long); // the pass in pieces stays as it was
    // the filling pass has pictures: nothing cuts in, a text prompt neither
    long.images = &image;
    short.images = &.{};
    short.reuse = .{};
    try std.testing.expectError(error.FillBusy, ln.prefillPart(&short, 1));
    try std.testing.expect(ln.paused == null and ln.fill.?.s == &long);
}

test "a restore's destination is held back from placement, never a victim and never usable until installed" {
    const c = model.chunk_rows;
    var m: Model = undefined;
    m.pool_cap = 16 * c;
    m.cache_grid = model.chunk_rows;
    m.cfg.window = 128;
    const gpa = std.testing.allocator;
    var ln: Lanes = .{ .gpa = gpa, .m = &m, .peer = null };
    defer ln.snaps.deinit(gpa);
    // a restore reading into [0, 4c), an ordinary kept state at [4c, 8c)
    var loading: Snap = .{ .id = 1, .at = 4 * c, .base = 0, .end = 4 * c, .buf = undefined, .loading = true };
    var kept: Snap = .{ .id = 2, .at = 4 * c, .base = 4 * c, .end = 8 * c, .buf = undefined };
    try ln.snaps.append(gpa, &loading);
    try ln.snaps.append(gpa, &kept);
    try std.testing.expect(!ln.usable(&loading, 8 * c, 0)); // not until every rank installed it
    try std.testing.expect(ln.usable(&kept, 9 * c, 0));
    // a placement that needs room past the free 8 chunks takes the ordinary kept state's, not the destination's
    const base = try ln.placeKept(&.{}, 12 * c, null);
    try std.testing.expect(kept.stale and !loading.stale);
    try std.testing.expectEqual(4 * c, base);
    // with nothing else to give, the destination still holds: the pool is full for this request
    kept.stale = false;
    kept.base = 4 * c;
    try std.testing.expectError(error.ContextFull, ln.placeKept(&.{.{ 4 * c, 16 * c }}, 4 * c, null));
    loading.loading = false;
    loading.restored = true;
    try std.testing.expect(ln.usable(&loading, 8 * c, 0));
    // with the tier off nothing spill-related runs: the frame kinds before it keep their values
    try std.testing.expectEqual(@as(u8, 9), @backingInt(Kind.done));
    try std.testing.expectEqual(@as(u8, 10), @backingInt(Kind.rank_wire));
    try std.testing.expect(std.enums.fromInt(Kind, 11) == null); // (round 2's spill notes are rank_wire ops now)
    try std.testing.expect(ln.spill == null);
}

test "a restore's destination holds the waiting prompt's room past its rows while that fits clear of the others" {
    const c = model.chunk_rows;
    var m: Model = undefined;
    m.pool_cap = 64 * c;
    m.cache_grid = model.chunk_rows;
    m.cfg.window = 128;
    const gpa = std.testing.allocator;
    var ln: Lanes = .{ .gpa = gpa, .m = &m, .peer = null };
    defer ln.snaps.deinit(gpa);
    var kept: Snap = .{ .id = 1, .at = 4 * c, .base = 0, .end = 5 * c, .buf = undefined };
    try ln.snaps.append(gpa, &kept);
    // clear of the kept state's held extent and its growth: placed past it, nothing staled
    try std.testing.expectEqual(@as(?usize, 5 * c + growth_rows), try ln.placeFree(&.{}, 8 * c));
    try std.testing.expect(!kept.stale);
    // no room for the hint anywhere: null (spillReserve then places the rows alone, as placeKept does)
    try std.testing.expectEqual(@as(?usize, null), try ln.placeFree(&.{.{ 4 * c, 64 * c }}, 8 * c));
    try std.testing.expect(!kept.stale);
}

test "a verify window's frame bytes: as ever with the switch off, its part and generation added with it on" {
    const gpa = std.testing.allocator;
    const win: Win = .{ .slot = 2, .base = 4096, .end = 8192, .start = 7, .absorb = true, .ids = &.{ 5, 6 }, .part = 1, .gen = 9 };
    var w: Wire = .{};
    defer w.deinit(gpa);
    try writeWin(&w, gpa, win, false);
    // the layout before TF_DS_KV_SHARD: verifyFn's fields in their order
    var old: Wire = .{};
    defer old.deinit(gpa);
    try old.int(gpa, u32, 2);
    try old.int(gpa, u64, 4096);
    try old.int(gpa, u64, 8192);
    try old.int(gpa, u64, 7);
    try old.int(gpa, u8, 1);
    try old.ids(gpa, &.{ 5, 6 });
    try std.testing.expectEqualSlices(u8, old.buf.items, w.buf.items);
    var ids: std.ArrayList(i32) = .empty;
    defer ids.deinit(gpa);
    var r: Reader = .{ .b = w.buf.items };
    const off = try readWin(&r, gpa, &ids, false);
    try std.testing.expectEqual(@as(i64, -1), off.part);
    try std.testing.expectEqual(@as(u64, 0), off.gen);
    try std.testing.expectEqual(w.buf.items.len, r.at);
    w.buf.clearRetainingCapacity();
    try writeWin(&w, gpa, win, true);
    try std.testing.expectEqual(old.buf.items.len + 9, w.buf.items.len);
    r = .{ .b = w.buf.items };
    const on = try readWin(&r, gpa, &ids, true);
    try std.testing.expectEqual(@as(i64, 1), on.part);
    try std.testing.expectEqual(@as(u64, 9), on.gen);
    try std.testing.expectEqualSlices(i32, &.{ 5, 6 }, on.ids);
    var bad = win;
    bad.part = -1;
    try std.testing.expectError(error.BadPart, writeWin(&w, gpa, bad, true));
}

/// The device side for the lanes tests: transfers and twin binds counted.
const TestDev = struct {
    copies: usize = 0,
    binds: usize = 0,

    fn dev(d: *TestDev) kv_lanes.Dev {
        return .{ .ctx = d, .check = checkFn, .copy = copyFn, .twin = twinFn, .wait = waitFn };
    }

    fn checkFn(_: *anyopaque, _: usize, _: usize, _: usize) anyerror!void {}

    fn waitFn(_: *anyopaque, _: u64) anyerror!void {}

    fn copyFn(ctx: *anyopaque, _: usize, _: usize, _: usize) anyerror!void {
        const d: *TestDev = @ptrCast(@alignCast(ctx));
        d.copies += 1;
    }

    fn twinFn(ctx: *anyopaque, _: usize, _: bool, _: ?usize) anyerror!void {
        const d: *TestDev = @ptrCast(@alignCast(ctx));
        d.binds += 1;
    }
};

/// A stream as placeParts and releaseFn read it.
fn testStream(id: []const u8, saved: ?*Snap) lanes.Stream {
    var s: lanes.Stream = undefined;
    s.id = id;
    s.loop_params = .{};
    s.reuse = .{ .saved = if (saved) |sn| @ptrCast(sn) else null, .at = if (saved) |sn| @intCast(sn.at) else 0 };
    s.reuse_failed = false;
    return s;
}

fn testLanes(m: *Model) Lanes {
    m.pool_cap = 64 * model.chunk_rows;
    m.cache_grid = model.chunk_rows;
    m.cfg.window = 0;
    m.io = std.testing.io;
    return .{ .gpa = std.testing.allocator, .m = m, .peer = null };
}

fn testPut(ln: *Lanes, s: *const lanes.Stream, slot: usize, size: usize, p: anytype) !void {
    try ln.streams.put(ln.gpa, s, .{ .slot = slot, .base = p.base, .end = p.base + size, .id = p.id, .part = p.part, .gen = p.gen });
    ln.used[slot] = true;
}

test "TF_DS_KV_SHARD lanes: part-local placement, a kept state resumed in place, the planner's stales reach the Snaps" {
    const c = model.chunk_rows;
    const gpa = std.testing.allocator;
    var m: Model = undefined;
    var ln = testLanes(&m);
    defer ln.snaps.deinit(gpa);
    defer ln.streams.deinit(gpa);
    var dev: TestDev = .{};
    var k = try kv_lanes.Kv.init(gpa, .{ .cap = 64 * c, .parts = 2, .carry_bytes = 720 }, .{ .twins = false }, dev.dev(), .{ .ctx = &ln, .stale = Lanes.kvStale, .moved = Lanes.kvMoved });
    defer k.deinit();
    ln.kv = &k;
    // a conversation's first turn, kept at 8 blocks, then released
    var sa = testStream("a", null);
    const pa = try ln.placeParts(&k, &sa, 10 * c, 0, 10 * c);
    try std.testing.expect(pa.kept == null and pa.base + 10 * c <= 32 * c);
    try testPut(&ln, &sa, 0, 10 * c, pa);
    var s1: Snap = .{ .id = 1, .at = 8 * c, .base = pa.base, .end = pa.base + 10 * c, .buf = undefined, .part = pa.part };
    try ln.snaps.append(gpa, &s1);
    try k.keep(1, pa.id, 8 * c);
    Lanes.releaseFn(&ln, &sa);
    try std.testing.expectEqual(@as(usize, 0), k.planner.lives.items.len);
    // its next turn resumes it in place (the extent grows into its slack: the planner's kept end follows)
    var sb = testStream("b", &s1);
    const pb = try ln.placeParts(&k, &sb, 12 * c, 1, 9 * c);
    try std.testing.expect(pb.kept == &s1 and !pb.moved and !sb.reuse_failed);
    try std.testing.expectEqual(s1.base, pb.base);
    try std.testing.expectEqual(pa.base + 12 * c, k.planner.keptAt(1).?.end);
    try testPut(&ln, &sb, 1, 12 * c, pb);
    try std.testing.expectEqual(@as(usize, 0), dev.copies); // (in place: no transfer)
    // a long stream takes the other part; the conversation ends; a request that needs part 0 whole gives up the state
    var sc = testStream("c", null);
    const pc = try ln.placeParts(&k, &sc, 30 * c, 2, 30 * c);
    try std.testing.expect(pc.part != pb.part);
    try testPut(&ln, &sc, 2, 30 * c, pc);
    Lanes.releaseFn(&ln, &sb);
    var sd = testStream("d", null);
    const pd = try ln.placeParts(&k, &sd, 30 * c, 1, 30 * c);
    try std.testing.expectEqual(pb.part, pd.part);
    try std.testing.expect(s1.stale); // (kvStale: the planner's stale op)
    try std.testing.expect(!ln.usable(&s1, 9 * c, 0));
    // a waiting request is counted once and forgotten when the host gives it up
    var se = testStream("e", null);
    try std.testing.expectError(error.ContextFull, ln.placeParts(&k, &se, 20 * c, 0, 20 * c));
    try std.testing.expectEqual(@as(usize, 1), k.waiting.items.len);
    Lanes.releaseFn(&ln, &se);
    try std.testing.expectEqual(@as(usize, 0), k.waiting.items.len);
    try testPut(&ln, &sd, 1, 30 * c, pd);
    Lanes.releaseFn(&ln, &sc);
    Lanes.releaseFn(&ln, &sd);
    try std.testing.expectEqual(@as(usize, 0), k.planner.lives.items.len);
}

test "TF_DS_KV_SHARD lanes: a live move rewrites the moved Lane and the Snaps inside it" {
    const c = model.chunk_rows;
    const gpa = std.testing.allocator;
    var m: Model = undefined;
    var ln = testLanes(&m);
    defer ln.snaps.deinit(gpa);
    defer ln.streams.deinit(gpa);
    var dev: TestDev = .{};
    var k = try kv_lanes.Kv.init(gpa, .{ .cap = 64 * c, .parts = 2, .carry_bytes = 720 }, .{ .twins = false }, dev.dev(), .{ .ctx = &ln, .stale = Lanes.kvStale, .moved = Lanes.kvMoved });
    defer k.deinit();
    ln.kv = &k;
    var sx = testStream("x", null);
    const px = try ln.placeParts(&k, &sx, 14 * c, 0, 14 * c);
    try testPut(&ln, &sx, 0, 14 * c, px);
    var sz = testStream("z", null);
    const pz = try ln.placeParts(&k, &sz, 10 * c, 1, 10 * c);
    try testPut(&ln, &sz, 1, 10 * c, pz);
    try std.testing.expect(px.part != pz.part);
    var s2: Snap = .{ .id = 2, .at = 2 * c, .base = px.base, .end = px.base + 14 * c, .buf = undefined, .part = px.part };
    try ln.snaps.append(gpa, &s2);
    try k.keep(2, px.id, 2 * c);
    try k.decodeStart(px.id);
    try k.decodeStart(pz.id);
    try k.round(&.{ .{ .id = px.id, .valid = 2 * c }, .{ .id = pz.id, .valid = 3 * c } });
    // a 24-block request fits neither part: x (two blocks used) moves, with its kept state
    var sw = testStream("w", null);
    const pw = try ln.placeParts(&k, &sw, 24 * c, 2, 24 * c);
    const lx = ln.streams.get(&sx).?;
    try std.testing.expectEqual(pz.part, lx.part);
    try std.testing.expect(lx.base != px.base and lx.gen != px.gen);
    try std.testing.expectEqual(lx.base + 14 * c, lx.end);
    try std.testing.expectEqual(lx.base, s2.base);
    try std.testing.expectEqual(lx.part, s2.part);
    try std.testing.expectEqual(px.part, pw.part);
    try std.testing.expectEqual(@as(usize, 1), dev.copies);
    try testPut(&ln, &sw, 2, 24 * c, pw);
    // the next round names the moved extent's generation (a follower checks it)
    try std.testing.expectEqual(k.planner.lives.items[k.planner.liveIndex(lx.id).?].gen, lx.gen);
}

/// A window of the pending row and `n - 1` host drafts at the stream's cache length (verifyFn's input).
fn testWindow(s: *lanes.Stream, positions: []u64, tokens: []const u32) be.Window {
    for (positions, 0..) |*p, r| p.* = s.cache_len + 1 + r;
    return .{ .stream = s, .pending = 1, .held = 0, .tokens = tokens, .parents = null, .positions = positions[0 .. 1 + tokens.len] };
}

test "TF_DS_KV_SHARD lanes: a round's windows reach the follower with part and generation; a move right after a round crossing a block copies its rows; the old generation is refused" {
    const c = model.chunk_rows;
    const gpa = std.testing.allocator;
    var m: Model = undefined;
    m.dr = null;
    var ln = testLanes(&m);
    defer ln.snaps.deinit(gpa);
    defer ln.streams.deinit(gpa);
    // rank 0's Kv with an in-process follower (kv_lanes.Pair), its hooks the lanes'
    const pr = try kv_lanes.Pair.initWith(gpa, .{ .cap = 64 * c, .parts = 2, .carry_bytes = 720 }, .{ .twins = false }, .{ .ctx = &ln, .stale = Lanes.kvStale, .moved = Lanes.kvMoved });
    defer pr.deinit();
    ln.kv = &pr.kv;
    var sx = testStream("x", null);
    const px = try ln.placeParts(&pr.kv, &sx, 14 * c, 0, 14 * c);
    try testPut(&ln, &sx, 0, 14 * c, px);
    var sz = testStream("z", null);
    const pz = try ln.placeParts(&pr.kv, &sz, 10 * c, 1, 10 * c);
    try testPut(&ln, &sz, 1, 10 * c, pz);
    // x's round starts 3 rows before its second block ends and writes 6 rows into its third
    sx.cache_len = 2 * c - 3;
    sx.drafts = false;
    sz.cache_len = 3 * c;
    sz.drafts = false;
    var pos: [2][window_rows]u64 = undefined;
    const drafts = [_]u32{ 2, 3, 4, 5, 6 };
    const windows = [_]be.Window{ testWindow(&sx, &pos[0], &drafts), testWindow(&sz, &pos[1], drafts[0..1]) };
    var ids: [max_streams][max_rows]i32 = undefined;
    var wins: [max_streams]Win = undefined;
    try ln.roundWins(&windows, &ids, &wins);
    try std.testing.expectEqual(@as(usize, 2 * c + 3), pr.kv.planner.lives.items[pr.kv.planner.liveIndex(px.id).?].valid);
    try std.testing.expectEqual(@as(usize, 3 * c + 2), pr.kv.planner.lives.items[pr.kv.planner.liveIndex(pz.id).?].valid);
    try pr.same(); // (the first rounds' untwin plans reached the follower)
    // the verify frame's windows as the follower reads and checks them
    var w: Wire = .{};
    defer w.deinit(gpa);
    for (wins[0..2]) |x| try writeWin(&w, gpa, x, true);
    var r: Reader = .{ .b = w.buf.items };
    var got: std.ArrayList(i32) = .empty;
    defer got.deinit(gpa);
    var old_x: Win = undefined;
    for (0..2) |k| {
        const x = try readWin(&r, gpa, &got, true);
        try pr.fol.checkWin(x.slot, x.base, x.end, @intCast(x.part), x.gen);
        if (k == 0) old_x = x;
    }
    // a 24-block request fits neither part: x moves with every row the round wrote (whole blocks: 3, not 2)
    var sw = testStream("w", null);
    const pw = try ln.placeParts(&pr.kv, &sw, 24 * c, 2, 24 * c);
    try testPut(&ln, &sw, 2, 24 * c, pw);
    try std.testing.expectEqual(@as(usize, 1), pr.dev0.copies.items.len);
    try std.testing.expectEqual(@as(usize, 3 * c), pr.dev0.copies.items[0][2]);
    try std.testing.expectEqualSlices([3]usize, pr.dev0.copies.items, pr.dev1.copies.items);
    try pr.same();
    // the follower refuses a round naming x's old extent, and takes the next one at the new generation
    try std.testing.expectError(error.StaleExtent, pr.fol.checkWin(old_x.slot, old_x.base, old_x.end, @intCast(old_x.part), old_x.gen));
    sx.cache_len += 6;
    const next = [_]be.Window{testWindow(&sx, &pos[0], drafts[0..1])};
    try ln.roundWins(&next, &ids, &wins);
    try std.testing.expect(wins[0].gen != old_x.gen and wins[0].base != old_x.base);
    try pr.fol.checkWin(wins[0].slot, wins[0].base, wins[0].end, @intCast(wins[0].part), wins[0].gen);
    for ([_]*lanes.Stream{ &sx, &sz, &sw }) |s| Lanes.releaseFn(&ln, s);
    try pr.same();
    try std.testing.expectEqual(@as(usize, 0), pr.fol.planner.?.lives.items.len);
}

test "TF_DS_KV_SHARD lanes: a prompt pass failing after its placement (prefillFn's errdefer) frees the extent on both ranks" {
    const c = model.chunk_rows;
    const gpa = std.testing.allocator;
    var m: Model = undefined;
    var ln = testLanes(&m);
    defer ln.snaps.deinit(gpa);
    defer ln.streams.deinit(gpa);
    const pr = try kv_lanes.Pair.initWith(gpa, .{ .cap = 64 * c, .parts = 2, .carry_bytes = 720 }, .{}, .{ .ctx = &ln, .stale = Lanes.kvStale, .moved = Lanes.kvMoved });
    defer pr.deinit();
    ln.kv = &pr.kv;
    var sa = testStream("a", null);
    const pa = try ln.placeParts(&pr.kv, &sa, 30 * c, 0, 30 * c);
    try pr.same();
    try std.testing.expect(pr.fol.planner.?.liveIndex(pa.id) != null);
    // (prefillFn's errdefer after placeParts: a fill chunk failed, the request cancelled)
    try pr.kv.release(pa.id);
    try pr.same();
    try std.testing.expectEqual(@as(usize, 0), pr.fol.planner.?.lives.items.len);
    // slot 0 and the whole part take the next request
    var sb = testStream("b", null);
    const pb = try ln.placeParts(&pr.kv, &sb, 30 * c, 0, 30 * c);
    try testPut(&ln, &sb, 0, 30 * c, pb);
    Lanes.releaseFn(&ln, &sb);
    try pr.same();
}

test "TF_DS_KV_SHARD lanes: a carried token's bytes are the owners' rows over whole blocks of every ratio, rounded up" {
    // this checkpoint's four kv sources (ratios 2, 2, 2, 1): (3/2 + 1) x 288 = 720, the index keys not sent
    const row = shard.comp_row_bytes;
    const idx = shard.idx_row_bytes;
    try std.testing.expectEqual(@as(usize, 720), carryBytes(&.{ .{ .ratio = 2, .comp_row = row, .idx_row = idx }, .{ .ratio = 2, .comp_row = row, .idx_row = idx }, .{ .ratio = 2, .comp_row = row, .idx_row = idx }, .{ .ratio = 1, .comp_row = row, .idx_row = idx } }));
    // ratios that do not divide the row: 72 + 2.25 a token rounds up to 75 (per-layer integer division said 74)
    try std.testing.expectEqual(@as(usize, 75), carryBytes(&.{ .{ .ratio = 4, .comp_row = row, .idx_row = idx }, .{ .ratio = 128, .comp_row = row, .idx_row = 0 } }));
    // the spill tier's owner_sharded layout of the checkpoint stores the same bytes a token for its part's points
    // (native.openPair refuses a start where the two differ)
    const config = @import("config.zig");
    var why: config.Why = .{};
    const cfg = try config.parse(std.testing.allocator, config.test_config, &why);
    const lay = try spill_tier_state.StateLayout.fromConfig(&cfg, spill_tier_state.Geometry.of(&cfg, model.chunk_rows, 16, 64), .owner_sharded);
    try std.testing.expectEqual(@as(usize, 720), lay.owner_token_bytes);
}

/// A byte-array device for a follower's spill side in the composite's tests (no copy is made there: only the store
/// opens at the agreement and the handlers answer).
const MiniDev = struct {
    pub const Event = u32;
    pub fn blockPlane(_: MiniDev, _: spill_tier_state.Plane) u64 {
        return 4096;
    }
    pub fn slotPlane(_: MiniDev, _: spill_tier_state.Plane, _: usize) u64 {
        return 4096;
    }
    pub fn capacity(_: MiniDev) usize {
        return 64 * model.chunk_rows;
    }
    pub fn slots(_: MiniDev) usize {
        return 4;
    }
    pub fn d2h(_: MiniDev, _: []u8, _: u64) !void {}
    pub fn h2d(_: MiniDev, _: u64, _: []const u8) !void {}
    pub fn fill(_: MiniDev, _: u64, _: u8, _: usize) !void {}
    pub fn record(_: MiniDev, _: u32) !void {}
    pub fn done(_: MiniDev, _: u32) bool {
        return true;
    }
    pub fn wait(_: MiniDev, _: u32) void {}
};
const spill_tier_state = @import("spill_state.zig");
const MiniSpill = spill_tier.Follower(MiniDev);

fn miniFx(rank: u8) fingerprint.Exchange {
    var x: fingerprint.Exchange = .{ .common = @splat(3), .rank = @splat(20 + rank) };
    @memset(&x.fields, .{ .id = 0, .scope = .common, .digest = @splat(0) });
    return x;
}

/// The follower side of the composite test: its spill side (an owner-sharded store on TF_SPILL_TEST_DIR, opened at the
/// agreement), its planner's Follower and the one rank_wire Follower over both, on its own thread.
const CompositePeer = struct {
    port: u16,
    cfg: parts.Config,
    root: [:0]const u8,
    err: ?anyerror = null,
    spill_opened: bool = false,
    has_answered: bool = false,
    digest: [32]u8 = undefined,

    fn run(p: *CompositePeer) void {
        p.loop() catch |e| {
            p.err = e;
        };
    }

    fn loop(p: *CompositePeer) !void {
        const gpa = std.testing.allocator;
        var l = try link.Link.connect(std.testing.io, .{ 127, 0, 0, 1 }, p.port, 10);
        defer l.close();
        const shapes = [_]spill_tier_state.LayerShape{ .{ .ratio = 2, .kv = true, .idx = true, .raw = true }, .{ .ratio = 1, .kv = true, .idx = true } };
        const raw = try spill_tier_state.StateLayout.init(&shapes, .{ .block_tokens = model.chunk_rows, .window = 8, .ring_extra = 4, .raw_rows = 4, .head_dim = 64, .index_head_dim = 64 }, .owner_sharded);
        const layout = try raw.withParts(p.cfg.cap / 2);
        const settings: spill_tier.Settings = .{ .dir = p.root, .gib = 1, .min_free_gib = 0, .min_tokens = model.chunk_rows, .staging_bytes = 64 << 20, .readers = 1 };
        const plan = try spill_tier.stagingPlan(settings, &layout);
        const staging = try gpa.alignedAlloc(u8, .fromByteUnits(4096), plan.bytes());
        defer gpa.free(staging);
        const events = try gpa.alloc(u32, spill_tier.eventCount(plan));
        defer gpa.free(events);
        for (events, 0..) |*e, i| e.* = @intCast(i);
        const sf = try MiniSpill.create(gpa, std.testing.io, 1, miniFx(1), null, .{ .dev = .{}, .layout = layout, .gens = try spill_tier_state.Generations.init(gpa, p.cfg.cap, model.chunk_rows), .settings = settings, .max_tokens = @intCast(p.cfg.cap / 2), .staging = staging, .events = events });
        defer sf.destroy();
        var dev: kv_lanes.FakeDev = .{ .gpa = gpa };
        defer dev.deinit();
        const kf = try kv_lanes.Follower.init(gpa, 1, p.cfg, .{ .twins = false }, dev.dev());
        defer kf.deinit();
        kf.spill = followerSpillHooks(sf);
        const pf = try PairFollowerOf(MiniSpill).create(gpa, 1, miniFx(1), sf, kf);
        defer gpa.destroy(pf);
        const buf = try gpa.alloc(u8, rank_wire.max_frame);
        defer gpa.free(buf);
        while (true) {
            const bytes = try l.recv(buf);
            if (bytes.len == 0) break;
            try pf.onFrame(l, bytes);
            p.spill_opened = sf.side != null;
        }
        p.digest = kf.planner.?.digest();
    }
};

test "spill + shard: one rank_wire Follower serves both sides over loopback (agreement opens the spill store, shard ops reach the planner, spill asks the store)" {
    const gpa = std.testing.allocator;
    const c = model.chunk_rows;
    const core = @import("core");
    var path: [256]u8 = undefined;
    const root = try core.spill.fsio.testRoot(&path, "lanes-composite");
    const fd = try core.spill.fsio.freshDir(gpa, root);
    _ = std.c.close(fd);
    defer core.spill.fsio.dropDir(gpa, root);
    var b: [2]u8 = undefined;
    std.testing.io.random(&b);
    const port = 30000 + std.mem.readInt(u16, &b, .little) % 20000;
    const cfg: parts.Config = .{ .cap = 64 * c, .parts = 2, .carry_bytes = 720 };
    var peer: CompositePeer = .{ .port = port, .cfg = cfg, .root = root };
    const th = try std.Thread.spawn(.{}, CompositePeer.run, .{&peer});
    var joined = false;
    var l = try link.Link.listen(.{ 127, 0, 0, 1 }, port);
    defer {
        if (!joined) {
            l.send(&.{}) catch {};
            th.join();
        }
        l.close();
    }
    const Out = struct {
        l: link.Link,
        fn rw(ctx: *anyopaque, sub: []const u8) anyerror!void {
            const o: *@This() = @ptrCast(@alignCast(ctx));
            try o.l.send(sub);
        }
        fn sink(o: *@This()) rank_wire.Sink {
            return .{ .ctx = o, .send = rw };
        }
    };
    var out: Out = .{ .l = l };
    const links = [_]?link.Link{l};
    // rank 0: the pair's one Leader, agreed once, then the planner over it (Lanes.startKv's order)
    const lead = try gpa.create(rank_wire.Leader);
    defer gpa.destroy(lead);
    lead.* = rank_wire.Leader.init(2, 91, miniFx(0));
    _ = try lead.agree(out.sink(), &links);
    var dev0: kv_lanes.FakeDev = .{ .gpa = gpa };
    defer dev0.deinit();
    const Rec = struct {
        fn stale(_: *anyopaque, _: u64) void {}
        fn moved(_: *anyopaque, _: u64) void {}
    };
    var k = try kv_lanes.Kv.init(gpa, cfg, .{ .twins = false }, dev0.dev(), .{ .ctx = &dev0, .stale = Rec.stale, .moved = Rec.moved });
    defer k.deinit();
    try k.lead(.{ .ctx = &out, .rw = Out.rw }, &links, lead, 0, undefined);
    try k.start(); // shard_layout (answered by the planner side), shard_set, shard_check over the same Tracker
    // a spill ask between plans: the follower's spill side answers from its own store (opened at the agreement)
    var replies: [1]rank_wire.Frame = undefined;
    _ = try lead.ask(out.sink(), &links, 0, .{ .has = .{ .point = @splat(7), .compat = lead.compat(), .at = 2 * c, .blocks = 2, .layout = .owner_sharded, .part = 1 } }, &replies);
    try std.testing.expectEqual(rank_wire.Absence.missing, replies[0].msg.has_reply.answer);
    _ = try lead.post(out.sink(), replies[0].head.txn, .{ .abort = .{ .why = .presence, .rank = 1, .forget = false } });
    // a plan with a stage and a stale op (rank 0's pending write), interleaved with a spill post: one stream
    const a = try k.admit(1, 1, 0, 10 * c, null, false);
    try k.keep(500, a.id, 8 * c);
    try k.release(a.id);
    _ = try lead.post(out.sink(), 0, .{ .write_staged = .{ .point = @splat(9), .kept = 500, .upto = 0 } });
    const f1 = try k.admit(2, 2, 1, 32 * c, null, false);
    k.planner.setPending(500, true);
    const f2 = try k.admit(3, 3, 2, 30 * c, null, false);
    try std.testing.expect(k.planner.keptAt(500).?.stale);
    _ = try lead.ask(out.sink(), &links, 0, .{ .stats = .{ .set = .tier } }, &replies);
    try std.testing.expectEqual(rank_wire.StatsSet.tier, replies[0].msg.stats_reply.set);
    for ([_]u64{ f1.id, f2.id }) |id| try k.release(id);
    try k.check();
    try l.send(&.{});
    th.join();
    joined = true;
    try std.testing.expectEqual(@as(?anyerror, null), peer.err);
    try std.testing.expect(peer.spill_opened);
    try std.testing.expectEqualSlices(u8, &k.planner.digest(), &peer.digest);
}

test "spill + shard: the composite fails closed for a side this rank does not run" {
    const gpa = std.testing.allocator;
    var dev: kv_lanes.FakeDev = .{ .gpa = gpa };
    defer dev.deinit();
    const kf = try kv_lanes.Follower.init(gpa, 1, .{ .cap = 64 * model.chunk_rows, .parts = 2, .carry_bytes = 720 }, .{}, dev.dev());
    defer kf.deinit();
    const only_kv = try PairFollowerOf(MiniSpill).create(gpa, 1, miniFx(1), null, kf);
    defer gpa.destroy(only_kv);
    const h: rank_wire.Head = .{ .op = .has, .from = 0, .epoch = 1, .txn = 1, .seq = 2 };
    try std.testing.expectError(error.Unsupported, only_kv.has(h, .{ .point = @splat(1), .compat = @splat(0), .at = 2048, .blocks = 1, .layout = .owner_sharded, .part = 0 }));
    try std.testing.expectError(error.Unsupported, only_kv.writeStaged(h, .{ .point = @splat(1), .kept = 1, .upto = 0 }));
    try only_kv.agreed(.{ .common = @splat(0), .world = 2 }); // (no spill side: nothing to open)
    const none = try PairFollowerOf(MiniSpill).create(gpa, 1, miniFx(1), null, null);
    defer gpa.destroy(none);
    try std.testing.expectError(error.Unsupported, none.shardSet(h, .{ .version = parts.layout_version, .parts = 2, .part_rows = 32 * model.chunk_rows, .owner_epoch = 1 }));
}

test "spill + shard: an owner-sharded reserve lands only on the follower planner's own hold (base, part, generation)" {
    const gpa = std.testing.allocator;
    const c = model.chunk_rows;
    const cfg: parts.Config = .{ .cap = 64 * c, .parts = 2, .carry_bytes = 720 };
    var dev: kv_lanes.FakeDev = .{ .gpa = gpa };
    defer dev.deinit();
    const kf = try kv_lanes.Follower.init(gpa, 1, cfg, .{ .twins = false }, dev.dev());
    defer kf.deinit();
    const h: rank_wire.Head = .{ .op = .shard_set, .from = 0, .epoch = 1, .txn = 1, .seq = 2 };
    try kf.shardSet(h, .{ .version = parts.layout_version, .parts = 2, .part_rows = kf.cfg.partRows(), .owner_epoch = 1 });
    // rank 0's restore plan as the follower applies it: a hold of 8 blocks in part 1 for kept id 77
    const gen = kf.planner.?.next_gen;
    const hold: kv_lanes.WireOp = .{ .hold = .{ .id = 77, .part = 1, .base = 40 * c, .size = 8 * c, .gen = gen } };
    try kf.shardOps(h, .{ .owner_epoch = 2, .index = 0, .last = true, .ops = &.{hold} });
    // a spill side not yet agreed (no store): what passes the hold check reaches it and is refused there
    const shapes = [_]spill_tier_state.LayerShape{.{ .ratio = 1, .kv = true, .idx = true }};
    const raw = try spill_tier_state.StateLayout.init(&shapes, .{ .block_tokens = c, .window = 8, .ring_extra = 4, .raw_rows = 4, .head_dim = 64, .index_head_dim = 64 }, .owner_sharded);
    const layout = try raw.withParts(32 * c);
    const sf = try MiniSpill.create(gpa, std.testing.io, 1, miniFx(1), null, .{ .dev = .{}, .layout = layout, .gens = try spill_tier_state.Generations.init(gpa, cfg.cap, c), .settings = .{ .dir = "/nonexistent", .gib = 1 }, .max_tokens = @intCast(32 * c), .staging = &.{}, .events = &.{} });
    defer sf.destroy();
    const pf = try PairFollowerOf(MiniSpill).create(gpa, 1, miniFx(1), sf, kf);
    defer gpa.destroy(pf);
    const want: rank_wire.Reserve = .{ .point = @splat(5), .kept = 77, .slot = 0, .base = 40 * c, .size = 8 * c, .at = 6 * c, .blocks = 6, .generation = gen, .part = 1 };
    try std.testing.expectError(error.SpillNotAgreed, pf.reserve(h, want)); // (the hold matched)
    var other = want;
    other.generation = gen + 1;
    try std.testing.expectError(error.StaleExtent, pf.reserve(h, other));
    other = want;
    other.base = 48 * c;
    try std.testing.expectError(error.StaleExtent, pf.reserve(h, other));
    other = want;
    other.size = 9 * c; // (an extent rank 0 never held: the hold's size is the Reserve's)
    try std.testing.expectError(error.StaleExtent, pf.reserve(h, other));
    other = want;
    other.kept = 78;
    try std.testing.expectError(error.UnknownHold, pf.reserve(h, other));
    // a replicated reserve (generation 0) asks no planner
    other = want;
    other.generation = 0;
    try std.testing.expectError(error.SpillNotAgreed, pf.reserve(h, other));
}

test "a calibrated DSpark pass is charged once per drafted window" {
    var m: Model = undefined;
    m.capture = null;
    if (@hasField(Model, "loop_adapter")) m.loop_adapter = null;
    m.world = 1;
    m.streams = 1;
    m.copy_config = .{};
    m.hybrid_spark = false;
    m.eng.round_rows = 16;
    var dr: draft.Drafter = undefined;
    dr.n = 5;
    m.dr = dr;
    m.loop_verify_ms = &.{ 30, 31 };
    m.draft_costs = .{ .verify = &draft.r23_round_ms, .pass_ms = 2.0 };
    const ln = Lanes.init(std.testing.allocator, &m);
    const f = ln.facts();
    try std.testing.expectEqual(@as(f64, 0), f.mtp_step_ms);
    try std.testing.expectEqual(@as(?f64, 2.0), f.solo_head_overhead_ms);
    for (f.window_costs, 0..) |c, i|
        try std.testing.expectEqual(draft.r23_round_ms[i] + @as(f64, if (i == 0) 0 else 2), c.ms);
    for (f.shared_costs, 0..) |c, i| try std.testing.expectEqual(draft.r23_round_ms[i], c.ms);
    m.loop_adapter = @as(@import("loop.zig").Adapter, undefined);
    m.loop_adapter.?.is_zero = true;
    const loop_facts = Lanes.initDepth(std.testing.allocator, &m, 2);
    try std.testing.expectEqual(@as(f64, 33), loop_facts.facts().window_costs[2].ms);
    try std.testing.expectEqual(@as(f64, 31), loop_facts.facts().shared_costs[2].ms);
    m.dr = null;
    const plain = Lanes.initDepth(std.testing.allocator, &m, 1);
    for (plain.wc, 0..) |c, i| try std.testing.expectEqual(draft.r23_round_ms[i], c.ms);
}

test "suffix fill matches pending context AND the whole head, within both budgets" {
    const off = try SuffixFill.parse(null, null);
    try std.testing.expectEqual(@as(usize, 0), off.rows);
    try std.testing.expectEqual(@as(usize, 8), (try SuffixFill.parse("16", null)).match);
    try std.testing.expectError(error.BadSuffixFill, SuffixFill.parse("17", null));
    try std.testing.expectError(error.BadSuffixFill, SuffixFill.parse("16", "0"));
    try std.testing.expectError(error.BadSuffixFill, SuffixFill.parse("16", "17"));
    const f = try SuffixFill.parse("6", "2");
    const ctx = [_]u32{ 8, 9, 1, 2, 3, 4, 8, 9, 1, 5, 6, 8, 9 };
    // Skip the more recent divergent trunk (1,5), then cap to three copied rows.
    try std.testing.expectEqualSlices(u32, &.{ 3, 4, 8 }, f.tail(&ctx, &.{ 1, 2 }, 20));
    try std.testing.expectEqualSlices(u32, &.{3}, f.tail(&ctx, &.{ 1, 2 }, 4));
    for ([_][]const u32{ &.{}, &.{ 1, 7 } }) |trunk| try std.testing.expectEqual(0, f.tail(&ctx, trunk, 20).len);
    try std.testing.expectEqual(0, f.tail(&ctx, &.{ 1, 2 }, 3).len);
    try std.testing.expectEqual(0, off.tail(&ctx, &.{ 1, 2 }, 20).len);
    try std.testing.expectEqual(0, f.tail(ctx[0..1], &.{1}, 20).len);
}

test "a suffix proposal travels through the lane planner, keyed draws and prefix keep" {
    const a = std.testing.allocator;
    var m: Model = undefined;
    m.dr = null;
    var ln = testLanes(&m);
    defer ln.streams.deinit(a);
    try std.testing.expect(ln.backend().vtable.tree == null);
    ln.suffix_fill = try SuffixFill.parse("12", "2");
    var lookup = try lanes.SuffixLookup.init(a, .{ .ngram = 2, .min_match = 2 });
    defer lookup.deinit();
    var s = try lanes.Stream.init(a, .{ .id = "suffix", .prompt = &.{ 7, 8, 1, 2, 3, 4, 5, 6, 7 }, .max_new = 30, .proposer = lookup.proposer() });
    defer s.deinit(a);
    _ = try s.commit(a, &.{8});
    s.pending = 8;
    s.cache_len = s.context.items.len - 1;
    var lane: Lane = .{ .slot = 0, .base = 0, .end = 1024, .nheld = 2 };
    lane.held[0..2].* = .{ 1, 2 };
    lane.confs[0..2].* = .{ 1, 0 };
    try ln.streams.put(a, &s, lane);
    const backend = ln.backend();
    try std.testing.expectEqual(5, (try s.proposer.?.propose(s.context.items, 5)).len);
    s.next = (try backend.vtable.tree.?(backend.ptr, &s, a)).?;
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 3, 4, 5, 6, 7, 8 }, s.next.?.tokens.?);
    var odds: [8]f64 = undefined;
    try std.testing.expect(try backend.vtable.probabilities.?(backend.ptr, &s, &odds));
    var head: [2]f64 = undefined;
    survivals(lane.confs[0..2], &head);
    try std.testing.expectEqualSlices(f64, &head, odds[0..2]);
    try std.testing.expectEqual(head[1] * 0.94, odds[2]);

    var cfg = try lanes.Config.init(a, .{ .exact_width = 6 }, 16, 15);
    defer cfg.deinit(a);
    cfg.enter_match = 2;
    var clock: lanes.fake.FixedClock = .{};
    var engine = lanes.Engine.init(a, &cfg, backend, clock.clock());
    defer engine.deinit();
    const plan = try lanes.windows.plan(&engine, &s, null);
    const w = try lanes.windows.build(&engine, plan, false);
    try std.testing.expectEqual(@as(usize, 9), w.rows());
    try std.testing.expect(w.parents == null);
    var ids: [max_streams][max_rows]i32 = undefined;
    var wins: [max_streams]Win = undefined;
    try ln.roundWins(&.{w}, &ids, &wins);
    try std.testing.expectEqual(lookup.proposer().ptr, s.proposer.?.ptr);
    try std.testing.expectEqualSlices(i32, &.{ 8, 1, 2, 3, 4, 5, 6, 7, 8 }, wins[0].ids);

    const tokens = try lanes.windows.tokens(&engine, w, .{ .drafts = &.{}, .sampled = &.{} });
    const parents = try lanes.windows.rowParents(&engine, w);
    for ([_]?lanes.Sampling{ null, .{ .seed = 907, .temperature = 1.0, .top_k = 9 } }) |sample| {
        // Force a rejection at every possible depth and a fully accepted run.
        // Compare the committed target draws to serial calls at the same positions.
        for (0..w.rows()) |cut| {
            var picks: [9]u32 = undefined;
            var serial: [9]u32 = undefined;
            for (w.positions, 0..) |position, i| {
                var logits: [9]f32 = @splat(-80);
                if (i == cut or i + 1 == tokens.len) {
                    logits[0..2].* = .{ 2, 2 };
                    // Both plausible picks differ from the actual proposal at the cut.
                    if (i + 1 < tokens.len) logits[tokens[i + 1]] = -80;
                } else logits[tokens[i + 1]] = 80;
                picks[i] = try draw(&logits, position, sample);
                serial[i] = try draw(&logits, s.cache_len + 1 + i, sample);
            }
            const path = try lanes.accept.acceptPath(a, tokens, parents, &picks);
            defer a.free(path);
            try std.testing.expectEqual(cut + 1, path.len);
            try backend.keep(&.{w}, &.{path});
            try std.testing.expectEqualSlices(u32, serial[0..cut], tokens[1..][0..cut]);
            try std.testing.expectEqual(serial[cut], picks[path[path.len - 1]]);
        }
    }
    // A genuine sibling must never reach ring scatter.
    var tree = w;
    tree.parents = &.{ -1, 0, 0, 2, 3, 4, 5, 6, 7 };
    try std.testing.expectError(error.NonLinearVerifyWindow, ln.roundWins(&.{tree}, &ids, &wins));
    // Cancel with the proposal still queued, before verify restored the lookup.
    s.next = (try backend.vtable.tree.?(backend.ptr, &s, a)).?;
    try std.testing.expect(s.proposer == null);
    backend.release(&s);
    try std.testing.expectEqual(lookup.proposer().ptr, s.proposer.?.ptr);
}

test "Hybrid Spark indexed predictions preserve greedy and keyed sampled targets through a rejected copy" {
    const Fixture = struct {
        target: lanes.fake.Fake,
        backend: Lanes,
        widths: std.ArrayList(usize) = .empty,

        fn bound(ptr: *anyopaque, stream: *lanes.Stream) usize {
            const target: *lanes.fake.Fake = @ptrCast(@alignCast(ptr));
            const fx: *@This() = @alignCast(@fieldParentPtr("target", target));
            return Lanes.copyRoom(&fx.backend, stream);
        }

        fn observe(ptr: *anyopaque, _: usize, w: be.Window, o: be.Verified) void {
            const fx: *@This() = @ptrCast(@alignCast(ptr));
            if (!w.indexed_copy) return;
            fx.widths.appendAssumeCapacity(w.rows());
            if (fx.backend.copy_prices != null) fx.backend.streams.getPtr(w.stream).?.copy_policy.observe(w.tokens, o.sampled);
        }
    };
    const a = std.testing.allocator;
    var prompt_ids: [80]u32 = undefined;
    for (&prompt_ids, 0..) |*t, i| t.* = @intCast(i + 100);
    const draws = 160;
    for ([_]?lanes.Sampling{ null, .{ .seed = 19, .temperature = 0.8, .top_p = 0.91 } }) |sampler| {
        var prediction: [prompt_ids.len + draws]u32 = undefined;
        @memcpy(prediction[0..prompt_ids.len], &prompt_ids);
        for (prompt_ids.len..prediction.len) |i| prediction[i] = lanes.fake.next(prediction[0..i], sampler, i);
        const serial = prediction[prompt_ids.len..].*;
        prediction[prompt_ids.len + 12] += 1000;
        var stock: [draws]usize = undefined;
        var stock_n: usize = 0;
        for (0..3) |variant| { // stock matcher, explicit off, enabled
            var m: Model = undefined;
            m.request_cap = 8192;
            var fx: Fixture = .{ .target = .{ .gpa = a }, .backend = .{ .gpa = a, .m = &m, .peer = null, .solo_copy = .{ .rows = 48, .match = 8 } } };
            defer fx.target.deinit();
            defer fx.backend.streams.deinit(a);
            defer fx.widths.deinit(a);
            try fx.widths.ensureTotalCapacity(a, draws);
            if (variant == 2) fx.backend.copy_prices = hybrid.verifyPrices(&.{ 20, 20.25 });
            fx.target.verify_hook = .{ .ptr = &fx, .call = Fixture.observe };
            var backend = fx.target.backend();
            var vt = backend.vtable.*;
            if (variant != 0) vt.copy_room = Fixture.bound;
            backend.vtable = &vt;
            var cfg = try lanes.Config.init(a, .{ .mtp = true, .speculate = true, .drafts = 4, .hidden_rows = true, .batch_rows = 48, .draft_streams = true, .solo_copy = fx.backend.solo_copy }, 16, 15);
            defer cfg.deinit(a);
            cfg.pipelined = false;
            var clock: lanes.fake.FixedClock = .{};
            var engine = lanes.Engine.init(a, &cfg, backend, clock.clock());
            defer engine.deinit();
            var stream = try lanes.Stream.init(a, .{ .id = "copy", .prompt = &prompt_ids, .max_new = draws, .prediction = &prediction, .sampling = sampler });
            defer stream.deinit(a);
            try fx.backend.streams.put(a, &stream, .{ .slot = 0, .base = 0, .end = 8192 });
            try engine.addStream(&stream);
            while (engine.activeCount() > 0) try engine.step();
            try std.testing.expectEqualSlices(u32, &serial, stream.emitted());
            try std.testing.expect(fx.widths.items.len > 0);
            switch (variant) {
                0 => {
                    stock_n = fx.widths.items.len;
                    @memcpy(stock[0..stock_n], fx.widths.items);
                    try std.testing.expectEqual(16, stock[0]);
                },
                1 => try std.testing.expectEqualSlices(usize, stock[0..stock_n], fx.widths.items),
                else => try std.testing.expectEqual(48, fx.widths.items[0]),
            }
        }
    }
}

test "wide TP2 copy frames rebuild identical rows after full, partial and zero accepts" {
    const a = std.testing.allocator;
    var seqs: [2][max_streams]std.ArrayList(i32) = @splat(@splat(.empty));
    defer for (&seqs) |*rank| for (rank) |*seq| seq.deinit(a);
    var built: [2]Built = .{ .{}, .{} };
    var wire: Wire = .{};
    defer wire.deinit(a);
    var ids: [max_rows]i32 = undefined;
    var recvd: std.ArrayList(i32) = .empty;
    defer recvd.deinit(a);
    for ([_]u8{ 1, 2 }) |depth| {
        const params: LoopRunParams = .{ .depth = depth };
        const slot = 1;
        var start: usize = 173; // wrap the 176-row SWA and the 64-row compressor ring
        for (&seqs) |*rank| {
            try rank[slot].resize(a, start);
            @memset(rank[slot].items, 0);
        }
        for (17..max_rows + 1) |width| for ([_]usize{ 1, width / 2, width }) |keep| {
            for (ids[0..width], 0..) |*id, r| id.* = @intCast(start + r + keep);
            const w: Win = .{ .slot = slot, .base = 8192, .end = 16384, .start = start, .ids = ids[0..width], .absorb = true, .part = 1, .gen = 17 };
            try wire.begin(a, .copy_verify, start);
            try wire.int(a, u32, 1);
            try writeWin(&wire, a, w, true);
            if (depth > 1) try wire.loopParams(a, params);
            var reader: Reader = .{ .b = wire.buf.items };
            try std.testing.expectEqual(@backingInt(Kind.copy_verify), try reader.int(u8));
            try std.testing.expectEqual(start, try reader.int(u64));
            try std.testing.expectEqual(1, try reader.int(u32));
            const peer = try readWin(&reader, a, &recvd, true);
            try std.testing.expectEqualDeep(params, try reader.loopParams());
            try std.testing.expectEqual(reader.b.len, reader.at);
            try std.testing.expectEqual(w.gen, peer.gen);
            const left = try built[0].build(a, &seqs[0], &.{w});
            const right = try built[1].build(a, &seqs[1], &.{peer});
            try std.testing.expectEqualSlices(i64, left.pos, right.pos);
            try std.testing.expectEqualSlices(i64, left.ids, right.ids);
            try std.testing.expectEqualSlices(i64, left.parts.?, right.parts.?);
            try std.testing.expectEqualSlices(i32, left.windows.?[0].seq, right.windows.?[0].seq);
            try std.testing.expectEqualSlices(i32, ids[0..width], right.windows.?[0].seq[start..]);
            start += keep;
        };
    }
}

test "graph padding stays within the bucket and extent and never absorbs synthetic rows" {
    const a = std.testing.allocator;
    var seqs: [max_streams]std.ArrayList(i32) = @splat(.empty);
    defer for (&seqs) |*s| s.deinit(a);
    const tokens = [_]i32{ 10, 11, 12, 13, 14, 15 };
    var wins: [3]Win = undefined;
    wins[0] = .{ .slot = 1, .base = 2048, .end = 4096, .start = 0, .ids = tokens[0..4], .absorb = true };
    wins[1] = .{ .slot = 0, .base = 0, .end = 2048, .start = 143, .ids = tokens[0..5], .absorb = true };
    try seqs[0].appendNTimes(a, 91, 143);
    var b: Built = .{};
    for (1..5) |n| {
        wins[1].ids = tokens[0..n];
        if (n == 4) {
            try std.testing.expect(graphPadding(wins[0..2], 16, 2048) == null);
            continue;
        }
        wins[2] = graphPadding(wins[0..2], 16, 2048).?;
        const rows = try b.build(a, &seqs, &wins);
        try std.testing.expectEqual(8, rows.ids.len);
        try std.testing.expectEqualSlices(i64, &.{ 10, 11, 12, 13 }, rows.ids[0..4]);
        try std.testing.expectEqualSlices(i32, tokens[0..n], b.wins[1].seq[143..]);
        try std.testing.expectEqualSlices(bool, &.{ true, true, false }, b.absorb[0..3]);
        for (rows.pos[4..], 143..) |pos, expected| try std.testing.expectEqual(@as(i64, @intCast(expected)), pos);
    }
    // Resume after accepting just the pending token, across the 144-row wrap.
    wins[1].start = 144;
    wins[1].ids = tokens[4..];
    const next = try b.build(a, &seqs, wins[1..2]);
    try std.testing.expectEqualSlices(i64, &.{ 14, 15 }, next.ids);
    try std.testing.expectEqualSlices(i32, &.{ 10, 14, 15 }, next.windows.?[0].seq[143..]);
    try std.testing.expect(graphPadding(wins[0..1], 16, 2048) == null);
    try std.testing.expect(graphPadding(wins[0..2], 6, 2048) == null);
    wins[1].end = 148;
    try std.testing.expect(graphPadding(wins[0..2], 16, 2048) == null);
    wins[1].end = 2048;
    wins[1].start = 1022;
    try std.testing.expect(graphPadding(wins[0..2], 16, 2048) == null);
}

test "verify groups use the full loop tuple and write each draw to its caller's buffer" {
    const Probe = struct {
        sizes: [4]usize = @splat(0),
        count: usize = 0,
        original: []const be.Window,

        fn verifyGroup(self: *@This(), params: LoopRunParams, windows: []const be.Window, wins: *[max_streams]Win, out: []be.Verified) !void {
            if (windows.len == self.original.len) try std.testing.expectEqual(self.original.ptr, windows.ptr);
            for (windows, wins[0..windows.len], out) |w, win, o| {
                try std.testing.expectEqual(params, win.loop_params);
                try std.testing.expectEqual(w.pending, win.slot);
                o.sampled[0] = 100 + w.pending;
            }
            self.sizes[self.count] = windows.len;
            self.count += 1;
        }
    };
    const t2: lanes.stream.LoopRunParams = .{ .depth = 2 };
    const pushed: lanes.stream.LoopRunParams = .{ .depth = 2, .cd_omega = 0.3 };
    var m: Model = undefined;
    m.dr = null;
    var ln = testLanes(&m);
    defer ln.streams.deinit(ln.gpa);
    var streams: [4]lanes.Stream = undefined;
    var ids: [max_streams][max_rows]i32 = undefined;
    var windows: [4]be.Window = undefined;
    var wins: [max_streams]Win = undefined;
    var draws: [4]u32 = undefined;
    var out: [4]be.Verified = undefined;
    for (&windows, &out, 0..) |*w, *o, i| {
        w.* = .{ .stream = &streams[i], .pending = @intCast(i), .held = 0, .tokens = &.{}, .parents = null, .positions = &.{1} };
        streams[i].cache_len = 0;
        try ln.streams.put(ln.gpa, &streams[i], .{ .slot = i, .base = i * 16, .end = (i + 1) * 16 });
        o.* = .{ .sampled = draws[i..][0..1], .drafts = &.{} };
    }
    const Case = struct { params: [4]lanes.stream.LoopRunParams, sizes: []const usize };
    for ([_]Case{
        .{ .params = @splat(.{}), .sizes = &.{4} },
        .{ .params = .{ t2, .{ .depth = 2, .cd_space = .logits, .cd_margin = 0.9 }, t2, t2 }, .sizes = &.{4} },
        .{ .params = .{ pushed, .{ .depth = 2, .cd_omega = 0.3, .cd_space = .logits, .cd_margin = 0.2 }, pushed, .{ .depth = 2, .cd_omega = 0.3, .cd_space = .logits, .cd_margin = 0.5 } }, .sizes = &.{ 2, 1, 1 } },
        .{ .params = @splat(t2), .sizes = &.{4} },
        .{ .params = .{ .{ .cd_omega = 0.3, .cd_ref = .first }, .{}, .{ .cd_ref = .first }, .{} }, .sizes = &.{4} },
        .{ .params = .{ t2, .{ .depth = 2, .cd_ref = .first }, t2, t2 }, .sizes = &.{4} },
        .{ .params = .{ t2, .{}, t2, .{} }, .sizes = &.{ 2, 2 } },
        .{ .params = .{ .{}, t2, pushed, .{ .depth = 2, .cd_omega = 0.3, .cd_ref = .first } }, .sizes = &.{ 1, 1, 1, 1 } },
    }) |case| {
        var probe: Probe = .{ .original = &windows };
        @memset(&draws, 0);
        for (case.params, &streams) |params, *stream| ln.streams.getPtr(stream).?.loop_params = try streamLoopParams(params, 4);
        try ln.roundWins(&windows, &ids, &wins);
        try verifyGroups(&probe, &windows, &wins, &out);
        try std.testing.expectEqualSlices(usize, case.sizes, probe.sizes[0..probe.count]);
        try std.testing.expectEqualSlices(u32, &.{ 100, 101, 102, 103 }, &draws);
    }
}

test "r34 adaptive loop depth downshifts post-think and short-think windows without splitting active x4 batches" {
    const gpa = std.testing.allocator;
    const t2: LoopRunParams = .{ .depth = 2 };
    const t1: LoopRunParams = .{};
    const st2: lanes.stream.LoopRunParams = .{ .depth = 2 };

    // checkVerifyParams allows active T=2 slot -> T=1 downshift, still rejects T=1 -> T=2 or mismatched cd_omega
    const slots = [_]LoopRunParams{ t2, t1 };
    const w0: Win = .{ .slot = 0, .base = 0, .end = 16, .start = 0, .absorb = false, .ids = &.{1} };
    const w1: Win = .{ .slot = 1, .base = 16, .end = 32, .start = 0, .absorb = false, .ids = &.{1} };
    try checkVerifyParams(&slots, &.{w0}, t2);
    try checkVerifyParams(&slots, &.{w0}, t1);
    try std.testing.expectError(error.LoopParamsMismatch, checkVerifyParams(&slots, &.{w1}, t2));
    try std.testing.expectError(error.LoopParamsMismatch, checkVerifyParams(&slots, &.{w0}, .{ .depth = 2, .cd_omega = 0.3 }));

    var m: Model = undefined;
    m.dr = null;
    var ln = testLanes(&m);
    defer ln.streams.deinit(ln.gpa);

    var s0 = try lanes.Stream.init(gpa, .{ .id = "s0", .prompt = &.{1}, .max_new = 32, .loop_params = st2, .think_collapse_guard = false, .think_close = &.{128822}, .think_end = 128822 });
    defer s0.deinit(gpa);
    var s1 = try lanes.Stream.init(gpa, .{ .id = "s1", .prompt = &.{1}, .max_new = 32, .loop_params = st2, .think_collapse_guard = true, .think_close = &.{128822}, .think_end = 128822 });
    defer s1.deinit(gpa);
    try ln.streams.put(ln.gpa, &s0, .{ .loop_params = t2, .slot = 0, .base = 0, .end = 64 });
    try ln.streams.put(ln.gpa, &s1, .{ .loop_params = t2, .slot = 1, .base = 64, .end = 128 });

    var ids: [max_streams][max_rows]i32 = undefined;
    var wins: [max_streams]Win = undefined;

    // 1. Unguarded stream (think_open=false initially!) with think_only=true MUST STAY T=2 until </think> (128822) is emitted!
    try std.testing.expect(!s0.think_open);
    ln.loop_think_only = true;
    const w_single = [_]be.Window{.{ .stream = &s0, .pending = 1, .held = 0, .tokens = &.{}, .parents = null, .positions = &.{1} }};
    try ln.roundWins(&w_single, &ids, &wins);
    try std.testing.expectEqual(t2, wins[0].loop_params);

    // Price opening requests as the subsequent verify will see them.
    const lane0 = ln.streams.getPtr(&s0).?;
    ln.loop_min_think_tokens = 1;
    try std.testing.expect(!ln.needsLoop(lane0, &s0, null));
    try std.testing.expect(ln.needsLoop(lane0, &s0, 10));
    try std.testing.expect(!ln.needsLoop(lane0, &s0, 128822));
    try std.testing.expect(!lane0.saw_think_end);

    // 2. min_think_tokens=3 -> emitted < 3 stays T=1, emitted >= 3 (before </think>) escalates to T=2
    ln.loop_min_think_tokens = 3;
    try ln.roundWins(&w_single, &ids, &wins);
    try std.testing.expectEqual(t1, wins[0].loop_params);
    try s0.context.appendSlice(gpa, &.{ 10, 11, 12 });
    try ln.roundWins(&w_single, &ids, &wins);
    try std.testing.expectEqual(t2, wins[0].loop_params);

    // 3. Mixed batch: s0 needs T=2 (emitted=3, no </think> yet), s1 eligible for T=1 (emitted=0) -> no split!
    const w_pair = [_]be.Window{
        .{ .stream = &s0, .pending = 1, .held = 0, .tokens = &.{}, .parents = null, .positions = &.{1} },
        .{ .stream = &s1, .pending = 2, .held = 0, .tokens = &.{}, .parents = null, .positions = &.{1} },
    };
    try ln.roundWins(&w_pair, &ids, &wins);
    try std.testing.expectEqual(t2, wins[0].loop_params);
    try std.testing.expectEqual(t2, wins[1].loop_params);

    // 4. Once s0 actually emits </think> (128822), both streams downshift together into a single T=1 pass!
    try s0.context.append(gpa, 128822);
    try ln.roundWins(&w_pair, &ids, &wins);
    try std.testing.expectEqual(t1, wins[0].loop_params);
    try std.testing.expectEqual(t1, wins[1].loop_params);

    // 5. Flags off -> always stays T=2 even after </think>
    ln.loop_think_only = false;
    ln.loop_min_think_tokens = 0;
    try ln.roundWins(&w_single, &ids, &wins);
    try std.testing.expectEqual(t2, wins[0].loop_params);
}

test "auto-only depth follows one stream across solo and mixed rounds without changing explicit depths" {
    try std.testing.expect(!loopFlag(null) and !loopFlag("0"));
    try std.testing.expect(loopFlag("1") and loopFlag("true"));
    var m: Model = undefined;
    m.dr = null;
    var ln = testLanes(&m);
    defer ln.streams.deinit(ln.gpa);
    ln.loop_think_only = true;
    ln.loop_min_think_tokens = 2;
    ln.loop_auto_only = true;
    var streams: [4]lanes.Stream = undefined;
    var windows: [4]be.Window = undefined;
    var ids: [max_streams][max_rows]i32 = undefined;
    var wins: [max_streams]Win = undefined;
    const depths = [_]u8{ 2, 2, 3, 1 };
    for (depths, &streams, &windows, 0..) |depth, *s, *w, i| {
        s.* = try lanes.Stream.init(ln.gpa, .{
            .id = "depth",
            .prompt = &.{1},
            .max_new = 32,
            .loop_params = .{ .depth = depth },
            .loop_auto = i == 0,
            .think_end = 91,
        });
        w.* = .{ .stream = s, .pending = 1, .held = 0, .tokens = &.{}, .parents = null, .positions = &.{1} };
        try ln.streams.put(ln.gpa, s, .{ .slot = i, .base = i * 64, .end = (i + 1) * 64, .loop_params = .{ .depth = depth } });
    }
    defer for (&streams) |*s| s.deinit(ln.gpa);
    const auto = &streams[0];
    const l = ln.streams.getPtr(auto).?;
    try auto.context.append(ln.gpa, 10);
    try streams[2].context.append(ln.gpa, 91);
    try ln.roundWins(windows[0..1], &ids, &wins);
    try std.testing.expectEqual(1, wins[0].loop_params.depth);
    // The divergence is sticky even when decode checkpointing is off.
    try std.testing.expect(l.mixed_depth and !auto.can_keep_decoded);
    try std.testing.expectEqual(2, l.loop_params.depth);
    try ln.roundWins(&windows, &ids, &wins);
    try std.testing.expectEqual(1, wins[0].loop_params.depth);
    try std.testing.expectEqual(0, ln.streams.getPtr(&streams[2]).?.think_scan_pos);
    try auto.context.append(ln.gpa, 11);
    try ln.roundWins(&windows, &ids, &wins);
    try std.testing.expectEqual(2, wins[0].loop_params.depth);
    try std.testing.expect(l.mixed_depth and !auto.can_keep_decoded);
    try auto.context.append(ln.gpa, 91);
    try streams[1].context.appendSlice(ln.gpa, &.{ 12, 13 });
    try ln.roundWins(&windows, &ids, &wins);
    try std.testing.expectEqual(1, wins[0].loop_params.depth);
    try std.testing.expect(l.saw_think_end);
    for (streams[1..], depths[1..], wins[1..4]) |*s, depth, w| {
        try std.testing.expectEqual(depth, w.loop_params.depth);
        try std.testing.expect(s.can_keep_decoded and !ln.streams.getPtr(s).?.mixed_depth);
        try std.testing.expectEqual(0, ln.streams.getPtr(s).?.think_scan_pos);
    }
    try ln.roundWins(windows[0..2], &ids, &wins);
    try std.testing.expectEqual(1, wins[0].loop_params.depth);
    try std.testing.expectEqual(2, wins[1].loop_params.depth);
    ln.loop_auto_only = false;
    try ln.roundWins(windows[0..2], &ids, &wins);
    try std.testing.expectEqual(2, wins[0].loop_params.depth);
    try std.testing.expectEqual(2, wins[1].loop_params.depth);
    ln.decode_cache_commit = true;
    m.loop_replay = .{ .cut = true };
    auto.cache_len = 4;
    try std.testing.expectError(error.LoopParamsMismatch, Lanes.snapSaveFn(&ln, auto, 4));
    try std.testing.expectEqual(0, ln.snaps.items.len);
}

test "tree drafting checks the effective tuple even without T3 and prices the deepest active request" {
    var m: Model = undefined;
    var ln = testLanes(&m);
    var a = try lanes.Stream.init(ln.gpa, .{ .id = "a", .prompt = &.{1}, .max_new = 32, .loop_params = .{ .depth = 2 }, .loop_auto = true, .think_end = 91 });
    defer a.deinit(ln.gpa);
    var b = try lanes.Stream.init(ln.gpa, .{ .id = "b", .prompt = &.{2}, .max_new = 32, .loop_params = .{ .depth = 2 } });
    defer b.deinit(ln.gpa);
    var la: Lane = .{ .slot = 0, .base = 0, .end = 64 };
    var lb: Lane = .{ .slot = 1, .base = 64, .end = 128, .loop_params = .{ .depth = 2 } };
    const asked = [_]*Lane{ &la, &lb };
    var requests = [_]be.DraftRequest{
        .{ .stream = &a, .follow = &.{}, .rows = null, .start = 0, .position = 2, .depth = 3 },
        .{ .stream = &b, .follow = &.{}, .rows = null, .start = 0, .position = 0, .depth = 0 },
        .{ .stream = &b, .follow = &.{}, .rows = null, .start = 0, .position = 2, .depth = 3 },
    };
    const cfg: tree_spec.Config = .{ .max_streams = 2, .mvt_delta = 300, .prices = .{} };
    const third = try cfg.withThird("1", "4000", "400");
    const tokens = [_]i64{ 10, 11 };
    var d = ln.draftLoops(&requests, &asked, &tokens);
    try std.testing.expect(!d.fits(cfg));
    try std.testing.expectEqual(tree_spec.t2_tag, d.tag(cfg));
    la.loop_params.depth = 2;
    lb.loop_params.depth = 3;
    d = ln.draftLoops(&requests, &asked, &tokens);
    try std.testing.expect(!d.fits(third));
    try std.testing.expectEqual(tree_spec.t3_tag, d.tag(third));
    la.loop_params.depth = 3;
    d = ln.draftLoops(&requests, &asked, &tokens);
    try std.testing.expect(!d.fits(cfg) and d.fits(third));
    try std.testing.expectEqual(tree_spec.t3_tag, d.tag(third));
    la.loop_params = .{ .depth = 2, .cd_omega = 0.3 };
    lb.loop_params.depth = 2;
    try std.testing.expect(!ln.draftLoops(&requests, &asked, &tokens).fits(cfg));

    la.loop_params = lb.loop_params;
    ln.loop_think_only = true;
    ln.loop_min_think_tokens = 1;
    ln.loop_auto_only = true;
    try std.testing.expect(ln.draftLoops(&requests, &asked, &tokens).fits(cfg));
    try std.testing.expect(!ln.draftLoops(&requests, &asked, &.{ 91, 11 }).fits(cfg));
    try std.testing.expect(!la.saw_think_end);
    ln.loop_auto_only = false;
    try std.testing.expect(ln.draftLoops(&requests, &asked, &.{ 91, 11 }).fits(cfg));
    ln.loop_auto_only = true;
    ln.loop_min_think_tokens = 2;
    try a.context.append(ln.gpa, 10);
    requests[0].rows = &.{0};
    // The committed path already includes the pending token. Counting it
    // twice would make this stream deep one round too early.
    try std.testing.expect(!ln.draftLoops(&requests, &asked, &tokens).fits(cfg));
    lb.loop_params = .{};
    d = ln.draftLoops(&requests, &asked, &tokens);
    try std.testing.expect(d.fits(cfg));
    try std.testing.expectEqual(0, d.tag(cfg));
}

test "keyed proposals skip absorb rows and clear the whole cohort on a depth or sampling transition" {
    var m: Model = undefined;
    var ln = testLanes(&m);
    ln.loop_think_only = true;
    ln.loop_min_think_tokens = 1;
    var a = try lanes.Stream.init(ln.gpa, .{ .id = "a", .prompt = &.{1}, .max_new = 32, .sampling = .{ .seed = 42 } });
    defer a.deinit(ln.gpa);
    var b = try lanes.Stream.init(ln.gpa, .{ .id = "b", .prompt = &.{2}, .max_new = 32, .sampling = .{ .seed = 43 }, .think_end = 128822 });
    defer b.deinit(ln.gpa);
    var la: Lane = .{ .slot = 0, .base = 0, .end = 64, .loop_params = .{ .depth = 2 } };
    var lb: Lane = .{ .slot = 1, .base = 64, .end = 128, .loop_params = .{ .depth = 2 } };
    const reqs = [_]be.DraftRequest{
        .{ .stream = &a, .follow = &.{}, .rows = null, .start = 0, .position = 2, .depth = 5 },
        .{ .stream = &b, .follow = &.{}, .rows = null, .start = 0, .position = 0, .depth = 0 },
        .{ .stream = &b, .follow = &.{}, .rows = null, .start = 0, .position = 4, .depth = 3 },
    };
    var rows: [2]draft.ProposalRow = undefined;
    const idle: [2]draft.ProposalRow = @splat(.{});
    try std.testing.expect(ln.keyedRows(&reqs, &.{ &la, &lb }, &.{ 10, 11 }, &rows));
    try std.testing.expectEqual(@as(u64, 43), rows[1].seed);
    try std.testing.expectEqual(@as(u64, 4), rows[1].position);
    try std.testing.expect(!ln.keyedRows(&reqs, &.{ &la, &lb }, &.{ 10, 128822 }, &rows));
    try std.testing.expectEqual(idle, rows);
    lb.loop_params.depth = 1;
    try std.testing.expect(!ln.keyedRows(&reqs, &.{ &la, &lb }, &.{ 10, 11 }, &rows));
    try std.testing.expectEqual(idle, rows);
    lb.loop_params.depth = 2;
    b.sampling.?.top_k = 1;
    try std.testing.expect(!ln.keyedRows(&reqs, &.{ &la, &lb }, &.{ 10, 11 }, &rows));
    try std.testing.expectEqual(idle, rows);
}

test "r66 hedge proposals support C=1..4 streams and bypass greedy peers cleanly" {
    var m: Model = undefined;
    const ln = testLanes(&m);
    try std.testing.expectEqual(@as(usize, tree_spec.max_tree_streams), ln.keyed_passes.len);
    var streams: [4]lanes.Stream = undefined;
    const temps = [_]f64{ 0.7, 1.0, 0.0, 0.7 };
    for (0..4) |i| {
        streams[i] = try lanes.Stream.init(ln.gpa, .{
            .id = "s",
            .prompt = &.{@intCast(i + 1)},
            .max_new = 32,
            .sampling = .{ .seed = 100 + i, .temperature = temps[i], .top_k = 20, .top_p = 0.95 },
        });
    }
    defer for (&streams) |*s| s.deinit(ln.gpa);
    const reqs = [_]be.DraftRequest{
        .{ .stream = &streams[0], .follow = &.{}, .rows = null, .start = 0, .position = 10, .depth = 5 },
        .{ .stream = &streams[1], .follow = &.{}, .rows = null, .start = 0, .position = 20, .depth = 5 },
        .{ .stream = &streams[2], .follow = &.{}, .rows = null, .start = 0, .position = 30, .depth = 5 },
        .{ .stream = &streams[3], .follow = &.{}, .rows = null, .start = 0, .position = 40, .depth = 5 },
    };
    var rows: [4]draft.ProposalRow = undefined;
    const active = Lanes.hedgeRows(&reqs, &rows, 0.5);
    try std.testing.expectEqual(@as(usize, 3), active);
    try std.testing.expectEqual(@as(u64, 100), rows[0].seed);
    try std.testing.expectEqual(@as(u64, 10), rows[0].position);
    try std.testing.expectEqual(@as(f32, 0.5), rows[0].min_p);
    try std.testing.expectEqual(@as(f32, 0.0), rows[2].temperature); // greedy stream bypassed
    try std.testing.expectEqual(@as(u64, 103), rows[3].seed);
    try std.testing.expectEqual(@as(u64, 40), rows[3].position);
}

test "the stock frame carries no loop bytes and recurrent frames round trip the full tuple" {
    const gpa = std.testing.allocator;
    var w: Wire = .{};
    defer w.deinit(gpa);
    try w.loopParams(gpa, try streamLoopParams(.{ .cd_omega = 0.3, .cd_ref = .first }, 4));
    try std.testing.expectEqual(@as(usize, 0), w.buf.items.len);
    var reader: Reader = .{ .b = w.buf.items };
    try std.testing.expectEqual(LoopRunParams{}, try reader.loopParams());
    const p: LoopRunParams = .{ .depth = 3, .cd_ref = .first, .cd_omega = 0.3 };
    if (!@hasDecl(rank_wire, "encodeLoopParams")) {
        try std.testing.expectError(error.LoopEngineUnavailable, w.loopParams(gpa, p));
        return;
    }
    try w.loopParams(gpa, p);
    reader = .{ .b = w.buf.items };
    try std.testing.expectEqual(p, try reader.loopParams());
    var invalid = [_]u8{ 2, 0, 0, 0, 0, 0 };
    std.mem.writeInt(u32, invalid[2..6], @bitCast(@as(f32, 1.01)), .little);
    reader = .{ .b = &invalid };
    try std.testing.expectError(error.BadLoopParams, reader.loopParams());
}

test "the follower rejects a verify for another slot's prefill tuple" {
    const p: LoopRunParams = .{ .depth = 2, .cd_omega = 0.3, .cd_ref = .first };
    const slots = [_]LoopRunParams{ .{}, p };
    var win: Win = .{ .slot = 1, .base = 0, .end = 16, .start = 1, .ids = &.{0}, .absorb = false };
    try checkVerifyParams(&slots, &.{win}, p);
    win.slot = 0;
    try std.testing.expectError(error.LoopParamsMismatch, checkVerifyParams(&slots, &.{win}, p));
    win.slot = slots.len;
    try std.testing.expectError(error.BadSlot, checkVerifyParams(&slots, &.{win}, p));
}

test "decode checkpoint checks every overshoot against physical ring slack and the accepted path" {
    try std.testing.expect(!decodeCacheOn(null) and !decodeCacheOn("0") and !decodeCacheOn("true"));
    try std.testing.expect(decodeCacheOn("1"));
    const gpa = std.testing.allocator;
    const at = 512;
    const window = 128;
    const ids: [at + 49]u32 = @splat(11);
    var s = try lanes.Stream.init(gpa, .{ .id = "cross", .prompt = ids[0 .. at - 1], .max_new = 50 });
    defer s.deinit(gpa);
    try s.context.appendSlice(gpa, ids[at - 1 ..]);
    var m: Model = undefined;
    var ln: Lanes = .{ .gpa = gpa, .m = &m, .peer = null, .decode_cache_commit = true };
    defer ln.deinit();
    const l: Lane = .{ .slot = 1, .base = 0, .end = model.chunk_rows };
    const seq = &ln.seqs[1];
    try seq.appendNTimes(gpa, 11, at);
    try seq.appendNTimes(gpa, 99, 49); // speculative rows, never part of the key
    for ([_]usize{ 16, 32, 48 }) |slack| {
        m.eng.swa_extra = slack;
        var window_rows_seen: [window + 48]usize = undefined;
        for (at - window..at) |p| window_rows_seen[p % (window + slack)] = p;
        for (0..slack + 1) |d| {
            seq.items.len = at + d;
            @memset(seq.items[at..], 99);
            s.cache_len = at;
            try ln.checkDecode(&l, &s, at);
            @memset(seq.items[at..], 11);
            s.cache_len += d;
            try ln.checkDecode(&l, &s, at);
            for (at - window..at) |p| try std.testing.expectEqual(p, window_rows_seen[p % (window + slack)]);
            window_rows_seen[(at + d) % (window + slack)] = at + d;
        }
        seq.items.len += 1;
        try std.testing.expectError(error.BadVerifyPath, ln.checkDecode(&l, &s, at));
        try std.testing.expectError(error.NotAChunkEnd, ln.checkDecode(&l, &s, at + 1));
    }
    seq.items.len = at;
    s.cache_len = at;
    var mixed = l;
    mixed.mixed_depth = true;
    for ([_]bool{ false, true }) |cut| {
        m.loop_replay = .{ .cut = cut };
        try std.testing.expectError(error.LoopParamsMismatch, ln.checkDecode(&mixed, &s, at));
        try ln.checkDecode(&l, &s, at);
    }
    ln.pending_trees.count = 1;
    try std.testing.expectError(error.UncommittedTree, ln.checkDecode(&l, &s, at));
    ln.pending_trees.count = 0;
    seq.items[at - 1] = 99;
    try std.testing.expectError(error.BadVerifyPath, ln.checkDecode(&l, &s, at));
}

test "a looped fill resumes another slot with every pass ring and both raw planes on either TP rank" {
    const gpa = std.testing.allocator;
    const prompt = @import("prompt.zig");
    const weights = @import("weights.zig");
    const c = model.chunk_rows;
    const window = 8;
    const hd = 64;
    const rb = (window + prompt.ring_extra) * hd * 2;
    const pb = prompt.raw_rows * hd * 4;
    const Driver = struct {
        fn alloc(ptr: *u64, len: usize) callconv(.c) c_int {
            ptr.* = @intFromPtr(std.c.malloc(len) orelse return 2);
            return 0;
        }
        fn free(ptr: u64) callconv(.c) c_int {
            std.c.free(@ptrFromInt(ptr));
            return 0;
        }
        fn copy(dst: u64, src: u64, n: usize, _: cuda.abi.Stream) callconv(.c) c_int {
            @memcpy(@as([*]u8, @ptrFromInt(dst))[0..n], @as([*]const u8, @ptrFromInt(src))[0..n]);
            return 0;
        }
    };
    var driver: cuda.Driver = undefined;
    driver.api.cuMemAlloc_v2 = Driver.alloc;
    driver.api.cuMemFree_v2 = Driver.free;
    driver.api.cuMemcpyDtoDAsync_v2 = Driver.copy;
    const ctx: cuda.Context = .{ .d = &driver, .device = 0, .handle = null };
    const replay_window = 256;
    const tokens: [3 * c + replay_window]u32 = @splat(17);
    const rings = try gpa.alloc([2][rb]u8, 40 + 3 * 12);
    defer gpa.free(rings);
    var ptrs: [76]u64 = undefined;
    var view: [40]u64 = undefined;
    for (rings, &ptrs) |*bank, *ptr| ptr.* = @intFromPtr(bank);
    var raw: [2][2][pb]u8 = undefined;
    var layers: [40]weights.Layer = @splat(.{ .idx = 0, .ratio = 0 });
    layers[2].ratio = 2;
    layers[2].comp_wkv = @as(weights.Linear, undefined);
    layers[2].idx_wk = @as(weights.Linear, undefined);
    for ([_]?usize{ null, 2048, 1024, 512, 256 }) |replicated_grid| for (0..2) |rank| {
        const sharded = replicated_grid == null;
        const grid = replicated_grid orelse c;
        const last = 2 * c + grid;
        const ids = tokens[0 .. last + replay_window];
        var m: Model = undefined;
        m.ctx = &ctx;
        m.stream = .{ .d = &driver, .handle = null };
        m.cfg.layers = layers.len;
        m.cfg.window = window;
        m.loop_replay = .{ .window = replay_window };
        m.cfg.head_dim = hd;
        m.cfg.index_head_dim = hd;
        m.w.layers = &layers;
        m.eng.w = &m.w;
        m.eng.c = &m.cfg;
        m.eng.swa_extra = prompt.ring_extra;
        m.eng.round_rows = 1;
        m.streams = 2;
        m.pool_cap = 16 * c;
        m.cache_grid = grid;
        m.request_cap = 8 * c;
        m.rank = @intCast(rank);
        m.loop_adapter = @as(@import("loop.zig").Adapter, undefined);
        m.loop_adapter.?.control = false;
        m.kvs = null;
        m.ahead = null;
        m.eh = null;
        m.lead = .{};
        m.spans = .empty;
        m.rings = ptrs[0..40];
        m.extra_rings = ptrs[40..];
        m.ring_view = &view;
        m.caches = .{ .slots = 2, .cap = m.pool_cap };
        if (sharded) m.caches.shard = try shard.Shard.init(m.rank, 2, m.pool_cap, 0);
        // Only the small planes move on an in-place resume. Give the descriptor
        // addresses for the extent's four planes so spillLayout validates them.
        inline for (.{ "comp_codes", "comp_scales", "idx_codes", "idx_scales" }) |field|
            @field(m.caches, field)[2] = 4096;
        m.caches.raw_kv[2] = @intFromPtr(&raw[0]);
        m.caches.raw_score[2] = @intFromPtr(&raw[1]);
        const layout = try m.spillLayout();
        try std.testing.expectEqual(grid, layout.geo.block_tokens);
        const bytes = 76 * rb + 2 * pb;
        try std.testing.expectEqual(bytes, layout.small_bytes);
        try std.testing.expectEqual(bytes, m.snapBytes());

        var ln: Lanes = .{ .gpa = gpa, .m = &m, .peer = null, .loop_max_depth = 4 };
        defer ln.deinit();
        var cold = try lanes.Stream.init(gpa, .{ .id = "cold", .prompt = ids, .max_new = 520, .loop_params = .{ .depth = 2 } });
        defer cold.deinit(gpa);
        try ln.fillOpen(&cold);
        try std.testing.expectEqual(last, ln.fill.?.lastEnd());
        try std.testing.expectEqual(std.mem.alignForward(usize, ids.len + 523, grid), ln.streams.get(&cold).?.end);
        ln.fill.?.start = last - 1;
        try std.testing.expectError(error.NotAChunkEnd, Lanes.snapSaveFn(&ln, &cold, @intCast(last - 1)));
        // Save all three chunk ends. Each plane and cut holds distinct bytes on each rank.
        const bias: u8 = @intCast(1 + 100 * rank);
        var checkpoints: [3]*Snap = undefined;
        for (&checkpoints, 0..) |*checkpoint, k| {
            const cut = @min((k + 1) * c, last);
            ln.fill.?.start = cut;
            try std.testing.expect(ln.fill.?.keepAt(&.{}, ln.fill.?.start));
            const plane_bias = bias + @as(u8, @intCast(k));
            for (rings, 0..) |*bank, i| @memset(&bank[0], plane_bias + @as(u8, @intCast(i)));
            @memset(&raw[0][0], plane_bias + 76);
            @memset(&raw[1][0], plane_bias + 77);
            checkpoint.* = @ptrCast(@alignCast(try Lanes.snapSaveFn(&ln, &cold, @intCast(cut))));
        }
        ln.fill.?.start = ln.fill.?.replay + 1;
        try std.testing.expect(!ln.fill.?.keepAt(&.{@intCast(ln.fill.?.start)}, ln.fill.?.start));
        ln.fill.?.start = ids.len;
        try std.testing.expect(!ln.fill.?.keepAt(&.{}, ln.fill.?.start));
        for (checkpoints, 0..) |sn, k| {
            try std.testing.expect(ln.usable(sn, sn.at + replay_window, 2));
            try std.testing.expect(!ln.usable(sn, sn.at + replay_window - 1, 2));
            const snapshot_bytes: [*]const u8 = @ptrFromInt(sn.buf.ptr);
            try std.testing.expectEqual(bias + @as(u8, @intCast(k)), snapshot_bytes[0]);
        }
        const saved = checkpoints[2];
        // A terminal round crosses a smaller grid, two accepted rows past
        // it, a pending draw and a rejected suffix in the physical sequence.
        ln.fill = null;
        const cut: u32 = @intCast(last + 512);
        const accepted = try gpa.alloc(u32, cut + 3 - ids.len);
        defer gpa.free(accepted);
        @memset(accepted, 23);
        _ = try cold.commit(gpa, accepted);
        cold.cache_len = cut + 2;
        cold.finished = true;
        cold.reason = .stop;
        cold.reuse.hook = .{ .ptr = &ln, .at = struct {
            fn unexpected(_: *anyopaque, _: *lanes.Stream, _: u32) void {
                unreachable;
            }
        }.unexpected };
        try ln.seqs[0].appendNTimes(gpa, 23, accepted.len - 1);
        try ln.seqs[0].appendNTimes(gpa, 99, 3);
        try std.testing.expectError(error.NotAChunkEnd, Lanes.snapSaveFn(&ln, &cold, cut));
        ln.decode_cache_commit = true;
        Lanes.releaseFn(&ln, &cold);
        try std.testing.expect(ln.used[0]);
        const decoded: *Snap = @ptrCast(@alignCast(try Lanes.snapSaveFn(&ln, &cold, cut)));
        Lanes.endDecodeFn(&ln);
        try std.testing.expect(!ln.used[0]);
        try std.testing.expect(ln.usable(decoded, cut + replay_window, 2));
        try std.testing.expect(!ln.usable(decoded, cut + replay_window, 3));
        try std.testing.expectEqual(cut, decoded.at);
        try std.testing.expectEqualSlices(u8, @as([*]const u8, @ptrFromInt(saved.buf.ptr))[0..bytes], @as([*]const u8, @ptrFromInt(decoded.buf.ptr))[0..bytes]);
        Lanes.snapDropFn(&ln, decoded);
        ln.used[0] = true; // resume the same extent in a different slot
        for (rings) |*bank| @memset(std.mem.asBytes(bank), 0xee);
        @memset(std.mem.asBytes(&raw), 0xee);
        var warm = try lanes.Stream.init(gpa, .{
            .id = "warm",
            .prompt = ids,
            .max_new = 1,
            .loop_params = .{ .depth = 2, .cd_space = .logits, .cd_omega = 0.3 },
            .reuse = .{ .saved = saved, .at = @intCast(last) },
        });
        defer warm.deinit(gpa);
        try ln.fillOpen(&warm);
        try std.testing.expect(!warm.reuse_failed and warm.cached == last);
        try std.testing.expectEqual(ln.fill.?.replay, ln.fill.?.start);
        for (rings, 0..) |*bank, i| {
            try std.testing.expect(std.mem.allEqual(u8, &bank[0], 0xee));
            try std.testing.expect(std.mem.allEqual(u8, &bank[1], bias + 2 + @as(u8, @intCast(i))));
        }
        for (&raw, 0..) |*bank, i| {
            try std.testing.expect(std.mem.allEqual(u8, &bank[0], 0xee));
            try std.testing.expect(std.mem.allEqual(u8, &bank[1], bias + 2 + 76 + @as(u8, @intCast(i))));
        }
        const snapshot_bytes: [*]const u8 = @ptrFromInt(saved.buf.ptr);
        const dv: Model.SpillDev = .{ .m = &m };
        for (layout.smallPlanes(), 0..) |plane, i| {
            const off = layout.smallOffset(i);
            const live: [*]const u8 = @ptrFromInt(dv.slotPlane(plane, 1));
            try std.testing.expectEqualSlices(u8, live[0..plane.slotBytes()], snapshot_bytes[off..][0..plane.slotBytes()]);
        }
        Lanes.releaseFn(&ln, &warm);
        warm.loop_params = .{ .depth = 2, .cd_omega = 0.3 };
        try ln.fillOpen(&warm);
        try std.testing.expect(warm.reuse_failed and warm.cached == 0);
    };
}

test "multi-stream tree_pass, tree_commit, and tree_commit_pass wire frames round-trip and reject malformed inputs" {
    const gpa = std.testing.allocator;
    var w: Wire = .{};
    defer w.deinit(gpa);

    // .tree_pass round-trip for S=1..4
    for (1..tree_spec.max_tree_streams + 1) |ns| {
        w.buf.clearRetainingCapacity();
        const budget: u8 = @intCast((tree_spec.max_rows / ns) - 1);
        var toks: [tree_spec.max_tree_streams]i64 = undefined;
        var q0s: [tree_spec.max_tree_streams]i64 = undefined;
        var sls: [tree_spec.max_tree_streams]i64 = undefined;
        for (0..ns) |i| {
            toks[i] = 42000 + @as(i64, @intCast(i));
            q0s[i] = 1024 + @as(i64, @intCast(i * 17));
            sls[i] = @intCast(i);
        }
        try writeTreePass(&w, gpa, budget, 5, 0, toks[0..ns], q0s[0..ns], sls[0..ns]);
        var r: Reader = .{ .b = w.buf.items };
        const tp = try decodeTreePass(&r, .{ .max_streams = @intCast(ns), .max_draft = 15 });
        try std.testing.expectEqual(ns, tp.n);
        try std.testing.expectEqual(budget, tp.budget);
        try std.testing.expectEqual(@as(u32, 5), tp.steps);
        for (0..ns) |i| {
            try std.testing.expectEqual(toks[i], tp.tokens[i]);
            try std.testing.expectEqual(q0s[i], tp.q0[i]);
            try std.testing.expectEqual(sls[i], tp.slots[i]);
        }
        try std.testing.expectEqual(r.b.len, r.at);

        // Exceeding configured max_streams must fail
        if (ns > 1) {
            var r_cap: Reader = .{ .b = w.buf.items };
            try std.testing.expectError(error.BadTreeFrame, decodeTreePass(&r_cap, .{ .max_streams = @intCast(ns - 1), .max_draft = 15 }));
        }
    }

    // .tree_commit and .tree_commit_pass round-trip for S=1..4
    for (1..tree_spec.max_tree_streams + 1) |ns| {
        var path_bufs: [tree_spec.max_tree_streams][tree_spec.max_commit]u8 = undefined;
        var path_slices: [tree_spec.max_tree_streams][]const u8 = undefined;
        for (0..ns) |k| {
            const plen = 1 + ((k + 2) % tree_spec.max_commit);
            for (0..plen) |i| path_bufs[k][i] = @intCast(i);
            path_slices[k] = path_bufs[k][0..plen];
        }
        w.buf.clearRetainingCapacity();
        try writeTreeCommit(&w, gpa, path_slices[0..ns]);
        var cr0: Reader = .{ .b = w.buf.items };
        const cf = try decodeTreeCommit(&cr0, ns);
        try std.testing.expectEqual(ns, cf.n);
        for (0..ns) |k| {
            try std.testing.expectEqualSlices(u8, path_slices[k], cf.paths[k][0..cf.lens[k]]);
        }
        try std.testing.expectEqual(cr0.b.len, cr0.at);

        // Trailing byte in .tree_commit must fail
        try w.int(gpa, u8, 0);
        var cr_long: Reader = .{ .b = w.buf.items };
        try std.testing.expectError(error.BadTreeFrame, decodeTreeCommit(&cr_long, ns));

        // .tree_commit_pass round-trip (commit ns streams, pass ns streams)
        w.buf.clearRetainingCapacity();
        try writeTreeCommit(&w, gpa, path_slices[0..ns]);
        const budget: u8 = @intCast((tree_spec.max_rows / ns) - 1);
        const toks = [_]i64{ 10, 20, 30, 40 };
        const q0s = [_]i64{ 100, 200, 300, 400 };
        const sls = [_]i64{ 0, 1, 2, 3 };
        try writeTreePass(&w, gpa, budget, 5, 0, toks[0..ns], q0s[0..ns], sls[0..ns]);
        var cp_r: Reader = .{ .b = w.buf.items };
        const f = try decodeTreeCommitPass(&cp_r, ns, .{ .max_streams = 4, .max_draft = 15 });
        try std.testing.expectEqual(ns, f.commit.n);
        try std.testing.expectEqual(ns, f.pass.n);
        try std.testing.expectEqual(budget, f.pass.budget);
        for (0..ns) |k| {
            try std.testing.expectEqualSlices(u8, path_slices[k], f.commit.paths[k][0..f.commit.lens[k]]);
            try std.testing.expectEqual(toks[k], f.pass.tokens[k]);
            try std.testing.expectEqual(q0s[k], f.pass.q0[k]);
            try std.testing.expectEqual(sls[k], f.pass.slots[k]);
        }
        try std.testing.expectEqual(cp_r.b.len, cp_r.at);

        // Truncated or extra trailing byte must fail
        var short_r: Reader = .{ .b = w.buf.items[0 .. w.buf.items.len - 1] };
        try std.testing.expectError(error.BadTreeFrame, decodeTreeCommitPass(&short_r, ns, .{ .max_streams = 4, .max_draft = 15 }));
        try w.int(gpa, u8, 0);
        var long_r: Reader = .{ .b = w.buf.items };
        try std.testing.expectError(error.BadTreeFrame, decodeTreeCommitPass(&long_r, ns, .{ .max_streams = 4, .max_draft = 15 }));
    }

    // Duplicate slots and budget overflow must fail with BadTreeFrame
    w.buf.clearRetainingCapacity();
    try writeTreePass(&w, gpa, 4, 5, 0, &.{ 1, 2 }, &.{ 10, 20 }, &.{ 0, 0 });
    var dup_r: Reader = .{ .b = w.buf.items };
    try std.testing.expectError(error.BadTreeFrame, decodeTreePass(&dup_r, .{ .max_streams = 4, .max_draft = 15 }));

    w.buf.clearRetainingCapacity();
    try writeTreePass(&w, gpa, 8, 5, 0, &.{ 1, 2 }, &.{ 10, 20 }, &.{ 0, 1 });
    var over_r: Reader = .{ .b = w.buf.items };
    try std.testing.expectError(error.BadTreeFrame, decodeTreePass(&over_r, .{ .max_streams = 4, .max_draft = 15 }));

    w.buf.clearRetainingCapacity();
    try writeTreePass(&w, gpa, 4, 5, 0, &.{1}, &.{10}, &.{@as(i64, max_streams)});
    var bad_slot_r: Reader = .{ .b = w.buf.items };
    try std.testing.expectError(error.BadTreeFrame, decodeTreePass(&bad_slot_r, .{ .max_streams = 4, .max_draft = 15 }));

    const mvt: tree_spec.Config = .{ .mvt_delta = 313, .max_streams = 4 };
    const priced = try mvt.withDepth("1", @splat(null));
    for ([_]u16{ 0x2513, 0x251b, 0x2518, 0x2593, 0x2510, 0x2613, 0x2413 }) |limits| {
        w.buf.clearRetainingCapacity();
        try writeTreePass(&w, gpa, 8, 5, limits, &.{ 1, 2, 3, 4 }, &.{ 1, 2, 3, 4 }, &.{ 3, 2, 1, 0 });
        var r: Reader = .{ .b = w.buf.items };
        var tagged = r;
        if (limits == 0x2513 or limits == 0x251b) {
            const f = try decodeTreePass(&tagged, priced);
            try std.testing.expectEqual(limits, f.depth_limits);
            try std.testing.expectEqual(@as(u16, 0x2513), priced.untag(f.depth_limits));
        } else try std.testing.expectError(error.BadTreeFrame, decodeTreePass(&tagged, priced));
        if (limits == 0x2513) {
            const f = try decodeTreePass(&r, mvt);
            try std.testing.expectEqual(limits, f.depth_limits);
            try std.testing.expectEqual(@as(u8, 8), f.budget);
        } else try std.testing.expectError(error.BadTreeFrame, decodeTreePass(&r, mvt));
    }
}

test "TF_DS_TREE_TEMP_ONLY and multi-stream slot state gate greedy vs sampled decode across reuse" {
    const gpa = std.testing.allocator;
    var m: Model = undefined;
    m.tree_config = (try tree_spec.Config.parse("1", null, null, null, "1", "4")).?;
    m.clearTreeState();
    m.proposals[0] = .{ .len = 2 };
    m.retained_bases[0] = .{ .slot = 0, .q0 = 10, .token = 77 };
    m.proposals[1] = .{ .len = 3 };
    m.retained_bases[1] = .{ .slot = 1, .q0 = 20, .token = 88 };

    var ln: Lanes = .{ .gpa = gpa, .m = &m, .peer = null };
    defer ln.deinit();

    const prompt_ids = [_]u32{ 1, 2, 3, 4 };
    var s_sampled = try lanes.Stream.init(gpa, .{
        .id = "sampled-0",
        .prompt = &prompt_ids,
        .max_new = 4,
        .sampling = .{ .seed = 42, .temperature = 0.7, .top_p = 0.95 },
    });
    defer s_sampled.deinit(gpa);
    var s_greedy = try lanes.Stream.init(gpa, .{
        .id = "greedy-0",
        .prompt = &prompt_ids,
        .max_new = 4,
        .sampling = .{ .seed = 42, .temperature = 0.0 },
    });
    defer s_greedy.deinit(gpa);
    var s_default_greedy = try lanes.Stream.init(gpa, .{
        .id = "greedy-null",
        .prompt = &prompt_ids,
        .max_new = 4,
    });
    defer s_default_greedy.deinit(gpa);

    try std.testing.expect(streamSampled(&s_sampled));
    try std.testing.expect(!streamSampled(&s_greedy));
    try std.testing.expect(!streamSampled(&s_default_greedy));
    var s_nan = s_sampled;
    s_nan.sampling = .{ .seed = 42, .temperature = std.math.nan(f64) };
    try std.testing.expect(!streamSampled(&s_nan));

    // Place sampled stream on slot 0 with a ready tree + retained proposal before verify.
    ln.used[0] = true;
    try ln.streams.put(gpa, &s_sampled, .{
        .slot = 0,
        .base = 0,
        .end = 128,
        .tree_ready = true,
        .held = @splat(9),
        .confs = @splat(0.0),
        .nheld = 4,
    });
    var probs: [4]f64 = undefined;
    try std.testing.expect(try Lanes.probabilitiesFn(&ln, &s_sampled, &probs));
    for (probs) |p| try std.testing.expectEqual(@as(f64, 1.0), p);
    try std.testing.expect(tree_spec.eligible(m.tree_config, ln.streams.count(), 1, false, streamSampled(&s_sampled)));

    // Releasing slot 0 clears slot 0's retained_base/proposal while preserving slot 1's independent tree state.
    Lanes.releaseFn(&ln, &s_sampled);
    try std.testing.expect(!ln.used[0]);
    try std.testing.expectEqual(@as(?tree_spec.Tree, null), m.proposals[0]);
    try std.testing.expect(m.retained_bases[0] == null);
    try std.testing.expect(m.proposals[1] != null);
    try std.testing.expect(m.retained_bases[1] != null);
    try std.testing.expectEqual(@as(usize, 0), ln.pending_trees.count);

    // Reuse slot 0 for a greedy request: tree speculation must stay OFF and probabilitiesFn uses stock sigmoids.
    ln.used[0] = true;
    try ln.streams.put(gpa, &s_greedy, .{
        .slot = 0,
        .base = 0,
        .end = 128,
        .tree_ready = true,
        .held = @splat(9),
        .confs = @splat(0.0),
        .nheld = 4,
    });
    try std.testing.expect(!tree_spec.eligible(m.tree_config, ln.streams.count(), 1, false, streamSampled(&s_greedy)));
    try std.testing.expect(try Lanes.probabilitiesFn(&ln, &s_greedy, &probs));
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), probs[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.25), probs[1], 1e-12);
    Lanes.releaseFn(&ln, &s_greedy);
    try std.testing.expect(!ln.used[0]);

    // Reuse slot 0 again for a sampled request (temp=1.0) alongside a second sampled stream on slot 1: both eligible!
    var s_sampled2 = try lanes.Stream.init(gpa, .{
        .id = "sampled-1",
        .prompt = &prompt_ids,
        .max_new = 4,
        .sampling = .{ .seed = 43, .temperature = 1.0 },
    });
    defer s_sampled2.deinit(gpa);
    var s_sampled3 = try lanes.Stream.init(gpa, .{
        .id = "sampled-2",
        .prompt = &prompt_ids,
        .max_new = 4,
        .sampling = .{ .seed = 44, .temperature = 0.7 },
    });
    defer s_sampled3.deinit(gpa);
    ln.used[0] = true;
    ln.used[1] = true;
    try ln.streams.put(gpa, &s_sampled2, .{
        .slot = 0,
        .base = 0,
        .end = 128,
        .tree_ready = true,
        .held = @splat(9),
        .confs = @splat(0.0),
        .nheld = 4,
    });
    try ln.streams.put(gpa, &s_sampled3, .{
        .slot = 1,
        .base = 128,
        .end = 256,
        .tree_ready = true,
        .held = @splat(9),
        .confs = @splat(0.0),
        .nheld = 4,
    });
    try std.testing.expect(tree_spec.eligible(m.tree_config, ln.streams.count(), 2, false, true));
    try std.testing.expect(try Lanes.probabilitiesFn(&ln, &s_sampled2, &probs));
    for (probs) |p| try std.testing.expectEqual(@as(f64, 1.0), p);
    try std.testing.expect(try Lanes.probabilitiesFn(&ln, &s_sampled3, &probs));
    for (probs) |p| try std.testing.expectEqual(@as(f64, 1.0), p);
    // A real MVT root-only tree still verifies alongside a deeper stream, even
    // when the outer grant planner reserves zero extra outputs for that root.
    m.tree_config.?.mvt_delta = 313;
    m.tree_storage = @as(@import("tree_gpu.zig").Storage, undefined);
    m.tree_storage.?.r_cap = 16;
    m.request_cap = 256;
    m.proposals[0] = .{ .len = 1 };
    m.proposals[0].?.depths[0] = 0;
    m.proposals[1] = .{ .len = 8 };
    @memcpy(m.proposals[1].?.depths[0..8], &[_]u8{ 0, 1, 2, 1, 3, 2, 4, 3 });
    m.retained_bases[0] = .{ .slot = 0, .q0 = 10, .token = 77 };
    m.retained_bases[1] = .{ .slot = 1, .q0 = 20, .token = 88 };
    try std.testing.expect(try Lanes.probabilitiesFn(&ln, &s_sampled2, &probs));
    try std.testing.expectEqualSlices(f64, &.{ 0, 0, 0, 0 }, &probs);
    try std.testing.expect(try Lanes.probabilitiesFn(&ln, &s_sampled3, &probs));
    try std.testing.expectEqualSlices(f64, &.{ 1, 1, 1, 1 }, &probs);
    const windows = [_]be.Window{
        .{ .stream = &s_sampled2, .pending = 77, .held = 0, .tokens = &.{}, .parents = null, .positions = &.{11} },
        .{ .stream = &s_sampled3, .pending = 88, .held = 4, .tokens = &.{}, .parents = null, .positions = &.{ 21, 22, 23, 24, 25 } },
    };
    const wins = [_]Win{
        .{ .slot = 0, .start = 10, .base = 0, .end = 128, .ids = &.{77}, .absorb = true },
        .{ .slot = 1, .start = 20, .base = 128, .end = 256, .ids = &.{88}, .absorb = true },
    };
    try std.testing.expect(ln.canVerifyTreeBatch(&windows, &wins));
    // A uniform probe must expose exactly v3's grant probabilities even
    // though the startup config also enables the pooled builder.
    ln.streams.getPtr(&s_sampled2).?.adaptive_arm = .uniform;
    try std.testing.expect(!ln.canVerifyTreeBatch(&windows, &wins));
    try std.testing.expect(try Lanes.probabilitiesFn(&ln, &s_sampled2, &probs));
    try std.testing.expectEqualSlices(f64, &.{ 1, 1, 1, 1 }, &probs);
    ln.streams.getPtr(&s_sampled2).?.adaptive_arm = null;
    m.tree_config.?.mvt_delta = 0;
    try std.testing.expect(!ln.canVerifyTreeBatch(&windows, &wins));
    Lanes.releaseFn(&ln, &s_sampled2);
    Lanes.releaseFn(&ln, &s_sampled3);
}

test "adaptive TP2 frames switch graphs and reject oversized uniform rows" {
    const cfg = try (tree_spec.Config{ .max_streams = 4 }).withPolicy(null, null, "1");
    var w: Wire = .{};
    const a = std.testing.allocator;
    defer w.buf.deinit(a);
    for ([_]u16{ 0x3355, 0, 0x1235, 0 }) |limits| {
        w.buf.clearRetainingCapacity();
        const budget = cfg.forFrame(limits).streamBudget(4);
        try writeTreePass(&w, a, budget, 5, limits, &.{ 50, 60, 70, 80 }, &.{ 1, 2, 3, 4 }, &.{ 3, 2, 0, 1 });
        var r: Reader = .{ .b = w.buf.items };
        const frame = try decodeTreePass(&r, cfg);
        try std.testing.expectEqual(limits, frame.depth_limits);
        try std.testing.expectEqual(budget, frame.budget);
        w.buf.items[1] = budget + 1;
        r.at = 0;
        try std.testing.expectError(error.BadTreeFrame, decodeTreePass(&r, cfg));
    }
}

test "adaptive linear fallback publishes just one held draft and discards unmatched telemetry" {
    var m: Model = undefined;
    m.tree_config = .{ .adaptive = true, .max_streams = 4, .mvt_delta = 313 };
    const a = std.testing.allocator;
    var ln: Lanes = .{ .gpa = a, .m = &m, .peer = null };
    defer ln.deinit();
    var s = try lanes.Stream.init(a, .{ .id = "linear", .prompt = &.{ 8, 1 }, .max_new = 10 });
    defer s.deinit(a);
    s.pending = 1;
    try ln.streams.put(a, &s, .{ .slot = 3, .base = 0, .end = 128, .nheld = 1, .adaptive_arm = .linear });
    const h = try ln.backend().vtable.tree.?(&ln, &s, a);
    try std.testing.expectEqual(@as(u32, 1), h.?.count);
    var trial: Trial = .{ .n = 1, .arm = .linear, .pass_ns = 10 };
    trial.slots[0] = 3;
    trial.starts[0] = 8;
    var win: Win = undefined;
    win.slot = 3;
    win.start = 8;
    var window: be.Window = .{ .stream = &s, .pending = 1, .held = 1, .tokens = &.{}, .parents = null, .positions = &.{ 9, 10 } };
    try std.testing.expect(trial.matches(&.{window}, &.{win}, false));
    try std.testing.expect(!trial.matches(&.{window}, &.{win}, true));
    win.start += 1;
    try std.testing.expect(!trial.matches(&.{window}, &.{win}, false));
    win.start -= 1;
    window.tokens = &.{5};
    try std.testing.expect(!trial.matches(&.{window}, &.{win}, false));
}

test "adaptive boundaries use the calibrated draft count bucket without probing" {
    const a = std.testing.allocator;
    var m: Model = undefined;
    var ln: Lanes = .{ .gpa = a, .m = &m, .peer = null };
    defer ln.deinit();
    var streams: [2]lanes.Stream = undefined;
    var reqs: [2]be.DraftRequest = undefined;
    for (&streams, &reqs, 0..) |*s, *r, i| {
        r.* = .{ .stream = s, .follow = &.{1}, .rows = &.{0}, .start = 1, .position = 3, .depth = 4 };
        try ln.streams.put(a, s, .{ .slot = i, .base = 128 * i, .end = 128 * (i + 1) });
    }
    try std.testing.expect(ln.adaptiveChoice(0, &.{}) == null);
    try std.testing.expect(ln.adaptiveChoice(ln.policies.len + 1, &reqs) == null);
    try std.testing.expectEqual(tree_spec.Arm.pooled, ln.adaptiveChoice(1, reqs[0..1]).?.arm);
    const probe = ln.adaptiveChoice(2, &reqs).?;
    try std.testing.expect(probe.measure and probe.arm == .linear and probe.single_step);

    for ([_]tree_spec.Arm{ .linear, .uniform, .pooled }) |winner| {
        const bucket = &ln.policies[0];
        bucket.* = .{};
        for (0..27) |_| {
            const arm = bucket.choose();
            bucket.observe(arm, if (arm == winner) 2 else 1, 1000);
        }
        const partial = ln.adaptiveChoice(1, reqs[0..1]).?;
        try std.testing.expectEqual(winner, partial.arm);
        try std.testing.expect(!partial.measure and partial.single_step == (winner == .linear));
        reqs[1].depth = 0;
        try std.testing.expectEqualDeep(partial, ln.adaptiveChoice(1, &reqs).?);
        reqs[1].depth = 4;
        // Isolate the prompt boundary with no other streams active.
        try std.testing.expect(ln.streams.remove(&streams[1]));
        reqs[0].rows = null;
        const opening = ln.adaptiveChoice(1, reqs[0..1]).?;
        try std.testing.expectEqual(winner, opening.arm);
        try std.testing.expect(!opening.measure and !opening.single_step);
        reqs[0].rows = &.{0};
        const full = ln.adaptiveChoice(1, reqs[0..1]).?;
        try std.testing.expect(full.measure and full.arm == winner);
        try std.testing.expectEqual(@as(usize, 24), bucket.rounds);
        try ln.streams.put(a, &streams[1], .{ .slot = 1, .base = 128, .end = 256 });
    }
}

test "mapped target chooser retains keyed draws and tree paths" {
    try std.testing.expect(!targetEligible(null));
    try std.testing.expect(!targetEligible(.{ .seed = 1, .temperature = 0 }));
    try std.testing.expect(!targetEligible(.{ .seed = 1, .top_k = 0 }));
    try std.testing.expect(!targetEligible(.{ .seed = 1, .top_k = 21 }));
    const vocab = 64;
    var logits: [vocab * 3]f32 = undefined;
    var compact: [3]tree_gpu.TargetRow = undefined;
    var tree: tree_spec.Tree = .{ .len = 3 };
    tree.pos[0..3].* = .{ 8191, 8192, 8192 };
    tree.parents[0..3].* = .{ -1, 0, 0 };
    tree.ranks[0..3].* = .{ 0, 0, 1 };
    tree.tokens[0..3].* = .{ 389, 0, 1 };
    var rng = std.Random.DefaultPrng.init(55);
    for (&compact, 0..) |*row, r| {
        row.count = vocab;
        for (&row.items, 0..) |*item, i| {
            const v: f32 = if (i < 2) 3 else @as(f32, @floatFromInt(i % 7)) / 3;
            logits[r * vocab + i] = v;
            item.* = .{ .value = v, .id = @intCast(i) };
        }
        rng.random().shuffle(@TypeOf(row.items[0]), &row.items);
    }
    for (0..256) |seed| {
        for ([_]u32{ 1, 7, 8, 19, 20 }) |k| {
            const sm: lanes.Sampling = .{
                .seed = std.math.maxInt(u64) - seed,
                .top_k = k,
                .temperature = ([_]f64{ 1e-8, 0.7, 1, 2 })[seed % 4],
                .top_p = ([_]f64{ 0, 0.5, 0.95, 1 })[(seed / 4) % 4],
                .min_p = if (seed % 3 == 0) 0.4 else 0,
            };
            var a: [3]u32 = @splat(999);
            var b = a;
            const dense = try sampleTreePath(&tree, .{ .dense = .{ .logits = &logits, .vocab = vocab } }, sm, 2, &a);
            const mapped = try sampleTreePath(&tree, .{ .mapped = &compact }, sm, 2, &b);
            try std.testing.expectEqualSlices(u32, &a, &b);
            try std.testing.expectEqualSlices(u8, dense.rows[0..dense.len], mapped.rows[0..mapped.len]);
            try std.testing.expectEqual(dense.bonus, mapped.bonus);
            try std.testing.expectEqual(dense.branch_hits, mapped.branch_hits);
        }
    }
}

test "mapped target CUDA readout after graph replay matches dense FP32 and rejects overflow" {
    const file = getenv("TF_DS_TEST_TREE_TARGET_IMAGE") orelse return error.SkipZigTest;
    const a = std.testing.allocator;
    const image = try std.Io.Dir.cwd().readFileAllocOptions(std.testing.io, file, a, .limited(8 << 20), .@"16", null);
    defer a.free(image);
    var driver = try cuda.Driver.open();
    defer driver.close();
    var ctx = try cuda.Context.init(&driver, 0);
    defer ctx.deinit();
    var stream = try cuda.Stream.init(&driver, true);
    defer stream.deinit();
    var storage: tree_gpu.Storage = undefined;
    storage.r_cap = tree_spec.max_rows;
    storage.k = try tree_gpu.Kernels.load(&driver, image, true, false, true, false, true, false, false);
    defer storage.k.module.unload();
    var partials = try cuda.DeviceBuffer.alloc(&driver, storage.r_cap * 256 * @sizeOf(tree_gpu.Stats));
    defer partials.free();
    storage.partials = partials.ptr;
    var buffer = try tree_gpu.TargetBuffer.init(&driver);
    defer buffer.host.free();
    const max_vocab = 131072;
    const logits = try a.alloc(f32, storage.r_cap * max_vocab);
    defer a.free(logits);
    var device = try cuda.DeviceBuffer.alloc(&driver, logits.len * 4);
    defer device.free();

    // A prior captured draft can clobber all scratch on every replay.
    try cuda.graph.beginCapture(stream, .thread_local);
    try partials.fill32(0xffffffff, stream.handle);
    var graph = try cuda.graph.endCapture(stream);
    defer graph.deinit();
    var exec = try graph.instantiate();
    defer exec.deinit();
    var rng = std.Random.DefaultPrng.init(121);
    for ([_]usize{ 1, 2, 4, 7, 9, 16, 3, 1 }, 0..) |n, batch| {
        const vocab: usize = if (batch == 1) 129279 else if (batch == 2) max_vocab else 129280;
        for (logits[0 .. n * vocab]) |*x| x.* = rng.random().float(f32) * 2 - 1;
        for (0..n) |r| {
            const row = logits[r * vocab ..][0..vocab];
            if (r % 2 == 0) {
                for (0..24) |j| row[j * 128 + r] = 2;
            }
            row[vocab - 1] = 3;
        }
        try device.uploadAsync(0, std.mem.sliceAsBytes(logits[0 .. n * vocab]), stream.handle);
        try exec.launchOn(stream);
        const targets = (try buffer.read(&storage, stream, device.ptr, vocab, n)) orelse return error.UnexpectedFallback;
        for (targets, 0..) |*target, r| {
            const row = logits[r * vocab ..][0..vocab];
            var values: [20]f32 = undefined;
            var ids: [20]i64 = undefined;
            _ = sampling.topCandidates(row, 20, &values, &ids);
            var found: u32 = 0;
            for (target.items[0..target.count]) |item| {
                try std.testing.expectEqual(@as(u32, @bitCast(row[item.id])), @as(u32, @bitCast(item.value)));
                for (ids, 0..) |id, j| if (id == item.id) {
                    found |= @as(u32, 1) << @intCast(j);
                };
            }
            try std.testing.expectEqual(0xfffff, found);
            const sm: lanes.Sampling = .{ .seed = 42 + r, .temperature = if (r % 2 == 0) 0.7 else 1 };
            try std.testing.expectEqual(try draw(row, batch, sm), try drawTarget(target, batch, sm));
        }
    }
    const v = 129280;
    @memset(logits[0 .. 2 * v], -10);
    for (0..2) |r| {
        for (0..20) |j| logits[r * v + j * 128] = if (j % 2 == 0) -0.0 else 0.0;
    }
    @memset(logits[v + 1 .. v + 45], 1); // 44 extra plus 20 maxima
    try device.uploadAsync(0, std.mem.sliceAsBytes(logits[0 .. 2 * v]), stream.handle);
    const boundary = (try buffer.read(&storage, stream, device.ptr, v, 2)) orelse return error.UnexpectedFallback;
    try std.testing.expectEqual(20, boundary[0].count);
    try std.testing.expectEqual(64, boundary[1].count);
    for ([_]f32{ 1, std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |bad| {
        logits[v + 45] = bad;
        try device.uploadAsync(0, std.mem.sliceAsBytes(logits[0 .. 2 * v]), stream.handle);
        const rejected = try buffer.read(&storage, stream, device.ptr, v, 2);
        try std.testing.expectEqual(@as(u64, if (std.math.isFinite(bad)) 65 else 0), buffer.host.slice(tree_gpu.TargetRow)[1].count);
        try std.testing.expect(rejected == null);
    }
    try std.testing.expect(try buffer.read(&storage, stream, device.ptr, max_vocab + 1, 2) == null);
    try std.testing.expectError(error.BadTreeFrame, buffer.read(&storage, stream, device.ptr, v, 17));
    try std.testing.expectEqual(1, try graph.nodeCount());
}

test "r63b reject bad profiles before starting either TP2 verify frame" {
    const gpa = std.testing.allocator;
    var pair: [2]std.c.fd_t = undefined;
    if (std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &pair) != 0) return error.SocketPair;
    var leader: link.Link = .{ .fd = pair[0] };
    defer leader.close();
    var follower: link.Link = .{ .fd = pair[1] };
    defer follower.close();
    var m: Model = undefined;
    var ln = testLanes(&m);
    ln.peer = leader;
    ln.r63b = true;
    defer ln.wire.deinit(gpa);
    m.world = 2;
    m.fan = .{ .links = .{ leader, null, null } };
    m.graphs = null;
    defer if (m.graphs) |*g| g.deinit();
    m.tree_config = null;
    m.loop_adapter = null;
    var wins: [max_streams]Win = undefined;
    wins[0] = .{ .slot = 0, .base = 0, .end = 64, .start = 0, .absorb = false, .ids = &.{1} };
    var windows: [1]be.Window = undefined;
    windows[0].pending = 1;
    var out: [1]be.Verified = undefined;
    for ([_]anyerror{ error.BadGraphCap, error.BadTreeConfig, error.BadLoopConfig }) |err| {
        try std.testing.expectError(err, ln.verifyTreeBatch(wins[0..1], &windows, &out));
        try std.testing.expect(!try follower.readable(0));
        for ([_]bool{ false, true }) |copying| {
            windows[0].indexed_copy = copying;
            try std.testing.expectError(err, ln.verifyGroup(.{}, &windows, &wins, &out));
        }
        try std.testing.expectEqual(@as(u64, 0), ln.step);
        try std.testing.expectEqual(@as(usize, 0), ln.wire.buf.items.len);
        try std.testing.expect(!try follower.readable(0));
        if (err == error.BadGraphCap) {
            m.graphs = round.Graphs.init(gpa, 384);
            m.graphs.?.x4_opt = false;
        } else m.tree_config = .{};
    }
}

test "slab headroom accepts only unsigned decimal tokens and defaults to full reservation" {
    try std.testing.expectEqual(0, try parseSlabHeadroom(null));
    try std.testing.expectEqual(0, try parseSlabHeadroom(""));
    try std.testing.expectEqual(0, try parseSlabHeadroom("0"));
    try std.testing.expectEqual(16384, try parseSlabHeadroom("16384"));
    for ([_][]const u8{ "-1", "+1", " 1", "1_000", "1.5", "0x10", "x", "18446744073709551616" }) |bad| {
        try std.testing.expectError(error.BadSlabHeadroom, parseSlabHeadroom(bad));
    }

    var m: Model = undefined;
    var ln = testLanes(&m);
    m.eng.round_rows = 16;
    m.batch_rows = 8;
    m.cache_grid = 32;
    m.request_cap = 320;
    var s = testStream("reserve", null);
    s.prompt_len = 75;
    s.max_new = 170;
    try std.testing.expectEqual(288, try ln.initialExtent(&s)); // 75 + 170 + 16 + 2
    ln.solo_copy.rows = 48;
    try std.testing.expectEqual(256, try ln.initialExtent(&s)); // 75 + 170 + 8 + 2
    try ln.ensureExtent(&s); // disabled before even looking up the stream
    ln.slab_init_headroom = 32;
    try std.testing.expectEqual(52, ln.roundSlack());
    try std.testing.expectEqual(160, try ln.initialExtent(&s));
    m.request_cap = 256;
    try std.testing.expectEqual(256, ln.maxExtent(&s));
    var kv: kv_lanes.Kv = undefined;
    ln.kv = &kv;
    try std.testing.expectEqual(256, try ln.initialExtent(&s));
    try ln.ensureExtent(&s);
    ln.kv = null;
    s.max_new = 172; // even the legacy slack exceeds the request cap
    try std.testing.expectError(error.PromptTooLong, ln.initialExtent(&s));
    s.max_new = 1;
    try std.testing.expectEqual(128, try ln.initialExtent(&s));
    s.max_new = 16;
    m.request_cap = 128; // full budget fits legacy slack, not the wide copy window
    try std.testing.expectError(error.PromptTooLong, ln.initialExtent(&s));
}

/// Two compressed layers, each with all four KV planes. Driver calls use the
/// stream handle to reach the specific rank's host memory and error injection.
const SlabDevice = struct {
    const capacity = 512;
    const widths = [_]usize{ 16, 2, 16, 1 };
    const planes = .{ "comp_codes", "comp_scales", "idx_codes", "idx_scales" };
    const weights = @import("weights.zig");
    m: Model = undefined,
    layers: [2]weights.Layer = .{ .{ .idx = 0, .ratio = 1 }, .{ .idx = 1, .ratio = 2 } },
    storage: [2][4][capacity * 16]u8 = undefined,
    driver: cuda.Driver = undefined,
    ctx: cuda.Context = undefined,
    calls: usize = 0,
    refuse: bool = false,

    fn copy(dst: u64, src: u64, bytes: usize, stream: cuda.abi.Stream) callconv(.c) c_int {
        const d: *SlabDevice = @ptrCast(@alignCast(stream.?));
        std.debug.assert(dst + bytes <= src or src + bytes <= dst);
        if (d.refuse) return cuda.abi.error_not_ready;
        d.calls += 1;
        @memcpy(@as([*]u8, @ptrFromInt(dst))[0..bytes], @as([*]const u8, @ptrFromInt(src))[0..bytes]);
        return cuda.abi.success;
    }

    fn init(d: *SlabDevice, cap: usize) void {
        const m = &d.m;
        d.driver.api.cuMemcpyDtoDAsync_v2 = copy;
        d.ctx = .{ .d = &d.driver, .device = 0, .handle = null };
        m.ctx = &d.ctx;
        m.stream = .{ .d = &d.driver, .handle = @ptrCast(d) };
        m.io = std.testing.io;
        m.rank = 0;
        m.world = 1;
        m.prof = false;
        m.cfg.layers = d.layers.len;
        m.cfg.head_dim = 32;
        m.cfg.index_head_dim = 32;
        m.cfg.window = 8;
        m.eng.swa_extra = 0;
        m.eng.c = &m.cfg;
        m.w.layers = &d.layers;
        m.eng.w = &m.w;
        m.eng.round_rows = 16;
        m.batch_rows = 16;
        m.pool_cap = cap;
        m.request_cap = cap;
        m.cache_grid = 32;
        m.lcm_ratio = 2;
        m.streams = 2;
        m.ahead = null;
        m.eh = null;
        m.lead = .{};
        m.spans = .empty;
        m.rings = &.{};
        m.extra_rings = &.{};
        m.ring_view = &.{};
        m.extra_rings_dirty = @splat(0);
        m.dpool = null;
        m.loop_adapter = null;
        m.loop_replay = .{};
        m.tree_config = null;
        m.kvs = null;
        m.caches = .{ .slots = 2, .cap = cap };
        for (&d.layers, 0..) |*layer, i| {
            layer.comp_wkv = @as(weights.Linear, undefined);
            layer.idx_wk = @as(weights.Linear, undefined);
            inline for (planes, 0..) |field, p| {
                const data = &d.storage[i][p];
                @field(m.caches, field)[i] = @intFromPtr(data);
                for (data, 0..) |*v, j| v.* = @intCast((j + p + i) % 251);
            }
        }
    }

    fn expectCopy(d: *const SlabDevice, from: usize, to: usize, n: usize) !void {
        for (&d.storage, 1..) |*layer, r| {
            for (layer, widths, 0..) |*data, width, p| {
                const lo = to / r * width;
                const hi = lo + n / r * width;
                for (data, 0..) |v, j| {
                    const src = if (lo <= j and j < hi) from / r * width + j - lo else j;
                    try std.testing.expectEqual(@as(u8, @intCast((src + p + r - 1) % 251)), v);
                }
            }
        }
    }

    fn snapshot(d: *SlabDevice, id: u64, base: usize, at: usize) Snap {
        return .{ .id = id, .base = base, .at = at, .end = base + at, .buf = .{ .d = &d.driver, .ptr = 0, .len = 0 } };
    }

    fn growing(d: *SlabDevice, s: *lanes.Stream, base: usize) !Lanes {
        s.* = testStream("growing", null);
        s.prompt_len = 64;
        s.max_new = 140;
        s.cache_len = 115; // 13 rows left, needs 20, copy through the last pair
        var ln: Lanes = .{ .gpa = std.testing.allocator, .m = &d.m, .peer = null, .slab_init_headroom = 32, .fast_place = fastPlacement() };
        try ln.streams.put(ln.gpa, s, .{ .base = base, .end = base + 128, .slot = 0 });
        return ln;
    }

    fn finish(ln: *Lanes) void {
        ln.snaps.clearRetainingCapacity(); // stack snapshots
        ln.peer = null;
        ln.deinit();
    }
};

test "a loading tail blocks the resume, then only the kept tail blocker is evicted" {
    const gpa = std.testing.allocator;
    var d: SlabDevice = .{};
    d.init(128);
    var ln: Lanes = .{ .gpa = gpa, .m = &d.m, .peer = null };
    defer ln.deinit();
    var source = d.snapshot(1, 0, 64);
    var tail = d.snapshot(2, 64, 32);
    tail.loading = true;
    try ln.snaps.appendSlice(gpa, &.{ &source, &tail });
    defer ln.snaps.clearRetainingCapacity();
    const ids: [80]u32 = @splat(1);
    var s = try lanes.Stream.init(gpa, .{ .id = "resume", .prompt = &ids, .max_new = 30, .reuse = .{ .saved = &source, .at = 64 } });
    defer s.deinit(gpa);
    try std.testing.expect(!ln.canResumeInPlace(&.{}, &source, 128));
    try std.testing.expectError(error.ContextFull, ln.fillOpen(&s));
    try std.testing.expect(!source.stale and !tail.stale and tail.loading and !ln.used[0]);
    tail.loading = false;
    try ln.fillOpen(&s);
    try std.testing.expect(!source.stale and tail.stale and !s.reuse_failed);
    try std.testing.expectEqual(64, s.cached);
    try std.testing.expectEqual(0, ln.fill.?.base);
    try std.testing.expectEqual(128, source.end);
    try std.testing.expectEqual(0, d.calls);
}

test "a held prefix waits for room and never becomes its own eviction victim" {
    var m: Model = undefined;
    var ln = testLanes(&m);
    defer ln.snaps.deinit(ln.gpa);
    m.cache_grid = 32;
    m.pool_cap = 192;
    var sn: Snap = .{ .id = 1, .base = 0, .at = 64, .buf = undefined };
    try ln.snaps.append(ln.gpa, &sn);
    const live = [_][2]usize{.{ 0, 64 }};
    try std.testing.expectError(error.ContextFull, ln.placeKept(&live, 128, &sn));
    try std.testing.expect(sn.wanted != 0 and !sn.stale);
    sn.wanted = m.now() - held_wait_ns;
    try std.testing.expectEqual(64, try ln.placeKept(&live, 128, &sn));
    try std.testing.expectError(error.ContextFull, ln.placeKept(&live, 160, &sn));
    try std.testing.expect(!sn.stale);
}

test "fillOpen re-homes a shifted prefix even when only the decode tail overlaps it" {
    const gpa = std.testing.allocator;
    for ([_]usize{ 32, 96 }) |from| {
        var d: SlabDevice = .{};
        d.init(if (from == 32) 128 else 160);
        var ln: Lanes = .{ .gpa = gpa, .m = &d.m, .peer = null };
        defer ln.deinit();
        var sn = d.snapshot(1, from, 64);
        try ln.snaps.append(gpa, &sn);
        defer ln.snaps.clearRetainingCapacity();
        const ids: [80]u32 = @splat(3);
        var s = try lanes.Stream.init(gpa, .{ .id = "shift", .prompt = &ids, .max_new = 30, .reuse = .{ .saved = &sn, .at = 64 } });
        defer s.deinit(gpa);
        try ln.fillOpen(&s);
        try std.testing.expect(!sn.stale and !s.reuse_failed);
        try std.testing.expectEqual(64, s.cached);
        try std.testing.expectEqual(0, sn.base);
        try std.testing.expectEqual(128, sn.end);
        try std.testing.expectEqual(sn.base, ln.fill.?.base);
        try d.expectCopy(from, 0, 64);
    }
}

test "a malformed ratio-2 source fails before fillOpen changes the slot or snapshot" {
    const gpa = std.testing.allocator;
    var d: SlabDevice = .{};
    d.init(128);
    var ln: Lanes = .{ .gpa = gpa, .m = &d.m, .peer = null };
    defer SlabDevice.finish(&ln);
    var sn = d.snapshot(1, 33, 64);
    sn.wanted = 123;
    try ln.snaps.append(gpa, &sn);
    const ids: [80]u32 = @splat(1);
    var s = try lanes.Stream.init(gpa, .{ .id = "misaligned", .prompt = &ids, .max_new = 30, .reuse = .{ .saved = &sn, .at = 64 } });
    defer s.deinit(gpa);
    try std.testing.expectError(error.BadView, ln.fillOpen(&s));
    try std.testing.expect(!sn.stale and !ln.used[0] and ln.fill == null);
    try std.testing.expectEqual(123, sn.wanted);
    try std.testing.expectEqual(0, ln.streams.count());
    try std.testing.expectEqual(0, d.calls);
}

test "a right shift publishes the new snapshot base only after a successful copy" {
    var d: SlabDevice = .{};
    d.init(192);
    var ln: Lanes = .{ .gpa = std.testing.allocator, .m = &d.m, .peer = null };
    defer ln.snaps.deinit(ln.gpa);
    var sn = d.snapshot(1, 0, 64);
    var loading = d.snapshot(2, 160, 32);
    loading.loading = true;
    try ln.snaps.appendSlice(ln.gpa, &.{ &sn, &loading });
    const base = (try ln.placeOverSource(&.{.{ 0, 32 }}, 128, &sn)).?;
    try std.testing.expectEqual(32, base);
    try std.testing.expectEqual(null, try ln.placeOverSource(&.{.{ 0, 32 }}, 160, &sn));
    try d.m.checkExtent(sn.base, base, sn.at);
    d.refuse = true;
    try std.testing.expectError(error.NotReady, ln.restoreSnap(&sn, 0, sn.base, base, 128));
    try std.testing.expectEqual(0, sn.base);
    try std.testing.expectEqual(64, sn.end);
    d.refuse = false;
    try ln.restoreSnap(&sn, 0, sn.base, base, 128);
    try d.expectCopy(0, 32, 64);
    try std.testing.expect(!sn.stale and !loading.stale);
    try std.testing.expectEqual(32, sn.base);
    try std.testing.expectEqual(160, sn.end);
}

test "slab growth extends in place without copies and only extends the owning snapshots" {
    var d: SlabDevice = .{};
    d.init(320);
    const gpa = std.testing.allocator;
    var ln: Lanes = .{ .gpa = gpa, .m = &d.m, .peer = null, .slab_init_headroom = 32 };
    defer SlabDevice.finish(&ln);
    const ids: [64]u32 = @splat(1);
    var s = try lanes.Stream.init(gpa, .{ .id = "live", .prompt = &ids, .max_new = 140 });
    defer s.deinit(gpa);
    try ln.fillOpen(&s);
    const l = ln.streams.getPtr(&s).?;
    try std.testing.expectEqual(128, l.end);
    var own = d.snapshot(1, 0, 64);
    var other = d.snapshot(2, 0, 32);
    other.prefix_tag = 2;
    try ln.snaps.appendSlice(gpa, &.{ &own, &other });
    ln.peer = .{ .fd = -1 }; // any frame increments step, even with no followers
    const backend = ln.backend();
    s.cache_len = 108; // exactly the slack
    try backend.vtable.prepare.?(backend.ptr, &s);
    try std.testing.expectEqual(128, l.end);
    s.cache_len += 1;
    try backend.vtable.prepare.?(backend.ptr, &s);
    try std.testing.expectEqual(160, l.end);
    try std.testing.expectEqual(160, own.end);
    try std.testing.expectEqual(32, other.end);
    try std.testing.expect(!own.stale and !other.stale);
    try std.testing.expectEqual(0, d.calls);
    try std.testing.expectEqual(0, ln.step);
    s.cache_len = 141;
    ln.slab_init_headroom = std.math.maxInt(usize);
    try ln.ensureExtent(&s);
    try std.testing.expectEqual(224, l.end); // capped at the full budget plus slack
}

test "slab growth preserves other conversations by relocating before eviction" {
    var d: SlabDevice = .{};
    d.init(384);
    var s: lanes.Stream = undefined;
    var ln = try d.growing(&s, 0);
    defer SlabDevice.finish(&ln);
    var own = d.snapshot(1, 0, 96);
    var tail = d.snapshot(2, 128, 32);
    try ln.snaps.appendSlice(ln.gpa, &.{ &own, &tail });
    try ln.ensureExtent(&s);
    const l = ln.streams.get(&s).?;
    try std.testing.expectEqual(160, l.base);
    try std.testing.expectEqual(320, l.end);
    try std.testing.expectEqual(l.base, own.base);
    try std.testing.expectEqual(l.end, own.end);
    try std.testing.expect(!own.stale and !tail.stale);
    try d.expectCopy(0, 160, 116);
}

test "slab growth takes a partial free extension before staling a local blocker" {
    var d: SlabDevice = .{};
    d.init(192);
    var s: lanes.Stream = undefined;
    var ln = try d.growing(&s, 0);
    defer SlabDevice.finish(&ln);
    ln.slab_init_headroom = 64;
    var blocker = d.snapshot(1, 160, 32);
    try ln.snaps.append(ln.gpa, &blocker);
    try ln.ensureExtent(&s);
    try std.testing.expectEqual(160, ln.streams.get(&s).?.end);
    try std.testing.expect(!blocker.stale);
    s.cache_len = 145;
    try ln.ensureExtent(&s);
    try std.testing.expectEqual(192, ln.streams.get(&s).?.end);
    try std.testing.expect(blocker.stale);
    try std.testing.expectEqual(0, d.calls);
}

test "slab growth chooses the oldest eviction when a live peer prevents extension" {
    var d: SlabDevice = .{};
    d.init(384);
    var s: lanes.Stream = undefined;
    var ln = try d.growing(&s, 32);
    defer SlabDevice.finish(&ln);
    var peer = testStream("peer", null);
    try ln.streams.put(ln.gpa, &peer, .{ .slot = 1, .base = 160, .end = 224 });
    var old = d.snapshot(1, 224, 32);
    var recent = d.snapshot(2, 0, 32);
    try ln.snaps.appendSlice(ln.gpa, &.{ &old, &recent });
    try ln.ensureExtent(&s);
    try std.testing.expect(old.stale and !recent.stale);
    try std.testing.expectEqual(224, ln.streams.get(&s).?.base);
    try std.testing.expectEqual(160, ln.streams.get(&peer).?.base);
    try d.expectCopy(32, 224, 116);
}

test "slab growth retries the minimum size around a loading destination" {
    var d: SlabDevice = .{};
    d.init(320);
    var s: lanes.Stream = undefined;
    var ln = try d.growing(&s, 0);
    defer SlabDevice.finish(&ln);
    ln.slab_init_headroom = 64; // want 192, only 160 fits
    var loading = d.snapshot(1, 128, 32);
    try ln.snaps.append(ln.gpa, &loading);
    loading.loading = true;
    try ln.ensureExtent(&s);
    const l = ln.streams.get(&s).?;
    try std.testing.expectEqual(160, l.base);
    try std.testing.expectEqual(320, l.end);
    try std.testing.expect(!loading.stale and loading.loading);
    try d.expectCopy(0, 160, 116);
}

test "slab growth checks all hard obstacles before eviction, tree commit or rank frames" {
    var d: SlabDevice = .{};
    d.init(352);
    var s: lanes.Stream = undefined;
    var ln = try d.growing(&s, 32);
    defer SlabDevice.finish(&ln);
    var peer = testStream("peer", null);
    try ln.streams.put(ln.gpa, &peer, .{ .slot = 1, .base = 160, .end = 224 });
    var kept = d.snapshot(1, 224, 32);
    var loading = d.snapshot(2, 0, 32);
    loading.loading = true;
    var own = d.snapshot(3, 32, 64);
    try ln.snaps.appendSlice(ln.gpa, &.{ &kept, &loading, &own });
    ln.peer = .{ .fd = -1 };
    ln.pending_trees.count = 1;
    try std.testing.expectError(error.ContextFull, ln.ensureExtent(&s));
    try std.testing.expect(!kept.stale and !own.stale and loading.loading and !loading.stale);
    try std.testing.expectEqual(1, ln.pending_trees.count);
    try std.testing.expectEqual(32, own.base);
    try std.testing.expectEqual(96, own.end);
    try std.testing.expectEqual(32, ln.streams.get(&s).?.base);
    try std.testing.expectEqual(160, ln.streams.get(&s).?.end);
    try std.testing.expectEqual(0, ln.step);
    try std.testing.expectEqual(0, ln.wire.buf.items.len);
    try std.testing.expectEqual(0, d.calls);
    ln.pending_trees = .{};
    ln.peer = null;
    d.m.request_cap = 128;
    try std.testing.expectError(error.ContextFull, ln.ensureExtent(&s));
    d.m.request_cap = 352;
    s.cache_len = 129;
    try std.testing.expectError(error.ExtentOutOfPool, ln.ensureExtent(&s));
}

test "slab growth validates before eviction and publishes no move on a failed device copy" {
    var d: SlabDevice = .{};
    d.init(160);
    var s: lanes.Stream = undefined;
    var ln = try d.growing(&s, 32);
    defer SlabDevice.finish(&ln);
    var own = d.snapshot(1, 32, 64);
    var blocker = d.snapshot(2, 0, 32);
    try ln.snaps.appendSlice(ln.gpa, &.{ &own, &blocker });
    d.m.lcm_ratio = 1; // malformed geometry would cut the last pair
    try std.testing.expectError(error.BadView, ln.ensureExtent(&s));
    try std.testing.expect(!blocker.stale and !own.stale);
    d.m.lcm_ratio = 2;
    d.refuse = true;
    try std.testing.expectError(error.NotReady, ln.ensureExtent(&s));
    try std.testing.expect(!own.stale and blocker.stale);
    try std.testing.expectEqual(32, own.base);
    try std.testing.expectEqual(96, own.end);
    try std.testing.expectEqual(32, ln.streams.get(&s).?.base);
    try std.testing.expectEqual(160, ln.streams.get(&s).?.end);
}

test "extent_copy shifts an odd-length decode left on both ranks through the real follower" {
    const gpa = std.testing.allocator;
    var pair: [2]std.c.fd_t = undefined;
    if (std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &pair) != 0) return error.SocketPair;
    var leader: link.Link = .{ .fd = pair[0] };
    defer leader.close();
    var follower: link.Link = .{ .fd = pair[1] };
    defer follower.close();
    var local: SlabDevice = .{};
    var remote: SlabDevice = .{};
    local.init(160);
    remote.init(160);
    local.m.world = 2;
    local.m.fan = .{ .links = .{ leader, null, null } };
    remote.m.rank = 1;
    remote.m.world = 2;
    remote.m.fan = .{ .links = .{ follower, null, null } };
    var s: lanes.Stream = undefined;
    var ln = try local.growing(&s, 32);
    defer SlabDevice.finish(&ln);
    ln.peer = leader;
    var own = local.snapshot(1, 32, 64);
    var other = local.snapshot(2, 32, 32);
    other.prefix_tag = 3;
    try ln.snaps.appendSlice(gpa, &.{ &own, &other });
    ln.slab_init_headroom = 0;
    try ln.ensureExtent(&s);
    try std.testing.expect(!try follower.readable(0));
    ln.slab_init_headroom = 32;
    try ln.ensureExtent(&s);
    try std.testing.expectEqual(0, ln.streams.get(&s).?.base);
    try std.testing.expectEqual(160, ln.streams.get(&s).?.end);
    try std.testing.expect(!own.stale and other.stale);
    try std.testing.expectEqual(0, own.base);
    try std.testing.expectEqual(160, own.end);
    var frame: Reader = .{ .b = ln.wire.buf.items };
    try std.testing.expectEqual(18, try frame.int(u8));
    try std.testing.expectEqual(0, try frame.int(u64));
    try std.testing.expectEqual(32, try frame.int(u64));
    try std.testing.expectEqual(0, try frame.int(u64));
    try std.testing.expectEqual(116, try frame.int(u64));
    try std.testing.expectEqual(0, frame.rest().len);
    try ln.send(.done);
    try followPair(gpa, &remote.m, null, null);
    try local.expectCopy(32, 0, 116);
    try remote.expectCopy(32, 0, 116);
    try std.testing.expectEqual(local.calls, remote.calls);
}

test "slab sweep differential for 12000 fragmented placements and growth plans" {
    var rng = std.Random.DefaultPrng.init(25104);
    const rand = rng.random();
    var d: SlabDevice = .{};
    d.init(8192);
    var stream: lanes.Stream = undefined;
    var ln = try d.growing(&stream, 0);
    defer SlabDevice.finish(&ln);
    var obstacle: [160]Snap = undefined;
    ln.fast_place = true;
    for (&obstacle, 0..) |*sn, i| {
        sn.* = d.snapshot(i + 1, 0, 0);
        try ln.reservePlacement();
        try ln.snaps.append(ln.gpa, sn);
    }
    const l = ln.streams.getPtr(&stream).?;
    const own: Lanes.OwnSnaps = .{ .base = 0, .at = 115, .tag = 0 };
    var scratch: [64 * 1024]u8 = undefined;
    var small: Sweep.Small = undefined;
    var live: [16][2]usize = undefined;
    var kept: [64][3]usize = undefined;
    for (0..12000) |step| {
        var mem = std.heap.FixedBufferAllocator.init(&scratch);
        const grid = @as(usize, 1) << rand.uintLessThan(u3, 7);
        const cap = rand.intRangeAtMost(usize, 1, 8192);
        const size = rand.intRangeAtMost(usize, 1, 1024);
        const hard = live[0..rand.uintLessThan(usize, live.len + 1)];
        const soft = kept[0..rand.uintLessThan(usize, kept.len + 1)];
        var sweep: Sweep = .{ .buf = &small };
        for (hard) |*u| {
            const start = rand.uintLessThan(usize, cap);
            u.* = .{ start, start + rand.uintLessThan(usize, 512) };
            sweep.hard(u[0], u[1]);
        }
        for (soft) |*k| {
            const start = rand.uintLessThan(usize, cap);
            k.* = .{ start, rand.uintLessThan(usize, 256), start + rand.uintLessThan(usize, 512) };
            sweep.keep(k[0], k[1], k[2]);
        }
        sweep.sort();
        try std.testing.expectEqual(placeScan(hard, size, cap, grid), sweep.fit(size, cap, grid, .rows, Sweep.hard_only));
        try std.testing.expectEqual(try placeSoftScan(mem.allocator(), hard, soft, size, cap, grid), sweep.soft(size, cap, grid));

        const n = if (step % 17 == 0) obstacle.len else rand.uintLessThan(usize, 65);
        ln.snaps.items.len = n;
        for (obstacle[0..n]) |*sn| {
            sn.base = rand.uintLessThan(usize, 256) * 32;
            sn.at = rand.intRangeAtMost(usize, 1, 12) * 32;
            sn.end = sn.base + sn.at + rand.uintLessThan(usize, 8) * 32;
            sn.loading = rand.uintLessThan(u8, 6) == 0;
            sn.stale = rand.uintLessThan(u8, 7) == 0;
        }
        const minimum = rand.intRangeAtMost(usize, 5, 40) * 32;
        const want = minimum + rand.uintLessThan(usize, 60) * 32;
        const original = ln.gpa;
        defer ln.gpa = original;
        mem.reset();
        ln.gpa = mem.allocator();
        ln.fast_place = false;
        const expected = ln.planGrowth(l, own, want, minimum);
        var empty = std.heap.FixedBufferAllocator.init(&.{});
        ln.gpa = empty.allocator();
        ln.fast_place = true;
        const actual = ln.planGrowth(l, own, want, minimum);
        if (expected) |g| {
            try std.testing.expectEqualDeep(g, try actual);
        } else |err| {
            try std.testing.expectEqual(error.ContextFull, err);
            try std.testing.expectError(error.ContextFull, actual);
        }
    }
}

test "slab sweep scaling" {
    if (getenv("TF_DS_DSA_BENCH") == null) return;
    var used: [64][2]usize = undefined;
    for (&used, 0..) |*u, i| u.* = .{ i * 64, i * 64 + 48 };
    var rng = std.Random.DefaultPrng.init(25104);
    rng.random().shuffle([2]usize, &used);
    var buf: Sweep.Small = undefined;
    var sweep: Sweep = .{ .buf = &buf };
    const rounds = 20000;
    for (0..3) |case| {
        const start = std.Io.Clock.awake.now(std.testing.io).toNanoseconds();
        for (0..rounds) |_| {
            std.mem.doNotOptimizeAway(&used);
            if (case == 1) {
                sweep.len = 0;
                for (used) |u| sweep.hard(u[0], u[1]);
                sweep.sort();
            }
            std.mem.doNotOptimizeAway(sweep.buf.ptr);
            const got = if (case == 0) placeScan(&used, 64, 8192, 32) else sweep.fit(64, 8192, 32, .rows, 0);
            try std.testing.expectEqual(@as(?usize, 4096), got);
        }
        const ns = std.Io.Clock.awake.now(std.testing.io).toNanoseconds() - start;
        std.debug.print("slab K=64 case={d} ns/op={d}\n", .{ case, @divTrunc(ns, rounds) });
    }
}
// A vision_pair step owns the link until the exchange completes. A small stepped
// header fits the existing control buffer. Subsequent length-prefixed chunks go
// straight to their final offsets, never through Wire or the control buffer.
// The local and remote pictures are optional individually (a resumed prefix
// can leave the odd picture alone). Ready-made rows always come from rank 0.
const VisionPair = struct {
    const chunk = 4 << 20;
    const timeout = 120 * std.time.ns_per_s;

    fn sendBytes(peer: link.Link, bytes: []const u8) !void {
        var offset: usize = 0;
        while (offset < bytes.len) : (offset += chunk) {
            try peer.send(bytes[offset..@min(offset + chunk, bytes.len)]);
        }
    }

    fn receiveBytes(peer: link.Link, bytes: []u8) !void {
        var offset: usize = 0;
        while (offset < bytes.len) : (offset += chunk) {
            const dest = bytes[offset..@min(offset + chunk, bytes.len)];
            const got = peer.recvWithin(dest, timeout) catch return error.PairBroken;
            if (got.len != dest.len) return error.PairBroken;
        }
    }

    fn status(peer: link.Link, ok: bool) !void {
        try peer.send(&.{@intFromBool(ok)});
    }

    fn accepted(peer: link.Link) !bool {
        var buf: [1]u8 = undefined;
        const got = peer.recvWithin(&buf, timeout) catch return error.PairBroken;
        if (got.len != 1 or buf[0] > 1) return error.PairBroken;
        return buf[0] == 1;
    }

    fn encode(encoder: anytype, img: Image, gpa: std.mem.Allocator, rows: *std.ArrayList(u8), stride: usize) !void {
        const before = rows.items.len;
        if (img.rows) {
            try rows.appendSlice(gpa, img.bytes);
        } else {
            const v = encoder orelse return error.NoVisionTower;
            if (try v.rows(img.bytes, gpa, rows) != img.tokens) return error.BadImageSpan;
        }
        if (rows.items.len != before + img.tokens * stride) return error.BadImageRows;
    }

    fn lead(ln: *Lanes, encoder: anytype, images: []const Image, spans: []const ImageSpan, rows: *std.ArrayList(u8), stride: usize) !void {
        if (spans.len == 0) return;
        const gpa = ln.gpa;
        const peer = ln.peer.?;
        // Only a prefix can be wholly cached. Verify the suffix before reserving
        // space and preserve each image's original parity across the cut.
        if (images.len < spans.len) return error.BadImageSpan;
        const first = images.len - spans.len;
        var total: usize = 0;
        for (images[first..], spans) |img, sp| {
            if (sp.at != img.at or sp.len != img.tokens or sp.row != total or sp.len == 0) return error.BadImageSpan;
            total += sp.len;
        }
        try rows.ensureTotalCapacityPrecise(gpa, total * stride);
        // Once the step advances no header allocation can fail.
        try ln.wire.buf.ensureTotalCapacity(gpa, 1 + 8 + 7 * @sizeOf(u32));
        const split = images.len >= 2 and encoder != null and encoder.?.dp2;
        var i = first;
        while (i < images.len) {
            const local: ?Image = if (!split or i % 2 == 0 or images[i].rows) images[i] else null;
            if (local != null) i += 1;
            const remote: ?Image = if (split and i < images.len and i % 2 == 1 and !images[i].rows) images[i] else null;
            if (remote != null) i += 1;
            const start = rows.items.len;
            if (remote) |img| {
                if (img.bytes.len == 0 or img.bytes.len > vision_mod.max_payload) return error.BadImagePayload;
            } else try encode(encoder, local.?, gpa, rows, stride);

            _ = try ln.begin(.vision_pair);
            try ln.wire.int(gpa, u32, @intCast(total));
            try ln.wire.int(gpa, u32, @intCast(start / stride));
            for ([_]?Image{ local, remote }) |item| {
                try ln.wire.int(gpa, u32, if (item) |img| img.at else 0);
                try ln.wire.int(gpa, u32, if (item) |img| img.tokens else 0);
            }
            try ln.wire.int(gpa, u32, if (remote) |img| @intCast(img.bytes.len) else 0);
            try ln.flush();
            if (!try accepted(peer)) return error.VisionPeerRefused;
            if (remote) |odd| {
                try sendBytes(peer, odd.bytes);
                // Both towers now run concurrently. The follower waits for our
                // status before writing any rows, even if its own encode failed.
                if (local) |even| encode(encoder, even, gpa, rows, stride) catch |err| {
                    try status(peer, false);
                    return err;
                };
                try status(peer, true);
                if (!try accepted(peer)) return error.VisionPeerRefused;
                const dest = rows.addManyAsSliceAssumeCapacity(odd.tokens * stride);
                try receiveBytes(peer, dest);
            }
            if (local) |img| try sendBytes(peer, rows.items[start..][0 .. img.tokens * stride]);
        }
        if (!try accepted(peer)) return error.VisionPeerRefused; // follower setImages
    }

    fn follow(gpa: std.mem.Allocator, peer: link.Link, r: *Reader, encoder: anytype, m: anytype, seq: []const i32, spans: *std.ArrayList(ImageSpan), rows: *std.ArrayList(u8), stride: usize) !void {
        const total = try r.int(u32);
        var row: usize = try r.int(u32);
        if (total == 0 or total > seq.len or row * stride != rows.items.len) return error.BadFrame;
        var parts_buf: [2]Image = undefined;
        var end: usize = if (spans.getLastOrNull()) |sp| sp.at + sp.len else 0;
        for (&parts_buf) |*img| {
            img.* = .{ .at = try r.int(u32), .tokens = try r.int(u32), .bytes = "" };
            if (img.tokens == 0) continue;
            const at: usize = img.at;
            if (at < end or at + img.tokens > seq.len or row + img.tokens > total) return error.BadFrame;
            end = at + img.tokens;
            for (seq[at..end]) |id| if (id != -1) return error.BadFrame;
            row += img.tokens;
        }
        const payload = try r.int(u32);
        const local = parts_buf[0].tokens * stride;
        const remote = parts_buf[1].tokens * stride;
        if (r.rest().len != 0 or local + remote == 0 or (payload != 0) != (remote != 0) or payload > vision_mod.max_payload) return error.BadFrame;
        // All fallible setup precedes the ready byte. A refusal leaves both
        // readers at a step boundary, including under memory pressure.
        const raw = blk: {
            if (remote != 0 and encoder == null) return status(peer, false);
            rows.ensureTotalCapacityPrecise(gpa, total * stride) catch return status(peer, false);
            spans.ensureUnusedCapacity(gpa, 2) catch return status(peer, false);
            break :blk gpa.alignedAlloc(u8, .@"16", payload) catch return status(peer, false);
        };
        defer gpa.free(raw);
        try status(peer, true);
        const start = rows.items.len;
        // A refused pair must never expose even a partial set on this rank.
        var keep = false;
        defer if (!keep) {
            rows.clearRetainingCapacity();
            spans.clearRetainingCapacity();
        };
        var offset = start / stride;
        for (parts_buf) |img| {
            if (img.tokens == 0) continue;
            spans.appendAssumeCapacity(.{ .at = img.at, .len = img.tokens, .row = offset });
            offset += img.tokens;
        }
        _ = rows.addManyAsSliceAssumeCapacity(local);
        if (remote != 0) {
            try receiveBytes(peer, raw);
            parts_buf[1].bytes = raw;
            const result = encode(encoder, parts_buf[1], gpa, rows, stride);
            if (!try accepted(peer)) return;
            result catch |err| {
                refused(err);
                return status(peer, false);
            };
            try status(peer, true);
            try sendBytes(peer, rows.items[start + local ..]);
        }
        try receiveBytes(peer, rows.items[start..][0..local]);
        if (row == total) {
            m.setImages(spans.items, rows.items) catch |err| {
                refused(err);
                return status(peer, false);
            };
            try status(peer, true);
        } else keep = true;
    }
};

// Exercise the actual staged headers, payloads, replies and assembly on a stream
// socket. Only the tower and device upload are fakes. A following "done" must
// arrive at the right step even if either rank refuses its image.
const VisionProbe = struct {
    const t = std.testing;
    const Tower = struct {
        dp2: bool,
        stride: usize,
        mask: u32 = 0,
        fail: bool = false,
        barrier: ?*std.atomic.Value(usize) = null,

        fn rows(v: *Tower, bytes: []const u8, gpa: std.mem.Allocator, out: *std.ArrayList(u8)) !usize {
            if (v.barrier) |both| {
                _ = both.fetchAdd(1, .acq_rel);
                const start = std.Io.Timestamp.now(t.io, .awake);
                while (both.load(.acquire) < 2) {
                    if (start.durationTo(.now(t.io, .awake)).toSeconds() >= 3) return error.NoOverlap;
                    std.Thread.yield() catch {};
                }
            }
            if (v.fail) return error.BadImagePayload;
            const i = bytes[0];
            const bit = @as(u32, 1) << @intCast(i);
            if (v.mask & bit != 0 or bytes[bytes.len - 1] != ~i) return error.BadImagePayload;
            v.mask |= bit;
            const n = std.mem.readInt(u16, bytes[1..3], .little);
            try out.appendNTimes(gpa, i + 1, n * v.stride);
            return n;
        }
    };
    peer: link.Link,
    seq: []const i32,
    tower: Tower,
    expected: []const ImageSpan,
    serial: []const u8,
    installed: bool = false,
    err: ?anyerror = null,

    fn setImages(p: *VisionProbe, spans: []const ImageSpan, bytes: []const u8) !void {
        try t.expect(!p.installed);
        try t.expectEqualDeep(p.expected, spans);
        try t.expectEqualSlices(u8, p.serial, bytes);
        p.installed = true;
    }

    fn run(p: *VisionProbe) void {
        defer p.peer.close();
        p.loop() catch |err| {
            p.err = err;
        };
    }

    fn loop(p: *VisionProbe) !void {
        const a = t.allocator;
        var spans: std.ArrayList(ImageSpan) = .empty;
        defer spans.deinit(a);
        var rows: std.ArrayList(u8) = .empty;
        defer rows.deinit(a);
        var step: u64 = 0;
        var buf: [128]u8 = undefined;
        while (true) : (step += 1) {
            var r: Reader = .{ .b = try p.peer.recvWithin(&buf, 10 * std.time.ns_per_s) };
            const kind = try r.int(u8);
            try t.expectEqual(step, try r.int(u64));
            if (kind == @backingInt(Kind.done)) return;
            try t.expectEqual(@backingInt(Kind.vision_pair), kind);
            const tower: ?*Tower = if (p.tower.dp2) &p.tower else null;
            try VisionPair.follow(a, p.peer, &r, tower, p, p.seq, &spans, &rows, p.tower.stride);
        }
    }

    const Options = struct {
        n: usize,
        cached: usize = 0,
        ready: bool = false,
        dp2: bool = true,
        large: bool = false,
        fail: ?u1 = null,
    };

    fn check(o: Options) !void {
        const a = t.allocator;
        const stride: usize = if (o.large) 5120 * 2 else 8;
        var arena: std.heap.ArenaAllocator = .init(a);
        defer arena.deinit();
        const inputs = arena.allocator();
        const images = try inputs.alloc(Image, o.n);
        var expected: std.ArrayList(ImageSpan) = .empty;
        var serial: std.ArrayList(u8) = .empty;
        const seq = try inputs.alloc(i32, o.n * 420);
        @memset(seq, 79);
        var at: usize = 1;
        var masks = [2]u32{ 0, 0 };
        var cut: usize = 0;
        for (images, 0..) |*img, i| {
            const n = if (o.large) 411 + i else 4 + i % 5;
            const ready = o.ready and i % 3 == 0;
            const data = try inputs.alloc(u8, if (ready) n * stride else if (o.large) VisionPair.chunk + 73 else 4);
            @memset(data, @intCast(i + 1));
            if (!ready) {
                data[0] = @intCast(i);
                std.mem.writeInt(u16, data[1..3], @intCast(n), .little);
                data[data.len - 1] = ~data[0];
            }
            img.* = .{ .at = @intCast(at), .tokens = @intCast(n), .bytes = data, .rows = ready };
            try markPicture(seq, at, n, 79);
            if (i < o.cached) cut = at + n;
            if (pictureNeedsRows(at, n, cut)) {
                if (!ready) masks[if (o.dp2) i % 2 else 0] |= @as(u32, 1) << @intCast(i);
                try expected.append(inputs, .{ .at = at, .len = n, .row = serial.items.len / stride });
                try serial.appendNTimes(inputs, @intCast(i + 1), stride * n);
            }
            at += n + 1;
        }
        var pair: [2]std.c.fd_t = undefined;
        if (std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &pair) != 0) return error.SocketPair;
        var leader: link.Link = .{ .fd = pair[0] };
        defer leader.close();
        var m: Model = undefined;
        m.world = 2;
        m.fan = .{ .links = .{ leader, null, null } };
        var ln = testLanes(&m);
        ln.peer = leader;
        defer ln.wire.deinit(a);
        var rows: std.ArrayList(u8) = .empty;
        defer rows.deinit(a);
        var both: std.atomic.Value(usize) = .init(0);
        var local: Tower = .{ .dp2 = o.dp2, .stride = stride, .barrier = if (o.large and o.dp2) &both else null };
        var remote: VisionProbe = .{ .peer = .{ .fd = pair[1] }, .seq = seq, .tower = local, .expected = expected.items, .serial = serial.items };
        local.fail = o.fail == 0;
        remote.tower.fail = o.fail == 1;
        {
            const thread = try std.Thread.spawn(.{}, run, .{&remote});
            defer thread.join();
            errdefer _ = std.c.shutdown(leader.fd, std.c.SHUT.RDWR);
            const result = VisionPair.lead(&ln, @as(?*Tower, &local), images, expected.items, &rows, stride);
            if (o.fail) |rank| {
                try t.expectError(if (rank == 0) error.BadImagePayload else error.VisionPeerRefused, result);
            } else {
                try result;
                try t.expectEqualSlices(u8, serial.items, rows.items);
            }
            try ln.send(.done);
        }
        if (remote.err) |err| return err;
        try t.expectEqual(o.fail == null and o.cached < o.n, remote.installed);
        if (o.fail == null) try t.expectEqual(masks, [2]u32{ local.mask, remote.tower.mask });
    }
};

test "vision DP2 parity over a stream socket: original odd indices, prefix hits and ready rows" {
    for ([_]usize{ 0, 1, 2, 3, 17 }) |n| {
        try VisionProbe.check(.{ .n = n });
        try VisionProbe.check(.{ .n = n, .cached = @min(1, n), .ready = true });
        try VisionProbe.check(.{ .n = n, .cached = n });
        try VisionProbe.check(.{ .n = n, .dp2 = false });
    }
}

test "vision DP2 overlaps both encoders and chunks large transfers in both directions" {
    try VisionProbe.check(.{ .n = 2, .large = true });
    try VisionProbe.check(.{ .n = 1, .large = true, .dp2 = false });
}

test "vision DP2 refuses a failed encode on either rank without losing the next step" {
    try VisionProbe.check(.{ .n = 2, .fail = 0 });
    try VisionProbe.check(.{ .n = 2, .fail = 1 });
}

test "target rows apply masks and priors before the greedy draw and logprob readout" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const alloc = arena.allocator();
    const vocab = try lp.VocabIndex.build(alloc, &.{ "", "a", "b", "c" });
    const ctrl = try lp.CompiledControl.init(alloc, &vocab, &.{0}, .{ .kind = .regex, .text = "[ab]" }, .{
        .logit_bias = &.{.{ .id = 2, .value = 3 }},
    });
    var stream = try lanes.Stream.init(a, .{ .id = "test", .prompt = &.{3}, .max_new = 2, .eos = &.{0}, .logit_control = ctrl, .logprobs_cfg = .{ .enabled = true, .top_k = 20 } });
    defer stream.deinit(a);
    var m: Model = undefined;
    m.io = std.testing.io;
    var ln: Lanes = undefined;
    ln.gpa = a;
    ln.m = &m;
    var row = [_]f32{ 25, 2, 0, 40 };
    var result: lp.TokenLogprob = undefined;
    try std.testing.expectEqual(2, try ln.processRow(&stream, &row, 1, &result));
    try std.testing.expectEqualSlices(u32, &.{ 2, 1 }, result.top_tokens[0..result.top_len]);
    try std.testing.expectApproxEqAbs(-@log(1.0 + @exp(@as(f64, -1))), result.logprob, 1e-12);
    try std.testing.expectEqual(1, stream.logit_control.?.stats().count);
    @memset(&row, -std.math.inf(f32));
    try std.testing.expectError(error.EmptyLogitSupport, ln.processRow(&stream, &row, 2, null));
    try std.testing.expectError(error.EmptyLogitSupport, draw(&row, 2, null));
}

// CPU target rows, with a preceding peer row to exercise the group offset.
const GrammarTestWindow = struct {
    const V = 8;
    const Row = [V]f32;
    const empty: Row = @splat(-std.math.inf(f32));
    logits: [window_rows + 1]Row = @splat(empty),
    positions: [window_rows]u64 = undefined,
    sampled: [window_rows]u32 = undefined,
    drafts: [window_rows - 1]u32 = undefined,
    probs: [window_rows]lp.TokenLogprob = undefined,

    fn verify(f: *@This(), ln: *Lanes, s: *lanes.Stream, proposals: []const u32) !be.Verified {
        const rows = proposals.len + 1;
        @memcpy(f.drafts[0..proposals.len], proposals);
        for (f.positions[0..rows], 0..) |*p, r| p.* = s.cache_len + 1 + r;
        ln.m.logits = @as([*]f32, @ptrCast(&f.logits))[0 .. (window_rows + 1) * V];
        const w: be.Window = .{
            .stream = s,
            .pending = s.pending orelse 0,
            .held = @intCast(proposals.len),
            .tokens = &.{},
            .parents = null,
            .positions = f.positions[0..rows],
        };
        var o: be.Verified = .{
            .sampled = f.sampled[0..rows],
            .drafts = f.drafts[0..proposals.len],
            .logprobs = if (s.wantsLogprobs()) f.probs[0..rows] else null,
        };
        try ln.verifyConstrainedWindow(w, &o, 1, V);
        return o;
    }

    fn winners(f: *@This(), tokens: []const u32) void {
        f.* = .{};
        for (tokens, 1..) |id, r| {
            f.logits[r] = @splat(0);
            f.logits[r][id] = 9;
        }
    }

    fn pathLen(o: be.Verified) !usize {
        const a = std.testing.allocator;
        var ids: [window_rows]u32 = undefined;
        ids[0] = 0;
        @memcpy(ids[1..o.sampled.len], o.drafts);
        const parents = try lanes.accept.rowParents(a, o.sampled.len, null);
        defer a.free(parents);
        const path = try lanes.accept.acceptPath(a, ids[0..o.sampled.len], parents, o.sampled);
        defer a.free(path);
        return path.len;
    }
};

test "grammar speculation keyed draws and FP64 logprobs match serial weighted choices at every reached row" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const vocab = try lp.VocabIndex.build(a, &.{ "", "a", "b", "x", "y", ".", "!", "z" });
    const ctrl = try lp.CompiledControl.init(a, &vocab, &.{0}, .{ .kind = .choice, .text = "[\"ax.\",\"ay.\",\"bx.\",\"by.\",\"az!\"]" }, .{
        .choice_weights = &.{ 0.25, 0.5, 0.75, 1, 0.7 },
        .alpha = 1.25,
        .beta = 1.5,
        .step_allowed_token_ids = &.{ &.{ 1, 2 }, &.{ 3, 4 }, &.{ 5, 6 }, &.{0} },
        .step_logit_biases = &.{ &.{.{ .id = 1, .value = 0.5 }}, &.{.{ .id = 3, .value = 0.625 }} },
        .logit_bias = &.{.{ .id = 4, .value = 0.25 }},
    });
    var m: Model = undefined;
    m.io = t.io;
    var scratch = std.heap.ArenaAllocator.init(t.allocator);
    defer scratch.deinit();
    const gpa = scratch.allocator();
    var ln: Lanes = .{ .gpa = gpa, .m = &m, .peer = null };
    for ([_]f64{ 0, 0.7, 1 }) |temperature| {
        for ([_]u32{ 0, 4 }) |top_k| {
            const runs: usize = if (temperature == 0) 2 else 1000;
            var seen: [2]bool = @splat(false);
            for (0..runs) |seed| {
                defer _ = scratch.reset(.retain_capacity);
                var spec: lanes.stream.Spec = .{
                    .id = "serial",
                    .prompt = &.{7},
                    .max_new = 5,
                    .eos = &.{0},
                    .drafts = false,
                    .logit_control = ctrl,
                    .sampling = .{ .seed = seed, .temperature = temperature, .top_k = top_k, .top_p = 0.95, .min_p = 0.05 },
                    .logprobs_cfg = .{ .enabled = true, .top_k = 4 },
                };
                var serial = try lanes.Stream.init(gpa, spec);
                defer serial.deinit(gpa);
                spec.drafts = true;
                spec.grammar_spec = true;
                var s = try lanes.Stream.init(gpa, spec);
                defer s.deinit(gpa);
                try t.expect(s.drafts);
                s.cache_len = 37;
                var f: GrammarTestWindow = .{};
                for (0..4) |r| {
                    f.logits[r + 1] = .{ 90, 0.1, 0.2, 0.3, 0.4, 0.5, 20, 99 };
                    var row = f.logits[r + 1];
                    var p: lp.TokenLogprob = undefined;
                    const tok = try ln.processRow(&serial, &row, 38 + r, &p);
                    try t.expectEqual(1, try serial.commitVerified(gpa, &.{tok}, &.{0}, &.{p}));
                }
                const expected = serial.emitted();
                seen[expected[0] - 1] = true;
                var proposals = expected[0..3].*;
                const reject = seed % 2 == 1;
                if (reject) {
                    proposals[1] = 7; // illegal after either first token
                    f.logits[3] = GrammarTestWindow.empty;
                }
                const o = try f.verify(&ln, &s, &proposals);
                const n: usize = if (reject) 2 else 4;
                try t.expectEqual(n, try GrammarTestWindow.pathLen(o));
                try t.expect(!s.logit_failed and s.logit_control.?.step_index == 0);
                try t.expectEqual(n, s.logit_control.?.count);
                try t.expectEqualSlices(u32, expected[0..n], o.sampled[0..n]);
                try t.expectEqual(n, try s.commitVerified(gpa, o.sampled[0..n], &.{ 0, 1, 2, 3 }, o.logprobs));
                try t.expectEqualSlices(u32, expected[0..n], s.emitted());
                for (s.emitted_logprobs.items, serial.emitted_logprobs.items[0..n]) |p, ref| {
                    try t.expectEqual(ref.token, p.token);
                    try t.expectEqual(@as(u64, @bitCast(ref.logprob)), @as(u64, @bitCast(p.logprob)));
                    try t.expectEqual(ref.top_len, p.top_len);
                    try t.expectEqualSlices(u32, ref.top_tokens[0..ref.top_len], p.top_tokens[0..p.top_len]);
                    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(ref.top_logprobs[0..ref.top_len]), std.mem.sliceAsBytes(p.top_logprobs[0..p.top_len]));
                }
            }
            if (temperature > 0) try t.expect(seen[0] and seen[1]);
        }
    }
}

test "grammar speculation stops at the thinking boundary, EOS, length and the first reachable empty row" {
    const t = std.testing;
    const gpa = t.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var m: Model = undefined;
    m.io = t.io;
    var ln: Lanes = .{ .gpa = gpa, .m = &m, .peer = null };
    const vocab = try lp.VocabIndex.build(a, &.{ "", "", "think", "{", "}", "x", " ", "more" });
    const ctrl = try lp.CompiledControl.init(a, &vocab, &.{0}, .{ .kind = .json, .after = 1 }, .{});
    var s = try lanes.Stream.init(gpa, .{
        .id = "think",
        .prompt = &.{7},
        .max_new = 16,
        .eos = &.{0},
        .logit_control = ctrl,
        .grammar_spec = true,
        .think_budget = 8,
        .think_close = &.{ 1, 6 },
        .think_end = 1,
    });
    defer s.deinit(gpa);
    var f: GrammarTestWindow = .{};
    f.winners(&.{ 2, 7 });
    const rejected = try f.verify(&ln, &s, &.{ 2, 1, 3 });
    try t.expectEqual(2, try GrammarTestWindow.pathLen(rejected));
    try t.expectEqualSlices(u32, &.{ 2, 7, 0, 0 }, rejected.sampled);
    try t.expect(s.logit_control.?.waiting_for_after == 1 and !s.logit_failed);
    try t.expectEqual(2, try s.commit(gpa, rejected.sampled[0..2]));
    try t.expect(s.logit_control.?.waiting_for_after == 1);

    // Never consume a bonus row computed at the old adaptive loop depth.
    s.loop_params.depth = 2;
    s.loop_auto = true;
    ln.loop_think_only = true;
    f.winners(&.{ 2, 1, 3 });
    const downshift = try f.verify(&ln, &s, &.{ 2, 1 });
    try t.expectEqual(2, try GrammarTestWindow.pathLen(downshift));
    ln.loop_think_only = false;
    ln.loop_min_think_tokens = 3;
    f.winners(&.{ 2, 1, 3 });
    const upshift = try f.verify(&ln, &s, &.{ 2, 1 });
    try t.expectEqual(1, try GrammarTestWindow.pathLen(upshift));
    ln.loop_min_think_tokens = 0;

    // The highest raw logit after the close is illegal. Only '{' survives.
    f.winners(&.{ 2, 1, 3, 4, 0 });
    f.logits[3][5] = 100;
    f.logits[4][0] = 100;
    const accepted = try f.verify(&ln, &s, &.{ 2, 1, 3, 4, 0 });
    try t.expectEqual(5, try GrammarTestWindow.pathLen(accepted));
    try t.expectEqualSlices(u32, &.{ 2, 1, 3, 4, 0 }, accepted.sampled[0..5]);
    try t.expect(s.logit_control.?.waiting_for_after == 1 and !s.logit_failed);
    try t.expectEqual(5, try s.commit(gpa, accepted.sampled[0..5]));
    try t.expect(s.finished and s.reason == .stop and s.logit_control.?.accepting());

    for ([_]bool{ false, true }) |guard| {
        var budget = try lanes.Stream.init(gpa, .{
            .id = "budget",
            .prompt = &.{7},
            .max_new = 8,
            .eos = &.{0},
            .logit_control = ctrl,
            .grammar_spec = true,
            .think_budget = 2,
            .think_close = &.{ 1, 6 },
            .think_end = 1,
            .budget_guard = guard,
        });
        defer budget.deinit(gpa);
        f.winners(&.{ 2, 1, 3 });
        const natural = try f.verify(&ln, &budget, &.{ 2, 1 });
        try t.expectEqual(@as(usize, if (guard) 3 else 2), try GrammarTestWindow.pathLen(natural));
        try t.expectEqual(!guard, budget.thinkCut(natural.sampled[0..2]) != null);
        f.winners(&.{ 2, 7 });
        const cut = try f.verify(&ln, &budget, &.{ 2, 7 });
        try t.expectEqual(2, try GrammarTestWindow.pathLen(cut));
        try t.expectEqual(1, budget.thinkCut(cut.sampled[0..2]).?);
        try t.expect(!budget.logit_failed);
        budget.max_new = 1;
        f.winners(&.{2});
        const capped = try f.verify(&ln, &budget, &.{2});
        try t.expectEqual(1, try GrammarTestWindow.pathLen(capped));
        try t.expectEqual(1, try budget.commit(gpa, capped.sampled[0..1]));
        try t.expect(budget.logit_failed and budget.emitted().len == 1);
    }
    const empty = try lp.CompiledControl.init(a, &vocab, &.{0}, null, .{ .step_allowed_token_ids = &.{ &.{2}, &.{} } });
    var dead = try lanes.Stream.init(gpa, .{ .id = "empty", .prompt = &.{7}, .max_new = 4, .grammar_spec = true, .logit_control = empty });
    defer dead.deinit(gpa);
    f.winners(&.{ 2, 3 });
    const prefix = try f.verify(&ln, &dead, &.{2});
    try t.expectEqual(1, try GrammarTestWindow.pathLen(prefix));
    try t.expect(!dead.logit_failed);
    try t.expectEqual(1, try dead.commit(gpa, prefix.sampled[0..1]));
    f.winners(&.{3});
    _ = try f.verify(&ln, &dead, &.{});
    try t.expect(dead.logit_failed);
    try t.expectEqualSlices(u32, &.{2}, dead.emitted());
}

test "grammar speculation draft pruning respects grammar, EOS, length and guarded thinking" {
    const t = std.testing;
    const gpa = t.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const vocab = try lp.VocabIndex.build(a, &.{ "", "a", "b", "c", "d", "", "x", "y" });
    const ctrl = try lp.CompiledControl.init(a, &vocab, &.{0}, .{ .kind = .regex, .text = "ab[cd]" }, .{});
    var s = try lanes.Stream.init(gpa, .{
        .id = "prune",
        .prompt = &.{7},
        .max_new = 8,
        .eos = &.{0},
        .logit_control = ctrl,
        .grammar_spec = true,
        .grammar_spec_prune = true,
    });
    defer s.deinit(gpa);
    const confs = [_]f32{ 0, 0, 0, 0 };
    var out: [4]f64 = undefined;
    var held = [_]u32{ 1, 6, 3, 0 };
    survivals(&confs, &out);
    Lanes.applyGrammarDraftPolicy(&s, &held, &out);
    try t.expectEqualSlices(f64, &.{ 0.5, 0, 0, 0 }, &out);
    try t.expectEqual(6, held[1]);
    for (s.logit_control.?.cache.?.keys) |key| try t.expectEqual(null, key);
    held = .{ 1, 2, 4, 0 };
    survivals(&confs, &out);
    Lanes.applyGrammarDraftPolicy(&s, &held, &out);
    try t.expectEqualSlices(f64, &.{ 0.5, 0.25, 0.125, 0 }, &out);
    try t.expectEqual(1, try s.commit(gpa, &.{1}));
    s.max_new = 3;
    held = .{ 2, 3, 0, 0 };
    survivals(&confs, &out);
    Lanes.applyGrammarDraftPolicy(&s, &held, &out);
    try t.expectEqualSlices(f64, &.{ 0.5, 0, 0, 0 }, &out);
    try t.expectEqual(1, s.logit_control.?.step_index);

    const waiting = try lp.CompiledControl.init(a, &vocab, &.{0}, .{ .kind = .regex, .text = "ab", .after = 5 }, .{});
    var thinking = try lanes.Stream.init(gpa, .{
        .id = "thinking",
        .prompt = &.{7},
        .max_new = 8,
        .eos = &.{0},
        .logit_control = waiting,
        .think_budget = 2,
        .think_end = 5,
        .think_close = &.{5},
        .grammar_spec = true,
        .grammar_spec_prune = true,
    });
    defer thinking.deinit(gpa);
    for ([_]bool{ false, true }) |guard| {
        thinking.budget_guard = guard;
        held = .{ 6, 5, 1, 2 };
        survivals(&confs, &out);
        Lanes.applyGrammarDraftPolicy(&thinking, &held, &out);
        try t.expectEqual(@as(f64, if (guard) 0.25 else 0), out[1]);
        try t.expectEqual(guard, out[3] > 0);
        try t.expectEqual(5, thinking.logit_control.?.waiting_for_after.?);
        held = .{ 6, 7, 1, 2 };
        survivals(&confs, &out);
        Lanes.applyGrammarDraftPolicy(&thinking, &held, &out);
        try t.expectEqualSlices(f64, &.{ 0.5, 0, 0, 0 }, &out);
    }
}

test "grammar speculation pruned suffixes never allocate stale zero-chance rows" {
    const t = std.testing;
    const gpa = t.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const v = try lp.VocabIndex.build(a, &.{ "", "a", "b", "c", "d", "x", "y", "z" });
    const ctrl = try lp.CompiledControl.init(a, &v, &.{0}, .{ .kind = .regex, .text = "ab[cd]" }, .{});
    var s = try lanes.Stream.init(gpa, .{
        .id = "pruned",
        .prompt = &.{7},
        .max_new = 8,
        .eos = &.{0},
        .logit_control = ctrl,
        .grammar_spec = true,
        .grammar_spec_prune = true,
    });
    defer s.deinit(gpa);
    s.pending = 7;
    s.cache_len = 1;
    var m: Model = undefined;
    m.dr = null;
    m.tree_config = null;
    var ln: Lanes = .{ .gpa = gpa, .m = &m, .peer = null };
    defer ln.deinit();
    try ln.streams.put(gpa, &s, .{ .slot = 0, .base = 0, .end = 64, .nheld = 4, .held = .{ 1, 2, 5, 3, 0, 0, 0, 0 }, .confs = @splat(0) });
    var out: [4]f64 = undefined;
    try t.expect(try Lanes.probabilitiesFn(&ln, &s, &out));
    try t.expectEqualSlices(f64, &.{ 0.5, 0.25, 0, 0 }, &out);
    try t.expectEqual(0, s.logit_control.?.step_index);
    try t.expectEqual(null, try Lanes.suffixFn(&ln, &s, gpa));
    // A faster, wider graph bucket must not buy stale zero-chance rows.
    var cfg = try lanes.Config.init(gpa, .{
        .exact_width = 6,
        .mtp = true,
        .speculate = true,
        .drafts = 4,
        .draft_probabilities = true,
        .shared_costs = &.{ .{ .width = 3, .ms = 10 }, .{ .width = 4, .ms = 1 } },
    }, 6, 5);
    defer cfg.deinit(gpa);
    var clock: lanes.fake.FixedClock = .{};
    var engine = lanes.Engine.init(gpa, &cfg, ln.backend(), clock.clock());
    defer engine.deinit();
    s.next = .{ .count = 4 };
    var plans = [_]lanes.windows.Plan{try lanes.windows.plan(&engine, &s, null)};
    try lanes.windows.allocate(&engine, &plans);
    try t.expectEqual(2, plans[0].held);
    var ids: [max_streams][max_rows]i32 = undefined;
    var wins: [max_streams]Win = undefined;
    try ln.roundWins(&.{try lanes.windows.build(&engine, plans[0], false)}, &ids, &wins);
    try t.expectEqualSlices(i32, &.{ 7, 1, 2 }, wins[0].ids);
    var w: Wire = .{};
    defer w.deinit(gpa);
    try writeWin(&w, gpa, wins[0], false);
    var r: Reader = .{ .b = w.buf.items };
    var follower_ids: std.ArrayList(i32) = .empty;
    defer follower_ids.deinit(gpa);
    const follower = try readWin(&r, gpa, &follower_ids, false);
    try t.expectEqualSlices(i32, wins[0].ids, follower.ids);
}

test "grammar speculation checks stop strings and hesitation without consuming live guard state" {
    const t = std.testing;
    const gpa = t.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const vocab = try lp.VocabIndex.build(a, &.{ "", "a", "b", "c", "d", "x", "y", "z" });
    const ctrl = try lp.CompiledControl.init(a, &vocab, &.{0}, null, .{});
    var m: Model = undefined;
    m.io = t.io;
    var ln: Lanes = .{ .gpa = gpa, .m = &m, .peer = null };
    var s = try lanes.Stream.init(gpa, .{
        .id = "guard",
        .prompt = &.{7},
        .max_new = 300,
        .logit_control = ctrl,
        .grammar_spec = true,
        .think_end = 7,
        .think_close = &.{7},
        .hesitation = .{ .min_think = 0, .count = 2, .window = 8, .cues = &.{&.{1}} },
    });
    defer s.deinit(gpa);
    var f: GrammarTestWindow = .{};
    f.winners(&.{ 1, 1 });
    const guard = try f.verify(&ln, &s, &.{ 1, 1 });
    try t.expectEqual(2, try GrammarTestWindow.pathLen(guard));
    try t.expectEqual(0, s.hesitation.?.ends[0]);
    try t.expect(!s.logit_failed);
    try t.expectEqual(2, try s.commit(gpa, guard.sampled[0..2]));
    try t.expectEqualSlices(u32, &.{7}, s.force.items);
    const Stop = struct {
        fn check(ctx: *anyopaque, ids: []const u32) bool {
            const n: *usize = @ptrCast(@alignCast(ctx));
            n.* = ids.len;
            return std.mem.endsWith(u32, ids, &.{ 1, 2 });
        }
    };
    var length: usize = 0;
    var stopped = try lanes.Stream.init(gpa, .{
        .id = "stop",
        .prompt = &.{7},
        .max_new = 300,
        .logit_control = ctrl,
        .grammar_spec = true,
        .stop_check = .{ .ptr = &length, .check = Stop.check },
    });
    defer stopped.deinit(gpa);
    try t.expectEqual(1, try stopped.commit(gpa, &.{1}));
    f.winners(&.{2});
    const stop = try f.verify(&ln, &stopped, &.{2});
    try t.expectEqual(1, try GrammarTestWindow.pathLen(stop));
    try t.expectEqual(2, length);
    try t.expect(!stopped.logit_failed);
    const repeated: [255]u32 = @splat(3);
    try t.expectEqual(255, try stopped.commit(gpa, &repeated));
    f.winners(&.{3});
    const long = try f.verify(&ln, &stopped, &.{3});
    try t.expectEqual(1, try GrammarTestWindow.pathLen(long));
    try t.expectEqual(256, length);
    try t.expectEqual(1, try stopped.commit(gpa, long.sampled[0..1]));
    try t.expectEqual(257, length);
    try t.expect(!stopped.finished);
}
