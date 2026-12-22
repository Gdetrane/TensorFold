//! One stream (Python LaneStream) and the round loop's state for it (Python's dicts keyed by stream id).
const lp = @import("logits_processor.zig");
const rep_guard_mod = @import("rep_guard.zig");
const std = @import("std");
const shape = @import("shape.zig");
const call_gate = @import("call_gate.zig");
const plan_lanes = @import("plan_lanes.zig");
const Allocator = std.mem.Allocator;
const Proposer = @import("proposer.zig").Proposer;
const Sampling = @import("sampling.zig").Sampling;
const State = @import("depth.zig").State;

pub const governor = @import("governor.zig");

pub const Reason = enum {
    none,
    stop,
    length,
    @"error",
    cancelled,

    pub fn name(r: Reason) []const u8 {
        return if (r == .none) "" else @tagName(r);
    }
};

pub const Mode = enum { pipe, drain, verify, exit };

pub const loop_max_period: usize = 8;
pub const loop_min_run: usize = 256;
pub const loop_warm_in: usize = 64;
pub const cal_floor: f64 = 0.2; // the lowest survival scale a stream's calibration applies
pub const cal_max: usize = 32; // the granted drafts a round keeps for its calibration
const cal_steps = 24; // bisections of a round's per-draft survival

/// Return the shortest exact cycle at the end of a combined token prefix.
fn cycleAt(head: []const u32, tail: []const u32, n: usize) ?u32 {
    if (n < loop_min_run + 1) return null;
    for (1..loop_max_period + 1) |period| {
        if (n < loop_min_run + period) break;
        if (n - loop_min_run - period < loop_warm_in) break;
        var matches = true;
        for (1..loop_min_run + 1) |k| {
            const right = n - k;
            const left = right - period;
            const right_token = if (right < head.len) head[right] else tail[right - head.len];
            const left_token = if (left < head.len) head[left] else tail[left - head.len];
            if (right_token != left_token) {
                matches = false;
                break;
            }
        }
        if (matches) return @intCast(period);
    }
    return null;
}

/// The shortest exact period, or zero for a vocabulary collapse without an exact period.
pub fn detectThinkCollapse(head: []const u32, tail: []const u32, n: usize) ?u32 {
    const cycle_width = 256;
    if (n < loop_warm_in + cycle_width) return null;
    const cycle_start = n - cycle_width;
    var cycle_joined: [cycle_width]u32 = undefined;
    const cycle_win = blk: {
        if (n <= head.len) break :blk head[cycle_start..n];
        if (cycle_start >= head.len) break :blk tail[cycle_start - head.len .. n - head.len];
        const left = head[cycle_start..];
        @memcpy(cycle_joined[0..left.len], left);
        @memcpy(cycle_joined[left.len..], tail[0 .. n - head.len]);
        break :blk &cycle_joined;
    };
    for (1..17) |period| {
        if (cycle_win[cycle_width - 1] != cycle_win[cycle_width - 1 - period]) continue;
        const need = @max(64, 12 * period);
        if (std.mem.eql(u32, cycle_win[cycle_width - need .. cycle_width - period], cycle_win[cycle_width - need + period ..])) return @intCast(period);
    }

    // Rule B: quasi-periodic vocabulary collapse over a 512-token trailing window so
    // short algebraic/binary truth-table enumerations (e.g. 256-tok casework) never trigger.
    // Stride by committed position so speculative batch boundaries cannot shift the cut.
    const vocab_width = 512;
    if (n < loop_warm_in + vocab_width or n % 8 != 0) return null;
    const vocab_start = n - vocab_width;
    var vocab_joined: [vocab_width]u32 = undefined;
    const window = blk: {
        if (n <= head.len) break :blk head[vocab_start..n];
        if (vocab_start >= head.len) break :blk tail[vocab_start - head.len .. n - head.len];
        const left = head[vocab_start..];
        @memcpy(vocab_joined[0..left.len], left);
        @memcpy(vocab_joined[left.len..], tail[0 .. n - head.len]);
        break :blk &vocab_joined;
    };
    // Intern at most 40 tokens as IDs 1..40 in a 128-slot open-addressed table. Zero marks empty.
    const max_vocab = 40;
    var keys: [128]u32 = undefined;
    var ids: [128]u8 = @splat(0);
    var used: u8 = 0;
    var bigrams: [max_vocab + 1][max_vocab + 1]u16 = @splat(@splat(0));
    var previous: u8 = 0;
    var peak: u16 = 0;
    for (window, 0..) |token, i| {
        var slot: u7 = @intCast((token *% 0x9e3779b9) >> 25);
        while (ids[slot] != 0 and keys[slot] != token) slot +%= 1;
        if (ids[slot] == 0) {
            if (used == max_vocab) return null;
            used += 1;
            keys[slot] = token;
            ids[slot] = used;
        }
        const id = ids[slot];
        if (i > 0) {
            const count = &bigrams[previous][id];
            count.* += 1;
            peak = @max(peak, count.*);
        }
        previous = id;
    }
    return if (peak >= 48) 0 else null;
}

fn guardActive(s: *const Stream) bool {
    return (s.loop_guard or s.think_collapse_guard or s.stall != null or s.hesitation != null) and s.think_open and s.think_end >= 0 and s.loop_period == null;
}

const GuardHit = union(enum) { loop: u32, stall, hesitation };

fn guardAt(s: *const Stream, detector: ?*governor.Hesitation.Detector, head: []const u32, tail: []const u32, n: usize) ?GuardHit {
    // A queued close must fit entirely before the automatic answer reserve,
    // even when a legacy cycle or collapse check wins over the stall check.
    const end = n + s.think_close.len;
    if (s.budget_guard and end > s.think_budget) return null;
    if (s.think_collapse_guard or s.loop_guard) {
        const period = if (s.think_collapse_guard) detectThinkCollapse(head, tail, n) else cycleAt(head, tail, n);
        if (period) |p| return .{ .loop = p };
    }
    // Leave room for the whole forced sequence and at least one answer token.
    if (end >= s.max_new or (s.think_budget > 0 and end > s.think_budget)) return null;
    if (s.stall) |stall| if (stall.firesAt(head, tail, n)) return .stall;
    if (detector) |d| if (d.observe(head, tail, n)) return .hesitation;
    return null;
}

/// Return the first token index in a candidate batch that would fire the guard.
pub fn loopCut(s: *const Stream, tokens: []const u32) ?usize {
    if (!guardActive(s)) return null;
    const emitted = s.emitted();
    var trial: ?governor.Hesitation.Detector = if (s.hesitation) |d| d.* else null;
    const detector = if (trial) |*d| d else null;
    for (tokens, 0..) |token, i| {
        if (@as(i64, token) == s.think_end) return null;
        if (guardAt(s, detector, emitted, tokens, emitted.len + i + 1) != null) return i;
    }
    return null;
}

/// Return the detected period at the end of committed tokens, or null.
pub fn detectLoop(emitted: []const u32) ?u32 {
    return cycleAt(emitted, &.{}, emitted.len);
}

/// A stop-string check over the emitted tokens (the server's StopPolicy decodes their tail).
pub const StopCheck = struct {
    ptr: *anyopaque,
    check: *const fn (ptr: *anyopaque, emitted: []const u32) bool,
};

/// The host's answer to whether the stream's request was cancelled, asked between prompt chunks.
pub const CancelCheck = struct {
    ptr: *anyopaque,
    check: *const fn (ptr: *anyopaque) bool,
};

/// A kept prompt state the backend restores before its prompt pass (core/prompt_cache.zig), and where it keeps new ones.
pub const Reuse = struct {
    saved: ?*anyopaque = null, // the backend's copy of the state after `at` prompt tokens (null: start at 0)
    at: u32 = 0,
    marks: []const u32 = &.{}, // ascending: the pass cuts a chunk at each and calls `hook` there
    hook: ?MarkHook = null,
};

/// Called between prompt chunks, the pass standing at `at` (the GPU done with the chunk that ends there).
pub const MarkHook = struct {
    ptr: *anyopaque,
    at: *const fn (ptr: *anyopaque, s: *Stream, at: u32) void,
};

/// Drafts the backend holds for the stream's next round; a tree keeps its tokens and parents on the host.
pub const Held = struct {
    count: u32,
    tokens: ?[]u32 = null,
    parents: ?[]i32 = null,
};

/// An image in the prompt (a vision family's): the span of `tokens` positions from `at` it fills (each position carries
/// the image token id), and the payload its family's Vision.prepare made, or with `rows` its span's embedding rows
/// ready (a gate's input).
pub const Image = struct {
    at: u32,
    tokens: u32,
    bytes: []const u8,
    rows: bool = false,
};

/// A vision family's image input as a server renders it (engine_api.Info.vision): each image part becomes
/// `placeholder` (one token: `token`) in the template's text, and `prepare` turns the image's bytes into its span's
/// length and the payload the backend reads (Image.bytes), on the request's thread; on BadImage `problem` says why.
pub const Vision = struct {
    ctx: *anyopaque,
    placeholder: []const u8,
    token: u32,
    prepare: *const fn (ctx: *anyopaque, a: Allocator, bytes: []const u8, problem: *[]const u8) PrepareError!Prepared,

    pub const Prepared = struct { tokens: u32, payload: []const u8 };
    pub const PrepareError = error{ BadImage, OutOfMemory };
};

pub const CdSpace = enum(u8) { hidden, logits };
pub const CdRef = enum(u8) { prev = 0, first = 1 };
pub const LoopMode = enum(u8) { off = 0, auto = 1, always = 2 };
/// Persistent prompt state depends on the number of core passes and any hidden
/// update before the coda. Logits CD reads scratch coda rings after the forward.
pub fn loopPrefixTag(p: anytype) u64 {
    if (p.depth <= 1) return 0;
    if (p.cd_space == .logits or p.cd_omega == 0) return p.depth;
    const omega: u32 = @bitCast(p.cd_omega);
    return p.depth | (@as(u64, @backingInt(p.cd_ref)) << 8) | (@as(u64, omega) << 16);
}

pub const LoopRunParams = struct {
    depth: u8 = 1,
    cd_omega: f32 = 0.0,
    cd_ref: CdRef = .prev,
    cd_space: CdSpace = .hidden,
    cd_margin: f32 = 0,

    pub fn prefixTag(p: LoopRunParams) u64 {
        return loopPrefixTag(p);
    }

    pub fn canonical(p: LoopRunParams) LoopRunParams {
        if (!p.cdActive()) return .{ .depth = p.depth };
        var out = p;
        if (p.cd_space == .hidden or p.cd_margin == 0) out.cd_margin = 0;
        return out;
    }

    pub fn active(self: LoopRunParams) bool {
        return self.depth > 1;
    }

    pub fn cdActive(self: LoopRunParams) bool {
        return self.active() and self.cd_omega != 0;
    }
};

pub const Spec = struct {
    loop_params: LoopRunParams = .{},
    loop_auto: bool = false,
    id: []const u8,
    prompt: []const u32,
    prediction: []const u32 = &.{},
    max_new: u32,
    eos: []const u32 = &.{},
    sampling: ?Sampling = null,
    drafts: bool = true,
    grammar_spec: bool = false,
    grammar_spec_prune: bool = false,
    logprobs_cfg: lp.LogprobsConfig = .{},
    logit_control: ?*const lp.CompiledControl = null,
    proposer: ?Proposer = null,
    stop_check: ?StopCheck = null,
    cancel_check: ?CancelCheck = null,
    think_budget: u32 = 0,
    budget_guard: bool = false,
    stall: ?governor.Stall = null,
    hesitation: ?governor.Hesitation = null,
    think_close: []const u32 = &.{},
    think_end: i64 = -1,
    think_open: ?bool = null, // null: a budget or a guard with a close marker opens the block
    loop_guard: bool = false,
    think_collapse_guard: bool = false,
    rep_guard: ?rep_guard_mod.Config = null,
    chunks: []const u32 = &.{}, // where prefill chunks start after 0 (Python's PrefillPlan); empty: the backend's step
    reuse: Reuse = .{},
    images: []const Image = &.{}, // in prompt order; the caller's until the stream is released
    /// tool_choice required: the answer must open a call (null: the model may answer in text).
    call: ?struct {
        opener: u32,
        think_open: i64 = -1,
        think_end: i64 = -1,
        lead: []const u8 = "",
        names: []const []const u8 = &.{},
        tail: []const u8 = "",
        lex: call_gate.Lex,
    } = null,
};

/// Decode rounds for the other live streams between two prompt chunks (Stream.between).
pub const Between = struct {
    ptr: *anyopaque,
    /// Whether decode or parked service needs the boundary after a chunk.
    wanted: *const fn (ptr: *anyopaque) bool,
    /// Before a chunk, whether an interleaved decode round could advance a peer.
    /// Null for service-only hooks and hosts that use fixed chunks.
    decode_wanted: ?*const fn (ptr: *anyopaque) bool = null,
    run: *const fn (ptr: *anyopaque) anyerror!void,
};

pub const Stream = struct {
    loop_params: LoopRunParams = .{},
    loop_auto: bool = false,
    /// Cleared by the backend once the decoded state no longer matches the prompt's cache tag.
    can_keep_decoded: bool = true,
    id: []const u8,
    prompt_len: usize,
    prediction: []const u32 = &.{}, // borrowed from the request until finished, like eos and images
    max_new: u32,
    eos: []const u32,
    sampling: ?Sampling,
    drafts: bool,
    grammar_spec: bool = false,
    grammar_spec_prune: bool = false,
    logprobs_cfg: lp.LogprobsConfig = .{},
    logit_control: ?*lp.Session = null,
    emitted_logprobs: std.ArrayList(lp.TokenLogprob) = .empty,
    // Forced substitutions can be decided after another group reused the host logits.
    override_row: std.ArrayList(f32) = .empty,
    logit_failed: bool = false,

    proposer: ?Proposer,
    stop_check: ?StopCheck,
    cancel_check: ?CancelCheck,
    think_budget: u32,
    budget_guard: bool,
    stall: ?governor.Stall,
    hesitation: ?*governor.Hesitation.Detector = null,
    governor_fire: governor.Fire = .none,
    think_close: []const u32,
    think_end: i64,
    think_open: bool,
    loop_guard: bool,
    think_collapse_guard: bool = false,
    loop_period: ?u32 = null,
    rep_guard: ?rep_guard_mod.Config = null,
    rep_guard_hit: ?rep_guard_mod.Hit = null,
    chunks: []const u32,
    reuse: Reuse = .{},
    images: []const Image = &.{},
    /// Prefill interleave (TF_DS_PREFILL_INTERLEAVE_MS): the host's decode rounds for the OTHER live streams, which a
    /// backend may call between two of this stream's prompt chunks; null: the pass runs whole, as before.
    between: ?Between = null,
    /// A cut-in's bound (Engine.cut_in; 0: none): its pass, which runs whole between another's pieces, computes at
    /// most this many tokens past the state it resumes; a backend that finds the state gone as the pass opens refuses
    /// it (error.FillBusy) before it runs, and it waits for that pass as a long prompt does.
    cut_in: u32 = 0,
    cached: u32 = 0, // prompt tokens the backend restored from `reuse` (its prompt pass started there)
    reuse_failed: bool = false, // the backend's restore of `reuse` failed: it prefilled from 0
    context: std.ArrayList(u32) = .empty,
    pending: ?u32 = null,
    force: std.ArrayList(u32) = .empty,
    cache_len: u64 = 0,
    finished: bool = false,
    reason: Reason = .none,
    rounds: u64 = 0,
    drafted: u64 = 0,
    accepted: u64 = 0,
    branch_rows: u64 = 0, // suffix-match branch rows verified (lanes/fill.zig)
    branch_accepted: u64 = 0, // of those, rows on the accepted path
    graft_hit: f64 = 1, // recent share of grafted rows kept; a read of the chain that grafted none counts as a miss
    odds: ?shape.Odds = null, // how often the target took the head's rank-r lane at each depth (head trees)
    lanes: ?shape.Shape = null, // the shape of the held tree drafts
    landed: [shape.max_depth][shape.ranks][2]u32 = @splat(@splat(.{ 0, 0 })), // tree lanes verified and taken
    picks: [plan_lanes.sizes.len + 1]u32 = @splat(0), // the planner's picks: each tree size, then chain + grafts
    graft_room: ?u32 = null, // grafted rows the planner left this round's window (null: no planner)
    held_levels: u32 = 0, // head levels drafted for the held window
    round_over: ?f64 = null, // the stream's round time beyond its window and head levels (ms, recent): chains
    tree_over: ?f64 = null, // and trees
    measured: [plan_lanes.sizes.len + 1]plan_lanes.Measured = @splat(.{}), // each pick's round times past its table price
    priced: ?struct { choice: usize, ms: f64 } = null, // the pick that shaped the held window, at its table price
    min_rows: u32 = 0,
    paused: bool = false,
    depth: ?State = null,
    mode: ?Mode = null,
    next: ?Held = null,
    inflight: ?u64 = null,
    served: ?u64 = null,
    granted: ?u32 = null,
    cal: f64 = 1.0, // realised over predicted drafts, a moving average (TF_DS_T25_DRAFT_CAL)
    cal_raw: [cal_max]f64 = @splat(0.0), // the granted drafts' cumulative chances this round, before calibration
    cal_n: usize = 0, // and how many (0: none)
    cal_kept: f64 = 0.0, // moving averages of the drafts kept and of the drafts the chances expected, over verified rounds
    cal_sum: f64 = 0.0, // (0: no round yet)
    cal_c: f64 = 1.0, // the per-draft survival the last verified round solved for
    cal_rounds: u64 = 0, // calibrated verifies, for the log
    copy_index: @import("copy_index.zig").Matcher = .{},
    deferred_head: ?u64 = null,
    copy_width: ?u32 = null,
    gate: ?call_gate.Gate = null,

    pub fn wantsLogprobs(s: *const Stream) bool {
        return s.logprobs_cfg.enabled;
    }
    pub fn isConstrained(s: *const Stream) bool {
        return s.logit_control != null;
    }
    pub fn needsFullLogits(s: *const Stream) bool {
        return s.isConstrained() or s.wantsLogprobs();
    }
    pub fn failLogits(s: *Stream) void {
        s.logit_failed = true;
        s.reason = .@"error";
        s.finished = true;
        s.drafts = false;
    }
    pub fn saveOverride(s: *Stream, gpa: Allocator, row: []const f32) !void {
        if (!s.wantsLogprobs()) return;
        if (s.gate == null and s.think_budget == 0 and s.stall == null and s.hesitation == null and !s.think_collapse_guard and s.force.items.len == 0) return;
        try s.override_row.resize(gpa, row.len);
        @memcpy(s.override_row.items, row);
    }
    pub fn init(gpa: Allocator, spec: Spec) !Stream {
        const grammar_spec = spec.grammar_spec and (spec.logit_control == null or spec.logit_control.?.cfg.hook == null);
        const can_override = spec.call != null or spec.think_budget > 0 or spec.stall != null or spec.hesitation != null or spec.think_collapse_guard;
        const drafts = spec.drafts and (spec.logit_control == null or grammar_spec) and !(spec.logprobs_cfg.enabled and can_override);
        const collapse_guard = spec.think_collapse_guard and spec.loop_params.active();
        const can_close = spec.think_close.len > 0 and spec.think_end >= 0;
        const stall = if (can_close) spec.stall else null;
        const hesitation = if (can_close) spec.hesitation else null;
        var s: Stream = .{
            .id = spec.id,
            .loop_params = spec.loop_params,
            .loop_auto = spec.loop_auto and spec.loop_params.active(),
            .prompt_len = spec.prompt.len,
            .prediction = spec.prediction,
            .max_new = spec.max_new,
            .eos = spec.eos,
            .sampling = spec.sampling,
            .drafts = drafts,
            .grammar_spec = grammar_spec,
            .grammar_spec_prune = grammar_spec and spec.grammar_spec_prune,
            .logprobs_cfg = spec.logprobs_cfg,
            .proposer = if (drafts) spec.proposer else null,
            .stop_check = spec.stop_check,
            .cancel_check = spec.cancel_check,
            .think_budget = spec.think_budget,
            .budget_guard = spec.budget_guard and spec.think_budget > 0 and spec.think_end >= 0,
            .stall = stall,
            .think_close = spec.think_close,
            .think_end = spec.think_end,
            .think_open = spec.think_open orelse (spec.think_budget > 0 or stall != null or hesitation != null or ((spec.loop_guard or collapse_guard) and spec.think_end >= 0)),
            .loop_guard = spec.loop_guard,
            .think_collapse_guard = collapse_guard,
            .rep_guard = spec.rep_guard,
            .chunks = spec.chunks,
            .reuse = spec.reuse,
            .images = spec.images,
        };
        if (spec.call) |c| {
            s.gate = call_gate.Gate.afterPrompt(spec.prompt, c.opener, c.think_open, c.think_end, c.lex, c.lead, c.names, c.tail);
        }
        errdefer s.deinit(gpa);
        if (spec.logit_control) |c| s.logit_control = try lp.Session.init(gpa, c, spec.max_new);
        try s.context.appendSlice(gpa, spec.prompt);
        if (stall != null or hesitation != null) try s.force.ensureTotalCapacity(gpa, spec.think_close.len);
        if (hesitation) |cfg| {
            if (cfg.count == 0 or cfg.count > governor.Hesitation.max_count or cfg.count > cfg.window or cfg.cues.len == 0) return error.InvalidHesitation;
            const detector = try gpa.create(governor.Hesitation.Detector);
            detector.* = .{ .cfg = cfg };
            s.hesitation = detector;
        }
        return s;
    }

    pub fn deinit(s: *Stream, gpa: Allocator) void {
        if (s.gate) |*g| g.deinit(gpa);
        if (s.logit_control) |control| control.deinit();
        s.emitted_logprobs.deinit(gpa);
        s.override_row.deinit(gpa);
        s.context.deinit(gpa);
        s.force.deinit(gpa);
        if (s.hesitation) |d| gpa.destroy(d);
        s.dropRoundState(gpa);
    }

    /// Forget the round loop's state (Python `_release_stream_state`).
    pub fn dropRoundState(s: *Stream, gpa: Allocator) void {
        if (s.depth) |*d| d.deinit(gpa);
        s.dropHeld(gpa);
        s.depth = null;
        s.mode = null;
        s.inflight = null;
        s.served = null;
        s.granted = null;
        s.cal_n = 0;
        s.deferred_head = null;
        s.copy_width = null;
        s.copy_index.deinit(gpa);
    }

    pub fn dropHeld(s: *Stream, gpa: Allocator) void {
        if (s.next) |h| {
            if (h.tokens) |t| gpa.free(t);
            if (h.parents) |p| gpa.free(p);
        }
        s.next = null;
        if (s.lanes) |l| l.deinit(gpa);
        s.lanes = null;
    }

    pub fn prompt(s: *const Stream) []const u32 {
        return s.context.items[0..s.prompt_len];
    }

    pub fn emitted(s: *const Stream) []const u32 {
        return s.context.items[s.prompt_len..];
    }

    pub fn budgetLeft(s: *const Stream) i64 {
        return @as(i64, s.max_new) - @as(i64, @intCast(s.emitted().len));
    }

    /// Whether the request was cancelled (false with no hook); a prompt pass asks before each chunk.
    pub fn isCancelled(s: *const Stream) bool {
        const c = s.cancel_check orelse return false;
        return c.check(c.ptr);
    }

    fn budgetActive(s: *const Stream) bool {
        return s.think_open and s.think_budget > 0 and s.think_close.len > 0;
    }

    /// Index to replace with the close token, or null if the block closed first.
    pub fn thinkCut(s: *const Stream, tokens: anytype) ?usize {
        if (!s.budgetActive()) return null;
        const done = s.emitted().len;
        for (tokens, 0..) |t, i| {
            if (done + i + 1 >= s.think_budget) {
                if (s.budget_guard and @as(i64, t) == s.think_end) return null;
                return i;
            }
            if (@as(i64, t) == s.think_end) return null;
        }
        return null;
    }

    /// Python `think_cut([-1]) == 0`: the next position is the budget's cut.
    pub fn cutsNext(s: *const Stream) bool {
        return s.budgetActive() and s.emitted().len + 1 >= s.think_budget;
    }

    /// Begin the thinking budget's close: its first token now, the rest forced after it.
    pub fn startClose(s: *Stream, gpa: Allocator) !u32 {
        s.think_open = false;
        s.force.clearRetainingCapacity();
        if (s.budget_guard) {
            // The marker itself occupies B-R. Forcing the formatting newlines
            // here would consume answer slots and change a natural close at B-R.
            s.governor_fire = .budget;
            return @intCast(s.think_end);
        }
        try s.force.appendSlice(gpa, s.think_close[1..]);
        return s.think_close[0];
    }

    /// Tokens a round may commit before the length limit or the thinking budget's cut.
    pub fn draftRoom(s: *const Stream) i64 {
        var room = s.budgetLeft();
        if (s.budgetActive()) room = @min(room, @as(i64, s.think_budget) - @as(i64, @intCast(s.emitted().len)));
        return room;
    }

    pub fn isEos(s: *const Stream, token: u32) bool {
        return std.mem.indexOfScalar(u32, s.eos, token) != null;
    }

    pub fn speculativeGuardFires(s: *const Stream, detector: ?*governor.Hesitation.Detector, tail: []const u32, n: usize) bool {
        return guardActive(s) and guardAt(s, detector, s.emitted(), tail, n) != null;
    }

    /// The survival scale the allocation uses: a cold or noisy stream cannot collapse its depth to nothing.
    pub fn calScale(s: *const Stream) f64 {
        return std.math.clamp(s.cal, cal_floor, 1.0);
    }

    /// Remember the granted drafts' raw cumulative chances for the round's verify.
    pub fn predict(s: *Stream, chances: []const f64) void {
        s.cal_n = @min(chances.len, cal_max);
        @memcpy(s.cal_raw[0..s.cal_n], chances[0..s.cal_n]);
    }

    /// The drafts the allocation expected to land this round.
    pub fn predicted(s: *const Stream) f64 {
        var sum: f64 = 0.0;
        for (s.cal_raw[0..s.cal_n]) |p| sum += p;
        return sum;
    }

    /// Fold the round into the averages of kept and expected drafts, weight `w`, and set `cal` to the per-draft
    /// survival whose expected drafts are the average's share of this round's chances. A per-round ratio would bias
    /// `cal` low: its noise is clipped at 1 on one side only.
    pub fn observeCal(s: *Stream, w: f64, kept: f64) void {
        const n = s.cal_n;
        if (n == 0) return;
        const expected = s.predicted();
        if (!(expected > 0.0)) return;
        const realised = std.math.clamp(kept, 0.0, @as(f64, @floatFromInt(n)));
        if (s.cal_sum > 0.0) {
            s.cal_kept = (1.0 - w) * s.cal_kept + w * realised;
            s.cal_sum = (1.0 - w) * s.cal_sum + w * expected;
        } else {
            s.cal_kept = realised;
            s.cal_sum = expected;
        }
        s.cal_c = survival(s.cal_raw[0..n], s.cal_kept / s.cal_sum * expected);
        s.cal = s.cal_c;
    }

    /// One line on stderr for the probe: the round, what it predicted, and what the next allocation will see.
    pub fn logCal(s: *Stream, every: u32, rows: usize, kept: usize, tokens: usize) void {
        s.cal_rounds += 1;
        if (every == 0 or s.cal_rounds % every != 0) return;
        var buf: [1024]u8 = undefined;
        var at: usize = 0;
        const n = s.cal_n;
        at += (std.fmt.bufPrint(buf[at..], "tf-cal {{\"stream\": \"{s}\", \"rows\": {d}, \"granted\": {d}, \"kept\": {d}, \"pred_sum\": {d:.3}, \"chances\": [", .{ s.id, rows, n, kept, s.predicted() }) catch return).len;
        for (s.cal_raw[0..n], 0..) |p, i| at += (std.fmt.bufPrint(buf[at..], "{s}{d:.3}", .{ if (i > 0) ", " else "", p }) catch return).len;
        at += (std.fmt.bufPrint(buf[at..], "], \"c\": {d:.3}, \"cal\": {d:.3}, \"next\": [", .{ s.cal_c, s.cal }) catch return).len;
        const scale = s.calScale();
        var factor: f64 = 1.0;
        for (s.cal_raw[0..n], 0..) |p, i| {
            factor *= scale;
            at += (std.fmt.bufPrint(buf[at..], "{s}{d:.3}", .{ if (i > 0) ", " else "", p * factor }) catch return).len;
        }
        at += (std.fmt.bufPrint(buf[at..], "], \"tokens\": {d}}}\n", .{tokens}) catch return).len;
        std.debug.print("{s}", .{buf[0..at]});
    }

    /// The per-draft survival c in [cal_floor, 1] with sum_i c^i * chances[i-1] = kept (kept clamped to the drafts).
    pub fn survival(chances: []const f64, kept: f64) f64 {
        var total: f64 = 0.0;
        for (chances) |p| total += p;
        const want = std.math.clamp(kept, 0.0, @as(f64, @floatFromInt(chances.len)));
        if (want >= total) return 1.0;
        if (expectedKept(chances, cal_floor) >= want) return cal_floor;
        var lo: f64 = cal_floor;
        var hi: f64 = 1.0;
        for (0..cal_steps) |_| {
            const mid = 0.5 * (lo + hi);
            if (expectedKept(chances, mid) < want) lo = mid else hi = mid;
        }
        return 0.5 * (lo + hi);
    }

    fn expectedKept(chances: []const f64, c: f64) f64 {
        var sum: f64 = 0.0;
        var factor: f64 = 1.0;
        for (chances) |p| {
            factor *= c;
            sum += factor * p;
        }
        return sum;
    }

    /// Append tokens until the stream finishes; how many landed (a prefix of `tokens`).
    pub fn commit(s: *Stream, gpa: Allocator, tokens: []const u32) !usize {
        return s.commitVerified(gpa, tokens, &.{}, null);
    }

    /// Keep a probability only when the corresponding token lands. The
    /// accepted path indexes target rows, not positions in the draft list.
    pub fn commitVerified(s: *Stream, gpa: Allocator, tokens: []const u32, path: []const u32, probs: ?[]const lp.TokenLogprob) !usize {
        if (s.wantsLogprobs() != (probs != null)) {
            s.failLogits();
            return 0;
        }
        if (probs != null) try s.emitted_logprobs.ensureUnusedCapacity(gpa, tokens.len);
        defer if (probs != null) {
            s.override_row.clearRetainingCapacity();
            std.debug.assert(s.emitted_logprobs.items.len == s.emitted().len);
        };
        var landed: usize = 0;
        for (tokens) |t| {
            if (s.finished) break;
            if (probs) |rows| {
                const p = &rows[path[landed]];
                // Gate and budget corrections are decided on the host after
                // verify. Their one target row was retained before reuse.
                const slot = &s.emitted_logprobs.unusedCapacitySlice()[0];
                if (p.token == t) {
                    slot.* = p.*;
                } else {
                    slot.* = lp.extractLogprob(s.override_row.items, t, s.logprobs_cfg.top_k) catch {
                        s.failLogits();
                        break;
                    };
                }
            }
            if (s.logit_control) |control| {
                control.commit(t) catch {
                    s.failLogits();
                    break;
                };
            }
            try s.context.append(gpa, t);
            if (probs != null) s.emitted_logprobs.items.len += 1;
            landed += 1;
            if (s.gate) |*g| g.observe(gpa, t) catch return error.OutOfMemory;
            if (@as(i64, t) == s.think_end) s.think_open = false;
            const fire = if (guardActive(s)) guardAt(s, s.hesitation, s.emitted(), &.{}, s.emitted().len) else null;
            if (s.isEos(t) or s.stopped()) {
                s.finishEarly(.stop);
            } else if (fire) |hit| {
                switch (hit) {
                    .loop => |period| s.loop_period = period,
                    .stall => s.governor_fire = .stall,
                    .hesitation => s.governor_fire = .hesitation,
                }
                if (s.emitted().len >= s.max_new) {
                    s.finished = true;
                    s.reason = .length;
                } else if (s.think_close.len == 0) {
                    s.finished = true;
                    s.reason = .stop;
                } else {
                    s.think_open = false;
                    s.force.clearRetainingCapacity();
                    try s.force.appendSlice(gpa, s.think_close);
                    if (s.wantsLogprobs()) s.drafts = false;
                }
                break;
            } else if (s.emitted().len >= s.max_new) {
                s.finished = true;
                s.reason = .length;
            } else if (s.rep_guard != null and !s.isConstrained()) {
                // A constrained prefix may still need tokens to become accepting.
                if (rep_guard_mod.check(s.emitted(), s.rep_guard.?)) |hit| {
                    s.rep_guard_hit = hit;
                    s.finishEarly(.length);
                    break;
                }
            }
        }
        if (s.finished) if (s.logit_control) |control| {
            if (!control.accepting()) s.failLogits();
        };
        return landed;
    }

    fn finishEarly(s: *Stream, reason: Reason) void {
        // A later row in this verify may already have a budget marker queued.
        if (s.governor_fire == .budget and s.emitted().len < s.think_budget) s.governor_fire = .none;
        s.finished = true;
        s.reason = reason;
    }

    fn stopped(s: *const Stream) bool {
        const c = s.stop_check orelse return false;
        return c.check(c.ptr, s.emitted());
    }

    pub fn popForce(s: *Stream) ?u32 {
        if (s.force.items.len == 0) return null;
        return s.force.orderedRemove(0);
    }
};

test "governors preserve the full target row and disable drafting only with logprobs" {
    const gpa = std.testing.allocator;
    const row = [_]f32{ 2, 1, 0 };
    for (0..3) |mode| {
        for ([_]bool{ false, true }) |enabled| {
            var s = try Stream.init(gpa, .{
                .id = "governor",
                .prompt = &.{1},
                .max_new = 8,
                .logprobs_cfg = .{ .enabled = enabled },
                .think_close = &.{2},
                .think_end = 2,
                .stall = if (mode == 0) .{} else null,
                .hesitation = if (mode == 1) .{ .cues = &.{&.{1}} } else null,
                .loop_params = .{ .depth = 2 },
                .think_collapse_guard = mode == 2,
            });
            defer s.deinit(gpa);
            try std.testing.expectEqual(!enabled, s.drafts);
            try s.saveOverride(gpa, &row);
            if (!enabled) {
                try std.testing.expectEqual(0, s.override_row.capacity);
                continue;
            }
            try std.testing.expectEqualSlices(f32, &row, s.override_row.items);
            _ = try s.commitVerified(gpa, &.{2}, &.{0}, &.{try lp.extractLogprob(&row, 0, 0)});
            try std.testing.expectEqual(1, s.emitted_logprobs.items.len);
            try std.testing.expectEqual((try lp.extractLogprob(&row, 2, 0)).logprob, s.emitted_logprobs.items[0].logprob);
        }
    }
}

test "commit stops at eos and length" {
    const gpa = std.testing.allocator;
    var s = try Stream.init(gpa, .{ .id = "a", .prompt = &.{ 1, 2 }, .max_new = 3, .eos = &.{9} });
    defer s.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 2), try s.commit(gpa, &.{ 5, 9, 7 }));
    try std.testing.expectEqualSlices(u32, &.{ 5, 9 }, s.emitted());
    try std.testing.expect(s.finished and s.reason == .stop);
}

test "rep guard defaults off and never includes the prompt" {
    const gpa = std.testing.allocator;
    const repeated: [1000]u32 = @splat(7);
    var off = try Stream.init(gpa, .{ .id = "off", .prompt = &.{1}, .max_new = repeated.len });
    defer off.deinit(gpa);
    try off.context.ensureUnusedCapacity(gpa, repeated.len);
    try std.testing.expectEqual(repeated.len, try off.commit(std.testing.failing_allocator, &repeated));
    try std.testing.expectEqualSlices(u32, &repeated, off.emitted());
    try std.testing.expect(off.reason == .length and off.rep_guard == null and off.rep_guard_hit == null);

    var on = try Stream.init(gpa, .{ .id = "echo", .prompt = &repeated, .max_new = 200, .rep_guard = .{} });
    defer on.deinit(gpa);
    try on.context.ensureUnusedCapacity(gpa, 200);
    try std.testing.expectEqual(4, try on.commit(std.testing.failing_allocator, &.{ 7, 8, 9, 10 }));
    try std.testing.expect(!on.finished and on.rep_guard_hit == null);
    try std.testing.expectEqual(64, try on.commit(std.testing.failing_allocator, &repeated));
    try std.testing.expectEqual(68, on.rep_guard_hit.?.total_tokens);
}

test "rep guard cuts a verified batch at the trigger and keeps exactly its accepted logprobs" {
    const gpa = std.testing.allocator;
    var s = try Stream.init(gpa, .{ .id = "tree", .prompt = &.{1}, .max_new = 256, .rep_guard = .{}, .logprobs_cfg = .{ .enabled = true } });
    defer s.deinit(gpa);
    try std.testing.expect(s.drafts);
    const prefix: [62]u32 = @splat(7);
    const path: [62]u32 = @splat(0);
    const rows = [_]lp.TokenLogprob{
        .{ .token = 7, .logprob = -1 }, .{ .token = 8, .logprob = -2 },
        .{ .token = 7, .logprob = -3 }, .{ .token = 9, .logprob = -4 },
        .{ .token = 5, .logprob = -5 },
    };
    try std.testing.expectEqual(62, try s.commitVerified(gpa, &prefix, &path, &rows));
    try std.testing.expectEqual(2, try s.commitVerified(gpa, &.{ 7, 7, 9, 5 }, &.{ 0, 2, 3, 4 }, &rows));
    try std.testing.expect(s.finished and s.reason == .length and !s.logit_failed);
    try std.testing.expectEqual(64, s.rep_guard_hit.?.total_tokens);
    try std.testing.expectEqual(64, s.emitted().len);
    try std.testing.expectEqual(s.emitted().len, s.emitted_logprobs.items.len);
    try std.testing.expectEqual(-3, s.emitted_logprobs.items[63].logprob);
}

test "rep guard yields to EOS, the thinking governor and the normal length cap" {
    const gpa = std.testing.allocator;
    const ids: [64]u32 = @splat(7);
    for (0..3) |case| {
        var s = try Stream.init(gpa, .{
            .id = "priority",
            .prompt = &.{1},
            .max_new = if (case == 2) 64 else 128,
            .rep_guard = .{},
            .stall = if (case == 1) .{ .min_think_tokens = 64, .window = 16 } else null,
            .think_close = &.{91},
            .think_end = 91,
        });
        defer s.deinit(gpa);
        try std.testing.expectEqual(63, try s.commit(gpa, ids[0..63]));
        // Arm EOS only for the last token to exercise an exact tie.
        if (case == 0) s.eos = &.{7};
        try std.testing.expectEqual(1, try s.commit(gpa, ids[63..]));
        try std.testing.expect(s.rep_guard_hit == null);
        switch (case) {
            0 => try std.testing.expect(s.finished and s.reason == .stop),
            1 => try std.testing.expect(!s.finished and s.governor_fire == .stall and s.popForce() == 91),
            else => try std.testing.expect(s.finished and s.reason == .length),
        }
    }
}

test "rep guard bypasses json_schema, json_object, guided_regex, guided_choice and allowed_token_ids" {
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const vocab = try lp.VocabIndex.build(a, &.{ "", "0,", "{\"x\":[", "0]}", "x", "!" });
    const xs: [256]u8 = @splat('x');
    const specs = [_]?lp.Structure{
        .{ .kind = .json_schema, .text =
        \\{"type":"object","properties":{"x":{"type":"array","items":{"type":"integer"}}},"required":["x"]}
        },
        .{ .kind = .json },
        .{ .kind = .regex, .text = "x+!" },
        .{ .kind = .choice, .text = "[\"" ++ xs ++ "!\"]" },
        null,
    };
    for (specs, 0..) |spec, i| {
        const ctl: lp.LogitControl = if (spec == null) .{ .allowed_token_ids = &.{ 0, 4, 5 } } else .{};
        const compiled = try lp.CompiledControl.init(a, &vocab, &.{0}, spec, ctl);
        var s = try Stream.init(gpa, .{ .id = "constrained", .prompt = &.{1}, .max_new = 300, .eos = &.{0}, .rep_guard = .{}, .logit_control = compiled });
        defer s.deinit(gpa);
        try std.testing.expect(s.isConstrained());
        const json = i < 2;
        if (json) try std.testing.expectEqual(1, try s.commit(gpa, &.{2}));
        const run: [256]u32 = @splat(if (json) 1 else 4);
        try std.testing.expectEqual(run.len, try s.commit(gpa, &run));
        try std.testing.expect(!s.finished and s.rep_guard_hit == null);
        try std.testing.expectEqual(2, try s.commit(gpa, &.{ if (json) 3 else 5, 0 }));
        try std.testing.expect(s.reason == .stop and !s.logit_failed and s.logit_control.?.accepting());
    }
}

test "loop guard stops at the cap even when no cycle fires" {
    const gpa = std.testing.allocator;
    var tokens: [20]u32 = undefined;
    for (&tokens, 0..) |*token, i| token.* = @intCast(100 + i);
    var guarded = try Stream.init(gpa, .{ .id = "guarded", .prompt = &.{1}, .max_new = 10, .think_close = &.{ 90, 91, 92 }, .think_end = 91, .loop_guard = true });
    defer guarded.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 10), try guarded.commit(gpa, &tokens));
    try std.testing.expect(guarded.finished and guarded.reason == .length);
}

test "loop guard fires, closes thinking, and latches once" {
    const gpa = std.testing.allocator;
    var tokens: std.ArrayList(u32) = .empty;
    defer tokens.deinit(gpa);
    for (0..loop_warm_in) |i| try tokens.append(gpa, @intCast(1000 + i));
    for (0..257) |_| try tokens.append(gpa, 7);
    var s = try Stream.init(gpa, .{ .id = "loop", .prompt = &.{1}, .max_new = 400, .think_close = &.{ 90, 91, 92 }, .think_end = 91, .loop_guard = true });
    defer s.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 321), try s.commit(gpa, tokens.items));
    try std.testing.expectEqual(@as(u32, 1), s.loop_period.?);
    try std.testing.expect(!s.finished and !s.think_open and s.force.items.len == 3);
    while (s.popForce()) |token| _ = try s.commit(gpa, &.{token});
    try std.testing.expect(!s.finished and s.force.items.len == 0);
    _ = try s.commit(gpa, &.{8});
    try std.testing.expect(!s.finished and s.loop_period.? == 1);
}

test "think collapse requires the calibrated suffix for each exact period" {
    var tokens: [321]u32 = undefined;
    for (1..17) |period| {
        for (&tokens, 0..) |*t, i| t.* = @intCast(1000 + i);
        const need = @max(64, 12 * period);
        for (tokens[tokens.len - need ..], 0..) |*t, i| t.* = @intCast(i % period);
        // One token short, with high diversity elsewhere so the vocabulary rule cannot fire.
        try std.testing.expectEqual(null, detectThinkCollapse(&tokens, &.{}, 320));
        for ([_]usize{ 0, 64, 65, 66, 287, 320, 321 }) |split|
            try std.testing.expectEqual(@as(?u32, @intCast(period)), detectThinkCollapse(tokens[0..split], tokens[split..], 321));
    }
    @memset(&tokens, 1);
    try std.testing.expectEqual(null, detectThinkCollapse(&tokens, &.{}, 319));
    try std.testing.expectEqual(@as(?u32, 1), detectThinkCollapse(&tokens, &.{}, 320));
}

test "think collapse needs both 40 or fewer tokens and at least 48 identical bigrams over 512 tokens" {
    var tokens: [576]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i % 38);
    // Two distinct token IDs colliding in the 128-slot table to exercise linear-probe wrap.
    const pair = [_]u32{ 0x100058, 0x10008f };
    // Fill 47 alternating pairs (95 tokens: pair[0],pair[1] appears 47 times) in non-cyclic layout.
    var pos: usize = 64;
    for (0..47) |k| {
        tokens[pos] = pair[0];
        tokens[pos + 1] = pair[1];
        tokens[pos + 2] = @intCast(k % 38);
        pos += 3;
    }
    try std.testing.expectEqual(null, detectThinkCollapse(&tokens, &.{}, 576)); // 47 instances
    tokens[pos] = pair[0];
    tokens[pos + 1] = pair[1];
    try std.testing.expectEqual(@as(?u32, 0), detectThinkCollapse(tokens[0..pos], tokens[pos..], 576));
    tokens[575] = 100;
    try std.testing.expectEqual(null, detectThinkCollapse(&tokens, &.{}, 576)); // 41 distinct
}

test "natural think close suppresses a collapse in the candidate batch" {
    const gpa = std.testing.allocator;
    var s = try Stream.init(gpa, .{ .id = "closed", .prompt = &.{1}, .max_new = 500, .loop_params = .{ .depth = 2 }, .think_collapse_guard = true, .think_close = &.{128822}, .think_end = 128822 });
    defer s.deinit(gpa);
    const prefix: [319]u32 = @splat(7);
    _ = try s.commit(gpa, &prefix);
    const batch = [_]u32{ 128822, 7, 7 };
    try std.testing.expectEqual(null, loopCut(&s, &batch));
    try std.testing.expectEqual(batch.len, try s.commit(gpa, &batch));
    try std.testing.expect(!s.think_open and s.loop_period == null and s.force.items.len == 0);
}

test "loopCut and commit escape at the same stride inside a speculative batch" {
    const gpa = std.testing.allocator;
    var tokens: [593]u32 = undefined;
    // At 576 the trailing 512-token window [64..576] has 22 + 21 = 43 distinct IDs (>40).
    // At 584 the trailing 512-token window [72..584] has 14 + 21 = 35 distinct IDs (<=40) with 166 (0,1) bigrams.
    for (tokens[0..86], 0..) |*t, i| t.* = @intCast(1000 + i);
    for (tokens[86..], 0..) |*t, i| t.* = switch (i % 3) {
        0 => 0,
        1 => 1,
        else => @intCast(2 + i / 3 % 19),
    };
    for ([_]usize{ 0, 86, 574, 577, 583 }) |split| {
        var s = try Stream.init(gpa, .{ .id = "split", .prompt = &.{1}, .max_new = 700, .loop_params = .{ .depth = 2 }, .think_collapse_guard = true, .think_close = &.{128822}, .think_end = 128822 });
        defer s.deinit(gpa);
        _ = try s.commit(gpa, tokens[0..split]);
        const cut = loopCut(&s, tokens[split..]).?;
        try std.testing.expectEqual(583 - split, cut);
        try std.testing.expectEqual(cut + 1, try s.commit(gpa, tokens[split..]));
        try std.testing.expectEqual(@as(?u32, 0), s.loop_period);
        try std.testing.expectEqualSlices(u32, &.{128822}, s.force.items);
    }
}
