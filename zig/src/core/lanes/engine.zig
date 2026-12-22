//! The lane round loop (Python FamilyRounds and SharedRounds): every decision and cost update in Python's order.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Config = @import("config.zig").Config;
const depth = @import("depth.zig");
const accept = @import("accept.zig");
const be = @import("backend.zig");
const lp = @import("logits_processor.zig");
const sm = @import("stream.zig");
const ev = @import("events.zig");
const win = @import("windows.zig");
const shape = @import("shape.zig");
const plan_lanes = @import("plan_lanes.zig");
const fill = @import("fill.zig");
const trail = @import("trail.zig");
const Stream = sm.Stream;
const Feed = be.Feed;
const Plan = win.Plan;
const f = ev.f;
const str = trail.str;
const int = trail.int;

const Outcome = struct { got: []const u32, path: []const u32, cut: ?usize, follow: []const u32 };
const Result = struct { rows: u32, keep: u32, got: []const u32 };
const Unread = struct { event: usize, handle: u64 };

pub const Engine = struct {
    gpa: Allocator,
    cfg: *const Config,
    backend: be.Backend,
    clock: be.Clock,
    log: ?*ev.Log = null,
    rule: depth.Rule,
    live: std.ArrayList(*Stream) = .empty, // admitted streams in admission order (Python `_live`)
    drafted: u64 = 0,
    accepted: u64 = 0,
    shared_rounds: u64 = 0,
    alone: bool = true, // this step has one live stream: its copies may take their ramp
    steps: u64 = 0,
    arena: std.heap.ArenaAllocator, // a round's temporaries
    unread: std.ArrayList(Unread) = .empty, // queued draws the log reads at the step's end
    filling: ?*Stream = null, // a stream whose prompt pass runs in pieces between the others' rounds (not live yet)
    fill_chunks: u32 = 0, // a piece's chunks (backend prefill_part; 0: a prompt pass runs whole inside addStream)
    fill_rounds: u32 = 4, // the live streams' rounds between two pieces
    fill_first: u32 = 0, // the first piece's chunks (0: fill_chunks): a short prompt then runs whole
    cut_in: u32 = 0, // prompts that compute at most this many tokens (past a kept state) cut in between pieces; set, every pass runs in pieces
    rounds_since: u32 = 0,

    pub fn init(gpa: Allocator, cfg: *const Config, backend: be.Backend, clock: be.Clock) Engine {
        return .{
            .gpa = gpa,
            .cfg = cfg,
            .backend = backend,
            .clock = clock,
            .arena = std.heap.ArenaAllocator.init(gpa),
            .rule = .{
                .gpa = gpa,
                .k = cfg.k,
                .prior = cfg.depth_prior,
                .most_drafts = cfg.most_drafts,
                .family_costs = &cfg.family_costs,
                .shared_costs = &cfg.shared_costs,
                .mtp_step_ms = cfg.mtp_step_ms,
                .plain_guard = cfg.plain_guard,
                .node_probabilities = cfg.node_probabilities,
                .batch_rows = cfg.batch_rows,
            },
        };
    }

    pub fn deinit(e: *Engine) void {
        e.live.deinit(e.gpa);
        e.unread.deinit(e.gpa);
        e.rule.deinit();
        e.arena.deinit();
    }

    /// Streams holding or about to hold a row (paused ones included).
    pub fn activeCount(e: *const Engine) usize {
        var n: usize = 0;
        for (e.live.items) |s| n += @intFromBool(!s.finished);
        return n;
    }

    /// Live streams a round would advance (not finished, not paused): the prefill interleave's test.
    pub fn runnableCount(e: *const Engine) usize {
        var n: usize = 0;
        for (e.live.items) |s| n += @intFromBool(!s.finished and !s.paused);
        return n;
    }

    /// Prefill a stream, draw its first token and ask for its first drafts; it takes part from the next round. While
    /// other streams decode and the backend runs passes in pieces, only the first piece runs here: the stream is then
    /// `filling` and fillStep runs the rest between rounds.
    pub fn addStream(e: *Engine, s: *Stream) !void {
        _ = e.arena.reset(.retain_capacity);
        try trail.event(e, &.{ f("ev", str("add")), f("stream", str(s.id)) });
        if (e.filling != null) {
            const at = @min(@as(usize, s.reuse.at), s.prompt_len);
            if (!e.cutsIn(s.prompt_len - at, picturesPast(s.images, at))) return error.FillBusy;
            s.cut_in = e.cut_in; // the backend holds it to the bound once it knows where the pass really resumes
            e.backend.prefill(s) catch |err| {
                if (err == error.Cancelled) e.backend.release(s);
                return err;
            };
            return e.started(s);
        }
        if (e.fill_chunks > 0 and e.backend.vtable.prefill_part != null and (e.activeCount() > 0 or e.cut_in > 0)) {
            if (!try e.piece(s, if (e.fill_first > 0) e.fill_first else e.fill_chunks)) {
                e.filling = s;
                e.rounds_since = 0;
                return;
            }
        } else e.backend.prefill(s) catch |err| {
            if (err == error.Cancelled) e.backend.release(s); // the host finishes a cancelled stream without the core
            return err;
        };
        try e.started(s);
    }

    /// Whether a prompt that computes `tokens` tokens (past the kept state it resumes, all of it without one) runs whole
    /// between the filling stream's pieces. `rows`: it needs picture rows (a picture past that state); such a prompt,
    /// like any while the filling pass has pictures of its own, does not cut in (one at a time).
    pub fn cutsIn(e: *const Engine, tokens: usize, rows: bool) bool {
        const filling = e.filling orelse return false;
        return e.cut_in > 0 and tokens <= e.cut_in and !rows and filling.images.len == 0;
    }

    /// Whether a prompt resuming at `at` needs rows for any of its pictures: one that ends past the resume point (a
    /// picture wholly before it is in the kept state, and the pass runs no tower for it: dsv41's pictureNeedsRows).
    pub fn picturesPast(images: []const sm.Image, at: usize) bool {
        for (images) |img| if (@as(usize, img.at) + img.tokens > at) return true;
        return false;
    }

    fn piece(e: *Engine, s: *Stream, chunks: u32) !bool {
        return e.backend.vtable.prefill_part.?(e.backend.ptr, s, chunks) catch |err| {
            if (err == error.Cancelled) e.backend.release(s);
            return err;
        };
    }

    /// The filling stream's next piece once the live streams had their rounds (at once when none decodes); true when
    /// its prompt pass ended and it joined the rounds. On an error the stream is no longer filling.
    pub fn fillStep(e: *Engine) !bool {
        const s = e.filling orelse return false;
        if (e.activeCount() > 0 and e.rounds_since < e.fill_rounds) return false;
        _ = e.arena.reset(.retain_capacity);
        e.rounds_since = 0;
        const done = e.piece(s, e.fill_chunks) catch |err| {
            e.filling = null;
            return err;
        };
        if (!done) return false;
        e.filling = null;
        try e.started(s);
        return true;
    }

    /// A prompt pass ended: the first token, the first drafts, and the rounds from the next one.
    fn started(e: *Engine, s: *Stream) !void {
        if (s.logit_failed) {
            e.release(s);
            return;
        }
        if (s.isCancelled()) { // cancelled in its last chunk: no first token
            e.backend.release(s);
            return error.Cancelled;
        }
        s.context.shrinkRetainingCapacity(s.prompt_len);
        s.pending = null;
        s.cache_len = s.prompt_len;
        const position: u64 = s.prompt_len;
        const drawn = try e.backend.first(s, position);
        var feed: Feed = .{ .handle = drawn };
        if (s.wantsLogprobs() and s.force.items.len != 0) s.drafts = false;
        const forced = try e.forcedNext(s, &feed);
        if (forced) |t| feed = .{ .value = t };
        // tool_choice required: a drawn first token passes the gate; a forced one is committed as it is
        if (s.gate != null and forced == null) feed = .{ .value = try e.correctCall(s, try e.readFeed(feed)) };
        var asked: ?u32 = null;
        if (e.cfg.family_mtp and s.drafts) {
            // the head reads the prompt's last row and the first token, and drafts the one after it
            const d: u32 = if (s.gate != null and s.force.items.len > 0) 0 else @intCast(try e.rule.openDepth(win.who(s)));
            asked = d;
            try e.backend.draft(&.{.{ .stream = s, .follow = &.{}, .first = feed, .rows = null, .start = s.prompt_len, .position = position + 1, .depth = d }});
            s.dropHeld(e.gpa);
            s.next = .{ .count = d };
        } else if (e.cfg.pipelined and !s.needsFullLogits()) {
            try e.queueNext(s, feed);
        }
        const value = try e.readFeed(feed);
        if (asked) |d| try trail.event(e, &.{ f("ev", str("draft")), f("stream", str(s.id)), f("depth", int(d)), f("position", int(position + 1)), f("follow", .{ .u32s = &.{value} }), f("rows", .null) });
        if (e.log != null) {
            const first = if (feed == .handle) value else try e.backend.read(drawn);
            try trail.event(e, &.{ f("ev", str("first")), f("stream", str(s.id)), f("position", int(position)), f("drawn", int(first)), f("token", int(value)) });
        }
        if (s.wantsLogprobs()) {
            const first = e.backend.vtable.first_logprob orelse return error.MissingLogprobs;
            const prob = first(e.backend.ptr, s) orelse return error.MissingLogprobs;
            _ = try s.commitVerified(e.gpa, &.{value}, &.{0}, &.{prob});
        } else _ = try s.commit(e.gpa, &.{value});
        s.pending = value;
        try trail.resolve(e);
        if (s.finished) {
            try trail.finish(e, s);
            e.release(s);
            return;
        }
        try e.live.append(e.gpa, s);
    }

    /// Take over a stream another driver decoded so far: its cache settled, `pending` and `cache_len` set, no drafts held.
    pub fn adopt(e: *Engine, s: *Stream) !void {
        try e.live.append(e.gpa, s);
    }

    /// Release a cancelled stream between rounds: no pending draws or drafts.
    pub fn discard(e: *Engine, s: *Stream) void {
        if (e.filling == s) e.filling = null;
        s.finished = true;
        s.reason = .cancelled;
        for (e.live.items, 0..) |x, i| {
            if (x == s) {
                _ = e.live.orderedRemove(i);
                break;
            }
        }
        e.release(s);
    }

    /// One round for every live stream (Python `_family_step`).
    pub fn step(e: *Engine) !void {
        _ = e.arena.reset(.retain_capacity);
        const a = e.arena.allocator();
        try trail.event(e, &.{ f("ev", str("step")), f("index", int(e.steps)) });
        e.steps += 1;
        if (e.filling != null) e.rounds_since += 1;
        var live: std.ArrayList(*Stream) = .empty;
        var any_finished_this_step = false;
        for (e.live.items) |s| {
            if (s.finished) any_finished_this_step = true;
            if (!s.finished and !s.paused) try live.append(a, s);
        }
        if (live.items.len > 1 and e.cfg.family_streams) {
            // a shared round is synchronous: a stream that ran a step ahead lands its queued token first
            for (live.items) |s| {
                if (s.inflight != null) try e.landInflight(s);
            }
            var kept: usize = 0;
            for (live.items) |s| {
                if (s.finished) {
                    any_finished_this_step = true;
                    continue;
                }
                live.items[kept] = s;
                kept += 1;
            }
            live.shrinkRetainingCapacity(kept);
        }
        if (e.backend.vtable.prepare) |prep| {
            var grow_blocked: std.ArrayList(*Stream) = .empty;
            var ready: usize = 0;
            for (live.items) |s| {
                prep(e.backend.ptr, s) catch |err| {
                    if (err != error.ContextFull) return err;
                    if (s.inflight != null) try e.landInflight(s);
                    if (s.finished) {
                        any_finished_this_step = true;
                    } else try grow_blocked.append(a, s);
                    continue;
                };
                live.items[ready] = s;
                ready += 1;
            }
            live.shrinkRetainingCapacity(ready);
            // Cleanup below frees any peer that just finished. Otherwise, when nobody
            // can advance, release only the newest blocked stream and retry next step.
            if (live.items.len == 0 and grow_blocked.items.len > 0 and !any_finished_this_step) {
                const victim = grow_blocked.items[grow_blocked.items.len - 1];
                victim.finished = true;
                victim.reason = .@"error";
            }
        }
        e.alone = live.items.len == 1;
        if (live.items.len > 1 and e.cfg.family_streams) {
            const chosen = try e.takeTurns(live.items);
            e.shared_rounds += 1;
            for (chosen) |s| s.served = e.shared_rounds;
            try e.roundStreams(chosen);
        } else {
            for (live.items) |s| {
                const r = if ((e.cfg.family_mtp and s.drafts) or !e.cfg.pipelined or s.needsFullLogits()) try e.familyRound(s, null) else try e.pipelinedRound(s);
                s.min_rows = if (s.min_rows == 0) r.rows else @min(s.min_rows, r.rows);
            }
        }
        try trail.resolve(e);
        var kept: usize = 0;
        for (e.live.items) |s| {
            if (s.finished) {
                try trail.finish(e, s);
                e.release(s);
                continue;
            }
            e.live.items[kept] = s;
            kept += 1;
        }
        e.live.shrinkRetainingCapacity(kept);
        try trail.state(e);
    }

    /// Least recently served streams within the stream and row limits, never cutting pending or forced rows.
    fn takeTurns(e: *Engine, live: []*Stream) ![]*Stream {
        const a = e.arena.allocator();
        const order = try a.alloc(usize, live.len);
        for (order, 0..) |*o, i| o.* = i;
        const Ctx = struct {
            live: []*Stream,
            fn served(c: @This(), i: usize) i64 {
                return if (c.live[i].served) |v| @intCast(v) else -1;
            }
            fn less(c: @This(), x: usize, y: usize) bool {
                const sx = c.served(x);
                const sy = c.served(y);
                return sx < sy or (sx == sy and x < y);
            }
        };
        std.mem.sort(usize, order, Ctx{ .live = live }, Ctx.less);
        var chosen: std.ArrayList(usize) = .empty;
        var rows: u64 = 0;
        for (order) |i| {
            const s = live[i];
            const need: u64 = if (s.drafts and !s.wantsLogprobs()) @min(@min(e.cfg.base_width, e.cfg.batch_rows), 1 + s.force.items.len) else 1;
            if (chosen.items.len == e.cfg.batch_streams or (chosen.items.len > 0 and rows + need > e.cfg.batch_rows)) break;
            try chosen.append(a, i);
            rows += need;
        }
        std.mem.sort(usize, chosen.items, {}, std.sort.asc(usize));
        const out = try a.alloc(*Stream, chosen.items.len);
        const ids = try a.alloc(ev.Value, chosen.items.len);
        for (out, ids, chosen.items) |*o, *id, i| {
            o.* = live[i];
            id.* = str(live[i].id);
        }
        try trail.event(e, &.{ f("ev", str("turns")), f("streams", .{ .list = ids }) });
        return out;
    }

    /// One stream's round: verify pending and drafted tokens together, keep drafts to the first mismatch.
    fn familyRound(e: *Engine, s: *Stream, copied: ?[]const u32) !Result {
        e.clock.start();
        const priced = s.priced;
        s.priced = null;
        const a = e.arena.allocator();
        var plans = [_]Plan{try win.plan(e, s, copied)};
        if (plans[0].kind == .head and e.cfg.node_probabilities) try win.allocate(e, &plans);
        const plan = plans[0];
        const early = e.cfg.family_mtp and s.drafts and plan.kind != .forced and plan.kind != .indexed_copy and e.cfg.speculate_early and plan.parents == null;
        const windows = [_]be.Window{try win.build(e, plan, early)};
        const rows = windows[0].rows();
        var out = [_]be.Verified{.{ .sampled = try a.alloc(u32, rows), .drafts = try a.alloc(u32, rows - 1) }};
        if (s.wantsLogprobs()) out[0].logprobs = try a.alloc(lp.TokenLogprob, rows);
        try e.backend.verify(&windows, &out);
        const tokens = try win.tokens(e, windows[0], out[0]);
        const parents = try win.rowParents(e, windows[0]);
        const o = try e.conclude(s, plan, out[0], tokens, parents, windows[0].positions);
        if (o.path.len < rows or plan.parents != null) try e.backend.keep(&windows, &.{o.path});
        const held_levels = s.held_levels;
        if (early and !s.drafts) if (e.backend.vtable.unspeculate) |undo| try undo(e.backend.ptr, s);
        if (e.cfg.family_mtp and s.drafts) {
            if (early and o.cut == null) {
                var w = win.who(s);
                const d: u32 = @intCast(try e.rule.headDepth(&w, null, win.probe(e)));
                try e.askDrafts(&.{.{ .stream = s, .follow = o.follow, .rows = o.path, .start = plan.position, .position = s.cache_len + 1, .depth = d, .early = true }});
            } else {
                if (early) if (e.backend.vtable.unspeculate) |undo| try undo(e.backend.ptr, s);
                if (plan.kind == .indexed_copy and !s.finished and s.force.items.len == 0) {
                    s.deferred_head = plan.position;
                } else try e.draftLate(s, plan.position, o.follow, o.path, null);
            }
            if (!s.isConstrained() and (plan.kind == .head or (plan.kind == .none and e.cfg.plain_guard))) {
                const ms = e.clock.elapsedMs(.cost);
                const first = s.rounds == 1; // a stream's first round carries the prefill-to-decode switch
                try trail.event(e, &.{ f("ev", str("cost")), f("stream", str(s.id)), f("drafts", int(rows - 1)), f("init", .{ .bool = first }), f("ms", ev.bits(ms)) });
                try e.rule.observeCost(@intCast(rows - 1), ms, first, win.who(s));
            }
        }
        if (s.graft_room != null and s.rounds > 1) {
            // the stream's round time beyond its window and head levels, for the lane planner
            if (e.cfg.lane_costs.get(@intCast(rows))) |w| {
                const over = e.clock.elapsedMs(.cost) - w - e.cfg.mtp_step_ms * @as(f64, @floatFromInt(held_levels));
                const kept = if (plan.lanes != null and plan.parents != null) &s.tree_over else &s.round_over;
                kept.* = if (kept.*) |x| x + 0.25 * (over - x) else over;
            }
            // the pick that shaped this round, priced from its own measured rounds next time
            if (priced) |p| s.measured[p.choice].add(e.clock.elapsedMs(.cost) - p.ms);
        }
        if (plan.kind == .head and !s.isConstrained()) {
            const ms = e.clock.elapsedMs(.overhead);
            try trail.event(e, &.{ f("ev", str("overhead")), f("streams", int(1)), f("rows", int(rows)), f("ms", ev.bits(ms)) });
            try e.rule.observeOverhead(1, rows, ms);
        }
        return .{ .rows = @intCast(rows), .keep = @intCast(o.path.len), .got = o.got };
    }

    /// The stream windows of a shared round in one forward, then each verified, committed and drafted on its own.
    fn roundStreams(e: *Engine, entries: []*Stream) !void {
        e.clock.start();
        const a = e.arena.allocator();
        const plans = try a.alloc(Plan, entries.len);
        for (entries, plans) |s, *p| p.* = try win.plan(e, s, null);
        try win.allocate(e, plans);
        const windows = try a.alloc(be.Window, plans.len);
        const out = try a.alloc(be.Verified, plans.len);
        var total: u64 = 0;
        for (plans, windows, out) |p, *w, *o| {
            w.* = try win.build(e, p, false);
            o.* = .{ .sampled = try a.alloc(u32, w.rows()), .drafts = try a.alloc(u32, w.rows() - 1) };
            if (w.stream.wantsLogprobs()) o.logprobs = try a.alloc(lp.TokenLogprob, w.rows());
            total += w.rows();
        }
        try e.backend.verify(windows, out);
        const outcomes = try a.alloc(Outcome, plans.len);
        const paths = try a.alloc([]const u32, plans.len);
        for (plans, windows, out, outcomes, paths) |p, w, o, *oc, *path| {
            const tokens = try win.tokens(e, w, o);
            oc.* = try e.conclude(p.stream, p, o, tokens, try win.rowParents(e, w), w.positions);
            path.* = oc.path;
            const rows: u32 = @intCast(w.rows());
            p.stream.min_rows = if (p.stream.min_rows == 0) rows else @min(p.stream.min_rows, rows);
        }
        var heads: std.ArrayList(usize) = .empty;
        for (plans, 0..) |p, i| {
            if (e.cfg.family_mtp and p.stream.drafts) try heads.append(a, i);
        }
        const whos = try a.alloc(depth.Who, heads.items.len);
        for (whos, heads.items) |*w, i| w.* = win.who(plans[i].stream);
        const budgets = try a.alloc(i64, heads.items.len);
        try e.rule.budgets(whos, win.probe(e), budgets);
        const ids = try a.alloc(ev.Value, heads.items.len);
        for (ids, heads.items) |*id, i| id.* = str(plans[i].stream.id);
        try trail.event(e, &.{ f("ev", str("budgets")), f("streams", .{ .list = ids }), f("depths", .{ .i64s = budgets }) });
        if (heads.items.len > 0 and e.cfg.draft_streams) {
            // every stream's head in one batch (the backend drafts a depth for all of them at once)
            const requests = try a.alloc(be.DraftRequest, heads.items.len);
            for (requests, heads.items, budgets) |*r, i, d| {
                const s = plans[i].stream;
                r.* = .{ .stream = s, .follow = outcomes[i].follow, .rows = outcomes[i].path, .start = plans[i].position, .position = s.cache_len + 1, .depth = @intCast(d) };
            }
            try e.askDrafts(requests);
        } else {
            for (heads.items, budgets) |i, d| try e.draftLate(plans[i].stream, plans[i].position, outcomes[i].follow, outcomes[i].path, d);
        }
        try e.backend.keep(windows, paths);
        const ms = e.clock.elapsedMs(.overhead);
        try trail.event(e, &.{ f("ev", str("overhead")), f("streams", int(plans.len)), f("rows", int(total)), f("ms", ev.bits(ms)) });
        // A shared round includes the CPU time for every grammar mask.
        for (plans) |p| {
            if (p.stream.isConstrained()) break;
        } else try e.rule.observeOverhead(@intCast(plans.len), total, ms);
    }

    /// Commit the target-sampled path (after the thinking budget's cut); the kept rows and their following tokens.
    fn conclude(e: *Engine, s: *Stream, p: Plan, verified: be.Verified, tokens: []const u32, parents: []const i32, positions: []const u64) !Outcome {
        const a = e.arena.allocator();
        // The pending row has already run. Keep its KV position but publish
        // no draw or draft when this window's legal support vanished.
        if (s.logit_failed) return .{ .got = &.{}, .path = &.{0}, .follow = tokens[0..1], .cut = null };
        const sampled = verified.sampled;
        const rows = tokens.len;
        var path: []u32 = undefined;
        var committed: std.ArrayList(u32) = .empty;
        if (p.kind == .forced) {
            path = try a.alloc(u32, rows);
            for (path, 0..) |*r, i| r.* = @intCast(i);
            try committed.appendSlice(a, p.forced);
            try committed.append(a, s.popForce() orelse sampled[rows - 1]);
        } else {
            path = try accept.acceptPath(a, tokens, parents, sampled);
            for (path[1..]) |r| try committed.append(a, tokens[r]);
            try committed.append(a, sampled[path[path.len - 1]]);
            if (rows > 1) {
                const kept = path.len - 1;
                e.drafted += rows - 1;
                e.accepted += kept;
                s.drafted += rows - 1;
                s.accepted += kept;
                if (p.kind == .copy) {
                    if (s.proposer) |pr| pr.observe(@intCast(rows - 1), @intCast(kept));
                    if (e.alone) {
                        const width = s.copy_width orelse e.cfg.first_copy;
                        s.copy_width = if (kept == rows - 1) @min(e.cfg.max_copy, 2 * width + 1) else e.cfg.first_copy;
                    }
                } else if (p.kind == .head) {
                    if (e.cfg.draft_cal > 0.0) {
                        s.observeCal(e.cfg.draft_cal, @floatFromInt(kept));
                        s.logCal(e.cfg.cal_log, rows, kept, path.len);
                        s.cal_n = 0;
                    }
                    if (p.lanes) |l| if (s.odds != null) observeLanes(s, l, path);
                    const ds = try accept.depths(a, parents);
                    const chain = if (p.branch_from > 0) ds[0..p.branch_from] else ds;
                    var chain_kept: usize = 0;
                    for (path[1..]) |r| chain_kept += @intFromBool(p.branch_from == 0 or r < p.branch_from);
                    try e.rule.observeDepth(win.who(s), std.mem.max(u32, chain), @intCast(chain_kept));
                }
                var kept_branch: u64 = 0;
                if (p.branch_from > 0) {
                    s.branch_rows += rows - p.branch_from;
                    for (path[1..]) |r| kept_branch += @intFromBool(r >= p.branch_from);
                    s.branch_accepted += kept_branch;
                }
                if (p.tried) {
                    const tried: f64 = @floatFromInt(if (p.branch_from > 0) rows - p.branch_from else 1);
                    s.graft_hit = 0.75 * s.graft_hit + 0.25 * @as(f64, @floatFromInt(kept_branch)) / tried;
                }
            }
        }
        if (s.isConstrained()) if (s.popForce()) |forced| {
            committed.items[0] = forced;
        };
        const budget_cut = s.thinkCut(committed.items);
        const loop_cut = sm.loopCut(s, committed.items);
        const call_cut = if (s.gate) |*g| try g.cut(a, committed.items) else null;
        const loop_at = if (loop_cut) |c| c else std.math.maxInt(usize);
        const budget_at = if (budget_cut) |c| c else std.math.maxInt(usize);
        const call_at = if (call_cut) |c| c.at else std.math.maxInt(usize);
        var cut: ?usize = null;
        if (call_at <= loop_at and call_at < budget_at and call_cut != null) {
            const hit = call_cut.?;
            cut = hit.at;
            path = path[0 .. hit.at + 1];
            committed.shrinkRetainingCapacity(hit.at);
            try committed.append(a, hit.fix[0]);
            s.force.clearRetainingCapacity();
            if (hit.fix.len > 1) try s.force.appendSlice(e.gpa, hit.fix[1..]);
        } else if (loop_at < budget_at and loop_cut != null) {
            cut = loop_cut;
            path = path[0 .. loop_cut.? + 1];
            committed.shrinkRetainingCapacity(loop_cut.? + 1);
        } else if (budget_cut) |c| {
            cut = c;
            path = path[0 .. c + 1];
            committed.shrinkRetainingCapacity(c);
            try committed.append(a, try s.startClose(e.gpa));
        }
        s.rounds += 1;
        const landed = try s.commitVerified(e.gpa, committed.items, path, verified.logprobs);
        const got = committed.items[0..landed];
        if (s.logit_failed) return .{ .got = &.{}, .path = &.{0}, .follow = tokens[0..1], .cut = null };
        if (s.finished and got.len < path.len)
            path = path[0..if (s.copy_index.used()) got.len else got.len + 1];
        const keep = path.len;
        if (p.kind == .indexed_copy) s.copy_index.observe(e.cfg.solo_copy, rows - 1, keep - 1, s.context.items.len);
        s.cache_len += keep;
        s.pending = committed.items[keep - 1];
        const chain = accept.isChain(parents);
        try trail.event(e, &.{
            f("ev", str("round")),                                    f("stream", str(s.id)),
            f("kind", str(@tagName(p.kind))),                         f("window", .{ .u32s = tokens }),
            f("parents", if (chain) .null else .{ .i32s = parents }), f("positions", .{ .u64s = positions }),
            f("sampled", .{ .u32s = sampled }),                       f("forced", .{ .u32s = p.forced }),
            f("path", .{ .u32s = path }),                             f("got", .{ .u32s = got }),
            f("cut", if (cut) |c| int(c) else .null),
        });
        return .{ .got = got, .path = path, .cut = cut, .follow = committed.items[0..keep] };
    }

    /// Read the kept rows with their following tokens and ask the head for the next round's drafts.
    fn draftLate(e: *Engine, s: *Stream, start: u64, follow: []const u32, path: []const u32, budget: ?i64) !void {
        var w = win.who(s);
        const d: u32 = @intCast(try e.rule.headDepth(&w, budget, win.probe(e)));
        try e.askDrafts(&.{.{ .stream = s, .follow = follow, .rows = path, .start = start, .position = s.cache_len + 1, .depth = d }});
    }

    /// DSpark absorbed every target tap in verify. Only its proposal pass can
    /// wait until the next planner knows whether this stream still runs alone.
    pub fn resumeHead(e: *Engine, s: *Stream) anyerror!void {
        const start = s.deferred_head orelse return;
        s.deferred_head = null;
        const n: usize = @intCast(s.cache_len - start);
        const path = try e.arena.allocator().alloc(u32, n);
        for (path, 0..) |*r, i| r.* = @intCast(i);
        try e.draftLate(s, start, s.emitted()[s.emitted().len - n ..], path, null);
    }

    fn askDrafts(e: *Engine, requests: []const be.DraftRequest) !void {
        for (requests) |r| try trail.event(e, &.{ f("ev", str("draft")), f("stream", str(r.stream.id)), f("depth", int(r.depth)), f("position", int(r.position)), f("follow", .{ .u32s = r.follow }), f("rows", if (r.rows) |x| .{ .u32s = x } else .null) });
        // a lone stream's lanes: the head tree or chain + grafts with the most expected tokens a round time
        var lone: ?shape.Shape = null;
        errdefer if (lone) |l| l.deinit(e.gpa);
        var asked = requests;
        var one: [1]be.DraftRequest = undefined;
        if (e.cfg.head_trees and e.cfg.head_lanes > 0 and e.alone and requests.len == 1 and requests[0].depth > 0 and !requests[0].stream.isConstrained()) {
            const s = requests[0].stream;
            if (s.odds == null) s.odds = shape.Odds.init(shape.start_odds, shape.start_weight);
            const cap: usize = @intCast(@max(1, @min(@min(shape.max_depth, e.cfg.head_depth), s.draftRoom() - 1)));
            const costs = plan_lanes.Costs{ .window = &e.cfg.lane_costs, .head_ms = e.cfg.mtp_step_ms, .over_ms = s.round_over orelse 0, .tree_over_ms = s.tree_over, .measured = if (e.cfg.own_prices) &s.measured else null };
            // every eighth round one size wider than the best, so the odds of deeper lanes stay measured
            const p = try plan_lanes.pick(e.gpa, s.odds.?, costs, e.cfg.head_lanes, cap, try e.graftProspect(s), s.rounds % 8 == 4);
            s.picks[p.choice] += 1;
            s.graft_room = p.grafts;
            if (plan_lanes.tablePrice(costs, p)) |ms| s.priced = .{ .choice = p.choice, .ms = ms };
            one[0] = requests[0];
            if (p.tree) |t| {
                // a chain-shaped tree drafts and verifies as the head's chain
                lone = t;
                if (t.isChain()) one[0].depth = @intCast(t.parents.len) else one[0].lanes = &lone.?;
                s.held_levels = levelsOf(t);
            } else {
                one[0].depth = p.depth;
                one[0].ranks = true;
                s.held_levels = p.depth;
            }
            asked = &one;
        } else if (requests.len == 1) requests[0].stream.held_levels = requests[0].depth;
        try e.backend.draft(asked);
        for (asked) |r| {
            r.stream.dropHeld(e.gpa);
            r.stream.next = .{ .count = r.depth };
            if (lone) |l| {
                if (r.lanes != null) r.stream.next = .{ .count = @intCast(l.parents.len), .parents = try e.gpa.dupe(i32, l.parents) };
                r.stream.lanes = l;
                lone = null;
            } else if (e.backend.vtable.tree) |tree| {
                if (try tree(e.backend.ptr, r.stream, e.gpa)) |held| r.stream.next = held;
            }
        }
    }

    /// The rows a stream's suffix matches would graft this round and the share of grafted rows it keeps (null: none).
    fn graftProspect(e: *Engine, s: *Stream) !?plan_lanes.Grafts {
        if (e.cfg.fill_lanes == 0) return null;
        const probe_round = s.rounds % 8 == 0;
        if (s.graft_hit < e.cfg.fill_floor and !probe_round) return null;
        const a = e.arena.allocator();
        const room = e.cfg.fill_lanes -| 1;
        const found = try fill.suffixCandidates(a, s.context.items, 16, e.cfg.fill_match, room, 8);
        if (found.len == 0) return null;
        const b = try fill.graft(a, .{}, found, room);
        // the stream's recent share of grafted rows kept; every eighth round at least the floor, so grafts get retried
        const hit = if (probe_round) @max(s.graft_hit, e.cfg.fill_floor) else s.graft_hit;
        return .{ .rows = @intCast(b.tokens.len), .hit = hit };
    }

    fn levelsOf(t: shape.Shape) u32 {
        var most: u32 = 0;
        for (t.depths) |d| most = @max(most, d);
        return most + 1;
    }

    /// Each held tree lane whose parent row the round reached: the target took it or not (its depth and rank).
    fn observeLanes(s: *Stream, l: *const shape.Shape, path: []const u32) void {
        var on: [256]bool = @splat(false);
        for (path) |r| if (r < on.len) {
            on[r] = true;
        };
        for (l.parents, l.depths, l.ranks, 0..) |par, d, r, i| {
            const parent_row: usize = if (par < 0) 0 else 1 + @as(usize, @intCast(par));
            if (!on[parent_row]) continue;
            const took = on[1 + i];
            s.odds.?.observe(d, r, took);
            if (d < shape.max_depth and r < shape.ranks) {
                s.landed[d][r][0] += 1;
                s.landed[d][r][1] += @intFromBool(took);
            }
        }
    }

    /// One token, the next forward queued first; a copied continuation ahead switches to verify windows.
    fn pipelinedRound(e: *Engine, s: *Stream) !Result {
        const before = s.mode;
        const mode = s.mode orelse .pipe;
        var result: Result = .{ .rows = 1, .keep = 1, .got = &.{} };
        if (mode == .verify or mode == .exit) {
            const proposal = if (mode == .verify and e.cfg.family_width >= 2) try win.copyProposal(e, s) else &.{};
            if (proposal.len > 0) {
                result = try e.familyRound(s, try e.arena.allocator().dupe(u32, proposal));
                if (result.keep == 1 or s.force.items.len > 0) s.mode = .exit;
            } else {
                // nothing to copy: back to steps queued ahead (this one lands next round)
                s.mode = .pipe;
                try e.queueNext(s, .{ .value = s.pending.? });
            }
            try trail.pipe(e, s, before, result.got);
            return result;
        }
        var current: Feed = .{ .handle = s.inflight.? };
        s.inflight = null;
        const forced = try e.forcedNext(s, &current);
        if (forced) |t| current = .{ .value = t };
        var token: u32 = undefined;
        if (s.gate != null) {
            token = try e.readFeed(current);
            if (forced == null) token = try e.correctCall(s, token);
            if (mode == .drain) s.mode = .verify else try e.queueNext(s, .{ .value = token });
        } else if (mode == .drain) {
            token = try e.readFeed(current); // the last queued step: no new one
            s.mode = .verify;
        } else {
            try e.queueNext(s, current); // the GPU starts the next step first
            token = try e.readFeed(current);
        }
        s.rounds += 1;
        const landed = try s.commit(e.gpa, &.{token});
        s.pending = token;
        if (e.cfg.family_width >= 2 and (s.mode orelse .pipe) == .pipe and !s.finished and s.drafts and (try win.copyProposal(e, s)).len > 0)
            s.mode = .drain; // a copy window is ahead: land the queued step
        result.got = try e.arena.allocator().dupe(u32, s.emitted()[s.emitted().len - landed ..]);
        try trail.pipe(e, s, before, result.got);
        return result;
    }

    /// Land the queued token without queuing another (a shared round is synchronous).
    fn landInflight(e: *Engine, s: *Stream) !void {
        var current: Feed = .{ .handle = s.inflight.? };
        s.inflight = null;
        const forced = try e.forcedNext(s, &current);
        if (forced) |t| current = .{ .value = t };
        var token = try e.readFeed(current);
        if (forced == null) token = try e.correctCall(s, token);
        s.rounds += 1;
        const landed = try s.commit(e.gpa, &.{token});
        s.pending = token;
        s.mode = .verify;
        try trail.event(e, &.{ f("ev", str("land")), f("stream", str(s.id)), f("got", .{ .u32s = s.emitted()[s.emitted().len - landed ..] }) });
    }

    /// Feed a token and queue the draw of the next at the new cache length.
    fn queueNext(e: *Engine, s: *Stream, feed: Feed) !void {
        s.cache_len += 1;
        const h = try e.backend.queue(s, feed, s.cache_len);
        s.inflight = h;
        if (e.log) |log| {
            const i = try log.add(&.{ f("ev", str("queue")), f("stream", str(s.id)), f("position", int(s.cache_len)), f("token", .null) });
            try e.unread.append(e.gpa, .{ .event = i, .handle = h });
        }
    }

    /// A sampled token that breaks a required tool call becomes the fix's first token; the rest are forced.
    fn correctCall(e: *Engine, s: *Stream, token: u32) !u32 {
        const g = &(s.gate orelse return token);
        const hit = (try g.cut(e.arena.allocator(), &.{token})) orelse return token;
        if (hit.at != 0 or hit.fix.len == 0) return token;
        s.force.clearRetainingCapacity();
        if (hit.fix.len > 1) try s.force.appendSlice(e.gpa, hit.fix[1..]);
        return hit.fix[0];
    }

    /// The thinking budget's or a forced fix's token at the next position instead of the draw.
    fn forcedNext(e: *Engine, s: *Stream, drawn: *Feed) !?u32 {
        if (s.popForce()) |t| return t;
        if (s.cutsNext()) {
            if (s.budget_guard) {
                const token = try e.readFeed(drawn.*);
                drawn.* = .{ .value = token };
                if (@as(i64, token) == s.think_end) return null;
            }
            return try s.startClose(e.gpa);
        }
        return null;
    }

    fn readFeed(e: *Engine, feed: Feed) !u32 {
        return switch (feed) {
            .handle => |h| try e.backend.read(h),
            .value => |v| v,
        };
    }

    fn release(e: *Engine, s: *Stream) void {
        s.dropRoundState(e.gpa);
        e.backend.release(s);
    }
};

const GrowthCase = enum { partial, shared_landing, blocked_landing, deadlock };

fn testGrowth(comptime case: GrowthCase) !void {
    const fake = @import("fake.zig");
    const gpa = std.testing.allocator;
    const pipelined = case == .shared_landing or case == .blocked_landing;
    var cfg = try Config.init(gpa, .{ .exact_width = 2, .gpu_tokens = pipelined, .hidden_rows = case != .blocked_landing }, 2, 1);
    defer cfg.deinit(gpa);
    var target: fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var vtable = target.backend().vtable.*;
    vtable.prepare = struct {
        fn prepare(ptr: *anyopaque, s: *Stream) !void {
            const backend: *fake.Fake = @ptrCast(@alignCast(ptr));
            const held = backend.lanes.count();
            if (case == .deadlock) {
                if (held == 3) return error.ContextFull;
            } else if (held > 1 and (case != .partial or std.mem.eql(u8, s.id, "oldest"))) return error.ContextFull;
        }
    }.prepare;
    var clock: fake.FixedClock = .{};
    var e = Engine.init(gpa, &cfg, .{ .ptr = &target, .vtable = &vtable }, clock.clock());
    defer e.deinit();
    var oldest = try Stream.init(gpa, .{ .id = "oldest", .prompt = &.{1}, .max_new = 5, .drafts = false });
    defer oldest.deinit(gpa);
    var peer = try Stream.init(gpa, .{ .id = "peer", .prompt = &.{2}, .max_new = 2, .drafts = false });
    defer peer.deinit(gpa);
    var newest = try Stream.init(gpa, .{ .id = "newest", .prompt = &.{3}, .max_new = 4, .drafts = false });
    defer newest.deinit(gpa);
    try e.addStream(&oldest);
    try e.addStream(&peer);
    if (case == .deadlock) try e.addStream(&newest);
    try e.step();
    try std.testing.expect(!oldest.finished and oldest.inflight == null);
    try std.testing.expectEqual(@as(usize, if (pipelined) 2 else 1), oldest.emitted().len);
    if (case == .deadlock) {
        try std.testing.expect(!peer.finished and newest.finished and newest.reason == .@"error");
        try std.testing.expectEqual(2, target.lanes.count());
        try std.testing.expect(!target.lanes.contains(&newest));
    } else {
        try std.testing.expect(peer.finished and peer.reason == .length);
        try std.testing.expectEqual(1, target.lanes.count());
    }
    for (0..8) |_| {
        if (e.activeCount() == 0) break;
        try e.step();
    }
    try std.testing.expectEqual(0, target.lanes.count());
    try std.testing.expect(oldest.reason == .length and peer.reason == .length);
    try std.testing.expectEqual(5, oldest.emitted().len);
}

test "a full extent waits while its peer decodes, then grows after release" {
    try testGrowth(.partial);
}

test "a shared landing frees a peer on this tick without killing a blocked stream" {
    try testGrowth(.shared_landing);
}

test "a blocked pipeline lands before waiting and a finishing draw prevents a kill" {
    try testGrowth(.blocked_landing);
}

test "a growth deadlock releases only the newest stream and survivors drain" {
    try testGrowth(.deadlock);
}

test "one-row controls, accepted path probabilities and empty support are stream local" {
    const fake = @import("fake.zig");
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var cfg = try Config.init(gpa, .{ .exact_width = 8, .mtp = true, .speculate = true, .drafts = 4, .hidden_rows = true, .batch_rows = 48, .draft_streams = true }, 16, 15);
    defer cfg.deinit(gpa);
    var target: fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var vt = target.backend().vtable.*;
    const Readout = struct {
        // Vary the normalizer at every position so stale rows are observable.
        fn save(s: *Stream, pos: u64) void {
            var row: [fake.vocab]f32 = @splat(0);
            row[0] = @floatFromInt(pos);
            s.saveOverride(std.testing.allocator, &row) catch unreachable;
        }
        fn prefill(_: *anyopaque, s: *Stream, _: usize) void {
            if (s.wantsLogprobs()) save(s, s.prompt_len);
        }
        fn first(ptr: *anyopaque, _: *Stream) ?lp.TokenLogprob {
            const driver: *fake.Fake = @ptrCast(@alignCast(ptr));
            return .{ .token = driver.drawn.items[driver.drawn.items.len - 1], .logprob = -1 };
        }
        fn verify(_: *anyopaque, _: usize, w: be.Window, o: be.Verified) void {
            if (w.stream.isConstrained()) {
                std.debug.assert(w.rows() == 1 and !w.stream.drafts);
                var row: [fake.vocab]f32 = @splat(1);
                w.stream.logit_control.?.apply(w.stream.emitted(), &row) catch return w.stream.failLogits();
            }
            if (o.logprobs) |probs| for (probs, o.sampled, w.positions) |*p, t, pos| {
                save(w.stream, pos);
                p.* = .{ .token = t, .logprob = -@as(f64, @floatFromInt(pos)) };
            };
        }
        fn check(s: *Stream, from: usize, forced: []const u32) !void {
            try std.testing.expect(!s.drafts and !s.logit_failed);
            try std.testing.expectEqual(s.emitted().len, s.emitted_logprobs.items.len);
            try std.testing.expectEqualSlices(u32, forced, s.emitted()[from..][0..forced.len]);
            for (forced, from..) |token, i| {
                const p = s.emitted_logprobs.items[i];
                const pos: f64 = @floatFromInt(s.prompt_len + i);
                try std.testing.expectEqual(token, p.token);
                try std.testing.expectApproxEqAbs(-@log(fake.vocab - 1 + @exp(pos)), p.logprob, 1e-12);
            }
        }
        fn blank(_: *anyopaque, _: u32) bool {
            return false;
        }
        fn text(_: *anyopaque, _: Allocator, _: u32) ![]const u8 {
            unreachable;
        }
        fn encode(_: *anyopaque, _: Allocator, _: []const u8) ![]const u32 {
            unreachable;
        }
    };
    vt.first_logprob = Readout.first;
    target.prefill_hook = Readout.prefill;
    target.prefill_hook_ctx = &target;
    target.verify_hook = .{ .ptr = &target, .call = Readout.verify };
    var clock: fake.FixedClock = .{};
    var e = Engine.init(gpa, &cfg, .{ .ptr = &target, .vtable = &vt }, clock.clock());
    defer e.deinit();
    const bytes: [fake.vocab][]const u8 = @splat("x");
    const index = try lp.VocabIndex.build(a, &bytes);
    const spec: lp.Structure = .{ .kind = .regex, .text = "x{16}" };
    const compiled = try lp.CompiledControl.init(a, &index, &.{}, spec, .{});
    var masked = try Stream.init(gpa, .{ .id = "masked", .prompt = &.{2}, .max_new = 16, .logit_control = compiled });
    defer masked.deinit(gpa);
    var serial = try Stream.init(gpa, .{ .id = "serial", .prompt = &.{2}, .max_new = 16, .drafts = false, .logit_control = compiled });
    defer serial.deinit(gpa);
    var empty = try Stream.init(gpa, .{ .id = "empty", .prompt = &.{2}, .max_new = 16, .logit_control = try lp.CompiledControl.init(a, &index, &.{}, spec, .{ .step_allowed_token_ids = &.{ &.{17}, &.{} } }) });
    defer empty.deinit(gpa);
    var peer = try Stream.init(gpa, .{ .id = "peer", .prompt = &.{2}, .max_new = 16, .logprobs_cfg = .{ .enabled = true } });
    defer peer.deinit(gpa);
    var plain = try Stream.init(gpa, .{ .id = "plain", .prompt = &.{2}, .max_new = 16 });
    defer plain.deinit(gpa);
    for ([_]*Stream{ &masked, &serial, &empty, &peer, &plain }) |s| try e.addStream(s);
    while (e.activeCount() > 0) try e.step();
    try std.testing.expect(empty.logit_failed and empty.emitted().len == 1);
    try std.testing.expect(!masked.logit_failed and masked.drafted == 0 and masked.min_rows == 1);
    try std.testing.expectEqualSlices(u32, masked.emitted(), serial.emitted());
    try std.testing.expectEqualSlices(u32, masked.emitted(), peer.emitted());
    try std.testing.expectEqualSlices(u32, masked.emitted(), plain.emitted());
    try std.testing.expect(peer.drafted > 0 and peer.accepted > 0 and plain.drafted > 0);
    try std.testing.expect(plain.emitted_logprobs.capacity == 0);
    try std.testing.expectEqual(peer.emitted().len, peer.emitted_logprobs.items.len);
    for (peer.emitted(), peer.emitted_logprobs.items, 1..) |token, p, i| {
        try std.testing.expectEqual(token, p.token);
        try std.testing.expectEqual(-@as(f64, @floatFromInt(i)), p.logprob);
    }

    // A guard may queue multiple forced tokens even with chain drafting on.
    // The full target row saved for a replacement belongs to one position only.
    var guarded = try Stream.init(gpa, .{ .id = "guarded", .prompt = &.{2}, .max_new = 3, .logprobs_cfg = .{ .enabled = true } });
    defer guarded.deinit(gpa);
    try e.addStream(&guarded);
    try guarded.force.appendSlice(gpa, &.{ 30, 31 });
    try e.step();
    try std.testing.expectEqualSlices(u32, &.{ 17, 30 }, guarded.emitted());
    try e.step();
    try std.testing.expectEqualSlices(u32, &.{ 17, 30, 31 }, guarded.emitted());
    try Readout.check(&guarded, 1, &.{ 30, 31 });

    var call = try Stream.init(gpa, .{ .id = "gate", .prompt = &.{2}, .max_new = 1, .logprobs_cfg = .{ .enabled = true }, .call = .{
        .opener = 30,
        .lex = .{ .ctx = &target, .blank = Readout.blank, .text = Readout.text, .encode = Readout.encode },
    } });
    defer call.deinit(gpa);
    try e.addStream(&call);
    try Readout.check(&call, 0, &.{30});

    var budget = try Stream.init(gpa, .{ .id = "budget", .prompt = &.{2}, .max_new = 3, .logprobs_cfg = .{ .enabled = true }, .think_budget = 2, .think_end = 30, .think_close = &.{ 30, 31 } });
    defer budget.deinit(gpa);
    try e.addStream(&budget);
    while (e.activeCount() > 0) try e.step();
    try Readout.check(&budget, 1, &.{ 30, 31 });

    // A masked first token must publish neither the id nor its probability.
    const rejected = try lp.CompiledControl.init(a, &index, &.{}, null, .{ .allowed_token_ids = &.{42} });
    var refused = try Stream.init(gpa, .{ .id = "refused", .prompt = &.{2}, .max_new = 1, .logprobs_cfg = .{ .enabled = true }, .logit_control = rejected });
    defer refused.deinit(gpa);
    try e.addStream(&refused);
    try std.testing.expect(refused.logit_failed and refused.emitted().len == 0 and refused.emitted_logprobs.items.len == 0);

    target.cycle_after = 0;
    target.probe_prompt = 1;
    var cycle = try Stream.init(gpa, .{ .id = "cycle", .prompt = &.{2}, .max_new = 326, .logprobs_cfg = .{ .enabled = true }, .loop_guard = true, .think_end = 91, .think_close = &.{ 91, 92 } });
    defer cycle.deinit(gpa);
    try e.addStream(&cycle);
    while (e.activeCount() > 0) try e.step();
    try std.testing.expect(cycle.drafted > 0 and cycle.loop_period != null);
    try Readout.check(&cycle, 323, &.{ 91, 92 });
}

test "grammar speculation mixes four streams, preserves keyed history and isolates prefix reuse" {
    const fake = @import("fake.zig");
    const t = std.testing;
    const gpa = t.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var cfg = try Config.init(gpa, .{
        .exact_width = 6,
        .mtp = true,
        .speculate = true,
        .speculate_early = false,
        .drafts = 4,
        .hidden_rows = true,
        .batch_rows = 16,
        .draft_streams = true,
        .draft_probabilities = true,
    }, 16, 5);
    defer cfg.deinit(gpa);
    const Probe = struct {
        four: bool = false,
        rejected: bool = false,
        fn verify(ctx: *anyopaque, batch: usize, w: be.Window, o: be.Verified) void {
            const p: *@This() = @ptrCast(@alignCast(ctx));
            if (batch == 4) p.four = true;
            const s = w.stream;
            const c = s.logit_control orelse return;
            std.debug.assert(w.parents == null and w.tokens.len == 0 and !w.indexed_copy);
            var cursor = lp.Cursor.fromSession(c);
            for (o.sampled, 0..) |token, r| {
                // A fixed keyed target with a single finite entry. No support
                // exists on the poisoned suffix after a rejected proposal.
                var row: [fake.vocab]f32 = @splat(-std.math.inf(f32));
                row[token] = 0;
                c.applyCursor(&cursor, &row) catch {
                    if (r == 0) s.failLogits() else o.drafts[r - 1] = fake.vocab;
                    break;
                };
                if (r == o.drafts.len) break;
                if (token != o.drafts[r]) {
                    if (r + 1 < o.drafts.len) p.rejected = true;
                    @memset(o.sampled[r + 1 ..], 0);
                    break;
                }
                if (cursor.step_index + 1 == s.max_new) {
                    o.drafts[r] = fake.vocab;
                    break;
                }
                if (!c.advanceCursor(&cursor, token)) unreachable;
            }
        }
    };
    for ([_]?@import("sampling.zig").Sampling{ null, .{ .seed = 42, .temperature = 1 } }) |sampling| {
        var probe: Probe = .{};
        var target: fake.Fake = .{ .gpa = gpa, .verify_hook = .{ .ptr = &probe, .call = Probe.verify } };
        defer target.deinit();
        var clock: fake.FixedClock = .{};
        var e = Engine.init(gpa, &cfg, target.backend(), clock.clock());
        defer e.deinit();
        var ids: [9]u32 = undefined;
        ids[0] = 2;
        for (1..ids.len) |i| ids[i] = fake.next(ids[0..i], sampling, i);
        var pieces: [fake.vocab][]const u8 = @splat("x");
        pieces[ids[1]] = "{\"key\":\"";
        pieces[ids[8]] = "\"}";
        const v = try lp.VocabIndex.build(a, &pieces);
        const schema = try lp.CompiledControl.init(a, &v, &.{}, .{ .kind = .json_schema, .text =
            \\{"type":"object","properties":{"key":{"type":"string"}},"required":["key"],"additionalProperties":false}
        }, .{});
        const letters: [fake.vocab][]const u8 = @splat("x");
        const choices = try lp.VocabIndex.build(a, &letters);
        const weighted = try lp.CompiledControl.init(a, &choices, &.{}, .{ .kind = .choice, .text = "[\"xxxxxxxx\",\"xxxxxxxy\"]" }, .{
            .choice_weights = &.{ 0.3, 0.7 },
            .alpha = 2,
            .beta = 1.5,
            .step_allowed_token_ids = &.{ ids[1..2], ids[2..3], ids[3..4] },
        });
        var masked = try Stream.init(gpa, .{ .id = "masked", .prompt = &.{2}, .max_new = 8, .sampling = sampling, .grammar_spec = true, .logit_control = schema });
        defer masked.deinit(gpa);
        var choice = try Stream.init(gpa, .{ .id = "choice", .prompt = &.{2}, .max_new = 8, .sampling = sampling, .grammar_spec = true, .logit_control = weighted });
        defer choice.deinit(gpa);
        var peer = try Stream.init(gpa, .{ .id = "peer", .prompt = &.{2}, .max_new = 8, .sampling = sampling, .grammar_spec = true });
        defer peer.deinit(gpa);
        var plain = try Stream.init(gpa, .{ .id = "plain", .prompt = &.{2}, .max_new = 8, .sampling = sampling });
        defer plain.deinit(gpa);
        const streams = [_]*Stream{ &masked, &choice, &peer, &plain };
        for (streams) |s| try e.addStream(s);
        // A second opening token is illegal inside the schema's string.
        // The target rejects it after the first matching draft.
        target.lanes.getPtr(&masked).?.held.items[1] = ids[1];
        const saved = try target.save(&masked, 1);
        defer target.drop(saved);
        while (e.activeCount() > 0) try e.step();
        try t.expect(probe.four and probe.rejected);
        var serial = try Stream.init(gpa, .{ .id = "serial", .prompt = &.{2}, .max_new = 8, .sampling = sampling, .grammar_spec = true, .drafts = false, .logit_control = schema });
        defer serial.deinit(gpa);
        try e.addStream(&serial);
        while (e.activeCount() > 0) try e.step();
        try t.expect(!serial.logit_failed and serial.drafted == 0);
        try t.expectEqualSlices(u32, ids[1..], serial.emitted());
        for (streams) |s| {
            try t.expect(!s.logit_failed and s.drafted >= s.accepted and s.accepted > 0);
            try t.expectEqual(s.emitted().len, 1 + s.rounds + s.accepted);
            try t.expectEqualSlices(u32, serial.emitted(), s.emitted());
        }
        var reused = try Stream.init(gpa, .{ .id = "reused", .prompt = &.{2}, .max_new = 8, .sampling = sampling, .reuse = .{ .saved = saved, .at = 1 } });
        defer reused.deinit(gpa);
        try e.addStream(&reused);
        while (e.activeCount() > 0) try e.step();
        try t.expectEqual(1, reused.cached);
        try t.expectEqualSlices(u32, serial.emitted(), reused.emitted());

        // Adopt a pending prompt token to exercise a reachable empty row at
        // emitted index 1. Row zero must still land before failure on retry.
        const empty = try lp.CompiledControl.init(a, &v, &.{}, null, .{ .step_allowed_token_ids = &.{ ids[1..2], &.{} } });
        for ([_]bool{ false, true }) |drafts| {
            var s = try Stream.init(gpa, .{ .id = "empty", .prompt = &.{}, .max_new = 4, .sampling = sampling, .drafts = drafts, .grammar_spec = true, .logit_control = empty });
            defer s.deinit(gpa);
            try e.backend.prefill(&s);
            s.pending = 2;
            try e.adopt(&s);
            if (drafts) try e.askDrafts(&.{.{ .stream = &s, .first = .{ .value = 2 }, .follow = &.{}, .rows = null, .start = 0, .position = 1, .depth = 2 }});
            try e.step();
            try t.expect(!s.logit_failed and s.emitted().len == 1);
            try t.expectEqual(drafts, s.drafted != 0);
            try e.step();
            try t.expect(s.logit_failed);
            try t.expectEqualSlices(u32, ids[1..2], s.emitted());
        }
    }
}

test "grammar speculation fails closed on truncated JSON and falls back for opaque hooks" {
    const fake = @import("fake.zig");
    const t = std.testing;
    const gpa = t.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var cfg = try Config.init(gpa, .{ .exact_width = 6, .mtp = true, .speculate = true, .speculate_early = false, .drafts = 4 }, 6, 5);
    defer cfg.deinit(gpa);
    var target: fake.Fake = .{ .gpa = gpa, .cycle_after = 0, .probe_prompt = 1, .pattern = &.{17} };
    defer target.deinit();
    var clock: fake.FixedClock = .{};
    var e = Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer e.deinit();
    const bytes: [fake.vocab][]const u8 = @splat("{\"a\":");
    const v = try lp.VocabIndex.build(a, &bytes);
    const ctrl = try lp.CompiledControl.init(a, &v, &.{}, .{ .kind = .json }, .{});
    for ([_]u32{ 1, 2, 3, 5, 17, 64 }) |limit| {
        var s = try Stream.init(gpa, .{ .id = "short", .prompt = &.{2}, .max_new = limit, .grammar_spec = true, .logit_control = ctrl });
        defer s.deinit(gpa);
        try e.addStream(&s);
        while (e.activeCount() > 0) try e.step();
        try t.expect(s.logit_failed and s.finished);
        try t.expectEqual(limit, s.emitted().len);
    }
    const Hook = struct {
        fn open(ctx: *const anyopaque, _: Allocator) Allocator.Error!lp.Hook {
            return .{ .ctx = @constCast(ctx), .apply = apply, .commit = commit, .deinit = close };
        }
        fn apply(_: *anyopaque, _: usize, _: []const u32, _: []f32) !void {}
        fn commit(_: *anyopaque, _: u32) !void {
            return error.RejectedByHook;
        }
        fn close(_: *anyopaque) void {}
    };
    const hooked = try lp.CompiledControl.init(a, &v, &.{}, .{ .kind = .json }, .{ .hook = .{ .ctx = &target, .open = Hook.open } });
    var serial = try Stream.init(gpa, .{ .id = "hook", .prompt = &.{2}, .max_new = 8, .grammar_spec = true, .grammar_spec_prune = true, .logit_control = hooked });
    defer serial.deinit(gpa);
    try t.expect(!serial.drafts and !serial.grammar_spec and !serial.grammar_spec_prune);
    const control = serial.logit_control.?;
    var cursor = lp.Cursor.fromSession(control);
    var row: [fake.vocab]f32 = @splat(1);
    try t.expectError(error.UnsupportedHookSpec, control.applyCursor(&cursor, &row));
    try t.expect(!control.advanceCursor(&cursor, 17));
    try t.expectError(error.RejectedByHook, control.commit(17));
    try t.expectEqual(0, control.step_index);
}
