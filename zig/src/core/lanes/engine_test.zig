//! The round loop on the fake target: drafted == one-token rounds, shared rounds == solo, greedy and sampled.
const std = @import("std");
const Config = @import("config.zig").Config;
const Engine = @import("engine.zig").Engine;
const sm = @import("stream.zig");
const fake = @import("fake.zig");
const SuffixLookup = @import("proposer.zig").SuffixLookup;
const Sampling = @import("sampling.zig").Sampling;

const gpa = std.testing.allocator;

const Case = struct {
    prompt: []const u32,
    max_new: u32 = 40,
    sampling: ?Sampling = null,
    drafts: bool = true,
    think_budget: u32 = 0,
};

fn model() !Config {
    var costs: [16]@import("config.zig").Cost = undefined;
    for (&costs, 1..) |*c, w| c.* = .{ .width = @intCast(w), .ms = 5.0 + 0.8 * @as(f64, @floatFromInt(w)) };
    return Config.init(gpa, .{ .exact_width = 16, .gpu_tokens = true, .mtp = true, .speculate = true, .speculate_early = false, .drafts = 4, .window_costs = &costs, .mtp_step_ms = 0.5, .hidden_rows = true, .batch_rows = 32, .max_streams = 8, .draft_streams = true }, 16, 15);
}

/// Every case's emitted tokens, the cases admitted together and stepped until done.
fn run(cases: []const Case) ![][]u32 {
    var cfg = try model();
    defer cfg.deinit(gpa);
    var target: fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer engine.deinit();
    const streams = try gpa.alloc(sm.Stream, cases.len);
    defer gpa.free(streams);
    const proposers = try gpa.alloc(SuffixLookup, cases.len);
    defer gpa.free(proposers);
    for (cases, streams, proposers) |c, *s, *p| {
        p.* = try SuffixLookup.init(gpa, .{ .min_match = 4 });
        s.* = try sm.Stream.init(gpa, .{ .id = "s", .prompt = c.prompt, .max_new = c.max_new, .eos = &.{96}, .sampling = c.sampling, .drafts = c.drafts, .proposer = p.proposer(), .think_budget = c.think_budget, .think_close = &.{ 90, 91, 92 }, .think_end = 91 });
    }
    defer for (streams, proposers) |*s, *p| {
        s.deinit(gpa);
        p.deinit();
    };
    for (streams) |*s| try engine.addStream(s);
    while (engine.activeCount() > 0) try engine.step();
    const out = try gpa.alloc([]u32, cases.len);
    for (out, streams) |*o, *s| o.* = try gpa.dupe(u32, s.emitted());
    return out;
}

fn free(runs: [][]u32) void {
    for (runs) |r| gpa.free(r);
    gpa.free(runs);
}

const GuardCase = struct {
    prompt: []const u32,
    max_new: u32 = 400,
    drafts: bool = true,
    think_budget: u32 = 0,
    budget_guard: bool = false,
    stall: ?sm.governor.Stall = null,
    hesitation: ?sm.governor.Hesitation = null,
    loop_guard: bool = true,
    think_collapse_guard: bool = false,
    loop_depth: u8 = 1,
    think_open: ?bool = null,
    cycle_after: usize = 70,
    pattern: []const u32 = &.{ 11, 12, 13 },
    answer_cycles: bool = false,
};

const GuardOut = struct {
    emitted: []u32,
    reason: sm.Reason,
    period: ?u32,
    fire: sm.governor.Fire,
    finished: bool,
};

fn runGuard(cases: []const GuardCase, step_limit: usize) ![]GuardOut {
    var cfg = try model();
    defer cfg.deinit(gpa);
    const c = cases[0];
    var target: fake.Fake = .{ .gpa = gpa, .cycle_after = c.cycle_after, .probe_prompt = c.prompt.len, .pattern = c.pattern, .answer_cycles = c.answer_cycles };
    defer target.deinit();
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer engine.deinit();
    const streams = try gpa.alloc(sm.Stream, cases.len);
    defer gpa.free(streams);
    const proposers = try gpa.alloc(SuffixLookup, cases.len);
    defer gpa.free(proposers);
    for (cases, streams, proposers) |item, *s, *p| {
        p.* = try SuffixLookup.init(gpa, .{ .min_match = 4 });
        s.* = try sm.Stream.init(gpa, .{ .id = "guard", .prompt = item.prompt, .max_new = item.max_new, .eos = &.{96}, .drafts = item.drafts, .proposer = p.proposer(), .think_budget = item.think_budget, .budget_guard = item.budget_guard, .stall = item.stall, .hesitation = item.hesitation, .think_close = &.{ 90, 91, 92 }, .think_end = 91, .think_open = item.think_open, .loop_guard = item.loop_guard, .think_collapse_guard = item.think_collapse_guard, .loop_params = .{ .depth = item.loop_depth } });
    }
    defer for (streams, proposers) |*s, *p| {
        s.deinit(gpa);
        p.deinit();
    };
    for (streams) |*s| try engine.addStream(s);
    var steps: usize = 0;
    while (engine.activeCount() > 0 and steps < step_limit) : (steps += 1) try engine.step();
    const out = try gpa.alloc(GuardOut, cases.len);
    for (out, streams) |*result, *s| result.* = .{ .emitted = try gpa.dupe(u32, s.emitted()), .reason = s.reason, .period = s.loop_period, .fire = s.governor_fire, .finished = s.finished };
    return out;
}

fn freeGuard(runs: []GuardOut) void {
    for (runs) |run_result| gpa.free(run_result.emitted);
    gpa.free(runs);
}

const p1 = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5 };
const p2 = [_]u32{ 2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 5, 9 };

test "drafted rounds commit the one-token decode, greedy and sampled" {
    for ([_]?Sampling{ null, .{ .seed = 5, .temperature = 0.7, .top_k = 0, .top_p = 0.95 } }) |s| {
        const drafted = try run(&.{.{ .prompt = &p1, .sampling = s }});
        defer free(drafted);
        const plain = try run(&.{.{ .prompt = &p1, .sampling = s, .drafts = false }});
        defer free(plain);
        try std.testing.expectEqualSlices(u32, plain[0], drafted[0]);
        // and the fake target's own decode
        var history: std.ArrayList(u32) = .empty;
        defer history.deinit(gpa);
        try history.appendSlice(gpa, &p1);
        for (drafted[0]) |t| {
            try std.testing.expectEqual(fake.next(history.items, s, history.items.len), t);
            try history.append(gpa, t);
        }
    }
}

test "shared rounds commit what each stream commits alone" {
    const sampled: Sampling = .{ .seed = 9, .temperature = 1.0, .top_k = 0, .top_p = 0.9 };
    const together = try run(&.{ .{ .prompt = &p1 }, .{ .prompt = &p2, .sampling = sampled, .max_new = 30 } });
    defer free(together);
    const one = try run(&.{.{ .prompt = &p1 }});
    defer free(one);
    const two = try run(&.{.{ .prompt = &p2, .sampling = sampled, .max_new = 30 }});
    defer free(two);
    try std.testing.expectEqualSlices(u32, one[0], together[0]);
    try std.testing.expectEqualSlices(u32, two[0], together[1]);
}

test "rep guard ignores repeated rejected MTP drafts" {
    const Reject = struct {
        fn verify(_: *anyopaque, _: usize, _: @import("backend.zig").Window, o: @import("backend.zig").Verified) void {
            // Return the same impossible proposal on every row. The target's
            // first draw is still the serial draw for the committed history.
            @memset(o.drafts, fake.vocab);
        }
    };
    var cfg = try model();
    defer cfg.deinit(gpa);
    var target: fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    target.verify_hook = .{ .ptr = &target, .call = Reject.verify };
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer engine.deinit();
    var s = try sm.Stream.init(gpa, .{ .id = "reject", .prompt = &p1, .max_new = 256, .sampling = .{ .seed = 42, .temperature = 1 }, .rep_guard = .{} });
    defer s.deinit(gpa);
    try engine.addStream(&s);
    while (engine.activeCount() > 0) try engine.step();
    try std.testing.expect(s.drafted >= 100 and s.accepted == 0);
    try std.testing.expect(s.rep_guard_hit == null and s.emitted().len == s.max_new);
    for (s.emitted(), s.prompt_len..) |id, pos| {
        try std.testing.expectEqual(fake.next(s.context.items[0..pos], s.sampling, pos), id);
    }
}

test "rep guard stops only the looping stream in a four-stream batch" {
    const Probe = struct {
        four: bool = false,
        fn verify(ctx: *anyopaque, batch: usize, w: @import("backend.zig").Window, o: @import("backend.zig").Verified) void {
            const probe: *@This() = @ptrCast(@alignCast(ctx));
            if (batch == 4) probe.four = true;
            if (std.mem.eql(u8, w.stream.id, "loop")) @memset(o.sampled, 7);
        }
    };
    var probe: Probe = .{};
    var cfg = try model();
    defer cfg.deinit(gpa);
    var target: fake.Fake = .{ .gpa = gpa, .verify_hook = .{ .ptr = &probe, .call = Probe.verify } };
    defer target.deinit();
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer engine.deinit();
    var streams: [4]sm.Stream = undefined;
    var started: usize = 0;
    defer for (streams[0..started]) |*s| s.deinit(gpa);
    for (&streams, 0..) |*s, i| {
        s.* = try sm.Stream.init(gpa, .{
            .id = if (i == 0) "loop" else "peer",
            .prompt = if (i == 0) &.{56} else &p2, // fake.next(&.{56}, null, 1) == 7
            .sampling = if (i == 0) null else .{ .seed = @intCast(i), .temperature = 1 },
            .max_new = 256,
            .rep_guard = .{},
        });
        started += 1;
        try engine.addStream(s);
    }
    while (engine.activeCount() > 0) try engine.step();
    try std.testing.expect(probe.four);
    const loop = &streams[0];
    try std.testing.expect(loop.finished and loop.reason == .length);
    try std.testing.expectEqual(64, loop.rep_guard_hit.?.total_tokens);
    try std.testing.expectEqual(64, loop.emitted().len);
    for (streams[1..]) |*s| {
        try std.testing.expect(s.finished and s.reason == .length and s.rep_guard_hit == null);
        try std.testing.expectEqual(s.max_new, s.emitted().len);
        for (s.emitted(), s.prompt_len..) |id, pos| {
            try std.testing.expectEqual(fake.next(s.context.items[0..pos], s.sampling, pos), id);
        }
    }
}

test "the thinking budget's forced close is the same drafted, plain and shared" {
    const drafted = try run(&.{.{ .prompt = &p2, .think_budget = 9 }});
    defer free(drafted);
    const plain = try run(&.{.{ .prompt = &p2, .think_budget = 9, .drafts = false }});
    defer free(plain);
    const shared = try run(&.{ .{ .prompt = &p2, .think_budget = 9 }, .{ .prompt = &p1, .drafts = false } });
    defer free(shared);
    try std.testing.expectEqualSlices(u32, plain[0], drafted[0]);
    try std.testing.expectEqualSlices(u32, plain[0], shared[0]);
    try std.testing.expectEqual(@as(u32, 90), drafted[0][8]);
}

test "the loop guard matches drafted and plain, reports its period, and answers after close" {
    const plain = try runGuard(&.{.{ .prompt = &p2, .drafts = false }}, 5000);
    defer freeGuard(plain);
    const drafted = try runGuard(&.{.{ .prompt = &p2 }}, 5000);
    defer freeGuard(drafted);
    try std.testing.expectEqualSlices(u32, plain[0].emitted, drafted[0].emitted);
    try std.testing.expectEqual(@as(?u32, 3), drafted[0].period);
    try std.testing.expect(plain[0].finished and plain[0].reason == .stop);
    try std.testing.expectEqualSlices(u32, &.{ 90, 91, 92, 40, 41, 42, 96 }, plain[0].emitted[329..]);

    const off = try runGuard(&.{.{ .prompt = &p2, .loop_guard = false, .think_open = true }}, 5000);
    defer freeGuard(off);
    try std.testing.expect(off[0].finished and off[0].reason == .length and off[0].emitted.len == 400);
}

test "looped quasi-periodic thinking escapes to content and EOS in plain, drafted and mixed-depth rounds" {
    // Final / Good / Now / Final / Good / End / Final / Good / Okay, each followed by a stop and newline.
    var pattern: [27]u32 = undefined;
    for ([_]u32{ 11, 12, 13, 11, 12, 14, 11, 12, 15 }, 0..) |word, i|
        pattern[3 * i ..][0..3].* = .{ word, 16, 17 };
    const guarded: GuardCase = .{ .prompt = &p2, .max_new = 700, .pattern = &pattern, .cycle_after = 64, .loop_guard = false, .think_collapse_guard = true, .loop_depth = 2 };
    var plain = guarded;
    plain.drafts = false;
    var stock = guarded;
    stock.loop_depth = 1;
    const shared = try runGuard(&.{ guarded, stock }, 5000);
    defer freeGuard(shared);
    const serial = try runGuard(&.{plain}, 5000);
    defer freeGuard(serial);
    try std.testing.expectEqualSlices(u32, serial[0].emitted, shared[0].emitted);
    try std.testing.expectEqual(@as(?u32, 0), shared[0].period);
    try std.testing.expectEqualSlices(u32, &.{ 90, 91, 92, 40, 41, 42, 96 }, shared[0].emitted[576..]);
    try std.testing.expect(shared[0].finished and shared[0].reason == .stop);
    try std.testing.expect(shared[1].period == null and shared[1].reason == .length);
    stock.think_collapse_guard = false;
    const reference = try runGuard(&.{stock}, 5000);
    defer freeGuard(reference);
    try std.testing.expectEqualSlices(u32, reference[0].emitted, shared[1].emitted);
}

test "a cycle in the answer does not refire or reclose" {
    const plain = try runGuard(&.{.{ .prompt = &p2, .drafts = false, .max_new = 800, .answer_cycles = true }}, 5000);
    defer freeGuard(plain);
    const drafted = try runGuard(&.{.{ .prompt = &p2, .max_new = 800, .answer_cycles = true }}, 5000);
    defer freeGuard(drafted);
    try std.testing.expectEqualSlices(u32, plain[0].emitted, drafted[0].emitted);
    try std.testing.expectEqual(@as(?u32, 3), plain[0].period);
    try std.testing.expect(plain[0].finished and plain[0].reason == .length);
    var close_count: usize = 0;
    for (plain[0].emitted) |token| close_count += @intFromBool(token == 90);
    try std.testing.expectEqual(@as(usize, 1), close_count);
}

test "a cut-in needs picture rows only for a picture ending past its resume point, as dsv41's pictureNeedsRows" {
    const img = [_]sm.Image{.{ .at = 4, .tokens = 6, .bytes = "" }};
    try std.testing.expect(!Engine.picturesPast(&img, 10)); // ends exactly at the resume point: in the kept state
    try std.testing.expect(!Engine.picturesPast(&img, 12)); // wholly before
    try std.testing.expect(Engine.picturesPast(&img, 9)); // straddles it
    try std.testing.expect(Engine.picturesPast(&img, 0)); // a fresh pass
    try std.testing.expect(!Engine.picturesPast(&.{}, 0));
}

const Replay = struct {
    widths: [49]usize = @splat(0),
    full: usize = 0,
    partial: usize = 0,
    zero: usize = 0,
    shared: usize = 0,
    invalid: bool = false,
    depth: u8,
    joint: bool = false,

    fn verify(ptr: *anyopaque, streams: usize, w: @import("backend.zig").Window, o: @import("backend.zig").Verified) void {
        const r: *Replay = @ptrCast(@alignCast(ptr));
        if (streams > 1) r.shared += 1;
        if (!w.indexed_copy) return;
        if (r.joint or streams != 1 or w.held != 0 or w.parents != null or w.stream.loop_params.depth != r.depth or w.rows() > 48) {
            r.invalid = true;
            return;
        }
        r.widths[w.rows()] += 1;
        var kept: usize = 0;
        while (kept < o.drafts.len and o.drafts[kept] == o.sampled[kept]) kept += 1;
        if (kept == 0) r.zero += 1 else if (kept < o.drafts.len) r.partial += 1 else r.full += 1;
    }
};

/// A second request joins immediately after a copy round, then finishes and returns the first lane to solo.
fn replay(spec: sm.Spec, rows: u8, join: bool, record: *Replay) ![]u32 {
    var cfg = try model();
    defer cfg.deinit(gpa);
    cfg.solo_copy.rows = rows;
    cfg.pipelined = false;
    var target: fake.Fake = .{ .gpa = gpa, .verify_hook = .{ .ptr = record, .call = Replay.verify } };
    defer target.deinit();
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer engine.deinit();
    var s = try sm.Stream.init(gpa, spec);
    defer s.deinit(gpa);
    var peer = try sm.Stream.init(gpa, .{ .id = "peer", .prompt = &p2, .max_new = 8, .loop_params = .{ .depth = 1 } });
    defer peer.deinit(gpa);
    try engine.addStream(&s);
    try engine.step();
    if (join) try engine.addStream(&peer);
    while (engine.activeCount() > 0) {
        record.joint = engine.activeCount() > 1;
        try engine.step();
    }
    try std.testing.expect(!record.invalid);
    if (record.full + record.partial + record.zero != 0 and !join) {
        try std.testing.expectEqual(s.context.items.len - 1, s.cache_len);
        try std.testing.expectEqual(s.emitted()[s.emitted().len - 1], s.pending.?);
    }
    return gpa.dupe(u32, s.emitted());
}

test "solo copy replays serial draws at both depths across widths, rejects and shared DSpark steps" {
    for ([_]u8{ 1, 2 }) |depth| for ([_]?Sampling{ null, .{ .seed = 19, .temperature = 0.8, .top_k = 17, .top_p = 0.95 } }) |sampling| {
        var spec: sm.Spec = .{ .id = "copy", .prompt = &p1, .max_new = 238, .sampling = sampling, .drafts = false, .loop_params = .{ .depth = depth } };
        var record: Replay = .{ .depth = depth };
        const serial = try replay(spec, 0, false, &record);
        defer gpa.free(serial);
        const prediction = try std.mem.concat(gpa, u32, &.{ spec.prompt, serial });
        defer gpa.free(prediction);
        spec.drafts = true;
        spec.prediction = prediction;
        for (17..49) |width| {
            record = .{ .depth = depth };
            const got = try replay(spec, @intCast(width), false, &record);
            defer gpa.free(got);
            try std.testing.expectEqualSlices(u32, serial, got);
            try std.testing.expect(record.widths[width] > 0 and record.full > 0);
        }
        for ([_]usize{ 1, 7 }) |wrong| {
            prediction[spec.prompt.len + wrong] += 1000;
            record = .{ .depth = depth };
            const got = try replay(spec, 48, false, &record);
            defer gpa.free(got);
            try std.testing.expectEqualSlices(u32, serial, got);
            try std.testing.expect(if (wrong == 1) record.zero > 0 else record.partial > 0);
            try std.testing.expect(record.widths[48] > 0);
            prediction[spec.prompt.len + wrong] -= 1000;
        }
        record = .{ .depth = depth };
        const shared = try replay(spec, 48, true, &record);
        defer gpa.free(shared);
        try std.testing.expectEqualSlices(u32, serial, shared);
        try std.testing.expect(record.shared > 0 and record.widths[16] > 0 and record.widths[48] > 0);
    };
}

test "EOS, stop checker and thinking close inside a copy match one-row commits" {
    const Stop = struct {
        fn at(ptr: *anyopaque, ids: []const u32) bool {
            const n: *const usize = @ptrCast(@alignCast(ptr));
            return ids.len == n.*;
        }
    };
    var limit: usize = 35;
    var record: Replay = .{ .depth = 2 };
    const spec: sm.Spec = .{ .id = "cut", .prompt = &p1, .max_new = 140, .drafts = false, .loop_params = .{ .depth = 2 } };
    const full = try replay(spec, 0, false, &record);
    defer gpa.free(full);
    const pred = try std.mem.concat(gpa, u32, &.{ spec.prompt, full });
    defer gpa.free(pred);
    for (0..3) |case| {
        var s = spec;
        switch (case) {
            0 => s.eos = full[34..35],
            1 => s.stop_check = .{ .ptr = &limit, .check = Stop.at },
            else => {
                s.think_budget = 34;
                s.think_end = 601;
                s.think_close = &.{ 600, 601, 602 };
            },
        }
        const baseline = try replay(s, 0, false, &record);
        defer gpa.free(baseline);
        s.drafts = true;
        s.prediction = pred;
        record = .{ .depth = 2 };
        const got = try replay(s, 48, false, &record);
        defer gpa.free(got);
        try std.testing.expectEqualSlices(u32, baseline, got);
        try std.testing.expect(record.full > 0);
    }
}

test "automatic deadline includes the end marker and preserves an exact natural close" {
    const reserve: sm.governor.Reserve = .{};
    try std.testing.expectEqual(null, reserve.deadline(1023));
    try std.testing.expectEqual(512, reserve.deadline(1024).?);
    try std.testing.expectEqual(4608, reserve.deadline(5121).?);
    try std.testing.expectEqual(3865470565, reserve.deadline(std.math.maxInt(u32)).?);
    try std.testing.expectEqual(1, (sm.governor.Reserve{ .min_tokens = std.math.maxInt(u32) }).deadline(4096).?);

    const automatic: GuardCase = .{ .prompt = &p2, .max_new = 80, .cycle_after = 0, .loop_guard = false, .think_budget = 32, .budget_guard = true, .answer_cycles = true };
    var plain = automatic;
    plain.drafts = false;
    var off = automatic;
    off.budget_guard = false;
    off.think_budget = 0;
    const batch = try runGuard(&.{ automatic, plain, off, automatic }, 1000);
    defer freeGuard(batch);
    try std.testing.expectEqual(sm.governor.Fire.budget, batch[0].fire);
    try std.testing.expectEqual(@as(usize, 80), batch[0].emitted.len);
    try std.testing.expectEqualSlices(u32, batch[2].emitted[0..31], batch[0].emitted[0..31]);
    try std.testing.expectEqual(@as(u32, 91), batch[0].emitted[31]);
    try std.testing.expectEqualSlices(u32, batch[0].emitted, batch[1].emitted);
    try std.testing.expectEqualSlices(u32, batch[0].emitted, batch[3].emitted);
    for ([_]usize{ 1, 21, 32 }) |close| {
        var pattern: [32]u32 = @splat(11);
        pattern[close - 1] = 91;
        var natural = automatic;
        natural.pattern = &pattern;
        natural.think_budget = if (close == 1) 1 else 32;
        const got = try runGuard(&.{ natural, off }, 1000);
        defer freeGuard(got);
        try std.testing.expectEqual(sm.governor.Fire.none, got[0].fire);
        try std.testing.expectEqualSlices(u32, got[1].emitted, got[0].emitted);
    }
}

test "a loop escape immediately before the reserve cannot spend answer tokens" {
    // The first complete period-1 cycle is detected at position 321.
    const request: GuardCase = .{ .prompt = &p2, .cycle_after = 0, .pattern = &.{11}, .think_budget = 322, .budget_guard = true };
    var plain = request;
    plain.drafts = false;
    const batch = try runGuard(&.{ request, plain }, 1000);
    defer freeGuard(batch);
    for (batch) |result| {
        try std.testing.expectEqual(sm.governor.Fire.budget, result.fire);
        try std.testing.expectEqual(null, result.period);
        try std.testing.expectEqualSlices(u32, &.{ 91, 92, 40, 41, 42, 96 }, result.emitted[321..]);
    }
}

fn oscillation() [128]u32 {
    // Two permutations of 64 distinct tokens. Only the rotation boundary is new.
    var tokens: [128]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(11 + (if (i < 64) i else (i + 21) % 64));
    return tokens;
}

test "aperiodic stall keeps the same prefix and answer solo, serial and across four lanes" {
    const pattern = oscillation();
    const guarded: GuardCase = .{ .prompt = &p2, .max_new = 400, .pattern = &pattern, .cycle_after = 0, .stall = .{ .min_think_tokens = 128, .window = 64 }, .answer_cycles = true };
    var plain = guarded;
    plain.drafts = false;
    var off = guarded;
    off.stall = null;
    var closed = guarded;
    closed.think_open = false;
    const serial = try runGuard(&.{plain}, 1000);
    defer freeGuard(serial);
    const solo = try runGuard(&.{guarded}, 1000);
    defer freeGuard(solo);
    const batch = try runGuard(&.{ guarded, off, plain, closed }, 1000);
    defer freeGuard(batch);
    for ([_]GuardOut{ serial[0], solo[0], batch[0], batch[2] }) |result| {
        try std.testing.expectEqualSlices(u32, serial[0].emitted, result.emitted);
        try std.testing.expectEqualSlices(u32, &pattern, result.emitted[0..128]);
        try std.testing.expectEqualSlices(u32, &.{ 90, 91, 92, 21, 22, 23 }, result.emitted[128..134]);
        try std.testing.expect(result.fire == .stall and result.period == null and result.reason == .length and result.emitted.len == 400);
    }
    try std.testing.expectEqualSlices(u32, batch[1].emitted, batch[3].emitted);
    try std.testing.expect(batch[1].fire == .none and batch[3].fire == .none);
    for (batch[1].emitted, 0..) |t, i| try std.testing.expectEqual(pattern[i % pattern.len], t);
}

test "stall preflight and commit agree for every split, including a natural close, stop and imminent budget" {
    const pattern = oscillation();
    const batch = pattern ++ [_]u32{ 8, 7, 6, 5 };
    const spec: sm.Spec = .{ .id = "probe", .prompt = &p2, .max_new = 180, .stall = .{ .min_think_tokens = 128, .window = 64 }, .think_close = &.{ 90, 91, 92 }, .think_end = 91 };
    for (0..128) |split| {
        var s = try sm.Stream.init(gpa, spec);
        defer s.deinit(gpa);
        _ = try s.commit(gpa, batch[0..split]);
        const tail = batch[split..];
        try std.testing.expectEqual(127 - split, sm.loopCut(&s, tail).?);
        try std.testing.expectEqual(128 - split, try s.commit(gpa, tail));
        try std.testing.expect(!s.think_open and !s.finished and s.governor_fire == .stall);
        try std.testing.expectEqualSlices(u32, spec.think_close, s.force.items);
    }
    for (0..4) |case| {
        var input = batch;
        var test_spec = spec;
        switch (case) {
            0 => input[127] = 91,
            1 => {
                input[127] = 96;
                test_spec.eos = &.{96};
            },
            2 => test_spec.max_new = 131,
            else => test_spec.think_budget = 130,
        }
        var s = try sm.Stream.init(gpa, test_spec);
        defer s.deinit(gpa);
        _ = try s.commit(gpa, &input);
        try std.testing.expect(s.governor_fire == .none and s.force.items.len == 0);
    }
}

test "required call waits for the actual forced end token after stall or hesitation" {
    try checkGuardedCall(false);
    try checkGuardedCall(true);
}

fn checkGuardedCall(hesitation: bool) !void {
    const Lex = struct {
        fn blank(_: *anyopaque, t: u32) bool {
            return t == 92;
        }
        fn text(_: *anyopaque, _: std.mem.Allocator, _: u32) anyerror![]const u8 {
            unreachable;
        }
        fn encode(_: *anyopaque, _: std.mem.Allocator, _: []const u8) anyerror![]const u32 {
            unreachable;
        }
    };
    var s = try sm.Stream.init(gpa, .{
        .id = "call",
        .prompt = &.{88},
        .max_new = 180,
        .think_end = 91,
        .think_close = &.{ 90, 91, 92 },
        .stall = if (hesitation) null else .{ .min_think_tokens = 128, .window = 64 },
        .hesitation = if (hesitation) cue_guard else null,
        .call = .{ .opener = 89, .think_open = 88, .think_end = 91, .lex = .{ .ctx = undefined, .blank = Lex.blank, .text = Lex.text, .encode = Lex.encode } },
    });
    defer s.deinit(gpa);
    _ = try s.commit(gpa, if (hesitation) &cue_pattern else &oscillation());
    try std.testing.expect(!s.gate.?.armed and !s.think_open);
    while (s.popForce()) |t| {
        _ = try s.commit(gpa, &.{t});
        try std.testing.expectEqual(t != 90, s.gate.?.armed);
    }
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const hit = (try s.gate.?.cut(arena.allocator(), &.{40})).?;
    try std.testing.expectEqualSlices(u32, &.{89}, hit.fix);
}

test "default stall boundary rejects high novelty and handles adversarial low novelty" {
    const stall: sm.governor.Stall = .{};
    var ids: [4096]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(i);
    try std.testing.expect(!stall.firesAt(&ids, &.{}, ids.len));
    // 509 four-grams. 407 repeats are below 80%, 408 meet it.
    for ([_]usize{ 407, 408 }) |hits| {
        @memcpy(ids[3584..][0 .. hits + 3], ids[3072..][0 .. hits + 3]);
        try std.testing.expectEqual(hits == 408, stall.firesAt(ids[0..3897], ids[3897..], ids.len));
    }
    @memset(&ids, std.math.maxInt(u32));
    try std.testing.expect(!stall.firesAt(&ids, &.{}, 3968));
    try std.testing.expect(stall.firesAt(&ids, &.{}, 4096));
    const widest: sm.governor.Stall = .{ .window = 2048, .thresh_pct = 100 };
    try std.testing.expect(widest.firesAt(ids[0..1], ids[1..], 4096));
}

test "a stop before the speculative budget marker cannot report an intervention" {
    var s = try sm.Stream.init(gpa, .{ .id = "stop", .prompt = &p1, .eos = &.{96}, .max_new = 12, .think_budget = 3, .budget_guard = true, .think_close = &.{ 90, 91, 92 }, .think_end = 91 });
    defer s.deinit(gpa);
    const cut = s.thinkCut(&[_]u32{ 7, 96, 42 }).?;
    try std.testing.expectEqual(2, cut);
    const marker = try s.startClose(gpa);
    try std.testing.expectEqual(2, try s.commit(gpa, &.{ 7, 96, marker }));
    try std.testing.expect(s.reason == .stop and s.governor_fire == .none);
}

test "rep guard discards a speculative budget marker beyond the trigger" {
    var s = try sm.Stream.init(gpa, .{
        .id = "budget",
        .prompt = &p1,
        .max_new = 128,
        .think_budget = 65,
        .budget_guard = true,
        .think_close = &.{91},
        .think_end = 91,
        .rep_guard = .{},
    });
    defer s.deinit(gpa);
    const prefix: [62]u32 = @splat(7);
    _ = try s.commit(gpa, &prefix);
    try std.testing.expectEqual(2, s.thinkCut(&[_]u32{ 7, 7, 7 }).?);
    const marker = try s.startClose(gpa);
    try std.testing.expectEqual(2, try s.commit(gpa, &.{ 7, 7, marker }));
    try std.testing.expect(s.reason == .length and s.rep_guard_hit.?.total_tokens == 64);
    try std.testing.expectEqual(sm.governor.Fire.none, s.governor_fire);
}

const cue_pattern = [_]u32{ 3, 5, 6, 8, 10, 11, 12, 22, 11, 12, 45, 46, 11, 12, 77, 78 };
const cue_guard: sm.governor.Hesitation = .{
    .min_think = 5,
    .window = 8,
    .count = 3,
    .cues = &.{ &.{ 11, 12 }, &.{ 46, 11, 12 }, &.{ 11, 12 } },
};

test "hesitation cues preserve x1, x4, plain, disabled and closed streams" {
    const active: GuardCase = .{ .prompt = &p2, .max_new = 80, .cycle_after = 0, .pattern = &cue_pattern, .hesitation = cue_guard };
    var plain = active;
    plain.drafts = false;
    var off = active;
    off.hesitation = null;
    var closed = active;
    closed.think_open = false;
    const solo = try runGuard(&.{active}, 1000);
    defer freeGuard(solo);
    const batch = try runGuard(&.{ active, plain, off, closed }, 1000);
    defer freeGuard(batch);
    for ([_]GuardOut{ solo[0], batch[0], batch[1] }) |result| {
        try std.testing.expectEqual(sm.governor.Fire.hesitation, result.fire);
        try std.testing.expectEqualSlices(u32, cue_pattern[0..14] ++ [_]u32{ 90, 91, 92, 40, 41, 42, 96 }, result.emitted);
        try std.testing.expect(result.period == null and result.reason == .stop);
    }
    try std.testing.expectEqualSlices(u32, batch[2].emitted, batch[3].emitted);
    for (batch[2..]) |result| try std.testing.expect(result.fire == .none and result.emitted.len == 80);

    var reserve = active;
    reserve.think_budget = 16;
    reserve.budget_guard = true;
    var fits = reserve;
    fits.think_budget = 17;
    const overlap = try runGuard(&.{ reserve, fits }, 1000);
    defer freeGuard(overlap);
    try std.testing.expectEqual(sm.governor.Fire.budget, overlap[0].fire);
    try std.testing.expectEqual(@as(u32, 91), overlap[0].emitted[15]);
    try std.testing.expectEqual(sm.governor.Fire.hesitation, overlap[1].fire);
    try std.testing.expectEqualSlices(u32, solo[0].emitted, overlap[1].emitted);
}

test "hesitation preflight never commits rejected cue endings at any batch split" {
    const spec: sm.Spec = .{ .id = "hesitation", .prompt = &p1, .max_new = 64, .hesitation = cue_guard, .think_close = &.{ 90, 91, 92 }, .think_end = 91 };
    for (0..14) |split| {
        var s = try sm.Stream.init(gpa, spec);
        defer s.deinit(gpa);
        _ = try s.commit(gpa, cue_pattern[0..split]);
        const tail = cue_pattern[split..];
        const before = s.hesitation.?.*;
        for (0..3) |_| try std.testing.expectEqual(13 - split, sm.loopCut(&s, tail).?);
        try std.testing.expectEqualDeep(before, s.hesitation.?.*);
        var rejected = cue_pattern;
        rejected[13] = 91;
        try std.testing.expectEqual(null, sm.loopCut(&s, rejected[split..]));
        try std.testing.expectEqual(14 - split, try s.commit(gpa, tail));
        try std.testing.expectEqual(sm.governor.Fire.hesitation, s.governor_fire);
        try std.testing.expectEqualSlices(u32, spec.think_close, s.force.items);
        try std.testing.expect(!s.think_open);
    }
    var s = try sm.Stream.init(gpa, spec);
    defer s.deinit(gpa);
    _ = try s.commit(gpa, cue_pattern[0..13]);
    try std.testing.expectEqual(0, sm.loopCut(&s, &.{12}).?);
    _ = try s.commit(gpa, &.{ 91, 11, 12, 11, 12, 11, 12 });
    try std.testing.expect(!s.think_open and s.governor_fire == .none and s.force.items.len == 0);
}

test "hesitation counts distinct cue ends strictly after warmup and expires the oldest event" {
    const Hesitation = sm.governor.Hesitation;
    var d = Hesitation.Detector{ .cfg = .{ .min_think = 2, .count = 2, .window = 4, .cues = &.{ &.{ 1, 2 }, &.{ 1, 2 }, &.{} } } };
    const tokens = [_]u32{ 8, 1, 2, 1, 2, 7, 8, 1, 2, 1, 2 };
    // 3 straddles warmup, 5 and 9 are exactly W apart. Only 9 and 11 fit.
    for (1..tokens.len + 1) |n| try std.testing.expectEqual(n == 11, d.observe(tokens[0..n], &.{}, n));
    var widest = Hesitation.Detector{ .cfg = .{ .min_think = 1, .window = 128, .count = 128, .cues = &.{&.{1}} } };
    const dense: [129]u32 = @splat(1);
    for (1..dense.len + 1) |n| try std.testing.expectEqual(n == 129, widest.observe(&.{}, &dense, n));
    var short = try sm.Stream.init(gpa, .{ .id = "short", .prompt = &p1, .max_new = 17, .hesitation = cue_guard, .think_close = &.{ 90, 91, 92 }, .think_end = 91 });
    defer short.deinit(gpa);
    _ = try short.commit(gpa, &cue_pattern);
    try std.testing.expect(short.governor_fire == .none and short.force.items.len == 0);
}
