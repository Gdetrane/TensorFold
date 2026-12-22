//! Request-local host processing of the target distribution. Compilation uses the
//! server's request arena. The only shared data during decode is the immutable vocabulary.
const std = @import("std");
const Allocator = std.mem.Allocator;
const inf = std.math.inf(f32);
const Value = std.json.Value;
fn eql(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

pub const LogprobsConfig = struct { enabled: bool = false, top_k: u8 = 0 };
pub const max_top_logprobs = 20;
pub const TopLogprob = struct { token: u32, logprob: f64 };
pub const TokenLogprob = struct {
    token: u32,
    logprob: f64,
    top_len: u8 = 0,
    top_tokens: [max_top_logprobs]u32 = undefined,
    top_logprobs: [max_top_logprobs]f64 = undefined,
};

/// Keep the shift separate even for nearly equal logits of magnitude > 2^53.
pub const Distribution = struct {
    peak: f64 = -std.math.inf(f64),
    log_sum: f64 = 0,
    result: TokenLogprob = .{ .token = 0, .logprob = 0 },

    pub fn measure(row: []const f32, top_k: u8) !Distribution {
        if (top_k > max_top_logprobs) return error.InvalidTopK;
        var d: Distribution = .{};
        const t = &d.result;
        for (row, 0..) |v, i| {
            if (!std.math.isFinite(v)) continue;
            d.peak = @max(d.peak, v);
            if (top_k == 0 or (t.top_len == top_k and v <= t.top_logprobs[top_k - 1])) continue;
            var j = @min(t.top_len, top_k - 1);
            while (j > 0 and v > t.top_logprobs[j - 1]) : (j -= 1) {
                t.top_tokens[j] = t.top_tokens[j - 1];
                t.top_logprobs[j] = t.top_logprobs[j - 1];
            }
            t.top_tokens[j] = @intCast(i);
            t.top_logprobs[j] = v;
            t.top_len = @min(top_k, t.top_len + 1);
        }
        if (!std.math.isFinite(d.peak)) return error.EmptyLogitSupport;
        var acc: [8]f64 = @splat(0);
        var i: usize = 0;
        while (i + 8 <= row.len) : (i += 8) {
            inline for (0..8) |j| {
                const v = row[i + j];
                if (std.math.isFinite(v)) acc[j] += @exp(@as(f64, v) - d.peak);
            }
        }
        for (row[i..]) |v| if (std.math.isFinite(v)) {
            acc[0] += @exp(@as(f64, v) - d.peak);
        };
        d.log_sum = @log(((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7])));
        for (t.top_logprobs[0..t.top_len]) |*v| v.* = (v.* - d.peak) - d.log_sum;
        return d;
    }
    pub fn chosen(d: *const Distribution, row: []const f32, id: u32) !TokenLogprob {
        if (id >= row.len or !std.math.isFinite(row[id])) return error.EmptyLogitSupport;
        var t = d.result;
        t.token = id;
        t.logprob = (@as(f64, row[id]) - d.peak) - d.log_sum;
        return t;
    }
};

pub fn extractLogprob(row: []const f32, id: u32, top_k: u8) !TokenLogprob {
    return (try Distribution.measure(row, top_k)).chosen(row, id);
}

pub const MaskStats = struct {
    count: usize = 0,
    p50: f64 = 0,
    p95: f64 = 0,
    p99: f64 = 0,
    max: f64 = 0,
    pub fn summarize(times: []u64) MaskStats {
        if (times.len == 0) return .{};
        std.mem.sortUnstable(u64, times, {}, std.sort.asc(u64));
        var s: MaskStats = .{ .count = times.len };
        inline for (.{ "p50", "p95", "p99", "max" }, .{ 50, 95, 99, 100 }) |field, p| {
            @field(s, field) = @as(f64, @floatFromInt(times[(times.len * p - 1) / 100])) / 1e6;
        }
        return s;
    }
};

fn words(n: usize) usize {
    return (n + 63) / 64;
}
fn set(mask: []u64, i: usize) void {
    mask[i >> 6] |= @as(u64, 1) << @truncate(i);
}
fn clear(mask: []u64, i: usize) void {
    mask[i >> 6] &= ~(@as(u64, 1) << @truncate(i));
}
fn has(mask: []const u64, i: usize) bool {
    return mask[i >> 6] & (@as(u64, 1) << @truncate(i)) != 0;
}
fn safeString(b: []const u8) bool {
    for (b) |c| if (c < 32 or c == '"' or c == '\\') return false;
    return std.unicode.utf8ValidateSlice(b);
}

/// Preorder radix tree. The edge label is a slice of the first token below
/// the node. A dead transition jumps directly to the next sibling.
const VocabTrie = struct {
    const Node = struct { start: u32, count: u32, skip: u32, end: u32, depth: u32 };
    ids: []const u32,
    nodes: []const Node,
    height: usize = 0,
    fn less(tokens: []const []const u8, i: u32, j: u32) bool {
        return std.mem.order(u8, tokens[i], tokens[j]) == .lt;
    }
    fn build(a: Allocator, tokens: []const []const u8, ids: []u32) !VocabTrie {
        std.mem.sortUnstable(u32, ids, tokens, less);
        const nodes = try a.alloc(Node, ids.len * 2);
        var tree: VocabTrie = .{ .ids = ids, .nodes = nodes };
        var n: usize = 0;
        try tree.group(tokens, nodes, &n, 0, ids.len, 0, 0);
        tree.nodes = nodes[0..n];
        return tree;
    }
    fn group(t: *VocabTrie, tokens: []const []const u8, nodes: []Node, n: *usize, lo: usize, hi: usize, pos: usize, depth: u32) !void {
        if (depth > 512) return error.TokenTooLong;
        t.height = @max(t.height, depth + 1);
        var i = lo;
        while (i < hi) {
            const b = tokens[t.ids[i]];
            var j = i + 1;
            while (j < hi and tokens[t.ids[j]][pos] == b[pos]) j += 1;
            const end = std.mem.findDiff(u8, b, tokens[t.ids[j - 1]]) orelse b.len;
            var k = i;
            while (k < j and tokens[t.ids[k]].len == end) k += 1;
            const node = &nodes[n.*];
            n.* += 1;
            if (k < j) try t.group(tokens, nodes, n, k, j, end, depth + 1);
            node.* = .{ .start = @intCast(i), .count = @intCast(k - i), .end = @intCast(end), .skip = @intCast(n.*), .depth = depth };
            i = j;
        }
    }
};

pub const VocabIndex = struct {
    tokens: []const []const u8,
    trie: VocabTrie,
    exceptions: VocabTrie,
    is_special: []const u64,
    json_str_safe: []const u64,

    /// Empty entries denote special or unmapped ids. All slices live in the startup arena.
    pub fn build(a: Allocator, tokens: []const []const u8) !VocabIndex {
        const ids = try a.alloc(u32, tokens.len);
        const special = try a.alloc(u64, words(tokens.len));
        const safe = try a.alloc(u64, special.len);
        @memset(special, 0);
        @memset(safe, 0);
        var n: usize = 0;
        var bad: std.ArrayList(u32) = .empty;
        for (tokens, 0..) |b, i| {
            if (b.len == 0) {
                set(special, i);
                continue;
            }
            ids[n] = @intCast(i);
            n += 1;
            if (safeString(b)) set(safe, i) else try bad.append(a, @intCast(i));
        }
        return .{ .tokens = tokens, .trie = try .build(a, tokens, ids[0..n]), .exceptions = try .build(a, tokens, bad.items), .is_special = special, .json_str_safe = safe };
    }
};

/// A prefix choice pays its terminal potential on EOS.
pub const WeightedChoiceTrie = struct {
    const Node = struct {
        first: u32 = 0,
        next: u32 = 0,
        byte: u8 = 0,
        // Stopping here is a separate edge when a choice prefixes a longer one.
        phi_sub: f64 = -std.math.inf(f64),
        phi_accept: ?f64 = null,
    };
    nodes: std.ArrayList(Node) = .empty,
    fn child(t: *const WeightedChoiceTrie, u: u32, b: u8) ?u32 {
        var i = t.nodes.items[u].first;
        while (i != 0) : (i = t.nodes.items[i].next) if (t.nodes.items[i].byte == b) return i;
        return null;
    }
    fn add(t: *WeightedChoiceTrie, a: Allocator, s: []const u8, phi: f64) !void {
        if (t.nodes.items.len == 0) try t.nodes.append(a, .{});
        var u: u32 = 0;
        for (s) |b| {
            const p = &t.nodes.items[u];
            p.phi_sub = @max(p.phi_sub, phi);
            u = t.child(u, b) orelse blk: {
                const i: u32 = @intCast(t.nodes.items.len);
                const next = p.first;
                p.first = i;
                try t.nodes.append(a, .{ .byte = b, .next = next });
                break :blk i;
            };
        }
        const leaf = &t.nodes.items[u];
        leaf.phi_sub = @max(leaf.phi_sub, phi);
        leaf.phi_accept = @max(leaf.phi_accept orelse phi, phi);
    }
    fn compile(a: Allocator, text: []const u8, weights: ?[]const f64, beta: f64) !WeightedChoiceTrie {
        // Avoid typed integer parsing (even []u8 accepts an integer array in std.json).
        const parsed = try std.json.parseFromSliceLeaky(Value, a, text, .{ .parse_numbers = false });
        if (parsed != .array) return error.InvalidChoice;
        const choices = parsed.array.items;
        if (weights) |w| if (w.len != choices.len) return error.InvalidWeights;
        var t: WeightedChoiceTrie = .{};
        for (choices, 0..) |value, i| {
            if (value != .string) return error.InvalidChoice;
            const s = value.string;
            if (s.len == 0 or !std.unicode.utf8ValidateSlice(s)) return error.InvalidChoice;
            const w = if (weights) |ws| ws[i] else 1;
            if (w == 0) continue;
            const phi = beta * @log(w);
            if (!std.math.isFinite(phi)) return error.InvalidWeights;
            try t.add(a, s, phi);
        }
        if (t.nodes.items.len == 0) return error.InvalidWeights;
        return t;
    }
};

/// RFC 3629 continuation bounds, including the first continuation's special cases.
const Utf8 = struct {
    left: u8 = 0,
    low: u8 = 128,
    high: u8 = 191,
    fn take(s: *Utf8, c: u8) bool {
        if (s.left != 0) {
            if (c < s.low or c > s.high) return false;
            s.* = .{ .left = s.left - 1 };
            return true;
        }
        if (c < 128) return true;
        if (c < 194 or c > 244) return false;
        s.left = if (c < 224) 1 else if (c < 240) 2 else 3;
        switch (c) {
            224 => s.low = 160,
            237 => s.high = 159,
            240 => s.low = 144,
            244 => s.high = 143,
            else => {},
        }
        return true;
    }
};

const Bytes = std.StaticBitSet(256);
const Subset = std.StaticBitSet(4096);
fn singleton(c: u8) Bytes {
    var b = Bytes.empty;
    b.set(c);
    return b;
}
fn range(lo: u8, hi: u8) Bytes {
    var b = Bytes.empty;
    b.setRangeValue(.{ .start = lo, .end = @as(usize, hi) + 1 }, true);
    return b;
}

const RegexParser = struct {
    const Err = error{ InvalidRegex, RegexTooLarge, OutOfMemory };
    const Atom = struct {
        prev: ?*Atom = null,
        alt: ?*Atom = null,
        group: ?*Atom = null,
        bytes: Bytes = Bytes.empty,
        literal: []const u8 = "",
        min: usize = 1,
        max: ?usize = 1,
    };
    const Inst = struct { bytes: Bytes = Bytes.empty, out: u16 = 0, split: ?u16 = null };
    a: Allocator,
    s: []const u8,
    pos: usize = 0,
    code: std.ArrayList(Inst) = .empty,
    expansions: usize = 0,
    fn eat(p: *RegexParser, c: u8) bool {
        if (p.pos == p.s.len or p.s[p.pos] != c) return false;
        p.pos += 1;
        return true;
    }
    fn read(p: *RegexParser) Err!u8 {
        if (p.pos == p.s.len) return error.InvalidRegex;
        defer p.pos += 1;
        return p.s[p.pos];
    }
    fn number(p: *RegexParser) Err!usize {
        const start = p.pos;
        while (p.pos < p.s.len and std.ascii.isDigit(p.s[p.pos])) p.pos += 1;
        const n = std.fmt.parseInt(usize, p.s[start..p.pos], 10) catch return error.InvalidRegex;
        if (n > 256) return error.InvalidRegex;
        return n;
    }
    fn escaped(p: *RegexParser) Err!Bytes {
        const c = try p.read();
        var result = switch (c) {
            'n' => singleton('\n'),
            'r' => singleton('\r'),
            't' => singleton('\t'),
            'd', 'D' => range('0', '9'),
            'w', 'W' => range('0', '9').unionWith(range('a', 'z')).unionWith(range('A', 'Z')).unionWith(singleton('_')),
            's', 'S' => range(9, 13).unionWith(singleton(' ')),
            'x' => blk: {
                const hi = std.fmt.charToDigit(try p.read(), 16) catch return error.InvalidRegex;
                const lo = std.fmt.charToDigit(try p.read(), 16) catch return error.InvalidRegex;
                break :blk singleton(hi * 16 + lo);
            },
            '\\', '.', '[', ']', '(', ')', '{', '}', '-', '|', '^', '$', '?', '*', '+', '/' => singleton(c),
            else => return error.InvalidRegex,
        };
        if (std.ascii.isUpper(c)) result.toggleAll();
        return result;
    }
    fn classPart(p: *RegexParser) Err!Bytes {
        if (p.eat('\\')) return p.escaped();
        const c = try p.read();
        if (c >= 128) return error.InvalidRegex;
        return singleton(c);
    }
    fn class(p: *RegexParser) Err!Bytes {
        const invert = p.eat('^');
        var result = Bytes.empty;
        while (!p.eat(']')) {
            const lo = try p.classPart();
            if (p.pos + 1 < p.s.len and p.s[p.pos + 1] != ']' and p.eat('-')) {
                const hi = try p.classPart();
                if (lo.count() != 1 or hi.count() != 1 or lo.findFirstSet().? > hi.findFirstSet().?) return error.InvalidRegex;
                result = result.unionWith(range(@intCast(lo.findFirstSet().?), @intCast(hi.findFirstSet().?)));
            } else result = result.unionWith(lo);
        }
        if (result.count() == 0) return error.InvalidRegex;
        if (invert) result.toggleAll();
        return result;
    }
    fn parse(p: *RegexParser, depth: u32) Err!*Atom {
        if (depth > 64) return error.RegexTooLarge;
        var alt: ?*Atom = null;
        while (true) {
            var seq: ?*Atom = null;
            while (p.pos < p.s.len and p.s[p.pos] != ')' and p.s[p.pos] != '|') {
                const node = try p.a.create(Atom);
                node.* = .{ .prev = seq };
                const c = try p.read();
                switch (c) {
                    '(' => {
                        if (p.eat('?') and !p.eat(':')) return error.InvalidRegex;
                        node.group = try p.parse(depth + 1);
                        if (!p.eat(')')) return error.InvalidRegex;
                    },
                    '[' => node.bytes = try p.class(),
                    '\\' => node.bytes = try p.escaped(),
                    '.' => {
                        node.bytes = Bytes.full;
                        node.bytes.unset('\n');
                    },
                    '*', '+', '?', '{', '}', ']', '^', '$' => return error.InvalidRegex,
                    else => {
                        const len = std.unicode.utf8ByteSequenceLength(c) catch return error.InvalidRegex;
                        node.literal = p.s[p.pos - 1 ..][0..len];
                        p.pos += len - 1;
                    },
                }
                if (p.eat('*')) {
                    node.min = 0;
                    node.max = null;
                } else if (p.eat('+')) node.max = null else if (p.eat('?')) node.min = 0 else if (p.eat('{')) {
                    node.min = try p.number();
                    node.max = if (p.eat(',')) (if (p.pos < p.s.len and p.s[p.pos] == '}') null else try p.number()) else node.min;
                    if (!p.eat('}') or (node.max orelse 256) < node.min) return error.InvalidRegex;
                }
                seq = node;
            }
            const last = seq orelse return error.InvalidRegex;
            last.alt = alt;
            alt = last;
            if (!p.eat('|')) return last;
        }
    }

    fn emit(p: *RegexParser, inst: Inst) Err!u16 {
        if (p.code.items.len >= 4096) return error.RegexTooLarge;
        try p.code.append(p.a, inst);
        return @intCast(p.code.items.len - 1);
    }
    fn once(p: *RegexParser, node: *Atom, out: u16) Err!u16 {
        // Nested repetitions of an empty expression can expand without
        // emitting any instructions. Bound the work as well as the NFA.
        p.expansions += 1;
        if (p.expansions > 16384) return error.RegexTooLarge;
        if (node.group) |g| return p.compile(g, out);
        if (node.literal.len > 0) {
            var next = out;
            var i = node.literal.len;
            while (i > 0) {
                i -= 1;
                next = try p.emit(.{ .bytes = singleton(node.literal[i]), .out = next });
            }
            return next;
        }
        // A dot or complemented class consumes one scalar, including split UTF-8.
        if (node.bytes.intersectWith(range(128, 255)).count() != 128) return p.emit(.{ .bytes = node.bytes, .out = out });
        var first = try p.emit(.{ .bytes = node.bytes.intersectWith(range(0, 127)), .out = out });
        var cont = out;
        for ([_]Bytes{ range(194, 223), range(224, 239), range(240, 244) }) |lead| {
            cont = try p.emit(.{ .bytes = range(128, 191), .out = cont });
            first = try p.emit(.{ .out = first, .split = try p.emit(.{ .bytes = lead, .out = cont }) });
        }
        return first;
    }
    fn compile(p: *RegexParser, start: *Atom, out: u16) Err!u16 {
        var alt: ?*Atom = start;
        var combined: ?u16 = null;
        while (alt) |branch| : (alt = branch.alt) {
            var seq: ?*Atom = branch;
            var next = out;
            while (seq) |node| : (seq = node.prev) {
                if (node.max) |max| {
                    for (node.min..max) |_| next = try p.emit(.{ .out = next, .split = try p.once(node, next) });
                } else {
                    const fork = try p.emit(.{ .out = next });
                    const loop = try p.once(node, fork);
                    p.code.items[fork].split = loop;
                    next = fork;
                }
                for (0..node.min) |_| next = try p.once(node, next);
            }
            combined = if (combined) |other| try p.emit(.{ .out = next, .split = other }) else next;
        }
        return combined.?;
    }
    fn close(p: *const RegexParser, set_bits: *Subset, initial: u16) void {
        var todo: [4096]u16 = undefined;
        if (set_bits.isSet(initial)) return;
        set_bits.set(initial);
        todo[0] = initial;
        var n: usize = 1;
        while (n > 0) {
            n -= 1;
            const inst = p.code.items[todo[n]];
            const branch = inst.split orelse continue;
            for ([_]u16{ inst.out, branch }) |i| if (!set_bits.isSet(i)) {
                set_bits.set(i);
                todo[n] = i;
                n += 1;
            };
        }
    }
};

/// Thompson NFA, interning only reachable subsets. Resolve the transitions
/// before opening SSE so exceeding either bound is a request error.
pub const RegexDfa = struct {
    const DfaState = struct { next: [256]u16 = @splat(dead), accept: bool = false };
    const dead = std.math.maxInt(u16);
    states: []const DfaState,
    fn compile(a: Allocator, source: []const u8, pattern: bool) !RegexDfa {
        if (source.len > 8192 or source.len == 0 or !std.unicode.utf8ValidateSlice(source)) return error.InvalidRegex;
        const begin = source[0] == '^';
        var slashes: usize = 0;
        while (slashes + 1 < source.len and source[source.len - 2 - slashes] == '\\') slashes += 1;
        const end = source[source.len - 1] == '$' and slashes % 2 == 0;
        const body = source[@intFromBool(begin) .. source.len - @intFromBool(end)];
        var scratch = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer scratch.deinit();
        const tmp = scratch.allocator();
        const text = if (pattern) try std.mem.concat(tmp, u8, &.{ if (begin) "" else "[\\s\\S]*", "(?:", body, ")", if (end) "" else "[\\s\\S]*" }) else body;
        var p: RegexParser = .{ .s = text, .a = tmp };
        _ = try p.emit(.{});
        const entry = if (text.len == 0) 0 else try p.compile(try p.parse(0), 0);
        if (p.pos != text.len) return error.InvalidRegex;
        var sets: std.ArrayList(Subset) = .empty;
        var rows: std.ArrayList(DfaState) = .empty;
        var index: std.AutoHashMapUnmanaged(Subset, u16) = .empty;
        var initial = Subset.empty;
        p.close(&initial, entry);
        try sets.append(tmp, initial);
        try index.put(tmp, initial, 0);
        var i: usize = 0;
        var work: usize = 0;
        const targets = try tmp.alloc(Subset, 256);
        while (i < sets.items.len) : (i += 1) {
            var row: DfaState = .{ .accept = sets.items[i].isSet(0) };
            @memset(targets, Subset.empty);
            var active = sets.items[i].iterator(.{});
            while (active.next()) |j| {
                const inst = p.code.items[j];
                var bytes = inst.bytes.iterator(.{});
                while (bytes.next()) |b| {
                    work += 1;
                    if (work > 8_000_000) return error.RegexTooLarge;
                    p.close(&targets[b], inst.out);
                }
            }
            for (targets, 0..) |*bits, b| {
                if (bits.findFirstSet() == null) continue;
                const g = try index.getOrPut(tmp, bits.*);
                if (!g.found_existing) {
                    if (sets.items.len >= 4096) return error.RegexTooLarge;
                    g.value_ptr.* = @intCast(sets.items.len);
                    try sets.append(tmp, bits.*);
                }
                row.next[b] = g.value_ptr.*;
            }
            try rows.append(tmp, row);
        }
        return .{ .states = try a.dupe(DfaState, rows.items) };
    }
    fn take(d: RegexDfa, state: *u16, b: u8) bool {
        const id = d.states[state.*].next[b];
        if (id == dead) return false;
        state.* = id;
        return true;
    }
};
test "regex follows byte transitions" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    for ([_][]const u8{ "^r[1-6]c[1-6]=[1-6]$", "\\d{4}-\\d{2}-\\d{2}", "(?:x|y)+.?", "[^0-9]\\s\\x41" }, [_][]const u8{ "r2c3=4", "2026-03-31", "xyy😀", "z A" }) |pat, val| {
        const regex = try RegexDfa.compile(arena.allocator(), pat, false);
        var state: u16 = 0;
        for (val) |b| try std.testing.expect(regex.take(&state, b));
        try std.testing.expect(regex.states[state].accept);
    }
    for ([_][]const u8{ "(", "[z-a]", "(?=x)", "a{257}", "\\1", "x**", "[a" }) |bad| try std.testing.expectError(error.InvalidRegex, RegexDfa.compile(arena.allocator(), bad, false));
}

const JsonType = enum { object, array, string, integer, number, boolean, null };
fn typeBit(t: JsonType) u8 {
    return @as(u8, 1) << @backingInt(t);
}
const any_rule: Rule = .{};
const object_rule: Rule = .{ .types = typeBit(.object) };
const Property = struct { key: []const u8, value: *const Rule, required: bool = false };
const Rule = struct {
    types: u8 = 127,
    props: []const Property = &.{},
    additional: ?*const Rule = null,
    closed: bool = false,
    items: ?*const Rule = null,
    min_items: u32 = 0,
    max_items: u32 = std.math.maxInt(u32),
    min_len: u32 = 0,
    max_len: u32 = std.math.maxInt(u32),
    pattern: ?RegexDfa = null,
    literals: ?WeightedChoiceTrie = null,
    branches: []const *const Rule = &.{},
    one: bool = false,
    ref: ?*const Rule = null,

    fn canEndObject(r: *const Rule, next: usize) bool {
        for (r.props[next..]) |p| if (p.required) return false;
        return true;
    }
    fn canAdd(r: *const Rule, next: usize) bool {
        return next < r.props.len or !r.closed;
    }
};

/// A schema is an intersection of local checks, a reference and (optionally)
/// a branch union. Each live value tracks only the checks reachable from its parent.
pub const SchemaPda = struct {
    a: Allocator,
    root: Value,
    remaining: usize = 4096,
    const Err = error{ InvalidSchema, OutOfMemory };
    fn bound(obj: std.json.ObjectMap, name: []const u8, cap: u32, default: u32) Err!u32 {
        const v = obj.get(name) orelse return default;
        if (v != .number_string) return error.InvalidSchema;
        const n = std.fmt.parseInt(u32, v.number_string, 10) catch return error.InvalidSchema;
        if (n > cap) return error.InvalidSchema;
        return n;
    }
    fn typeMask(v: Value) Err!u8 {
        if (v != .string) return error.InvalidSchema;
        const t = std.meta.stringToEnum(JsonType, v.string) orelse return error.InvalidSchema;
        return typeBit(t) | if (t == .number) typeBit(.integer) else @as(u8, 0);
    }
    fn addLiteral(a: Allocator, trie: *WeightedChoiceTrie, v: Value) Err!void {
        const s = std.json.Stringify.valueAlloc(a, v, .{}) catch return error.InvalidSchema;
        try trie.add(a, s, 0);
    }
    fn compile(c: *SchemaPda, v: Value, depth: u8, refs: u8) Err!*const Rule {
        if (depth > 64 or refs > 16 or c.remaining == 0 or v != .object) return error.InvalidSchema;
        c.remaining -= 1;
        const obj = v.object;
        const r = try c.a.create(Rule);
        r.* = .{};
        for (obj.keys()) |key| {
            const known = [_][]const u8{ "type", "properties", "required", "additionalProperties", "enum", "const", "items", "minItems", "maxItems", "minLength", "maxLength", "pattern", "anyOf", "oneOf", "$defs", "definitions", "$ref", "title", "description", "default", "examples", "$schema", "$id", "$comment", "deprecated", "readOnly", "writeOnly" };
            for (known) |name| {
                if (eql(key, name)) break;
            } else return error.InvalidSchema;
        }
        for ([_][]const u8{ "definitions", "$defs" }) |key| if (obj.get(key)) |defs| {
            if (defs != .object) return error.InvalidSchema;
            for (defs.object.values()) |def| _ = try c.compile(def, depth + 1, refs);
        };
        if (obj.get("$ref")) |ref| {
            if (ref != .string or !std.mem.startsWith(u8, ref.string, "#/")) return error.InvalidSchema;
            var target = c.root;
            var parts = std.mem.splitScalar(u8, ref.string[2..], '/');
            while (parts.next()) |name| {
                if (target != .object) return error.InvalidSchema;
                target = target.object.get(name) orelse return error.InvalidSchema;
            }
            r.ref = try c.compile(target, depth + 1, refs + 1);
        }
        if (obj.get("type")) |t| {
            if (t == .array) {
                r.types = 0;
                for (t.array.items) |item| r.types |= try typeMask(item);
                if (r.types == 0) return error.InvalidSchema;
            } else r.types = try typeMask(t);
        }
        if (obj.get("additionalProperties")) |x| {
            if (x == .bool) r.closed = !x.bool else r.additional = try c.compile(x, depth + 1, refs);
        }
        var props: std.ArrayList(Property) = .empty;
        if (obj.get("properties")) |ps| {
            if (ps != .object or ps.object.count() > 64) return error.InvalidSchema;
            for (ps.object.keys(), ps.object.values()) |key, item| try props.append(c.a, .{ .key = key, .value = try c.compile(item, depth + 1, refs) });
        }
        if (obj.get("required")) |req| {
            if (req != .array) return error.InvalidSchema;
            for (req.array.items) |key| {
                if (key != .string) return error.InvalidSchema;
                for (props.items) |*p| {
                    if (!eql(p.key, key.string)) continue;
                    if (p.required) return error.InvalidSchema;
                    p.required = true;
                    break;
                } else {
                    if (r.closed or props.items.len >= 64) return error.InvalidSchema;
                    try props.append(c.a, .{ .key = key.string, .value = r.additional orelse &any_rule, .required = true });
                }
            }
        }
        r.props = props.items;
        if (obj.get("items")) |it| r.items = try c.compile(it, depth + 1, refs);
        r.min_items = try bound(obj, "minItems", 64, 0);
        r.max_items = try bound(obj, "maxItems", 64, std.math.maxInt(u32));
        r.min_len = try bound(obj, "minLength", 256, 0);
        r.max_len = try bound(obj, "maxLength", 256, std.math.maxInt(u32));
        if (r.min_len > r.max_len or r.min_items > r.max_items) return error.InvalidSchema;
        if (obj.get("pattern")) |pat| {
            if (pat != .string) return error.InvalidSchema;
            r.pattern = RegexDfa.compile(c.a, pat.string, true) catch return error.InvalidSchema;
        }
        if (obj.get("enum")) |vals| {
            if (vals != .array or vals.array.items.len == 0) return error.InvalidSchema;
            r.literals = .{};
            for (vals.array.items) |item| try addLiteral(c.a, &r.literals.?, item);
        }
        if (obj.get("const")) |item| {
            if (r.literals != null) return error.InvalidSchema;
            r.literals = .{};
            try addLiteral(c.a, &r.literals.?, item);
        }
        if (obj.get("anyOf") orelse obj.get("oneOf")) |options| {
            r.one = obj.contains("oneOf");
            if ((r.one and obj.contains("anyOf")) or options != .array or options.array.items.len == 0 or options.array.items.len > 64) return error.InvalidSchema;
            const branches = try c.a.alloc(*const Rule, options.array.items.len);
            for (options.array.items, branches) |opt, *b| b.* = try c.compile(opt, depth + 1, refs);
            r.branches = branches;
        }
        return r;
    }
    fn parse(a: Allocator, s: []const u8) !*const Rule {
        const value = try std.json.parseFromSliceLeaky(Value, a, s, .{ .parse_numbers = false });
        var compiler: SchemaPda = .{ .root = value, .a = a };
        return compiler.compile(value, 0, 0);
    }
};

const Check = struct {
    rule: *const Rule,
    valid: bool = true,
    parent: u16,
    relation: enum { root, child, ref, branch },
    child: ?*const Rule = null,
    next: u8 = 0,
    keys: u64 = 0,
    literal: u32 = 0,
    pattern: u16 = 0,
    fn allowedKeys(c: *const Check) u64 {
        var mask: u64 = 0;
        for (c.rule.props[c.next..], c.next..) |p, i| {
            mask |= @as(u64, 1) << @intCast(i);
            if (p.required) break;
        }
        return mask;
    }
    fn keyByte(c: *Check, pos: usize, b: u8) void {
        var m = c.keys;
        while (m != 0) : (m &= m - 1) {
            const i = @ctz(m);
            const key = c.rule.props[i].key;
            if (key.len <= pos or key[pos] != b) c.keys &= ~(@as(u64, 1) << @intCast(i));
        }
        if (c.rule.closed and (c.keys & c.allowedKeys()) == 0) c.valid = false;
    }
    fn keyEnd(c: *Check, len: usize) void {
        var m = c.keys;
        while (m != 0) : (m &= m - 1) {
            const i = @ctz(m);
            const p = c.rule.props[i];
            if (p.key.len != len) continue;
            if (c.allowedKeys() & (@as(u64, 1) << @intCast(i)) == 0) c.valid = false;
            c.next = @intCast(i + 1);
            c.child = p.value;
            return;
        }
        if (c.rule.closed) c.valid = false;
        c.child = c.rule.additional orelse &any_rule;
    }
};

const Number = enum {
    minus,
    zero,
    digits,
    dot,
    fraction,
    e,
    sign,
    exponent,
    fn complete(n: Number) bool {
        return n == .zero or n == .digits or n == .fraction or n == .exponent;
    }
    fn step(n: Number, b: u8) ?Number {
        if (std.ascii.isDigit(b)) return switch (n) {
            .minus => if (b == '0') .zero else .digits,
            .zero => null,
            .digits => .digits,
            .dot, .fraction => .fraction,
            .e, .sign, .exponent => .exponent,
        };
        if ((n == .digits or n == .zero) and b == '.') return .dot;
        if ((n == .digits or n == .zero or n == .fraction) and (b == 'e' or b == 'E')) return .e;
        if (n == .e and (b == '-' or b == '+')) return .sign;
        return null;
    }
};
fn space(b: u8) bool {
    return b == ' ' or b == '\t' or b == '\n' or b == '\r';
}

pub const JsonPda = struct {
    const Phase = enum { value, first_item, first_key, key, colon, after, string, escape, hex, low_slash, low_u, word, number, done };
    const Frame = struct { start: u16, kind: JsonType, count: u32 = 0 };
    const Head = struct {
        phase: Phase = .value,
        depth: u8 = 0,
        ws: u8 = 0,
        n: u16 = 0,
        is_key: bool = false,
        utf: Utf8 = .{},
        str_len: u32 = 0,
        hex: u16 = 0,
        digits: u8 = 0,
        surrogate: u16 = 0,
        word: []const u8 = "",
        number: Number = .zero,
    };
    root: *const Rule,
    h: Head = .{},
    frames: [65]Frame = undefined,
    checks: [256]Check = undefined,

    fn copy(s: *JsonPda, from: *const JsonPda) void {
        s.root = from.root;
        s.h = from.h;
        @memcpy(s.frames[0 .. s.h.depth + 1], from.frames[0 .. s.h.depth + 1]);
        @memcpy(s.checks[0..s.h.n], from.checks[0..s.h.n]);
    }
    fn current(s: *JsonPda) []Check {
        return s.checks[s.frames[s.h.depth].start..s.h.n];
    }
    fn add(s: *JsonPda, r: *const Rule, parent: u16, relation: @FieldType(Check, "relation"), kind: JsonType) bool {
        if (s.h.n == s.checks.len) return false;
        const i = s.h.n;
        s.h.n += 1;
        s.checks[i] = .{ .rule = r, .parent = parent, .relation = relation, .valid = r.types & typeBit(kind) != 0 };
        if (r.ref) |ref| if (!s.add(ref, i, .ref, kind)) return false;
        for (r.branches) |branch| if (!s.add(branch, i, .branch, kind)) return false;
        return true;
    }
    /// Reduce the live constraints from children to parents. oneOf is exclusive
    /// only at the end of a value. A shared prefix can match several branches.
    fn viable(s: *JsonPda, finish: bool) bool {
        if (s.h.n == 0) return true;
        if (s.h.n == 1) return s.checks[0].valid;
        var count: [256]u8 = undefined;
        @memset(count[0..s.h.n], 0);
        const start = s.frames[s.h.depth].start;
        var i = s.h.n;
        while (i > 0) {
            i -= 1;
            const c = &s.checks[i];
            if (c.rule.branches.len > 0 and (count[i] == 0 or (finish and i >= start and c.rule.one and count[i] != 1))) c.valid = false;
            switch (c.relation) {
                .root => return c.valid,
                .child, .ref => if (!c.valid) {
                    s.checks[c.parent].valid = false;
                },
                .branch => if (c.valid) {
                    count[c.parent] += 1;
                },
            }
        }
        return false;
    }
    fn begin(s: *JsonPda, kind: JsonType) bool {
        const start = s.h.n;
        if (start == 0) {
            if (!s.add(s.root, 0, .root, kind)) return false;
        } else {
            if (s.h.depth == 64) return false;
            const parent = &s.frames[s.h.depth];
            for (s.current(), parent.start..) |*c, i| {
                if (!c.valid) continue;
                const sub = if (parent.kind == .array) c.rule.items else c.child;
                if (!s.add(sub orelse &any_rule, @intCast(i), .child, kind)) return false;
            }
            s.h.depth += 1;
        }
        s.frames[s.h.depth] = .{ .start = start, .kind = kind };
        if (s.h.depth == 64 and (kind == .array or kind == .object)) return false;
        return s.viable(false);
    }
    fn finishValue(s: *JsonPda) bool {
        for (s.current()) |*c| if (c.rule.literals) |t| {
            if (t.nodes.items[c.literal].phi_accept == null) c.valid = false;
        };
        if (!s.viable(true)) return false;
        s.h.n = s.frames[s.h.depth].start;
        if (s.h.depth == 0) {
            s.h.phase = .done;
            return true;
        }
        s.h.depth -= 1;
        const parent = &s.frames[s.h.depth];
        if (parent.kind == .array) parent.count +|= 1;
        s.h.phase = .after;
        return true;
    }
    fn literalByte(s: *JsonPda, b: u8) bool {
        for (s.checks[0..s.h.n]) |*c| if (c.valid) {
            if (c.rule.literals) |t| {
                c.literal = t.child(c.literal, b) orelse {
                    c.valid = false;
                    continue;
                };
            }
        };
        return s.viable(false);
    }
    fn freeString(s: *JsonPda) bool {
        if (s.h.phase != .string or s.h.utf.left != 0) return false;
        for (s.checks[0..s.h.n]) |c| if (c.rule.literals != null) return false;
        for (s.current()) |c| {
            if (s.h.is_key) {
                if (c.rule.props.len != 0) return false;
            } else if (c.rule.pattern != null or c.rule.max_len != std.math.maxInt(u32) or c.rule.min_len > 0) return false;
        }
        return true;
    }
    fn startString(s: *JsonPda, key: bool) bool {
        s.h.phase = .string;
        s.h.str_len = 0;
        s.h.is_key = key;
        if (key) for (s.current()) |*c| {
            c.keys = @as(u64, std.math.maxInt(u64)) >> @intCast(64 - @max(1, c.rule.props.len));
            if (c.rule.props.len == 0) c.keys = 0;
            if (!c.rule.canAdd(c.next)) c.valid = false;
        };
        return s.viable(false);
    }
    fn decoded(s: *JsonPda, b: u8) bool {
        if (!s.h.utf.take(b)) return false;
        var track = false;
        for (s.current()) |*c| {
            if (!c.valid) continue;
            if (s.h.is_key) {
                if (c.rule.props.len != 0) track = true;
                c.keyByte(s.h.str_len, b);
            } else {
                if (c.rule.max_len != std.math.maxInt(u32) or c.rule.min_len != 0) track = true;
                if (s.h.str_len >= c.rule.max_len) c.valid = false;
                if (c.rule.pattern) |p| if (!p.take(&c.pattern, b)) {
                    c.valid = false;
                };
            }
        }
        if (track and (s.h.is_key or s.h.utf.left == 0)) s.h.str_len +|= 1;
        return s.viable(false);
    }
    // Check an entire viable branch, including its $ref and parent constraints.
    // A permissive wrapper alone cannot authorize an arbitrary Unicode escape.
    fn unicodeEscapeAllowed(s: *JsonPda) bool {
        var probe: JsonPda = undefined;
        probe.copy(s);
        for (probe.current()) |*c| {
            if (!c.valid) continue;
            c.valid = if (s.h.is_key) c.rule.props.len == 0 else c.rule.pattern == null and c.rule.literals == null and s.h.str_len < c.rule.max_len;
        }
        return probe.viable(false);
    }

    fn shortEscape(s: *JsonPda, code: u8) bool {
        const b: u8 = switch (code) {
            '"', '/', '\\' => code,
            'n' => '\n',
            't' => '\t',
            'r' => '\r',
            'f' => 12,
            'b' => 8,
            else => return false,
        };
        if (!s.decoded(b)) return false;
        if (!s.h.is_key) return true;
        // A declared key can escape only a byte of an eligible property.
        for (s.current()) |*c| {
            if (c.valid and c.rule.props.len != 0 and c.keys & c.allowedKeys() == 0) c.valid = false;
        }
        return s.viable(false);
    }

    fn canStartEscape(s: *JsonPda) bool {
        if (s.freeString() or s.unicodeEscapeAllowed()) return true;
        // The backslash may end a BPE piece. Require a legal continuation
        // before consuming it, including the literal trie's raw escape code.
        var probe: JsonPda = undefined;
        for ("\"/\\ntrfb") |code| {
            probe.copy(s);
            if (probe.literalByte(code) and probe.shortEscape(code)) return true;
        }
        return false;
    }

    fn stringByte(s: *JsonPda, b: u8) bool {
        const h = &s.h;
        switch (h.phase) {
            .string => {
                if (h.utf.left != 0) return s.decoded(b);
                if (b < 32) return false;
                if (b == '\\') {
                    if (!s.canStartEscape()) return false;
                    h.phase = .escape;
                    return true;
                }
                if (b != '"') return s.decoded(b);
                for (s.current()) |*c| {
                    if (!c.valid) continue;
                    if (h.is_key) c.keyEnd(h.str_len) else {
                        if (h.str_len < c.rule.min_len) c.valid = false;
                        if (c.rule.pattern) |p| if (!p.states[c.pattern].accept) {
                            c.valid = false;
                        };
                    }
                }
                if (!h.is_key) return s.finishValue();
                h.phase = .colon;
                return s.viable(false);
            },
            .escape, .low_u => {
                if (b == 'u') {
                    if (h.phase == .escape and !s.unicodeEscapeAllowed()) return false;
                    h.phase = .hex;
                    h.hex = 0;
                    h.digits = 0;
                    return true;
                }
                if (h.phase == .low_u) return false;
                h.phase = .string;
                return s.shortEscape(b);
            },
            .low_slash => {
                h.phase = .low_u;
                return b == '\\';
            },
            .hex => {
                h.hex = (h.hex << 4) | (std.fmt.charToDigit(b, 16) catch return false);
                h.digits += 1;
                // Unpaired low surrogates and invalid second halves are
                // impossible as soon as the first two nibbles are known.
                if (h.digits == 1 and h.surrogate != 0 and h.hex != 0xd) return false;
                if (h.digits == 2 and (h.hex >= 0xdc and h.hex <= 0xdf) != (h.surrogate != 0)) return false;
                if (h.digits < 4) return true;
                var cp: u21 = h.hex;
                if (h.surrogate != 0) {
                    if (cp < 0xdc00 or cp > 0xdfff) return false;
                    cp = 0x10000 + (@as(u21, h.surrogate - 0xd800) << 10) + (cp - 0xdc00);
                    h.surrogate = 0;
                } else if (cp >= 0xd800 and cp <= 0xdbff) {
                    h.surrogate = h.hex;
                    h.phase = .low_slash;
                    return true;
                }
                var bytes: [4]u8 = undefined;
                const len = std.unicode.utf8Encode(cp, &bytes) catch return false;
                h.phase = .string;
                for (bytes[0..len]) |c| if (!s.decoded(c)) return false;
                return true;
            },
            else => unreachable,
        }
    }
    fn accepting(s: *JsonPda) bool {
        if (s.h.phase == .done) return true;
        if (s.h.depth != 0 or s.h.phase != .number or !s.h.number.complete()) return false;
        var copy_state: JsonPda = undefined;
        copy_state.copy(s);
        return copy_state.finishValue();
    }
    fn close(s: *JsonPda, b: u8) bool {
        const f = s.frames[s.h.depth];
        if ((f.kind == .object and b != '}') or (f.kind == .array and b != ']')) return false;
        for (s.current()) |*c| {
            if (f.kind == .object and !c.rule.canEndObject(c.next)) c.valid = false;
            if (f.kind == .array and f.count < c.rule.min_items) c.valid = false;
        }
        return s.finishValue();
    }
    fn take(s: *JsonPda, b: u8) bool {
        const h = &s.h;
        switch (h.phase) {
            .string, .escape, .hex, .low_u, .low_slash => return s.literalByte(b) and s.stringByte(b),
            .word => {
                if (b != h.word[0] or !s.literalByte(b)) return false;
                h.word = h.word[1..];
                return h.word.len > 0 or s.finishValue();
            },
            .number => {
                if (h.number.step(b)) |n| {
                    if (n == .dot or n == .e) for (s.current()) |*c| {
                        if (c.rule.types & typeBit(.number) == 0) c.valid = false;
                    };
                    h.number = n;
                    return s.literalByte(b);
                }
                if (!h.number.complete() or !s.finishValue()) return false;
            },
            else => {},
        }
        if (space(b)) {
            // A top-level container also enters .value at depth zero after ':' or ','.
            const at_root = h.depth == 0 and h.phase == .value and h.n == 0;
            const max_ws: u8 = if (h.phase == .done or at_root) 2 else 16;
            if (h.ws >= max_ws) return false;
            h.ws += 1;
            return true;
        }
        h.ws = 0;
        if (h.phase == .first_item and b != ']') {
            for (s.current()) |*c| if (c.rule.max_items == 0) {
                c.valid = false;
            };
            h.phase = .value;
        }
        if (h.phase == .value) {
            const kind: JsonType = switch (b) {
                '{' => .object,
                '[' => .array,
                '"' => .string,
                'n' => .null,
                't', 'f' => .boolean,
                '-', '0'...'9' => .integer,
                else => return false,
            };
            if (!s.begin(kind) or !s.literalByte(b)) return false;
            switch (kind) {
                .object => h.phase = .first_key,
                .array => h.phase = .first_item,
                .string => return s.startString(false),
                .integer => {
                    h.phase = .number;
                    h.number = switch (b) {
                        '-' => .minus,
                        '0' => .zero,
                        else => .digits,
                    };
                },
                else => {
                    h.phase = .word;
                    h.word = switch (b) {
                        'n' => "ull",
                        't' => "rue",
                        else => "alse",
                    };
                },
            }
            return true;
        }
        if (!s.literalByte(b)) return false;
        switch (h.phase) {
            .first_item => return s.close(b),
            .first_key, .key => {
                if (h.phase == .first_key and b == '}') return s.close(b);
                return b == '"' and s.startString(true);
            },
            .colon => {
                h.phase = .value;
                return b == ':';
            },
            .after => {
                if (b != ',') return s.close(b);
                const f = s.frames[h.depth];
                for (s.current()) |*c| {
                    if (f.kind == .array and f.count >= c.rule.max_items) c.valid = false;
                    if (f.kind == .object and !c.rule.canAdd(c.next)) c.valid = false;
                }
                h.phase = if (f.kind == .object) .key else .value;
                return s.viable(false);
            },
            else => return false,
        }
    }
};

fn jsonMatch(rule: *const Rule, text: []const u8) bool {
    var p: JsonPda = .{ .root = rule };
    for (text) |b| if (!p.take(b)) return false;
    return p.accepting();
}
test "JSON nesting, UTF-8, surrogate pairs and numbers" {
    try std.testing.expect(jsonMatch(&object_rule, " \n{\"x\":[true,null,{\"q\":\"é😀\\n\\\"\\\\\\uD83D\\uDE00\"},-1.23e-4]} \t"));
    for ([_][]const u8{ "x{}", "[]", "\x60\x60\x60{}", "{}x", "{\"a\":1,}", "{\"a\":01}", "{\"x\":\"\xed\xa0\x80\"}", "{\"a\":1e}", "{\"b\":[1,]}" }) |bad| try std.testing.expect(!jsonMatch(&object_rule, bad));
}
test "JSON structural whitespace is bounded per run and counted in the mask hash" {
    var p: JsonPda = .{ .root = &object_rule };
    const state: State = .{ .json = &p };
    const initial = state.hash();
    try std.testing.expect(p.take(' ') and p.take(' '));
    try std.testing.expect(!p.take(' '));
    try std.testing.expect(initial != state.hash());
    try std.testing.expect(p.take('{'));
    for (0..16) |_| try std.testing.expect(p.take(' '));
    try std.testing.expect(!p.take(' '));
    try std.testing.expect(p.take('}'));
    try std.testing.expect(p.take(' ') and p.take(' '));
    try std.testing.expect(!p.take(' '));

    const pad: [16]u8 = @splat(' ');
    try std.testing.expect(jsonMatch(&object_rule, "\n\n{\"x\":" ++ pad ++ "\"" ++ pad ++ pad ++ "\"}\r\n"));
    try std.testing.expect(jsonMatch(&any_rule, "[0," ++ pad ++ "1]"));
    try std.testing.expect(!jsonMatch(&any_rule, "[0," ++ pad ++ "\t1]"));
}
test "schema references, ordered required keys, enum, pattern and branch unions" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const schema = try SchemaPda.parse(a,
        \\{"$defs":{"tag":{"type":["string","null"],"pattern":"^[a-z]+$","minLength":1,"maxLength":3}},
        \\ "type":"object","properties":{"a":{"type":"integer"},"t":{"$ref":"#/$defs/tag"},
        \\ "items":{"type":"array","minItems":1,"maxItems":2,"items":{"anyOf":[{"enum":[true,false]},{"const":"ok"}]}}},
        \\ "required":["t","items"],"additionalProperties":false}
    );
    try std.testing.expect(jsonMatch(schema,
        \\{"a":1,"t":"xy","items":[true,"ok"]}
    ));
    try std.testing.expect(jsonMatch(schema,
        \\{"t":null,"items":[false]}
    ));
    for ([_][]const u8{
        \\{"t":"Z","items":[true]}
        ,
        \\{"t":"xy","items":[]}
        ,
        \\{"a":1.5,"t":"xy","items":[true]}
        ,
        \\{"items":[true]}
        ,
        \\{"t":null,"items":[null]}
        ,
        \\{"t":null,"items":[true],"more":1}
    }) |bad| try std.testing.expect(!jsonMatch(schema, bad));
    const one = try SchemaPda.parse(a,
        \\{"oneOf":[{"type":"number"},{"type":"integer"}]}
    );
    try std.testing.expect(!jsonMatch(one, "1"));
    try std.testing.expect(jsonMatch(one, "1.2"));
}

pub const Structure = struct {
    kind: enum { json, json_schema, regex, choice, grammar },
    text: []const u8 = "",
    after: ?u32 = null,
};
pub const Bias = struct { id: u32, value: f32 };
pub const Hook = struct {
    /// Each admission opens independent verifier state in the session arena.
    pub const Factory = struct {
        ctx: *const anyopaque,
        open: *const fn (*const anyopaque, Allocator) Allocator.Error!Hook,
    };

    ctx: *anyopaque,
    apply: *const fn (*anyopaque, usize, []const u32, []f32) anyerror!void,
    commit: *const fn (*anyopaque, u32) anyerror!void,
    deinit: *const fn (*anyopaque) void,
};
pub const LogitControl = struct {
    logit_bias: []const Bias = &.{},
    allowed_token_ids: ?[]const u32 = null,
    choice_weights: ?[]const f64 = null,
    alpha: f64 = 1,
    beta: f64 = 1,
    step_allowed_token_ids: []const []const u32 = &.{},
    step_logit_biases: []const []const Bias = &.{},
    hook: ?Hook.Factory = null,
};

const State = struct {
    json: ?*JsonPda = null,
    utf: Utf8 = .{},
    regex: u16 = 0,
    choice: u32 = 0,
    pos: usize = 0,

    fn copy(s: *State, from: State) void {
        const scratch = s.json;
        s.* = from;
        if (from.json) |p| {
            scratch.?.copy(p);
            s.json = scratch;
        }
    }
    fn hash(s: State) u64 {
        var h = std.hash.Wyhash.init(0);
        if (s.json) |p| {
            std.hash.autoHashStrat(&h, p.h, .Shallow);
            if (p.h.n != 0) {
                for (p.frames[0 .. p.h.depth + 1]) |f| std.hash.autoHash(&h, f);
                for (p.checks[0..p.h.n]) |c| std.hash.autoHash(&h, c);
            }
        } else {
            std.hash.autoHash(&h, s.choice);
            std.hash.autoHash(&h, s.regex);
            std.hash.autoHash(&h, s.utf);
        }
        return h.final();
    }
};
const StateMaskCache = struct {
    keys: [64]?u64 = @splat(null),
    masks: []u64,
    // Only the active automaton is cached. Step and request masks are
    // intersected afterwards, and waiting cursors never consult the cache.
    fn getFor(cache: *StateMaskCache, s: *Session, st: State) []const u64 {
        const key = st.hash();
        const slot = key % cache.keys.len;
        const n = cache.masks.len / cache.keys.len;
        const mask = cache.masks[slot * n ..][0..n];
        if (cache.keys[slot] != key) {
            s.buildMaskFor(st, mask);
            cache.keys[slot] = key;
        }
        return mask;
    }
    fn peek(cache: *const StateMaskCache, st: State) ?[]const u64 {
        const key = st.hash();
        const slot = key % cache.keys.len;
        if (cache.keys[slot] != key) return null;
        const n = cache.masks.len / cache.keys.len;
        return cache.masks[slot * n ..][0..n];
    }
};

fn allowMask(a: Allocator, n: usize, ids: []const u32) ![]u64 {
    const m = try a.alloc(u64, words(n));
    @memset(m, 0);
    for (ids) |id| {
        if (id >= n) return error.InvalidToken;
        set(m, id);
    }
    return m;
}

/// Owned by the request arena. Only immutable automata and control inputs
/// survive a lane requeue. No decode state is shared between admissions.
pub const CompiledControl = struct {
    vocab: *const VocabIndex,
    eos: []const u32,
    cfg: LogitControl,
    after: ?u32 = null,
    choice: ?WeightedChoiceTrie = null,
    regex: ?RegexDfa = null,
    root: ?*const Rule = null,
    allowed: ?[]const u64 = null,
    steps: []const []const u64 = &.{},

    pub fn init(a: Allocator, vocab: *const VocabIndex, eos: []const u32, spec: ?Structure, cfg: LogitControl) !*const CompiledControl {
        const c = try a.create(CompiledControl);
        const n = vocab.tokens.len;
        c.* = .{ .vocab = vocab, .eos = eos, .cfg = cfg };
        if (cfg.choice_weights != null and (spec == null or spec.?.kind != .choice)) return error.InvalidWeights;
        if (cfg.allowed_token_ids) |ids| c.allowed = try allowMask(a, n, ids);
        const steps = try a.alloc([]const u64, cfg.step_allowed_token_ids.len);
        for (steps, cfg.step_allowed_token_ids) |*m, ids| m.* = try allowMask(a, n, ids);
        c.steps = steps;
        if (spec) |g| {
            c.after = g.after;
            switch (g.kind) {
                .grammar => return error.UnsupportedGrammar,
                .choice => c.choice = try WeightedChoiceTrie.compile(a, g.text, cfg.choice_weights, cfg.beta),
                .regex => c.regex = try RegexDfa.compile(a, g.text, false),
                .json => c.root = &object_rule,
                .json_schema => c.root = try SchemaPda.parse(a, g.text),
            }
        }
        return c;
    }
};

/// A movable snapshot. Only asState borrows the inline PDA, for one call.
pub const Cursor = struct {
    waiting_for_after: ?u32 = null,
    has_json: bool = false,
    pda: JsonPda = undefined,
    utf: Utf8 = .{},
    regex: u16 = 0,
    choice: u32 = 0,
    step_index: usize = 0,

    pub fn fromSession(s: *const Session) Cursor {
        var c: Cursor = .{
            .waiting_for_after = s.waiting_for_after,
            .has_json = s.state.json != null,
            .utf = s.state.utf,
            .regex = s.state.regex,
            .choice = s.state.choice,
            .step_index = s.step_index,
        };
        if (s.state.json) |p| c.pda.copy(p);
        return c;
    }

    fn asState(c: *Cursor) State {
        return .{ .json = if (c.has_json) &c.pda else null, .utf = c.utf, .regex = c.regex, .choice = c.choice };
    }
};

/// One mutable cursor per admitted stream, including its traversal scratch,
/// mask cache, hook state and timing samples. No allocations during apply.
pub const Session = struct {
    compiled: *const CompiledControl,
    arena: std.heap.ArenaAllocator,
    waiting_for_after: ?u32,
    state: State = .{},
    scratch: []State = &.{},
    cache: ?StateMaskCache = null,
    hook: ?Hook = null,
    times: []u64 = &.{},
    count: usize = 0,
    step_index: usize = 0,

    pub fn init(gpa: Allocator, c: *const CompiledControl, max_tokens: usize) Allocator.Error!*Session {
        const s = try gpa.create(Session);
        s.* = .{ .compiled = c, .arena = .init(gpa), .waiting_for_after = c.after };
        errdefer s.deinit();
        const a = s.arena.allocator();
        s.times = try a.alloc(u64, max_tokens);
        if (c.root != null or c.choice != null or c.regex != null) {
            const v = c.vocab;
            s.cache = .{ .masks = try a.alloc(u64, 64 * words(v.tokens.len)) };
            s.scratch = try a.alloc(State, @max(v.trie.height, v.exceptions.height) + 1);
            @memset(s.scratch, .{});
            if (c.root) |root| {
                s.state.json = try a.create(JsonPda);
                s.state.json.?.* = .{ .root = root };
                const scratch = try a.alloc(JsonPda, s.scratch.len);
                for (s.scratch, scratch) |*st, *pda| st.json = pda;
            }
        }
        if (c.cfg.hook) |factory| s.hook = try factory.open(factory.ctx, a);
        return s;
    }

    pub fn record(s: *Session, elapsed: u64) void {
        if (s.count < s.times.len) {
            s.times[s.count] = elapsed;
            s.count += 1;
        }
    }
    pub fn stats(s: *Session) MaskStats {
        return MaskStats.summarize(s.times[0..s.count]);
    }
    fn isEos(s: *const Session, id: u32) bool {
        return std.mem.indexOfScalar(u32, s.compiled.eos, id) != null;
    }
    pub fn accepting(s: *const Session) bool {
        return s.acceptingState(s.waiting_for_after, s.state);
    }
    fn acceptingState(s: *const Session, waiting_for_after: ?u32, st: State) bool {
        if (waiting_for_after != null) return false;
        if (st.json) |p| return p.accepting();
        if (s.compiled.choice) |t| return t.nodes.items[st.choice].phi_accept != null;
        if (s.compiled.regex) |d| return st.utf.left == 0 and d.states[st.regex].accept;
        return true;
    }
    fn advance(s: *const Session, st: *State, bytes: []const u8) bool {
        if (st.json) |p| {
            for (bytes) |b| if (!p.take(b)) return false;
        } else if (s.compiled.choice) |t| {
            for (bytes) |b| st.choice = t.child(st.choice, b) orelse return false;
        } else if (s.compiled.regex) |d| {
            for (bytes) |b| if (!st.utf.take(b) or !d.take(&st.regex, b)) return false;
        }
        return true;
    }
    fn buildMaskFor(s: *Session, st: State, m: []u64) void {
        const v = s.compiled.vocab;
        const free = st.json != null and st.json.?.freeString();
        const tree = if (free) v.exceptions else v.trie;
        if (free) @memcpy(m, v.json_str_safe) else @memset(m, 0);
        s.scratch[0].copy(st);
        var i: usize = 0;
        while (i < tree.nodes.len) {
            const node = tree.nodes[i];
            const parent = s.scratch[node.depth];
            const next = &s.scratch[node.depth + 1];
            next.copy(parent);
            const bytes = v.tokens[tree.ids[node.start]][parent.pos..node.end];
            if (!s.advance(next, bytes)) {
                i = node.skip;
                continue;
            }
            next.pos = node.end;
            for (tree.ids[node.start..][0..node.count]) |id| set(m, id);
            i += 1;
        }
        const accept = s.acceptingState(null, st);
        for (s.compiled.eos) |id| if (id < v.tokens.len) {
            if (accept) set(m, id) else clear(m, id);
        };
    }

    fn potentialFor(s: *const Session, st: State, id: u32) f64 {
        const t = s.compiled.choice.?;
        const u = st.choice;
        const phi = t.nodes.items[u].phi_sub;
        if (s.isEos(id)) return t.nodes.items[u].phi_accept.? - phi;
        var dest = st;
        if (!s.advance(&dest, s.compiled.vocab.tokens[id])) return -std.math.inf(f64);
        return t.nodes.items[dest.choice].phi_sub - phi;
    }
    fn bias(row: []f32, list: []const Bias) void {
        for (list) |b| if (b.id < row.len and std.math.isFinite(row[b.id])) {
            row[b.id] += b.value;
        };
    }

    pub fn apply(s: *Session, emitted: []const u32, row: []f32) !void {
        s.step_index = emitted.len;
        return s.applyState(s.state, s.waiting_for_after, emitted.len, emitted, row);
    }

    pub fn applyCursor(s: *Session, c: *Cursor, row: []f32) !void {
        if (s.hook != null) return error.UnsupportedHookSpec;
        return s.applyState(c.asState(), c.waiting_for_after, c.step_index, &.{}, row);
    }

    fn legalWord(s: *const Session, mask: ?[]const u64, step_mask: ?[]const u64, i: usize, len: usize) u64 {
        var legal: u64 = if (mask) |m| m[i] else std.math.maxInt(u64);
        if (s.compiled.allowed) |m| legal &= m[i];
        if (step_mask) |m| legal &= m[i];
        if (len < 64) legal &= (@as(u64, 1) << @intCast(len)) - 1;
        return legal;
    }

    fn applyState(s: *Session, st: State, waiting_for_after: ?u32, step: usize, emitted: []const u32, row: []f32) !void {
        const waiting = waiting_for_after != null;
        const mask = if (!waiting and s.cache != null) s.cache.?.getFor(s, st) else null;
        const step_mask = if (step < s.compiled.steps.len) s.compiled.steps[step] else null;
        const weighted = !waiting and s.compiled.cfg.choice_weights != null;
        if (waiting) for (s.compiled.eos) |id| if (id < row.len) {
            row[id] = -inf;
        };
        const n = @min(s.compiled.vocab.tokens.len, row.len);
        if (n < row.len) @memset(row[n..], -inf);
        var supported = false;
        for (0..words(n)) |i| {
            const first = i * 64;
            const block = row[first..@min(first + 64, n)];
            var legal = s.legalWord(mask, step_mask, i, block.len);
            if (legal == 0) {
                @memset(block, -inf);
                continue;
            }
            if (legal != std.math.maxInt(u64)) {
                var illegal = ~legal;
                while (illegal != 0) : (illegal &= illegal - 1) {
                    const j = @ctz(illegal);
                    if (j >= block.len) break;
                    block[j] = -inf;
                }
            }
            if (supported and s.compiled.cfg.alpha == 1 and !weighted) continue;
            while (legal != 0) : (legal &= legal - 1) {
                const j = @ctz(legal);
                if (!std.math.isFinite(block[j])) continue;
                if (s.compiled.cfg.alpha != 1 or weighted) {
                    const delta = if (weighted) s.potentialFor(st, @intCast(first + j)) else 0;
                    const z = s.compiled.cfg.alpha * @as(f64, block[j]) + delta;
                    if (!std.math.isFinite(z) or @abs(z) > std.math.floatMax(f32)) return error.EmptyLogitSupport;
                    block[j] = @floatCast(z);
                }
                supported = true;
                if (s.compiled.cfg.alpha == 1 and !weighted) break;
            }
        }
        if (!supported) return error.EmptyLogitSupport;
        bias(row, s.compiled.cfg.logit_bias);
        if (step < s.compiled.cfg.step_logit_biases.len) bias(row, s.compiled.cfg.step_logit_biases[step]);
        if (s.hook) |hook| {
            try hook.apply(hook.ctx, step, emitted, row);
            for (row) |v| if (std.math.isFinite(v)) return;
            return error.EmptyLogitSupport;
        }
    }
    /// Validate on a trial state. Copy only live PDA frames and checks, so
    /// neither a partial byte transition nor a failed hook publishes a prefix.
    fn transition(s: *const Session, st: *State, waiting: *?u32, step: usize, id: u32, hook: ?Hook) !void {
        // A budget or guard can replace the sampled id. Never let a forced
        // substitution bypass the request's hard support.
        if (id >= s.compiled.vocab.tokens.len or (s.compiled.allowed != null and !has(s.compiled.allowed.?, id)) or
            (step < s.compiled.steps.len and !has(s.compiled.steps[step], id))) return error.EmptyLogitSupport;
        var pda: JsonPda = undefined;
        var trial: State = .{ .json = &pda };
        var advanced = false;
        if (waiting.* != null) {
            if (s.isEos(id)) return error.EmptyLogitSupport;
        } else if (s.cache != null) {
            if (s.isEos(id)) {
                if (!s.acceptingState(null, st.*)) return error.EmptyLogitSupport;
            } else {
                trial.copy(st.*);
                if (has(s.compiled.vocab.is_special, id) or !s.advance(&trial, s.compiled.vocab.tokens[id])) return error.EmptyLogitSupport;
                advanced = true;
            }
        }
        if (hook) |h| try h.commit(h.ctx, id);
        if (advanced) st.copy(trial);
        if (waiting.* == id) waiting.* = null;
    }

    pub fn commit(s: *Session, id: u32) !void {
        try s.transition(&s.state, &s.waiting_for_after, s.step_index, id, s.hook);
        s.step_index += 1;
    }

    pub fn advanceCursor(s: *const Session, c: *Cursor, id: u32) bool {
        if (s.hook != null) return false;
        var st = c.asState();
        s.transition(&st, &c.waiting_for_after, c.step_index, id, null) catch return false;
        c.choice = st.choice;
        c.regex = st.regex;
        c.utf = st.utf;
        c.step_index += 1;
        return true;
    }

    pub fn deinit(s: *Session) void {
        if (s.hook) |hook| hook.deinit(hook.ctx);
        const gpa = s.arena.child_allocator;
        s.arena.deinit();
        gpa.destroy(s);
    }
};

test "weights telescope across tokenizations, EOS, hard masks, scaling and sparse biases" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const index = try VocabIndex.build(a, &.{ "", "r", "1", "2", "3", "r1", "other" });
    const spec: Structure = .{ .kind = .choice, .text = "[\"r1\",\"r2\",\"r3\",\"r\"]" };
    const cfg: LogitControl = .{ .choice_weights = &.{ 0.5, 1, 0, 0.25 }, .alpha = 2, .beta = 2, .allowed_token_ids = &.{ 0, 1, 2, 4, 5, 6 }, .logit_bias = &.{ .{ .id = 4, .value = 99 }, .{ .id = 5, .value = 1 } }, .step_logit_biases = &.{&.{.{ .id = 5, .value = 2 }}} };
    const s = try Session.init(std.testing.allocator, try CompiledControl.init(a, &index, &.{0}, spec, cfg), 4);
    var row: [7]f32 = @splat(1);
    defer s.deinit();
    try s.apply(&.{}, &row);
    try std.testing.expectEqual(-inf, row[0]);
    try std.testing.expectEqual(-inf, row[6]);
    const full = row[5] - 5;
    const first = row[1] - 2;
    try s.commit(1);
    @memset(&row, 1);
    try s.apply(&.{1}, &row);
    try std.testing.expectApproxEqAbs(full, first + row[2] - 2, 1e-6);
    try std.testing.expectApproxEqAbs(2 + 2 * @log(@as(f32, 0.25)), row[0], 1e-6);
    try std.testing.expectEqual(-inf, row[3]);
    try std.testing.expectEqual(-inf, row[4]);
    const empty = try Session.init(std.testing.allocator, try CompiledControl.init(a, &index, &.{0}, spec, .{ .step_allowed_token_ids = &.{&.{6}} }), 1);
    defer empty.deinit();
    try std.testing.expectError(error.EmptyLogitSupport, empty.apply(&.{}, &row));
}

test "overlapping choices telescope through EOS for every BPE split" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const vocab = [_][]const u8{ "", "r", "1", "r1", "c1", "=2", "1c1", "c1=2", "r1c1=2" };
    const index = try VocabIndex.build(a, &vocab);
    const spec: Structure = .{ .kind = .choice, .text = "[\"r1\",\"r1c1=2\"]" };
    const beta = 1.75;
    for ([_][2]f64{ .{ 0.125, 0.75 }, .{ 0.75, 0.125 } }) |weights| {
        const c = try CompiledControl.init(a, &index, &.{0}, spec, .{ .choice_weights = &weights, .beta = beta });
        const root = beta * @log(@max(weights[0], weights[1]));
        const paths = [_][]const u32{ &.{ 3, 0 }, &.{ 1, 2, 0 }, &.{ 3, 4, 5, 0 }, &.{ 1, 6, 5, 0 }, &.{ 3, 7, 0 }, &.{ 8, 0 } };
        for (paths, 0..) |path, i| {
            const s = try Session.init(std.testing.allocator, c, path.len);
            defer s.deinit();
            var exact: f64 = 0;
            var applied: f64 = 0;
            for (path, 0..) |id, step| {
                var row: [vocab.len]f32 = @splat(0);
                try s.apply(path[0..step], &row);
                exact += s.potentialFor(s.state, id);
                applied += row[id];
                try s.commit(id);
            }
            const expected = beta * @log(weights[@intFromBool(i >= 2)]) - root;
            try std.testing.expectApproxEqAbs(expected, exact, 1e-12);
            try std.testing.expectApproxEqAbs(expected, applied, 1e-6);
        }
    }
}

test "full vocabulary logprob reference and masked ties" {
    const row = try std.testing.allocator.alloc(f32, 129280);
    defer std.testing.allocator.free(row);
    var sum: f64 = 0;
    for (row, 0..) |*v, i| {
        v.* = if (i % 11 == 0) -inf else @as(f32, @floatFromInt(i % 2001)) - 1000;
        sum += @exp(@as(f64, v.*) - 1000);
    }
    const result = try extractLogprob(row, 3, 20);
    try std.testing.expectApproxEqAbs(row[3] - 1000 - @log(sum), result.logprob, 1e-7);
    var mass: f64 = 0;
    for (0..result.top_len) |i| {
        const id = result.top_tokens[i];
        if (i != 0) try std.testing.expect(id > result.top_tokens[i - 1]);
        try std.testing.expectApproxEqAbs(-@log(sum), result.top_logprobs[i], 1e-7);
        mass += @exp(result.top_logprobs[i]);
    }
    try std.testing.expect(mass <= 1 + 1e-12);
    try std.testing.expectError(error.EmptyLogitSupport, extractLogprob(row, 0, 1));
    @memset(row, -inf);
    try std.testing.expectError(error.EmptyLogitSupport, extractLogprob(row, 0, 0));
    row[1] = 1000;
    const only = try extractLogprob(row, 1, 20);
    try std.testing.expectEqual(1, only.top_len);
    try std.testing.expectEqual(0, only.logprob);
}

test "thinking suppresses EOS and starts the JSON PDA at the next token" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const index = try VocabIndex.build(a, &.{ "", "", "x", "\n\n", "{\"a\":\"", "\xf0\x9f", "\x98\x80", "\"}", "a", "{}" });
    const s = try Session.init(std.testing.allocator, try CompiledControl.init(a, &index, &.{0}, .{ .kind = .json, .after = 1 }, .{}), 10);
    defer s.deinit();
    const seq = [_]u32{ 2, 1, 3, 4, 5, 6, 8, 7, 0 };
    for (seq, 0..) |id, i| {
        var row: [10]f32 = @splat(1);
        try s.apply(seq[0..i], &row);
        if (id != 0) try std.testing.expectEqual(-inf, row[0]);
        if (i == 2) try std.testing.expectEqual(-inf, row[2]);
        try std.testing.expectEqual(1, row[id]);
        try s.commit(id);
    }
}

test "ReleaseFast mask p99 at V=129280" {
    if (@import("builtin").mode != .fast) return;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tokens = try a.alloc([]const u8, 129280);
    const bytes = try a.alloc([7]u8, tokens.len);
    for (tokens, bytes, 0..) |*t, *b, i| {
        if (i < 256) {
            b[0] = @intCast(i);
            t.* = b[0..1];
            continue;
        }
        // Unique pieces with shared prefixes, a leading space on half, and
        // punctuation, quotes, and escapes mixed into the vocabulary.
        b[0] = if (i % 2 == 0) ' ' else 'a' + @as(u8, @intCast(i % 26));
        b[1] = switch (i % 293) {
            0 => '"',
            1 => '\\',
            2 => '{',
            3 => ']',
            else => 'a' + @as(u8, @intCast(i % 23)),
        };
        var x = i;
        for (b[2..]) |*v| {
            v.* = @intCast('a' + x % 26);
            x /= 26;
        }
        t.* = b;
    }
    tokens[0] = "";
    const index = try VocabIndex.build(a, tokens);
    const row = try a.alloc(f32, tokens.len);
    var choices: [36][]const u8 = undefined;
    var weights: [36]f64 = undefined;
    for (&choices, &weights, 0..) |*s, *w, i| {
        s.* = try std.fmt.allocPrint(a, "r{d}c{d}=1", .{ i / 6 + 1, i % 6 + 1 });
        w.* = 1 / @as(f64, @floatFromInt(i % 6 + 1));
    }
    const cases = [_]Structure{
        .{ .kind = .json },
        .{ .kind = .json_schema, .text =
        \\{"type":"object","properties":{"a":{"type":"string"},"b":{"type":"array","items":{"type":"integer"}}},"required":["a","b"],"additionalProperties":false}
        },
        .{ .kind = .regex, .text = "r[1-6]c[1-6]=[1-6]" },
        .{ .kind = .choice, .text = try std.json.Stringify.valueAlloc(a, choices, .{}) },
    };
    const object = "{\"a\":\"hello\",\"b\":[1,2]}";
    for (cases, [_][]const u8{ object, object, "r1c3=4", "r1c3=1" }) |spec, path| {
        const times = try a.alloc(u64, 100 * (path.len + 1));
        const cfg: LogitControl = if (spec.kind == .choice) .{ .choice_weights = &weights } else .{};
        for (0..100) |run| {
            var request = std.heap.ArenaAllocator.init(std.heap.page_allocator);
            defer request.deinit();
            const s = try Session.init(std.testing.allocator, try CompiledControl.init(request.allocator(), &index, &.{0}, spec, cfg), path.len + 1);
            defer s.deinit();
            var ids: [64]u32 = undefined;
            for (0..path.len + 1) |i| {
                @memset(row, 1);
                const start = std.Io.Timestamp.now(std.testing.io, .awake).nanoseconds;
                try s.apply(ids[0..i], row);
                std.mem.doNotOptimizeAway(row.ptr);
                times[run * (path.len + 1) + i] = @intCast(std.Io.Timestamp.now(std.testing.io, .awake).nanoseconds - start);
                ids[i] = if (i < path.len) path[i] else 0;
                try std.testing.expect(std.math.isFinite(row[ids[i]]));
                try s.commit(ids[i]);
            }
        }
        const st = MaskStats.summarize(times);
        std.debug.print("\n{s} n={d} mask ms p50={d:.4} p95={d:.4} p99={d:.4} max={d:.4}\n", .{ @tagName(spec.kind), st.count, st.p50, st.p95, st.p99, st.max });
        try std.testing.expect(st.p99 < 0.5);
    }
}

test "constrained supports are replayable on cold misses and cache hits" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tokens = [_][]const u8{ "", "x", "y", "xx", "xy", "x!", "x", "!", "\xc3", "\xa9" };
    const index = try VocabIndex.build(a, &tokens);
    const s = try Session.init(std.testing.allocator, try CompiledControl.init(a, &index, &.{0}, .{ .kind = .regex, .text = "(?:x|y)+!" }, .{}), 8);
    defer s.deinit();
    for ([_]u32{ 3, 4, 1, 7, 0 }, 0..) |token, i| {
        var row: [tokens.len]f32 = @splat(1);
        try s.apply(&.{}, &row);
        if (i == 0) {
            try std.testing.expectEqual(-inf, row[0]);
            try std.testing.expectEqual(-inf, row[7]);
            try std.testing.expectEqual(1, row[5]);
            try std.testing.expectEqual(1, row[6]);
        }
        try std.testing.expectEqual(1, row[token]);
        try std.testing.expectEqual(-inf, row[8]);
        try s.commit(token);
    }
    const split = try Session.init(std.testing.allocator, try CompiledControl.init(a, &index, &.{0}, .{ .kind = .regex, .text = "." }, .{}), 4);
    var row: [tokens.len]f32 = @splat(1);
    defer split.deinit();
    try split.apply(&.{}, &row);
    try std.testing.expect(row[8] == 1 and row[9] == -inf and row[3] == -inf);
    try split.commit(8);
    @memset(&row, 1);
    try split.apply(&.{8}, &row);
    try std.testing.expect(row[9] == 1 and row[1] == -inf and row[0] == -inf);
    try split.commit(9);
    try std.testing.expect(split.accepting());
}

test "JSON escape masks reject the live schema key dead-end before the backslash" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tokens = [_][]const u8{
        "",        "{", "\"", "problem", "answer", "verified", ":",  ",",      "}",     " ",
        "\\u",     "0", "0",  "8",       "true",   "false",    "\\", "\\u008", "verif", "ied",
        "\\u0069",
    };
    const index = try VocabIndex.build(a, &tokens);
    try std.testing.expect(!has(index.json_str_safe, 10) and !has(index.json_str_safe, 16));
    const schema =
        \\{"type":"object","properties":{"problem":{"type":"string"},"answer":{"type":"integer"},"verified":{"type":"boolean"}},"required":["problem","answer","verified"],"additionalProperties":false}
    ;
    const ctrl = try CompiledControl.init(a, &index, &.{0}, .{ .kind = .json_schema, .text = schema }, .{});
    const s = try Session.init(std.testing.allocator, ctrl, 32);
    defer s.deinit();
    const path = [_]u32{ 1, 2, 3, 2, 6, 2, 2, 7, 2, 4, 2, 6, 13, 7, 2, 18, 19, 2, 6, 14, 8, 0 };
    for (path, 0..) |id, i| {
        var row: [tokens.len]f32 = @splat(0);
        try s.apply(path[0..i], &row);
        if (id == 3 or id == 4 or id == 18 or id == 19) {
            for ([_]usize{ 10, 16, 17, 20 }) |bad| try std.testing.expectEqual(-inf, row[bad]);
            if (id == 18) try std.testing.expectEqual(0, row[5]);
        }
        try std.testing.expectEqual(0, row[id]);
        try s.commit(id);
    }
    try std.testing.expect(s.accepting());
}

test "JSON escape masks respect string patterns and maxLength across token boundaries" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tokens = [_][]const u8{ "", "\"", "a", "\\", "\\u", "\\n", "u", "n", "\\t", "a\\", "\\u0061" };
    const index = try VocabIndex.build(a, &tokens);
    const schemas = [_][]const u8{
        \\{"type":"string","pattern":"^[a-z0-9_]+$"}
        ,
        \\{"type":"string","pattern":"^[a-z\\n]+$"}
        ,
        \\{"type":"string","maxLength":1}
        ,
        \\{"$defs":{"word":{"pattern":"^[a-z]+$"}},"$ref":"#/$defs/word","type":"string"}
    };
    for (schemas, 0..) |schema, mode| {
        const c = try CompiledControl.init(a, &index, &.{0}, .{ .kind = .json_schema, .text = schema }, .{});
        const s = try Session.init(std.testing.allocator, c, 8);
        defer s.deinit();
        try s.commit(1);
        var row: [tokens.len]f32 = @splat(0);
        try s.apply(&.{1}, &row);
        if (mode == 2) {
            try std.testing.expectEqual(0, row[4]);
            try std.testing.expectEqual(-inf, row[9]);
        }
        try s.commit(2);
        @memset(&row, 0);
        try s.apply(&.{ 1, 2 }, &row);
        try std.testing.expectEqual(-inf, row[4]);
        try std.testing.expectEqual(-inf, row[10]);
        try std.testing.expectEqual(-inf, row[8]);
        if (mode == 1) {
            try std.testing.expectEqual(0, row[3]);
            try std.testing.expectEqual(0, row[5]);
            try s.commit(3);
            @memset(&row, 0);
            try s.apply(&.{ 1, 2, 3 }, &row);
            try std.testing.expectEqual(-inf, row[6]);
            try std.testing.expectEqual(0, row[7]);
            try s.commit(7);
        } else try std.testing.expectEqual(-inf, row[3]);
        try s.commit(1);
        try std.testing.expect(s.accepting());
    }
}

test "JSON escapes remain legal in free strings and matching schema keys" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const free = try SchemaPda.parse(a,
        \\{"type":"string"}
    );
    const escaped =
        \\"\u0069\"\\\n\t\r\f\b\/\uD83D\uDE00"
    ;
    try std.testing.expect(jsonMatch(free, escaped));
    try std.testing.expect(jsonMatch(&object_rule, "{\"\\u0069\":" ++ escaped ++ "}"));
    for ([_][]const u8{ "\"\\uDC", "\"\\uD83D\\u0", "\"\\uD83D\\uDB" }) |bad| {
        var p: JsonPda = .{ .root = free };
        for (bad[0 .. bad.len - 1]) |b| try std.testing.expect(p.take(b));
        try std.testing.expect(!p.take(bad[bad.len - 1]));
    }
    const mixed = try SchemaPda.parse(a,
        \\{"anyOf":[{"type":"string","pattern":"^[a-z]+$"},{"type":"string","maxLength":1}]}
    );
    try std.testing.expect(jsonMatch(mixed, "\"\\u0069\""));
    try std.testing.expect(!jsonMatch(mixed, "\"a\\u0069\""));
    const key = try SchemaPda.parse(a,
        \\{"type":"object","properties":{"q\"\\\n/":{"const":"\n"}},"additionalProperties":false}
    );
    try std.testing.expect(jsonMatch(key,
        \\{"q\"\\\n\/":"\n"}
    ));
}

test "schema escaped strings, typed additional properties, references and malformed bounds" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const r = try SchemaPda.parse(a,
        \\{"definitions":{"code":{"type":"string","pattern":"^é.$","minLength":2,"maxLength":2}},"type":"object","properties":{"a":{"$ref":"#/definitions/code"}},"additionalProperties":{"type":"boolean"}}
    );
    try std.testing.expect(jsonMatch(r,
        \\{"a":"é😀","b":true}
    ));
    try std.testing.expect(!jsonMatch(r,
        \\{"a":"\u00e9\uD83D\uDE00","b":true}
    ));
    try std.testing.expect(!jsonMatch(r,
        \\{"a":"éa","b":123}
    ));
    try std.testing.expect(!jsonMatch(r,
        \\{"a":"éa","a":"éb"}
    ));
    for ([_][]const u8{
        "{\"type\":[\"string\",null]}",                                        "{\"maxLength\":257}", "{\"minItems\":2,\"maxItems\":1}",
        "{\"pattern\":\"[\"}",                                                 "{\"oneOf\":[]}",      "{\"$ref\":\"#/$defs/missing\"}",
        "{\"$defs\":{\"x\":{\"$ref\":\"#/$defs/x\"}},\"$ref\":\"#/$defs/x\"}",
    }) |bad| try std.testing.expectError(error.InvalidSchema, SchemaPda.parse(a, bad));
}

test "speculative JSON cursor rolls back invalid tokens and activates immediately after thinking" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tokens = [_][]const u8{
        "", "", "think", "{", "\"key\": \"", "\"kex", "x\\q", "\xf0\x9fX", "\xf0\x9f", "\x98\x80", "\\\"\\n\"}", "}",
    };
    const v = try VocabIndex.build(a, &tokens);
    const schema =
        \\{"type":"object","properties":{"key":{"type":"string"}},"required":["key"],"additionalProperties":false}
    ;
    const ctrl = try CompiledControl.init(a, &v, &.{0}, .{ .kind = .json_schema, .text = schema, .after = 1 }, .{});
    const s = try Session.init(t.allocator, ctrl, 16);
    defer s.deinit();
    const initial = s.state.hash();
    var c = Cursor.fromSession(s);
    var row: [tokens.len]f32 = @splat(1);
    try s.applyCursor(&c, &row);
    try t.expect(row[0] == -inf and row[2] == 1);
    try t.expect(!s.advanceCursor(&c, 0));
    try t.expect(s.advanceCursor(&c, 2) and s.advanceCursor(&c, 1));
    @memset(&row, 1);
    try s.applyCursor(&c, &row);
    try t.expect(row[2] == -inf and row[3] == 1 and row[0] == -inf);
    try t.expect(s.advanceCursor(&c, 3));
    const key_state = c.asState().hash();
    try t.expect(!s.advanceCursor(&c, 5) and !s.advanceCursor(&c, 11));
    try t.expectEqual(key_state, c.asState().hash());
    try t.expectEqual(3, c.step_index);
    var moved = c;
    try t.expect(s.advanceCursor(&moved, 4));
    try t.expectEqual(key_state, c.asState().hash());
    const string_state = moved.asState().hash();
    for ([_]u32{ 6, 7, 9, 0, tokens.len }) |bad| {
        try t.expect(!s.advanceCursor(&moved, bad));
        try t.expectEqual(4, moved.step_index);
        try t.expectEqual(string_state, moved.asState().hash());
    }
    for ([_]u32{ 8, 9, 10, 0 }) |id| {
        @memset(&row, 1);
        try s.applyCursor(&moved, &row);
        try t.expectEqual(1, row[id]);
        try t.expect(s.advanceCursor(&moved, id));
    }
    try t.expectEqual(initial, s.state.hash());
    try t.expectEqual(1, s.waiting_for_after.?);
    try t.expectEqual(0, s.step_index);
    for ([_]u32{ 2, 1, 3, 4 }) |id| try s.commit(id);
    try t.expectError(error.EmptyLogitSupport, s.commit(7));
    try t.expectEqual(string_state, s.state.hash());
    try t.expectEqual(4, s.step_index);
    try s.commit(10);
    try t.expect(s.accepting());
}

test "speculative weighted choices telescope and commit checks successive steps without apply" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const v = try VocabIndex.build(a, &.{ "", "a", "b", "c", "ab", "d" });
    const ctrl = try CompiledControl.init(a, &v, &.{0}, .{ .kind = .choice, .text = "[\"ab\",\"ac\",\"d\"]" }, .{
        .choice_weights = &.{ 0.125, 0.5, 1 },
        .alpha = 2,
        .beta = 1.75,
        .step_allowed_token_ids = &.{ &.{ 1, 4 }, &.{2}, &.{0} },
        .step_logit_biases = &.{ &.{.{ .id = 1, .value = 1 }}, &.{.{ .id = 2, .value = 3 }} },
    });
    const s = try Session.init(t.allocator, ctrl, 4);
    defer s.deinit();
    var c = Cursor.fromSession(s);
    var row: [6]f32 = @splat(1);
    try s.applyCursor(&c, &row);
    const full = row[4] - 2;
    const prefix = row[1] - 3;
    try t.expectApproxEqAbs(1.75 * @log(@as(f32, 0.125)), full, 1e-6);
    try t.expect(s.advanceCursor(&c, 1));
    try t.expect(!s.advanceCursor(&c, 3));
    @memset(&row, 1);
    try s.applyCursor(&c, &row);
    try t.expectApproxEqAbs(full, prefix + (row[2] - 5), 1e-6);
    try t.expectEqual(-inf, row[3]);
    try t.expect(s.advanceCursor(&c, 2) and s.advanceCursor(&c, 0));
    try t.expectEqual(0, s.state.choice);
    try t.expectEqual(0, s.step_index);
    try s.commit(1);
    try t.expectError(error.EmptyLogitSupport, s.commit(3));
    try t.expectEqual(1, s.step_index);
    try s.commit(2);
    try s.commit(0);
    try t.expectEqual(3, s.step_index);
    try t.expect(s.accepting());
}
