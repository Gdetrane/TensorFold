//! TensorFold's tokenizer for Hugging Face tokenizer.json files: encode equals tokenizers' encode(text, add_special_tokens=False).
const std = @import("std");
const unicode = @import("unicode.zig");
const steps = @import("steps.zig");
const models = @import("model.zig");
const Allocator = std.mem.Allocator;

pub const Kind = models.Kind;
pub const Error = models.Error || std.json.ParseError(std.json.Scanner) || error{UnsupportedAddedToken};

pub const AddedToken = struct {
    id: u32,
    content: []const u8,
    special: bool = false,
    lstrip: bool = false,
    rstrip: bool = false,
    normalized: bool = false,
};

/// Dense id-to-token table; entries put after loading stay owned by the caller.
pub const IdTable = struct {
    allocator: Allocator,
    tokens: std.ArrayList(?[]const u8) = .empty,

    pub fn put(t: *IdTable, id: u32, token: []const u8) Allocator.Error!void {
        if (id >= t.tokens.items.len) try t.tokens.appendNTimes(t.allocator, null, id + 1 - t.tokens.items.len);
        t.tokens.items[id] = token;
    }

    pub fn get(t: *const IdTable, id: u32) ?[]const u8 {
        return if (id < t.tokens.items.len) t.tokens.items[id] else null;
    }

    pub fn deinit(t: *IdTable) void {
        t.tokens.deinit(t.allocator);
    }
};

/// Byte trie over added-token contents for leftmost-longest matching, like tokenizers' Aho-Corasick split.
const Trie = struct {
    first: [256]u32 = @splat(0),
    edges: std.AutoHashMapUnmanaged(u64, u32) = .empty,
    ends: std.ArrayList(?u32) = .empty,

    const Match = struct { start: usize, end: usize, token: u32 };

    fn insert(t: *Trie, a: Allocator, s: []const u8, token: u32) Allocator.Error!void {
        if (s.len == 0) return;
        if (t.ends.items.len == 0) try t.ends.append(a, null);
        var node: u32 = 0;
        for (s, 0..) |b, i| {
            const slot = if (i == 0) &t.first[b] else (try t.edges.getOrPutValue(a, @as(u64, node) << 8 | b, 0)).value_ptr;
            if (slot.* == 0) {
                try t.ends.append(a, null);
                slot.* = @intCast(t.ends.items.len - 1);
            }
            node = slot.*;
        }
        if (t.ends.items[node] == null) t.ends.items[node] = token;
    }

    fn next(t: *const Trie, s: []const u8, from: usize) ?Match {
        if (t.ends.items.len == 0) return null;
        for (from..s.len) |i| {
            var node = t.first[s[i]];
            if (node == 0) continue;
            var best: ?Match = null;
            var j = i + 1;
            while (true) {
                if (t.ends.items[node]) |token| best = .{ .start = i, .end = j, .token = token };
                if (j == s.len) break;
                node = t.edges.get(@as(u64, node) << 8 | s[j]) orelse break;
                j += 1;
            }
            if (best) |b| return b;
        }
        return null;
    }
};

const Segment = struct { start: usize, end: usize, id: ?u32 };

// Per-encode open addressing. The key must outlive the step arenas,
// which reset after each piece. Store output offsets across ids growth.
const WordCache = struct {
    const Entry = struct {
        word: [64]u8 = undefined,
        len: u8 = 0,
        start: usize = undefined,
        count: usize = undefined,
    };
    entries: []Entry = &.{},

    fn init(a: Allocator, size: usize) !WordCache {
        if (size < 64) return .{};
        const cap = std.math.ceilPowerOfTwoAssert(usize, @min(2048, size / 8));
        const entries = try a.alloc(Entry, cap);
        for (entries) |*e| e.len = 0;
        return .{ .entries = entries };
    }

    fn probe(cache: WordCache, word: []const u8) ?*Entry {
        if (cache.entries.len == 0 or word.len == 0 or word.len > 64) return null;
        const mask = cache.entries.len - 1;
        const start: usize = @intCast(std.hash.Wyhash.hash(0, word) & mask);
        for (0..4) |i| {
            const e = &cache.entries[(start + i) & mask];
            if (e.len == 0 or std.mem.eql(u8, e.word[0..e.len], word)) return e;
        }
        // All four entries are occupied. Mark the replacement as a miss.
        cache.entries[start].len = 0;
        return &cache.entries[start];
    }
};

/// A pre-tokenizer's steps run depth first: step d's parts of one piece in arena d, reset before the next piece, and
/// the model's scratch for one part in the last arena, reset for each part. Every step maps a piece to its own parts
/// alone, in order (PreTokenizer.apply's loop), so the parts and their order are those of the steps over every piece
/// at once; only the scratch is one piece's a step. `n` is 0 when the steps do not fit (nested deeper than max_steps).
const Walk = struct {
    backing: Allocator,
    fast: bool = false,
    raw_bytes: bool = false,
    cache: WordCache = .{},
    steps: [max_steps]*const steps.PreTokenizer = undefined,
    n: usize = 0,
    arenas: [max_steps + 1]?std.heap.ArenaAllocator = @splat(null),

    const max_steps = 16;

    fn deinit(w: *Walk) void {
        for (&w.arenas) |*x| if (x.*) |*ar| ar.deinit();
    }

    /// The steps of `p`, its Sequences flattened; none when they are more than max_steps.
    fn flatten(w: *Walk, p: *const steps.PreTokenizer) void {
        if (!w.add(p)) w.n = 0;
    }

    fn add(w: *Walk, p: *const steps.PreTokenizer) bool {
        if (p.* == .sequence) {
            for (p.sequence) |*step| if (!w.add(step)) return false;
            return true;
        }
        if (w.n == max_steps) return false;
        w.steps[w.n] = p;
        w.n += 1;
        return true;
    }

    /// `piece` through steps d.. and the model, its ids appended to `ids` (grown in `ids_a`).
    fn run(w: *Walk, t: *const Tokenizer, d: usize, piece: steps.Piece, ids: *std.ArrayList(u32), ids_a: Allocator) Error!void {
        if (d == w.n) return w.word(t, piece.text, ids, ids_a);
        const step = w.steps[d];
        if (w.fast) {
            if (step.isolatedAscii(piece.text)) |iter| {
                var it = iter;
                var first = piece.first;
                while (it.next()) |text| {
                    try w.run(t, d + 1, .{ .text = text, .first = first }, ids, ids_a);
                    first = false;
                }
                return;
            }
            if (w.raw_bytes and d + 1 == w.n) {
                const b = step.byte_level;
                if (!b.add_prefix_space and b.regex == null) return w.word(t, piece.text, ids, ids_a);
                var cx = w.context(d, ids_a);
                const input = try step.byteInput(&cx, piece);
                const re = b.regex orelse return w.word(t, input.text, ids, ids_a);
                if (re.isolatedAscii(input.text)) |iter| {
                    var it = iter;
                    while (it.next()) |text| try w.word(t, text, ids, ids_a);
                    return;
                }
                var words: std.ArrayList(steps.Piece) = .empty;
                try step.bytePieces(&cx, &words, input);
                for (words.items) |x| try w.word(t, x.text, ids, ids_a);
                return;
            }
        }
        var cx = w.context(d, ids_a);
        var parts: std.ArrayList(steps.Piece) = .empty;
        try parts.append(cx.a, piece);
        try step.apply(&cx, &parts);
        for (parts.items) |x| try w.run(t, d + 1, x, ids, ids_a);
    }

    fn word(w: *Walk, t: *const Tokenizer, text: []const u8, ids: *std.ArrayList(u32), ids_a: Allocator) Error!void {
        const entry = w.cache.probe(text);
        if (entry) |e| {
            if (e.len != 0) {
                try ids.ensureUnusedCapacity(ids_a, e.count);
                ids.appendSliceAssumeCapacity(ids.items[e.start..][0..e.count]);
                return;
            }
        }
        const start = ids.items.len;
        var cx = w.context(w.n, ids_a);
        if (w.raw_bytes) {
            try t.model.byteBpe(&cx, text, ids);
        } else try t.model.tokenize(&cx, &t.vocab, text, ids);
        if (entry) |e| {
            e.len = @intCast(text.len);
            @memcpy(e.word[0..e.len], text);
            e.start = start;
            e.count = ids.items.len - start;
        }
    }

    fn context(w: *Walk, d: usize, ids_a: Allocator) steps.Context {
        if (w.arenas[d] == null) w.arenas[d] = .init(w.backing);
        const ar = &w.arenas[d].?;
        _ = ar.reset(.retain_capacity);
        return .{ .a = ar.allocator(), .matcher = .{ .a = ar.allocator() }, .out = ids_a };
    }
};

pub const Tokenizer = struct {
    allocator: Allocator,
    arena: ?*std.heap.ArenaAllocator = null,
    /// Token to id for the model vocabulary and every added token.
    vocab: std.StringHashMap(u32),
    id_to_token: IdTable,
    unk_id: ?u32 = null,
    added: []const AddedToken = &.{},
    flagged_specials: []const AddedToken = &.{},
    model: models.Model,
    normalizer: ?steps.Normalizer = null,
    pre_tokenizer: ?steps.PreTokenizer = null,
    decoder: ?steps.Decoder = null,
    raw: Trie = .{},
    normalized: Trie = .{},
    specials: std.StringHashMapUnmanaged(void) = .empty,

    pub fn deinit(t: *Tokenizer) void {
        t.vocab.deinit();
        t.id_to_token.deinit();
        if (t.arena) |arena| {
            arena.deinit();
            t.allocator.destroy(arena);
        }
        t.* = undefined;
    }

    /// Id of a token written out whole, such as a chat template's special token.
    pub fn specialTokenId(t: *const Tokenizer, text: []const u8) ?u32 {
        return t.vocab.get(text);
    }

    /// A mark (U+FDD0, a Unicode noncharacter) that `maskAdded` writes inside an added token's spelling: no added-token
    /// match crosses it, and `encode` drops it before the model's own split, so the spelling reads as the text it is.
    pub const plain_mark = "\u{fdd0}";

    /// `s` with `plain_mark` after the first character of every added token written in it (either trie), so a client's
    /// text cannot become a control token; null when it holds none (then `s` encodes as before, byte for byte).
    pub fn maskAdded(t: *const Tokenizer, a: Allocator, s: []const u8) Allocator.Error!?[]u8 {
        return t.maskAddedExcept(a, s, &.{});
    }

    /// Like `maskAdded`, leaving added tokens whose exact spelling is in `keep` unmasked so they still encode as
    /// special tokens (e.g. DeepSeek-V4.1-1214 grounding markers in assistant turns).
    pub fn maskAddedExcept(t: *const Tokenizer, a: Allocator, s: []const u8, keep: []const []const u8) Allocator.Error!?[]u8 {
        var marks: std.ArrayList(usize) = .empty;
        defer marks.deinit(a);
        for ([_]*const Trie{ &t.raw, &t.normalized }) |trie| {
            var at: usize = 0;
            while (trie.next(s, at)) |hit| {
                const piece = s[hit.start..hit.end];
                var skip = false;
                for (keep) |allowed| if (std.mem.eql(u8, piece, allowed)) {
                    skip = true;
                    break;
                };
                if (!skip) {
                    const first = hit.start + unicode.decodeAt(s, hit.start).len;
                    if (first < hit.end) try marks.append(a, first); // a one-character token has no inside to mark
                }
                at = hit.end;
            }
        }
        if (marks.items.len == 0) return null;
        std.mem.sort(usize, marks.items, {}, std.sort.asc(usize));
        var out: std.ArrayList(u8) = .empty;
        var done: usize = 0;
        for (marks.items, 0..) |m, i| {
            if (i > 0 and m == marks.items[i - 1]) continue; // both tries named the same spelling
            try out.appendSlice(a, s[done..m]);
            try out.appendSlice(a, plain_mark);
            done = m;
        }
        try out.appendSlice(a, s[done..]);
        return try out.toOwnedSlice(a);
    }

    /// Token ids for `text`, without post-processor tokens; invalid UTF-8 reads as U+FFFD. Caller frees with `a`.
    /// The call's scratch comes from the page allocator, never from `a`, and is given back when it returns: with an
    /// arena `a` (a server request's) the scratch of a long prompt would stay with the request (~160 bytes a text
    /// byte, over a GiB for a prompt of a million tokens). Pre-tokenization walks depth first (Walk), so it holds the
    /// parts of one piece a step at a time; the ids are those of `apply` over every piece at once.
    pub fn encode(t: *const Tokenizer, a: Allocator, text: []const u8) Error![]u32 {
        return t.encodeWith(a, text, .{});
    }

    /// How encode works: where its scratch comes from, and whether pre-tokenization walks depth first (tests compare
    /// the two walks and count the scratch).
    pub const EncodeOptions = struct { scratch: Allocator = std.heap.page_allocator, depth_first: bool = true, fast: ?bool = null };

    fn fastEnabled() bool {
        if (!@import("builtin").link_libc) return false;
        const flag = std.c.getenv("TF_DS_TOK_FAST") orelse return false;
        return std.mem.eql(u8, std.mem.span(flag), "1");
    }

    pub fn encodeWith(t: *const Tokenizer, a: Allocator, text: []const u8, o: EncodeOptions) Error![]u32 {
        var arena = std.heap.ArenaAllocator.init(o.scratch);
        defer arena.deinit();
        var ctx = steps.Context{ .a = arena.allocator(), .matcher = .{ .a = arena.allocator() } };
        var walk: Walk = .{ .backing = o.scratch };
        defer walk.deinit();
        if (t.pre_tokenizer) |*p| if (o.depth_first) walk.flatten(p);
        walk.fast = o.fast orelse fastEnabled();
        if (walk.fast and t.model.kind == .bpe) {
            walk.cache = try WordCache.init(ctx.a, text.len);
            walk.raw_bytes = walk.n > 0 and walk.steps[walk.n - 1].* == .byte_level and t.model.byte_lut != null;
        }
        var valid = text;
        if (!std.unicode.utf8ValidateSlice(text)) {
            var fixed: std.ArrayList(u8) = .empty;
            try unicode.appendLossy(&fixed, ctx.a, text);
            valid = fixed.items;
        }
        var ids: std.ArrayList(u32) = .empty;
        for (try t.splitAdded(&ctx, &t.raw, valid)) |seg| {
            if (seg.id) |id| try ids.append(ctx.a, id) else if (seg.end > seg.start) try t.encodeText(&ctx, &walk, valid[seg.start..seg.end], seg.start == 0, &ids);
        }
        return a.dupe(u32, ids.items);
    }

    fn encodeText(t: *const Tokenizer, ctx: *steps.Context, walk: *Walk, text: []const u8, first: bool, ids: *std.ArrayList(u32)) Error!void {
        var zero: usize = if (first) unicode.decodeAt(text, 0).len else 0;
        const normalized = if (t.normalizer) |*n| try n.apply(ctx, text, &zero) else text;
        for (try t.splitAdded(ctx, &t.normalized, normalized)) |seg| {
            if (seg.id) |id| {
                try ids.append(ctx.a, id);
                continue;
            }
            if (seg.end == seg.start) continue;
            var plain = normalized[seg.start..seg.end];
            if (std.mem.indexOf(u8, plain, plain_mark) != null) plain = try std.mem.replaceOwned(u8, ctx.a, plain, plain_mark, "");
            if (plain.len == 0) continue;
            const piece: steps.Piece = .{ .text = plain, .first = seg.start < zero };
            if (t.pre_tokenizer != null and walk.n == 0) {
                // every piece at once (a pre-tokenizer nested past Walk's steps, or depth_first off)
                var pieces: std.ArrayList(steps.Piece) = .empty;
                try pieces.append(ctx.a, piece);
                try t.pre_tokenizer.?.apply(ctx, &pieces);
                for (pieces.items) |x| try t.model.tokenize(ctx, &t.vocab, x.text, ids);
                continue;
            }
            try walk.run(t, 0, piece, ids, ctx.a);
        }
    }

    /// Added-token split with tokenizers' lstrip and rstrip rules.
    fn splitAdded(t: *const Tokenizer, ctx: *steps.Context, trie: *const Trie, s: []const u8) Error![]const Segment {
        var out: std.ArrayList(Segment) = .empty;
        var done: usize = 0;
        var at: usize = 0;
        while (trie.next(s, at)) |hit| {
            at = hit.end;
            const token = t.added[hit.token];
            var start = hit.start;
            var stop = hit.end;
            if (token.lstrip) {
                var k = start;
                while (k > done) {
                    var c = k - 1;
                    while (s[c] & 0xC0 == 0x80) c -= 1;
                    if (!unicode.isSpace(unicode.decodeAt(s, c).cp)) break;
                    k = c;
                }
                start = k;
            }
            if (token.rstrip) while (stop < s.len) {
                const d = unicode.decodeAt(s, stop);
                if (!unicode.isSpace(d.cp)) break;
                stop += d.len;
            };
            if (start > done) try out.append(ctx.a, .{ .start = done, .end = start, .id = null });
            try out.append(ctx.a, .{ .start = start, .end = stop, .id = token.id });
            done = stop;
        }
        if (done < s.len) try out.append(ctx.a, .{ .start = done, .end = s.len, .id = null });
        return out.items;
    }

    /// Text for `ids` through the decoder chain; unknown ids are skipped. Caller frees with `a`.
    pub fn decode(t: *const Tokenizer, a: Allocator, ids: []const u32, skip_special_tokens: bool) Error![]u8 {
        var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator); // (scratch never kept in `a`: see encode)
        defer arena.deinit();
        var ctx = steps.Context{ .a = arena.allocator(), .matcher = .{ .a = arena.allocator() } };
        var tokens = try std.ArrayList([]const u8).initCapacity(ctx.a, ids.len);
        for (ids) |id| {
            const token = t.id_to_token.get(id) orelse continue;
            if (skip_special_tokens and t.specials.contains(token)) continue;
            tokens.appendAssumeCapacity(token);
        }
        if (t.decoder) |*d| return d.decode(a, &ctx, tokens.items);
        return std.mem.join(a, " ", tokens.items);
    }
};

/// Loads `path/tokenizer.json`, or `path` itself when it names a .json file.
pub fn loadTokenizer(io: std.Io, a: Allocator, path: []const u8) !Tokenizer {
    const file = if (std.mem.endsWith(u8, path, ".json")) try a.dupe(u8, path) else try std.fmt.allocPrint(a, "{s}/tokenizer.json", .{path});
    defer a.free(file);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, file, a, .limited(1 << 30));
    defer a.free(bytes);
    return parse(a, bytes);
}

pub fn parse(a: Allocator, json: []const u8) Error!Tokenizer {
    const arena = try a.create(std.heap.ArenaAllocator);
    arena.* = .init(a);
    var t = Tokenizer{ .allocator = a, .arena = arena, .vocab = .init(a), .id_to_token = .{ .allocator = a }, .model = .empty(.bpe) };
    errdefer t.deinit();
    const keep = arena.allocator();
    var scratch_arena = std.heap.ArenaAllocator.init(a);
    defer scratch_arena.deinit();
    const scratch = scratch_arena.allocator();
    var scanner = std.json.Scanner.initCompleteInput(scratch, json);
    const options = std.json.ParseOptions{ .max_value_len = json.len, .allocate = .alloc_always };
    var added: std.json.Value = .null;
    var have_model = false;
    if (try scanner.next() != .object_begin) return error.InvalidTokenizer;
    while (true) {
        const key = switch (try scanner.nextAlloc(scratch, .alloc_if_needed)) {
            .object_end => break,
            .string => |s| s,
            .allocated_string => |s| s,
            else => return error.InvalidTokenizer,
        };
        if (std.mem.eql(u8, key, "model")) {
            t.model = try models.load(keep, scratch, &scanner, &t.vocab, &t.id_to_token);
            have_model = true;
        } else if (std.mem.eql(u8, key, "added_tokens")) {
            added = try std.json.innerParse(std.json.Value, scratch, &scanner, options);
        } else if (std.mem.eql(u8, key, "normalizer")) {
            const v = try std.json.innerParse(std.json.Value, keep, &scanner, options);
            if (v != .null) t.normalizer = try steps.Normalizer.parse(keep, v);
        } else if (std.mem.eql(u8, key, "pre_tokenizer")) {
            const v = try std.json.innerParse(std.json.Value, keep, &scanner, options);
            if (v != .null) t.pre_tokenizer = try steps.PreTokenizer.parse(keep, v);
        } else if (std.mem.eql(u8, key, "decoder")) {
            const v = try std.json.innerParse(std.json.Value, keep, &scanner, options);
            if (v != .null) t.decoder = try steps.Decoder.parse(keep, v);
        } else try scanner.skipValue();
    }
    if (!have_model) return error.InvalidTokenizer;
    // Metaspace's "first" scheme needs original offsets, tracked here through Prepend, Replace and Strip only.
    if (t.pre_tokenizer) |*p| if (p.firstScheme() == .nested or (p.firstScheme() == .leading and t.normalizer != null and t.normalizer.?.hasForms()))
        return error.UnsupportedPreTokenizer;
    try addTokens(&t, keep, scratch, added);
    t.unk_id = if (t.model.unk_token) |u| t.model.id(&t.vocab, u) else null;
    return t;
}

/// Registers added tokens the way tokenizers' AddedVocabulary does: vocabulary ids first, then new ids past the model.
fn addTokens(t: *Tokenizer, keep: Allocator, scratch: Allocator, list: std.json.Value) Error!void {
    if (list == .null) return;
    if (list != .array) return error.InvalidTokenizer;
    const items = list.array.items;
    var ids = std.StringHashMap(u32).init(scratch);
    var max: ?u32 = null;
    for (items) |item| {
        const content = steps.string(item, "content") orelse return error.InvalidTokenizer;
        // tokenizers' single_word uses Unicode \w (Alphabetic, from PropList), which these tables do not carry.
        if (steps.flag(item, "single_word", false)) return error.UnsupportedAddedToken;
        if (content.len == 0) continue;
        if (steps.flag(item, "special", false)) try t.specials.put(keep, try keep.dupe(u8, content), {});
        if (ids.contains(content)) continue;
        const id = t.model.id(&t.vocab, content) orelse if (max) |m| (if (m >= t.model.size or t.model.size == 0) m + 1 else t.model.size) else t.model.size;
        max = @max(max orelse id, id);
        try ids.put(content, id);
    }
    var tokens: std.ArrayList(AddedToken) = .empty;
    var seen = std.StringHashMap(void).init(scratch);
    // tokenizers lists special tokens before the others; a content's first special entry sets its flags.
    for ([_]bool{ true, false }) |special_pass| for (items) |item| {
        const content = steps.string(item, "content").?;
        const special = steps.flag(item, "special", false);
        if (content.len == 0 or special != special_pass or seen.contains(content)) continue;
        if (!special and t.specials.contains(content)) continue;
        try seen.put(content, {});
        try tokens.append(keep, .{
            .id = ids.get(content).?,
            .content = try keep.dupe(u8, content),
            .special = special,
            .lstrip = steps.flag(item, "lstrip", false),
            .rstrip = steps.flag(item, "rstrip", false),
            .normalized = steps.flag(item, "normalized", !special),
        });
    };
    t.added = tokens.items;
    var specials: usize = 0;
    while (specials < tokens.items.len and tokens.items[specials].special) specials += 1;
    t.flagged_specials = tokens.items[0..specials];
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var ctx = steps.Context{ .a = arena.allocator(), .matcher = .{ .a = arena.allocator() } };
    for (tokens.items, 0..) |token, index| {
        if (t.model.id(&t.vocab, token.content) == null) {
            try t.vocab.put(token.content, token.id);
            try t.model.added_only.put(keep, token.content, {});
        }
        var zero: usize = 0;
        const text = if (token.normalized and t.normalizer != null) try keep.dupe(u8, try t.normalizer.?.apply(&ctx, token.content, &zero)) else token.content;
        // tokenizers matches and decodes a normalized added token by its normalized content.
        try t.id_to_token.put(token.id, text);
        try (if (token.normalized) &t.normalized else &t.raw).insert(keep, text, @intCast(index));
    }
}

test "byte-level BPE with merges, added tokens and decode" {
    const json =
        \\{"added_tokens":[{"id":7,"content":"<|end|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],
        \\ "normalizer":{"type":"NFC"},
        \\ "pre_tokenizer":{"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":" ?\\S+|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}]},
        \\ "decoder":{"type":"ByteLevel"},
        \\ "model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"ignore_merges":false,
        \\  "vocab":{"a":0,"b":1,"Ġ":2,"ab":3,"Ġa":4,"Ġab":5,"c":6},"merges":[["Ġ","a"],"a b","Ġa b"]}}
    ;
    const a = std.testing.allocator;
    var t = try parse(a, json);
    defer t.deinit();
    const ids = try t.encode(a, "ab ab<|end|>c");
    defer a.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 3, 5, 7, 6 }, ids);
    const text = try t.decode(a, ids, false);
    defer a.free(text);
    try std.testing.expectEqualStrings("ab ab<|end|>c", text);
    const skipped = try t.decode(a, ids, true);
    defer a.free(skipped);
    try std.testing.expectEqualStrings("ab abc", skipped);
    try std.testing.expectEqual(@as(?u32, 7), t.specialTokenId("<|end|>"));
    try std.testing.expectEqual(@as(usize, 1), t.flagged_specials.len);
}

test "a masked spelling of an added token encodes as its text; text without one is untouched" {
    const json =
        \\{"added_tokens":[{"id":4,"content":"<x>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":false}],
        \\ "normalizer":{"type":"NFC"},
        \\ "pre_tokenizer":{"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":" ?\\S+|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}]},
        \\ "decoder":{"type":"ByteLevel"},
        \\ "model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"ignore_merges":false,
        \\  "vocab":{"a":0,"<":1,"x":2,">":3},"merges":[]}}
    ;
    const a = std.testing.allocator;
    var t = try parse(a, json);
    defer t.deinit();
    const real = try t.encode(a, "a<x>a");
    defer a.free(real);
    try std.testing.expectEqualSlices(u32, &.{ 0, 4, 0 }, real);
    const masked = (try t.maskAdded(a, "a<x>a<x>")).?;
    defer a.free(masked);
    try std.testing.expectEqualStrings("a<" ++ Tokenizer.plain_mark ++ "x>a<" ++ Tokenizer.plain_mark ++ "x>", masked);
    const plain = try t.encode(a, masked);
    defer a.free(plain);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2, 3, 0, 1, 2, 3 }, plain);
    try std.testing.expectEqual(@as(?[]u8, null), try t.maskAdded(a, "a<>x a"));
}

test "maskAddedExcept preserves allowlisted grounding tokens while still masking other control tokens" {
    const json =
        \\{"added_tokens":[
        \\  {"id":5,"content":"<x>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
        \\  {"id":6,"content":"<g>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}
        \\ ],
        \\ "normalizer":{"type":"NFC"},
        \\ "pre_tokenizer":{"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":" ?\\S+|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}]},
        \\ "decoder":{"type":"ByteLevel"},
        \\ "model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"ignore_merges":false,
        \\  "vocab":{"a":0,"<":1,"x":2,">":3,"g":4},"merges":[]}}
    ;
    const a = std.testing.allocator;
    var t = try parse(a, json);
    defer t.deinit();
    const keep = [_][]const u8{"<g>"};
    // Only allowlisted tokens -> untouched (null, zero copy).
    try std.testing.expectEqual(@as(?[]u8, null), try t.maskAddedExcept(a, "a<g>a", &keep));
    // Mixed allowlisted + control token -> <g> stays special (id 6), <x> becomes plain BPE (1, 2, 3).
    const masked = (try t.maskAddedExcept(a, "<g>a<x>", &keep)).?;
    defer a.free(masked);
    try std.testing.expectEqualStrings("<g>a<" ++ Tokenizer.plain_mark ++ "x>", masked);
    const ids = try t.encode(a, masked);
    defer a.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 6, 0, 1, 2, 3 }, ids);
    // Without allowlist, both <g> and <x> are masked into their plain characters.
    const both = (try t.maskAdded(a, "<g>a<x>")).?;
    defer a.free(both);
    const both_ids = try t.encode(a, both);
    defer a.free(both_ids);
    try std.testing.expectEqualSlices(u32, &.{ 1, 4, 3, 0, 1, 2, 3 }, both_ids);
}

test "sentencepiece-style BPE with byte fallback" {
    const json =
        \\{"added_tokens":[],"normalizer":{"type":"Replace","pattern":{"String":" "},"content":"▁"},
        \\ "pre_tokenizer":{"type":"Split","pattern":{"String":" "},"behavior":"MergedWithPrevious","invert":false},
        \\ "decoder":{"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"▁"},"content":" "},{"type":"ByteFallback"},{"type":"Fuse"}]},
        \\ "model":{"type":"BPE","unk_token":"<unk>","fuse_unk":true,"byte_fallback":true,
        \\  "vocab":{"<unk>":0,"<0xC3>":1,"<0xA9>":2,"h":3,"i":4,"▁":5,"hi":6,"▁h":7},"merges":["h i","▁ h"]}}
    ;
    const a = std.testing.allocator;
    var t = try parse(a, json);
    defer t.deinit();
    const ids = try t.encode(a, "hi h\u{E9}");
    defer a.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 6, 7, 1, 2 }, ids);
    const text = try t.decode(a, ids, false);
    defer a.free(text);
    try std.testing.expectEqualStrings("hi h\u{E9}", text);
    try std.testing.expectEqual(@as(?u32, 0), t.unk_id);
}

test "without a decoder, decode joins known ids' tokens with spaces" {
    const a = std.testing.allocator;
    var t = Tokenizer{ .allocator = a, .vocab = .init(a), .id_to_token = .{ .allocator = a }, .model = .empty(.wordpiece) };
    defer t.deinit();
    try t.vocab.put("t1", 1);
    try t.id_to_token.put(1, "t1");
    try t.id_to_token.put(4, "t4");
    const text = try t.decode(a, &.{ 1, 4, 9 }, false);
    defer a.free(text);
    try std.testing.expectEqualStrings("t1 t4", text);
    try std.testing.expectEqual(@as(?u32, null), t.unk_id);
}

/// Counts what an allocator holds now and at most (the tests' measure of encode's scratch).
const Counting = struct {
    child: Allocator,
    live: usize = 0,
    peak: usize = 0,

    fn allocator(c: *Counting) Allocator {
        return .{ .ptr = c, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }
    fn note(c: *Counting, add: usize, sub: usize) void {
        c.live = c.live + add - sub;
        c.peak = @max(c.peak, c.live);
    }
    fn alloc(ctx: *anyopaque, len: usize, al: std.mem.Alignment, ra: usize) ?[*]u8 {
        const c: *Counting = @ptrCast(@alignCast(ctx));
        const p = c.child.rawAlloc(len, al, ra) orelse return null;
        c.note(len, 0);
        return p;
    }
    fn resize(ctx: *anyopaque, m: []u8, al: std.mem.Alignment, n: usize, ra: usize) bool {
        const c: *Counting = @ptrCast(@alignCast(ctx));
        if (!c.child.rawResize(m, al, n, ra)) return false;
        c.note(n, m.len);
        return true;
    }
    fn remap(ctx: *anyopaque, m: []u8, al: std.mem.Alignment, n: usize, ra: usize) ?[*]u8 {
        const c: *Counting = @ptrCast(@alignCast(ctx));
        const p = c.child.rawRemap(m, al, n, ra) orelse return null;
        c.note(n, m.len);
        return p;
    }
    fn free(ctx: *anyopaque, m: []u8, al: std.mem.Alignment, ra: usize) void {
        const c: *Counting = @ptrCast(@alignCast(ctx));
        c.child.rawFree(m, al, ra);
        c.note(0, m.len);
    }
};

/// A byte-level BPE tokenizer with DeepSeek-V3/V4's pre-tokenizer (digits, CJK runs, the word regex, ByteLevel), every
/// byte in the vocabulary and merges that join each of `words` (with and without its leading space) left to right.
fn deepseekLike(a: Allocator, words: []const []const u8) !Tokenizer {
    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();
    const w = &out.writer;
    try w.writeAll(
        \\{"added_tokens":[{"id":0,"content":"<｜User｜>","special":true,"lstrip":false,"rstrip":false,"normalized":false,"single_word":false}],
        \\ "normalizer":null,
        \\ "pre_tokenizer":{"type":"Sequence","pretokenizers":[
        \\  {"type":"Split","pattern":{"Regex":"\\p{N}{1,3}"},"behavior":"Isolated","invert":false},
        \\  {"type":"Split","pattern":{"Regex":"[一-龥぀-ゟ゠-ヿ]+"},"behavior":"Isolated","invert":false},
        \\  {"type":"Split","pattern":{"Regex":"[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},
        \\  {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]},
        \\ "decoder":{"type":"ByteLevel"},
        \\ "model":{"type":"BPE","dropout":null,"unk_token":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"vocab":{
    );
    var vocab: std.StringArrayHashMapUnmanaged(void) = .empty;
    defer vocab.deinit(a);
    var merges: std.ArrayList([2][]const u8) = .empty;
    defer merges.deinit(a);
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    for (0..256) |b| {
        var buf: [4]u8 = undefined;
        const n = try std.unicode.utf8Encode(steps.byte_chars[b], &buf);
        try vocab.put(a, try aa.dupe(u8, buf[0..n]), {});
    }
    for (words) |word| for ([_][]const u8{ "", " " }) |lead| {
        const raw = try std.mem.concat(aa, u8, &.{ lead, word });
        var cur: []const u8 = "";
        for (raw) |b| {
            var buf: [4]u8 = undefined;
            const sym = try aa.dupe(u8, buf[0..try std.unicode.utf8Encode(steps.byte_chars[b], &buf)]);
            if (cur.len == 0) {
                cur = sym;
                continue;
            }
            const next = try std.mem.concat(aa, u8, &.{ cur, sym });
            if (!vocab.contains(next)) {
                try vocab.put(a, next, {});
                try merges.append(a, .{ cur, sym });
            }
            cur = next;
        }
    };
    for (vocab.keys(), 1..) |k, id| {
        if (id > 1) try w.writeAll(",");
        try w.print("{f}:{d}", .{ std.json.fmt(k, .{}), id });
    }
    try w.writeAll("},\"merges\":[");
    for (merges.items, 0..) |m, i| {
        if (i > 0) try w.writeAll(",");
        try w.print("[{f},{f}]", .{ std.json.fmt(m[0], .{}), std.json.fmt(m[1], .{}) });
    }
    try w.writeAll("]}}");
    return parse(a, out.written());
}

/// A long prompt's text: sentences of `words`, numbers, CJK runs, tabs and blank lines, an added token now and then.
fn longText(a: Allocator, words: []const []const u8, bytes: usize) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    var rng = std.Random.DefaultPrng.init(17);
    const r = rng.random();
    while (out.items.len < bytes) {
        const n = 4 + r.uintLessThan(usize, 14);
        for (0..n) |i| {
            if (i > 0) try out.append(a, ' ');
            try out.appendSlice(a, words[r.uintLessThan(usize, words.len)]);
        }
        switch (r.uintLessThan(u8, 10)) {
            0 => try out.print(a, " {d}", .{r.uintLessThan(u32, 1_000_000)}),
            1 => try out.appendSlice(a, " 日本語のテキスト、"),
            2 => try out.appendSlice(a, "\t(x+y)=z;"),
            3 => try out.appendSlice(a, "<｜User｜>"),
            else => {},
        }
        try out.appendSlice(a, if (r.uintLessThan(u8, 6) == 0) ".\n\n" else ". ");
    }
    return out.toOwnedSlice(a);
}

const test_words = [_][]const u8{ "the", "model", "reads", "a", "long", "prompt", "of", "many", "tokens", "and", "keeps", "its", "state", "while", "another", "conversation", "resumes", "from", "memory", "There", "Each", "stream", "decodes" };

test "encode's ids are the breadth-first walk's, and it keeps no scratch in the caller's arena" {
    const gpa = std.testing.allocator;
    var t = try deepseekLike(gpa, &test_words);
    defer t.deinit();
    const text = try longText(gpa, &test_words, 256 << 10);
    defer gpa.free(text);
    // the same ids either walk (and on a few short texts with edge cases)
    for ([_][]const u8{ text, "", " ", "\n\n\n", "<｜User｜>", "12345 6789", "a  b\t\tc \n d", "\xff\xfe broken", "日本語abc123" }) |s| {
        const deep = try t.encodeWith(gpa, s, .{});
        defer gpa.free(deep);
        const wide = try t.encodeWith(gpa, s, .{ .depth_first = false });
        defer gpa.free(wide);
        try std.testing.expectEqualSlices(u32, wide, deep);
        const back = try t.decode(gpa, deep, false);
        defer gpa.free(back);
        if (std.unicode.utf8ValidateSlice(s)) try std.testing.expectEqualStrings(s, back);
    }
    // a request arena keeps only the ids: the scratch was the page allocator's
    var held: Counting = .{ .child = gpa };
    {
        var request = std.heap.ArenaAllocator.init(held.allocator());
        defer request.deinit();
        const ids = try t.encode(request.allocator(), text);
        try std.testing.expect(ids.len > text.len / 8);
        try std.testing.expect(held.peak <= 2 * ids.len * 4 + (64 << 10)); // (an arena's buffer for the one dupe)
    }
    // the scratch itself, counted: depth first it is a few bytes a text byte (breadth first: ~100)
    var deep: Counting = .{ .child = gpa };
    gpa.free(try t.encodeWith(gpa, text, .{ .scratch = deep.allocator() }));
    var wide: Counting = .{ .child = gpa };
    gpa.free(try t.encodeWith(gpa, text, .{ .scratch = wide.allocator(), .depth_first = false }));
    std.debug.print("scratch for {d} text bytes: depth first {d} B, breadth first {d} B\n", .{ text.len, deep.peak, wide.peak });
    try std.testing.expectEqual(@as(usize, 0), deep.live);
    try std.testing.expect(deep.peak * 4 < wide.peak);
    try std.testing.expect(deep.peak < 40 * text.len);
}

fn compareEncode(t: *const Tokenizer, text: []const u8) !void {
    const a = std.testing.allocator;
    const slow = try t.encodeWith(a, text, .{ .fast = false });
    defer a.free(slow);
    const fast = try t.encodeWith(a, text, .{ .fast = true });
    defer a.free(fast);
    try std.testing.expectEqualSlices(u32, slow, fast);
}

test "fast DeepSeek and GPT-2 BPE match on cache churn, merge boundaries and mixed text" {
    const a = std.testing.allocator;
    var t = try deepseekLike(a, &.{ "the", "a", "aaaa", "another", "abc", "ab", "bab", "bb", "01", "xyz", "😀", "中文", "\r\n", "  ", "!!", "abcdefghijklmnopqrstuvwxyz" });
    defer t.deinit();
    try std.testing.expect(t.model.byte_lut != null);
    for (t.pre_tokenizer.?.sequence[0..3]) |*step| try std.testing.expect(step.isolatedAscii("123") != null);
    const gpt = try @import("regex.zig").Regex.compile(t.arena.?.allocator(), @import("regex.zig").gpt2_pattern);
    var rng = std.Random.DefaultPrng.init(1214);
    const r = rng.random();
    var buf: [384]u8 = undefined;
    for ([_]bool{ false, true }) |gpt2| {
        if (gpt2) t.pre_tokenizer = .{ .byte_level = .{ .add_prefix_space = true, .regex = gpt } };
        for ([_][]const u8{ "", "const the = a + 01;\r\n// comment", "{\"the\": \"a\\n\", \"abc\":12345}", "we'll try another, it's THE!", "中文😀e\u{301} <｜User｜> abc", "  \t\r\n   \n!!\r\r\n", "\xff\xee broken\x00" }) |text| try compareEncode(&t, text);
        @memset(&buf, 'a');
        for (1..130) |len| try compareEncode(&t, buf[0..len]);
        const alphabet = "aaabbc the another xyz01234!!  \t\n\r.,*{}()";
        for (0..1024) |i| {
            const text = buf[0..r.uintLessThan(usize, buf.len + 1)];
            for (text) |*b| b.* = if (i % 5 == 0) r.int(u8) else alphabet[r.uintLessThan(usize, alphabet.len)];
            try compareEncode(&t, text);
        }
    }
}

test "four parallel encodes share only the immutable tokenizer" {
    if (@import("builtin").single_threaded) return;
    const a = std.testing.allocator;
    var t = try deepseekLike(a, &test_words);
    defer t.deinit();
    const text = try longText(a, &test_words, 16384);
    defer a.free(text);
    const want = try t.encodeWith(a, text, .{ .fast = false });
    defer a.free(want);
    const Worker = struct {
        fn run(tok: *const Tokenizer, input: []const u8, ids: []const u32, ok: *bool) void {
            const local = std.heap.page_allocator;
            const got = tok.encodeWith(local, input, .{ .fast = true }) catch return;
            defer local.free(got);
            ok.* = std.mem.eql(u32, got, ids);
        }
    };
    var results: [4]bool = @splat(false);
    var threads: [4]std.Thread = undefined;
    var started: usize = 0;
    {
        defer for (threads[0..started]) |thread| thread.join();
        for (&threads, &results) |*thread, *ok| {
            thread.* = try std.Thread.spawn(.{}, Worker.run, .{ &t, text, want, ok });
            started += 1;
        }
    }
    for (results) |ok| try std.testing.expect(ok);
}

test "W1-F benchmark DeepSeek 128K encoded tokens" {
    if (@import("builtin").mode != .fast) return;
    const a = std.testing.allocator;
    var t = try deepseekLike(a, &.{ "another", "tokens", "prompt", "stream" });
    defer t.deinit();
    const line = "another.tokens.prompt.stream\n";
    const text = try a.alloc(u8, 16384 * line.len);
    defer a.free(text);
    for (0..16384) |i| @memcpy(text[i * line.len ..][0..line.len], line);
    const want = try t.encodeWith(a, text, .{ .fast = false });
    defer a.free(want);
    try std.testing.expectEqual(128 * 1024, want.len);
    for ([_]bool{ false, true }) |fast| {
        var ns: i96 = 0;
        for (0..3) |_| {
            const start = std.Io.Clock.awake.now(std.testing.io);
            const ids = try t.encodeWith(a, text, .{ .fast = fast });
            defer a.free(ids);
            ns += start.durationTo(std.Io.Clock.awake.now(std.testing.io)).nanoseconds;
            try std.testing.expectEqualSlices(u32, want, ids);
        }
        std.debug.print("BPE {d} bytes {d} tokens fast={} {d} ns\n", .{ text.len, want.len, fast, @divTrunc(ns, 3) });
    }
}
