//! Thinking policies over generated token positions. No prompt, RNG, clock or batch state.
const std = @import("std");

pub const Fire = enum { none, budget, stall, hesitation };

pub const Reserve = struct {
    min_tokens: u32 = 512,
    frac_bps: u32 = 1000,
    min_max_tokens: u32 = 1024,

    /// One-based last position of the think block, including its end marker.
    pub fn deadline(r: Reserve, max_tokens: u32) ?u32 {
        if (max_tokens < 2 or max_tokens < r.min_max_tokens) return null;
        const scaled = (@as(u64, max_tokens) * r.frac_bps + 9999) / 10000;
        const room = @min(max_tokens - 1, @max(r.min_tokens, scaled));
        return max_tokens - @as(u32, @intCast(room));
    }
};

pub const Stall = struct {
    min_think_tokens: u32 = 4096,
    window: u16 = 512,
    thresh_pct: u8 = 80,

    pub const min_window = 16;
    pub const max_window = 2048;
    const gram = 4;

    /// Read the committed prefix plus a tentative verified suffix. Check on a fixed
    /// position grid so rejected drafts and batch boundaries cannot move a decision.
    pub fn firesAt(cfg: Stall, head: []const u32, tail: []const u32, n: usize) bool {
        const w: usize = cfg.window;
        if (w < min_window or w > max_window or n < cfg.min_think_tokens or n < 2 * w or n % (w / 4) != 0) return false;
        return cfg.repeated(head, tail, n);
    }

    /// Count four-grams in the last W tokens already seen in the preceding
    /// W tokens or earlier in this window. Exclude grams straddling the join.
    /// Slots store exact offsets + 1, so even a hash collision cannot raise H.
    noinline fn repeated(cfg: Stall, head: []const u32, tail: []const u32, n: usize) bool {
        const w: usize = cfg.window;
        const start = n - 2 * w;
        var joined: [2 * max_window]u32 = undefined;
        const tokens = blk: {
            if (n <= head.len) break :blk head[start..n];
            if (start >= head.len) break :blk tail[start - head.len .. n - head.len];
            const left = head[start..];
            @memcpy(joined[0..left.len], left);
            @memcpy(joined[left.len .. 2 * w], tail[0 .. n - head.len]);
            break :blk joined[0 .. 2 * w];
        };
        var storage: [4 * max_window]u16 = undefined;
        const slots = storage[0 .. 4 * w];
        @memset(slots, 0);
        const count = w - gram + 1;
        var repeats: usize = 0;
        for ([_]usize{ 0, w }) |base| {
            for (base..base + count) |i| {
                const key = tokens[i..][0..gram];
                var slot = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(key)) % slots.len;
                while (slots[slot] != 0) : (slot = (slot + 1) % slots.len) {
                    const old = slots[slot] - 1;
                    if (std.mem.eql(u32, key, tokens[old..][0..gram])) {
                        if (base != 0) repeats += 1;
                        break;
                    }
                } else slots[slot] = @intCast(i + 1);
            }
        }
        return repeats * 100 >= count * cfg.thresh_pct;
    }
};

/// Count cue endings in the trailing window after a warmup. Tokenize these
/// once per server. Bare words also cover punctuation and line-boundary
/// variants with a separate preceding token (for example, "\n\nWait,").
pub const Hesitation = struct {
    min_think: u32 = 6144,
    window: u16 = 8192,
    count: u8 = 33,
    cues: []const []const u32 = &.{},

    pub const max_count = 128;
    pub const phrases = [_][]const u8{
        "Wait",         " Wait",         "wait",         " wait",
        "double check", " double check", "double-check", " double-check",
        "let me check", " let me check", "Let me check", " Let me check",
        "Hold on",      " Hold on",      "hold on",      " hold on",
        "Actually",     " Actually",     "Hmm",          " Hmm",
    };

    /// No match may cross the warmup boundary. Multiple spellings ending
    /// on the same token are one event, even with a non-injective tokenizer.
    pub fn matches(cfg: Hesitation, head: []const u32, tail: []const u32, n: usize) bool {
        if (n <= cfg.min_think) return false;
        const last = at(head, tail, n - 1);
        for (cfg.cues) |cue| {
            if (cue.len == 0 or cue.len > n - cfg.min_think or cue[cue.len - 1] != last) continue;
            for (cue[0 .. cue.len - 1], n - cue.len..) |id, i| {
                if (at(head, tail, i) != id) break;
            } else return true;
        }
        return false;
    }

    fn at(head: []const u32, tail: []const u32, pos: usize) u32 {
        return if (pos < head.len) head[pos] else tail[pos - head.len];
    }

    /// One-based positions of the last COUNT hits. A preflight copies this
    /// small ring, so even a rejected draft cannot advance the live cursor.
    pub const Detector = struct {
        cfg: Hesitation,
        ends: [max_count]u32 = @splat(0),
        next: u8 = 0,

        pub fn observe(d: *Detector, head: []const u32, tail: []const u32, n: usize) bool {
            if (!d.cfg.matches(head, tail, n)) return false;
            d.ends[d.next] = @intCast(n);
            d.next = if (d.next + 1 == d.cfg.count) 0 else d.next + 1;
            const oldest = d.ends[d.next];
            return oldest != 0 and n - oldest < d.cfg.window;
        }
    };
};
