//! Thinking policies over generated token positions. No prompt, RNG, clock or batch state.
const std = @import("std");

pub const Fire = enum { none, budget, stall };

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
