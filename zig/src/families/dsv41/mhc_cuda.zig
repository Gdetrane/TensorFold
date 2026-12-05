//! Optional TP2 mHC images. With TF_DS_MHC_PF=1, set TF_DS_MHC_PF_V2=1
//! or TF_DS_MHC_PF_V3=1 and select the corresponding TF_DS_MHC_PF_FATBIN.
//! The v3 image also contains v2 for short chunks and unposted sites.
const std = @import("std");
const cuda = @import("cuda");
const Config = @import("config.zig").Config;

pub const Args = extern struct {
    x: u64,
    xout: u64,
    g: u64, // null for an unposted site, otherwise packed fp32 [2, rows, 5120]
    fn_w: u64,
    scale: u64,
    base: u64,
    pre: u64,
    nw: u64,
    out: u64,
    opre: u64,
    post: u64,
    comb: u64,
    part: u64,
    tap: u64,
    cnt: u64,
    rows: i32,
    ts: i32,
    iters: i32,
    defer_coef: i32,
    eps: f32,
    hc_eps: f32,

    pub fn init(c: *const Config, buffers: anytype, rows: usize, x: u64, xout: u64, g: ?u64, params: [3]u64, pre: u64, nw: u64, opre: u64, tap: u64, ts: usize) Args {
        return .{
            .x = x,
            .xout = xout,
            .g = g orelse 0,
            .fn_w = params[0],
            .scale = params[1],
            .base = params[2],
            .pre = pre,
            .nw = nw,
            .out = buffers.x,
            .opre = opre,
            .post = buffers.post,
            .comb = buffers.comb,
            .part = buffers.part,
            .cnt = buffers.mhc_cnt,
            .tap = tap,
            .ts = @intCast(ts),
            .rows = @intCast(rows),
            .iters = @intCast(c.hc_iters),
            .eps = c.eps,
            .hc_eps = c.hc_eps,
            .defer_coef = 0,
        };
    }
};

comptime {
    std.debug.assert(@sizeOf(Args) == 144 and @offsetOf(Args, "rows") == 120);
}

pub const Kind = enum { decode, prefill };

const max_decode_rows = 16;
const prefill_tile_rows = 8;

const v3_rows_per_cta = 4;
const v3_threads = 512;
const v3_shared = v3_rows_per_cta * 5120 * 2;

fn enabled(comptime flag: [:0]const u8) bool {
    const v = std.c.getenv(flag) orelse return false;
    return std.mem.eql(u8, std.mem.span(v), "1");
}

pub fn counterBytes(kind: Kind, capacity: usize) usize {
    return counterStorage(kind, capacity, kind == .prefill and (enabled("TF_DS_MHC_PF_V3") or enabled("TF_DS_MHC_PF_V2")));
}

/// Only r24's last-arrival kernels use tickets.
fn counterStorage(kind: Kind, capacity: usize, ticketless: bool) usize {
    const slots: usize = switch (kind) {
        .decode => @min(capacity, max_decode_rows),
        .prefill => if (ticketless) 0 else std.math.divCeil(usize, capacity, prefill_tile_rows) catch unreachable,
    };
    return slots * 3 * @sizeOf(u32);
}

test "mHC counter storage covers all supported row and tile indices" {
    for (1..49) |capacity| {
        const slots: usize = if (capacity < 16) capacity else 16;
        try std.testing.expectEqual(slots * 12, counterBytes(.decode, capacity));
    }
    try std.testing.expectEqual(32 * 12, counterStorage(.prefill, 256, false));
    try std.testing.expectEqual(33 * 12, counterStorage(.prefill, 257, false));
    try std.testing.expectEqual(256 * 12, counterStorage(.prefill, 2048, false));
    try std.testing.expectEqual(0, counterStorage(.prefill, 2048, true));
}

pub fn supported(kind: Kind, rows: usize) bool {
    return switch (kind) {
        .decode => rows >= 1 and rows <= max_decode_rows,
        .prefill => rows >= 256,
    };
}

pub const Kernels = struct {
    module: cuda.Module,
    site: cuda.Function,
    coef: ?cuda.Function,
    finish: ?cuda.Function = null,
    full_site: ?cuda.Function = null,

    pub fn load(d: *const cuda.Driver, image: []const u8, kind: Kind) !Kernels {
        var m = try cuda.Module.load(d, image);
        errdefer m.unload();
        const v3 = kind == .prefill and enabled("TF_DS_MHC_PF_V3");
        if (kind == .prefill and (v3 or enabled("TF_DS_MHC_PF_V2"))) {
            const full_site = if (v3) try m.function("prefill_site_v3") else null;
            if (full_site) |f| try f.allowDynamicShared(v3_shared);
            return .{
                .module = m,
                .site = try m.function("prefill_tile_v2"),
                .finish = try m.function("prefill_finish_v2"),
                .coef = null,
                .full_site = full_site,
            };
        }
        return .{
            .module = m,
            .site = try m.function(if (kind == .decode) "boundary_kernel" else "prefill_kernel"),
            .coef = if (kind == .decode) try m.function("coef_kernel") else null,
        };
    }

    pub fn run(k: Kernels, s: cuda.Stream, args: Args) !void {
        var a: cuda.Args = .{};
        a.add(args);
        if (k.finish) |finish| {
            const rows: u32 = @intCast(args.rows);
            if (k.full_site) |f| {
                // Keep short chunks and the lighter unposted operation on v2.
                if (rows >= 2048 and args.g != 0) {
                    const blocks = std.math.divCeil(u32, rows, v3_rows_per_cta) catch unreachable;
                    return cuda.launch.launch(f, .{ .grid = .{ .x = blocks }, .block = .{ .x = v3_threads }, .shared = v3_shared }, s, &a);
                }
            }
            const tiles = std.math.divCeil(u32, rows, prefill_tile_rows) catch unreachable;
            try cuda.launch.launch(k.site, .{ .grid = .{ .x = tiles, .y = 10 }, .block = .{ .x = 256 } }, s, &a);
            return cuda.launch.launch(finish, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 } }, s, &a);
        }
        const prefill = k.coef == null;
        const bm: u32 = if (prefill) prefill_tile_rows else if (args.rows >= 8) 2 else 1;
        const blocks: u32 = if (prefill) 40 + prefill_tile_rows else 40 + 8 * bm;
        const tiles = std.math.divCeil(u32, @intCast(args.rows), bm) catch unreachable;
        try cuda.launch.launch(k.site, .{ .grid = .{ .x = blocks, .y = tiles }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn coefficients(k: Kernels, s: cuda.Stream, args: Args) !void {
        var a: cuda.Args = .{};
        a.add(args);
        try cuda.launch.launch(k.coef.?, .{ .grid = .{ .x = @intCast(args.rows) }, .block = .{ .x = 32 } }, s, &a);
    }
};
