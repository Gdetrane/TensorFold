//! Optional TP2 mHC images. With TF_DS_MHC_PF=1, select the image using
//! TF_DS_MHC_PF_FATBIN and its version switch (V3B, V3, then V2 in priority
//! order). Both full-site images contain V2 for short chunks and unposted sites.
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
pub const GatherFormat = enum(u2) { f32 = 0, bf16 = 1, f16_s16 = 2 };

const max_decode_rows = 16;
const prefill_tile_rows = 8;

const PrefillVersion = enum {
    original,
    v2,
    v3,
    v3b,

    fn selected() PrefillVersion {
        if (enabled("TF_DS_MHC_PF_V3B")) return .v3b;
        if (enabled("TF_DS_MHC_PF_V3")) return .v3;
        if (enabled("TF_DS_MHC_PF_V2")) return .v2;
        return .original;
    }
};

const FullSite = struct {
    kernel: cuda.Function,
    rows_per_cta: u32,
    threads: u32,
    shared: u32,
};

fn enabled(comptime flag: [:0]const u8) bool {
    const v = std.c.getenv(flag) orelse return false;
    return std.mem.eql(u8, std.mem.span(v), "1");
}

pub fn counterBytes(kind: Kind, capacity: usize) usize {
    return counterStorage(kind, capacity, kind == .prefill and PrefillVersion.selected() != .original);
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
    site_bf16: ?cuda.Function = null,
    site_f16: ?cuda.Function = null,
    coef: ?cuda.Function,
    finish: ?cuda.Function = null,
    full_site: ?FullSite = null,

    fn optionalFn(d: *const cuda.Driver, m: cuda.Module, name: [:0]const u8) !?cuda.Function {
        var handle: cuda.abi.Function = null;
        const res = d.api.cuModuleGetFunction(&handle, m.handle, name);
        if (res == cuda.abi.error_not_found) return null;
        try d.check(res, "cuModuleGetFunction");
        return .{ .d = d, .handle = handle };
    }

    pub fn load(d: *const cuda.Driver, image: []const u8, kind: Kind) !Kernels {
        var m = try cuda.Module.load(d, image);
        errdefer m.unload();
        const version = if (kind == .prefill) PrefillVersion.selected() else .original;
        if (version != .original) {
            const full_site: ?FullSite = switch (version) {
                .v3b => .{ .kernel = try m.function("prefill_site_v3b"), .rows_per_cta = 2, .threads = 256, .shared = 0 },
                .v3 => blk: {
                    const f = try m.function("prefill_site_v3");
                    const shared = 4 * 5120 * @sizeOf(u16);
                    try f.allowDynamicShared(shared);
                    break :blk .{ .kernel = f, .rows_per_cta = 4, .threads = 512, .shared = shared };
                },
                .v2 => null,
                .original => unreachable,
            };
            return .{
                .module = m,
                .site = try m.function("prefill_tile_v2"),
                .site_bf16 = try optionalFn(d, m, "prefill_tile_v2_gbf16"),
                .site_f16 = try optionalFn(d, m, "prefill_tile_v2_gf16"),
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

    pub fn supportsGatherFormat(k: Kernels, fmt: GatherFormat) bool {
        return switch (fmt) {
            .f32 => true,
            .bf16 => k.finish != null and k.site_bf16 != null,
            .f16_s16 => k.finish != null and k.site_f16 != null,
        };
    }

    pub fn run(k: Kernels, s: cuda.Stream, args: Args) !void {
        return k.runWithFormat(s, args, .f32);
    }

    pub fn runWithFormat(k: Kernels, s: cuda.Stream, args: Args, fmt: GatherFormat) !void {
        var a: cuda.Args = .{};
        a.add(args);
        if (k.finish) |finish| {
            const rows: u32 = @intCast(args.rows);
            if (fmt != .f32 and args.g != 0) {
                const site_fn = switch (fmt) {
                    .bf16 => k.site_bf16 orelse return error.MissingKernel,
                    .f16_s16 => k.site_f16 orelse return error.MissingKernel,
                    .f32 => unreachable,
                };
                const tiles = std.math.divCeil(u32, rows, prefill_tile_rows) catch unreachable;
                try cuda.launch.launch(site_fn, .{ .grid = .{ .x = tiles, .y = 10 }, .block = .{ .x = 256 } }, s, &a);
                return cuda.launch.launch(finish, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 } }, s, &a);
            }
            if (k.full_site) |f| {
                // Keep short chunks and the lighter unposted operation on v2.
                if (rows >= 2048 and args.g != 0) {
                    const blocks = std.math.divCeil(u32, rows, f.rows_per_cta) catch unreachable;
                    return cuda.launch.launch(f.kernel, .{ .grid = .{ .x = blocks }, .block = .{ .x = f.threads }, .shared = f.shared }, s, &a);
                }
            }
            const tiles = std.math.divCeil(u32, rows, prefill_tile_rows) catch unreachable;
            try cuda.launch.launch(k.site, .{ .grid = .{ .x = tiles, .y = 10 }, .block = .{ .x = 256 } }, s, &a);
            return cuda.launch.launch(finish, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 } }, s, &a);
        }
        if (fmt != .f32 and args.g != 0) return error.MissingKernel;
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
