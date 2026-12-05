//! sushi-dsv41-loop-v1, one immutable adapter per TP rank. At model open call
//! load (or loadDir), agree on adapter.digest, then prepareRotations with the
//! rank-local weights.layers if using folded FP16 inputs. Allocate one Scratch
//! per concurrently executing stream.
//! layerFor selects the core/coda LoRA; applyEntry takes a one-based re-entry
//! pass. applyLoopCd takes the caller's selected previous/first reference.
//!
//! Use addLoraQkv on the unrotated wq_a/wkv input before normalization.
//! For wq_b disable the base epilogue's RoPE; addLoraWqBWithRope rotates the
//! corrected BF16 q once. For addLoraWoA use the inverse-RoPE BF16 rows
//! in ch.o or rd.o [row,group,K]. In owner-sharded rounds these must also
//! include the peer-owned rows (or use the fetch path). The FP16 rd.xhwo
//! exchanged by stock owner mode loses precision at BF16 add boundaries.
//! Small rounds use DecodeWo across the two EXL3 linears. Its corrected
//! BF16 wo_a values feed both the wo_b input rotation and its LoRA A.
//! addLoraF32 also supports grouped rd.xhwo with the dual folded weights.
//! Add wo_b and shared-down to rank-local FP32 partials before gatherF32.
//! Add shared gate/up before activation, using the unrotated input to each.
//! BF16 sites use the trainer rounding in plugin.py (cast the FP32 delta to
//! BF16, then add to the stored BF16 base). FP32 partials add the FP32 delta.
//! For a zero adapter omit all projection hooks and use the anchor for re-entry.
//! At load, TF_DS_LOOP_FUSE selects single-row shared-down and batched query
//! epilogues. TF_DS_LOOP_ENTRY_TILE shares entry B weights across HC rows.
//! TF_DS_LOOP_ROW_NORM selects the x1 RMS reduction for batched decode entry
//! and hidden CD. All three default to 0 and apply to recurrent adapters.
const std = @import("std");
const cuda = @import("cuda");
const st = @import("core").safetensors;
const rmsLanes = @import("exact.zig").rmsLanes;

pub const CdSpace = enum(u8) { hidden, logits };
pub const CdRef = enum(u8) { prev = 0, first = 1 };
pub const LoopMode = enum(u8) { off = 0, auto = 1, always = 2 };
pub const LoopRunParams = struct {
    depth: u8 = 1,
    cd_omega: f32 = 0.0,
    cd_ref: CdRef = .prev,
    cd_space: CdSpace = .hidden,
    cd_margin: f32 = 0,

    pub fn canonical(p: LoopRunParams) LoopRunParams {
        if (!p.cdActive()) return .{ .depth = p.depth };
        var out = p;
        if (p.cd_space == .hidden or p.cd_margin == 0) out.cd_margin = 0;
        return out;
    }

    pub fn logitCd(p: LoopRunParams) bool {
        return p.cd_space == .logits and p.cdActive();
    }

    pub fn referencePass(p: LoopRunParams, pass: usize) bool {
        return p.cdActive() and pass == (if (p.cd_ref == .first) @as(usize, 0) else @as(usize, p.depth) - 2);
    }

    pub fn active(self: LoopRunParams) bool {
        return self.depth > 1;
    }
    pub fn cdActive(self: LoopRunParams) bool {
        return self.depth >= 2 and self.cd_omega != 0.0;
    }
};

const D = 5120;
const HC = 4;
const ER = 128;
const LR = 16;
const layer_count = 40;
const group_count = 8;
const local_groups = 4;
const eq = std.mem.eql;
pub const Site = enum { wq_a, wkv, wq_b, wo_a, wo_b, shexp_w1, shexp_w3, shexp_w2 };
const sites = std.enums.values(Site);
const Split = enum { replicated, columns, rows, groups };
const Shape = struct {
    prefix: []const u8,
    k: usize,
    n: usize,
    split: Split,
    fn localK(s: Shape) usize {
        return if (s.split == .rows) s.k / 2 else s.k;
    }
    fn localN(s: Shape) usize {
        return if (s.split == .columns) s.n / 2 else s.n;
    }
    fn groups(s: Shape) usize {
        return if (s.split == .groups) local_groups else 1;
    }
};
fn shape(site: Site) Shape {
    return switch (site) {
        .wq_a => .{ .prefix = "attn.linears.wq_a", .k = D, .n = 1280, .split = .replicated },
        .wkv => .{ .prefix = "attn.linears.wkv", .k = D, .n = 512, .split = .replicated },
        .wq_b => .{ .prefix = "attn.linears.wq_b", .k = 1280, .n = 32768, .split = .columns },
        .wo_a => .{ .prefix = "attn.linears.wo_a", .k = 4096, .n = 1024, .split = .groups },
        .wo_b => .{ .prefix = "attn.linears.wo_b", .k = 8192, .n = D, .split = .rows },
        .shexp_w1 => .{ .prefix = "ffn.shared_experts.w1", .k = D, .n = 2304, .split = .columns },
        .shexp_w3 => .{ .prefix = "ffn.shared_experts.w3", .k = D, .n = 2304, .split = .columns },
        .shexp_w2 => .{ .prefix = "ffn.shared_experts.w2", .k = 2304, .n = D, .split = .rows },
    };
}

pub const Pair = struct { a: u64, b: u64, k: u32, n: u32, groups: u32, rotated_a: u64 = 0 };
pub const Layer = struct {
    pairs: [sites.len]Pair,
    pub fn get(l: *const Layer, site: Site) Pair {
        return l.pairs[@backingInt(site)];
    }
};
pub const Entry = struct { gs: u64, gm: u64, a: u64, b: u64, is_zero: bool };
pub const Flags = struct {
    zero: bool = false,
    anchor_only: bool = false,
    fuse: bool = false,
    tile_entry: bool = false,
    row_norm: bool = false,
};
const Kernels = struct {
    norm: cuda.Function,
    entry_project: cuda.Function,
    entry_tiled: cuda.Function,
    entry: cuda.Function,
    cd: cuda.Function,
    project: cuda.Function,
    add: cuda.Function,
    shared_project: cuda.Function,
    shared_add: cuda.Function,
    shared_delta: cuda.Function,
    qkv_add: cuda.Function,
    qkv_project: cuda.Function,
    decode_project: cuda.Function,
    owner_project: cuda.Function,
    q_add_rope: cuda.Function,
    q_rows: ?cuda.Function,
    shared_down: ?cuda.Function,
    wo_add_rotate: cuda.Function,
    rotate: cuda.Function,
    rope: cuda.Function,
    fn init(m: cuda.Module, fuse: bool, tile_entry: bool) !Kernels {
        return .{
            .norm = try m.function("tf_dsv41_loop_norm"),
            .entry_project = try m.function("tf_dsv41_entry_project"),
            .entry_tiled = try m.function("tf_dsv41_entry_project_tiled"),
            .entry = try m.function(if (tile_entry) "tf_dsv41_entry_rows" else "tf_dsv41_loop_entry_bf16"),
            .cd = try m.function("tf_dsv41_loop_cd_bf16"),
            .project = try m.function("tf_dsv41_lora_project"),
            .add = try m.function("tf_dsv41_lora_add"),
            .shared_project = try m.function("tf_dsv41_shared_project"),
            .shared_add = try m.function("tf_dsv41_shared_add"),
            .shared_delta = try m.function("tf_dsv41_shared_delta"),
            .qkv_add = try m.function("tf_dsv41_qkv_add"),
            .qkv_project = try m.function("tf_dsv41_qkv_project"),
            .decode_project = try m.function("tf_dsv41_decode_project"),
            .owner_project = try m.function("tf_dsv41_owner_project"),
            .q_add_rope = try m.function("tf_dsv41_q_add_rope"),
            .q_rows = if (fuse) try m.function("tf_dsv41_q_rows") else null,
            .shared_down = if (fuse) try m.function("tf_dsv41_shared_down") else null,
            .wo_add_rotate = try m.function("tf_dsv41_wo_add_rotate"),
            .rotate = try m.function("tf_dsv41_loop_rotate"),
            .rope = try m.function("tf_dsv41_loop_rope"),
        };
    }
};

pub const Adapter = struct {
    tile_entry: bool = false,
    row_norm: bool = false,
    core_start: usize,
    core_end: usize,
    passes: u8,
    control: bool,
    lora_scale: f32,
    digest: u64,
    is_zero: bool,
    rank: u8,
    entries: [3]Entry,
    layers: [layer_count]Layer,
    weights: cuda.DeviceBuffer,
    rotations: ?cuda.DeviceBuffer = null,
    module: cuda.Module,
    kernels: Kernels,

    pub fn entryFor(a: *const Adapter, pass: usize) !Entry {
        if (pass == 0) return error.BadLoopPass;
        return a.entries[@min(pass, a.passes - 1) - 1];
    }
    pub fn layerFor(a: *const Adapter, li: usize, pass: usize, p: LoopRunParams) ?*const Layer {
        if (a.is_zero or li < a.core_start or li >= layer_count) return null;
        if (!a.control and (if (li < a.core_end) pass == 0 else !p.active())) return null;
        return &a.layers[li];
    }
    pub fn deinit(a: *Adapter) void {
        if (a.rotations) |*r| r.free();
        a.weights.free();
        a.module.unload();
        a.* = undefined;
    }
};
pub const deinit = Adapter.deinit;

const MetaPart = struct { layers: []usize, targets: [][]const u8 };
const Meta = struct {
    format: []const u8,
    core: [2]usize,
    coda: []usize,
    passes: u8,
    hidden: usize,
    hc_mult: usize,
    entry_rank: usize,
    lora_rank: usize,
    lora_scale: f32,
    lora_round: []const u8,
    control: bool,
    zero_gates: std.json.Value,
    adapters: struct { core: MetaPart, coda: MetaPart },
};
const Config = struct {
    rank: usize,
    alpha: f32,
    wo_a_groups: usize,
    adapter_layers: []usize,
    targets: [][]const u8,
    expert_adapter_layers: []usize,
};
fn checkLayers(ids: []const usize, start: usize, end: usize) !void {
    if (ids.len != end - start) return error.BadLoopLayers;
    for (ids, start..) |v, want| if (v != want) return error.BadLoopLayers;
}
fn checkTargets(names: []const []const u8) !void {
    var seen: std.EnumSet(Site) = .{};
    for (names) |name| {
        const site = std.meta.stringToEnum(Site, name) orelse return error.BadLoopTargets;
        if (seen.contains(site)) return error.BadLoopTargets;
        seen.insert(site);
    }
    if (seen.count() != sites.len) return error.BadLoopTargets;
}
fn finite(f: f32) bool {
    return (@as(u32, @bitCast(f)) & 0x7f800000) != 0x7f800000;
}

fn checkedFile(gpa: std.mem.Allocator, io: std.Io, path: []const u8, count: usize) !st.File {
    var f = try st.File.open(gpa, io, path);
    errdefer f.closeAndEvict(io);
    if (f.names.count() != count) return error.BadLoopTensorCount;
    const offsets = try gpa.dupe(st.Entry, f.names.values());
    defer gpa.free(offsets);
    std.mem.sort(st.Entry, offsets, {}, struct {
        fn lt(_: void, x: st.Entry, y: st.Entry) bool {
            return x.begin < y.begin;
        }
    }.lt);
    var end: usize = 0;
    for (offsets) |e| {
        if (e.begin != end) return error.BadLoopOffsets;
        end = e.end;
    }
    if (end != f.map.memory.len - f.data) return error.BadLoopOffsets;
    return f;
}

const Packer = struct {
    buf: cuda.DeviceBuffer,
    offset: usize = 0,
    hash: std.hash.Wyhash,
    gpa: std.mem.Allocator,
    fn next(p: *Packer) u64 {
        return p.buf.ptr + p.offset;
    }
    fn tensor(p: *Packer, file: *const st.File, key: []const u8, dims: [2]usize) ![]align(1) const f32 {
        const t = file.get(key) orelse return error.MissingLoopTensor;
        if (!t.is(.f32, &dims)) return error.BadLoopTensorShape;
        p.hash.update(key);
        p.hash.update(t.bytes);
        // The exporter emits unpadded JSON. Some actual tensors start at 2 mod 4.
        const v: []align(1) const f32 = std.mem.bytesAsSlice(f32, t.bytes);
        for (v) |x| if (!finite(x)) return error.NonfiniteLoopWeight;
        return v;
    }
    fn append(p: *Packer, v: []align(1) const f32) !void {
        const bytes = std.mem.sliceAsBytes(v);
        try p.buf.upload(p.offset, bytes);
        p.offset += bytes.len;
    }
    fn zeros(p: *Packer, len: usize) !void {
        if (len * 4 > p.buf.len - p.offset) return error.BadLoopSize;
        try p.buf.d.check(p.buf.d.api.cuMemsetD32_v2(p.next(), 0, len), "cuMemsetD32");
        p.offset += len * 4;
    }
};

fn readEntries(p: *Packer, file: *const st.File, meta: Meta, flags: Flags, entries: []Entry) !void {
    if (meta.zero_gates != .object or meta.zero_gates.object.count() != entries.len) return error.BadLoopGates;
    for (entries, 1..) |*e, slot| {
        var keybuf: [64]u8 = undefined;
        const pass = try std.fmt.bufPrint(&keybuf, "p{d}", .{slot});
        const zero = meta.zero_gates.object.get(pass) orelse return error.BadLoopGates;
        if (zero != .bool) return error.BadLoopGates;
        e.is_zero = true;
        const shapes = [4][2]usize{ .{ HC, D }, .{ HC, D }, .{ 2 * D, ER }, .{ ER, D } };
        inline for (.{ "gs", "gm", "a", "b" }, shapes, 0..) |name, dims, i| {
            const key = try std.fmt.bufPrint(&keybuf, "entry.p{d}.{s}", .{ slot, name });
            const v = try p.tensor(file, key, dims);
            @field(e, name) = p.next();
            if (i < 2 and (flags.zero or zero.bool or (i == 0 and flags.anchor_only))) {
                try p.zeros(v.len);
            } else if (i == 2 and flags.anchor_only) {
                try p.zeros(D * ER);
                try p.append(v[D * ER ..]);
            } else {
                if (i < 2) for (v) |x| {
                    if (x != 0) {
                        e.is_zero = false;
                        break;
                    }
                };
                try p.append(v);
            }
        }
    }
}

fn readPair(p: *Packer, f: *const st.File, li: usize, rank: usize, s: Shape, zero: bool) !Pair {
    var pair = Pair{ .a = p.next(), .b = 0, .k = @intCast(s.localK()), .n = @intCast(s.localN()), .groups = @intCast(s.groups()) };
    for ([_]bool{ true, false }) |is_a| {
        if (!is_a) pair.b = p.next();
        for (0..if (s.split == .groups) @as(usize, group_count) else 1) |g| {
            var keybuf: [128]u8 = undefined;
            var suffix: [12]u8 = undefined;
            const group = if (s.split == .groups) try std.fmt.bufPrint(&suffix, ".g{d}", .{g}) else "";
            const key = try std.fmt.bufPrint(&keybuf, "blocks.{d}.{s}{s}.lora_{s}", .{ li, s.prefix, group, if (is_a) "a" else "b" });
            const v = try p.tensor(f, key, if (is_a) .{ s.k, LR } else .{ LR, s.n });
            if (s.split == .groups and g / local_groups != rank) continue;
            if (!is_a and zero) {
                try p.zeros(LR * s.localN());
            } else if (is_a and s.split == .rows) {
                const len = s.localK() * LR;
                try p.append(v[rank * len ..][0..len]);
            } else if (!is_a and s.split == .columns) {
                const n = s.localN();
                for (0..LR) |r| try p.append(v[r * s.n + rank * n ..][0..n]);
            } else try p.append(v);
        }
    }
    return pair;
}

fn readPart(p: *Packer, io: std.Io, a: std.mem.Allocator, dir: []const u8, name: []const u8, meta: MetaPart, scale: f32, start: usize, end: usize, rank: usize, zero: bool, layers: []Layer) !void {
    try checkLayers(meta.layers, start, end);
    try checkTargets(meta.targets);
    const cfg_path = try std.fs.path.join(a, &.{ dir, name, "adapter_config.json" });
    const json = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(1 << 20));
    const cfg = try std.json.parseFromSliceLeaky(Config, a, json, .{ .ignore_unknown_fields = true });
    try checkLayers(cfg.adapter_layers, start, end);
    try checkTargets(cfg.targets);
    if (cfg.rank != LR or cfg.wo_a_groups != group_count or cfg.alpha != scale * LR or cfg.expert_adapter_layers.len != 0) return error.BadLoopConfig;
    const path = try std.fs.path.join(a, &.{ dir, name, "adapter.safetensors" });
    var f = try checkedFile(p.gpa, io, path, (end - start) * 2 * (sites.len - 1 + group_count));
    defer f.closeAndEvict(io);
    for (start..end) |li| {
        for (sites) |site| layers[li].pairs[@backingInt(site)] = try readPair(p, &f, li, rank, shape(site), zero);
    }
}

fn envFlag(comptime name: [:0]const u8) bool {
    return eq(u8, std.mem.span(std.c.getenv(name) orelse return false), "1");
}
const Embedded = struct {
    const image align(16) = @embedFile("fatbin_dsv41_loop").*;
};
/// No adapter directory: no file I/O, module load, allocation or CUDA launch.
pub fn load(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, rank: usize, world: usize) !?Adapter {
    const dir = std.c.getenv("TF_DS_LOOP_DIR") orelse return null;
    if (dir[0] == 0) return null;
    const flags: Flags = .{
        .zero = envFlag("TF_DS_LOOP_ZERO"),
        .anchor_only = envFlag("TF_DS_LOOP_ANCHOR_ONLY"),
        .fuse = envFlag("TF_DS_LOOP_FUSE"),
        .tile_entry = envFlag("TF_DS_LOOP_ENTRY_TILE"),
        .row_norm = envFlag("TF_DS_LOOP_ROW_NORM"),
    };
    const image: []const u8 = if (cuda.kernels.available) &Embedded.image else &.{};
    return try loadDir(gpa, io, d, std.mem.span(dir), rank, world, flags, image);
}

/// Explicit directory, flags and aligned CUDA image for local checks and embedders.
pub fn loadDir(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, dir: []const u8, rank: usize, world: usize, flags: Flags, image: []const u8) !Adapter {
    if (world != 2 or rank >= world) return error.BadLoopTP;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const path = try std.fs.path.join(a, &.{ dir, "loop.json" });
    const json = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20));
    const m = try std.json.parseFromSliceLeaky(Meta, a, json, .{ .ignore_unknown_fields = true });
    const start, const end = m.core;
    if (!eq(u8, m.format, "sushi-dsv41-loop-v1") or !eq(u8, m.lora_round, "trainer")) return error.BadLoopConfig;
    if (m.hidden != D or m.hc_mult != HC or m.entry_rank != ER or m.lora_rank != LR) return error.BadLoopConfig;
    if (start >= end or end > layer_count or m.passes < 2 or m.passes > 4 or !finite(m.lora_scale)) return error.BadLoopConfig;
    try checkLayers(m.coda, end, layer_count);
    var count: usize = @as(usize, m.passes - 1) * (2 * HC * D + 3 * D * ER);
    for (sites) |site| {
        const s = shape(site);
        count += (layer_count - start) * s.groups() * (s.localK() + s.localN()) * LR;
    }
    var buf = try cuda.DeviceBuffer.alloc(d, count * 4);
    errdefer buf.free();
    var mod = try cuda.Module.load(d, image);
    errdefer mod.unload();
    var result = Adapter{
        .core_start = start,
        .core_end = end,
        .passes = m.passes,
        .control = m.control,
        .lora_scale = m.lora_scale,
        .digest = 0,
        .is_zero = flags.zero,
        .rank = @intCast(rank),
        .entries = undefined,
        .layers = undefined,
        .weights = buf,
        .module = mod,
        .kernels = try Kernels.init(mod, flags.fuse and !m.control, flags.tile_entry and !m.control),
        .tile_entry = flags.tile_entry and !m.control,
        .row_norm = flags.row_norm and !m.control,
    };
    var p = Packer{ .buf = buf, .hash = std.hash.Wyhash.init(0), .gpa = gpa };
    p.hash.update(json);
    p.hash.update(&.{ @intFromBool(flags.zero), @intFromBool(flags.anchor_only) });
    {
        const entry_path = try std.fs.path.join(a, &.{ dir, "entry.safetensors" });
        var f = try checkedFile(gpa, io, entry_path, @as(usize, m.passes - 1) * 4);
        defer f.closeAndEvict(io);
        try readEntries(&p, &f, m, flags, result.entries[0 .. m.passes - 1]);
    }
    try readPart(&p, io, a, dir, "core", m.adapters.core, m.lora_scale, start, end, rank, flags.zero, &result.layers);
    try readPart(&p, io, a, dir, "coda", m.adapters.coda, m.lora_scale, end, layer_count, rank, flags.zero, &result.layers);
    if (p.offset != buf.len) return error.BadLoopSize;
    try d.check(d.api.cuStreamSynchronize(null), "finish loop weight upload");
    result.digest = p.hash.final();
    return result;
}

/// With x_rot = (x * suh) H/sqrt(128), the dual weight is
/// H (A / suh) / sqrt(128). Division matters when suh is not a unit sign.
fn fold(a: []f32, suh: []const f16) !void {
    if (suh.len % 128 != 0 or a.len != suh.len * LR) return error.BadLoopRotation;
    for (suh, 0..) |half, i| {
        const s: f32 = @floatCast(half);
        if (!finite(s) or s == 0) return error.BadLoopRotation;
        for (a[i * LR ..][0..LR]) |*v| v.* /= s;
    }
    for (0..suh.len / 128) |block| {
        const base = a[block * 128 * LR ..][0 .. 128 * LR];
        var step: usize = 1;
        while (step < 128) : (step *= 2) {
            var start: usize = 0;
            while (start < 128) : (start += step * 2) {
                for (0..step * LR) |j| {
                    const lo = start * LR + j;
                    const hi = lo + step * LR;
                    const x, const y = .{ base[lo], base[hi] };
                    base[lo] = x + y;
                    base[hi] = x - y;
                }
            }
        }
        for (base) |*v| {
            v.* *= 0.08838834764831845;
            if (!finite(v.*)) return error.BadLoopRotation;
        }
    }
}

/// Called once at open while no launches are in flight. Keeps the original A
/// for exact unrotated prefill and publishes folded pointers only after success.
pub fn prepareRotations(a: *Adapter, gpa: std.mem.Allocator, layers: anytype) !void {
    if (a.rotations != null or a.is_zero) return;
    if (layers.len != layer_count) return error.BadLoopLayers;
    const width = shape(.wo_b).localK(); // also the per-group wo_a input width
    const values = (local_groups + 1) * width * LR;
    var rot = try cuda.DeviceBuffer.alloc(a.weights.d, (layer_count - a.core_start) * values * 4);
    errdefer rot.free();
    const host = try gpa.alloc(f32, width * LR);
    defer gpa.free(host);
    const suh = try gpa.alloc(f16, width);
    defer gpa.free(suh);
    var offset: usize = 0;
    for (a.core_start..layer_count) |li| {
        const l = &layers[li];
        if (l.groups != local_groups) return error.BadLoopRotation;
        for ([_]Site{ .wo_a, .wo_b }) |site| {
            const p = a.layers[li].get(site);
            for (0..p.groups) |g| {
                const lin = if (site == .wo_b) l.wo_b else l.wo_a[g];
                if (lin.k != p.k or lin.n != p.n or lin.suh == 0) return error.BadLoopRotation;
                const d = a.weights.d;
                try d.check(d.api.cuMemcpyDtoH_v2(suh.ptr, lin.suh, suh.len * 2), "read EXL3 suh");
                try a.weights.download(p.a - a.weights.ptr + g * host.len * 4, std.mem.sliceAsBytes(host));
                try fold(host, suh);
                try rot.upload(offset, std.mem.sliceAsBytes(host));
                offset += host.len * 4;
            }
        }
    }
    try rot.d.check(rot.d.api.cuStreamSynchronize(null), "finish EXL3 loop rotation upload");
    offset = 0;
    for (a.layers[a.core_start..]) |*l| {
        for ([_]Site{ .wo_a, .wo_b }) |site| {
            const p = &l.pairs[@backingInt(site)];
            p.rotated_a = rot.ptr + offset;
            offset += @as(usize, p.groups) * p.k * LR * 4;
        }
    }
    a.rotations = rot;
}

pub const Scratch = struct {
    buf: cuda.DeviceBuffer,
    capacity: u32,
    stats: u64,
    copy_exact: bool = false,

    fn decode(sc: Scratch, rows: u32) bool {
        return rows <= 16 or sc.copy_exact;
    }

    fn parts(sc: Scratch, rows: u32, k: u32) u32 {
        return if (sc.decode(rows)) (k + 255) / 256 else 1;
    }

    fn tiles(sc: Scratch, rows: u32) u32 {
        // gridDim.y == rows selects the single-row projection in the kit.
        return if (sc.copy_exact or rows < 8) rows else (rows + 3) / 4;
    }

    pub fn bytes(rows: usize) !usize {
        if (rows == 0 or rows > 2048) return error.BadLoopRows;
        const split = @as(usize, @min(rows, 16)) * HC * ER * (2 * D / 256);
        return (HC * rows * 3 + @max(rows * HC * ER, split)) * 4;
    }
    pub fn init(d: *const cuda.Driver, capacity: usize) !Scratch {
        const b = try cuda.DeviceBuffer.alloc(d, try bytes(capacity));
        return .{ .buf = b, .capacity = @intCast(capacity), .stats = b.ptr + b.len - capacity * HC * 3 * 4 };
    }
    pub fn deinit(s: *Scratch) void {
        s.buf.free();
        s.* = undefined;
    }
    fn check(s: Scratch, rows: u32) !void {
        if (rows == 0 or rows > s.capacity) return error.BadLoopRows;
    }
};

test "wide copy keeps serial projection splits and fits the recurrent entry workspace" {
    const cap = 2048; // model.chunk_rows, the loaded adapter workspace
    const sc: Scratch = .{ .buf = undefined, .stats = 0, .capacity = cap, .copy_exact = true };
    const available = try Scratch.bytes(cap) - cap * HC * 3 * @sizeOf(f32);
    for (17..49) |r| {
        const rows: u32 = @intCast(r);
        try std.testing.expectEqual(sc.parts(1, 2 * D), sc.parts(rows, 2 * D));
        try std.testing.expectEqual(rows, sc.tiles(rows));
        try std.testing.expect(r * HC * sc.parts(rows, 2 * D) * ER * @sizeOf(f32) <= available);
    }
}

fn launch(f: cuda.Function, s: cuda.Stream, grid: cuda.Dim3, threads: u32, values: anytype) !void {
    return launchBlock(f, s, grid, .{ .x = threads }, values);
}
fn launchBlock(f: cuda.Function, s: cuda.Stream, grid: cuda.Dim3, block: cuda.Dim3, values: anytype) !void {
    var args: cuda.Args = .{};
    inline for (values) |v| args.add(v);
    try cuda.launch.launch(f, .{ .grid = grid, .block = block }, s, &args);
}
fn copy(s: cuda.Stream, dest: u64, src: u64, n: usize) !void {
    if (dest != src) try s.d.check(s.d.api.cuMemcpyDtoDAsync_v2(dest, src, n, s.handle), "copy loop identity");
}
fn meanFactor(streams: u32) f32 {
    return @as(f32, @floatFromInt(streams)) / @as(f32, @floatFromInt(streams * D));
}

pub fn applyEntry(a: *const Adapter, sc: Scratch, s: cuda.Stream, pass: usize, rows: u32, anchor: u64, state: u64, out: u64) !void {
    try sc.check(rows);
    const e = try a.entryFor(pass);
    const streams = rows * HC;
    if (e.is_zero) return copy(s, out, anchor, streams * D * 2);
    const n = sc.parts(rows, 2 * D);
    if (@as(usize, streams) * n * ER * 4 > sc.stats - sc.buf.ptr) return error.BadLoopRows;
    // At M=1 torch uses 128 lanes; at M=4 it uses 32. Keeping the serial
    // tree per row avoids a batch-dependent rounding point before A.
    const norm_streams = if (sc.copy_exact or (a.row_norm and rows <= 16)) HC else streams;
    try launch(a.kernels.norm, s, .{ .x = streams }, @intCast(rmsLanes(D, norm_streams)), .{ anchor, state, sc.stats, meanFactor(norm_streams) });
    if (!sc.decode(rows)) {
        try launch(a.kernels.entry_tiled, s, .{ .x = ER / 32, .y = (streams + 15) / 16 }, 128, .{ state, anchor, sc.stats, e.a, sc.buf.ptr, streams });
    } else {
        try launch(a.kernels.entry_project, s, .{ .x = n, .y = ER / 32, .z = rows }, 256, .{ state, anchor, sc.stats, e.a, sc.buf.ptr });
    }
    const args = .{ anchor, state, e.gs, e.gm, e.b, sc.stats, sc.buf.ptr, out, n };
    if (a.tile_entry) {
        const tile: u32 = if (n == 1 and streams % 16 == 0) 16 else HC;
        const columns: u32 = if (n == 1) 256 else 512;
        return launchBlock(a.kernels.entry, s, .{ .x = D / columns, .y = streams / tile }, .{ .x = columns / tile, .y = tile }, args);
    }
    // At one token, separate HC rows expose more blocks for B. Larger decode
    // windows reuse a float4 panel across their four HC streams.
    const tile_hc = !sc.copy_exact and rows > 1 and rows <= 16;
    const threads: u32 = if (tile_hc) 128 else 256;
    try launch(a.kernels.entry, s, .{ .x = D / threads, .y = if (tile_hc) rows else streams }, threads, args);
}
pub fn applyLoopCd(a: *const Adapter, s: cuda.Stream, p: LoopRunParams, rows: u32, final: u64, ref: u64, out: u64) !void {
    if (rows == 0 or rows > 2048) return error.BadLoopRows;
    if (!p.cdActive() or a.is_zero) return copy(s, out, final, rows * HC * D * 2);
    const norm_streams = if (a.row_norm and rows <= 16) HC else rows * HC;
    try launch(a.kernels.cd, s, .{ .x = rows * HC }, @intCast(rmsLanes(D, norm_streams)), .{ final, ref, out, p.cd_omega, meanFactor(norm_streams) });
}

pub const Input = struct {
    ptr: u64,
    /// rotated_f16 uses the folded A. Its grouped input is [group,row,K].
    dtype: enum(u32) { bf16 = 0, rotated_f16 = 1, f32 = 2 } = .bf16,
    /// In elements. Zero selects the natural contiguous stride.
    stride: u32 = 0,
};
pub const Output = struct { ptr: u64, stride: u32 = 0 };


fn projectLora(a: *const Adapter, sc: Scratch, s: cuda.Stream, w: Pair, rows: u32, x: Input) !u32 {
    const rotated = x.dtype == .rotated_f16;
    const wa = if (rotated) w.rotated_a else w.a;
    if (wa == 0) return error.LoopRotationNotPrepared;
    const min_x_stride = if (rotated) w.k else w.k * w.groups;
    const xs = if (x.stride != 0) x.stride else min_x_stride;
    if (xs < min_x_stride or xs > 0x7fffffff / (rows * w.groups)) return error.BadLoopStride;
    const xg = if (rotated) xs * rows else w.k;
    const n = sc.parts(rows, w.k);
    if (sc.decode(rows) and x.dtype == .bf16 and (w.k == 1280 or w.k == 4096)) {
        try launch(a.kernels.decode_project, s, .{ .x = n, .y = sc.tiles(rows), .z = w.groups }, 128, .{ x.ptr, wa, sc.buf.ptr, rows, xs, xg });
        return n;
    }
    try launch(a.kernels.project, s, .{ .x = n, .y = (rows + 3) / 4, .z = w.groups }, 128, .{ x.ptr, wa, sc.buf.ptr, rows, w.k, xs, xg, @backingInt(x.dtype), n });
    return n;
}

fn addLora(a: *const Adapter, sc: Scratch, s: cuda.Stream, layer: *const Layer, site: Site, rows: u32, x: Input, y: Output, fp32: bool) !void {
    try sc.check(rows);
    if (a.is_zero) return;
    const w = layer.get(site);
    const ys = if (y.stride != 0) y.stride else w.n * w.groups;
    if (ys < w.n * w.groups or ys > 0x7fffffff / rows) return error.BadLoopStride;
    const n = try projectLora(a, sc, s, w, rows, x);
    try launch(a.kernels.add, s, .{ .x = (w.n + 255) / 256, .y = rows, .z = w.groups }, 256, .{ sc.buf.ptr, w.b, y.ptr, w.n, ys, w.n, @as(u32, @intFromBool(fp32)), n, a.lora_scale });
}
pub fn addLoraBf16(a: *const Adapter, sc: Scratch, s: cuda.Stream, l: *const Layer, site: Site, rows: u32, x: Input, y: Output) !void {
    if (x.dtype == .rotated_f16) return error.LoopNeedsUnrotatedInput;
    try addLora(a, sc, s, l, site, rows, x, y, false);
}
pub fn addLoraF32(a: *const Adapter, sc: Scratch, s: cuda.Stream, l: *const Layer, site: Site, rows: u32, x: Input, y: Output) !void {
    try addLora(a, sc, s, l, site, rows, x, y, true);
}
/// Attention's x, qa, kv are separate contiguous BF16 buffers on both decode and prefill.
pub fn addLoraQkv(a: *const Adapter, sc: Scratch, s: cuda.Stream, l: *const Layer, rows: u32, x: u64, qa: u64, kv: u64) !void {
    try sc.check(rows);
    if (a.is_zero) return;
    if (!sc.decode(rows)) {
        try addLoraBf16(a, sc, s, l, .wq_a, rows, .{ .ptr = x }, .{ .ptr = qa });
        return addLoraBf16(a, sc, s, l, .wkv, rows, .{ .ptr = x }, .{ .ptr = kv });
    }
    const q = l.get(.wq_a);
    const k = l.get(.wkv);
    const n = sc.parts(rows, D);
    try launch(a.kernels.qkv_project, s, .{ .x = n, .y = sc.tiles(rows) }, 128, .{ x, q.a, k.a, sc.buf.ptr, rows });
    try launch(a.kernels.qkv_add, s, .{ .x = (q.n + k.n) / 128, .y = rows }, 128, .{ sc.buf.ptr, q.b, k.b, qa, kv, a.lora_scale });
}

pub const Rope = struct { cos: u64, sin: u64, pos: u64, head_dim: u32, rd: u32 };
pub fn addLoraWqBWithRope(a: *const Adapter, sc: Scratch, s: cuda.Stream, l: *const Layer, rows: u32, x: Input, q: u64, rope: Rope) !void {
    const n = l.get(.wq_b).n;
    if (rope.head_dim == 0 or n % rope.head_dim != 0 or rope.rd == 0 or rope.rd % 2 != 0 or rope.rd > @min(rope.head_dim, 2048)) return error.BadLoopRope;
    const tile_q = a.kernels.q_rows != null and rows >= 3;
    if (!a.is_zero and (sc.decode(rows) or tile_q) and rope.head_dim == 512 and rope.rd == 64) {
        try sc.check(rows);
        if (x.dtype == .rotated_f16) return error.LoopNeedsUnrotatedInput;
        const w = l.get(.wq_b);
        const parts = try projectLora(a, sc, s, w, rows, x);
        if (tile_q) return launch(a.kernels.q_rows.?, s, .{ .x = n / 128, .y = (rows + 3) / 4 }, 128, .{ sc.buf.ptr, w.b, q, rope.cos, rope.sin, rope.pos, a.lora_scale, rows, parts });
        return launch(a.kernels.q_add_rope, s, .{ .x = n / 128, .y = rows }, 128, .{ sc.buf.ptr, w.b, q, rope.cos, rope.sin, rope.pos, a.lora_scale });
    }
    try addLoraBf16(a, sc, s, l, .wq_b, rows, x, .{ .ptr = q });
    try launch(a.kernels.rope, s, .{ .x = n / rope.head_dim, .y = rows }, rope.rd / 2, .{ q, rope.cos, rope.sin, rope.pos, rope.head_dim, rope.rd });
}
pub const RotateOutput = struct { suh: u64, xb: u64 };
pub fn addLoraWoA(a: *const Adapter, sc: Scratch, s: cuda.Stream, l: *const Layer, rows: u32, x: Input, u: u64, refresh: ?RotateOutput) !void {
    if (refresh) |r| {
        if (!a.is_zero and sc.decode(rows)) {
            try sc.check(rows);
            if (x.dtype == .rotated_f16) return error.LoopNeedsUnrotatedInput;
            const w = l.get(.wo_a);
            _ = try projectLora(a, sc, s, w, rows, x);
            return launch(a.kernels.wo_add_rotate, s, .{ .x = w.n / 256, .y = rows, .z = w.groups }, 256, .{ sc.buf.ptr, w.b, u, r.suh, r.xb, a.lora_scale, @as(u64, 0), @as(u64, 0) });
        }
    }
    try addLoraBf16(a, sc, s, l, .wo_a, rows, x, .{ .ptr = u });
    if (refresh) |r| try launch(a.kernels.rotate, s, .{ .x = l.get(.wo_b).k / 128, .y = rows }, 128, .{ u, r.suh, r.xb });
}
// Two disjoint [row,part,16] planes in stream scratch feed one packed
// [row,gate|up] epilogue. Its write mode needs no zeroing on replay.
fn pairedSharedGateUp(a: *const Adapter, sc: Scratch, s: cuda.Stream, l: *const Layer, rows: u32, x: u64, out: u64, finish: cuda.Function) !void {
    const w1 = l.get(.shexp_w1);
    const w3 = l.get(.shexp_w3);
    const n = sc.parts(rows, D);
    try launch(a.kernels.shared_project, s, .{ .x = n, .y = (rows + 3) / 4, .z = 2 }, 128, .{ x, w1.a, w3.a, sc.buf.ptr, rows, n });
    try launch(finish, s, .{ .x = (w1.n + 255) / 256, .y = rows, .z = 2 }, 256, .{ sc.buf.ptr, w1.b, w3.b, out, w1.n, n, a.lora_scale });
}

pub fn writeLoraSharedGateUpDelta(a: *const Adapter, sc: Scratch, s: cuda.Stream, l: *const Layer, rows: u32, x: u64, delta: u64) !void {
    try sc.check(rows);
    try pairedSharedGateUp(a, sc, s, l, rows, x, delta, a.kernels.shared_delta);
}

/// Split-K partials live across the two base EXL3 linears on the same stream.
/// Both regions fit inside the existing (larger) rank-128 entry scratch.
pub const DecodeWo = struct {
    adapter: *const Adapter,
    layer: *const Layer,
    stream: cuda.Stream,
    rows: u32,
    splits: u32,
    mid_a: u64,
    mid_b: u64,

    pub fn project(a: *const Adapter, sc: Scratch, s: cuda.Stream, l: *const Layer, rows: u32, o: u64, owner: ?RotateOutput) !DecodeWo {
        try sc.check(rows);
        if (!sc.decode(rows) or a.is_zero) return error.BadLoopProjection;
        const w = l.get(.wo_a);
        const n = sc.parts(rows, w.k);
        if (owner) |rot| {
            try launch(a.kernels.owner_project, s, .{ .x = n, .y = sc.tiles(rows), .z = w.groups }, 128, .{ o, w.a, sc.buf.ptr, rot.suh, rot.xb, rows });
        } else _ = try projectLora(a, sc, s, w, rows, .{ .ptr = o });
        return .{ .adapter = a, .layer = l, .stream = s, .rows = rows, .splits = sc.parts(rows, l.get(.wo_b).k), .mid_a = sc.buf.ptr, .mid_b = sc.buf.ptr + w.groups * rows * n * LR * 4 };
    }

    pub fn rotate(p: DecodeWo, u: u64, rot: RotateOutput) !void {
        const w = p.layer.get(.wo_a);
        try launch(p.adapter.kernels.wo_add_rotate, p.stream, .{ .x = w.n / 256, .y = p.rows, .z = w.groups }, 256, .{ p.mid_a, w.b, u, rot.suh, rot.xb, p.adapter.lora_scale, p.layer.get(.wo_b).a, p.mid_b });
    }

    pub fn add(p: DecodeWo, pa: u64) !void {
        const w = p.layer.get(.wo_b);
        try launch(p.adapter.kernels.add, p.stream, .{ .x = w.n / 256, .y = p.rows }, 256, .{ p.mid_b, w.b, pa, w.n, w.n, w.n, @as(u32, 1), p.splits, p.adapter.lora_scale });
    }
};

/// BF16 gate/up destinations can be separate or adjacent slices of a strided row.
pub fn addLoraSharedGateUp(a: *const Adapter, sc: Scratch, s: cuda.Stream, l: *const Layer, rows: u32, x: Input, gate: Output, up: Output) !void {
    try sc.check(rows);
    if (x.dtype == .rotated_f16) return error.LoopNeedsUnrotatedInput;
    if (a.is_zero) return;
    // TFQ3 stores gate and up consecutively within each row. Project both
    // before either write only when the input and destination are disjoint.
    const w1 = l.get(.shexp_w1);
    const packed_gate_up = gate.stride == 2 * w1.n and up.stride == gate.stride and up.ptr == gate.ptr + 2 * w1.n;
    if (sc.decode(rows) and x.dtype == .bf16 and (x.stride == 0 or x.stride == D) and packed_gate_up and
        (x.ptr + rows * D * 2 <= gate.ptr or gate.ptr + rows * gate.stride * 2 <= x.ptr))
    {
        return pairedSharedGateUp(a, sc, s, l, rows, x.ptr, gate.ptr, a.kernels.shared_add);
    }
    try addLoraBf16(a, sc, s, l, .shexp_w1, rows, x, gate);
    try addLoraBf16(a, sc, s, l, .shexp_w3, rows, x, up);
}
pub fn addLoraSharedDown(a: *const Adapter, sc: Scratch, s: cuda.Stream, l: *const Layer, rows: u32, act: Input, partial: Output) !void {
    // At M=1 the ten output tiles reuse the 72 KiB A from cache. Larger
    // batches amortize the existing two launches and project A once per tile of rows.
    if (rows == 1 and !a.is_zero and act.dtype == .bf16 and act.stride == 0 and partial.stride == 0) {
        if (a.kernels.shared_down) |f| {
            try sc.check(rows);
            const w = l.get(.shexp_w2);
            // Separate CTAs independently read all of act while writing their output tile.
            if (act.ptr + w.k * 2 <= partial.ptr or partial.ptr + w.n * 4 <= act.ptr)
                return launch(f, s, .{ .x = D / 512 }, 640, .{ act.ptr, w.a, w.b, partial.ptr, a.lora_scale });
        }
    }
    try addLoraF32(a, sc, s, l, .shexp_w2, rows, act, partial);
}

test "pass control, extrapolation and bounded stream scratch" {
    var a: Adapter = undefined;
    a.is_zero = false;
    a.core_start = 24;
    a.core_end = 36;
    a.passes = 3;
    a.control = false;
    a.entries[0] = .{ .gs = 1, .gm = 0, .a = 0, .b = 0, .is_zero = false };
    a.entries[1] = a.entries[0];
    a.entries[1].gs = 2;
    try std.testing.expectError(error.BadLoopPass, a.entryFor(0));
    try std.testing.expectEqual(@as(u64, 2), (try a.entryFor(3)).gs);
    try std.testing.expect(a.layerFor(24, 0, .{ .depth = 2 }) == null);
    try std.testing.expect(a.layerFor(24, 1, .{ .depth = 2 }) != null);
    try std.testing.expect(a.layerFor(36, 0, .{}) == null);
    try std.testing.expect(a.layerFor(36, 0, .{ .depth = 2 }) != null);
    try std.testing.expect((try Scratch.bytes(2048)) == 4292608);
    try std.testing.expectError(error.BadLoopRows, Scratch.bytes(2049));
}

test "non-unit suh uses its reciprocal in the dual rotation" {
    var a: [128 * LR]f32 = @splat(0);
    var signs: [128]f16 = @splat(1);
    signs[1] = -2;
    a[LR] = 4;
    try fold(&a, &signs);
    try std.testing.expectEqual(@as(f32, -2 * 0.08838834764831845), a[0]);
    try std.testing.expectEqual(-a[0], a[LR]);
    signs[1] = 0;
    try std.testing.expectError(error.BadLoopRotation, fold(&a, &signs));
}

test "mapped adapter header releases its host allocations on close and error" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const header =
        \\{"gs":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}
    ;
    const prefix = std.mem.toBytes(std.mem.nativeToLittle(u64, header.len));
    try tmp.dir.writeFile(io, .{ .sub_path = "entry", .data = &(prefix ++ header.* ++ [_]u8{ 0, 0, 0, 0 }) });
    const path = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path, "entry" });
    defer gpa.free(path);
    try std.testing.checkAllAllocationFailures(gpa, struct {
        fn run(a: std.mem.Allocator, name: []const u8) !void {
            var f = try checkedFile(a, std.testing.io, name, 1);
            defer f.close(std.testing.io);
            try std.testing.expect(f.get("gs") != null);
        }
    }.run, .{path});
    try std.testing.expectError(error.BadLoopTensorCount, checkedFile(gpa, io, path, 2));
}

// Compare the outputs consumed by both base EXL3 linears and by gatherF32.
// The reference materializes corrected BF16 u and rotates each owner group
// separately. The fused path must also transpose owner rows into [group,row,K].
fn checkDecodeAttention(adapter: *const Adapter, d: *const cuda.Driver) !void {
    const gpa = std.testing.allocator;
    const max_rows = 16;
    const groups = local_groups;
    const k = shape(.wo_a).k;
    const uw = shape(.wo_b).localK();
    const qa = shape(.wq_a).n;
    const kv = shape(.wkv).n;
    const row_bytes = (qa + kv + groups * k + uw) * 2 + D * 4;
    const host = try gpa.alloc(u16, max_rows * groups * k);
    defer gpa.free(host);
    var prng = std.Random.DefaultPrng.init(1017);
    for (host) |*v| v.* = 0x3e00 | (prng.random().int(u16) & 0x81ff);
    var x = try cuda.DeviceBuffer.alloc(d, host.len * 2);
    defer x.free();
    try x.upload(0, std.mem.sliceAsBytes(host));
    var signs = try cuda.DeviceBuffer.alloc(d, groups * k * 2);
    defer signs.free();
    try signs.fill32(0xb8004000, null);
    var u = try cuda.DeviceBuffer.alloc(d, max_rows * uw * 2);
    defer u.free();
    var outputs = try cuda.DeviceBuffer.alloc(d, max_rows * row_bytes);
    defer outputs.free();
    const reference = try gpa.alloc(u8, outputs.len);
    defer gpa.free(reference);
    const actual = try gpa.alloc(u8, outputs.len);
    defer gpa.free(actual);
    var sc = try Scratch.init(d, max_rows);
    defer sc.deinit();
    const s: cuda.Stream = .{ .d = d, .handle = null };
    const l = &adapter.layers[adapter.core_start];
    for ([_]u32{ 1, 2, 3, 4, 8, 9, 12, 16 }) |rows| {
        const q = outputs.ptr;
        const key = q + rows * qa * 2;
        const xh = key + rows * kv * 2;
        const xb = xh + rows * groups * k * 2;
        const pa = xb + rows * uw * 2;
        for ([_]bool{ false, true }) |fused| {
            try outputs.fill32(0, null);
            try u.copyFrom(0, x.ptr, rows * uw * 2, null);
            const rot: RotateOutput = .{ .suh = signs.ptr, .xb = xb };
            if (fused) {
                try addLoraQkv(adapter, sc, s, l, rows, x.ptr, q, key);
                const p = try DecodeWo.project(adapter, sc, s, l, rows, x.ptr, .{ .suh = signs.ptr, .xb = xh });
                try p.rotate(u.ptr, rot);
                try p.add(pa);
            } else {
                try addLoraBf16(adapter, sc, s, l, .wq_a, rows, .{ .ptr = x.ptr }, .{ .ptr = q });
                try addLoraBf16(adapter, sc, s, l, .wkv, rows, .{ .ptr = x.ptr }, .{ .ptr = key });
                for (0..groups) |g| for (0..rows) |r| {
                    try launch(adapter.kernels.rotate, s, .{ .x = @intCast(k / 128) }, 128, .{ x.ptr + (r * groups + g) * k * 2, signs.ptr + g * k * 2, xh + (g * rows + r) * k * 2 });
                };
                try addLoraBf16(adapter, sc, s, l, .wo_a, rows, .{ .ptr = x.ptr }, .{ .ptr = u.ptr });
                try launch(adapter.kernels.rotate, s, .{ .x = @intCast(uw / 128), .y = rows }, 128, .{ u.ptr, rot.suh, rot.xb });
                try addLoraF32(adapter, sc, s, l, .wo_b, rows, .{ .ptr = u.ptr }, .{ .ptr = pa });
            }
            try outputs.download(0, (if (fused) actual else reference)[0 .. rows * row_bytes]);
        }
        try std.testing.expectEqualSlices(u8, reference[0 .. rows * row_bytes], actual[0 .. rows * row_bytes]);
    }
}

// Exercise the real call sites. Compare FP32 RMS stats as well as BF16
// outputs so that BF16 rounding cannot hide a change to the reduction tree.
fn checkBatchNorm(adapter: *const Adapter, d: *const cuda.Driver) !void {
    const rows = 4;
    const row_bytes = HC * D * 2;
    const state_bytes = rows * row_bytes;
    const gpa = std.testing.allocator;
    var sc = try Scratch.init(d, rows);
    defer sc.deinit();
    var buf = try cuda.DeviceBuffer.alloc(d, 3 * state_bytes);
    defer buf.free();
    const inputs = try gpa.alloc(u16, 2 * rows * HC * D);
    defer gpa.free(inputs);
    var prng = std.Random.DefaultPrng.init(220);
    for (inputs) |*v| v.* = 0x3e00 | (prng.random().int(u16) & 0x81ff);
    try buf.upload(0, std.mem.sliceAsBytes(inputs));
    const anchor = buf.ptr;
    const state = anchor + state_bytes;
    const out = state + state_bytes;
    const s: cuda.Stream = .{ .d = d, .handle = null };
    const params: LoopRunParams = .{ .depth = 2, .cd_omega = 0.3 };
    const batch = try gpa.alloc(u8, state_bytes);
    defer gpa.free(batch);
    const one = try gpa.alloc(u8, row_bytes);
    defer gpa.free(one);
    var stats: [rows][HC * 3]f32 = undefined;
    var serial_stats: [HC * 3]f32 = undefined;
    for ([_]usize{ 1, 2, 0 }) |pass| {
        if (pass != 0 and (try adapter.entryFor(pass)).is_zero) continue;
        if (pass == 0) {
            try applyLoopCd(adapter, s, params, rows, state, anchor, out);
        } else {
            try applyEntry(adapter, sc, s, pass, rows, anchor, state, out);
            try sc.buf.download(sc.stats - sc.buf.ptr, std.mem.asBytes(&stats));
        }
        try buf.download(2 * state_bytes, batch);
        for (0..rows) |r| {
            const off = r * row_bytes;
            if (pass == 0) {
                try applyLoopCd(adapter, s, params, 1, state + off, anchor + off, out);
            } else {
                try applyEntry(adapter, sc, s, pass, 1, anchor + off, state + off, out);
                try sc.buf.download(sc.stats - sc.buf.ptr, std.mem.asBytes(&serial_stats));
                try std.testing.expectEqualSlices(f32, &stats[r], &serial_stats);
            }
            try buf.download(2 * state_bytes, one);
            try std.testing.expectEqualSlices(u8, batch[off..][0..row_bytes], one);
        }
    }
}

test "real adapter shards preserve fused attention and serial decode normalization" {
    const dir = std.c.getenv("TF_DS_LOOP_DIR") orelse return error.SkipZigTest;
    const fatbin = std.c.getenv("TF_DS_LOOP_TEST_FATBIN") orelse return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;
    const image = try std.Io.Dir.cwd().readFileAllocOptions(io, std.mem.span(fatbin), a, .limited(8 << 20), .@"16", null);
    defer a.free(image);
    var d = try cuda.Driver.open();
    defer d.close();
    var ctx = try cuda.Context.init(&d, 0);
    defer ctx.deinit();

    const width = shape(.wo_b).localK();
    var signs = try cuda.DeviceBuffer.alloc(&d, width * 2);
    defer signs.free();
    // Two FP16 ones per 32-bit word.
    try signs.fill32(0x3c003c00, null);
    const Linear = struct { k: usize = shape(.wo_b).localK(), n: usize, suh: u64 };
    const Layout = struct { groups: usize = local_groups, wo_a: [local_groups]Linear, wo_b: Linear };
    const layout: Layout = .{
        .wo_a = @splat(.{ .n = shape(.wo_a).n, .suh = signs.ptr }),
        .wo_b = .{ .n = D, .suh = signs.ptr },
    };
    var layers: [layer_count]Layout = @splat(layout);
    for (0..2) |rank| {
        const opt = rank == 1;
        var adapter = try loadDir(a, io, &d, std.mem.span(dir), rank, 2, .{ .fuse = opt, .tile_entry = opt, .row_norm = opt }, image);
        defer adapter.deinit();
        // Fail after allocating rotation staging and processing one full layer, then retry.
        layers[adapter.core_start + 1].groups = 0;
        try std.testing.expectError(error.BadLoopRotation, prepareRotations(&adapter, a, &layers));
        layers[adapter.core_start + 1] = layout;
        try prepareRotations(&adapter, a, &layers);
        try checkDecodeAttention(&adapter, &d);
        if (opt and !adapter.control and !adapter.is_zero) try checkBatchNorm(&adapter, &d);
    }
}
