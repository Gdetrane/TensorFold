//! Streams and events: ordering, waits and GPU-side timing.

const std = @import("std");
const abi = @import("abi.zig");
const Driver = @import("driver.zig").Driver;
const Error = @import("driver.zig").Error;

pub const Stream = struct {
    d: *const Driver,
    handle: abi.Stream,

    l2: ?*const abi.L2Api = null,

    fn l2Api(self: Stream) ?abi.L2Api {
        if (self.l2) |api| return api.*;
        var lib = self.d.lib;
        return abi.L2Api.load(&lib);
    }

    fn windowValue(ptr: abi.DevicePtr, bytes: usize, hit_ratio: f32) abi.StreamAttrValue {
        var value: abi.StreamAttrValue = .{ .pad = @splat(0) };
        value.access_policy_window = .{
            .base_ptr = ptr,
            .num_bytes = bytes,
            .hit_ratio = hit_ratio,
            .hit_prop = if (bytes == 0) .normal else .persisting,
        };
        return value;
    }

    /// Attribute changes are host operations. Never attempt one in a capture,
    /// including when unwinding a failed or invalidated capture.
    pub fn setL2PersistWindow(self: Stream, ptr: abi.DevicePtr, bytes: usize, hit_ratio: f32) bool {
        if (!(hit_ratio >= 0 and hit_ratio <= 1) or (bytes != 0 and ptr == 0)) return false;
        const api = self.l2Api() orelse return false;
        var capture: abi.CaptureStatus = .none;
        if (self.d.api.cuStreamIsCapturing(self.handle, &capture) != abi.success or capture != .none) return false;
        const value = windowValue(ptr, bytes, hit_ratio);
        return api.cuStreamSetAttribute(self.handle, .access_policy_window, &value) == abi.success;
    }

    pub fn clearL2PersistWindow(self: Stream) bool {
        return self.setL2PersistWindow(0, 0, 0);
    }

    /// Replay takes attributes from the nodes. Apply the same window after
    /// endCapture and before instantiate, skipping copies, events and barriers.
    pub fn graphL2PersistWindow(self: Stream, nodes: []const abi.GraphNode, ptr: abi.DevicePtr, bytes: usize) void {
        const api = self.l2Api() orelse return;
        const value = windowValue(ptr, bytes, 1);
        for (nodes) |node| {
            var kind: c_uint = undefined;
            if (api.cuGraphNodeGetType(node, &kind) == abi.success and kind == 0) // CU_GRAPH_NODE_TYPE_KERNEL
                _ = api.cuGraphKernelNodeSetAttribute(node, .access_policy_window, &value);
        }
    }

    /// Bind a model's plain-launch kernel table to cuLaunchKernelEx. Only use
    /// for launch-only functions (loop and tree_gpu.run). The model arena
    /// owns both this private dispatch table and each original function.
    /// No driver-global hook, lookup or flag check on ordinary launches.
    pub const Pdl = struct {
        const Function = @import("module.zig").Function;
        const Module = @import("module.zig").Module;
        const Params = ?[*]?*anyopaque;
        driver: Driver,
        arena: std.mem.Allocator,

        pub fn init(arena: std.mem.Allocator, module: Module, symbol: [:0]const u8) !?*Pdl {
            // A stale image must never get the launch attribute without a wait.
            var ptr: u64 = 0;
            var len: usize = 0;
            const d = module.d;
            if (d.api.cuModuleGetGlobal_v2(&ptr, &len, module.handle, symbol) != abi.success or len != 4) {
                std.log.warn("CUDA: missing {s}, using ordinary launches", .{symbol});
                return null;
            }
            const self = try arena.create(Pdl);
            self.* = .{ .driver = d.*, .arena = arena };
            self.driver.api.cuLaunchKernel = launch;
            const on: u32 = 1;
            try d.check(d.api.cuMemcpyHtoD_v2(ptr, &on, 4), "enable PDL");
            return self;
        }

        pub fn bind(self: *Pdl, f: *Function) !void {
            const original = try self.arena.create(Function);
            original.* = f.*;
            f.* = .{ .d = &self.driver, .handle = @ptrCast(original) };
        }

        // Only this trampoline receives a bound handle. Pass the original
        // CUfunction, parameter addresses and launch geometry to the driver.
        fn launch(handle: abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint, shared: c_uint, stream: abi.Stream, args: Params, extra: Params) callconv(.c) abi.Result {
            const f: *const Function = @ptrCast(@alignCast(handle.?));
            var attrs = [_]abi.LaunchAttribute{.{ .id = .programmatic_stream_serialization, .value = .{ .pad = @splat(0) } }};
            attrs[0].value.int = 1;
            const config: abi.LaunchConfig = .{
                .grid_x = gx,
                .grid_y = gy,
                .grid_z = gz,
                .block_x = bx,
                .block_y = by,
                .block_z = bz,
                .shared_bytes = shared,
                .stream = stream,
                .attrs = &attrs,
                .num_attrs = 1,
            };
            return f.d.api.cuLaunchKernelEx(&config, f.handle, args, extra);
        }
    };

    /// A non-blocking stream never waits on the legacy default stream (what every engine stream should be).
    pub fn init(d: *const Driver, non_blocking: bool) Error!Stream {
        var s: abi.Stream = null;
        try d.check(d.api.cuStreamCreate(&s, if (non_blocking) abi.stream_non_blocking else 0), "cuStreamCreate");
        return .{ .d = d, .handle = s };
    }

    /// A non-blocking stream at the device's highest scheduling priority (numerically smallest value from
    /// cuCtxGetStreamPriorityRange), used so short side-stream pipelines are not starved behind large grids.
    pub fn initHighPriority(d: *const Driver, non_blocking: bool) Error!Stream {
        var least: c_int = 0;
        var greatest: c_int = 0;
        try d.check(d.api.cuCtxGetStreamPriorityRange(&least, &greatest), "cuCtxGetStreamPriorityRange");
        var s: abi.Stream = null;
        try d.check(
            d.api.cuStreamCreateWithPriority(&s, if (non_blocking) abi.stream_non_blocking else 0, greatest),
            "cuStreamCreateWithPriority",
        );
        return .{ .d = d, .handle = s };
    }

    pub fn deinit(self: *Stream) void {
        _ = self.d.api.cuStreamDestroy_v2(self.handle);
        self.* = undefined;
    }

    pub fn synchronize(self: Stream) Error!void {
        try self.d.check(self.d.api.cuStreamSynchronize(self.handle), "cuStreamSynchronize");
    }

    /// True once every queued item has finished.
    pub fn done(self: Stream) Error!bool {
        self.d.check(self.d.api.cuStreamQuery(self.handle), "cuStreamQuery") catch |e| switch (e) {
            error.NotReady => return false,
            else => return e,
        };
        return true;
    }

    pub fn wait(self: Stream, event: Event) Error!void {
        try self.d.check(self.d.api.cuStreamWaitEvent(self.handle, event.handle, 0), "cuStreamWaitEvent");
    }
};

pub const Event = struct {
    d: *const Driver,
    handle: abi.Event,

    /// Timing events cost a little more to record; ordering-only events skip the timestamp.
    pub fn init(d: *const Driver, timing: bool) Error!Event {
        var e: abi.Event = null;
        try d.check(d.api.cuEventCreate(&e, if (timing) 0 else abi.event_disable_timing), "cuEventCreate");
        return .{ .d = d, .handle = e };
    }

    pub fn deinit(self: *Event) void {
        _ = self.d.api.cuEventDestroy_v2(self.handle);
        self.* = undefined;
    }

    pub fn record(self: Event, stream: Stream) Error!void {
        try self.d.check(self.d.api.cuEventRecord(self.handle, stream.handle), "cuEventRecord");
    }

    pub fn synchronize(self: Event) Error!void {
        try self.d.check(self.d.api.cuEventSynchronize(self.handle), "cuEventSynchronize");
    }

    pub fn done(self: Event) Error!bool {
        self.d.check(self.d.api.cuEventQuery(self.handle), "cuEventQuery") catch |e| switch (e) {
            error.NotReady => return false,
            else => return e,
        };
        return true;
    }

    /// Milliseconds between two recorded timing events (about 0.5 us resolution).
    pub fn elapsedMs(start: Event, end: Event) Error!f32 {
        var ms: f32 = 0;
        try start.d.check(start.d.api.cuEventElapsedTime(&ms, start.handle, end.handle), "cuEventElapsedTime");
        return ms;
    }
};

test "L2 hints are outside capture, cleared, and assigned only to graph kernels" {
    const Mock = struct {
        var status: abi.CaptureStatus = .none;
        var stream_sets: usize = 0;
        var graph_sets: usize = 0;
        var last: abi.AccessPolicyWindow = undefined;

        fn capturing(_: abi.Stream, dst: *abi.CaptureStatus) callconv(.c) c_int {
            dst.* = status;
            return 0;
        }
        fn set(_: abi.Stream, id: abi.LaunchAttributeId, val: *const abi.StreamAttrValue) callconv(.c) c_int {
            if (id != .access_policy_window) return 1;
            last = val.access_policy_window;
            stream_sets += 1;
            return 0;
        }
        fn kind(node: abi.GraphNode, out: *c_uint) callconv(.c) c_int {
            out.* = if (@intFromPtr(node) == 1) 0 else 1;
            return 0;
        }
        fn graph(_: abi.GraphNode, id: abi.LaunchAttributeId, val: *const abi.LaunchAttributeValue) callconv(.c) c_int {
            if (id == .access_policy_window and val.access_policy_window.num_bytes == 1024) graph_sets += 1;
            return 0;
        }
    };
    var driver: Driver = undefined;
    driver.api.cuStreamIsCapturing = Mock.capturing;
    var api: abi.L2Api = undefined;
    api.cuStreamSetAttribute = Mock.set;
    api.cuGraphNodeGetType = Mock.kind;
    api.cuGraphKernelNodeSetAttribute = Mock.graph;
    const s: Stream = .{ .d = &driver, .handle = null, .l2 = &api };
    try std.testing.expect(!s.setL2PersistWindow(0, 1024, 1));
    try std.testing.expect(!s.setL2PersistWindow(256, 1024, std.math.nan(f32)));
    try std.testing.expect(s.setL2PersistWindow(256, 1024, 0.75));
    try std.testing.expectEqual(abi.AccessPolicyWindow{ .base_ptr = 256, .num_bytes = 1024, .hit_ratio = 0.75, .hit_prop = .persisting }, Mock.last);
    for ([_]abi.CaptureStatus{ .active, .invalidated }) |status| {
        Mock.status = status;
        try std.testing.expect(!s.clearL2PersistWindow());
        try std.testing.expect(!s.setL2PersistWindow(256, 1024, 1));
    }
    Mock.status = .none;
    s.graphL2PersistWindow(&.{ @ptrFromInt(1), @ptrFromInt(2) }, 256, 1024);
    try std.testing.expectEqual(1, Mock.graph_sets);
    try std.testing.expect(s.clearL2PersistWindow());
    try std.testing.expectEqual(2, Mock.stream_sets);
    try std.testing.expectEqual(abi.AccessPolicyWindow{}, Mock.last);
}

test "PDL binding preserves plain launches and forwards only opted-in functions through LaunchKernelEx" {
    const Mock = struct {
        var plain: usize = 0;
        var extended: usize = 0;
        fn normal(_: abi.Function, _: u32, _: u32, _: u32, _: u32, _: u32, _: u32, _: u32, _: abi.Stream, _: Stream.Pdl.Params, _: Stream.Pdl.Params) callconv(.c) c_int {
            plain += 1;
            return 0;
        }
        fn ex(c: *const abi.LaunchConfig, f: abi.Function, args: Stream.Pdl.Params, _: Stream.Pdl.Params) callconv(.c) c_int {
            if (@intFromPtr(f) != 8 or @intFromPtr(c.stream) != 16 or c.num_attrs != 1 or c.attrs.?[0].id != .programmatic_stream_serialization or c.attrs.?[0].value.int != 1) return 1;
            if (c.grid_x != 3 or c.grid_y != 4 or c.grid_z != 5 or c.block_x != 32 or c.block_y != 2 or c.block_z != 1 or c.shared_bytes != 128) return 1;
            if (@as(*const u32, @ptrCast(@alignCast(args.?[0].?))).* != 42) return 1;
            extended += 1;
            return 0;
        }
        fn global(ptr: *u64, len: *usize, _: abi.Module, _: [*:0]const u8) callconv(.c) c_int {
            ptr.* = 256;
            len.* = 4;
            return 0;
        }
        fn upload(ptr: u64, data: ?*const anyopaque, len: usize) callconv(.c) c_int {
            return if (ptr == 256 and len == 4 and @as(*const u32, @ptrCast(@alignCast(data))).* == 1) 0 else 1;
        }
    };
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var driver: Driver = undefined;
    driver.api.cuLaunchKernel = Mock.normal;
    driver.api.cuLaunchKernelEx = Mock.ex;
    driver.api.cuModuleGetGlobal_v2 = Mock.global;
    driver.api.cuMemcpyHtoD_v2 = Mock.upload;
    const s: Stream = .{ .d = &driver, .handle = @ptrFromInt(16) };
    const f: Stream.Pdl.Function = .{ .d = &driver, .handle = @ptrFromInt(8) };
    var opted = f;
    const pdl = (try Stream.Pdl.init(arena.allocator(), .{ .d = &driver, .handle = null }, "tf_loop_pdl")).?;
    try pdl.bind(&opted);
    const kernel = @import("launch.zig");
    var args: kernel.Args = .{};
    args.add(@as(u32, 42));
    for ([_]Stream.Pdl.Function{ opted, f }) |fun|
        try kernel.launch(fun, .{ .grid = .{ .x = 3, .y = 4, .z = 5 }, .block = .{ .x = 32, .y = 2 }, .shared = 128 }, s, &args);
    try std.testing.expectEqual(1, Mock.plain);
    try std.testing.expectEqual(1, Mock.extended);
}
