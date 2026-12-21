//! One device's primary context, the one CUDA's runtime and PyTorch share, made current on the calling thread.

const std = @import("std");
const abi = @import("abi.zig");
const Driver = @import("driver.zig").Driver;
const Error = @import("driver.zig").Error;

pub const Context = struct {
    d: *const Driver,
    device: abi.Device,
    handle: abi.Context,

    pub fn init(d: *const Driver, ordinal: c_int) Error!Context {
        var dev: abi.Device = 0;
        try d.check(d.api.cuDeviceGet(&dev, ordinal), "cuDeviceGet");
        var ctx: abi.Context = null;
        try d.check(d.api.cuDevicePrimaryCtxRetain(&ctx, dev), "cuDevicePrimaryCtxRetain");
        errdefer _ = d.api.cuDevicePrimaryCtxRelease_v2(dev);
        try d.check(d.api.cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
        return .{ .d = d, .device = dev, .handle = ctx };
    }

    /// Waits for all work, then drops this retain; resources made in it must be released first.
    pub fn deinit(self: *Context) void {
        _ = self.d.api.cuCtxSynchronize();
        _ = self.d.api.cuDevicePrimaryCtxRelease_v2(self.device);
        self.* = undefined;
    }

    /// Makes the context current on another thread before it calls the driver.
    pub fn makeCurrent(self: *const Context) Error!void {
        try self.d.check(self.d.api.cuCtxSetCurrent(self.handle), "cuCtxSetCurrent");
    }

    pub fn synchronize(self: *const Context) Error!void {
        try self.d.check(self.d.api.cuCtxSynchronize(), "cuCtxSynchronize");
    }

    pub fn attribute(self: *const Context, a: abi.DeviceAttribute) Error!c_int {
        var v: c_int = 0;
        try self.d.check(self.d.api.cuDeviceGetAttribute(&v, a, self.device), "cuDeviceGetAttribute");
        return v;
    }

    /// Compute capability as 10 * major + minor (GB10: 121).
    pub fn capability(self: *const Context) Error!u32 {
        const major = try self.attribute(.compute_capability_major);
        const minor = try self.attribute(.compute_capability_minor);
        return @intCast(10 * major + minor);
    }

    pub fn name(self: *const Context, buf: []u8) Error![]const u8 {
        if (buf.len < 2) return error.Invalid;
        try self.d.check(self.d.api.cuDeviceGetName(buf.ptr, @intCast(buf.len), self.device), "cuDeviceGetName");
        return std.mem.sliceTo(buf, 0);
    }

    pub const L2Reservation = struct {
        api: abi.L2Api,
        previous: usize,
        bytes: usize,

        pub fn reset(self: L2Reservation) void {
            _ = self.api.cuCtxResetPersistingL2Cache();
        }

        pub fn release(self: L2Reservation) void {
            self.reset();
            _ = self.api.cuCtxSetLimit(.persisting_l2_cache_size, self.previous);
        }
    };

    /// Call once outside capture. MPS, unsupported devices and missing exports
    /// leave the model on the normal cache policy. Respect driver clamping.
    pub fn reserveL2(self: *const Context, requested: usize) ?L2Reservation {
        var lib = self.d.lib;
        return self.reserveWith(abi.L2Api.load(&lib) orelse return null, requested);
    }

    fn reserveWith(self: *const Context, api: abi.L2Api, requested: usize) ?L2Reservation {
        var capacity: c_int = 0;
        var window: c_int = 0;
        const get = self.d.api.cuDeviceGetAttribute;
        if (requested == 0 or get(&capacity, .max_persisting_l2_cache_size, self.device) != abi.success or capacity <= 0) return null;
        if (get(&window, .max_access_policy_window_size, self.device) != abi.success or window <= 0) return null;
        const bytes = @min(requested, @as(usize, @intCast(capacity)), @as(usize, @intCast(window)));
        var previous: usize = 0;
        if (api.cuCtxGetLimit(&previous, .persisting_l2_cache_size) != abi.success) return null;
        if (api.cuCtxSetLimit(.persisting_l2_cache_size, bytes) != abi.success) return null;
        var actual: usize = 0;
        if (api.cuCtxGetLimit(&actual, .persisting_l2_cache_size) != abi.success or actual == 0) {
            _ = api.cuCtxSetLimit(.persisting_l2_cache_size, previous);
            return null;
        }
        return .{ .api = api, .previous = previous, .bytes = @min(bytes, actual) };
    }

    pub const MemInfo = struct { free: usize, total: usize };

    pub fn memInfo(self: *const Context) Error!MemInfo {
        var m: MemInfo = .{ .free = 0, .total = 0 };
        try self.d.check(self.d.api.cuMemGetInfo_v2(&m.free, &m.total), "cuMemGetInfo");
        return m;
    }
};

test "L2 is optional and reservations respect both caps and restore the context limit" {
    const Mock = struct {
        var maximum: c_int = 0;
        var limit: usize = 0;
        var resets: u32 = 0;
        pub fn lookup(_: @This(), comptime T: type, _: [:0]const u8) ?T {
            return null;
        }
        fn attr(dst: *c_int, key: abi.DeviceAttribute, _: abi.Device) callconv(.c) c_int {
            dst.* = if (key == .max_persisting_l2_cache_size) maximum else 3 << 20;
            return 0;
        }
        fn get(dst: *usize, _: abi.Limit) callconv(.c) c_int {
            dst.* = limit;
            return 0;
        }
        fn set(_: abi.Limit, value: usize) callconv(.c) c_int {
            limit = value;
            return 0;
        }
        fn reset() callconv(.c) c_int {
            resets += 1;
            return 0;
        }
    };
    try std.testing.expect(abi.L2Api.load(Mock{}) == null);
    var driver: Driver = undefined;
    driver.api.cuDeviceGetAttribute = Mock.attr;
    const ctx: Context = .{ .d = &driver, .device = 0, .handle = null };
    var api: abi.L2Api = undefined;
    api.cuCtxGetLimit = Mock.get;
    api.cuCtxSetLimit = Mock.set;
    api.cuCtxResetPersistingL2Cache = Mock.reset;
    try std.testing.expect(ctx.reserveWith(api, 4 << 20) == null);
    for ([_]c_int{ 2, 18 }, [_]usize{ 2, 3 }) |cap, want| {
        Mock.maximum = cap << 20;
        const reservation = ctx.reserveWith(api, 4 << 20).?;
        try std.testing.expectEqual(want << 20, reservation.bytes);
        try std.testing.expectEqual(reservation.bytes, Mock.limit);
        reservation.release();
        try std.testing.expectEqual(0, Mock.limit);
    }
    try std.testing.expectEqual(2, Mock.resets);
}
