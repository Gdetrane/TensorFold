const std = @import("std");
const builtin = @import("builtin");
const linux = std.os.linux;

/// Ask Linux to reclaim clean pages from the whole file after its last buffered read.
pub fn evictPageCache(fd: std.posix.fd_t) void {
    if (builtin.os.tag == .linux) _ = linux.fadvise(fd, 0, 0, linux.POSIX_FADV.DONTNEED);
}

/// Read a startup file into owned memory and release its cached copy.
pub fn readFileAllocAndEvict(io: std.Io, path: []const u8, gpa: std.mem.Allocator, limit: std.Io.Limit) ![]u8 {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    defer evictPageCache(file.handle);
    var reader = file.reader(io, &.{});
    return reader.interface.allocRemaining(gpa, limit) catch |err| switch (err) {
        error.ReadFailed => return reader.err.?,
        else => return err,
    };
}

test "evictPageCache drops resident pages after a buffered read" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try tmp.dir.createFile(io, "weights", .{ .read = true });
    defer file.close(io);
    var pages: [16]u8 = undefined;
    const bytes = try std.testing.allocator.alloc(u8, pages.len * std.heap.pageSize());
    defer std.testing.allocator.free(bytes);
    @memset(bytes, 0xa5);
    try file.writeStreamingAll(io, bytes);
    try file.sync(io);

    // Observe residency without faulting in or pinning any pages through the mapping.
    const map = try std.posix.mmap(null, bytes.len, .{ .READ = true }, .{ .TYPE = .PRIVATE }, file.handle, 0);
    defer std.posix.munmap(map);
    // Some filesystems (e.g. tmpfs) retain clean pages even with working advice.
    _ = linux.fadvise(file.handle, 0, 0, linux.POSIX_FADV.DONTNEED);
    try std.posix.mincore(map.ptr, map.len, &pages);
    for (pages) |p| if (p & 1 != 0) return error.SkipZigTest;

    try std.testing.expectEqual(bytes.len, try file.readPositionalAll(io, bytes, 0));
    try std.posix.mincore(map.ptr, map.len, &pages);
    for (pages) |p| try std.testing.expect(p & 1 != 0);
    evictPageCache(file.handle);
    try std.posix.mincore(map.ptr, map.len, &pages);
    for (pages) |p| try std.testing.expect(p & 1 == 0);
}

test "evictPageCache tolerates pipes, sockets and invalid descriptors" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    var pipe: [2]std.posix.fd_t = undefined;
    try std.testing.expectEqual(0, linux.pipe(&pipe));
    defer _ = linux.close(pipe[0]);
    defer _ = linux.close(pipe[1]);
    evictPageCache(pipe[0]);
    evictPageCache(pipe[1]);
    var sockets: [2]std.posix.fd_t = undefined;
    try std.testing.expectEqual(0, linux.socketpair(linux.AF.UNIX, linux.SOCK.STREAM, 0, &sockets));
    defer _ = linux.close(sockets[0]);
    defer _ = linux.close(sockets[1]);
    evictPageCache(sockets[0]);
    evictPageCache(-1);
}

test "evictPageCache preserves memfd contents" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const fd = linux.memfd_create("weights", linux.MFD.CLOEXEC);
    if (linux.errno(fd) == .NOSYS) return error.SkipZigTest;
    try std.testing.expectEqual(linux.E.SUCCESS, linux.errno(fd));
    const file: std.Io.File = .{ .handle = @intCast(fd), .flags = .{ .nonblocking = false } };
    defer file.close(std.testing.io);
    try file.writeStreamingAll(std.testing.io, "weights");
    evictPageCache(file.handle);
    var bytes: [7]u8 = undefined;
    try std.testing.expectEqual(bytes.len, try file.readPositionalAll(std.testing.io, &bytes, 0));
    try std.testing.expectEqualStrings("weights", &bytes);
}
