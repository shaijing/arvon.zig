//! Shared backing lifetime. The owner releases a resource exactly once.
//! Dtype, shape and strides belong to individual descriptors.
const std = @import("std");
const device = @import("device.zig");
pub const CpuStorage = @import("storage/cpu.zig").CpuStorage;
pub const CudaStorage = @import("storage/cuda.zig").CudaStorage;
pub const MetalStorage = @import("storage/metal.zig").MetalStorage;

pub const External = struct {
    context: *anyopaque,
    writable: bool,
    deleter: *const fn (*anyopaque) void,

    pub fn release(self: External) void {
        self.deleter(self.context);
    }
};

pub const Storage = union(enum) {
    pub const Resource = External;
    cpu: CpuStorage,
    cuda: CudaStorage,
    metal: MetalStorage,

    pub fn allocate(allocator: std.mem.Allocator, n: usize) !Storage {
        return .{ .cpu = try CpuStorage.allocate(allocator, n) };
    }

    pub fn borrow(origin: [*]const u8, resource: External) Storage {
        return .{ .cpu = .{ .external = .{ .origin = origin, .lifetime = resource } } };
    }

    pub fn borrowDevice(buf: device.Buffer, resource: External) Storage {
        return switch (buf.location) {
            .cpu => unreachable,
            .cuda => .{ .cuda = .{ .buffer = buf, .external = resource } },
            .metal => .{ .metal = .{ .buffer = buf, .external = resource } },
        };
    }

    pub fn location(self: *const Storage) device.DeviceLocation {
        return if (self.buffer()) |buf| buf.location else .cpu;
    }

    pub fn buffer(self: *const Storage) ?device.Buffer {
        return switch (self.*) {
            .cpu => null,
            inline .cuda, .metal => |resource| resource.buffer,
        };
    }

    pub fn writable(self: *const Storage) bool {
        return switch (self.*) {
            inline else => |*s| s.writable(),
        };
    }

    pub fn deinit(self: *Storage, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .cpu => |*s| s.deinit(allocator),
            inline .cuda, .metal => |*s| s.deinit(),
        }
        self.* = undefined;
    }
};

test "owned CPU memory and external host and device lifetimes" {
    var owned = try Storage.allocate(std.testing.allocator, 17);
    defer owned.deinit(std.testing.allocator);
    try std.testing.expect(owned.writable());
    try std.testing.expectEqual(17, owned.cpu.owned.len);
    try std.testing.expectEqual(0, @intFromPtr(owned.cpu.origin()) % 64);
    const Owner = struct {
        releases: usize = 0,
        fn release(raw: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.releases += 1;
        }
    };
    var owner: Owner = .{};
    const external = External{ .context = &owner, .writable = false, .deleter = Owner.release };
    var host = Storage.borrow(owned.cpu.origin(), external);
    try std.testing.expect(!host.writable() and host.location() == .cpu);
    host.deinit(std.testing.allocator);
    for ([_]device.DeviceLocation{ .{ .cuda = 0 }, .{ .metal = 1 } }) |location| {
        var other = Storage.borrowDevice(.{ .handle = &owner, .size = 0, .location = location }, external);
        try std.testing.expect(!other.writable() and other.location().eql(location));
        other.deinit(std.testing.allocator);
    }
    try std.testing.expectEqual(3, owner.releases);
}
