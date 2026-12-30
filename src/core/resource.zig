//! Types shared by storage, transfers, and borrowed views. These declarations
//! are independent of device runtime loading and allocation.
const std = @import("std");

pub const Error = error{ CudaUnavailable, CudaFailure, MetalUnavailable, MetalFailure, DeviceMismatch, InvalidOperation, Overflow, OutOfMemory };
pub const Backend = enum { cpu, cuda, metal };
pub const DeviceLocation = union(Backend) {
    cpu,
    cuda: u32,
    metal: u32,

    pub fn backend(self: DeviceLocation) Backend {
        return std.meta.activeTag(self);
    }

    pub fn resident(self: DeviceLocation) bool {
        return self != .cpu;
    }

    pub fn eql(self: DeviceLocation, other: DeviceLocation) bool {
        return std.meta.eql(self, other);
    }

    pub fn parse(name: []const u8) ?DeviceLocation {
        if (std.mem.eql(u8, name, "cpu")) return .cpu;
        var parts = std.mem.splitScalar(u8, name, ':');
        const kind = parts.first();
        const index = if (parts.next()) |value| blk: {
            for (value) |c| if (!std.ascii.isDigit(c)) return null;
            break :blk std.fmt.parseInt(u31, value, 10) catch return null;
        } else 0;
        if (parts.next() != null) return null;
        if (std.mem.eql(u8, kind, "cuda")) return .{ .cuda = index };
        if (std.mem.eql(u8, kind, "metal")) return .{ .metal = index };
        return null;
    }
};

pub const External = struct {
    context: *anyopaque,
    writable: bool,
    deleter: *const fn (*anyopaque) void,

    pub fn release(self: External) void {
        self.deleter(self.context);
    }
};
