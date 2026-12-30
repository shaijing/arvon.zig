//! Types shared by storage, transfers, and borrowed views. These declarations
//! are independent of device runtime loading and allocation.
const std = @import("std");

pub const Error = error{ CudaUnavailable, CudaFailure, MetalUnavailable, MetalFailure, DeviceMismatch, InvalidOperation, Overflow, OutOfMemory };

/// Kernels specialize on the tag. Placement also checks the device ordinal.
pub const Backend = std.meta.Tag(DeviceLocation);

pub const DeviceLocation = union(enum) {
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
        var parts = std.mem.splitScalar(u8, name, ':');
        const kind = std.meta.stringToEnum(Backend, parts.first()) orelse return null;
        const index = if (parts.next()) |value| blk: {
            if (kind == .cpu or parts.next() != null) return null;
            for (value) |c| if (!std.ascii.isDigit(c)) return null;
            break :blk std.fmt.parseInt(u31, value, 10) catch return null;
        } else 0;
        return switch (kind) {
            .cpu => .cpu,
            inline else => |tag| @unionInit(DeviceLocation, @tagName(tag), index),
        };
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
