//! Owned host blocks use the allocating pool's alignment. Foreign resources
//! pin an origin, not a contiguous slice: the exporter may have gaps.
const std = @import("std");
const External = @import("../resource.zig").External;

pub const CpuStorage = union(enum) {
    owned: []align(64) u8,
    external: struct { origin: [*]const u8, lifetime: External },

    pub fn allocate(allocator: std.mem.Allocator, size: usize) !CpuStorage {
        return .{ .owned = try allocator.alignedAlloc(u8, .@"64", size) };
    }

    pub fn origin(self: *const CpuStorage) [*]const u8 {
        return switch (self.*) {
            .owned => |bytes| bytes.ptr,
            .external => |resource| resource.origin,
        };
    }

    pub fn writable(self: *const CpuStorage) bool {
        return switch (self.*) {
            .owned => true,
            .external => |resource| resource.lifetime.writable,
        };
    }

    pub fn deinit(self: *CpuStorage, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .owned => |bytes| allocator.free(bytes),
            .external => |resource| resource.lifetime.release(),
        }
    }
};
