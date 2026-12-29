//! Tensor backing lifetime, independent of the layout and frontend. Owned
//! buffers are contiguous. External memory may be strided, so only the view
//! can describe its address range; storage holds the resource that pins it.
const std = @import("std");

pub const Storage = union(enum) {
    owned: []u8,
    external: struct {
        context: *anyopaque,
        writable: bool,
        release: *const fn (*anyopaque) void,
    },

    pub fn allocate(allocator: std.mem.Allocator, n: usize) !Storage {
        return .{ .owned = try allocator.alloc(u8, n) };
    }

    /// Transfer responsibility for releasing an external resource. The
    /// context address must remain valid until the owner's deinit call.
    pub fn fromExternal(context: *anyopaque, can_write: bool, release: *const fn (*anyopaque) void) Storage {
        return .{ .external = .{ .context = context, .writable = can_write, .release = release } };
    }

    pub fn writable(self: *const Storage) bool {
        return switch (self.*) {
            .owned => true,
            .external => |resource| resource.writable,
        };
    }

    pub fn deinit(self: *Storage, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .owned => |data| allocator.free(data),
            .external => |resource| resource.release(resource.context),
        }
        self.* = undefined;
    }
};

test "owned storage uses the caller allocator and external storage calls its deleter" {
    var owned = try Storage.allocate(std.testing.allocator, 17);
    defer owned.deinit(std.testing.allocator);
    try std.testing.expect(owned.writable());
    try std.testing.expectEqual(17, owned.owned.len);
    const Owner = struct {
        releases: usize = 0,
        fn release(raw: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.releases += 1;
        }
    };
    var owner: Owner = .{};
    var borrowed = Storage.fromExternal(&owner, false, Owner.release);
    try std.testing.expect(!borrowed.writable());
    try std.testing.expectEqual(0, owner.releases);
    borrowed.deinit(std.testing.allocator);
    try std.testing.expectEqual(1, owner.releases);
}
