//! Shared MTLBuffer ownership and external lifetime handling.
const metal = @import("../../runtime/metal.zig");
const Buffer = @import("../view.zig").Buffer;
const External = @import("../resource.zig").External;
const Error = @import("../resource.zig").Error;

pub const MetalStorage = struct {
    buffer: Buffer,
    external: ?External = null,

    pub fn allocate(index: u32, size: usize) Error!MetalStorage {
        const dev = try metal.gpu(index);
        const ptr = metal.send(?*anyopaque, dev, "newBufferWithLength:options:", .{ @max(size, 1), @as(usize, 0) }) orelse return error.OutOfMemory;
        return .{ .buffer = .{ .location = .{ .metal = index }, .handle = ptr, .size = size } };
    }

    pub fn writable(self: *const MetalStorage) bool {
        return if (self.external) |foreign| foreign.writable else true;
    }

    pub fn deinit(self: *MetalStorage) void {
        if (self.external) |foreign| return foreign.release();
        metal.send(void, self.buffer.handle, "release", .{});
    }
};
