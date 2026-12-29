//! CUDA storage can own a device allocation or a foreign import.
const Scope = @import("../../runtime/cuda.zig").Scope;
const Buffer = @import("../view.zig").Buffer;
const External = @import("../resource.zig").External;
const Error = @import("../resource.zig").Error;

pub const CudaStorage = struct {
    buffer: Buffer,
    external: ?External = null,

    pub fn allocate(index: u32, size: usize) Error!CudaStorage {
        const scope = try Scope.enter(index);
        defer scope.exit();
        const ptr = try scope.allocate(size);
        return .{ .buffer = .{ .location = .{ .cuda = index }, .handle = ptr, .size = size } };
    }

    pub fn writable(self: *const CudaStorage) bool {
        return if (self.external) |owned| owned.writable else true;
    }

    pub fn deinit(self: *CudaStorage) void {
        if (self.external) |owned| return owned.release();
        const scope = Scope.enter(self.buffer.location.cuda) catch return;
        defer scope.exit();
        scope.free(self.buffer.handle);
    }
};
