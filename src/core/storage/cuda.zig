//! CUDA storage can own a device allocation or a foreign import.
const cuda = @import("../../runtime/cuda.zig");
const Buffer = @import("../view.zig").Buffer;
const External = @import("../resource.zig").External;
const Error = @import("../resource.zig").Error;

pub const CudaStorage = struct {
    buffer: Buffer,
    block: ?cuda.memory.Block = null,
    external: ?External = null,

    pub fn allocate(index: u32, size: usize) Error!CudaStorage {
        const scope = try cuda.Scope.enter(index);
        defer scope.exit();
        const block = try cuda.memory.Block.allocate(scope, size);
        return .{ .block = block, .buffer = .{ .location = .{ .cuda = index }, .handle = block.ptr, .size = size, .cuda_context_id = block.contextId(), .cuda_fence = block.fence } };
    }

    pub fn writable(self: *const CudaStorage) bool {
        return if (self.external) |owned| owned.writable else true;
    }

    pub fn deinit(self: *CudaStorage) void {
        if (self.external) |owned| return owned.release();
        self.block.?.releaseTracked();
    }
};
