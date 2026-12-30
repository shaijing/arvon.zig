//! Host staging and explicit inter-device transfers.
const cuda = @import("../cuda.zig");
const abi = @import("api.zig");

pub const Pinned = struct {
    host: cuda.PinnedHost,
    pending: ?cuda.Event = null,

    pub fn allocate(size: usize) cuda.Error!Pinned {
        if (cuda.isCapturing()) return error.InvalidOperation;
        const scope = try cuda.Scope.enter(cuda.currentDevice());
        defer scope.exit();
        return .{ .host = try scope.allocatePinned(size) };
    }

    /// The CPU view can be read, written or destroyed on a different thread.
    /// CUDA permits synchronizing an event from another current device.
    pub fn finish(self: *Pinned) void {
        if (self.pending) |*event| {
            _ = event.api.cudaEventSynchronize(event.handle);
            event.deinit();
            self.pending = null;
        }
    }

    /// Queue repeated transfers from the same owner without forcing a
    /// CPU read barrier. The new event subsumes all previous DMA work.
    pub fn wait(self: *Pinned, stream: cuda.Stream) cuda.Error!void {
        if (self.pending) |event| try abi.check(stream.api.cudaStreamWaitEvent(stream.handle, event.handle, 0));
    }

    pub fn record(self: *Pinned, stream: cuda.Stream) cuda.Error!void {
        const event = try stream.recordEvent(.{});
        if (self.pending) |*old| old.deinit();
        self.pending = event;
    }

    pub fn deinit(self: *Pinned) void {
        self.finish();
        self.host.deinit();
    }
};

pub fn canAccessPeer(dst: u32, src: u32) cuda.Error!bool {
    if (cuda.isCapturing()) return error.InvalidOperation;
    const scope = try cuda.Scope.enter(dst);
    defer scope.exit();
    const query = scope.api.rt.cudaDeviceCanAccessPeer orelse return false;
    if (dst == src) return false;
    var accessible: c_int = 0;
    try abi.check(query(&accessible, @intCast(dst), @intCast(src)));
    return accessible != 0;
}

pub const Endpoint = struct {
    index: u32,
    ptr: [*]u8,
    fence: ?*cuda.memory.Fence,
};

/// cudaStreamWaitEvent permits a peer event from another context. The
/// destination waits for source writes, then signals the source stream
/// before either allocation may return to its device pool.
pub fn peer(dst: Endpoint, src: Endpoint, bytes: usize) cuda.Error!void {
    if (!try canAccessPeer(dst.index, src.index)) return error.DeviceMismatch;
    const target = try cuda.Scope.enter(dst.index);
    defer target.exit();
    const copy = target.api.rt.cudaMemcpyPeerAsync orelse return error.CudaUnavailable;
    const stream = try target.currentStream();
    if (dst.fence) |f| try f.wait(stream);
    const tracked = dst.fence != null and src.fence != null;
    if (tracked) {
        var ready = blk: {
            const source = try cuda.Scope.enter(src.index);
            defer source.exit();
            const producer = try source.currentStream();
            try src.fence.?.wait(producer);
            break :blk try producer.recordEvent(.{});
        };
        defer ready.deinit();
        try abi.check(stream.api.cudaStreamWaitEvent(stream.handle, ready.handle, 0));
    } else {
        const source = try cuda.Scope.enter(src.index);
        defer source.exit();
        try source.synchronize();
    }

    try abi.check(copy(dst.ptr, @intCast(dst.index), src.ptr, @intCast(src.index), bytes, stream.handle));
    errdefer stream.synchronize() catch {};
    if (!tracked) return stream.synchronize();
    try dst.fence.?.record(stream);
    var done = try stream.recordEvent(.{});
    defer done.deinit();
    const source = try cuda.Scope.enter(src.index);
    defer source.exit();
    const producer = try source.currentStream();
    try abi.check(producer.api.cudaStreamWaitEvent(producer.handle, done.handle, 0));
    try src.fence.?.record(producer);
}
