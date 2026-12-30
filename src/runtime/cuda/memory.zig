//! Bounded device/context-specific size classes with event-ordered reuse.
//! Each live buffer borrows its allocation's stable completion fence.
const std = @import("std");
const cuda = @import("../cuda.zig");
const abi = @import("api.zig");
const allocator = @import("../../allocator.zig").allocator;
const Error = cuda.Error;
pub const Backend = enum(u8) { native, cudaMallocAsync };

pub const Stats = struct {
    allocated_bytes: usize = 0,
    reserved_bytes: usize = 0,
    peak_allocated_bytes: usize = 0,
    peak_reserved_bytes: usize = 0,
    cached_bytes: usize = 0,
    cached_blocks: usize = 0,
    cache_hits: usize = 0,
    cache_misses: usize = 0,
    cache_limit_bytes: usize = 128 * 1024 * 1024,
    async_allocations: usize = 0,

    fn acquire(self: *Stats, requested: usize, size: usize, hit: bool) void {
        if (hit) {
            self.cache_hits +|= 1;
            self.cached_blocks -= 1;
            self.cached_bytes -= size;
        } else {
            self.cache_misses +|= 1;
            self.reserved_bytes += size;
            self.peak_reserved_bytes = @max(self.peak_reserved_bytes, self.reserved_bytes);
        }
        self.allocated_bytes += requested;
        self.peak_allocated_bytes = @max(self.peak_allocated_bytes, self.allocated_bytes);
    }
};

var snapshot: Stats = .{};
var idle: [128]?Block = @splat(null);
var mutex: std.atomic.Mutex = .unlocked;
var selected = std.atomic.Value(Backend).init(.native);

fn lock() void {
    while (!mutex.tryLock()) std.atomic.spinLoopHint();
}

pub fn stats() Stats {
    lock();
    defer mutex.unlock();
    return snapshot;
}

pub fn resetPeak() void {
    lock();
    defer mutex.unlock();
    snapshot.peak_allocated_bytes = snapshot.allocated_bytes;
    snapshot.peak_reserved_bytes = snapshot.reserved_bytes;
}

pub fn backend() Backend {
    return selected.load(.acquire);
}

pub fn configure(mode: Backend) Error!void {
    if (cuda.isCapturing()) return error.InvalidOperation;
    if (mode == .cudaMallocAsync) {
        const scope = try cuda.Scope.current();
        if (scope.api.rt.cudaMallocAsync == null or scope.api.rt.cudaFreeAsync == null or scope.api.streams == null)
            return error.CudaUnavailable;
    }
    if (selected.swap(mode, .acq_rel) != mode) emptyCache();
}

pub fn emptyCache() void {
    lock();
    const retired = idle;
    idle = @splat(null);
    snapshot.reserved_bytes -= snapshot.cached_bytes;
    snapshot.cached_bytes = 0;
    snapshot.cached_blocks = 0;
    mutex.unlock();
    for (retired) |slot| if (slot) |block| block.destroy();
}

// Small tensors use cache-line granularity; larger classes grow by at most 25%.
fn capacity(n: usize) usize {
    if (n > 128 * 1024 * 1024) return n;
    const step = if (n <= 256) 64 else @as(usize, 1) << (std.math.log2_int(usize, n - 1) - 2);
    return std.mem.alignForward(usize, n, step);
}

pub const Fence = struct {
    event: cuda.Event,
    mutex: std.atomic.Mutex = .unlocked,

    pub fn create(scope: cuda.Scope) Error!*Fence {
        const self = try allocator.create(Fence);
        errdefer allocator.destroy(self);
        self.* = .{ .event = try scope.newEvent(.{}) };
        return self;
    }

    /// Foreign owners may release memory immediately after this call.
    pub fn destroy(self: *Fence) void {
        if (self.event.recorded) _ = self.event.api.cudaEventSynchronize(self.event.handle);
        self.deinit();
    }

    fn deinit(self: *Fence) void {
        self.event.deinit();
        allocator.destroy(self);
    }

    pub fn wait(self: *Fence, stream: cuda.Stream) Error!void {
        if (cuda.isCapturing()) return;
        while (!self.mutex.tryLock()) std.atomic.spinLoopHint();
        defer self.mutex.unlock();
        if (self.event.recorded) try stream.wait(self.event);
    }

    pub fn record(self: *Fence, stream: cuda.Stream) Error!void {
        if (cuda.isCapturing()) return;
        while (!self.mutex.tryLock()) std.atomic.spinLoopHint();
        defer self.mutex.unlock();
        errdefer stream.synchronize() catch {};
        // Concurrent readers can finish on different streams. Chain both
        // completions before replacing the previous event record.
        if (self.event.recorded) try stream.wait(self.event);
        try self.event.record(stream);
    }
};

fn take(index: u32, id: u64, size: usize, requested: usize) ?Block {
    lock();
    defer mutex.unlock();
    for (&idle) |*slot| {
        var block = slot.* orelse continue;
        if (block.size != size or block.index != index or block.primary.?.id != id) continue;
        slot.* = null;
        block.requested = requested;
        snapshot.acquire(requested, size, true);
        return block;
    }
    return null;
}

pub const Block = struct {
    ptr: [*]u8,
    size: usize,
    requested: usize,
    index: u32,
    primary: ?cuda.Primary,
    context: ?abi.Context,
    api: *const abi.Api,
    fence: ?*Fence,
    mode: Backend,

    pub fn allocate(scope: cuda.Scope, bytes: usize) Error!Block {
        if (cuda.isCapturing()) return error.InvalidOperation;
        const requested = @max(1, bytes);
        const mode = backend();
        const size = if (mode == .native) capacity(requested) else requested;
        const ctx = abi.Context.capture(scope.api, scope.index) catch |err| switch (err) {
            error.CudaUnavailable => null,
            else => return err,
        };
        const id = if (ctx) |c| c.id else null;
        const stream = if (ctx != null and scope.api.streams != null) try scope.currentStream() else null;
        if (mode == .native and id != null and stream != null) {
            if (take(scope.index, id.?, size, requested)) |block| {
                errdefer block.discard();
                try block.fence.?.wait(stream.?);
                return block;
            }
        }
        const primary = if (id) |key| scope.retainPrimary(key) else null;
        errdefer if (primary) |p| p.release();
        const fence = if (primary != null and stream != null) try Fence.create(scope) else null;
        errdefer if (fence) |f| f.deinit();
        const ptr = if (mode == .cudaMallocAsync) blk: {
            const f = fence orelse return error.CudaUnavailable;
            var raw: abi.Handle = undefined;
            try abi.check(scope.api.rt.cudaMallocAsync.?(&raw, size, stream.?.handle));
            errdefer _ = scope.api.rt.cudaFreeAsync.?(raw, stream.?.handle);
            try f.record(stream.?);
            break :blk @as([*]u8, @ptrCast(raw));
        } else scope.allocate(size) catch |err| switch (err) {
            error.OutOfMemory => blk: {
                if (stats().cached_blocks == 0) return err;
                emptyCache();
                break :blk try scope.allocate(size);
            },
            else => return err,
        };
        lock();
        snapshot.acquire(requested, size, false);
        if (mode == .cudaMallocAsync) snapshot.async_allocations +|= 1;
        mutex.unlock();
        return .{ .ptr = ptr, .size = size, .requested = requested, .index = scope.index, .primary = primary, .context = ctx, .api = scope.api, .mode = mode, .fence = fence };
    }

    pub fn contextId(self: Block) ?u64 {
        return if (self.primary) |p| p.id else null;
    }

    fn retire(self: Block, reusable: bool) void {
        lock();
        snapshot.allocated_bytes -= self.requested;
        if (reusable and self.mode == .native and backend() == .native and self.fence != null and self.size <= snapshot.cache_limit_bytes - snapshot.cached_bytes) {
            for (&idle) |*slot| {
                if (slot.* != null) continue;
                slot.* = self;
                snapshot.cached_blocks += 1;
                snapshot.cached_bytes += self.size;
                mutex.unlock();
                return;
            }
        }
        snapshot.reserved_bytes -= self.size;
        mutex.unlock();
        self.destroy();
    }

    // Scratch is scoped to one operation and released on its dispatch stream.
    pub fn release(self: Block) void {
        if (self.fence) |f| {
            const scope = cuda.Scope.enter(self.index) catch return self.discard();
            defer scope.exit();
            const stream = scope.currentStream() catch return self.discard();
            f.record(stream) catch return self.discard();
        }
        self.releaseTracked();
    }

    // Tensor storage may be destroyed after its stream handle has gone away.
    pub fn releaseTracked(self: Block) void {
        self.retire(true);
    }

    fn discard(self: Block) void {
        self.retire(false);
    }

    fn destroy(self: Block) void {
        defer if (self.primary) |p| p.release();
        defer if (self.fence) |f| f.deinit();
        if (self.mode == .cudaMallocAsync) {
            const primary = self.primary.?;
            if (!primary.push()) return;
            defer primary.pop();
            const ops = &self.api.streams.?;
            if (ops.cudaStreamWaitEvent(null, self.fence.?.event.handle, 0) == 0 and
                self.api.rt.cudaFreeAsync.?(self.ptr, null) == 0) return;
            _ = self.api.rt.cudaDeviceSynchronize();
            _ = self.api.rt.cudaFree(self.ptr);
        } else if (self.context) |ctx| {
            ctx.destroy(self.ptr, self.api.rt.cudaFree);
        } else {
            const scope = cuda.Scope.enter(self.index) catch return;
            defer scope.exit();
            scope.free(self.ptr);
        }
    }
};
