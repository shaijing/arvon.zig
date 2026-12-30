//! Bounded, exact-size cache for tensors and scratch. Reuse is ordered by
//! the legacy default stream, including joins from private GEMM streams.
//! Raw Scope.allocate/free and foreign allocations never enter this pool.
const std = @import("std");
const cuda = @import("../cuda.zig");
const abi = @import("api.zig");

pub const Stats = struct {
    allocated_bytes: usize = 0,
    cached_bytes: usize = 0,
    cached_blocks: usize = 0,
    cache_hits: usize = 0,
    cache_misses: usize = 0,
    cache_limit_bytes: usize = 128 * 1024 * 1024,
};

var snapshot: Stats = .{};
var idle: [128]?Block = @splat(null);
var mutex: std.atomic.Mutex = .unlocked;

fn lock() void {
    while (!mutex.tryLock()) std.atomic.spinLoopHint();
}

pub fn stats() Stats {
    lock();
    defer mutex.unlock();
    return snapshot;
}

pub fn emptyCache() void {
    lock();
    const retired = idle;
    idle = @splat(null);
    snapshot.cached_bytes = 0;
    snapshot.cached_blocks = 0;
    mutex.unlock();
    for (retired) |slot| if (slot) |block| block.destroy();
}

fn take(index: u32, id: u64, size: usize) ?Block {
    lock();
    defer mutex.unlock();
    for (&idle) |*slot| {
        const block = slot.* orelse continue;
        if (block.size != size or block.index != index or block.primary.?.id != id) continue;
        slot.* = null;
        snapshot.cached_blocks -= 1;
        snapshot.cached_bytes -= size;
        snapshot.allocated_bytes += size;
        snapshot.cache_hits +%= 1;
        return block;
    }
    return null;
}

pub const Block = struct {
    ptr: [*]u8,
    size: usize,
    index: u32,
    primary: ?cuda.Primary,
    context: ?abi.Context,
    api: *const abi.Api,

    pub fn allocate(scope: cuda.Scope, bytes: usize) cuda.Error!Block {
        const size = @max(1, bytes);
        const ctx = abi.Context.capture(scope.api, scope.index) catch |err| switch (err) {
            error.CudaUnavailable => null,
            else => return err,
        };
        const id = if (ctx) |c| c.id else null;
        if (id) |key| if (take(scope.index, key, size)) |block| return block;
        const ptr = scope.allocate(size) catch |err| switch (err) {
            error.OutOfMemory => blk: {
                if (stats().cached_blocks == 0) return err;
                emptyCache();
                break :blk try scope.allocate(size);
            },
            else => return err,
        };
        const primary = if (id) |key| scope.retainPrimary(key) else null;
        lock();
        snapshot.allocated_bytes += size;
        snapshot.cache_misses +%= 1;
        mutex.unlock();
        return .{ .ptr = ptr, .size = size, .index = scope.index, .primary = primary, .context = ctx, .api = scope.api };
    }

    pub fn contextId(self: Block) ?u64 {
        return if (self.primary) |p| p.id else null;
    }

    fn put(self: Block) bool {
        lock();
        defer mutex.unlock();
        snapshot.allocated_bytes -= self.size;
        if (self.primary == null or self.size > snapshot.cache_limit_bytes - snapshot.cached_bytes) return false;
        for (&idle) |*slot| {
            if (slot.* != null) continue;
            slot.* = self;
            snapshot.cached_blocks += 1;
            snapshot.cached_bytes += self.size;
            return true;
        }
        return false;
    }

    pub fn release(self: Block) void {
        if (!self.put()) self.destroy();
    }

    fn destroy(self: Block) void {
        // cudaFree waits for outstanding uses of cudaMalloc allocations.
        if (self.context) |ctx| {
            defer if (self.primary) |p| p.release();
            ctx.destroy(self.ptr, self.api.rt.cudaFree);
        } else {
            const scope = cuda.Scope.enter(self.index) catch return;
            defer scope.exit();
            scope.free(self.ptr);
        }
    }
};
