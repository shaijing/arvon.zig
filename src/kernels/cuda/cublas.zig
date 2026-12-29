//! Cached cuBLAS symbols and exclusive, synchronous handle leases. All
//! symbols remain valid until process exit, independently of idle handles.
const std = @import("std");
const cuda = @import("../../runtime/cuda.zig");
const Error = @import("../../core/resource.zig").Error;
const Handle = *anyopaque;
pub const DataType = cuda.bindings.DataType;
pub const Api = cuda.bindings.Cublas;

pub fn get(scope: cuda.Scope) Error!*const Api {
    const lib = cuda.LibraryId.cublas.open() catch return error.CudaUnavailable;
    // A standalone probe may have selected cuBLAS before the runtime.
    if (scope.suffix().len != 0 and !std.mem.endsWith(u8, lib.name, scope.suffix()) and
        !std.mem.endsWith(u8, lib.name, ".so")) return error.CudaUnavailable;
    return cuda.bindings.get(.cublas) catch error.CudaUnavailable;
}

// Only idle handles are in the pool. No CUDA calls occur while holding the
// lock. A cache clear also invalidates outstanding leases for future reuse.
const Idle = struct {
    handle: Handle,
    primary: cuda.Primary,
    stream: ?cuda.Stream,
};
var idle: [8]?Idle = @splat(null);
var lock: std.atomic.Mutex = .unlocked;
var generation: usize = 0;

fn take(index: u32, id: u64, epoch: *usize) ?Idle {
    while (!lock.tryLock()) std.atomic.spinLoopHint();
    defer lock.unlock();
    epoch.* = generation;
    for (&idle) |*slot| {
        const entry = slot.* orelse continue;
        if (entry.primary.index != index or entry.primary.id != id) continue;
        slot.* = null;
        return entry;
    }
    return null;
}

fn put(entry: Idle, epoch: usize) bool {
    while (!lock.tryLock()) std.atomic.spinLoopHint();
    defer lock.unlock();
    if (epoch != generation) return false;
    for (&idle) |*slot| {
        if (slot.* != null) continue;
        slot.* = entry;
        return true;
    }
    return false;
}

pub const Lease = struct {
    handle: Handle,
    primary: ?cuda.Primary = null,
    stream: ?cuda.Stream = null,
    epoch: usize = 0,

    pub fn acquire(scope: cuda.Scope, api: *const Api) Error!Lease {
        var lease = Lease{ .handle = undefined };
        if (scope.contextId()) |id| {
            if (take(scope.index, id, &lease.epoch)) |entry| {
                lease.handle = entry.handle;
                lease.primary = entry.primary;
                lease.stream = entry.stream;
                return lease;
            }
            lease.primary = scope.retainPrimary(id);
        }
        errdefer if (lease.primary) |p| p.release();
        if (api.cublasCreate_v2(&lease.handle) != 0) return error.CudaFailure;
        errdefer _ = api.cublasDestroy_v2(lease.handle);
        // Keep the handle and its stream together for their entire lifetime.
        // A blocking stream observes legacy-stream uploads, including pageable
        // copies that may return after staging but before the DMA finishes.
        if (api.cublasSetStream_v2) |set_stream| {
            var stream = scope.newStream(.{ .non_blocking = false }) catch |err| switch (err) {
                error.CudaUnavailable => return lease,
                else => return err,
            };
            errdefer stream.deinit();
            if (set_stream(lease.handle, stream.handle) != 0) return error.CudaFailure;
            lease.stream = stream;
        }
        return lease;
    }

    pub fn synchronize(self: Lease, scope: cuda.Scope) Error!void {
        if (self.stream) |stream| return stream.synchronize();
        return scope.synchronizeDefault();
    }

    /// Call while the device scope is current, after synchronizing all work.
    /// Failed launches are discarded even if another thread could reuse them.
    pub fn release(self: Lease, completed: bool) void {
        if (self.primary) |p| {
            if (completed and put(.{ .handle = self.handle, .primary = p, .stream = self.stream }, self.epoch)) return;
        }
        destroy(self.handle, self.stream);
        if (self.primary) |p| p.release();
    }
};

fn destroy(handle: Handle, stream: ?cuda.Stream) void {
    const api = cuda.bindings.get(.cublas) catch unreachable;
    _ = api.cublasDestroy_v2(handle);
    var owned = stream orelse return;
    owned.deinit();
}

pub fn clearIdleHandles() void {
    while (!lock.tryLock()) std.atomic.spinLoopHint();
    const retired = idle;
    idle = @splat(null);
    generation +%= 1;
    lock.unlock();
    for (retired) |slot| {
        const entry = slot orelse continue;
        defer entry.primary.release();
        if (!entry.primary.push()) continue;
        defer entry.primary.pop();
        destroy(entry.handle, entry.stream);
    }
}

test "CUDA handles are leased exclusively and an idle clear retires old leases" {
    const scope = cuda.Scope.current() catch return error.SkipZigTest;
    const api = get(scope) catch return error.SkipZigTest;
    const memory = try scope.allocate(16);
    defer scope.free(memory);
    clearIdleHandles();
    defer clearIdleHandles();
    const first = try Lease.acquire(scope, api);
    first.release(true);
    const second = try Lease.acquire(scope, api);
    defer second.release(true);
    if (first.primary != null) {
        try std.testing.expect(first.handle == second.handle);
        if (first.stream) |s| try std.testing.expectEqual(s.handle, second.stream.?.handle);
    }
    const other = try Lease.acquire(scope, api);
    try std.testing.expect(other.handle != second.handle);
    if (second.stream) |s| try std.testing.expect(other.stream.?.handle != s.handle);
    clearIdleHandles();
    other.release(true);
    for (idle) |entry| try std.testing.expect(entry == null);
}
