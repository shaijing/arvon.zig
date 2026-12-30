//! Exclusive leases per library, device and CUDA primary context.
//! A borrowed foreign context never outlives the calling scope.
const std = @import("std");
const cuda = @import("../../runtime/cuda.zig");
const Error = @import("../../core/resource.zig").Error;
const Handle = *anyopaque;

const libraries = .{ cuda.LibraryId.cublas, cuda.LibraryId.cublaslt, cuda.LibraryId.cudnn, cuda.LibraryId.cutensor };

pub fn clearIdleHandles() void {
    inline for (libraries) |lib| Lease(lib).clear();
}

pub fn Lease(comptime lib: cuda.LibraryId) type {
    const Api = cuda.bindings.Table(lib);
    // cuBLASLt can return the same opaque pointer for concurrent creates.
    // Give each lease a distinct slot so its mutable plan LRU stays exclusive.
    const Slot = if (lib == .cublaslt) *Handle else Handle;
    const allocator = @import("../../allocator.zig").allocator;
    return struct {
        // Only idle handles are in the pool. No CUDA calls occur while holding the
        // lock. A cache clear also invalidates outstanding leases for future reuse.
        const Idle = struct {
            handle: Slot,
            primary: cuda.Primary,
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

        const Self = @This();
        handle: Slot,
        primary: ?cuda.Primary = null,
        stream: cuda.Stream,
        epoch: usize = 0,

        pub fn acquire(scope: cuda.Scope, api: *const Api) Error!Self {
            var lease = Self{ .handle = undefined, .stream = try scope.currentStream() };
            if (scope.contextId()) |id| {
                if (take(scope.index, id, &lease.epoch)) |entry| {
                    lease.handle = entry.handle;
                    lease.primary = entry.primary;
                    errdefer lease.release(false);
                    try lease.bind(api);
                    return lease;
                }
                lease.primary = scope.retainPrimary(id);
            }
            errdefer if (lease.primary) |p| p.release();
            if (cuda.isCapturing()) return error.InvalidOperation;
            const create = switch (lib) {
                .cublaslt => api.cublasLtCreate,
                .cublas => api.cublasCreate_v2,
                .cudnn => api.cudnnCreate,
                .cutensor => api.cutensorCreate,
                else => unreachable,
            };
            if (lib == .cublaslt) {
                lease.handle = try allocator.create(Handle);
                errdefer allocator.destroy(lease.handle);
                if (create(lease.handle) != 0) return error.CudaFailure;
            } else if (create(&lease.handle) != 0) return error.CudaFailure;
            errdefer destroy(lease.handle);
            try lease.bind(api);
            return lease;
        }

        fn bind(self: Self, api: *const Api) Error!void {
            const stream = self.stream.handle;
            switch (lib) {
                .cublas => {
                    const set = api.cublasSetStream_v2 orelse {
                        if (stream != null) return error.CudaUnavailable;
                        return;
                    };
                    if (set(self.handle, stream) != 0) return error.CudaFailure;
                },
                .cudnn => if (api.cudnnSetStream(self.handle, stream) != 0) return error.CudaFailure,
                else => {},
            }
        }

        /// Streams are borrowed only during submission. Idle handles retain no stream owner.
        /// Synchronize on destruction, outside the pool lock.
        /// Failed launches are discarded even if another thread could reuse them.
        pub fn release(self: Self, completed: bool) void {
            if (self.primary) |p| {
                if (completed and put(.{ .handle = self.handle, .primary = p }, self.epoch)) return;
            }
            destroy(self.handle);
            if (self.primary) |p| p.release();
        }

        fn destroy(handle: Slot) void {
            defer if (lib == .cublaslt) allocator.destroy(handle);
            const api = cuda.bindings.get(lib) catch unreachable;
            if (!cuda.isCapturing()) {
                if (cuda.Scope.current()) |scope| scope.synchronize() catch {} else |_| {}
            }
            switch (lib) {
                .cublas => @import("cublas.zig").clearHandle(handle),
                .cutensor => @import("pointwise.zig").clearHandle(handle),
                .cublaslt => @import("cublaslt.zig").clearHandle(@ptrCast(handle)),
                .cudnn => @import("cudnn.zig").clearHandle(handle),
                else => {},
            }
            _ = switch (lib) {
                .cublaslt => api.cublasLtDestroy(handle.*),
                .cublas => api.cublasDestroy_v2(handle),
                .cudnn => api.cudnnDestroy(handle),
                .cutensor => api.cutensorDestroy(handle),
                else => unreachable,
            };
        }

        pub fn clear() void {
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
                destroy(entry.handle);
            }
        }
    };
}

test "CUDA library handles are exclusive and clearing retires outstanding leases" {
    const scope = cuda.Scope.current() catch return error.SkipZigTest;
    const memory = try scope.allocate(16);
    defer scope.free(memory);
    inline for (libraries) |lib| {
        if (cuda.bindings.get(lib)) |api| {
            const Pool = Lease(lib);
            Pool.clear();
            defer Pool.clear();
            const failed = try Pool.acquire(scope, api);
            failed.release(false);
            for (Pool.idle) |entry| try std.testing.expect(entry == null);
            const first = try Pool.acquire(scope, api);
            first.release(true);
            const second = try Pool.acquire(scope, api);
            defer second.release(true);
            if (first.primary != null) {
                try std.testing.expect(first.handle == second.handle);
                try std.testing.expectEqual(first.stream.handle, second.stream.handle);
            }
            const other = try Pool.acquire(scope, api);
            try std.testing.expect(other.handle != second.handle);
            try std.testing.expectEqual(second.stream.handle, other.stream.handle);
            Pool.clear();
            other.release(true);
            for (Pool.idle) |entry| try std.testing.expect(entry == null);
        } else |_| {}
    }
}
