//! Exclusive leases per library, device and CUDA primary context.
//! A borrowed foreign context never outlives the calling scope.
const std = @import("std");
const cuda = @import("../../runtime/cuda.zig");
const Error = @import("../../core/resource.zig").Error;
const Handle = *anyopaque;

const libraries = .{ cuda.LibraryId.cublas, cuda.LibraryId.cudnn, cuda.LibraryId.cutensor };

pub fn clearIdleHandles() void {
    inline for (libraries) |lib| Lease(lib).clear();
}

pub fn Lease(comptime lib: cuda.LibraryId) type {
    const Api = cuda.bindings.Table(lib);
    return struct {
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

        const Self = @This();
        handle: Handle,
        primary: ?cuda.Primary = null,
        stream: ?cuda.Stream = null,
        epoch: usize = 0,

        pub fn acquire(scope: cuda.Scope, api: *const Api) Error!Self {
            var lease = Self{ .handle = undefined };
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
            const create = switch (lib) {
                .cublas => api.cublasCreate_v2,
                .cudnn => api.cudnnCreate,
                .cutensor => api.cutensorCreate,
                else => unreachable,
            };
            if (create(&lease.handle) != 0) return error.CudaFailure;
            errdefer destroy(lease.handle, null);
            if (lib != .cublas) return lease;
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

        pub fn synchronize(self: Self, scope: cuda.Scope) Error!void {
            if (self.stream) |stream| return stream.synchronize();
            return scope.synchronizeDefault();
        }

        /// Successful submissions keep using the same stream on each lease.
        /// Synchronize on destruction, outside the pool lock.
        /// Failed launches are discarded even if another thread could reuse them.
        pub fn release(self: Self, completed: bool) void {
            if (self.primary) |p| {
                if (completed and put(.{ .handle = self.handle, .primary = p, .stream = self.stream }, self.epoch)) return;
            }
            destroy(self.handle, self.stream);
            if (self.primary) |p| p.release();
        }

        fn destroy(handle: Handle, stream: ?cuda.Stream) void {
            const api = cuda.bindings.get(lib) catch unreachable;
            if (stream) |s| {
                s.synchronize() catch {};
            } else {
                const scope = cuda.Scope.current() catch null;
                if (scope) |active| active.synchronizeDefault() catch {};
            }
            _ = switch (lib) {
                .cublas => api.cublasDestroy_v2(handle),
                .cudnn => api.cudnnDestroy(handle),
                .cutensor => api.cutensorDestroy(handle),
                else => unreachable,
            };
            var owned = stream orelse return;
            owned.deinit();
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
                destroy(entry.handle, entry.stream);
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
                if (first.stream) |s| try std.testing.expectEqual(s.handle, second.stream.?.handle);
            }
            const other = try Pool.acquire(scope, api);
            try std.testing.expect(other.handle != second.handle);
            if (second.stream) |s| try std.testing.expect(other.stream.?.handle != s.handle);
            Pool.clear();
            other.release(true);
            for (Pool.idle) |entry| try std.testing.expect(entry == null);
        } else |_| {}
    }
}
