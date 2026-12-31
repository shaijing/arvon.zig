//! A root Tensor owns one adapter. Derived tensors retain the root so the
//! Python GC sees the exporter edge once, even through nested views.
const std = @import("std");
const py = @import("py");
const pyz = @import("python.zig");
const Buffer = @import("buffer.zig").Buffer;
const dlpack = @import("dlpack.zig");
const Managed = dlpack.Managed;
const core = @import("arvon");
const allocator = core.memory.allocator;
const buffers = core.storage_cache.allocator;

// One submission spans all waits, kernel launches and fence updates, including
// graph replay (which can reference any number of allocations). The device
// still executes asynchronously. Independent CPU blocks use separate locks.
pub var device_mutex: pyz.Mutex = .{};

/// Hold strong references to the operands throughout this scope. Never run
/// Python callbacks, allocate Python objects or drop references under it.
pub const Access = struct {
    locks: [3]*pyz.Mutex = undefined,
    len: usize = 0,

    pub fn begin(items: []const ?*Storage) Access {
        return transfer(items, null);
    }

    pub fn transfer(items: []const ?*Storage, upload: ?*core.device.transfer.Pinned) Access {
        var guard: Access = .{};
        std.debug.assert(items.len <= guard.locks.len);
        if (pyz.free_threaded) {
            // Sort by address and deduplicate aliases, including out= and
            // opposing copies between two views of different roots.
            for (items) |item| {
                const storage = item orelse continue;
                const mutex = storage.mutex();
                var i: usize = 0;
                while (i < guard.len and @intFromPtr(guard.locks[i]) < @intFromPtr(mutex)) i += 1;
                if (i < guard.len and guard.locks[i] == mutex) continue;
                var j = guard.len;
                while (j > i) : (j -= 1) guard.locks[j] = guard.locks[j - 1];
                guard.locks[i] = mutex;
                guard.len += 1;
            }
            for (guard.locks[0..guard.len]) |mutex| mutex.lock();
        }
        // A repeated asynchronous upload orders itself on the CUDA stream.
        for (items) |item| {
            const storage = item orelse continue;
            if (storage.access_root.pinned()) |host| if (host != upload) host.finish();
        }
        return guard;
    }

    pub fn end(self: Access) void {
        var i = self.len;
        while (i > 0) {
            i -= 1;
            self.locks[i].unlock();
        }
    }
};

const Source = union(enum) {
    owned,
    borrowed: Buffer,
    dlpack: struct { managed: Managed, fence: ?*core.cuda.memory.Fence },

    fn release(raw: *anyopaque) void {
        const source: *Source = @ptrCast(@alignCast(raw));
        switch (source.*) {
            .owned => unreachable,
            .borrowed => |*buffer| buffer.release(),
            .dlpack => |import| {
                if (import.fence) |f| f.destroy();
                import.managed.release();
            },
        }
    }
};

pub const Storage = struct {
    backing: core.Storage,
    // Re-importing a native buffer can change its origin and layout while
    // retaining the original synchronization state through its exporter.
    access_root: *Storage,
    cpu_mutex: pyz.Mutex,
    // The last Python reference can disappear inside graph capture even
    // for unrelated tensors. Their CUDA frees must wait until capture ends.
    deferred_next: ?*Storage,

    // Always acquire Py_buffer in its final location. Its shape/strides
    // pointers can point to fields in the descriptor itself.
    source: Source,
    threadlocal var deferred: ?*Storage = null;

    fn create() !*Storage {
        const self = try allocator.create(Storage);
        self.access_root = self;
        self.cpu_mutex = .{};
        return self;
    }

    pub fn mutex(self: *Storage) *pyz.Mutex {
        if (self.backing != .cpu) return &device_mutex;
        return &self.access_root.cpu_mutex;
    }

    /// Planning only needs the address. Access.begin waits for pending DMA
    /// after locking the storage and before the first actual dereference.
    pub fn address(self: *Storage) [*]const u8 {
        if (self.pinned()) |host| return host.host.bytes.ptr;
        return self.backing.cpu.origin();
    }

    pub fn allocate(n: usize) ?*Storage {
        const self = create() catch return null;
        self.backing = core.Storage.allocate(buffers, n) catch {
            allocator.destroy(self);
            return null;
        };
        self.source = .owned;
        return self;
    }

    pub fn allocatePinned(n: usize) !*Storage {
        const self = try create();
        errdefer allocator.destroy(self);
        self.backing = .{ .cpu = .{ .pinned = try core.device.transfer.Pinned.allocate(n) } };
        self.source = .owned;
        return self;
    }

    pub fn pinned(self: *Storage) ?*core.device.transfer.Pinned {
        if (self.backing == .cpu and self.backing.cpu == .pinned) return &self.backing.cpu.pinned;
        return null;
    }

    pub fn allocateDevice(location: core.DeviceLocation, n: usize) !*Storage {
        const self = try create();
        errdefer allocator.destroy(self);
        const device = core.Device{ .location = location };
        self.backing = try device.allocate(n);
        self.source = .owned;
        return self;
    }

    const Borrowed = struct { storage: *Storage, layout: core.Layout };

    pub fn borrow(obj: pyz.Object, raw: ?core.DType, count: pyz.Count, offset: pyz.Count, spill: ?*core.Layout.Spill) ?Borrowed {
        const self = create() catch {
            _ = py.PyErr_NoMemory();
            return null;
        };
        self.source = .{ .borrowed = undefined };
        const buffer = &self.source.borrowed;
        if (!buffer.acquire(obj, raw)) {
            allocator.destroy(self);
            return null;
        }
        var origin: usize = undefined;
        const layout = (if (raw == null and count == -1 and offset == 0) buffer.importLayout(&origin, spill) else buffer.range(count, offset, &origin)) orelse {
            buffer.release();
            allocator.destroy(self);
            return null;
        };
        self.backing = core.Storage.borrow(@ptrFromInt(origin), .{ .context = &self.source, .writable = buffer.writable, .deleter = Source.release });
        return .{ .storage = self, .layout = layout };
    }

    pub fn adopt(imported: dlpack.Import, original: ?*Storage) ?*Storage {
        const self = create() catch {
            if (imported.buffer.cuda_fence) |f| f.destroy();
            imported.managed.release();
            return null;
        };
        self.source = .{ .dlpack = .{ .managed = imported.managed, .fence = imported.buffer.cuda_fence } };
        const resource: core.Storage.Resource = .{ .context = &self.source, .writable = imported.managed.writable(), .deleter = Source.release };
        var buffer = imported.buffer;
        if (original) |owner| {
            self.access_root = owner.access_root;
            // A private import fence cannot order work submitted through the
            // original tensor on a different stream. Borrow its fence too.
            // Source.release owns only the fence created during import.
            if (owner.backing.buffer()) |native| buffer.cuda_fence = native.cuda_fence;
        }
        self.backing = if (buffer.location == .cpu) core.Storage.borrow(@ptrCast(buffer.handle), resource) else core.Storage.borrowDevice(buffer, resource);
        return self;
    }

    pub fn writable(self: *const Storage) bool {
        return self.backing.writable();
    }

    pub fn exporter(self: *const Storage) pyz.Object {
        return switch (self.source) {
            .owned, .dlpack => null,
            .borrowed => |*buffer| buffer.view.obj,
        };
    }

    pub fn flushDeferred() void {
        while (deferred) |item| {
            deferred = item.deferred_next;
            item.destroy();
        }
    }

    pub fn destroy(self: *Storage) void {
        if (core.cuda.isCapturing() and (self.backing == .cuda or self.pinned() != null)) {
            self.deferred_next = deferred;
            deferred = self;
            return;
        }
        self.backing.deinit(buffers);
        allocator.destroy(self);
    }
};
