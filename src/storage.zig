//! A root Tensor owns one adapter. Derived tensors retain the root so the
//! Python GC sees the exporter edge once, even through nested views.
const py = @import("py");
const pyz = @import("python.zig");
const Buffer = @import("buffer.zig").Buffer;
const Managed = @import("dlpack.zig").Managed;
const core = @import("zigo");
const allocator = core.memory.allocator;
const buffers = core.storage_cache.allocator;

const Source = union(enum) {
    owned,
    borrowed: Buffer,
    dlpack: Managed,

    fn release(raw: *anyopaque) void {
        const source: *Source = @ptrCast(@alignCast(raw));
        switch (source.*) {
            .owned => unreachable,
            .borrowed => |*buffer| buffer.release(),
            .dlpack => |managed| managed.release(),
        }
    }
};

pub const Storage = struct {
    backing: core.Storage,
    // Always acquire Py_buffer in its final location. Its shape/strides
    // pointers can point to fields in the descriptor itself.
    source: Source,

    pub fn allocate(n: usize) ?*Storage {
        const self = allocator.create(Storage) catch return null;
        self.backing = core.Storage.allocate(buffers, n) catch {
            allocator.destroy(self);
            return null;
        };
        self.source = .owned;
        return self;
    }

    pub fn borrow(obj: pyz.Object, raw: ?core.DType) ?*Storage {
        const self = allocator.create(Storage) catch {
            _ = py.PyErr_NoMemory();
            return null;
        };
        self.source = .{ .borrowed = undefined };
        if (!self.source.borrowed.acquire(obj, raw)) {
            allocator.destroy(self);
            return null;
        }
        self.backing = core.Storage.fromExternal(&self.source, self.source.borrowed.writable, Source.release);
        return self;
    }

    pub fn adopt(managed: Managed) ?*Storage {
        const self = allocator.create(Storage) catch {
            managed.release();
            return null;
        };
        self.source = .{ .dlpack = managed };
        self.backing = core.Storage.fromExternal(&self.source, managed.writable(), Source.release);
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

    pub fn destroy(self: *Storage) void {
        self.backing.deinit(buffers);
        allocator.destroy(self);
    }
};
