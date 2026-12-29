//! Exactly one root Tensor owns each Storage. Derived tensors keep that root
//! alive through a Python reference, so GC sees each exporter edge just once.
const std = @import("std");
const py = @import("py");
const pyz = @import("python.zig");
const allocator = std.heap.c_allocator;

pub const Storage = union(enum) {
    owned: []u8,
    borrowed: pyz.Buffer,
    dlpack: @import("dlpack.zig").Managed,

    pub fn allocate(n: usize) ?*Storage {
        const self = allocator.create(Storage) catch return null;
        const data = allocator.alloc(u8, n) catch {
            allocator.destroy(self);
            return null;
        };
        self.* = .{ .owned = data };
        return self;
    }

    pub fn borrow(obj: pyz.Object, raw: ?@import("zigo").DType) ?*Storage {
        const self = allocator.create(Storage) catch {
            _ = py.PyErr_NoMemory();
            return null;
        };
        // Some exporters keep shape and strides inside the acquired Py_buffer.
        // Acquire in place and never move the descriptor.
        self.* = .{ .borrowed = undefined };
        if (!self.borrowed.acquire(obj, raw)) {
            allocator.destroy(self);
            return null;
        }
        return self;
    }

    pub fn adopt(managed: @import("dlpack.zig").Managed) ?*Storage {
        const storage = allocator.create(Storage) catch {
            managed.release();
            return null;
        };
        storage.* = .{ .dlpack = managed };
        return storage;
    }

    pub fn exporter(self: *const Storage) pyz.Object {
        return switch (self.*) {
            .owned, .dlpack => null,
            .borrowed => |*buffer| buffer.view.obj,
        };
    }

    pub fn destroy(self: *Storage) void {
        switch (self.*) {
            .owned => |data| allocator.free(data),
            .dlpack => |managed| managed.release(),
            .borrowed => |*buffer| buffer.release(),
        }
        allocator.destroy(self);
    }
};
