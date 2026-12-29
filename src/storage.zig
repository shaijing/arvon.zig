//! Exactly one root Array owns each Storage. Derived arrays keep that root
//! alive through a Python reference, so GC sees each exporter edge just once.
const std = @import("std");
const py = @import("python.zig");
const c = @import("py");
const allocator = std.heap.c_allocator;

pub const Storage = union(enum) {
    owned: []i64,
    borrowed: py.IntBuffer,

    pub fn allocate(n: usize) ?*Storage {
        const self = allocator.create(Storage) catch return null;
        const data = allocator.alloc(i64, n) catch {
            allocator.destroy(self);
            return null;
        };
        self.* = .{ .owned = data };
        return self;
    }

    pub fn borrow(obj: py.Object) ?*Storage {
        const self = allocator.create(Storage) catch {
            _ = c.PyErr_NoMemory();
            return null;
        };
        // Some exporters keep shape and strides inside the acquired Py_buffer.
        // Acquire in place and never move the descriptor.
        self.* = .{ .borrowed = undefined };
        if (!self.borrowed.acquire(obj)) {
            allocator.destroy(self);
            return null;
        }
        return self;
    }

    pub fn values(self: *const Storage) []align(1) const i64 {
        return switch (self.*) {
            .owned => |data| data,
            .borrowed => |*buffer| buffer.values(),
        };
    }

    pub fn exporter(self: *const Storage) py.Object {
        return switch (self.*) {
            .owned => null,
            .borrowed => |*buffer| buffer.view.obj,
        };
    }

    pub fn destroy(self: *Storage) void {
        switch (self.*) {
            .owned => |data| allocator.free(data),
            .borrowed => |*buffer| buffer.release(),
        }
        allocator.destroy(self);
    }
};
