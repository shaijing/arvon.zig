//! A root Tensor owns one adapter. Derived tensors retain the root so the
//! Python GC sees the exporter edge once, even through nested views.
const py = @import("py");
const pyz = @import("python.zig");
const Buffer = @import("buffer.zig").Buffer;
const dlpack = @import("dlpack.zig");
const Managed = dlpack.Managed;
const core = @import("arvon");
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

    pub fn allocateDevice(location: core.DeviceLocation, n: usize) !*Storage {
        const self = try allocator.create(Storage);
        errdefer allocator.destroy(self);
        const device = core.Device{ .location = location };
        self.backing = try device.allocate(n);
        self.source = .owned;
        return self;
    }

    const Borrowed = struct { storage: *Storage, layout: core.Layout };

    pub fn borrow(obj: pyz.Object, raw: ?core.DType, count: pyz.Count, offset: pyz.Count, spill: ?*core.Layout.Spill) ?Borrowed {
        const self = allocator.create(Storage) catch {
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

    pub fn adopt(imported: dlpack.Import) ?*Storage {
        const self = allocator.create(Storage) catch {
            imported.managed.release();
            return null;
        };
        self.source = .{ .dlpack = imported.managed };
        const resource: core.Storage.Resource = .{ .context = &self.source, .writable = imported.managed.writable(), .deleter = Source.release };
        self.backing = if (imported.buffer.location == .cpu) core.Storage.borrow(@ptrCast(imported.buffer.handle), resource) else core.Storage.borrowDevice(imported.buffer, resource);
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
