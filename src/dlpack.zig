//! CPU and CUDA subset of the DLPack 1.0 ABI, including legacy capsules.
const std = @import("std");
const py = @import("py");
const pyz = @import("python.zig");
const core = @import("arvon");
const Object = pyz.Object;
const allocator = core.memory.allocator;

const Device = extern struct { kind: c_int, id: i32 };
const DataType = extern struct {
    code: u8,
    bits: u8,
    lanes: u16,

    fn encode(dtype: core.DType) DataType {
        return .{ .code = switch (dtype) {
            .int8, .int16, .int32, .int64 => 0,
            .uint8, .uint16, .uint32, .uint64 => 1,
            .float16, .float32, .float64 => 2,
            .bfloat16 => 4,
            .complex64, .complex128 => 5,
            .boolean => 6,
        }, .bits = @intCast(dtype.width() * 8), .lanes = 1 };
    }

    fn decode(self: DataType) ?core.DType {
        inline for (std.meta.tags(core.DType)) |dtype| {
            if (std.meta.eql(self, encode(dtype))) return dtype;
        }
        return null;
    }
};

const DLTensor = extern struct {
    data: ?*anyopaque,
    device: Device,
    ndim: i32,
    dtype: DataType,
    shape: [*c]i64,
    strides: [*c]i64,
    byte_offset: u64,
};
const Legacy = extern struct {
    dl_tensor: DLTensor,
    manager_ctx: ?*anyopaque,
    deleter: ?*const fn (*Legacy) callconv(.c) void,
};
const Versioned = extern struct {
    version: extern struct { major: u32, minor: u32 },
    manager_ctx: ?*anyopaque,
    deleter: ?*const fn (*Versioned) callconv(.c) void,
    flags: u64,
    dl_tensor: DLTensor,
};
const read_only = 1;
const is_copied = 2;

pub const Managed = union(enum) {
    legacy: *Legacy,
    versioned: *Versioned,

    fn get(capsule: Object) ?Managed {
        if (py.PyCapsule_IsValid(capsule, "dltensor_versioned") != 0)
            return .{ .versioned = @ptrCast(@alignCast(py.PyCapsule_GetPointer(capsule, "dltensor_versioned").?)) };
        if (py.PyCapsule_IsValid(capsule, "dltensor") != 0)
            return .{ .legacy = @ptrCast(@alignCast(py.PyCapsule_GetPointer(capsule, "dltensor").?)) };
        return null;
    }

    pub fn writable(self: Managed) bool {
        return switch (self) {
            .legacy => false,
            .versioned => |ptr| ptr.flags & read_only == 0,
        };
    }

    pub fn release(self: Managed) void {
        switch (self) {
            inline else => |ptr| if (ptr.deleter) |destroy| destroy(ptr),
        }
    }
};

fn discard(capsule: Object) callconv(.c) void {
    // Consumers rename capsules when taking responsibility for the deleter.
    if (Managed.get(capsule)) |managed| managed.release();
}

fn Export(comptime T: type) type {
    return struct {
        managed: T,
        owner: Object,
        shape: [core.Shape.max_rank]i64,
        stride: [core.Shape.max_rank]i64,

        fn destroy(ptr: *T) callconv(.c) void {
            const box: *@This() = @ptrCast(@alignCast(ptr.manager_ctx.?));
            const owner = box.owner;
            const location = box.managed.dl_tensor.device;
            allocator.destroy(box);
            if (py.Py_IsInitialized() == 0 or py.Py_IsFinalizing() != 0) return;
            // An external consumer can use non-blocking streams outside
            // Arvon's ordering. Drain those uses before the last owner can
            // return this buffer to the legacy-stream cache.
            if (location.kind == 2 and location.id >= 0) {
                const dev = core.Device{ .location = .{ .cuda = @intCast(location.id) } };
                dev.synchronize() catch {};
            }
            const state = py.PyGILState_Ensure();
            defer py.PyGILState_Release(state);
            pyz.decref(owner);
        }

        fn create(owner: Object, view: *const core.Layout, copied: bool, buf: core.device.Buffer) Object {
            const box = allocator.create(@This()) catch return py.PyErr_NoMemory();
            py.Py_IncRef(owner);
            box.owner = owner;
            for (view.dims(), 0..) |d, i| {
                box.shape[i] = d;
                box.stride[i] = @divExact(view.steps()[i], @as(isize, @intCast(view.dtype.width())));
            }
            box.managed.manager_ctx = box;
            box.managed.deleter = destroy;
            box.managed.dl_tensor = .{
                .data = if (view.len() == 0) null else @ptrFromInt(@intFromPtr(buf.handle) + @as(usize, @intCast(view.offset))),
                .device = if (buf.location == .cuda) .{ .kind = 2, .id = @intCast(buf.location.cuda) } else .{ .kind = 1, .id = 0 },
                .ndim = @intCast(view.shape.rank),
                .dtype = DataType.encode(view.dtype),
                .shape = &box.shape,
                .strides = &box.stride,
                .byte_offset = 0,
            };
            if (T == Versioned) {
                box.managed.version = .{ .major = 1, .minor = 0 };
                box.managed.flags = if (copied) is_copied else if (buf.writable) 0 else read_only;
            }
            const result = py.PyCapsule_New(&box.managed, if (T == Legacy) "dltensor" else "dltensor_versioned", discard);
            if (result == null) destroy(&box.managed);
            return result;
        }
    };
}

fn code(loc: core.DeviceLocation) [2]c_int {
    return switch (loc) {
        .cpu => .{ 1, 0 },
        .cuda => |id| .{ 2, @intCast(id) },
        .metal => |id| .{ 8, @intCast(id) },
    };
}

pub fn device(loc: core.DeviceLocation) Object {
    const d = code(loc);
    return py.Py_BuildValue("(ii)", d[0], d[1]);
}

fn pair(obj: Object) ?[2]c_int {
    if (py.PyType_IsSubtype(obj.*.ob_type, &py.PyTuple_Type) == 0) {
        _ = pyz.fail(py.PyExc_TypeError, "expected a pair of integers");
        return null;
    }
    var a: c_int = 0;
    var b: c_int = 0;
    if (py.PyArg_ParseTuple(obj, "ii", &a, &b) == 0) return null;
    return .{ a, b };
}

pub const Request = struct {
    versioned: bool,
    copy: bool,

    pub fn parse(args: Object, kwargs: Object, view: *const core.Layout, writable: bool, loc: core.DeviceLocation) ?Request {
        const names = pyz.keywordNames(&.{ "stream", "max_version", "dl_device", "copy" });
        const none = &py._Py_NoneStruct;
        var stream: Object = none;
        var version: Object = none;
        var target: Object = none;
        var copy: Object = none;
        if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "|O$OOO:__dlpack__", &names, &stream, &version, &target, &copy) == 0) return null;
        if (loc == .metal) return failure(Request, "Metal DLPack is unavailable");
        if (target != none and !std.meta.eql(pair(target) orelse return null, code(loc))) return failure(Request, "DLPack transfer requires an explicit to(device) first");
        if (stream != none) {
            if (loc == .cpu) return failure(Request, "CPU DLPack requires stream=None");
            const stream_id = py.PyLong_AsLongLong(stream);
            if (py.PyErr_Occurred() != null) return null;
            if (stream_id == 0 or stream_id < -1) return failure(Request, "invalid CUDA stream");
        }
        if (copy != none and copy.*.ob_type != &py.PyBool_Type) {
            _ = pyz.fail(py.PyExc_TypeError, "copy must be True, False or None");
            return null;
        }
        const versioned = version != none and (pair(version) orelse return null)[0] >= 1;
        // Default to snapshots for read-only or reversed data. Some consumers
        // ignore READ_ONLY or cannot represent negative strides.
        var aligned = true;
        for (view.steps()) |stride| {
            if (@rem(stride, @as(isize, @intCast(view.dtype.width()))) != 0) aligned = false;
        }
        const want_copy = if (copy == none) !writable or view.hasNegativeStride() or !aligned else py.PyObject_IsTrue(copy) != 0;
        if (!want_copy and !aligned) return failure(Request, "DLPack requires whole-element strides");
        if (!versioned and !want_copy and !writable) return failure(Request, "read-only sharing requires DLPack 1.0");
        return .{ .versioned = versioned, .copy = want_copy };
    }

    pub fn pack(self: Request, obj: Object, view: *const core.Layout, buf: core.device.Buffer) Object {
        if (buf.location == .cuda) {
            buf.validate(view) catch return pyz.fail(py.PyExc_BufferError, "invalid CUDA DLPack view");
            // This synchronous producer finishes all pending work before the
            // consumer accesses its storage on any requested stream.
            const dev = core.Device{ .location = buf.location };
            dev.synchronize() catch return pyz.fail(py.PyExc_RuntimeError, "CUDA synchronization failed");
        }
        if (self.versioned) return Export(Versioned).create(obj, view, self.copy, buf);
        return Export(Legacy).create(obj, view, self.copy, buf);
    }
};

fn failure(comptime T: type, message: [:0]const u8) ?T {
    _ = pyz.fail(py.PyExc_BufferError, message);
    return null;
}

fn requestCapsule(source: Object) Object {
    if (source.*.ob_type == &py.PyCapsule_Type) {
        py.Py_IncRef(source);
        return source;
    }
    const method = py.PyObject_GetAttrString(source, "__dlpack__");
    if (method == null) {
        if (py.PyErr_ExceptionMatches(py.PyExc_AttributeError) != 0)
            return pyz.fail(py.PyExc_TypeError, "expected a DLPack producer or capsule");
        return null;
    }
    defer pyz.decref(method);
    const args = py.PyTuple_New(0);
    if (args == null) return null;
    defer pyz.decref(args);
    const kwargs = py.Py_BuildValue("{s:(ii)}", "max_version", @as(c_int, 1), @as(c_int, 0));
    if (kwargs == null) return null;
    defer pyz.decref(kwargs);
    const no_copy = py.PyBool_FromLong(0);
    if (no_copy == null) return null;
    defer pyz.decref(no_copy);
    if (py.PyDict_SetItemString(kwargs, "copy", no_copy) != 0) return null;
    const capsule = py.PyObject_Call(method, args, kwargs);
    if (capsule == null and py.PyErr_ExceptionMatches(py.PyExc_TypeError) != 0) {
        py.PyErr_Clear();
        return py.PyObject_CallNoArgs(method);
    }
    return capsule;
}

pub const Import = struct {
    managed: Managed,
    layout: core.Layout,
    buffer: core.device.Buffer,
};

pub fn consume(source: Object, spill: ?*core.Layout.Spill) ?Import {
    const capsule = requestCapsule(source);
    if (capsule == null) return null;
    defer pyz.decref(capsule);
    const managed = Managed.get(capsule) orelse return failure(Import, "invalid or already consumed DLPack capsule");
    const tensor = switch (managed) {
        .legacy => |ptr| ptr.dl_tensor,
        .versioned => |ptr| blk: {
            if (ptr.version.major != 1) return failure(Import, "unsupported DLPack version");
            break :blk ptr.dl_tensor;
        },
    };
    const is_cuda = tensor.device.kind == 2 and tensor.device.id >= 0;
    if (!is_cuda and (tensor.device.kind != 1 or tensor.device.id != 0)) return failure(Import, "expected a CPU or CUDA tensor");
    if (tensor.ndim < 0 or tensor.ndim > core.Shape.max_rank or (tensor.ndim > 0 and tensor.shape == null))
        return failure(Import, "invalid DLPack rank or shape");
    const dtype = tensor.dtype.decode() orelse return failure(Import, "unsupported DLPack dtype");
    const rank: usize = @intCast(tensor.ndim);
    var shape: core.Shape.Axes = undefined;
    var strides: core.Shape.Axes = undefined;
    for (0..rank) |i| {
        shape[i] = std.math.cast(isize, tensor.shape[i]) orelse return failure(Import, "invalid DLPack dimension");
        if (tensor.strides != null) strides[i] = std.math.cast(isize, @as(i128, tensor.strides[i]) * dtype.width()) orelse return failure(Import, "invalid DLPack stride");
    }
    const first = if (tensor.data == null) 0 else @as(i128, @intFromPtr(tensor.data)) + tensor.byte_offset;
    var origin: usize = undefined;
    const layout = core.Layout.external(dtype, first, shape[0..rank], if (tensor.strides == null) &.{} else strides[0..rank], &origin, spill) orelse
        return failure(Import, "invalid DLPack layout");
    var buffer = core.device.Buffer{
        .location = .cpu,
        .handle = @ptrFromInt(origin),
        .size = core.device.Buffer.span(&layout) catch return failure(Import, "invalid DLPack memory range"),
        .writable = managed.writable(),
    };
    if (is_cuda) {
        const dev = core.Device{ .location = .{ .cuda = @intCast(tensor.device.id) } };
        // Requesting legacy capsules with no stream is also supported.
        // Synchronize the producer before borrowing through the runtime.
        dev.synchronize() catch return failure(Import, "CUDA device or producer stream unavailable");
        buffer.location = dev.location;
    }
    const used = if (managed == .legacy) "used_dltensor" else "used_dltensor_versioned";
    if (py.PyCapsule_SetName(capsule, used) != 0) return null;
    return .{ .managed = managed, .layout = layout, .buffer = buffer };
}
