//! CPU subset of the DLPack 1.0 ABI, including legacy capsules.
const std = @import("std");
const c = @import("py");
const py = @import("python.zig");
const core = @import("zigo");
const Object = py.Object;
const allocator = std.heap.c_allocator;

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
        if (c.PyCapsule_IsValid(capsule, "dltensor_versioned") != 0)
            return .{ .versioned = @ptrCast(@alignCast(c.PyCapsule_GetPointer(capsule, "dltensor_versioned").?)) };
        if (c.PyCapsule_IsValid(capsule, "dltensor") != 0)
            return .{ .legacy = @ptrCast(@alignCast(c.PyCapsule_GetPointer(capsule, "dltensor").?)) };
        return null;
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
        shape: i64,
        stride: i64,

        fn destroy(ptr: *T) callconv(.c) void {
            const box: *@This() = @ptrCast(@alignCast(ptr.manager_ctx.?));
            const owner = box.owner;
            allocator.destroy(box);
            if (c.Py_IsInitialized() == 0 or c.Py_IsFinalizing() != 0) return;
            const state = c.PyGILState_Ensure();
            defer c.PyGILState_Release(state);
            py.decref(owner);
        }

        fn create(owner: Object, view: core.TensorView, copied: bool) Object {
            const box = allocator.create(@This()) catch return c.PyErr_NoMemory();
            c.Py_IncRef(owner);
            box.owner = owner;
            box.shape = view.shape[0];
            box.stride = @divExact(view.strides[0], @as(isize, @intCast(view.dtype.width())));
            box.managed.manager_ctx = box;
            box.managed.deleter = destroy;
            box.managed.dl_tensor = .{
                .data = if (view.len() == 0) null else @constCast(view.first()),
                .device = .{ .kind = 1, .id = 0 },
                .ndim = 1,
                .dtype = DataType.encode(view.dtype),
                .shape = &box.shape,
                .strides = &box.stride,
                .byte_offset = 0,
            };
            if (T == Versioned) {
                box.managed.version = .{ .major = 1, .minor = 0 };
                box.managed.flags = if (copied) is_copied else read_only;
            }
            const result = c.PyCapsule_New(&box.managed, if (T == Legacy) "dltensor" else "dltensor_versioned", discard);
            if (result == null) destroy(&box.managed);
            return result;
        }
    };
}

pub fn device(_: Object, _: Object) callconv(.c) Object {
    return c.Py_BuildValue("(ii)", @as(c_int, 1), @as(c_int, 0));
}

fn pair(obj: Object) ?[2]c_int {
    if (c.PyType_IsSubtype(obj.*.ob_type, &c.PyTuple_Type) == 0) {
        _ = py.fail(c.PyExc_TypeError, "expected a pair of integers");
        return null;
    }
    var a: c_int = 0;
    var b: c_int = 0;
    if (c.PyArg_ParseTuple(obj, "ii", &a, &b) == 0) return null;
    return .{ a, b };
}

pub const Request = struct {
    versioned: bool,
    copy: bool,

    pub fn parse(args: Object, kwargs: Object) ?Request {
        const names = py.keywordNames(&.{ "stream", "max_version", "dl_device", "copy" });
        const none = &c._Py_NoneStruct;
        var stream: Object = none;
        var version: Object = none;
        var target: Object = none;
        var copy: Object = none;
        if (c.PyArg_ParseTupleAndKeywords(args, kwargs, "|O$OOO:__dlpack__", &names, &stream, &version, &target, &copy) == 0) return null;
        if (stream != none or (target != none and !std.meta.eql(pair(target) orelse return null, [2]c_int{ 1, 0 }))) {
            return failure(Request, "only CPU device (1, 0) with stream=None is supported");
        }
        if (copy != none and copy.*.ob_type != &c.PyBool_Type) {
            _ = py.fail(c.PyExc_TypeError, "copy must be True, False or None");
            return null;
        }
        const versioned = version != none and (pair(version) orelse return null)[0] >= 1;
        const want_copy = copy == none or c.PyObject_IsTrue(copy) != 0;
        if (!versioned and !want_copy) return failure(Request, "read-only sharing requires DLPack 1.0");
        return .{ .versioned = versioned, .copy = want_copy };
    }

    pub fn pack(self: Request, obj: Object, view: core.TensorView) Object {
        if (self.versioned) return Export(Versioned).create(obj, view, self.copy);
        return Export(Legacy).create(obj, view, true);
    }
};

fn failure(comptime T: type, message: [:0]const u8) ?T {
    _ = py.fail(c.PyExc_BufferError, message);
    return null;
}

fn requestCapsule(source: Object) Object {
    if (source.*.ob_type == &c.PyCapsule_Type) {
        c.Py_IncRef(source);
        return source;
    }
    const method = c.PyObject_GetAttrString(source, "__dlpack__");
    if (method == null) {
        if (c.PyErr_ExceptionMatches(c.PyExc_AttributeError) != 0)
            return py.fail(c.PyExc_TypeError, "expected a DLPack producer or capsule");
        return null;
    }
    defer py.decref(method);
    const args = c.PyTuple_New(0);
    if (args == null) return null;
    defer py.decref(args);
    const kwargs = c.Py_BuildValue("{s:(ii)}", "max_version", @as(c_int, 1), @as(c_int, 0));
    if (kwargs == null) return null;
    defer py.decref(kwargs);
    const no_copy = c.PyBool_FromLong(0);
    if (no_copy == null) return null;
    defer py.decref(no_copy);
    if (c.PyDict_SetItemString(kwargs, "copy", no_copy) != 0) return null;
    const capsule = c.PyObject_Call(method, args, kwargs);
    if (capsule == null and c.PyErr_ExceptionMatches(c.PyExc_TypeError) != 0) {
        c.PyErr_Clear();
        return c.PyObject_CallNoArgs(method);
    }
    return capsule;
}

pub const Import = struct {
    managed: Managed,
    view: core.TensorView,
};

pub fn consume(source: Object) ?Import {
    const capsule = requestCapsule(source);
    if (capsule == null) return null;
    defer py.decref(capsule);
    const managed = Managed.get(capsule) orelse return failure(Import, "invalid or already consumed DLPack capsule");
    const tensor = switch (managed) {
        .legacy => |ptr| ptr.dl_tensor,
        .versioned => |ptr| blk: {
            if (ptr.version.major != 1) return failure(Import, "unsupported DLPack version");
            break :blk ptr.dl_tensor;
        },
    };
    if (tensor.device.kind != 1 or tensor.device.id != 0) return failure(Import, "expected a CPU tensor");
    if (tensor.ndim != 1 or tensor.shape == null) return failure(Import, "expected a one-dimensional tensor");
    const dtype = tensor.dtype.decode() orelse return failure(Import, "unsupported DLPack dtype");
    const width: isize = @intCast(dtype.width());
    const n = std.math.cast(isize, tensor.shape[0]) orelse return failure(Import, "invalid DLPack length");
    if (n < 0 or n > @divTrunc(std.math.maxInt(isize), width)) return failure(Import, "invalid DLPack length");
    const step = if (tensor.strides == null) 1 else tensor.strides[0];
    const stride = std.math.cast(isize, @as(i128, step) * width) orelse return failure(Import, "invalid DLPack stride");
    const delta = @as(i128, stride) * @max(0, n - 1);
    // Use the lowest address as the storage origin, even for reversed slices.
    const first = @as(i128, @intFromPtr(tensor.data)) + tensor.byte_offset;
    const low = first + @min(delta, 0);
    if (@abs(delta) + dtype.width() > std.math.maxInt(isize) or
        (n > 0 and (tensor.data == null or low <= 0 or first + @max(delta, 0) + width - 1 > std.math.maxInt(usize))))
        return failure(Import, "invalid DLPack address range");
    const view: core.TensorView = .{
        .data = if (n == 0) (&[_]u8{}).ptr else @ptrFromInt(@as(usize, @intCast(low))),
        .offset = @intCast(first - low),
        .shape = .{n},
        .strides = .{stride},
        .dtype = dtype,
    };
    const used = if (managed == .legacy) "used_dltensor" else "used_dltensor_versioned";
    if (c.PyCapsule_SetName(capsule, used) != 0) return null;
    return .{ .managed = managed, .view = view };
}
