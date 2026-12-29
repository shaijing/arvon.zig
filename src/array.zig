//! Python Array ties an independent layout to its storage lifetime.
const std = @import("std");
const c = @import("py");
const py = @import("python.zig");
const core = @import("zigo");
const Object = py.Object;
const Type = [*c]c.PyTypeObject;
const Count = py.Count;
const Storage = @import("storage.zig").Storage;
const ArrayView = core.ArrayView;

const Header = extern struct {
    base: c.PyObject,
    storage: *Storage,
    view: ArrayView,
    // Only a root owns storage. Views retain the root, never intermediate views.
    owner: Object,
};

fn wrap(t: Type, storage: *Storage) Object {
    const obj = c.PyType_GenericAlloc(t, 0);
    if (obj == null) {
        storage.destroy();
        return null;
    }
    const h = header(obj);
    h.storage = storage;
    h.view = ArrayView.init(storage.values());
    h.owner = null;
    return obj;
}

fn allocate(t: Type, n: usize) Object {
    if (n > std.math.maxInt(Count) / @sizeOf(i64)) return c.PyErr_NoMemory();
    return wrap(t, Storage.allocate(n) orelse return c.PyErr_NoMemory());
}

fn header(obj: Object) *Header {
    return @ptrCast(obj);
}

fn length(obj: Object) callconv(.c) Count {
    return header(obj).view.shape[0];
}

fn fromBuffer(cls: Object, source: Object) callconv(.c) Object {
    if (source.*.ob_type == @as(Type, @ptrCast(cls))) {
        c.Py_IncRef(source);
        return source;
    }
    return wrap(@ptrCast(cls), Storage.borrow(source) orelse return null);
}

fn traverse(obj: Object, visit: c.visitproc, arg: ?*anyopaque) callconv(.c) c_int {
    const status = visit.?(@ptrCast(obj.*.ob_type), arg);
    if (status != 0) return status;
    const h = header(obj);
    const ref = if (h.owner != null) h.owner else h.storage.exporter();
    return if (ref != null) visit.?(ref, arg) else 0;
}

fn dealloc(obj: Object) callconv(.c) void {
    const t = obj.*.ob_type;
    c.PyObject_GC_UnTrack(obj);
    const h = header(obj);
    if (h.owner != null) py.decref(h.owner) else h.storage.destroy();
    c.PyObject_GC_Del(obj);
    py.decref(@ptrCast(t));
}

// Only freshly allocated outputs can be written.
fn ownedElements(obj: Object) []i64 {
    const h = header(obj);
    std.debug.assert(h.owner == null);
    return h.storage.owned;
}

fn copyArray(obj: Object, _: Object) callconv(.c) Object {
    const view = header(obj).view;
    const result = allocate(obj.*.ob_type, view.len());
    if (result == null) return null;
    const dest = ownedElements(result);
    if (view.contiguous()) |data| {
        @memcpy(dest, data);
    } else {
        for (dest, 0..) |*item, i| item.* = view.at(i);
    }
    return result;
}

fn copy(t: Type, values: []align(1) const i64) Object {
    const result = allocate(t, values.len);
    if (result != null) @memcpy(ownedElements(result), values);
    return result;
}

fn construct(t: Type, args: Object, kwargs: Object) callconv(.c) Object {
    const count = c.PyTuple_Size(args);
    if (count > 1 or (kwargs != null and c.PyDict_Size(kwargs) != 0))
        return py.fail(c.PyExc_TypeError, "Array() accepts at most one positional iterable");
    if (count == 0) return allocate(t, 0);
    const source = c.PyTuple_GetItem(args, 0);
    if (source.*.ob_type == t) return copyArray(source, null);
    // Copy a matching buffer directly, without boxing each integer.
    if (c.PyObject_CheckBuffer(source) != 0) {
        var buffer: py.IntBuffer = undefined;
        if (buffer.acquire(source)) {
            defer buffer.release();
            return copy(t, buffer.values());
        }
        // Other formats and strided views can still be integer iterables.
        if (c.PyErr_ExceptionMatches(c.PyExc_TypeError) == 0 and
            c.PyErr_ExceptionMatches(c.PyExc_BufferError) == 0) return null;
        c.PyErr_Clear();
    }
    const iter = c.PyObject_GetIter(source);
    if (iter == null) return null;
    defer py.decref(iter);
    // For common sized inputs write directly to the final allocation.
    const kind = source.*.ob_type;
    if (kind == &c.PyList_Type or kind == &c.PyTuple_Type or kind == &c.PyRange_Type) {
        const n = c.PyObject_Size(source);
        if (n < 0) return null;
        const result = allocate(t, @intCast(n));
        if (result == null) return null;
        for (ownedElements(result)) |*value| {
            const item = c.PyIter_Next(iter);
            if (item == null) {
                py.decref(result);
                if (c.PyErr_Occurred() != null) return null;
                return py.fail(c.PyExc_RuntimeError, "input changed size during conversion");
            }
            defer py.decref(item);
            var converted: i64 = undefined;
            if (c.PyLong_AsInt64(item, &converted) != 0) {
                py.decref(result);
                return null;
            }
            value.* = converted;
        }
        if (kind == &c.PyList_Type and c.PyObject_Size(source) != n) {
            py.decref(result);
            return py.fail(c.PyExc_RuntimeError, "input changed size during conversion");
        }
        return result;
    }
    const allocator = std.heap.c_allocator;
    var values: std.ArrayList(i64) = .empty;
    defer values.deinit(allocator);
    while (true) {
        const item = c.PyIter_Next(iter);
        if (item == null) break;
        defer py.decref(item);
        var value: i64 = undefined;
        if (c.PyLong_AsInt64(item, &value) != 0) return null;
        values.append(allocator, value) catch return c.PyErr_NoMemory();
    }
    if (c.PyErr_Occurred() != null) return null;
    return copy(t, values.items);
}

fn getItem(obj: Object, index: Count) callconv(.c) Object {
    // The sequence protocol already normalizes negative indices.
    if (index < 0 or index >= length(obj)) return py.fail(c.PyExc_IndexError, "Array index out of range");
    return py.integer(header(obj).view.at(@intCast(index)));
}

fn subscript(obj: Object, key: Object) callconv(.c) Object {
    if (key.*.ob_type != &c.PySlice_Type) {
        const index = c.PyNumber_AsSsize_t(key, c.PyExc_IndexError);
        if (index == -1 and c.PyErr_Occurred() != null) return null;
        return getItem(obj, if (index < 0) index + length(obj) else index);
    }
    var start: Count = undefined;
    var stop: Count = undefined;
    var step: Count = undefined;
    if (c.PySlice_Unpack(key, &start, &stop, &step) != 0) return null;
    const n = c.PySlice_AdjustIndices(length(obj), &start, &stop, step);
    const result = c.PyType_GenericAlloc(obj.*.ob_type, 0);
    if (result == null) return null;
    const src = header(obj);
    const dest = header(result);
    dest.storage = src.storage;
    dest.view = src.view.slice(start, n, step);
    dest.owner = if (src.owner != null) src.owner else obj;
    c.Py_IncRef(dest.owner);
    return result;
}

fn repr(obj: Object) callconv(.c) Object {
    if (length(obj) > 16) return c.PyUnicode_FromFormat("zigo.Array(<%zd int64 values>)", length(obj));
    const items = c.PySequence_List(obj);
    if (items == null) return null;
    defer py.decref(items);
    return c.PyUnicode_FromFormat("zigo.Array(%R)", items);
}

fn getBuffer(obj: Object, view: [*c]c.Py_buffer, flags: c_int) callconv(.c) c_int {
    const layout = &header(obj).view;
    const wants_strides = flags & c.PyBUF_STRIDES == c.PyBUF_STRIDES;
    const contiguous_flags = (c.PyBUF_C_CONTIGUOUS | c.PyBUF_F_CONTIGUOUS | c.PyBUF_ANY_CONTIGUOUS) & ~c.PyBUF_STRIDES;
    if (!layout.isContiguous() and (!wants_strides or flags & contiguous_flags != 0)) {
        c.PyErr_SetString(c.PyExc_BufferError, "a contiguous buffer requires a copy of this view");
        return -1;
    }
    if (c.PyBuffer_FillInfo(view, obj, @constCast(layout.first()), length(obj) * 8, 1, flags) != 0) return -1;
    view.*.itemsize = 8;
    if (flags & c.PyBUF_FORMAT != 0) view.*.format = @constCast("q");
    if (flags & c.PyBUF_ND != 0) view.*.shape = &layout.shape;
    if (wants_strides) view.*.strides = &layout.strides;
    return 0;
}

fn isArray(obj: Object) bool {
    // Detect reflected operations without caching a type across interpreters.
    return c.PyType_GetSlot(obj.*.ob_type, c.Py_tp_new) == @as(*const anyopaque, @ptrCast(&construct));
}

fn binary(comptime op: core.Op) c.binaryfunc {
    return struct {
        fn apply(left: Object, right: Object) callconv(.c) Object {
            const a = isArray(left);
            const b = isArray(right);
            if (!a and !b) return py.notImplemented();
            const array = if (a) left else right;
            const n = length(array);
            var scalar: i64 = 0;
            if (a and b) {
                if (length(right) != n) return py.fail(c.PyExc_ValueError, "Array lengths must match");
            } else {
                const other = if (a) right else left;
                if (c.PyIndex_Check(other) == 0) return py.notImplemented();
                if (c.PyLong_AsInt64(other, &scalar) != 0) return null;
            }
            const result = allocate(array.*.ob_type, @intCast(n));
            if (result == null) return null;
            const lhs = if (a) header(left).view else null;
            const rhs = if (b) header(right).view else null;
            for (ownedElements(result), 0..) |*out, i| {
                out.* = core.compute(op, if (lhs) |x| x.at(i) else scalar, if (rhs) |x| x.at(i) else scalar) catch |err| {
                    py.decref(result);
                    return switch (err) {
                        error.Overflow => py.overflow("Array result exceeds signed 64-bit range"),
                        error.DivisionByZero => py.fail(c.PyExc_ZeroDivisionError, "integer division by zero"),
                    };
                };
            }
            return result;
        }
    }.apply;
}

const Reduction = enum { sum, squares, min, max, mean };

pub fn arrayView(obj: Object) ?ArrayView {
    return if (isArray(obj)) header(obj).view else null;
}

fn reduce(comptime op: Reduction) c.PyCFunction {
    return struct {
        fn apply(obj: Object, _: Object) callconv(.c) Object {
            const view = header(obj).view;
            if (view.len() == 0 and op != .sum and op != .squares)
                return py.fail(c.PyExc_ValueError, "empty Array");
            const result = switch (op) {
                .sum => core.sumView(view),
                .squares => core.squaresView(view),
                .mean => return c.PyFloat_FromDouble(core.meanView(view)),
                .min, .max => {
                    var best = view.at(0);
                    for (1..view.len()) |i| best = if (op == .min) @min(best, view.at(i)) else @max(best, view.at(i));
                    return py.integer(best);
                },
            };
            return py.integer(result catch return py.overflow("result exceeds signed 64-bit range"));
        }
    }.apply;
}

fn property(comptime field: enum { shape, strides, offset, base, ndim, itemsize, nbytes, dtype }) c.PyGetSetDef {
    return .{ .name = @tagName(field), .get = struct {
        fn get(obj: Object, _: ?*anyopaque) callconv(.c) Object {
            const h = header(obj);
            return switch (field) {
                .shape => c.Py_BuildValue("(n)", h.view.shape[0]),
                .strides => c.Py_BuildValue("(n)", h.view.strides[0]),
                .offset => py.integer(h.view.offset),
                .base => blk: {
                    const base = if (h.owner != null) h.owner else h.storage.exporter();
                    const ref: Object = if (base != null) base else &c._Py_NoneStruct;
                    c.Py_IncRef(ref);
                    break :blk ref;
                },
                .ndim => py.integer(1),
                .itemsize => py.integer(8),
                .nbytes => py.integer(length(obj) * 8),
                .dtype => c.PyUnicode_FromString("int64"),
            };
        }
    }.get };
}

var properties = [_]c.PyGetSetDef{
    property(.shape), property(.strides),  property(.offset), property(.base),
    property(.ndim),  property(.itemsize), property(.nbytes), property(.dtype),
    .{},
};

fn toList(obj: Object, _: Object) callconv(.c) Object {
    return c.PySequence_List(obj);
}

var methods = [_]c.PyMethodDef{
    .{
        .ml_name = "from_buffer",
        .ml_meth = fromBuffer,
        .ml_flags = c.METH_CLASS | c.METH_O,
        .ml_doc = "Borrow a contiguous 1-D native int64 buffer without copying.",
    },
    py.noArgs("sum", reduce(.sum), "Return the checked sum."),
    py.noArgs("sum_squares", reduce(.squares), "Return the checked sum of squares."),
    py.noArgs("mean", reduce(.mean), "Return the arithmetic mean."),
    py.noArgs("min", reduce(.min), "Return the least element."),
    py.noArgs("max", reduce(.max), "Return the greatest element."),
    py.noArgs("copy", copyArray, "Return an independent contiguous Array."),
    py.noArgs("tolist", toList, "Copy the elements to a Python list."),
    .{},
};

fn slot(id: c_int, ptr: anytype) c.PyType_Slot {
    return .{ .slot = id, .pfunc = @ptrCast(@constCast(ptr)) };
}

pub fn register(module: Object) bool {
    var slots = [_]c.PyType_Slot{
        slot(c.Py_tp_new, &construct),
        slot(c.Py_tp_traverse, &traverse),
        slot(c.Py_tp_dealloc, &dealloc),
        slot(c.Py_tp_methods, &methods),
        slot(c.Py_tp_getset, &properties),
        slot(c.Py_tp_repr, &repr),
        slot(c.Py_mp_subscript, &subscript),
        slot(c.Py_sq_length, &length),
        slot(c.Py_sq_item, &getItem),
        slot(c.Py_bf_getbuffer, &getBuffer),
        slot(c.Py_nb_add, binary(.add).?),
        slot(c.Py_nb_subtract, binary(.sub).?),
        slot(c.Py_nb_multiply, binary(.mul).?),
        slot(c.Py_nb_floor_divide, binary(.floor_div).?),
        .{},
    };
    var spec = c.PyType_Spec{
        .name = "zigo.Array",
        .basicsize = @sizeOf(Header),

        .flags = c.Py_TPFLAGS_DEFAULT | c.Py_TPFLAGS_IMMUTABLETYPE | c.Py_TPFLAGS_HAVE_GC,
        .slots = &slots,
    };
    const t = c.PyType_FromSpec(&spec);
    if (t == null) return false;
    defer py.decref(t);
    return c.PyModule_AddObjectRef(module, "Array", t) == 0;
}
