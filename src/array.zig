//! Read-only int64 arrays either own inline elements or hold an exporter
//! alive through a Py_buffer. Only owned arrays are written during construction.
const std = @import("std");
const c = @import("py");
const py = @import("python.zig");
const core = @import("zigo");
const Object = py.Object;
const Type = [*c]c.PyTypeObject;
const Count = py.Count;
const Header = extern struct {
    base: c.PyVarObject,
    count: Count,
    borrowed: ?*py.IntBuffer,
};

fn allocate(t: Type, n: usize) Object {
    if (n > (std.math.maxInt(Count) - @sizeOf(Header)) / 8) return c.PyErr_NoMemory();
    const obj = c.PyType_GenericAlloc(t, @intCast(n));
    if (obj != null) header(obj).count = @intCast(n);
    return obj;
}

fn header(obj: Object) *Header {
    return @ptrCast(obj);
}

fn length(obj: Object) callconv(.c) Count {
    return header(obj).count;
}

fn fromBuffer(cls: Object, source: Object) callconv(.c) Object {
    if (source.*.ob_type == @as(Type, @ptrCast(cls))) {
        c.Py_IncRef(source);
        return source;
    }
    // Keep the Py_buffer at a stable address from acquisition through release.
    const buffer = std.heap.c_allocator.create(py.IntBuffer) catch return c.PyErr_NoMemory();
    if (!buffer.acquire(source)) {
        std.heap.c_allocator.destroy(buffer);
        return null;
    }
    // No inline elements: ob_size stays zero, count is the logical length.
    const obj = allocate(@ptrCast(cls), 0);
    if (obj == null) {
        buffer.release();
        std.heap.c_allocator.destroy(buffer);
        return null;
    }
    header(obj).borrowed = buffer;
    header(obj).count = @intCast(buffer.values().len);
    return obj;
}

fn traverse(obj: Object, visit: c.visitproc, arg: ?*anyopaque) callconv(.c) c_int {
    const status = visit.?(@ptrCast(obj.*.ob_type), arg);
    if (status != 0) return status;
    if (header(obj).borrowed) |buffer| return visit.?(buffer.view.obj, arg);
    return 0;
}

fn dealloc(obj: Object) callconv(.c) void {
    const t = obj.*.ob_type;
    c.PyObject_GC_UnTrack(obj);
    if (header(obj).borrowed) |buffer| {
        buffer.release();
        std.heap.c_allocator.destroy(buffer);
    }
    c.PyObject_GC_Del(obj);
    py.decref(@ptrCast(t));
}

fn elements(obj: Object) []align(1) const i64 {
    if (header(obj).borrowed) |buffer| return buffer.values();
    return ownedElements(obj);
}

fn ownedElements(obj: Object) []align(1) i64 {
    std.debug.assert(header(obj).borrowed == null);
    const bytes: [*]u8 = @ptrCast(obj);
    const ptr: [*]align(1) i64 = @ptrCast(bytes + @sizeOf(Header));
    return ptr[0..@intCast(length(obj))];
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
    return py.integer(elements(obj)[@intCast(index)]);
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
    const result = allocate(obj.*.ob_type, @intCast(n));
    if (result == null) return null;
    const src = elements(obj);
    for (ownedElements(result), 0..) |*dest, i| {
        const offset = start + @as(Count, @intCast(i)) * step;
        dest.* = src[@intCast(offset)];
    }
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
    // FillInfo holds a strong reference to obj for the lifetime of the view.
    if (c.PyBuffer_FillInfo(view, obj, @constCast(elements(obj).ptr), length(obj) * 8, 1, flags) != 0) return -1;
    view.*.itemsize = 8;
    if (flags & c.PyBUF_FORMAT != 0) view.*.format = @constCast("q");
    if (flags & c.PyBUF_ND != 0) view.*.shape = &header(obj).count;
    if (flags & c.PyBUF_STRIDES == c.PyBUF_STRIDES) view.*.strides = &view.*.itemsize;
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
            const lhs = if (a) elements(left) else null;
            const rhs = if (b) elements(right) else null;
            for (ownedElements(result), 0..) |*out, i| {
                out.* = core.compute(op, if (lhs) |x| x[i] else scalar, if (rhs) |x| x[i] else scalar) catch |err| {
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

fn reduce(comptime op: enum { sum, squares, min, max, mean }) c.PyCFunction {
    return struct {
        fn apply(obj: Object, _: Object) callconv(.c) Object {
            const values = elements(obj);
            if (values.len == 0 and op != .sum and op != .squares)
                return py.fail(c.PyExc_ValueError, "empty Array");
            const result = switch (op) {
                .sum => core.sum(values),
                .squares => core.sumSquares(values),
                .mean => return c.PyFloat_FromDouble(core.mean(values)),
                .min, .max => {
                    var best = values[0];
                    for (values[1..]) |value| best = if (op == .min) @min(best, value) else @max(best, value);
                    return py.integer(best);
                },
            };
            return py.integer(result catch return py.overflow("result exceeds signed 64-bit range"));
        }
    }.apply;
}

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
        .itemsize = @sizeOf(i64),
        .flags = c.Py_TPFLAGS_DEFAULT | c.Py_TPFLAGS_IMMUTABLETYPE | c.Py_TPFLAGS_HAVE_GC,
        .slots = &slots,
    };
    const t = c.PyType_FromSpec(&spec);
    if (t == null) return false;
    defer py.decref(t);
    return c.PyModule_AddObjectRef(module, "Array", t) == 0;
}
