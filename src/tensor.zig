//! Python Tensor ties an independent layout to its storage lifetime.
const std = @import("std");
const py = @import("py");
const pyz = @import("python.zig");
const core = @import("zigo");
const DType = core.DType;
const dlpack = @import("dlpack.zig");
const scalar = @import("scalar.zig");
const Object = pyz.Object;
const Type = [*c]py.PyTypeObject;
const Count = pyz.Count;
const Storage = @import("storage.zig").Storage;
const TensorView = core.TensorView;

const Header = extern struct {
    base: py.PyObject,
    storage: *Storage,
    view: TensorView,
    // Only a root owns storage. Views retain the root, never intermediate views.
    owner: Object,
};

fn wrap(t: Type, storage: *Storage, view: TensorView) Object {
    const obj = py.PyType_GenericAlloc(t, 0);
    if (obj == null) {
        storage.destroy();
        return null;
    }
    const h = header(obj);
    h.storage = storage;
    h.view = view;
    h.owner = null;
    return obj;
}

fn allocate(t: Type, n: usize, dtype: DType) Object {
    if (n > std.math.maxInt(Count) / dtype.width()) return py.PyErr_NoMemory();
    const storage = Storage.allocate(n * dtype.width()) orelse return py.PyErr_NoMemory();
    return wrap(t, storage, TensorView.fromBytes(storage.owned, dtype));
}

fn header(obj: Object) *Header {
    return @ptrCast(obj);
}

fn length(obj: Object) callconv(.c) Count {
    return header(obj).view.shape[0];
}

fn fromDLPack(cls: Object, source: Object) callconv(.c) Object {
    if (source.*.ob_type == @as(Type, @ptrCast(cls))) return share(source, header(source).view);
    const imported = dlpack.consume(source) orelse return null;
    const storage = Storage.adopt(imported.managed) orelse return py.PyErr_NoMemory();
    return wrap(@ptrCast(cls), storage, imported.view);
}

fn toDLPack(obj: Object, args: Object, kwargs: Object) callconv(.c) Object {
    const request = dlpack.Request.parse(args, kwargs) orelse return null;
    if (!request.copy) return request.pack(obj, header(obj).view);
    const snapshot = copyTensor(obj, null);
    if (snapshot == null) return null;
    defer pyz.decref(snapshot);
    return request.pack(snapshot, header(snapshot).view);
}

fn fromBuffer(cls: Object, args: Object, kwargs: Object) callconv(.c) Object {
    const names = pyz.keywordNames(&.{ "source", "dtype", "count", "offset" });
    var source: Object = null;
    var arg: Object = &py._Py_NoneStruct;
    var count: Count = -1;
    var offset: Count = 0;
    if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "O|Onn:from_buffer", &names, &source, &arg, &count, &offset) == 0) return null;
    const dtype: ?DType = if (arg == &py._Py_NoneStruct) null else scalar.dtype(arg) orelse return null;
    return borrowBuffer(cls, source, dtype, count, offset);
}

fn borrowBuffer(cls: Object, source: Object, raw: ?DType, count: Count, offset: Count) Object {
    if (count < -1 or offset < 0) return pyz.fail(py.PyExc_ValueError, "count must be >= -1 and offset must be nonnegative");
    if (source.*.ob_type == @as(Type, @ptrCast(cls)) and raw == null and count == -1 and offset == 0) {
        py.Py_IncRef(source);
        return source;
    }
    const storage = Storage.borrow(source, raw) orelse return null;
    const dtype = storage.borrowed.dtype;
    const width: Count = @intCast(dtype.width());
    const remaining = storage.borrowed.view.len - offset;
    if (remaining < 0 or count > @divTrunc(remaining, width) or (count == -1 and @rem(remaining, width) != 0)) {
        storage.destroy();
        return pyz.fail(py.PyExc_ValueError, "buffer range does not fit a whole number of requested elements");
    }
    const size: usize = @intCast(if (count == -1) remaining else count * width);
    var view = TensorView.fromBytes(storage.borrowed.bytes()[0..size], dtype);
    view.offset = offset;
    return wrap(@ptrCast(cls), storage, view);
}

fn reinterpret(obj: Object, dtype: DType) Object {
    const view = header(obj).view.reinterpret(dtype) orelse
        return pyz.fail(py.PyExc_ValueError, "changing itemsize requires contiguous data and a whole number of elements");
    return share(obj, view);
}

fn viewAs(obj: Object, args: Object, kwargs: Object) callconv(.c) Object {
    const names = pyz.keywordNames(&.{"dtype"});
    var arg: Object = null;
    if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "O:view", &names, &arg) == 0) return null;
    return reinterpret(obj, scalar.dtype(arg) orelse return null);
}

fn bf16Bits(obj: Object, _: Object) callconv(.c) Object {
    if (header(obj).view.dtype != .bfloat16) return pyz.fail(py.PyExc_TypeError, "bf16_bits requires a bfloat16 Tensor");
    return reinterpret(obj, .uint16);
}

fn fromBf16Bits(cls: Object, source: Object) callconv(.c) Object {
    const raw = borrowBuffer(cls, source, null, -1, 0);
    if (raw == null) return null;
    defer pyz.decref(raw);
    if (header(raw).view.dtype != .uint16) return pyz.fail(py.PyExc_TypeError, "expected native uint16 storage for bfloat16 bits");
    return reinterpret(raw, .bfloat16);
}

fn traverse(obj: Object, visit: py.visitproc, arg: ?*anyopaque) callconv(.c) c_int {
    const status = visit.?(@ptrCast(obj.*.ob_type), arg);
    if (status != 0) return status;
    const h = header(obj);
    const ref = if (h.owner != null) h.owner else h.storage.exporter();
    return if (ref != null) visit.?(ref, arg) else 0;
}

fn dealloc(obj: Object) callconv(.c) void {
    const t = obj.*.ob_type;
    py.PyObject_GC_UnTrack(obj);
    const h = header(obj);
    if (h.owner != null) pyz.decref(h.owner) else h.storage.destroy();
    py.PyObject_GC_Del(obj);
    pyz.decref(@ptrCast(t));
}

// Only freshly allocated outputs can be written.
fn output(obj: Object, comptime T: type) []align(1) T {
    const h = header(obj);
    std.debug.assert(h.owner == null and h.view.dtype.width() == @sizeOf(T));
    const ptr: [*]align(1) T = @ptrCast(h.storage.owned.ptr);
    return ptr[0..h.view.len()];
}

fn convert(t: Type, view: TensorView, dtype: DType) Object {
    if (view.dtype.isComplex() and !dtype.isComplex() and dtype != .boolean) {
        if (py.PyErr_WarnEx(py.PyExc_RuntimeWarning, "Casting complex values to real discards the imaginary part", 1) < 0) return null;
    }
    const result = allocate(t, view.len(), dtype);
    if (result == null) return null;
    if (view.dtype == dtype) {
        const dest = header(result).storage.owned;
        if (view.isContiguous()) {
            @memcpy(dest, view.first()[0..dest.len]);
        } else {
            const width = dtype.width();
            for (0..view.len()) |i| @memcpy(dest[i * width ..][0..width], view.bytesAt(i)[0..width]);
        }
    } else switch (dtype) {
        inline else => |d| {
            for (output(result, d.Type()), 0..) |*item, i| {
                item.* = view.readAs(d.Type(), i) catch {
                    pyz.decref(result);
                    return pyz.overflow("value outside target dtype range");
                };
            }
        },
    }
    return result;
}

fn copyTensor(obj: Object, _: Object) callconv(.c) Object {
    const view = header(obj).view;
    return convert(obj.*.ob_type, view, view.dtype);
}

fn astype(obj: Object, arg: Object) callconv(.c) Object {
    return convert(obj.*.ob_type, header(obj).view, scalar.dtype(arg) orelse return null);
}

fn inferSequence(source: Object, n: Count) ?DType {
    if (n == 0 or source.*.ob_type == &py.PyRange_Type) return .int64;
    var inferred: DType = .boolean;
    var i: Count = 0;
    while (i < n) : (i += 1) {
        const item = if (source.*.ob_type == &py.PyList_Type)
            py.PyList_GetItem(source, i)
        else
            py.PyTuple_GetItem(source, i);
        if (item == null) return null;
        inferred = inferred.promote(scalar.infer(item) orelse .int64);
        if (inferred == .complex128) break;
    }
    return inferred;
}

fn fill(comptime T: type, result: Object, iter: Object) bool {
    for (output(result, T)) |*dest| {
        const item = py.PyIter_Next(iter);
        if (item == null) {
            if (py.PyErr_Occurred() == null) py.PyErr_SetString(py.PyExc_RuntimeError, "input changed size during conversion");
            return false;
        }
        defer pyz.decref(item);
        dest.* = scalar.unbox(T, item) orelse return false;
    }
    return true;
}

fn construct(t: Type, args: Object, kwargs: Object) callconv(.c) Object {
    const count = py.PyTuple_Size(args);
    const kw = if (kwargs == null) null else py.PyDict_GetItemString(kwargs, "dtype");
    if (count > 2 or (count == 2 and kw != null) or
        (kwargs != null and py.PyDict_Size(kwargs) != @as(Count, @intFromBool(kw != null))))
        return pyz.fail(py.PyExc_TypeError, "expected Tensor(iterable, dtype=None)");
    const arg = if (count == 2) py.PyTuple_GetItem(args, 1) else kw;
    const requested: ?DType = if (arg == null or arg == &py._Py_NoneStruct) null else scalar.dtype(arg) orelse return null;
    if (count == 0) return allocate(t, 0, requested orelse .int64);
    const source = py.PyTuple_GetItem(args, 0);
    if (source.*.ob_type == t) {
        const view = header(source).view;
        return convert(t, view, requested orelse view.dtype);
    }
    if (py.PyObject_CheckBuffer(source) != 0) {
        var buffer: pyz.Buffer = undefined;
        if (!buffer.acquireStrided(source)) return null;
        defer buffer.release();
        const dtype = requested orelse buffer.dtype;
        if (py.PyBuffer_IsContiguous(&buffer.view, 'C') != 0)
            return convert(t, TensorView.fromBytes(buffer.bytes(), buffer.dtype), dtype);

        // Pack external strides without converting through Python scalar objects.
        const n = @as(usize, @intCast(buffer.view.len)) / buffer.dtype.width();
        const packed_tensor = allocate(t, n, buffer.dtype);
        if (packed_tensor == null) return null;
        const dest = header(packed_tensor).storage.owned;
        if (py.PyBuffer_ToContiguous(dest.ptr, &buffer.view, buffer.view.len, 'C') != 0) {
            pyz.decref(packed_tensor);
            return null;
        }
        if (dtype == buffer.dtype) return packed_tensor;
        defer pyz.decref(packed_tensor);
        return convert(t, header(packed_tensor).view, dtype);
    }

    // Snapshot one-shot iterators for inference. Common sized inputs are read directly.
    const kind = source.*.ob_type;
    const direct = kind == &py.PyList_Type or kind == &py.PyTuple_Type or kind == &py.PyRange_Type;
    const seq = if (direct) source else py.PySequence_Tuple(source);
    if (seq == null) return null;
    defer if (!direct) pyz.decref(seq);
    const n = py.PyObject_Size(seq);
    if (n < 0) return null;
    const dtype = requested orelse (inferSequence(seq, n) orelse return null);
    const iter = py.PyObject_GetIter(seq);
    if (iter == null) return null;
    defer pyz.decref(iter);
    const result = allocate(t, @intCast(n), dtype);
    if (result == null) return null;
    const ok = switch (dtype) {
        inline else => |d| fill(d.Type(), result, iter),
    };
    if (!ok or (kind == &py.PyList_Type and py.PyObject_Size(seq) != n)) {
        pyz.decref(result);
        if (!ok) return null;
        return pyz.fail(py.PyExc_RuntimeError, "input changed size during conversion");
    }
    return result;
}

fn getItem(obj: Object, index: Count) callconv(.c) Object {
    if (index < 0 or index >= length(obj)) return pyz.fail(py.PyExc_IndexError, "Tensor index out of range");
    const view = header(obj).view;
    return switch (view.dtype) {
        inline else => |d| scalar.box(view.read(d.Type(), @intCast(index))),
    };
}

fn subscript(obj: Object, key: Object) callconv(.c) Object {
    if (key.*.ob_type != &py.PySlice_Type) {
        const index = py.PyNumber_AsSsize_t(key, py.PyExc_IndexError);
        if (index == -1 and py.PyErr_Occurred() != null) return null;
        return getItem(obj, if (index < 0) index + length(obj) else index);
    }
    var start: Count = undefined;
    var stop: Count = undefined;
    var step: Count = undefined;
    if (py.PySlice_Unpack(key, &start, &stop, &step) != 0) return null;
    const n = py.PySlice_AdjustIndices(length(obj), &start, &stop, step);
    return share(obj, header(obj).view.slice(start, n, step));
}

fn share(obj: Object, view: TensorView) Object {
    const result = py.PyType_GenericAlloc(obj.*.ob_type, 0);
    if (result == null) return null;
    const src = header(obj);
    const dest = header(result);
    dest.storage = src.storage;
    dest.view = view;
    dest.owner = if (src.owner != null) src.owner else obj;
    py.Py_IncRef(dest.owner);
    return result;
}

fn repr(obj: Object) callconv(.c) Object {
    const dtype = header(obj).view.dtype;
    if (length(obj) > 16) return py.PyUnicode_FromFormat("zigo.Tensor(<%zd %s values>)", length(obj), dtype.name().ptr);
    const items = py.PySequence_List(obj);
    if (items == null) return null;
    defer pyz.decref(items);
    if (dtype == .int64) return py.PyUnicode_FromFormat("zigo.Tensor(%R)", items);
    return py.PyUnicode_FromFormat("zigo.Tensor(%R, dtype='%s')", items, dtype.name().ptr);
}

fn getBuffer(obj: Object, view: [*c]py.Py_buffer, flags: c_int) callconv(.c) c_int {
    const layout = &header(obj).view;
    if (flags & py.PyBUF_FORMAT != 0 and layout.dtype.format() == null) {
        py.PyErr_SetString(py.PyExc_BufferError, "no BF16 buffer format; use bf16_bits() or astype('float32')");
        return -1;
    }
    const wants_strides = flags & py.PyBUF_STRIDES == py.PyBUF_STRIDES;
    const contiguous_flags = (py.PyBUF_C_CONTIGUOUS | py.PyBUF_F_CONTIGUOUS | py.PyBUF_ANY_CONTIGUOUS) & ~py.PyBUF_STRIDES;
    if (!layout.isContiguous() and (!wants_strides or flags & contiguous_flags != 0)) {
        py.PyErr_SetString(py.PyExc_BufferError, "a contiguous buffer requires a copy of this view");
        return -1;
    }
    if (py.PyBuffer_FillInfo(view, obj, @constCast(layout.first()), @intCast(layout.nbytes()), 1, flags) != 0) return -1;
    view.*.itemsize = @intCast(layout.dtype.width());
    if (flags & py.PyBUF_FORMAT != 0) view.*.format = @constCast(layout.dtype.format().?.ptr);
    if (flags & py.PyBUF_ND != 0) view.*.shape = &layout.shape;
    if (wants_strides) view.*.strides = &layout.strides;
    return 0;
}

fn isTensor(obj: Object) bool {
    // Detect reflected operations without caching a type across interpreters.
    return py.PyType_GetSlot(obj.*.ob_type, py.Py_tp_new) == @as(*const anyopaque, @ptrCast(&construct));
}

fn resultType(comptime op: core.Op, a: ?TensorView, b: ?TensorView, other: Object) ?DType {
    var dtype = (a orelse b.?).dtype;
    if (a != null and b != null) {
        dtype = dtype.promote(b.?.dtype);
    } else {
        // Python scalars have weak precision: a float32 tensor stays float32.
        const kind = scalar.infer(other) orelse return null;
        if (dtype == .boolean) dtype = kind;
        if (kind.isComplex() and !dtype.isComplex()) {
            dtype = if (dtype == .bfloat16 or dtype == .float16 or dtype == .float32) .complex64 else .complex128;
        }
        if (kind.isFloat() and !dtype.isFloat() and !dtype.isComplex()) dtype = .float64;
    }
    if (op == .div and !dtype.isFloat() and !dtype.isComplex()) return .float64;
    if (dtype == .boolean and op == .floor_div) return .int8;
    return dtype;
}

fn calculate(comptime T: type, op: core.Op, result: Object, a: ?TensorView, b: ?TensorView, other: Object) bool {
    const value: T = if (a == null or b == null) scalar.unbox(T, other) orelse return false else undefined;
    for (output(result, T), 0..) |*dest, i| {
        // Promotion guarantees that each tensor operand fits the result type.
        const x = if (a) |v| v.readAs(T, i) catch unreachable else value;
        const y = if (b) |v| v.readAs(T, i) catch unreachable else value;
        dest.* = core.arithmetic(T, op, x, y) catch |err| {
            switch (err) {
                error.Overflow => _ = pyz.overflow("Tensor result outside dtype range"),
                error.DivisionByZero => _ = pyz.fail(py.PyExc_ZeroDivisionError, "division by zero"),
                error.InvalidOperation => _ = pyz.fail(py.PyExc_TypeError, "unsupported operation for dtype"),
            }
            return false;
        };
    }
    return true;
}

fn binary(comptime op: core.Op) py.binaryfunc {
    return struct {
        fn apply(left: Object, right: Object) callconv(.c) Object {
            const a = tensorView(left);
            const b = tensorView(right);
            if (a == null and b == null) return pyz.notImplemented();
            const tensor = if (a != null) left else right;
            const other = if (a != null) right else left;
            const n = length(tensor);
            if (a != null and b != null and length(right) != n)
                return pyz.fail(py.PyExc_ValueError, "Tensor lengths must match");
            const dtype = resultType(op, a, b, other) orelse return pyz.notImplemented();
            if (dtype.isComplex() and op == .floor_div) return pyz.fail(py.PyExc_TypeError, "complex floor division is not supported");
            if (dtype == .boolean and op == .sub) return pyz.fail(py.PyExc_TypeError, "boolean subtraction is not supported");
            const result = allocate(tensor.*.ob_type, @intCast(n), dtype);
            if (result == null) return null;
            const ok = switch (dtype) {
                inline else => |d| calculate(d.Type(), op, result, a, b, other),
            };
            if (ok) return result;
            pyz.decref(result);
            return null;
        }
    }.apply;
}

pub fn tensorView(obj: Object) ?TensorView {
    return if (isTensor(obj)) header(obj).view else null;
}

pub fn reduction(view: TensorView, op: core.Reduction) Object {
    if (view.len() == 0 and op != .sum and op != .squares)
        return pyz.fail(py.PyExc_ValueError, "empty Tensor");
    const result = core.reduce(view, op) catch return pyz.overflow("reduction exceeds accumulator range");
    return switch (result) {
        inline else => |v| scalar.box(v),
    };
}

fn reduce(comptime op: core.Reduction) py.PyCFunction {
    return struct {
        fn apply(obj: Object, _: Object) callconv(.c) Object {
            return reduction(header(obj).view, op);
        }
    }.apply;
}

fn component(obj: Object, imaginary: bool) Object {
    var view = header(obj).view;
    if (!view.dtype.isComplex()) {
        if (!imaginary) {
            py.Py_IncRef(obj);
            return obj;
        }
        const zeros = allocate(obj.*.ob_type, view.len(), view.dtype);
        if (zeros != null) @memset(header(zeros).storage.owned, 0);
        return zeros;
    }
    view.dtype = if (view.dtype == .complex64) .float32 else .float64;
    if (imaginary and view.len() != 0) view.offset += @intCast(view.dtype.width());
    return share(obj, view);
}

fn conjugate(obj: Object, _: Object) callconv(.c) Object {
    const view = header(obj).view;
    if (!view.dtype.isComplex()) return copyTensor(obj, null);
    const result = allocate(obj.*.ob_type, view.len(), view.dtype);
    if (result == null) return null;
    switch (view.dtype) {
        inline .complex64, .complex128 => |d| {
            for (output(result, d.Type()), 0..) |*dest, i| {
                const v = view.read(d.Type(), i);
                dest.* = .{ .re = v.re, .im = -v.im };
            }
        },
        else => unreachable,
    }
    return result;
}

fn property(comptime field: enum { shape, strides, offset, base, ndim, itemsize, nbytes, dtype, real, imag }) py.PyGetSetDef {
    return .{ .name = @tagName(field), .get = struct {
        fn get(obj: Object, _: ?*anyopaque) callconv(.c) Object {
            const h = header(obj);
            return switch (field) {
                .real => component(obj, false),
                .imag => component(obj, true),
                .shape => py.Py_BuildValue("(n)", h.view.shape[0]),
                .strides => py.Py_BuildValue("(n)", h.view.strides[0]),
                .offset => pyz.integer(h.view.offset),
                .base => blk: {
                    const base = if (h.owner != null) h.owner else h.storage.exporter();
                    const ref: Object = if (base != null) base else &py._Py_NoneStruct;
                    py.Py_IncRef(ref);
                    break :blk ref;
                },
                .ndim => pyz.integer(1),
                .itemsize => pyz.integer(@intCast(h.view.dtype.width())),
                .nbytes => pyz.integer(@intCast(h.view.nbytes())),
                .dtype => py.PyUnicode_FromString(h.view.dtype.name().ptr),
            };
        }
    }.get };
}

var properties = [_]py.PyGetSetDef{
    property(.real),   property(.imag),
    property(.shape),  property(.strides),
    property(.offset), property(.base),
    property(.ndim),   property(.itemsize),
    property(.nbytes), property(.dtype),
    .{},
};

fn toList(obj: Object, _: Object) callconv(.c) Object {
    return py.PySequence_List(obj);
}

var methods = [_]py.PyMethodDef{
    .{ .ml_name = "from_dlpack", .ml_meth = fromDLPack, .ml_flags = py.METH_CLASS | py.METH_O, .ml_doc = "Consume a one-dimensional CPU DLPack object or capsule." },
    pyz.noArgs("__dlpack_device__", dlpack.device, "Return the DLPack CPU device."),
    pyz.keywords("__dlpack__", toDLPack, 0, "Export a snapshot or request read-only DLPack 1.0 sharing with copy=False."),
    pyz.keywords("from_buffer", fromBuffer, py.METH_CLASS, "Borrow a contiguous buffer, optionally interpreting raw bytes as dtype with count and byte offset."),
    pyz.keywords("view", viewAs, 0, "Reinterpret the same bytes as a new dtype."),
    .{
        .ml_name = "from_bf16_bits",
        .ml_meth = fromBf16Bits,
        .ml_flags = py.METH_CLASS | py.METH_O,
        .ml_doc = "Interpret native uint16 storage as bfloat16 without copying.",
    },
    pyz.noArgs("bf16_bits", bf16Bits, "View bfloat16 storage as raw uint16 bits without copying."),
    pyz.noArgs("sum", reduce(.sum), "Return the checked sum."),
    pyz.noArgs("sum_squares", reduce(.squares), "Return the checked sum of squares."),
    pyz.noArgs("mean", reduce(.mean), "Return the arithmetic mean."),
    pyz.noArgs("min", reduce(.min), "Return the least element."),
    pyz.noArgs("max", reduce(.max), "Return the greatest element."),
    pyz.unaryMethod("astype", astype, "Copy to the requested numeric dtype."),
    pyz.noArgs("conj", conjugate, "Return the elementwise complex conjugate."),
    pyz.noArgs("conjugate", conjugate, "Return the elementwise complex conjugate."),
    pyz.noArgs("copy", copyTensor, "Return an independent contiguous Tensor."),
    pyz.noArgs("tolist", toList, "Copy the elements to a Python list."),
    .{},
};

fn slot(id: c_int, ptr: anytype) py.PyType_Slot {
    return .{ .slot = id, .pfunc = @ptrCast(@constCast(ptr)) };
}

pub fn register(module: Object) bool {
    var slots = [_]py.PyType_Slot{
        slot(py.Py_tp_new, &construct),
        slot(py.Py_tp_traverse, &traverse),
        slot(py.Py_tp_dealloc, &dealloc),
        slot(py.Py_tp_methods, &methods),
        slot(py.Py_tp_getset, &properties),
        slot(py.Py_tp_repr, &repr),
        slot(py.Py_mp_subscript, &subscript),
        slot(py.Py_sq_length, &length),
        slot(py.Py_sq_item, &getItem),
        slot(py.Py_bf_getbuffer, &getBuffer),
        slot(py.Py_nb_add, binary(.add).?),
        slot(py.Py_nb_subtract, binary(.sub).?),
        slot(py.Py_nb_multiply, binary(.mul).?),
        slot(py.Py_nb_true_divide, binary(.div).?),
        slot(py.Py_nb_floor_divide, binary(.floor_div).?),
        .{},
    };
    var spec = py.PyType_Spec{
        .name = "zigo.Tensor",
        .basicsize = @sizeOf(Header),

        .flags = py.Py_TPFLAGS_DEFAULT | py.Py_TPFLAGS_IMMUTABLETYPE | py.Py_TPFLAGS_HAVE_GC,
        .slots = &slots,
    };
    const t = py.PyType_FromSpec(&spec);
    if (t == null) return false;
    defer pyz.decref(t);
    return py.PyModule_AddObjectRef(module, "Tensor", t) == 0;
}
