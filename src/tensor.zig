//! Python Tensor ties an independent layout to its storage lifetime.
const std = @import("std");
const py = @import("py");
const pyz = @import("python.zig");
const Buffer = @import("buffer.zig").Buffer;
const core = @import("zigo");
const DType = core.DType;
const dlpack = @import("dlpack.zig");
const nd = @import("dimensions.zig");
const mutation = @import("mutation.zig");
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
    // A view created read-only cannot gain write access through a flag change.
    may_write: bool,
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
    h.may_write = storage.writable() and !view.hasInternalOverlap();
    h.view.writable = h.may_write;
    return obj;
}

fn allocate(t: Type, n: usize, dtype: DType) Object {
    if (n > std.math.maxInt(Count) / dtype.width()) return py.PyErr_NoMemory();
    const storage = Storage.allocate(n * dtype.width()) orelse return py.PyErr_NoMemory();
    return wrap(t, storage, TensorView.fromBytes(storage.owned, dtype));
}

fn allocateShape(t: Type, shape: []const isize, dtype: DType) Object {
    const n = TensorView.count(shape, dtype.width()) orelse return pyz.overflow("invalid or oversized tensor shape");
    const obj = allocate(t, n, dtype);
    if (obj != null) header(obj).view.setContiguous(shape);
    return obj;
}

fn header(obj: Object) *Header {
    return @ptrCast(obj);
}

fn length(obj: Object) callconv(.c) Count {
    const view = &header(obj).view;
    if (view.ndim == 0) {
        py.PyErr_SetString(py.PyExc_TypeError, "len() of a scalar tensor");
        return -1;
    }
    return view.shape[0];
}

fn fromDLPack(cls: Object, source: Object) callconv(.c) Object {
    if (source.*.ob_type == @as(Type, @ptrCast(cls))) return share(source, header(source).view);
    const imported = dlpack.consume(source) orelse return null;
    const storage = Storage.adopt(imported.managed) orelse return py.PyErr_NoMemory();
    return wrap(@ptrCast(cls), storage, imported.view);
}

fn toDLPack(obj: Object, args: Object, kwargs: Object) callconv(.c) Object {
    const request = dlpack.Request.parse(args, kwargs, &header(obj).view) orelse return null;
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
    // BF16 cannot supply a PEP 3118 format. Reuse the existing view directly.
    if (source.*.ob_type == @as(Type, @ptrCast(cls))) {
        if (raw == null and count == -1 and offset == 0) return retain(source);
        var view = header(source).view;
        if (!view.isContiguous()) return pyz.fail(py.PyExc_BufferError, "expected a C-contiguous buffer");
        const dtype = raw orelse view.dtype;
        const n = Buffer.rangeLength(@intCast(view.nbytes()), dtype, count, offset) orelse return null;
        view.offset += offset;
        view.ndim = 1;
        view.shape[0] = n;
        view.strides[0] = @intCast(dtype.width());
        view.dtype = dtype;
        return share(source, view);
    }
    const storage = Storage.borrow(source, raw) orelse return null;
    const view = (if (raw == null and count == -1 and offset == 0) storage.borrowed.layout() else storage.borrowed.range(count, offset)) orelse {
        storage.destroy();
        return null;
    };
    return wrap(@ptrCast(cls), storage, view);
}

fn reinterpret(obj: Object, dtype: DType) Object {
    const view = header(obj).view.reinterpret(dtype) orelse
        return pyz.fail(py.PyExc_ValueError, "changing itemsize requires contiguous data and a whole number of elements");
    return share(obj, view);
}

fn viewAs(obj: Object, args: Object, kwargs: Object) callconv(.c) Object {
    if (kwargs == null and py.PyTuple_Size(args) > 0) {
        const first = py.PyTuple_GetItem(args, 0);
        if (nd.sequence(first) or py.PyIndex_Check(first) != 0 or py.PyTuple_Size(args) > 1) {
            var buf: TensorView.Axes = undefined;
            return shapeChange(obj, nd.parse(args, &buf) orelse return null, false);
        }
    }
    const names = pyz.keywordNames(&.{"dtype"});
    var arg: Object = null;
    if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "O:view", &names, &arg) == 0) return null;
    return reinterpret(obj, scalar.dtype(arg) orelse return null);
}

fn shapeChange(obj: Object, dims: []isize, allow_copy: bool) Object {
    const src = header(obj).view;
    if (!nd.infer(dims, src)) return pyz.fail(py.PyExc_ValueError, "invalid shape or element count");
    if (src.reshaped(dims)) |v| return share(obj, v);
    if (!allow_copy) return pyz.fail(py.PyExc_ValueError, "incompatible strides for view; use reshape()");
    const result = copyTensor(obj, null);
    if (result != null) header(result).view.setContiguous(dims);
    return result;
}

fn reshape(obj: Object, args: Object) callconv(.c) Object {
    var buf: TensorView.Axes = undefined;
    return shapeChange(obj, nd.parse(args, &buf) orelse return null, true);
}

fn expand(obj: Object, args: Object) callconv(.c) Object {
    const v = header(obj).view;
    var buf: TensorView.Axes = undefined;
    const dims = nd.parse(args, &buf) orelse return null;
    for (dims, 0..) |*d, i| {
        if (d.* == -1 and i + v.ndim >= dims.len) d.* = v.shape[i + v.ndim - dims.len];
    }
    return share(obj, v.broadcastTo(dims) orelse return pyz.fail(py.PyExc_ValueError, "invalid expansion shape"));
}

fn swapAxes(v: *TensorView, a: usize, b: usize) void {
    std.mem.swap(isize, &v.shape[a], &v.shape[b]);
    std.mem.swap(isize, &v.strides[a], &v.strides[b]);
}

fn transpose(obj: Object, args: Object, kwargs: Object) callconv(.c) Object {
    var v = header(obj).view;
    const names = pyz.keywordNames(&.{ "dim0", "dim1" });
    var a: isize = 0;
    var b: isize = 0;
    if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "nn:transpose", &names, &a, &b) == 0) return null;
    swapAxes(&v, nd.axis(a, v.ndim) orelse return null, nd.axis(b, v.ndim) orelse return null);
    return share(obj, v);
}

fn reversedAxes(obj: Object) Object {
    var v = header(obj).view;
    for (0..v.ndim / 2) |i| swapAxes(&v, i, v.ndim - 1 - i);
    return share(obj, v);
}

fn permute(obj: Object, args: Object) callconv(.c) Object {
    const src = header(obj).view;
    var v = src;
    var axes: TensorView.Axes = undefined;
    const order = nd.parse(args, &axes) orelse return null;
    if (order.len != v.ndim) return pyz.fail(py.PyExc_ValueError, "expected one index per dimension");
    var seen: [TensorView.max_rank]bool = @splat(false);
    for (order, 0..) |d, i| {
        const j = nd.axis(d, v.ndim) orelse return null;
        if (seen[j]) return pyz.fail(py.PyExc_ValueError, "duplicate dimension");
        seen[j] = true;
        v.shape[i] = src.shape[j];
        v.strides[i] = src.strides[j];
    }
    return share(obj, v);
}

fn flatten(obj: Object, args: Object, kwargs: Object) callconv(.c) Object {
    const v = header(obj).view;
    var start: isize = 0;
    var end: isize = -1;
    const names = pyz.keywordNames(&.{ "start_dim", "end_dim" });
    if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "|nn:flatten", &names, &start, &end) == 0) return null;
    const a = nd.axis(start, @max(1, v.ndim)) orelse return null;
    const b = nd.axis(end, @max(1, v.ndim)) orelse return null;
    if (a > b) return pyz.fail(py.PyExc_ValueError, "start_dim exceeds end_dim");
    var dims = v.shape;
    if (v.ndim == 0) {
        dims[0] = 1;
        return shapeChange(obj, dims[0..1], true);
    }
    for (a + 1..b + 1) |k| dims[a] *= v.shape[k];
    for (b + 1..v.ndim) |k| dims[k - b + a] = v.shape[k];
    return shapeChange(obj, dims[0 .. v.ndim - (b - a)], true);
}

fn squeeze(obj: Object, args: Object, kwargs: Object) callconv(.c) Object {
    var v = header(obj).view;
    var arg: Object = &py._Py_NoneStruct;
    const names = pyz.keywordNames(&.{"dim"});
    if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "|O:squeeze", &names, &arg) == 0) return null;
    if (arg == &py._Py_NoneStruct) {
        var i = v.ndim;
        while (i > 0) {
            i -= 1;
            if (v.shape[i] == 1) v = v.select(i, 0);
        }
    } else {
        const k = nd.axis(nd.integer(arg) orelse return null, @max(v.ndim, 1)) orelse return null;
        if (v.ndim > 0 and v.shape[k] == 1) v = v.select(k, 0);
    }
    return share(obj, v);
}

fn unsqueeze(obj: Object, args: Object, kwargs: Object) callconv(.c) Object {
    const v = header(obj).view;
    var dim: isize = 0;
    const names = pyz.keywordNames(&.{"dim"});
    if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "n:unsqueeze", &names, &dim) == 0) return null;
    const k = nd.axis(dim, v.ndim + 1) orelse return null;
    return share(obj, v.insert(k) orelse return pyz.fail(py.PyExc_ValueError, "too many dimensions"));
}

fn contiguous(obj: Object, _: Object) callconv(.c) Object {
    return if (header(obj).view.isContiguous()) retain(obj) else copyTensor(obj, null);
}

fn isContiguous(obj: Object, _: Object) callconv(.c) Object {
    return py.PyBool_FromLong(@intFromBool(header(obj).view.isContiguous()));
}

fn singleItem(obj: Object, _: Object) callconv(.c) Object {
    const v = header(obj).view;
    if (v.len() != 1) return pyz.fail(py.PyExc_ValueError, "item() requires exactly one element");
    return boxAt(v, 0);
}

fn numel(obj: Object, _: Object) callconv(.c) Object {
    return py.PyLong_FromSize_t(header(obj).view.len());
}

fn dimCount(obj: Object, _: Object) callconv(.c) Object {
    return py.PyLong_FromSize_t(header(obj).view.ndim);
}

fn inspectAxes(comptime strides: bool) py.PyCFunctionWithKeywords {
    return struct {
        fn run(obj: Object, args: Object, kwargs: Object) callconv(.c) Object {
            const v = header(obj).view;
            var arg: Object = &py._Py_NoneStruct;
            const names = pyz.keywordNames(&.{"dim"});
            if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "|O", &names, &arg) == 0) return null;
            var values = v.shape;
            if (strides) {
                const width: isize = @intCast(v.dtype.width());
                for (v.strides[0..v.ndim], 0..) |s, i| {
                    if (@rem(s, width) != 0) return pyz.fail(py.PyExc_ValueError, "byte stride is not a whole number of elements");
                    values[i] = @divExact(s, width);
                }
            }
            if (arg == &py._Py_NoneStruct) return nd.tuple(values[0..v.ndim]);
            const axis = nd.axis(nd.integer(arg) orelse return null, v.ndim) orelse return null;
            return py.PyLong_FromSsize_t(values[axis]);
        }
    }.run;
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

// Direct contiguous access for freshly allocated outputs only.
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
    const result = allocateShape(t, view.dims(), dtype);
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
        if (nd.sequence(item)) {
            py.PyErr_SetString(py.PyExc_ValueError, "expected rectangular input");
            return false;
        }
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
    return fromSource(t, py.PyTuple_GetItem(args, 0), requested);
}

fn fromSource(t: Type, source: Object, requested: ?DType) Object {
    if (source.*.ob_type == t) {
        const view = header(source).view;
        return convert(t, view, requested orelse view.dtype);
    }
    if (py.PyObject_CheckBuffer(source) != 0) {
        var buffer: Buffer = undefined;
        if (!buffer.acquireStrided(source)) return null;
        defer buffer.release();
        const view = buffer.layout() orelse return null;
        return convert(t, view, requested orelse view.dtype);
    }
    const scalar_dtype = if (py.PySequence_Check(source) == 0) scalar.infer(source) else null;
    if (scalar_dtype) |inferred| {
        const dtype = requested orelse inferred;
        const result = allocateShape(t, &.{}, dtype);
        if (result == null) return null;
        if (!fillScalar(result, header(result).view, source)) {
            pyz.decref(result);
            return null;
        }
        return result;
    }

    // Snapshot one-shot iterators for inference. Common sized inputs are read directly.
    const kind = source.*.ob_type;
    const direct = kind == &py.PyList_Type or kind == &py.PyTuple_Type or kind == &py.PyRange_Type;
    const seq = if (direct) source else py.PySequence_Tuple(source);
    if (seq == null) return null;
    defer if (!direct) pyz.decref(seq);
    const n = py.PyObject_Size(seq);
    if (n < 0) return null;
    if (n > 0 and kind != &py.PyRange_Type) {
        const first = py.PySequence_GetItem(seq, 0);
        if (first == null) return null;
        defer pyz.decref(first);
        if (nd.sequence(first)) {
            const flat = py.PyList_New(0);
            if (flat == null) return null;
            defer pyz.decref(flat);
            var nested: nd.Nested = .{};
            if (!nested.flatten(seq, 0, flat)) return null;
            const result = fromSource(t, flat, requested);
            if (result != null) header(result).view.setContiguous(nested.shape[0..nested.rank]);
            return result;
        }
    }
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
    if (view.ndim > 1) return share(obj, view.select(0, index));
    return boxAt(view, @intCast(index));
}

fn boxAt(view: TensorView, index: usize) Object {
    return switch (view.dtype) {
        inline else => |d| scalar.box(view.read(d.Type(), index)),
    };
}

fn subscript(obj: Object, key: Object) callconv(.c) Object {
    const view = nd.selected(header(obj).view, key) orelse return null;
    if (view.ndim > 0 or key == &py._Py_EllipsisObject) return share(obj, view);
    return boxAt(view, 0);
}

fn retain(obj: Object) Object {
    py.Py_IncRef(obj);
    return obj;
}

fn readonly(obj: Object, _: Object) callconv(.c) Object {
    var view = header(obj).view;
    view.writable = false;
    return share(obj, view);
}

fn getWritable(obj: Object, _: ?*anyopaque) callconv(.c) Object {
    return py.PyBool_FromLong(@intFromBool(header(obj).view.writable));
}

fn setWritable(obj: Object, value: Object, _: ?*anyopaque) callconv(.c) c_int {
    if (value == null or value.*.ob_type != &py.PyBool_Type) {
        py.PyErr_SetString(py.PyExc_TypeError, "writable must be a bool");
        return -1;
    }
    const h = header(obj);
    const enabled = py.PyObject_IsTrue(value) != 0;
    if (enabled and !h.may_write) {
        py.PyErr_SetString(py.PyExc_ValueError, "cannot enable writes on a read-only view");
        return -1;
    }
    h.view.writable = enabled;
    return 0;
}

fn setFlags(obj: Object, args: Object, kwargs: Object) callconv(.c) Object {
    const names = pyz.keywordNames(&.{"write"});
    var write: Object = &py._Py_NoneStruct;
    if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "|O:setflags", &names, &write) == 0) return null;
    if (write != &py._Py_NoneStruct and setWritable(obj, write, null) != 0) return null;
    return retain(&py._Py_NoneStruct);
}

fn checkWritable(obj: Object) bool {
    if (header(obj).view.writable) return true;
    py.PyErr_SetString(py.PyExc_ValueError, "Tensor is read-only");
    return false;
}

fn fillScalar(obj: Object, dst: TensorView, value: Object) bool {
    switch (dst.dtype) {
        inline else => |d| {
            const converted = scalar.unbox(d.Type(), value) orelse return false;
            // Conversion can call back into Python and change permissions.
            if (!checkWritable(obj)) return false;
            mutation.fill(dst, converted);
        },
    }
    return true;
}

fn assign(obj: Object, dst: TensorView, value: Object, single: bool) bool {
    if (!checkWritable(obj)) return false;
    const source = tensorView(value);
    if (source == null) {
        if (py.PySequence_Check(value) == 0 and scalar.infer(value) != null)
            return fillScalar(obj, dst, value);
        if (single) {
            py.PyErr_SetString(py.PyExc_TypeError, "expected a scalar for element assignment");
            return false;
        }
    }
    var tmp: Object = null;
    defer if (tmp != null) pyz.decref(tmp);
    var src = if (source) |v| v else blk: {
        tmp = fromSource(obj.*.ob_type, value, dst.dtype);
        if (tmp == null) return false;
        break :blk header(tmp).view;
    };
    while (src.ndim > dst.ndim and src.shape[0] == 1) src = src.select(0, 0);
    src = src.broadcastTo(dst.dims()) orelse {
        py.PyErr_SetString(py.PyExc_ValueError, "cannot broadcast input to destination shape");
        return false;
    };
    const move = dst.len() == src.len() and dst.isContiguous() and src.isContiguous();
    if (source != null and (src.dtype != dst.dtype or
        (!move and !mutation.sameLayout(dst, src) and dst.overlaps(src))))
    {
        tmp = convert(obj.*.ob_type, src, dst.dtype);
        if (tmp == null) return false;
        src = header(tmp).view;
    }
    if (!checkWritable(obj)) return false;
    mutation.copy(dst, src);
    return true;
}

fn setItem(obj: Object, key: Object, value: Object) callconv(.c) c_int {
    if (value == null) {
        py.PyErr_SetString(py.PyExc_TypeError, "cannot delete elements of a fixed-size Tensor");
        return -1;
    }
    const dst = nd.selected(header(obj).view, key) orelse return -1;
    const single = dst.ndim == 0;
    return if (assign(obj, dst, value, single)) 0 else -1;
}

fn fillInPlace(obj: Object, value: Object) callconv(.c) Object {
    if (!checkWritable(obj) or !fillScalar(obj, header(obj).view, value)) return null;
    return retain(obj);
}

fn zeroInPlace(obj: Object, _: Object) callconv(.c) Object {
    if (!checkWritable(obj)) return null;
    const dst = header(obj).view;
    for (0..dst.len()) |i| @memset(dst.mutableBytesAt(i), 0);
    return retain(obj);
}

fn copyInPlace(obj: Object, value: Object) callconv(.c) Object {
    if (!assign(obj, header(obj).view, value, false)) return null;
    return retain(obj);
}

fn mathError(err: anyerror) Object {
    return switch (err) {
        error.Overflow => pyz.overflow("Tensor result outside dtype range"),
        error.DivisionByZero => pyz.fail(py.PyExc_ZeroDivisionError, "division by zero"),
        error.InvalidOperation => pyz.fail(py.PyExc_TypeError, "unsupported operation for dtype"),
        else => unreachable,
    };
}

fn inplace(comptime op: core.Op) py.binaryfunc {
    return struct {
        fn apply(obj: Object, other: Object) callconv(.c) Object {
            if (!checkWritable(obj)) return null;
            const dst = header(obj).view;
            const src: ?TensorView = if (tensorView(other)) |v| v.broadcastTo(dst.dims()) orelse
                return pyz.fail(py.PyExc_ValueError, "cannot expand the destination of an in-place operation") else null;
            const dtype = resultType(op, dst, src, other) orelse
                return pyz.fail(py.PyExc_TypeError, "expected a scalar or Tensor");
            if ((dtype.isComplex() and !dst.dtype.isComplex()) or
                (dtype.isFloat() and !dst.dtype.isFloat() and !dst.dtype.isComplex()) or
                (dst.dtype == .boolean and dtype != .boolean))
                return pyz.fail(py.PyExc_TypeError, "in-place result is incompatible with destination dtype");
            if ((dtype.isComplex() and op == .floor_div) or (dtype == .boolean and op == .sub))
                return mathError(error.InvalidOperation);
            // Promotion and overlapping operands need an independent result.
            const stage = if (src) |v| v.dtype != dst.dtype or
                (!mutation.sameLayout(dst, v) and dst.overlaps(v)) else false;
            if (dtype != dst.dtype or stage) {
                const result = binary(op).?(obj, other);
                if (result == null) return null;
                defer pyz.decref(result);
                return copyInPlace(obj, result);
            }
            switch (dtype) {
                inline else => |d| {
                    const value = if (src == null) scalar.unbox(d.Type(), other) orelse return null else undefined;
                    if (!checkWritable(obj)) return null;
                    mutation.apply(d.Type(), op, dst, src, value) catch |err| return mathError(err);
                },
            }
            return retain(obj);
        }
    }.apply;
}

fn share(obj: Object, view: TensorView) Object {
    const result = py.PyType_GenericAlloc(obj.*.ob_type, 0);
    if (result == null) return null;
    const src = header(obj);
    const dest = header(result);
    dest.storage = src.storage;
    dest.view = view;
    dest.may_write = src.view.writable and view.writable and !view.hasInternalOverlap();
    dest.view.writable = dest.may_write;
    dest.owner = if (src.owner != null) src.owner else obj;
    py.Py_IncRef(dest.owner);
    return result;
}

fn repr(obj: Object) callconv(.c) Object {
    const dtype = header(obj).view.dtype;
    const size = header(obj).view.len();
    if (size > 16 or (size == 0 and header(obj).view.ndim > 1)) return py.PyUnicode_FromFormat("zigo.Tensor(<%zu %s values>)", size, dtype.name().ptr);
    const items = toList(obj, null);
    if (items == null) return null;
    defer pyz.decref(items);
    if (dtype == .int64) return py.PyUnicode_FromFormat("zigo.Tensor(%R)", items);
    return py.PyUnicode_FromFormat("zigo.Tensor(%R, dtype='%s')", items, dtype.name().ptr);
}

fn getBuffer(obj: Object, view: [*c]py.Py_buffer, flags: c_int) callconv(.c) c_int {
    return Buffer.exportView(obj, &header(obj).view, view, flags);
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
            _ = mathError(err);
            return false;
        };
    }
    return true;
}

fn binary(comptime op: core.Op) py.binaryfunc {
    return struct {
        fn apply(left: Object, right: Object) callconv(.c) Object {
            var a = tensorView(left);
            var b = tensorView(right);
            if (a == null and b == null) return pyz.notImplemented();
            const tensor = if (a != null) left else right;
            const other = if (a != null) right else left;
            if (a != null and b != null and !TensorView.broadcast(&a.?, &b.?))
                return pyz.fail(py.PyExc_ValueError, "incompatible tensor shapes");
            const layout = a orelse b.?;
            const dtype = resultType(op, a, b, other) orelse return pyz.notImplemented();
            if (dtype.isComplex() and op == .floor_div) return pyz.fail(py.PyExc_TypeError, "complex floor division is not supported");
            if (dtype == .boolean and op == .sub) return pyz.fail(py.PyExc_TypeError, "boolean subtraction is not supported");
            const result = allocateShape(tensor.*.ob_type, layout.dims(), dtype);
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

fn matmul(left: Object, right: Object) callconv(.c) Object {
    const a = tensorView(left) orelse return pyz.notImplemented();
    const b = tensorView(right) orelse return pyz.notImplemented();
    const plan = @import("matmul.zig").Plan.init(a, b) orelse return pyz.fail(py.PyExc_ValueError, "incompatible matmul shapes");
    const dtype = a.dtype.promote(b.dtype);
    if (dtype == .boolean) return pyz.fail(py.PyExc_TypeError, "matmul requires numeric tensors");
    const result = allocateShape(left.*.ob_type, plan.dims[0..plan.rank], dtype);
    if (result == null) return null;
    switch (dtype) {
        inline else => |d| plan.run(d, output(result, d.Type())) catch |err| {
            pyz.decref(result);
            return mathError(err);
        },
    }
    return result;
}

fn reduce(comptime op: core.Reduction) py.PyCFunctionWithKeywords {
    return struct {
        fn apply(obj: Object, args: Object, kwargs: Object) callconv(.c) Object {
            const names = pyz.keywordNames(&.{ "dim", "keepdim" });
            var arg: Object = &py._Py_NoneStruct;
            var keep: c_int = 0;
            if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "|Op", &names, &arg, &keep) == 0) return null;
            const src = header(obj).view;
            const all = arg == &py._Py_NoneStruct;
            if (all and keep == 0) return reduction(src, op);
            var axes: [TensorView.max_rank]bool = @splat(all);
            if (!all) {
                const is_seq = nd.sequence(arg);
                const n = if (is_seq) py.PyObject_Size(arg) else 1;
                if (n < 0) return null;
                if (n == 0) axes = @splat(true);
                for (0..@intCast(n)) |i| {
                    const key = if (is_seq) py.PySequence_GetItem(arg, @intCast(i)) else retain(arg);
                    if (key == null) return null;
                    defer pyz.decref(key);
                    const d = nd.axis(nd.integer(key) orelse return null, @max(1, src.ndim)) orelse return null;
                    if (axes[d]) return pyz.fail(py.PyExc_ValueError, "duplicate reduction dimension");
                    axes[d] = true;
                }
            }
            // The outer view locates each output, the inner view spans
            // exactly the input axes that feed one reduction.
            var outer = src;
            var inner = src;
            outer.ndim = 0;
            inner.ndim = 0;
            for (src.dims(), 0..) |d, i| {
                if (axes[i]) {
                    inner.shape[inner.ndim] = d;
                    inner.strides[inner.ndim] = src.strides[i];
                    inner.ndim += 1;
                    if (keep == 0) continue;
                }
                outer.shape[outer.ndim] = if (axes[i]) 1 else d;
                outer.strides[outer.ndim] = src.strides[i];
                outer.ndim += 1;
            }
            if (inner.len() == 0 and op != .sum and op != .squares) return pyz.fail(py.PyExc_ValueError, "empty reduction dimension");
            const dtype: DType = switch (op) {
                .min, .max => src.dtype,
                .mean => if (src.dtype.isComplex() or src.dtype.isFloat()) src.dtype else .float64,
                .sum, .squares => if (src.dtype.isComplex() or src.dtype.isFloat()) src.dtype else if (src.dtype.unsigned()) .uint64 else .int64,
            };
            const result = allocateShape(obj.*.ob_type, outer.dims(), dtype);
            if (result == null) return null;
            for (0..outer.len()) |i| {
                if (inner.len() != 0) inner.offset = outer.position(i);
                const value = core.reduce(inner, op) catch {
                    pyz.decref(result);
                    return pyz.overflow("reduction exceeds accumulator range");
                };
                switch (dtype) {
                    inline else => |d| output(result, d.Type())[i] = switch (value) {
                        inline else => |v| core.cast(d.Type(), v) catch unreachable,
                    },
                }
            }
            return result;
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
        const zeros = allocateShape(obj.*.ob_type, view.dims(), view.dtype);
        if (zeros != null) {
            @memset(header(zeros).storage.owned, 0);
            header(zeros).may_write = false;
            header(zeros).view.writable = false;
        }
        return zeros;
    }
    view.dtype = if (view.dtype == .complex64) .float32 else .float64;
    if (imaginary and view.len() != 0) view.offset += @intCast(view.dtype.width());
    return share(obj, view);
}

fn setComponent(comptime imaginary: bool) py.setter {
    return struct {
        fn set(obj: Object, value: Object, _: ?*anyopaque) callconv(.c) c_int {
            if (value == null or (imaginary and !header(obj).view.dtype.isComplex())) {
                py.PyErr_SetString(py.PyExc_TypeError, "cannot assign this tensor component");
                return -1;
            }
            const target = component(obj, imaginary);
            if (target == null) return -1;
            defer pyz.decref(target);
            return if (assign(target, header(target).view, value, false)) 0 else -1;
        }
    }.set;
}

fn conjugate(obj: Object, _: Object) callconv(.c) Object {
    const view = header(obj).view;
    if (!view.dtype.isComplex()) return copyTensor(obj, null);
    const result = allocateShape(obj.*.ob_type, view.dims(), view.dtype);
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

fn property(comptime field: enum { T, shape, strides, offset, base, ndim, itemsize, nbytes, dtype, real, imag }) py.PyGetSetDef {
    return .{ .name = @tagName(field), .get = struct {
        fn get(obj: Object, _: ?*anyopaque) callconv(.c) Object {
            const h = header(obj);
            return switch (field) {
                .T => reversedAxes(obj),
                .real => component(obj, false),
                .imag => component(obj, true),
                .shape => nd.tuple(h.view.dims()),
                .strides => nd.tuple(h.view.strides[0..h.view.ndim]),
                .offset => pyz.integer(h.view.offset),
                .base => blk: {
                    const base = if (h.owner != null) h.owner else h.storage.exporter();
                    const ref: Object = if (base != null) base else &py._Py_NoneStruct;
                    py.Py_IncRef(ref);
                    break :blk ref;
                },
                .ndim => pyz.integer(@intCast(h.view.ndim)),
                .itemsize => pyz.integer(@intCast(h.view.dtype.width())),
                .nbytes => pyz.integer(@intCast(h.view.nbytes())),
                .dtype => py.PyUnicode_FromString(h.view.dtype.name().ptr),
            };
        }
    }.get, .set = switch (field) {
        .real => setComponent(false),
        .imag => setComponent(true),
        else => null,
    } };
}

var properties = [_]py.PyGetSetDef{
    .{ .name = "writable", .get = getWritable, .set = setWritable },
    .{ .name = "writeable", .get = getWritable, .set = setWritable },
    property(.real),
    property(.imag),
    property(.T),
    property(.shape),
    property(.strides),
    property(.offset),
    property(.base),
    property(.ndim),
    property(.itemsize),
    property(.nbytes),
    property(.dtype),
    .{},
};

fn toList(obj: Object, _: Object) callconv(.c) Object {
    return nestedList(header(obj).view);
}

fn nestedList(view: TensorView) Object {
    if (view.ndim == 0) return boxAt(view, 0);
    const result = py.PyList_New(view.shape[0]);
    if (result == null) return null;
    for (0..@intCast(view.shape[0])) |i| {
        const value = if (view.ndim == 1) boxAt(view, i) else nestedList(view.select(0, @intCast(i)));
        if (value == null or py.PyList_SetItem(result, @intCast(i), value) != 0) {
            pyz.decref(result);
            return null;
        }
    }
    return result;
}

var methods = [_]py.PyMethodDef{
    .{ .ml_name = "reshape", .ml_meth = reshape, .ml_flags = py.METH_VARARGS, .ml_doc = "Reshape in logical order, copying only if necessary." },
    .{ .ml_name = "expand", .ml_meth = expand, .ml_flags = py.METH_VARARGS, .ml_doc = "Broadcast singleton dimensions without copying." },
    .{ .ml_name = "permute", .ml_meth = permute, .ml_flags = py.METH_VARARGS, .ml_doc = "Reorder axes without copying." },
    pyz.keywords("size", inspectAxes(false), 0, "Shape or size of a dimension."),
    pyz.keywords("stride", inspectAxes(true), 0, "Strides in elements."),
    pyz.keywords("transpose", transpose, 0, "Swap two dimensions."),
    pyz.keywords("flatten", flatten, 0, "Merge a range of dimensions."),
    pyz.keywords("squeeze", squeeze, 0, "Remove singleton dimensions."),
    pyz.keywords("unsqueeze", unsqueeze, 0, "Insert a singleton dimension."),
    pyz.noArgs("item", singleItem, "Return the sole element."),
    pyz.noArgs("numel", numel, "Total number of elements."),
    pyz.noArgs("dim", dimCount, "Number of dimensions."),
    pyz.noArgs("contiguous", contiguous, "Return a C-contiguous tensor."),
    pyz.noArgs("is_contiguous", isContiguous, "Whether the layout is C-contiguous."),
    pyz.unaryMethod("matmul", matmul, "Multiply vectors, matrices or broadcast batches."),
    pyz.noArgs("readonly", readonly, "Create a shared read-only view."),
    pyz.keywords("setflags", setFlags, 0, "Change write permission on this view."),
    pyz.unaryMethod("fill_", fillInPlace, "Fill with a scalar and return self."),
    pyz.noArgs("zero_", zeroInPlace, "Set every element to zero and return self."),
    pyz.unaryMethod("copy_", copyInPlace, "Copy values into this tensor and return self."),
    .{ .ml_name = "from_dlpack", .ml_meth = fromDLPack, .ml_flags = py.METH_CLASS | py.METH_O, .ml_doc = "Consume a CPU DLPack object or capsule." },
    pyz.noArgs("__dlpack_device__", dlpack.device, "Return the DLPack CPU device."),
    pyz.keywords("__dlpack__", toDLPack, 0, "Share writable CPU storage or request a snapshot with copy=True."),
    pyz.keywords("from_buffer", fromBuffer, py.METH_CLASS, "Borrow a contiguous buffer, optionally interpreting raw bytes as dtype with count and byte offset."),
    pyz.keywords("view", viewAs, 0, "Reinterpret the same bytes as a new dtype."),
    .{
        .ml_name = "from_bf16_bits",
        .ml_meth = fromBf16Bits,
        .ml_flags = py.METH_CLASS | py.METH_O,
        .ml_doc = "Interpret native uint16 storage as bfloat16 without copying.",
    },
    pyz.noArgs("bf16_bits", bf16Bits, "View bfloat16 storage as raw uint16 bits without copying."),
    pyz.unaryMethod("add_", inplace(.add), "Apply add in place and return self."),
    pyz.unaryMethod("sub_", inplace(.sub), "Apply subtract in place and return self."),
    pyz.unaryMethod("mul_", inplace(.mul), "Apply multiply in place and return self."),
    pyz.unaryMethod("div_", inplace(.div), "Apply true_divide in place and return self."),
    pyz.unaryMethod("floor_div_", inplace(.floor_div), "Apply floor_divide in place and return self."),
    pyz.keywords("sum", reduce(.sum), 0, "Return the checked sum."),
    pyz.keywords("sum_squares", reduce(.squares), 0, "Return the checked sum of squares."),
    pyz.keywords("mean", reduce(.mean), 0, "Return the arithmetic mean."),
    pyz.keywords("min", reduce(.min), 0, "Return the least element."),
    pyz.keywords("max", reduce(.max), 0, "Return the greatest element."),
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
        slot(py.Py_mp_ass_subscript, &setItem),
        slot(py.Py_sq_length, &length),
        slot(py.Py_sq_item, &getItem),
        slot(py.Py_bf_getbuffer, &getBuffer),
        slot(py.Py_nb_inplace_add, inplace(.add).?),
        slot(py.Py_nb_matrix_multiply, &matmul),
        slot(py.Py_nb_add, binary(.add).?),
        slot(py.Py_nb_inplace_subtract, inplace(.sub).?),
        slot(py.Py_nb_subtract, binary(.sub).?),
        slot(py.Py_nb_inplace_multiply, inplace(.mul).?),
        slot(py.Py_nb_multiply, binary(.mul).?),
        slot(py.Py_nb_inplace_true_divide, inplace(.div).?),
        slot(py.Py_nb_true_divide, binary(.div).?),
        slot(py.Py_nb_inplace_floor_divide, inplace(.floor_div).?),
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
