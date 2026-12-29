//! Python Tensor ties an independent layout to its storage lifetime.
const std = @import("std");
const py = @import("py");
const pyz = @import("python.zig");
const Buffer = @import("buffer.zig").Buffer;
const core = @import("zigo");
const DType = core.DType;
const dlpack = @import("dlpack.zig");
const nd = @import("dimensions.zig");
const binding = @import("bindings/dispatch.zig");
const devices = @import("bindings/device.zig");
pub const Ops = binding.Api(@This());
const scalar = @import("scalar.zig");
const Object = pyz.Object;
const Type = [*c]py.PyTypeObject;
const Count = pyz.Count;
const Storage = @import("storage.zig").Storage;
const Layout = core.Layout;
const Host = core.CpuView;

const Header = extern struct {
    base: py.PyObject,
    storage: *Storage,
    layout: Layout,
    writable: bool,
    // Only a root owns storage. Views retain the root, never intermediate views.
    owner: Object,
    // A view created read-only cannot gain write access through a flag change.
    may_write: bool,
    node: ?*core.GradNode,

    /// Only borrow a CPU address after dispatch has established placement.
    pub fn view(self: *const Header) Host {
        return self.borrow(&self.layout);
    }

    fn borrow(self: *const Header, layout: *const Layout) Host {
        std.debug.assert(self.storage.backing == .cpu);
        return .{ .layout = layout, .data = self.storage.backing.cpu.origin(), .writable = self.writable };
    }

    pub fn resource(self: *const Header) !core.device.Buffer {
        if (self.storage.backing.buffer()) |buf| {
            var resource_buf = buf;
            resource_buf.writable = self.writable;
            return resource_buf;
        }
        return core.device.Buffer.host(self.view());
    }

    fn setContiguous(self: *Header, shape: []const isize) void {
        self.layout.setContiguous(shape);
    }

    fn makeReadOnly(self: *Header) void {
        self.writable = false;
        self.may_write = false;
    }
};

fn wrap(t: Type, storage: *Storage, view: Layout) Object {
    const obj = py.PyType_GenericAlloc(t, 0);
    if (obj == null) {
        storage.destroy();
        return null;
    }
    const h = header(obj);
    h.storage = storage;
    h.layout = view;
    h.owner = null;
    h.node = null;
    // Owned roots are always created with a fresh contiguous layout.
    h.may_write = storage.source == .owned or (storage.writable() and !view.hasInternalOverlap());
    h.writable = h.may_write;
    return obj;
}

fn allocate(t: Type, n: usize, dtype: DType) Object {
    if (n > std.math.maxInt(Count) / dtype.width()) return py.PyErr_NoMemory();
    const storage = Storage.allocate(n * dtype.width()) orelse return py.PyErr_NoMemory();
    return wrap(t, storage, Layout.vector(dtype, n));
}

pub fn allocateShape(t: Type, shape: []const isize, dtype: DType) Object {
    return allocateAt(t, shape, dtype, .cpu);
}

pub fn location(obj: Object) core.DeviceLocation {
    if (obj == null or !isTensor(obj)) return .cpu;
    return header(obj).storage.backing.location();
}

pub fn buffer(obj: Object) ?core.device.Buffer {
    if (obj == null or !isTensor(obj) or header(obj).storage.backing == .cpu) return null;
    return header(obj).resource() catch unreachable;
}

pub fn allocateAt(t: Type, shape: []const isize, dtype: DType, target: core.DeviceLocation) Object {
    const layout = Layout.init(dtype, shape) catch return pyz.overflow("invalid or oversized tensor shape");
    return allocatePlanned(t, &layout, target);
}

/// Bind fresh storage to the exact contiguous layout used for selection.
/// The caller has already checked that the shape and byte count fit.
pub fn allocatePlanned(t: Type, view: *const Layout, target: core.DeviceLocation) Object {
    std.debug.assert(view.offset == 0 and view.isContiguous());
    const size = view.nbytes();
    const storage = if (target == .cpu)
        Storage.allocate(size) orelse return py.PyErr_NoMemory()
    else
        Storage.allocateDevice(target, size) catch |err| return binding.failure(err);
    return wrap(t, storage, view.*);
}

pub fn header(obj: Object) *Header {
    return @ptrCast(obj);
}

fn length(obj: Object) callconv(.c) Count {
    const view = header(obj).layout;
    if (view.shape.rank == 0) {
        py.PyErr_SetString(py.PyExc_TypeError, "len() of a scalar tensor");
        return -1;
    }
    return view.shape.axes[0];
}

fn fromDLPack(cls: Object, source: Object) callconv(.c) Object {
    if (source.*.ob_type == @as(Type, @ptrCast(cls))) return share(source, header(source).layout);
    const imported = dlpack.consume(source) orelse return null;
    const storage = Storage.adopt(imported) orelse return py.PyErr_NoMemory();
    return wrap(@ptrCast(cls), storage, imported.layout);
}

fn dlpackDevice(obj: Object, _: Object) callconv(.c) Object {
    return dlpack.device(location(obj));
}

fn toDLPack(obj: Object, args: Object, kwargs: Object) callconv(.c) Object {
    const h = header(obj);
    const request = dlpack.Request.parse(args, kwargs, &h.layout, h.writable, location(obj)) orelse return null;
    const owner = if (request.copy) copyTensor(obj, null) else retain(obj);
    if (owner == null) return null;
    defer pyz.decref(owner);
    const source = header(owner);
    return request.pack(owner, &source.layout, source.resource() catch |err| return binding.failure(err));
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
        if (location(source) != .cpu) return pyz.fail(py.PyExc_BufferError, "from_buffer requires CPU memory");
        if (raw == null and count == -1 and offset == 0) return retain(source);
        var view = header(source).layout;
        if (!view.isContiguous()) return pyz.fail(py.PyExc_BufferError, "expected a C-contiguous buffer");
        const dtype = raw orelse view.dtype;
        const n = Buffer.rangeLength(@intCast(view.nbytes()), dtype, count, offset) orelse return null;
        view.offset += offset;
        view.shape.rank = 1;
        view.shape.axes[0] = n;
        view.strides[0] = @intCast(dtype.width());
        view.dtype = dtype;
        if (header(source).node != null and dtype == header(source).layout.dtype) {
            var logical = view;
            logical.offset = offset;
            return trackedSlice(source, view, logical);
        }
        return shareRaw(source, view);
    }
    const borrowed = Storage.borrow(source, raw, count, offset) orelse return null;
    return wrap(@ptrCast(cls), borrowed.storage, borrowed.layout);
}

fn reinterpret(obj: Object, dtype: DType) Object {
    const view = header(obj).layout.reinterpret(dtype) orelse
        return pyz.fail(py.PyExc_ValueError, "changing itemsize requires contiguous data and a whole number of elements");
    return share(obj, view);
}

fn viewAs(obj: Object, args: Object, kwargs: Object) callconv(.c) Object {
    if (kwargs == null and py.PyTuple_Size(args) > 0) {
        const first = py.PyTuple_GetItem(args, 0);
        if (nd.sequence(first) or py.PyIndex_Check(first) != 0 or py.PyTuple_Size(args) > 1) {
            var buf: core.Shape.Axes = undefined;
            return shapeChange(obj, nd.parse(args, &buf) orelse return null, false);
        }
    }
    const names = pyz.keywordNames(&.{"dtype"});
    var arg: Object = null;
    if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "O:view", &names, &arg) == 0) return null;
    return reinterpret(obj, scalar.dtype(arg) orelse return null);
}

fn shapeChange(obj: Object, dims: []isize, allow_copy: bool) Object {
    const src = header(obj).layout;
    if (!nd.infer(dims, src)) return pyz.fail(py.PyExc_ValueError, "invalid shape or element count");
    if (src.reshaped(dims)) |v| return share(obj, v);
    if (!allow_copy) return pyz.fail(py.PyExc_ValueError, "incompatible strides for view; use reshape()");
    const result = devices.transfer(obj, location(obj), true);
    if (result != null) header(result).setContiguous(dims);
    return recordCopy(obj, result);
}

fn reshape(obj: Object, args: Object) callconv(.c) Object {
    var buf: core.Shape.Axes = undefined;
    return shapeChange(obj, nd.parse(args, &buf) orelse return null, true);
}

fn expand(obj: Object, args: Object) callconv(.c) Object {
    const v = header(obj).layout;
    var buf: core.Shape.Axes = undefined;
    const dims = nd.parse(args, &buf) orelse return null;
    for (dims, 0..) |*d, i| {
        if (d.* == -1 and i + v.shape.rank >= dims.len) d.* = v.shape.axes[i + v.shape.rank - dims.len];
    }
    const result = v.broadcastTo(dims) orelse return pyz.fail(py.PyExc_ValueError, "invalid expansion shape");
    const expanded = if (header(obj).node == null) shareRaw(obj, result) else trackedSlice(obj, result, logicalView(v).broadcastTo(dims).?);
    // An expanded axis stays read-only even when another axis is empty.
    if (expanded != null and header(expanded).writable and result.hasBroadcastAxis()) header(expanded).makeReadOnly();
    return expanded;
}

fn transpose(obj: Object, args: Object, kwargs: Object) callconv(.c) Object {
    const src = &header(obj).layout;
    const names = pyz.keywordNames(&.{ "dim0", "dim1" });
    var a: isize = 0;
    var b: isize = 0;
    if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "nn:transpose", &names, &a, &b) == 0) return null;
    const i = nd.axis(a, src.shape.rank) orelse return null;
    const j = nd.axis(b, src.shape.rank) orelse return null;
    const result = src.transpose(i, j);
    if (header(obj).node == null) return shareRaw(obj, result);
    return trackedSlice(obj, result, logicalView(src.*).transpose(i, j));
}

fn reversedAxes(obj: Object) Object {
    const src = &header(obj).layout;
    const result = src.reverseAxes();
    if (header(obj).node == null) return shareRaw(obj, result);
    return trackedSlice(obj, result, logicalView(src.*).reverseAxes());
}

fn permute(obj: Object, args: Object) callconv(.c) Object {
    const src = &header(obj).layout;
    var axes: core.Shape.Axes = undefined;
    const order = nd.parse(args, &axes) orelse return null;
    if (order.len != src.shape.rank) return pyz.fail(py.PyExc_ValueError, "expected one index per dimension");
    var normalized: [core.Shape.max_rank]usize = undefined;
    for (order, 0..) |axis, i| normalized[i] = nd.axis(axis, order.len) orelse return null;
    const indices = normalized[0..order.len];
    const result = src.permute(indices) orelse return pyz.fail(py.PyExc_ValueError, "duplicate dimension");
    if (header(obj).node == null) return shareRaw(obj, result);
    return trackedSlice(obj, result, logicalView(src.*).permute(indices).?);
}

fn flatten(obj: Object, args: Object, kwargs: Object) callconv(.c) Object {
    const v = header(obj).layout;
    var start: isize = 0;
    var end: isize = -1;
    const names = pyz.keywordNames(&.{ "start_dim", "end_dim" });
    if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "|nn:flatten", &names, &start, &end) == 0) return null;
    const a = nd.axis(start, @max(1, v.shape.rank)) orelse return null;
    const b = nd.axis(end, @max(1, v.shape.rank)) orelse return null;
    if (a > b) return pyz.fail(py.PyExc_ValueError, "start_dim exceeds end_dim");
    var dims = v.shape.axes;
    if (v.shape.rank == 0) {
        dims[0] = 1;
        return shapeChange(obj, dims[0..1], true);
    }
    for (a + 1..b + 1) |k| dims[a] *= v.shape.axes[k];
    for (b + 1..v.shape.rank) |k| dims[k - b + a] = v.shape.axes[k];
    return shapeChange(obj, dims[0 .. v.shape.rank - (b - a)], true);
}

fn squeeze(obj: Object, args: Object, kwargs: Object) callconv(.c) Object {
    const layout = &header(obj).layout;
    var arg: Object = &py._Py_NoneStruct;
    const names = pyz.keywordNames(&.{"dim"});
    if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "|O:squeeze", &names, &arg) == 0) return null;
    const axis = if (arg == &py._Py_NoneStruct) null else nd.axis(nd.integer(arg) orelse return null, @max(layout.shape.rank, 1)) orelse return null;
    return share(obj, layout.squeeze(axis));
}

fn unsqueeze(obj: Object, args: Object, kwargs: Object) callconv(.c) Object {
    const v = header(obj).layout;
    var dim: isize = 0;
    const names = pyz.keywordNames(&.{"dim"});
    if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "n:unsqueeze", &names, &dim) == 0) return null;
    const k = nd.axis(dim, v.shape.rank + 1) orelse return null;
    return share(obj, v.unsqueeze(k) orelse return pyz.fail(py.PyExc_ValueError, "too many dimensions"));
}

fn contiguous(obj: Object, _: Object) callconv(.c) Object {
    return if (header(obj).layout.isContiguous()) retain(obj) else copyTensor(obj, null);
}

fn isContiguous(obj: Object, _: Object) callconv(.c) Object {
    return py.PyBool_FromLong(@intFromBool(header(obj).layout.isContiguous()));
}

fn singleItem(obj: Object, _: Object) callconv(.c) Object {
    const v = header(obj).layout;
    if (v.len() != 1) return pyz.fail(py.PyExc_ValueError, "item() requires exactly one element");
    return readAt(obj, v, 0);
}

fn numel(obj: Object, _: Object) callconv(.c) Object {
    return py.PyLong_FromSize_t(header(obj).layout.len());
}

fn dimCount(obj: Object, _: Object) callconv(.c) Object {
    return py.PyLong_FromSize_t(header(obj).layout.shape.rank);
}

fn inspectAxes(comptime strides: bool) py.PyCFunctionWithKeywords {
    return struct {
        fn run(obj: Object, args: Object, kwargs: Object) callconv(.c) Object {
            const v = header(obj).layout;
            var arg: Object = &py._Py_NoneStruct;
            const names = pyz.keywordNames(&.{"dim"});
            if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "|O", &names, &arg) == 0) return null;
            var values = v.shape.axes;
            if (strides) {
                const width: isize = @intCast(v.dtype.width());
                for (v.strides[0..v.shape.rank], 0..) |s, i| {
                    if (@rem(s, width) != 0) return pyz.fail(py.PyExc_ValueError, "byte stride is not a whole number of elements");
                    values[i] = @divExact(s, width);
                }
            }
            if (arg == &py._Py_NoneStruct) return nd.tuple(values[0..v.shape.rank]);
            const axis = nd.axis(nd.integer(arg) orelse return null, v.shape.rank) orelse return null;
            return py.PyLong_FromSsize_t(values[axis]);
        }
    }.run;
}

fn bf16Bits(obj: Object, _: Object) callconv(.c) Object {
    if (header(obj).layout.dtype != .bfloat16) return pyz.fail(py.PyExc_TypeError, "bf16_bits requires a bfloat16 Tensor");
    return reinterpret(obj, .uint16);
}

fn fromBf16Bits(cls: Object, source: Object) callconv(.c) Object {
    const raw = borrowBuffer(cls, source, null, -1, 0);
    if (raw == null) return null;
    defer pyz.decref(raw);
    if (header(raw).layout.dtype != .uint16) return pyz.fail(py.PyExc_TypeError, "expected native uint16 storage for bfloat16 bits");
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
    if (h.node) |node| node.release();
    if (h.owner != null) pyz.decref(h.owner) else h.storage.destroy();
    py.PyObject_GC_Del(obj);
    pyz.decref(@ptrCast(t));
}

// Direct contiguous access for freshly allocated outputs only.
fn output(obj: Object, comptime T: type) []align(1) T {
    const h = header(obj);
    std.debug.assert(h.owner == null and h.layout.dtype.width() == @sizeOf(T));
    const ptr: [*]align(1) T = @ptrCast(h.storage.backing.cpu.owned.ptr);
    return ptr[0..h.layout.len()];
}

pub fn convert(t: Type, view: Host, dtype: DType) Object {
    if (view.layout.dtype.isComplex() and !dtype.isComplex() and dtype != .boolean) {
        if (py.PyErr_WarnEx(py.PyExc_RuntimeWarning, "Casting complex values to real discards the imaginary part", 1) < 0) return null;
    }
    const result = allocateShape(t, view.dims(), dtype);
    if (result == null) return null;
    if (view.layout.dtype == dtype) {
        const dest = header(result).storage.backing.cpu.owned;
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

pub fn copyTensor(obj: Object, _: Object) callconv(.c) Object {
    return recordCopy(obj, devices.transfer(obj, location(obj), true));
}

fn astype(obj: Object, arg: Object) callconv(.c) Object {
    const dtype = scalar.dtype(arg) orelse return null;
    if (location(obj) != .cpu) {
        if (dtype == header(obj).layout.dtype) return copyTensor(obj, null);
        return pyz.fail(py.PyExc_TypeError, "device dtype conversion is unavailable; use cpu().astype(dtype)");
    }
    return recordCopy(obj, convert(obj.*.ob_type, header(obj).view(), dtype));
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
    const names = pyz.keywordNames(&.{ "iterable", "dtype", "requires_grad", "device" });
    var source: Object = null;
    var arg: Object = &py._Py_NoneStruct;
    var track: c_int = 0;
    var device: Object = &py._Py_NoneStruct;
    if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "|OO$pO:Tensor", &names, &source, &arg, &track, &device) == 0) return null;
    const dtype: ?DType = if (arg == &py._Py_NoneStruct) null else scalar.dtype(arg) orelse return null;
    const target = if (device == &py._Py_NoneStruct) location(source) else devices.parse(device) orelse return null;
    if (target != .cpu and track != 0) return pyz.fail(py.PyExc_RuntimeError, "resident device autograd is unavailable");
    var obj = if (source == null) allocate(t, 0, dtype orelse .int64) else if (location(source) != .cpu) blk: {
        const item = devices.transfer(source, target, true);
        if (item == null) return null;
        if (dtype == null or dtype.? == header(item).layout.dtype) break :blk item;
        defer pyz.decref(item);
        break :blk astype(item, arg);
    } else fromSource(t, source, dtype);
    if (obj != null and !location(obj).eql(target)) {
        const host = obj;
        defer pyz.decref(host);
        obj = devices.transfer(host, target, false);
    }
    if (obj == null or track == 0) return obj;
    const h = header(obj);
    h.node = core.GradNode.leaf(h.view()) catch |err| {
        pyz.decref(obj);
        return binding.failure(err);
    };
    return obj;
}

fn fromSource(t: Type, source: Object, requested: ?DType) Object {
    if (source.*.ob_type == t) {
        if (location(source) != .cpu) return pyz.fail(py.PyExc_TypeError, "expected CPU data");
        const view = header(source).view();
        return convert(t, view, requested orelse view.layout.dtype);
    }
    if (py.PyObject_CheckBuffer(source) != 0) {
        var borrowed: Buffer = undefined;
        if (!borrowed.acquireStrided(source)) return null;
        defer borrowed.release();
        var origin: usize = undefined;
        const layout = borrowed.importLayout(&origin) orelse return null;
        const view = Host{ .data = @ptrFromInt(origin), .layout = &layout };
        return convert(t, view, requested orelse view.layout.dtype);
    }
    const scalar_dtype = if (py.PySequence_Check(source) == 0) scalar.infer(source) else null;
    if (scalar_dtype) |inferred| {
        const dtype = requested orelse inferred;
        const result = allocateShape(t, &.{}, dtype);
        if (result == null) return null;
        if (!fillScalar(result, header(result).layout, source)) {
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
            if (result != null) header(result).setContiguous(nested.shape[0..nested.rank]);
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
    const view = header(obj).layout;
    if (header(obj).node != null) {
        const logical = logicalView(view);
        return trackedSlice(obj, view.select(0, index), logical.select(0, index));
    }
    if (view.shape.rank > 1) return share(obj, view.select(0, index));
    return readAt(obj, view, @intCast(index));
}

fn readAt(obj: Object, view: Layout, index: usize) Object {
    if (location(obj) == .cpu) return boxAt(header(obj).borrow(&view), index);
    var bytes: [16]u8 = undefined;
    const out = bytes[0..view.dtype.width()];
    devices.readItem(obj, &view, index, out) catch |err| return binding.failure(err);
    return boxAt(.{ .data = out.ptr, .layout = &Layout.dense(view.dtype, &.{}) }, 0);
}

fn boxAt(view: Host, index: usize) Object {
    return switch (view.layout.dtype) {
        inline else => |d| scalar.box(view.read(d.Type(), index)),
    };
}

fn subscript(obj: Object, key: Object) callconv(.c) Object {
    const h = header(obj);
    const tracked = h.node != null;
    var logical = if (tracked) logicalView(h.layout) else h.layout;
    const view = nd.selected(h.layout, key, if (tracked) &logical else null) orelse return null;
    if (tracked and h.node != null) return trackedSlice(obj, view, logical);
    if (view.shape.rank > 0 or key == &py._Py_EllipsisObject) return share(obj, view);
    return readAt(obj, view, 0);
}

pub fn retain(obj: Object) Object {
    py.Py_IncRef(obj);
    return obj;
}

fn readonly(obj: Object, _: Object) callconv(.c) Object {
    const result = share(obj, header(obj).layout);
    if (result != null) header(result).makeReadOnly();
    return result;
}

fn getWritable(obj: Object, _: ?*anyopaque) callconv(.c) Object {
    return py.PyBool_FromLong(@intFromBool(header(obj).writable));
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
    h.writable = enabled;
    return 0;
}

fn setFlags(obj: Object, args: Object, kwargs: Object) callconv(.c) Object {
    const names = pyz.keywordNames(&.{"write"});
    var flag: Object = &py._Py_NoneStruct;
    if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "|O:setflags", &names, &flag) == 0) return null;
    if (flag != &py._Py_NoneStruct and setWritable(obj, flag, null) != 0) return null;
    return retain(&py._Py_NoneStruct);
}

pub fn checkWritable(obj: Object) bool {
    if (header(obj).node != null) {
        py.PyErr_SetString(py.PyExc_RuntimeError, "detach() before modifying a tensor that requires gradients");
        return false;
    }
    if (header(obj).writable) return true;
    py.PyErr_SetString(py.PyExc_ValueError, "Tensor is read-only");
    return false;
}

fn write(obj: Object, comptime op: core.dispatch.Operator, layout: Layout, src: Host) bool {
    if (!checkWritable(obj)) return false;
    if (location(obj) != .cpu) {
        const source = core.device.Buffer.host(src) catch |err| return failedWrite(err);
        return writeDevice(obj, &layout, source, src.layout);
    }
    const dst = header(obj).borrow(&layout);
    const plan = core.dispatch.Plan(op).init(&layout, src.layout, .{ .mode = .inplace }) catch |err| return failedWrite(err);
    const stage = plan.stage(dst, dst, src) catch |err| return failedWrite(err);
    if (stage) {
        const snapshot = convert(obj.*.ob_type, plan.input(1, src), layout.dtype);
        if (snapshot == null) return false;
        defer pyz.decref(snapshot);
        if (!checkWritable(obj)) return false;
        core.mutation.copy(dst, header(snapshot).view());
        return true;
    }
    const selected = plan.select(&layout) catch |err| return failedWrite(err);
    plan.execute(selected, dst, dst, src) catch |err| return failedWrite(err);
    return true;
}

fn failedWrite(err: anyerror) bool {
    _ = binding.failure(err);
    return false;
}

fn fillScalar(obj: Object, dst: Layout, value: Object) bool {
    var bytes: [16]u8 = undefined;
    const scalar_layout = Layout.dense(dst.dtype, &.{});
    const src = binding.scalarView(&bytes, &scalar_layout, value) orelse return false;
    return write(obj, .fill, dst, src);
}

fn writeDevice(obj: Object, dst: *const Layout, src_buf: core.device.Buffer, src: *const Layout) bool {
    if (!checkWritable(obj)) return false;
    const broadcast = src.broadcastTo(dst.dims()) orelse return failedWrite(error.IncompatibleShape);
    devices.assign(obj, dst, src_buf, &broadcast) catch |err| return failedWrite(err);
    return true;
}

fn assign(obj: Object, dst: Layout, value: Object, single: bool) bool {
    if (!checkWritable(obj)) return false;
    const tensor = isTensor(value);
    if (!tensor) {
        if (py.PySequence_Check(value) == 0 and scalar.infer(value) != null) return fillScalar(obj, dst, value);
        if (single) {
            py.PyErr_SetString(py.PyExc_TypeError, "expected a scalar for element assignment");
            return false;
        }
    }
    const source = if (tensor) value else fromSource(obj.*.ob_type, value, dst.dtype);
    if (source == null) return false;
    defer if (!tensor) pyz.decref(source);
    const h = header(source);
    var layout = h.layout;
    while (layout.shape.rank > dst.shape.rank and layout.shape.axes[0] == 1) layout = layout.select(0, 0);
    if (buffer(source)) |resident| {
        if (!location(obj).eql(resident.location) or layout.dtype != dst.dtype) {
            _ = pyz.fail(py.PyExc_ValueError, "device copy requires matching devices and dtypes");
            return false;
        }
        return writeDevice(obj, &dst, resident, &layout);
    }
    const src = h.borrow(&layout);
    if (layout.dtype == dst.dtype) return write(obj, .copy, dst, src);
    const tmp = convert(obj.*.ob_type, src, dst.dtype);
    if (tmp == null) return false;
    defer pyz.decref(tmp);
    return write(obj, .copy, dst, header(tmp).view());
}

fn setItem(obj: Object, key: Object, value: Object) callconv(.c) c_int {
    if (value == null) {
        py.PyErr_SetString(py.PyExc_TypeError, "cannot delete elements of a fixed-size Tensor");
        return -1;
    }
    const dst = nd.selected(header(obj).layout, key, null) orelse return -1;
    const single = dst.shape.rank == 0;
    return if (assign(obj, dst, value, single)) 0 else -1;
}

fn fillInPlace(obj: Object, value: Object) callconv(.c) Object {
    if (!checkWritable(obj) or !fillScalar(obj, header(obj).layout, value)) return null;
    return retain(obj);
}

fn zeroInPlace(obj: Object, _: Object) callconv(.c) Object {
    if (!checkWritable(obj)) return null;
    const dst = header(obj).layout;
    const zero: [16]u8 = @splat(0);
    if (!write(obj, .fill, dst, .{ .data = &zero, .layout = &Layout.dense(dst.dtype, &.{}) })) return null;
    return retain(obj);
}

pub fn copyInPlace(obj: Object, value: Object) callconv(.c) Object {
    if (!assign(obj, header(obj).layout, value, false)) return null;
    return retain(obj);
}

fn getRequiresGrad(obj: Object, _: ?*anyopaque) callconv(.c) Object {
    return py.PyBool_FromLong(@intFromBool(header(obj).node != null));
}

fn requiresGrad(obj: Object, args: Object, kwargs: Object) callconv(.c) Object {
    const names = pyz.keywordNames(&.{"requires_grad"});
    var enabled: c_int = 1;
    if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "|p:requires_grad_", &names, &enabled) == 0) return null;
    const h = header(obj);
    if (enabled != 0 and location(obj) != .cpu) return pyz.fail(py.PyExc_RuntimeError, "resident device autograd is unavailable");
    if (enabled != 0 and h.node == null) h.node = core.GradNode.leaf(h.view()) catch |err| return binding.failure(err);
    if (enabled == 0) {
        if (h.node) |node| node.release();
        h.node = null;
    }
    return retain(obj);
}

fn getGrad(obj: Object, _: ?*anyopaque) callconv(.c) Object {
    const h = header(obj);
    const node = h.node orelse return retain(&py._Py_NoneStruct);
    _ = node.retain();
    defer node.release();
    const grad = node.grad orelse return retain(&py._Py_NoneStruct);
    const layout = Layout.dense(.float64, h.layout.dims());
    const src = Host{ .layout = &layout, .data = std.mem.sliceAsBytes(grad).ptr };
    return convert(obj.*.ob_type, src, h.layout.dtype);
}

fn backward(obj: Object, args: Object, kwargs: Object) callconv(.c) Object {
    const names = pyz.keywordNames(&.{"seed"});
    var seed: Object = &py._Py_NoneStruct;
    if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "|O:backward", &names, &seed) == 0) return null;
    const node = header(obj).node orelse return pyz.fail(py.PyExc_RuntimeError, "tensor does not require gradients");
    const v: ?Host = if (seed == &py._Py_NoneStruct) null else cpuView(seed) orelse return pyz.fail(py.PyExc_TypeError, "seed must be a Tensor");
    node.backward(v) catch |err| return binding.failure(err);
    return retain(&py._Py_NoneStruct);
}

fn zeroGrad(obj: Object, _: Object) callconv(.c) Object {
    if (header(obj).node) |node| node.zeroGrad();
    return retain(&py._Py_NoneStruct);
}

fn detach(obj: Object, _: Object) callconv(.c) Object {
    return shareRaw(obj, header(obj).layout);
}

fn recordCopy(obj: Object, result: Object) Object {
    if (result == null) return null;
    const parent = header(obj).node orelse return result;
    const h = header(result);
    if (!h.layout.dtype.isFloat()) return result;
    h.node = core.GradNode.record(.copy, header(obj).view(), null, h.view(), .{ parent, null }, @splat(false), false) catch |err| {
        pyz.decref(result);
        return binding.failure(err);
    };
    return result;
}

fn trackedSlice(obj: Object, view: Layout, logical: Layout) Object {
    const parent = header(obj).node.?.retain();
    defer parent.release();
    const result = shareRaw(obj, view);
    if (result == null) return null;
    header(result).node = core.GradNode.reindex(parent, header(result).view(), &logical) catch |err| {
        pyz.decref(result);
        return binding.failure(err);
    };
    return result;
}

// Preserve the exact axis transformation even when several axes have stride zero.
fn logicalView(src: Layout) Layout {
    return Layout.dense(src.dtype, src.dims());
}

// Only for views that preserve logical element order.
fn share(obj: Object, view: Layout) Object {
    const result = shareRaw(obj, view);
    if (header(obj).layout.dtype != view.dtype) return result;
    return recordCopy(obj, result);
}

fn shareRaw(obj: Object, view: Layout) Object {
    const result = py.PyType_GenericAlloc(obj.*.ob_type, 0);
    if (result == null) return null;
    const src = header(obj);
    const dest = header(result);
    dest.storage = src.storage;
    dest.node = null;
    dest.layout = view;
    dest.may_write = src.writable and !view.hasInternalOverlap();
    dest.writable = dest.may_write;
    dest.owner = if (src.owner != null) src.owner else obj;
    py.Py_IncRef(dest.owner);
    return result;
}

fn repr(obj: Object) callconv(.c) Object {
    const dtype = header(obj).layout.dtype;
    const size = header(obj).layout.len();
    if (location(obj) != .cpu) {
        const device = devices.get(obj, null);
        if (device == null) return null;
        defer pyz.decref(device);
        return py.PyUnicode_FromFormat("zigo.Tensor(<%zu %s values>, device=%R)", size, dtype.name().ptr, device);
    }
    if (size > 16 or (size == 0 and header(obj).layout.shape.rank > 1)) return py.PyUnicode_FromFormat("zigo.Tensor(<%zu %s values>)", size, dtype.name().ptr);
    const items = toList(obj, null);
    if (items == null) return null;
    defer pyz.decref(items);
    if (dtype == .int64) return py.PyUnicode_FromFormat("zigo.Tensor(%R)", items);
    return py.PyUnicode_FromFormat("zigo.Tensor(%R, dtype='%s')", items, dtype.name().ptr);
}

fn getBuffer(obj: Object, view: [*c]py.Py_buffer, flags: c_int) callconv(.c) c_int {
    if (location(obj) != .cpu) {
        py.PyErr_SetString(py.PyExc_BufferError, "device tensors have no Python buffer; use cpu() or DLPack");
        return -1;
    }
    const h = header(obj);
    return Buffer.exportView(obj, &h.layout, h.storage.backing.cpu.origin(), h.writable, view, flags);
}

pub fn isTensorType(cls: Object) bool {
    return py.PyType_IsSubtype(cls.*.ob_type, &py.PyType_Type) != 0 and
        py.PyType_GetSlot(@ptrCast(cls), py.Py_tp_new) == @as(*const anyopaque, @ptrCast(&construct));
}

pub fn isTensor(obj: Object) bool {
    // Detect reflected operations without caching a type across interpreters.
    return py.PyType_GetSlot(obj.*.ob_type, py.Py_tp_new) == @as(*const anyopaque, @ptrCast(&construct));
}

/// CPU data access only. A resident object must use buffer() for access.
pub fn cpuView(obj: Object) ?Host {
    if (obj == null or !isTensor(obj) or header(obj).storage.backing != .cpu) return null;
    return header(obj).view();
}

fn component(obj: Object, imaginary: bool) Object {
    var view = header(obj).layout;
    if (!view.dtype.isComplex()) {
        if (!imaginary) {
            py.Py_IncRef(obj);
            return obj;
        }
        const zeros = allocateAt(obj.*.ob_type, view.dims(), view.dtype, location(obj));
        if (zeros != null) {
            if (location(obj) == .cpu) {
                @memset(header(zeros).storage.backing.cpu.owned, 0);
            } else {
                const filled = zeroInPlace(zeros, null);
                if (filled == null) {
                    pyz.decref(zeros);
                    return null;
                }
                pyz.decref(filled);
            }
            header(zeros).makeReadOnly();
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
            if (value == null or (imaginary and !header(obj).layout.dtype.isComplex())) {
                py.PyErr_SetString(py.PyExc_TypeError, "cannot assign this tensor component");
                return -1;
            }
            const target = component(obj, imaginary);
            if (target == null) return -1;
            defer pyz.decref(target);
            return if (assign(target, header(target).layout, value, false)) 0 else -1;
        }
    }.set;
}

fn conjugate(obj: Object, _: Object) callconv(.c) Object {
    if (!header(obj).layout.dtype.isComplex()) return copyTensor(obj, null);
    if (location(obj) != .cpu) return binding.failure(error.UnsupportedBackend);
    const view = header(obj).view();
    const result = allocateShape(obj.*.ob_type, view.dims(), view.layout.dtype);
    if (result == null) return null;
    switch (view.layout.dtype) {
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
                .shape => nd.tuple(h.layout.dims()),
                .strides => nd.tuple(h.layout.strides[0..h.layout.shape.rank]),
                .offset => pyz.integer(h.layout.offset),
                .base => blk: {
                    const base = if (h.owner != null) h.owner else h.storage.exporter();
                    const ref: Object = if (base != null) base else &py._Py_NoneStruct;
                    py.Py_IncRef(ref);
                    break :blk ref;
                },
                .ndim => pyz.integer(@intCast(h.layout.shape.rank)),
                .itemsize => pyz.integer(@intCast(h.layout.dtype.width())),
                .nbytes => pyz.integer(@intCast(h.layout.nbytes())),
                .dtype => py.PyUnicode_FromString(h.layout.dtype.name().ptr),
            };
        }
    }.get, .set = switch (field) {
        .real => setComponent(false),
        .imag => setComponent(true),
        else => null,
    } };
}

var properties = [_]py.PyGetSetDef{
    .{ .name = "device", .get = devices.get },
    .{ .name = "grad", .get = getGrad },
    .{ .name = "requires_grad", .get = getRequiresGrad },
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
    if (location(obj) == .cpu) return nestedList(header(obj).view());
    const host = devices.transfer(obj, .cpu, false);
    if (host == null) return null;
    defer pyz.decref(host);
    return nestedList(header(host).view());
}

fn nestedList(view: Host) Object {
    if (view.layout.shape.rank == 0) return boxAt(view, 0);
    const result = py.PyList_New(view.layout.shape.axes[0]);
    if (result == null) return null;
    for (0..@intCast(view.layout.shape.axes[0])) |i| {
        const value = if (view.layout.shape.rank == 1) boxAt(view, i) else nestedList(view.withLayout(&view.layout.select(0, @intCast(i))));
        if (value == null or py.PyList_SetItem(result, @intCast(i), value) != 0) {
            pyz.decref(result);
            return null;
        }
    }
    return result;
}

var methods = Ops.methods(false)[0..Ops.methods(false).len].* ++ devices.methods ++ [_]py.PyMethodDef{
    pyz.keywords("requires_grad_", requiresGrad, 0, "Start or stop recording gradients."),
    pyz.keywords("backward", backward, 0, "Accumulate gradients with an optional Tensor seed."),
    pyz.noArgs("zero_grad", zeroGrad, "Clear the accumulated gradient."),
    pyz.noArgs("detach", detach, "Share storage without tracking gradients."),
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
    pyz.noArgs("readonly", readonly, "Create a shared read-only view."),
    pyz.keywords("setflags", setFlags, 0, "Change write permission on this view."),
    pyz.unaryMethod("fill_", fillInPlace, "Fill with a scalar and return self."),
    pyz.noArgs("zero_", zeroInPlace, "Set every element to zero and return self."),
    pyz.unaryMethod("copy_", copyInPlace, "Copy values into this tensor and return self."),
    .{ .ml_name = "from_dlpack", .ml_meth = fromDLPack, .ml_flags = py.METH_CLASS | py.METH_O, .ml_doc = "Consume a CPU or CUDA DLPack object or capsule." },
    pyz.noArgs("__dlpack_device__", dlpackDevice, "Return the DLPack device."),
    pyz.keywords("__dlpack__", toDLPack, 0, "Share CPU or CUDA storage, or request a snapshot with copy=True."),
    pyz.keywords("from_buffer", fromBuffer, py.METH_CLASS, "Borrow a contiguous buffer, optionally interpreting raw bytes as dtype with count and byte offset."),
    pyz.keywords("view", viewAs, 0, "Reinterpret the same bytes as a new dtype."),
    .{
        .ml_name = "from_bf16_bits",
        .ml_meth = fromBf16Bits,
        .ml_flags = py.METH_CLASS | py.METH_O,
        .ml_doc = "Interpret native uint16 storage as bfloat16 without copying.",
    },
    pyz.noArgs("bf16_bits", bf16Bits, "View bfloat16 storage as raw uint16 bits without copying."),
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
    const numeric = comptime Ops.slots();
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
    } ++ numeric[0..numeric.len].* ++ [_]py.PyType_Slot{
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
