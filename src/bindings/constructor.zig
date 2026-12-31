//! Tensor constructors, conversions and zero-copy import/export entry points.
const py = @import("py");
const pyz = @import("../python.zig");
const core = @import("arvon");
const DType = core.DType;
const dlpack = @import("../dlpack.zig");
const Buffer = @import("../buffer.zig").Buffer;
const Storage = @import("../storage.zig").Storage;
const nd = @import("../dimensions.zig");
const binding = @import("dispatch.zig");
const scalar = @import("../scalar.zig");
const Object = pyz.Object;
const Type = [*c]py.PyTypeObject;
const Count = pyz.Count;
const Host = core.CpuView;

pub fn Api(comptime T: type) type {
    return struct {
        fn fromDLPack(cls: Object, source: Object) callconv(.c) Object {
            if (source.*.ob_type == @as(Type, @ptrCast(cls))) return T.share(source, T.header(source).layout);
            var spill: core.Layout.Spill = undefined;
            const imported = dlpack.consume(source, &spill) orelse return null;
            const owner = imported.managed.originalOwner();
            const storage = Storage.adopt(imported, if (owner == null) null else T.header(owner).storage) orelse return py.PyErr_NoMemory();
            return T.wrap(@ptrCast(cls), storage, imported.layout);
        }

        fn dlpackDevice(obj: Object, _: Object) callconv(.c) Object {
            return dlpack.device(T.location(obj));
        }

        fn toDLPack(obj: Object, args: Object, kwargs: Object) callconv(.c) Object {
            const h = T.header(obj);
            const request = dlpack.Request.parse(args, kwargs, &h.layout, h.writable(), T.location(obj)) orelse return null;
            const owner = if (request.copy) T.copyTensor(obj, null) else T.retain(obj);
            if (owner == null) return null;
            defer pyz.decref(owner);
            const source = T.header(owner);
            // Complete pending host transfers before publishing a raw pointer.
            if (source.storage.access_root.pinned() != null) {
                const guard = T.Access.begin(&.{source.storage});
                guard.end();
            }
            const buf = source.resource() catch |err| return binding.failure(err);
            return request.pack(owner, &source.layout, buf);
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

        // An acquired memoryview pins its exporter, even for sliced views.
        // Never infer shared ownership just from overlapping addresses.
        pub fn bufferRoot(exporter: Object) ?*Storage {
            if (exporter == null) return null;
            if (T.isTensor(exporter)) return T.header(exporter).storage.access_root;
            if (exporter.*.ob_type != &py.PyMemoryView_Type) return null;
            const base = py.PyObject_GetAttrString(exporter, "obj");
            if (base == null) return null;
            defer pyz.decref(base);
            return if (T.isTensor(base)) T.header(base).storage.access_root else null;
        }

        fn borrowBuffer(cls: Object, source: Object, raw: ?DType, count: Count, offset: Count) Object {
            if (count < -1 or offset < 0) return pyz.fail(py.PyExc_ValueError, "count must be >= -1 and offset must be nonnegative");
            // BF16 cannot supply a PEP 3118 format. Reuse the existing view directly.
            if (source.*.ob_type == @as(Type, @ptrCast(cls))) {
                if (T.location(source) != .cpu) return pyz.fail(py.PyExc_BufferError, "from_buffer requires CPU memory");
                if (raw == null and count == -1 and offset == 0) return T.retain(source);
                const original = &T.header(source).layout;
                if (!original.isContiguous()) return pyz.fail(py.PyExc_BufferError, "expected a C-contiguous buffer");
                const dtype = raw orelse original.dtype;
                const n = Buffer.rangeLength(@intCast(original.nbytes()), dtype, count, offset) orelse return null;
                var view = core.Layout.vector(dtype, @intCast(n));
                view.offset = original.offset + offset;
                return T.share(source, view);
            }
            var spill: core.Layout.Spill = undefined;
            const borrowed = Storage.borrow(source, raw, count, offset, &spill) orelse return null;
            if (bufferRoot(borrowed.storage.exporter())) |root| {
                borrowed.storage.access_root = root;
            } else if (py.PyErr_Occurred() != null) {
                borrowed.storage.destroy();
                return null;
            }
            return T.wrap(@ptrCast(cls), borrowed.storage, borrowed.layout);
        }

        fn fromBf16Bits(cls: Object, source: Object) callconv(.c) Object {
            const raw = borrowBuffer(cls, source, null, -1, 0);
            if (raw == null) return null;
            defer pyz.decref(raw);
            if (T.header(raw).layout.dtype != .uint16) return pyz.fail(py.PyExc_TypeError, "expected native uint16 storage for bfloat16 bits");
            return T.Indexing.reinterpret(raw, .bfloat16);
        }

        fn converted(t: Type, src: core.dispatch.Operand, dtype: DType, storage: ?*Storage) Object {
            if (src.layout.dtype.isComplex() and !dtype.isComplex() and dtype != .boolean) {
                if (py.PyErr_WarnEx(py.PyExc_RuntimeWarning, "Casting complex values to real discards the imaginary part", 1) < 0) return null;
            }
            const result = T.allocateAt(t, src.layout.dims(), dtype, src.buffer.location);
            if (result == null) return null;
            const h = T.header(result);
            const buffer = h.resource() catch |err| {
                pyz.decref(result);
                return binding.failure(err);
            };
            const guard = T.Access.begin(&.{storage});
            const status = core.dispatch.castInto(.{ .layout = &h.layout, .buffer = buffer }, src);
            guard.end();
            status catch |err| {
                pyz.decref(result);
                return binding.failure(err);
            };
            return result;
        }

        pub fn convert(t: Type, view: Host, dtype: DType, storage: ?*Storage) Object {
            return converted(t, core.dispatch.Operand.host(view) catch |err| return binding.failure(err), dtype, storage);
        }

        pub fn astype(obj: Object, arg: Object) callconv(.c) Object {
            const dtype = scalar.dtype(arg) orelse return null;
            const h = T.header(obj);
            if (T.location(obj) == .cpu) return convert(obj.*.ob_type, h.view(), dtype, h.storage);
            if (T.location(obj) == .cuda and dtype != h.layout.dtype and (!dtype.isFloat() or !h.layout.dtype.isFloat()))
                return pyz.fail(py.PyExc_TypeError, "device dtype conversion requires CUDA floating-point tensors");
            return converted(obj.*.ob_type, .{ .layout = &h.layout, .buffer = T.buffer(obj).? }, dtype, h.storage);
        }

        fn inferSequence(source: Object, n: Count) ?DType {
            if (n == 0 or source.*.ob_type == &py.PyRange_Type) return .int64;
            const list = source.*.ob_type == &py.PyList_Type;
            var inferred: DType = .boolean;
            var i: Count = 0;
            while (i < n) : (i += 1) {
                const item = if (list)
                    py.PyList_GetItemRef(source, i)
                else
                    py.PyTuple_GetItem(source, i);
                if (item == null) return null;
                defer if (list) pyz.decref(item);
                inferred = inferred.promote(scalar.infer(item) orelse .int64);
                if (inferred == .complex128) break;
            }
            return inferred;
        }

        fn fill(comptime Elem: type, result: Object, iter: Object) bool {
            for (T.output(result, Elem)) |*dest| {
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
                dest.* = scalar.unbox(Elem, item) orelse return false;
            }
            return true;
        }

        pub fn construct(t: Type, args: Object, kwargs: Object) callconv(.c) Object {
            const names = pyz.keywordNames(&.{ "iterable", "dtype", "device" });
            var source: Object = null;
            var arg: Object = &py._Py_NoneStruct;
            var device: Object = &py._Py_NoneStruct;
            if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "|OO$O:Tensor", &names, &source, &arg, &device) == 0) return null;
            const dtype: ?DType = if (arg == &py._Py_NoneStruct) null else scalar.dtype(arg) orelse return null;
            const target = if (device == &py._Py_NoneStruct) T.location(source) else T.Devices.parse(device) orelse return null;
            var obj = if (source == null) T.allocateShape(t, &.{0}, dtype orelse .int64) else if (T.location(source) != .cpu) blk: {
                const item = T.Devices.transfer(source, target, true);
                if (item == null) return null;
                if (dtype == null or dtype.? == T.header(item).layout.dtype) break :blk item;
                defer pyz.decref(item);
                break :blk astype(item, arg);
            } else fromSource(t, source, dtype);
            if (obj != null and !T.location(obj).eql(target)) {
                const host = obj;
                defer pyz.decref(host);
                obj = T.Devices.transfer(host, target, false);
            }
            return obj;
        }

        pub fn fromSource(t: Type, source: Object, requested: ?DType) Object {
            if (source.*.ob_type == t) {
                if (T.location(source) != .cpu) return pyz.fail(py.PyExc_TypeError, "expected CPU data");
                const view = T.header(source).view();
                return convert(t, view, requested orelse view.layout.dtype, T.header(source).storage);
            }
            if (py.PyObject_CheckBuffer(source) != 0) {
                var borrowed: Buffer = undefined;
                if (!borrowed.acquireStrided(source)) return null;
                defer borrowed.release();
                var origin: usize = undefined;
                var spill: core.Layout.Spill = undefined;
                const layout = borrowed.importLayout(&origin, &spill) orelse return null;
                const view = Host{ .data = @ptrFromInt(origin), .layout = &layout };
                const root = bufferRoot(borrowed.view.obj);
                if (py.PyErr_Occurred() != null) return null;
                return convert(t, view, requested orelse view.layout.dtype, root);
            }
            const scalar_dtype = if (py.PySequence_Check(source) == 0) scalar.infer(source) else null;
            if (scalar_dtype) |inferred| {
                const dtype = requested orelse inferred;
                const result = T.allocateShape(t, &.{}, dtype);
                if (result == null) return null;
                switch (dtype) {
                    inline else => |d| T.output(result, d.Type())[0] = scalar.unbox(d.Type(), source) orelse {
                        pyz.decref(result);
                        return null;
                    },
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
                    return fromFlat(t, flat, requested, py.PyList_Size(flat), nested.shape[0..nested.rank]);
                }
            }
            return fromFlat(t, seq, requested, n, &.{n});
        }

        fn fromFlat(t: Type, seq: Object, requested: ?DType, n: Count, shape: []const isize) Object {
            const dtype = requested orelse (inferSequence(seq, n) orelse return null);
            const iter = py.PyObject_GetIter(seq);
            if (iter == null) return null;
            defer pyz.decref(iter);
            const result = T.allocateShape(t, shape, dtype);
            if (result == null) return null;
            const ok = switch (dtype) {
                inline else => |d| fill(d.Type(), result, iter),
            };
            if (!ok or (seq.*.ob_type == &py.PyList_Type and py.PyObject_Size(seq) != n)) {
                pyz.decref(result);
                if (!ok) return null;
                return pyz.fail(py.PyExc_RuntimeError, "input changed size during conversion");
            }
            return result;
        }

        pub const methods = [_]py.PyMethodDef{
            .{ .ml_name = "from_dlpack", .ml_meth = fromDLPack, .ml_flags = py.METH_CLASS | py.METH_O, .ml_doc = "Consume a CPU or CUDA DLPack object or capsule." },
            pyz.noArgs("__dlpack_device__", dlpackDevice, "Return the DLPack device."),
            pyz.keywords("__dlpack__", toDLPack, 0, "Share CPU or CUDA storage, or request a snapshot with copy=True."),
            pyz.keywords("from_buffer", fromBuffer, py.METH_CLASS, "Borrow a contiguous buffer, optionally interpreting raw bytes as dtype with count and byte offset."),
            .{
                .ml_name = "from_bf16_bits",
                .ml_meth = fromBf16Bits,
                .ml_flags = py.METH_CLASS | py.METH_O,
                .ml_doc = "Interpret native uint16 storage as bfloat16 without copying.",
            },
            pyz.unaryMethod("astype", astype, "Copy to the requested numeric dtype."),
        };
    };
}
