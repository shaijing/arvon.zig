//! Tensor metadata, complex components and Python representations.
const py = @import("py");
const pyz = @import("../python.zig");
const core = @import("arvon");
const nd = @import("../dimensions.zig");
const binding = @import("dispatch.zig");
const Object = pyz.Object;
const Host = core.CpuView;

pub fn Api(comptime T: type) type {
    return struct {
        fn isContiguous(obj: Object, _: Object) callconv(.c) Object {
            return py.PyBool_FromLong(@intFromBool(T.header(obj).layout.isContiguous()));
        }

        fn numel(obj: Object, _: Object) callconv(.c) Object {
            return py.PyLong_FromSize_t(T.header(obj).layout.len());
        }

        fn dimCount(obj: Object, _: Object) callconv(.c) Object {
            return py.PyLong_FromSize_t(T.header(obj).layout.shape.rank);
        }

        fn inspectAxes(comptime strides: bool) py.PyCFunctionWithKeywords {
            return struct {
                fn run(obj: Object, args: Object, kwargs: Object) callconv(.c) Object {
                    const v = T.header(obj).layout;
                    var arg: Object = &py._Py_NoneStruct;
                    const names = pyz.keywordNames(&.{"dim"});
                    if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "|O", &names, &arg) == 0) return null;
                    var values: core.Shape.Axes = undefined;
                    if (strides) {
                        const width: isize = @intCast(v.dtype.width());
                        for (v.steps(), 0..) |s, i| {
                            if (@rem(s, width) != 0) return pyz.fail(py.PyExc_ValueError, "byte stride is not a whole number of elements");
                            values[i] = @divExact(s, width);
                        }
                    }
                    const items = if (strides) values[0..v.shape.rank] else v.dims();
                    if (arg == &py._Py_NoneStruct) return nd.tuple(items);
                    const axis = nd.axis(nd.integer(arg) orelse return null, items.len) orelse return null;
                    return py.PyLong_FromSsize_t(items[axis]);
                }
            }.run;
        }

        pub fn repr(obj: Object) callconv(.c) Object {
            const dtype = T.header(obj).layout.dtype;
            const size = T.header(obj).layout.len();
            if (T.location(obj) != .cpu) {
                const device = T.Devices.get(obj, null);
                if (device == null) return null;
                defer pyz.decref(device);
                return py.PyUnicode_FromFormat("arvon.Tensor(<%zu %s values>, device=%R)", size, dtype.name().ptr, device);
            }
            if (size > 16 or (size == 0 and T.header(obj).layout.shape.rank > 1)) return py.PyUnicode_FromFormat("arvon.Tensor(<%zu %s values>)", size, dtype.name().ptr);
            const items = toList(obj, null);
            if (items == null) return null;
            defer pyz.decref(items);
            if (dtype == .int64) return py.PyUnicode_FromFormat("arvon.Tensor(%R)", items);
            return py.PyUnicode_FromFormat("arvon.Tensor(%R, dtype='%s')", items, dtype.name().ptr);
        }

        fn component(obj: Object, imaginary: bool) Object {
            var view = T.header(obj).layout;
            if (!view.dtype.isComplex()) {
                if (!imaginary) return T.retain(obj);
                const zeros = T.allocateAt(obj.*.ob_type, view.dims(), view.dtype, T.location(obj));
                if (zeros != null) {
                    if (T.location(obj) == .cpu) {
                        @memset(T.header(zeros).storage.backing.cpu.owned, 0);
                    } else {
                        const filled = T.Mutation.zeroInPlace(zeros, null);
                        if (filled == null) {
                            pyz.decref(zeros);
                            return null;
                        }
                        pyz.decref(filled);
                    }
                    T.header(zeros).makeReadOnly();
                }
                return zeros;
            }
            view.dtype = if (view.dtype == .complex64) .float32 else .float64;
            if (imaginary and view.len() != 0) view.offset += @intCast(view.dtype.width());
            return T.share(obj, view);
        }

        fn setComponent(comptime imaginary: bool) py.setter {
            return struct {
                fn set(obj: Object, value: Object, _: ?*anyopaque) callconv(.c) c_int {
                    if (value == null or (imaginary and !T.header(obj).layout.dtype.isComplex())) {
                        py.PyErr_SetString(py.PyExc_TypeError, "cannot assign this tensor component");
                        return -1;
                    }
                    const target = component(obj, imaginary);
                    if (target == null) return -1;
                    defer pyz.decref(target);
                    return if (T.Mutation.assign(target, T.header(target).layout, value, false)) 0 else -1;
                }
            }.set;
        }

        fn conjugate(obj: Object, _: Object) callconv(.c) Object {
            if (!T.header(obj).layout.dtype.isComplex()) return T.copyTensor(obj, null);
            if (T.location(obj) != .cpu) return binding.failure(error.UnsupportedBackend);
            const view = T.header(obj).view();
            const result = T.allocateShape(obj.*.ob_type, view.dims(), view.layout.dtype);
            if (result == null) return null;
            const guard = T.Access.begin(&.{T.header(obj).storage});
            defer guard.end();
            switch (view.layout.dtype) {
                inline .complex64, .complex128 => |d| {
                    for (T.output(result, d.Type()), 0..) |*dest, i| {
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
                    const h = T.header(obj);
                    return switch (field) {
                        .T => T.Indexing.reversedAxes(obj),
                        .real => component(obj, false),
                        .imag => component(obj, true),
                        .shape => nd.tuple(h.layout.dims()),
                        .strides => nd.tuple(h.layout.steps()),
                        .offset => pyz.integer(h.layout.offset),
                        .base => blk: {
                            const base = if (h.owner != null) h.owner else h.storage.exporter();
                            break :blk T.retain(if (base != null) base else &py._Py_NoneStruct);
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

        pub const fields = [_]py.PyGetSetDef{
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
        };

        fn toList(obj: Object, _: Object) callconv(.c) Object {
            // Build Python lists outside the storage lock. Allocations can
            // trigger GC and arbitrary finalizers that access the same tensor.
            if (T.location(obj) == .cpu) {
                const h = T.header(obj);
                if (!pyz.free_threaded) {
                    if (h.storage.access_root.pinned()) |host| host.finish();
                    return nestedList(h.view());
                }
                // Scratch bytes are not a Tensor allocation and must not
                // affect the storage cache or its user-visible counters.
                const allocator = core.memory.allocator;
                const bytes = allocator.alloc(u8, h.layout.nbytes()) catch return py.PyErr_NoMemory();
                defer allocator.free(bytes);
                var spill: core.Layout.Spill = undefined;
                const layout = core.Layout.dense(h.layout.dtype, h.layout.dims(), &spill);
                const snapshot = Host{ .layout = &layout, .data = bytes.ptr, .writable = true };
                const guard = T.Access.begin(&.{h.storage});
                core.mutation.copy(snapshot, h.view());
                guard.end();
                return nestedList(snapshot);
            }
            const host = T.Devices.transfer(obj, .cpu, false);
            if (host == null) return null;
            defer pyz.decref(host);
            return nestedList(T.header(host).view());
        }

        fn nestedList(view: Host) Object {
            if (view.layout.shape.rank == 0) return T.Indexing.boxAt(view, 0);
            const rows = view.dims()[0];
            const result = py.PyList_New(rows);
            if (result == null) return null;
            var spill: core.Layout.Spill = undefined;
            for (0..@intCast(rows)) |i| {
                const value = if (view.layout.shape.rank == 1)
                    T.Indexing.boxAt(view, i)
                else
                    nestedList(view.withLayout(&view.layout.select(0, @intCast(i), &spill)));
                if (value == null or py.PyList_SetItem(result, @intCast(i), value) != 0) {
                    pyz.decref(result);
                    return null;
                }
            }
            return result;
        }

        pub const methods = [_]py.PyMethodDef{
            pyz.keywords("size", inspectAxes(false), 0, "Shape or size of a dimension."),
            pyz.keywords("stride", inspectAxes(true), 0, "Strides in elements."),
            pyz.noArgs("numel", numel, "Total number of elements."),
            pyz.noArgs("dim", dimCount, "Number of dimensions."),
            pyz.noArgs("is_contiguous", isContiguous, "Whether the layout is C-contiguous."),
            pyz.noArgs("conj", conjugate, "Return the elementwise complex conjugate."),
            pyz.noArgs("conjugate", conjugate, "Return the elementwise complex conjugate."),
            pyz.noArgs("tolist", toList, "Copy the elements to a Python list."),
        };
    };
}
