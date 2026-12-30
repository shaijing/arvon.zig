//! Write permissions, indexed assignment and in-place storage operations.
const py = @import("py");
const pyz = @import("../python.zig");
const core = @import("arvon");
const nd = @import("../dimensions.zig");
const binding = @import("dispatch.zig");
const scalar = @import("../scalar.zig");
const Object = pyz.Object;
const Layout = core.Layout;
const Host = core.CpuView;

pub fn Api(comptime T: type) type {
    return struct {
        fn readonly(obj: Object, _: Object) callconv(.c) Object {
            const result = T.share(obj, T.header(obj).layout);
            if (result != null) T.header(result).makeReadOnly();
            return result;
        }

        pub fn getWritable(obj: Object, _: ?*anyopaque) callconv(.c) Object {
            return py.PyBool_FromLong(@intFromBool(T.header(obj).writable));
        }

        pub fn setWritable(obj: Object, value: Object, _: ?*anyopaque) callconv(.c) c_int {
            if (value == null or value.*.ob_type != &py.PyBool_Type) {
                py.PyErr_SetString(py.PyExc_TypeError, "writable must be a bool");
                return -1;
            }
            const h = T.header(obj);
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
            return T.retain(&py._Py_NoneStruct);
        }

        pub fn checkWritable(obj: Object) bool {
            if (T.header(obj).writable) return true;
            py.PyErr_SetString(py.PyExc_ValueError, "Tensor is read-only");
            return false;
        }

        fn write(obj: Object, comptime op: core.dispatch.Operator, layout: Layout, src: Host) bool {
            if (!checkWritable(obj)) return false;
            if (T.location(obj) != .cpu) {
                const source = core.device.Buffer.host(src) catch |err| return failedWrite(err);
                return writeDevice(op, obj, &layout, source, src.layout);
            }
            const dst = T.header(obj).borrow(&layout);
            const dest = core.dispatch.Operand.host(dst) catch |err| return failedWrite(err);
            const source = core.dispatch.Operand.host(src) catch |err| return failedWrite(err);
            var call = core.dispatch.plan(op, .{ dest, source }, dest, .{ .mode = .inplace }) catch |err| return failedWrite(err);
            defer call.deinit();
            call.run(null) catch |err| return failedWrite(err);
            return true;
        }

        fn failedWrite(err: anyerror) bool {
            _ = binding.failure(err);
            return false;
        }

        fn fillScalar(obj: Object, dst: Layout, value: Object) bool {
            var bytes: [16]u8 = undefined;
            const scalar_layout = Layout.dense(dst.dtype, &.{}, null);
            const src = binding.scalarView(&bytes, &scalar_layout, value) orelse return false;
            return write(obj, .fill, dst, src);
        }

        fn writeDevice(comptime op: core.dispatch.Operator, obj: Object, dst: *const Layout, src_buf: core.device.Buffer, src: *const Layout) bool {
            if (!checkWritable(obj)) return false;
            T.Devices.assign(op, obj, dst, src_buf, src) catch |err| return failedWrite(err);
            return true;
        }

        pub fn assign(obj: Object, dst: Layout, value: Object, single: bool) bool {
            if (!checkWritable(obj)) return false;
            const tensor = T.isTensor(value);
            if (!tensor) {
                if (py.PySequence_Check(value) == 0 and scalar.infer(value) != null) return fillScalar(obj, dst, value);
                if (single) {
                    py.PyErr_SetString(py.PyExc_TypeError, "expected a scalar for element assignment");
                    return false;
                }
            }
            const source = if (tensor) value else T.Constructor.fromSource(obj.*.ob_type, value, dst.dtype);
            if (source == null) return false;
            defer if (!tensor) pyz.decref(source);
            const h = T.header(source);
            var layout = h.layout;
            var spill: Layout.Spill = undefined;
            while (layout.shape.rank > dst.shape.rank and layout.dims()[0] == 1) layout = layout.select(0, 0, &spill);
            if (T.buffer(source)) |resident| {
                if (!T.location(obj).eql(resident.location) or layout.dtype != dst.dtype) {
                    _ = pyz.fail(py.PyExc_ValueError, "device copy requires matching devices and dtypes");
                    return false;
                }
                return writeDevice(.copy, obj, &dst, resident, &layout);
            }
            const src = h.borrow(&layout);
            if (layout.dtype == dst.dtype) return write(obj, .copy, dst, src);
            const tmp = T.convert(obj.*.ob_type, src, dst.dtype);
            if (tmp == null) return false;
            defer pyz.decref(tmp);
            return write(obj, .copy, dst, T.header(tmp).view());
        }

        pub fn setItem(obj: Object, key: Object, value: Object) callconv(.c) c_int {
            if (value == null) {
                py.PyErr_SetString(py.PyExc_TypeError, "cannot delete elements of a fixed-size Tensor");
                return -1;
            }
            var spill: Layout.Spill = undefined;
            const dst = nd.selected(T.header(obj).layout, key, &spill) orelse return -1;
            return if (assign(obj, dst, value, dst.shape.rank == 0)) 0 else -1;
        }

        fn fillInPlace(obj: Object, value: Object) callconv(.c) Object {
            if (!checkWritable(obj) or !fillScalar(obj, T.header(obj).layout, value)) return null;
            return T.retain(obj);
        }

        pub fn zeroInPlace(obj: Object, _: Object) callconv(.c) Object {
            if (!checkWritable(obj)) return null;
            const dst = T.header(obj).layout;
            const zero: [16]u8 = @splat(0);
            if (!write(obj, .fill, dst, .{ .data = &zero, .layout = &Layout.dense(dst.dtype, &.{}, null) })) return null;
            return T.retain(obj);
        }

        pub fn copyInPlace(obj: Object, value: Object) callconv(.c) Object {
            if (!assign(obj, T.header(obj).layout, value, false)) return null;
            return T.retain(obj);
        }

        fn copyWithOptions(obj: Object, args: Object, kwargs: Object) callconv(.c) Object {
            if (core.cuda.isCapturing()) return pyz.fail(py.PyExc_RuntimeError, "copy_ cannot run during graph capture");
            const names = pyz.keywordNames(&.{ "src", "non_blocking" });
            var value: Object = null;
            var asynchronous: c_int = 0;
            if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "O|$p:copy_", &names, &value, &asynchronous) == 0) return null;
            if (T.isTensor(value) and !T.location(obj).eql(T.location(value)) and
                (T.location(obj) == .cuda or T.location(value) == .cuda))
            {
                if (!checkWritable(obj)) return null;
                const dst = T.header(obj);
                const src = T.header(value);
                const std = @import("std");
                if (dst.layout.dtype == src.layout.dtype and std.mem.eql(isize, dst.layout.dims(), src.layout.dims())) {
                    // An existing CPU destination may already have exported
                    // a writable Python buffer. Complete downloads to it.
                    T.Devices.transferData(obj, value, asynchronous != 0 and T.location(obj) != .cpu) catch |err| return binding.failure(err);
                    return T.retain(obj);
                }
            }
            return copyInPlace(obj, value);
        }

        pub const methods = [_]py.PyMethodDef{
            pyz.noArgs("readonly", readonly, "Create a shared read-only view."),
            pyz.keywords("setflags", setFlags, 0, "Change write permission on this view."),
            pyz.unaryMethod("fill_", fillInPlace, "Fill with a scalar and return self."),
            pyz.noArgs("zero_", zeroInPlace, "Set every element to zero and return self."),
            pyz.keywords("copy_", copyWithOptions, 0, "Copy values into this tensor and return self."),
        };
    };
}
