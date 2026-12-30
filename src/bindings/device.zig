//! CPython device names, copies and explicit storage transfers. Device
//! access uses the opaque handle owned by the root storage.
const std = @import("std");
const py = @import("py");
const pyz = @import("../python.zig");
const core = @import("arvon");
const failure = @import("dispatch.zig").failure;
const Object = pyz.Object;
const Type = [*c]py.PyTypeObject;
const Host = core.CpuView;
const Location = core.DeviceLocation;
const Buffer = core.device.Buffer;
const Layout = core.Layout;

pub fn Api(comptime T: type) type {
    return struct {
        pub fn parse(obj: Object) ?Location {
            if (py.PyType_IsSubtype(obj.*.ob_type, &py.PyUnicode_Type) == 0) {
                _ = pyz.fail(py.PyExc_TypeError, "expected a device string");
                return null;
            }
            var n: pyz.Count = 0;
            const s = py.PyUnicode_AsUTF8AndSize(obj, &n);
            if (s == null) return null;
            return Location.parse(s[0..@intCast(n)]) orelse {
                _ = pyz.fail(py.PyExc_ValueError, "device must be 'cpu', 'cuda[:index]' or 'metal[:index]'");
                return null;
            };
        }

        pub fn get(obj: Object, _: ?*anyopaque) callconv(.c) Object {
            return switch (T.location(obj)) {
                .cpu => py.PyUnicode_FromString("cpu"),
                .cuda => |id| py.PyUnicode_FromFormat("cuda:%u", id),
                .metal => |id| py.PyUnicode_FromFormat("metal:%u", id),
            };
        }

        /// Device-to-device assignment uses a snapshot because two imported
        /// buffers can alias even if the two Python owners are unrelated.
        pub fn assign(comptime op: core.dispatch.Operator, obj: Object, out: *const Layout, src: Buffer, input: *const Layout) !void {
            const dst = try T.header(obj).resource();
            const dev = core.Device{ .location = dst.location };
            if (src.location != .cpu and !src.location.eql(dst.location)) return error.DeviceMismatch;
            var axes: Layout.Spill = undefined;
            const expanded = input.broadcastTo(out.dims(), &axes) orelse return error.IncompatibleShape;
            if (dst.location == .metal and src.location == .cpu) return dev.copy(dst, out, src, &expanded);

            // Snapshot before broadcasting so a fill uploads just one element.
            var tmp: ?core.Storage = null;
            defer if (tmp) |*storage| storage.deinit(core.memory.allocator);
            var spill: Layout.Spill = undefined;
            var dense: Layout = undefined;
            var layout = input;
            var buffer = src;
            if (src.location == .cpu or dst.overlaps(out, src, input)) {
                tmp = try dev.allocate(input.nbytes());
                buffer = tmp.?.buffer().?;
                dense = Layout.dense(input.dtype, input.dims(), &spill);
                try dev.copy(buffer, &dense, src, input);
                layout = &dense;
            }
            if (dst.location == .metal) {
                const broadcast = layout.broadcastTo(out.dims(), &axes) orelse return error.IncompatibleShape;
                return dev.copy(dst, out, buffer, &broadcast);
            }
            var call = try core.dispatch.Call(op).init(out, layout, .{
                .mode = .inplace,
                .lhs = dst.location,
                .rhs = dst.location,
                .dst = dst.location,
            });
            defer call.deinit();
            try call.executeResident(try call.select(out), out, dst, buffer, dst);
        }

        pub fn copyHost(t: Type, view: Host, shape: []const isize) Object {
            const result = T.allocateShape(t, shape, view.layout.dtype);
            if (result == null) return null;
            const dest = T.header(result).storage.backing.cpu.owned;
            std.debug.assert(view.nbytes() == dest.len);
            if (view.isContiguous()) {
                @memcpy(dest, view.first()[0..dest.len]);
            } else {
                const width = view.layout.dtype.width();
                for (0..view.len()) |i| @memcpy(dest[i * width ..][0..width], view.bytesAt(i)[0..width]);
            }
            return result;
        }

        pub fn copyTensor(obj: Object, _: Object) callconv(.c) Object {
            return T.recordCopy(obj, transfer(obj, T.location(obj), true));
        }

        fn transferData(dst: Object, src: Object) !void {
            const out = T.header(dst);
            const input = T.header(src);
            const source = try input.resource();
            const target = try out.resource();
            const dev = core.Device{ .location = if (target.location == .cpu) source.location else target.location };
            if (std.mem.eql(isize, input.layout.dims(), out.layout.dims()))
                return dev.copy(target, &out.layout, source, &input.layout);
            // For reshapes, pack along the source axes to retain 2D copy runs.
            var spill: Layout.Spill = undefined;
            const dense = Layout.dense(input.layout.dtype, input.layout.dims(), &spill);
            return dev.copy(target, &dense, source, &input.layout);
        }

        pub fn transfer(obj: Object, target: Location, force_copy: bool) Object {
            if (!force_copy and T.location(obj).eql(target)) return T.retain(obj);
            return copyTo(obj, target, T.header(obj).layout.dims());
        }

        /// Copy directly into the final shape, keeping exported metadata stable.
        /// Reshaping callers already checked the element count.
        pub fn copyTo(obj: Object, target: Location, shape: []const isize) Object {
            const h = T.header(obj);
            const from = T.location(obj);
            if (from == .cpu and target == .cpu) return copyHost(obj.*.ob_type, h.view(), shape);
            if (h.node != null) return pyz.fail(py.PyExc_RuntimeError, "detach() before transferring a tensor that requires gradients");
            if (from != .cpu and target != .cpu and !from.eql(target))
                return pyz.fail(py.PyExc_ValueError, "transfer through cpu() before switching accelerators");
            const result = T.allocateAt(obj.*.ob_type, shape, h.layout.dtype, target);
            if (result == null) return null;
            transferData(result, obj) catch |err| {
                pyz.decref(result);
                return failure(err);
            };
            return result;
        }

        pub fn readItem(obj: Object, layout: *const Layout, index: usize, out: []u8) !void {
            var scalar = Layout.dense(layout.dtype, &.{}, null);
            scalar.offset = layout.position(index);
            const local = Layout.dense(layout.dtype, &.{}, null);
            const dev = core.Device{ .location = T.location(obj) };
            const dst = try Buffer.host(.{ .data = out.ptr, .layout = &local, .writable = true });
            try dev.copy(dst, &local, try T.header(obj).resource(), &scalar);
        }

        fn to(obj: Object, args: Object, kwargs: Object) callconv(.c) Object {
            const names = pyz.keywordNames(&.{ "device", "copy" });
            var arg: Object = &py._Py_NoneStruct;
            var force: c_int = 0;
            if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "|O$p:to", &names, &arg, &force) == 0) return null;
            const target = if (arg == &py._Py_NoneStruct) T.location(obj) else parse(arg) orelse return null;
            if (target == .cpu and T.location(obj) == .cpu and force != 0) return copyTensor(obj, null);
            return transfer(obj, target, force != 0);
        }

        fn cpu(obj: Object, _: Object) callconv(.c) Object {
            return transfer(obj, .cpu, false);
        }

        fn accelerator(comptime kind: std.meta.Tag(Location)) py.PyCFunctionWithKeywords {
            return struct {
                fn run(obj: Object, args: Object, kwargs: Object) callconv(.c) Object {
                    const names = pyz.keywordNames(&.{"index"});
                    var index: c_int = 0;
                    if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "|i", &names, &index) == 0) return null;
                    if (index < 0) return pyz.fail(py.PyExc_ValueError, "device index must be nonnegative");
                    return transfer(obj, @unionInit(Location, @tagName(kind), @intCast(index)), false);
                }
            }.run;
        }

        pub const methods = [_]py.PyMethodDef{
            pyz.noArgs("copy", copyTensor, "Return an independent contiguous Tensor."),
            pyz.keywords("to", to, 0, "to(device=None, *, copy=False) returns self on the same device unless copy=True."),
            pyz.noArgs("cpu", cpu, "Transfer to CPU memory."),
            pyz.keywords("cuda", accelerator(.cuda), 0, "Transfer to CUDA memory on the selected device."),
            pyz.keywords("metal", accelerator(.metal), 0, "Transfer to a Metal buffer on the selected device."),
        };
    };
}
