//! CPython device names, copies and explicit storage transfers. Device
//! access uses the opaque handle owned by the root storage.
const std = @import("std");
const py = @import("py");
const pyz = @import("../python.zig");
const core = @import("arvon");
const failure = @import("dispatch.zig").failure;
const Object = pyz.Object;
const Location = core.DeviceLocation;
const Buffer = core.device.Buffer;
const Layout = core.Layout;
const Storage = @import("../storage.zig").Storage;
const scalars = @import("../scalar.zig");

pub fn Api(comptime T: type) type {
    return struct {
        pub fn parse(obj: Object) ?Location {
            if (!pyz.typeCheck(obj, &py.PyUnicode_Type)) {
                _ = pyz.fail(py.PyExc_TypeError, "expected a device string");
                return null;
            }
            var n: pyz.Count = 0;
            const s = py.PyUnicode_AsUTF8AndSize(obj, &n);
            if (s == null) return null;
            if (std.mem.eql(u8, s[0..@intCast(n)], "cuda")) return .{ .cuda = core.cuda.currentDevice() };
            return Location.parse(s[0..@intCast(n)]) orelse {
                _ = pyz.fail(py.PyExc_ValueError, "device must be 'cpu', 'cuda[:index]' or 'metal[:index]'");
                return null;
            };
        }

        pub fn get(obj: Object, _: ?*anyopaque) callconv(.c) Object {
            return switch (T.location(obj)) {
                .cpu => py.PyUnicode_FromString("cpu"),
                inline else => |id, kind| py.PyUnicode_FromFormat(@tagName(kind) ++ ":%u", id),
            };
        }

        /// Device-to-device assignment uses a snapshot because two imported
        /// buffers can alias even if the two Python owners are unrelated.
        pub fn assign(comptime op: core.dispatch.Operator, obj: Object, out: *const Layout, src: Buffer, input: *const Layout) !void {
            if (core.cuda.isCapturing()) return error.InvalidOperation;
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
            const dest = core.dispatch.Operand{ .layout = out, .buffer = dst };
            const source = core.dispatch.Operand{ .layout = layout, .buffer = buffer };
            var call = try core.dispatch.plan(op, .{ dest, source }, .inplace, .{});
            defer call.deinit();
            try call.run(null);
        }

        fn copyHost(obj: Object, shape: []const isize) Object {
            const h = T.header(obj);
            const result = T.allocateShape(obj.*.ob_type, shape, h.layout.dtype);
            if (result == null) return null;
            const guard = T.Access.begin(&.{h.storage});
            defer guard.end();
            core.mutation.copy(T.header(result).view(), h.view());
            return result;
        }

        pub fn copyTensor(obj: Object, _: Object) callconv(.c) Object {
            return transfer(obj, T.location(obj), true);
        }

        pub fn transferData(dst: Object, src: Object, non_blocking: bool) !void {
            const out = T.header(dst);
            const input = T.header(src);
            const upload = if (non_blocking and T.location(dst) == .cuda) input.storage.pinned() else null;
            const guard = T.Access.transfer(&.{ out.storage, input.storage }, upload);
            defer guard.end();
            if (!out.writable()) return error.ReadOnly;
            // CPU access waits for all pending DMA. A following upload only
            // needs a stream dependency and can borrow the raw allocation.
            const source = if (upload) |host| Buffer{
                .location = .cpu,
                .handle = host.host.bytes.ptr,
                .size = host.host.bytes.len,
                .writable = input.writable(),
            } else try input.resource();
            const target = try out.resource();
            const dev = core.Device{ .location = if (target.location == .cpu) source.location else target.location };
            const pinned = if (!non_blocking) null else upload orelse out.storage.pinned();
            if (std.mem.eql(isize, input.layout.dims(), out.layout.dims()))
                return dev.copyPinned(target, &out.layout, source, &input.layout, pinned);
            // For reshapes, pack along the source axes to retain 2D copy runs.
            var spill: Layout.Spill = undefined;
            const dense = Layout.dense(input.layout.dtype, input.layout.dims(), &spill);
            return dev.copyPinned(target, &dense, source, &input.layout, pinned);
        }

        pub fn transfer(obj: Object, target: Location, force_copy: bool) Object {
            if (!force_copy and T.location(obj).eql(target)) return T.retain(obj);
            return copyTo(obj, target, T.header(obj).layout.dims());
        }

        /// Copy directly into the final shape, keeping exported metadata stable.
        /// Reshaping callers already checked the element count.
        pub fn copyTo(obj: Object, target: Location, shape: []const isize) Object {
            return copyToOptions(obj, target, shape, false);
        }

        fn allocatePinned(obj: Object, shape: []const isize) Object {
            var spill: Layout.Spill = undefined;
            const layout = Layout.dense(T.header(obj).layout.dtype, shape, &spill);
            const storage = Storage.allocatePinned(layout.nbytes()) catch |err| return failure(err);
            return T.wrap(obj.*.ob_type, storage, layout);
        }

        fn copyToOptions(obj: Object, target: Location, shape: []const isize, non_blocking: bool) Object {
            const h = T.header(obj);
            const from = T.location(obj);
            if ((from == .cuda or target == .cuda) and core.cuda.isCapturing()) return pyz.fail(py.PyExc_RuntimeError, "CUDA transfers cannot run during graph capture");
            if (from == .cpu and target == .cpu) return copyHost(obj, shape);
            if (from != .cpu and target != .cpu and !from.eql(target) and !(from == .cuda and target == .cuda))
                return pyz.fail(py.PyExc_ValueError, "transfer through cpu() before switching accelerators");
            if (from == .cuda and target == .cuda and !from.eql(target)) {
                const accessible = core.device.transfer.canAccessPeer(target.cuda, from.cuda) catch |err| return failure(err);
                if (!accessible) return pyz.fail(py.PyExc_ValueError, "CUDA peer access unavailable; transfer through cpu() explicitly");
            }
            const result = if (target == .cpu and from == .cuda and non_blocking)
                allocatePinned(obj, shape)
            else
                T.allocateAt(obj.*.ob_type, shape, h.layout.dtype, target);
            if (result == null) return null;
            transferData(result, obj, non_blocking) catch |err| {
                pyz.decref(result);
                return failure(err);
            };
            return result;
        }

        pub fn readItem(obj: Object, layout: *const Layout, index: usize, out: []u8) !void {
            var scalar = Layout.dense(layout.dtype, &.{}, null);
            scalar.offset = layout.position(index);
            const local = Layout.dense(layout.dtype, &.{}, null);
            const dev = core.Device{ .location = T.header(obj).storage.backing.location() };
            const dst = try Buffer.host(.{ .data = out.ptr, .layout = &local, .writable = true });
            try dev.copy(dst, &local, try T.header(obj).resource(), &scalar);
        }

        fn move(obj: Object, target: Location, force: bool, non_blocking: bool) Object {
            if (!force and T.location(obj).eql(target)) return T.retain(obj);
            return copyToOptions(obj, target, T.header(obj).layout.dims(), non_blocking);
        }

        fn to(obj: Object, args: Object, kwargs: Object) callconv(.c) Object {
            const names = pyz.keywordNames(&.{ "device", "copy", "dtype", "non_blocking" });
            const none = &py._Py_NoneStruct;
            var arg: Object = none;
            var dtype: Object = none;
            var force: c_int = 0;
            var asynchronous: c_int = 0;
            if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "|O$pOp:to", &names, &arg, &force, &dtype, &asynchronous) == 0) return null;
            const target = if (arg == none) T.location(obj) else parse(arg) orelse return null;
            if (dtype == none or (scalars.dtype(dtype) orelse return null) == T.header(obj).layout.dtype)
                return move(obj, target, force != 0, asynchronous != 0);
            if (target == .cpu and T.location(obj) != .cpu) {
                const host = move(obj, target, false, false);
                if (host == null) return null;
                defer pyz.decref(host);
                return T.Constructor.astype(host, dtype);
            }
            const converted = T.Constructor.astype(obj, dtype);
            if (converted == null) return null;
            defer pyz.decref(converted);
            return move(converted, target, false, asynchronous != 0);
        }

        fn cpu(obj: Object, args: Object, kwargs: Object) callconv(.c) Object {
            const names = pyz.keywordNames(&.{"non_blocking"});
            var asynchronous: c_int = 0;
            if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "|$p:cpu", &names, &asynchronous) == 0) return null;
            return move(obj, .cpu, false, asynchronous != 0);
        }

        fn accelerator(comptime kind: core.dispatch.Backend) py.PyCFunctionWithKeywords {
            return struct {
                fn run(obj: Object, args: Object, kwargs: Object) callconv(.c) Object {
                    const names = pyz.keywordNames(&.{ "index", "non_blocking" });
                    var arg: Object = &py._Py_NoneStruct;
                    var asynchronous: c_int = 0;
                    if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "|O$p", &names, &arg, &asynchronous) == 0) return null;
                    const index: c_long = if (arg != &py._Py_NoneStruct) py.PyLong_AsLong(arg) else if (kind == .cuda) core.cuda.currentDevice() else 0;
                    if (py.PyErr_Occurred() != null) return null;
                    if (index < 0 or index > std.math.maxInt(c_int)) return pyz.fail(py.PyExc_ValueError, "invalid device index");
                    return move(obj, @unionInit(Location, @tagName(kind), @intCast(index)), false, asynchronous != 0);
                }
            }.run;
        }

        fn isPinned(obj: Object, _: Object) callconv(.c) Object {
            return py.PyBool_FromLong(@intFromBool(T.header(obj).storage.pinned() != null));
        }

        fn pinMemory(obj: Object, _: Object) callconv(.c) Object {
            if (T.location(obj) != .cpu) return pyz.fail(py.PyExc_ValueError, "only CPU tensors can be pinned");
            const h = T.header(obj);
            if (h.storage.pinned() != null) return T.retain(obj);
            const pinned = allocatePinned(obj, h.layout.dims());
            if (pinned == null) return null;
            const guard = T.Access.begin(&.{h.storage});
            defer guard.end();
            core.mutation.copy(T.header(pinned).view(), h.view());
            return pinned;
        }

        fn recordStream(obj: Object, arg: Object) callconv(.c) Object {
            if (core.cuda.isCapturing()) return pyz.fail(py.PyExc_RuntimeError, "cannot record a stream during graph capture");
            const buffer = T.buffer(obj) orelse return pyz.fail(py.PyExc_ValueError, "expected a CUDA tensor");
            if (buffer.location != .cuda) return pyz.fail(py.PyExc_ValueError, "expected a CUDA tensor");
            const capsule = py.PyObject_GetAttrString(arg, "_handle");
            if (capsule == null) return null;
            defer pyz.decref(capsule);
            const stream = @import("cuda_control.zig").getStream(capsule) orelse return null;
            const scope = core.cuda.Scope.enter(buffer.location.cuda) catch |err| return failure(err);
            defer scope.exit();
            const guard = T.Access.begin(&.{T.header(obj).storage});
            const status = if (buffer.cuda_fence == null) stream.synchronize() else buffer.recordStream(stream.*);
            guard.end();
            status catch |err| return failure(err);
            return py.Py_NewRef(&py._Py_NoneStruct);
        }

        pub const methods = [_]py.PyMethodDef{
            pyz.noArgs("copy", copyTensor, "Return an independent contiguous Tensor."),
            pyz.keywords("to", to, 0, "to(device=None, *, copy=False, dtype=None, non_blocking=False) returns self on the same device unless copy=True."),
            pyz.keywords("cpu", cpu, 0, "Transfer to CPU memory."),
            pyz.noArgs("pin_memory", pinMemory, "Return this CPU tensor in page-locked CUDA host storage."),
            pyz.noArgs("is_pinned", isPinned, "Return whether the CPU storage is page-locked."),
            pyz.unaryMethod("record_stream", recordStream, "Keep this allocation alive through work submitted to a CUDA stream."),
            pyz.keywords("cuda", accelerator(.cuda), 0, "Transfer to CUDA memory on the selected device."),
            pyz.keywords("metal", accelerator(.metal), 0, "Transfer to a Metal buffer on the selected device."),
        };
    };
}
