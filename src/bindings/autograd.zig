//! CPython leaf configuration, backward calls and gradient access.
const std = @import("std");
const py = @import("py");
const pyz = @import("../python.zig");
const core = @import("arvon");
const binding = @import("dispatch.zig");
const Object = pyz.Object;
const Layout = core.Layout;
const Host = core.CpuView;

pub fn Api(comptime T: type) type {
    return struct {
        pub fn getRequiresGrad(obj: Object, _: ?*anyopaque) callconv(.c) Object {
            return py.PyBool_FromLong(@intFromBool(T.header(obj).node != null));
        }

        fn requiresGrad(obj: Object, args: Object, kwargs: Object) callconv(.c) Object {
            const names = pyz.keywordNames(&.{"requires_grad"});
            var enabled: c_int = 1;
            if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "|p:requires_grad_", &names, &enabled) == 0) return null;
            const h = T.header(obj);
            if (enabled != 0 and T.location(obj) != .cpu) return pyz.fail(py.PyExc_RuntimeError, "resident device autograd is unavailable");
            if (enabled != 0 and h.node == null) h.node = core.GradNode.leaf(h.view()) catch |err| return binding.failure(err);
            if (enabled == 0) {
                if (h.node) |node| node.release();
                h.node = null;
            }
            return T.retain(obj);
        }

        pub fn getGrad(obj: Object, _: ?*anyopaque) callconv(.c) Object {
            const h = T.header(obj);
            const node = h.node orelse return T.retain(&py._Py_NoneStruct);
            _ = node.retain();
            defer node.release();
            const grad = node.grad orelse return T.retain(&py._Py_NoneStruct);
            var spill: Layout.Spill = undefined;
            const layout = Layout.dense(.float64, h.layout.dims(), &spill);
            const src = Host{ .layout = &layout, .data = std.mem.sliceAsBytes(grad).ptr };
            return T.convert(obj.*.ob_type, src, h.layout.dtype);
        }

        fn backward(obj: Object, args: Object, kwargs: Object) callconv(.c) Object {
            const names = pyz.keywordNames(&.{"seed"});
            var seed: Object = &py._Py_NoneStruct;
            if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "|O:backward", &names, &seed) == 0) return null;
            const node = T.header(obj).node orelse return pyz.fail(py.PyExc_RuntimeError, "tensor does not require gradients");
            const v: ?Host = if (seed == &py._Py_NoneStruct) null else T.cpuView(seed) orelse return pyz.fail(py.PyExc_TypeError, "seed must be a Tensor");
            node.backward(v) catch |err| return binding.failure(err);
            return T.retain(&py._Py_NoneStruct);
        }

        fn zeroGrad(obj: Object, _: Object) callconv(.c) Object {
            if (T.header(obj).node) |node| node.zeroGrad();
            return T.retain(&py._Py_NoneStruct);
        }

        fn detach(obj: Object, _: Object) callconv(.c) Object {
            return T.shareRaw(obj, T.header(obj).layout);
        }

        pub const methods = [_]py.PyMethodDef{
            pyz.keywords("requires_grad_", requiresGrad, 0, "Start or stop recording gradients."),
            pyz.keywords("backward", backward, 0, "Accumulate gradients with an optional Tensor seed."),
            pyz.noArgs("zero_grad", zeroGrad, "Clear the accumulated gradient."),
            pyz.noArgs("detach", detach, "Share storage without tracking gradients."),
        };
    };
}
