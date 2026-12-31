//! Basic indexing and axis operations on tensor layouts.
const py = @import("py");
const pyz = @import("../python.zig");
const nd = @import("../dimensions.zig");
const core = @import("arvon");
const DType = core.DType;
const binding = @import("dispatch.zig");
const scalar = @import("../scalar.zig");
const Object = pyz.Object;
const Count = pyz.Count;
const Layout = core.Layout;
const Host = core.CpuView;

pub fn Api(comptime T: type) type {
    return struct {
        pub fn length(obj: Object) callconv(.c) Count {
            const view = T.header(obj).layout;
            if (view.shape.rank == 0) {
                py.PyErr_SetString(py.PyExc_TypeError, "len() of a scalar tensor");
                return -1;
            }
            return view.dims()[0];
        }

        pub fn reinterpret(obj: Object, dtype: DType) Object {
            return ViewOp.eager(obj).reinterpret(dtype);
        }

        const views = @import("view.zig");
        const ViewOp = views.Api(T);
        pub const traced = ViewOp.traced;

        /// Allocate the destination once. The batch interpreter fills every
        /// slice before publishing the result, including on a non-CPU device.
        pub fn batchEmpty(_: Object, args: Object) callconv(.c) Object {
            var sample: Object = null;
            var axis: isize = 0;
            var size: isize = 0;
            if (py.PyArg_ParseTuple(args, "Onn:_batch_empty", &sample, &axis, &size) == 0) return null;
            if (!T.isTensor(sample)) return pyz.fail(py.PyExc_TypeError, "expected Tensor chunk");
            const shape = T.header(sample).layout.dims();
            const i = nd.axis(axis, shape.len) orelse return null;
            var dims: core.Shape.Axes = undefined;
            @memcpy(dims[0..shape.len], shape);
            dims[i] = size;
            return T.allocateAt(sample.*.ob_type, dims[0..shape.len], T.header(sample).layout.dtype, T.location(sample));
        }

        fn method(comptime op: views.Kind, comptime doc: [:0]const u8) py.PyMethodDef {
            return pyz.keywords(@tagName(op), struct {
                fn run(obj: Object, args: Object, kwargs: Object) callconv(.c) Object {
                    return ViewOp.eager(obj).apply(op, args, kwargs);
                }
            }.run, 0, doc);
        }

        pub fn reversedAxes(obj: Object) Object {
            return ViewOp.eager(obj).apply(.reverse, null, null);
        }

        fn expandAs(obj: Object, other: Object) callconv(.c) Object {
            if (!T.isTensor(other)) return pyz.fail(py.PyExc_TypeError, "expand_as expects a Tensor");
            return ViewOp.eager(obj).broadcastView(T.header(other).layout.dims(), false);
        }

        fn contiguous(obj: Object, _: Object) callconv(.c) Object {
            return if (T.header(obj).layout.isContiguous()) T.retain(obj) else T.copyTensor(obj, null);
        }

        fn singleItem(obj: Object, _: Object) callconv(.c) Object {
            const v = T.header(obj).layout;
            if (v.len() != 1) return pyz.fail(py.PyExc_ValueError, "item() requires exactly one element");
            return readAt(obj, v, 0);
        }

        fn bf16Bits(obj: Object, _: Object) callconv(.c) Object {
            if (T.header(obj).layout.dtype != .bfloat16) return pyz.fail(py.PyExc_TypeError, "bf16_bits requires a bfloat16 Tensor");
            return reinterpret(obj, .uint16);
        }

        pub fn getItem(obj: Object, index: Count) callconv(.c) Object {
            if (index < 0 or index >= length(obj)) return pyz.fail(py.PyExc_IndexError, "Tensor index out of range");
            const view = T.header(obj).layout;
            var spill: Layout.Spill = undefined;
            if (view.shape.rank > 1) return T.share(obj, view.select(0, index, &spill));
            return readAt(obj, view, @intCast(index));
        }

        pub fn readAt(obj: Object, view: Layout, index: usize) Object {
            var bytes: [16]u8 = undefined;
            const out = bytes[0..view.dtype.width()];
            const h = T.header(obj);
            const guard = T.Access.begin(&.{h.storage});
            if (h.storage.backing == .cpu) {
                @memcpy(out, h.borrow(&view).bytesAt(index)[0..out.len]);
                guard.end();
            } else {
                const status = T.Devices.readItem(obj, &view, index, out);
                guard.end();
                status catch |err| return binding.failure(err);
            }
            return boxAt(.{ .data = out.ptr, .layout = &Layout.dense(view.dtype, &.{}, null) }, 0);
        }

        pub fn boxAt(view: Host, index: usize) Object {
            return switch (view.layout.dtype) {
                inline else => |d| scalar.box(view.read(d.Type(), index)),
            };
        }

        pub fn subscript(obj: Object, key: Object) callconv(.c) Object {
            return ViewOp.eager(obj).select(key);
        }

        pub const methods = [_]py.PyMethodDef{
            method(.reshape, "Reshape in logical order, copying only if necessary."),
            pyz.unaryMethod("expand_as", expandAs, "Expand to the shape of another Tensor."),
            method(.broadcast_to, "Return a read-only broadcast view with the requested shape."),
            method(.expand, "Broadcast singleton dimensions without copying."),
            method(.permute, "Reorder axes without copying."),
            method(.transpose, "Swap two dimensions."),
            method(.flatten, "Merge a range of dimensions."),
            method(.squeeze, "Remove singleton dimensions."),
            method(.unsqueeze, "Insert a singleton dimension."),
            pyz.noArgs("item", singleItem, "Return the sole element."),
            pyz.noArgs("contiguous", contiguous, "Return a C-contiguous tensor."),
            method(.view, "Reinterpret the same bytes as a new dtype."),
            pyz.noArgs("bf16_bits", bf16Bits, "View bfloat16 storage as raw uint16 bits without copying."),
        };
    };
}
