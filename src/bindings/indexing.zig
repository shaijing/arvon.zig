//! Basic indexing and axis operations on physical and logical layouts.
const py = @import("py");
const pyz = @import("../python.zig");
const core = @import("arvon");
const DType = core.DType;
const nd = @import("../dimensions.zig");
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
            var spill: Layout.Spill = undefined;
            const view = T.header(obj).layout.reinterpret(dtype, &spill) orelse
                return pyz.fail(py.PyExc_ValueError, "changing itemsize requires contiguous data and a whole number of elements");
            return T.share(obj, view);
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
            const src = T.header(obj).layout;
            if (!nd.infer(dims, src)) return pyz.fail(py.PyExc_ValueError, "invalid shape or element count");
            var spill: Layout.Spill = undefined;
            if (src.reshaped(dims, &spill)) |v| return T.share(obj, v);
            if (!allow_copy) return pyz.fail(py.PyExc_ValueError, "incompatible strides for view; use reshape()");
            return T.recordCopy(obj, T.Devices.copyTo(obj, T.location(obj), dims));
        }

        fn reshape(obj: Object, args: Object) callconv(.c) Object {
            var buf: core.Shape.Axes = undefined;
            return shapeChange(obj, nd.parse(args, &buf) orelse return null, true);
        }

        fn expand(obj: Object, args: Object) callconv(.c) Object {
            const v = T.header(obj).layout;
            var buf: core.Shape.Axes = undefined;
            const dims = nd.parse(args, &buf) orelse return null;
            for (dims, 0..) |*d, i| {
                if (d.* == -1 and i + v.shape.rank >= dims.len) d.* = v.dims()[i + v.shape.rank - dims.len];
            }
            return broadcastView(obj, dims, false);
        }

        fn expandAs(obj: Object, other: Object) callconv(.c) Object {
            if (!T.isTensor(other)) return pyz.fail(py.PyExc_TypeError, "expand_as expects a Tensor");
            return broadcastView(obj, T.header(other).layout.dims(), false);
        }

        fn broadcastTo(obj: Object, args: Object, kwargs: Object) callconv(.c) Object {
            const names = pyz.keywordNames(&.{"shape"});
            var shape: Object = null;
            if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "O:broadcast_to", &names, &shape) == 0) return null;
            var buf: core.Shape.Axes = undefined;
            const dims = nd.shapeArg(shape, &buf) orelse return null;
            return broadcastView(obj, dims, true);
        }

        fn broadcastView(obj: Object, dims: []const isize, readonly: bool) Object {
            const v = T.header(obj).layout;
            var spill: Layout.Spill = undefined;
            const result = v.broadcastTo(dims, &spill) orelse return pyz.fail(py.PyExc_ValueError, "invalid expansion shape");
            const expanded = if (T.header(obj).node == null) T.shareRaw(obj, result) else blk: {
                var axes: Layout.Spill = undefined;
                const logical = logicalView(v, &axes);
                break :blk T.trackedSlice(obj, result, logical.broadcastTo(dims, &axes).?);
            };
            // An expanded axis stays read-only even when another axis is empty.
            if (expanded != null and (readonly or result.hasBroadcastAxis())) T.header(expanded).makeReadOnly();
            return expanded;
        }

        fn transpose(obj: Object, args: Object, kwargs: Object) callconv(.c) Object {
            const src = &T.header(obj).layout;
            const names = pyz.keywordNames(&.{ "dim0", "dim1" });
            var a: isize = 0;
            var b: isize = 0;
            if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "nn:transpose", &names, &a, &b) == 0) return null;
            const i = nd.axis(a, src.shape.rank) orelse return null;
            const j = nd.axis(b, src.shape.rank) orelse return null;
            var spill: Layout.Spill = undefined;
            const result = src.transpose(i, j, &spill);
            if (T.header(obj).node == null) return T.shareRaw(obj, result);
            var axes: Layout.Spill = undefined;
            const logical = logicalView(src.*, &axes);
            return T.trackedSlice(obj, result, logical.transpose(i, j, &axes));
        }

        pub fn reversedAxes(obj: Object) Object {
            const src = &T.header(obj).layout;
            var spill: Layout.Spill = undefined;
            const result = src.reverseAxes(&spill);
            if (T.header(obj).node == null) return T.shareRaw(obj, result);
            var axes: Layout.Spill = undefined;
            const logical = logicalView(src.*, &axes);
            return T.trackedSlice(obj, result, logical.reverseAxes(&axes));
        }

        fn permute(obj: Object, args: Object) callconv(.c) Object {
            const src = &T.header(obj).layout;
            var axes: core.Shape.Axes = undefined;
            const order = nd.parse(args, &axes) orelse return null;
            if (order.len != src.shape.rank) return pyz.fail(py.PyExc_ValueError, "expected one index per dimension");
            var normalized: [core.Shape.max_rank]usize = undefined;
            for (order, 0..) |axis, i| normalized[i] = nd.axis(axis, order.len) orelse return null;
            const indices = normalized[0..order.len];
            var spill: Layout.Spill = undefined;
            const result = src.permute(indices, &spill) orelse return pyz.fail(py.PyExc_ValueError, "duplicate dimension");
            if (T.header(obj).node == null) return T.shareRaw(obj, result);
            var mapping: Layout.Spill = undefined;
            const logical = logicalView(src.*, &mapping);
            return T.trackedSlice(obj, result, logical.permute(indices, &mapping).?);
        }

        fn flatten(obj: Object, args: Object, kwargs: Object) callconv(.c) Object {
            const v = T.header(obj).layout;
            var start: isize = 0;
            var end: isize = -1;
            const names = pyz.keywordNames(&.{ "start_dim", "end_dim" });
            if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "|nn:flatten", &names, &start, &end) == 0) return null;
            const a = nd.axis(start, @max(1, v.shape.rank)) orelse return null;
            const b = nd.axis(end, @max(1, v.shape.rank)) orelse return null;
            if (a > b) return pyz.fail(py.PyExc_ValueError, "start_dim exceeds end_dim");
            var dims: core.Shape.Axes = undefined;
            @memcpy(dims[0..v.shape.rank], v.dims());
            if (v.shape.rank == 0) {
                dims[0] = 1;
                return shapeChange(obj, dims[0..1], true);
            }
            for (a + 1..b + 1) |k| dims[a] *= v.dims()[k];
            for (b + 1..v.shape.rank) |k| dims[k - b + a] = v.dims()[k];
            return shapeChange(obj, dims[0 .. v.shape.rank - (b - a)], true);
        }

        fn squeeze(obj: Object, args: Object, kwargs: Object) callconv(.c) Object {
            const layout = &T.header(obj).layout;
            var arg: Object = &py._Py_NoneStruct;
            const names = pyz.keywordNames(&.{"dim"});
            if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "|O:squeeze", &names, &arg) == 0) return null;
            const axis = if (arg == &py._Py_NoneStruct) null else nd.axis(nd.integer(arg) orelse return null, @max(layout.shape.rank, 1)) orelse return null;
            var spill: Layout.Spill = undefined;
            return T.share(obj, layout.squeeze(axis, &spill));
        }

        fn unsqueeze(obj: Object, args: Object, kwargs: Object) callconv(.c) Object {
            const v = T.header(obj).layout;
            var dim: isize = 0;
            const names = pyz.keywordNames(&.{"dim"});
            if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "n:unsqueeze", &names, &dim) == 0) return null;
            const k = nd.axis(dim, v.shape.rank + 1) orelse return null;
            var spill: Layout.Spill = undefined;
            return T.share(obj, v.unsqueeze(k, &spill) orelse return pyz.fail(py.PyExc_ValueError, "too many dimensions"));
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
            if (T.header(obj).node != null) {
                var axes: Layout.Spill = undefined;
                const logical = logicalView(view, &axes);
                return T.trackedSlice(obj, view.select(0, index, &spill), logical.select(0, index, &axes));
            }
            if (view.shape.rank > 1) return T.share(obj, view.select(0, index, &spill));
            return readAt(obj, view, @intCast(index));
        }

        fn readAt(obj: Object, view: Layout, index: usize) Object {
            if (T.location(obj) == .cpu) return boxAt(T.header(obj).borrow(&view), index);
            var bytes: [16]u8 = undefined;
            const out = bytes[0..view.dtype.width()];
            T.Devices.readItem(obj, &view, index, out) catch |err| return binding.failure(err);
            return boxAt(.{ .data = out.ptr, .layout = &Layout.dense(view.dtype, &.{}, null) }, 0);
        }

        pub fn boxAt(view: Host, index: usize) Object {
            return switch (view.layout.dtype) {
                inline else => |d| scalar.box(view.read(d.Type(), index)),
            };
        }

        pub fn subscript(obj: Object, key: Object) callconv(.c) Object {
            const h = T.header(obj);
            var spill: Layout.Spill = undefined;
            var axes: Layout.Spill = undefined;
            const index = nd.selected(h.layout, key, &spill, if (h.node != null) &axes else null) orelse return null;
            const view = index.view;
            if (index.logical) |logical| {
                if (h.node != null) return T.trackedSlice(obj, view, logical);
            }
            if (view.shape.rank > 0 or key == &py._Py_EllipsisObject) return T.share(obj, view);
            return readAt(obj, view, 0);
        }

        // Preserve the exact axis transformation even when several axes have stride zero.
        fn logicalView(src: Layout, spill: *Layout.Spill) Layout {
            return Layout.dense(src.dtype, src.dims(), spill);
        }

        pub const methods = [_]py.PyMethodDef{
            .{ .ml_name = "reshape", .ml_meth = reshape, .ml_flags = py.METH_VARARGS, .ml_doc = "Reshape in logical order, copying only if necessary." },
            pyz.unaryMethod("expand_as", expandAs, "Expand to the shape of another Tensor."),
            pyz.keywords("broadcast_to", broadcastTo, 0, "Return a read-only broadcast view with the requested shape."),
            .{ .ml_name = "expand", .ml_meth = expand, .ml_flags = py.METH_VARARGS, .ml_doc = "Broadcast singleton dimensions without copying." },
            .{ .ml_name = "permute", .ml_meth = permute, .ml_flags = py.METH_VARARGS, .ml_doc = "Reorder axes without copying." },
            pyz.keywords("transpose", transpose, 0, "Swap two dimensions."),
            pyz.keywords("flatten", flatten, 0, "Merge a range of dimensions."),
            pyz.keywords("squeeze", squeeze, 0, "Remove singleton dimensions."),
            pyz.keywords("unsqueeze", unsqueeze, 0, "Insert a singleton dimension."),
            pyz.noArgs("item", singleItem, "Return the sole element."),
            pyz.noArgs("contiguous", contiguous, "Return a C-contiguous tensor."),
            pyz.keywords("view", viewAs, 0, "Reinterpret the same bytes as a new dtype."),
            pyz.noArgs("bf16_bits", bf16Bits, "View bfloat16 storage as raw uint16 bits without copying."),
        };
    };
}
