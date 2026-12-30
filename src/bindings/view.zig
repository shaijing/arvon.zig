//! Shared layout evaluation for Tensor and transform view operations.
const std = @import("std");
const py = @import("py");
const pyz = @import("../python.zig");
const core = @import("arvon");
const binding = @import("dispatch.zig");
const nd = @import("../dimensions.zig");
const scalar = @import("../scalar.zig");
const Object = pyz.Object;
const Layout = core.Layout;

pub const Kind = enum { reshape, view, flatten, expand, broadcast_to, transpose, permute, squeeze, unsqueeze, reverse, index, pad };

/// The hidden prefix belongs to outer transforms. Logical dimensions may
/// only move within the visible suffix, including during nested mapping.
const AxisMap = struct {
    hidden: usize = 0,

    fn physical(self: AxisMap, logical: usize) usize {
        return self.hidden + logical;
    }

    fn visible(self: AxisMap, full: Layout, spill: *Layout.Spill) Layout {
        if (self.hidden == 0) return full;
        const offset = if (full.len() == 0) 0 else full.offset;
        return Layout.fromSlices(full.dtype, full.dims()[self.hidden..], full.steps()[self.hidden..], offset, spill);
    }

    fn restore(self: AxisMap, full: Layout, v: Layout, spill: *Layout.Spill) ?Layout {
        if (self.hidden == 0) return v;
        const rank = self.physical(v.shape.rank);
        if (rank > core.Shape.max_rank) {
            _ = pyz.fail(py.PyExc_ValueError, "too many dimensions");
            return null;
        }
        var sizes: core.Shape.Axes = undefined;
        var steps: core.Shape.Axes = undefined;
        @memcpy(sizes[0..self.hidden], full.dims()[0..self.hidden]);
        @memcpy(sizes[self.hidden..rank], v.dims());
        @memcpy(steps[0..self.hidden], full.steps()[0..self.hidden]);
        @memcpy(steps[self.hidden..rank], v.steps());
        _ = core.Shape.count(sizes[0..rank], v.dtype.width()) orelse {
            _ = pyz.overflow("mapped view is too large");
            return null;
        };
        const offset = if (full.len() == 0) full.offset else v.offset;
        return Layout.fromSlices(v.dtype, sizes[0..rank], steps[0..rank], offset, spill);
    }
};

/// Physical reduction axes for a single mapping level. Its parent will
/// translate the result again if there are more hidden dimensions.
pub fn batchReduction(_: Object, args: Object) callconv(.c) Object {
    var rank: isize = 0;
    var dim: Object = null;
    if (py.PyArg_ParseTuple(args, "nO:_batch_reduction", &rank, &dim) == 0) return null;
    if (rank < 0 or rank >= core.Shape.max_rank) return pyz.fail(py.PyExc_ValueError, "invalid mapped rank");
    const axes = AxisMap{ .hidden = 1 };
    const logical: usize = @intCast(@max(1, rank));
    var options = core.dispatch.Options{};
    if (!binding.axesFor(logical, dim, &options)) return null;
    var dims: core.Shape.Axes = undefined;
    var count: usize = 0;
    for (options.axes[0..logical], 0..) |reduce, i| {
        if (reduce) {
            dims[count] = @intCast(axes.physical(i));
            count += 1;
        }
    }
    return nd.tuple(dims[0..count]);
}

pub fn batchMatmul(_: Object, args: Object) callconv(.c) Object {
    var a: Object = null;
    var b: Object = null;
    if (py.PyArg_ParseTuple(args, "OO:_batch_matmul", &a, &b) == 0) return null;
    var lhs: core.Shape.Axes = undefined;
    var rhs: core.Shape.Axes = undefined;
    const spec = core.MatmulSpec.init(nd.shapeArg(a, &lhs) orelse return null, nd.shapeArg(b, &rhs) orelse return null) catch |err| return binding.failure(err);
    return py.Py_BuildValue("(iii)", @as(c_int, @intCast(spec.batch_rank + 2)), @as(c_int, @intFromBool(spec.lhs_vector)), @as(c_int, @intFromBool(spec.rhs_vector)));
}

/// Parse a logical view once, preserving any leading axes hidden by batch.
/// Layout methods only operate on the visible suffix. The same result can
/// describe an abstract value, a storage alias or a materialized reshape.
pub fn Api(comptime T: type) type {
    return struct {
        const ViewOp = @This();
        obj: Object,
        src: Layout,
        full: Layout,
        axes: AxisMap = .{},

        fn finish(self: ViewOp, v: Layout) Object {
            return self.emit(v, .share);
        }

        fn emit(self: ViewOp, v: Layout, mode: enum { share, readonly, copy }) Object {
            var spill: Layout.Spill = undefined;
            const result = self.axes.restore(self.full, v, &spill) orelse return null;
            if (self.obj == null) {
                const shape = nd.tuple(result.dims());
                if (shape == null) return null;
                defer pyz.decref(shape);
                if (mode == .copy) return py.Py_BuildValue("(OsO)", shape, result.dtype.name().ptr, &py._Py_NoneStruct);
                const strides = nd.tuple(result.steps());
                if (strides == null) return null;
                defer pyz.decref(strides);
                return py.Py_BuildValue("(OsO)", shape, result.dtype.name().ptr, strides);
            }
            if (mode == .copy) return T.Devices.copyTo(self.obj, T.location(self.obj), result.dims());
            const value = T.share(self.obj, result);
            if (value != null and mode == .readonly) T.header(value).makeReadOnly();
            return value;
        }

        pub fn eager(obj: Object) ViewOp {
            const layout = T.header(obj).layout;
            return .{ .src = layout, .full = layout, .obj = obj };
        }

        // Abstract traces preserve byte strides only within a chain of views.
        // Validate the offset span before running signed slice arithmetic.
        fn abstractLayout(input: Object, spill: *Layout.Spill) ?Layout {
            var dims: Object = null;
            var dt: Object = null;
            var steps: Object = null;
            if (py.PyArg_ParseTuple(input, "OOO:_view", &dims, &dt, &steps) == 0) return null;
            var buf: core.Shape.Axes = undefined;
            const shape = nd.shapeArg(dims, &buf) orelse return null;
            const dtype = scalar.dtype(dt) orelse return null;
            _ = core.Shape.count(shape, dtype.width()) orelse {
                _ = pyz.overflow("invalid abstract shape");
                return null;
            };
            if (steps == &py._Py_NoneStruct) return Layout.dense(dtype, shape, spill);
            var stride_buf: core.Shape.Axes = undefined;
            const strides = nd.shapeArg(steps, &stride_buf) orelse return null;
            if (strides.len != shape.len) {
                _ = pyz.fail(py.PyExc_ValueError, "expected one byte stride per dimension");
                return null;
            }
            return Layout.fromSlices(dtype, shape, strides, 0, spill);
        }

        fn validSpan(layout: Layout) bool {
            if (layout.len() == 0) return true;
            var span: u128 = layout.dtype.width();
            for (layout.dims(), layout.steps()) |size, stride| {
                span += @as(u128, @intCast(size - 1)) * @abs(stride);
                if (span > std.math.maxInt(isize)) return false;
            }
            return true;
        }

        /// Tracers pass either a real Tensor or a (shape, dtype, strides) tuple.
        pub fn traced(_: Object, params: Object) callconv(.c) Object {
            var input: Object = null;
            var name: [*c]const u8 = null;
            var args: Object = null;
            var kw: Object = null;
            var hidden: isize = 0;
            if (py.PyArg_ParseTuple(params, "OsO!O!n:_view", &input, &name, &py.PyTuple_Type, &args, &py.PyDict_Type, &kw, &hidden) == 0) return null;
            const op = std.meta.stringToEnum(Kind, std.mem.span(name)) orelse return pyz.fail(py.PyExc_ValueError, "unknown view operation");
            var original: Layout.Spill = undefined;
            var self: ViewOp = undefined;
            if (T.isTensor(input)) {
                self = eager(input);
            } else {
                const full = abstractLayout(input, &original) orelse return null;
                self = .{ .src = full, .full = full, .obj = null };
            }
            if (hidden < 0 or hidden > self.full.shape.rank) return pyz.fail(py.PyExc_ValueError, "invalid hidden rank");
            var visible: Layout.Spill = undefined;
            self.axes = .{ .hidden = @intCast(hidden) };
            self.src = self.axes.visible(self.full, &visible);
            // A zero-length batch can hide nonempty logical dimensions.
            if ((self.obj == null or self.full.len() == 0) and !validSpan(self.src)) return pyz.overflow("invalid view strides");
            return self.apply(op, args, if (py.PyDict_Size(kw) == 0) null else kw);
        }

        pub fn apply(self: ViewOp, op: Kind, args: Object, kwargs: Object) Object {
            switch (op) {
                .index => {
                    if (py.PyTuple_Size(args) != 1 or kwargs != null) return pyz.fail(py.PyExc_TypeError, "expected one index");
                    return self.select(py.PyTuple_GetItem(args, 0));
                },
                .reverse => return self.reverse(),
                inline .reshape, .expand, .permute, .pad => |kind| {
                    if (kwargs != null) return pyz.fail(py.PyExc_TypeError, "expected positional dimensions");
                    return @field(ViewOp, @tagName(kind))(self, args);
                },
                inline else => |kind| return @field(ViewOp, @tagName(kind))(self, args, kwargs),
            }
        }

        pub fn select(self: ViewOp, key: Object) Object {
            var spill: Layout.Spill = undefined;
            const layout = nd.selected(self.src, key, &spill) orelse return null;
            if (layout.shape.rank == 0 and self.axes.hidden == 0 and self.obj != null and key != &py._Py_EllipsisObject)
                return T.Indexing.readAt(self.obj, layout, 0);
            return self.finish(layout);
        }

        fn view(self: ViewOp, args: Object, kwargs: Object) Object {
            if (kwargs == null and py.PyTuple_Size(args) > 0) {
                const first = py.PyTuple_GetItem(args, 0);
                if (nd.sequence(first) or py.PyIndex_Check(first) != 0 or py.PyTuple_Size(args) > 1) {
                    var buf: core.Shape.Axes = undefined;
                    return self.shapeChange(nd.parse(args, &buf) orelse return null, false);
                }
            }
            const names = pyz.keywordNames(&.{"dtype"});
            var arg: Object = null;
            if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "O:view", &names, &arg) == 0) return null;
            return self.reinterpret(scalar.dtype(arg) orelse return null);
        }

        pub fn reinterpret(self: ViewOp, dtype: core.DType) Object {
            var spill: Layout.Spill = undefined;
            const v = self.src.reinterpret(dtype, &spill) orelse return pyz.fail(py.PyExc_ValueError, "changing itemsize requires contiguous data and a whole number of elements");
            if (dtype.width() != self.src.dtype.width()) {
                for (self.full.steps()[0..self.axes.hidden]) |stride| {
                    if (@rem(stride, @as(isize, @intCast(dtype.width()))) != 0) return pyz.fail(py.PyExc_ValueError, "incompatible mapped strides");
                }
            }
            return self.finish(v);
        }

        fn shapeChange(self: ViewOp, dims: []isize, allow_copy: bool) Object {
            const src = self.src;
            if (!nd.infer(dims, src)) return pyz.fail(py.PyExc_ValueError, "invalid shape or element count");
            var spill: Layout.Spill = undefined;
            if (src.reshaped(dims, &spill)) |v| return self.finish(v);
            if (!allow_copy) return pyz.fail(py.PyExc_ValueError, "incompatible strides for view; use reshape()");
            return self.emit(Layout.dense(src.dtype, dims, &spill), .copy);
        }

        /// Insert leading singleton axes and optionally a column axis in
        /// one metadata-only view, preserving negative and zero strides.
        fn pad(self: ViewOp, args: Object) Object {
            var target: isize = 0;
            var column: c_int = 0;
            if (py.PyArg_ParseTuple(args, "np:pad", &target, &column) == 0) return null;
            const src = self.src;
            const tail = @as(usize, @intFromBool(column != 0));
            if (target < 0 or target > core.Shape.max_rank or target < src.shape.rank + tail)
                return pyz.fail(py.PyExc_ValueError, "invalid padded rank");
            const rank: usize = @intCast(target);
            const start = rank - src.shape.rank - tail;
            var sizes: core.Shape.Axes = @splat(1);
            var strides: core.Shape.Axes = @splat(@intCast(src.dtype.width()));
            @memcpy(sizes[start..][0..src.shape.rank], src.dims());
            @memcpy(strides[start..][0..src.shape.rank], src.steps());
            if (src.shape.rank != 0) @memset(strides[0..start], std.math.mul(isize, src.dims()[0], src.steps()[0]) catch 0);
            var spill: Layout.Spill = undefined;
            return self.finish(Layout.fromSlices(src.dtype, sizes[0..rank], strides[0..rank], src.offset, &spill));
        }

        fn reshape(self: ViewOp, args: Object) Object {
            var buf: core.Shape.Axes = undefined;
            return self.shapeChange(nd.parse(args, &buf) orelse return null, true);
        }

        fn expand(self: ViewOp, args: Object) Object {
            const v = self.src;
            var buf: core.Shape.Axes = undefined;
            const dims = nd.parse(args, &buf) orelse return null;
            for (dims, 0..) |*d, i| {
                if (d.* == -1 and i + v.shape.rank >= dims.len) d.* = v.dims()[i + v.shape.rank - dims.len];
            }
            return self.broadcastView(dims, false);
        }

        fn broadcast_to(self: ViewOp, args: Object, kwargs: Object) Object {
            const names = pyz.keywordNames(&.{"shape"});
            var shape: Object = null;
            if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "O:broadcast_to", &names, &shape) == 0) return null;
            var buf: core.Shape.Axes = undefined;
            const dims = nd.shapeArg(shape, &buf) orelse return null;
            return self.broadcastView(dims, true);
        }

        pub fn broadcastView(self: ViewOp, dims: []const isize, readonly: bool) Object {
            const v = self.src;
            var spill: Layout.Spill = undefined;
            const result = v.broadcastTo(dims, &spill) orelse return pyz.fail(py.PyExc_ValueError, "invalid expansion shape");
            return self.emit(result, if (readonly or result.hasBroadcastAxis()) .readonly else .share);
        }

        fn transpose(self: ViewOp, args: Object, kwargs: Object) Object {
            const src = &self.src;
            const names = pyz.keywordNames(&.{ "dim0", "dim1" });
            var a: isize = 0;
            var b: isize = 0;
            if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "nn:transpose", &names, &a, &b) == 0) return null;
            const i = nd.axis(a, src.shape.rank) orelse return null;
            const j = nd.axis(b, src.shape.rank) orelse return null;
            var spill: Layout.Spill = undefined;
            const result = src.transpose(i, j, &spill);
            return self.finish(result);
        }

        fn reverse(self: ViewOp) Object {
            const src = &self.src;
            var spill: Layout.Spill = undefined;
            const result = src.reverseAxes(&spill);
            return self.finish(result);
        }

        fn permute(self: ViewOp, args: Object) Object {
            const src = &self.src;
            var axes: core.Shape.Axes = undefined;
            const order = nd.parse(args, &axes) orelse return null;
            if (order.len != src.shape.rank) return pyz.fail(py.PyExc_ValueError, "expected one index per dimension");
            var normalized: [core.Shape.max_rank]usize = undefined;
            for (order, 0..) |axis, i| normalized[i] = nd.axis(axis, order.len) orelse return null;
            const indices = normalized[0..order.len];
            var spill: Layout.Spill = undefined;
            const result = src.permute(indices, &spill) orelse return pyz.fail(py.PyExc_ValueError, "duplicate dimension");
            return self.finish(result);
        }

        fn flatten(self: ViewOp, args: Object, kwargs: Object) Object {
            const v = self.src;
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
                return self.shapeChange(dims[0..1], true);
            }
            for (a + 1..b + 1) |k| dims[a] *= v.dims()[k];
            for (b + 1..v.shape.rank) |k| dims[k - b + a] = v.dims()[k];
            return self.shapeChange(dims[0 .. v.shape.rank - (b - a)], true);
        }

        fn squeeze(self: ViewOp, args: Object, kwargs: Object) Object {
            const layout = &self.src;
            var arg: Object = &py._Py_NoneStruct;
            const names = pyz.keywordNames(&.{"dim"});
            if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "|O:squeeze", &names, &arg) == 0) return null;
            const axis = if (arg == &py._Py_NoneStruct) null else nd.axis(nd.integer(arg) orelse return null, @max(layout.shape.rank, 1)) orelse return null;
            var spill: Layout.Spill = undefined;
            return self.finish(layout.squeeze(axis, &spill));
        }

        fn unsqueeze(self: ViewOp, args: Object, kwargs: Object) Object {
            const v = self.src;
            var dim: isize = 0;
            const names = pyz.keywordNames(&.{"dim"});
            if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "n:unsqueeze", &names, &dim) == 0) return null;
            const k = nd.axis(dim, v.shape.rank + 1) orelse return null;
            var spill: Layout.Spill = undefined;
            return self.finish(v.unsqueeze(k, &spill) orelse return pyz.fail(py.PyExc_ValueError, "too many dimensions"));
        }
    };
}
