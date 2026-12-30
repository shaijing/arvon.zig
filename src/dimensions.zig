//! Python shape arguments, rectangular input sequences and basic indexing.
const std = @import("std");
const py = @import("py");
const pyz = @import("python.zig");
const Shape = @import("arvon").Shape;
const Layout = @import("arvon").Layout;
const Object = pyz.Object;

pub fn tuple(values: []const isize) Object {
    const result = py.PyTuple_New(@intCast(values.len));
    if (result == null) return null;
    for (values, 0..) |v, i| {
        const value = py.PyLong_FromSsize_t(v);
        if (value == null or py.PyTuple_SetItem(result, @intCast(i), value) != 0) {
            pyz.decref(result);
            return null;
        }
    }
    return result;
}

pub fn axis(value: isize, rank: usize) ?usize {
    const n: isize = @intCast(rank);
    if (value < -n or value >= n) {
        py.PyErr_SetString(py.PyExc_IndexError, "dimension out of range");
        return null;
    }
    return @intCast(if (value < 0) n + value else value);
}

pub fn integer(obj: Object) ?isize {
    const v = py.PyNumber_AsSsize_t(obj, py.PyExc_OverflowError);
    if (v == -1 and py.PyErr_Occurred() != null) return null;
    return v;
}

pub fn sequence(obj: Object) bool {
    const t = obj.*.ob_type;
    return t == &py.PyList_Type or t == &py.PyTuple_Type or t == &py.PyRange_Type;
}

pub fn parse(args: Object, buf: *Shape.Axes) ?[]isize {
    var seq = args;
    if (py.PyTuple_Size(args) == 1) {
        const arg = py.PyTuple_GetItem(args, 0);
        if (sequence(arg)) seq = arg;
    }
    return parseSequence(seq, buf);
}

pub fn shapeArg(arg: Object, buf: *Shape.Axes) ?[]isize {
    if (py.PyIndex_Check(arg) != 0) {
        buf[0] = integer(arg) orelse return null;
        return buf[0..1];
    }
    return parseSequence(arg, buf);
}

fn parseSequence(seq: Object, buf: *Shape.Axes) ?[]isize {
    const n = py.PyObject_Size(seq);
    if (n < 0) return null;
    if (n > Shape.max_rank) {
        py.PyErr_SetString(py.PyExc_ValueError, "at most 32 dimensions are supported");
        return null;
    }
    for (0..@intCast(n)) |i| {
        const item = py.PySequence_GetItem(seq, @intCast(i));
        if (item == null) return null;
        defer pyz.decref(item);
        buf[i] = integer(item) orelse return null;
    }
    return buf[0..@intCast(n)];
}

/// Fold shape metadata only. Shape.broadcast computes into a local array
/// before replacing the previous result, so high ranks can reuse one spill.
pub fn broadcastShapes(_: Object, args: Object) callconv(.c) Object {
    var result: Shape = .{};
    var spill: Shape.Axes = undefined;
    var buf: Shape.Axes = undefined;
    for (0..@intCast(py.PyTuple_Size(args))) |i| {
        const dims = shapeArg(py.PyTuple_GetItem(args, @intCast(i)), &buf) orelse return null;
        for (dims) |d| if (d < 0) return pyz.fail(py.PyExc_ValueError, "broadcast dimensions must be nonnegative");
        result = Shape.broadcast(result.dims(), dims, &spill) catch |err| switch (err) {
            error.IncompatibleShape => return pyz.fail(py.PyExc_ValueError, "incompatible broadcast shapes"),
            error.Overflow => return pyz.overflow("broadcast shape is too large"),
        };
    }
    return tuple(result.dims());
}

pub fn infer(shape: []isize, view: Layout) bool {
    var unknown: ?usize = null;
    for (shape, 0..) |d, i| {
        if (d == -1) {
            if (unknown != null) return false;
            unknown = i;
            shape[i] = 1;
        }
    }
    const n = Shape.count(shape, view.dtype.width()) orelse return false;
    if (unknown) |k| {
        if (n == 0 or view.len() % n != 0) return false;
        shape[k] = @intCast(view.len() / n);
    }
    return (Shape.count(shape, view.dtype.width()) orelse return false) == view.len();
}

pub const Nested = struct {
    shape: Shape.Axes = Shape.zeros,
    rank: usize = 0,
    leaves: ?usize = null,

    pub fn flatten(self: *Nested, obj: Object, depth: usize, flat: Object) bool {
        if (!sequence(obj)) {
            if (depth != self.rank or (self.leaves != null and self.leaves.? != depth)) return ragged();
            self.leaves = depth;
            return py.PyList_Append(flat, obj) == 0;
        }
        if (depth == Shape.max_rank or (self.leaves != null and depth >= self.leaves.?)) return ragged();
        const n = py.PyObject_Size(obj);
        if (n < 0) return false;
        if (depth == self.rank) {
            self.shape[depth] = n;
            self.rank += 1;
        } else if (self.shape[depth] != n) return ragged();
        for (0..@intCast(n)) |i| {
            const child = py.PySequence_GetItem(obj, @intCast(i));
            if (child == null) return false;
            defer pyz.decref(child);
            if (!self.flatten(child, depth + 1, flat)) return false;
        }
        return true;
    }

    fn ragged() bool {
        py.PyErr_SetString(py.PyExc_ValueError, "expected rectangular input with at most 32 dimensions");
        return false;
    }
};

fn keyAt(key: Object, i: isize) Object {
    return if (key.*.ob_type == &py.PyTuple_Type) py.PyTuple_GetItem(key, i) else key;
}

// Normalize each index once. Autograd mirrors it on a dense logical layout,
// whose axes must survive independently of the transformed physical view.
pub fn selected(src: Layout, key: Object, spill: *Layout.Spill, logical_spill: ?*Layout.Spill) ?struct { view: Layout, logical: ?Layout } {
    const n = if (key.*.ob_type == &py.PyTuple_Type) py.PyTuple_Size(key) else 1;
    var consumed: usize = 0;
    var ellipsis = false;
    for (0..@intCast(n)) |i| {
        const k = keyAt(key, @intCast(i));
        if (k == &py._Py_EllipsisObject) {
            if (ellipsis) {
                py.PyErr_SetString(py.PyExc_IndexError, "only one ellipsis is allowed");
                return null;
            }
            ellipsis = true;
        } else if (k != &py._Py_NoneStruct) consumed += 1;
    }
    if (consumed > src.shape.rank) {
        py.PyErr_SetString(py.PyExc_IndexError, "too many indices for Tensor");
        return null;
    }
    var v = src;
    var logical: ?Layout = if (logical_spill) |axes| Layout.dense(src.dtype, src.dims(), axes) else null;
    var dim: usize = 0;
    for (0..@intCast(n)) |i| {
        const k = keyAt(key, @intCast(i));
        if (k == &py._Py_EllipsisObject) {
            dim += src.shape.rank - consumed;
        } else if (k == &py._Py_NoneStruct) {
            v = v.unsqueeze(dim, spill) orelse {
                py.PyErr_SetString(py.PyExc_IndexError, "too many dimensions");
                return null;
            };
            if (logical) |*l| l.* = l.unsqueeze(dim, logical_spill).?;
            dim += 1;
        } else if (k.*.ob_type == &py.PySlice_Type) {
            var start: isize = undefined;
            var stop: isize = undefined;
            var step: isize = undefined;
            if (py.PySlice_Unpack(k, &start, &stop, &step) != 0) return null;
            const size = py.PySlice_AdjustIndices(v.dims()[dim], &start, &stop, step);
            v = v.sliceAxis(dim, start, size, step, spill);
            if (logical) |*l| l.* = l.sliceAxis(dim, start, size, step, logical_spill);
            dim += 1;
        } else {
            var pos = py.PyNumber_AsSsize_t(k, py.PyExc_IndexError);
            if (pos == -1 and py.PyErr_Occurred() != null) return null;
            if (pos < 0) pos += v.dims()[dim];
            if (pos < 0 or pos >= v.dims()[dim]) {
                py.PyErr_SetString(py.PyExc_IndexError, "Tensor index out of range");
                return null;
            }
            v = v.select(dim, pos, spill);
            if (logical) |*l| l.* = l.select(dim, pos, logical_spill);
        }
    }
    return .{ .view = v, .logical = logical };
}
