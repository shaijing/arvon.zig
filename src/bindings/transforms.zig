//! Functional transformations on a private trace. No CPython call is made
//! while the graph holds temporary tangent or cotangent buffers.
const std = @import("std");
const py = @import("py");
const pyz = @import("../python.zig");
const T = @import("../tensor.zig");
const core = @import("arvon");
const alloc = core.memory.allocator;
const registry = core.dispatch.registry;
const Obj = pyz.Object;
const fail = @import("dispatch.zig").failure;

pub fn primitives(_: Obj, _: Obj) callconv(.c) Obj {
    const result = py.PyTuple_New(registry.operators.len);
    if (result == null) return null;
    inline for (registry.operators, 0..) |op, i| {
        const p = comptime registry.get(op);
        const backends = comptime std.meta.tags(core.dispatch.Backend);
        const support = py.PyTuple_New(backends.len);
        if (support == null) {
            pyz.decref(result);
            return null;
        }
        defer pyz.decref(support);
        inline for (backends, 0..) |backend, j| {
            const coverage = comptime core.dispatch.kernels.coverage(op, backend);
            const item = py.Py_BuildValue("(ss)", @tagName(backend).ptr, @tagName(coverage).ptr);
            if (item == null or py.PyTuple_SetItem(support, j, item) != 0) {
                pyz.decref(result);
                return null;
            }
        }
        const row = py.Py_BuildValue(
            "(sssssssOOO)",
            p.name.ptr,
            @tagName(p.kind).ptr,
            @tagName(p.rule).ptr,
            @tagName(p.promotion).ptr,
            @tagName(p.effects).ptr,
            @tagName(p.alias).ptr,
            @tagName(p.autocast).ptr,
            if (p.supports_out) &py._Py_TrueStruct else &py._Py_FalseStruct,
            if (p.supports_inplace) &py._Py_TrueStruct else &py._Py_FalseStruct,
            support,
        );
        if (row == null or py.PyTuple_SetItem(result, i, row) != 0) {
            pyz.decref(result);
            return null;
        }
    }
    return result;
}

fn invalid() Obj {
    return pyz.fail(py.PyExc_ValueError, "expected real floating Tensor primals and matching derivative seeds");
}

pub fn transform(_: Obj, args: Obj) callconv(.c) Obj {
    var output: Obj = null;
    var inputs: Obj = null;
    var seeds: Obj = null;
    var degree: pyz.Count = 0;
    var flag: c_int = 0;
    if (py.PyArg_ParseTuple(args, "OOOnp:_transform", &output, &inputs, &seeds, &degree, &flag) == 0) return null;
    if (degree < 0 or T.cpuView(output) == null) return invalid();
    const root = T.header(output).node orelse return invalid();
    const count = py.PyTuple_Size(inputs);
    if (count < 0) return null;
    const len = py.PyTuple_Size(seeds);
    if (len < 0) return null;
    const order: usize = @intCast(degree);
    const n: usize = @intCast(count);
    const reverse = order == 0;
    const expected = if (reverse) 1 else std.math.mul(usize, n, order) catch return invalid();
    if (n == 0 or len != expected) return invalid();

    const leaves = alloc.alloc(*core.GradNode, n) catch return py.PyErr_NoMemory();
    defer alloc.free(leaves);
    var size = std.math.mul(usize, order, root.size) catch return invalid();
    for (leaves, 0..) |*leaf, i| {
        const input = py.PyTuple_GetItem(inputs, @intCast(i));
        if (T.cpuView(input) == null) return invalid();
        leaf.* = T.header(input).node orelse return invalid();
        if (leaf.*.op != null) return invalid();
        if (reverse) size = std.math.add(usize, size, leaf.*.size) catch return invalid();
    }
    const views = alloc.alloc(core.CpuView, expected) catch return py.PyErr_NoMemory();
    defer alloc.free(views);
    for (views, 0..) |*view, i| {
        view.* = T.cpuView(py.PyTuple_GetItem(seeds, @intCast(i))) orelse return invalid();
        if (!view.layout.dtype.isFloat()) return invalid();
    }
    const data = alloc.alloc(f64, size) catch return py.PyErr_NoMemory();
    defer alloc.free(data);
    if (reverse) {
        root.pullback(leaves, views[0], flag != 0, data) catch |err| return fail(err);
    } else {
        root.jet(leaves, views, order, flag != 0, data) catch |err| return fail(err);
    }
    const result = py.PyTuple_New(if (reverse) count else degree);
    if (result == null) return null;
    var pos: usize = 0;
    for (0..if (reverse) n else order) |i| {
        const ref = if (reverse) py.PyTuple_GetItem(inputs, @intCast(i)) else output;
        const v = T.header(ref).view();
        var spill: core.Layout.Spill = undefined;
        const layout = core.Layout.dense(.float64, v.dims(), &spill);
        const src = core.CpuView{ .layout = &layout, .data = std.mem.sliceAsBytes(data[pos..][0..v.len()]).ptr };
        pos += v.len();
        // The leaf keeps its pre-autocast dtype independently of any
        // temporary views used by an interior matrix multiplication.
        const dtype = if (reverse) leaves[i].dtype else root.dtype;
        const value = T.convert(ref.*.ob_type, src, dtype);
        if (value == null or py.PyTuple_SetItem(result, @intCast(i), value) != 0) {
            pyz.decref(result);
            return null;
        }
    }
    return result;
}
