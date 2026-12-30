const std = @import("std");
const py = @import("py");
const pyz = @import("../python.zig");
const core = @import("arvon");
const registry = core.dispatch.registry;
const Obj = pyz.Object;
const backends = std.meta.tags(core.dispatch.Backend);

/// All physical backend names, independent of runtime device availability.
pub fn registerBackends(module: Obj) bool {
    const names = py.PyTuple_New(backends.len);
    if (names == null) return false;
    defer pyz.decref(names);
    inline for (backends, 0..) |backend, i| {
        const name = py.PyUnicode_FromString(@tagName(backend).ptr);
        if (name == null or py.PyTuple_SetItem(names, i, name) != 0) return false;
    }
    return py.PyModule_AddObjectRef(module, "_backends", names) == 0;
}

pub fn primitives(_: Obj, _: Obj) callconv(.c) Obj {
    const result = py.PyTuple_New(registry.operators.len);
    if (result == null) return null;
    inline for (registry.operators, 0..) |op, i| {
        const p = comptime registry.get(op);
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
            "(ssssssOOOzis)",
            p.name.ptr,
            @tagName(p.kind).ptr,
            @tagName(p.promotion).ptr,
            @tagName(p.effects()).ptr,
            @tagName(p.alias()).ptr,
            @tagName(p.autocast()).ptr,
            if (p.supports(.out)) &py._Py_TrueStruct else &py._Py_FalseStruct,
            if (p.supports(.inplace)) &py._Py_TrueStruct else &py._Py_FalseStruct,
            support,
            if (p.slot) |slot| @as([*c]const u8, @tagName(slot).ptr) else @as([*c]const u8, null),
            @as(c_int, @intCast(p.arity())),
            @tagName(comptime p.batchRule()).ptr,
        );
        if (row == null or py.PyTuple_SetItem(result, i, row) != 0) {
            pyz.decref(result);
            return null;
        }
    }
    return result;
}
