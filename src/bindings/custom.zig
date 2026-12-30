//! Interpreter-local extension catalog. Python owns the callbacks and keeps
//! them visible to GC. Native leases carry only schema and generation data.
const py = @import("py");
const pyz = @import("../python.zig");
const core = @import("arvon");
const D = core.dispatch;
const std = @import("std");
const allocator = core.memory.allocator;
const Obj = pyz.Object;
const Catalog = D.custom.Registry(struct {
    pub fn deinit(_: @This()) void {}
});
const registry_name = "arvon.Registry.v1";
const lease_name = "arvon.Lease.v1";

fn destroy(obj: Obj) callconv(.c) void {
    const table: *Catalog = @ptrCast(@alignCast(py.PyCapsule_GetPointer(obj, registry_name) orelse return));
    table.deinit();
    allocator.destroy(table);
}
fn release(obj: Obj) callconv(.c) void {
    const lease: *Catalog.Lease = @ptrCast(@alignCast(py.PyCapsule_GetPointer(obj, lease_name) orelse return));
    lease.deinit();
    allocator.destroy(lease);
}

pub fn create(_: Obj, _: Obj) callconv(.c) Obj {
    const table = allocator.create(Catalog) catch return py.PyErr_NoMemory();
    table.* = .{ .allocator = allocator };
    const obj = py.PyCapsule_New(table, registry_name, destroy);
    if (obj == null) allocator.destroy(table);
    return obj;
}

fn fail(err: anyerror) Obj {
    return switch (err) {
        error.OutOfMemory => py.PyErr_NoMemory(),
        error.UnsupportedRule, error.UnsupportedBackend => pyz.fail(py.PyExc_NotImplementedError, "custom primitive has no implementation for this backend or rule"),
        error.Unregistered => pyz.fail(py.PyExc_RuntimeError, "custom primitive has been unregistered"),
        error.InvalidSchema => pyz.fail(py.PyExc_TypeError, "invalid primitive signature or API version"),
        else => pyz.fail(py.PyExc_ValueError, @errorName(err)),
    };
}

pub fn command(_: Obj, args: Obj) callconv(.c) Obj {
    var capsule: Obj = null;
    var action: [*c]const u8 = null;
    var name: [*c]const u8 = null;
    var id: c_ulonglong = 0;
    var arity: pyz.Count = 0;
    var field: [*c]const u8 = "";
    if (py.PyArg_ParseTuple(args, "OssKn|s:_custom", &capsule, &action, &name, &id, &arity, &field) == 0) return null;
    const table: *Catalog = @ptrCast(@alignCast(py.PyCapsule_GetPointer(capsule, registry_name) orelse return null));
    if (arity < 0) return fail(error.InvalidSchema);
    const key = std.mem.span(name);
    const arg = std.mem.span(field);
    const op = std.meta.stringToEnum(enum { primitive, kernel, rule, acquire, unregister }, std.mem.span(action)) orelse return fail(error.InvalidOperation);
    switch (op) {
        .primitive => {
            if (id != D.custom.api_version) return fail(error.InvalidSchema);
            const token = table.registerPrimitive(key, .{ .arity = @intCast(arity) }, .{}) catch |err| return fail(err);
            const result = py.PyLong_FromUnsignedLongLong(token);
            if (result == null) table.unregister(key, token) catch unreachable;
            return result;
        },
        .kernel => table.registerKernel(key, id, std.meta.stringToEnum(D.Backend, arg) orelse return fail(error.UnsupportedBackend)) catch |err| return fail(err),
        .rule => table.registerRule(key, id, std.meta.stringToEnum(D.context.Transform, arg) orelse return fail(error.UnsupportedRule)) catch |err| return fail(err),
        .unregister => table.unregister(key, id) catch |err| return fail(err),
        .acquire => {
            const backend: ?D.Backend = if (arg.len == 0) null else std.meta.stringToEnum(D.Backend, arg) orelse return fail(error.UnsupportedBackend);
            var acquired = table.acquire(key, id, @intCast(arity), backend, null) catch |err| return fail(err);
            const lease = allocator.create(Catalog.Lease) catch {
                acquired.deinit();
                return py.PyErr_NoMemory();
            };
            lease.* = acquired;
            const obj = py.PyCapsule_New(lease, lease_name, release);
            if (obj == null) {
                lease.deinit();
                allocator.destroy(lease);
            }
            return obj;
        },
    }
    py.Py_IncRef(&py._Py_NoneStruct);
    return &py._Py_NoneStruct;
}

/// A view of a newly computed tensor is a valid fresh result. A view of
/// an operand, including one re-imported through DLPack, is not.
pub fn checkResult(_: Obj, args: Obj) callconv(.c) Obj {
    const T = @import("../tensor.zig");
    const n = py.PyTuple_Size(args);
    if (n < 2) return pyz.fail(py.PyExc_TypeError, "expected a result and at least one input");
    const result = py.PyTuple_GetItem(args, 0);
    if (!T.isTensor(result)) return pyz.fail(py.PyExc_TypeError, "expected Tensor result");
    const h = T.header(result);
    const message = "custom kernel must return fresh storage";
    if (h.storage.source != .owned) return pyz.fail(py.PyExc_ValueError, message);
    for (1..@intCast(n)) |i| {
        const input = py.PyTuple_GetItem(args, @intCast(i));
        if (!T.isTensor(input)) return pyz.fail(py.PyExc_TypeError, "expected Tensor input");
        const other = T.header(input);
        if (h.storage == other.storage) return pyz.fail(py.PyExc_ValueError, message);
        if (h.storage.backing.buffer()) |dst| {
            const src = other.storage.backing.buffer() orelse continue;
            if (!dst.location.eql(src.location) or dst.size == 0 or src.size == 0) continue;
            const a = @intFromPtr(dst.handle);
            const b = @intFromPtr(src.handle);
            if (a < b +| src.size and b < a +| dst.size) return pyz.fail(py.PyExc_ValueError, message);
        } else if (other.storage.backing == .cpu and h.view().overlaps(other.view())) {
            return pyz.fail(py.PyExc_ValueError, message);
        }
    }
    return T.retain(result);
}
