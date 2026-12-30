//! Report owned CPU Tensor storage only. Views and imported buffers do not
//! acquire storage, and Python owns all objects in the returned snapshot.
const py = @import("py");
const pyz = @import("../python.zig");
const core = @import("arvon");
const cache = core.storage_cache;
const Object = pyz.Object;

fn insert(dict: Object, key: [:0]const u8, value: Object) bool {
    if (value == null) return false;
    defer pyz.decref(value);
    return py.PyDict_SetItemString(dict, key.ptr, value) == 0;
}

fn populate(dict: Object) bool {
    const snapshot = cache.stats();
    inline for (@typeInfo(@TypeOf(snapshot)).@"struct".field_names) |field| {
        if (!insert(dict, field, py.PyLong_FromSize_t(@field(snapshot, field)))) return false;
    }
    const name = core.memory.name;
    return insert(dict, "allocator", py.PyUnicode_FromStringAndSize(name.ptr, @intCast(name.len))) and
        insert(dict, "cache_limit_bytes", py.PyLong_FromSize_t(cache.cache_limit_bytes)) and
        insert(dict, "max_block_bytes", py.PyLong_FromSize_t(cache.max_block_bytes));
}

pub fn stats(_: Object, _: Object) callconv(.c) Object {
    const dict = py.PyDict_New();
    if (dict == null) return null;
    if (populate(dict)) return dict;
    pyz.decref(dict);
    return null;
}

pub fn resetPeak(_: Object, _: Object) callconv(.c) Object {
    cache.resetPeak();
    core.cuda.memory.resetPeak();
    return py.Py_NewRef(&py._Py_NoneStruct);
}

pub fn emptyCache(_: Object, _: Object) callconv(.c) Object {
    if (core.cuda.isCapturing()) return pyz.fail(py.PyExc_RuntimeError, "cannot empty caches during graph capture");
    cache.emptyCache();
    core.emptyScratchCache();
    core.dispatch.kernels.clearIdleHandles();
    core.cuda.memory.emptyCache();
    return py.Py_NewRef(&py._Py_NoneStruct);
}

pub fn cudaStats(_: Object, _: Object) callconv(.c) Object {
    const dict = py.PyDict_New();
    if (dict == null) return null;
    const snapshot = core.cuda.memory.stats();
    inline for (@typeInfo(@TypeOf(snapshot)).@"struct".field_names) |field| {
        if (!insert(dict, field, py.PyLong_FromSize_t(@field(snapshot, field)))) {
            pyz.decref(dict);
            return null;
        }
    }
    if (!insert(dict, "backend", py.PyUnicode_FromString(@tagName(core.cuda.memory.backend()).ptr))) {
        pyz.decref(dict);
        return null;
    }
    return dict;
}

pub fn cudaSynchronize(_: Object, args: Object, kwargs: Object) callconv(.c) Object {
    if (core.cuda.isCapturing()) return pyz.fail(py.PyExc_RuntimeError, "cannot synchronize during graph capture");
    const names = pyz.keywordNames(&.{"device"});
    var index: c_int = @intCast(core.cuda.currentDevice());
    if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "|i:cuda_synchronize", &names, &index) == 0) return null;
    if (index < 0) return pyz.fail(py.PyExc_ValueError, "CUDA device index must be non-negative");
    const device = core.Device{ .location = .{ .cuda = @intCast(index) } };
    device.synchronize() catch return pyz.fail(py.PyExc_RuntimeError, "CUDA synchronization failed or device unavailable");
    return py.Py_NewRef(&py._Py_NoneStruct);
}

pub fn configureCudaAllocator(_: Object, args: Object, kwargs: Object) callconv(.c) Object {
    const names = pyz.keywordNames(&.{"backend"});
    var name: [*:0]const u8 = "native";
    if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "|s:configure_cuda_allocator", &names, &name) == 0) return null;
    const std = @import("std");
    const mode = std.meta.stringToEnum(core.cuda.memory.Backend, std.mem.span(name)) orelse
        return pyz.fail(py.PyExc_ValueError, "expected native or cudaMallocAsync");
    core.cuda.memory.configure(mode) catch return pyz.fail(py.PyExc_RuntimeError, "CUDA allocator unavailable or graph capture active");
    return py.Py_NewRef(&py._Py_NoneStruct);
}

pub fn cudaCanAccessPeer(_: Object, args: Object, kwargs: Object) callconv(.c) Object {
    const names = pyz.keywordNames(&.{ "device", "peer" });
    var dst: c_int = 0;
    var src: c_int = 0;
    if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "ii:cuda_can_access_peer", &names, &dst, &src) == 0) return null;
    if (dst < 0 or src < 0) return pyz.fail(py.PyExc_ValueError, "CUDA device index must be non-negative");
    const supported = core.device.transfer.canAccessPeer(@intCast(dst), @intCast(src)) catch return pyz.fail(py.PyExc_RuntimeError, "CUDA device or peer query unavailable");
    return py.PyBool_FromLong(@intFromBool(supported));
}
