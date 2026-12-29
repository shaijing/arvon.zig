//! Explicit probes and one-time path selection. No loading at Python import.
const std = @import("std");
const py = @import("py");
const pyz = @import("../python.zig");
const core = @import("zigo");
const cuda = core.cuda;
const loader = cuda.loader;
const Obj = pyz.Object;

fn text(obj: Obj) ?[]const u8 {
    if (py.PyType_IsSubtype(obj.*.ob_type, &py.PyUnicode_Type) == 0) {
        _ = pyz.fail(py.PyExc_TypeError, "expected a string");
        return null;
    }
    var n: pyz.Count = 0;
    const ptr = py.PyUnicode_AsUTF8AndSize(obj, &n);
    if (ptr == null) return null;
    return ptr[0..@intCast(n)];
}

pub fn configure(_: Obj, args: Obj, kwargs: Obj) callconv(.c) Obj {
    const keys = pyz.keywordNames(&.{ "policy", "nvidia_root", "directories" });
    var policy: [*c]const u8 = "prefer_wheel";
    var root: [*c]const u8 = null;
    var dirs: Obj = null;
    if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "|$szO:configure_cuda_libraries", &keys, &policy, &root, &dirs) == 0) return null;
    const mode = std.meta.stringToEnum(loader.Policy, std.mem.span(policy)) orelse
        return pyz.fail(py.PyExc_ValueError, "expected system, prefer_wheel or wheel_only");
    if (dirs != null and py.PyType_IsSubtype(dirs.*.ob_type, &py.PyUnicode_Type) != 0)
        return pyz.fail(py.PyExc_TypeError, "directories must be a sequence of paths");
    const items = if (dirs == null) py.PyTuple_New(0) else py.PySequence_Tuple(dirs);
    if (items == null) return null;
    defer pyz.decref(items);
    const allocator = core.memory.allocator;
    const paths = allocator.alloc([]const u8, @intCast(py.PyTuple_Size(items))) catch return py.PyErr_NoMemory();
    defer allocator.free(paths);
    for (paths, 0..) |*path, i| path.* = text(py.PyTuple_GetItem(items, @intCast(i))) orelse return null;
    loader.configure(.{ .policy = mode, .nvidia_root = if (root != null) std.mem.span(root) else null, .directories = paths }) catch |err| return switch (err) {
        error.InvalidDirectory => pyz.fail(py.PyExc_ValueError, "expected absolute CUDA library directories"),
        error.MissingDirectory => pyz.fail(py.PyExc_ValueError, "wheel policies require nvidia_root or directories"),
        error.UnsupportedPlatform => pyz.fail(py.PyExc_RuntimeError, "CUDA loading requires Linux and libc"),
        error.AlreadyInitialized => pyz.fail(py.PyExc_RuntimeError, "configure CUDA libraries once before their first use"),
        error.OutOfMemory => py.PyErr_NoMemory(),
    };
    return py.Py_BuildValue("");
}

fn describe(comptime id: cuda.LibraryId) Obj {
    const lib = id.open() catch null;
    const name = if (lib) |l| l.name else id.soname();
    const source: [*c]const u8 = if (lib) |l| @tagName(l.source).ptr else null;
    const reason = cuda.bindings.diagnostic(id);
    const message = if (reason) |v| py.PyUnicode_DecodeUTF8(v.ptr, @intCast(v.len), "replace") else py.Py_BuildValue("");
    if (message == null) return null;
    defer pyz.decref(message);
    return py.Py_BuildValue("{s:O,s:O,s:s,s:z,s:O}", "available", if (lib != null) &py._Py_TrueStruct else &py._Py_FalseStruct, "bindings", if (reason == null) &py._Py_TrueStruct else &py._Py_FalseStruct, "soname", name.ptr, "source", source, "error", message);
}

pub fn libraries(_: Obj, args: Obj) callconv(.c) Obj {
    const n: usize = @intCast(py.PyTuple_Size(args));
    var selected: std.EnumSet(cuda.LibraryId) = .{};
    for (0..n) |i| {
        const name = text(py.PyTuple_GetItem(args, @intCast(i))) orelse return null;
        selected.insert(std.meta.stringToEnum(cuda.LibraryId, name) orelse
            return pyz.fail(py.PyExc_ValueError, "unknown CUDA library name"));
    }
    const result = py.PyDict_New();
    if (result == null) return null;
    inline for (cuda.LibraryId.all) |id| {
        if (n == 0 or selected.contains(id)) {
            const entry = describe(id);
            defer if (entry != null) pyz.decref(entry);
            if (entry == null or py.PyDict_SetItemString(result, @tagName(id).ptr, entry) < 0) {
                pyz.decref(result);
                return null;
            }
        }
    }
    return result;
}
