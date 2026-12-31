//! Python wheel discovery, explicit overrides and CUDA library diagnostics.
const std = @import("std");
const py = @import("py");
const pyz = @import("../python.zig");
const core = @import("arvon");
const cuda = core.cuda;
const loader = cuda.loader;
const Obj = pyz.Object;

fn text(obj: Obj) ?[]const u8 {
    if (!pyz.typeCheck(obj, &py.PyUnicode_Type)) {
        _ = pyz.fail(py.PyExc_TypeError, "expected a string");
        return null;
    }
    var n: pyz.Count = 0;
    const ptr = py.PyUnicode_AsUTF8AndSize(obj, &n);
    if (ptr == null) return null;
    return ptr[0..@intCast(n)];
}

/// Snapshot active installation directories in Python search order. In
/// particular, don't implicitly load shared objects from the working directory
/// or the directory containing the user's script.
pub fn discoverWheelSites() void {
    if (@import("builtin").os.tag != .linux) return;
    const sys = py.PyImport_ImportModule("sys");
    if (sys == null) return py.PyErr_Clear();
    defer pyz.decref(sys);
    const path = py.PyObject_GetAttrString(sys, "path");
    if (path == null) return py.PyErr_Clear();
    defer pyz.decref(path);
    if (path.*.ob_type != &py.PyList_Type) return;
    // Pin all strings until preferWheelSites has copied their UTF-8 data.
    const snapshot = py.PyList_AsTuple(path);
    if (snapshot == null) return py.PyErr_Clear();
    defer pyz.decref(snapshot);
    const allocator = std.heap.c_allocator;
    var sites: std.ArrayList([]const u8) = .empty;
    defer sites.deinit(allocator);
    for (0..@intCast(py.PyTuple_Size(snapshot))) |i| {
        const item = py.PyTuple_GetItem(snapshot, @intCast(i));
        if (item.*.ob_type != &py.PyUnicode_Type) continue;
        const entry = text(item) orelse {
            // An unencodable sys.path entry must not break CPU-only imports.
            py.PyErr_Clear();
            continue;
        };
        const site = std.mem.trimEnd(u8, entry, "/");
        if (site.len == 0 or site[0] != '/') continue;
        if (!std.mem.endsWith(u8, site, "/site-packages") and !std.mem.endsWith(u8, site, "/dist-packages")) continue;
        sites.append(allocator, site) catch return;
    }
    // The registry copies the strings. A previous interpreter or an explicit
    // configuration can already own the process-wide loader.
    loader.preferWheelSites(sites.items) catch return;
}

pub fn configure(_: Obj, args: Obj, kwargs: Obj) callconv(.c) Obj {
    const keys = pyz.keywordNames(&.{ "policy", "nvidia_root", "directories", "major" });
    var policy: [*c]const u8 = "prefer_wheel";
    var root: [*c]const u8 = null;
    var dirs: Obj = null;
    var major: Obj = null;
    if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "|$szOO:configure_cuda_libraries", &keys, &policy, &root, &dirs, &major) == 0) return null;
    const toolkit: ?loader.Toolkit = if (major == null or major == &py._Py_NoneStruct) null else switch (py.PyLong_AsLong(major)) {
        12 => .cuda12,
        13 => .cuda13,
        else => return if (py.PyErr_Occurred() != null) null else pyz.fail(py.PyExc_ValueError, "CUDA major must be 12 or 13"),
    };
    const mode = std.meta.stringToEnum(loader.Policy, std.mem.span(policy)) orelse
        return pyz.fail(py.PyExc_ValueError, "expected system, prefer_wheel or wheel_only");
    if (dirs != null and pyz.typeCheck(dirs, &py.PyUnicode_Type))
        return pyz.fail(py.PyExc_TypeError, "directories must be a sequence of paths");
    const items = if (dirs == null) py.PyTuple_New(0) else py.PySequence_Tuple(dirs);
    if (items == null) return null;
    defer pyz.decref(items);
    const allocator = core.memory.allocator;
    const paths = allocator.alloc([]const u8, @intCast(py.PyTuple_Size(items))) catch return py.PyErr_NoMemory();
    defer allocator.free(paths);
    for (paths, 0..) |*path, i| path.* = text(py.PyTuple_GetItem(items, @intCast(i))) orelse return null;
    loader.configure(.{
        .major = toolkit,
        .policy = mode,
        .nvidia_root = if (root != null) std.mem.span(root) else null,
        .directories = paths,
    }) catch |err| return switch (err) {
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
