//! Generic CPython ABI helpers and equivalents of Python.h macros.
const std = @import("std");
const py = @import("py");

pub const Object = [*c]py.PyObject;
pub const Count = py.Py_ssize_t;
pub const free_threaded = @hasDecl(py, "Py_GIL_DISABLED");

/// PyMutex parks contending threads with their Python thread state detached.
/// In a regular build callers already hold the GIL.
pub const Mutex = struct {
    raw: if (free_threaded) py.PyMutex else void = if (free_threaded) .{} else {},

    pub fn lock(self: *Mutex) void {
        if (free_threaded) py.PyMutex_Lock(&self.raw);
    }

    pub fn unlock(self: *Mutex) void {
        if (free_threaded) py.PyMutex_Unlock(&self.raw);
    }
};

/// Use the native fast path while attached. A blocking wait must let
/// CPython stop the world for GC, even on a free-threaded interpreter.
pub const RwLock = struct {
    pub const Mode = enum { shared, exclusive };
    const io = std.Io.Threaded.global_single_threaded.io();
    raw: if (free_threaded) std.Io.RwLock else void = if (free_threaded) .init else {},

    pub fn lock(self: *RwLock, mode: Mode) void {
        if (!free_threaded) return;
        const acquired = switch (mode) {
            .shared => self.raw.tryLockShared(io),
            .exclusive => self.raw.tryLock(io),
        };
        if (acquired) return;
        const state = py.PyEval_SaveThread();
        defer py.PyEval_RestoreThread(state);
        switch (mode) {
            .shared => self.raw.lockSharedUncancelable(io),
            .exclusive => self.raw.lockUncancelable(io),
        }
    }

    pub fn unlock(self: *RwLock, mode: Mode) void {
        if (!free_threaded) return;
        switch (mode) {
            .shared => self.raw.unlockShared(io),
            .exclusive => self.raw.unlock(io),
        }
    }
};

/// Opt in only after all shared extension state is safe without the GIL.
pub fn declareGilNotUsed(module: Object) bool {
    if (!free_threaded) return true;
    return py.PyUnstable_Module_SetGIL(module, py.Py_MOD_GIL_NOT_USED) == 0;
}

/// Equivalent of PyObject_TypeCheck without inlining CPython's private
/// atomic helpers. Pin a potentially mutable heap type during the lookup.
pub fn typeCheck(obj: Object, expected: [*c]py.PyTypeObject) bool {
    const cls = py.PyObject_Type(obj);
    if (cls == null) return false;
    defer decref(cls);
    return py.PyType_IsSubtype(@ptrCast(cls), expected) != 0;
}

pub fn Module(comptime name: [:0]const u8, comptime methods: []const py.PyMethodDef) type {
    return struct {
        // Both tables must outlive the PyInit call. CPython updates m_base.
        var table = methods[0..methods.len].* ++ [_]py.PyMethodDef{.{}};
        var definition: py.PyModuleDef = .{
            .m_base = py.pyz_module_head,
            .m_name = name,
            .m_size = 0,
            .m_methods = &table,
        };

        pub fn create() Object {
            // PyModule_Create with the full CPython API.
            return py.PyModule_Create2(&definition, py.PYTHON_API_VERSION);
        }
    };
}

pub fn keywords(name: [:0]const u8, callback: py.PyCFunctionWithKeywords, flags: c_int, doc: [:0]const u8) py.PyMethodDef {
    return .{ .ml_name = name, .ml_meth = @ptrCast(callback), .ml_flags = flags | py.METH_VARARGS | py.METH_KEYWORDS, .ml_doc = doc };
}

pub fn keywordNames(comptime names: []const [:0]const u8) [names.len + 1][*c]u8 {
    var result: [names.len + 1][*c]u8 = undefined;
    inline for (names, 0..) |name, i| result[i] = @constCast(name.ptr);
    result[names.len] = null;
    return result;
}

pub fn unaryMethod(name: [:0]const u8, callback: py.PyCFunction, doc: [:0]const u8) py.PyMethodDef {
    return .{ .ml_name = name, .ml_meth = callback, .ml_flags = py.METH_O, .ml_doc = doc };
}

pub fn integer(value: i64) Object {
    return py.PyLong_FromLongLong(value);
}

pub fn overflow(message: [:0]const u8) Object {
    py.PyErr_SetString(py.PyExc_OverflowError, message);
    return null;
}

pub const decref = py.Py_DecRef;

pub fn noArgs(name: [:0]const u8, callback: py.PyCFunction, doc: [:0]const u8) py.PyMethodDef {
    return .{ .ml_name = name, .ml_meth = callback, .ml_flags = py.METH_NOARGS, .ml_doc = doc };
}

pub fn fail(exception: Object, message: [:0]const u8) Object {
    py.PyErr_SetString(exception, message);
    return null;
}

pub fn notImplemented() Object {
    return py.Py_NewRef(py.Py_NotImplemented());
}
