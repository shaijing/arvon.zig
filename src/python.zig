//! Generic CPython ABI helpers and equivalents of Python.h macros.
const py = @import("py");

pub const Object = [*c]py.PyObject;
pub const Count = py.Py_ssize_t;

// PyObject_HEAD_INIT(NULL) for a statically allocated module definition.
// Use the active Python.h constants, including the static/immortal flags.
fn staticObjectHead() py.PyObject {
    if (@hasDecl(py, "Py_GIL_DISABLED")) {
        return .{
            .ob_flags = py._Py_STATICALLY_ALLOCATED_FLAG,
            .ob_ref_local = py._Py_IMMORTAL_REFCNT_LOCAL,
        };
    }
    const initial = py._Py_STATIC_IMMORTAL_INITIAL_REFCNT;
    return .{ .unnamed_0 = if (@sizeOf(usize) == 8)
        .{ .ob_refcnt_full = initial }
    else
        .{ .ob_refcnt = initial } };
}

pub fn Module(comptime name: [:0]const u8, comptime methods: []const py.PyMethodDef) type {
    return struct {
        // Both tables must outlive the PyInit call. CPython updates m_base.
        var table = methods[0..methods.len].* ++ [_]py.PyMethodDef{.{}};
        var definition: py.PyModuleDef = .{
            // PyModuleDef_HEAD_INIT leaves the other base fields zeroed.
            .m_base = .{ .ob_base = staticObjectHead() },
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
    const result = &py._Py_NotImplementedStruct;
    py.Py_IncRef(result);
    return result;
}
