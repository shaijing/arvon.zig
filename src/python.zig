//! CPython ABI and macro equivalents for the bindings in main.zig.
const py = @import("py");

pub const Object = [*c]py.PyObject;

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

pub const Count = py.Py_ssize_t;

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

const std = @import("std");
const DType = @import("zigo").DType;

pub const Buffer = struct {
    view: py.Py_buffer,
    dtype: DType,

    pub fn acquireStrided(self: *Buffer, obj: Object) bool {
        const v = &self.view;
        if (py.PyObject_GetBuffer(obj, v, py.PyBUF_FORMAT | py.PyBUF_STRIDES) != 0) return false;
        const dtype = if (v.format == null) null else DType.fromFormat(std.mem.span(v.format), v.itemsize);
        if (v.ndim != 1 or dtype == null or v.len < 0 or
            @rem(v.len, v.itemsize) != 0 or (v.len > 0 and v.buf == null))
        {
            self.release();
            py.PyErr_SetString(py.PyExc_TypeError, "expected a 1-D native-endian numeric buffer");
            return false;
        }
        self.dtype = dtype.?;
        return true;
    }

    pub fn acquire(self: *Buffer, obj: Object, raw: ?DType) bool {
        if (raw) |dtype| {
            if (py.PyObject_GetBuffer(obj, &self.view, py.PyBUF_SIMPLE) != 0) return false;
            if (self.view.len < 0 or (self.view.len > 0 and self.view.buf == null)) {
                self.release();
                py.PyErr_SetString(py.PyExc_BufferError, "invalid raw buffer");
                return false;
            }
            self.dtype = dtype;
            return true;
        }
        if (!self.acquireStrided(obj)) return false;
        if (py.PyBuffer_IsContiguous(&self.view, 'C') == 0) {
            self.release();
            py.PyErr_SetString(py.PyExc_BufferError, "expected a C-contiguous buffer");
            return false;
        }
        return true;
    }

    pub fn bytes(self: *const Buffer) []const u8 {
        std.debug.assert(py.PyBuffer_IsContiguous(&self.view, 'C') != 0);
        if (self.view.len == 0) return &.{};
        const data: [*]const u8 = @ptrCast(self.view.buf.?);
        return data[0..@intCast(self.view.len)];
    }

    pub fn release(self: *Buffer) void {
        py.PyBuffer_Release(&self.view);
    }
};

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
