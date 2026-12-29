//! CPython ABI and macro equivalents for the bindings in main.zig.
const c = @import("py");

pub const Object = [*c]c.PyObject;

// PyObject_HEAD_INIT(NULL) for a statically allocated module definition.
// Use the active Python.h constants, including the static/immortal flags.
fn staticObjectHead() c.PyObject {
    if (@hasDecl(c, "Py_GIL_DISABLED")) {
        return .{
            .ob_flags = c._Py_STATICALLY_ALLOCATED_FLAG,
            .ob_ref_local = c._Py_IMMORTAL_REFCNT_LOCAL,
        };
    }
    const initial = c._Py_STATIC_IMMORTAL_INITIAL_REFCNT;
    return .{ .unnamed_0 = if (@sizeOf(usize) == 8)
        .{ .ob_refcnt_full = initial }
    else
        .{ .ob_refcnt = initial } };
}

pub fn Module(comptime name: [:0]const u8, comptime methods: []const c.PyMethodDef) type {
    return struct {
        // Both tables must outlive the PyInit call. CPython updates m_base.
        var table = methods[0..methods.len].* ++ [_]c.PyMethodDef{.{}};
        var definition: c.PyModuleDef = .{
            // PyModuleDef_HEAD_INIT leaves the other base fields zeroed.
            .m_base = .{ .ob_base = staticObjectHead() },
            .m_name = name,
            .m_size = 0,
            .m_methods = &table,
        };

        pub fn create() Object {
            // PyModule_Create with the full CPython API.
            return c.PyModule_Create2(&definition, c.PYTHON_API_VERSION);
        }
    };
}

pub const Count = c.Py_ssize_t;

pub fn keywords(name: [:0]const u8, callback: c.PyCFunctionWithKeywords, flags: c_int, doc: [:0]const u8) c.PyMethodDef {
    return .{ .ml_name = name, .ml_meth = @ptrCast(callback), .ml_flags = flags | c.METH_VARARGS | c.METH_KEYWORDS, .ml_doc = doc };
}

pub fn keywordNames(comptime names: []const [:0]const u8) [names.len + 1][*c]u8 {
    var result: [names.len + 1][*c]u8 = undefined;
    inline for (names, 0..) |name, i| result[i] = @constCast(name.ptr);
    result[names.len] = null;
    return result;
}

pub fn unaryMethod(name: [:0]const u8, callback: c.PyCFunction, doc: [:0]const u8) c.PyMethodDef {
    return .{ .ml_name = name, .ml_meth = callback, .ml_flags = c.METH_O, .ml_doc = doc };
}

const std = @import("std");
const DType = @import("zigo").DType;

pub const Buffer = struct {
    view: c.Py_buffer,
    dtype: DType,

    pub fn acquireStrided(self: *Buffer, obj: Object) bool {
        const v = &self.view;
        if (c.PyObject_GetBuffer(obj, v, c.PyBUF_FORMAT | c.PyBUF_STRIDES) != 0) return false;
        const dtype = if (v.format == null) null else DType.fromFormat(std.mem.span(v.format), v.itemsize);
        if (v.ndim != 1 or dtype == null or v.len < 0 or
            @rem(v.len, v.itemsize) != 0 or (v.len > 0 and v.buf == null))
        {
            self.release();
            c.PyErr_SetString(c.PyExc_TypeError, "expected a 1-D native-endian numeric buffer");
            return false;
        }
        self.dtype = dtype.?;
        return true;
    }

    pub fn acquire(self: *Buffer, obj: Object, raw: ?DType) bool {
        if (raw) |dtype| {
            if (c.PyObject_GetBuffer(obj, &self.view, c.PyBUF_SIMPLE) != 0) return false;
            if (self.view.len < 0 or (self.view.len > 0 and self.view.buf == null)) {
                self.release();
                c.PyErr_SetString(c.PyExc_BufferError, "invalid raw buffer");
                return false;
            }
            self.dtype = dtype;
            return true;
        }
        if (!self.acquireStrided(obj)) return false;
        if (c.PyBuffer_IsContiguous(&self.view, 'C') == 0) {
            self.release();
            c.PyErr_SetString(c.PyExc_BufferError, "expected a C-contiguous buffer");
            return false;
        }
        return true;
    }

    pub fn bytes(self: *const Buffer) []const u8 {
        std.debug.assert(c.PyBuffer_IsContiguous(&self.view, 'C') != 0);
        if (self.view.len == 0) return &.{};
        const data: [*]const u8 = @ptrCast(self.view.buf.?);
        return data[0..@intCast(self.view.len)];
    }

    pub fn release(self: *Buffer) void {
        c.PyBuffer_Release(&self.view);
    }
};

pub fn integer(value: i64) Object {
    return c.PyLong_FromLongLong(value);
}

pub fn overflow(message: [:0]const u8) Object {
    c.PyErr_SetString(c.PyExc_OverflowError, message);
    return null;
}

pub const decref = c.Py_DecRef;

pub fn noArgs(name: [:0]const u8, callback: c.PyCFunction, doc: [:0]const u8) c.PyMethodDef {
    return .{ .ml_name = name, .ml_meth = callback, .ml_flags = c.METH_NOARGS, .ml_doc = doc };
}

pub fn fail(exception: Object, message: [:0]const u8) Object {
    c.PyErr_SetString(exception, message);
    return null;
}

pub fn notImplemented() Object {
    const result = &c._Py_NotImplementedStruct;
    c.Py_IncRef(result);
    return result;
}
