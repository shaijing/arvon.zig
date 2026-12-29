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

pub fn unaryMethod(name: [:0]const u8, callback: c.PyCFunction, doc: [:0]const u8) c.PyMethodDef {
    return .{ .ml_name = name, .ml_meth = callback, .ml_flags = c.METH_O, .ml_doc = doc };
}

// PEP 3118 codes for signed integers. NumPy uses native long on LP64,
// and can emit an explicit byte order for unaligned views.
fn int64Format(format: [*c]const u8) bool {
    if (format == null) return false;
    const endian = @import("builtin").cpu.arch.endian();
    const code = switch (format[0]) {
        '@', '=' => format + 1,
        '<' => if (endian == .little) format + 1 else return false,
        '>', '!' => if (endian == .big) format + 1 else return false,
        else => format,
    };
    return (code[0] == 'q' or code[0] == 'l') and code[1] == 0;
}

pub const IntBuffer = struct {
    view: c.Py_buffer,

    // Keep the view at a stable address until release: exporters may store
    // shape and stride information inside the Py_buffer itself.
    pub fn acquire(self: *IntBuffer, obj: Object) bool {
        const v = &self.view;
        if (c.PyObject_GetBuffer(obj, v, c.PyBUF_FORMAT | c.PyBUF_STRIDES) != 0) return false;
        if (v.ndim != 1 or v.itemsize != 8 or !int64Format(v.format) or
            v.len < 0 or
            @rem(v.len, 8) != 0 or (v.len > 0 and v.buf == null))
        {
            self.release();
            c.PyErr_SetString(c.PyExc_TypeError, "expected a contiguous 1-D native-endian signed int64 buffer");
            return false;
        }
        if (c.PyBuffer_IsContiguous(v, 'C') == 0) {
            self.release();
            c.PyErr_SetString(c.PyExc_BufferError, "expected a C-contiguous buffer");
            return false;
        }
        return true;
    }

    pub fn values(self: *const IntBuffer) []align(1) const i64 {
        if (self.view.len == 0) return &.{};
        const data: [*]align(1) const i64 = @ptrCast(self.view.buf.?);
        return data[0 .. @as(usize, @intCast(self.view.len)) / 8];
    }

    pub fn release(self: *IntBuffer) void {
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
