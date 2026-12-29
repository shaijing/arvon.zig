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

pub const Args = [*c]const Object;
pub const Count = c.Py_ssize_t;

pub fn fastMethod(name: [:0]const u8, callback: c.PyCFunctionFast, doc: [:0]const u8) c.PyMethodDef {
    // PyMethodDef stores all callback signatures in the same slot.
    return .{ .ml_name = name, .ml_meth = @ptrCast(callback), .ml_flags = c.METH_FASTCALL, .ml_doc = doc };
}

pub fn unaryMethod(name: [:0]const u8, callback: c.PyCFunction, doc: [:0]const u8) c.PyMethodDef {
    return .{ .ml_name = name, .ml_meth = callback, .ml_flags = c.METH_O, .ml_doc = doc };
}

pub fn parseIntPair(args: Args, count: Count, comptime name: []const u8) ?[2]i64 {
    if (count != 2) {
        c.PyErr_SetString(c.PyExc_TypeError, name ++ "() takes exactly two positional arguments");
        return null;
    }
    const a = c.PyLong_AsLongLong(args[0]);
    if (a == -1 and c.PyErr_Occurred() != null) return null;
    const b = c.PyLong_AsLongLong(args[1]);
    if (b == -1 and c.PyErr_Occurred() != null) return null;
    return .{ a, b };
}

pub const IntBuffer = struct {
    view: c.Py_buffer,

    // Keep the view at a stable address until release: exporters may store
    // shape and stride information inside the Py_buffer itself.
    pub fn acquire(self: *IntBuffer, obj: Object) bool {
        const v = &self.view;
        if (c.PyObject_GetBuffer(obj, v, c.PyBUF_FORMAT | c.PyBUF_C_CONTIGUOUS) != 0) return false;
        if (v.ndim != 1 or v.itemsize != 8 or v.format == null or
            v.format[0] != 'q' or v.format[1] != 0 or v.len < 0 or
            @rem(v.len, 8) != 0 or (v.len > 0 and v.buf == null))
        {
            self.release();
            c.PyErr_SetString(c.PyExc_TypeError, "expected a contiguous 1-D signed int64 buffer (format 'q')");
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
