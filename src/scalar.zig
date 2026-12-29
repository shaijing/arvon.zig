//! Conversion at the Python boundary. No NumPy headers or imports required.
const c = @import("py");
const py = @import("python.zig");
const core = @import("zigo");
const DType = core.DType;
const Object = py.Object;

fn name(obj: Object) ?DType {
    var len: py.Count = undefined;
    const ptr = c.PyUnicode_AsUTF8AndSize(obj, &len);
    if (ptr == null) return null;
    return DType.parse(ptr[0..@intCast(len)]);
}

pub fn dtype(obj: Object) ?DType {
    if (obj.*.ob_type == &c.PyUnicode_Type) {
        if (name(obj)) |d| return d;
    } else {
        // Python types, NumPy scalar classes and np.dtype instances.
        var native: Object = null;
        const found_native = c.PyObject_GetOptionalAttrString(obj, "isnative", &native);
        if (found_native < 0) return null;
        if (found_native != 0) {
            defer py.decref(native);
            if (c.PyObject_IsTrue(native) == 0) {
                c.PyErr_SetString(c.PyExc_TypeError, "dtype must use native byte order");
                return null;
            }
        }
        for ([_][*:0]const u8{ "__name__", "name" }) |attr| {
            var value: Object = null;
            const found = c.PyObject_GetOptionalAttrString(obj, attr, &value);
            if (found < 0) return null;
            if (found == 0) continue;
            defer py.decref(value);
            if (value.*.ob_type == &c.PyUnicode_Type) {
                if (name(value)) |d| return d;
            }
        }
    }
    if (c.PyErr_Occurred() == null) c.PyErr_SetString(c.PyExc_TypeError, "unsupported dtype");
    return null;
}

pub fn infer(obj: Object) ?DType {
    const t = obj.*.ob_type;
    if (t == &c.PyBool_Type) return .boolean;
    if (t == &c.PyLong_Type) return .int64;
    if (t == &c.PyFloat_Type) return .float64;
    if (t == &c.PyComplex_Type) return .complex128;
    // A custom type lookup may run Python code and mutate the input list.
    c.Py_IncRef(obj);
    defer py.decref(obj);
    if (c.PyObject_HasAttrString(@ptrCast(t), "__complex__") != 0) return .complex128;
    if (c.PyIndex_Check(obj) != 0) return .int64;
    if (c.PyNumber_Check(obj) != 0) return .float64;
    return null;
}

pub fn box(value: anytype) Object {
    const T = @TypeOf(value);
    if (T == core.BFloat16) return c.PyFloat_FromDouble(value.toF64());
    if (comptime core.isComplex(T)) return c.PyComplex_FromDoubles(value.re, value.im);
    if (T == bool) return c.PyBool_FromLong(@intFromBool(value));
    if (@typeInfo(T) == .float) return c.PyFloat_FromDouble(value);
    if (@typeInfo(T).int.signedness == .unsigned) return c.PyLong_FromUInt64(value);
    return py.integer(value);
}

pub fn unbox(comptime T: type, obj: Object) ?T {
    if (comptime core.isComplex(T)) {
        const value = c.PyComplex_AsCComplex(obj);
        if (c.PyErr_Occurred() != null) return null;
        return .{ .re = @floatCast(value.real), .im = @floatCast(value.imag) };
    }
    if (T == bool) {
        const truth = c.PyObject_IsTrue(obj);
        return if (truth < 0) null else truth != 0;
    }
    if (T == core.BFloat16 and obj.*.ob_type == &c.PyLong_Type) {
        // Avoid intermediate binary64 rounding for the full int64/uint64 range.
        var overflow: c_int = 0;
        const signed = c.PyLong_AsLongLongAndOverflow(obj, &overflow);
        if (c.PyErr_Occurred() != null) return null;
        if (overflow == 0) return T.fromInt(signed);
        if (overflow > 0) {
            const unsigned = c.PyLong_AsUnsignedLongLong(obj);
            if (c.PyErr_Occurred() == null) return T.fromInt(unsigned);
            if (c.PyErr_ExceptionMatches(c.PyExc_OverflowError) == 0) return null;
            c.PyErr_Clear();
        }
    }
    if (T == core.BFloat16 or @typeInfo(T) == .float or c.PyIndex_Check(obj) == 0) {
        const value = c.PyFloat_AsDouble(obj);
        if (value == -1 and c.PyErr_Occurred() != null) return null;
        return checked(T, value);
    }
    if (@typeInfo(T).int.signedness == .unsigned) {
        const index = c.PyNumber_Index(obj);
        if (index == null) return null;
        defer py.decref(index);
        const value = c.PyLong_AsUnsignedLongLong(index);
        if (value == @import("std").math.maxInt(u64) and c.PyErr_Occurred() != null) return null;
        return checked(T, value);
    }
    var value: i64 = undefined;
    if (c.PyLong_AsInt64(obj, &value) != 0) return null;
    return checked(T, value);
}

fn checked(comptime T: type, value: anytype) ?T {
    return core.cast(T, value) catch {
        _ = py.overflow("value outside dtype range");
        return null;
    };
}
