//! Conversion at the Python boundary. No NumPy headers or imports required.
const py = @import("py");
const pyz = @import("python.zig");
const core = @import("arvon");
const DType = core.DType;
const Object = pyz.Object;

fn name(obj: Object) ?DType {
    var len: pyz.Count = undefined;
    const ptr = py.PyUnicode_AsUTF8AndSize(obj, &len);
    if (ptr == null) return null;
    return DType.parse(ptr[0..@intCast(len)]);
}

pub fn dtype(obj: Object) ?DType {
    if (obj.*.ob_type == &py.PyUnicode_Type) {
        if (name(obj)) |d| return d;
    } else {
        // Python types, NumPy scalar classes and np.dtype instances.
        var native: Object = null;
        const found_native = py.PyObject_GetOptionalAttrString(obj, "isnative", &native);
        if (found_native < 0) return null;
        if (found_native != 0) {
            defer pyz.decref(native);
            if (py.PyObject_IsTrue(native) == 0) {
                py.PyErr_SetString(py.PyExc_TypeError, "dtype must use native byte order");
                return null;
            }
        }
        for ([_][*:0]const u8{ "__name__", "name" }) |attr| {
            var value: Object = null;
            const found = py.PyObject_GetOptionalAttrString(obj, attr, &value);
            if (found < 0) return null;
            if (found == 0) continue;
            defer pyz.decref(value);
            if (value.*.ob_type == &py.PyUnicode_Type) {
                if (name(value)) |d| return d;
            }
        }
    }
    if (py.PyErr_Occurred() == null) py.PyErr_SetString(py.PyExc_TypeError, "unsupported dtype");
    return null;
}

pub fn infer(obj: Object) ?DType {
    const t = obj.*.ob_type;
    if (t == &py.PyBool_Type) return .boolean;
    if (t == &py.PyLong_Type) return .int64;
    if (t == &py.PyFloat_Type) return .float64;
    if (t == &py.PyComplex_Type) return .complex128;
    // A custom type lookup may run Python and change the instance's class.
    const cls = py.PyObject_Type(obj);
    if (cls == null) return null;
    defer pyz.decref(cls);
    if (py.PyObject_HasAttrString(cls, "__complex__") != 0) return .complex128;
    if (py.PyIndex_Check(obj) != 0) return .int64;
    if (py.PyNumber_Check(obj) != 0) return .float64;
    return null;
}

pub fn box(value: anytype) Object {
    const T = @TypeOf(value);
    if (T == core.BFloat16) return py.PyFloat_FromDouble(value.toF64());
    if (comptime core.isComplex(T)) return py.PyComplex_FromDoubles(value.re, value.im);
    if (T == bool) return py.PyBool_FromLong(@intFromBool(value));
    if (@typeInfo(T) == .float) return py.PyFloat_FromDouble(value);
    if (@typeInfo(T).int.signedness == .unsigned) return py.PyLong_FromUnsignedLongLong(value);
    return pyz.integer(value);
}

pub fn unbox(comptime T: type, obj: Object) ?T {
    if (comptime core.isComplex(T)) {
        const value = py.PyComplex_AsCComplex(obj);
        if (py.PyErr_Occurred() != null) return null;
        return .{ .re = @floatCast(value.real), .im = @floatCast(value.imag) };
    }
    if (T == bool) {
        const truth = py.PyObject_IsTrue(obj);
        return if (truth < 0) null else truth != 0;
    }
    if (T == core.BFloat16 and obj.*.ob_type == &py.PyLong_Type) {
        // Avoid intermediate binary64 rounding for the full int64/uint64 range.
        var overflow: c_int = 0;
        const signed = py.PyLong_AsLongLongAndOverflow(obj, &overflow);
        if (py.PyErr_Occurred() != null) return null;
        if (overflow == 0) return T.fromInt(signed);
        if (overflow > 0) {
            const unsigned = py.PyLong_AsUnsignedLongLong(obj);
            if (py.PyErr_Occurred() == null) return T.fromInt(unsigned);
            if (py.PyErr_ExceptionMatches(py.PyExc_OverflowError) == 0) return null;
            py.PyErr_Clear();
        }
    }
    if (T == core.BFloat16 or @typeInfo(T) == .float or py.PyIndex_Check(obj) == 0) {
        const value = py.PyFloat_AsDouble(obj);
        if (value == -1 and py.PyErr_Occurred() != null) return null;
        return checked(T, value);
    }
    if (@typeInfo(T).int.signedness == .unsigned) {
        const index = py.PyNumber_Index(obj);
        if (index == null) return null;
        defer pyz.decref(index);
        const value = py.PyLong_AsUnsignedLongLong(index);
        if (value == @import("std").math.maxInt(u64) and py.PyErr_Occurred() != null) return null;
        return checked(T, value);
    }
    const value = py.PyLong_AsLongLong(obj);
    if (value == -1 and py.PyErr_Occurred() != null) return null;
    return checked(T, value);
}

fn checked(comptime T: type, value: anytype) ?T {
    return core.cast(T, value) catch {
        _ = pyz.overflow("value outside dtype range");
        return null;
    };
}
