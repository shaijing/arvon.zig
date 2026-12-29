const py = @import("py");
const zigo = @import("zigo");

export fn zigo_add(_: [*c]py.PyObject, args: [*c]py.PyObject) [*c]py.PyObject {
    var a: c_longlong = undefined;
    var b: c_longlong = undefined;
    if (py.PyArg_ParseTuple(args, "LL:add", &a, &b) == 0) return null;
    const sum = zigo.add(a, b) catch {
        py.PyErr_SetString(py.PyExc_OverflowError, "sum exceeds signed 64-bit range");
        return null;
    };
    return py.PyLong_FromLongLong(sum);
}
