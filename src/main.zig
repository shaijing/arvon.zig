const tensor = @import("tensor.zig");
const py = @import("python.zig");
const zigo = @import("zigo");

const native = py.Module("zigo._native", &.{
    py.unaryMethod("sum_i64", sum, "Sum a Tensor view or contiguous int64 buffer."),
    py.unaryMethod("sum_squares", sumSquares, "Sum squares of a Tensor view or contiguous numeric buffer."),
});

export fn PyInit__native() callconv(.c) py.Object {
    const module = native.create();
    if (module == null) return null;
    if (!tensor.register(module)) {
        py.decref(module);
        return null;
    }
    return module;
}

fn sum(_: py.Object, obj: py.Object) callconv(.c) py.Object {
    return reduce(obj, .sum);
}

fn sumSquares(_: py.Object, obj: py.Object) callconv(.c) py.Object {
    return reduce(obj, .squares);
}

fn reduce(obj: py.Object, comptime operation: zigo.Reduction) py.Object {
    var buffer: py.Buffer = undefined;
    const native_view = tensor.tensorView(obj);
    const view = native_view orelse blk: {
        if (!buffer.acquire(obj, null)) return null;
        break :blk zigo.TensorView.fromBytes(buffer.bytes(), buffer.dtype);
    };
    defer if (native_view == null) buffer.release();
    if (operation == .sum and view.dtype != .int64) return py.fail(@import("py").PyExc_TypeError, "sum_i64 requires int64");
    return tensor.reduction(view, operation);
}
