const tensor = @import("tensor.zig");
const py = @import("py");
const pyz = @import("python.zig");
const Buffer = @import("buffer.zig").Buffer;
const zigo = @import("zigo");

const native = pyz.Module("zigo._native", &.{
    pyz.unaryMethod("sum_i64", sum, "Sum a Tensor view or strided int64 buffer."),
    pyz.unaryMethod("sum_squares", sumSquares, "Sum squares of a Tensor view or strided numeric buffer."),
});

export fn PyInit__native() callconv(.c) pyz.Object {
    const module = native.create();
    if (module == null) return null;
    if (!tensor.register(module)) {
        pyz.decref(module);
        return null;
    }
    return module;
}

fn sum(_: pyz.Object, obj: pyz.Object) callconv(.c) pyz.Object {
    return reduce(obj, .sum);
}

fn sumSquares(_: pyz.Object, obj: pyz.Object) callconv(.c) pyz.Object {
    return reduce(obj, .squares);
}

fn reduce(obj: pyz.Object, comptime operation: zigo.Reduction) pyz.Object {
    var buffer: Buffer = undefined;
    const native_view = tensor.tensorView(obj);
    const view = native_view orelse blk: {
        if (!buffer.acquire(obj, null)) return null;
        break :blk buffer.layout() orelse return null;
    };
    defer if (native_view == null) buffer.release();
    if (operation == .sum and view.dtype != .int64) return pyz.fail(py.PyExc_TypeError, "sum_i64 requires int64");
    return tensor.reduction(view, operation);
}
