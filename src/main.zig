const array = @import("array.zig");
const py = @import("python.zig");
const zigo = @import("zigo");

const native = py.Module("zigo._native", &.{
    py.unaryMethod("sum_i64", sum, "Sum an Array view or contiguous int64 buffer."),
    py.unaryMethod("sum_squares", sumSquares, "Sum squares of an Array view or contiguous int64 buffer."),
});

export fn PyInit__native() callconv(.c) py.Object {
    const module = native.create();
    if (module == null) return null;
    if (!array.register(module)) {
        py.decref(module);
        return null;
    }
    return module;
}

fn sum(_: py.Object, obj: py.Object) callconv(.c) py.Object {
    return reduce(obj, zigo.sumView);
}

fn sumSquares(_: py.Object, obj: py.Object) callconv(.c) py.Object {
    return reduce(obj, zigo.squaresView);
}

fn reduce(obj: py.Object, comptime operation: anytype) py.Object {
    var buffer: py.IntBuffer = undefined;
    const native_view = array.arrayView(obj);
    const view = native_view orelse blk: {
        if (!buffer.acquire(obj)) return null;
        break :blk zigo.ArrayView.init(buffer.values());
    };
    defer if (native_view == null) buffer.release();
    const result = operation(view) catch return py.overflow("result exceeds signed 64-bit range");
    return py.integer(result);
}
