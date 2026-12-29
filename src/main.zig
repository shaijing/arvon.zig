const py = @import("python.zig");
const zigo = @import("zigo");

const native = py.Module("zigo._native", &.{
    py.fastMethod("add", add, "Add two signed 64-bit integers."),
    py.unaryMethod("sum_i64", sum, "Sum a contiguous signed int64 buffer."),
    py.unaryMethod("sum_squares", sumSquares, "Sum squares of a contiguous signed int64 buffer."),
});

export fn PyInit__native() callconv(.c) py.Object {
    return native.create();
}

fn add(_: py.Object, args: py.Args, count: py.Count) callconv(.c) py.Object {
    const a, const b = py.parseIntPair(args, count, "add") orelse return null;
    const result = zigo.add(a, b) catch return py.overflow("sum exceeds signed 64-bit range");
    return py.integer(result);
}

fn sum(_: py.Object, obj: py.Object) callconv(.c) py.Object {
    return reduce(obj, zigo.sum);
}

fn sumSquares(_: py.Object, obj: py.Object) callconv(.c) py.Object {
    return reduce(obj, zigo.sumSquares);
}

fn reduce(obj: py.Object, comptime operation: anytype) py.Object {
    var buffer: py.IntBuffer = undefined;
    if (!buffer.acquire(obj)) return null;
    defer buffer.release();
    const result = operation(buffer.values()) catch return py.overflow("result exceeds signed 64-bit range");
    return py.integer(result);
}
