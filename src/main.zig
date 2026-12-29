const py = @import("python.zig");
const zigo = @import("zigo");

const native = py.Module("zigo._native", &.{
    py.method("add", add, "Add two signed 64-bit integers."),
});

export fn PyInit__native() callconv(.c) py.Object {
    return native.create();
}

fn add(_: py.Object, args: py.Object) callconv(.c) py.Object {
    const a, const b = py.parseIntPair(args, "add") orelse return null;
    const sum = zigo.add(a, b) catch return py.overflow("sum exceeds signed 64-bit range");
    return py.integer(sum);
}
