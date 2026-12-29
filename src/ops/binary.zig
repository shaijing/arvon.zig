//! Logical broadcasting. Expanding physical strides belongs to prepare().
const std = @import("std");
const Shape = @import("../core/shape.zig").Shape;

pub fn infer(a: *const Shape, b: *const Shape, inplace: bool) !Shape {
    if (std.mem.eql(isize, a.dims(), b.dims())) return a.*;
    if (!inplace) return Shape.broadcast(a.dims(), b.dims());
    if (!Shape.canBroadcastTo(b.dims(), a.dims())) return error.IncompatibleShape;
    return a.*;
}
