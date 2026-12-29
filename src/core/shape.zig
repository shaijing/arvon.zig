//! Logical sizes only. No addresses, strides, backends or Python types.
const std = @import("std");
const DType = @import("../dtype.zig").DType;

pub const Shape = extern struct {
    pub const max_rank = 32;
    pub const Axes = [max_rank]isize;
    pub const zeros: Axes = @splat(0);

    rank: usize = 0,
    axes: Axes = zeros,

    pub fn init(values: []const isize) error{Overflow}!Shape {
        _ = count(values, 1) orelse return error.Overflow;
        var shape = Shape{ .rank = values.len };
        @memcpy(shape.axes[0..values.len], values);
        return shape;
    }

    pub fn dims(self: *const Shape) []const isize {
        return self.axes[0..self.rank];
    }

    // Even an empty array needs representable strides on every non-empty axis.
    pub fn count(values: []const isize, width: usize) ?usize {
        if (values.len > max_rank or width == 0) return null;
        var n: usize = 1;
        var empty = false;
        for (values) |d| {
            if (d < 0) return null;
            if (d == 0) empty = true;
            n = std.math.mul(usize, n, @intCast(@max(d, 1))) catch return null;
            if (n > std.math.maxInt(isize) / width) return null;
        }
        return if (empty) 0 else n;
    }

    pub fn canBroadcastTo(src: []const isize, target: []const isize) bool {
        if (src.len > target.len) return false;
        for (src, target[target.len - src.len ..]) |x, y| {
            if (x != 1 and x != y) return false;
        }
        return true;
    }

    pub fn broadcast(a: []const isize, b: []const isize) error{ IncompatibleShape, Overflow }!Shape {
        const rank = @max(a.len, b.len);
        if (rank > max_rank) return error.Overflow;
        var shape = Shape{ .rank = rank };
        for (0..rank) |i| {
            const x = if (i < a.len) a[a.len - 1 - i] else 1;
            const y = if (i < b.len) b[b.len - 1 - i] else 1;
            if (x != y and x != 1 and y != 1) return error.IncompatibleShape;
            shape.axes[rank - 1 - i] = if (x == 1) y else x;
        }
        _ = count(shape.dims(), 1) orelse return error.Overflow;
        return shape;
    }
};

pub const TensorMeta = extern struct {
    shape: Shape,
    dtype: DType,

    pub fn init(dtype: DType, values: []const isize) error{Overflow}!TensorMeta {
        _ = Shape.count(values, dtype.width()) orelse return error.Overflow;
        var shape = Shape{ .rank = values.len };
        @memcpy(shape.axes[0..values.len], values);
        return .{ .dtype = dtype, .shape = shape };
    }

    pub fn dims(self: *const TensorMeta) []const isize {
        return self.shape.dims();
    }

    pub fn eql(self: *const TensorMeta, other: *const TensorMeta) bool {
        return self.dtype == other.dtype and std.mem.eql(isize, self.dims(), other.dims());
    }
};

test "broadcast aligns trailing dimensions, preserving zero and scalar rank" {
    const z = try Shape.broadcast(&.{ 0, 1, 3 }, &.{ 4, 3 });
    try std.testing.expectEqualSlices(isize, &.{ 0, 4, 3 }, z.dims());
    try std.testing.expectEqual(0, Shape.count(z.dims(), 8).?);
    try std.testing.expectEqual(1, Shape.count(&.{}, 8).?);
    try std.testing.expectError(error.IncompatibleShape, Shape.broadcast(&.{0}, &.{2}));
    try std.testing.expectError(error.Overflow, TensorMeta.init(.float64, &.{std.math.maxInt(isize)}));
    try std.testing.expectError(error.Overflow, Shape.init(&(@as([33]isize, @splat(1)))));
}
