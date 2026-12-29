//! The logical type seen by primitive inference, without layout or storage.
const std = @import("std");
const Shape = @import("../core/shape.zig").Shape;
const DType = @import("../dtype.zig").DType;

pub const AbstractValue = struct {
    shape: Shape,
    dtype: DType,
    weak_type: bool = false,

    pub fn scalar(dtype: DType) AbstractValue {
        return .{ .shape = .{}, .dtype = dtype, .weak_type = true };
    }

    pub fn init(dtype: DType, values: []const isize) error{Overflow}!AbstractValue {
        _ = Shape.count(values, dtype.width()) orelse return error.Overflow;
        var shape = Shape{ .rank = values.len };
        @memcpy(shape.axes[0..values.len], values);
        return .{ .dtype = dtype, .shape = shape };
    }

    pub fn dims(self: *const AbstractValue) []const isize {
        return self.shape.dims();
    }

    pub fn eql(self: *const AbstractValue, other: *const AbstractValue) bool {
        return self.weak_type == other.weak_type and self.dtype == other.dtype and std.mem.eql(isize, self.dims(), other.dims());
    }
};

test "a weak scalar is distinct from a strong rank-zero tensor" {
    const strong = try AbstractValue.init(.float64, &.{});
    const weak = AbstractValue.scalar(.float64);
    try std.testing.expect(!strong.eql(&weak));
    try std.testing.expectError(error.Overflow, AbstractValue.init(.float64, &.{std.math.maxInt(isize)}));
}
