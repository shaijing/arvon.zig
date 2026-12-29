//! Abstract values are independent of storage, stride, and writability.
const std = @import("std");
const DType = @import("../dtype.zig").DType;
pub const TensorMeta = @import("../core/shape.zig").TensorMeta;
pub const AbstractValue = struct {
    meta: TensorMeta,
    weak_type: bool = false,

    pub fn init(dtype: DType, dims: []const isize) !AbstractValue {
        return .{ .meta = try TensorMeta.init(dtype, dims) };
    }

    pub fn scalar(dtype: DType) AbstractValue {
        return .{ .meta = .{ .dtype = dtype, .shape = .{} }, .weak_type = true };
    }
};

pub inline fn abstractify(value: anytype) AbstractValue {
    return switch (@TypeOf(value)) {
        AbstractValue => value,
        TensorMeta => .{ .meta = value },
        else => .{ .meta = value.meta() },
    };
}

test "abstractification keeps strong zero-dimensional tensors distinct" {
    const t = abstractify(try TensorMeta.init(.float64, &.{}));
    const s = AbstractValue.scalar(.float64);
    try std.testing.expect(t.meta.eql(&s.meta));
    try std.testing.expect(!t.weak_type and s.weak_type);
}
