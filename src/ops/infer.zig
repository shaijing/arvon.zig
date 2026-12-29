//! Shared abstract evaluation. This module never constructs or reads a view.
const std = @import("std");
const core = @import("../root.zig");
const Shape = core.Shape;
const ids = @import("../dispatch/operator.zig");
const promotion = @import("../dispatch/promotion.zig");
const Value = @import("../dispatch/meta.zig").AbstractValue;
const binary = @import("binary.zig");
const matmul = @import("matmul.zig");
const reduction = @import("reduction.zig");

pub const Policy = struct {
    mode: ids.Mode = .functional,
    precision: ?core.DType = null,
};
pub const ReductionAttrs = struct { axes: [Shape.max_rank]bool = @splat(true), keep: bool = false };
pub const Result = struct { result: Value, types: promotion.TypePlan };

pub inline fn infer(comptime op: ids.Operator, a: Value, b: ?Value, attrs: ReductionAttrs, policy: Policy) !Result {
    const schema = comptime @import("primitives.zig").definition(op);
    switch (policy.mode) {
        .functional => if (schema.effects != .pure) return error.InvalidOperation,
        .inplace => if (!schema.supports_inplace or a.weak_type) return error.InvalidOperation,
        .out => if (!schema.supports_out) return error.InvalidOperation,
    }
    const types = try promotion.resolve(op, a, b, policy.precision);
    const lhs = a.meta.dims();
    const shape = switch (schema.kind) {
        .binary => try binary.infer(&a.meta.shape, &b.?.meta.shape, policy.mode == .inplace),
        .unary => a.meta.shape,
        .reduction => try reduction.infer(lhs, @field(core.Reduction, @tagName(op)), attrs.axes, attrs.keep),
        .matmul => try matmul.infer(lhs, b.?.meta.dims()),
        .mutation => blk: {
            const rhs = b.?.meta.dims();
            if (op == .fill and Shape.count(rhs, 1) != 1) return error.InvalidOperation;
            if (!Shape.canBroadcastTo(rhs, lhs)) return error.IncompatibleShape;
            break :blk a.meta.shape;
        },
    };
    _ = Shape.count(shape.dims(), types.result.width()) orelse return error.Overflow;
    return .{ .result = .{ .meta = .{ .shape = shape, .dtype = types.result } }, .types = types };
}

test "typed primitive inference without storage" {
    const P = @import("../dispatch/registry.zig").definition(.matmul);
    const a = try Value.init(.float32, &.{ 2, 1, 4, 0 });
    const b = try Value.init(.float32, &.{ 3, 0, 6 });
    const out = try P.infer(.{ .lhs = a, .rhs = b }, .{}, .{ .precision = .bfloat16 });
    try std.testing.expectEqualSlices(isize, &.{ 2, 3, 4, 6 }, out.result.meta.dims());
    try std.testing.expectEqual(core.DType.bfloat16, out.result.meta.dtype);
    try std.testing.expectError(error.IncompatibleShape, P.infer(.{ .lhs = a, .rhs = a }, .{}, .{}));
}
