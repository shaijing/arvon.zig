//! Shared abstract evaluation. This module never constructs or reads a view.
const std = @import("std");
const DType = @import("../dtype.zig").DType;
const Shape = @import("../core/shape.zig").Shape;
const ids = @import("../dispatch/primitive.zig");
const promotion = @import("../dispatch/promotion.zig");
const Value = @import("../dispatch/abstract.zig").AbstractValue;
const matmul = @import("matmul.zig");
const reduction = @import("reduction.zig");

pub const Policy = struct {
    mode: ids.Mode = .functional,
    precision: ?DType = null,
    /// Caller-owned backing for inferred ranks above the inline limit.
    spill: ?*Shape.Axes = null,
};
pub const ReductionAttrs = struct { axes: [Shape.max_rank]bool = @splat(true), keep: bool = false };

fn resultShape(input: *const Shape, spill: ?*Shape.Axes) !Shape {
    if (input.rank <= Shape.inline_rank) return input.*;
    if (spill == null) return error.Overflow;
    return Shape.copy(input.dims(), spill);
}

fn binaryShape(a: *const Shape, b: *const Shape, inplace: bool, spill: ?*Shape.Axes) !Shape {
    if (std.mem.eql(isize, a.dims(), b.dims())) return resultShape(a, spill);
    if (!inplace) return Shape.broadcast(a.dims(), b.dims(), spill);
    if (!Shape.canBroadcastTo(b.dims(), a.dims())) return error.IncompatibleShape;
    return resultShape(a, spill);
}

/// Bind the operator, arity and attribute set once. Promotion and shape
/// inference consume this same signature without optional operand adapters.
pub fn Primitive(comptime op: ids.Operator) type {
    return struct {
        pub const id = op;
        pub const schema = ids.get(op);
        pub const arity = schema.arity();
        pub const Inputs = [arity]Value;
        pub const Result = struct { result: Value, types: promotion.TypePlan(arity) };
        pub const Attrs = if (schema.kind == .reduction) ReductionAttrs else struct {};

        pub inline fn infer(inputs: Inputs, attrs: Attrs, policy: Policy) !Result {
            if (!schema.supports(policy.mode)) return error.InvalidOperation;
            if (comptime schema.arity() == 2) {
                if (policy.mode == .inplace and inputs[0].weak_type) return error.InvalidOperation;
            }
            const types = try promotion.resolve(schema, &inputs, policy.precision);
            const shape = switch (schema.kind) {
                .binary => try binaryShape(&inputs[0].shape, &inputs[1].shape, policy.mode == .inplace, policy.spill),
                .unary => try resultShape(&inputs[0].shape, policy.spill),
                .reduction => try reduction.infer(inputs[0].dims(), id, attrs.axes, attrs.keep, policy.spill),
                .matmul => try matmul.infer(inputs[0].dims(), inputs[1].dims(), policy.spill),
                .mutation => blk: {
                    const rhs = inputs[1].dims();
                    if (id == .fill and Shape.count(rhs, 1) != 1) return error.InvalidOperation;
                    if (!Shape.canBroadcastTo(rhs, inputs[0].dims())) return error.IncompatibleShape;
                    break :blk try resultShape(&inputs[0].shape, policy.spill);
                },
            };
            _ = Shape.count(shape.dims(), types.result.width()) orelse return error.Overflow;
            return .{ .result = .{ .shape = shape, .dtype = types.result }, .types = types };
        }
    };
}
