//! One dtype policy shared by abstract evaluation, native execution and casting.
const std = @import("std");
const core = @import("../root.zig");
const DType = core.DType;
const Operator = @import("operator.zig").Operator;
const primitives = @import("../ops/primitives.zig");
const AbstractValue = @import("meta.zig").AbstractValue;
const autocast = @import("autocast.zig");

pub const TypePlan = struct {
    lhs: DType,
    rhs: ?DType,
    result: DType,
    accumulator: DType,
};

pub fn reductionType(dtype: DType, op: core.Reduction) DType {
    if (dtype.isComplex() or dtype.isFloat()) return dtype;
    return switch (op) {
        .min, .max => dtype,
        .mean => .float64,
        .sum, .squares => if (dtype.unsigned()) .uint64 else .int64,
    };
}

pub fn unary(comptime op: Operator, dtype: DType) !DType {
    if (op == .neg and dtype == .boolean) return error.InvalidOperation;
    return switch (primitives.definition(op).promotion) {
        .floating => if (dtype.isFloat() or dtype.isComplex()) dtype else .float64,
        .magnitude => switch (dtype) {
            .complex64 => .float32,
            .complex128 => .float64,
            else => dtype,
        },
        else => dtype,
    };
}
pub fn binary(comptime op: Operator, a: DType, b: DType, weak: ?u1) !DType {
    var dtype = if (weak) |i| (if (i == 0) b else a) else a.promote(b);
    if (weak) |i| {
        const kind = if (i == 0) a else b;
        if (dtype == .boolean) dtype = kind;
        if (kind.isComplex() and !dtype.isComplex())
            dtype = if (dtype == .bfloat16 or dtype == .float16 or dtype == .float32) .complex64 else .complex128;
        if (kind.isFloat() and !dtype.isFloat() and !dtype.isComplex()) dtype = .float64;
    }
    if (primitives.definition(op).promotion == .floating and !dtype.isFloat() and !dtype.isComplex()) return .float64;
    if (op == .floor_div and dtype == .boolean) return .int8;
    if ((op == .floor_div and dtype.isComplex()) or (op == .sub and dtype == .boolean)) return error.InvalidOperation;
    return dtype;
}

pub fn matmul(a: DType, b: DType) !DType {
    const dtype = a.promote(b);
    if (dtype == .boolean) return error.InvalidOperation;
    return dtype;
}

pub fn resolve(comptime op: Operator, a: AbstractValue, b: ?AbstractValue, precision: ?DType) !TypePlan {
    const schema = comptime primitives.definition(op);
    if ((schema.arity() == 2) != (b != null)) return error.InvalidOperation;
    const right = if (b) |r| r.meta.dtype else null;
    const cast = try autocast.policy(schema.autocast, a.meta.dtype, right, precision);
    var lhs = cast orelse a.meta.dtype;
    var rhs: ?DType = if (cast) |d| d else right;
    const weak: ?u1 = if (a.weak_type) 0 else if (b != null and b.?.weak_type) 1 else null;
    if (weak != null and (schema.kind != .binary or (a.weak_type and b.?.weak_type))) return error.InvalidOperation;
    const dtype = switch (schema.kind) {
        .binary => try binary(op, lhs, rhs.?, weak),
        .unary => try unary(op, lhs),
        .matmul => try matmul(lhs, rhs.?),
        .reduction => reductionType(lhs, @field(core.Reduction, @tagName(op))),
        .mutation => if (lhs != rhs.?) return error.InvalidCast else lhs,
    };
    if (weak) |i| {
        if (i == 0) lhs = dtype else rhs = dtype;
    }
    const acc: DType = switch (schema.kind) {
        .matmul => if (dtype == .float16 or dtype == .bfloat16) .float32 else dtype,
        .reduction => if (dtype.isComplex()) .complex128 else if (dtype.isFloat()) .float64 else dtype,
        else => dtype,
    };
    return .{ .lhs = lhs, .rhs = rhs, .result = dtype, .accumulator = acc };
}

test "weak operands and low precision accumulation" {
    const a = try AbstractValue.init(.float32, &.{ 4, 4 });
    const w = AbstractValue.scalar(.float64);
    try std.testing.expectEqual(DType.float32, (try resolve(.add, w, a, null)).result);
    try std.testing.expectEqual(DType.float64, (try resolve(.add, a, try AbstractValue.init(.float64, &.{}), null)).result);
    const plan = try resolve(.matmul, a, a, .bfloat16);
    try std.testing.expectEqual(DType.bfloat16, plan.result);
    try std.testing.expectEqual(DType.float32, plan.accumulator);
}
