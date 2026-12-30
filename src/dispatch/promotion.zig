//! One dtype policy shared by abstract evaluation, native execution and casting.
const std = @import("std");
const DType = @import("../dtype.zig").DType;
const Operator = @import("primitive.zig").Operator;
const catalog = @import("primitive.zig");
const Schema = catalog.Schema;
const AbstractValue = @import("abstract.zig").AbstractValue;
const autocast = @import("autocast.zig");

/// A checked integer reduction may use wider registers than any storage dtype.
pub const Precision = union(enum) {
    dtype: DType,
    int128,

    pub fn name(self: Precision) [:0]const u8 {
        return switch (self) {
            .int128 => "int128",
            .dtype => |d| d.name(),
        };
    }
};

pub fn TypePlan(comptime n: usize) type {
    return struct {
        inputs: [n]DType,
        compute: Precision,
        accumulator: ?Precision,
        result: DType,
        weak: ?usize,
    };
}

pub fn computeType(comptime op: Operator, input: DType, output: DType) Precision {
    switch (catalog.get(op).kind) {
        .matmul => return .{ .dtype = accumulator(.matmul, output) },
        .reduction => {
            if (input.isFloat() or input.isComplex()) return .{ .dtype = accumulator(.reduction, input) };
            if (op == .min or op == .max) return .{ .dtype = input };
            if (op == .squares and input == .int64) return .{ .dtype = .int64 };
            return .int128;
        },
        .mutation => return .{ .dtype = input },
        .unary => if (input.isComplex()) return .{ .dtype = input },
        .binary => {},
    }
    return .{ .dtype = if (output == .float16 or output == .bfloat16) .float32 else output };
}

pub fn reductionType(dtype: DType, comptime op: Operator) DType {
    if (dtype.isComplex() or dtype.isFloat()) return dtype;
    return switch (op) {
        .min, .max => dtype,
        .mean => .float64,
        .sum, .squares => if (dtype.unsigned()) .uint64 else .int64,
        else => @compileError("expected reduction operator"),
    };
}

pub fn unary(comptime schema: Schema, dtype: DType) !DType {
    if (schema.kind != .unary) @compileError("expected unary operator");
    if (schema.operator() == .neg and dtype == .boolean) return error.InvalidOperation;
    return switch (schema.promotion) {
        .floating => if (dtype.isFloat() or dtype.isComplex()) dtype else .float64,
        .magnitude => switch (dtype) {
            .complex64 => .float32,
            .complex128 => .float64,
            else => dtype,
        },
        else => dtype,
    };
}

fn binary(comptime schema: Schema, a: DType, b: DType, weak: ?u1) !DType {
    const op = schema.operator();
    var dtype = if (weak) |i| (if (i == 0) b else a) else a.promote(b);
    if (weak) |i| {
        const kind = if (i == 0) a else b;
        if (dtype == .boolean) dtype = kind;
        if (kind.isComplex() and !dtype.isComplex())
            dtype = if (dtype == .bfloat16 or dtype == .float16 or dtype == .float32) .complex64 else .complex128;
        if (kind.isFloat() and !dtype.isFloat() and !dtype.isComplex()) dtype = .float64;
    }
    if (schema.promotion == .floating and !dtype.isFloat() and !dtype.isComplex()) return .float64;
    if (op == .floor_div and dtype == .boolean) return .int8;
    if ((op == .floor_div and dtype.isComplex()) or (op == .sub and dtype == .boolean)) return error.InvalidOperation;
    return dtype;
}

pub fn matmul(a: DType, b: DType) !DType {
    const dtype = a.promote(b);
    if (dtype == .boolean) return error.InvalidOperation;
    return dtype;
}

pub fn accumulator(comptime kind: @import("primitive.zig").Kind, dtype: DType) DType {
    return switch (kind) {
        .matmul => if (dtype == .float16 or dtype == .bfloat16) .float32 else dtype,
        .reduction => if (dtype.isComplex()) .complex128 else if (dtype.isFloat()) .float64 else dtype,
        else => dtype,
    };
}

pub inline fn resolve(comptime schema: Schema, inputs: *const [schema.arity()]AbstractValue, precision: ?DType) !TypePlan(schema.arity()) {
    const pair = comptime schema.arity() == 2;
    const left = &inputs[0];
    const right = if (pair) inputs[1].dtype else null;
    const weak_right = pair and inputs[1].weak_type;
    if ((left.weak_type or weak_right) and (schema.kind != .binary or (left.weak_type and weak_right)))
        return error.InvalidOperation;

    const cast = try autocast.policy(schema.autocast(), left.dtype, right, precision);
    var lhs = cast orelse left.dtype;
    var rhs: ?DType = if (cast) |d| d else right;
    const weak: ?u1 = if (left.weak_type) 0 else if (weak_right) 1 else null;
    const dtype = switch (schema.kind) {
        .binary => try binary(schema, lhs, rhs.?, weak),
        .unary => try unary(schema, lhs),
        .matmul => try matmul(lhs, rhs.?),
        .reduction => reductionType(lhs, schema.operator()),
        .mutation => if (lhs != rhs.?) return error.InvalidCast else lhs,
    };
    if (weak) |i| {
        if (i == 0) lhs = dtype else rhs = dtype;
    }
    const compute = computeType(schema.operator(), lhs, dtype);
    return .{
        .inputs = if (pair) .{ lhs, rhs.? } else .{lhs},
        .weak = if (weak) |i| i else null,
        .result = dtype,
        .compute = compute,
        .accumulator = switch (schema.kind) {
            .matmul, .reduction => compute,
            else => null,
        },
    };
}

test "weak operands and low precision accumulation" {
    const schema = catalog.get;
    const a = try AbstractValue.init(.float32, &.{ 4, 4 });
    const w = AbstractValue.scalar(.float64);
    try std.testing.expectEqual(DType.float32, (try resolve(schema(.add), &.{ w, a }, null)).result);
    try std.testing.expectEqual(DType.float64, (try resolve(schema(.add), &.{ a, try AbstractValue.init(.float64, &.{}) }, null)).result);
    const plan = try resolve(schema(.matmul), &.{ a, a }, .bfloat16);
    try std.testing.expectEqual(DType.bfloat16, plan.result);
    try std.testing.expectEqual(DType.float32, plan.accumulator.?.dtype);
}
