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

/// Promote strong operands first so a Python scalar cannot raise the
/// precision of a floating tensor. The execution ABI has one weak slot.
pub fn resolveElementwise(comptime n: usize, comptime schema: Schema, inputs: *const [n]AbstractValue) !TypePlan(n) {
    const op = comptime schema.operator();
    var types: [n]DType = undefined;
    var strong: ?DType = null;
    var weak: ?usize = null;
    inline for (inputs, 0..) |*value, i| {
        types[i] = value.dtype;
        if (value.weak_type) {
            if (weak != null) return error.InvalidOperation;
            weak = i;
        } else {
            strong = if (strong) |d| d.promote(value.dtype) else value.dtype;
        }
    }
    var dtype = strong orelse return error.InvalidOperation;
    if (weak) |i| {
        const kind = types[i];
        if (dtype == .boolean) dtype = kind;
        if (kind.isComplex() and !dtype.isComplex())
            dtype = if (dtype == .bfloat16 or dtype == .float16 or dtype == .float32) .complex64 else .complex128;
        if (kind.isFloat() and !dtype.isFloat() and !dtype.isComplex()) dtype = .float64;
    }
    if (schema.promotion == .floating and !dtype.isFloat() and !dtype.isComplex()) dtype = .float64;
    if (op == .floor_div and dtype == .boolean) dtype = .int8;
    if ((op == .floor_div and dtype.isComplex()) or (op == .sub and dtype == .boolean)) return error.InvalidOperation;
    if (weak) |i| types[i] = dtype;
    return .{
        .inputs = types,
        .weak = weak,
        .result = dtype,
        .compute = computeType(op, types[0], dtype),
        .accumulator = null,
    };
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
    const n = comptime schema.arity();
    const right = if (n == 2) inputs[1].dtype else null;
    const cast = try autocast.policy(schema.autocast(), inputs[0].dtype, right, precision);
    if (schema.kind == .binary) return resolveElementwise(n, schema, inputs);
    var types: [n]DType = undefined;
    inline for (inputs, 0..) |*input, i| {
        if (input.weak_type) return error.InvalidOperation;
        types[i] = cast orelse input.dtype;
    }
    const lhs = types[0];
    const dtype = switch (schema.kind) {
        .binary => unreachable,
        .unary => try unary(schema, lhs),
        .matmul => try matmul(lhs, types[1]),
        .reduction => reductionType(lhs, schema.operator()),
        .mutation => if (lhs != types[1]) return error.InvalidCast else lhs,
    };
    const compute = computeType(schema.operator(), lhs, dtype);
    return .{
        .inputs = types,
        .weak = null,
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
