//! One frontend definition per stable id. The registry never imports a backend.
const std = @import("std");
const Operator = @import("primitive.zig").Operator;
const Value = @import("abstract.zig").AbstractValue;
const DType = @import("../dtype.zig").DType;
const inference = @import("../ops/infer.zig");
pub const Primitive = @import("primitive.zig").Primitive;
pub const operators = std.meta.tags(Operator);
pub const entries = blk: {
    @setEvalBranchQuota(30000);
    var result: [operators.len]Primitive = undefined;
    for (operators, 0..) |op, i| {
        const p = Primitive.define(op);
        if (p.name.len == 0) @compileError("empty primitive name: " ++ @tagName(op));
        if (p.slots.inplace and (!p.supports_inplace or p.slots.functional == null or p.arity() != 2))
            @compileError("invalid in-place slot: " ++ p.name);
        if (p.slots.functional) |slot| {
            if (p.arity() != @as(usize, if (slot == .negative or slot == .absolute) 1 else 2))
                @compileError("incorrect numeric slot signature: " ++ p.name);
        }
        if ((p.effects == .write_lhs) != (p.alias == .must_alias))
            @compileError("inconsistent effect and alias declaration: " ++ p.name);
        for (result[0..i]) |other| {
            if (std.mem.eql(u8, p.name, other.name)) @compileError("duplicate primitive name: " ++ p.name);
            if (p.slots.functional != null and p.slots.functional == other.slots.functional)
                @compileError("duplicate numeric slot: " ++ p.name);
        }
        result[i] = p;
    }
    break :blk result;
};
pub fn get(op: Operator) Primitive {
    return entries[@backingInt(op)];
}
pub fn lookup(name: []const u8) ?Operator {
    for (&entries) |*p| if (std.mem.eql(u8, name, p.name)) return p.id;
    return null;
}

// Keep comptime types separate from the runtime metadata returned by get().
const definitions = blk: {
    var types: [entries.len]type = undefined;
    for (entries, 0..) |spec, i| types[i] = inference.Definition(spec);
    break :blk types;
};

pub fn definition(comptime op: Operator) type {
    return definitions[@backingInt(op)];
}

test "generated operators preserve existing numeric IDs and public names" {
    // This compatibility fixture is a prefix so new operators can be appended.
    const original = [_]Operator{
        .add, .sub, .mul,     .div,  .floor_div, .neg, .abs,    .sqrt, .exp,
        .log, .sum, .squares, .mean, .min,       .max, .matmul, .fill, .copy,
    };
    try std.testing.expect(@typeInfo(Operator).@"enum".tag_type == u16);
    for (original, 0..) |op, i| {
        try std.testing.expectEqual(i, @backingInt(op));
        const name = switch (op) {
            .floor_div => "floor_divide",
            .squares => "sum_squares",
            else => @tagName(op),
        };
        try std.testing.expectEqualStrings(name, get(op).name);
    }
}

test "every static id has a unique name and a typed frontend entry" {
    inline for (operators) |op| {
        const P = definition(op);
        try std.testing.expectEqual(op, P.id);
        try std.testing.expectEqual(op, lookup(P.schema.name).?);
        try std.testing.expect(P.Inputs == (comptime get(op)).Inputs());
        try std.testing.expect((P.Attrs == inference.ReductionAttrs) == (P.schema.kind == .reduction));
        try std.testing.expectEqual(P.schema.arity(), @typeInfo(P.Inputs).@"struct".field_names.len);
    }
}

test "typed primitive inference without storage" {
    const P = definition(.matmul);
    const a = try Value.init(.float32, &.{ 2, 1, 4, 0 });
    const b = try Value.init(.float32, &.{ 3, 0, 6 });
    const out = try P.infer(.{ .lhs = a, .rhs = b }, .{}, .{ .precision = .bfloat16 });
    try std.testing.expectEqualSlices(isize, &.{ 2, 3, 4, 6 }, out.result.dims());
    try std.testing.expectEqual(DType.bfloat16, out.result.dtype);
    try std.testing.expectError(error.IncompatibleShape, P.infer(.{ .lhs = a, .rhs = a }, .{}, .{}));
}

test "typed inference validates modes and weak operands across every primitive kind" {
    const a = try Value.init(.float32, &.{ 2, 2 });
    const weak = Value.scalar(.float64);
    const add = definition(.add);
    const result = try add.infer(.{ .lhs = weak, .rhs = a }, .{}, .{});
    try std.testing.expectEqual(a.dtype, result.result.dtype);
    try std.testing.expectEqual(a.dtype, result.types.lhs);
    try std.testing.expectError(error.InvalidOperation, add.infer(.{ .lhs = weak, .rhs = a }, .{}, .{ .mode = .inplace }));
    try std.testing.expectError(error.InvalidOperation, add.infer(.{ .lhs = weak, .rhs = weak }, .{}, .{}));
    try std.testing.expectError(error.InvalidOperation, definition(.neg).infer(.{ .input = weak }, .{}, .{}));
    try std.testing.expectError(error.InvalidOperation, definition(.matmul).infer(.{ .lhs = a, .rhs = a }, .{}, .{ .mode = .inplace }));
    try std.testing.expectError(error.InvalidOperation, definition(.copy).infer(.{ .lhs = a, .rhs = a }, .{}, .{}));
    const sum = try definition(.sum).infer(.{ .input = a }, .{ .keep = true }, .{});
    try std.testing.expectEqualSlices(isize, &.{ 1, 1 }, sum.result.dims());
}

test "inferred shapes retain high ranks after the input backing changes" {
    const Shape = @import("../core/shape.zig").Shape;
    var axes = [_]isize{ 1, 2, 3, 4, 5 };
    const input = try Value.init(.float32, &axes);
    var unary: Shape.Axes = undefined;
    var binary: Shape.Axes = undefined;
    const neg = try definition(.neg).infer(.{ .input = input }, .{}, .{ .spill = &unary });
    const add = try definition(.add).infer(.{ .lhs = input, .rhs = input }, .{}, .{ .spill = &binary });
    try std.testing.expectError(error.Overflow, definition(.neg).infer(.{ .input = input }, .{}, .{}));
    axes[1] = 99;
    try std.testing.expectEqualSlices(isize, &.{ 1, 2, 3, 4, 5 }, neg.result.dims());
    try std.testing.expectEqualSlices(isize, neg.result.dims(), add.result.dims());
}
