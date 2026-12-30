//! One frontend definition per stable id. The registry never imports a backend.
const std = @import("std");
const Operator = @import("primitive.zig").Operator;
const Value = @import("abstract.zig").AbstractValue;
const DType = @import("../dtype.zig").DType;
const inference = @import("../ops/infer.zig");
const catalog = @import("primitive.zig");
pub const Primitive = inference.Primitive;
pub const operators = std.meta.tags(Operator);
pub const get = catalog.get;

comptime {
    @setEvalBranchQuota(30000);
    for (catalog.declarations, 0..) |p, i| {
        if (p.name.len == 0) @compileError("empty primitive name: " ++ p.tag);
        if (p.slot) |slot| {
            if (p.arity() != @as(usize, if (slot == .negative or slot == .absolute) 1 else 2))
                @compileError("incorrect numeric slot signature: " ++ p.name);
        }
        for (catalog.declarations[0..i]) |other| {
            if (std.mem.eql(u8, p.name, other.name)) @compileError("duplicate primitive name: " ++ p.name);
            if (p.slot != null and p.slot == other.slot) @compileError("duplicate numeric slot: " ++ p.name);
        }
    }
}

pub fn lookup(name: []const u8) ?Operator {
    for (&catalog.declarations) |*p| if (std.mem.eql(u8, name, p.name)) return p.operator();
    return null;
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
        const P = Primitive(op);
        try std.testing.expectEqual(op, P.id);
        try std.testing.expectEqual(op, lookup(P.schema.name).?);
        try std.testing.expect((P.Attrs == inference.ReductionAttrs) == (P.schema.kind == .reduction));
        try std.testing.expectEqual(P.schema.arity(), @typeInfo(P.Inputs).array.len);
    }
}

test "typed primitive inference without storage" {
    const P = Primitive(.matmul);
    const a = try Value.init(.float32, &.{ 2, 1, 4, 0 });
    const b = try Value.init(.float32, &.{ 3, 0, 6 });
    const out = try P.infer(.{ a, b }, .{}, .{ .precision = .bfloat16 });
    try std.testing.expectEqualSlices(isize, &.{ 2, 3, 4, 6 }, out.result.dims());
    try std.testing.expectEqual(DType.bfloat16, out.result.dtype);
    try std.testing.expectError(error.IncompatibleShape, P.infer(.{ a, a }, .{}, .{}));
}

test "typed inference validates modes and weak operands across every primitive kind" {
    const a = try Value.init(.float32, &.{ 2, 2 });
    const weak = Value.scalar(.float64);
    const add = Primitive(.add);
    const result = try add.infer(.{ weak, a }, .{}, .{});
    try std.testing.expectEqual(a.dtype, result.result.dtype);
    try std.testing.expectEqual(a.dtype, result.types.inputs[0]);
    try std.testing.expectError(error.InvalidOperation, add.infer(.{ weak, a }, .{}, .{ .mode = .inplace }));
    try std.testing.expectError(error.InvalidOperation, add.infer(.{ weak, weak }, .{}, .{}));
    try std.testing.expectError(error.InvalidOperation, Primitive(.neg).infer(.{weak}, .{}, .{}));
    try std.testing.expectError(error.InvalidOperation, Primitive(.matmul).infer(.{ a, a }, .{}, .{ .mode = .inplace }));
    try std.testing.expectError(error.InvalidOperation, Primitive(.copy).infer(.{ a, a }, .{}, .{}));
    const sum = try Primitive(.sum).infer(.{a}, .{ .keep = true }, .{});
    try std.testing.expectEqualSlices(isize, &.{ 1, 1 }, sum.result.dims());
}

test "inferred shapes retain high ranks after the input backing changes" {
    const Shape = @import("../core/shape.zig").Shape;
    var axes = [_]isize{ 1, 2, 3, 4, 5 };
    const input = try Value.init(.float32, &axes);
    var unary: Shape.Axes = undefined;
    var binary: Shape.Axes = undefined;
    const neg = try Primitive(.neg).infer(.{input}, .{}, .{ .spill = &unary });
    const add = try Primitive(.add).infer(.{ input, input }, .{}, .{ .spill = &binary });
    try std.testing.expectError(error.Overflow, Primitive(.neg).infer(.{input}, .{}, .{}));
    axes[1] = 99;
    try std.testing.expectEqualSlices(isize, &.{ 1, 2, 3, 4, 5 }, neg.result.dims());
    try std.testing.expectEqualSlices(isize, neg.result.dims(), add.result.dims());
}
