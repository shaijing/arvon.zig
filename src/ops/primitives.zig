//! Built-in frontend declarations. Append new IDs without renumbering existing ones.
//! Keep the catalog independent of both execution backends and the generated enum.
pub const Kind = enum { binary, unary, reduction, matmul, mutation };
pub const Promotion = enum { standard, floating, preserve, magnitude, reduction };
pub const Slot = enum { add, subtract, multiply, true_divide, floor_divide, matrix_multiply, negative, absolute };

pub const Declaration = struct {
    id: u16,
    tag: [:0]const u8,
    name: [:0]const u8,
    kind: Kind,
    promotion: Promotion,
    slot: ?Slot,

    fn named(self: Declaration, name: [:0]const u8) Declaration {
        var result = self;
        result.name = name;
        return result;
    }
};

fn op(id: u16, tag: [:0]const u8, kind: Kind, promotion: Promotion, slot: ?Slot) Declaration {
    return .{ .id = id, .tag = tag, .name = tag, .kind = kind, .promotion = promotion, .slot = slot };
}

pub const declarations = [_]Declaration{
    op(0, "add", .binary, .standard, .add),
    op(1, "sub", .binary, .standard, .subtract),
    op(2, "mul", .binary, .standard, .multiply),
    op(3, "div", .binary, .floating, .true_divide),
    op(4, "floor_div", .binary, .standard, .floor_divide).named("floor_divide"),
    op(5, "neg", .unary, .preserve, .negative),
    op(6, "abs", .unary, .magnitude, .absolute),
    op(7, "sqrt", .unary, .floating, null),
    op(8, "exp", .unary, .floating, null),
    op(9, "log", .unary, .floating, null),
    op(10, "sum", .reduction, .reduction, null),
    op(11, "squares", .reduction, .reduction, null).named("sum_squares"),
    op(12, "mean", .reduction, .reduction, null),
    op(13, "min", .reduction, .reduction, null),
    op(14, "max", .reduction, .reduction, null),
    op(15, "matmul", .matmul, .standard, .matrix_multiply),
    op(16, "fill", .mutation, .preserve, null),
    op(17, "copy", .mutation, .preserve, null),
};
