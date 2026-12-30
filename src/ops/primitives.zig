//! Built-in frontend declarations. Append new IDs without renumbering existing ones.
//! Keep the catalog independent of both execution backends and the generated enum.
pub const Kind = enum { binary, unary, reduction, matmul, mutation };
pub const Promotion = enum { standard, floating, preserve, magnitude, reduction };
pub const Rule = enum { linear, bilinear, quotient, analytic, piecewise, square, unsupported };
pub const Slot = enum { add, subtract, multiply, true_divide, floor_divide, matrix_multiply, negative, absolute };

pub const Declaration = struct {
    id: u16,
    tag: [:0]const u8,
    name: [:0]const u8,
    kind: Kind,
    promotion: Promotion,
    rule: Rule,
    slot: ?Slot,

    fn named(self: Declaration, name: [:0]const u8) Declaration {
        var result = self;
        result.name = name;
        return result;
    }
};

fn op(id: u16, tag: [:0]const u8, kind: Kind, promotion: Promotion, rule: Rule, slot: ?Slot) Declaration {
    return .{ .id = id, .tag = tag, .name = tag, .kind = kind, .promotion = promotion, .rule = rule, .slot = slot };
}

pub const declarations = [_]Declaration{
    op(0, "add", .binary, .standard, .linear, .add),
    op(1, "sub", .binary, .standard, .linear, .subtract),
    op(2, "mul", .binary, .standard, .bilinear, .multiply),
    op(3, "div", .binary, .floating, .quotient, .true_divide),
    op(4, "floor_div", .binary, .standard, .unsupported, .floor_divide).named("floor_divide"),
    op(5, "neg", .unary, .preserve, .linear, .negative),
    op(6, "abs", .unary, .magnitude, .piecewise, .absolute),
    op(7, "sqrt", .unary, .floating, .analytic, null),
    op(8, "exp", .unary, .floating, .analytic, null),
    op(9, "log", .unary, .floating, .analytic, null),
    op(10, "sum", .reduction, .reduction, .linear, null),
    op(11, "squares", .reduction, .reduction, .square, null).named("sum_squares"),
    op(12, "mean", .reduction, .reduction, .linear, null),
    op(13, "min", .reduction, .reduction, .piecewise, null),
    op(14, "max", .reduction, .reduction, .piecewise, null),
    op(15, "matmul", .matmul, .standard, .bilinear, .matrix_multiply),
    op(16, "fill", .mutation, .preserve, .unsupported, null),
    op(17, "copy", .mutation, .preserve, .linear, null),
};
