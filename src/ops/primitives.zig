//! The complete frontend catalog. A new operator needs one declaration,
//! independent of the number of backends implementing it.
const Operator = @import("../dispatch/operator.zig").Operator;
const Primitive = @import("../dispatch/schema.zig").Primitive;
const define = Primitive.define;

pub fn definition(comptime op: Operator) Primitive {
    return switch (op) {
        .add => define(op, .binary, .standard, .linear, .add),
        .sub => define(op, .binary, .standard, .linear, .subtract),
        .mul => define(op, .binary, .standard, .bilinear, .multiply),
        .div => define(op, .binary, .floating, .quotient, .true_divide),
        .floor_div => define(op, .binary, .standard, .unsupported, .floor_divide),
        .neg => define(op, .unary, .preserve, .linear, .negative),
        .abs => define(op, .unary, .magnitude, .piecewise, .absolute),
        .sqrt, .exp, .log => define(op, .unary, .floating, .analytic, null),
        .sum, .mean => define(op, .reduction, .reduction, .linear, null),
        .squares => define(op, .reduction, .reduction, .square, null),
        .min, .max => define(op, .reduction, .reduction, .piecewise, null),
        .matmul => define(op, .matmul, .standard, .bilinear, .matrix_multiply),
        .fill => define(op, .mutation, .preserve, .unsupported, null),
        .copy => define(op, .mutation, .preserve, .linear, null),
    };
}
