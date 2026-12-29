const Operator = @import("operator.zig").Operator;

pub const Kind = enum { binary, unary, reduction, matmul, mutation };
pub const Promotion = enum { standard, floating, preserve, magnitude, reduction };
pub const Schema = struct {
    name: [:0]const u8,
    kind: Kind,
    promotion: Promotion,
    supports_inplace: bool,
    supports_out: bool,

    pub fn init(comptime op: Operator) Schema {
        const kind: Kind = switch (op) {
            .add, .sub, .mul, .div, .floor_div => .binary,
            .neg, .abs, .sqrt, .exp, .log => .unary,
            .sum, .squares, .mean, .min, .max => .reduction,
            .matmul => .matmul,
            .fill, .copy => .mutation,
        };
        return .{
            .name = switch (op) {
                .floor_div => "floor_divide",
                .squares => "sum_squares",
                else => @tagName(op),
            },
            .kind = kind,
            .promotion = switch (op) {
                .div, .sqrt, .exp, .log => .floating,
                .abs => .magnitude,
                .neg, .fill, .copy => .preserve,
                .sum, .mean, .squares, .max, .min => .reduction,
                else => .standard,
            },
            .supports_inplace = kind == .binary or kind == .mutation or kind == .unary,
            .supports_out = kind != .mutation,
        };
    }
};
