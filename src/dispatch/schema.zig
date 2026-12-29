//! The frontend contract. Slot names are semantic ids; only the CPython
//! binding translates them to Python.h constants and C calling conventions.
const Operator = @import("operator.zig").Operator;

pub const Kind = enum { binary, unary, reduction, matmul, mutation };
pub const Promotion = enum { standard, floating, preserve, magnitude, reduction };
pub const Rule = enum { linear, bilinear, quotient, analytic, piecewise, square, unsupported };
pub const Effects = enum { pure, write_lhs };
pub const Alias = enum { fresh, must_alias, may_alias };
pub const Autocast = enum { none, matmul_fp32_pair };
pub const Slot = enum { add, subtract, multiply, true_divide, floor_divide, matrix_multiply, negative, absolute };
pub const Slots = struct {
    functional: ?Slot = null,
    inplace: bool = false,
};

pub const Primitive = struct {
    id: Operator,
    name: [:0]const u8,
    kind: Kind,
    promotion: Promotion,
    rule: Rule,
    supports_inplace: bool,
    supports_out: bool,
    effects: Effects = .pure,
    alias: Alias = .fresh,
    autocast: Autocast = .none,
    slots: Slots = .{},

    pub fn arity(self: Primitive) usize {
        return switch (self.kind) {
            .unary, .reduction => 1,
            else => 2,
        };
    }

    pub fn define(comptime op: Operator, kind: Kind, promotion: Promotion, rule: Rule, slot: ?Slot) Primitive {
        return .{
            .id = op,
            .kind = kind,
            .name = switch (op) {
                .floor_div => "floor_divide",
                .squares => "sum_squares",
                else => @tagName(op),
            },
            .promotion = promotion,
            .rule = rule,
            .supports_inplace = kind == .binary or kind == .mutation or kind == .unary,
            .supports_out = kind != .mutation,
            .effects = if (kind == .mutation) .write_lhs else .pure,
            .alias = if (kind == .mutation) .must_alias else .fresh,
            .autocast = if (kind == .matmul) .matmul_fp32_pair else .none,
            .slots = .{ .functional = slot, .inplace = slot != null and kind == .binary },
        };
    }
};
