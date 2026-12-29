//! Stable compile-time identities and the frontend contract. Slot names are
//! semantic identifiers. Only the binding maps them to CPython constants.
const Value = @import("abstract.zig").AbstractValue;

pub const Operator = enum(u16) {
    add = 0,
    sub = 1,
    mul = 2,
    div = 3,
    floor_div = 4,
    neg = 5,
    abs = 6,
    sqrt = 7,
    exp = 8,
    log = 9,
    sum = 10,
    squares = 11,
    mean = 12,
    min = 13,
    max = 14,
    matmul = 15,
    fill = 16,
    copy = 17,
};
pub const DispatchKey = enum { cpu, meta, cuda, metal, auto };
pub const Mode = enum { functional, inplace, out };

/// Execution location. A metadata-only query never enters a kernel bucket.
pub const Backend = @import("../core/resource.zig").Backend;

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

    /// A static primitive cannot be invoked with a missing or extra operand.
    pub fn Inputs(comptime self: Primitive) type {
        return if (self.arity() == 2)
            struct { lhs: Value, rhs: Value }
        else
            struct { input: Value };
    }

    pub fn supports(self: Primitive, mode: Mode) bool {
        return switch (mode) {
            .functional => self.effects == .pure,
            .inplace => self.supports_inplace,
            .out => self.supports_out,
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
