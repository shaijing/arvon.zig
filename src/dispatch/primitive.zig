//! Stable compile-time identities and the frontend contract. Slot names are
//! semantic identifiers. Only the binding maps them to CPython constants.
const Value = @import("abstract.zig").AbstractValue;

const catalog = @import("../ops/primitives.zig");
pub const Operator = blk: {
    const rows = catalog.declarations;
    var tags: [rows.len][]const u8 = undefined;
    var ids: [rows.len]u16 = undefined;
    for (rows, 0..) |row, i| {
        if (row.id != i) @compileError("expected consecutive operator IDs at " ++ row.tag);
        if (row.tag.len == 0) @compileError("empty operator tag");
        tags[i] = row.tag;
        ids[i] = row.id;
    }
    break :blk @Enum(u16, .exhaustive, &tags, &ids);
};

pub const DispatchKey = enum { cpu, meta, cuda, metal, auto };
pub const Mode = enum { functional, inplace, out };

/// Execution location. A metadata-only query never enters a kernel bucket.
pub const Backend = @import("../core/resource.zig").Backend;

pub const Kind = catalog.Kind;
pub const Promotion = catalog.Promotion;
pub const Rule = catalog.Rule;
pub const Effects = enum { pure, write_lhs };
pub const Alias = enum { fresh, must_alias, may_alias };
pub const Autocast = enum { none, matmul_fp32_pair };
pub const Slot = catalog.Slot;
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

    pub fn define(comptime op: Operator) Primitive {
        const row = catalog.declarations[@backingInt(op)];
        const kind = row.kind;
        return .{
            .id = op,
            .name = row.name,
            .kind = kind,
            .promotion = row.promotion,
            .rule = row.rule,
            .supports_inplace = kind == .binary or kind == .mutation or kind == .unary,
            .supports_out = kind != .mutation,
            .effects = if (kind == .mutation) .write_lhs else .pure,
            .alias = if (kind == .mutation) .must_alias else .fresh,
            .autocast = if (kind == .matmul) .matmul_fp32_pair else .none,
            .slots = .{ .functional = row.slot, .inplace = row.slot != null and kind == .binary },
        };
    }
};
