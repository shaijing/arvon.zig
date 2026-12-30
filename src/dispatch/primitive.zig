//! Built-in frontend declarations. Append new IDs without renumbering existing ones.
//! The same schema drives runtime metadata and comptime specialization.
pub const Kind = enum { binary, unary, reduction, matmul, mutation };
pub const BatchRule = enum { elementwise, reduction, contraction, forbidden };
pub const Promotion = enum { standard, floating, preserve, magnitude, reduction };
pub const Slot = enum { add, subtract, multiply, true_divide, floor_divide, matrix_multiply, negative, absolute };

pub const Schema = struct {
    id: u16,
    tag: [:0]const u8,
    name: [:0]const u8,
    kind: Kind,
    promotion: Promotion,
    slot: ?Slot,

    pub fn operator(self: Schema) Operator {
        return @fromBackingInt(@intCast(self.id));
    }

    pub fn arity(self: Schema) usize {
        return switch (self.kind) {
            .unary, .reduction => 1,
            .binary, .mutation, .matmul => 2,
        };
    }

    pub fn supports(self: Schema, mode: Mode) bool {
        return switch (mode) {
            .functional, .out => self.kind != .mutation,
            .inplace => self.kind == .binary or self.kind == .mutation or self.kind == .unary,
        };
    }

    pub fn batchRule(self: Schema) BatchRule {
        return switch (self.kind) {
            .unary, .binary => .elementwise,
            .reduction => .reduction,
            .matmul => .contraction,
            .mutation => .forbidden,
        };
    }

    pub fn effects(self: Schema) Effects {
        return if (self.kind == .mutation) .write_lhs else .pure;
    }

    pub fn alias(self: Schema) Alias {
        return if (self.kind == .mutation) .must_alias else .fresh;
    }

    pub fn autocast(self: Schema) Autocast {
        return if (self.kind == .matmul) .matmul_fp32_pair else .none;
    }

    pub fn inplaceSlot(self: Schema) bool {
        return self.slot != null and self.kind == .binary;
    }

    fn named(self: Schema, name: [:0]const u8) Schema {
        var result = self;
        result.name = name;
        return result;
    }
};

fn op(id: u16, tag: [:0]const u8, kind: Kind, promotion: Promotion, slot: ?Slot) Schema {
    return .{ .id = id, .tag = tag, .name = tag, .kind = kind, .promotion = promotion, .slot = slot };
}

pub const declarations = [_]Schema{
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

pub const Operator = blk: {
    const rows = declarations;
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

pub const Mode = enum { functional, inplace, out };

pub const Backend = @import("../core/resource.zig").Backend;

/// Only an explicit backend constrains the placement inferred from storage.
pub const DispatchKey = union(enum) {
    auto,
    meta,
    backend: Backend,

    pub fn conflictsWith(self: DispatchKey, target: Backend) bool {
        return self == .backend and self.backend != target;
    }
};

pub const Effects = enum { pure, write_lhs };
pub const Alias = enum { fresh, must_alias, may_alias };
pub const Autocast = enum { none, matmul_fp32_pair };
pub fn get(operator: Operator) Schema {
    return declarations[@backingInt(operator)];
}
