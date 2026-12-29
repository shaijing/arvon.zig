//! One frontend definition per stable id. The registry never imports a backend.
const std = @import("std");
const Operator = @import("operator.zig").Operator;
const AbstractValue = @import("abstract.zig").AbstractValue;
const inference = @import("../ops/infer.zig");
pub const Primitive = @import("schema.zig").Primitive;
pub const operators = std.meta.tags(Operator);
pub const entries = blk: {
    @setEvalBranchQuota(30000);
    var result: [operators.len]Primitive = undefined;
    for (operators, 0..) |op, i| {
        const p = @import("../ops/primitives.zig").definition(op);
        if (p.id != op or @backingInt(op) != i or p.name.len == 0) @compileError("invalid primitive id or name");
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

pub fn definition(comptime op: Operator) type {
    return struct {
        pub const id = op;
        pub const schema = get(op);
        pub const Inputs = if (schema.arity() == 2) struct { lhs: AbstractValue, rhs: AbstractValue } else struct { input: AbstractValue };
        pub const Attrs = if (schema.kind == .reduction) inference.ReductionAttrs else struct {};
        pub const Outputs = struct { result: AbstractValue };

        pub inline fn infer(inputs: Inputs, attrs: Attrs, policy: inference.Policy) !inference.Result {
            const a = if (comptime schema.arity() == 2) inputs.lhs else inputs.input;
            const b = if (comptime schema.arity() == 2) inputs.rhs else null;
            return inference.infer(op, a, b, if (schema.kind == .reduction) attrs else .{}, policy);
        }
    };
}
test "every static id has a unique name and a typed frontend entry" {
    inline for (operators) |op| {
        const P = definition(op);
        try std.testing.expectEqual(op, lookup(P.schema.name).?);
        try std.testing.expectEqual(P.schema.arity(), @typeInfo(P.Inputs).@"struct".field_names.len);
    }
}
