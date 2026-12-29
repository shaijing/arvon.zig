//! Exhaustive static registration: no Python dictionary or string lookup per call.
const std = @import("std");
const Operator = @import("operator.zig").Operator;
pub const Primitive = @import("schema.zig").Primitive;
pub const operators = std.meta.tags(Operator);
const entries = blk: {
    var result: [operators.len]Primitive = undefined;
    for (operators, 0..) |op, i| result[i] = Primitive.init(op);
    break :blk result;
};
pub fn get(op: Operator) Primitive {
    return entries[@backingInt(op)];
}
test "all operators have unique public names" {
    for (entries, 0..) |e, i| for (entries[0..i]) |prior|
        try std.testing.expect(!std.mem.eql(u8, e.name, prior.name));
}
