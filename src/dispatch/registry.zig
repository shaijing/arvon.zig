//! Exhaustive static registration: no Python dictionary or string lookup per call.
const std = @import("std");
const Operator = @import("operator.zig").Operator;
const Schema = @import("schema.zig").Schema;
pub const operators = std.meta.tags(Operator);
const entries = blk: {
    var result: [operators.len]Schema = undefined;
    for (operators, 0..) |op, i| result[i] = Schema.init(op);
    break :blk result;
};
pub fn get(comptime op: Operator) Schema {
    return entries[@backingInt(op)];
}
test "all operators have unique public names" {
    for (entries, 0..) |e, i| for (entries[0..i]) |prior|
        try std.testing.expect(!std.mem.eql(u8, e.name, prior.name));
}
