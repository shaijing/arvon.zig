//! Native-width unaligned vectors. A zero input stride splats the scalar.
//! Return the processed prefix length so the caller can run a scalar tail.
const std = @import("std");
const Operator = @import("../../dispatch/primitive.zig").Operator;
const Span = @import("../../core/iterator.zig").TensorIterator(3).Span;

fn load(comptime V: type, span: *const Span, comptime operand: usize, i: usize) V {
    const T = std.meta.Child(V);
    const ptr = span.at(operand, i);
    if (span.step[operand] == 0) return @splat(@as(*align(1) const T, @ptrCast(ptr)).*);
    return @as(*align(1) const V, @ptrCast(ptr)).*;
}

pub fn prefix(comptime T: type, comptime op: Operator, span: *const Span, check: bool) error{ Overflow, DivisionByZero }!usize {
    const integral = @typeInfo(T) == .int;
    if (comptime !integral and T != f32 and T != f64) return 0;
    if (comptime integral and op != .add and op != .sub) return 0;
    if (comptime op == .floor_div) return 0;
    const lanes = comptime std.simd.suggestVectorLength(T) orelse return 0;
    const V = @Vector(lanes, T);
    const stop = span.len - span.len % lanes;
    var i: usize = 0;
    while (i < stop) : (i += lanes) {
        const a = load(V, span, 1, i);
        const b = load(V, span, 2, i);
        const result = if (comptime integral) blk: {
            const pair = if (op == .add) @addWithOverflow(a, b) else @subWithOverflow(a, b);
            if (check and @reduce(.Or, pair[1]) != 0) return error.Overflow;
            break :blk pair[0];
        } else switch (op) {
            .add => a + b,
            .sub => a - b,
            .mul => a * b,
            .div => blk: {
                if (check and @reduce(.Or, b == @as(V, @splat(0)))) return error.DivisionByZero;
                break :blk a / b;
            },
            else => @compileError("expected a supported SIMD operator"),
        };
        if (!check) @as(*align(1) V, @ptrCast(span.output(i))).* = result;
    }
    return stop;
}
