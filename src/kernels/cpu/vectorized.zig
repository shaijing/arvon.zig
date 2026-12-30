//! Native-width unaligned vectors. A zero input stride splats the scalar.
//! Return the processed prefix length so the caller can run a scalar tail.
const std = @import("std");
const Operator = @import("../../dispatch/primitive.zig").Operator;
const Span = @import("../../core/iterator.zig").TensorIterator(3).Span;

// Specialize once per span. Broadcast operands are loaded once before
// the vector loop, even when the other input aliases the output.
fn splat(comptime V: type, ptr: [*]const u8) V {
    return @splat(@as(*align(1) const std.meta.Child(V), @ptrCast(ptr)).*);
}

fn vector(comptime V: type, ptr: [*]const u8, i: usize) V {
    return @as(*align(1) const V, @ptrCast(ptr + i * @sizeOf(std.meta.Child(V)))).*;
}

pub fn prefix(comptime T: type, comptime op: Operator, span: *const Span, check: bool) error{Overflow}!usize {
    const integral = @typeInfo(T) == .int;
    if (comptime !integral and T != f32 and T != f64) return 0;
    if (comptime integral and op != .add and op != .sub) return 0;
    const mode: u2 = @as(u2, @intFromBool(span.step[1] == 0)) | (@as(u2, @intFromBool(span.step[2] == 0)) << 1);
    return switch (mode) {
        inline else => |mask| binary(T, op, mask, span, check),
    };
}

fn binary(comptime T: type, comptime op: Operator, comptime mask: u2, span: *const Span, check: bool) error{Overflow}!usize {
    const integral = @typeInfo(T) == .int;
    const lanes = comptime std.simd.suggestVectorLength(T) orelse return 0;
    const V = @Vector(lanes, T);
    const stop = span.len - span.len % lanes;
    if (stop == 0) return 0;
    const lhs = if (mask & 1 != 0) splat(V, span.ptr[1]) else {};
    const rhs = if (mask & 2 != 0) splat(V, span.ptr[2]) else {};
    var i: usize = 0;
    while (i < stop) : (i += lanes) {
        const a = if (mask & 1 != 0) lhs else vector(V, span.ptr[1], i);
        const b = if (mask & 2 != 0) rhs else vector(V, span.ptr[2], i);
        const result = if (comptime integral) blk: {
            const pair = if (op == .add) @addWithOverflow(a, b) else @subWithOverflow(a, b);
            if (check and @reduce(.Or, pair[1]) != 0) return error.Overflow;
            break :blk pair[0];
        } else switch (op) {
            .add => a + b,
            .sub => a - b,
            .mul => a * b,
            .div => a / b,
            .floor_div => @floor(a / b),
            else => @compileError("expected a supported SIMD operator"),
        };
        if (!check) @as(*align(1) V, @ptrCast(span.output(i))).* = result;
    }
    return stop;
}

const UnarySpan = @import("../../core/iterator.zig").TensorIterator(2).Span;

pub fn unary(comptime T: type, comptime op: Operator, span: *const UnarySpan, check: bool) error{Overflow}!usize {
    const integral = @typeInfo(T) == .int;
    if (comptime !integral and T != f32 and T != f64) return 0;
    if (comptime integral and op != .neg and op != .abs) return 0;
    const lanes = comptime std.simd.suggestVectorLength(T) orelse return 0;
    const V = @Vector(lanes, T);
    const stop = span.len - span.len % lanes;
    var i: usize = 0;
    while (i < stop) : (i += lanes) {
        const x = if (span.step[1] == 0) splat(V, span.ptr[1]) else vector(V, span.ptr[1], i);
        const result: V = if (comptime integral) blk: {
            const zero: V = @splat(0);
            const arg = if (op == .abs) @select(T, x < zero, x, zero) else x;
            const pair = @subWithOverflow(zero, arg);
            if (@reduce(.Or, pair[1]) != 0) return error.Overflow;
            break :blk if (op == .abs) @select(T, x < zero, pair[0], x) else pair[0];
        } else switch (op) {
            .neg => -x,
            .abs => @abs(x),
            .sqrt => @sqrt(x),
            .exp => @exp(x),
            .log => @log(x),
            else => @compileError("expected unary operator"),
        };
        if (!check) @as(*align(1) V, @ptrCast(span.output(i))).* = result;
    }
    return stop;
}
