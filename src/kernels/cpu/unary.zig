const std = @import("std");
const View = @import("../../core/view.zig").View(.cpu);
const DType = @import("../../dtype.zig").DType;
const cast = @import("../../dtype.zig").cast;
const frontend = @import("../../dispatch/registry.zig");
const promote = @import("../../dispatch/promotion.zig").unary;
const Operator = @import("../../dispatch/primitive.zig").Operator;
const Iterator = @import("../../core/iterator.zig").TensorIterator(2);
const cm = std.math.complex;

fn evaluate(comptime op: Operator, comptime D: DType, x: D.Type()) !((promote(frontend.get(op), D) catch D).Type()) {
    if (comptime D.isComplex()) {
        const z = cm.Complex(D.Type().Component).init(x.re, x.im);
        if (op == .abs) return cm.abs(z);
        const y = switch (op) {
            .neg => return .{ .re = -x.re, .im = -x.im },
            .sqrt => cm.sqrt(z),
            .exp => cm.exp(z),
            .log => cm.log(z),
            else => unreachable,
        };
        return .{ .re = y.re, .im = y.im };
    }
    if (op == .abs or op == .neg) {
        if (D == .boolean) return if (op == .abs) x else error.InvalidOperation;
        if (@typeInfo(D.Type()) == .int) {
            if (op == .abs and x >= 0) return x;
            return std.math.sub(D.Type(), 0, x);
        }
    }
    const F = if (comptime D == .float64 or !D.isFloat()) f64 else f32;
    const value = try cast(F, x);
    const result = switch (op) {
        .neg => -value,
        .abs => @abs(value),
        .sqrt => @sqrt(value),
        .exp => @exp(value),
        .log => @log(value),
        else => unreachable,
    };
    if (comptime D.isFloat()) return cast(D.Type(), result);
    return result;
}

pub fn run(comptime op: Operator, dst: View, src: View) !void {
    const it = Iterator.init(.{ &dst, &src });
    var cursor = it.range(0, it.len);
    switch (src.layout.dtype) {
        inline else => |d| {
            while (cursor.next()) |span| {
                for (0..span.len) |i| {
                    const value = try evaluate(op, d, span.read(d.Type(), 1, i));
                    @memcpy(span.output(i)[0..dst.layout.dtype.width()], std.mem.asBytes(&value));
                }
            }
        },
    }
}
