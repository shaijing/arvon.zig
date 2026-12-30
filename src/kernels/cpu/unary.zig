const std = @import("std");
const View = @import("../../core/view.zig").View(.cpu);
const DType = @import("../../dtype.zig").DType;
const cast = @import("../../dtype.zig").cast;
const frontend = @import("../../dispatch/registry.zig");
const promote = @import("../../dispatch/promotion.zig").unary;
const Operator = @import("../../dispatch/primitive.zig").Operator;
const Iterator = @import("../../core/iterator.zig").TensorIterator(2);
const ElementwiseKernel = @import("elementwise.zig").ElementwiseKernel;
const vectorized = @import("vectorized.zig");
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

fn Unary(comptime op: Operator, comptime d: DType) type {
    const Out = (promote(frontend.get(op), d) catch d).Type();
    return struct {
        pub inline fn prefix(_: @This(), span: *const Iterator.Span, check: bool) !usize {
            return vectorized.unary(d.Type(), op, span, check);
        }

        pub inline fn scalar(_: @This(), span: *const Iterator.Span, i: usize) !Out {
            return evaluate(op, d, span.read(d.Type(), 1, i));
        }
    };
}

pub fn run(comptime op: Operator, dst: View, src: View) !void {
    const it = Iterator.init(.{ &dst, &src });
    switch (src.layout.dtype) {
        inline else => |d| {
            // The execution plan stages fallible integer writes.
            return ElementwiseKernel(2, Unary(op, d)).run(&it, .{}, false);
        },
    }
}

test "native float unary spans agree with scalar evaluation and tails" {
    inline for (.{ DType.float32, DType.float64 }) |d| {
        const T = d.Type();
        var source: [67]T = undefined;
        var output: [67]T = undefined;
        for (&source, 0..) |*x, i| x.* = @as(T, @floatFromInt(i + 1)) / 23;
        const layout = @import("../../core/layout.zig").Layout.vector(d, source.len);
        const a = View{ .data = std.mem.sliceAsBytes(&source).ptr, .layout = &layout };
        const dst = View{ .data = std.mem.sliceAsBytes(&output).ptr, .layout = &layout, .writable = true };
        inline for (.{ Operator.abs, Operator.neg, Operator.sqrt, Operator.exp, Operator.log }) |op| {
            try run(op, dst, a);
            for (source, output) |x, y| {
                try std.testing.expectApproxEqRel(try evaluate(op, d, x), y, 8 * std.math.floatEps(T));
            }
        }
        source[0] = -0.0;
        source[1] = -std.math.inf(T);
        source[2] = std.math.nan(T);
        try run(.abs, dst, a);
        try std.testing.expect(!std.math.signbit(output[0]));
        try std.testing.expectEqual(std.math.inf(T), output[1]);
        try std.testing.expect(std.math.isNan(output[2]));
        try run(.sqrt, dst, a);
        try std.testing.expect(std.math.signbit(output[0]));
        try std.testing.expect(std.math.isNan(output[1]));
    }
}

test "integer unary SIMD checks signed minima and unsigned negation" {
    inline for (.{ DType.int8, DType.uint8, DType.int16, DType.uint16, DType.int32, DType.uint32, DType.int64, DType.uint64 }) |d| {
        const T = d.Type();
        var data: [67]T = @splat(0);
        const layout = @import("../../core/layout.zig").Layout.vector(d, data.len);
        const v = View{ .data = std.mem.sliceAsBytes(&data).ptr, .layout = &layout, .writable = true };
        for ([_]usize{ 1, data.len - 1 }) |i| {
            data[i] = if (comptime d.unsigned()) std.math.maxInt(T) else std.math.minInt(T);
            try std.testing.expectError(error.Overflow, run(.neg, v, v));
            if (comptime d.unsigned()) {
                try run(.abs, v, v);
                try std.testing.expectEqual(std.math.maxInt(T), data[i]);
            } else {
                try std.testing.expectError(error.Overflow, run(.abs, v, v));
                data[i] = -3;
                try run(.abs, v, v);
                try std.testing.expectEqual(3, data[i]);
            }
            data[i] = 0;
        }
    }
}
