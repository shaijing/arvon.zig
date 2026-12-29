//! Binary CPU dispatch. Views already have a common shape. The binding
//! snapshots partial overlap and validates dtype promotion before entry.
const std = @import("std");
const View = @import("../../core/view.zig").View(.cpu);
const Operator = @import("../../dispatch/primitive.zig").Operator;
const DType = @import("../../dtype.zig").DType;
const Layout = @import("../../core/layout.zig").Layout;
const BFloat16 = @import("../../dtype.zig").BFloat16;
const isComplex = @import("../../complex.zig").isComplex;
const toType = @import("../../dtype.zig").cast;
const iterator = @import("../../core/iterator.zig");
const vectorized = @import("vectorized.zig");
const parallel = @import("parallel.zig");
const Error = parallel.Error;

pub fn arithmetic(comptime T: type, op: Operator, a: T, b: T) error{ Overflow, DivisionByZero, InvalidOperation }!T {
    if (comptime isComplex(T)) return switch (op) {
        .add => a.add(b),
        .sub => a.sub(b),
        .mul => a.mul(b),
        .div => a.div(b),
        else => error.InvalidOperation,
    };
    if (T == BFloat16) return BFloat16.fromF32(try arithmetic(f32, op, a.toF32(), b.toF32()));
    if (T == f16) return @floatCast(try arithmetic(f32, op, a, b));
    if (T == bool) return switch (op) {
        .add => a or b,
        .mul => a and b,
        else => error.InvalidOperation,
    };
    if ((op == .floor_div or op == .div) and b == 0) return error.DivisionByZero;
    if (@typeInfo(T) == .float) return switch (op) {
        .add => a + b,
        .sub => a - b,
        .mul => a * b,
        .div => a / b,
        .floor_div => @floor(a / b),
        else => error.InvalidOperation,
    };
    return switch (op) {
        .add => std.math.add(T, a, b),
        .sub => std.math.sub(T, a, b),
        .mul => std.math.mul(T, a, b),
        .floor_div => blk: {
            if (@typeInfo(T).int.signedness == .signed and a == std.math.minInt(T) and b == -1) return error.Overflow;
            break :blk @divFloor(a, b);
        },
        else => error.InvalidOperation,
    };
}

pub fn compute(comptime op: Operator, a: i64, b: i64) !i64 {
    return arithmetic(i64, op, a, b);
}

test "tensor arithmetic" {
    try std.testing.expectEqual(10, try compute(.add, 3, 7));
    try std.testing.expectError(error.Overflow, compute(.add, std.math.maxInt(i64), 1));
    try std.testing.expectEqual(-3, try compute(.floor_div, -5, 2));
    try std.testing.expectError(error.DivisionByZero, compute(.floor_div, 0, 0));
    try std.testing.expectError(error.Overflow, compute(.floor_div, std.math.minInt(i64), -1));
    try std.testing.expectError(error.InvalidOperation, arithmetic(i64, .sum, 3, 7));
}

inline fn load(comptime T: type, ptr: [*]const u8) T {
    if (T == bool) return ptr[0] != 0;
    return @as(*align(1) const T, @ptrCast(ptr)).*;
}

// Select conversion callbacks once for mixed operands. Same-dtype spans
// inline both loads and do not pay for dynamic casts or indirect calls.
fn Reader(comptime T: type) type {
    return *const fn ([*]const u8) error{Overflow}!T;
}

fn reader(comptime T: type, dtype: DType) Reader(T) {
    return switch (dtype) {
        inline else => |d| struct {
            fn cast(ptr: [*]const u8) error{Overflow}!T {
                return toType(T, load(d.Type(), ptr));
            }
        }.cast,
    };
}

fn Kernel(comptime T: type, comptime op: Operator) type {
    return struct {
        it: *const iterator.TensorIterator,
        lhs: Reader(T),
        rhs: Reader(T),
        mixed: bool,
        check: bool,

        fn execute(raw: *const anyopaque, _: usize, start: usize, end: usize) Error!void {
            const self: *const @This() = @ptrCast(@alignCast(raw));
            var cursor = self.it.range(start, end);
            while (cursor.next()) |s| {
                if (self.mixed) {
                    try self.tail(&s, 0, true);
                } else {
                    const done = if (self.it.pattern == .strided) 0 else try vectorized.prefix(T, op, &s, self.check);
                    try self.tail(&s, done, false);
                }
            }
        }

        fn tail(self: *const @This(), s: *const iterator.Span, start: usize, comptime mixed: bool) Error!void {
            for (start..s.len) |i| {
                const a = if (mixed) try self.lhs(s.at(1, i)) else load(T, s.at(1, i));
                const b = if (mixed) try self.rhs(s.at(2, i)) else load(T, s.at(2, i));
                const value = try arithmetic(T, op, a, b);
                if (!self.check) @as(*align(1) T, @ptrCast(@constCast(s.at(0, i)))).* = value;
            }
        }
    };
}

pub fn run(comptime op: Operator, dtype: DType, dst: View, a: View, b: View) Error!void {
    if (comptime @import("../../dispatch/registry.zig").get(op).kind != .binary) @compileError("expected binary operator");
    std.debug.assert(dst.layout.dtype == dtype);
    const it = iterator.TensorIterator.init(&dst, &a, &b);
    if (it.len == 0) return;
    switch (dtype) {
        inline else => |d| {
            const T = d.Type();
            const K = Kernel(T, op);
            const mixed = a.layout.dtype != d or b.layout.dtype != d;
            var kernel: K = .{
                .it = &it,
                .mixed = mixed,
                .lhs = if (mixed) reader(T, a.layout.dtype) else undefined,
                .rhs = if (mixed) reader(T, b.layout.dtype) else undefined,
                .check = true,
            };
            // A full read-only pass ensures overflow, conversion or division
            // failure leaves an aliased or user-provided output untouched.
            if (mixed or @typeInfo(T) == .int or op == .div or op == .floor_div)
                try parallel.forRange(it.len, &kernel, K.execute);
            kernel.check = false;
            try parallel.forRange(it.len, &kernel, K.execute);
        },
    }
}

test "SIMD prefix and scalar tail preserve integer overflow atomicity" {
    inline for (.{ DType.int8, DType.uint8, DType.int16, DType.uint16, DType.int32, DType.uint32, DType.int64, DType.uint64 }) |d| {
        const T = d.Type();
        var data: [69]T = @splat(3);
        const layout = Layout.vector(d, data.len);
        var view = View{ .data = std.mem.sliceAsBytes(&data).ptr, .layout = &layout };
        view.writable = true;
        const expanded = Layout.vector(d, 1).broadcastTo(view.dims(), null).?;
        const scalar = View{ .layout = &expanded, .data = std.mem.asBytes(&@as(T, 1)).ptr };
        try run(.add, d, view, view, scalar);
        try std.testing.expectEqualSlices(T, &@as([69]T, @splat(4)), &data);
        try run(.sub, d, view, view, scalar);
        for ([_]usize{ 2, data.len - 1 }) |bad| {
            data[bad] = std.math.maxInt(T);
            const before = data;
            try std.testing.expectError(error.Overflow, run(.add, d, view, view, scalar));
            try std.testing.expectEqualSlices(T, &before, &data);
            data[bad] = 3;
        }
    }
}

test "parallel ranges, unaligned floats, and late division failure" {
    const n = 2 * 128 * 1024 + 7;
    const raw = try std.testing.allocator.alloc(u8, 1 + n * @sizeOf(f32));
    defer std.testing.allocator.free(raw);
    const layout = Layout.vector(.float32, n);
    var view = View{ .data = raw[1..].ptr, .layout = &layout };
    view.writable = true;
    const expanded = Layout.vector(.float32, 1).broadcastTo(view.dims(), null).?;
    const scalar = View{ .layout = &expanded, .data = std.mem.asBytes(&@as(f32, 3)).ptr };
    try run(.mul, .float32, view, scalar, scalar);
    try run(.div, .float32, view, view, scalar);
    for (0..n) |i| try std.testing.expectEqual(3, view.read(f32, i));
    @memset(view.mutableBytesAt(n - 1), 0);
    try std.testing.expectError(error.DivisionByZero, run(.div, .float32, view, view, view));
    try std.testing.expectEqual(3, view.read(f32, 0));
    try std.testing.expectEqual(0, view.read(f32, n - 1));
}

test "mixed strided inputs and transposed destination" {
    var data: [6]f64 = @splat(-1);
    var origin: usize = undefined;
    const layout = Layout.external(.float64, @intFromPtr(&data), &.{ 3, 2 }, &.{ 8, 24 }, &origin, null).?;
    var dst = View{ .data = @ptrFromInt(origin), .layout = &layout };
    dst.writable = true;
    const x = [_]i16{ 1, 2, 3, 4, 5, 6 };
    const y = [_]f32{ 10, 20 };
    const reversed = Layout.dense(.int16, dst.dims(), null).sliceAxis(0, 2, 3, -1, null);
    const a = View{ .data = std.mem.sliceAsBytes(&x).ptr, .layout = &reversed };
    const row = Layout.vector(.float32, 2).broadcastTo(dst.dims(), null).?;
    const b = View{ .data = std.mem.sliceAsBytes(&y).ptr, .layout = &row };
    try run(.add, .float64, dst, a, b);
    try std.testing.expectEqualSlices(f64, &.{ 15, 13, 11, 26, 24, 22 }, &data);
}
