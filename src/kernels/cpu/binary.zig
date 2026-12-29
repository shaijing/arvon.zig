//! Binary CPU dispatch. Views already have a common shape. The binding
//! snapshots partial overlap and validates dtype promotion before entry.
const std = @import("std");
const core = @import("../../root.zig");
const iterator = @import("../../core/iterator.zig");
const vectorized = @import("vectorized.zig");
const parallel = @import("parallel.zig");
const View = core.CpuView;
const Error = parallel.Error;

inline fn load(comptime T: type, ptr: [*]const u8) T {
    if (T == bool) return ptr[0] != 0;
    return @as(*align(1) const T, @ptrCast(ptr)).*;
}

// Select conversion callbacks once for mixed operands. Same-dtype spans
// inline both loads and do not pay for dynamic casts or indirect calls.
fn Reader(comptime T: type) type {
    return *const fn ([*]const u8) error{Overflow}!T;
}

fn reader(comptime T: type, dtype: core.DType) Reader(T) {
    return switch (dtype) {
        inline else => |d| struct {
            fn cast(ptr: [*]const u8) error{Overflow}!T {
                return core.cast(T, load(d.Type(), ptr));
            }
        }.cast,
    };
}

fn Kernel(comptime T: type, comptime op: core.Op) type {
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
                const value = try core.arithmetic(T, op, a, b);
                if (!self.check) @as(*align(1) T, @ptrCast(@constCast(s.at(0, i)))).* = value;
            }
        }
    };
}

pub fn run(comptime op: core.Op, dtype: core.DType, dst: View, a: View, b: View) Error!void {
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
    inline for (.{ core.DType.int8, core.DType.uint8, core.DType.int16, core.DType.uint16, core.DType.int32, core.DType.uint32, core.DType.int64, core.DType.uint64 }) |d| {
        const T = d.Type();
        var data: [69]T = @splat(3);
        const layout = core.Layout.vector(d, data.len);
        var view = View{ .data = std.mem.sliceAsBytes(&data).ptr, .layout = &layout };
        view.writable = true;
        const expanded = core.Layout.vector(d, 1).broadcastTo(view.dims()).?;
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
    const layout = core.Layout.vector(.float32, n);
    var view = View{ .data = raw[1..].ptr, .layout = &layout };
    view.writable = true;
    const expanded = core.Layout.vector(.float32, 1).broadcastTo(view.dims()).?;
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
    const layout = core.Layout.external(.float64, @intFromPtr(&data), &.{ 3, 2 }, &.{ 8, 24 }, &origin).?;
    var dst = View{ .data = @ptrFromInt(origin), .layout = &layout };
    dst.writable = true;
    const x = [_]i16{ 1, 2, 3, 4, 5, 6 };
    const y = [_]f32{ 10, 20 };
    const reversed = core.Layout.dense(.int16, dst.dims()).sliceAxis(0, 2, 3, -1);
    const a = View{ .data = std.mem.sliceAsBytes(&x).ptr, .layout = &reversed };
    const row = core.Layout.vector(.float32, 2).broadcastTo(dst.dims()).?;
    const b = View{ .data = std.mem.sliceAsBytes(&y).ptr, .layout = &row };
    try run(.add, .float64, dst, a, b);
    try std.testing.expectEqualSlices(f64, &.{ 15, 13, 11, 26, 24, 22 }, &data);
}
