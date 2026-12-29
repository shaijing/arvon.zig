const std = @import("std");
pub const Complex = @import("complex.zig").Complex;
pub const isComplex = @import("complex.zig").isComplex;
pub const BFloat16 = @import("dtype.zig").BFloat16;
pub const DType = @import("dtype.zig").DType;
pub const cast = @import("dtype.zig").cast;
pub const device = @import("core/device.zig");
pub const DeviceLocation = device.DeviceLocation;
pub const Device = device.Device;
pub const Shape = @import("core/shape.zig").Shape;
pub const AbstractValue = @import("dispatch/abstract.zig").AbstractValue;
pub const Layout = @import("core/layout.zig").Layout;
pub const View = @import("core/view.zig").View;
pub const CpuView = View(.cpu);

fn wideSum(values: []align(1) const i64) i128 {
    // Even a maximum-length slice of i64 values fits in an i128 accumulator.
    var total: i128 = 0;
    for (values) |value| total += value;
    return total;
}

pub fn sum(values: []align(1) const i64) error{Overflow}!i64 {
    return sumView(.{ .data = std.mem.sliceAsBytes(values).ptr, .layout = &Layout.vector(.int64, values.len) });
}

pub fn sumSquares(values: []align(1) const i64) error{Overflow}!i64 {
    var total: i64 = 0;
    for (values) |value| total = try std.math.add(i64, total, try std.math.mul(i64, value, value));
    return total;
}

test "checked reductions" {
    const max = std.math.maxInt(i64);
    try std.testing.expectEqual(max, try sum(&.{ max, 1, -1 }));
    try std.testing.expectError(error.Overflow, sum(&.{ max, 1 }));
    try std.testing.expectEqual(25, try sumSquares(&.{ -3, 4 }));
    try std.testing.expectError(error.Overflow, sumSquares(&.{max}));
}

pub const Op = enum { add, sub, mul, floor_div, div };

pub fn arithmetic(comptime T: type, op: Op, a: T, b: T) error{ Overflow, DivisionByZero, InvalidOperation }!T {
    if (comptime isComplex(T)) return switch (op) {
        .add => a.add(b),
        .sub => a.sub(b),
        .mul => a.mul(b),
        .div => a.div(b),
        .floor_div => error.InvalidOperation,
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
    };
    return switch (op) {
        .add => std.math.add(T, a, b),
        .sub => std.math.sub(T, a, b),
        .mul => std.math.mul(T, a, b),
        .floor_div => blk: {
            if (@typeInfo(T).int.signedness == .signed and a == std.math.minInt(T) and b == -1) return error.Overflow;
            break :blk @divFloor(a, b);
        },
        .div => error.InvalidOperation,
    };
}

pub fn compute(comptime op: Op, a: i64, b: i64) !i64 {
    return arithmetic(i64, op, a, b);
}

pub const Reduction = enum { sum, squares, min, max, mean };
pub const Result = union(enum) { signed: i64, unsigned: u64, float: f64, boolean: bool, complex: Complex(f64) };

pub fn reduceTyped(comptime d: DType, view: CpuView, op: Reduction) error{Overflow}!Result {
    const T = d.Type();
    if (comptime d.isComplex()) {
        var total = Complex(f64){ .re = 0, .im = 0 };
        for (0..view.len()) |i| {
            const v = try cast(Complex(f64), view.read(T, i));
            switch (op) {
                .sum, .mean => total = total.add(v),
                .squares => total = total.add(v.mul(v)),
                .min, .max => {
                    if (v.isNan()) return .{ .complex = v };
                    if (i == 0 or (if (op == .min) v.less(total) else total.less(v))) total = v;
                },
            }
        }
        if (op == .mean) {
            const n: f64 = @floatFromInt(view.len());
            total.re /= n;
            total.im /= n;
        }
        return .{ .complex = total };
    }
    if (comptime d.isFloat()) {
        var total: f64 = 0;
        for (0..view.len()) |i| {
            const v = try cast(f64, view.read(T, i));
            switch (op) {
                .min, .max => {
                    if (std.math.isNan(v)) return .{ .float = v };
                    if (i == 0 or (if (op == .min) v < total else v > total)) total = v;
                },
                .squares => total += v * v,
                .sum, .mean => total += v,
            }
        }
        return .{ .float = if (op == .mean) total / @as(f64, @floatFromInt(view.len())) else total };
    }
    if (op == .min or op == .max) {
        var best = view.read(T, 0);
        for (1..view.len()) |i| {
            const v = view.read(T, i);
            if (T == bool) {
                best = if (op == .min) best and v else best or v;
            } else {
                if (if (op == .min) v < best else v > best) best = v;
            }
        }
        if (T == bool) return .{ .boolean = best };
        if (comptime d.unsigned()) return .{ .unsigned = best };
        return .{ .signed = best };
    }
    // Preserve the contiguous int64 fast path.
    if (d == .int64) return switch (op) {
        .sum => .{ .signed = try sumView(view) },
        .squares => .{ .signed = try squaresView(view) },
        .mean => .{ .float = meanView(view) },
        else => unreachable,
    };
    var total: i128 = 0;
    for (0..view.len()) |i| {
        const raw = view.read(T, i);
        const v: i128 = if (T == bool) @intFromBool(raw) else raw;
        if (op == .squares) {
            // Any larger magnitude already exceeds a 64-bit accumulator.
            if (@abs(v) > std.math.maxInt(u32)) return error.Overflow;
            total += v * v;
        } else total += v;
    }
    if (op == .mean) return .{ .float = @as(f64, @floatFromInt(total)) / @as(f64, @floatFromInt(view.len())) };
    if (comptime d.unsigned()) return .{ .unsigned = try cast(u64, total) };
    return .{ .signed = try cast(i64, total) };
}

pub fn reduce(view: CpuView, op: Reduction) error{Overflow}!Result {
    return switch (view.layout.dtype) {
        inline else => |d| reduceTyped(d, view, op),
    };
}

pub fn mean(values: []align(1) const i64) f64 {
    return meanView(.{ .data = std.mem.sliceAsBytes(values).ptr, .layout = &Layout.vector(.int64, values.len) });
}

test "tensor arithmetic" {
    try std.testing.expectEqual(10, try compute(.add, 3, 7));
    try std.testing.expectError(error.Overflow, compute(.add, std.math.maxInt(i64), 1));
    try std.testing.expectEqual(-3, try compute(.floor_div, -5, 2));
    try std.testing.expectError(error.DivisionByZero, compute(.floor_div, 0, 0));
    try std.testing.expectError(error.Overflow, compute(.floor_div, std.math.minInt(i64), -1));
    try std.testing.expectEqual(1.5, mean(&.{ 1, 2 }));
}

fn wideSumView(view: CpuView) i128 {
    if (view.contiguous()) |values| return wideSum(values);
    var total: i128 = 0;
    for (0..view.len()) |i| total += view.at(i);
    return total;
}

pub fn sumView(view: CpuView) error{Overflow}!i64 {
    return std.math.cast(i64, wideSumView(view)) orelse error.Overflow;
}

pub fn squaresView(view: CpuView) error{Overflow}!i64 {
    if (view.contiguous()) |values| return sumSquares(values);
    var total: i64 = 0;
    for (0..view.len()) |i| {
        const value = view.at(i);
        total = try std.math.add(i64, total, try std.math.mul(i64, value, value));
    }
    return total;
}

pub fn meanView(view: CpuView) f64 {
    const total: f64 = @floatFromInt(wideSumView(view));
    return total / @as(f64, @floatFromInt(view.len()));
}

pub const dispatch = @import("dispatch/dispatcher.zig");
pub const shutdownThreadPool = @import("kernels/cpu/parallel.zig").shutdown;
pub const emptyScratchCache = @import("kernels/cpu/parallel.zig").emptyCache;
pub const TensorIterator = @import("core/iterator.zig").TensorIterator;
pub const ReductionPlan = @import("ops/reduction.zig").Plan;
pub const MatmulPlan = @import("ops/matmul.zig").Plan;
pub const mutation = @import("ops/mutation.zig");
test {
    _ = dispatch;
    _ = dispatch.registry;
    _ = @import("ops/infer.zig");
    _ = dispatch.kernels;
    _ = @import("dispatch/abstract.zig");
    _ = @import("core/layout.zig");
    _ = @import("core/view.zig");
    _ = dispatch.context;
    _ = dispatch.placement;
    _ = dispatch.promotion;
    _ = dispatch.autocast;
    _ = dispatch.custom;
    _ = device;
    _ = @import("core/shape.zig");
    _ = @import("core/iterator.zig");
    _ = @import("kernels/cpu/binary.zig");
    _ = @import("kernels/cuda/matmul.zig");
    _ = @import("kernels/cpu/parallel.zig");
    _ = @import("kernels/cpu/vectorized.zig");
    _ = @import("ops/reduction.zig");
    _ = @import("ops/matmul.zig");
}

pub const GradNode = @import("dispatch/autograd.zig").Node;
pub const memory = @import("allocator.zig");
pub const storage_cache = @import("core/storage_cache.zig");
pub const Storage = @import("core/storage.zig").Storage;
test {
    _ = @import("dispatch/autograd.zig");
    _ = @import("core/storage.zig");
    _ = storage_cache;
    _ = memory;
}
