//! Scalar and tensor reductions share the same wide accumulator.
const std = @import("std");
const CpuView = @import("../../core/view.zig").View(.cpu);
const DType = @import("../../dtype.zig").DType;
const Layout = @import("../../core/layout.zig").Layout;
const Operator = @import("../../dispatch/primitive.zig").Operator;
const Complex = @import("../../complex.zig").Complex;
const cast = @import("../../dtype.zig").cast;
const registry = @import("../../dispatch/registry.zig");
const reduction = @import("../../ops/reduction.zig");
const Result = reduction.Result;

pub fn run(comptime op: Operator, data: [*]const u8, plan: *const reduction.Plan, dst: CpuView) error{ Overflow, InvalidOperation }!void {
    if (comptime registry.get(op).kind != .reduction) @compileError("expected reduction operator");
    if (dst.len() == 0) return;
    const inner = &plan.inner;
    const outer = &plan.outer;
    switch (inner.dtype) {
        inline else => |d| {
            const T = comptime reduction.outputType(d, op).Type();
            const out: [*]align(1) T = @ptrCast(@constCast(dst.first()));
            var layout = inner.*;
            const slice = CpuView{ .data = data, .layout = &layout };
            for (0..outer.len()) |i| {
                if (inner.len() != 0) layout.offset = outer.position(i);
                const value = try reduceSlice(d, slice, op);
                out[i] = switch (value) {
                    inline else => |v| try cast(T, v),
                };
            }
        },
    }
}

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
    try std.testing.expectEqual(1.5, mean(&.{ 1, 2 }));
}

pub fn reduceTyped(comptime d: DType, view: CpuView, op: Operator) error{ Overflow, InvalidOperation }!Result {
    if (registry.get(op).kind != .reduction) return error.InvalidOperation;
    return reduceSlice(d, view, op);
}

fn reduceSlice(comptime d: DType, view: CpuView, op: Operator) error{Overflow}!Result {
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
                else => unreachable,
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
                else => unreachable,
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

pub fn reduce(view: CpuView, op: Operator) error{ Overflow, InvalidOperation }!Result {
    return switch (view.layout.dtype) {
        inline else => |d| reduceTyped(d, view, op),
    };
}

pub fn mean(values: []align(1) const i64) f64 {
    return meanView(.{ .data = std.mem.sliceAsBytes(values).ptr, .layout = &Layout.vector(.int64, values.len) });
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

test "independent axes retain negative strides, rank and promoted dtype" {
    const values = [_]i16{ 1, 2, 3, 4, 5, 6 };
    const src_layout = Layout.dense(.int16, &.{ 2, 3 }, null).sliceAxis(0, 1, 2, -1, null);
    const src = CpuView{ .layout = &src_layout, .data = std.mem.sliceAsBytes(&values).ptr };
    var axes: reduction.Plan.Axes = @splat(false);
    axes[1] = true;
    const plan = try reduction.Plan.init(src_layout, .sum, axes, true, null);
    try std.testing.expectEqual(DType.int64, plan.dtype);
    try std.testing.expectEqualSlices(isize, &.{ 2, 1 }, plan.dims());
    var buf: [2]i64 = undefined;
    const dst_layout = Layout.dense(.int64, plan.dims(), null);
    const dst = CpuView{ .layout = &dst_layout, .data = std.mem.sliceAsBytes(&buf).ptr, .writable = true };
    try run(.sum, src.data, &plan, dst);
    try std.testing.expectEqualSlices(i64, &.{ 15, 6 }, &buf);
}

test "empty and overflowing reductions report errors before returning a result" {
    const empty_layout = Layout.vector(.int64, 0);
    const empty = CpuView{ .layout = &empty_layout, .data = (&[_]u8{}).ptr };
    try std.testing.expectError(error.EmptyReduction, reduction.Plan.init(empty_layout, .max, @splat(true), false, null));
    try std.testing.expectEqual(0, (try reduce(empty, .sum)).signed);
    const values = [_]i64{ std.math.maxInt(i64), 1 };
    const src_layout = Layout.vector(.int64, 2);
    const src = CpuView{ .layout = &src_layout, .data = std.mem.sliceAsBytes(&values).ptr };
    const plan = try reduction.Plan.init(src_layout, .sum, @splat(true), false, null);
    var buf: [1]i64 = undefined;
    const dst_layout = Layout.dense(.int64, plan.dims(), null);
    const dst = CpuView{ .layout = &dst_layout, .data = std.mem.sliceAsBytes(&buf).ptr, .writable = true };
    try std.testing.expectError(error.Overflow, run(.sum, src.data, &plan, dst));
}

test "unified operator rejects non-reductions on the scalar path" {
    const values = [_]i64{ 3, 5 };
    const view = CpuView{ .layout = &Layout.vector(.int64, values.len), .data = std.mem.sliceAsBytes(&values).ptr };
    try std.testing.expectError(error.InvalidOperation, reduce(view, .mul));
    try std.testing.expectEqual(8, (try reduce(view, .sum)).signed);
}
