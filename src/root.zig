const std = @import("std");

fn wideSum(values: []align(1) const i64) i128 {
    // Even a maximum-length slice of i64 values fits in an i128 accumulator.
    var total: i128 = 0;
    for (values) |value| total += value;
    return total;
}

pub fn sum(values: []align(1) const i64) error{Overflow}!i64 {
    return std.math.cast(i64, wideSum(values)) orelse error.Overflow;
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

pub const Op = enum { add, sub, mul, floor_div };

pub fn compute(comptime op: Op, a: i64, b: i64) error{ Overflow, DivisionByZero }!i64 {
    return switch (op) {
        .add => std.math.add(i64, a, b),
        .sub => std.math.sub(i64, a, b),
        .mul => std.math.mul(i64, a, b),
        .floor_div => blk: {
            if (b == 0) return error.DivisionByZero;
            if (a == std.math.minInt(i64) and b == -1) return error.Overflow;
            break :blk @divFloor(a, b);
        },
    };
}

pub fn mean(values: []align(1) const i64) f64 {
    const total: f64 = @floatFromInt(wideSum(values));
    return total / @as(f64, @floatFromInt(values.len));
}

test "array arithmetic" {
    try std.testing.expectEqual(10, try compute(.add, 3, 7));
    try std.testing.expectError(error.Overflow, compute(.add, std.math.maxInt(i64), 1));
    try std.testing.expectEqual(-3, try compute(.floor_div, -5, 2));
    try std.testing.expectError(error.DivisionByZero, compute(.floor_div, 0, 0));
    try std.testing.expectError(error.Overflow, compute(.floor_div, std.math.minInt(i64), -1));
    try std.testing.expectEqual(1.5, mean(&.{ 1, 2 }));
}
