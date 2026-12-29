const std = @import("std");

pub fn add(a: i64, b: i64) error{Overflow}!i64 {
    return std.math.add(i64, a, b);
}

test "checked addition" {
    try std.testing.expectEqual(10, try add(3, 7));
    try std.testing.expectError(error.Overflow, add(std.math.maxInt(i64), 1));
}

pub fn sum(values: []align(1) const i64) error{Overflow}!i64 {
    // Even a maximum-length slice of i64 values fits in an i128 accumulator.
    var total: i128 = 0;
    for (values) |value| total += value;
    return std.math.cast(i64, total) orelse error.Overflow;
}

pub fn sumSquares(values: []align(1) const i64) error{Overflow}!i64 {
    var total: i64 = 0;
    for (values) |value| total = try add(total, try std.math.mul(i64, value, value));
    return total;
}

test "checked reductions" {
    const max = std.math.maxInt(i64);
    try std.testing.expectEqual(max, try sum(&.{ max, 1, -1 }));
    try std.testing.expectError(error.Overflow, sum(&.{ max, 1 }));
    try std.testing.expectEqual(25, try sumSquares(&.{ -3, 4 }));
    try std.testing.expectError(error.Overflow, sumSquares(&.{max}));
}
