const std = @import("std");

pub fn add(a: i64, b: i64) error{Overflow}!i64 {
    return std.math.add(i64, a, b);
}

test "checked addition" {
    try std.testing.expectEqual(10, try add(3, 7));
    try std.testing.expectError(error.Overflow, add(std.math.maxInt(i64), 1));
}
