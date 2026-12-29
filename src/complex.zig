//! PEP 3118 Zf and Zd store the real component before the imaginary component.
const std = @import("std");

pub fn Complex(comptime F: type) type {
    return extern struct {
        const Self = @This();
        pub const Component = F;
        re: F,
        im: F,

        pub fn add(a: Self, b: Self) Self {
            return .{ .re = a.re + b.re, .im = a.im + b.im };
        }

        pub fn sub(a: Self, b: Self) Self {
            return .{ .re = a.re - b.re, .im = a.im - b.im };
        }

        pub fn mul(a: Self, b: Self) Self {
            return .{ .re = a.re * b.re - a.im * b.im, .im = a.re * b.im + a.im * b.re };
        }

        pub fn div(a: Self, b: Self) error{DivisionByZero}!Self {
            if (b.re == 0 and b.im == 0) return error.DivisionByZero;
            // Divide through by the dominant component to avoid squaring
            // a very small or large denominator.
            const swap = @abs(b.re) < @abs(b.im);
            const major = if (swap) b.im else b.re;
            const ratio = (if (swap) b.re else b.im) / major;
            const x = (if (swap) a.im else a.re) / major;
            const y = (if (swap) a.re else a.im) / major;
            const denom = 1 + ratio * ratio;
            return .{
                .re = (x + y * ratio) / denom,
                .im = (if (swap) x * ratio - y else y - x * ratio) / denom,
            };
        }

        pub fn less(a: Self, b: Self) bool {
            return a.re < b.re or (a.re == b.re and a.im < b.im);
        }

        pub fn isNan(a: Self) bool {
            return std.math.isNan(a.re) or std.math.isNan(a.im);
        }
    };
}

pub fn isComplex(comptime T: type) bool {
    return T == Complex(f32) or T == Complex(f64);
}

test "complex ABI and scaled division" {
    inline for (.{ f32, f64 }) |F| {
        const T = Complex(F);
        try std.testing.expectEqual(2 * @sizeOf(F), @sizeOf(T));
        try std.testing.expectEqual(@sizeOf(F), @offsetOf(T, "im"));
        const z = T{ .re = std.math.floatMax(F), .im = std.math.floatMax(F) };
        try std.testing.expectEqual(T{ .re = 1, .im = 0 }, try z.div(z));
    }
}
