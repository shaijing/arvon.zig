//! Software bfloat16: 1 sign bit, 8 exponent bits, 7 fraction bits.
//! All narrowing conversions round to nearest, ties to even.
const std = @import("std");

pub const BFloat16 = extern struct {
    bits: u16,

    pub fn fromBits(bits: u16) BFloat16 {
        return .{ .bits = bits };
    }

    pub fn toBits(self: BFloat16) u16 {
        return self.bits;
    }

    pub fn toF32(self: BFloat16) f32 {
        // Numeric conversion quiets signaling NaNs. Raw bit views stay exact.
        const raw = if (self.bits & 0x7fff > 0x7f80) self.bits | 0x40 else self.bits;
        return @bitCast(@as(u32, raw) << 16);
    }

    pub fn toF64(self: BFloat16) f64 {
        return self.toF32();
    }

    pub fn fromF32(x: f32) BFloat16 {
        const raw: u32 = @bitCast(x);
        const hi: u16 = @truncate(raw >> 16);
        // Keep the sign and high payload. A discarded payload must not
        // turn a NaN into infinity, so set the quiet bit explicitly.
        if (raw & 0x7fffffff > 0x7f800000) return fromBits(hi | 0x40);
        const lo: u16 = @truncate(raw);
        const up = lo > 0x8000 or (lo == 0x8000 and hi & 1 != 0);
        return fromBits(hi + @as(u16, @intFromBool(up)));
    }

    fn rounded(value: u64, shift: u6) u16 {
        const whole = value >> shift;
        const remainder = value - (whole << shift);
        const half = @as(u64, 1) << (shift - 1);
        const up = remainder > half or (remainder == half and whole & 1 != 0);
        return @intCast(whole + @as(u64, @intFromBool(up)));
    }

    /// Round the binary64 significand directly. Going through f32 first
    /// can put an input on the wrong side of a BF16 midpoint.
    pub fn fromF64(x: f64) BFloat16 {
        const raw: u64 = @bitCast(x);
        const sign: u16 = @intCast((raw >> 48) & 0x8000);
        const exp: i32 = @as(i32, @intCast((raw >> 52) & 0x7ff)) - 1023;
        const hidden = @as(u64, 1) << 52;
        const fraction = raw & (hidden - 1);
        if (exp == 1024 and fraction != 0)
            return fromBits(sign | 0x7fc0 | @as(u16, @intCast(fraction >> 45)));
        if (exp > 127) return fromBits(sign | 0x7f80);
        if (exp < -134) return fromBits(sign);
        if (exp < -126) {
            // Subnormal BF16 values are integral multiples of 2^-133.
            return fromBits(sign | rounded(hidden | fraction, @intCast(-exp - 81)));
        }
        const exponent = @as(u16, @intCast(exp + 127)) << 7;
        return fromBits(sign | (exponent + rounded(fraction, 45)));
    }

    /// The magnitude of every supported integer fits in a u64.
    pub fn fromInt(value: anytype) BFloat16 {
        const magnitude: u64 = @intCast(@abs(value));
        if (magnitude <= 255) return fromF32(@floatFromInt(value));
        const exp: u6 = @intCast(63 - @clz(magnitude));
        const sign: u16 = if (value < 0) 0x8000 else 0;
        const base = (@as(u16, exp) + 126) << 7;
        return fromBits(sign | (base + rounded(magnitude, exp - 7)));
    }
};

test "all bit patterns round-trip, numeric conversion quiets signaling NaNs" {
    for (0..65536) |i| {
        const bits: u16 = @intCast(i);
        const x = BFloat16.fromBits(bits).toF32();
        try std.testing.expectEqual(bits, BFloat16.fromBits(bits).toBits());
        const expected = if (bits & 0x7fff > 0x7f80) bits | 0x40 else bits;
        try std.testing.expectEqual(@as(u32, expected) << 16, @as(u32, @bitCast(x)));
        try std.testing.expectEqual(expected, BFloat16.fromF32(x).toBits());
        try std.testing.expectEqual(expected, BFloat16.fromF64(x).toBits());
    }
}

test "midpoints, subnormals, overflow and direct integer rounding" {
    const B = BFloat16;
    try std.testing.expectEqual(0x3f80, B.fromF32(1 + 0x1p-8).bits);
    try std.testing.expectEqual(0x3f82, B.fromF32(1 + 3 * 0x1p-8).bits);
    try std.testing.expectEqual(0x3f81, B.fromF64(1 + 0x1p-8 + 0x1p-52).bits);
    try std.testing.expectEqual(0x8000, B.fromF64(-0x1p-134).bits);
    try std.testing.expectEqual(1, B.fromF64(0x1p-133).bits);
    try std.testing.expectEqual(0x80, B.fromF64(0x1p-126 - 0x1p-134).bits);
    try std.testing.expectEqual(0x7f80, B.fromF64(0x1.ffp127).bits);
    try std.testing.expectEqual(0x5f01, B.fromInt(@as(u64, (1 << 63) + (1 << 55) + 1)).bits);
    try std.testing.expectEqual(0xdf00, B.fromInt(std.math.minInt(i64)).bits);
}
