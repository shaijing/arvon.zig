//! Half-precision GEMM boundaries. The inner kernel and all partial sums
//! use f32. BF16 rounds ties to even and preserves NaNs on narrowing.
const std = @import("std");
const isa = @import("isa.zig");
const BF16 = @import("../../bfloat16.zig").BFloat16;

pub inline fn load(comptime T: type, comptime lanes: usize, p: [*]const u8) @Vector(lanes, f32) {
    const U = @Vector(lanes, u32);
    const bits = @as(*align(1) const @Vector(lanes, u16), @ptrCast(p)).*;
    return if (T == f16) @floatCast(@as(@Vector(lanes, f16), @bitCast(bits))) else blk: {
        const raw = @as(U, bits) << @splat(16);
        const nan = (raw & @as(U, @splat(0x7fffffff))) > @as(U, @splat(0x7f800000));
        break :blk @bitCast(@select(u32, nan, raw | @as(U, @splat(0x400000)), raw));
    };
}

pub fn widen(comptime T: type, dst: []f32, src: [*]const u8, offset: isize, stride: isize) void {
    const lanes = comptime isa.vectorLength(f32) orelse 1;
    var i: usize = 0;
    if (stride == 2) {
        const p = src + @as(usize, @intCast(offset));
        while (i + lanes <= dst.len) : (i += lanes) {
            dst[i..][0..lanes].* = load(T, lanes, p + i * 2);
        }
    }
    while (i < dst.len) : (i += 1) {
        const pos = offset + @as(isize, @intCast(i)) * stride;
        const value = @as(*align(1) const T, @ptrCast(src + @as(usize, @intCast(pos)))).*;
        dst[i] = if (T == f16) value else value.toF32();
    }
}

pub fn narrow(comptime T: type, dst: [*]align(1) T, src: []const f32) void {
    const lanes = comptime isa.vectorLength(f32) orelse 1;
    const U = @Vector(lanes, u32);
    var i: usize = 0;
    while (i + lanes <= src.len) : (i += lanes) {
        const x: @Vector(lanes, f32) = src[i..][0..lanes].*;
        const bits: @Vector(lanes, u16) = if (T == f16)
            @bitCast(@as(@Vector(lanes, f16), @floatCast(x)))
        else if (comptime isa.has_bf16)
            isa.narrowBf16(x)
        else blk: {
            const raw: U = @bitCast(x);
            const hi = raw >> @splat(16);
            const rounded = (raw +% @as(U, @splat(0x7fff)) +% (hi & @as(U, @splat(1)))) >> @splat(16);
            const nan = (raw & @as(U, @splat(0x7fffffff))) > @as(U, @splat(0x7f800000));
            break :blk @truncate(@select(u32, nan, hi | @as(U, @splat(0x40)), rounded));
        };
        @as(*align(1) @Vector(lanes, u16), @ptrCast(dst + i)).* = bits;
    }
    while (i < src.len) : (i += 1)
        dst[i] = if (T == f16) @floatCast(src[i]) else BF16.fromF32(src[i]);
}

test "vector BF16 conversions match scalar ties, subnormals and NaNs" {
    var input: [67]f32 = undefined;
    var mid: [67]BF16 = undefined;
    var output: [67]f32 = undefined;
    const cases = [_]u32{ 0x3f808000, 0x3f818000, 0x7f800001, 0xff800001, 0x00008001, 0x7f7fffff, 0x80000000, 0x7f800000 };
    for (&input, 0..) |*v, i| v.* = @bitCast(cases[i % cases.len]);
    narrow(BF16, &mid, &input);
    widen(BF16, &output, std.mem.asBytes(&mid), 0, 2);
    for (input, mid, output) |x, y, z| {
        try std.testing.expectEqual(BF16.fromF32(x).bits, y.bits);
        try std.testing.expectEqual(@as(u32, @bitCast(y.toF32())), @as(u32, @bitCast(z)));
    }
}
