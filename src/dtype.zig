//! Native-endian scalar types shared by tensor storage and the buffer protocol.
const std = @import("std");

pub const BFloat16 = @import("bfloat16.zig").BFloat16;
const cm = @import("complex.zig");

pub const DType = enum(u8) {
    boolean,
    int8,
    int16,
    int32,
    int64,
    uint8,
    uint16,
    uint32,
    uint64,
    bfloat16,
    float16,
    float32,
    float64,
    complex64,
    complex128,

    pub fn Type(comptime self: DType) type {
        return switch (self) {
            .boolean => bool,
            .int8 => i8,
            .int16 => i16,
            .int32 => i32,
            .int64 => i64,
            .uint8 => u8,
            .uint16 => u16,
            .uint32 => u32,
            .uint64 => u64,
            .bfloat16 => BFloat16,
            .float16 => f16,
            .float32 => f32,
            .float64 => f64,
            .complex64 => cm.Complex(f32),
            .complex128 => cm.Complex(f64),
        };
    }

    pub fn name(self: DType) [:0]const u8 {
        return if (self == .boolean) "bool" else @tagName(self);
    }

    pub fn width(self: DType) usize {
        return switch (self) {
            inline else => |d| @sizeOf(d.Type()),
        };
    }

    pub fn format(self: DType) ?[:0]const u8 {
        return switch (self) {
            .boolean => "?",
            .int8 => "b",
            .int16 => "h",
            .int32 => "i",
            .int64 => "q",
            .uint8 => "B",
            .uint16 => "H",
            .uint32 => "I",
            .uint64 => "Q",
            .bfloat16 => null, // PEP 3118 has no BF16 format.
            .float16 => "e",
            .float32 => "f",
            .float64 => "d",
            .complex64 => "Zf",
            .complex128 => "Zd",
        };
    }

    pub fn parse(s: []const u8) ?DType {
        if (std.mem.eql(u8, s, "bf16")) return .bfloat16;
        if (std.mem.eql(u8, s, "int")) return .int64;
        if (std.mem.eql(u8, s, "complex")) return .complex128;
        if (std.mem.eql(u8, s, "float")) return .float64;
        if (std.mem.eql(u8, s, "bool_")) return .boolean;
        inline for (std.meta.tags(DType)) |d| {
            if (std.mem.eql(u8, s, d.name())) return d;
        }
        return null;
    }

    pub fn fromFormat(s: []const u8, size: isize) ?DType {
        if (s.len == 0) return null;
        const code = if (std.mem.indexOfScalar(u8, "@=<>!", s[0]) != null) blk: {
            const endian = @import("builtin").cpu.arch.endian();
            switch (s[0]) {
                '@', '=' => {},
                '<' => if (endian != .little) return null,
                '>', '!' => if (endian != .big) return null,
                else => return null,
            }
            break :blk s[1..];
        } else s;
        if (code.len == 1 and (code[0] == 'l' or code[0] == 'L')) return switch (size) {
            4 => if (code[0] == 'l') .int32 else .uint32,
            8 => if (code[0] == 'l') .int64 else .uint64,
            else => null,
        };
        inline for (std.meta.tags(DType)) |d| {
            if (d.format()) |fmt| {
                if (std.mem.eql(u8, code, fmt) and size == d.width()) return d;
            }
        }
        return null;
    }

    pub fn isFloat(self: DType) bool {
        return self == .bfloat16 or self == .float16 or self == .float32 or self == .float64;
    }

    pub fn isComplex(self: DType) bool {
        return self == .complex64 or self == .complex128;
    }

    pub fn unsigned(self: DType) bool {
        return switch (self) {
            .uint8, .uint16, .uint32, .uint64 => true,
            else => false,
        };
    }

    const promotion_table = blk: {
        @setEvalBranchQuota(50000);
        const tags = std.meta.tags(DType);
        var table: [tags.len][tags.len]DType = undefined;
        for (tags, 0..) |a, i| {
            for (tags[0 .. i + 1], 0..) |b, j| {
                const result = promotionRule(a, b);
                if (result != promotionRule(b, a) or (a == b and result != a))
                    @compileError("inconsistent promotion: " ++ @tagName(a) ++ "/" ++ @tagName(b));
                table[i][j] = result;
                table[j][i] = result;
            }
        }
        break :blk table;
    };

    pub inline fn promote(a: DType, b: DType) DType {
        return promotion_table[@backingInt(a)][@backingInt(b)];
    }

    fn promotionRule(a: DType, b: DType) DType {
        if (a == b or b == .boolean) return a;
        if (a == .boolean) return b;
        if (a == .complex128 or b == .complex128) return .complex128;
        if (a.isComplex() or b.isComplex()) {
            const other = if (a.isComplex()) b else a;
            return if (other.promotionRule(.float32) == .float64) .complex128 else .complex64;
        }
        if (a == .float64 or b == .float64) return .float64;
        if (a.isFloat() or b.isFloat()) {
            if (a.isFloat() and b.isFloat()) return .float32;
            const integer = if (a.isFloat()) b else a;
            if ((a == .bfloat16 or b == .bfloat16) and integer.width() == 1) return .bfloat16;
            if ((a == .float16 or b == .float16) and integer.width() == 1) return .float16;
            return if (integer.width() <= 2) .float32 else .float64;
        }
        if (a.unsigned() == b.unsigned()) return if (a.width() > b.width()) a else b;
        const u = if (a.unsigned()) a else b;
        const signed = if (a.unsigned()) b else a;
        if (signed.width() > u.width()) return signed;
        return switch (u) {
            .uint8 => .int16,
            .uint16 => .int32,
            .uint32 => .int64,
            .uint64 => .float64,
            else => unreachable,
        };
    }
};

pub fn cast(comptime T: type, x: anytype) error{Overflow}!T {
    if (T == @TypeOf(x)) return x;
    if (@TypeOf(x) == BFloat16) return cast(T, x.toF32());
    if (comptime cm.isComplex(T)) {
        if (comptime cm.isComplex(@TypeOf(x))) return .{ .re = @floatCast(x.re), .im = @floatCast(x.im) };
        return .{ .re = try cast(T.Component, x), .im = 0 };
    }
    if (comptime cm.isComplex(@TypeOf(x))) {
        if (T == bool) return x.re != 0 or x.im != 0;
        return cast(T, x.re);
    }
    if (T == bool) return x != 0;
    if (@TypeOf(x) == bool) return cast(T, @as(u8, @intFromBool(x)));
    if (T == BFloat16) {
        if (@TypeOf(x) == f64) return BFloat16.fromF64(x);
        if (@typeInfo(@TypeOf(x)) == .float) return BFloat16.fromF32(x);
        return BFloat16.fromInt(x);
    }
    if (@typeInfo(T) == .float) {
        return if (@typeInfo(@TypeOf(x)) == .float) @floatCast(x) else @floatFromInt(x);
    }
    if (@typeInfo(@TypeOf(x)) == .float) {
        const value: f64 = @trunc(@as(f64, x));
        const lower: f64 = @floatFromInt(std.math.minInt(T));
        const upper: f64 = @floatFromInt(@as(i128, std.math.maxInt(T)) + 1);
        if (!(value >= lower and value < upper)) return error.Overflow;
        return @intFromFloat(value);
    }
    return std.math.cast(T, x) orelse error.Overflow;
}

test "promotion and checked casts" {
    try std.testing.expectEqual(DType.int32, DType.promote(.int16, .uint16));
    try std.testing.expectEqual(DType.float64, DType.promote(.float32, .int32));
    try std.testing.expectError(error.Overflow, cast(u64, @as(f64, 0x1p64)));
}
