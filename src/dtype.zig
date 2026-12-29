//! Native-endian scalar types shared by array storage and the buffer protocol.
const std = @import("std");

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
    float32,
    float64,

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
            .float32 => f32,
            .float64 => f64,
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

    pub fn format(self: DType) [:0]const u8 {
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
            .float32 => "f",
            .float64 => "d",
        };
    }

    pub fn parse(s: []const u8) ?DType {
        if (std.mem.eql(u8, s, "int")) return .int64;
        if (std.mem.eql(u8, s, "float")) return .float64;
        if (std.mem.eql(u8, s, "bool_")) return .boolean;
        inline for (std.meta.tags(DType)) |d| {
            if (std.mem.eql(u8, s, d.name())) return d;
        }
        return null;
    }

    pub fn fromFormat(s: []const u8, size: isize) ?DType {
        if (s.len == 2) {
            const endian = @import("builtin").cpu.arch.endian();
            switch (s[0]) {
                '@', '=' => {},
                '<' => if (endian != .little) return null,
                '>', '!' => if (endian != .big) return null,
                else => return null,
            }
        } else if (s.len != 1) return null;
        const code = s[s.len - 1];
        if (code == 'l' or code == 'L') return switch (size) {
            4 => if (code == 'l') .int32 else .uint32,
            8 => if (code == 'l') .int64 else .uint64,
            else => null,
        };
        inline for (std.meta.tags(DType)) |d| {
            if (code == d.format()[0] and size == d.width()) return d;
        }
        return null;
    }

    pub fn isFloat(self: DType) bool {
        return self == .float32 or self == .float64;
    }

    pub fn unsigned(self: DType) bool {
        return switch (self) {
            .uint8, .uint16, .uint32, .uint64 => true,
            else => false,
        };
    }

    pub fn promote(a: DType, b: DType) DType {
        if (a == b or b == .boolean) return a;
        if (a == .boolean) return b;
        if (a == .float64 or b == .float64) return .float64;
        if (a.isFloat() or b.isFloat()) {
            const integer = if (a.isFloat()) b else a;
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
    if (T == bool) return x != 0;
    if (@TypeOf(x) == bool) return cast(T, @as(u8, @intFromBool(x)));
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
