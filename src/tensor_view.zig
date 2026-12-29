//! Non-owning one-dimensional layout. Offset and strides are bytes,
//! relative to the start of the original storage, including for nested slices.
const std = @import("std");
pub const TensorView = extern struct {
    const DType = @import("dtype.zig").DType;

    data: [*]const u8,
    dtype: DType,
    shape: [1]isize,
    strides: [1]isize,
    offset: isize,
    writable: bool = false,

    pub fn hasInternalOverlap(self: TensorView) bool {
        return self.len() > 1 and @abs(self.strides[0]) < self.dtype.width();
    }

    // Compare addresses, not Storage identities: distinct exporters can alias.
    pub fn overlaps(self: TensorView, other: TensorView) bool {
        if (self.len() == 0 or other.len() == 0) return false;
        const a = @intFromPtr(self.first());
        const b = @intFromPtr(self.bytesAt(self.len() - 1));
        const c = @intFromPtr(other.first());
        const d = @intFromPtr(other.bytesAt(other.len() - 1));
        return @min(a, b) <= @max(c, d) + (other.dtype.width() - 1) and
            @min(c, d) <= @max(a, b) + (self.dtype.width() - 1);
    }

    pub fn mutableBytesAt(self: TensorView, i: usize) []u8 {
        std.debug.assert(self.writable and !self.hasInternalOverlap());
        return @constCast(self.bytesAt(i)[0..self.dtype.width()]);
    }

    pub fn init(values: []align(1) const i64) TensorView {
        return fromBytes(std.mem.sliceAsBytes(values), .int64);
    }

    pub fn fromBytes(bytes: []const u8, dtype: DType) TensorView {
        const width = dtype.width();
        return .{
            .data = bytes.ptr,
            .dtype = dtype,
            .shape = .{@intCast(@divExact(bytes.len, width))},
            .strides = .{@intCast(width)},
            .offset = 0,
        };
    }

    pub fn len(self: TensorView) usize {
        return @intCast(self.shape[0]);
    }

    pub fn nbytes(self: TensorView) usize {
        return self.len() * self.dtype.width();
    }

    pub fn isContiguous(self: TensorView) bool {
        return self.shape[0] <= 1 or self.strides[0] == self.dtype.width();
    }

    pub fn reinterpret(self: TensorView, dtype: DType) ?TensorView {
        var result = self;
        result.dtype = dtype;
        const width = dtype.width();
        if (width != self.dtype.width()) {
            if (!self.isContiguous() or self.nbytes() % width != 0) return null;
            result.shape[0] = @intCast(self.nbytes() / width);
            result.strides[0] = @intCast(width);
        }
        return result;
    }

    pub fn first(self: TensorView) [*]const u8 {
        return self.data + @as(usize, @intCast(self.offset));
    }

    pub fn bytesAt(self: TensorView, i: usize) [*]const u8 {
        std.debug.assert(i < self.len());
        const pos = self.offset + @as(isize, @intCast(i)) * self.strides[0];
        return self.data + @as(usize, @intCast(pos));
    }

    pub fn read(self: TensorView, comptime T: type, i: usize) T {
        std.debug.assert(@sizeOf(T) == self.dtype.width());
        const ptr = self.bytesAt(i);
        if (T == bool) return ptr[0] != 0;
        return @as(*align(1) const T, @ptrCast(ptr)).*;
    }

    pub fn readAs(self: TensorView, comptime T: type, i: usize) error{Overflow}!T {
        return switch (self.dtype) {
            inline else => |d| @import("dtype.zig").cast(T, self.read(d.Type(), i)),
        };
    }

    pub fn contiguous(self: TensorView) ?[]align(1) const i64 {
        if (self.dtype != .int64 or !self.isContiguous()) return null;
        const ptr: [*]align(1) const i64 = @ptrCast(self.first());
        return ptr[0..self.len()];
    }

    pub fn at(self: TensorView, i: usize) i64 {
        std.debug.assert(self.dtype == .int64);
        return self.read(i64, i);
    }

    /// start, count and step have already been normalized by PySlice_AdjustIndices.
    /// A singleton can have a step larger than the representable byte
    /// stride. Its only element is at the offset regardless of stride.
    pub fn slice(self: TensorView, start: isize, count: isize, step: isize) TensorView {
        var result = self;
        result.shape[0] = count;
        if (count != 0) result.offset += start * self.strides[0];
        result.strides[0] = std.math.mul(isize, self.strides[0], step) catch blk: {
            std.debug.assert(count <= 1);
            break :blk @intCast(self.dtype.width());
        };
        return result;
    }
};

test "compose reversed and stepped views" {
    const data = [_]i64{ 0, 1, 2, 3, 4, 5 };
    const reversed = TensorView.init(&data).slice(5, 3, -2);
    try std.testing.expectEqual(5, reversed.at(0));
    try std.testing.expectEqual(1, reversed.at(2));
    try std.testing.expect(reversed.contiguous() == null);
    const nested = reversed.slice(2, 2, -1);
    try std.testing.expectEqual(8, nested.offset);
    try std.testing.expectEqual(16, nested.strides[0]);
    try std.testing.expectEqual(3, nested.at(1));
    try std.testing.expectEqual(5, reversed.slice(0, 1, std.math.maxInt(isize)).at(0));
    try std.testing.expectEqual(0, reversed.slice(-1, 0, -1).len());
}

test "overlap checks consider strides, independent origins and empty views" {
    const data = [_]i64{ 1, 2, 3, 4 };
    const a = TensorView.init(&data);
    const tail = TensorView.init(data[2..]);
    try std.testing.expect(!a.slice(0, 2, 1).overlaps(tail));
    try std.testing.expect(a.slice(3, 3, -1).overlaps(tail));
    try std.testing.expect(!a.overlaps(a.slice(0, 0, 1)));
    try std.testing.expect(!a.slice(3, 4, -1).hasInternalOverlap());
    var broadcast = a;
    broadcast.strides[0] = 0;
    try std.testing.expect(broadcast.hasInternalOverlap());
    try std.testing.expect(!broadcast.slice(0, 1, 1).hasInternalOverlap());
}
