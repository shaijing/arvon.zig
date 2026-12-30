//! Logical sizes only. No addresses, strides, backends or Python types.
const std = @import("std");

pub const Shape = extern struct {
    pub const max_rank = 32;
    pub const Axes = [max_rank]isize;
    pub const zeros: Axes = @splat(0);

    pub const inline_rank = 4;
    const Values = extern union {
        local: [inline_rank]isize,
        borrowed: [*]const isize,
    };

    rank: usize = 0,
    values: Values = .{ .local = @splat(0) },

    /// Short shapes are self-contained. For higher ranks the caller must
    /// keep the input alive, or use initCopy with an independent buffer.
    pub fn init(sizes: []const isize) error{Overflow}!Shape {
        _ = count(sizes, 1) orelse return error.Overflow;
        return borrow(sizes);
    }

    fn borrow(sizes: []const isize) Shape {
        var shape = Shape{ .rank = sizes.len };
        if (sizes.len <= inline_rank) {
            @memcpy(shape.values.local[0..sizes.len], sizes);
        } else {
            shape.values = .{ .borrowed = sizes.ptr };
        }
        return shape;
    }

    /// The output of inference may outlive its temporary input dimensions.
    pub fn initCopy(sizes: []const isize, storage: ?*Axes) error{Overflow}!Shape {
        _ = count(sizes, 1) orelse return error.Overflow;
        if (sizes.len > inline_rank and storage == null) return error.Overflow;
        return copy(sizes, storage);
    }

    pub fn copy(sizes: []const isize, storage: ?*Axes) Shape {
        std.debug.assert(sizes.len <= max_rank);
        if (sizes.len <= inline_rank) return borrow(sizes);
        const dest = storage.?[0..sizes.len];
        @memmove(dest, sizes);
        return borrow(dest);
    }

    pub inline fn dims(self: *const Shape) []const isize {
        if (self.rank <= inline_rank) return self.values.local[0..self.rank];
        return self.values.borrowed[0..self.rank];
    }

    // Even an empty array needs representable strides on every non-empty axis.
    pub fn count(values: []const isize, width: usize) ?usize {
        if (values.len > max_rank or width == 0) return null;
        var n: usize = 1;
        var empty = false;
        for (values) |d| {
            if (d < 0) return null;
            if (d == 0) empty = true;
            n = std.math.mul(usize, n, @intCast(@max(d, 1))) catch return null;
            if (n > std.math.maxInt(isize) / width) return null;
        }
        return if (empty) 0 else n;
    }

    pub fn canBroadcastTo(src: []const isize, target: []const isize) bool {
        if (src.len > target.len) return false;
        for (src, target[target.len - src.len ..]) |x, y| {
            if (x != 1 and x != y) return false;
        }
        return true;
    }

    pub fn broadcast(a: []const isize, b: []const isize, storage: ?*Axes) error{ IncompatibleShape, Overflow }!Shape {
        return broadcastMany(&.{ a, b }, storage);
    }

    /// Fold dimensions before copying to storage. Callers may reuse a
    /// high-rank input buffer for the result once all inputs have been read.
    pub fn broadcastMany(shapes: []const []const isize, storage: ?*Axes) error{ IncompatibleShape, Overflow }!Shape {
        var rank: usize = 0;
        for (shapes) |sizes| rank = @max(rank, sizes.len);
        if (rank > max_rank) return error.Overflow;
        var common: Axes = undefined;
        @memset(common[0..rank], 1);
        for (shapes) |sizes| {
            for (common[rank - sizes.len .. rank], sizes) |*d, size| {
                if (d.* == 1) d.* = size else if (size != 1 and d.* != size) return error.IncompatibleShape;
            }
        }
        return initCopy(common[0..rank], storage);
    }
};

test "broadcast aligns trailing dimensions, preserving zero and scalar rank" {
    const z = try Shape.broadcast(&.{ 0, 1, 3 }, &.{ 4, 3 }, null);
    try std.testing.expectEqualSlices(isize, &.{ 0, 4, 3 }, z.dims());
    try std.testing.expectEqual(0, Shape.count(z.dims(), 8).?);
    try std.testing.expectEqual(1, Shape.count(&.{}, 8).?);
    try std.testing.expectError(error.IncompatibleShape, Shape.broadcast(&.{0}, &.{2}, null));
    try std.testing.expectError(error.Overflow, Shape.init(&.{ std.math.maxInt(isize), 2 }));
    try std.testing.expectError(error.Overflow, Shape.init(&(@as([33]isize, @splat(1)))));
}

test "small shapes survive copies, large shapes borrow caller-owned axes" {
    var axes: [5]isize = .{ 1, 2, 3, 4, 5 };
    const small = try Shape.init(axes[0..4]);
    const big = try Shape.init(&axes);
    var storage: Shape.Axes = undefined;
    const independent = try Shape.initCopy(&axes, &storage);
    axes[0] = 3;
    try std.testing.expectEqual(1, small.dims()[0]);
    try std.testing.expectEqual(3, big.dims()[0]);
    try std.testing.expectEqual(1, independent.dims()[0]);
    try std.testing.expectError(error.Overflow, Shape.initCopy(&axes, null));
    try std.testing.expect(@sizeOf(Shape) <= 5 * @sizeOf(usize));
}
