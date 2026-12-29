//! Iterate a broadcast binary operation in physical output order. The three
//! stride columns always refer to destination, left input and right input.
const std = @import("std");
const View = @import("view.zig").View(.cpu);
const Shape = @import("shape.zig").Shape;
const Layout = @import("layout.zig").Layout;

pub const AccessPattern = enum { contiguous, scalar_broadcast, inner_contiguous, strided };
pub const Axis = struct {
    len: usize,
    step: [3]isize,

    fn merges(inner: Axis, outer: Axis) bool {
        inline for (0..3) |j| {
            if (@as(i128, inner.step[j]) * inner.len != outer.step[j]) return false;
        }
        return true;
    }
};

pub const Span = struct {
    ptr: [3][*]const u8,
    step: [3]isize,
    len: usize,

    pub inline fn at(self: *const Span, comptime operand: usize, i: usize) [*]const u8 {
        const step = self.step[operand];
        const delta = i * @abs(step);
        return if (step < 0) self.ptr[operand] - delta else self.ptr[operand] + delta;
    }
};

pub const TensorIterator = struct {
    data: [3][*]const u8,
    origin: [3]isize,
    axes: [Shape.max_rank]Axis = undefined,
    rank: usize = 0,
    len: usize,
    pattern: AccessPattern = .strided,

    /// The dispatcher has already broadcast operands, checked write access
    /// and isolated unsafe aliases. Order axes from smallest to largest
    /// absolute output stride to favor contiguous writes even for transposes.
    pub fn init(dst: *const View, a: *const View, b: *const View) TensorIterator {
        std.debug.assert(dst.writable and !dst.layout.hasInternalOverlap());
        std.debug.assert(std.mem.eql(isize, dst.dims(), a.dims()));
        std.debug.assert(std.mem.eql(isize, dst.dims(), b.dims()));
        var it: TensorIterator = .{
            .data = .{ dst.data, a.data, b.data },
            .origin = .{ dst.layout.offset, a.layout.offset, b.layout.offset },
            .len = dst.len(),
        };
        if (it.len == 0) return it;
        var count: usize = 0;
        for (dst.dims(), 0..) |size, i| {
            if (size <= 1) continue;
            var axis: Axis = .{ .len = @intCast(size), .step = .{ dst.layout.steps()[i], a.layout.steps()[i], b.layout.steps()[i] } };
            if (axis.step[0] < 0) {
                inline for (0..3) |j| {
                    it.origin[j] += (size - 1) * axis.step[j];
                    axis.step[j] = -axis.step[j];
                }
            }
            var pos = count;
            while (pos > 0 and it.axes[pos - 1].step[0] > axis.step[0]) : (pos -= 1) {
                it.axes[pos] = it.axes[pos - 1];
            }
            it.axes[pos] = axis;
            count += 1;
        }
        for (0..count) |i| {
            const axis = it.axes[i];
            if (it.rank > 0 and it.axes[it.rank - 1].merges(axis)) {
                it.axes[it.rank - 1].len *= axis.len;
            } else {
                it.axes[it.rank] = axis;
                it.rank += 1;
            }
        }
        if (count == 0) {
            it.rank = 1;
            it.axes[0] = .{ .len = 1, .step = .{ @intCast(dst.layout.dtype.width()), 0, 0 } };
        }
        const step = it.axes[0].step;
        if (step[0] == dst.layout.dtype.width() and (step[1] == 0 or step[1] == a.layout.dtype.width()) and
            (step[2] == 0 or step[2] == b.layout.dtype.width()))
        {
            it.pattern = if (it.rank > 1) .inner_contiguous else if (step[1] == 0 or step[2] == 0) .scalar_broadcast else .contiguous;
        }
        return it;
    }

    /// Decode a worker's start index once. Subsequent spans advance by
    /// carrying coordinates, without per-element division or modulus.
    pub fn range(self: *const TensorIterator, start: usize, end: usize) Cursor {
        std.debug.assert(start <= end and end <= self.len);
        var c: Cursor = .{ .it = self, .offset = self.origin, .remaining = end - start };
        var flat = start;
        for (self.axes[0..self.rank], 0..) |axis, i| {
            const coord = flat % axis.len;
            flat /= axis.len;
            c.coords[i] = coord;
            inline for (0..3) |j| c.offset[j] += @as(isize, @intCast(coord)) * axis.step[j];
        }
        return c;
    }
};

pub const Cursor = struct {
    it: *const TensorIterator,
    offset: [3]isize,
    coords: [Shape.max_rank]usize = undefined,
    remaining: usize,

    pub fn next(self: *Cursor) ?Span {
        if (self.remaining == 0) return null;
        const inner = self.it.axes[0];
        const n = @min(self.remaining, inner.len - self.coords[0]);
        var span: Span = .{ .ptr = undefined, .step = inner.step, .len = n };
        inline for (0..3) |j| span.ptr[j] = self.it.data[j] + @as(usize, @intCast(self.offset[j]));
        self.remaining -= n;
        if (self.remaining > 0) {
            for (self.it.axes[0..self.it.rank], 0..) |axis, i| {
                if (i != 0 and self.coords[i] + 1 < axis.len) {
                    self.coords[i] += 1;
                    inline for (0..3) |j| self.offset[j] += axis.step[j];
                    break;
                }
                inline for (0..3) |j| self.offset[j] -= @as(isize, @intCast(self.coords[i])) * axis.step[j];
                self.coords[i] = 0;
            }
        }
        return span;
    }
};

test "coalesce a broadcast batch and split work inside a row" {
    var data: [24]i64 = @splat(0);
    const layout = Layout.dense(.int64, &.{ 2, 3, 4 }, null);
    var dst = View{ .layout = &layout, .data = std.mem.sliceAsBytes(&data).ptr };
    dst.writable = true;
    const reverse = layout.sliceAxis(1, 2, 3, -1, null);
    const a = dst.withLayout(&reverse);
    const columns = Layout.vector(.int64, 4).broadcastTo(dst.dims(), null).?;
    const b = dst.withLayout(&columns);
    const dense = TensorIterator.init(&dst, &dst, &b);
    try std.testing.expectEqual(AccessPattern.inner_contiguous, dense.pattern);
    try std.testing.expectEqual(2, dense.rank);
    try std.testing.expectEqual(6, dense.axes[1].len);
    const it = TensorIterator.init(&dst, &a, &b);
    var cursor = it.range(2, 22);
    var i: usize = 2;
    while (cursor.next()) |s| {
        for (0..s.len) |k| {
            try std.testing.expectEqual(dst.bytesAt(i), s.at(0, k));
            try std.testing.expectEqual(a.bytesAt(i), s.at(1, k));
            try std.testing.expectEqual(b.bytesAt(i), s.at(2, k));
            i += 1;
        }
    }
    try std.testing.expectEqual(22, i);
}

test "normalize reversed output and recognize scalar broadcasts" {
    var data: [6]i64 = @splat(0);
    const layout = Layout.vector(.int64, 6).slice(5, 6, -1, null);
    var dst = View{ .layout = &layout, .data = std.mem.sliceAsBytes(&data).ptr };
    dst.writable = true;
    const expanded = Layout.vector(.int64, 1).broadcastTo(dst.dims(), null).?;
    const scalar = dst.withLayout(&expanded);
    const it = TensorIterator.init(&dst, &dst, &scalar);
    try std.testing.expectEqual(AccessPattern.scalar_broadcast, it.pattern);
    var cursor = it.range(0, 6);
    const first = cursor.next().?;
    try std.testing.expectEqual(dst.bytesAt(5), first.ptr[0]);
    try std.testing.expectEqual(0, first.step[2]);
}
