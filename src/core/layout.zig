//! A storage-independent map from logical indices to relative byte offsets.
const std = @import("std");
const DType = @import("../dtype.zig").DType;
const Shape = @import("shape.zig").Shape;
const AbstractValue = @import("../dispatch/abstract.zig").AbstractValue;

pub const Layout = extern struct {
    shape: Shape = .{},
    dtype: DType,
    strides: Shape.Axes = Shape.zeros,
    offset: isize = 0,

    pub fn dims(self: *const Layout) []const isize {
        return self.shape.dims();
    }

    pub fn abstractify(self: *const Layout) AbstractValue {
        return .{ .dtype = self.dtype, .shape = self.shape };
    }

    /// For input dimensions already checked by Shape.count or inference.
    pub fn dense(dtype: DType, sizes: []const isize) Layout {
        var layout = Layout{ .dtype = dtype };
        layout.setContiguous(sizes);
        return layout;
    }

    pub fn init(dtype: DType, sizes: []const isize) !Layout {
        _ = Shape.count(sizes, dtype.width()) orelse return error.Overflow;
        return dense(dtype, sizes);
    }

    pub fn vector(dtype: DType, n: usize) Layout {
        return dense(dtype, &.{@intCast(n)});
    }

    pub fn setContiguous(self: *Layout, shape: []const isize) void {
        self.shape.rank = shape.len;
        var stride: isize = @intCast(self.dtype.width());
        var i = shape.len;
        while (i > 0) {
            i -= 1;
            self.shape.axes[i] = shape[i];
            self.strides[i] = stride;
            stride *= @max(shape[i], 1);
        }
    }

    pub fn len(self: *const Layout) usize {
        var n: usize = 1;
        for (self.dims()) |d| n *= @intCast(d);
        return n;
    }

    pub fn nbytes(self: *const Layout) usize {
        return self.len() * self.dtype.width();
    }

    pub fn isContiguous(self: *const Layout) bool {
        return self.contiguousOrder(false);
    }

    pub fn contiguousOrder(self: *const Layout, fortran: bool) bool {
        const shape = self.dims();
        if (std.mem.indexOfScalar(isize, shape, 0) != null) return true;
        var expected: isize = @intCast(self.dtype.width());
        for (0..shape.len) |k| {
            const i = if (fortran) k else shape.len - 1 - k;
            if (shape[i] > 1 and self.strides[i] != expected) return false;
            expected *= shape[i];
        }
        return true;
    }

    pub fn hasNegativeStride(self: *const Layout) bool {
        for (self.strides[0..self.shape.rank]) |s| if (s < 0) return true;
        return false;
    }

    pub fn hasBroadcastAxis(self: *const Layout) bool {
        for (self.dims(), 0..) |d, i| if (d > 1 and self.strides[i] == 0) return true;
        return false;
    }

    // Prove non-overlap from the innermost physical dimension outward.
    // Unusual interleavings that cannot be proven safe remain read-only.
    pub fn hasInternalOverlap(self: *const Layout) bool {
        if (self.len() < 2) return false;
        var used: [Shape.max_rank]bool = @splat(false);
        var span: usize = self.dtype.width();
        while (true) {
            var next: ?usize = null;
            for (self.dims(), 0..) |d, i| {
                if (used[i] or d < 2) continue;
                if (next == null or @abs(self.strides[i]) < @abs(self.strides[next.?])) next = i;
            }
            const axis = next orelse return false;
            const step = @abs(self.strides[axis]);
            if (step < span) return true;
            span += step * @as(usize, @intCast(self.shape.axes[axis] - 1));
            used[axis] = true;
        }
    }

    // Validate foreign shape/strides before converting signed displacements
    // to addresses. Keep the lowest byte as origin for negative strides.
    pub fn external(dtype: DType, addr: i128, shape: []const isize, strides: []const isize, origin: *usize) ?Layout {
        const n = Shape.count(shape, dtype.width()) orelse return null;
        origin.* = @intFromPtr((&[_]u8{}).ptr);
        if (strides.len != 0 and strides.len != shape.len) return null;
        var v: Layout = .{ .dtype = dtype };
        v.setContiguous(shape);
        if (strides.len != 0) @memcpy(v.strides[0..v.shape.rank], strides);
        if (n == 0) return v;
        var lo = addr;
        var hi = addr + dtype.width() - 1;
        for (shape, 0..) |d, i| {
            const delta = @as(i128, v.strides[i]) * (d - 1);
            lo += @min(delta, 0);
            hi += @max(delta, 0);
            if (lo <= 0 or hi > std.math.maxInt(usize) or hi - lo >= std.math.maxInt(isize)) return null;
        }
        if (lo <= 0 or hi > std.math.maxInt(usize)) return null;
        origin.* = @intCast(lo);
        v.offset = @intCast(addr - lo);
        return v;
    }

    pub fn reinterpret(self: Layout, dtype: DType) ?Layout {
        var result = self;
        result.dtype = dtype;
        const width = dtype.width();
        if (width != self.dtype.width()) {
            if (self.shape.rank == 0) return null;
            const last = self.shape.rank - 1;
            if (self.shape.axes[last] > 1 and self.strides[last] != self.dtype.width()) return null;
            const row = @as(usize, @intCast(self.shape.axes[last])) * self.dtype.width();
            if (row % width != 0) return null;
            for (self.strides[0..last]) |s| if (@rem(s, @as(isize, @intCast(width))) != 0) return null;
            result.shape.axes[last] = @intCast(row / width);
            result.strides[last] = @intCast(width);
        }
        return result;
    }

    pub fn position(self: *const Layout, index: usize) isize {
        var pos = self.offset;
        var linear = index;
        var k = self.shape.rank;
        while (k > 0) {
            k -= 1;
            const size: usize = @intCast(self.shape.axes[k]);
            const coord = if (k == 0) linear else linear % size;
            pos += @as(isize, @intCast(coord)) * self.strides[k];
            if (k != 0) linear /= size;
        }
        return pos;
    }

    fn swapAxes(self: *Layout, a: usize, b: usize) void {
        std.mem.swap(isize, &self.shape.axes[a], &self.shape.axes[b]);
        std.mem.swap(isize, &self.strides[a], &self.strides[b]);
    }

    pub fn transpose(self: Layout, a: usize, b: usize) Layout {
        std.debug.assert(a < self.shape.rank and b < self.shape.rank);
        var result = self;
        result.swapAxes(a, b);
        return result;
    }

    pub fn reverseAxes(self: Layout) Layout {
        var result = self;
        for (0..self.shape.rank / 2) |i| result.swapAxes(i, self.shape.rank - 1 - i);
        return result;
    }

    pub fn permute(self: Layout, order: []const usize) ?Layout {
        if (order.len != self.shape.rank) return null;
        var seen: [Shape.max_rank]bool = @splat(false);
        var result = self;
        for (order, 0..) |axis, i| {
            if (axis >= order.len or seen[axis]) return null;
            seen[axis] = true;
            result.shape.axes[i] = self.shape.axes[axis];
            result.strides[i] = self.strides[axis];
        }
        return result;
    }

    pub fn squeeze(self: Layout, axis: ?usize) Layout {
        var result = self;
        result.shape.rank = 0;
        for (self.dims(), 0..) |dim, i| {
            if (dim == 1 and (axis == null or axis.? == i)) continue;
            result.shape.axes[result.shape.rank] = dim;
            result.strides[result.shape.rank] = self.strides[i];
            result.shape.rank += 1;
        }
        return result;
    }

    pub fn select(self: Layout, axis: usize, index: isize) Layout {
        var v = self;
        if (self.len() != 0) v.offset += index * self.strides[axis];
        v.shape.rank -= 1;
        for (axis..v.shape.rank) |i| {
            v.shape.axes[i] = self.shape.axes[i + 1];
            v.strides[i] = self.strides[i + 1];
        }
        return v;
    }

    pub fn unsqueeze(self: Layout, axis: usize) ?Layout {
        if (axis > self.shape.rank or self.shape.rank == Shape.max_rank) return null;
        var v = self;
        v.shape.rank += 1;
        for (axis..self.shape.rank) |i| {
            v.shape.axes[i + 1] = self.shape.axes[i];
            v.strides[i + 1] = self.strides[i];
        }
        v.shape.axes[axis] = 1;
        v.strides[axis] = if (axis == self.shape.rank) @intCast(self.dtype.width()) else std.math.mul(isize, self.shape.axes[axis], self.strides[axis]) catch 0;
        return v;
    }

    pub fn sliceAxis(self: Layout, axis: usize, start: isize, n: isize, step: isize) Layout {
        var v = self;
        v.shape.axes[axis] = n;
        if (n != 0 and self.len() != 0) v.offset += start * self.strides[axis];
        v.strides[axis] = std.math.mul(isize, self.strides[axis], step) catch @intCast(self.dtype.width());
        return v;
    }

    pub fn slice(self: Layout, start: isize, n: isize, step: isize) Layout {
        return self.sliceAxis(0, start, n, step);
    }

    pub fn broadcastTo(self: Layout, target: []const isize) ?Layout {
        if (target.len < self.shape.rank or Shape.count(target, self.dtype.width()) == null) return null;
        var v = self;
        v.shape.rank = target.len;
        const pad = target.len - self.shape.rank;
        for (target, 0..) |d, i| {
            const from = if (i < pad) 1 else self.shape.axes[i - pad];
            if (from != d and from != 1) return null;
            v.shape.axes[i] = d;
            v.strides[i] = if (i < pad or from != d) 0 else self.strides[i - pad];
        }
        return v;
    }

    // Merge consecutive stride-compatible runs, then split each run into
    // target dimensions. A run may have a non-unit or negative inner stride.
    pub fn reshaped(self: Layout, shape: []const isize) ?Layout {
        if ((Shape.count(shape, self.dtype.width()) orelse return null) != self.len()) return null;
        var out = self;
        out.setContiguous(shape);
        if (self.isContiguous()) return out;
        var j = shape.len;
        var i = self.shape.rank;
        while (i > 0) {
            i -= 1;
            if (self.shape.axes[i] == 1) continue;
            const step = self.strides[i];
            var run = self.shape.axes[i];
            while (i > 0) {
                if (self.shape.axes[i - 1] != 1 and @as(i128, step) * run != self.strides[i - 1]) break;
                i -= 1;
                run *= self.shape.axes[i];
            }
            var taken: isize = 1;
            while (j > 0 and (taken < run or shape[j - 1] == 1)) {
                j -= 1;
                out.strides[j] = std.math.mul(isize, taken, step) catch return null;
                taken *= shape[j];
            }
            if (taken != run) return null;
        }
        return out;
    }
};

test "axis transforms preserve offsets, negative strides and logical types" {
    const source = (try Layout.init(.float32, &.{ 2, 1, 3 })).sliceAxis(2, 2, 3, -1);
    const permuted = source.permute(&.{ 2, 0, 1 }).?;
    try std.testing.expectEqualSlices(isize, &.{ 3, 2, 1 }, permuted.dims());
    try std.testing.expectEqualSlices(isize, &.{ -4, 12, 12 }, permuted.strides[0..3]);
    try std.testing.expectEqual(source.offset, permuted.offset);
    try std.testing.expect(source.permute(&.{ 0, 1, 1 }) == null);
    try std.testing.expect(source.permute(&.{ 0, 2, 3 }) == null);
    try std.testing.expect(source.unsqueeze(4) == null);
    const roundtrip = permuted.squeeze(null).transpose(0, 1).unsqueeze(1).?;
    try std.testing.expect(source.abstractify().eql(&roundtrip.abstractify()));
    for (0..source.len()) |i| try std.testing.expectEqual(source.position(i), roundtrip.position(i));
    const dense_copy = Layout.dense(.float32, source.dims());
    try std.testing.expect(source.abstractify().eql(&dense_copy.abstractify()));
    try std.testing.expect(source.reverseAxes().reverseAxes().isContiguous() == false);
}
