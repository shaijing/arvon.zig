//! TensorDesc lives in the owning header. TensorView is a temporary,
//! non-owning projection with inline metadata for kernel iteration.
const std = @import("std");
const DType = @import("dtype.zig").DType;
const Shape = @import("core/shape.zig").Shape;
const TensorMeta = @import("core/shape.zig").TensorMeta;

pub const StridedLayout = extern struct {
    strides: Shape.Axes = Shape.zeros,
    offset: isize = 0,

    pub fn contiguous(shape: []const isize, strides: []const isize, width: usize, fortran: bool) bool {
        if (std.mem.indexOfScalar(isize, shape, 0) != null) return true;
        var expected: isize = @intCast(width);
        for (0..shape.len) |k| {
            const i = if (fortran) k else shape.len - 1 - k;
            if (shape[i] > 1 and strides[i] != expected) return false;
            expected *= shape[i];
        }
        return true;
    }
};

/// Pointer-free description, including byte strides and relative offset.
pub const TensorDesc = extern struct {
    meta: TensorMeta,
    layout: StridedLayout,

    pub fn borrow(self: *const TensorDesc, origin: [*]const u8, writable: bool) TensorView {
        return .{ .data = origin, .dtype = self.meta.dtype, .ndim = self.meta.shape.rank, .shape = self.meta.shape.axes, .strides = self.layout.strides, .offset = self.layout.offset, .writable = writable };
    }
};

pub const TensorView = extern struct {
    pub const max_rank = Shape.max_rank;
    pub const Axes = Shape.Axes;
    pub const zeros = Shape.zeros;

    data: [*]const u8,
    dtype: DType,
    ndim: usize = 0,
    shape: Axes = zeros,
    strides: Axes = zeros,
    offset: isize = 0,
    writable: bool = false,

    pub fn dims(self: *const TensorView) []const isize {
        return self.shape[0..self.ndim];
    }

    pub const count = Shape.count;

    pub fn meta(self: *const TensorView) TensorMeta {
        return .{ .dtype = self.dtype, .shape = .{ .rank = self.ndim, .axes = self.shape } };
    }

    pub fn descriptor(self: *const TensorView) TensorDesc {
        return .{ .meta = self.meta(), .layout = .{ .strides = self.strides, .offset = self.offset } };
    }

    pub fn setContiguous(self: *TensorView, shape: []const isize) void {
        self.ndim = shape.len;
        var stride: isize = @intCast(self.dtype.width());
        var i = shape.len;
        while (i > 0) {
            i -= 1;
            self.shape[i] = shape[i];
            self.strides[i] = stride;
            stride *= @max(shape[i], 1);
        }
    }

    pub fn init(values: []align(1) const i64) TensorView {
        return fromBytes(std.mem.sliceAsBytes(values), .int64);
    }

    pub fn fromBytes(bytes: []const u8, dtype: DType) TensorView {
        var v: TensorView = .{ .data = bytes.ptr, .dtype = dtype };
        v.setContiguous(&.{@intCast(@divExact(bytes.len, dtype.width()))});
        return v;
    }

    pub fn len(self: *const TensorView) usize {
        var n: usize = 1;
        for (self.dims()) |d| n *= @intCast(d);
        return n;
    }

    pub fn nbytes(self: *const TensorView) usize {
        return self.len() * self.dtype.width();
    }

    pub fn isContiguous(self: *const TensorView) bool {
        return self.contiguousOrder(false);
    }

    pub fn contiguousOrder(self: *const TensorView, fortran: bool) bool {
        return StridedLayout.contiguous(self.dims(), self.strides[0..self.ndim], self.dtype.width(), fortran);
    }

    pub fn hasNegativeStride(self: *const TensorView) bool {
        for (self.strides[0..self.ndim]) |s| if (s < 0) return true;
        return false;
    }

    // Prove non-overlap from the innermost physical dimension outward.
    // Unusual interleavings that cannot be proven safe remain read-only.
    pub fn hasInternalOverlap(self: *const TensorView) bool {
        if (self.len() < 2) return false;
        var used: [max_rank]bool = @splat(false);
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
            span += step * @as(usize, @intCast(self.shape[axis] - 1));
            used[axis] = true;
        }
    }

    fn bounds(self: *const TensorView) [2]usize {
        var low = @intFromPtr(self.first());
        var high = low + (self.dtype.width() - 1);
        for (self.dims(), 0..) |d, i| {
            const step = self.strides[i];
            const extent = @abs(step) * @as(usize, @intCast(d - 1));
            if (step < 0) low -= extent else high += extent;
        }
        return .{ low, high };
    }

    pub fn overlaps(self: *const TensorView, other: TensorView) bool {
        if (self.len() == 0 or other.len() == 0) return false;
        const a = self.bounds();
        const b = other.bounds();
        return a[0] <= b[1] and b[0] <= a[1];
    }

    // Validate foreign shape/strides before converting signed displacements
    // to addresses. Keep the lowest byte as origin for negative strides.
    pub fn external(dtype: DType, addr: i128, shape: []const isize, strides: []const isize) ?TensorView {
        const n = count(shape, dtype.width()) orelse return null;
        var v: TensorView = .{ .data = (&[_]u8{}).ptr, .dtype = dtype };
        v.setContiguous(shape);
        if (strides.len != 0) @memcpy(v.strides[0..v.ndim], strides);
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
        v.data = @ptrFromInt(@as(usize, @intCast(lo)));
        v.offset = @intCast(addr - lo);
        return v;
    }

    pub fn mutableBytesAt(self: *const TensorView, i: usize) []u8 {
        std.debug.assert(self.writable);
        return @constCast(self.bytesAt(i)[0..self.dtype.width()]);
    }

    pub fn reinterpret(self: TensorView, dtype: DType) ?TensorView {
        var result = self;
        result.dtype = dtype;
        const width = dtype.width();
        if (width != self.dtype.width()) {
            if (self.ndim == 0) return null;
            const last = self.ndim - 1;
            if (self.shape[last] > 1 and self.strides[last] != self.dtype.width()) return null;
            const row = @as(usize, @intCast(self.shape[last])) * self.dtype.width();
            if (row % width != 0) return null;
            for (self.strides[0..last]) |s| if (@rem(s, @as(isize, @intCast(width))) != 0) return null;
            result.shape[last] = @intCast(row / width);
            result.strides[last] = @intCast(width);
        }
        return result;
    }

    pub fn first(self: *const TensorView) [*]const u8 {
        return self.data + @as(usize, @intCast(self.offset));
    }

    pub fn position(self: *const TensorView, index: usize) isize {
        var pos = self.offset;
        var linear = index;
        var k = self.ndim;
        while (k > 0) {
            k -= 1;
            const size: usize = @intCast(self.shape[k]);
            const coord = if (k == 0) linear else linear % size;
            pos += @as(isize, @intCast(coord)) * self.strides[k];
            if (k != 0) linear /= size;
        }
        return pos;
    }

    pub fn bytesAt(self: *const TensorView, i: usize) [*]const u8 {
        std.debug.assert(i < self.len());
        return self.data + @as(usize, @intCast(self.position(i)));
    }

    pub fn select(self: TensorView, axis: usize, index: isize) TensorView {
        var v = self;
        if (self.len() != 0) v.offset += index * self.strides[axis];
        v.ndim -= 1;
        for (axis..v.ndim) |i| {
            v.shape[i] = self.shape[i + 1];
            v.strides[i] = self.strides[i + 1];
        }
        return v;
    }

    pub fn insert(self: TensorView, axis: usize) ?TensorView {
        if (self.ndim == max_rank) return null;
        var v = self;
        v.ndim += 1;
        for (axis..self.ndim) |i| {
            v.shape[i + 1] = self.shape[i];
            v.strides[i + 1] = self.strides[i];
        }
        v.shape[axis] = 1;
        v.strides[axis] = if (axis == self.ndim) @intCast(self.dtype.width()) else std.math.mul(isize, self.shape[axis], self.strides[axis]) catch 0;
        return v;
    }

    pub fn sliceAxis(self: TensorView, axis: usize, start: isize, n: isize, step: isize) TensorView {
        var v = self;
        v.shape[axis] = n;
        if (n != 0 and self.len() != 0) v.offset += start * self.strides[axis];
        v.strides[axis] = std.math.mul(isize, self.strides[axis], step) catch @intCast(self.dtype.width());
        return v;
    }

    pub fn slice(self: TensorView, start: isize, n: isize, step: isize) TensorView {
        return self.sliceAxis(0, start, n, step);
    }

    pub fn broadcastTo(self: TensorView, target: []const isize) ?TensorView {
        if (target.len < self.ndim or count(target, self.dtype.width()) == null) return null;
        var v = self;
        v.ndim = target.len;
        const pad = target.len - self.ndim;
        for (target, 0..) |d, i| {
            const from = if (i < pad) 1 else self.shape[i - pad];
            if (from != d and from != 1) return null;
            v.shape[i] = d;
            v.strides[i] = if (i < pad or from != d) 0 else self.strides[i - pad];
            if (d > 1 and v.strides[i] == 0) v.writable = false;
        }
        return v;
    }

    pub fn broadcast(a: *TensorView, b: *TensorView) bool {
        const shape = Shape.broadcast(a.dims(), b.dims()) catch return false;
        a.* = a.broadcastTo(shape.dims()) orelse return false;
        b.* = b.broadcastTo(shape.dims()) orelse return false;
        return true;
    }

    // Merge consecutive stride-compatible runs, then split each run into
    // target dimensions. A run may have a non-unit or negative inner stride.
    pub fn reshaped(self: TensorView, shape: []const isize) ?TensorView {
        if ((count(shape, self.dtype.width()) orelse return null) != self.len()) return null;
        var out = self;
        out.setContiguous(shape);
        if (self.isContiguous()) return out;
        var j = shape.len;
        var i = self.ndim;
        while (i > 0) {
            i -= 1;
            if (self.shape[i] == 1) continue;
            const step = self.strides[i];
            var run = self.shape[i];
            while (i > 0) {
                if (self.shape[i - 1] != 1 and @as(i128, step) * run != self.strides[i - 1]) break;
                i -= 1;
                run *= self.shape[i];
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

    pub fn read(self: *const TensorView, comptime T: type, i: usize) T {
        std.debug.assert(@sizeOf(T) == self.dtype.width());
        const ptr = self.bytesAt(i);
        if (T == bool) return ptr[0] != 0;
        return @as(*align(1) const T, @ptrCast(ptr)).*;
    }

    pub fn readAs(self: *const TensorView, comptime T: type, i: usize) error{Overflow}!T {
        return switch (self.dtype) {
            inline else => |d| @import("dtype.zig").cast(T, self.read(d.Type(), i)),
        };
    }

    pub fn contiguous(self: *const TensorView) ?[]align(1) const i64 {
        if (self.dtype != .int64 or !self.isContiguous()) return null;
        const ptr: [*]align(1) const i64 = @ptrCast(self.first());
        return ptr[0..self.len()];
    }

    pub fn at(self: *const TensorView, i: usize) i64 {
        std.debug.assert(self.dtype == .int64);
        return self.read(i64, i);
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

test "reshape and broadcast strided multidimensional views" {
    const data = [_]i64{ 0, 1, 2, 3, 4, 5 };
    const a = TensorView.init(&data).reshaped(&.{ 2, 3 }).?;
    const columns = a.sliceAxis(1, 2, 3, -1);
    try std.testing.expectEqual(2, columns.at(0));
    try std.testing.expectEqual(3, columns.at(5));
    try std.testing.expect(columns.reshaped(&.{6}) == null);
    const row = a.select(0, 1).broadcastTo(&.{ 4, 3 }).?;
    try std.testing.expect(row.hasInternalOverlap());
    try std.testing.expectEqual(5, row.at(11));
    try std.testing.expect(a.broadcastTo(&.{ 3, 3 }) == null);
    try std.testing.expect(TensorView.count(&.{ std.math.maxInt(isize), 2 }, 8) == null);
}

test "validate strided origins and scalar shapes" {
    const data = [_]i64{ 1, 2, 3, 4 };
    const reversed = TensorView.external(.int64, @intFromPtr(&data[2]), &.{ 2, 2 }, &.{ -16, 8 }).?;
    try std.testing.expectEqual(16, reversed.offset);
    try std.testing.expectEqual(2, reversed.at(3));
    try std.testing.expect(!reversed.hasInternalOverlap());
    try std.testing.expect(TensorView.external(.int64, 1, &.{2}, &.{-8}) == null);
    try std.testing.expectEqual(1, TensorView.count(&.{}, 8).?);
}
