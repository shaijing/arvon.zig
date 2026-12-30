//! A storage-independent map from logical indices to relative byte offsets.
const std = @import("std");
const DType = @import("../dtype.zig").DType;
const broadcast = @import("broadcast.zig");
const Shape = @import("shape.zig").Shape;
const AbstractValue = @import("../dispatch/abstract.zig").AbstractValue;

pub const Layout = extern struct {
    /// A result above Shape.inline_rank borrows this buffer for its lifetime.
    /// Pass null only for inline results. Use a different buffer for each live
    /// layout, or reuse one when replacing a temporary with its next transform.
    pub const Spill = struct { dims: Shape.Axes, strides: Shape.Axes };
    const Steps = extern union {
        local: [Shape.inline_rank]isize,
        large: *Spill,
    };

    shape: Shape = .{},
    dtype: DType,
    storage: Steps = .{ .local = @splat(0) },
    offset: isize = 0,

    pub inline fn dims(self: *const Layout) []const isize {
        return self.shape.dims();
    }

    pub inline fn steps(self: *const Layout) []const isize {
        if (self.spill()) |extra| return extra.strides[0..self.shape.rank];
        return self.storage.local[0..self.shape.rank];
    }

    pub inline fn spill(self: *const Layout) ?*Spill {
        return if (self.shape.rank > Shape.inline_rank) self.storage.large else null;
    }

    // Only called on a freshly initialized destination.
    fn writableSteps(self: *Layout) []isize {
        if (self.spill()) |extra| return extra.strides[0..self.shape.rank];
        return self.storage.local[0..self.shape.rank];
    }

    fn writableDims(self: *Layout) []isize {
        if (self.spill()) |extra| return extra.dims[0..self.shape.rank];
        return self.shape.values.local[0..self.shape.rank];
    }

    /// For building local one-dimensional iteration layouts.
    pub fn setStride(self: *Layout, axis: usize, step: isize) void {
        std.debug.assert(self.shape.rank <= Shape.inline_rank and axis < self.shape.rank);
        self.storage.local[axis] = step;
    }

    pub fn abstractify(self: *const Layout) AbstractValue {
        return .{ .dtype = self.dtype, .shape = self.shape };
    }

    fn base(dtype: DType, sizes: []const isize, extra: ?*Spill) Layout {
        if (sizes.len <= Shape.inline_rank) return .{ .dtype = dtype, .shape = Shape.copy(sizes, null) };
        const buf = extra.?;
        return .{ .dtype = dtype, .shape = Shape.copy(sizes, &buf.dims), .storage = .{ .large = buf } };
    }

    /// Inputs are validated by inference or by the caller importing storage.
    pub fn fromSlices(dtype: DType, sizes: []const isize, strides: []const isize, offset: isize, extra: ?*Spill) Layout {
        std.debug.assert(sizes.len == strides.len);
        var layout = base(dtype, sizes, extra);
        @memmove(layout.writableSteps(), strides);
        layout.offset = offset;
        return layout;
    }

    pub fn clone(self: *const Layout, extra: ?*Spill) Layout {
        if (self.shape.rank <= Shape.inline_rank) return self.*;
        return fromSlices(self.dtype, self.dims(), self.steps(), self.offset, extra);
    }

    /// For input dimensions already checked by Shape.count or inference.
    pub fn dense(dtype: DType, sizes: []const isize, extra: ?*Spill) Layout {
        var layout = base(dtype, sizes, extra);
        const strides = layout.writableSteps();
        var stride: isize = @intCast(dtype.width());
        const shape = layout.dims();
        var i = shape.len;
        while (i > 0) {
            i -= 1;
            strides[i] = stride;
            stride *= @max(shape[i], 1);
        }
        return layout;
    }

    pub fn init(dtype: DType, sizes: []const isize, extra: ?*Spill) !Layout {
        _ = Shape.count(sizes, dtype.width()) orelse return error.Overflow;
        if (sizes.len > Shape.inline_rank and extra == null) return error.Overflow;
        return dense(dtype, sizes, extra);
    }

    pub fn vector(dtype: DType, n: usize) Layout {
        return dense(dtype, &.{@intCast(n)}, null);
    }

    pub fn setContiguous(self: *Layout, sizes: []const isize, extra: ?*Spill) void {
        const offset = self.offset;
        self.* = dense(self.dtype, sizes, extra);
        self.offset = offset;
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
            if (shape[i] > 1 and self.steps()[i] != expected) return false;
            expected *= shape[i];
        }
        return true;
    }

    pub fn hasNegativeStride(self: *const Layout) bool {
        for (self.steps()) |s| if (s < 0) return true;
        return false;
    }

    /// Bit zero is logical axis zero. Singleton and empty axes never repeat.
    pub fn broadcastMask(self: *const Layout) u32 {
        return broadcast.mask(self.dims(), self.steps());
    }

    pub fn hasBroadcastAxis(self: *const Layout) bool {
        return self.broadcastMask() != 0;
    }

    pub fn compactBroadcast(self: *const Layout, extra: ?*Spill) Layout {
        return self.compactMasked(self.broadcastMask(), extra);
    }

    /// Reuse the dispatcher mask when a backend only packs distinct values.
    pub fn compactMasked(self: *const Layout, repeated: u32, extra: ?*Spill) Layout {
        var compact = self.clone(extra);
        var axes = repeated;
        while (axes != 0) : (axes &= axes - 1) compact.writableDims()[@ctz(axes)] = 1;
        return compact;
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
                if (next == null or @abs(self.steps()[i]) < @abs(self.steps()[next.?])) next = i;
            }
            const axis = next orelse return false;
            const step = @abs(self.steps()[axis]);
            if (step < span) return true;
            span += step * @as(usize, @intCast(self.dims()[axis] - 1));
            used[axis] = true;
        }
    }

    // Validate foreign shape/strides before converting signed displacements
    // to addresses. Keep the lowest byte as origin for negative strides.
    pub fn external(dtype: DType, addr: i128, shape: []const isize, strides: []const isize, origin: *usize, extra: ?*Spill) ?Layout {
        const n = Shape.count(shape, dtype.width()) orelse return null;
        origin.* = @intFromPtr((&[_]u8{}).ptr);
        if (strides.len != 0 and strides.len != shape.len) return null;
        if (shape.len > Shape.inline_rank and extra == null) return null;
        var v = if (strides.len == 0) dense(dtype, shape, extra) else fromSlices(dtype, shape, strides, 0, extra);
        if (n == 0) return v;
        var lo = addr;
        var hi = addr + dtype.width() - 1;
        for (shape, 0..) |d, i| {
            const delta = @as(i128, v.steps()[i]) * (d - 1);
            lo += @min(delta, 0);
            hi += @max(delta, 0);
            if (lo <= 0 or hi > std.math.maxInt(usize) or hi - lo >= std.math.maxInt(isize)) return null;
        }
        if (lo <= 0 or hi > std.math.maxInt(usize)) return null;
        origin.* = @intCast(lo);
        v.offset = @intCast(addr - lo);
        return v;
    }

    pub fn reinterpret(self: Layout, dtype: DType, extra: ?*Spill) ?Layout {
        if (self.shape.rank > Shape.inline_rank and extra == null) return null;
        var result = self.clone(extra);
        result.dtype = dtype;
        const width = dtype.width();
        if (width != self.dtype.width()) {
            if (self.shape.rank == 0) return null;
            const last = self.shape.rank - 1;
            if (self.dims()[last] > 1 and self.steps()[last] != self.dtype.width()) return null;
            const row = @as(usize, @intCast(self.dims()[last])) * self.dtype.width();
            if (row % width != 0) return null;
            for (self.steps()[0..last]) |s| if (@rem(s, @as(isize, @intCast(width))) != 0) return null;
            result.writableDims()[last] = @intCast(row / width);
            result.writableSteps()[last] = @intCast(width);
        }
        return result;
    }

    pub fn position(self: *const Layout, index: usize) isize {
        var pos = self.offset;
        var linear = index;
        var k = self.shape.rank;
        while (k > 0) {
            k -= 1;
            const size: usize = @intCast(self.dims()[k]);
            const coord = if (k == 0) linear else linear % size;
            pos += @as(isize, @intCast(coord)) * self.steps()[k];
            if (k != 0) linear /= size;
        }
        return pos;
    }

    fn swapAxes(self: *Layout, a: usize, b: usize) void {
        std.mem.swap(isize, &self.writableDims()[a], &self.writableDims()[b]);
        std.mem.swap(isize, &self.writableSteps()[a], &self.writableSteps()[b]);
    }

    pub fn transpose(self: Layout, a: usize, b: usize, extra: ?*Spill) Layout {
        std.debug.assert(a < self.shape.rank and b < self.shape.rank);
        var result = self.clone(extra);
        result.swapAxes(a, b);
        return result;
    }

    pub fn reverseAxes(self: Layout, extra: ?*Spill) Layout {
        var result = self.clone(extra);
        for (0..self.shape.rank / 2) |i| result.swapAxes(i, self.shape.rank - 1 - i);
        return result;
    }

    // Gather into scratch before copying. For chained indexing, extra may
    // be the same buffer as the source layout, even across the rank boundary.
    pub fn permute(self: Layout, order: []const usize, extra: ?*Spill) ?Layout {
        if (order.len != self.shape.rank) return null;
        if (order.len > Shape.inline_rank and extra == null) return null;
        var seen: [Shape.max_rank]bool = @splat(false);
        var tmp: Spill = undefined;
        for (order, 0..) |axis, i| {
            if (axis >= order.len or seen[axis]) return null;
            seen[axis] = true;
            tmp.dims[i] = self.dims()[axis];
            tmp.strides[i] = self.steps()[axis];
        }
        return fromSlices(self.dtype, tmp.dims[0..order.len], tmp.strides[0..order.len], self.offset, extra);
    }

    pub fn squeeze(self: Layout, axis: ?usize, extra: ?*Spill) Layout {
        var tmp: Spill = undefined;
        var n: usize = 0;
        for (self.dims(), 0..) |dim, i| {
            if (dim == 1 and (axis == null or axis.? == i)) continue;
            tmp.dims[n] = dim;
            tmp.strides[n] = self.steps()[i];
            n += 1;
        }
        return fromSlices(self.dtype, tmp.dims[0..n], tmp.strides[0..n], self.offset, extra);
    }

    pub fn select(self: Layout, axis: usize, index: isize, extra: ?*Spill) Layout {
        const n = self.shape.rank - 1;
        const offset = self.offset + if (self.len() != 0) index * self.steps()[axis] else 0;
        var tmp: Spill = undefined;
        for (0..n) |i| {
            const k = if (i < axis) i else i + 1;
            tmp.dims[i] = self.dims()[k];
            tmp.strides[i] = self.steps()[k];
        }
        return fromSlices(self.dtype, tmp.dims[0..n], tmp.strides[0..n], offset, extra);
    }

    pub fn unsqueeze(self: Layout, axis: usize, extra: ?*Spill) ?Layout {
        if (axis > self.shape.rank or self.shape.rank == Shape.max_rank) return null;
        const n = self.shape.rank + 1;
        if (n > Shape.inline_rank and extra == null) return null;
        var tmp: Spill = undefined;
        for (self.dims(), 0..) |size, i| {
            const k = if (i < axis) i else i + 1;
            tmp.dims[k] = size;
            tmp.strides[k] = self.steps()[i];
        }
        tmp.dims[axis] = 1;
        tmp.strides[axis] = if (axis == self.shape.rank) @intCast(self.dtype.width()) else std.math.mul(isize, self.dims()[axis], self.steps()[axis]) catch 0;
        return fromSlices(self.dtype, tmp.dims[0..n], tmp.strides[0..n], self.offset, extra);
    }

    pub fn sliceAxis(self: Layout, axis: usize, start: isize, n: isize, step: isize, extra: ?*Spill) Layout {
        const old_step = self.steps()[axis];
        var v = self.clone(extra);
        if (n != 0 and self.len() != 0) v.offset += start * old_step;
        v.writableDims()[axis] = n;
        v.writableSteps()[axis] = std.math.mul(isize, old_step, step) catch @intCast(self.dtype.width());
        return v;
    }

    pub fn slice(self: Layout, start: isize, n: isize, step: isize, extra: ?*Spill) Layout {
        return self.sliceAxis(0, start, n, step, extra);
    }

    pub fn broadcastTo(self: Layout, target: []const isize, extra: ?*Spill) ?Layout {
        if (target.len > Shape.inline_rank and extra == null) return null;
        if (!Shape.canBroadcastTo(self.dims(), target)) return null;
        const shape = Shape.init(target) catch return null;
        const plan = broadcast.BroadcastPlan(1).bindPrepared(shape, .{&self}, .{0}) catch return null;
        return plan.apply(0, &self, extra);
    }

    // Merge consecutive stride-compatible runs, then split each run into
    // target dimensions. A run may have a non-unit or negative inner stride.
    pub fn reshaped(self: Layout, shape: []const isize, extra: ?*Spill) ?Layout {
        if (shape.len > Shape.inline_rank and extra == null) return null;
        if ((Shape.count(shape, self.dtype.width()) orelse return null) != self.len()) return null;
        if (self.isContiguous()) {
            var out = dense(self.dtype, shape, extra);
            out.offset = self.offset;
            return out;
        }
        var strides: Shape.Axes = undefined;
        var j = shape.len;
        var i = self.shape.rank;
        while (i > 0) {
            i -= 1;
            if (self.dims()[i] == 1) continue;
            const step = self.steps()[i];
            var run = self.dims()[i];
            while (i > 0) {
                if (self.dims()[i - 1] != 1 and @as(i128, step) * run != self.steps()[i - 1]) break;
                i -= 1;
                run *= self.dims()[i];
            }
            var taken: isize = 1;
            while (j > 0 and (taken < run or shape[j - 1] == 1)) {
                j -= 1;
                strides[j] = std.math.mul(isize, taken, step) catch return null;
                taken *= shape[j];
            }
            if (taken != run) return null;
        }
        return fromSlices(self.dtype, shape, strides[0..shape.len], self.offset, extra);
    }
};

test "axis transforms preserve offsets, negative strides and logical types" {
    const source = (try Layout.init(.float32, &.{ 2, 1, 3 }, null)).sliceAxis(2, 2, 3, -1, null);
    const permuted = source.permute(&.{ 2, 0, 1 }, null).?;
    try std.testing.expectEqualSlices(isize, &.{ 3, 2, 1 }, permuted.dims());
    try std.testing.expectEqualSlices(isize, &.{ -4, 12, 12 }, permuted.steps());
    try std.testing.expectEqual(source.offset, permuted.offset);
    try std.testing.expect(source.permute(&.{ 0, 1, 1 }, null) == null);
    try std.testing.expect(source.permute(&.{ 0, 2, 3 }, null) == null);
    try std.testing.expect(source.unsqueeze(4, null) == null);
    const roundtrip = permuted.squeeze(null, null).transpose(0, 1, null).unsqueeze(1, null).?;
    try std.testing.expect(source.abstractify().eql(&roundtrip.abstractify()));
    for (0..source.len()) |i| try std.testing.expectEqual(source.position(i), roundtrip.position(i));
    const dense_copy = Layout.dense(.float32, source.dims(), null);
    try std.testing.expect(source.abstractify().eql(&dense_copy.abstractify()));
    try std.testing.expect(source.reverseAxes(null).reverseAxes(null).isContiguous() == false);
}

test "an inline layout can cross the rank boundary and reuse temporary axes" {
    const source = try Layout.init(.int32, &.{ 2, 1, 3, 4 }, null);
    try std.testing.expect(source.spill() == null);
    try std.testing.expect(source.unsqueeze(1, null) == null);
    try std.testing.expectError(error.Overflow, Layout.init(.int32, &.{ 1, 2, 1, 3, 4 }, null));
    var spill: Layout.Spill = undefined;
    var layout = source.unsqueeze(0, &spill).?;
    try std.testing.expect(layout.spill() == &spill);
    layout = layout.sliceAxis(4, 3, 4, -1, &spill);
    layout = layout.permute(&.{ 0, 4, 1, 2, 3 }, &spill).?;
    const row = layout.select(0, 0, null);
    try std.testing.expect(row.spill() == null);
    spill = undefined;
    try std.testing.expectEqualSlices(isize, &.{ 4, 2, 1, 3 }, row.dims());
    try std.testing.expectEqualSlices(isize, &.{ -4, 48, 48, 16 }, row.steps());
    try std.testing.expectEqual(12, row.offset);
    try std.testing.expectEqual(0, source.offset);
    try std.testing.expect(@sizeOf(Layout) <= 11 * @sizeOf(usize));
}
