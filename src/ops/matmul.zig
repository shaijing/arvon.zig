//! Shape inference uses only the two logical shapes. Matrix and batch
//! strides become concrete only after the dispatcher has chosen the views.
const std = @import("std");
const DType = @import("../dtype.zig").DType;
const Layout = @import("../core/layout.zig").Layout;
const Shape = @import("../core/shape.zig").Shape;

pub fn infer(a: []const isize, b: []const isize, spill: ?*Shape.Axes) !Shape {
    if (a.len == 0 or b.len == 0) return error.IncompatibleShape;
    if (a.len > Shape.max_rank or b.len > Shape.max_rank) return error.Overflow;
    const ka = a.len - 1;
    const kb = b.len -| 2;
    if (a[ka] != b[kb]) return error.IncompatibleShape;
    var shape: Shape.Axes = undefined;
    const batch = try Shape.broadcast(a[0..a.len -| 2], b[0..kb], &shape);
    if (batch.rank <= Shape.inline_rank) @memcpy(shape[0..batch.rank], batch.dims());
    var rank = batch.rank;
    if (a.len > 1) {
        shape[rank] = a[ka - 1];
        rank += 1;
    }
    if (b.len > 1) {
        shape[rank] = b[b.len - 1];
        rank += 1;
    }
    return Shape.initCopy(shape[0..rank], spill);
}

// The final matrix axes are absent from the batch iterators. Build each
// iterator directly, so removing axes never changes how the source stores
// its dimensions when the projected rank crosses the inline limit.
fn batchLayout(src: *const Layout, batch: []const isize, spill: ?*Layout.Spill) Layout {
    const rank = src.shape.rank -| 2;
    const pad = batch.len - rank;
    var steps: Shape.Axes = undefined;
    @memset(steps[0..pad], 0);
    for (src.dims()[0..rank], src.steps()[0..rank], batch[pad..], pad..) |d, step, size, i| {
        std.debug.assert(d == size or d == 1);
        steps[i] = if (d == size) step else 0;
    }
    return Layout.fromSlices(src.dtype, batch, steps[0..batch.len], src.offset, spill);
}

pub const Plan = struct {
    pub const Spill = struct {
        shape: Shape.Axes,
        left: Layout.Spill,
        right: Layout.Spill,
    };

    left: Layout,
    right: Layout,
    dtype: DType,
    shape: Shape,
    rows: usize,
    cols: usize,
    inner: usize,
    row_step: isize,
    col_step: isize,
    left_step: isize,
    right_step: isize,

    pub fn init(a: Layout, b: Layout, spill: ?*Spill) !Plan {
        const shape = try infer(a.dims(), b.dims(), if (spill) |s| &s.shape else null);
        const dtype = try @import("../dispatch/promotion.zig").matmul(a.dtype, b.dtype);
        _ = Shape.count(shape.dims(), dtype.width()) orelse return error.Overflow;
        return makePlan(a, b, dtype, shape, spill);
    }

    /// The frontend has validated dimensions and chosen a result dtype.
    /// The two batch iterators are temporary addressing descriptors, never
    /// the source of the logical operand types.
    pub fn initPrepared(a: Layout, b: Layout, dtype: DType, dims_: []const isize, spill: ?*Spill) Plan {
        const shape = Shape.copy(dims_, if (spill) |s| &s.shape else null);
        return makePlan(a, b, dtype, shape, spill);
    }

    fn makePlan(a: Layout, b: Layout, dtype: DType, shape: Shape, spill: ?*Spill) Plan {
        const m = a.shape.rank > 1;
        const n = b.shape.rank > 1;
        const ka = a.shape.rank - 1;
        const kb = b.shape.rank -| 2;
        const batch_rank = @max(a.shape.rank -| 2, kb);
        const batch = shape.dims()[0..batch_rank];
        return .{
            .left = batchLayout(&a, batch, if (spill) |s| &s.left else null),
            .right = batchLayout(&b, batch, if (spill) |s| &s.right else null),
            .shape = shape,
            .dtype = dtype,
            .rows = if (m) @intCast(a.dims()[ka - 1]) else 1,
            .cols = if (n) @intCast(b.dims()[kb + 1]) else 1,
            .inner = @intCast(a.dims()[ka]),
            .row_step = if (m) a.steps()[ka - 1] else 0,
            .col_step = if (n) b.steps()[kb + 1] else 0,
            .left_step = a.steps()[ka],
            .right_step = b.steps()[kb],
        };
    }

    pub fn dims(self: *const Plan) []const isize {
        return self.shape.dims();
    }
};

test "matmul infers vector promotion and batch broadcast without storage" {
    try std.testing.expectEqualSlices(isize, &.{ 2, 4, 3, 7 }, (try infer(&.{ 2, 1, 3, 5 }, &.{ 4, 5, 7 }, null)).dims());
    try std.testing.expectEqualSlices(isize, &.{}, (try infer(&.{5}, &.{5}, null)).dims());
    try std.testing.expectError(error.IncompatibleShape, infer(&.{}, &.{5}, null));
    try std.testing.expectError(error.IncompatibleShape, infer(&.{ 3, 2, 5 }, &.{ 4, 5, 7 }, null));
    const oversize: [Shape.max_rank + 1]isize = @splat(1);
    var spill: Shape.Axes = undefined;
    try std.testing.expectError(error.Overflow, infer(&oversize, &.{1}, &spill));
    const full = try infer(oversize[0..Shape.max_rank], &.{ 1, 2 }, &spill);
    try std.testing.expectEqual(Shape.max_rank, full.rank);
    try std.testing.expectEqual(2, full.dims()[Shape.max_rank - 1]);
}

test "high-rank matrix plans retain independent broadcast strides across moves" {
    var source: Layout.Spill = undefined;
    const a = Layout.dense(.float32, &.{ 2, 1, 3, 1, 4, 5, 6 }, &source);
    var other: Layout.Spill = undefined;
    const b = Layout.dense(.float32, &.{ 7, 1, 2, 1, 6, 8 }, &other);
    var spill: Plan.Spill = undefined;
    const plan = try Plan.init(a, b, &spill);
    const moved = plan;
    @memset(&source.dims, 0);
    @memset(&other.strides, 0);
    try std.testing.expectEqualSlices(isize, &.{ 2, 7, 3, 2, 4, 5, 8 }, moved.dims());
    try std.testing.expectEqualSlices(isize, &.{ 2, 7, 3, 2, 4 }, moved.left.dims());
    try std.testing.expectEqualSlices(isize, &.{ 1440, 0, 480, 0, 120 }, moved.left.steps());
    try std.testing.expectEqualSlices(isize, &.{ 0, 384, 0, 192, 0 }, moved.right.steps());
    try std.testing.expectEqual(6, moved.inner);
}
