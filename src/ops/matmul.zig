//! Shape inference uses only the two logical shapes. Matrix and batch
//! strides become concrete only after the dispatcher has chosen the views.
const std = @import("std");
const DType = @import("../dtype.zig").DType;
const Layout = @import("../core/layout.zig").Layout;
const Shape = @import("../core/shape.zig").Shape;

const Batch = @import("../core/broadcast.zig").BroadcastPlan(2);

/// A vector contributes only its contraction axis. Its missing row/column
/// has extent one during GEMM and disappears from the logical result.
pub const MatmulSpec = struct {
    lhs_vector: bool,
    rhs_vector: bool,
    batch_rank: usize,
    rows: usize,
    cols: usize,
    inner: usize,

    pub fn init(a: []const isize, b: []const isize) !MatmulSpec {
        if (a.len == 0 or b.len == 0) return error.IncompatibleShape;
        if (a.len > Shape.max_rank or b.len > Shape.max_rank) return error.Overflow;
        const k = a[a.len - 1];
        if (k != b[b.len -| 2]) return error.IncompatibleShape;
        const m = if (a.len == 1) 1 else a[a.len - 2];
        const n = if (b.len == 1) 1 else b[b.len - 1];
        if (k < 0 or m < 0 or n < 0) return error.IncompatibleShape;
        return .{
            .lhs_vector = a.len == 1,
            .rhs_vector = b.len == 1,
            .batch_rank = @max(a.len, b.len) -| 2,
            .rows = @intCast(m),
            .cols = @intCast(n),
            .inner = @intCast(k),
        };
    }

    fn coreRanks(self: MatmulSpec) [2]usize {
        return .{ if (self.lhs_vector) 1 else 2, if (self.rhs_vector) 1 else 2 };
    }

    fn output(self: MatmulSpec, a: []const isize, b: []const isize, spill: ?*Shape.Axes) !Shape {
        var shape: Shape.Axes = undefined;
        const core = self.coreRanks();
        const batch = try Batch.infer(.{ a[0 .. a.len - core[0]], b[0 .. b.len - core[1]] }, &shape);
        if (batch.rank <= Shape.inline_rank) @memcpy(shape[0..batch.rank], batch.dims());
        var rank = self.batch_rank;
        if (!self.lhs_vector) {
            shape[rank] = @intCast(self.rows);
            rank += 1;
        }
        if (!self.rhs_vector) {
            shape[rank] = @intCast(self.cols);
            rank += 1;
        }
        return Shape.initCopy(shape[0..rank], spill);
    }
};

pub fn infer(a: []const isize, b: []const isize, spill: ?*Shape.Axes) !Shape {
    const spec = try MatmulSpec.init(a, b);
    return spec.output(a, b, spill);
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
        const spec = try MatmulSpec.init(a.dims(), b.dims());
        const shape = try spec.output(a.dims(), b.dims(), if (spill) |s| &s.shape else null);
        const dtype = try @import("../dispatch/promotion.zig").matmul(a.dtype, b.dtype);
        _ = Shape.count(shape.dims(), dtype.width()) orelse return error.Overflow;
        return makePlan(spec, a, b, dtype, shape, spill);
    }

    /// The frontend has validated dimensions and chosen a result dtype.
    /// The two batch iterators are temporary addressing descriptors, never
    /// the source of the logical operand types.
    pub fn initPrepared(a: Layout, b: Layout, dtype: DType, dims_: []const isize, spill: ?*Spill) Plan {
        const spec = MatmulSpec.init(a.dims(), b.dims()) catch unreachable;
        const shape = Shape.copy(dims_, if (spill) |s| &s.shape else null);
        return makePlan(spec, a, b, dtype, shape, spill);
    }

    fn makePlan(spec: MatmulSpec, a: Layout, b: Layout, dtype: DType, shape: Shape, spill: ?*Spill) Plan {
        const prefix = Shape.init(shape.dims()[0..spec.batch_rank]) catch unreachable;
        const batch = Batch.bindPrepared(prefix, .{ &a, &b }, spec.coreRanks()) catch unreachable;
        const ka = a.shape.rank - 1;
        const kb = b.shape.rank -| 2;
        return .{
            .left = batch.apply(0, &a, if (spill) |s| &s.left else null),
            .right = batch.apply(1, &b, if (spill) |s| &s.right else null),
            .shape = shape,
            .dtype = dtype,
            .rows = spec.rows,
            .cols = spec.cols,
            .inner = spec.inner,
            .row_step = if (spec.lhs_vector) 0 else a.steps()[ka - 1],
            .col_step = if (spec.rhs_vector) 0 else b.steps()[kb + 1],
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
