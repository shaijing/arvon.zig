//! Logical reduction shape and backend-independent iteration descriptors.
const DType = @import("../dtype.zig").DType;
const Layout = @import("../core/layout.zig").Layout;
const Operator = @import("../dispatch/primitive.zig").Operator;
const Complex = @import("../complex.zig").Complex;
const Shape = @import("../core/shape.zig").Shape;
pub const Result = union(enum) { signed: i64, unsigned: u64, float: f64, boolean: bool, complex: Complex(f64) };

pub const outputType = @import("../dispatch/promotion.zig").reductionType;

pub fn infer(src: []const isize, comptime op: Operator, axes: Plan.Axes, keep: bool, spill: ?*Shape.Axes) !Shape {
    var shape: Shape.Axes = undefined;
    if (src.len > shape.len) return error.Overflow;
    var rank: usize = 0;
    for (src, 0..) |d, i| {
        if (axes[i]) {
            if (d == 0 and op != .sum and op != .squares) return error.EmptyReduction;
            if (!keep) continue;
        }
        shape[rank] = if (axes[i]) 1 else d;
        rank += 1;
    }
    return Shape.initCopy(shape[0..rank], spill);
}

pub const Plan = struct {
    pub const Axes = [Shape.max_rank]bool;
    pub const Spill = struct { outer: Layout.Spill, inner: Layout.Spill };
    dtype: DType,
    outer: Layout,
    inner: Layout,

    pub fn init(src: Layout, comptime op: Operator, axes: Axes, keep: bool, spill: ?*Spill) !Plan {
        if (src.shape.rank > Shape.inline_rank and spill == null) return error.Overflow;
        const shape = try infer(src.dims(), op, axes, keep, if (spill) |s| &s.outer.dims else null);
        const dtype = outputType(src.dtype, op);
        _ = Shape.count(shape.dims(), dtype.width()) orelse return error.Overflow;
        return initPrepared(src, axes, keep, dtype, spill);
    }

    pub fn initPrepared(src: Layout, axes: Axes, keep: bool, dtype: DType, spill: ?*Spill) Plan {
        return .{
            .dtype = dtype,
            .outer = project(&src, axes, keep, false, if (spill) |s| &s.outer else null),
            .inner = project(&src, axes, keep, true, if (spill) |s| &s.inner else null),
        };
    }

    // The outer layout locates each slice. The inner layout traverses the
    // reduced axes in their original order, independent of keepdim.
    fn project(src: *const Layout, axes: Axes, keep: bool, comptime inner: bool, spill: ?*Layout.Spill) Layout {
        var sizes: Shape.Axes = undefined;
        var steps: Shape.Axes = undefined;
        var rank: usize = 0;
        for (src.dims(), src.steps(), 0..) |d, step, i| {
            if (inner and !axes[i]) continue;
            if (!inner and axes[i] and !keep) continue;
            sizes[rank] = if (!inner and axes[i]) 1 else d;
            steps[rank] = step;
            rank += 1;
        }
        return Layout.fromSlices(src.dtype, sizes[0..rank], steps[0..rank], src.offset, spill);
    }

    pub fn dims(self: *const Plan) []const isize {
        return self.outer.dims();
    }
};

test "high-rank reductions own their projected axes independently of the input" {
    const std = @import("std");
    var source: Layout.Spill = undefined;
    const a = Layout.dense(.float32, &.{ 1, 2, 1, 2, 1, 2, 1, 2, 1, 2 }, &source);
    var axes: Plan.Axes = @splat(false);
    for (0..5) |i| axes[2 * i + 1] = true;
    var spill: Plan.Spill = undefined;
    const plan = try Plan.init(a, .sum, axes, false, &spill);
    @memset(&source.dims, 0);
    @memset(&source.strides, 0);
    try std.testing.expectEqualSlices(isize, &.{ 1, 1, 1, 1, 1 }, plan.outer.dims());
    try std.testing.expectEqualSlices(isize, &.{ 2, 2, 2, 2, 2 }, plan.inner.dims());
    try std.testing.expectEqualSlices(isize, &.{ 64, 32, 16, 8, 4 }, plan.inner.steps());
}
