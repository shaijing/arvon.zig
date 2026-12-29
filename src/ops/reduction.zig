//! Logical reduction shape and backend-independent iteration descriptors.
const std = @import("std");
const core = @import("../root.zig");
const Shape = @import("../core/shape.zig").Shape;
const View = core.TensorView;
pub const outputType = @import("../dispatch/promotion.zig").reductionType;

pub fn infer(src: []const isize, op: core.Reduction, axes: Plan.Axes, keep: bool) !Shape {
    var shape = View.zeros;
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
    return Shape.init(shape[0..rank]);
}

pub const Plan = struct {
    pub const Axes = [View.max_rank]bool;
    op: core.Reduction,
    dtype: core.DType,
    outer: View,
    inner: View,

    pub fn init(src: View, op: core.Reduction, axes: Axes, keep: bool) !Plan {
        const shape = try infer(src.dims(), op, axes, keep);
        const dtype = outputType(src.dtype, op);
        _ = View.count(shape.dims(), dtype.width()) orelse return error.Overflow;
        return initPrepared(src, op, axes, keep, dtype);
    }

    pub fn initPrepared(src: View, op: core.Reduction, axes: Axes, keep: bool, dtype: core.DType) Plan {
        // The outer view locates the start of each slice. The inner view
        // retains only reduced axes, in their original order.
        var outer = src;
        var inner = src;
        outer.ndim = 0;
        inner.ndim = 0;
        for (src.dims(), 0..) |d, i| {
            if (axes[i]) {
                inner.shape[inner.ndim] = d;
                inner.strides[inner.ndim] = src.strides[i];
                inner.ndim += 1;
                if (!keep) continue;
            }
            outer.shape[outer.ndim] = if (axes[i]) 1 else d;
            outer.strides[outer.ndim] = src.strides[i];
            outer.ndim += 1;
        }
        return .{ .op = op, .dtype = dtype, .inner = inner, .outer = outer };
    }

    pub fn dims(self: *const Plan) []const isize {
        return self.outer.dims();
    }
};

test "independent axes retain negative strides, rank and promoted dtype" {
    const values = [_]i16{ 1, 2, 3, 4, 5, 6 };
    var src = View.fromBytes(std.mem.sliceAsBytes(&values), .int16);
    src.setContiguous(&.{ 2, 3 });
    src = src.sliceAxis(0, 1, 2, -1);
    var axes: Plan.Axes = @splat(false);
    axes[1] = true;
    const plan = try Plan.init(src, .sum, axes, true);
    try std.testing.expectEqual(core.DType.int64, plan.dtype);
    try std.testing.expectEqualSlices(isize, &.{ 2, 1 }, plan.dims());
    var buf: [2]i64 = undefined;
    var dst = View.init(&buf);
    dst.writable = true;
    dst.setContiguous(plan.dims());
    try @import("../dispatch/kernel_registry.zig").run(.sum, .cpu, src, null, dst, &plan, null);
    try std.testing.expectEqualSlices(i64, &.{ 15, 6 }, &buf);
}

test "empty and overflowing reductions report errors before returning a result" {
    const kernels = @import("../dispatch/kernel_registry.zig");
    const empty = View.init(&.{});
    try std.testing.expectError(error.EmptyReduction, Plan.init(empty, .max, @splat(true), false));
    const empty_sum = try Plan.init(empty, .sum, @splat(true), false);
    try std.testing.expectEqual(0, (try kernels.scalar(.sum, .cpu, empty, &empty_sum)).signed);
    const values = [_]i64{ std.math.maxInt(i64), 1 };
    const src = View.init(&values);
    const plan = try Plan.init(src, .sum, @splat(true), false);
    var buf: [1]i64 = undefined;
    var dst = View.init(&buf);
    dst.writable = true;
    dst.setContiguous(plan.dims());
    try std.testing.expectError(error.Overflow, kernels.run(.sum, .cpu, src, null, dst, &plan, null));
}
