//! Logical reduction shape and backend-independent iteration descriptors.
const std = @import("std");
const core = @import("../root.zig");
const Shape = @import("../core/shape.zig").Shape;
const Layout = core.Layout;
pub const outputType = @import("../dispatch/promotion.zig").reductionType;

pub fn infer(src: []const isize, op: core.Reduction, axes: Plan.Axes, keep: bool) !Shape {
    var shape = Shape.zeros;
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
    pub const Axes = [Shape.max_rank]bool;
    op: core.Reduction,
    dtype: core.DType,
    outer: Layout,
    inner: Layout,

    pub fn init(src: Layout, op: core.Reduction, axes: Axes, keep: bool) !Plan {
        const shape = try infer(src.dims(), op, axes, keep);
        const dtype = outputType(src.dtype, op);
        _ = Shape.count(shape.dims(), dtype.width()) orelse return error.Overflow;
        return initPrepared(src, op, axes, keep, dtype);
    }

    pub fn initPrepared(src: Layout, op: core.Reduction, axes: Axes, keep: bool, dtype: core.DType) Plan {
        // The outer view locates the start of each slice. The inner view
        // retains only reduced axes, in their original order.
        var outer = src;
        var inner = src;
        outer.shape.rank = 0;
        inner.shape.rank = 0;
        for (src.dims(), 0..) |d, i| {
            if (axes[i]) {
                inner.shape.axes[inner.shape.rank] = d;
                inner.strides[inner.shape.rank] = src.strides[i];
                inner.shape.rank += 1;
                if (!keep) continue;
            }
            outer.shape.axes[outer.shape.rank] = if (axes[i]) 1 else d;
            outer.strides[outer.shape.rank] = src.strides[i];
            outer.shape.rank += 1;
        }
        return .{ .op = op, .dtype = dtype, .inner = inner, .outer = outer };
    }

    pub fn dims(self: *const Plan) []const isize {
        return self.outer.dims();
    }
};

test "independent axes retain negative strides, rank and promoted dtype" {
    const values = [_]i16{ 1, 2, 3, 4, 5, 6 };
    const src_layout = Layout.dense(.int16, &.{ 2, 3 }).sliceAxis(0, 1, 2, -1);
    const src = core.CpuView{ .layout = &src_layout, .data = std.mem.sliceAsBytes(&values).ptr };
    var axes: Plan.Axes = @splat(false);
    axes[1] = true;
    const plan = try Plan.init(src_layout, .sum, axes, true);
    try std.testing.expectEqual(core.DType.int64, plan.dtype);
    try std.testing.expectEqualSlices(isize, &.{ 2, 1 }, plan.dims());
    var buf: [2]i64 = undefined;
    const dst_layout = Layout.dense(.int64, plan.dims());
    const dst = core.CpuView{ .layout = &dst_layout, .data = std.mem.sliceAsBytes(&buf).ptr, .writable = true };
    try @import("../dispatch/kernel_registry.zig").run(.sum, .cpu, src, null, dst, &plan);
    try std.testing.expectEqualSlices(i64, &.{ 15, 6 }, &buf);
}

test "empty and overflowing reductions report errors before returning a result" {
    const kernels = @import("../dispatch/kernel_registry.zig");
    const empty_layout = Layout.vector(.int64, 0);
    const empty = core.CpuView{ .layout = &empty_layout, .data = (&[_]u8{}).ptr };
    try std.testing.expectError(error.EmptyReduction, Plan.init(empty_layout, .max, @splat(true), false));
    const empty_sum = try Plan.init(empty_layout, .sum, @splat(true), false);
    try std.testing.expectEqual(0, (try kernels.scalar(.sum, .cpu, empty, &empty_sum)).signed);
    const values = [_]i64{ std.math.maxInt(i64), 1 };
    const src_layout = Layout.vector(.int64, 2);
    const src = core.CpuView{ .layout = &src_layout, .data = std.mem.sliceAsBytes(&values).ptr };
    const plan = try Plan.init(src_layout, .sum, @splat(true), false);
    var buf: [1]i64 = undefined;
    const dst_layout = Layout.dense(.int64, plan.dims());
    const dst = core.CpuView{ .layout = &dst_layout, .data = std.mem.sliceAsBytes(&buf).ptr, .writable = true };
    try std.testing.expectError(error.Overflow, kernels.run(.sum, .cpu, src, null, dst, &plan));
}
