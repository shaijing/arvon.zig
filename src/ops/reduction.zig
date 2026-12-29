//! Shape and dtype inference for reductions. Building a plan never reads storage.
const std = @import("std");
const core = @import("../root.zig");
const cpu = @import("../kernels/cpu/reduction.zig");
const View = core.TensorView;
const DType = core.DType;

pub fn outputType(dtype: DType, op: core.Reduction) DType {
    if (dtype.isComplex() or dtype.isFloat()) return dtype;
    return switch (op) {
        .min, .max => dtype,
        .mean => .float64,
        .sum, .squares => if (dtype.unsigned()) .uint64 else .int64,
    };
}

fn validate(src: View, op: core.Reduction) error{EmptyReduction}!void {
    if (src.len() == 0 and op != .sum and op != .squares) return error.EmptyReduction;
}

pub const Plan = struct {
    pub const Axes = [View.max_rank]bool;

    op: core.Reduction,
    dtype: DType,
    outer: View,
    inner: View,

    pub fn init(src: View, op: core.Reduction, axes: Axes, keep: bool) error{ EmptyReduction, Overflow }!Plan {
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
        try validate(inner, op);
        const dtype = outputType(src.dtype, op);
        _ = View.count(outer.dims(), dtype.width()) orelse return error.Overflow;
        return .{ .op = op, .dtype = dtype, .inner = inner, .outer = outer };
    }

    pub fn dims(self: *const Plan) []const isize {
        return self.outer.dims();
    }

    // Scalar reductions return the wide accumulator, without rounding to
    // the input dtype or allocating an intermediate 0-D tensor.
    pub fn scalar(src: View, op: core.Reduction) error{ EmptyReduction, Overflow }!core.Result {
        try validate(src, op);
        return core.reduce(src, op);
    }

    /// The dispatcher provides independent, contiguous output storage.
    pub fn run(self: *const Plan, dst: View) error{Overflow}!void {
        std.debug.assert(dst.writable and dst.isContiguous() and dst.dtype == self.dtype);
        std.debug.assert(std.mem.eql(isize, dst.dims(), self.dims()));
        return cpu.run(self.inner, self.outer, self.op, dst, outputType);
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
    try std.testing.expectEqual(DType.int64, plan.dtype);
    try std.testing.expectEqualSlices(isize, &.{ 2, 1 }, plan.dims());
    var buf: [2]i64 = undefined;
    var dst = View.init(&buf);
    dst.writable = true;
    dst.setContiguous(plan.dims());
    try plan.run(dst);
    try std.testing.expectEqualSlices(i64, &.{ 15, 6 }, &buf);
}

test "empty and overflowing reductions report errors before returning a result" {
    const empty = View.init(&.{});
    try std.testing.expectError(error.EmptyReduction, Plan.init(empty, .max, @splat(true), false));
    try std.testing.expectEqual(0, (try Plan.scalar(empty, .sum)).signed);
    const values = [_]i64{ std.math.maxInt(i64), 1 };
    const plan = try Plan.init(View.init(&values), .sum, @splat(true), false);
    var buf: [1]i64 = undefined;
    var dst = View.init(&buf);
    dst.writable = true;
    dst.setContiguous(plan.dims());
    try std.testing.expectError(error.Overflow, plan.run(dst));
}
