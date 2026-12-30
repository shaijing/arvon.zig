//! Typed CPU matmul kernels over batches of arbitrary strided matrices.
const std = @import("std");
const View = @import("../../core/view.zig").View(.cpu);
const DType = @import("../../dtype.zig").DType;
const Layout = @import("../../core/layout.zig").Layout;
const MatmulPlan = @import("../../ops/matmul.zig").Plan;
const cast = @import("../../dtype.zig").cast;
const accumulator = @import("../../dispatch/promotion.zig").accumulator;
const arithmetic = @import("binary.zig").arithmetic;
const gemm = @import("gemm.zig");
const blas = @import("blas.zig");

pub fn run(plan: *const MatmulPlan, inputs: [2][*]const u8, dst: View) !void {
    if (dst.len() == 0) return;
    if (plan.inner == 0) {
        @memset(@constCast(dst.first()[0..dst.nbytes()]), 0);
        return;
    }
    switch (plan.dtype) {
        .boolean => return error.InvalidOperation,
        inline else => |d| {
            const out: [*]align(1) d.Type() = @ptrCast(@constCast(dst.first()));
            if (plan.left.dtype == d and plan.right.dtype == d) {
                if (blas.run(d, plan, inputs, out)) return;
                if ((comptime d.isFloat()) and gemm.run(d.Type(), plan, inputs, out)) return;
                try multiply(plan, inputs, d, false, out);
            } else {
                try multiply(plan, inputs, d, true, out);
            }
        },
    }
}

fn multiply(plan: *const MatmulPlan, inputs: [2][*]const u8, comptime d: DType, comptime mixed: bool, out: [*]align(1) d.Type()) !void {
    const Acc = comptime accumulator(.matmul, d).Type();
    var lhs = Layout.vector(plan.left.dtype, plan.inner);
    var rhs = Layout.vector(plan.right.dtype, plan.inner);
    lhs.setStride(0, plan.left_step);
    rhs.setStride(0, plan.right_step);
    const a = View{ .data = inputs[0], .layout = &lhs };
    const b = View{ .data = inputs[1], .layout = &rhs };
    var pos: usize = 0;
    for (0..plan.left.len()) |batch| {
        const base_a = plan.left.position(batch);
        const base_b = plan.right.position(batch);
        for (0..plan.rows) |i| {
            lhs.offset = base_a + @as(isize, @intCast(i)) * plan.row_step;
            for (0..plan.cols) |j| {
                rhs.offset = base_b + @as(isize, @intCast(j)) * plan.col_step;
                var sum = try cast(Acc, @as(i8, 0));
                for (0..plan.inner) |k| {
                    const x = if (mixed) try a.readAs(Acc, k) else try cast(Acc, a.read(d.Type(), k));
                    const y = if (mixed) try b.readAs(Acc, k) else try cast(Acc, b.read(d.Type(), k));
                    sum = try arithmetic(Acc, .add, sum, try arithmetic(Acc, .mul, x, y));
                }
                out[pos] = try cast(d.Type(), sum);
                pos += 1;
            }
        }
    }
}

test "batched matmul over a reversed vector and promoted dtype" {
    const values = [_]i16{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const src_layout = Layout.dense(.int16, &.{ 2, 2, 2 }, null);
    const src = View{ .layout = &src_layout, .data = std.mem.sliceAsBytes(&values).ptr };
    const vec = [_]i64{ 1, 2 };
    const right_layout = Layout.vector(.int64, 2).slice(1, 2, -1, null);
    const right = View{ .layout = &right_layout, .data = std.mem.sliceAsBytes(&vec).ptr };
    const plan = try MatmulPlan.init(src_layout, right_layout, null);
    try std.testing.expectEqual(DType.int64, plan.dtype);
    try std.testing.expectEqualSlices(isize, &.{ 2, 2 }, plan.dims());
    var buf: [4]i64 = undefined;
    const dst_layout = Layout.dense(.int64, plan.dims(), null);
    const dst = View{ .layout = &dst_layout, .data = std.mem.sliceAsBytes(&buf).ptr, .writable = true };
    try run(&plan, .{ src.data, right.data }, dst);
    try std.testing.expectEqualSlices(i64, &.{ 4, 10, 16, 22 }, &buf);
}

test "empty contraction produces zeros" {
    const src_layout = Layout.dense(.int64, &.{ 3, 0 }, null);
    const rhs_layout = Layout.vector(.int64, 0);
    const src = View{ .layout = &src_layout, .data = (&[_]u8{}).ptr };
    const rhs = View{ .layout = &rhs_layout, .data = src.data };
    const plan = try MatmulPlan.init(src_layout, rhs_layout, null);
    var buf: [3]i64 = @splat(-1);
    const dst_layout = Layout.dense(.int64, plan.dims(), null);
    const dst = View{ .layout = &dst_layout, .data = std.mem.sliceAsBytes(&buf).ptr, .writable = true };
    try run(&plan, .{ src.data, rhs.data }, dst);
    try std.testing.expectEqualSlices(i64, &.{ 0, 0, 0 }, &buf);
    try std.testing.expectError(error.IncompatibleShape, MatmulPlan.init(src_layout, src_layout, null));
}
