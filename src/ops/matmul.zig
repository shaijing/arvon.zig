//! Shape inference uses only the two logical shapes. Matrix and batch
//! strides become concrete only after the dispatcher has chosen the views.
const std = @import("std");
const core = @import("../root.zig");
const Shape = @import("../core/shape.zig").Shape;
const View = core.TensorView;
const DType = core.DType;

pub fn infer(a: []const isize, b: []const isize) !Shape {
    if (a.len == 0 or b.len == 0) return error.IncompatibleShape;
    const ka = a.len - 1;
    const kb = b.len -| 2;
    if (a[ka] != b[kb]) return error.IncompatibleShape;
    const batch = try Shape.broadcast(a[0..a.len -| 2], b[0..kb]);
    var shape = batch.axes;
    var rank = batch.rank;
    if (a.len > 1) {
        if (rank == shape.len) return error.Overflow;
        shape[rank] = a[ka - 1];
        rank += 1;
    }
    if (b.len > 1) {
        if (rank == shape.len) return error.Overflow;
        shape[rank] = b[b.len - 1];
        rank += 1;
    }
    return Shape.init(shape[0..rank]);
}

pub const Plan = struct {
    left: View,
    right: View,
    dtype: DType,
    shape: View.Axes,
    rank: usize,
    rows: usize,
    cols: usize,
    inner: usize,
    row_step: isize,
    col_step: isize,
    left_step: isize,
    right_step: isize,

    pub fn init(a: View, b: View) !Plan {
        const shape = try infer(a.dims(), b.dims());
        const dtype = try @import("../dispatch/promotion.zig").matmul(a.dtype, b.dtype);
        _ = View.count(shape.dims(), dtype.width()) orelse return error.Overflow;
        return initPrepared(a, b, dtype, shape.dims());
    }

    /// The frontend has validated dimensions and chosen a result dtype.
    /// The two batch iterators are temporary addressing descriptors, never
    /// the source of the logical operand types.
    pub fn initPrepared(a: View, b: View, dtype: DType, dims_: []const isize) Plan {
        const m = a.ndim > 1;
        const n = b.ndim > 1;
        const ka = a.ndim - 1;
        const kb = b.ndim -| 2;
        var left = a;
        var right = b;
        left.ndim = a.ndim -| 2;
        right.ndim = kb;
        const batch_rank = @max(left.ndim, right.ndim);
        const batch = dims_[0..batch_rank];
        var shape = View.zeros;
        @memcpy(shape[0..dims_.len], dims_);
        return .{
            .left = left.broadcastTo(batch) orelse unreachable,
            .right = right.broadcastTo(batch) orelse unreachable,
            .shape = shape,
            .dtype = dtype,
            .rank = dims_.len,
            .rows = if (m) @intCast(a.shape[ka - 1]) else 1,
            .cols = if (n) @intCast(b.shape[kb + 1]) else 1,
            .inner = @intCast(a.shape[ka]),
            .row_step = if (m) a.strides[ka - 1] else 0,
            .col_step = if (n) b.strides[kb + 1] else 0,
            .left_step = a.strides[ka],
            .right_step = b.strides[kb],
        };
    }

    pub fn dims(self: *const Plan) []const isize {
        return self.shape[0..self.rank];
    }
};

test "batched matmul over a reversed vector and promoted dtype" {
    const values = [_]i16{ 1, 2, 3, 4, 5, 6, 7, 8 };
    var src = View.fromBytes(std.mem.sliceAsBytes(&values), .int16);
    src.setContiguous(&.{ 2, 2, 2 });
    const right = View.init(&.{ 1, 2 }).slice(1, 2, -1);
    const plan = try Plan.init(src, right);
    try std.testing.expectEqual(DType.int64, plan.dtype);
    try std.testing.expectEqualSlices(isize, &.{ 2, 2 }, plan.dims());
    var buf: [4]i64 = undefined;
    var dst = View.init(&buf);
    dst.setContiguous(plan.dims());
    dst.writable = true;
    try @import("../dispatch/kernel_registry.zig").run(.matmul, .cpu, src, right, dst, &plan, null);
    try std.testing.expectEqualSlices(i64, &.{ 4, 10, 16, 22 }, &buf);
}

test "empty contraction produces zeros" {
    var src = View.init(&.{});
    src.setContiguous(&.{ 3, 0 });
    const rhs = View.init(&.{});
    const plan = try Plan.init(src, rhs);
    var buf: [3]i64 = @splat(-1);
    var dst = View.init(&buf);
    dst.writable = true;
    try @import("../dispatch/kernel_registry.zig").run(.matmul, .cpu, src, rhs, dst, &plan, null);
    try std.testing.expectEqualSlices(i64, &.{ 0, 0, 0 }, &buf);
    try std.testing.expectError(error.IncompatibleShape, Plan.init(src, src));
}

test "matmul infers vector promotion and batch broadcast without storage" {
    try std.testing.expectEqualSlices(isize, &.{ 2, 4, 3, 7 }, (try infer(&.{ 2, 1, 3, 5 }, &.{ 4, 5, 7 })).dims());
    try std.testing.expectEqualSlices(isize, &.{}, (try infer(&.{5}, &.{5})).dims());
    try std.testing.expectError(error.IncompatibleShape, infer(&.{}, &.{5}));
    try std.testing.expectError(error.IncompatibleShape, infer(&.{ 3, 2, 5 }, &.{ 4, 5, 7 }));
}
