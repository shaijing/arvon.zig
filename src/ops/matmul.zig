//! Shape inference uses only the two logical shapes. Matrix and batch
//! strides become concrete only after the dispatcher has chosen the views.
const std = @import("std");
const core = @import("../root.zig");
const Shape = @import("../core/shape.zig").Shape;
const Layout = core.Layout;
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

    pub fn init(a: Layout, b: Layout) !Plan {
        const shape = try infer(a.dims(), b.dims());
        const dtype = try @import("../dispatch/promotion.zig").matmul(a.dtype, b.dtype);
        _ = Shape.count(shape.dims(), dtype.width()) orelse return error.Overflow;
        return initPrepared(a, b, dtype, shape.dims());
    }

    /// The frontend has validated dimensions and chosen a result dtype.
    /// The two batch iterators are temporary addressing descriptors, never
    /// the source of the logical operand types.
    pub fn initPrepared(a: Layout, b: Layout, dtype: DType, dims_: []const isize) Plan {
        const m = a.shape.rank > 1;
        const n = b.shape.rank > 1;
        const ka = a.shape.rank - 1;
        const kb = b.shape.rank -| 2;
        var left = a;
        var right = b;
        left.shape.rank = a.shape.rank -| 2;
        right.shape.rank = kb;
        const batch_rank = @max(left.shape.rank, right.shape.rank);
        const batch = dims_[0..batch_rank];
        var shape = Shape{ .rank = dims_.len };
        @memcpy(shape.axes[0..dims_.len], dims_);
        return .{
            .left = left.broadcastTo(batch) orelse unreachable,
            .right = right.broadcastTo(batch) orelse unreachable,
            .shape = shape,
            .dtype = dtype,
            .rows = if (m) @intCast(a.shape.axes[ka - 1]) else 1,
            .cols = if (n) @intCast(b.shape.axes[kb + 1]) else 1,
            .inner = @intCast(a.shape.axes[ka]),
            .row_step = if (m) a.strides[ka - 1] else 0,
            .col_step = if (n) b.strides[kb + 1] else 0,
            .left_step = a.strides[ka],
            .right_step = b.strides[kb],
        };
    }

    pub fn dims(self: *const Plan) []const isize {
        return self.shape.dims();
    }
};

test "batched matmul over a reversed vector and promoted dtype" {
    const values = [_]i16{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const src_layout = Layout.dense(.int16, &.{ 2, 2, 2 });
    const src = core.CpuView{ .layout = &src_layout, .data = std.mem.sliceAsBytes(&values).ptr };
    const vec = [_]i64{ 1, 2 };
    const right_layout = Layout.vector(.int64, 2).slice(1, 2, -1);
    const right = core.CpuView{ .layout = &right_layout, .data = std.mem.sliceAsBytes(&vec).ptr };
    const plan = try Plan.init(src_layout, right_layout);
    try std.testing.expectEqual(DType.int64, plan.dtype);
    try std.testing.expectEqualSlices(isize, &.{ 2, 2 }, plan.dims());
    var buf: [4]i64 = undefined;
    const dst_layout = Layout.dense(.int64, plan.dims());
    const dst = core.CpuView{ .layout = &dst_layout, .data = std.mem.sliceAsBytes(&buf).ptr, .writable = true };
    try @import("../dispatch/kernel_registry.zig").run(.matmul, .cpu, src, right, dst, &plan);
    try std.testing.expectEqualSlices(i64, &.{ 4, 10, 16, 22 }, &buf);
}

test "empty contraction produces zeros" {
    const src_layout = Layout.dense(.int64, &.{ 3, 0 });
    const rhs_layout = Layout.vector(.int64, 0);
    const src = core.CpuView{ .layout = &src_layout, .data = (&[_]u8{}).ptr };
    const rhs = core.CpuView{ .layout = &rhs_layout, .data = src.data };
    const plan = try Plan.init(src_layout, rhs_layout);
    var buf: [3]i64 = @splat(-1);
    const dst_layout = Layout.dense(.int64, plan.dims());
    const dst = core.CpuView{ .layout = &dst_layout, .data = std.mem.sliceAsBytes(&buf).ptr, .writable = true };
    try @import("../dispatch/kernel_registry.zig").run(.matmul, .cpu, src, rhs, dst, &plan);
    try std.testing.expectEqualSlices(i64, &.{ 0, 0, 0 }, &buf);
    try std.testing.expectError(error.IncompatibleShape, Plan.init(src_layout, src_layout));
}

test "matmul infers vector promotion and batch broadcast without storage" {
    try std.testing.expectEqualSlices(isize, &.{ 2, 4, 3, 7 }, (try infer(&.{ 2, 1, 3, 5 }, &.{ 4, 5, 7 })).dims());
    try std.testing.expectEqualSlices(isize, &.{}, (try infer(&.{5}, &.{5})).dims());
    try std.testing.expectError(error.IncompatibleShape, infer(&.{}, &.{5}));
    try std.testing.expectError(error.IncompatibleShape, infer(&.{ 3, 2, 5 }, &.{ 4, 5, 7 }));
}
