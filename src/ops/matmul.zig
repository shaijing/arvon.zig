//! Matrix multiplication over strided vectors, matrices and broadcast batches.
const std = @import("std");
const core = @import("../root.zig");
const cpu = @import("../kernels/cpu/matmul.zig");
const View = core.TensorView;
const DType = core.DType;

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

    pub fn init(a: View, b: View) error{ IncompatibleShape, InvalidOperation, Overflow }!Plan {
        if (a.ndim == 0 or b.ndim == 0) return error.IncompatibleShape;
        const m = a.ndim > 1;
        const n = b.ndim > 1;
        const ka = a.ndim - 1;
        const kb = if (n) b.ndim - 2 else 0;
        if (a.shape[ka] != b.shape[kb]) return error.IncompatibleShape;
        var left = a;
        var right = b;
        left.ndim = if (m) ka - 1 else 0;
        right.ndim = kb;
        if (!View.broadcast(&left, &right)) return error.IncompatibleShape;
        var shape = left.shape;
        var rank = left.ndim;
        if (m) {
            shape[rank] = a.shape[ka - 1];
            rank += 1;
        }
        if (n) {
            shape[rank] = b.shape[kb + 1];
            rank += 1;
        }
        const dtype = a.dtype.promote(b.dtype);
        if (dtype == .boolean) return error.InvalidOperation;
        _ = View.count(shape[0..rank], dtype.width()) orelse return error.Overflow;
        return .{
            .left = left,
            .right = right,
            .shape = shape,
            .dtype = dtype,
            .rank = rank,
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

    /// The dispatcher provides independent, contiguous output storage.
    pub fn run(self: *const Plan, dst: View) !void {
        std.debug.assert(dst.writable and dst.isContiguous() and dst.dtype == self.dtype);
        std.debug.assert(std.mem.eql(isize, dst.dims(), self.dims()));
        return cpu.run(self, dst);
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
    try plan.run(dst);
    try std.testing.expectEqualSlices(i64, &.{ 4, 10, 16, 22 }, &buf);
}

test "empty contraction produces zeros" {
    var src = View.init(&.{});
    src.setContiguous(&.{ 3, 0 });
    const plan = try Plan.init(src, View.init(&.{}));
    var buf: [3]i64 = @splat(-1);
    var dst = View.init(&buf);
    dst.writable = true;
    try plan.run(dst);
    try std.testing.expectEqualSlices(i64, &.{ 0, 0, 0 }, &buf);
    try std.testing.expectError(error.IncompatibleShape, Plan.init(src, src));
}
