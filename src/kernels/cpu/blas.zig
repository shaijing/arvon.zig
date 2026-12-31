//! Map dense or transposed CPU matrices directly to row-major CBLAS GEMM.
const std = @import("std");
const blas = @import("../../runtime/blas.zig");
const DType = @import("../../dtype.zig").DType;
const Layout = @import("../../core/layout.zig").Layout;
const Plan = @import("../../ops/matmul.zig").Plan;

// A serial or unknown CBLAS build may use shared scratch space. Concurrent
// submissions can use the native GEMM path without waiting on the library.
var gemm_mutex: std.atomic.Mutex = .unlocked;

const Matrix = struct {
    transpose: blas.Transpose,
    ld: c_int,

    fn init(rows: c_int, cols: c_int, row: isize, col: isize, width: isize) ?Matrix {
        if (leading(rows, cols, row, col, width)) |ld| return .{ .transpose = .none, .ld = ld };
        if (leading(cols, rows, col, row, width)) |ld| return .{ .transpose = .transpose, .ld = ld };
        return null;
    }

    fn leading(rows: c_int, cols: c_int, row: isize, col: isize, width: isize) ?c_int {
        if (cols > 1 and col != width) return null;
        // Singleton axes (including vectors) never advance their pointer.
        if (rows == 1) return cols;
        if (row <= 0 or @rem(row, width) != 0) return null;
        const ld = std.math.cast(c_int, @divExact(row, width)) orelse return null;
        return if (ld >= cols) ld else null;
    }
};

fn aligned(batch: *const Layout, base: [*]const u8, alignment: usize) bool {
    if (batch.offset < 0 or @intFromPtr(base + @as(usize, @intCast(batch.offset))) % alignment != 0) return false;
    for (batch.dims(), batch.steps()) |n, step| {
        if (n > 1 and @abs(step) % alignment != 0) return false;
    }
    return true;
}

/// The dispatcher guarantees a contiguous, non-aliasing output. Check all
/// input batches before the first call so fallback never sees partial writes.
pub fn run(comptime d: DType, plan: *const Plan, inputs: [2][*]const u8, out: [*]align(1) d.Type()) bool {
    if (comptime d != .float32 and d != .float64 and !d.isComplex()) return false;
    const gemm = blas.gemm(d) orelse return false;
    const m = std.math.cast(c_int, plan.rows) orelse return false;
    const n = std.math.cast(c_int, plan.cols) orelse return false;
    const k = std.math.cast(c_int, plan.inner) orelse return false;
    const T = d.Type();
    const width = @sizeOf(T);
    const a = Matrix.init(m, k, plan.row_step, plan.left_step, width) orelse return false;
    const b = Matrix.init(k, n, plan.right_step, plan.col_step, width) orelse return false;
    if (@intFromPtr(out) % @alignOf(T) != 0 or !aligned(&plan.left, inputs[0], @alignOf(T)) or
        !aligned(&plan.right, inputs[1], @alignOf(T))) return false;
    if (!gemm_mutex.tryLock()) return false;
    defer gemm_mutex.unlock();
    const alpha: T = if (comptime d.isComplex()) .{ .re = 1, .im = 0 } else 1;
    const beta: T = if (comptime d.isComplex()) .{ .re = 0, .im = 0 } else 0;
    for (0..plan.left.len()) |batch| {
        const lhs = inputs[0] + @as(usize, @intCast(plan.left.position(batch)));
        const rhs = inputs[1] + @as(usize, @intCast(plan.right.position(batch)));
        const dst = out + batch * plan.rows * plan.cols;
        gemm(
            .row_major,
            a.transpose,
            b.transpose,
            m,
            n,
            k,
            if (comptime d.isComplex()) &alpha else alpha,
            @ptrCast(@alignCast(lhs)),
            a.ld,
            @ptrCast(@alignCast(rhs)),
            b.ld,
            if (comptime d.isComplex()) &beta else beta,
            @alignCast(dst),
            n,
        );
    }
    return true;
}

test "CBLAS leading dimensions use elements and ignore singleton strides" {
    const expectEqual = std.testing.expectEqual;
    try expectEqual(Matrix{ .transpose = .none, .ld = 7 }, Matrix.init(3, 5, 28, 4, 4).?);
    try expectEqual(Matrix{ .transpose = .transpose, .ld = 4 }, Matrix.init(3, 5, 8, 32, 8).?);
    try expectEqual(Matrix{ .transpose = .none, .ld = 5 }, Matrix.init(1, 5, 0, 4, 4).?);
    try expectEqual(Matrix{ .transpose = .none, .ld = 1 }, Matrix.init(5, 1, 4, 0, 4).?);
    try expectEqual(null, Matrix.init(3, 5, -20, 4, 4));
    try expectEqual(null, Matrix.init(3, 5, 16, 4, 4));
    try expectEqual(null, Matrix.init(3, 5, 22, 4, 4));
    try expectEqual(null, Matrix.init(3, 5, 40, 8, 4));
    if (@bitSizeOf(isize) > 32) try expectEqual(null, Matrix.init(3, 5, 1 << 33, 4, 4));
}

test "CBLAS checks alignment of all batch origins" {
    var data: [64]u8 align(8) = undefined;
    var batch = Layout.fromSlices(.float64, &.{2}, &.{23}, 0, null);
    try std.testing.expect(!aligned(&batch, &data, 8));
    batch.setStride(0, -24);
    batch.offset = 24;
    try std.testing.expect(aligned(&batch, &data, 8));
    try std.testing.expect(!aligned(&batch, data[1..].ptr, 8));
}
