//! Typed CPU matmul kernels over batches of arbitrary strided matrices.
const core = @import("../../root.zig");
const gemm = @import("gemm.zig");
const View = core.TensorView;
const DType = core.DType;

pub fn run(plan: anytype, dst: View) !void {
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
                if ((d == .float32 or d == .float64) and gemm.run(d.Type(), plan, out)) return;
                try multiply(plan, d, false, out);
            } else {
                try multiply(plan, d, true, out);
            }
        },
    }
}

fn multiply(plan: anytype, comptime d: DType, comptime mixed: bool, out: [*]align(1) d.Type()) !void {
    const Acc = switch (d) {
        .bfloat16, .float16 => f32,
        else => d.Type(),
    };
    var a = plan.left;
    var b = plan.right;
    a.ndim = 1;
    b.ndim = 1;
    a.shape[0] = @intCast(plan.inner);
    b.shape[0] = @intCast(plan.inner);
    a.strides[0] = plan.left_step;
    b.strides[0] = plan.right_step;
    var pos: usize = 0;
    for (0..plan.left.len()) |batch| {
        const base_a = plan.left.position(batch);
        const base_b = plan.right.position(batch);
        for (0..plan.rows) |i| {
            a.offset = base_a + @as(isize, @intCast(i)) * plan.row_step;
            for (0..plan.cols) |j| {
                b.offset = base_b + @as(isize, @intCast(j)) * plan.col_step;
                var sum = try core.cast(Acc, @as(i8, 0));
                for (0..plan.inner) |k| {
                    const x = if (mixed) try a.readAs(Acc, k) else try core.cast(Acc, a.read(d.Type(), k));
                    const y = if (mixed) try b.readAs(Acc, k) else try core.cast(Acc, b.read(d.Type(), k));
                    sum = try core.arithmetic(Acc, .add, sum, try core.arithmetic(Acc, .mul, x, y));
                }
                out[pos] = try core.cast(d.Type(), sum);
                pos += 1;
            }
        }
    }
}
