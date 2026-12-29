//! Typed CPU matmul kernels over batches of arbitrary strided matrices.
const core = @import("../../root.zig");
const gemm = @import("gemm.zig");
const View = core.CpuView;
const DType = core.DType;

pub fn run(plan: *const core.MatmulPlan, inputs: [2][*]const u8, dst: View) !void {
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
                if ((comptime d.isFloat()) and gemm.run(d.Type(), plan, inputs, out)) return;
                try multiply(plan, inputs, d, false, out);
            } else {
                try multiply(plan, inputs, d, true, out);
            }
        },
    }
}

fn multiply(plan: *const core.MatmulPlan, inputs: [2][*]const u8, comptime d: DType, comptime mixed: bool, out: [*]align(1) d.Type()) !void {
    const Acc = switch (d) {
        .bfloat16, .float16 => f32,
        else => d.Type(),
    };
    var lhs = core.Layout.vector(plan.left.dtype, plan.inner);
    var rhs = core.Layout.vector(plan.right.dtype, plan.inner);
    lhs.strides[0] = plan.left_step;
    rhs.strides[0] = plan.right_step;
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
