//! cuBLAS accepts row-major and transposed views with a valid leading dimension.
const std = @import("std");
const Layout = @import("../../core/layout.zig").Layout;
const View = @import("../../core/view.zig").View(.cpu);
const CudaView = @import("../../core/view.zig").View(.cuda);
const matrix = @import("../device_matrix.zig");
const cuda = @import("../../runtime/cuda.zig");
const blas = @import("cublas.zig");
const tensor = @import("tensor.zig");
pub const Error = @import("../../dispatch/kernel_api.zig").KernelError;

pub fn available() bool {
    const scope = cuda.Scope.current() catch return false;
    _ = blas.get(scope) catch return false;
    return true;
}

const DType = @import("../../dtype.zig").DType;

const Operand = struct {
    ptr: [*]const u8,
    layout: Layout,
    transpose: c_int,
    ld: c_int,

    fn prepare(s: *tensor.Scratch, v: CudaView, dtype: DType, lhs: bool, spill: *Layout.Spill) Error!Operand {
        const rank = v.dims().len;
        const cols = if (rank == 1 and !lhs) 1 else v.dims()[rank - 1];
        const ld = std.math.cast(c_int, cols) orelse return error.Overflow;
        const width: isize = @intCast(dtype.width());
        // Leave the offset in the batch iterator. Packed inputs start at
        // byte zero, while direct operands retain their allocation origin.
        if (v.layout.dtype == dtype and v.data.aligned(v.layout) and rank > 1) {
            const rows = v.dims()[rank - 2];
            const steps = v.layout.steps();
            const row = steps[rank - 2];
            const col = steps[rank - 1];
            var aligned = true;
            for (steps[0 .. rank - 2]) |stride| {
                if (@mod(stride, width) != 0) aligned = false;
            }
            const direct = col == width and row >= cols * width and @mod(row, width) == 0;
            const transposed = row == width and col >= rows * width and @mod(col, width) == 0;
            if (aligned and (direct or transposed)) {
                const pitch = @divExact(if (direct) row else col, width);
                if (std.math.cast(c_int, pitch)) |leading| return .{
                    .ptr = @ptrCast(v.data.handle),
                    .layout = v.layout.*,
                    .transpose = @intFromBool(!direct),
                    .ld = leading,
                };
            }
        }
        return .{ .ptr = try s.input(v, v.layout, dtype), .layout = Layout.dense(dtype, v.dims(), spill), .transpose = 0, .ld = ld };
    }
};

// For irregular or broadcast batches, keep the actual byte positions and
// issue a single GEMM per batch. Uniform strides include padded matrices.
fn batchStride(layout: *const Layout, fallback: usize) ?usize {
    if (layout.len() <= 1) return fallback;
    const width: isize = @intCast(layout.dtype.width());
    const step = layout.position(1) - layout.offset;
    if (step <= 0 or @mod(step, width) != 0) return null;
    var expected: i128 = step;
    var i = layout.dims().len;
    while (i > 0) {
        i -= 1;
        if (layout.dims()[i] == 1) continue;
        if (layout.steps()[i] != expected) return null;
        expected *= layout.dims()[i];
    }
    return @intCast(@divExact(step, width));
}

pub fn runResident(ctx: *const cuda.ExecutionContext, dst: CudaView, a: CudaView, b: CudaView) Error!void {
    const scope = ctx.scope;
    const api = try blas.get(scope);
    if (dst.len() == 0) return;
    var scratch = tensor.Scratch{ .scope = scope };
    defer scratch.deinit();
    errdefer if (!cuda.isCapturing()) ctx.stream.synchronize() catch {};
    const dtype = dst.layout.dtype;
    const dc = tensor.address(dst);
    const enqueue = try scope.canEnqueue(&.{ dst.data.cuda_context_id, a.data.cuda_context_id, b.data.cuda_context_id });
    if (!enqueue and cuda.isCapturing()) return error.InvalidOperation;
    if (a.dims()[a.dims().len - 1] == 0) {
        try scope.zero(dc, dst.nbytes());
        if (!enqueue) try ctx.stream.synchronize();
    } else {
        var spill: matrix.Spill = undefined;
        const left = try Operand.prepare(&scratch, a, dtype, true, &spill.left);
        const right = try Operand.prepare(&scratch, b, dtype, false, &spill.right);
        const plan = matrix.Plan.initPrepared(left.layout, right.layout, dtype, dst.dims(), &spill.plan);
        try launch(scope, api, &plan, &left, &right, dc, enqueue);
        scratch.completed = true;
    }
}

fn launch(scope: cuda.Scope, api: *const blas.Api, plan: *const matrix.Plan, a: *const Operand, b: *const Operand, dc: [*]u8, enqueue: bool) Error!void {
    const lease = try blas.Lease.acquire(scope, api);
    var completed = false;
    defer lease.release(completed);
    // A later batch can fail after earlier launches have been submitted.
    errdefer if (!cuda.isCapturing()) lease.stream.synchronize() catch {};
    try submit(scope, api, lease, plan, a, b, dc);
    if (!enqueue) try lease.stream.synchronize();
    completed = true;
}

fn submit(scope: cuda.Scope, api: *const blas.Api, lease: blas.Lease, plan: *const matrix.Plan, a: *const Operand, b: *const Operand, dc: [*]u8) Error!void {
    const dtype: blas.DataType = switch (plan.dtype) {
        .float16 => .f16,
        .bfloat16 => .bf16,
        .float32 => .f32,
        .float64 => .f64,
        else => return error.InvalidOperation,
    };
    const m = std.math.cast(c_int, plan.rows) orelse return error.Overflow;
    const k = std.math.cast(c_int, plan.inner) orelse return error.Overflow;
    const n = std.math.cast(c_int, plan.cols) orelse return error.Overflow;
    // Constant non-zero batch strides permit one launch. Broadcast axes
    // may repeat inputs in an irregular pattern, so reuse uploaded matrices
    // by offset for those batches instead of expanding either operand.
    const batches = plan.left.len();
    const step_a = batchStride(&plan.left, plan.rows * plan.inner);
    const step_b = batchStride(&plan.right, plan.inner * plan.cols);
    const stride_a = step_a orelse plan.rows * plan.inner;
    const stride_b = step_b orelse plan.inner * plan.cols;
    const stride_c = plan.rows * plan.cols;
    const regular = step_a != null and step_b != null;
    const group = if (regular) @min(batches, std.math.maxInt(c_int)) else 1;
    var i: usize = 0;
    while (i < batches) : (i += group) {
        const count: c_int = @intCast(@min(group, batches - i));
        const ai = a.ptr + @as(usize, @intCast(plan.left.position(i)));
        const bi = b.ptr + @as(usize, @intCast(plan.right.position(i)));
        const ci = dc + i * stride_c * plan.dtype.width();
        // Row-major C = A @ B is the column-major C^T = B^T @ A^T.
        // Half and BF16 use float32 coefficients and accumulation.
        switch (dtype) {
            inline else => |d| {
                const Acc = if (d == .f64) f64 else f32;
                const alpha: Acc = 1;
                const beta: Acc = 0;
                const compute: cuda.bindings.Compute = switch (d) {
                    .f64 => .f64,
                    .f32 => switch (cuda.precision) {
                        .highest => .f32,
                        .high => .fast_tf32,
                        .medium => .fast_bf16,
                    },
                    else => .f32,
                };
                if (batches == 1 and try @import("cublaslt.zig").tryRun(scope, .{ .m = n, .n = m, .k = k, .ta = b.transpose, .tb = a.transpose, .lda = b.ld, .ldb = a.ld, .dtype = d, .compute = compute }, bi, ai, ci, &alpha, &beta)) return;
                if (api.cublasGemmStridedBatchedEx(lease.handle, b.transpose, a.transpose, n, m, k, &alpha, bi, d, b.ld, @intCast(stride_b), ai, d, a.ld, @intCast(stride_a), &beta, ci, d, n, @intCast(stride_c), count, compute, -1) != 0) return error.CudaFailure;
            },
        }
    }
}

// Test fixtures explicitly transfer inputs and results around the device call.
fn checkGemm(dst: View, a: View, b: View) !void {
    const device = @import("../../core/device.zig");
    const allocator = @import("../../allocator.zig").allocator;
    const dev = device.Device{ .location = .{ .cuda = (try cuda.Scope.current()).index } };
    var lhs = try dev.allocate(a.nbytes());
    defer lhs.deinit(allocator);
    var rhs = try dev.allocate(b.nbytes());
    defer rhs.deinit(allocator);
    var result = try dev.allocate(dst.nbytes());
    defer result.deinit(allocator);
    try dev.copy(lhs.buffer().?, a.layout, try device.Buffer.host(a), a.layout);
    try dev.copy(rhs.buffer().?, b.layout, try device.Buffer.host(b), b.layout);
    const ctx = try cuda.ExecutionContext.enter(dev.location.cuda);
    defer ctx.deinit();
    try runResident(&ctx, try CudaView.device(dst.layout, result.buffer().?, true), try CudaView.device(a.layout, lhs.buffer().?, false), try CudaView.device(b.layout, rhs.buffer().?, false));
    try dev.copy(try device.Buffer.host(dst), dst.layout, result.buffer().?, dst.layout);
}

test "optional CUDA rectangular GEMM matches row-major multiplication" {
    if (!available()) return error.SkipZigTest;
    defer cuda.memory.emptyCache();
    defer blas.clearIdleHandles();
    inline for (.{ f32, f64 }) |T| {
        const d: @import("../../dtype.zig").DType = if (T == f32) .float32 else .float64;
        const left = [_]T{ 1, 2, 3, 4, 5, 6 };
        const right = [_]T{ 7, 8, 9 };
        var result: [2]T = undefined;
        const lhs_layout = Layout.dense(d, &.{ 2, 3 }, null);
        const rhs_layout = Layout.dense(d, &.{ 3, 1 }, null);
        const out_layout = Layout.dense(d, &.{ 2, 1 }, null);
        const a = View{ .layout = &lhs_layout, .data = std.mem.sliceAsBytes(&left).ptr };
        const b = View{ .layout = &rhs_layout, .data = std.mem.sliceAsBytes(&right).ptr };
        const dst = View{ .layout = &out_layout, .data = std.mem.sliceAsBytes(&result).ptr, .writable = true };
        try checkGemm(dst, a, b);
        try std.testing.expectEqualSlices(T, &.{ 50, 122 }, &result);
        try checkGemm(dst, a.withLayout(&lhs_layout.slice(1, 2, -1, null)), b);
        try std.testing.expectEqualSlices(T, &.{ 122, 50 }, &result);
    }
}

test "concurrent CUDA submissions remain valid during idle handle cleanup" {
    if (!available()) return error.SkipZigTest;
    defer cuda.memory.emptyCache();
    defer blas.clearIdleHandles();
    const Worker = struct {
        failure: ?anyerror = null,

        fn run(self: *@This()) void {
            self.compute() catch |err| {
                self.failure = err;
            };
        }

        fn compute(_: *@This()) !void {
            const layout = Layout.vector(.float32, 2);
            const scalar = Layout.dense(.float32, &.{}, null);
            const values = [_]f32{ 3, 4 };
            const a = View{ .layout = &layout, .data = std.mem.sliceAsBytes(&values).ptr };
            var result: [1]f32 = undefined;
            const out = View{ .layout = &scalar, .data = std.mem.sliceAsBytes(&result).ptr, .writable = true };
            for (0..5) |_| {
                try checkGemm(out, a, a);
                try std.testing.expectEqual(25, result[0]);
            }
        }
    };
    var background: Worker = .{};
    var foreground: Worker = .{};
    {
        const thread = try std.Thread.spawn(.{}, Worker.run, .{&background});
        defer thread.join();
        try foreground.compute();
        blas.clearIdleHandles();
    }
    if (background.failure) |err| return err;
}
