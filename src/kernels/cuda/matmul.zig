//! cuBLAS consumes CUDA views, packing non-contiguous inputs on the GPU.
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

pub fn runResident(dst: CudaView, a: CudaView, b: CudaView) Error!void {
    const scope = try cuda.Scope.enter(dst.data.location.cuda);
    defer scope.exit();
    const api = try blas.get(scope);
    if (dst.len() == 0) return;
    var scratch = tensor.Scratch{ .scope = scope };
    defer scratch.deinit();
    errdefer scope.synchronizeDefault() catch {};
    const dtype = dst.layout.dtype;
    const dc = tensor.address(dst);
    if (a.dims()[a.dims().len - 1] == 0) {
        try scope.zero(dc, dst.nbytes());
        try scope.synchronizeDefault();
    } else {
        const da = try scratch.input(a, a.layout, dtype);
        const db = try scratch.input(b, b.layout, dtype);
        // Batch strides refer to the packed, promoted operands.
        var spill: matrix.Spill = undefined;
        const left = Layout.dense(dtype, a.dims(), &spill.left);
        const right = Layout.dense(dtype, b.dims(), &spill.right);
        const plan = matrix.Plan.initPrepared(left, right, dtype, dst.dims(), &spill.plan);
        try launch(scope, api, &plan, da, db, dc);
        scratch.completed = true;
    }
}

fn launch(scope: cuda.Scope, api: *const blas.Api, plan: *const matrix.Plan, da: [*]const u8, db: [*]const u8, dc: [*]u8) Error!void {
    const lease = try blas.Lease.acquire(scope, api);
    var completed = false;
    defer lease.release(completed);
    // A later batch can fail after earlier launches have been submitted.
    const outcome = submit(api, lease, plan, da, db, dc);
    try lease.synchronize(scope);
    try outcome;
    completed = true;
}

fn submit(api: *const blas.Api, lease: blas.Lease, plan: *const matrix.Plan, da: [*]const u8, db: [*]const u8, dc: [*]u8) Error!void {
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
    const stride_a = plan.rows * plan.inner;
    const stride_b = plan.inner * plan.cols;
    const stride_c = plan.rows * plan.cols;
    const regular = !plan.left.hasBroadcastAxis() and !plan.right.hasBroadcastAxis();
    const group = if (regular) @min(batches, std.math.maxInt(c_int)) else 1;
    var i: usize = 0;
    while (i < batches) : (i += group) {
        const count: c_int = @intCast(@min(group, batches - i));
        const ai = da + @as(usize, @intCast(plan.left.position(i)));
        const bi = db + @as(usize, @intCast(plan.right.position(i)));
        const ci = dc + i * stride_c * plan.dtype.width();
        // Row-major C = A @ B is the column-major C^T = B^T @ A^T.
        // Half and BF16 use float32 coefficients and accumulation.
        switch (dtype) {
            inline else => |d| {
                const Acc = if (d == .f64) f64 else f32;
                const alpha: Acc = 1;
                const beta: Acc = 0;
                if (api.cublasGemmStridedBatchedEx(lease.handle, 0, 0, n, m, k, &alpha, bi, d, n, @intCast(stride_b), ai, d, k, @intCast(stride_a), &beta, ci, d, n, @intCast(stride_c), count, if (d == .f64) .f64 else .f32, -1) != 0) return error.CudaFailure;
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
    try runResident(try CudaView.device(dst.layout, result.buffer().?, true), try CudaView.device(a.layout, lhs.buffer().?, false), try CudaView.device(b.layout, rhs.buffer().?, false));
    try dev.copy(try device.Buffer.host(dst), dst.layout, result.buffer().?, dst.layout);
}

test "optional CUDA rectangular GEMM matches row-major multiplication" {
    if (!available()) return error.SkipZigTest;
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
