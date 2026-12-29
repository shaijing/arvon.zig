//! Staged calls upload each input once. Resident calls borrow a dense
//! device operand or pack it locally before using the same cuBLAS launch.
const std = @import("std");
const Layout = @import("../../core/layout.zig").Layout;
const View = @import("../../core/view.zig").View(.cpu);
const CudaView = @import("../../core/view.zig").View(.cuda);
const matrix = @import("../device_matrix.zig");
const cuda = @import("../../runtime/cuda.zig");
const blas = @import("cublas.zig");
pub const Error = @import("../../core/resource.zig").Error;

pub fn available() bool {
    const scope = cuda.Scope.current() catch return false;
    _ = blas.get(scope) catch return false;
    return true;
}

fn upload(scope: cuda.Scope, src: View, workspace: []u8) Error![*]u8 {
    const target = try scope.allocate(src.nbytes());
    errdefer scope.free(target);
    const origin = if (src.isContiguous()) src.first() else blk: {
        // Pack in logical order before batch broadcasting. This also handles
        // negative and non-element-aligned host strides.
        if (workspace.len < src.nbytes()) return error.InvalidOperation;
        const width = src.layout.dtype.width();
        for (0..src.len()) |i| @memcpy(workspace[i * width ..][0..width], src.bytesAt(i)[0..width]);
        break :blk workspace.ptr;
    };
    try scope.copyBytes(target, origin, src.nbytes(), .upload);
    return target;
}

pub fn runStaged(dst: View, a: View, b: View, workspace: []u8) Error!void {
    const scope = try cuda.Scope.current();
    const api = try blas.get(scope);
    if (dst.len() == 0) return;
    var spill: matrix.Spill = undefined;
    const plan = matrix.normalizedPlan(dst.layout, a.layout, b.layout, &spill);
    if (plan.inner == 0) {
        @memset(@constCast(dst.first()[0..dst.nbytes()]), 0);
        return;
    }
    const da = try upload(scope, a, workspace);
    defer scope.free(da);
    const db = try upload(scope, b, workspace);
    defer scope.free(db);
    const dc = try scope.allocate(dst.nbytes());
    defer scope.free(dc);
    try launch(scope, api, &plan, da, db, dc);
    try scope.copyBytes(@constCast(dst.first()), dc, dst.nbytes(), .download);
}

pub fn runResident(dst: CudaView, a: CudaView, b: CudaView) Error!void {
    const scope = try cuda.Scope.enter(dst.data.location.cuda);
    defer scope.exit();
    const api = try blas.get(scope);
    if (dst.len() == 0) return;
    const dc = @as([*]u8, @ptrCast(dst.data.handle)) + @as(usize, @intCast(dst.layout.offset));
    const dims = a.dims();
    if (dims[dims.len - 1] == 0) {
        try scope.zero(dc, dst.nbytes());
        return scope.synchronizeDefault();
    }
    var spill: matrix.Spill = undefined;
    var inputs = try matrix.Operands.init(.cuda, dst, a, b, &spill);
    defer inputs.deinit();
    const da = @as([*]const u8, @ptrCast(inputs.left.buffer.handle)) + inputs.left.offset;
    const db = @as([*]const u8, @ptrCast(inputs.right.buffer.handle)) + inputs.right.offset;
    try launch(scope, api, &inputs.plan, da, db, dc);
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
        var scratch: [@sizeOf(T) * 6]u8 = undefined;
        try runStaged(dst, a, b, &scratch);
        try std.testing.expectEqualSlices(T, &.{ 50, 122 }, &result);
        try runStaged(dst, a.withLayout(&lhs_layout.slice(1, 2, -1, null)), b, &scratch);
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
                try runStaged(out, a, a, &.{});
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
