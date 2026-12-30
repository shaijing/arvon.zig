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

// A contiguous run of rows sharing a right operand is a single larger
// matrix. Outside that run, group the largest suffix with affine offsets
// in both operands. Only irregular outer axes need separate submissions.
const Batch = struct {
    fold: usize = 1,
    group: usize = 1,
    stride_a: i64 = 0,
    stride_b: i64 = 0,

    fn init(plan: *const matrix.Plan, transpose: c_int, ld: c_int) Batch {
        const dims = plan.left.dims();
        const left = plan.left.steps();
        const right = plan.right.steps();
        const width: isize = @intCast(plan.dtype.width());
        var batch = Batch{};
        var i = dims.len;
        while (i > 0) {
            i -= 1;
            const size: usize = @intCast(dims[i]);
            if (size == 1) continue;
            // Operand.prepare guarantees element-aligned batch strides.
            const x = @divExact(left[i], width);
            const y = @divExact(right[i], width);
            if (x < 0 or y < 0) break;
            const rows = plan.rows * batch.fold;
            if (batch.group == 1 and y == 0 and transpose == 0 and
                @as(i128, ld) * rows == x and
                size <= std.math.maxInt(c_int) / rows)
            {
                batch.fold *= size;
                continue;
            }
            if (batch.group == 1) {
                batch.stride_a = x;
                batch.stride_b = y;
            } else if (x != @as(i128, batch.stride_a) * batch.group or
                y != @as(i128, batch.stride_b) * batch.group) break;
            batch.group *= size;
        }
        return batch;
    }
};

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
    const batch = Batch.init(plan, a.transpose, a.ld);
    const m = std.math.cast(c_int, plan.rows * batch.fold) orelse return error.Overflow;
    const k = std.math.cast(c_int, plan.inner) orelse return error.Overflow;
    const n = std.math.cast(c_int, plan.cols) orelse return error.Overflow;
    const batches = plan.left.len() / batch.fold;
    const stride_c = plan.rows * batch.fold * plan.cols;
    const shared = batch.stride_a == 0 or batch.stride_b == 0;
    const compute: cuda.bindings.Compute = switch (dtype) {
        .f64 => .f64,
        .f32 => switch (cuda.precision) {
            .highest => .f32,
            .high => .fast_tf32,
            .medium => .fast_bf16,
        },
        else => .f32,
    };
    // Row-major C = A @ B is the column-major C^T = B^T @ A^T.
    // Half and BF16 use float32 coefficients and accumulation.
    const single: f32 = 1;
    const one: f64 = 1;
    const alpha: *const anyopaque = if (dtype == .f64) &one else &single;
    const zero: f64 = 0;
    const beta = &zero;

    // Only stage pointers when no inner axes can be grouped. Prefer a
    // handful of direct calls for short batches and during graph capture.
    const irregular = batch.group == 1 and batches >= 8 and batches <= blas.PointerTable.limit;
    if (irregular and !cuda.isCapturing()) {
        if (api.cublasGemmBatchedEx) |gemm| {
            const size = @sizeOf(usize) * batches;
            const alloc = @import("../../allocator.zig").allocator;
            const ptrs = try alloc.alloc(usize, 3 * batches);
            defer alloc.free(ptrs);
            for (0..batches) |i| {
                ptrs[i] = @intFromPtr(b.ptr) + @as(usize, @intCast(plan.right.position(i * batch.fold)));
                ptrs[batches + i] = @intFromPtr(a.ptr) + @as(usize, @intCast(plan.left.position(i * batch.fold)));
                ptrs[2 * batches + i] = @intFromPtr(dc) + i * stride_c * plan.dtype.width();
            }
            if (try blas.PointerTable.acquire(scope, lease, std.mem.sliceAsBytes(ptrs))) |table| {
                const block = try cuda.memory.Block.allocate(scope, size * 3);
                defer block.release();
                const ptr = block.ptr;
                try lease.stream.copyAsync(ptr, table.host.bytes.ptr, size * 3, .upload);
                try table.done.record(lease.stream);
                switch (gemm(lease.handle, b.transpose, a.transpose, n, m, k, alpha, ptr, dtype, b.ld, ptr + size, dtype, a.ld, beta, ptr + 2 * size, dtype, n, @intCast(batches), compute, -1)) {
                    0 => return,
                    8, 15 => {}, // ARCH_MISMATCH or NOT_SUPPORTED, use classic GEMM.
                    else => return error.CudaFailure,
                }
            }
        }
    }
    var i: usize = 0;
    while (i < batches) {
        // Never cross a group boundary, even if the cuBLAS batch count
        // limit splits the group or an unaligned input needs a fallback.
        const remaining = batch.group - i % batch.group;
        var count: c_int = @intCast(@min(remaining, std.math.maxInt(c_int)));
        const ai = a.ptr + @as(usize, @intCast(plan.left.position(i * batch.fold)));
        const bi = b.ptr + @as(usize, @intCast(plan.right.position(i * batch.fold)));
        const ci = dc + i * stride_c * plan.dtype.width();
        if (batches == 1 or (shared and count > 1)) {
            if (try @import("cublaslt.zig").tryRun(scope, .{
                .m = n,
                .n = m,
                .k = k,
                .ta = b.transpose,
                .tb = a.transpose,
                .lda = b.ld,
                .ldb = a.ld,
                .dtype = dtype,
                .compute = compute,
                .batch = count,
                .stride_a = batch.stride_b,
                .stride_b = batch.stride_a,
            }, bi, ai, ci, alpha, beta)) {
                i += @intCast(count);
                continue;
            }
            // Classic strided GEMM requires nonzero input strides.
            count = 1;
        }
        const stride_b = if (count == 1) @as(i64, k) * n else batch.stride_b;
        const stride_a = if (count == 1) @as(i64, m) * k else batch.stride_a;
        if (api.cublasGemmStridedBatchedEx(lease.handle, b.transpose, a.transpose, n, m, k, alpha, bi, dtype, b.ld, stride_b, ai, dtype, a.ld, stride_a, beta, ci, dtype, n, @intCast(stride_c), count, compute, -1) != 0) return error.CudaFailure;
        i += @intCast(count);
    }
}

test "shared weights fold consecutive left rows before grouping outer batches" {
    const a = Layout.dense(.float32, &.{ 4, 6, 8, 5 }, null);
    const shared = Layout.dense(.float32, &.{ 5, 7 }, null);
    const full = try matrix.Plan.init(a, shared, null);
    try std.testing.expectEqual(24, Batch.init(&full, 0, 5).fold);

    const b = Layout.dense(.float32, &.{ 4, 1, 5, 7 }, null);
    const partial = try matrix.Plan.init(a, b, null);
    const folded = Batch.init(&partial, 0, 5);
    try std.testing.expectEqual(6, folded.fold);
    try std.testing.expectEqual(4, folded.group);
    try std.testing.expectEqual(240, folded.stride_a);
    try std.testing.expectEqual(35, folded.stride_b);

    const transposed = Batch.init(&partial, 1, 8);
    try std.testing.expectEqual(1, transposed.fold);
    try std.testing.expectEqual(6, transposed.group);
    try std.testing.expectEqual(0, transposed.stride_b);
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
