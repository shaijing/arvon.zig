//! Cache column-major layouts and algorithms. Workspaces are stream-ordered
//! scratch allocations, never pointers owned by the cached plan.
const cuda = @import("../../runtime/cuda.zig");
const allocator = @import("../../allocator.zig").allocator;
const Api = cuda.bindings.CublasLt;
const Lease = @import("handles.zig").Lease(.cublaslt);
const Handle = *anyopaque;
const Error = @import("../../dispatch/kernel_api.zig").KernelError;
const Plans = @import("object_cache.zig").Cache(Key, destroy);
pub const clearHandle = Plans.clearHandle;
pub const Key = struct {
    m: c_int,
    n: c_int,
    k: c_int,
    ta: c_int,
    tb: c_int,
    lda: c_int,
    ldb: c_int,
    dtype: cuda.bindings.DataType,
    compute: cuda.bindings.Compute,
    batch: c_int = 1,
    stride_a: i64 = 0,
    stride_b: i64 = 0,
};

// Match the observed cuBLAS search budget on Ada. Allocate only the bytes
// required by the chosen algorithm, often just a few split-K counters.
const workspace_limit: u64 = 8 * 1024 * 1024 + 128 * 1024;
const max_workspace_bytes = 1; // CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES

const Heuristic = extern struct {
    algorithm: [8]u64,
    workspace: usize,
    state: c_int,
    waves: f32,
    reserved: [4]c_int,
};
const Plan = struct {
    desc: Handle,
    a: Handle,
    b: Handle,
    c: Handle,
    preferred: Heuristic,
    fallback: ?Heuristic,

    fn search(self: *const Plan, api: *const Api, handle: Handle, pref: Handle, budget: u64) ?Heuristic {
        if (api.cublasLtMatmulPreferenceSetAttribute(pref, max_workspace_bytes, &budget, @sizeOf(u64)) != 0) return null;
        var candidates: [8]Heuristic = undefined;
        var count: c_int = 0;
        if (api.cublasLtMatmulAlgoGetHeuristic(handle, self.desc, self.a, self.b, self.c, self.c, pref, candidates.len, &candidates, &count) != 0 or count <= 0 or count > candidates.len) return null;
        // The library ranks candidates by estimated execution time.
        for (candidates[0..@intCast(count)]) |candidate| {
            if (candidate.state == 0 and candidate.workspace <= budget) return candidate;
        }
        return null;
    }

    fn layout(api: *const Api, key: Key, rows: c_int, cols: c_int, ld: c_int, trans: c_int, stride: i64) !Handle {
        var matrix: Handle = undefined;
        if (api.cublasLtMatrixLayoutCreate(&matrix, @backingInt(key.dtype), @intCast(if (trans == 0) rows else cols), @intCast(if (trans == 0) cols else rows), ld) != 0) return error.Unsupported;
        errdefer _ = api.cublasLtMatrixLayoutDestroy(matrix);
        if (key.batch > 1) {
            // cuBLASLt accepts a shared input with zero batch offset.
            const set = api.cublasLtMatrixLayoutSetAttribute orelse return error.Unsupported;
            const batch_count = 5;
            const strided_batch_offset = 6;
            if (set(matrix, batch_count, &key.batch, @sizeOf(c_int)) != 0 or
                set(matrix, strided_batch_offset, &stride, @sizeOf(i64)) != 0) return error.Unsupported;
        }
        return matrix;
    }
    fn create(api: *const Api, handle: Handle, key: Key) !*Plan {
        const plan = try allocator.create(Plan);
        errdefer allocator.destroy(plan);
        const scale: cuda.bindings.DataType = if (key.dtype == .f64) .f64 else .f32;
        if (api.cublasLtMatmulDescCreate(&plan.desc, @backingInt(key.compute), @backingInt(scale)) != 0) return error.Unsupported;
        errdefer _ = api.cublasLtMatmulDescDestroy(plan.desc);
        if (api.cublasLtMatmulDescSetAttribute(plan.desc, 3, &key.ta, @sizeOf(c_int)) != 0 or api.cublasLtMatmulDescSetAttribute(plan.desc, 4, &key.tb, @sizeOf(c_int)) != 0) return error.Unsupported;
        plan.a = try layout(api, key, key.m, key.k, key.lda, key.ta, key.stride_a);
        errdefer _ = api.cublasLtMatrixLayoutDestroy(plan.a);
        plan.b = try layout(api, key, key.k, key.n, key.ldb, key.tb, key.stride_b);
        errdefer _ = api.cublasLtMatrixLayoutDestroy(plan.b);
        plan.c = try layout(api, key, key.m, key.n, key.m, 0, @as(i64, key.m) * key.n);
        errdefer _ = api.cublasLtMatrixLayoutDestroy(plan.c);
        var pref: Handle = undefined;
        if (api.cublasLtMatmulPreferenceCreate(&pref) != 0) return error.Unsupported;
        defer _ = api.cublasLtMatmulPreferenceDestroy(pref);
        plan.preferred = plan.search(api, handle, pref, workspace_limit) orelse
            plan.search(api, handle, pref, 0) orelse return error.Unsupported;
        // Graph replay cannot depend on memory returned to the allocator after
        // capture. Prepare the zero-workspace variant during eager warmup.
        plan.fallback = if (plan.preferred.workspace == 0) null else plan.search(api, handle, pref, 0);
        return plan;
    }
};
fn destroy(_: Key, raw: Handle) void {
    const plan: *Plan = @ptrCast(@alignCast(raw));
    const api = cuda.bindings.get(.cublaslt) catch unreachable;
    _ = api.cublasLtMatrixLayoutDestroy(plan.c);
    _ = api.cublasLtMatrixLayoutDestroy(plan.b);
    _ = api.cublasLtMatrixLayoutDestroy(plan.a);
    _ = api.cublasLtMatmulDescDestroy(plan.desc);
    allocator.destroy(plan);
}

/// Return false only before launching. The caller can use classic cuBLAS.
pub fn tryRun(scope: cuda.Scope, key: Key, a: [*]const u8, b: [*]const u8, c: [*]u8, alpha: *const anyopaque, beta: *const anyopaque) Error!bool {
    // The default heuristic assumes CUDA allocation alignment.
    if ((@intFromPtr(a) | @intFromPtr(b) | @intFromPtr(c)) & 255 != 0) return false;
    const api = cuda.bindings.get(.cublaslt) catch return false;
    const lease = Lease.acquire(scope, api) catch return false;
    var keep = true;
    defer lease.release(keep);
    const plans = try Plans.forHandle(@ptrCast(lease.handle));
    const raw: Handle = try plans.get(key) orelse blk: {
        const plan = Plan.create(api, lease.handle.*, key) catch return false;
        plans.insert(key, plan);
        break :blk plan;
    };
    const plan: *const Plan = @ptrCast(@alignCast(raw));
    var choice = &plan.preferred;
    var scratch: ?cuda.memory.Block = null;
    defer if (scratch) |block| block.release();
    if (choice.workspace != 0) {
        if (!cuda.isCapturing()) {
            scratch = cuda.memory.Block.allocate(scope, choice.workspace) catch |err| switch (err) {
                error.OutOfMemory => null,
                else => return err,
            };
        }
        if (scratch == null) choice = if (plan.fallback) |*fallback| fallback else return false;
    }
    const workspace = if (scratch) |block| block.ptr else null;
    if (api.cublasLtMatmul(lease.handle.*, plan.desc, alpha, a, plan.a, b, plan.b, beta, c, plan.c, c, plan.c, &choice.algorithm, workspace, choice.workspace, lease.stream.handle) != 0) {
        keep = false;
        return error.CudaFailure;
    }
    return true;
}
