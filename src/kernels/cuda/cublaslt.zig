//! Column-major cuBLASLt plans. Keep the zero-workspace heuristic and
//! immutable layouts with the leased handle, including across graph capture.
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
};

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
    result: Heuristic,

    fn layout(api: *const Api, key: Key, rows: c_int, cols: c_int, ld: c_int, trans: c_int) !Handle {
        var matrix: Handle = undefined;
        if (api.cublasLtMatrixLayoutCreate(&matrix, @backingInt(key.dtype), @intCast(if (trans == 0) rows else cols), @intCast(if (trans == 0) cols else rows), ld) != 0) return error.Unsupported;
        return matrix;
    }
    fn create(api: *const Api, handle: Handle, key: Key) !*Plan {
        const plan = try allocator.create(Plan);
        errdefer allocator.destroy(plan);
        const scale: cuda.bindings.DataType = if (key.dtype == .f64) .f64 else .f32;
        if (api.cublasLtMatmulDescCreate(&plan.desc, @backingInt(key.compute), @backingInt(scale)) != 0) return error.Unsupported;
        errdefer _ = api.cublasLtMatmulDescDestroy(plan.desc);
        if (api.cublasLtMatmulDescSetAttribute(plan.desc, 3, &key.ta, @sizeOf(c_int)) != 0 or api.cublasLtMatmulDescSetAttribute(plan.desc, 4, &key.tb, @sizeOf(c_int)) != 0) return error.Unsupported;
        plan.a = try layout(api, key, key.m, key.k, key.lda, key.ta);
        errdefer _ = api.cublasLtMatrixLayoutDestroy(plan.a);
        plan.b = try layout(api, key, key.k, key.n, key.ldb, key.tb);
        errdefer _ = api.cublasLtMatrixLayoutDestroy(plan.b);
        plan.c = try layout(api, key, key.m, key.n, key.m, 0);
        errdefer _ = api.cublasLtMatrixLayoutDestroy(plan.c);
        var pref: Handle = undefined;
        if (api.cublasLtMatmulPreferenceCreate(&pref) != 0) return error.Unsupported;
        defer _ = api.cublasLtMatmulPreferenceDestroy(pref);
        var count: c_int = 0;
        if (api.cublasLtMatmulAlgoGetHeuristic(handle, plan.desc, plan.a, plan.b, plan.c, plan.c, pref, 1, &plan.result, &count) != 0 or count != 1 or plan.result.state != 0 or plan.result.workspace != 0) return error.Unsupported;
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
    if (api.cublasLtMatmul(lease.handle.*, plan.desc, alpha, a, plan.a, b, plan.b, beta, c, plan.c, c, plan.c, &plan.result.algorithm, null, 0, lease.stream.handle) != 0) {
        keep = false;
        return error.CudaFailure;
    }
    return true;
}
