//! cuTENSOR unary operators and NPP signal division on the default stream.
const cuda = @import("../../runtime/cuda.zig");
const DType = @import("../../dtype.zig").DType;
const Error = @import("../../dispatch/kernel_api.zig").KernelError;
const Handle = *anyopaque;
const Ptr = [*]u8;

fn check(status: c_int) Error!void {
    if (status != 0) return error.CudaFailure;
}

pub const Unary = enum(c_int) { sqrt = 2, exp = 22, log = 23, neg = 25, floor = 38 };

pub const Lease = @import("handles.zig").Lease(.cutensor);

pub fn unary(scope: cuda.Scope, lease: *?Lease, op: Unary, dtype: DType, n: usize, src: Ptr, dst: Ptr) Error!void {
    const api = cuda.bindings.get(.cutensor) catch return error.CutensorUnavailable;
    if (lease.* == null) lease.* = try Lease.acquire(scope, api);
    const handle = lease.*.?.handle;
    var desc: Handle = undefined;
    const extent = [_]i64{@intCast(n)};
    const mode = [_]i32{0};
    const wide = dtype == .float64;
    const compute = (if (wide) api.CUTENSOR_COMPUTE_DESC_64F.* else api.CUTENSOR_COMPUTE_DESC_32F.*) orelse return error.CudaFailure;
    try check(api.cutensorCreateTensorDescriptor(handle, &desc, 1, &extent, null, @intFromBool(wide), @intCast(dtype.width())));
    defer _ = api.cutensorDestroyTensorDescriptor(desc);
    var operation: Handle = undefined;
    try check(api.cutensorCreatePermutation(handle, &operation, desc, &mode, @backingInt(op), desc, &mode, compute));
    defer _ = api.cutensorDestroyOperationDescriptor(operation);
    var pref: Handle = undefined;
    try check(api.cutensorCreatePlanPreference(handle, &pref, -1, 0));
    defer _ = api.cutensorDestroyPlanPreference(pref);
    var plan: Handle = undefined;
    try check(api.cutensorCreatePlan(handle, &plan, operation, pref, 0));
    defer _ = api.cutensorDestroyPlan(plan);
    const one: f64 = 1;
    const single: f32 = 1;
    try check(api.cutensorPermute(handle, plan, if (wide) &one else &single, src, dst, null));
}

fn context(scope: cuda.Scope, api: *const cuda.bindings.Npps) Error!cuda.bindings.NppContext {
    var ctx: cuda.bindings.NppContext = undefined;
    try check(api.nppGetStreamContext(&ctx));
    if (ctx.device != scope.index) return error.DeviceMismatch;
    ctx.stream = null;
    ctx.flags = 0;
    ctx.reserved = 0;
    return ctx;
}

pub fn absolute(scope: cuda.Scope, dtype: DType, n: usize, x: Ptr, dst: Ptr) Error!void {
    const api = cuda.bindings.get(.npps) catch return error.NppUnavailable;
    const abs = if (dtype == .float64) api.nppsAbs_64f_Ctx else api.nppsAbs_32f_Ctx;
    const ctx = try context(scope, api);
    try check(abs(x, dst, n, ctx));
    // NPP preserves -0. Adding positive zero gives Python abs semantics.
    try check(if (dtype == .float64) api.nppsAddC_64f_I_Ctx(0, dst, n, ctx) else api.nppsAddC_32f_I_Ctx(0, dst, n, ctx));
}

pub fn divide(scope: cuda.Scope, dtype: DType, n: usize, x: Ptr, y: Ptr, dst: Ptr) Error!void {
    const api = cuda.bindings.get(.npps) catch return error.NppUnavailable;
    const ctx = try context(scope, api);
    // NPP divides its second operand by its first.
    const div = if (dtype == .float64) api.nppsDiv_64f_Ctx else api.nppsDiv_32f_Ctx;
    try check(div(y, x, dst, n, ctx));
}
