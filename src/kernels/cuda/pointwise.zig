//! cuTENSOR permutation/broadcast plans and NPP signal operations.
const std = @import("std");
const cuda = @import("../../runtime/cuda.zig");
const Layout = @import("../../core/layout.zig").Layout;
const Shape = @import("../../core/shape.zig").Shape;
const DType = @import("../../dtype.zig").DType;
const Operator = @import("../../dispatch/primitive.zig").Operator;
const Error = @import("../../dispatch/kernel_api.zig").KernelError;
const Handle = *anyopaque;
const Ptr = [*]u8;
const Api = cuda.bindings.Cutensor;

pub fn check(status: c_int) Error!void {
    if (status != 0) return error.CudaFailure;
}

pub const Unary = enum(c_int) { sqrt = 2, exp = 22, log = 23, neg = 25, floor = 38 };
pub const Lease = @import("handles.zig").Lease(.cutensor);

const Key = union(enum) {
    unary: struct { op: Unary, dtype: DType, n: usize },
    broadcast: Broadcast,
};
const Plans = @import("object_cache.zig").Cache(Key, destroy);
pub const clearHandle = Plans.clearHandle;

fn destroy(_: Key, plan: Handle) void {
    const api = cuda.bindings.get(.cutensor) catch unreachable;
    _ = api.cutensorDestroyPlan(plan);
}

fn makePlan(api: *const Api, handle: Handle, operation: Handle) Error!Handle {
    var pref: Handle = undefined;
    try check(api.cutensorCreatePlanPreference(handle, &pref, -1, 0));
    defer _ = api.cutensorDestroyPlanPreference(pref);
    var plan: Handle = undefined;
    try check(api.cutensorCreatePlan(handle, &plan, operation, pref, 0));
    return plan;
}

fn computeType(api: *const Api, dtype: DType) Error!Handle {
    return (if (dtype == .float64) api.CUTENSOR_COMPUTE_DESC_64F.* else api.CUTENSOR_COMPUTE_DESC_32F.*) orelse error.CudaFailure;
}

pub fn unary(scope: cuda.Scope, lease: *?Lease, op: Unary, dtype: DType, n: usize, src: Ptr, dst: Ptr) Error!void {
    const api = cuda.bindings.get(.cutensor) catch return error.CutensorUnavailable;
    if (lease.* == null) lease.* = try Lease.acquire(scope, api);
    const handle = lease.*.?.handle;
    const cache = try Plans.forHandle(handle);
    const key = Key{ .unary = .{ .op = op, .dtype = dtype, .n = n } };
    const wide = dtype == .float64;
    const plan = try cache.get(key) orelse blk: {
        var desc: Handle = undefined;
        const extent = [_]i64{@intCast(n)};
        const mode = [_]i32{0};
        try check(api.cutensorCreateTensorDescriptor(handle, &desc, 1, &extent, null, @intFromBool(wide), @intCast(dtype.width())));
        defer _ = api.cutensorDestroyTensorDescriptor(desc);
        var operation: Handle = undefined;
        try check(api.cutensorCreatePermutation(handle, &operation, desc, &mode, @backingInt(op), desc, &mode, try computeType(api, dtype)));
        defer _ = api.cutensorDestroyOperationDescriptor(operation);
        const result = try makePlan(api, handle, operation);
        cache.insert(key, result);
        break :blk result;
    };
    const one: f64 = 1;
    const single: f32 = 1;
    try check(api.cutensorPermute(handle, plan, if (wide) &one else &single, src, dst, (try scope.currentStream()).handle));
}

// cuTENSOR assigns a mode to each output axis. Omitting the mode from
// either input repeats its values without allocating the expanded shape.
pub const Broadcast = struct {
    dtype: DType,
    multiply: bool,
    rank: usize = 0,
    extents: [Shape.max_rank]i64 = @splat(0),
    mask: [2]u32 = .{ 0, 0 },

    pub fn init(op: Operator, dtype: DType, a: *const Layout, b: *const Layout) Broadcast {
        var spec = Broadcast{ .dtype = dtype, .multiply = op == .mul };
        for (0..a.dims().len) |i| {
            const axis = a.dims().len - 1 - i;
            const dim = a.dims()[axis];
            if (dim == 1) continue;
            spec.extents[spec.rank] = dim;
            inline for (.{ a, b }, 0..) |l, j| {
                if (l.steps()[axis] != 0) spec.mask[j] |= @as(u32, 1) << @intCast(spec.rank);
            }
            spec.rank += 1;
        }
        return spec;
    }

    fn descriptor(self: *const Broadcast, api: *const Api, handle: Handle, modes: *[Shape.max_rank]i32, mask: u32) Error!Handle {
        var extents: [Shape.max_rank]i64 = undefined;
        var n: u32 = 0;
        for (self.extents[0..self.rank], 0..) |dim, i| {
            if ((mask & (@as(u32, 1) << @intCast(i))) == 0) continue;
            modes[n] = @intCast(i);
            extents[n] = dim;
            n += 1;
        }
        var desc: Handle = undefined;
        try check(api.cutensorCreateTensorDescriptor(handle, &desc, n, &extents, null, @intFromBool(self.dtype == .float64), @intCast(self.dtype.width())));
        return desc;
    }
};

pub fn supportsBroadcast() bool {
    const api = cuda.bindings.get(.cutensor) catch return false;
    return api.cutensorCreateElementwiseTrinary != null and api.cutensorElementwiseTrinaryExecute != null;
}

pub fn broadcast(scope: cuda.Scope, lease: *?Lease, spec: Broadcast, subtract: bool, x: Ptr, y: Ptr, dst: Ptr) Error!void {
    const api = cuda.bindings.get(.cutensor) catch return error.CutensorUnavailable;
    if (lease.* == null) lease.* = try Lease.acquire(scope, api);
    const handle = lease.*.?.handle;
    const cache = try Plans.forHandle(handle);
    const key = Key{ .broadcast = spec };
    const plan = try cache.get(key) orelse blk: {
        var modes: [3][Shape.max_rank]i32 = undefined;
        const a = try spec.descriptor(api, handle, &modes[0], spec.mask[0]);
        defer _ = api.cutensorDestroyTensorDescriptor(a);
        const b = try spec.descriptor(api, handle, &modes[1], spec.mask[1]);
        defer _ = api.cutensorDestroyTensorDescriptor(b);
        const c = try spec.descriptor(api, handle, &modes[2], std.math.maxInt(u32));
        defer _ = api.cutensorDestroyTensorDescriptor(c);
        var operation: Handle = undefined;
        // D = (A op B) - C. C aliases D and starts at +0 so -0 products survive.
        try check(api.cutensorCreateElementwiseTrinary.?(handle, &operation, a, &modes[0], 1, b, &modes[1], 1, c, &modes[2], 1, c, &modes[2], if (spec.multiply) 5 else 3, 3, try computeType(api, spec.dtype)));
        defer _ = api.cutensorDestroyOperationDescriptor(operation);
        const result = try makePlan(api, handle, operation);
        cache.insert(key, result);
        break :blk result;
    };
    const stream = try scope.currentStream();
    // Initialize the additive identity without allocating an extra tensor.
    var bytes = spec.dtype.width();
    for (spec.extents[0..spec.rank]) |dim| bytes *= @intCast(dim);
    try stream.zeroAsync(dst, bytes);
    inline for (.{ f32, f64 }) |F| {
        if ((F == f64) == (spec.dtype == .float64)) {
            const one: F = 1;
            const beta: F = if (subtract) -1 else 1;
            const minus_one: F = -1;
            try check(api.cutensorElementwiseTrinaryExecute.?(handle, plan, &one, x, &beta, y, &minus_one, dst, dst, stream.handle));
        }
    }
}

pub fn context(scope: cuda.Scope) Error!cuda.bindings.NppContext {
    // NPP's global context can keep the first device after cudaSetDevice.
    const props = try cuda.deviceProperties(scope.index);
    const stream = try scope.currentStream();
    return .{
        .device = @intCast(scope.index),
        .threads_per_block = props.threads_per_block,
        .shared_per_block = props.shared_per_block,
        .multiprocessors = props.multiprocessors,
        .threads_per_sm = props.threads_per_sm,
        .major = props.major,
        .minor = props.minor,
        .stream = stream.handle,
        .flags = stream.flags,
        .reserved = 0,
    };
}

pub fn absolute(scope: cuda.Scope, dtype: DType, n: usize, x: Ptr, dst: Ptr) Error!void {
    const api = cuda.bindings.get(.npps) catch return error.NppUnavailable;
    const abs = if (dtype == .float64) api.nppsAbs_64f_Ctx else api.nppsAbs_32f_Ctx;
    const ctx = try context(scope);
    try check(abs(x, dst, n, ctx));
    // NPP preserves -0. Adding positive zero gives Python abs semantics.
    try check(if (dtype == .float64) api.nppsAddC_64f_I_Ctx(0, dst, n, ctx) else api.nppsAddC_32f_I_Ctx(0, dst, n, ctx));
}

pub fn divide(scope: cuda.Scope, dtype: DType, n: usize, x: Ptr, y: Ptr, dst: Ptr) Error!void {
    const api = cuda.bindings.get(.npps) catch return error.NppUnavailable;
    const ctx = try context(scope);
    // NPP divides its second operand by its first.
    const div = if (dtype == .float64) api.nppsDiv_64f_Ctx else api.nppsDiv_32f_Ctx;
    try check(div(y, x, dst, n, ctx));
}

fn scalarOp(comptime F: type, api: *const cuda.bindings.Npps, op: Operator, index: usize) ?*const fn (*const anyopaque, F, Handle, usize, cuda.bindings.NppContext) callconv(.c) c_int {
    const suffix = if (F == f64) "_64f_Ctx" else "_32f_Ctx";
    return switch (op) {
        .add => @field(api, "nppsAddC" ++ suffix),
        .mul => @field(api, "nppsMulC" ++ suffix),
        .sub => if (index == 0) @field(api, "nppsSubCRev" ++ suffix) else @field(api, "nppsSubC" ++ suffix),
        .div, .floor_div => if (index == 1) @field(api, "nppsDivC" ++ suffix) else null,
        else => null,
    };
}

pub fn directScalar(comptime op: Operator, dtype: DType, index: usize) bool {
    if (!dtype.isFloat()) switch (dtype) {
        .int8, .uint8, .int16, .int32 => if (op != .add and op != .sub and op != .mul) return false,
        else => return false,
    };
    const api = cuda.bindings.get(.npps) catch return false;
    return if (dtype == .float64 or dtype == .int32) scalarOp(f64, api, op, index) != null else scalarOp(f32, api, op, index) != null;
}

const View = @import("../../core/view.zig").View;

pub fn weakValue(comptime T: type, host: View(.cuda)) Error!T {
    std.debug.assert(host.data.location == .cpu);
    const scalar_view = View(.cpu){ .layout = host.layout, .data = @ptrCast(host.data.handle) };
    return scalar_view.readAs(T, 0);
}

pub fn scalar(scope: cuda.Scope, comptime op: Operator, index: usize, dtype: DType, n: usize, x: Ptr, host: View(.cuda), dst: Ptr) Error!void {
    const api = cuda.bindings.get(.npps) catch return error.NppUnavailable;
    inline for (.{ f32, f64 }) |F| {
        if (@sizeOf(F) == dtype.width()) {
            const f = scalarOp(F, api, op, index) orelse return error.NppUnavailable;
            return check(f(x, try weakValue(F, host), dst, n, try context(scope)));
        }
    }
    unreachable;
}
