//! cuDNN tensor operations on dense rows. Descriptors and the handle stay
//! local to the active CUDA context, including when called from other threads.
const std = @import("std");
const cuda = @import("../../runtime/cuda.zig");
const DType = @import("../../dtype.zig").DType;
const Operator = @import("../../dispatch/primitive.zig").Operator;
const Error = @import("../../dispatch/kernel_api.zig").KernelError;
const Handle = *anyopaque;
const Ptr = [*]u8;
const Self = @This();
const Lease = @import("handles.zig").Lease(.cudnn);

scope: cuda.Scope,
api: *const cuda.bindings.Cudnn,
lease: Lease,

fn check(status: c_int) Error!void {
    if (status != 0) return error.CudaFailure;
}

pub fn init(scope: cuda.Scope) Error!Self {
    const api = cuda.bindings.get(.cudnn) catch return error.CudnnUnavailable;
    return .{ .scope = scope, .api = api, .lease = try Lease.acquire(scope, api) };
}

pub fn deinit(self: Self, completed: bool) void {
    self.lease.release(completed);
}

fn dataType(dtype: DType) c_int {
    return switch (dtype) {
        .float32 => 0,
        .float64 => 1,
        .float16 => 2,
        .bfloat16 => 9,
        else => unreachable,
    };
}

fn tensor(self: Self, dtype: DType, rows: usize, cols: usize) Error!Handle {
    if (rows > std.math.maxInt(c_int) / cols) return error.Overflow;
    return self.tensor4d(dtype, .{ @intCast(rows), 1, 1, @intCast(cols) });
}

fn tensor4d(self: Self, dtype: DType, dims: [4]c_int) Error!Handle {
    var desc: Handle = undefined;
    try check(self.api.cudnnCreateTensorDescriptor(&desc));
    errdefer _ = self.api.cudnnDestroyTensorDescriptor(desc);
    try check(self.api.cudnnSetTensor4dDescriptor(desc, 0, dataType(dtype), dims[0], dims[1], dims[2], dims[3]));
    return desc;
}

pub fn convert(self: Self, src: Ptr, from: DType, dst: Ptr, to: DType, n: usize) Error!void {
    const a = try self.tensor(from, 1, n);
    defer _ = self.api.cudnnDestroyTensorDescriptor(a);
    const c = try self.tensor(to, 1, n);
    defer _ = self.api.cudnnDestroyTensorDescriptor(c);
    // cuDNN's single-element transform also reads double coefficients
    // when widening to FP64. The bulk path uses the input precision.
    const wide = from == .float64 or (n == 1 and to == .float64);
    const one: f64 = 1;
    const single: f32 = 1;
    const zero: f64 = 0;
    try check(self.api.cudnnTransformTensor(self.lease.handle, if (wide) &one else &single, a, src, &zero, c, dst));
}

pub const Broadcast = struct {
    full: [4]c_int = @splat(1),
    compact: [4]c_int = @splat(1),
    swapped: bool,
};

pub fn binary(self: Self, op: Operator, dtype: DType, n: usize, x: Ptr, y: Ptr, dst: Ptr, broadcast: ?Broadcast) Error!void {
    const desc = if (broadcast) |b| try self.tensor4d(dtype, b.full) else try self.tensor(dtype, 1, n);
    defer _ = self.api.cudnnDestroyTensorDescriptor(desc);
    const rhs = if (broadcast) |b| try self.tensor4d(dtype, b.compact) else desc;
    defer if (broadcast != null) {
        _ = self.api.cudnnDestroyTensorDescriptor(rhs);
    };
    const swapped = if (broadcast) |b| b.swapped else false;
    var operation: Handle = undefined;
    try check(self.api.cudnnCreateOpTensorDescriptor(&operation));
    defer _ = self.api.cudnnDestroyOpTensorDescriptor(operation);
    const code: c_int = switch (op) {
        .mul, .squares => 1,
        .add, .sub => 0,
        else => return error.InvalidOperation,
    };
    try check(self.api.cudnnSetOpTensorDescriptor(operation, code, dataType(dtype), 1));
    inline for (.{ f32, f64 }) |F| {
        if ((F == f64) == (dtype == .float64)) {
            const alpha: F = if (op == .sub and swapped) -1 else 1;
            const beta: F = if (op == .sub and !swapped) -1 else 1;
            const zero: F = 0;
            try check(self.api.cudnnOpTensor(self.lease.handle, operation, &alpha, desc, x, &beta, rhs, y, &zero, desc, dst));
        }
    }
}

pub const Reduction = enum(c_int) { sum = 0, min = 2, max = 3, mean = 5 };

pub fn reduce(self: Self, op: Reduction, dtype: DType, rows: usize, cols: usize, src: Ptr, dst: Ptr, nan: bool) Error!void {
    if (cols == 1) return self.scope.copyBytes(dst, src, rows * dtype.width(), .local);
    const a = try self.tensor(dtype, rows, cols);
    defer _ = self.api.cudnnDestroyTensorDescriptor(a);
    const c = try self.tensor(dtype, rows, 1);
    defer _ = self.api.cudnnDestroyTensorDescriptor(c);
    var operation: Handle = undefined;
    try check(self.api.cudnnCreateReduceTensorDescriptor(&operation));
    defer _ = self.api.cudnnDestroyReduceTensorDescriptor(operation);
    try check(self.api.cudnnSetReduceTensorDescriptor(operation, @backingInt(op), dataType(dtype), @intFromBool(nan), 0, 0));
    var size: usize = 0;
    try check(self.api.cudnnGetReductionWorkspaceSize(self.lease.handle, operation, a, c, &size));
    const workspace = if (size == 0) null else try cuda.memory.Block.allocate(self.scope, size);
    defer if (workspace) |block| block.release();
    const ws: ?Handle = if (workspace) |block| block.ptr else null;
    const one: f64 = 1;
    const single: f32 = 1;
    const zero: f64 = 0;
    try check(self.api.cudnnReduceTensor(self.lease.handle, operation, null, 0, ws, size, if (dtype == .float64) &one else &single, a, src, &zero, c, dst));
}
