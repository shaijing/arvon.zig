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

scope: cuda.Scope,
api: *const cuda.bindings.Cudnn,
handle: Handle,

fn check(status: c_int) Error!void {
    if (status != 0) return error.CudaFailure;
}

pub fn init(scope: cuda.Scope) Error!Self {
    const api = cuda.bindings.get(.cudnn) catch return error.CudnnUnavailable;
    var handle: Handle = undefined;
    try check(api.cudnnCreate(&handle));
    return .{ .scope = scope, .api = api, .handle = handle };
}

pub fn deinit(self: Self) void {
    _ = self.api.cudnnDestroy(self.handle);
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
    var desc: Handle = undefined;
    try check(self.api.cudnnCreateTensorDescriptor(&desc));
    errdefer _ = self.api.cudnnDestroyTensorDescriptor(desc);
    try check(self.api.cudnnSetTensor4dDescriptor(desc, 0, dataType(dtype), @intCast(rows), 1, 1, @intCast(cols)));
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
    try check(self.api.cudnnTransformTensor(self.handle, if (wide) &one else &single, a, src, &zero, c, dst));
}

pub fn binary(self: Self, op: Operator, dtype: DType, n: usize, x: Ptr, y: Ptr, dst: Ptr) Error!void {
    const desc = try self.tensor(dtype, 1, n);
    defer _ = self.api.cudnnDestroyTensorDescriptor(desc);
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
            const one: F = 1;
            const sign: F = if (op == .sub) -1 else 1;
            const zero: F = 0;
            try check(self.api.cudnnOpTensor(self.handle, operation, &one, desc, x, &sign, desc, y, &zero, desc, dst));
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
    try check(self.api.cudnnGetReductionWorkspaceSize(self.handle, operation, a, c, &size));
    const ws: ?Handle = if (size == 0) null else try self.scope.allocate(size);
    defer if (ws) |ptr| self.scope.free(ptr);
    const one: f64 = 1;
    const single: f32 = 1;
    const zero: f64 = 0;
    try check(self.api.cudnnReduceTensor(self.handle, operation, null, 0, ws, size, if (dtype == .float64) &one else &single, a, src, &zero, c, dst));
}
