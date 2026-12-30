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
cache: *Descriptors,

const Key = union(enum) {
    tensor: struct { dtype: DType, dims: [4]c_int },
    binary: struct { dtype: DType, code: c_int },
    reduction: struct { dtype: DType, op: Reduction, nan: bool },
};
const Descriptors = @import("object_cache.zig").Cache(Key, destroy);
const bf16 = @import("bf16.zig");

pub fn clearHandle(owner: Handle) void {
    bf16.clearHandle(owner);
    Descriptors.clearHandle(owner);
}

fn destroy(key: Key, object: Handle) void {
    const api = cuda.bindings.get(.cudnn) catch unreachable;
    _ = switch (key) {
        .tensor => api.cudnnDestroyTensorDescriptor(object),
        .binary => api.cudnnDestroyOpTensorDescriptor(object),
        .reduction => api.cudnnDestroyReduceTensorDescriptor(object),
    };
}

fn check(status: c_int) Error!void {
    if (status != 0) return error.CudaFailure;
}

pub fn init(scope: cuda.Scope) Error!Self {
    const api = cuda.bindings.get(.cudnn) catch return error.CudnnUnavailable;
    const lease = try Lease.acquire(scope, api);
    errdefer lease.release(false);
    return .{ .scope = scope, .api = api, .lease = lease, .cache = try Descriptors.forHandle(lease.handle) };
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
    const key = Key{ .tensor = .{ .dtype = dtype, .dims = dims } };
    if (try self.cache.get(key)) |existing| return existing;
    var desc: Handle = undefined;
    try check(self.api.cudnnCreateTensorDescriptor(&desc));
    errdefer _ = self.api.cudnnDestroyTensorDescriptor(desc);
    try check(self.api.cudnnSetTensor4dDescriptor(desc, 0, dataType(dtype), dims[0], dims[1], dims[2], dims[3]));
    self.cache.insert(key, desc);
    return desc;
}

pub fn convert(self: Self, src: Ptr, from: DType, dst: Ptr, to: DType, n: usize) Error!void {
    if (from == .bfloat16 or to == .bfloat16) {
        const props = try cuda.deviceProperties(self.scope.index);
        if (props.major < 8) return bf16.convert(self.scope, self.lease.handle, props, src, from, dst, to, n);
    }
    const a = try self.tensor(from, 1, n);
    const c = try self.tensor(to, 1, n);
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
    const rhs = if (broadcast) |b| try self.tensor4d(dtype, b.compact) else desc;
    const swapped = if (broadcast) |b| b.swapped else false;
    const code: c_int = switch (op) {
        .mul, .squares => 1,
        .add, .sub => 0,
        else => return error.InvalidOperation,
    };
    const key = Key{ .binary = .{ .dtype = dtype, .code = code } };
    const operation = try self.cache.get(key) orelse blk: {
        var object: Handle = undefined;
        try check(self.api.cudnnCreateOpTensorDescriptor(&object));
        errdefer _ = self.api.cudnnDestroyOpTensorDescriptor(object);
        try check(self.api.cudnnSetOpTensorDescriptor(object, code, dataType(dtype), 1));
        self.cache.insert(key, object);
        break :blk object;
    };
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
    return self.reduceComponents(op, dtype, rows, cols, 1, src, dst, nan);
}

/// Complex reductions keep the interleaved real and imaginary components
/// as a final, unreduced axis.
pub fn reduceComponents(self: Self, op: Reduction, dtype: DType, rows: usize, cols: usize, components: usize, src: Ptr, dst: Ptr, nan: bool) Error!void {
    if (cols == 1) return (try self.scope.currentStream()).copyAsync(dst, src, rows * components * dtype.width(), .local);
    if (rows > std.math.maxInt(c_int) / cols / components) return error.Overflow;
    const a = try self.tensor4d(dtype, .{ @intCast(rows), 1, @intCast(cols), @intCast(components) });
    const c = try self.tensor4d(dtype, .{ @intCast(rows), 1, 1, @intCast(components) });
    const key = Key{ .reduction = .{ .dtype = dtype, .op = op, .nan = nan } };
    const operation = try self.cache.get(key) orelse blk: {
        var object: Handle = undefined;
        try check(self.api.cudnnCreateReduceTensorDescriptor(&object));
        errdefer _ = self.api.cudnnDestroyReduceTensorDescriptor(object);
        try check(self.api.cudnnSetReduceTensorDescriptor(object, @backingInt(op), dataType(dtype), @intFromBool(nan), 0, 0));
        self.cache.insert(key, object);
        break :blk object;
    };
    var size: usize = 0;
    try check(self.api.cudnnGetReductionWorkspaceSize(self.lease.handle, operation, a, c, &size));
    if (size != 0 and cuda.isCapturing()) return error.InvalidOperation;
    const workspace = if (size == 0) null else try cuda.memory.Block.allocate(self.scope, size);
    defer if (workspace) |block| block.release();
    const ws: ?Handle = if (workspace) |block| block.ptr else null;
    const one: f64 = 1;
    const single: f32 = 1;
    const zero: f64 = 0;
    try check(self.api.cudnnReduceTensor(self.lease.handle, operation, null, 0, ws, size, if (dtype == .float64) &one else &single, a, src, &zero, c, dst));
}
