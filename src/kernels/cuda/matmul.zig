//! cuBLAS executes either a staged host request or a resident CUDA request.
//! Each path retains all resources until its final synchronization.
const std = @import("std");
const builtin = @import("builtin");
const core = @import("../../root.zig");
const View = core.TensorView;
const device = @import("../../core/device.zig");
const matrix = @import("../device_matrix.zig");
const Resident = @import("../../dispatch/kernel_api.zig").Resident;
const supported = builtin.os.tag == .linux and builtin.link_libc;
const Handle = *anyopaque;
const Status = c_int;
pub const Error = error{ CudaUnavailable, CudaFailure, InvalidOperation, IncompatibleShape, Overflow };

// cudart and cuBLAS C ABI. Device pointers are opaque to the host.
const MemcpyKind = enum(c_int) { host_to_device = 1, device_to_host = 2 };
const DataType = enum(c_int) { f32 = 0, f64 = 1, f16 = 2, bf16 = 14 };
const Compute = enum(c_int) { f32 = 68, f64 = 70 };
const Gemm = *const fn (
    Handle,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *const anyopaque,
    [*]const u8,
    DataType,
    c_int,
    i64,
    [*]const u8,
    DataType,
    c_int,
    i64,
    *const anyopaque,
    [*]u8,
    DataType,
    c_int,
    i64,
    c_int,
    Compute,
    c_int,
) callconv(.c) Status;

const Api = struct {
    runtime: std.DynLib,
    blas: std.DynLib,
    alloc: *const fn (*Handle, usize) callconv(.c) Status,
    free: *const fn (Handle) callconv(.c) Status,
    copy: *const fn (Handle, *const anyopaque, usize, MemcpyKind) callconv(.c) Status,
    memset: *const fn (Handle, c_int, usize) callconv(.c) Status,
    create: *const fn (*Handle) callconv(.c) Status,
    destroy: *const fn (Handle) callconv(.c) Status,
    gemm: Gemm,

    fn open() ?Api {
        inline for (.{ ".13", ".12", "" }) |version| {
            if (load(version)) |api| return api;
        }
        return null;
    }

    fn load(comptime version: []const u8) ?Api {
        var runtime = std.DynLib.open("libcudart.so" ++ version) catch return null;
        var loaded = false;
        defer if (!loaded) runtime.close();
        const count = runtime.lookup(*const fn (*c_int) callconv(.c) Status, "cudaGetDeviceCount") orelse return null;
        var n: c_int = 0;
        if (count(&n) != 0 or n < 1) return null;
        var blas = std.DynLib.open("libcublas.so" ++ version) catch return null;
        defer if (!loaded) blas.close();
        const api: Api = .{
            .runtime = runtime,
            .blas = blas,
            .alloc = runtime.lookup(@FieldType(Api, "alloc"), "cudaMalloc") orelse return null,
            .free = runtime.lookup(@FieldType(Api, "free"), "cudaFree") orelse return null,
            .copy = runtime.lookup(@FieldType(Api, "copy"), "cudaMemcpy") orelse return null,
            .memset = runtime.lookup(@FieldType(Api, "memset"), "cudaMemset") orelse return null,
            .create = blas.lookup(@FieldType(Api, "create"), "cublasCreate_v2") orelse return null,
            .destroy = blas.lookup(@FieldType(Api, "destroy"), "cublasDestroy_v2") orelse return null,
            .gemm = blas.lookup(Gemm, "cublasGemmStridedBatchedEx") orelse return null,
        };
        loaded = true;
        return api;
    }

    fn close(self: *Api) void {
        self.blas.close();
        self.runtime.close();
    }

    fn allocate(self: *const Api, size: usize) Error![*]u8 {
        var ptr: Handle = undefined;
        if (self.alloc(&ptr, size) != 0) return error.CudaFailure;
        return @ptrCast(ptr);
    }

    fn upload(self: *const Api, src: View, workspace: []u8) Error![*]u8 {
        const target = try self.allocate(src.nbytes());
        errdefer _ = self.free(target);
        if (src.isContiguous()) {
            if (self.copy(target, src.first(), src.nbytes(), .host_to_device) != 0) return error.CudaFailure;
        } else {
            // Pack exactly once before any batch broadcasting. This also
            // supports non-element-aligned and negative host strides.
            const bytes = workspace[0..src.nbytes()];
            const width = src.dtype.width();
            for (0..src.len()) |i| @memcpy(bytes[i * width ..][0..width], src.bytesAt(i)[0..width]);
            if (self.copy(target, bytes.ptr, bytes.len, .host_to_device) != 0) return error.CudaFailure;
        }
        return target;
    }
};

pub fn available() bool {
    if (!supported) return false;
    var api = Api.open() orelse return false;
    defer api.close();
    return true;
}

pub fn runStaged(dst: View, a: View, b: View, workspace: []u8) Error!void {
    if (!supported) return error.CudaUnavailable;
    var api = Api.open() orelse return error.CudaUnavailable;
    defer api.close();
    if (dst.len() == 0) return;
    if (a.shape[a.ndim - 1] == 0) {
        @memset(@constCast(dst.first()[0..dst.nbytes()]), 0);
        return;
    }
    const da = try api.upload(a, workspace);
    defer _ = api.free(da);
    const db = try api.upload(b, workspace);
    defer _ = api.free(db);
    const dc = try api.allocate(dst.nbytes());
    defer _ = api.free(dc);
    try launch(&api, dst, a, b, da, db, dc);
    if (api.copy(@constCast(dst.first()), dc, dst.nbytes(), .device_to_host) != 0) return error.CudaFailure;
}

pub fn runResident(dst: View, a: View, b: View, buffers: Resident) (Error || device.Error)!void {
    if (!supported) return error.CudaUnavailable;
    const dev = device.Device{ .location = buffers.dst.location };
    const scope = try dev.enter();
    defer scope.exit();
    var api = Api.open() orelse return error.CudaUnavailable;
    defer api.close();
    if (dst.len() == 0) return;
    const dc = @as([*]u8, @ptrCast(buffers.dst.handle)) + @as(usize, @intCast(dst.offset));
    if (a.shape[a.ndim - 1] == 0) {
        if (api.memset(dc, 0, dst.nbytes()) != 0) return error.CudaFailure;
        return dev.synchronize();
    }
    var left = try matrix.Input.init(a, buffers.a);
    defer left.deinit();
    var right = try matrix.Input.init(b, buffers.b.?);
    defer right.deinit();
    const da = @as([*]const u8, @ptrCast(left.buffer.handle)) + left.offset;
    const db = @as([*]const u8, @ptrCast(right.buffer.handle)) + right.offset;
    // A failed later batch can follow earlier, already enqueued launches.
    const outcome = launch(&api, dst, a, b, da, db, dc);
    try dev.synchronize();
    return outcome;
}

fn launch(api: *const Api, dst: View, a: View, b: View, da: [*]const u8, db: [*]const u8, dc: [*]u8) Error!void {
    const dtype: DataType = switch (dst.dtype) {
        .float16 => .f16,
        .bfloat16 => .bf16,
        .float32 => .f32,
        .float64 => .f64,
        else => return error.InvalidOperation,
    };
    // Both paths normalize strided inputs prior to this point. Derive
    // iteration strides from the normalized storage, not the source views.
    const plan = core.MatmulPlan.initPrepared(matrix.dense(a), matrix.dense(b), dst.dtype, dst.dims());
    const m = std.math.cast(c_int, plan.rows) orelse return error.Overflow;
    const k = std.math.cast(c_int, plan.inner) orelse return error.Overflow;
    const n = std.math.cast(c_int, plan.cols) orelse return error.Overflow;
    var handle: Handle = undefined;
    if (api.create(&handle) != 0) return error.CudaFailure;
    defer _ = api.destroy(handle);

    // Constant non-zero batch strides permit one launch. Broadcast axes
    // may repeat inputs in an irregular pattern, so reuse uploaded matrices
    // by offset for those batches instead of expanding either operand.
    const batches = plan.left.len();
    const stride_a = plan.rows * plan.inner;
    const stride_b = plan.inner * plan.cols;
    const stride_c = plan.rows * plan.cols;
    const regular = a.len() / stride_a == batches and b.len() / stride_b == batches;
    const group = if (regular) @min(batches, std.math.maxInt(c_int)) else 1;
    var i: usize = 0;
    while (i < batches) : (i += group) {
        const count: c_int = @intCast(@min(group, batches - i));
        const ai = da + @as(usize, @intCast(plan.left.position(i)));
        const bi = db + @as(usize, @intCast(plan.right.position(i)));
        const ci = dc + i * stride_c * dst.dtype.width();
        // Row-major C = A @ B is the column-major C^T = B^T @ A^T.
        // Half and BF16 use float32 coefficients and accumulation.
        switch (dtype) {
            inline else => |d| {
                const Acc = if (d == .f64) f64 else f32;
                const alpha: Acc = 1;
                const beta: Acc = 0;
                if (api.gemm(handle, 0, 0, n, m, k, &alpha, bi, d, n, @intCast(stride_b), ai, d, k, @intCast(stride_a), &beta, ci, d, n, @intCast(stride_c), count, if (d == .f64) .f64 else .f32, -1) != 0) return error.CudaFailure;
            },
        }
    }
}

test "optional CUDA rectangular GEMM matches row-major multiplication" {
    if (!available()) return error.SkipZigTest;
    inline for (.{ f32, f64 }) |T| {
        const d: @import("../../root.zig").DType = if (T == f32) .float32 else .float64;
        const left = [_]T{ 1, 2, 3, 4, 5, 6 };
        const right = [_]T{ 7, 8, 9 };
        var result: [2]T = undefined;
        var a = View.fromBytes(std.mem.sliceAsBytes(&left), d);
        var b = View.fromBytes(std.mem.sliceAsBytes(&right), d);
        var dst = View.fromBytes(std.mem.sliceAsBytes(&result), d);
        a.setContiguous(&.{ 2, 3 });
        b.setContiguous(&.{ 3, 1 });
        dst.setContiguous(&.{ 2, 1 });
        dst.writable = true;
        var scratch: [@sizeOf(T) * 6]u8 = undefined;
        try runStaged(dst, a, b, &scratch);
        try std.testing.expectEqualSlices(T, &.{ 50, 122 }, &result);
        try runStaged(dst, a.slice(1, 2, -1), b, &scratch);
        try std.testing.expectEqualSlices(T, &.{ 122, 50 }, &result);
    }
}
