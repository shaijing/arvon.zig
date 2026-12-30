//! Pre-Ampere cuDNN rejects BF16 transforms. Keep the compatibility
//! module on the same context and lifetime as the leased cuDNN handle.
const std = @import("std");
const cuda = @import("../../runtime/cuda.zig");
const allocator = @import("../../allocator.zig").allocator;
const DType = @import("../../dtype.zig").DType;
const Error = @import("../../dispatch/kernel_api.zig").KernelError;
const Handle = *anyopaque;
const Modules = @import("object_cache.zig").Cache(void, destroy);
pub const clearHandle = Modules.clearHandle;

fn destroy(_: void, object: Handle) void {
    const module: *cuda.Module = @ptrCast(@alignCast(object));
    module.deinit();
    allocator.destroy(module);
}

const source =
    \\using bf16 = unsigned short;
    \\__device__ bf16 narrow(float x) {
    \\    unsigned u = __float_as_uint(x);
    \\    if ((u & 0x7fffffffU) > 0x7f800000U) return (u >> 16) | 0x40;
    \\    return (u + 0x7fffU + ((u >> 16) & 1)) >> 16;
    \\}
    \\__device__ bf16 narrow(double x) {
    \\    // Truncate and keep a sticky bit to avoid double rounding at ties.
    \\    float f = __double2float_rz(x);
    \\    return narrow(__uint_as_float(__float_as_uint(f) | (double(f) != x)));
    \\}
    \\__device__ float widen(bf16 x) {
    \\    if ((x & 0x7fff) > 0x7f80) x |= 0x40;
    \\    return __uint_as_float(unsigned(x) << 16);
    \\}
    \\#define CAST(name, A, B, op) \
    \\extern "C" __global__ void name(const A* src, B* dst, unsigned n) { \
    \\    unsigned i = blockIdx.x * blockDim.x + threadIdx.x; \
    \\    if (i < n) dst[i] = op(src[i]); \
    \\}
    \\CAST(from32, float, bf16, narrow)
    \\CAST(from64, double, bf16, narrow)
    \\CAST(to32, bf16, float, widen)
    \\CAST(to64, bf16, double, widen)
;

fn load(scope: cuda.Scope, owner: Handle, props: cuda.DeviceProperties) Error!*cuda.Module {
    const cache = try Modules.forHandle(owner);
    if (try cache.get({})) |object| return @ptrCast(@alignCast(object));
    var program = cuda.nvrtc.Program.init(source, "bf16.cu") catch return error.CudaUnavailable;
    defer program.deinit();
    var buf: [48]u8 = undefined;
    const arch = std.fmt.bufPrintSentinel(&buf, "--gpu-architecture=sm_{d}{d}", .{ props.major, props.minor }, 0) catch return error.CudaFailure;
    program.compile(&.{arch.ptr}) catch return error.CudaFailure;
    const image = program.cubin(allocator) catch return error.CudaFailure;
    defer allocator.free(image);
    const module = try allocator.create(cuda.Module);
    errdefer allocator.destroy(module);
    module.* = scope.loadModule(image) catch return error.CudaFailure;
    cache.insert({}, module);
    return module;
}

pub fn convert(scope: cuda.Scope, owner: Handle, props: cuda.DeviceProperties, src: [*]u8, from: DType, dst: [*]u8, to: DType, n: usize) Error!void {
    const name: [:0]const u8 = if (from == .bfloat16) switch (to) {
        .float32 => "to32",
        .float64 => "to64",
        else => return error.InvalidOperation,
    } else switch (from) {
        .float32 => "from32",
        .float64 => "from64",
        else => return error.InvalidOperation,
    };
    const module = try load(scope, owner, props);
    const kernel = module.function(name) catch return error.CudaFailure;
    const config = cuda.LaunchConfig.forElements(n) catch return error.Overflow;
    const count = std.math.cast(u32, n) orelse return error.Overflow;
    kernel.launchRaw(try scope.currentStream(), config, &.{ @ptrCast(&src), @ptrCast(&dst), &count }) catch return error.CudaFailure;
}
