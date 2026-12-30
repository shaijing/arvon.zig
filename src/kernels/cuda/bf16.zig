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

const source = @embedFile("bf16.cu");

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
