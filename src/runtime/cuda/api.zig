//! Dynamically resolved ABI. Streams and module loading are independent
//! capabilities so missing symbols never disable basic device storage.
const std = @import("std");
const builtin = @import("builtin");

pub const Error = @import("../../core/resource.zig").Error;
pub const Handle = *anyopaque;
pub const Status = c_int;
pub const Copy = enum(c_int) { upload = 1, download = 2, local = 3 };

pub fn check(status: Status) Error!void {
    return switch (status) {
        0 => {},
        2 => error.OutOfMemory,
        else => error.CudaFailure,
    };
}

pub fn ready(status: Status) Error!bool {
    if (status == 600) return false; // cudaErrorNotReady
    try check(status);
    return true;
}

/// Field names match exported symbols. Optional entries are versioned
/// capabilities and don't invalidate the rest of a table.
fn symbols(comptime T: type, lib: *std.DynLib) ?T {
    var table: T = undefined;
    inline for (@typeInfo(T).@"struct".field_names) |name| {
        const F = @FieldType(T, name);
        @field(table, name) = switch (@typeInfo(F)) {
            .optional => |o| lib.lookup(o.child, name),
            else => lib.lookup(F, name) orelse return null,
        };
    }
    return table;
}

const Runtime = struct {
    cudaGetDeviceCount: *const fn (*c_int) callconv(.c) Status,
    cudaGetDevice: *const fn (*c_int) callconv(.c) Status,
    cudaSetDevice: *const fn (c_int) callconv(.c) Status,
    cudaMalloc: *const fn (*Handle, usize) callconv(.c) Status,
    cudaFree: *const fn (?Handle) callconv(.c) Status,
    cudaMemcpy: *const fn (Handle, *const anyopaque, usize, Copy) callconv(.c) Status,
    cudaMemcpy2D: *const fn (Handle, usize, *const anyopaque, usize, usize, usize, Copy) callconv(.c) Status,
    cudaMemset: *const fn (Handle, c_int, usize) callconv(.c) Status,
    cudaDeviceSynchronize: *const fn () callconv(.c) Status,
};

pub const Async = struct {
    cudaMallocHost: *const fn (*Handle, usize) callconv(.c) Status,
    cudaFreeHost: *const fn (Handle) callconv(.c) Status,
    cudaStreamCreateWithPriority: *const fn (*Handle, c_uint, c_int) callconv(.c) Status,
    cudaStreamGetPriority: *const fn (?Handle, *c_int) callconv(.c) Status,
    cudaStreamSynchronize: *const fn (?Handle) callconv(.c) Status,
    cudaStreamQuery: *const fn (?Handle) callconv(.c) Status,
    cudaStreamDestroy: *const fn (Handle) callconv(.c) Status,
    cudaStreamWaitEvent: *const fn (?Handle, Handle, c_uint) callconv(.c) Status,
    cudaEventCreateWithFlags: *const fn (*Handle, c_uint) callconv(.c) Status,
    cudaEventRecord: *const fn (Handle, ?Handle) callconv(.c) Status,
    cudaEventQuery: *const fn (Handle) callconv(.c) Status,
    cudaEventSynchronize: *const fn (Handle) callconv(.c) Status,
    cudaEventElapsedTime: *const fn (*f32, Handle, Handle) callconv(.c) Status,
    cudaEventDestroy: *const fn (Handle) callconv(.c) Status,
    cudaMemcpyAsync: *const fn (Handle, *const anyopaque, usize, Copy, ?Handle) callconv(.c) Status,
    cudaMemcpy2DAsync: *const fn (Handle, usize, *const anyopaque, usize, usize, usize, Copy, ?Handle) callconv(.c) Status,
    cudaMemsetAsync: *const fn (Handle, c_int, usize, ?Handle) callconv(.c) Status,
};

const Contexts = struct {
    cuCtxGetId: ?*const fn (?Handle, *u64) callconv(.c) Status,
    cuDevicePrimaryCtxRetain: *const fn (*Handle, c_int) callconv(.c) Status,
    cuDevicePrimaryCtxRelease_v2: *const fn (c_int) callconv(.c) Status,
    cuCtxPushCurrent_v2: *const fn (Handle) callconv(.c) Status,
    cuCtxPopCurrent_v2: *const fn (*?Handle) callconv(.c) Status,
    cuCtxGetCurrent: *const fn (*?Handle) callconv(.c) Status,
    cuCtxSetCurrent: *const fn (?Handle) callconv(.c) Status,
    cuStreamGetCtx: ?*const fn (Handle, *Handle) callconv(.c) Status,
};

pub const Modules = struct {
    cuModuleLoad: *const fn (*Handle, [*:0]const u8) callconv(.c) Status,
    cuModuleLoadData: *const fn (*Handle, *const anyopaque) callconv(.c) Status,
    cuModuleUnload: *const fn (Handle) callconv(.c) Status,
    cuModuleGetFunction: *const fn (*Handle, Handle, [*:0]const u8) callconv(.c) Status,
    cuModuleGetGlobal_v2: *const fn (*u64, *usize, Handle, [*:0]const u8) callconv(.c) Status,
    cuFuncGetAttribute: *const fn (*c_int, c_int, Handle) callconv(.c) Status,
    cuFuncGetParamInfo: ?*const fn (Handle, usize, *usize, *usize) callconv(.c) Status,
    cuFuncGetParamCount: ?*const fn (Handle, *usize) callconv(.c) Status,
    cuLaunchKernel: *const fn (Handle, u32, u32, u32, u32, u32, u32, u32, ?Handle, ?[*]const *const anyopaque, ?[*]Handle) callconv(.c) Status,
};

pub const Driver = struct {
    library: std.DynLib,
    ctx: Contexts,
    modules: ?Modules,

    fn load() ?Driver {
        var lib = std.DynLib.open("libcuda.so.1") catch return null;
        const ctx = symbols(Contexts, &lib) orelse {
            lib.close();
            return null;
        };
        return .{ .library = lib, .ctx = ctx, .modules = symbols(Modules, &lib) };
    }

    pub fn contextId(self: *const Driver, handle: ?Handle) ?u64 {
        const get_id = self.ctx.cuCtxGetId orelse return null;
        var id: u64 = undefined;
        return if (get_id(handle, &id) == 0) id else null;
    }
};

pub const Api = struct {
    library: std.DynLib,
    suffix: [:0]const u8,
    rt: Runtime,
    streams: ?Async,
    driver: ?Driver,

    fn load(comptime suffix: [:0]const u8) ?Api {
        var lib = std.DynLib.open("libcudart.so" ++ suffix) catch return null;
        const rt = symbols(Runtime, &lib) orelse {
            lib.close();
            return null;
        };
        return .{
            .library = lib,
            .suffix = suffix,
            .rt = rt,
            .streams = symbols(Async, &lib),
            .driver = Driver.load(),
        };
    }

    var runtime: Api = undefined;
    var lock: std.atomic.Mutex = .unlocked;
    var initialized: std.atomic.Value(bool) = .init(false);

    pub fn get() Error!*const Api {
        if (builtin.os.tag != .linux or !builtin.link_libc) return error.CudaUnavailable;
        if (initialized.load(.acquire)) return &runtime;
        while (!lock.tryLock()) std.atomic.spinLoopHint();
        defer lock.unlock();
        if (!initialized.load(.acquire)) {
            runtime = load(".13") orelse load(".12") orelse load("") orelse return error.CudaUnavailable;
            initialized.store(true, .release);
        }
        return &runtime;
    }
};

/// Identity of the actual context, including foreign contexts on the same
/// ordinal. Resources borrow this context and cannot outlive its owner.
pub const Context = struct {
    driver: *const Driver,
    handle: Handle,
    id: ?u64,

    pub fn capture(api: *const Api, index: u32) Error!Context {
        const driver = if (api.driver) |*d| d else return error.CudaUnavailable;
        var ordinal: c_int = undefined;
        try check(api.rt.cudaGetDevice(&ordinal));
        if (ordinal != index) return error.DeviceMismatch;
        var ctx: ?Handle = null;
        try check(driver.ctx.cuCtxGetCurrent(&ctx));
        if (ctx == null) {
            // A device query alone may leave the primary context inactive.
            try check(api.rt.cudaFree(null));
            try check(driver.ctx.cuCtxGetCurrent(&ctx));
        }
        const handle = ctx orelse return error.CudaFailure;
        return .{ .driver = driver, .handle = handle, .id = driver.contextId(handle) };
    }

    pub fn same(self: Context, other: Context) bool {
        return self.handle == other.handle and self.id == other.id;
    }

    fn valid(self: Context) bool {
        return self.id == null or self.driver.contextId(self.handle) == self.id;
    }

    pub fn checkCurrent(self: Context) Error!void {
        var active: ?Handle = null;
        try check(self.driver.ctx.cuCtxGetCurrent(&active));
        if (active != self.handle or !self.valid()) return error.DeviceMismatch;
    }

    /// Cleanup may happen on another thread. Temporarily push the creating
    /// context without replacing the caller's current device or context.
    pub fn destroy(self: Context, handle: Handle, release: *const fn (Handle) callconv(.c) Status) void {
        if (!self.valid() or self.driver.ctx.cuCtxPushCurrent_v2(self.handle) != 0) return;
        defer {
            var popped: ?Handle = null;
            _ = self.driver.ctx.cuCtxPopCurrent_v2(&popped);
        }
        _ = release(handle);
    }
};
