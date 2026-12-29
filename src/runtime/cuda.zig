//! Optional CUDA runtime. The library remains loaded for the process lifetime
//! so every outstanding allocation and borrowed DLPack buffer can be released.
const std = @import("std");
const builtin = @import("builtin");
const resource = @import("../core/resource.zig");
const Error = resource.Error;
const Handle = *anyopaque;
const Status = c_int;
pub const Copy = enum(c_int) { upload = 1, download = 2, local = 3 };

// Keep context-specific functionality optional. The runtime and per-call
// cuBLAS handles remain usable on drivers without a context identity API.
const Driver = struct {
    library: std.DynLib,
    id: *const fn (?Handle, *u64) callconv(.c) Status,
    retain: *const fn (*Handle, c_int) callconv(.c) Status,
    release: *const fn (c_int) callconv(.c) Status,
    push: *const fn (Handle) callconv(.c) Status,
    pop: *const fn (*?Handle) callconv(.c) Status,
    current: *const fn (*?Handle) callconv(.c) Status,
    set: *const fn (?Handle) callconv(.c) Status,

    fn load() ?Driver {
        var lib = std.DynLib.open("libcuda.so.1") catch return null;
        var ready = false;
        defer if (!ready) lib.close();
        const driver = Driver{
            .library = lib,
            .id = lib.lookup(@FieldType(Driver, "id"), "cuCtxGetId") orelse return null,
            .retain = lib.lookup(@FieldType(Driver, "retain"), "cuDevicePrimaryCtxRetain") orelse return null,
            .release = lib.lookup(@FieldType(Driver, "release"), "cuDevicePrimaryCtxRelease_v2") orelse return null,
            .push = lib.lookup(@FieldType(Driver, "push"), "cuCtxPushCurrent_v2") orelse return null,
            .pop = lib.lookup(@FieldType(Driver, "pop"), "cuCtxPopCurrent_v2") orelse return null,
            .current = lib.lookup(@FieldType(Driver, "current"), "cuCtxGetCurrent") orelse return null,
            .set = lib.lookup(@FieldType(Driver, "set"), "cuCtxSetCurrent") orelse return null,
        };
        ready = true;
        return driver;
    }
};

/// Idle resources pin only the primary context. A borrowed foreign context
/// is never retained or reused after its caller returns.
pub const Primary = struct {
    driver: *const Driver,
    handle: Handle,
    index: u32,
    id: u64,

    pub fn push(self: Primary) bool {
        var id: u64 = undefined;
        if (self.driver.id(self.handle, &id) != 0 or id != self.id) return false;
        return self.driver.push(self.handle) == 0;
    }

    pub fn pop(self: Primary) void {
        var previous: ?Handle = null;
        _ = self.driver.pop(&previous);
    }

    pub fn release(self: Primary) void {
        _ = self.driver.release(@intCast(self.index));
    }
};

const Api = struct {
    driver: ?Driver,
    suffix: [:0]const u8,
    library: std.DynLib,
    count: *const fn (*c_int) callconv(.c) Status,
    current: *const fn (*c_int) callconv(.c) Status,
    select: *const fn (c_int) callconv(.c) Status,
    alloc: *const fn (*Handle, usize) callconv(.c) Status,
    free: *const fn (Handle) callconv(.c) Status,
    copy: *const fn (Handle, *const anyopaque, usize, Copy) callconv(.c) Status,
    copy2d: *const fn (Handle, usize, *const anyopaque, usize, usize, usize, Copy) callconv(.c) Status,
    memset: *const fn (Handle, c_int, usize) callconv(.c) Status,
    synchronize: *const fn () callconv(.c) Status,

    fn load(comptime suffix: [:0]const u8) ?Api {
        var lib = std.DynLib.open("libcudart.so" ++ suffix) catch return null;
        var ready = false;
        defer if (!ready) lib.close();
        const api = Api{
            .library = lib,
            .suffix = suffix,
            .count = lib.lookup(@FieldType(Api, "count"), "cudaGetDeviceCount") orelse return null,
            .current = lib.lookup(@FieldType(Api, "current"), "cudaGetDevice") orelse return null,
            .select = lib.lookup(@FieldType(Api, "select"), "cudaSetDevice") orelse return null,
            .alloc = lib.lookup(@FieldType(Api, "alloc"), "cudaMalloc") orelse return null,
            .free = lib.lookup(@FieldType(Api, "free"), "cudaFree") orelse return null,
            .copy = lib.lookup(@FieldType(Api, "copy"), "cudaMemcpy") orelse return null,
            .copy2d = lib.lookup(@FieldType(Api, "copy2d"), "cudaMemcpy2D") orelse return null,
            .memset = lib.lookup(@FieldType(Api, "memset"), "cudaMemset") orelse return null,
            .synchronize = lib.lookup(@FieldType(Api, "synchronize"), "cudaDeviceSynchronize") orelse return null,
            .driver = Driver.load(),
        };
        ready = true;
        return api;
    }

    var runtime: Api = undefined;
    var lock: std.atomic.Mutex = .unlocked;
    var initialized: std.atomic.Value(bool) = .init(false);

    fn get() Error!*const Api {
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

/// CUDA selects a device per calling thread. Restore it on all return paths.
pub const Scope = struct {
    api: *const Api,
    index: u32,
    previous: ?c_int = null,
    previous_context: ?Handle = null,

    pub fn current() Error!Scope {
        const api = try Api.get();
        var count: c_int = 0;
        var ordinal: c_int = 0;
        if (api.count(&count) != 0 or count <= 0) return error.CudaUnavailable;
        if (api.current(&ordinal) != 0 or ordinal < 0 or ordinal >= count) return error.CudaFailure;
        return .{ .api = api, .index = @intCast(ordinal) };
    }

    pub fn suffix(self: Scope) [:0]const u8 {
        return self.api.suffix;
    }

    pub fn contextId(self: Scope) ?u64 {
        const driver = if (self.api.driver) |*value| value else return null;
        var id: u64 = undefined;
        return if (driver.id(null, &id) == 0) id else null;
    }

    pub fn retainPrimary(self: Scope, id: u64) ?Primary {
        const driver = if (self.api.driver) |*value| value else return null;
        var handle: Handle = undefined;
        if (driver.retain(&handle, @intCast(self.index)) != 0) return null;
        var found: u64 = undefined;
        if (driver.id(handle, &found) != 0 or found != id) {
            _ = driver.release(@intCast(self.index));
            return null;
        }
        return .{ .driver = driver, .handle = handle, .index = self.index, .id = id };
    }

    pub fn allocate(self: Scope, n: usize) Error![*]u8 {
        var ptr: Handle = undefined;
        // cudaMalloc(0) is not portable. Keep a valid handle for empty tensors.
        const result = self.api.alloc(&ptr, @max(n, 1));
        if (result == 2) return error.OutOfMemory;
        if (result != 0) return error.CudaFailure;
        return @ptrCast(ptr);
    }

    pub fn free(self: Scope, handle: Handle) void {
        _ = self.api.free(handle);
    }

    pub fn zero(self: Scope, handle: Handle, n: usize) Error!void {
        if (self.api.memset(handle, 0, n) != 0) return error.CudaFailure;
    }

    pub fn copyBytes(self: Scope, to: Handle, from: *const anyopaque, n: usize, direction: Copy) Error!void {
        if (self.api.copy(to, from, n, direction) != 0) return error.CudaFailure;
    }

    pub fn enter(index: u32) Error!Scope {
        const api = try Api.get();
        var count: c_int = 0;
        if (api.count(&count) != 0 or count <= 0 or index >= count) return error.CudaUnavailable;
        var prev: c_int = 0;
        if (api.current(&prev) != 0) return error.CudaFailure;
        if (index == prev) return .{ .api = api, .index = index };
        var saved: ?Handle = null;
        if (api.driver) |*driver| if (driver.current(&saved) != 0) return error.CudaFailure;
        if (api.select(@intCast(index)) != 0) return error.CudaFailure;
        return .{ .api = api, .index = index, .previous = prev, .previous_context = saved };
    }

    pub fn exit(self: Scope) void {
        if (self.previous_context) |ctx| {
            _ = self.api.driver.?.set(ctx);
        } else if (self.previous) |index| {
            _ = self.api.select(index);
        }
    }

    pub fn synchronize(self: Scope) Error!void {
        if (self.api.synchronize() != 0) return error.CudaFailure;
    }

    pub fn copy2D(self: Scope, to: Handle, dst_pitch: usize, from: *const anyopaque, src_pitch: usize, bytes: usize, rows: usize, direction: Copy) Error!void {
        if (self.api.copy2d(to, dst_pitch, from, src_pitch, bytes, rows, direction) != 0) return error.CudaFailure;
    }
};
