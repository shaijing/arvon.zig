//! Optional CUDA runtime. The library remains loaded for the process lifetime
//! so every outstanding allocation and borrowed DLPack buffer can be released.
const std = @import("std");
const builtin = @import("builtin");
const device = @import("../device.zig");
const External = @import("../storage.zig").External;
const Error = device.Error;
const Handle = *anyopaque;
const Status = c_int;
pub const Copy = enum(c_int) { upload = 1, download = 2, local = 3 };

const Api = struct {
    library: std.DynLib,
    count: *const fn (*c_int) callconv(.c) Status,
    current: *const fn (*c_int) callconv(.c) Status,
    select: *const fn (c_int) callconv(.c) Status,
    alloc: *const fn (*Handle, usize) callconv(.c) Status,
    free: *const fn (Handle) callconv(.c) Status,
    copy: *const fn (Handle, *const anyopaque, usize, Copy) callconv(.c) Status,
    copy2d: *const fn (Handle, usize, *const anyopaque, usize, usize, usize, Copy) callconv(.c) Status,
    synchronize: *const fn () callconv(.c) Status,

    fn load(comptime suffix: []const u8) ?Api {
        var lib = std.DynLib.open("libcudart.so" ++ suffix) catch return null;
        var ready = false;
        defer if (!ready) lib.close();
        const api = Api{
            .library = lib,
            .count = lib.lookup(@FieldType(Api, "count"), "cudaGetDeviceCount") orelse return null,
            .current = lib.lookup(@FieldType(Api, "current"), "cudaGetDevice") orelse return null,
            .select = lib.lookup(@FieldType(Api, "select"), "cudaSetDevice") orelse return null,
            .alloc = lib.lookup(@FieldType(Api, "alloc"), "cudaMalloc") orelse return null,
            .free = lib.lookup(@FieldType(Api, "free"), "cudaFree") orelse return null,
            .copy = lib.lookup(@FieldType(Api, "copy"), "cudaMemcpy") orelse return null,
            .copy2d = lib.lookup(@FieldType(Api, "copy2d"), "cudaMemcpy2D") orelse return null,
            .synchronize = lib.lookup(@FieldType(Api, "synchronize"), "cudaDeviceSynchronize") orelse return null,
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
    previous: ?c_int,

    pub fn enter(index: u32) Error!Scope {
        const api = try Api.get();
        var count: c_int = 0;
        if (api.count(&count) != 0 or count <= 0 or index >= count) return error.CudaUnavailable;
        var prev: c_int = 0;
        if (api.current(&prev) != 0) return error.CudaFailure;
        if (index == prev) return .{ .api = api, .previous = null };
        if (api.select(@intCast(index)) != 0) return error.CudaFailure;
        return .{ .api = api, .previous = prev };
    }

    pub fn exit(self: Scope) void {
        if (self.previous) |index| _ = self.api.select(index);
    }

    pub fn synchronize(self: Scope) Error!void {
        if (self.api.synchronize() != 0) return error.CudaFailure;
    }

    pub fn copy(self: Scope, to: Handle, from: *const anyopaque, run: device.CopyRun, direction: Copy) Error!void {
        const status = if (run.rows > 1)
            self.api.copy2d(to, run.dst_pitch, from, run.src_pitch, run.bytes, run.rows, direction)
        else
            self.api.copy(to, from, run.bytes, direction);
        if (status != 0) return error.CudaFailure;
    }
};

pub const CudaStorage = struct {
    buffer: device.Buffer,
    external: ?External = null,

    pub fn allocate(index: u32, size: usize) Error!CudaStorage {
        const scope = try Scope.enter(index);
        defer scope.exit();
        var ptr: Handle = undefined;
        // cudaMalloc(0) is not portable. Keep a valid handle for empty tensors.
        const result = scope.api.alloc(&ptr, @max(size, 1));
        if (result == 2) return error.OutOfMemory;
        if (result != 0) return error.CudaFailure;
        return .{ .buffer = .{ .location = .{ .cuda = index }, .handle = ptr, .size = size } };
    }

    pub fn writable(self: *const CudaStorage) bool {
        return if (self.external) |owned| owned.writable else true;
    }

    pub fn deinit(self: *CudaStorage) void {
        if (self.external) |owned| return owned.release();
        const scope = Scope.enter(self.buffer.location.cuda) catch return;
        defer scope.exit();
        _ = scope.api.free(self.buffer.handle);
    }
};
