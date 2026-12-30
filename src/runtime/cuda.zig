//! Optional CUDA runtime. The library remains loaded for the process lifetime
//! so every outstanding allocation and borrowed DLPack buffer can be released.
pub const bindings = @import("cuda/bindings.zig");
pub const memory = @import("cuda/memory.zig");
pub const nvrtc = @import("cuda/nvrtc.zig");
pub const loader = @import("cuda/loader.zig");
pub const LibraryId = loader.LibraryId;
const abi = @import("cuda/api.zig");
const streams = @import("cuda/stream.zig");
const modules = @import("cuda/module.zig");
const Api = abi.Api;
const Driver = abi.Driver;
const Handle = abi.Handle;
pub const Error = abi.Error;
pub const Copy = abi.Copy;
pub const Stream = streams.Stream;
pub const Event = streams.Event;
pub const Module = modules.Module;
pub const ModuleError = modules.Error;
pub const Function = modules.Function;
pub const Global = modules.Global;
pub const LaunchConfig = modules.LaunchConfig;

/// Page-locked host memory for stream transfers. Synchronize all users
/// before releasing the allocation or reusing its bytes on the host.
pub const PinnedHost = struct {
    bytes: []u8,
    context: abi.Context,
    api: *const abi.Async,

    pub fn deinit(self: *PinnedHost) void {
        self.context.destroy(self.bytes.ptr, self.api.cudaFreeHost);
        self.* = undefined;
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
        if (self.driver.contextId(self.handle) != self.id) return false;
        return self.driver.ctx.cuCtxPushCurrent_v2(self.handle) == 0;
    }

    pub fn pop(self: Primary) void {
        var previous: ?Handle = null;
        _ = self.driver.ctx.cuCtxPopCurrent_v2(&previous);
    }

    pub fn release(self: Primary) void {
        _ = self.driver.ctx.cuDevicePrimaryCtxRelease_v2(@intCast(self.index));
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
        if (api.rt.cudaGetDeviceCount(&count) != 0 or count <= 0) return error.CudaUnavailable;
        if (api.rt.cudaGetDevice(&ordinal) != 0 or ordinal < 0 or ordinal >= count) return error.CudaFailure;
        return .{ .api = api, .index = @intCast(ordinal) };
    }

    pub fn suffix(self: Scope) [:0]const u8 {
        return self.api.suffix;
    }

    pub fn contextId(self: Scope) ?u64 {
        const driver = if (self.api.driver) |*value| value else return null;
        return driver.contextId(null);
    }

    /// Only owned buffers in this primary context participate in the
    /// current stream timeline. A null ID denotes a synchronous boundary.
    pub fn canEnqueue(self: Scope, ids: []const ?u64) Error!bool {
        var owned = self.api.streams != null;
        var context_id: ?u64 = null;
        for (ids) |maybe_id| {
            const id = maybe_id orelse {
                owned = false;
                continue;
            };
            if (context_id == null) context_id = (try abi.Context.capture(self.api, self.index)).id;
            if (context_id != id) return error.DeviceMismatch;
        }
        return owned;
    }

    pub fn retainPrimary(self: Scope, id: u64) ?Primary {
        const driver = if (self.api.driver) |*value| value else return null;
        var handle: Handle = undefined;
        if (driver.ctx.cuDevicePrimaryCtxRetain(&handle, @intCast(self.index)) != 0) return null;
        if (driver.contextId(handle) != id) {
            _ = driver.ctx.cuDevicePrimaryCtxRelease_v2(@intCast(self.index));
            return null;
        }
        return .{ .driver = driver, .handle = handle, .index = self.index, .id = id };
    }

    /// New handles capture the current context. Keep the scope active while
    /// submitting work, and synchronize before retiring borrowed resources.
    pub fn newStream(self: Scope, options: Stream.Options) Error!Stream {
        return Stream.create(self.api, self.index, options);
    }

    pub fn currentStream(self: Scope) Error!Stream {
        if (self.index < selected.len) {
            if (selected[self.index]) |s| {
                try s.context.checkCurrent();
                return s;
            }
        }
        return self.defaultStream();
    }

    pub fn defaultStream(self: Scope) Error!Stream {
        return self.borrowStream(null);
    }

    pub fn borrowStream(self: Scope, handle: ?Handle) Error!Stream {
        return Stream.borrow(self.api, self.index, handle);
    }

    pub fn newEvent(self: Scope, options: Event.Options) Error!Event {
        return Event.create(self.api, self.index, options);
    }

    /// PTX text, cubin or fatbin. The driver consumes the image during load.
    pub fn loadModule(self: Scope, image: []const u8) ModuleError!Module {
        return Module.load(self.api, self.index, image);
    }

    pub fn loadModuleFile(self: Scope, path: [:0]const u8) ModuleError!Module {
        return Module.loadFile(self.api, self.index, path);
    }

    pub fn allocatePinned(self: Scope, n: usize) Error!PinnedHost {
        const ops = if (self.api.streams) |*s| s else return error.CudaUnavailable;
        const context = try abi.Context.capture(self.api, self.index);
        var ptr: Handle = undefined;
        try abi.check(ops.cudaMallocHost(&ptr, @max(n, 1)));
        return .{ .bytes = @as([*]u8, @ptrCast(ptr))[0..n], .context = context, .api = ops };
    }

    pub fn allocate(self: Scope, n: usize) Error![*]u8 {
        var ptr: Handle = undefined;
        // cudaMalloc(0) is not portable. Keep a valid handle for empty tensors.
        try abi.check(self.api.rt.cudaMalloc(&ptr, @max(n, 1)));
        return @ptrCast(ptr);
    }

    pub fn free(self: Scope, handle: Handle) void {
        _ = self.api.rt.cudaFree(handle);
    }

    pub fn zero(self: Scope, handle: Handle, n: usize) Error!void {
        if (self.api.streams != null and self.api.driver != null) return (try self.currentStream()).zeroAsync(handle, n);
        if (self.api.rt.cudaMemset(handle, 0, n) != 0) return error.CudaFailure;
    }

    pub fn copyBytes(self: Scope, to: Handle, from: *const anyopaque, n: usize, direction: Copy) Error!void {
        if (self.api.streams != null and self.api.driver != null) {
            const stream = try self.currentStream();
            try stream.copyAsync(to, from, n, direction);
            if (direction != .local) try stream.synchronize();
            return;
        }
        if (self.api.rt.cudaMemcpy(to, from, n, direction) != 0) return error.CudaFailure;
    }

    pub fn enter(index: u32) Error!Scope {
        const api = try Api.get();
        var count: c_int = 0;
        if (api.rt.cudaGetDeviceCount(&count) != 0 or count <= 0 or index >= count) return error.CudaUnavailable;
        var prev: c_int = 0;
        if (api.rt.cudaGetDevice(&prev) != 0) return error.CudaFailure;
        if (index == prev) return .{ .api = api, .index = index };
        var saved: ?Handle = null;
        if (api.driver) |*driver| if (driver.ctx.cuCtxGetCurrent(&saved) != 0) return error.CudaFailure;
        if (api.rt.cudaSetDevice(@intCast(index)) != 0) return error.CudaFailure;
        return .{ .api = api, .index = index, .previous = prev, .previous_context = saved };
    }

    pub fn exit(self: Scope) void {
        if (self.previous_context) |ctx| {
            _ = self.api.driver.?.ctx.cuCtxSetCurrent(ctx);
        } else if (self.previous) |index| {
            _ = self.api.rt.cudaSetDevice(index);
        }
    }

    pub fn synchronize(self: Scope) Error!void {
        if (self.api.rt.cudaDeviceSynchronize() != 0) return error.CudaFailure;
    }

    /// Finish copies or fills submitted to the current stream.
    /// Explicit device and DLPack synchronization still use synchronize().
    pub fn synchronizeDefault(self: Scope) Error!void {
        const api = if (self.api.streams) |*s| s else return self.synchronize();
        if (self.api.driver == null) return abi.check(api.cudaStreamSynchronize(null));
        try (try self.currentStream()).synchronize();
    }

    pub fn copy2D(self: Scope, to: Handle, dst_pitch: usize, from: *const anyopaque, src_pitch: usize, bytes: usize, rows: usize, direction: Copy) Error!void {
        if (self.api.streams != null and self.api.driver != null) {
            const stream = try self.currentStream();
            try stream.copy2DAsync(to, dst_pitch, from, src_pitch, bytes, rows, direction);
            if (direction != .local) try stream.synchronize();
            return;
        }
        if (self.api.rt.cudaMemcpy2D(to, dst_pitch, from, src_pitch, bytes, rows, direction) != 0) return error.CudaFailure;
    }
};

pub const MatmulPrecision = enum { highest, high, medium };
pub threadlocal var precision: MatmulPrecision = .highest;
pub threadlocal var capturing = false;
threadlocal var device_index: u32 = 0;
threadlocal var selected: [128]?Stream = @splat(null);

fn deviceAttribute(device: c_int, attribute: c_int) Error!c_int {
    const driver = bindings.get(.driver) catch return error.CudaUnavailable;
    var value: c_int = undefined;
    try abi.check(driver.cuDeviceGetAttribute(&value, attribute, device));
    return value;
}

pub const DeviceProperties = struct {
    threads_per_block: c_int,
    shared_per_block: usize,
    multiprocessors: c_int,
    threads_per_sm: c_int,
    major: c_int,
    minor: c_int,
};

threadlocal var properties: [selected.len]?DeviceProperties = @splat(null);

pub fn deviceProperties(index: u32) Error!DeviceProperties {
    if (index < properties.len) {
        if (properties[index]) |cached| return cached;
    }
    const device: c_int = @intCast(index);
    const result = DeviceProperties{
        .threads_per_block = try deviceAttribute(device, 1),
        .shared_per_block = @intCast(try deviceAttribute(device, 8)),
        .multiprocessors = try deviceAttribute(device, 16),
        .threads_per_sm = try deviceAttribute(device, 39),
        .major = try deviceAttribute(device, 75),
        .minor = try deviceAttribute(device, 76),
    };
    if (index < properties.len) properties[index] = result;
    return result;
}

pub fn currentDevice() u32 {
    return device_index;
}
pub fn isCapturing() bool {
    return capturing;
}
pub fn setCurrentDevice(index: u32) Error!void {
    if (capturing or index >= selected.len) return error.InvalidOperation;
    _ = try Scope.enter(index);
    device_index = index;
}

pub fn setCurrentStream(index: u32, stream: ?Stream) Error!void {
    if (capturing or index >= selected.len) return error.InvalidOperation;
    const scope = try Scope.enter(index);
    defer scope.exit();
    if (stream) |s| try s.context.checkCurrent();
    selected[index] = stream;
}

pub const ExecutionContext = struct {
    scope: Scope,
    stream: Stream,

    pub fn enter(index: u32) Error!ExecutionContext {
        const scope = try Scope.enter(index);
        errdefer scope.exit();
        return .{ .scope = scope, .stream = try scope.currentStream() };
    }

    pub fn deinit(self: ExecutionContext) void {
        self.scope.exit();
    }
};
