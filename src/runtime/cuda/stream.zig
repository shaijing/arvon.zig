//! Stream-ordered operations. Handles have one owner. Passing a value to
//! another operation only borrows it, including the default (null) stream.
const abi = @import("api.zig");
const Handle = abi.Handle;
const Error = abi.Error;

pub const Stream = struct {
    pub const Capture = Graph;
    context: abi.Context,
    api: *const abi.Async,
    handle: ?Handle,
    owned: bool,
    // CUDA 12 can invalidate graph capture when querying a captured stream.
    flags: c_uint,

    pub const Options = struct {
        non_blocking: bool = true,
        priority: c_int = 0,
    };

    pub fn create(api: *const abi.Api, index: u32, options: Options) Error!Stream {
        const operations = if (api.streams) |*s| s else return error.CudaUnavailable;
        return init(try abi.Context.capture(api, index), operations, options);
    }

    fn init(context: abi.Context, api: *const abi.Async, options: Options) Error!Stream {
        var handle: Handle = undefined;
        try abi.check(api.cudaStreamCreateWithPriority(&handle, @intFromBool(options.non_blocking), options.priority));
        return .{ .context = context, .api = api, .handle = handle, .owned = true, .flags = @intFromBool(options.non_blocking) };
    }

    /// The external owner keeps the handle live until all borrowers finish.
    pub fn borrow(api: *const abi.Api, index: u32, handle: ?Handle) Error!Stream {
        const context = try abi.Context.capture(api, index);
        const operations = if (api.streams) |*s| s else return error.CudaUnavailable;
        var flags: c_uint = 0;
        if (handle) |raw| {
            const get_context = context.driver.ctx.cuStreamGetCtx orelse return error.CudaUnavailable;
            var owner: Handle = undefined;
            try abi.check(get_context(raw, &owner));
            if (owner != context.handle) return error.DeviceMismatch;
            if (operations.cudaStreamGetFlags) |get_flags| try abi.check(get_flags(raw, &flags));
        }
        return .{ .context = context, .api = operations, .handle = handle, .owned = false, .flags = flags };
    }

    /// Destroying a stream does not wait for pending memory accesses.
    pub fn deinit(self: *Stream) void {
        if (self.owned) self.context.destroy(self.handle.?, self.api.cudaStreamDestroy);
        self.* = undefined;
    }

    pub fn priority(self: Stream) Error!c_int {
        try self.context.checkCurrent();
        var result: c_int = undefined;
        try abi.check(self.api.cudaStreamGetPriority(self.handle, &result));
        return result;
    }

    pub fn query(self: Stream) Error!bool {
        try self.context.checkCurrent();
        return abi.ready(self.api.cudaStreamQuery(self.handle));
    }

    pub fn synchronize(self: Stream) Error!void {
        try self.context.checkCurrent();
        try abi.check(self.api.cudaStreamSynchronize(self.handle));
    }

    pub fn recordEvent(self: Stream, options: Event.Options) Error!Event {
        try self.context.checkCurrent();
        var event = try Event.init(self.context, self.api, options);
        errdefer event.deinit();
        try event.record(self);
        return event;
    }

    /// Enqueue a dependency without blocking the host.
    pub fn wait(self: Stream, event: Event) Error!void {
        if (!self.context.same(event.context)) return error.DeviceMismatch;
        if (!event.recorded) return error.InvalidOperation;
        try self.context.checkCurrent();
        try abi.check(self.api.cudaStreamWaitEvent(self.handle, event.handle, 0));
    }

    pub fn join(self: Stream, other: Stream) Error!void {
        if (!self.context.same(other.context)) return error.DeviceMismatch;
        var event = try other.recordEvent(.{});
        defer event.deinit();
        try self.wait(event);
    }

    pub fn fork(self: Stream) Error!Stream {
        try self.context.checkCurrent();
        var child = try init(self.context, self.api, .{});
        errdefer child.deinit();
        try child.join(self);
        return child;
    }

    /// The caller must keep both allocations alive and avoid conflicting
    /// accesses until completion. Pageable host memory can cause host stalls.
    pub fn copyAsync(self: Stream, dst: Handle, src: *const anyopaque, bytes: usize, direction: abi.Copy) Error!void {
        try self.context.checkCurrent();
        if (bytes == 0) return;
        try abi.check(self.api.cudaMemcpyAsync(dst, src, bytes, direction, self.handle));
    }

    pub fn copy2DAsync(self: Stream, dst: Handle, dst_pitch: usize, src: *const anyopaque, src_pitch: usize, bytes: usize, rows: usize, direction: abi.Copy) Error!void {
        try self.context.checkCurrent();
        if (bytes == 0 or rows == 0) return;
        if (bytes > dst_pitch or bytes > src_pitch) return error.InvalidOperation;
        try abi.check(self.api.cudaMemcpy2DAsync(dst, dst_pitch, src, src_pitch, bytes, rows, direction, self.handle));
    }

    pub fn zeroAsync(self: Stream, dst: Handle, bytes: usize) Error!void {
        try self.context.checkCurrent();
        if (bytes == 0) return;
        try abi.check(self.api.cudaMemsetAsync(dst, 0, bytes, self.handle));
    }
};

pub const Event = struct {
    context: abi.Context,
    api: *const abi.Async,
    handle: Handle,
    timing: bool,
    recorded: bool = false,

    pub const Options = struct { timing: bool = false };

    pub fn create(api: *const abi.Api, index: u32, options: Options) Error!Event {
        const operations = if (api.streams) |*s| s else return error.CudaUnavailable;
        return init(try abi.Context.capture(api, index), operations, options);
    }

    fn init(context: abi.Context, api: *const abi.Async, options: Options) Error!Event {
        var handle: Handle = undefined;
        const disable_timing = 2;
        try abi.check(api.cudaEventCreateWithFlags(&handle, if (options.timing) 0 else disable_timing));
        return .{ .context = context, .api = api, .handle = handle, .timing = options.timing };
    }

    pub fn deinit(self: *Event) void {
        self.context.destroy(self.handle, self.api.cudaEventDestroy);
        self.* = undefined;
    }

    pub fn record(self: *Event, stream: Stream) Error!void {
        if (!self.context.same(stream.context)) return error.DeviceMismatch;
        try self.context.checkCurrent();
        try abi.check(self.api.cudaEventRecord(self.handle, stream.handle));
        self.recorded = true;
    }

    pub fn query(self: Event) Error!bool {
        if (!self.recorded) return error.InvalidOperation;
        try self.context.checkCurrent();
        return abi.ready(self.api.cudaEventQuery(self.handle));
    }

    pub fn synchronize(self: Event) Error!void {
        if (!self.recorded) return error.InvalidOperation;
        try self.context.checkCurrent();
        try abi.check(self.api.cudaEventSynchronize(self.handle));
    }

    /// Returns null while either timestamp is still pending.
    pub fn elapsedMs(self: Event, end: Event) Error!?f32 {
        if (!self.context.same(end.context)) return error.DeviceMismatch;
        if (!self.recorded or !end.recorded or !self.timing or !end.timing) return error.InvalidOperation;
        try self.context.checkCurrent();
        var ms: f32 = undefined;
        if (!try abi.ready(self.api.cudaEventElapsedTime(&ms, self.handle, end.handle))) return null;
        return ms;
    }
};

/// Graph symbols are optional. Resolve them only for explicit capture.
const GraphApi = struct {
    cudaStreamBeginCapture: *const fn (Handle, c_int) callconv(.c) c_int,
    cudaStreamEndCapture: *const fn (Handle, *?Handle) callconv(.c) c_int,
    cudaGraphInstantiateWithFlags: *const fn (*Handle, Handle, u64) callconv(.c) c_int,
    cudaGraphDestroy: *const fn (Handle) callconv(.c) c_int,
    cudaGraphExecDestroy: *const fn (Handle) callconv(.c) c_int,
    cudaGraphLaunch: *const fn (Handle, ?Handle) callconv(.c) c_int,
};

pub const Graph = struct {
    context: abi.Context,
    api: GraphApi,
    stream: Handle,
    executable: ?Handle = null,

    pub fn begin(stream: Stream) Error!Graph {
        const handle = stream.handle orelse return error.InvalidOperation;
        try stream.context.checkCurrent();
        const lib = @import("loader.zig").LibraryId.runtime.open() catch return error.CudaUnavailable;
        const api = lib.table(GraphApi) catch return error.CudaUnavailable;
        const thread_local_capture = 1;
        try abi.check(api.cudaStreamBeginCapture(handle, thread_local_capture));
        return .{ .context = stream.context, .api = api, .stream = handle };
    }

    pub fn end(self: *Graph, commit: bool) Error!void {
        var raw: ?Handle = null;
        const status = self.api.cudaStreamEndCapture(self.stream, &raw);
        defer if (raw) |graph| {
            _ = self.api.cudaGraphDestroy(graph);
        };
        if (!commit) return;
        try abi.check(status);
        var exe: Handle = undefined;
        try abi.check(self.api.cudaGraphInstantiateWithFlags(&exe, raw orelse return error.CudaFailure, 0));
        self.executable = exe;
    }

    pub fn launch(self: Graph, stream: Stream) Error!void {
        if (!self.context.same(stream.context)) return error.DeviceMismatch;
        try self.context.checkCurrent();
        try abi.check(self.api.cudaGraphLaunch(self.executable orelse return error.InvalidOperation, stream.handle));
    }

    pub fn deinit(self: *Graph) void {
        if (self.executable) |exe| self.context.destroy(exe, self.api.cudaGraphExecDestroy);
        self.* = undefined;
    }
};
