//! Python ownership of CUDA objects. Capsules own exactly one native resource.
//! All operations enter the resource device and validate the creating context.
const std = @import("std");
const py = @import("py");
const pyz = @import("../python.zig");
const core = @import("arvon");
const cuda = core.cuda;
const Tensor = @import("../tensor.zig");
const Obj = pyz.Object;
const allocator = core.memory.allocator;

fn failure(err: anyerror) Obj {
    return switch (err) {
        error.OutOfMemory => py.PyErr_NoMemory(),
        error.DeviceMismatch => pyz.fail(py.PyExc_ValueError, "CUDA device or context mismatch"),
        error.CudaUnavailable => pyz.fail(py.PyExc_RuntimeError, "CUDA device or required runtime feature is unavailable"),
        error.InvalidOperation => pyz.fail(py.PyExc_RuntimeError, "invalid CUDA operation or event state"),
        else => pyz.fail(py.PyExc_RuntimeError, "CUDA runtime operation failed"),
    };
}

fn none() Obj {
    return py.Py_NewRef(&py._Py_NoneStruct);
}

fn Capsule(comptime Value: type, comptime name: [:0]const u8) type {
    return struct {
        fn get(obj: Obj) ?*Value {
            return @ptrCast(@alignCast(py.PyCapsule_GetPointer(obj, name.ptr) orelse return null));
        }
        fn destroy(obj: Obj) callconv(.c) void {
            const ptr = get(obj) orelse return;
            ptr.deinit();
            allocator.destroy(ptr);
        }
        fn own(resource: Value) Obj {
            var value = resource;
            const ptr = allocator.create(Value) catch {
                value.deinit();
                return py.PyErr_NoMemory();
            };
            ptr.* = resource;
            const result = py.PyCapsule_New(ptr, name.ptr, destroy);
            if (result == null) {
                ptr.deinit();
                allocator.destroy(ptr);
            }
            return result;
        }
    };
}

const Stream = Capsule(cuda.Stream, "arvon.cuda.Stream");
// The handle is owned by the capsule. Only record mutates the Zig descriptor.
const EventState = struct {
    event: cuda.Event,
    mutex: pyz.Mutex = .{},

    fn deinit(self: *EventState) void {
        self.event.deinit();
    }

    fn record(self: *EventState, stream: cuda.Stream) !void {
        self.mutex.lock();
        defer self.mutex.unlock();
        try self.event.record(stream);
    }

    fn snapshot(self: *EventState) cuda.Event {
        self.mutex.lock();
        defer self.mutex.unlock();
        return self.event;
    }
};
const Event = Capsule(EventState, "arvon.cuda.Event");
pub const getStream = Stream.get;

const DeviceInfo = struct {
    cuDeviceGetName: *const fn ([*]u8, c_int, c_int) callconv(.c) c_int,
    cuDeviceTotalMem_v2: *const fn (*usize, c_int) callconv(.c) c_int,
    cuDeviceGetAttribute: *const fn (*c_int, c_int, c_int) callconv(.c) c_int,
};

fn properties(index: c_int) Obj {
    const lib = cuda.LibraryId.driver.open() catch return failure(error.CudaUnavailable);
    const info = lib.table(DeviceInfo) catch return failure(error.CudaUnavailable);
    var name: [256:0]u8 = @splat(0);
    var total: usize = 0;
    var major: c_int = 0;
    var minor: c_int = 0;
    var processors: c_int = 0;
    if (info.cuDeviceGetName(&name, name.len, index) != 0 or info.cuDeviceTotalMem_v2(&total, index) != 0 or
        info.cuDeviceGetAttribute(&major, 75, index) != 0 or info.cuDeviceGetAttribute(&minor, 76, index) != 0 or
        info.cuDeviceGetAttribute(&processors, 16, index) != 0) return failure(error.CudaFailure);
    return py.Py_BuildValue("(siiKi)", &name, major, minor, @as(c_ulonglong, total), processors);
}

fn deviceCount(_: Obj, _: Obj) callconv(.c) Obj {
    const lib = cuda.LibraryId.runtime.open() catch return pyz.integer(0);
    const count = lib.lookup(@FieldType(cuda.bindings.Runtime, "cudaGetDeviceCount"), "cudaGetDeviceCount") orelse return pyz.integer(0);
    var n: c_int = 0;
    return pyz.integer(if (count(&n) == 0) n else 0);
}

fn currentDevice(_: Obj, _: Obj) callconv(.c) Obj {
    return pyz.integer(cuda.currentDevice());
}

const Command = enum {
    set_device,
    properties,
    mem_get_info,
    profiler_start,
    profiler_stop,
    new_stream,
    default_stream,
    set_stream,
    stream_id,
    stream_priority,
    stream_query,
    stream_sync,
    stream_wait,
    stream_join,
    new_event,
    event_record,
    event_query,
    event_sync,
    event_elapsed,
};

fn control(_: Obj, args: Obj) callconv(.c) Obj {
    var command: [*c]const u8 = null;
    var index: c_int = 0;
    var a: Obj = &py._Py_NoneStruct;
    var b: Obj = &py._Py_NoneStruct;
    if (py.PyArg_ParseTuple(args, "si|OO:_cuda", &command, &index, &a, &b) == 0) return null;
    if (index < 0) return pyz.fail(py.PyExc_ValueError, "expected a nonnegative CUDA device");
    const op = std.meta.stringToEnum(Command, std.mem.span(command)) orelse return pyz.fail(py.PyExc_ValueError, "unknown CUDA operation");
    const device: u32 = @intCast(index);
    if (cuda.isCapturing()) return pyz.fail(py.PyExc_RuntimeError, "CUDA control operations are not allowed during graph capture");
    if (op == .set_device) {
        cuda.setCurrentDevice(device) catch |err| return failure(err);
        return none();
    }
    const scope = cuda.Scope.enter(device) catch |err| return failure(err);
    defer scope.exit();
    // A worker can receive a stream or event before using CUDA itself.
    // A device query alone does not initialize its primary context.
    switch (op) {
        .set_stream, .stream_priority, .stream_query, .stream_sync, .stream_wait, .stream_join, .event_record, .event_query, .event_sync, .event_elapsed => _ = scope.defaultStream() catch |err| return failure(err),
        else => {},
    }
    switch (op) {
        .set_device => unreachable,
        .properties => return properties(index),
        .mem_get_info => {
            const lib = cuda.LibraryId.runtime.open() catch return failure(error.CudaUnavailable);
            const info = lib.lookup(*const fn (*usize, *usize) callconv(.c) c_int, "cudaMemGetInfo") orelse return failure(error.CudaUnavailable);
            var free: usize = 0;
            var total: usize = 0;
            if (info(&free, &total) != 0) return failure(error.CudaFailure);
            return py.Py_BuildValue("(KK)", @as(c_ulonglong, free), @as(c_ulonglong, total));
        },
        .profiler_start, .profiler_stop => {
            const run = (if (op == .profiler_start) scope.api.rt.cudaProfilerStart else scope.api.rt.cudaProfilerStop) orelse return failure(error.CudaUnavailable);
            if (run() != 0) return failure(error.CudaFailure);
        },
        .new_stream => {
            const priority = py.PyLong_AsInt(a);
            if (py.PyErr_Occurred() != null) return null;
            const non_blocking = py.PyObject_IsTrue(b);
            if (non_blocking < 0) return null;
            return Stream.own(scope.newStream(.{ .priority = priority, .non_blocking = non_blocking != 0 }) catch |err| return failure(err));
        },
        .default_stream => return Stream.own(scope.defaultStream() catch |err| return failure(err)),
        .set_stream => {
            const stream = Stream.get(a) orelse return null;
            cuda.setCurrentStream(device, if (stream.handle == null) null else stream.*) catch |err| return failure(err);
        },
        .stream_id => return py.PyLong_FromVoidPtr((Stream.get(a) orelse return null).handle),
        .stream_priority => return pyz.integer((Stream.get(a) orelse return null).priority() catch |err| return failure(err)),
        .stream_query => return py.PyBool_FromLong(@intFromBool((Stream.get(a) orelse return null).query() catch |err| return failure(err))),
        .stream_sync => (Stream.get(a) orelse return null).synchronize() catch |err| return failure(err),
        .stream_wait => (Stream.get(a) orelse return null).wait((Event.get(b) orelse return null).snapshot()) catch |err| return failure(err),
        .stream_join => (Stream.get(a) orelse return null).join((Stream.get(b) orelse return null).*) catch |err| return failure(err),
        .new_event => {
            const timing = py.PyObject_IsTrue(a);
            if (timing < 0) return null;
            return Event.own(.{ .event = scope.newEvent(.{ .timing = timing != 0 }) catch |err| return failure(err) });
        },
        .event_record => (Event.get(a) orelse return null).record((Stream.get(b) orelse return null).*) catch |err| return failure(err),
        .event_query => return py.PyBool_FromLong(@intFromBool((Event.get(a) orelse return null).snapshot().query() catch |err| return failure(err))),
        .event_sync => (Event.get(a) orelse return null).snapshot().synchronize() catch |err| return failure(err),
        .event_elapsed => {
            const ms = (Event.get(a) orelse return null).snapshot().elapsedMs((Event.get(b) orelse return null).snapshot()) catch |err| return failure(err);
            return py.PyFloat_FromDouble(ms orelse return pyz.fail(py.PyExc_RuntimeError, "CUDA event is not ready"));
        },
    }
    return none();
}

fn resetPeak(_: Obj, _: Obj) callconv(.c) Obj {
    cuda.memory.resetPeak();
    return none();
}

pub const methods = [_]py.PyMethodDef{
    pyz.noArgs("_cuda_reset_peak_memory_stats", resetPeak, "Reset CUDA memory peaks across all devices."),
    pyz.noArgs("_cuda_graph_begin", graphBegin, "Begin thread-local capture."),
    pyz.unaryMethod("_cuda_graph_end", graphEnd, "Finish or abort capture."),
    pyz.unaryMethod("_cuda_graph_replay", graphReplay, "Launch a captured graph."),
    pyz.noArgs("_cuda_graph_capturing", graphCapturing, "Return the capture state."),
    .{ .ml_name = "_cuda_nvtx", .ml_meth = nvtx, .ml_flags = py.METH_VARARGS },
    pyz.noArgs("_cuda_device_count", deviceCount, "Return the number of visible CUDA devices."),
    pyz.noArgs("_cuda_current_device", currentDevice, "Return the selected CUDA ordinal."),
    .{ .ml_name = "_cuda", .ml_meth = control, .ml_flags = py.METH_VARARGS },
};

extern fn arvon_nvtx_push(label: [*:0]const u8) c_int;
extern fn arvon_nvtx_pop() c_int;
extern fn arvon_nvtx_mark(label: [*:0]const u8) void;

fn nvtx(_: Obj, args: Obj) callconv(.c) Obj {
    var op: [*c]const u8 = null;
    var label: [*c]const u8 = "";
    if (py.PyArg_ParseTuple(args, "s|s:_cuda_nvtx", &op, &label) == 0) return null;
    if (std.mem.eql(u8, std.mem.span(op), "push")) return pyz.integer(arvon_nvtx_push(label));
    if (std.mem.eql(u8, std.mem.span(op), "pop")) return pyz.integer(arvon_nvtx_pop());
    if (!std.mem.eql(u8, std.mem.span(op), "mark")) return pyz.fail(py.PyExc_ValueError, "unknown NVTX operation");
    arvon_nvtx_mark(label);
    return none();
}

const Graph = struct {
    index: u32,
    capture: cuda.Stream.Capture,
    // One strong Python reference per allocation. Aliases share a fence.
    refs: Obj,
    buffers: std.ArrayList(core.device.Buffer) = .empty,

    fn deinit(self: *Graph) void {
        self.capture.deinit();
        self.buffers.deinit(allocator);
        pyz.decref(self.refs);
    }

    fn launch(self: *Graph) !void {
        const mutex = &@import("../storage.zig").device_mutex;
        mutex.lock();
        defer mutex.unlock();
        const scope = try cuda.Scope.enter(self.index);
        defer scope.exit();
        const stream = try scope.currentStream();
        for (self.buffers.items) |buf| try buf.waitStream(stream);
        try self.capture.launch(stream);
        errdefer stream.synchronize() catch {};
        for (self.buffers.items) |buf| try buf.recordStream(stream);
    }
};

const GraphCapsule = Capsule(Graph, "arvon.cuda.Graph");
threadlocal var active: ?Graph = null;

pub fn captureTensor(obj: Obj) bool {
    const graph = if (active) |*g| g else return true;
    if (obj == null or !Tensor.isTensor(obj)) return true;
    const buf = Tensor.buffer(obj);
    if (Tensor.header(obj).storage.source != .owned or buf == null or buf.?.location != .cuda or buf.?.location.cuda != graph.index or buf.?.cuda_fence == null) {
        _ = pyz.fail(py.PyExc_RuntimeError, "graph capture requires owned CUDA tensors on the capture device");
        return false;
    }
    for (graph.buffers.items) |existing| if (existing.cuda_fence == buf.?.cuda_fence) return true;
    if (py.PyList_Append(graph.refs, obj) != 0) return false;
    graph.buffers.append(allocator, buf.?) catch {
        _ = py.PyErr_NoMemory();
        return false;
    };
    return true;
}

fn graphBegin(_: Obj, _: Obj) callconv(.c) Obj {
    if (active != null) return pyz.fail(py.PyExc_RuntimeError, "nested CUDA graph capture is not supported");
    const index = cuda.currentDevice();
    const scope = cuda.Scope.enter(index) catch |err| return failure(err);
    defer scope.exit();
    const stream = scope.currentStream() catch |err| return failure(err);
    if (stream.handle == null) return pyz.fail(py.PyExc_RuntimeError, "graph capture requires a non-default CUDA stream");
    const refs = py.PyList_New(0);
    if (refs == null) return null;
    const capture = cuda.Stream.Capture.begin(stream) catch |err| {
        pyz.decref(refs);
        return failure(err);
    };
    active = .{ .index = index, .capture = capture, .refs = refs };
    cuda.capturing = true;
    return none();
}

fn graphEnd(_: Obj, commit: Obj) callconv(.c) Obj {
    var graph = active orelse return pyz.fail(py.PyExc_RuntimeError, "no CUDA graph capture on this thread");
    active = null;
    cuda.capturing = false;
    defer @import("../storage.zig").Storage.flushDeferred();
    const save = commit == @as(Obj, @ptrCast(&py._Py_TrueStruct));
    graph.capture.end(save) catch |err| {
        graph.deinit();
        return failure(err);
    };
    if (!save or graph.buffers.items.len == 0) {
        graph.deinit();
        return if (save) pyz.fail(py.PyExc_RuntimeError, "no CUDA tensor operations were captured") else none();
    }
    return GraphCapsule.own(graph);
}

fn graphReplay(_: Obj, obj: Obj) callconv(.c) Obj {
    if (active != null) return pyz.fail(py.PyExc_RuntimeError, "cannot replay during CUDA graph capture");
    const graph = GraphCapsule.get(obj) orelse return null;
    graph.launch() catch |err| return failure(err);
    return none();
}

fn graphCapturing(_: Obj, _: Obj) callconv(.c) Obj {
    return py.PyBool_FromLong(@intFromBool(active != null));
}
