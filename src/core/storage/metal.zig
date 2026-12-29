//! Shared Metal buffers. Only the default device is exposed. The process owns
//! one device and queue. Command submission must complete before host access.
const std = @import("std");
const builtin = @import("builtin");
const device = @import("../device.zig");
const External = @import("../storage.zig").External;
const Error = device.Error;
const Id = *anyopaque;

const Runtime = struct {
    metal: std.DynLib,
    objc: std.DynLib,
    mps: ?std.DynLib,
    getClass: *const fn ([*:0]const u8) callconv(.c) ?Id,
    selector: *const fn ([*:0]const u8) callconv(.c) Id,
    dispatch: *const anyopaque,
    gpu: Id,
    queue: Id,

    fn load() Error!Runtime {
        var objc = std.DynLib.open("/usr/lib/libobjc.A.dylib") catch return error.MetalUnavailable;
        errdefer objc.close();
        var metal = std.DynLib.open("/System/Library/Frameworks/Metal.framework/Metal") catch return error.MetalUnavailable;
        errdefer metal.close();
        const defaultDevice = metal.lookup(*const fn () callconv(.c) ?Id, "MTLCreateSystemDefaultDevice") orelse return error.MetalUnavailable;
        var result = Runtime{
            .objc = objc,
            .metal = metal,
            .mps = null,
            .getClass = objc.lookup(@FieldType(Runtime, "getClass"), "objc_getClass") orelse return error.MetalUnavailable,
            .selector = objc.lookup(@FieldType(Runtime, "selector"), "sel_registerName") orelse return error.MetalUnavailable,
            .dispatch = objc.lookup(*const anyopaque, "objc_msgSend") orelse return error.MetalUnavailable,
            .gpu = defaultDevice() orelse return error.MetalUnavailable,
            .queue = undefined,
        };
        errdefer result.message(void, result.gpu, "release", .{});
        result.queue = result.message(?Id, result.gpu, "newCommandQueue", .{}) orelse return error.MetalFailure;
        result.mps = std.DynLib.open("/System/Library/Frameworks/MetalPerformanceShaders.framework/MetalPerformanceShaders") catch null;
        return result;
    }

    fn message(self: *const Runtime, comptime Return: type, target: Id, name: [:0]const u8, args: anytype) Return {
        const values = .{ target, self.selector(name.ptr) } ++ args;
        const types = comptime blk: {
            var types: [values.len]type = undefined;
            for (&types, 0..) |*t, i| t.* = @TypeOf(values[i]);
            break :blk types;
        };
        const Function = @Fn(&types, &@as([types.len]std.lang.Type.Fn.ParamAttributes, @splat(.{})), Return, .{ .@"callconv" = .c });
        const msg: *const Function = @ptrCast(@alignCast(self.dispatch));
        return @call(.auto, msg, values);
    }
};

var runtime: Runtime = undefined;
var lock: std.atomic.Mutex = .unlocked;
var ready: std.atomic.Value(bool) = .init(false);

fn require(index: u32) Error!void {
    if (builtin.os.tag != .macos or !builtin.link_libc or index != 0) return error.MetalUnavailable;
    if (ready.load(.acquire)) return;
    while (!lock.tryLock()) std.atomic.spinLoopHint();
    defer lock.unlock();
    if (!ready.load(.acquire)) {
        runtime = try Runtime.load();
        ready.store(true, .release);
    }
}

pub fn gpu(index: u32) Error!Id {
    try require(index);
    return runtime.gpu;
}

pub fn queue(index: u32) Error!Id {
    try require(index);
    return runtime.queue;
}

pub fn getClass(name: [:0]const u8) ?Id {
    require(0) catch return null;
    return runtime.getClass(name.ptr);
}

pub fn send(comptime Return: type, target: Id, name: [:0]const u8, args: anytype) Return {
    std.debug.assert(ready.load(.acquire));
    return runtime.message(Return, target, name, args);
}

pub fn bytes(buf: device.Buffer) Error![*]u8 {
    try require(buf.location.metal);
    return send(?[*]u8, buf.handle, "contents", .{}) orelse error.MetalFailure;
}

pub const MetalStorage = struct {
    buffer: device.Buffer,
    external: ?External = null,

    pub fn allocate(index: u32, size: usize) Error!MetalStorage {
        const dev = try gpu(index);
        const ptr = send(?Id, dev, "newBufferWithLength:options:", .{ @max(size, 1), @as(usize, 0) }) orelse return error.OutOfMemory;
        return .{ .buffer = .{ .location = .{ .metal = index }, .handle = ptr, .size = size } };
    }

    pub fn writable(self: *const MetalStorage) bool {
        return if (self.external) |foreign| foreign.writable else true;
    }

    pub fn deinit(self: *MetalStorage) void {
        if (self.external) |foreign| return foreign.release();
        send(void, self.buffer.handle, "release", .{});
    }
};
