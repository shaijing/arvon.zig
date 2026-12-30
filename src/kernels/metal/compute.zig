//! Process-owned compute pipelines for the runtime's single default GPU.
const std = @import("std");
const metal = @import("../../runtime/metal.zig");
const send = metal.send;
const Error = @import("../../core/device.zig").Error;
const frontend = @import("../../dispatch/registry.zig");
const Id = *anyopaque;

const source = blk: {
    @setEvalBranchQuota(20000);
    var ids: []const u8 = "";
    for (frontend.operators) |op| {
        ids = ids ++ std.fmt.comptimePrint("#define OP_{s} {d}\n", .{ @tagName(op), @backingInt(op) });
    }
    break :blk ids ++ @embedFile("tensor.metal");
};

pub fn pool() Error!Id {
    const cls = metal.getClass("NSAutoreleasePool") orelse return error.MetalUnavailable;
    return send(?Id, cls, "new", .{}) orelse error.OutOfMemory;
}

pub fn finish(command: Id) Error!void {
    send(void, command, "commit", .{});
    send(void, command, "waitUntilCompleted", .{});
    if (send(usize, command, "status", .{}) != 4) return error.MetalFailure;
}

fn string(value: [:0]const u8) Error!Id {
    const cls = metal.getClass("NSString") orelse return error.MetalUnavailable;
    return send(?Id, cls, "stringWithUTF8String:", .{value.ptr}) orelse error.OutOfMemory;
}

fn compile(gpu: Id) Error!Id {
    const cls = metal.getClass("MTLCompileOptions") orelse return error.MetalUnavailable;
    const options = send(?Id, cls, "new", .{}) orelse return error.OutOfMemory;
    defer send(void, options, "release", .{});
    send(void, options, "setFastMathEnabled:", .{false});
    var diagnostic: ?Id = null;
    return send(?Id, gpu, "newLibraryWithSource:options:error:", .{ try string(source), options, &diagnostic }) orelse {
        if (diagnostic) |err| {
            const desc = send(Id, err, "localizedDescription", .{});
            std.log.err("Metal compiler: {s}", .{send([*:0]const u8, desc, "UTF8String", .{})});
        }
        return error.MetalFailure;
    };
}

var lock: std.atomic.Mutex = .unlocked;
var library: ?Id = null;
pub const Function = enum { pointwise, reduction, checked };
var pipelines: [std.meta.tags(Function).len]?Id = @splat(null);

pub fn pipeline(gpu: Id, kernel: Function) Error!Id {
    while (!lock.tryLock()) std.atomic.spinLoopHint();
    defer lock.unlock();
    const slot = &pipelines[@backingInt(kernel)];
    if (slot.*) |state| return state;
    if (library == null) library = try compile(gpu);
    const name = try string(@tagName(kernel));
    const function = send(?Id, library.?, "newFunctionWithName:", .{name}) orelse return error.MetalFailure;
    defer send(void, function, "release", .{});
    const state = send(?Id, gpu, "newComputePipelineStateWithFunction:error:", .{ function, @as(?*Id, null) }) orelse return error.MetalFailure;
    slot.* = state;
    return state;
}

pub const Size = extern struct { width: usize, height: usize = 1, depth: usize = 1 };
