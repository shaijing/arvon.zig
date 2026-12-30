const std = @import("std");
const cuda = @import("cuda.zig");
const abi = @import("cuda/api.zig");
const testing = std.testing;

test "CUDA queries distinguish incomplete work from a failed submission" {
    try testing.expect(try abi.ready(0));
    try testing.expect(!try abi.ready(600));
    try testing.expectError(error.OutOfMemory, abi.ready(2));
    try testing.expectError(error.CudaFailure, abi.ready(700));
}

fn current() !cuda.Scope {
    return cuda.Scope.current() catch |err| switch (err) {
        error.CudaUnavailable => error.SkipZigTest,
        else => err,
    };
}

test "CUDA launch dimensions reject empty, overflowing and oversized launches" {
    try testing.expectError(error.InvalidLaunch, cuda.LaunchConfig.forElements(0));
    const config = try cuda.LaunchConfig.forElements(257);
    try testing.expectEqual([3]u32{ 2, 1, 1 }, config.grid);
    try config.validate();
    var invalid = config;
    invalid.block = .{ 1024, 2, 1 };
    try testing.expectError(error.InvalidLaunch, invalid.validate());
    invalid.block = .{ 1, 1, 65 };
    try testing.expectError(error.InvalidLaunch, invalid.validate());
    invalid.block = .{ 1, 1, 0 };
    try testing.expectError(error.InvalidLaunch, invalid.validate());
}

test "CUDA protects handles across contexts on the same device and restores callers on cleanup" {
    const scope = try current();
    var lib = try std.DynLib.open("libcuda.so.1");
    defer lib.close();
    const create = lib.lookup(*const fn (*abi.Handle, c_uint, c_int) callconv(.c) c_int, "cuCtxCreate_v2") orelse return error.SkipZigTest;
    const destroy = lib.lookup(*const fn (abi.Handle) callconv(.c) c_int, "cuCtxDestroy_v2") orelse return error.SkipZigTest;
    var original = try scope.newStream(.{});
    defer original.deinit();
    var event = try original.recordEvent(.{});
    defer event.deinit();
    var module = try scope.loadModule(ptx);
    defer module.deinit();
    const kernel = try module.function("noop");
    var disposable = try scope.newStream(.{});
    var retired = false;
    defer if (!retired) disposable.deinit();
    {
        var alt: abi.Handle = undefined;
        try abi.check(create(&alt, 0, @intCast(scope.index)));
        defer _ = destroy(alt);
        var foreign = try scope.newStream(.{});
        defer foreign.deinit();
        try testing.expectError(error.DeviceMismatch, original.query());
        try testing.expectError(error.DeviceMismatch, foreign.wait(event));
        try testing.expectError(error.DeviceMismatch, module.function("noop"));
        try testing.expectError(error.DeviceMismatch, kernel.launchRaw(foreign, try cuda.LaunchConfig.forElements(1), &.{}));
        disposable.deinit();
        retired = true;
        try foreign.synchronize();
    }
    try original.synchronize();
    try testing.expect(try event.query());
}

test "CUDA streams order asynchronous copies, forks, joins and timed events" {
    const scope = try current();
    var legacy = try scope.defaultStream();
    defer legacy.deinit();
    try testing.expect(legacy.handle == null and !legacy.owned);
    try testing.expectEqual(0, try legacy.priority());
    var parent = try scope.newStream(.{ .priority = -1 });
    defer parent.deinit();
    _ = try parent.priority();
    var alias = try scope.borrowStream(parent.handle);
    try testing.expect(!alias.owned);
    try testing.expectEqual(parent.handle, alias.handle);
    alias.deinit();
    var pending = try scope.newEvent(.{});
    defer pending.deinit();
    try testing.expectError(error.InvalidOperation, parent.wait(pending));

    const data = [_]u32{ 11, 12, 21, 22 };
    const n = @sizeOf(@TypeOf(data));
    var upload = try scope.allocatePinned(n);
    defer upload.deinit();
    var download = try scope.allocatePinned(n);
    defer download.deinit();
    @memcpy(upload.bytes, std.mem.asBytes(&data));
    const device = try scope.allocate(n);
    defer scope.free(device);
    var start = try parent.recordEvent(.{ .timing = true });
    defer start.deinit();
    try parent.zeroAsync(device, n);
    var child = try parent.fork();
    defer child.deinit();
    try child.copy2DAsync(device, 8, upload.bytes.ptr, 8, 4, 2, .upload);
    try testing.expectError(error.InvalidOperation, child.copy2DAsync(device, 2, &data, 8, 4, 2, .upload));
    try pending.record(child);
    try parent.wait(pending);
    try parent.copyAsync(download.bytes.ptr, device, n, .download);
    var end = try parent.recordEvent(.{ .timing = true });
    defer end.deinit();
    try end.synchronize();
    try testing.expect(try pending.query());
    try testing.expect(try parent.query());
    try testing.expect((try start.elapsedMs(end)).? >= 0);
    try testing.expectError(error.InvalidOperation, pending.elapsedMs(end));
    try testing.expectEqualSlices(u8, std.mem.asBytes(&[4]u32{ 11, 0, 21, 0 }), download.bytes);
    try legacy.join(parent);
    try legacy.synchronize();
}

// Compiled by the driver. Tests require neither nvcc nor a CUDA build dependency.
const ptx =
    \\.version 7.0
    \\.target sm_75
    \\.address_size 64
    \\.visible .global .align 4 .u32 bias;
    \\.visible .entry add_bias(.param .u64 dst, .param .u32 n) {
    \\    .reg .pred p;
    \\    .reg .u32 r<6>;
    \\    .reg .u64 d<3>;
    \\    ld.param.u64 d0, [dst];
    \\    ld.param.u32 r0, [n];
    \\    mov.u32 r1, %ctaid.x;
    \\    mov.u32 r2, %ntid.x;
    \\    mov.u32 r3, %tid.x;
    \\    mad.lo.u32 r4, r1, r2, r3;
    \\    setp.ge.u32 p, r4, r0;
    \\    @p bra done;
    \\    mul.wide.u32 d1, r4, 4;
    \\    add.u64 d2, d0, d1;
    \\    ld.global.u32 r5, [bias];
    \\    add.u32 r5, r5, r4;
    \\    st.global.u32 [d2], r5;
    \\done:
    \\    ret;
    \\}
    \\.visible .entry noop() { ret; }
;

test "CUDA PTX modules expose globals, validate arguments and launch on a stream" {
    const scope = try current();
    var stream = try scope.newStream(.{});
    defer stream.deinit();
    try testing.expectError(error.InvalidModule, scope.loadModule(&.{}));
    try testing.expectError(error.FileNotFound, scope.loadModuleFile("/nonexistent/arvon-absent.cubin"));
    var module = try scope.loadModule(ptx);
    defer module.deinit();
    try testing.expectError(error.SymbolNotFound, module.function("no_kernel"));
    try testing.expectError(error.SymbolNotFound, module.global("no_symbol"));
    const kernel = try module.function("add_bias");
    try testing.expect(try kernel.attribute(.max_threads_per_block) >= 256);
    const bias = try module.global("bias");
    try testing.expectEqual(4, bias.len);
    try testing.expectError(error.InvalidArguments, bias.writeAsync(stream, &.{1}));
    const value: u32 = 41;
    var observed: u32 = undefined;
    const count: u32 = 257;
    var result: [count]u32 = undefined;
    const device = try scope.allocate(@sizeOf(@TypeOf(result)));
    defer scope.free(device);
    const config = try cuda.LaunchConfig.forElements(count);
    const noop = try module.function("noop");
    try bias.writeAsync(stream, std.mem.asBytes(&value));
    try bias.readAsync(stream, std.mem.asBytes(&observed));
    if (kernel.api.cuFuncGetParamInfo != null) {
        try testing.expectError(error.InvalidArguments, kernel.launch(stream, config, .{device}));
        try testing.expectError(error.InvalidArguments, kernel.launch(stream, config, .{ device, @as(u64, count) }));
        try noop.launch(stream, config, .{});
        try kernel.launch(stream, config, .{ device, count });
        try stream.copyAsync(&result, device, @sizeOf(@TypeOf(result)), .download);
        try stream.synchronize();
        for (result, 0..) |x, i| try testing.expectEqual(value + i, x);
    }
    try stream.zeroAsync(device, @sizeOf(@TypeOf(result)));
    try kernel.launchRaw(stream, config, &.{ @ptrCast(&device), &count });
    try stream.copyAsync(&result, device, @sizeOf(@TypeOf(result)), .download);
    try stream.synchronize();
    try testing.expectEqual(value, observed);
    for (result, 0..) |x, i| try testing.expectEqual(value + i, x);
}
test "CUDA cache only reuses same-context exact-size blocks after release" {
    const scope = try current();
    cuda.memory.emptyCache();
    defer cuda.memory.emptyCache();
    const first = try cuda.memory.Block.allocate(scope, 4096);
    first.release();
    const id = first.contextId() orelse return error.SkipZigTest;
    try std.testing.expectEqual(4096, cuda.memory.stats().cached_bytes);
    try std.testing.expectError(error.DeviceMismatch, scope.canEnqueue(&.{id +% 1}));
    try std.testing.expect(!try scope.canEnqueue(&.{ id, null }));
    const different = try cuda.memory.Block.allocate(scope, 2048);
    defer different.release();
    try std.testing.expect(different.ptr != first.ptr);
    const same = try cuda.memory.Block.allocate(scope, 4096);
    defer same.release();
    try std.testing.expectEqual(first.ptr, same.ptr);
    cuda.memory.emptyCache();
    try std.testing.expectEqual(0, cuda.memory.stats().cached_bytes);
    try scope.zero(same.ptr, same.size);
    try scope.synchronizeDefault();
}
