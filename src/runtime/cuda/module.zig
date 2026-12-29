//! CUDA driver modules. Functions and globals borrow their module. Keep the
//! module loaded through the last stream completion that references it.
const std = @import("std");
const allocator = @import("../../allocator.zig").allocator;
const abi = @import("api.zig");
const Stream = @import("stream.zig").Stream;
const Handle = abi.Handle;
pub const Error = abi.Error || error{ InvalidModule, SymbolNotFound, InvalidLaunch, InvalidArguments, FileNotFound };

fn loaded(status: abi.Status) Error!void {
    switch (status) {
        200, 209, 218, 222 => return error.InvalidModule,
        301 => return error.FileNotFound,
        else => try abi.check(status),
    }
}

fn symbol(status: abi.Status) Error!void {
    if (status == 500) return error.SymbolNotFound;
    try abi.check(status);
}

fn validName(name: [:0]const u8) bool {
    return name.len != 0 and std.mem.indexOfScalar(u8, name, 0) == null;
}

pub const Module = struct {
    context: abi.Context,
    api: *const abi.Modules,
    handle: Handle,

    fn init(api: *const abi.Api, index: u32) Error!Module {
        const ctx = try abi.Context.capture(api, index);
        const ops = if (ctx.driver.modules) |*m| m else return error.CudaUnavailable;
        return .{ .context = ctx, .api = ops, .handle = undefined };
    }

    /// Pass a complete, trusted image. cuModuleLoadData reads the length
    /// from binary headers and expects a trailing NUL for PTX source.
    pub fn load(api: *const abi.Api, index: u32, image: []const u8) Error!Module {
        if (image.len == 0) return error.InvalidModule;
        var module = try init(api, index);
        const data = try allocator.dupeSentinel(u8, image, 0);
        defer allocator.free(data);
        try loaded(module.api.cuModuleLoadData(&module.handle, data.ptr));
        return module;
    }

    pub fn loadFile(api: *const abi.Api, index: u32, path: [:0]const u8) Error!Module {
        if (!validName(path)) return error.InvalidModule;
        var module = try init(api, index);
        try loaded(module.api.cuModuleLoad(&module.handle, path.ptr));
        return module;
    }

    pub fn deinit(self: *Module) void {
        self.context.destroy(self.handle, self.api.cuModuleUnload);
        self.* = undefined;
    }

    pub fn function(self: Module, name: [:0]const u8) Error!Function {
        if (!validName(name)) return error.SymbolNotFound;
        try self.context.checkCurrent();
        var handle: Handle = undefined;
        try symbol(self.api.cuModuleGetFunction(&handle, self.handle, name.ptr));
        return .{ .context = self.context, .api = self.api, .handle = handle };
    }

    pub fn global(self: Module, name: [:0]const u8) Error!Global {
        if (!validName(name)) return error.SymbolNotFound;
        try self.context.checkCurrent();
        var address: u64 = undefined;
        var bytes: usize = undefined;
        try symbol(self.api.cuModuleGetGlobal_v2(&address, &bytes, self.handle, name.ptr));
        if (address == 0 or address > std.math.maxInt(usize)) return error.CudaFailure;
        return .{ .context = self.context, .ptr = @ptrFromInt(@as(usize, @intCast(address))), .len = bytes };
    }
};

pub const Global = struct {
    context: abi.Context,
    ptr: [*]u8,
    len: usize,

    pub fn writeAsync(self: Global, stream: Stream, data: []const u8) Error!void {
        if (!self.context.same(stream.context)) return error.DeviceMismatch;
        if (data.len != self.len) return error.InvalidArguments;
        try stream.copyAsync(self.ptr, data.ptr, data.len, .upload);
    }

    pub fn readAsync(self: Global, stream: Stream, data: []u8) Error!void {
        if (!self.context.same(stream.context)) return error.DeviceMismatch;
        if (data.len != self.len) return error.InvalidArguments;
        try stream.copyAsync(data.ptr, self.ptr, data.len, .download);
    }
};

pub const LaunchConfig = struct {
    grid: [3]u32,
    block: [3]u32,
    shared_bytes: u32 = 0,

    pub fn forElements(n: usize) Error!LaunchConfig {
        if (n == 0) return error.InvalidLaunch;
        const blocks = (n - 1) / 256 + 1;
        if (blocks > std.math.maxInt(i32)) return error.InvalidLaunch;
        return .{ .grid = .{ @intCast(blocks), 1, 1 }, .block = .{ 256, 1, 1 } };
    }

    /// Reject impossible configurations before submitting. The driver also
    /// checks per-kernel register, shared memory and device constraints.
    pub fn validate(self: LaunchConfig) Error!void {
        if (self.grid[0] > std.math.maxInt(i32) or self.grid[1] > 65535 or self.grid[2] > 65535 or self.block[2] > 64)
            return error.InvalidLaunch;
        var threads: u32 = 1;
        for (self.grid, self.block) |g, b| {
            if (g == 0 or b == 0 or b > 1024 / threads) return error.InvalidLaunch;
            threads *= b;
        }
    }
};

pub const Function = struct {
    context: abi.Context,
    api: *const abi.Modules,
    handle: Handle,

    pub const Attribute = enum(c_int) {
        max_threads_per_block = 0,
        static_shared_bytes = 1,
        constant_bytes = 2,
        local_bytes = 3,
        registers = 4,
        max_dynamic_shared_bytes = 8,
    };

    pub fn attribute(self: Function, key: Attribute) Error!c_int {
        try self.context.checkCurrent();
        var result: c_int = undefined;
        try abi.check(self.api.cuFuncGetAttribute(&result, @backingInt(key), self.handle));
        return result;
    }

    /// Launch with a Zig tuple of device pointers and explicitly sized values.
    /// The driver copies the argument values before returning. Their pointees
    /// must remain live until execution completes. Width checks cannot prove
    /// pointer provenance, buffer extents or the semantics of the kernel.
    pub fn launch(self: Function, stream: Stream, config: LaunchConfig, args: anytype) Error!void {
        const fields = @typeInfo(@TypeOf(args)).@"struct";
        if (!fields.is_tuple and fields.field_types.len != 0) @compileError("expected a CUDA argument tuple");
        try self.validate(stream, config);
        const info = self.api.cuFuncGetParamInfo orelse return error.CudaUnavailable;
        const n = fields.field_types.len;
        var offset: usize = undefined;
        var width: usize = undefined;
        if (self.api.cuFuncGetParamCount) |count| {
            var expected: usize = undefined;
            try abi.check(count(self.handle, &expected));
            if (expected != n) return error.InvalidArguments;
        } else {
            // Older drivers expose parameter widths but no count. The first
            // out-of-range index must return CUDA_ERROR_INVALID_VALUE.
            const status = info(self.handle, n, &offset, &width);
            if (status == 0) return error.InvalidArguments;
            if (status != 1) return error.CudaFailure;
        }
        var values: @Tuple(fields.field_types) = undefined;
        var params: [n]*const anyopaque = undefined;
        inline for (fields.field_types, 0..) |T, i| {
            const valid = comptime switch (@typeInfo(T)) {
                .int => |v| v.bits == 8 or v.bits == 16 or v.bits == 32 or v.bits == 64,
                .float => |v| v.bits == 16 or v.bits == 32 or v.bits == 64,
                .pointer => |p| p.size != .slice,
                .@"struct" => |s| s.layout == .@"extern",
                else => false,
            };
            if (!valid) @compileError("unsupported CUDA parameter " ++ @typeName(T) ++ ", use a sized scalar, pointer or extern struct");
            const status = info(self.handle, i, &offset, &width);
            if (status == 1) return error.InvalidArguments;
            try abi.check(status);
            if (width != @sizeOf(T)) return error.InvalidArguments;
            values[i] = args[i];
            params[i] = @ptrCast(&values[i]);
        }
        try self.submit(stream, config, &params);
    }

    /// Unchecked kernel ABI, including on drivers without parameter metadata.
    /// Supply one host address per kernel parameter, each pointing to storage
    /// of the exact width expected by the loaded function.
    pub fn launchRaw(self: Function, stream: Stream, config: LaunchConfig, params: []const *const anyopaque) Error!void {
        try self.validate(stream, config);
        try self.submit(stream, config, params);
    }

    fn validate(self: Function, stream: Stream, config: LaunchConfig) Error!void {
        if (!self.context.same(stream.context)) return error.DeviceMismatch;
        try self.context.checkCurrent();
        try config.validate();
    }

    fn submit(self: Function, stream: Stream, config: LaunchConfig, params: []const *const anyopaque) Error!void {
        const g = config.grid;
        const b = config.block;
        const status = self.api.cuLaunchKernel(self.handle, g[0], g[1], g[2], b[0], b[1], b[2], config.shared_bytes, stream.handle, if (params.len == 0) null else params.ptr, null);
        if (status == 1 or status == 701) return error.InvalidLaunch;
        try abi.check(status);
    }
};
