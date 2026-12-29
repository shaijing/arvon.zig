//! In-memory CUDA C++ compilation. NVRTC works without a CUDA device.
//! The caller owns returned PTX, cubin and diagnostic buffers.
const std = @import("std");
const loader = @import("loader.zig");
const bindings = @import("bindings.zig");
const Handle = @import("api.zig").Handle;

pub const Error = loader.Error || error{ InvalidSource, InvalidOptions, CompileFailed, CompilationRequired, NoOutput, CompilerFailure, OutOfMemory };
pub const Program = struct {
    api: *const bindings.Nvrtc,
    handle: Handle,
    compiled: bool = false,

    pub fn init(source: [:0]const u8, name: [:0]const u8) Error!Program {
        if (source.len == 0 or std.mem.indexOfScalar(u8, source, 0) != null or std.mem.indexOfScalar(u8, name, 0) != null)
            return error.InvalidSource;
        const api = try bindings.get(.nvrtc);
        var handle: Handle = undefined;
        if (api.nvrtcCreateProgram(&handle, source.ptr, name.ptr, 0, null, null) != 0) return error.CompilerFailure;
        return .{ .api = api, .handle = handle };
    }

    pub fn deinit(self: *Program) void {
        _ = self.api.nvrtcDestroyProgram(&self.handle);
        self.* = undefined;
    }

    pub fn compile(self: *Program, options: []const [*:0]const u8) Error!void {
        self.compiled = false;
        const count = std.math.cast(c_int, options.len) orelse return error.InvalidOptions;
        switch (self.api.nvrtcCompileProgram(self.handle, count, if (count == 0) null else options.ptr)) {
            0 => self.compiled = true,
            5 => return error.InvalidOptions,
            6 => return error.CompileFailed,
            else => return error.CompilerFailure,
        }
    }

    fn text(self: Program, allocator: std.mem.Allocator, comptime diagnostic: bool) Error![:0]u8 {
        const size = if (diagnostic) self.api.nvrtcGetProgramLogSize else self.api.nvrtcGetPTXSize;
        const read = if (diagnostic) self.api.nvrtcGetProgramLog else self.api.nvrtcGetPTX;
        var n: usize = 0;
        if (size(self.handle, &n) != 0) return error.CompilerFailure;
        if (n == 0) return error.NoOutput;
        const data = try allocator.allocSentinel(u8, n - 1, 0);
        errdefer allocator.free(data);
        if (read(self.handle, data.ptr) != 0) return error.CompilerFailure;
        return data;
    }

    pub fn log(self: Program, allocator: std.mem.Allocator) Error![:0]u8 {
        return self.text(allocator, true);
    }

    pub fn ptx(self: Program, allocator: std.mem.Allocator) Error![:0]u8 {
        if (!self.compiled) return error.CompilationRequired;
        return self.text(allocator, false);
    }

    /// Compiling for a virtual compute_XX architecture only produces PTX.
    pub fn cubin(self: Program, allocator: std.mem.Allocator) Error![]u8 {
        if (!self.compiled) return error.CompilationRequired;
        const size = self.api.nvrtcGetCUBINSize orelse return error.MissingSymbol;
        const read = self.api.nvrtcGetCUBIN orelse return error.MissingSymbol;
        var n: usize = 0;
        if (size(self.handle, &n) != 0) return error.CompilerFailure;
        if (n == 0) return error.NoOutput;
        const data = try allocator.alloc(u8, n);
        errdefer allocator.free(data);
        if (read(self.handle, data.ptr) != 0) return error.CompilerFailure;
        return data;
    }
};
