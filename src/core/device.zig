//! Physical placement, scoped device selection and explicit synchronous
//! transfers. Device memory is opaque to CPU kernels and Python buffers.
const std = @import("std");
const Layout = @import("layout.zig").Layout;
const Host = @import("view.zig").View(.cpu);
const storage = @import("storage.zig");
const cuda_api = @import("storage/cuda.zig");
const metal_api = @import("storage/metal.zig");
const memory = @import("../allocator.zig");

pub const Error = error{ CudaUnavailable, CudaFailure, MetalUnavailable, MetalFailure, DeviceMismatch, InvalidOperation, Overflow, OutOfMemory };
pub const DeviceLocation = union(enum) {
    cpu,
    cuda: u32,
    metal: u32,

    pub fn eql(self: DeviceLocation, other: DeviceLocation) bool {
        return std.meta.eql(self, other);
    }

    pub fn parse(name: []const u8) ?DeviceLocation {
        if (std.mem.eql(u8, name, "cpu")) return .cpu;
        var parts = std.mem.splitScalar(u8, name, ':');
        const kind = parts.first();
        const index = if (parts.next()) |value| blk: {
            for (value) |c| if (!std.ascii.isDigit(c)) return null;
            break :blk std.fmt.parseInt(u31, value, 10) catch return null;
        } else 0;
        if (parts.next() != null) return null;
        if (std.mem.eql(u8, kind, "cuda")) return .{ .cuda = index };
        if (std.mem.eql(u8, kind, "metal")) return .{ .metal = index };
        return null;
    }
};

/// The size of an external allocation is the span guaranteed by the imported
/// layout. Only the specified elements (not any holes) may be accessed.
pub const Buffer = struct {
    location: DeviceLocation,
    handle: *anyopaque,
    size: usize,
    writable: bool = true,

    pub fn span(view: *const Layout) Error!usize {
        if (view.len() == 0) return 0;
        var lo: i128 = view.offset;
        var hi = lo + view.dtype.width();
        if (lo < 0 or hi > std.math.maxInt(isize)) return error.Overflow;
        for (view.dims(), 0..) |d, axis| {
            const delta = @as(i128, view.strides[axis]) * (d - 1);
            lo += @min(delta, 0);
            hi += @max(delta, 0);
            if (lo < 0 or hi > std.math.maxInt(isize)) return error.Overflow;
        }
        return std.math.cast(usize, hi) orelse error.Overflow;
    }

    pub fn host(view: Host) Error!Buffer {
        return .{ .location = .cpu, .handle = @ptrCast(@constCast(view.data)), .size = try span(view.layout), .writable = view.writable };
    }

    pub fn validate(self: Buffer, view: *const Layout) Error!void {
        if (try span(view) > self.size) return error.InvalidOperation;
    }

    fn address(self: Buffer) Error![*]u8 {
        return if (self.location == .metal) metal_api.bytes(self) else @ptrCast(self.handle);
    }
};

pub const Scope = struct {
    cuda: ?cuda_api.Scope = null,

    pub fn exit(self: Scope) void {
        if (self.cuda) |active| active.exit();
    }
};

/// Coalesce a common contiguous suffix and one regular pitch. CUDA can
/// pack transposed matrices with one 2D copy per row, not one per element.
pub const CopyRun = struct {
    items: usize,
    bytes: usize,
    rows: usize = 1,
    dst_pitch: usize = 0,
    src_pitch: usize = 0,

    fn init(out: *const Layout, in: *const Layout, cuda: bool) CopyRun {
        const width = in.dtype.width();
        if (out.isContiguous() and in.isContiguous()) return .{ .items = in.len(), .bytes = in.nbytes() };
        var run = CopyRun{ .items = 1, .bytes = width };
        if (!std.mem.eql(isize, out.dims(), in.dims())) return run;
        var axis = in.shape.rank;
        while (axis > 0) {
            axis -= 1;
            const n: usize = @intCast(in.shape.axes[axis]);
            if (n == 1) continue;
            const src = in.strides[axis];
            const dst = out.strides[axis];
            if (src == run.bytes and dst == run.bytes) {
                run.items *= n;
                run.bytes *= n;
                continue;
            }
            if (cuda and src >= run.bytes and dst >= run.bytes and @max(src, dst) <= std.math.maxInt(c_int)) {
                run.src_pitch = @intCast(src);
                run.dst_pitch = @intCast(dst);
                run.rows = n;
                run.items *= n;
            }
            break;
        }
        return run;
    }
};

pub const Device = struct {
    location: DeviceLocation,

    pub fn enter(self: Device) Error!Scope {
        switch (self.location) {
            .cpu => {},
            .cuda => |id| return .{ .cuda = try cuda_api.Scope.enter(id) },
            .metal => |id| _ = try metal_api.gpu(id),
        }
        return .{};
    }

    pub fn synchronize(self: Device) Error!void {
        const scope = try self.enter();
        defer scope.exit();
        if (scope.cuda) |active| try active.synchronize();
        // The Metal implementation waits for completion at submission.
    }

    pub fn metalDevice(self: Device) Error!*anyopaque {
        if (self.location != .metal) return error.DeviceMismatch;
        return metal_api.gpu(self.location.metal);
    }

    pub fn metalQueue(self: Device) Error!*anyopaque {
        if (self.location != .metal) return error.DeviceMismatch;
        return metal_api.queue(self.location.metal);
    }

    pub fn allocate(self: Device, size: usize) Error!storage.Storage {
        return switch (self.location) {
            .cpu => storage.Storage.allocate(memory.allocator, size),
            .cuda => |id| .{ .cuda = try storage.CudaStorage.allocate(id, size) },
            .metal => |id| .{ .metal = try storage.MetalStorage.allocate(id, size) },
        };
    }

    /// Copy in logical order. The caller provides independent buffers and a
    /// validated writable destination; contiguous trailing axes coalesce.
    pub fn copy(self: Device, dst: Buffer, out: *const Layout, src: Buffer, in: *const Layout) Error!void {
        if (!dst.writable or out.hasInternalOverlap() or out.dtype != in.dtype or out.len() != in.len()) return error.InvalidOperation;
        if (!self.location.eql(dst.location) and dst.location != .cpu) return error.DeviceMismatch;
        if (!self.location.eql(src.location) and src.location != .cpu) return error.DeviceMismatch;
        if (dst.location == .cpu and src.location == .cpu and self.location != .cpu) return error.DeviceMismatch;
        try dst.validate(out);
        try src.validate(in);
        if (in.len() == 0) return;
        const scope = try self.enter();
        defer scope.exit();
        const to = try dst.address();
        const from = try src.address();
        const direction: cuda_api.Copy = if (src.location == .cpu) .upload else if (dst.location == .cpu) .download else .local;
        const run = CopyRun.init(out, in, scope.cuda != null);
        var i: usize = 0;
        while (i < in.len()) : (i += run.items) {
            const dest = to + @as(usize, @intCast(out.position(i)));
            const source = from + @as(usize, @intCast(in.position(i)));
            if (scope.cuda) |active| {
                try active.copy(dest, source, run, direction);
            } else {
                @memcpy(dest[0..run.bytes], source[0..run.bytes]);
            }
        }
        if (scope.cuda) |active| try active.synchronize();
    }
};

test "device copy respects negative strides and rejects incompatible buffers" {
    const cpu: Device = .{ .location = .cpu };
    const data = [_]i64{ 1, 2, 3, 4 };
    const input = Layout.vector(.int64, 4).slice(3, 4, -1);
    var values: [4]i64 = undefined;
    const output = Layout.vector(.int64, 4);
    const src = try Buffer.host(.{ .layout = &input, .data = std.mem.sliceAsBytes(&data).ptr });
    var dst = try Buffer.host(.{ .layout = &output, .data = std.mem.sliceAsBytes(&values).ptr, .writable = true });
    try cpu.copy(dst, &output, src, &input);
    try std.testing.expectEqualSlices(i64, &.{ 4, 3, 2, 1 }, &values);
    dst.writable = false;
    try std.testing.expectError(error.InvalidOperation, cpu.copy(dst, &output, src, &input));
    dst.writable = true;
    dst.size -= 1;
    try std.testing.expectError(error.InvalidOperation, cpu.copy(dst, &output, src, &input));
    dst.location = .{ .cuda = 0 };
    try std.testing.expectError(error.DeviceMismatch, cpu.copy(dst, &output, src, &input));
}

test "parse physical device locations" {
    try std.testing.expect(DeviceLocation.parse("cuda").?.eql(.{ .cuda = 0 }));
    try std.testing.expect(DeviceLocation.parse("metal:1").?.eql(.{ .metal = 1 }));
    for ([_][]const u8{ "", "gpu", "cpu:0", "cuda:", "cuda:-1", "metal:0:1" }) |s|
        try std.testing.expect(DeviceLocation.parse(s) == null);
}
