//! Physical placement, scoped device selection and stream-ordered
//! transfers. Host and externally owned buffers synchronize before return. Device memory is opaque to CPU kernels and Python buffers.
const std = @import("std");
const Layout = @import("layout.zig").Layout;
const resource = @import("resource.zig");
const storage = @import("storage.zig");
pub const transfer = @import("../runtime/cuda/transfer.zig");
const cuda_api = @import("../runtime/cuda.zig");
const metal_api = @import("../runtime/metal.zig");
const memory = @import("../allocator.zig");

pub const Error = resource.Error;
pub const DeviceLocation = resource.DeviceLocation;
pub const Buffer = @import("view.zig").Buffer;

fn address(buf: Buffer) Error![*]u8 {
    return if (buf.location == .metal) metal_api.bytes(buf) else @ptrCast(buf.handle);
}

pub const Scope = struct {
    cuda: ?cuda_api.Scope = null,

    pub fn exit(self: Scope) void {
        if (self.cuda) |active| active.exit();
    }
};

/// Coalesce a common contiguous suffix and one regular pitch. CUDA can
/// pack transposed matrices with one 2D copy per row.
pub const CopyRun = struct {
    items: usize,
    bytes: usize,
    rows: usize = 1,
    repeats: usize = 1,
    dst_pitch: usize = 0,
    src_pitch: usize = 0,

    fn init(out: *const Layout, in: *const Layout, cuda: bool, dense_cuda_dst: bool, limit: usize) CopyRun {
        const width = in.dtype.width();
        if (out.isContiguous() and in.isContiguous()) return .{ .items = in.len(), .bytes = in.nbytes() };
        var run = CopyRun{ .items = 1, .bytes = width };
        const dims = in.dims();
        if (!std.mem.eql(isize, out.dims(), dims)) return run;
        const input_steps = in.steps();
        const output_steps = out.steps();
        var axis = dims.len;
        while (axis > 0 and run.items < limit) {
            axis -= 1;
            const n: usize = @intCast(dims[axis]);
            if (n == 1) continue;
            const src = input_steps[axis];
            const dst = output_steps[axis];
            // For [M, 1, K] -> [M, N, K], seed K elements in each
            // row, then duplicate those elements across all M rows at once.
            if (dense_cuda_dst and src == 0 and dst == run.bytes * run.repeats) {
                run.repeats *= n;
                run.items *= n;
                continue;
            }
            if (run.repeats == 1 and src == run.bytes and dst == run.bytes) {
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

// Each copy reads only the populated prefix of each row and writes
// disjoint bytes. The final copy may be shorter for non-power-of-two sizes.
fn repeatRows(active: cuda_api.Scope, start: [*]u8, seed: usize, pitch: usize, rows: usize) Error!void {
    var filled = seed;
    while (filled < pitch) {
        const amount = @min(filled, pitch - filled);
        if (rows > 1) {
            try active.copy2D(start + filled, pitch, start, pitch, amount, rows, .local);
        } else {
            try active.copyBytes(start + filled, start, amount, .local);
        }
        filled += amount;
    }
}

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
        return self.copyPinned(dst, out, src, in, null);
    }

    /// A pinned host owner can keep the host allocation alive until DMA
    /// completes. Ordinary host pointers must finish before returning.
    pub fn copyPinned(self: Device, dst: Buffer, out: *const Layout, src: Buffer, in: *const Layout, pinned: ?*transfer.Pinned) Error!void {
        if (self.location == .cuda and cuda_api.isCapturing()) return error.InvalidOperation;
        if (!dst.writable or out.hasInternalOverlap() or out.dtype != in.dtype or out.len() != in.len()) return error.InvalidOperation;
        if (src.location == .cuda and dst.location == .cuda and !src.location.eql(dst.location)) {
            if (!self.location.eql(dst.location)) return error.DeviceMismatch;
            try src.validate(in);
            try dst.validate(out);
            if (in.len() != 0) try self.peerCopy(dst, out, src, in);
            return;
        }
        if (!self.location.eql(dst.location) and dst.location != .cpu) return error.DeviceMismatch;
        if (!self.location.eql(src.location) and src.location != .cpu) return error.DeviceMismatch;
        if (dst.location == .cpu and src.location == .cpu and self.location != .cpu) return error.DeviceMismatch;
        try dst.validate(out);
        try src.validate(in);
        if (in.len() == 0) return;
        const scope = try self.enter();
        defer scope.exit();
        const to = try address(dst);
        const from = try address(src);
        const direction: cuda_api.Copy = if (src.location == .cpu) .upload else if (dst.location == .cpu) .download else .local;
        const stream = if (scope.cuda) |active| (if (active.api.streams != null and active.api.driver != null) try active.currentStream() else null) else null;
        if (stream) |s| {
            try src.waitStream(s);
            try dst.waitStream(s);
        }
        const dma = pinned != null and stream != null and direction != .local and (dst.cuda_context_id != null or src.cuda_context_id != null);
        if (pinned) |host| {
            if (dma) try host.wait(stream.?) else host.finish();
        }
        const enqueue = if (scope.cuda) |active| try active.canEnqueue(&.{ dst.cuda_context_id, src.cuda_context_id }) else false;
        errdefer if (scope.cuda) |active| active.synchronizeDefault() catch {};
        const dense_cuda_dst = dst.location == .cuda and out.isContiguous();
        // Materialize leading broadcast axes by doubling a packed prefix.
        // A scalar fill then needs only logarithmically many CUDA copies.
        var count = in.len();
        if (dense_cuda_dst and std.mem.eql(isize, out.dims(), in.dims())) {
            for (in.dims(), in.steps()) |dim, stride| {
                if (dim > 1 and stride != 0) break;
                count /= @intCast(dim);
            }
        }
        const run = CopyRun.init(out, in, scope.cuda != null, dense_cuda_dst, count);
        var i: usize = 0;
        while (i < count) : (i += run.items) {
            const dest = to + @as(usize, @intCast(out.position(i)));
            const source = from + @as(usize, @intCast(in.position(i)));
            if (scope.cuda) |active| {
                if (dma) {
                    if (run.rows > 1) {
                        try stream.?.copy2DAsync(dest, run.dst_pitch, source, run.src_pitch, run.bytes, run.rows, direction);
                    } else try stream.?.copyAsync(dest, source, run.bytes, direction);
                } else if (run.rows > 1) {
                    try active.copy2D(dest, run.dst_pitch, source, run.src_pitch, run.bytes, run.rows, direction);
                } else {
                    try active.copyBytes(dest, source, run.bytes, direction);
                }
                if (run.repeats > 1) try repeatRows(active, dest, run.bytes, run.bytes * run.repeats, run.rows);
            } else {
                @memcpy(dest[0..run.bytes], source[0..run.bytes]);
            }
        }
        if (scope.cuda) |active| {
            const start = to + @as(usize, @intCast(out.offset));
            if (count < in.len()) try repeatRows(active, start, count * out.dtype.width(), out.nbytes(), 1);
            if (stream) |s| {
                try src.recordStream(s);
                try dst.recordStream(s);
            }
            if (dma) {
                try pinned.?.record(stream.?);
            } else if (!enqueue) try active.synchronizeDefault();
        }
    }

    fn peerCopy(self: Device, dst: Buffer, out: *const Layout, src: Buffer, in: *const Layout) Error!void {
        const source = Device{ .location = src.location };
        if (!in.isContiguous() or !out.isContiguous()) {
            const pack_src = !in.isContiguous();
            const dev = if (pack_src) source else self;
            var temp = try dev.allocate(in.nbytes());
            defer temp.deinit(memory.allocator);
            const buffer = temp.buffer().?;
            var spill: Layout.Spill = undefined;
            const dense = Layout.dense(in.dtype, in.dims(), &spill);
            if (pack_src) {
                try source.copy(buffer, &dense, src, in);
                return self.copy(dst, out, buffer, &dense);
            }
            try self.copy(buffer, &dense, src, in);
            return self.copy(dst, out, buffer, &dense);
        }
        try transfer.peer(
            .{ .index = dst.location.cuda, .ptr = (try address(dst)) + @as(usize, @intCast(out.offset)), .fence = dst.cuda_fence },
            .{ .index = src.location.cuda, .ptr = (try address(src)) + @as(usize, @intCast(in.offset)), .fence = src.cuda_fence },
            in.nbytes(),
        );
    }
};

test "device copy respects negative strides and rejects incompatible buffers" {
    const cpu: Device = .{ .location = .cpu };
    const data = [_]i64{ 1, 2, 3, 4 };
    const input = Layout.vector(.int64, 4).slice(3, 4, -1, null);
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
