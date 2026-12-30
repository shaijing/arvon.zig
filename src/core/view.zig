//! Short-lived views. The caller owns the layout and keeps storage alive.
//! Only host specializations expose addressing and element access.
const std = @import("std");
const Shape = @import("shape.zig").Shape;
const Layout = @import("layout.zig").Layout;
const Backend = resource.Backend;
const resource = @import("resource.zig");
const Error = resource.Error;
const cuda = @import("../runtime/cuda.zig");

/// Span is relative to the allocation origin. An imported strided layout
/// only guarantees access to the specified elements. Gaps may be inaccessible.
pub const Buffer = struct {
    location: resource.DeviceLocation,
    handle: *anyopaque,
    size: usize,
    writable: bool = true,
    cuda_context_id: ?u64 = null,
    cuda_fence: ?*cuda.memory.Fence = null,

    pub fn waitStream(self: Buffer, stream: cuda.Stream) Error!void {
        if (self.cuda_fence) |fence| try fence.wait(stream);
    }

    pub fn recordStream(self: Buffer, stream: cuda.Stream) Error!void {
        if (self.cuda_fence) |fence| try fence.record(stream);
    }

    pub fn host(view: View(.cpu)) Error!Buffer {
        return .{ .location = .cpu, .handle = @ptrCast(@constCast(view.data)), .size = try span(view.layout), .writable = view.writable };
    }

    // Exclusive upper bound in bytes. Reject an invalid scalar offset too.
    fn limits(layout: *const Layout) Error![2]usize {
        if (layout.len() == 0) return .{ 0, 0 };
        var lo: i128 = layout.offset;
        var hi = lo + layout.dtype.width();
        if (lo < 0 or hi > std.math.maxInt(isize)) return error.Overflow;
        for (layout.dims(), 0..) |d, axis| {
            const delta = @as(i128, layout.steps()[axis]) * (d - 1);
            lo += @min(delta, 0);
            hi += @max(delta, 0);
            if (lo < 0 or hi > std.math.maxInt(isize)) return error.Overflow;
        }
        return .{ @intCast(lo), @intCast(hi) };
    }

    pub fn span(layout: *const Layout) Error!usize {
        return (try limits(layout))[1];
    }

    pub fn validate(self: Buffer, layout: *const Layout) Error!void {
        const end = try span(layout);
        if (end > self.size) return error.InvalidOperation;
        if (end > 0 and self.location != .metal and @intFromPtr(self.handle) > std.math.maxInt(usize) - (end - 1)) return error.Overflow;
    }

    fn base(self: Buffer) usize {
        return if (self.location == .metal) 0 else @intFromPtr(self.handle);
    }

    pub fn aligned(self: Buffer, layout: *const Layout) bool {
        if (layout.offset < 0) return false;
        const addr = std.math.add(usize, self.base(), @intCast(layout.offset)) catch return false;
        return addr % layout.dtype.width() == 0;
    }

    /// CUDA imports can refer to the same allocation through different device
    /// pointers. Metal views share a buffer object and use offsets within it.
    pub fn overlaps(self: Buffer, layout: *const Layout, other: Buffer, other_layout: *const Layout) bool {
        if (!self.location.eql(other.location)) return false;
        if (self.location == .metal and self.handle != other.handle) return false;
        const a = limits(layout) catch return true;
        const b = limits(other_layout) catch return true;
        if (a[1] == 0 or b[1] == 0) return false;
        const left: u128 = self.base();
        const right: u128 = other.base();
        return left + a[0] < right + b[1] and right + b[0] < left + a[1];
    }
};

pub fn View(comptime backend: Backend) type {
    return struct {
        const Self = @This();
        pub const target = backend;
        layout: *const Layout,
        data: if (backend == .cpu) [*]const u8 else Buffer,
        writable: bool = false,

        pub inline fn dims(self: Self) []const isize {
            return self.layout.dims();
        }
        pub inline fn len(self: Self) usize {
            return self.layout.len();
        }
        pub inline fn nbytes(self: Self) usize {
            return self.layout.nbytes();
        }
        pub inline fn isContiguous(self: Self) bool {
            return self.layout.isContiguous();
        }
        pub inline fn position(self: Self, i: usize) isize {
            return self.layout.position(i);
        }

        /// For a subview of the same host allocation, never a new buffer.
        pub fn withLayout(self: Self, layout: *const Layout) Self {
            if (backend != .cpu) @compileError("use device() to validate a new device layout");
            return .{ .layout = layout, .data = self.data, .writable = self.writable and !layout.hasInternalOverlap() };
        }

        pub fn device(layout: *const Layout, buf: Buffer, writable: bool) !Self {
            if (backend == .cpu) @compileError("host views take a host address");
            if (buf.location.backend() != backend) return error.DeviceMismatch;
            if (writable and (!buf.writable or layout.hasInternalOverlap())) return error.InvalidOperation;
            try buf.validate(layout);
            return .{ .layout = layout, .data = buf, .writable = writable };
        }

        fn bounds(self: *const Self) [2]usize {
            var low = @intFromPtr(self.first());
            var high = low + (self.layout.dtype.width() - 1);
            for (self.dims(), 0..) |d, i| {
                const step = self.layout.steps()[i];
                const extent = @abs(step) * @as(usize, @intCast(d - 1));
                if (step < 0) low -= extent else high += extent;
            }
            return .{ low, high };
        }

        pub fn sameLayout(a: Self, b: Self) bool {
            return a.layout.dtype == b.layout.dtype and a.first() == b.first() and
                std.mem.eql(isize, a.dims(), b.dims()) and
                std.mem.eql(isize, a.layout.steps(), b.layout.steps());
        }

        pub fn overlaps(self: *const Self, other: Self) bool {
            if (self.len() == 0 or other.len() == 0) return false;
            const a = self.bounds();
            const b = other.bounds();
            return a[0] <= b[1] and b[0] <= a[1];
        }

        pub fn mutableBytesAt(self: *const Self, i: usize) []u8 {
            std.debug.assert(self.writable);
            return @constCast(self.bytesAt(i)[0..self.layout.dtype.width()]);
        }

        pub fn first(self: *const Self) [*]const u8 {
            if (backend != .cpu) @compileError("device buffers cannot be dereferenced by a host kernel");
            return self.data + @as(usize, @intCast(self.layout.offset));
        }

        pub fn bytesAt(self: *const Self, i: usize) [*]const u8 {
            std.debug.assert(i < self.len());
            if (backend != .cpu) @compileError("device buffers cannot be dereferenced by a host kernel");
            return self.data + @as(usize, @intCast(self.position(i)));
        }

        pub fn read(self: *const Self, comptime T: type, i: usize) T {
            std.debug.assert(@sizeOf(T) == self.layout.dtype.width());
            const ptr = self.bytesAt(i);
            if (T == bool) return ptr[0] != 0;
            return @as(*align(1) const T, @ptrCast(ptr)).*;
        }

        pub fn readAs(self: *const Self, comptime T: type, i: usize) error{Overflow}!T {
            return switch (self.layout.dtype) {
                inline else => |d| @import("../dtype.zig").cast(T, self.read(d.Type(), i)),
            };
        }

        pub fn contiguous(self: *const Self) ?[]align(1) const i64 {
            if (self.layout.dtype != .int64 or !self.isContiguous()) return null;
            const ptr: [*]align(1) const i64 = @ptrCast(self.first());
            return ptr[0..self.len()];
        }

        pub fn at(self: *const Self, i: usize) i64 {
            std.debug.assert(self.layout.dtype == .int64);
            return self.read(i64, i);
        }
    };
}

test "host views borrow their layouts and stay small" {
    const Host = View(.cpu);
    try std.testing.expect(@sizeOf(Host) <= 3 * @sizeOf(usize));
    const data = [_]i64{ 0, 1, 2, 3, 4, 5 };
    const layout = Layout.vector(.int64, data.len);
    const a = Host{ .layout = &layout, .data = std.mem.sliceAsBytes(&data).ptr };
    const reversed = layout.slice(5, 3, -2, null);
    const v = a.withLayout(&reversed);
    try std.testing.expectEqual(5, v.at(0));
    try std.testing.expectEqual(1, v.at(2));
    try std.testing.expect(v.contiguous() == null);
    const nested = reversed.slice(2, 2, -1, null);
    try std.testing.expectEqual(8, nested.offset);
    try std.testing.expectEqual(16, nested.steps()[0]);
    try std.testing.expectEqual(3, v.withLayout(&nested).at(1));
    try std.testing.expectEqual(5, v.withLayout(&reversed.slice(0, 1, std.math.maxInt(isize), null)).at(0));
    try std.testing.expectEqual(0, reversed.slice(-1, 0, -1, null).len());
}

test "overlap checks consider strides, independent origins and empty views" {
    const Host = View(.cpu);
    const data = [_]i64{ 1, 2, 3, 4 };
    const layout = Layout.vector(.int64, data.len);
    const a = Host{ .layout = &layout, .data = std.mem.sliceAsBytes(&data).ptr };
    const short = Layout.vector(.int64, 2);
    const tail = Host{ .layout = &short, .data = std.mem.sliceAsBytes(data[2..]).ptr };
    try std.testing.expect(!a.withLayout(&layout.slice(0, 2, 1, null)).overlaps(tail));
    try std.testing.expect(a.withLayout(&layout.slice(3, 3, -1, null)).overlaps(tail));
    try std.testing.expect(!a.overlaps(a.withLayout(&layout.slice(0, 0, 1, null))));
    try std.testing.expect(!layout.slice(3, 4, -1, null).hasInternalOverlap());
    var broadcast = layout;
    broadcast.setStride(0, 0);
    try std.testing.expect(broadcast.hasInternalOverlap());
    try std.testing.expect(!broadcast.slice(0, 1, 1, null).hasInternalOverlap());
}

test "reshape and broadcast strided multidimensional views" {
    const data = [_]i64{ 0, 1, 2, 3, 4, 5 };
    const a = Layout.vector(.int64, 6).reshaped(&.{ 2, 3 }, null).?;
    const columns = a.sliceAxis(1, 2, 3, -1, null);
    const v = View(.cpu){ .layout = &columns, .data = std.mem.sliceAsBytes(&data).ptr };
    try std.testing.expectEqual(2, v.at(0));
    try std.testing.expectEqual(3, v.at(5));
    try std.testing.expect(columns.reshaped(&.{6}, null) == null);
    const row = a.select(0, 1, null).broadcastTo(&.{ 4, 3 }, null).?;
    try std.testing.expect(row.hasInternalOverlap());
    try std.testing.expectEqual(5, v.withLayout(&row).at(11));
    try std.testing.expect(a.broadcastTo(&.{ 3, 3 }, null) == null);
    try std.testing.expect(Shape.count(&.{ std.math.maxInt(isize), 2 }, 8) == null);
}

test "validate strided origins and scalar shapes" {
    const data = [_]i64{ 1, 2, 3, 4 };
    var origin: usize = undefined;
    const reversed = Layout.external(.int64, @intFromPtr(&data[2]), &.{ 2, 2 }, &.{ -16, 8 }, &origin, null).?;
    const v = View(.cpu){ .layout = &reversed, .data = @ptrFromInt(origin) };
    try std.testing.expectEqual(16, reversed.offset);
    try std.testing.expectEqual(2, v.at(3));
    try std.testing.expect(!reversed.hasInternalOverlap());
    try std.testing.expect(Layout.external(.int64, 1, &.{2}, &.{-8}, &origin, null) == null);
    try std.testing.expectEqual(1, Shape.count(&.{}, 8).?);
}

test "device views enforce placement, capacity and write permissions before use" {
    var data: [16]u8 = undefined;
    const layout = try Layout.init(.float32, &.{ 2, 2 }, null);
    var buf = Buffer{ .location = .{ .cuda = 0 }, .handle = &data, .size = data.len, .writable = false };
    const src = try View(.cuda).device(&layout, buf, false);
    try std.testing.expect(src.layout == &layout);
    try std.testing.expectError(error.DeviceMismatch, View(.metal).device(&layout, buf, false));
    try std.testing.expectError(error.InvalidOperation, View(.cuda).device(&layout, buf, true));
    buf.writable = true;
    const repeated = Layout.vector(.float32, 1).broadcastTo(&.{3}, null).?;
    try std.testing.expectError(error.InvalidOperation, View(.cuda).device(&repeated, buf, true));
    const invalid = Layout{ .dtype = .float32, .offset = -1 };
    try std.testing.expectError(error.Overflow, View(.cuda).device(&invalid, buf, false));
    buf.size -= 1;
    try std.testing.expectError(error.InvalidOperation, View(.cuda).device(&layout, buf, false));
}
test "device overlap includes offsets, negative strides and independent import origins" {
    var bytes: [32]u8 align(8) = undefined;
    var a = Buffer{ .location = .{ .cuda = 0 }, .handle = &bytes, .size = bytes.len };
    var b = a;
    b.handle = @ptrCast(&bytes[12]);
    b.size -= 12;
    const all = Layout.vector(.float32, 8);
    const item = Layout.vector(.float32, 1);
    const reverse = all.slice(6, 4, -1, null);
    try std.testing.expect(a.overlaps(&reverse, b, &item));
    try std.testing.expect(!a.overlaps(&all.slice(0, 3, 1, null), b, &item));
    try std.testing.expect(!a.overlaps(&all.slice(3, 0, 1, null), b, &item));
    b.location = .{ .cuda = 1 };
    try std.testing.expect(!a.overlaps(&reverse, b, &item));
    b.handle = @ptrCast(&bytes[1]);
    try std.testing.expect(!b.aligned(&item));
    a.location = .{ .metal = 0 };
    b.location = a.location;
    try std.testing.expect(!a.overlaps(&reverse, b, &reverse));
    try std.testing.expect(a.overlaps(&reverse, a, &all.slice(4, 1, 1, null)));
    try std.testing.expect(!a.overlaps(&reverse, a, &item));
}
