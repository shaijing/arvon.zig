//! Short-lived views. The caller owns the layout and keeps storage alive.
//! Only host specializations expose addressing and element access.
const std = @import("std");
const Shape = @import("shape.zig").Shape;
const Layout = @import("layout.zig").Layout;
const Backend = @import("../dispatch/operator.zig").Backend;
const Buffer = @import("device.zig").Buffer;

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
            if (std.meta.activeTag(buf.location) != @field(std.meta.Tag(@TypeOf(buf.location)), @tagName(backend))) return error.DeviceMismatch;
            if (writable and (!buf.writable or layout.hasInternalOverlap())) return error.InvalidOperation;
            try buf.validate(layout);
            return .{ .layout = layout, .data = buf, .writable = writable };
        }

        fn bounds(self: *const Self) [2]usize {
            var low = @intFromPtr(self.first());
            var high = low + (self.layout.dtype.width() - 1);
            for (self.dims(), 0..) |d, i| {
                const step = self.layout.strides[i];
                const extent = @abs(step) * @as(usize, @intCast(d - 1));
                if (step < 0) low -= extent else high += extent;
            }
            return .{ low, high };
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
    const reversed = layout.slice(5, 3, -2);
    const v = a.withLayout(&reversed);
    try std.testing.expectEqual(5, v.at(0));
    try std.testing.expectEqual(1, v.at(2));
    try std.testing.expect(v.contiguous() == null);
    const nested = reversed.slice(2, 2, -1);
    try std.testing.expectEqual(8, nested.offset);
    try std.testing.expectEqual(16, nested.strides[0]);
    try std.testing.expectEqual(3, v.withLayout(&nested).at(1));
    try std.testing.expectEqual(5, v.withLayout(&reversed.slice(0, 1, std.math.maxInt(isize))).at(0));
    try std.testing.expectEqual(0, reversed.slice(-1, 0, -1).len());
}

test "overlap checks consider strides, independent origins and empty views" {
    const Host = View(.cpu);
    const data = [_]i64{ 1, 2, 3, 4 };
    const layout = Layout.vector(.int64, data.len);
    const a = Host{ .layout = &layout, .data = std.mem.sliceAsBytes(&data).ptr };
    const short = Layout.vector(.int64, 2);
    const tail = Host{ .layout = &short, .data = std.mem.sliceAsBytes(data[2..]).ptr };
    try std.testing.expect(!a.withLayout(&layout.slice(0, 2, 1)).overlaps(tail));
    try std.testing.expect(a.withLayout(&layout.slice(3, 3, -1)).overlaps(tail));
    try std.testing.expect(!a.overlaps(a.withLayout(&layout.slice(0, 0, 1))));
    try std.testing.expect(!layout.slice(3, 4, -1).hasInternalOverlap());
    var broadcast = layout;
    broadcast.strides[0] = 0;
    try std.testing.expect(broadcast.hasInternalOverlap());
    try std.testing.expect(!broadcast.slice(0, 1, 1).hasInternalOverlap());
}

test "reshape and broadcast strided multidimensional views" {
    const data = [_]i64{ 0, 1, 2, 3, 4, 5 };
    const a = Layout.vector(.int64, 6).reshaped(&.{ 2, 3 }).?;
    const columns = a.sliceAxis(1, 2, 3, -1);
    const v = View(.cpu){ .layout = &columns, .data = std.mem.sliceAsBytes(&data).ptr };
    try std.testing.expectEqual(2, v.at(0));
    try std.testing.expectEqual(3, v.at(5));
    try std.testing.expect(columns.reshaped(&.{6}) == null);
    const row = a.select(0, 1).broadcastTo(&.{ 4, 3 }).?;
    try std.testing.expect(row.hasInternalOverlap());
    try std.testing.expectEqual(5, v.withLayout(&row).at(11));
    try std.testing.expect(a.broadcastTo(&.{ 3, 3 }) == null);
    try std.testing.expect(Shape.count(&.{ std.math.maxInt(isize), 2 }, 8) == null);
}

test "validate strided origins and scalar shapes" {
    const data = [_]i64{ 1, 2, 3, 4 };
    var origin: usize = undefined;
    const reversed = Layout.external(.int64, @intFromPtr(&data[2]), &.{ 2, 2 }, &.{ -16, 8 }, &origin).?;
    const v = View(.cpu){ .layout = &reversed, .data = @ptrFromInt(origin) };
    try std.testing.expectEqual(16, reversed.offset);
    try std.testing.expectEqual(2, v.at(3));
    try std.testing.expect(!reversed.hasInternalOverlap());
    try std.testing.expect(Layout.external(.int64, 1, &.{2}, &.{-8}, &origin) == null);
    try std.testing.expectEqual(1, Shape.count(&.{}, 8).?);
}

test "device views enforce placement, capacity and write permissions before use" {
    var data: [16]u8 = undefined;
    const layout = try Layout.init(.float32, &.{ 2, 2 });
    var buf = Buffer{ .location = .{ .cuda = 0 }, .handle = &data, .size = data.len, .writable = false };
    const src = try View(.cuda).device(&layout, buf, false);
    try std.testing.expect(src.layout == &layout);
    try std.testing.expectError(error.DeviceMismatch, View(.metal).device(&layout, buf, false));
    try std.testing.expectError(error.InvalidOperation, View(.cuda).device(&layout, buf, true));
    buf.writable = true;
    const repeated = Layout.vector(.float32, 1).broadcastTo(&.{3}).?;
    try std.testing.expectError(error.InvalidOperation, View(.cuda).device(&repeated, buf, true));
    const invalid = Layout{ .dtype = .float32, .offset = -1 };
    try std.testing.expectError(error.Overflow, View(.cuda).device(&invalid, buf, false));
    buf.size -= 1;
    try std.testing.expectError(error.InvalidOperation, View(.cuda).device(&layout, buf, false));
}
