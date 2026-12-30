//! Writes to validated destinations. The execution plan isolates unsafe aliases.
const std = @import("std");
const TensorIterator = @import("../../core/iterator.zig").TensorIterator;
const View = @import("../../core/view.zig").View(.cpu);
const elementwise = @import("elementwise.zig");
const ElementwiseKernel = elementwise.ElementwiseKernel;

fn Fill(comptime width: usize) type {
    return struct {
        bytes: [width]u8,

        pub inline fn scalar(self: @This(), _: *const TensorIterator(1).Span, _: usize) ![width]u8 {
            return self.bytes;
        }
    };
}

pub fn fill(dst: View, value: View) void {
    std.debug.assert(dst.writable and dst.layout.dtype == value.layout.dtype);
    if (dst.len() == 0) return;
    switch (dst.layout.dtype.width()) {
        inline 1, 2, 4, 8, 16 => |width| {
            // Snapshot the scalar before writing a potentially aliased target.
            const bytes = value.first()[0..width].*;
            if (dst.isContiguous()) {
                if (std.mem.allEqual(u8, &bytes, bytes[0])) {
                    @memset(@constCast(dst.first()[0..dst.nbytes()]), bytes[0]);
                    return;
                }
                const out: [*][width]u8 = @ptrCast(@constCast(dst.first()));
                @memset(out[0..dst.len()], bytes);
                return;
            }
            const it = TensorIterator(1).init(.{&dst});
            ElementwiseKernel(1, Fill(width)).run(&it, .{ .bytes = bytes }, false) catch unreachable;
        },
        else => unreachable,
    }
}

fn Copy(comptime width: usize) type {
    return struct {
        pub inline fn scalar(_: @This(), span: *const TensorIterator(2).Span, i: usize) ![width]u8 {
            return span.at(1, i)[0..width].*;
        }
    };
}

pub fn copy(dst: View, src: View) void {
    std.debug.assert(dst.writable and dst.layout.dtype == src.layout.dtype);
    std.debug.assert(dst.len() == src.len() or src.len() == 1);
    if (dst.len() == 0 or dst.sameLayout(src)) return;
    if (src.len() == 1) return fill(dst, src);
    if (dst.isContiguous() and src.isContiguous()) {
        @memmove(@constCast(dst.first()[0..dst.nbytes()]), src.first()[0..src.nbytes()]);
        return;
    }
    std.debug.assert(!dst.overlaps(src));
    // Low-level reshape copies may have only a common flat length. Dispatched
    // elementwise calls have already broadcast their inputs to the result shape.
    if (!std.mem.eql(isize, dst.dims(), src.dims())) {
        for (0..dst.len()) |i| @memcpy(dst.mutableBytesAt(i), src.bytesAt(i)[0..src.layout.dtype.width()]);
        return;
    }
    const it = TensorIterator(2).init(.{ &dst, &src });
    switch (dst.layout.dtype.width()) {
        inline 1, 2, 4, 8, 16 => |width| ElementwiseKernel(2, Copy(width)).run(&it, .{}, false) catch unreachable,
        else => unreachable,
    }
}

fn Cast(comptime T: type) type {
    return struct {
        read: elementwise.Reader(T),

        pub inline fn scalar(self: @This(), span: *const TensorIterator(2).Span, i: usize) !T {
            return self.read(span.at(1, i));
        }
    };
}

/// Convert into fresh storage. Failed conversions can leave a partial result.
pub fn cast(dst: View, src: View) error{Overflow}!void {
    return convert(dst, src, false);
}

/// Validate all narrowing integer conversions before modifying a user output.
pub fn writeBack(dst: View, src: View) error{Overflow}!void {
    return convert(dst, src, true);
}

fn convert(dst: View, src: View, checked: bool) error{Overflow}!void {
    if (dst.layout.dtype == src.layout.dtype) return copy(dst, src);
    std.debug.assert(!dst.overlaps(src));
    const it = TensorIterator(2).init(.{ &dst, &src });
    switch (dst.layout.dtype) {
        inline else => |d| {
            const T = d.Type();
            ElementwiseKernel(2, Cast(T)).run(&it, .{
                .read = elementwise.reader(T, src.layout.dtype),
            }, checked and @typeInfo(T) == .int) catch |err| switch (err) {
                error.Overflow => return error.Overflow,
                else => unreachable,
            };
        },
    }
}

test "narrowing a transposed input validates every conversion before writeback" {
    const Layout = @import("../../core/layout.zig").Layout;
    var input = [_]i32{ 1, 2, 3, 4, 5, 128 };
    const transposed = Layout.dense(.int32, &.{ 2, 3 }, null).reverseAxes(null);
    const src = View{ .data = std.mem.sliceAsBytes(&input).ptr, .layout = &transposed };
    var output: [12]i8 = @splat(42);
    const reversed = Layout.dense(.int8, &.{ 3, 4 }, null).sliceAxis(1, 3, 2, -2, null);
    const dst = View{ .data = std.mem.sliceAsBytes(&output).ptr, .layout = &reversed, .writable = true };
    const before = output;
    try std.testing.expectError(error.Overflow, writeBack(dst, src));
    try std.testing.expectEqualSlices(i8, &before, &output);
    input[5] = 6;
    try writeBack(dst, src);
    try std.testing.expectEqualSlices(i8, &.{ 42, 4, 42, 1, 42, 5, 42, 2, 42, 6, 42, 3 }, &output);
}
