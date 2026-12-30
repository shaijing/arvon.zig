//! Writes to validated destinations. The execution plan isolates unsafe aliases.
const std = @import("std");
const TensorIterator = @import("../../core/iterator.zig").TensorIterator;
const View = @import("../../core/view.zig").View(.cpu);

pub fn fill(dst: View, value: View) void {
    const bytes = value.first()[0..dst.layout.dtype.width()];
    if (dst.isContiguous() and std.mem.allEqual(u8, bytes, bytes[0])) {
        @memset(@constCast(dst.first()[0..dst.nbytes()]), bytes[0]);
        return;
    }
    const it = TensorIterator(1).init(.{&dst});
    var cursor = it.range(0, it.len);
    while (cursor.next()) |span| {
        for (0..span.len) |i| @memcpy(span.output(i)[0..bytes.len], bytes);
    }
}

pub fn copy(dst: View, src: View) void {
    std.debug.assert(dst.writable and dst.layout.dtype == src.layout.dtype);
    std.debug.assert(dst.len() == src.len() or src.len() == 1);
    if (dst.len() == 0 or dst.sameLayout(src)) return;
    if (dst.len() == src.len() and dst.isContiguous() and src.isContiguous()) {
        @memmove(@constCast(dst.first()[0..dst.nbytes()]), src.first()[0..src.nbytes()]);
        return;
    }
    std.debug.assert(!dst.overlaps(src));
    const width = dst.layout.dtype.width();
    for (0..dst.len()) |i| {
        const j = if (src.len() == 1) 0 else i;
        @memcpy(dst.mutableBytesAt(i), src.bytesAt(j)[0..width]);
    }
}

/// A narrowing in-place operation must leave the destination untouched
/// if any element overflows. Convert into independent storage first.
pub fn writeBack(dst: View, src: View) !void {
    if (dst.layout.dtype == src.layout.dtype) return copy(dst, src);
    const cache = @import("../../core/storage_cache.zig").allocator;
    const Layout = @import("../../core/layout.zig").Layout;
    var spill: Layout.Spill = undefined;
    const dense = Layout.dense(dst.layout.dtype, dst.dims(), &spill);
    const bytes = try cache.alignedAlloc(u8, .@"64", dense.nbytes());
    defer cache.free(bytes);
    switch (dst.layout.dtype) {
        inline else => |d| {
            const ptr: [*]d.Type() = @ptrCast(bytes.ptr);
            for (0..src.len()) |i| ptr[i] = try src.readAs(d.Type(), i);
        },
    }
    copy(dst, .{ .layout = &dense, .data = bytes.ptr });
}
