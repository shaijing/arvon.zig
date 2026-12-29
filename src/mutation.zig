//! Writes to validated, non-overlapping destinations. The Python binding
//! handles conversions and snapshots of aliased operands before entry.
const std = @import("std");
const core = @import("zigo");
const View = core.TensorView;

pub fn sameLayout(a: View, b: View) bool {
    return a.dtype == b.dtype and a.first() == b.first() and
        std.mem.eql(isize, a.dims(), b.dims()) and std.mem.eql(isize, a.strides[0..a.ndim], b.strides[0..b.ndim]);
}

pub fn fill(dst: View, value: anytype) void {
    const bytes = std.mem.asBytes(&value);
    for (0..dst.len()) |i| @memcpy(dst.mutableBytesAt(i), bytes);
}

pub fn copy(dst: View, src: View) void {
    std.debug.assert(dst.writable and dst.dtype == src.dtype);
    std.debug.assert(dst.len() == src.len() or src.len() == 1);
    if (dst.len() == 0 or sameLayout(dst, src)) return;
    if (dst.len() == src.len() and dst.isContiguous() and src.isContiguous()) {
        @memmove(@constCast(dst.first()[0..dst.nbytes()]), src.first()[0..src.nbytes()]);
        return;
    }
    std.debug.assert(!dst.overlaps(src));
    const width = dst.dtype.width();
    for (0..dst.len()) |i| {
        const j = if (src.len() == 1) 0 else i;
        @memcpy(dst.mutableBytesAt(i), src.bytesAt(j)[0..width]);
    }
}

pub fn apply(comptime T: type, op: core.Op, dst: View, src: ?View, scalar: T) !void {
    // Check fallible operations before the first store, without allocating
    // a second tensor for ordinary in-place scalar and elementwise math.
    if (@typeInfo(T) == .int or op == .div or op == .floor_div) {
        for (0..dst.len()) |i| {
            const rhs = if (src) |v| v.read(T, i) else scalar;
            _ = try core.arithmetic(T, op, dst.read(T, i), rhs);
        }
    }
    for (0..dst.len()) |i| {
        const rhs = if (src) |v| v.read(T, i) else scalar;
        const value = try core.arithmetic(T, op, dst.read(T, i), rhs);
        @memcpy(dst.mutableBytesAt(i), std.mem.asBytes(&value));
    }
}
