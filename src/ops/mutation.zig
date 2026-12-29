//! Writes to validated, non-overlapping destinations. The Python binding
//! handles conversions and snapshots of aliased operands before entry.
const std = @import("std");
const core = @import("../root.zig");
const View = core.CpuView;

pub fn sameLayout(a: View, b: View) bool {
    return a.layout.dtype == b.layout.dtype and a.first() == b.first() and
        std.mem.eql(isize, a.dims(), b.dims()) and std.mem.eql(isize, a.layout.strides[0..a.layout.shape.rank], b.layout.strides[0..b.layout.shape.rank]);
}

pub fn fill(dst: View, value: View) void {
    const bytes = value.first()[0..dst.layout.dtype.width()];
    if (dst.isContiguous() and std.mem.allEqual(u8, bytes, bytes[0])) {
        @memset(@constCast(dst.first()[0..dst.nbytes()]), bytes[0]);
        return;
    }
    for (0..dst.len()) |i| @memcpy(dst.mutableBytesAt(i), bytes);
}

pub fn copy(dst: View, src: View) void {
    std.debug.assert(dst.writable and dst.layout.dtype == src.layout.dtype);
    std.debug.assert(dst.len() == src.len() or src.len() == 1);
    if (dst.len() == 0 or sameLayout(dst, src)) return;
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
