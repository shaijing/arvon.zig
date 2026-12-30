//! Innermost-first iteration axes. Adjacent axes may be flattened only
//! when every operand has the same address progression across the boundary.
const Shape = @import("shape.zig").Shape;
const bit = @import("broadcast.zig").bit;

pub fn Axis(comptime n: usize) type {
    return struct {
        const Self = @This();
        len: usize,
        step: [n]isize,

        fn merges(inner: Self, outer: Self) bool {
            inline for (0..n) |j| {
                if (@as(i128, inner.step[j]) * inner.len != outer.step[j]) return false;
            }
            return true;
        }

        pub fn coalesce(axes: []Self) usize {
            var rank: usize = 0;
            for (axes) |axis| {
                if (axis.len == 1) continue;
                if (rank > 0 and axes[rank - 1].merges(axis)) {
                    axes[rank - 1].len *= axis.len;
                } else {
                    axes[rank] = axis;
                    rank += 1;
                }
            }
            return rank;
        }

        /// Device libraries consume packed unique values in logical order.
        /// Use element strides after packing, not the source's byte strides.
        pub fn packedAxes(dims: []const isize, masks: [n]u32, buf: *[Shape.max_rank]Self) []const Self {
            var strides: [n]isize = @splat(1);
            for (0..dims.len) |i| {
                const axis = dims.len - 1 - i;
                const size = dims[axis];
                buf[i].len = @intCast(size);
                inline for (masks, 0..) |mask, j| {
                    const step = if (mask & bit(axis) != 0) 0 else strides[j];
                    buf[i].step[j] = step;
                    if (step != 0) strides[j] *= size;
                }
            }
            return buf[0..coalesce(buf[0..dims.len])];
        }
    };
}
