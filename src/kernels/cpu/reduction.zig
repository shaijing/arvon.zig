//! Choose types once, then reduce each logical slice with the same kernel.
const core = @import("../../root.zig");
const View = core.TensorView;

pub fn run(inner: View, outer: View, op: core.Reduction, dst: View, comptime outputType: fn (core.DType, core.Reduction) core.DType) error{Overflow}!void {
    if (dst.len() == 0) return;
    switch (inner.dtype) {
        inline else => |d| switch (op) {
            inline else => |r| {
                const T = comptime outputType(d, r).Type();
                const out: [*]align(1) T = @ptrCast(@constCast(dst.first()));
                var slice = inner;
                for (0..outer.len()) |i| {
                    if (inner.len() != 0) slice.offset = outer.position(i);
                    const value = try core.reduceTyped(d, slice, r);
                    out[i] = switch (value) {
                        inline else => |v| try core.cast(T, v),
                    };
                }
            },
        },
    }
}
