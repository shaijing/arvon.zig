//! Batch index rules for broadcasts and vector/matrix contractions. Operate
//! on logical coordinates to preserve repeated axes and negative-step views.
const std = @import("std");

// Map an output coordinate to a row-major input index, dropping padded and
// expanded dimensions. The same mapping applies to the batch axes of matmul.
pub fn project(linear: usize, output: []const isize, input: []const isize) usize {
    if (std.mem.eql(isize, output, input)) return linear;
    var rest = linear;
    var result: usize = 0;
    var stride: usize = 1;
    for (0..input.len) |k| {
        const n: usize = @intCast(output[output.len - 1 - k]);
        const d: usize = @intCast(input[input.len - 1 - k]);
        if (d != 1) result += (rest % n) * stride;
        stride *= d;
        rest /= n;
    }
    return result;
}

pub const Contraction = struct {
    a: []const isize,
    b: []const isize,
    batch_shape: []const isize,
    rows: usize,
    cols: usize,
    inner: usize,

    pub fn init(a: []const isize, b: []const isize, output: []const isize) Contraction {
        const matrix_axes = @as(usize, @intFromBool(a.len > 1)) + @as(usize, @intFromBool(b.len > 1));
        return .{
            .a = a[0..a.len -| 2],
            .b = b[0..b.len -| 2],
            .batch_shape = output[0 .. output.len - matrix_axes],
            .rows = if (a.len > 1) @intCast(a[a.len - 2]) else 1,
            .cols = if (b.len > 1) @intCast(b[b.len - 1]) else 1,
            .inner = @intCast(a[a.len - 1]),
        };
    }

    pub fn origins(self: Contraction, index: usize) [2]usize {
        return .{
            project(index, self.batch_shape, self.a) * self.rows * self.inner,
            project(index, self.batch_shape, self.b) * self.inner * self.cols,
        };
    }
};
