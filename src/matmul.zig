//! Matrix multiplication over strided vectors, matrices and broadcast batches.
const core = @import("zigo");
const View = core.TensorView;
const DType = core.DType;

pub const Plan = struct {
    left: View,
    right: View,
    dims: View.Axes,
    rank: usize,
    rows: usize,
    cols: usize,
    inner: usize,
    row_step: isize,
    col_step: isize,
    left_step: isize,
    right_step: isize,

    pub fn init(a: View, b: View) ?Plan {
        if (a.ndim == 0 or b.ndim == 0) return null;
        const m = a.ndim > 1;
        const n = b.ndim > 1;
        const ka = a.ndim - 1;
        const kb = if (n) b.ndim - 2 else 0;
        if (a.shape[ka] != b.shape[kb]) return null;
        var left = a;
        var right = b;
        left.ndim = if (m) ka - 1 else 0;
        right.ndim = kb;
        if (!View.broadcast(&left, &right)) return null;
        var dims = left.shape;
        var rank = left.ndim;
        if (m) {
            dims[rank] = a.shape[ka - 1];
            rank += 1;
        }
        if (n) {
            dims[rank] = b.shape[kb + 1];
            rank += 1;
        }
        return .{
            .left = left,
            .right = right,
            .dims = dims,
            .rank = rank,
            .rows = if (m) @intCast(a.shape[ka - 1]) else 1,
            .cols = if (n) @intCast(b.shape[kb + 1]) else 1,
            .inner = @intCast(a.shape[ka]),
            .row_step = if (m) a.strides[ka - 1] else 0,
            .col_step = if (n) b.strides[kb + 1] else 0,
            .left_step = a.strides[ka],
            .right_step = b.strides[kb],
        };
    }

    pub fn run(self: *const Plan, comptime dtype: DType, out: []align(1) dtype.Type()) !void {
        if (out.len == 0) return;
        const Acc = switch (dtype) {
            .bfloat16, .float16 => f32,
            else => dtype.Type(),
        };
        var a = self.left;
        var b = self.right;
        a.ndim = 1;
        b.ndim = 1;
        a.shape[0] = @intCast(self.inner);
        b.shape[0] = @intCast(self.inner);
        a.strides[0] = self.left_step;
        b.strides[0] = self.right_step;
        var pos: usize = 0;
        for (0..self.left.len()) |batch| {
            const base_a = self.left.position(batch);
            const base_b = self.right.position(batch);
            for (0..self.rows) |i| {
                a.offset = base_a + @as(isize, @intCast(i)) * self.row_step;
                for (0..self.cols) |j| {
                    b.offset = base_b + @as(isize, @intCast(j)) * self.col_step;
                    var sum = try core.cast(Acc, @as(i8, 0));
                    for (0..self.inner) |k| {
                        const x = try a.readAs(Acc, k);
                        const y = try b.readAs(Acc, k);
                        sum = try core.arithmetic(Acc, .add, sum, try core.arithmetic(Acc, .mul, x, y));
                    }
                    out[pos] = try core.cast(dtype.Type(), sum);
                    pos += 1;
                }
            }
        }
    }
};
