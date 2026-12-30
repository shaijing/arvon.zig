//! Matrix-vector products in either order. Stream the matrix once without
//! packing it, and give each worker complete groups of output elements.
const isa = @import("isa.zig");
const parallel = @import("parallel.zig");
const Plan = @import("../../ops/matmul.zig").Plan;

pub fn run(comptime T: type, comptime lanes: usize, p: *const Plan, inputs: [2][*]const u8, out: [*]align(1) T) bool {
    if (p.cols != 1 and p.rows != 1) return false;
    // x @ A is A.T @ x. Normalize strides without changing batch origins.
    const flip = p.cols != 1;
    const vector_step = if (flip) p.left_step else p.right_step;
    const row = if (flip) p.col_step else p.row_step;
    const depth = if (flip) p.right_step else p.left_step;
    const dot = depth == @sizeOf(T);
    if (vector_step != @sizeOf(T) or (!dot and row != @sizeOf(T))) return false;
    const pitch = if (dot) row else depth;
    if (pitch < 0 or @rem(pitch, @sizeOf(T)) != 0) return false;
    const len = @max(p.rows, p.cols);
    if (!dot and len < lanes) return false;
    const work = p.left.len() * len *| p.inner;
    if (work < 256 or (dot and p.inner < lanes)) return false;
    const J = Job(T, lanes);
    const grain = if (dot) @as(usize, 4) else 8 * lanes;
    // Keep a short column tail with the preceding strip so every
    // column worker has room to finish with a full vector.
    const groups = if (dot) (len - 1) / grain + 1 else (len - lanes) / grain + 1;
    const units = p.left.len() * groups;
    const job = J{
        .plan = p,
        .inputs = inputs,
        .out = out,
        .stride = @intCast(@divExact(pitch, @sizeOf(T))),
        .dot = dot,
        .len = len,
        .groups = groups,
        .grain = grain,
    };
    const workers = @min(units, parallel.workerCount(work, 32 * 1024));
    parallel.partition(units, workers, &job, J.execute) catch unreachable;
    return true;
}

fn Job(comptime T: type, comptime lanes: usize) type {
    const V = @Vector(lanes, T);
    const Input = [*]align(1) const T;
    const Output = [*]align(1) T;
    return struct {
        plan: *const Plan,
        inputs: [2][*]const u8,
        out: Output,
        stride: usize,
        dot: bool,
        len: usize,
        groups: usize,
        grain: usize,

        fn execute(raw: *const anyopaque, _: usize, start: usize, end: usize) parallel.Error!void {
            const self: *const @This() = @ptrCast(@alignCast(raw));
            const p = self.plan;
            var first = start;
            while (first < end) {
                const batch = first / self.groups;
                const batch_end = (batch + 1) * self.groups;
                const stop = @min(end, batch_end);
                const i = (first % self.groups) * self.grain;
                const limit = if (stop == batch_end) self.len else i + (stop - first) * self.grain;
                const a: Input = @ptrCast(self.inputs[0] + @as(usize, @intCast(p.left.position(batch))));
                const b: Input = @ptrCast(self.inputs[1] + @as(usize, @intCast(p.right.position(batch))));
                const matrix = if (p.cols == 1) a else b;
                const x = if (p.cols == 1) b else a;
                const y = self.out + batch * self.len;
                if (self.dot) {
                    var r = i;
                    while (r + 4 <= limit) : (r += 4) self.dots(4, matrix + r * self.stride, x, y + r);
                    while (r < limit) : (r += 1) self.dots(1, matrix + r * self.stride, x, y + r);
                } else {
                    self.columns(matrix + i, x, y + i, limit - i);
                }
                first = stop;
            }
        }

        // Reuse each vector load across four independent dot products.
        fn dots(self: *const @This(), comptime rows: usize, a: Input, x: Input, y: Output) void {
            const depth = self.plan.inner;
            const unroll = if (rows == 1) 4 else 2;
            var sums: [rows][unroll]V = @splat(@splat(@splat(0)));
            var k: usize = 0;
            while (k + unroll * lanes <= depth) : (k += unroll * lanes) {
                inline for (0..unroll) |u| {
                    const j = k + u * lanes;
                    const v: V = x[j..][0..lanes].*;
                    inline for (0..rows) |r| {
                        const w: V = a[r * self.stride + j ..][0..lanes].*;
                        sums[r][u] = isa.mulAdd(v, w, sums[r][u]);
                    }
                }
            }
            inline for (0..rows) |r| {
                var v = sums[r][0];
                inline for (1..unroll) |u| v += sums[r][u];
                var j = k;
                while (j + lanes <= depth) : (j += lanes) {
                    const w: V = a[r * self.stride + j ..][0..lanes].*;
                    v = isa.mulAdd(w, x[j..][0..lanes].*, v);
                }
                var sum = @reduce(.Add, v);
                while (j < depth) : (j += 1) sum += a[r * self.stride + j] * x[j];
                y[r] = sum;
            }
        }

        // Contiguous output axis. Broadcast each x value over a strip of A.
        fn columns(self: *const @This(), a: Input, x: Input, y: Output, n: usize) void {
            var i: usize = 0;
            while (i < n) {
                // Overlap the previous vector within this worker's strip.
                // This keeps both loads and stores inside the matrix.
                i = @min(i, n - lanes);
                switch (@min(8, (n - i) / lanes)) {
                    inline 1...8 => |vectors| {
                        var sums: [vectors]V = @splat(@splat(0));
                        for (0..self.plan.inner) |k| {
                            const v: V = @splat(x[k]);
                            const row: *align(1) const [vectors]V = @ptrCast(a + k * self.stride + i);
                            inline for (0..vectors) |j| sums[j] = isa.mulAdd(v, row[j], sums[j]);
                        }
                        @as(*align(1) [vectors]V, @ptrCast(y + i)).* = sums;
                        i += vectors * lanes;
                    },
                    else => unreachable,
                }
            }
        }
    };
}
