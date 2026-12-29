//! Single-threaded row-major GEMM. Pack one K x NR panel of B at a time,
//! then reuse it across rows of A. Output storage is dense and independent.
const std = @import("std");
const builtin = @import("builtin");

// Six rows by two vectors leave room for both B vectors and a broadcast
// scalar alongside the twelve accumulators on AVX2.
const mr = 6;
const kc = 256;
const mc = 384;

pub fn run(comptime T: type, plan: anytype, out: [*]align(1) T) bool {
    const lanes = comptime std.simd.suggestVectorLength(T) orelse return false;
    if (plan.cols < lanes) return false;
    const K = Kernel(T, lanes);
    const left = &plan.left;
    const right = &plan.right;
    for (0..plan.left.len()) |batch| {
        const c = out + batch * plan.rows * plan.cols;
        const a = left.position(batch);
        const b = right.position(batch);
        var depth: usize = 0;
        while (depth < plan.inner) : (depth += kc) {
            const size = @min(kc, plan.inner - depth);
            // Limit the A working set when each panel would otherwise
            // stream a large matrix from memory again.
            var first: usize = 0;
            while (first < plan.rows) : (first += mc) {
                const end = @min(first + mc, plan.rows);
                var j: usize = 0;
                while (j < plan.cols) : (j += K.nr) {
                    const width = @min(K.nr, plan.cols - j);
                    const offset = b + @as(isize, @intCast(depth)) * plan.right_step +
                        @as(isize, @intCast(j)) * plan.col_step;
                    var panel: [kc * K.nr]T align(64) = undefined;
                    K.pack(&panel, right.data, offset, plan.right_step, plan.col_step, size, width);
                    K.update(plan, a, &panel, c + j, first, end, depth, size, width);
                }
            }
        }
    }
    return true;
}

fn Kernel(comptime T: type, comptime lanes: usize) type {
    const V = @Vector(lanes, T);
    const cpu = builtin.cpu;
    const fused = (cpu.arch.isX86() and cpu.has(.x86, .fma)) or
        (cpu.arch.isAARCH64() and cpu.has(.aarch64, .neon));
    return struct {
        const nr = 2 * lanes;

        fn gather(dst: []T, src: [*]const u8, offset: isize, stride: isize) void {
            for (dst, 0..) |*value, j| {
                const pos = offset + @as(isize, @intCast(j)) * stride;
                value.* = @as(*align(1) const T, @ptrCast(src + @as(usize, @intCast(pos)))).*;
            }
        }

        fn pack(dst: [*]T, src: [*]const u8, offset: isize, rs: isize, cs: isize, size: usize, width: usize) void {
            for (0..size) |k| {
                const base = offset + @as(isize, @intCast(k)) * rs;
                const row = dst[k * nr ..][0..nr];
                if (cs == @sizeOf(T)) {
                    const p: [*]align(1) const T = @ptrCast(src + @as(usize, @intCast(base)));
                    if (width == nr) {
                        @memcpy(row, p[0..nr]);
                        continue;
                    }
                    @memcpy(row[0..width], p[0..width]);
                } else {
                    gather(row[0..width], src, base, cs);
                }
                @memset(row[width..], 0);
            }
        }

        fn update(
            plan: anytype,
            a: isize,
            panel: [*]align(64) const T,
            c: [*]align(1) T,
            first: usize,
            end: usize,
            depth: usize,
            size: usize,
            width: usize,
        ) void {
            var i = first;
            while (i < end) : (i += mr) {
                var rows: [mr][*]align(1) const T = undefined;
                var gathered: [mr][kc]T = undefined;
                const count = @min(mr, end - i);
                for (0..count) |r| {
                    const start = a + @as(isize, @intCast(i + r)) * plan.row_step +
                        @as(isize, @intCast(depth)) * plan.left_step;
                    if (plan.left_step == @sizeOf(T)) {
                        rows[r] = @ptrCast(plan.left.data + @as(usize, @intCast(start)));
                    } else {
                        // Only gather when A cannot be streamed along K.
                        gather(gathered[r][0..size], plan.left.data, start, plan.left_step);
                        rows[r] = &gathered[r];
                    }
                }
                switch (count) {
                    inline 1...mr => |n| tile(n, &rows, panel, c + i * plan.cols, plan.cols, size, width, depth != 0),
                    else => unreachable,
                }
            }
        }

        // Keep one independent accumulator per output vector. Only the
        // final column tile needs bounded loads/stores for partial vectors.
        fn tile(
            comptime n: usize,
            rows: *const [mr][*]align(1) const T,
            panel: [*]align(64) const T,
            c: [*]align(1) T,
            ldc: usize,
            size: usize,
            width: usize,
            accumulate: bool,
        ) void {
            var acc: [n][2]V = @splat(@splat(@splat(0)));
            if (accumulate) {
                inline for (0..n) |r| {
                    const values: *[nr]T = @ptrCast(&acc[r]);
                    @memcpy(values[0..width], c[r * ldc ..][0..width]);
                }
            }
            const b: [*]const [2]V = @ptrCast(panel);
            for (0..size) |k| {
                const rhs = b[k];
                inline for (0..n) |r| {
                    const x: V = @splat(rows[r][k]);
                    inline for (0..2) |j| {
                        acc[r][j] = if (fused) @mulAdd(V, x, rhs[j], acc[r][j]) else x * rhs[j] + acc[r][j];
                    }
                }
            }
            inline for (0..n) |r| {
                const values: *const [nr]T = @ptrCast(&acc[r]);
                @memcpy(c[r * ldc ..][0..width], values[0..width]);
            }
        }
    };
}

test "packed GEMM covers row, depth and vector tails across blocks" {
    const core = @import("../../root.zig");
    inline for (.{ core.DType.float32, core.DType.float64 }) |dtype| {
        const T = dtype.Type();
        const lanes = comptime std.simd.suggestVectorLength(T) orelse return error.SkipZigTest;
        const n = 2 * lanes + 1;
        // Broadcast both inputs along K without allocating large fixtures.
        var x: [mc + 1]T = undefined;
        var y: [n]T = undefined;
        for (&x, 0..) |*v, i| v.* = @floatFromInt(i % 13);
        for (&y, 0..) |*v, i| v.* = @floatFromInt(i % 7);
        var left = core.TensorView.fromBytes(std.mem.sliceAsBytes(&x), dtype);
        left.setContiguous(&.{ mc + 1, 1 });
        const right = core.TensorView.fromBytes(std.mem.sliceAsBytes(&y), dtype);
        const plan = try core.MatmulPlan.init(left.broadcastTo(&.{ mc + 1, kc + 1 }).?, right.broadcastTo(&.{ kc + 1, n }).?);
        var out: [x.len * n]T = @splat(std.math.nan(T));
        try std.testing.expect(run(T, &plan, &out));
        for (x, 0..) |a, i| {
            for (y, 0..) |b, j| try std.testing.expectEqual(a * b * (kc + 1), out[i * n + j]);
        }
    }
}
