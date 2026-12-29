//! Direct GEMM for small dense matrices. A register tile reads B in place
//! while the active column strip fits in cache. Batch axes can be strided.
const std = @import("std");
const cpu = @import("builtin").cpu;
const isa = @import("isa.zig");
const Plan = @import("../../ops/matmul.zig").Plan;
const mr = @import("cache.zig").mr;
const fused = (cpu.arch.isX86() and cpu.has(.x86, .fma)) or
    (cpu.arch.isAARCH64() and cpu.has(.aarch64, .neon));

pub fn eligible(comptime T: type, p: *const Plan) bool {
    if (T != f32 and T != f64) return false;
    const lanes = comptime isa.vectorLength(T) orelse return false;
    return p.cols % lanes == 0 and p.left_step == @sizeOf(T) and p.col_step == @sizeOf(T) and
        p.row_step == p.inner *| @sizeOf(T) and p.right_step == p.cols *| @sizeOf(T);
}

pub fn run(comptime T: type, p: *const Plan, inputs: [2][*]const u8, out: [*]align(1) T, batch: usize, row: usize, col: usize, m: usize, n: usize) void {
    if (T != f32 and T != f64) unreachable;
    const lanes = comptime isa.vectorLength(T) orelse unreachable;
    std.debug.assert(eligible(T, p) and n % lanes == 0);
    const left: [*]align(1) const T = @ptrCast(inputs[0] + @as(usize, @intCast(p.left.position(batch))));
    const right: [*]align(1) const T = @ptrCast(inputs[1] + @as(usize, @intCast(p.right.position(batch))));
    const a = left + row * p.inner;
    const b = right + col;
    const dst = out + (batch * p.rows + row) * p.cols + col;
    var j: usize = 0;
    while (j + 2 * lanes <= n) : (j += 2 * lanes) {
        strip(T, lanes, 2, a, b + j, dst + j, p.inner, p.cols, m);
    }
    if (j < n) strip(T, lanes, 1, a, b + j, dst + j, p.inner, p.cols, m);
}

fn strip(
    comptime T: type,
    comptime lanes: usize,
    comptime vectors: usize,
    a: [*]align(1) const T,
    b: [*]align(1) const T,
    c: [*]align(1) T,
    depth: usize,
    stride: usize,
    m: usize,
) void {
    const V = @Vector(lanes, T);
    var i: usize = 0;
    while (i < m) : (i += mr) {
        switch (@min(m - i, mr)) {
            inline 1...mr => |rows| {
                var acc: [rows][vectors]V = @splat(@splat(@splat(0)));
                for (0..depth) |k| {
                    const rhs = @as(*align(1) const [vectors]V, @ptrCast(b + k * stride)).*;
                    inline for (0..rows) |r| {
                        const x: V = @splat(a[(i + r) * depth + k]);
                        inline for (0..vectors) |v| {
                            acc[r][v] = if (fused) @mulAdd(V, x, rhs[v], acc[r][v]) else x * rhs[v] + acc[r][v];
                        }
                    }
                }
                inline for (0..rows) |r| @as(*align(1) [vectors]V, @ptrCast(c + (i + r) * stride)).* = acc[r];
            },
            else => unreachable,
        }
    }
}

test "dense unaligned matrices support batch broadcasting and disjoint output strips" {
    const DType = @import("../../dtype.zig").DType;
    const Layout = @import("../../core/layout.zig").Layout;
    inline for (.{ DType.float32, DType.float64 }) |dtype| {
        const T = dtype.Type();
        const lanes = comptime isa.vectorLength(T) orelse return error.SkipZigTest;
        const m = mr + 5;
        const k = 13;
        const n = 3 * lanes;
        var raw: [1 + 2 * m * k * @sizeOf(T)]u8 align(64) = undefined;
        const a = std.mem.bytesAsSlice(T, raw[1..]);
        var b: [k * n]T = undefined;
        for (a, 0..) |*x, i| x.* = @as(T, @floatFromInt(i % 17)) - 8;
        for (&b, 0..) |*x, i| x.* = @as(T, @floatFromInt(i % 11)) - 5;
        const left = Layout.dense(dtype, &.{ 2, m, k }, null);
        const right = Layout.dense(dtype, &.{ k, n }, null);
        const inputs = [2][*]const u8{ raw[1..].ptr, std.mem.sliceAsBytes(&b).ptr };
        var p = try Plan.init(left, right, null);
        try std.testing.expect(eligible(T, &p));
        var out: [2 * m * n]T = @splat(std.math.nan(T));
        run(T, &p, inputs, &out, 0, 0, 0, m, n);
        run(T, &p, inputs, &out, 1, 2, lanes, m - 2, n - lanes);
        for (out, 0..) |value, i| {
            if (i >= m * n and (i / n < m + 2 or i % n < lanes)) {
                try std.testing.expect(std.math.isNan(value));
                continue;
            }
            var expected: T = 0;
            for (0..k) |d| expected += a[(i / n) * k + d] * b[d * n + i % n];
            try std.testing.expectEqual(expected, value);
        }
        p.col_step = -p.col_step;
        try std.testing.expect(!eligible(T, &p));
    }
}
