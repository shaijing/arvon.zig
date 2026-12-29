//! Convert column-contiguous views directly into row-major GEMM panels.
//! The 256-bit transposes first interleave within each 128-bit lane, then
//! exchange lanes. Only full tiles use vector loads, even on unaligned views.
const std = @import("std");
const builtin = @import("builtin");
const isa = @import("isa.zig");
const BF16 = @import("../../bfloat16.zig").BFloat16;
const half = @import("half.zig");
const F = @Vector(8, f32);
const D = @Vector(4, f64);

// Specify the final lane exchange explicitly so LLVM keeps the preceding
// unpack stages in YMM registers instead of scalarizing the whole network.
inline fn join(comptime high: bool, x: anytype, y: @TypeOf(x)) @TypeOf(x) {
    const V = @TypeOf(x);
    if (comptime isa.has_avx2 and builtin.zig_backend == .stage2_llvm) {
        const imm = if (high) "$0x31" else "$0x20";
        return asm ("vperm2i128 " ++ imm ++ ", %[y], %[x], %[result]"
            : [result] "=x" (-> V),
            : [x] "x" (x),
              [y] "x" (y),
        );
    }
    if (V == F) return @shuffle(f32, x, y, if (high)
        [8]i32{ 4, 5, 6, 7, -5, -6, -7, -8 }
    else
        [8]i32{ 0, 1, 2, 3, -1, -2, -3, -4 });
    return @shuffle(f64, x, y, if (high) [4]i32{ 2, 3, -3, -4 } else [4]i32{ 0, 1, -1, -2 });
}

inline fn transpose8(x: [8]F) [8]F {
    var a: [8]F = undefined;
    var b: [8]F = undefined;
    var y: [8]F = undefined;
    inline for (0..4) |p| {
        const i = 2 * p;
        a[i] = @shuffle(f32, x[i], x[i + 1], [8]i32{ 0, -1, 1, -2, 4, -5, 5, -6 });
        a[i + 1] = @shuffle(f32, x[i], x[i + 1], [8]i32{ 2, -3, 3, -4, 6, -7, 7, -8 });
    }
    inline for (.{ 0, 4 }) |i| {
        inline for (0..2) |j| {
            b[i + 2 * j] = @shuffle(f32, a[i + j], a[i + j + 2], [8]i32{ 0, 1, -1, -2, 4, 5, -5, -6 });
            b[i + 2 * j + 1] = @shuffle(f32, a[i + j], a[i + j + 2], [8]i32{ 2, 3, -3, -4, 6, 7, -7, -8 });
        }
    }
    inline for (0..4) |i| {
        y[i] = join(false, b[i], b[i + 4]);
        y[i + 4] = join(true, b[i], b[i + 4]);
    }
    return y;
}

inline fn transpose4(x: [4]D) [4]D {
    var a: [4]D = undefined;
    var y: [4]D = undefined;
    inline for (.{ 0, 2 }) |i| {
        a[i] = @shuffle(f64, x[i], x[i + 1], [4]i32{ 0, -1, 2, -3 });
        a[i + 1] = @shuffle(f64, x[i], x[i + 1], [4]i32{ 1, -2, 3, -4 });
    }
    inline for (0..2) |i| {
        y[i] = join(false, a[i], a[i + 2]);
        y[i + 2] = join(true, a[i], a[i + 2]);
    }
    return y;
}

pub fn pack(
    comptime Input: type,
    comptime Acc: type,
    dst: [*]Acc,
    pitch: usize,
    rows: usize,
    cols: usize,
    src: [*]const u8,
    offset: isize,
    col_stride: isize,
) void {
    const lanes = 32 / @sizeOf(Acc);
    const V = @Vector(lanes, Acc);
    const full_rows = rows / lanes * lanes;
    const full_cols = cols / lanes * lanes;
    var i: usize = 0;
    while (i < full_rows) : (i += lanes) {
        var j: usize = 0;
        while (j < full_cols) : (j += lanes) {
            var x: [lanes]V = undefined;
            inline for (0..lanes) |k| {
                const pos = offset + @as(isize, @intCast(j + k)) * col_stride;
                const p = src + @as(usize, @intCast(pos)) + i * @sizeOf(Input);
                x[k] = if (Input == Acc) @as(*align(1) const V, @ptrCast(p)).* else half.load(Input, lanes, p);
            }
            const y = if (Acc == f32) transpose8(x) else transpose4(x);
            inline for (0..lanes) |k| dst[(i + k) * pitch + j ..][0..lanes].* = y[k];
        }
    }
    for (0..rows) |r| {
        const start = if (r < full_rows) full_cols else 0;
        for (start..cols) |c| {
            const pos = offset + @as(isize, @intCast(c)) * col_stride;
            const value = @as([*]align(1) const Input, @ptrCast(src + @as(usize, @intCast(pos))))[r];
            dst[r * pitch + c] = if (Input == BF16) value.toF32() else value;
        }
        @memset(dst[r * pitch + cols ..][0 .. pitch - cols], 0);
    }
}

test "transpose packs both halves of each lane, tails and zero padding" {
    inline for (.{ f32, f64, f16, BF16 }) |Input| {
        const Acc = if (Input == f64) f64 else f32;
        const rows = 19;
        const cols = 11;
        const pitch = 16;
        var source: [rows * cols]Input = undefined;
        for (&source, 0..) |*value, i| {
            value.* = if (Input == BF16) BF16.fromInt(i) else @floatFromInt(i);
        }
        var output: [rows * pitch]Acc = @splat(std.math.nan(Acc));
        const cs = rows * @sizeOf(Input);
        pack(Input, Acc, &output, pitch, rows, cols, std.mem.asBytes(&source), (cols - 1) * cs, -cs);
        for (0..rows) |row| {
            for (0..pitch) |col| {
                const expected: Acc = if (col < cols) @floatFromInt((cols - 1 - col) * rows + row) else 0;
                try std.testing.expectEqual(expected, output[row * pitch + col]);
            }
        }
    }
}
