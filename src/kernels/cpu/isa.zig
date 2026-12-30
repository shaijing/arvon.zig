//! GEMM instruction selection for the resolved Zig target. The native
//! target already accounts for OS support for saving the x86 ZMM state.
const std = @import("std");
const builtin = @import("builtin");
const cpu = builtin.cpu;
const avx512 = builtin.zig_backend == .stage2_llvm and cpu.arch.isX86() and cpu.has(.x86, .avx512f);
pub const has_avx2 = cpu.arch.isX86() and cpu.has(.x86, .avx2);
pub const arrow_lake_s = has_avx2 and cpu.has(.x86, .fma) and std.mem.eql(u8, cpu.model.name, "arrowlake_s");
pub const has_bf16 = avx512 and cpu.has(.x86, .avx512bf16);

pub inline fn mulAdd(a: anytype, b: @TypeOf(a), c: @TypeOf(a)) @TypeOf(a) {
    const fused = (cpu.arch.isX86() and cpu.has(.x86, .fma)) or
        (cpu.arch.isAARCH64() and cpu.has(.aarch64, .neon));
    return if (fused) @mulAdd(@TypeOf(a), a, b, c) else a * b + c;
}

pub fn vectorLength(comptime T: type) ?comptime_int {
    // GEMM explicitly uses full-width vectors even on targets where the
    // general-purpose autovectorizer prefers 256-bit instructions.
    if (avx512) return 512 / @bitSizeOf(T);
    if (has_avx2) return 256 / @bitSizeOf(T);
    return std.simd.suggestVectorLength(T);
}

const F = @Vector(16, f32);
const U = @Vector(16, u32);
const H = @Vector(16, u16);

/// VCVTNEPS2BF16 flushes denormal inputs. Repair those lanes with the
/// same round-to-nearest-even rule used by the software conversion.
pub inline fn narrowBf16(x: F) H {
    const converted = asm ("vcvtneps2bf16 %[x], %[dst]"
        : [dst] "=v" (-> H),
        : [x] "v" (x),
    );
    const bits: U = @bitCast(x);
    const mag = bits & @as(U, @splat(0x7fffffff));
    const tiny = (mag -% @as(U, @splat(1))) < @as(U, @splat(0x007fffff));
    if (!@reduce(.Or, tiny)) return converted;
    const odd = (bits >> @splat(16)) & @as(U, @splat(1));
    const rounded = (bits +% @as(U, @splat(0x7fff)) +% odd) >> @splat(16);
    return @truncate(@select(u32, tiny, rounded, @as(U, converted)));
}

// VDPBF16PS flushes subnormals on both input and output. BF16 values with
// magnitude >= 2^-56 are multiples of 2^-63, so every nonzero product or
// sum is a multiple of at least 2^-126. Fall back for smaller nonzero values.
pub fn safeForDot(values: []align(1) const f32) bool {
    const limit = 0x23800000; // f32 bits of 2^-56
    var i: usize = 0;
    var smallest: U = @splat(std.math.maxInt(u32));
    while (i + 16 <= values.len) : (i += 16) {
        const x: F = values[i..][0..16].*;
        const abs = @as(U, @bitCast(x)) & @as(U, @splat(0x7fffffff));
        smallest = @min(smallest, abs -% @as(U, @splat(1)));
    }
    if (@reduce(.Min, smallest) < limit - 1) return false;
    for (values[i..]) |x| {
        const abs = @as(u32, @bitCast(x)) & 0x7fffffff;
        if (abs -% 1 < limit - 1) return false;
    }
    return true;
}

inline fn pair(first: F, second: F) U {
    // Widened BF16 values have zero low words. Hardware accumulates the
    // high product first, followed by the low product.
    return @as(U, @bitCast(first)) | (@as(U, @bitCast(second)) >> @splat(16));
}

inline fn dot(x: U, y: U, z: F) F {
    // Exercise the exact same packing and tile loop in tests on hosts
    // without AVX512_BF16. Only normal-range operands reach this point.
    if (builtin.is_test and !has_bf16) {
        const mask: U = @splat(0xffff0000);
        const high = @mulAdd(F, @bitCast(x & mask), @bitCast(y & mask), z);
        return @mulAdd(F, @bitCast(x << @splat(16)), @bitCast(y << @splat(16)), high);
    }
    return asm ("vdpbf16ps %[y], %[x], %[acc]"
        : [acc] "=v" (-> F),
        : [x] "v" (x),
          [y] "v" (y),
          [z] "0" (z),
    );
}

/// Reuse widened A and B panels so a worker can fall back without
/// repacking. All accumulated results stay f32 across K blocks.
pub fn bf16Tile(
    comptime n: usize,
    rows: anytype,
    panel: [*]align(64) const f32,
    size: usize,
    acc: *[n][2]F,
    safe_rhs: bool,
) void {
    const b: [*]const [2]F = @ptrCast(panel);
    var k: usize = 0;
    var safe = safe_rhs;
    inline for (0..n) |r| {
        safe = safe and safeForDot(rows[r][0..size]);
        // A previous K block may have ended on a tiny f32 partial sum.
        const prior: *const [32]f32 = @ptrCast(&acc[r]);
        safe = safe and safeForDot(prior);
    }
    if (safe) {
        while (k + 1 < size) : (k += 2) {
            const rhs = [2]U{ pair(b[k][0], b[k + 1][0]), pair(b[k][1], b[k + 1][1]) };
            inline for (0..n) |r| {
                const lhs = pair(@splat(rows[r][k]), @splat(rows[r][k + 1]));
                inline for (0..2) |j| acc[r][j] = dot(lhs, rhs[j], acc[r][j]);
            }
        }
    }
    // One odd K tail, or all products if any value needs gradual underflow.
    while (k < size) : (k += 1) {
        inline for (0..n) |r| {
            inline for (0..2) |j| acc[r][j] = @mulAdd(F, @splat(rows[r][k]), b[k][j], acc[r][j]);
        }
    }
}

test "BF16 pair order and safe range" {
    const packed_pair = pair(@splat(1.0), @splat(-2.0));
    try std.testing.expectEqual(@as(u32, 0x3f80c000), packed_pair[0]);
    var inputs: [33]f32 = @splat(0);
    inputs[0] = -0.0;
    inputs[2] = -0x1p-56;
    try std.testing.expect(safeForDot(&inputs));
    inputs[29] = 0x1p-57;
    try std.testing.expect(!safeForDot(&inputs));
    inputs[29] = 0;
    inputs[32] = -0x1p-133;
    try std.testing.expect(!safeForDot(&inputs));
}

test "BF16 dot preserves order, odd depth, and tiny products" {
    var panel: [3 * 32]f32 align(64) = @splat(1);
    const values = [_]f32{ -0x1p24, 1, 2 };
    const rows = [_][*]const f32{&values};
    var acc: [1][2]F = @splat(@splat(@splat(0x1p24)));
    bf16Tile(1, &rows, &panel, 3, &acc, safeForDot(&panel));
    try std.testing.expectEqual(@as(f32, 3), acc[0][1][15]);
    panel[0] = 0x1p-90;
    const tiny = [_]f32{ 0x1p-40, 0 };
    const tiny_rows = [_][*]const f32{&tiny};
    acc = @splat(@splat(@splat(0)));
    bf16Tile(1, &tiny_rows, &panel, 2, &acc, safeForDot(&panel));
    try std.testing.expectEqual(@as(f32, 0x1p-130), acc[0][0][0]);
    if (has_bf16) {
        const denorm = narrowBf16(@splat(0x1p-133));
        try std.testing.expectEqual(@as(u16, 1), denorm[0]);
    }
}
