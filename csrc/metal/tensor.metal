#include <metal_stdlib>
using namespace metal;

// Byte offsets are signed so reversed slices and broadcast strides work
// without packing. A rank of zero denotes a dense run or a scalar.
struct Layout {
    long offset;
    long strides[32];
    uint dims[32];
    uint rank, width, type;
};

struct Params {
    Layout a, b;
    long output;
    uint rounding, type, op, count, inner;
};

inline long position(constant Layout &l, uint i) {
    if (!l.rank) return l.offset + long(i) * l.width;
    long offset = l.offset;
    for (uint axis = l.rank; axis > 0; --axis) {
        uint n = l.dims[axis - 1];
        offset += long(i % n) * l.strides[axis - 1];
        i /= n;
    }
    return offset;
}

inline float read_value(device const uchar *ptr, uint type) {
    if (type == 0) return *reinterpret_cast<device const float *>(ptr);
    if (type == 1) return float(*reinterpret_cast<device const half *>(ptr));
    return as_type<float>(uint(*reinterpret_cast<device const ushort *>(ptr)) << 16);
}

inline ushort bf16(float value) {
    uint bits = as_type<uint>(value);
    // Nearest even, preserving NaNs when the payload would round away.
    return ushort(isnan(value) ? ((bits >> 16) | 64u)
                               : ((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16));
}

inline void write_value(device uchar *dst, constant Params &p, uint i, float value) {
    dst += p.output;
    if (p.type == 0) reinterpret_cast<device float *>(dst)[i] = value;
    else if (p.type == 1) reinterpret_cast<device half *>(dst)[i] = half(value);
    else reinterpret_cast<device ushort *>(dst)[i] = bf16(value);
}

kernel void pointwise(device const uchar *a [[buffer(0)]],
                      device const uchar *b [[buffer(1)]],
                      device uchar *dst [[buffer(2)]],
                      constant Params &p [[buffer(3)]],
                      uint i [[thread_position_in_grid]]) {
    if (i >= p.count) return;
    float x = read_value(a + position(p.a, i), p.a.type);
    float y = p.inner ? read_value(b + position(p.b, i), p.b.type) : 0;
    float result;
    switch (p.op) {
        case OP_copy:
            result = p.rounding == 1 ? float(half(x)) :
                     p.rounding == 2 ? as_type<float>(uint(bf16(x)) << 16) : x;
            break;
        case OP_add: result = x + y; break;
        case OP_sub: result = x - y; break;
        case OP_mul: result = x * y; break;
        case OP_div: result = x / y; break;
        case OP_floor_div: result = floor(x / y); break;
        case OP_neg: result = -x; break;
        case OP_abs: result = abs(x); break;
        case OP_sqrt: result = sqrt(x); break;
        case OP_exp: result = exp(x); break;
        case OP_log: result = log(x); break;
        default: return;
    }
    write_value(dst, p, i, result);
}

inline float combine(uint op, float x, float y) {
    if (isnan(x) || isnan(y)) return NAN;
    if (op == OP_min) return min(x, y);
    if (op == OP_max) return max(x, y);
    return x + y;
}

// One group owns a slice, including its final write. No atomics or
// intermediate device allocations are needed for multi-axis reductions.
kernel void reduction(device const uchar *a [[buffer(0)]],
                      device uchar *dst [[buffer(2)]],
                      constant Params &p [[buffer(3)]],
                      uint row [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_threadgroup]],
                      uint width [[threads_per_threadgroup]]) {
    threadgroup float sums[256];
    long base = position(p.a, row);
    float v = p.op == OP_min ? INFINITY : p.op == OP_max ? -INFINITY : 0;
    for (ulong i = lane; i < p.inner; i += width) {
        float x = read_value(a + (base + position(p.b, uint(i))), p.a.type);
        v = combine(p.op, v, p.op == OP_squares ? x * x : x);
    }
    sums[lane] = v;
    for (uint step = width / 2; step; step /= 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < step) sums[lane] = combine(p.op, sums[lane], sums[lane + step]);
    }
    if (!lane) write_value(dst, p, row, p.op == OP_mean ? sums[0] / float(p.inner) : sums[0]);
}

// Compute on unsigned magnitudes so even abs(INT64_MIN) can be checked
// without overflowing a signed intermediate. An error discards the output.
inline ulong read_bits(device const uchar *ptr, uint width) {
    switch (width) {
        case 1: return *ptr;
        case 2: return *reinterpret_cast<device const ushort *>(ptr);
        case 4: return *reinterpret_cast<device const uint *>(ptr);
        default: return *reinterpret_cast<device const ulong *>(ptr);
    }
}

inline void write_bits(device uchar *ptr, uint width, ulong bits) {
    switch (width) {
        case 1: *ptr = uchar(bits); break;
        case 2: *reinterpret_cast<device ushort *>(ptr) = ushort(bits); break;
        case 4: *reinterpret_cast<device uint *>(ptr) = uint(bits); break;
        default: *reinterpret_cast<device ulong *>(ptr) = bits; break;
    }
}

inline uint integer_op(uint op, ulong a, ulong b, ulong mask, ulong sign,
                       thread ulong &result) {
    bool na = (a & sign) != 0, nb = (b & sign) != 0;
    ulong x = na ? (-a & mask) : a;
    ulong y = nb ? (-b & mask) : b;
    bool negative = na != nb;
    ulong magnitude;
    switch (op) {
        case OP_neg:
        case OP_abs:
            negative = op == OP_neg && !na;
            magnitude = x;
            break;
        case OP_add:
        case OP_sub:
            if (op == OP_sub) nb = !nb;
            if (na == nb) {
                negative = na;
                magnitude = x + y;
                if (magnitude < x) return 1;
            } else {
                negative = x > y ? na : nb;
                magnitude = x > y ? x - y : y - x;
            }
            break;
        case OP_mul:
            if (y && x > mask / y) return 1;
            magnitude = x * y;
            break;
        case OP_floor_div:
            if (!y) return 2;
            magnitude = x / y;
            if (negative && x % y) ++magnitude;
            break;
        default: return 1;
    }
    ulong limit = negative ? sign : (mask ^ sign);
    if (magnitude > limit) return 1;
    result = negative ? -magnitude : magnitude;
    return 0;
}

inline uint complex_op(uint op, float2 a, float2 b, thread float2 &result) {
    switch (op) {
        case OP_neg: result = -a; break;
        case OP_add: result = a + b; break;
        case OP_sub: result = a - b; break;
        case OP_mul: result = a.x * b + a.y * float2(-b.y, b.x); break;
        case OP_div: {
            if (all(b == 0)) return 2;
            // Scale by the dominant component, as in src/complex.zig.
            bool swap = abs(b.x) < abs(b.y);
            float major = swap ? b.y : b.x;
            float ratio = (swap ? b.x : b.y) / major;
            float2 t = (swap ? a.yx : a) / major;
            result = float2(t.x + t.y * ratio, swap ? t.x * ratio - t.y : t.y - t.x * ratio)
                     / (1 + ratio * ratio);
            break;
        }
        default: return 1;
    }
    return 0;
}

kernel void checked(device const uchar *a [[buffer(0)]],
                    device const uchar *b [[buffer(1)]],
                    device uchar *dst [[buffer(2)]],
                    constant Params &p [[buffer(3)]],
                    device atomic_uint *flags [[buffer(4)]],
                    uint i [[thread_position_in_grid]]) {
    if (i >= p.count) return;
    a += position(p.a, i);
    if (p.inner) b += position(p.b, i);
    uint width = p.a.width;
    dst += p.output + long(i) * width;
    uint error;
    if (p.type == 3) {
        float2 x = *reinterpret_cast<device const float2 *>(a);
        float2 y = p.inner ? *reinterpret_cast<device const float2 *>(b) : float2(0);
        float2 result;
        error = complex_op(p.op, x, y, result);
        if (!error) *reinterpret_cast<device float2 *>(dst) = result;
    } else {
        ulong mask = ~0ul >> (64 - width * 8);
        ulong sign = p.type == 4 ? 1ul << (width * 8 - 1) : 0;
        ulong result;
        error = integer_op(p.op, read_bits(a, width), p.inner ? read_bits(b, width) : 0,
                           mask, sign, result);
        if (!error) write_bits(dst, width, result);
    }
    if (error) atomic_fetch_or_explicit(flags, error, memory_order_relaxed);
}
