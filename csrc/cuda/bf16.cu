using bf16 = unsigned short;
__device__ bf16 narrow(float x) {
    unsigned u = __float_as_uint(x);
    if ((u & 0x7fffffffU) > 0x7f800000U) return (u >> 16) | 0x40;
    return (u + 0x7fffU + ((u >> 16) & 1)) >> 16;
}
__device__ bf16 narrow(double x) {
    // Truncate and keep a sticky bit to avoid double rounding at ties.
    float f = __double2float_rz(x);
    return narrow(__uint_as_float(__float_as_uint(f) | (double(f) != x)));
}
__device__ float widen(bf16 x) {
    if ((x & 0x7fff) > 0x7f80) x |= 0x40;
    return __uint_as_float(unsigned(x) << 16);
}
#define CAST(name, A, B, op) \
extern "C" __global__ void name(const A* src, B* dst, unsigned n) { \
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x; \
    if (i < n) dst[i] = op(src[i]); \
}
CAST(from32, float, bf16, narrow)
CAST(from64, double, bf16, narrow)
CAST(to32, bf16, float, widen)
CAST(to64, bf16, double, widen)
