//! Stable compile-time identities, independent of Python spelling or device.
pub const Operator = enum(u16) {
    add = 0,
    sub = 1,
    mul = 2,
    div = 3,
    floor_div = 4,
    neg = 5,
    abs = 6,
    sqrt = 7,
    exp = 8,
    log = 9,
    sum = 10,
    squares = 11,
    mean = 12,
    min = 13,
    max = 14,
    matmul = 15,
    fill = 16,
    copy = 17,
};
pub const DispatchKey = enum { cpu, meta, cuda, metal, auto };
pub const Mode = enum { functional, inplace, out };

/// Execution location. A metadata-only query never enters a kernel bucket.
pub const Backend = enum { cpu, cuda, metal };
