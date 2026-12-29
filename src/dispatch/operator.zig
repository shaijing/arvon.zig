//! Stable compile-time identities, independent of Python spelling or device.
pub const Operator = enum {
    add,
    sub,
    mul,
    div,
    floor_div,
    neg,
    abs,
    sqrt,
    exp,
    log,
    sum,
    squares,
    mean,
    min,
    max,
    matmul,
    fill,
    copy,
};
pub const DispatchKey = enum { cpu, meta, cuda };
pub const Mode = enum { functional, inplace, out };
