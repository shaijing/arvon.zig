//! Shared kernel contract. A query borrows only layout metadata. Data
//! pointers and device handles are handed to the selected implementation
//! only for the duration of a synchronous execution.
const DeviceView = @import("../core/view.zig").View;
const MatmulPlan = @import("../ops/matmul.zig").Plan;
const ReductionPlan = @import("../ops/reduction.zig").Plan;
const registry = @import("registry.zig");
const Layout = @import("../core/layout.zig").Layout;
pub const Operator = @import("primitive.zig").Operator;
pub const Backend = @import("primitive.zig").Backend;
pub const Coverage = enum { full, partial, missing };
pub const RejectReason = enum { dtype, layout };
pub const KernelError = error{
    InvalidOperation,
    UnsupportedBackend,
    Overflow,
    EmptyReduction,
    DivisionByZero,
    IncompatibleShape,
    DeviceMismatch,
    CudaUnavailable,
    CudnnUnavailable,
    CutensorUnavailable,
    NppUnavailable,
    CudaFailure,
    MetalUnavailable,
    MetalFailure,
    OutOfMemory,
};

pub fn Detail(comptime op: Operator) type {
    return switch (registry.get(op).kind) {
        .matmul => MatmulPlan,
        .reduction => ReductionPlan,
        else => void,
    };
}

pub fn Query(comptime op: Operator) type {
    return struct {
        pub const operator = op;
        a: *const Layout,
        b: ?*const Layout,
        dst: *const Layout,
        detail: *const Detail(op),

        pub inline fn init(a: *const Layout, b: ?*const Layout, dst: *const Layout, detail: *const Detail(op)) @This() {
            return .{
                .a = a,
                .b = b,
                .dst = dst,
                .detail = detail,
            };
        }
    };
}

pub fn Prepared(comptime op: Operator, comptime memory: Backend) type {
    const V = DeviceView(memory);
    return struct {
        pub const operator = op;
        pub const target = memory;
        a: V,
        b: ?V,
        detail: *const Detail(op),
        output: V,
    };
}
