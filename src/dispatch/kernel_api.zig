//! Shared kernel contract. A query borrows only layout metadata. Data
//! pointers and device handles are handed to the selected implementation
//! only for the duration of submission.
const Precision = @import("promotion.zig").Precision;
const DType = @import("../dtype.zig").DType;
const DeviceView = @import("../core/view.zig").View;
const MatmulPlan = @import("../ops/matmul.zig").Plan;
const ReductionPlan = @import("../ops/reduction.zig").Plan;
const registry = @import("registry.zig");
const Layout = @import("../core/layout.zig").Layout;
pub const Operator = @import("primitive.zig").Operator;
pub const Backend = @import("primitive.zig").Backend;
pub const Coverage = enum { full, partial, missing };
pub const RejectReason = enum { dtype, layout };

/// Optional kernel constraints applied before planning the output layout.
/// Logical result types and alias checks remain common to all backends.
pub const Policy = struct {
    accumulator: ?Precision = null,
    temporary_dtype: ?DType = null,
    stage: bool = false,
};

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
        .binary => Inputs(op, u32), // One physical broadcast mask per input.
        .matmul => MatmulPlan,
        .reduction => ReductionPlan,
        else => void,
    };
}

pub fn Inputs(comptime op: Operator, comptime T: type) type {
    return [registry.get(op).arity()]T;
}

pub fn Query(comptime op: Operator) type {
    return struct {
        pub const operator = op;
        weak: ?usize = null,
        autocast: bool = false,
        inputs: Inputs(op, *const Layout),
        dst: *const Layout,
        compute: Precision,
        detail: *const Detail(op),

        pub inline fn init(inputs: Inputs(op, *const Layout), dst: *const Layout, detail: *const Detail(op), compute: Precision) @This() {
            return .{ .inputs = inputs, .dst = dst, .detail = detail, .compute = compute };
        }
    };
}

pub fn Prepared(comptime op: Operator, comptime memory: Backend) type {
    const V = DeviceView(memory);
    return struct {
        pub const operator = op;
        pub const target = memory;
        weak: ?usize = null,
        context: if (memory == .cuda) *const @import("../runtime/cuda.zig").ExecutionContext else void,
        inputs: Inputs(op, V),
        detail: *const Detail(op),
        output: V,
        compute: if (memory == .cpu) void else Precision,
    };
}
