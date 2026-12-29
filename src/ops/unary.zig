const DType = @import("../root.zig").DType;
const Operator = @import("../dispatch/operator.zig").Operator;
const registry = @import("../dispatch/registry.zig");

pub fn promote(comptime op: Operator, dtype: DType) !DType {
    if (op == .neg and dtype == .boolean) return error.InvalidOperation;
    return switch (registry.get(op).promotion) {
        .floating => if (dtype.isFloat() or dtype.isComplex()) dtype else .float64,
        .magnitude => switch (dtype) {
            .complex64 => .float32,
            .complex128 => .float64,
            else => dtype,
        },
        else => dtype,
    };
}
