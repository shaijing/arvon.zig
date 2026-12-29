const core = @import("../root.zig");
const DType = core.DType;
const Operator = @import("../dispatch/operator.zig").Operator;
const registry = @import("../dispatch/registry.zig");

// Python scalars have weak precision. A zero-dimensional Tensor is a strong operand.
pub fn promote(comptime op: Operator, a: DType, b: DType, weak: ?u1) !DType {
    var dtype = if (weak) |i| (if (i == 0) b else a) else a.promote(b);
    if (weak) |i| {
        const kind = if (i == 0) a else b;
        if (dtype == .boolean) dtype = kind;
        if (kind.isComplex() and !dtype.isComplex())
            dtype = if (dtype == .bfloat16 or dtype == .float16 or dtype == .float32) .complex64 else .complex128;
        if (kind.isFloat() and !dtype.isFloat() and !dtype.isComplex()) dtype = .float64;
    }
    if (registry.get(op).promotion == .floating and !dtype.isFloat() and !dtype.isComplex()) return .float64;
    if (op == .floor_div and dtype == .boolean) return .int8;
    if ((op == .floor_div and dtype.isComplex()) or (op == .sub and dtype == .boolean)) return error.InvalidOperation;
    return dtype;
}
