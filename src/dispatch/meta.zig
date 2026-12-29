//! Metadata only. Shape inference never dereferences a data pointer.
const std = @import("std");
const core = @import("../root.zig");
const DType = core.DType;
const View = core.TensorView;
const Mode = @import("operator.zig").Mode;

pub const TensorMeta = struct {
    dtype: DType,
    ndim: usize,
    shape: View.Axes = View.zeros,

    pub fn init(dtype: DType, shape: []const isize) !TensorMeta {
        _ = View.count(shape, dtype.width()) orelse return error.Overflow;
        var result = TensorMeta{ .dtype = dtype, .ndim = shape.len };
        @memcpy(result.shape[0..shape.len], shape);
        return result;
    }
    pub fn dims(self: *const TensorMeta) []const isize {
        return self.shape[0..self.ndim];
    }
    pub fn validate(self: *const TensorMeta, dst: View, mode: Mode) !void {
        if (!dst.writable or dst.hasInternalOverlap()) return error.ReadOnly;
        if (!std.mem.eql(isize, self.dims(), dst.dims())) return error.IncompatibleShape;
        if (dst.dtype == self.dtype) return;
        if (mode != .inplace or (self.dtype.isComplex() and !dst.dtype.isComplex()) or
            (self.dtype.isFloat() and !dst.dtype.isFloat() and !dst.dtype.isComplex()) or
            dst.dtype == .boolean) return error.InvalidCast;
    }
};
