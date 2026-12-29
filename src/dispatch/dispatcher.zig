//! Static registration and planning. All inference is data-independent.
//! A binding owns allocation and lifetimes. Kernels see only validated views.
const std = @import("std");
const core = @import("../root.zig");
const View = core.TensorView;
const ids = @import("operator.zig");
pub const Operator = ids.Operator;
pub const DispatchKey = ids.DispatchKey;
pub const Mode = ids.Mode;
pub const registry = @import("registry.zig");
pub const TensorMeta = @import("meta.zig").TensorMeta;
pub const cuda = @import("../kernels/cuda/matmul.zig");
pub const binaryType = @import("../ops/binary.zig").promote;
const unary = @import("../ops/unary.zig");
const cpuBinary = @import("../kernels/cpu/binary.zig");
const cpuUnary = @import("../kernels/cpu/unary.zig");

pub const Options = struct {
    backend: DispatchKey = .cpu,
    mode: Mode = .functional,
    axes: [View.max_rank]bool = @splat(true),
    keep: bool = false,
};

pub fn reductionId(comptime op: Operator) core.Reduction {
    return @field(core.Reduction, @tagName(op));
}

fn unsafeAlias(dst: View, src: View) bool {
    return dst.overlaps(src) and !core.mutation.sameLayout(dst, src);
}

pub fn Plan(comptime op: Operator) type {
    const schema = registry.get(op);
    const Detail = switch (schema.kind) {
        .reduction => core.ReductionPlan,
        .matmul => core.MatmulPlan,
        else => void,
    };
    return struct {
        meta: TensorMeta,
        options: Options,
        a: View,
        b: ?View,
        detail: Detail,

        pub fn init(a: View, b: ?View, options: Options) !@This() {
            if (options.mode == .inplace and !schema.supports_inplace) return error.InvalidOperation;
            if (options.mode == .out and !schema.supports_out) return error.InvalidOperation;
            if (options.backend == .cuda and op != .matmul) return error.UnsupportedBackend;
            if (options.backend == .meta and options.mode != .functional) return error.InvalidOperation;
            var x = a;
            var y = b;
            var detail: Detail = undefined;
            const meta = switch (schema.kind) {
                .binary => blk: {
                    const dtype = try binaryType(op, a.dtype, (b orelse return error.InvalidOperation).dtype, null);
                    if (options.mode == .inplace) {
                        y = b.?.broadcastTo(x.dims()) orelse return error.IncompatibleShape;
                    } else if (!View.broadcast(&x, &y.?)) return error.IncompatibleShape;
                    break :blk try TensorMeta.init(dtype, x.dims());
                },
                .unary => try TensorMeta.init(try unary.promote(op, a.dtype), a.dims()),
                .reduction => blk: {
                    detail = try core.ReductionPlan.init(a, reductionId(op), options.axes, options.keep);
                    break :blk try TensorMeta.init(detail.dtype, detail.dims());
                },
                .matmul => blk: {
                    detail = try core.MatmulPlan.init(a, b orelse return error.InvalidOperation);
                    break :blk try TensorMeta.init(detail.dtype, detail.dims());
                },
                .mutation => blk: {
                    if (options.mode != .inplace) return error.InvalidOperation;
                    const src = b orelse return error.InvalidOperation;
                    if (op == .fill and src.len() != 1) return error.InvalidOperation;
                    if (src.dtype != a.dtype) return error.InvalidCast;
                    y = src.broadcastTo(x.dims()) orelse return error.IncompatibleShape;
                    break :blk try TensorMeta.init(a.dtype, x.dims());
                },
            };
            return .{ .meta = meta, .options = options, .a = x, .b = y, .detail = detail };
        }

        // Caller-owned outputs may require staging for checked conversions,
        // non-elementwise operations or unsafe overlap with either input.
        pub fn stage(self: *const @This(), dst: View) !bool {
            try self.meta.validate(dst, self.options.mode);
            if (dst.dtype != self.meta.dtype) return true;
            return switch (schema.kind) {
                .binary => unsafeAlias(dst, self.a) or unsafeAlias(dst, self.b.?),
                .unary => unsafeAlias(dst, self.a) or (!dst.dtype.isFloat() and !dst.dtype.isComplex()),
                .matmul, .reduction => self.options.backend != .cpu or !dst.isContiguous() or
                    !(dst.dtype.isFloat() or dst.dtype.isComplex()) or dst.overlaps(self.a) or
                    (self.b != null and dst.overlaps(self.b.?)),
                .mutation => unsafeAlias(dst, self.b.?) and !(dst.isContiguous() and self.b.?.isContiguous()),
            };
        }

        pub fn run(self: *const @This(), dst: View) !void {
            try self.meta.validate(dst, .out);
            switch (self.options.backend) {
                .meta => return error.InvalidOperation,
                .cuda => if (op == .matmul) return cuda.run(dst, self.a, self.b.?) else return error.UnsupportedBackend,
                .cpu => switch (schema.kind) {
                    .binary => try cpuBinary.run(@field(core.Op, @tagName(op)), self.meta.dtype, dst, self.a, self.b.?),
                    .unary => try cpuUnary.run(op, dst, self.a),
                    .reduction, .matmul => try self.detail.run(dst),
                    .mutation => if (op == .fill) core.mutation.fill(dst, self.b.?) else core.mutation.copy(dst, self.b.?),
                },
            }
        }
    };
}

test "metadata and in-place validation use the same operator schema" {
    var a = View.init(&.{ 1, 2, 3 });
    a.writable = true;
    const b = View.init(&.{2});
    const plan = try Plan(.div).init(a, b, .{ .backend = .meta });
    try std.testing.expectEqual(core.DType.float64, plan.meta.dtype);
    try std.testing.expectEqualSlices(isize, &.{3}, plan.meta.dims());
    const ip = try Plan(.div).init(a, b, .{ .mode = .inplace });
    try std.testing.expectError(error.InvalidCast, ip.stage(a));
    try std.testing.expectError(error.IncompatibleShape, Plan(.add).init(b, a, .{ .mode = .inplace }));
}
