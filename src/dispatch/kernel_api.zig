//! Shared kernel contract. A query borrows only layout metadata. Data
//! pointers and device handles are handed to the selected implementation
//! only for the duration of a synchronous execution.
const std = @import("std");
const core = @import("../root.zig");
const registry = @import("registry.zig");
const device = @import("../core/device.zig");
const View = core.TensorView;
pub const Operator = @import("operator.zig").Operator;
pub const Backend = @import("operator.zig").Backend;
pub const Coverage = enum { full, partial, missing };
pub const RejectReason = enum { dtype, layout, placement, precision, workspace, unsupported_isa };
pub const Needs = struct { shared_bytes: usize = 0 };
pub const Decision = union(enum) { accept: Needs, reject: RejectReason };
pub const KernelError = error{
    InvalidOperation,
    UnsupportedBackend,
    Overflow,
    EmptyReduction,
    DivisionByZero,
    IncompatibleShape,
    DeviceMismatch,
    CudaUnavailable,
    CudaFailure,
    MetalUnavailable,
    MetalFailure,
    OutOfMemory,
};
pub const Resident = struct { a: device.Buffer, b: ?device.Buffer, dst: device.Buffer };

pub const Workspace = struct {
    shared: []align(64) u8 = &.{},

    pub fn init(needs: Needs) !Workspace {
        if (needs.shared_bytes == 0) return .{};
        return .{ .shared = try core.memory.allocator.alignedAlloc(u8, .@"64", needs.shared_bytes) };
    }

    pub fn deinit(self: *Workspace) void {
        if (self.shared.len != 0) core.memory.allocator.free(self.shared);
        self.* = undefined;
    }
};

pub fn Detail(comptime op: Operator) type {
    return switch (registry.get(op).kind) {
        .matmul => core.MatmulPlan,
        .reduction => core.ReductionPlan,
        else => void,
    };
}

const Operand = struct {
    dtype: core.DType,
    shape: []const isize,
    strides: []const isize,
    offset: isize,

    // Keep expensive layout checks lazy. Elementwise kernels accept every
    // stride and do not need to walk all dimensions again during selection.
    pub fn contiguous(self: Operand) bool {
        return core.StridedLayout.contiguous(self.shape, self.strides, self.dtype.width(), false);
    }

    pub fn bytes(self: Operand) usize {
        var size = self.dtype.width();
        for (self.shape) |dim| size *= @as(usize, @intCast(dim));
        return size;
    }

    inline fn from(v: *const View) Operand {
        return .{
            .dtype = v.dtype,
            .shape = v.dims(),
            .strides = v.strides[0..v.ndim],
            .offset = v.offset,
        };
    }
};

const MatmulDims = struct { m: usize, n: usize, k: usize, batches: usize };

pub fn Query(comptime op: Operator) type {
    return struct {
        pub const operator = op;
        a: Operand,
        b: ?Operand,
        dst: ?Operand,
        resident: bool,
        matrix: if (op == .matmul) MatmulDims else void,
        workspace_limit: usize = std.math.maxInt(usize),

        pub inline fn init(a: *const View, b: ?*const View, dst: ?*const View, detail: *const Detail(op), resident: bool) @This() {
            return .{
                .a = Operand.from(a),
                .b = if (b) |v| Operand.from(v) else null,
                .dst = if (dst) |v| Operand.from(v) else null,
                .resident = resident,
                .matrix = if (op == .matmul) .{ .m = detail.rows, .n = detail.cols, .k = detail.inner, .batches = detail.left.len() } else {},
            };
        }
    };
}

// Only reductions can use the unrounded wide-scalar result path.
const ReductionTarget = union(enum) { tensor: *const View, scalar: *core.Result };
pub fn Prepared(comptime op: Operator, comptime backend: Backend) type {
    return struct {
        pub const operator = op;
        pub const target = backend;
        a: *const View,
        b: ?*const View,
        detail: *const Detail(op),
        output: if (registry.get(op).kind == .reduction) ReductionTarget else *const View,
        buffers: if (backend == .cpu) void else ?Resident,
    };
}
