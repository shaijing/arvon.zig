//! All CUDA kernels consume device views on the selected GPU.
const api = @import("../../dispatch/kernel_api.zig");
const matmul = @import("matmul.zig");

const tensors = @import("tensor.zig");
const device = @import("../../core/device.zig");
pub fn Kernel(comptime op: api.Operator) type {
    return switch (op) {
        .fill, .copy => Transfer(op),
        .matmul => Cublas,
        else => tensors.Kernel(op),
    };
}

fn Transfer(comptime id: api.Operator) type {
    return struct {
        pub const op = id;
        pub const backend = api.Backend.cuda;
        pub const coverage = api.Coverage.partial;
        pub const name = "cuda.runtime." ++ @tagName(op);

        pub fn probe(q: *const api.Query(op)) ?api.RejectReason {
            if (q.inputs[1].dtype != q.dst.dtype) return .dtype;
            return null;
        }

        pub fn run(args: *const api.Prepared(op, backend)) api.KernelError!void {
            const dev = device.Device{ .location = args.output.data.location };
            try dev.copy(args.output.data, args.output.layout, args.inputs[1].data, args.inputs[1].layout);
        }
    };
}
pub const directScalar = tensors.directScalar;
pub const castInto = tensors.castInto;
pub const available = matmul.available;
pub const clearIdleHandles = @import("handles.zig").clearIdleHandles;

const Cublas = struct {
    pub const op = api.Operator.matmul;
    pub const backend = api.Backend.cuda;
    pub const coverage = api.Coverage.partial;
    pub const name = "cuda.cublas.resident";

    pub fn probe(q: *const api.Query(op)) ?api.RejectReason {
        const dst = q.dst;
        const b = q.inputs[1];
        if (!q.inputs[0].dtype.isFloat() or !b.dtype.isFloat() or (!q.autocast and dst.dtype != q.inputs[0].dtype.promote(b.dtype)))
            return .dtype;
        if (!dst.isContiguous()) return .layout;
        return null;
    }

    pub fn run(args: *const api.Prepared(op, backend)) api.KernelError!void {
        try matmul.runResident(args.context, args.output, args.inputs[0], args.inputs[1]);
    }
};
