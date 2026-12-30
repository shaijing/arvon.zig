//! MPS-backed operations use the shared Metal command queue.
const api = @import("../../dispatch/kernel_api.zig");
const matmul = @import("matmul.zig");

pub fn Kernel(comptime op: api.Operator) ?type {
    return if (op == .matmul) MpsMatmul else null;
}

const MpsMatmul = struct {
    pub const op = api.Operator.matmul;
    pub const backend = api.Backend.metal;
    pub const coverage = api.Coverage.partial;
    pub const name = "metal.mps";

    pub fn probe(q: *const api.Query(op)) ?api.RejectReason {
        if (q.inputs[0].dtype != .float32 or q.inputs[1].dtype != .float32 or q.dst.dtype != .float32) return .dtype;
        if (!q.dst.isContiguous()) return .layout;
        return null;
    }

    pub fn run(args: *const api.Prepared(op, backend)) api.KernelError!void {
        return matmul.run(args.output, args.inputs[0], args.inputs[1]);
    }
};
