//! MPS-backed operations use the shared Metal command queue.
const api = @import("../../dispatch/kernel_api.zig");
const matmul = @import("matmul.zig");

pub const entries = .{MpsMatmul};
pub fn coverage(op: api.Operator) api.Coverage {
    return switch (op) {
        .matmul => .partial,
        .add, .sub, .mul, .div, .floor_div, .neg, .abs, .sqrt, .exp, .log, .sum, .squares, .mean, .min, .max, .fill, .copy => .missing,
    };
}

const MpsMatmul = struct {
    pub const op = api.Operator.matmul;
    pub const backend = api.Backend.metal;
    pub const name = "metal.mps";
    pub const priority: u16 = 100;

    pub fn probe(q: *const api.Query(op)) api.Decision {
        if (!q.resident) return .{ .reject = .placement };
        if (q.a.dtype != .float32 or q.b.?.dtype != .float32 or q.dst.?.dtype != .float32) return .{ .reject = .dtype };
        if (!q.dst.?.contiguous()) return .{ .reject = .layout };
        return .{ .accept = .{} };
    }

    pub fn run(args: *const api.Prepared(op, backend), _: *api.Workspace) api.KernelError!void {
        return matmul.run(args.output.*, args.a.*, args.b.?.*, args.buffers.?);
    }
};
