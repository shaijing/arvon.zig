//! All CUDA kernels consume device views on the selected GPU.
const api = @import("../../dispatch/kernel_api.zig");
const matmul = @import("matmul.zig");

const tensors = @import("tensor.zig");
const device = @import("../../core/device.zig");
pub const entries = blk: {
    const ops = @import("../../dispatch/registry.zig").operators;
    var candidates: [ops.len]type = undefined;
    for (ops, &candidates) |op, *candidate| {
        candidate.* = switch (op) {
            .fill, .copy => Transfer(op),
            .matmul => Cublas,
            else => tensors.Kernel(op),
        };
    }
    break :blk candidates;
};

fn Transfer(comptime id: api.Operator) type {
    return struct {
        pub const op = id;
        pub const backend = api.Backend.cuda;
        pub const coverage = api.Coverage.partial;
        pub const name = "cuda.runtime." ++ @tagName(op);
        pub const priority: u16 = 100;

        pub fn probe(q: *const api.Query(op)) api.Decision {
            if (!q.resident) return .{ .reject = .placement };
            if (q.b.?.dtype != q.dst.?.dtype) return .{ .reject = .dtype };
            return .{ .accept = .{} };
        }

        pub fn run(args: *const api.Prepared(op, backend), _: *api.Workspace) api.KernelError!void {
            const dev = device.Device{ .location = args.output.data.location };
            try dev.copy(args.output.data, args.output.layout, args.b.?.data, args.b.?.layout);
        }
    };
}
pub const available = matmul.available;
pub const clearIdleHandles = @import("cublas.zig").clearIdleHandles;

const Cublas = struct {
    pub const op = api.Operator.matmul;
    pub const backend = api.Backend.cuda;
    pub const coverage = api.Coverage.partial;
    pub const name = "cuda.cublas.resident";
    pub const priority: u16 = 100;

    pub fn probe(q: *const api.Query(op)) api.Decision {
        if (!q.resident) return .{ .reject = .placement };
        const dst = q.dst.?;
        const b = q.b.?;
        if (!q.a.dtype.isFloat() or !b.dtype.isFloat() or dst.dtype != q.a.dtype.promote(b.dtype))
            return .{ .reject = .dtype };
        if (!dst.isContiguous()) return .{ .reject = .layout };
        return .{ .accept = .{} };
    }

    pub fn run(args: *const api.Prepared(op, backend), _: *api.Workspace) api.KernelError!void {
        try matmul.runResident(args.output, args.a, args.b.?);
    }
};
