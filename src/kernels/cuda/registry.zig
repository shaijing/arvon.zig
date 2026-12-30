//! NVIDIA library kernels. A staged call packs host
//! memory, whereas a resident call retains and consumes CUDA allocations.
const api = @import("../../dispatch/kernel_api.zig");
const matmul = @import("matmul.zig");

const tensors = @import("tensor.zig");
const device = @import("../../core/device.zig");
pub const entries = blk: {
    const ops = @import("../../dispatch/registry.zig").operators;
    var candidates: [2 * ops.len]type = undefined;
    var count = 0;
    for (ops) |op| {
        switch (op) {
            .fill, .copy => {
                candidates[count] = Transfer(op);
                count += 1;
            },
            else => {
                for (.{ true, false }) |resident| {
                    candidates[count] = if (op == .matmul) Cublas(resident) else tensors.Kernel(op, resident);
                    count += 1;
                }
            },
        }
    }
    break :blk candidates[0..count].*;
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

fn Cublas(comptime resident: bool) type {
    return struct {
        pub const op = api.Operator.matmul;
        pub const backend = api.Backend.cuda;
        pub const coverage = api.Coverage.partial;
        pub const memory: api.Backend = if (resident) .cuda else .cpu;
        pub const name = if (resident) "cuda.cublas.resident" else "cuda.cublas.staged";
        pub const priority: u16 = if (resident) 100 else 10;
        // Explicit host-to-CUDA requests may stage after native candidates
        // decline. Device inputs never fall back to host staging.
        pub const fallback = !resident;

        pub fn probe(q: *const api.Query(op)) api.Decision {
            if (resident != q.resident) return .{ .reject = .placement };
            const dst = q.dst.?;
            const b = q.b.?;
            if (!q.a.dtype.isFloat() or !b.dtype.isFloat() or dst.dtype != q.a.dtype.promote(b.dtype))
                return .{ .reject = .dtype };
            if (!dst.isContiguous()) return .{ .reject = .layout };
            // Uploads are serialized, so a single host packing area suffices.
            const bytes = if (resident or dst.nbytes() == 0 or q.detail.inner == 0) 0 else @max(if (q.a.isContiguous()) 0 else q.a.nbytes(), if (b.isContiguous()) 0 else b.nbytes());
            return .{ .accept = .{ .shared_bytes = bytes } };
        }

        pub fn run(args: *const api.Prepared(op, memory), ws: *api.Workspace) api.KernelError!void {
            if (resident) {
                return matmul.runResident(args.output, args.a, args.b.?);
            }
            return matmul.runStaged(args.output, args.a, args.b.?, ws.shared);
        }
    };
}
