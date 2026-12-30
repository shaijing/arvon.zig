//! Device copies and fills share the same broadcasted source layout.
const api = @import("../dispatch/kernel_api.zig");
const device = @import("../core/device.zig");

pub fn Kernel(comptime target: api.Backend, comptime id: api.Operator) type {
    return struct {
        pub const op = id;
        pub const backend = target;
        pub const coverage = api.Coverage.partial;
        pub const name = @tagName(backend) ++ ".runtime." ++ @tagName(op);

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
