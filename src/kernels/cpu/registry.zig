//! The CPU backend implements every primitive. SIMD and thread selection
//! remain inside the respective kernels, not in the cross-device table.
const core = @import("../../root.zig");
const api = @import("../../dispatch/kernel_api.zig");
const frontend = @import("../../dispatch/registry.zig");
const binary = @import("binary.zig");
const unary = @import("unary.zig");
const reduction = @import("reduction.zig");
const matmul = @import("matmul.zig");
const outputType = @import("../../dispatch/promotion.zig").reductionType;

pub const entries = .{
    Cpu(.add),    Cpu(.sub),     Cpu(.mul),  Cpu(.div), Cpu(.floor_div),
    Cpu(.neg),    Cpu(.abs),     Cpu(.sqrt), Cpu(.exp), Cpu(.log),
    Cpu(.sum),    Cpu(.squares), Cpu(.mean), Cpu(.min), Cpu(.max),
    Cpu(.matmul), Cpu(.fill),    Cpu(.copy),
};

pub fn coverage(_: api.Operator) api.Coverage {
    return .full;
}

fn Cpu(comptime id: api.Operator) type {
    const kind = frontend.get(id).kind;
    return struct {
        pub const op = id;
        pub const backend = api.Backend.cpu;
        pub const name = "cpu." ++ @tagName(op);
        pub const priority: u16 = 100;

        pub fn probe(q: *const api.Query(op)) api.Decision {
            if (q.resident) return .{ .reject = .placement };
            if (kind == .matmul or kind == .reduction) {
                if (q.dst) |d| if (!d.isContiguous()) return .{ .reject = .layout };
            }
            return .{ .accept = .{} };
        }

        pub fn run(args: *const api.Prepared(op, backend), _: *api.Workspace) api.KernelError!void {
            const dst = args.output;
            switch (kind) {
                .binary => try binary.run(@field(core.Op, @tagName(id)), dst.layout.dtype, dst, args.a, args.b.?),
                .unary => try unary.run(op, dst, args.a),
                .matmul => try matmul.run(args.detail, .{ args.a.data, args.b.?.data }, dst),
                .reduction => switch (dst) {
                    .tensor => |result| try reduction.run(args.a.data, &args.detail.inner, &args.detail.outer, args.detail.op, result, outputType),
                    .scalar => |result| result.* = try core.reduce(args.a, args.detail.op),
                },
                .mutation => if (op == .fill) core.mutation.fill(dst, args.b.?) else core.mutation.copy(dst, args.b.?),
            }
        }
    };
}
