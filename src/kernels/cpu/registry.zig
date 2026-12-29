//! The CPU backend implements every primitive. SIMD and thread selection
//! remain inside the respective kernels, not in the cross-device table.
const mutation = @import("mutation.zig");
const api = @import("../../dispatch/kernel_api.zig");
const frontend = @import("../../dispatch/registry.zig");
const binary = @import("binary.zig");
const unary = @import("unary.zig");
const reduction = @import("reduction.zig");
const matmul = @import("matmul.zig");

pub const entries = blk: {
    var candidates: [frontend.operators.len]type = undefined;
    for (frontend.operators, 0..) |op, i| candidates[i] = Cpu(op);
    break :blk candidates;
};

pub fn coverage(_: api.Operator) api.Coverage {
    return .full;
}

fn Cpu(comptime id: api.Operator) type {
    // An exhaustive mapping keeps new frontend operators from advertising
    // CPU coverage until their implementation has been explicitly selected.
    const kind: @import("../../dispatch/primitive.zig").Kind = switch (id) {
        .add, .sub, .mul, .div, .floor_div => .binary,
        .neg, .abs, .sqrt, .exp, .log => .unary,
        .sum, .squares, .mean, .min, .max => .reduction,
        .matmul => .matmul,
        .fill, .copy => .mutation,
    };
    if (kind != frontend.get(id).kind) @compileError("CPU signature mismatch for " ++ @tagName(id));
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
                .binary => try binary.run(op, dst.layout.dtype, dst, args.a, args.b.?),
                .unary => try unary.run(op, dst, args.a),
                .matmul => try matmul.run(args.detail, .{ args.a.data, args.b.?.data }, dst),
                .reduction => switch (dst) {
                    .tensor => |result| try reduction.run(op, args.a.data, args.detail, result),
                    .scalar => |result| result.* = try reduction.reduce(args.a, op),
                },
                .mutation => if (op == .fill) mutation.fill(dst, args.b.?) else mutation.copy(dst, args.b.?),
            }
        }
    };
}
