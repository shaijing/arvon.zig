//! The CPU backend implements every primitive. SIMD and thread selection
//! remain inside the respective kernels, not in the cross-device table.
const mutation = @import("mutation.zig");
const api = @import("../../dispatch/kernel_api.zig");
const frontend = @import("../../dispatch/registry.zig");
const binary = @import("binary.zig");
const unary = @import("unary.zig");
const reduction = @import("reduction.zig");
const matmul = @import("matmul.zig");

pub fn Kernel(comptime id: api.Operator) type {
    const kind = frontend.definition(id).schema.kind;
    return struct {
        pub const op = id;
        pub const backend = api.Backend.cpu;
        pub const coverage = api.Coverage.full;
        pub const name = "cpu." ++ @tagName(op);

        pub fn probe(q: *const api.Query(op)) ?api.RejectReason {
            if (kind == .matmul or kind == .reduction) {
                if (!q.dst.isContiguous()) return .layout;
            }
            return null;
        }

        pub fn run(args: *const api.Prepared(op, backend)) api.KernelError!void {
            const dst = args.output;
            switch (kind) {
                .binary => try binary.run(op, dst.layout.dtype, dst, args.a, args.b.?),
                .unary => try unary.run(op, dst, args.a),
                .matmul => try matmul.run(args.detail, .{ args.a.data, args.b.?.data }, dst),
                .reduction => try reduction.run(op, args.a.data, args.detail, dst),
                .mutation => switch (op) {
                    .fill => mutation.fill(dst, args.b.?),
                    .copy => mutation.copy(dst, args.b.?),
                    else => @compileError("missing CPU mutation: " ++ @tagName(op)),
                },
            }
        }
    };
}
