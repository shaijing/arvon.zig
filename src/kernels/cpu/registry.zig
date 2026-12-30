//! The CPU backend implements every primitive. SIMD and thread selection
//! remain inside the respective kernels, not in the cross-device table.
const mutation = @import("mutation.zig");
const api = @import("../../dispatch/kernel_api.zig");
const frontend = @import("../../dispatch/registry.zig");
const binary = @import("binary.zig");
const unary = @import("unary.zig");
const reduction = @import("reduction.zig");
const matmul = @import("matmul.zig");
const DType = @import("../../dtype.zig").DType;

pub fn Kernel(comptime id: api.Operator) type {
    const kind = frontend.get(id).kind;
    return struct {
        pub const op = id;
        pub const backend = api.Backend.cpu;
        pub const coverage = api.Coverage.full;
        pub const name = "cpu." ++ @tagName(op);

        pub fn policy(_: DType, out: ?DType) api.Policy {
            const d = out orelse return .{};
            const checked = kind == .unary or kind == .matmul or kind == .reduction;
            return .{ .stage = checked and !d.isFloat() and !d.isComplex() };
        }

        pub fn probe(q: *const api.Query(op)) ?api.RejectReason {
            if (kind == .matmul or kind == .reduction) {
                if (!q.dst.isContiguous()) return .layout;
            }
            return null;
        }

        pub fn run(args: *const api.Prepared(op, backend)) api.KernelError!void {
            const dst = args.output;
            switch (kind) {
                .binary => try binary.run(op, dst.layout.dtype, dst, args.inputs[0], args.inputs[1]),
                .unary => try unary.run(op, dst, args.inputs[0]),
                .matmul => try matmul.run(args.detail, .{ args.inputs[0].data, args.inputs[1].data }, dst),
                .reduction => try reduction.run(op, args.inputs[0].data, args.detail, dst),
                .mutation => switch (op) {
                    .fill => mutation.fill(dst, args.inputs[1]),
                    .copy => mutation.copy(dst, args.inputs[1]),
                    else => @compileError("missing CPU mutation: " ++ @tagName(op)),
                },
            }
        }
    };
}
