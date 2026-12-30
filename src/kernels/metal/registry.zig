//! Resident operations use the shared Metal command queue.
const std = @import("std");
const api = @import("../../dispatch/kernel_api.zig");
const matmul = @import("matmul.zig");
const device = @import("../../core/device.zig");
const tensor = @import("tensor.zig");
const shared = @import("shared.zig");
const Layout = @import("../../core/layout.zig").Layout;
const View = @import("../../core/view.zig").View(.metal);

pub fn castInto(dst: View, src: View) api.KernelError!void {
    if (dst.isContiguous() and tensor.supportsFloat(dst.layout.dtype) and tensor.supportsFloat(src.layout.dtype))
        return tensor.castInto(dst, src);
    return shared.castInto(dst, src);
}

pub fn Kernel(comptime op: api.Operator) type {
    return switch (op) {
        .fill, .copy => Transfer(op),
        .matmul => Numeric(MpsMatmul),
        else => Numeric(tensor.Kernel(op)),
    };
}

// Diagnostics and execution must select the same arithmetic path.
fn Numeric(comptime Native: type) type {
    return struct {
        pub const op = Native.op;
        pub const backend = api.Backend.metal;
        pub const coverage = api.Coverage.partial;
        pub const name = Native.name;

        fn native(inputs: api.Inputs(op, *const Layout), dst: *const Layout) bool {
            if (tensor.supportsFloat(dst.dtype)) {
                for (inputs) |l| if (!tensor.supportsFloat(l.dtype)) return false;
                return true;
            }
            for (inputs) |l| if (l.dtype != dst.dtype) return false;
            return tensor.pointwiseSupported(op, dst.dtype);
        }

        pub fn nameFor(q: *const api.Query(op)) [:0]const u8 {
            return if (native(q.inputs, q.dst)) name else "metal.shared.cpu." ++ @tagName(op);
        }

        pub fn probe(q: *const api.Query(op)) ?api.RejectReason {
            if (!q.dst.isContiguous()) return .layout;
            if (native(q.inputs, q.dst)) return Native.probe(q);
            return null;
        }

        pub fn run(args: *const api.Prepared(op, backend)) api.KernelError!void {
            var layouts: api.Inputs(op, *const Layout) = undefined;
            for (&layouts, args.inputs) |*l, v| l.* = v.layout;
            if (native(layouts, args.output.layout)) return Native.run(args);
            return shared.run(op, args);
        }
    };
}

fn Transfer(comptime id: api.Operator) type {
    return struct {
        pub const op = id;
        pub const backend = api.Backend.metal;
        pub const coverage = api.Coverage.partial;
        pub const name = "metal.runtime." ++ @tagName(op);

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

const MpsMatmul = struct {
    pub const op = api.Operator.matmul;
    pub const backend = api.Backend.metal;
    pub const coverage = api.Coverage.partial;
    pub const name = "metal.mps";

    pub fn probe(q: *const api.Query(op)) ?api.RejectReason {
        for (q.inputs ++ .{q.dst}) |layout| {
            if (tensor.check(layout)) |reason| return reason;
            if ((q.autocast or layout.dtype != .float32) and layout.len() > std.math.maxInt(u32)) return .layout;
        }
        if (q.autocast) {
            if (q.inputs[0].dtype != .float32 or q.inputs[1].dtype != .float32 or
                (q.dst.dtype != .float16 and q.dst.dtype != .bfloat16)) return .dtype;
        } else if (q.dst.dtype != q.inputs[0].dtype.promote(q.inputs[1].dtype)) return .dtype;
        if (!q.dst.isContiguous()) return .layout;
        return null;
    }

    pub fn run(args: *const api.Prepared(op, backend)) api.KernelError!void {
        return matmul.run(args.output, args.inputs[0], args.inputs[1]);
    }
};
