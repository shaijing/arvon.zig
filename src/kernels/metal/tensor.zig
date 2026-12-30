//! Metal compute kernels consume the dispatcher's broadcast and reduction layouts.
const std = @import("std");
const api = @import("../../dispatch/kernel_api.zig");
const frontend = @import("../../dispatch/registry.zig");
const Layout = @import("../../core/layout.zig").Layout;
const DType = @import("../../dtype.zig").DType;
const device = @import("../../core/device.zig");
const metal = @import("../../runtime/metal.zig");
const send = metal.send;
const allocator = @import("../../allocator.zig").allocator;
const compute = @import("compute.zig");
const View = @import("../../core/view.zig").View(.metal);
const Id = *anyopaque;

pub fn supportsFloat(dtype: DType) bool {
    return dtype.isFloat() and dtype != .float64;
}

pub fn pointwiseSupported(op: api.Operator, dtype: DType) bool {
    return switch (dtype) {
        .complex64 => switch (op) {
            .add, .sub, .mul, .neg, .div => true,
            else => false,
        },
        .int8, .uint8, .int16, .uint16, .int32, .uint32, .int64, .uint64 => switch (op) {
            .add, .sub, .mul, .floor_div, .neg, .abs => true,
            else => false,
        },
        else => false,
    };
}

fn format(dtype: DType) ?u32 {
    return switch (dtype) {
        .float32 => 0,
        .float16 => 1,
        .bfloat16 => 2,
        .complex64 => 3,
        .int8, .int16, .int32, .int64 => 4,
        .uint8, .uint16, .uint32, .uint64 => 5,
        else => null,
    };
}

// Matches tensor.metal. Dense layouts skip coordinate decomposition.
const Descriptor = extern struct {
    offset: i64 = 0,
    strides: [32]i64 = @splat(0),
    dims: [32]u32 = @splat(0),
    rank: u32 = 0,
    width: u32 = 0,
    dtype: u32 = 0,

    fn init(l: *const Layout) Descriptor {
        var d = Descriptor{ .offset = l.offset, .width = @intCast(l.dtype.width()), .dtype = format(l.dtype).? };
        if (l.isContiguous()) return d;
        for (l.dims(), l.steps()) |size, stride| {
            if (size == 1) continue;
            d.dims[d.rank] = @intCast(size);
            d.strides[d.rank] = stride;
            d.rank += 1;
        }
        return d;
    }
};

const Params = extern struct {
    a: Descriptor,
    b: Descriptor = .{},
    output: i64,
    rounding: u32 = 0,
    dtype: u32,
    op: u32,
    count: u32,
    inner: u32 = 0, // Reduction length, or 1 when pointwise has a second input.
};

pub fn Kernel(comptime id: api.Operator) type {
    const kind = frontend.get(id).kind;
    const reduction = kind == .reduction;
    return struct {
        pub const op = id;
        pub const backend = api.Backend.metal;
        pub const coverage = api.Coverage.partial;
        pub const name = "metal.compute." ++ @tagName(op);

        pub fn probe(q: *const api.Query(op)) ?api.RejectReason {
            if (!q.dst.isContiguous() or q.dst.len() > std.math.maxInt(u32)) return .layout;
            for (q.inputs ++ .{q.dst}) |l| {
                if (check(l)) |reason| return reason;
                if (!reduction and l.len() != q.dst.len()) return .layout;
            }
            if (reduction and q.detail.inner.len() > std.math.maxInt(u32)) return .layout;
            return null;
        }

        pub fn run(args: *const api.Prepared(op, backend)) api.KernelError!void {
            const dst = args.output;
            if (dst.len() == 0) return;
            var p = Params{
                .a = Descriptor.init(if (reduction) &args.detail.outer else args.inputs[0].layout),
                .output = dst.layout.offset,
                .dtype = format(dst.layout.dtype).?,
                .op = @backingInt(op),
                .count = @intCast(dst.len()),
            };
            if (reduction) {
                p.b = Descriptor.init(&args.detail.inner);
                p.b.offset = 0; // Both projections carry the source offset.
                p.inner = @intCast(args.detail.inner.len());
            } else if (kind == .binary) {
                p.b = Descriptor.init(args.inputs[1].layout);
                p.inner = 1;
            }

            try submit(dst, args.inputs[0], if (kind == .binary) args.inputs[1] else null, &p, reduction);
        }
    };
}

fn submit(dst: View, src: View, other: ?View, p: *const Params, reduction: bool) api.KernelError!void {
    const dev = device.Device{ .location = dst.data.location };
    const pool = try compute.pool();
    defer send(void, pool, "drain", .{});
    const checked = !dst.layout.dtype.isFloat();
    const state = try compute.pipeline(try dev.metalDevice(), if (checked) .checked else if (reduction) .reduction else .pointwise);
    var status = if (checked) try dev.allocate(@sizeOf(u32)) else null;
    defer if (status) |*s| s.deinit(allocator);
    const flags: ?*u32 = if (status) |*s| @ptrCast(@alignCast(try metal.bytes(s.buffer().?))) else null;
    if (flags) |f| f.* = 0;
    const command = send(?Id, try dev.metalQueue(), "commandBuffer", .{}) orelse return error.MetalFailure;
    const encoder = send(?Id, command, "computeCommandEncoder", .{}) orelse return error.MetalFailure;
    send(void, encoder, "setComputePipelineState:", .{state});
    const lhs = src.data.handle;
    const rhs = if (other) |b| b.data.handle else lhs;
    for ([_]Id{ lhs, rhs, dst.data.handle }, 0..) |buf, i| {
        send(void, encoder, "setBuffer:offset:atIndex:", .{ buf, @as(usize, 0), i });
    }
    send(void, encoder, "setBytes:length:atIndex:", .{ p, @as(usize, @sizeOf(Params)), @as(usize, 3) });
    if (status) |*s| send(void, encoder, "setBuffer:offset:atIndex:", .{ s.buffer().?.handle, @as(usize, 0), @as(usize, 4) });
    const width: usize = if (reduction) std.math.ceilPowerOfTwoAssert(usize, @min(256, @max(1, p.inner))) else 256;
    const groups = if (reduction) dst.len() else (dst.len() + width - 1) / width;
    send(void, encoder, "dispatchThreadgroups:threadsPerThreadgroup:", .{ compute.Size{ .width = groups }, compute.Size{ .width = width } });
    send(void, encoder, "endEncoding", .{});
    try compute.finish(command);
    if (flags) |f| {
        if (f.* & 2 != 0) return error.DivisionByZero;
        if (f.* & 1 != 0) return error.Overflow;
    }
}

pub fn check(l: *const Layout) ?api.RejectReason {
    if (format(l.dtype) == null) return .dtype;
    const width: isize = @intCast(l.dtype.width());
    if (@rem(l.offset, width) != 0) return .layout;
    for (l.steps()) |step| if (@rem(step, width) != 0) return .layout;
    return null;
}

pub fn castInto(dst: View, src: View) api.KernelError!void {
    return convert(dst, src, null);
}

pub fn convert(dst: View, src: View, rounding: ?DType) api.KernelError!void {
    if (!dst.data.location.eql(src.data.location)) return error.DeviceMismatch;
    if (!supportsFloat(dst.layout.dtype) or !supportsFloat(src.layout.dtype)) return error.InvalidOperation;
    if (check(dst.layout) != null or check(src.layout) != null or !dst.isContiguous() or dst.len() != src.len()) return error.InvalidOperation;
    if (dst.len() == 0) return;
    if (dst.len() > std.math.maxInt(u32)) return error.Overflow;
    try submit(dst, src, null, &.{
        .a = Descriptor.init(src.layout),
        .output = dst.layout.offset,
        .dtype = format(dst.layout.dtype).?,
        .op = @backingInt(api.Operator.copy),
        .rounding = if (rounding) |dtype| format(dtype).? else 0,
        .count = @intCast(dst.len()),
    }, false);
}
