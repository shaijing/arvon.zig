//! Precision-preserving host kernels on shared MTLBuffer storage. Each GPU
//! submission waits for completion, so host access needs no extra transfer.
const api = @import("../../dispatch/kernel_api.zig");
const cpu = @import("../cpu/registry.zig");
const mutation = @import("../cpu/mutation.zig");
const metal = @import("../../runtime/metal.zig");
const View = @import("../../core/view.zig").View;
const Device = View(.metal);
const Host = View(.cpu);

fn host(v: Device) api.KernelError!Host {
    return .{ .layout = v.layout, .data = try metal.bytes(v.data), .writable = v.writable };
}

pub fn run(comptime op: api.Operator, args: *const api.Prepared(op, .metal)) api.KernelError!void {
    var inputs: api.Inputs(op, Host) = undefined;
    for (&inputs, args.inputs) |*dst, src| dst.* = try host(src);
    try cpu.Kernel(op).run(&.{
        .context = {},
        .inputs = inputs,
        .detail = args.detail,
        .output = try host(args.output),
        .compute = {},
    });
}

pub fn castInto(dst: Device, src: Device) api.KernelError!void {
    try mutation.writeBack(try host(dst), try host(src));
}
