//! FP32 resident Metal matmul. All MPS objects stay live under the local
//! autorelease pool until the command buffer has finished.
const core = @import("../../root.zig");
const View = core.TensorView;
const device = @import("../../core/device.zig");
const api = @import("../../dispatch/kernel_api.zig");
const metal = @import("../../core/storage/metal.zig");
const send = metal.send;
const matrix = @import("../device_matrix.zig");
const Id = *anyopaque;

fn class(name: [:0]const u8) device.Error!Id {
    return metal.getClass(name) orelse error.MetalUnavailable;
}

fn alloc(name: [:0]const u8) device.Error!Id {
    return send(?Id, try class(name), "alloc", .{}) orelse error.OutOfMemory;
}

fn descriptor(rows: usize, cols: usize) device.Error!Id {
    const float32: u32 = 0x10000000 | 32; // MPSDataTypeFloat32
    return send(?Id, try class("MPSMatrixDescriptor"), "matrixDescriptorWithRows:columns:rowBytes:dataType:", .{
        rows, cols, cols * @sizeOf(f32), float32,
    }) orelse error.MetalFailure;
}

fn bind(buffer: device.Buffer, offset: usize, desc: Id) device.Error!Id {
    return send(?Id, try alloc("MPSMatrix"), "initWithBuffer:offset:descriptor:", .{ buffer.handle, offset, desc }) orelse error.MetalFailure;
}

pub fn run(dst: View, a: View, b: View, buffers: api.Resident) device.Error!void {
    const dev = device.Device{ .location = buffers.dst.location };
    const gpu = try dev.metalDevice();
    if (dst.len() == 0) return;
    const start: usize = @intCast(dst.offset);
    if (a.shape[a.ndim - 1] == 0) {
        const bytes = try metal.bytes(buffers.dst);
        @memset(bytes[start..][0..dst.nbytes()], 0);
        return;
    }
    var left = try matrix.Input.init(a, buffers.a);
    defer left.deinit();
    var right = try matrix.Input.init(b, buffers.b.?);
    defer right.deinit();
    const plan = core.MatmulPlan.initPrepared(matrix.dense(a), matrix.dense(b), dst.dtype, dst.dims());
    const pool = send(?Id, try class("NSAutoreleasePool"), "new", .{}) orelse return error.OutOfMemory;
    defer send(void, pool, "drain", .{});
    const op = send(?Id, try alloc("MPSMatrixMultiplication"), "initWithDevice:transposeLeft:transposeRight:resultRows:resultColumns:interiorColumns:alpha:beta:", .{
        gpu, @as(bool, false), @as(bool, false), plan.rows, plan.cols, plan.inner, @as(f64, 1), @as(f64, 0),
    }) orelse return error.MetalFailure;
    defer send(void, op, "release", .{});
    const desc_a = try descriptor(plan.rows, plan.inner);
    const desc_b = try descriptor(plan.inner, plan.cols);
    const desc_c = try descriptor(plan.rows, plan.cols);
    const command = send(?Id, try dev.metalQueue(), "commandBuffer", .{}) orelse return error.MetalFailure;
    for (0..plan.left.len()) |batch| {
        const offset_a = left.offset + @as(usize, @intCast(plan.left.position(batch)));
        const offset_b = right.offset + @as(usize, @intCast(plan.right.position(batch)));
        const offset_c = start + batch * plan.rows * plan.cols * @sizeOf(f32);
        const lhs = try bind(left.buffer, offset_a, desc_a);
        defer send(void, lhs, "release", .{});
        const rhs = try bind(right.buffer, offset_b, desc_b);
        defer send(void, rhs, "release", .{});
        const out = try bind(buffers.dst, offset_c, desc_c);
        defer send(void, out, "release", .{});
        send(void, op, "encodeToCommandBuffer:leftMatrix:rightMatrix:resultMatrix:", .{ command, lhs, rhs, out });
    }
    send(void, command, "commit", .{});
    send(void, command, "waitUntilCompleted", .{});
    const completed: usize = 4; // MTLCommandBufferStatusCompleted
    if (send(usize, command, "status", .{}) != completed) return error.MetalFailure;
}
