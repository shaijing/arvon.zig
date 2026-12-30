//! FP32 resident Metal matmul. All MPS objects stay live under the local
//! autorelease pool until the command buffer has finished.
const compute = @import("compute.zig");
const tensor = @import("tensor.zig");
const DType = @import("../../dtype.zig").DType;
const Layout = @import("../../core/layout.zig").Layout;
const Storage = @import("../../core/storage.zig").Storage;
const allocator = @import("../../allocator.zig").allocator;
const Error = @import("../../dispatch/kernel_api.zig").KernelError;
const View = @import("../../core/view.zig").View(.metal);
const device = @import("../../core/device.zig");
const metal = @import("../../runtime/metal.zig");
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

// MPS receives FP32 matrices. Convert low-precision operands in logical
// order before constructing the batch plan, then narrow the result once.
const Temporary = struct {
    storage: ?Storage = null,
    spill: Layout.Spill = undefined,
    layout: Layout = undefined,

    fn prepare(self: *Temporary, v: View, output: bool, rounding: ?DType) Error!View {
        if (v.layout.dtype == .float32 and rounding == null) return v;
        const dev = device.Device{ .location = v.data.location };
        self.layout = Layout.dense(.float32, v.dims(), &self.spill);
        self.storage = try dev.allocate(self.layout.nbytes());
        const tmp = try View.device(&self.layout, self.storage.?.buffer().?, true);
        if (!output) try tensor.convert(tmp, v, rounding);
        return tmp;
    }

    fn deinit(self: *Temporary) void {
        if (self.storage) |*storage| storage.deinit(allocator);
    }
};

pub fn run(dst: View, a: View, b: View) Error!void {
    const dev = device.Device{ .location = dst.data.location };
    const gpu = try dev.metalDevice();
    if (dst.len() == 0) return;
    const start: usize = @intCast(dst.layout.offset);
    const dims = a.dims();
    if (dims[dims.len - 1] == 0) {
        const bytes = try metal.bytes(dst.data);
        @memset(bytes[start..][0..dst.nbytes()], 0);
        return;
    }
    var temps: [3]Temporary = @splat(.{});
    defer for (&temps) |*tmp| tmp.deinit();
    // Only autocast can lower an FP32 pair. Round both inputs before
    // multiplication, keeping FP32 storage for MPS accumulation.
    const rounding: ?DType = if (a.layout.dtype == .float32 and b.layout.dtype == .float32 and dst.layout.dtype != .float32) dst.layout.dtype else null;
    const output = try temps[0].prepare(dst, true, null);
    const lhs = try temps[1].prepare(a, false, rounding);
    const rhs = try temps[2].prepare(b, false, rounding);
    try multiply(dev, gpu, output, lhs, rhs);
    if (temps[0].storage != null) try tensor.castInto(dst, output);
}

fn multiply(dev: device.Device, gpu: Id, dst: View, a: View, b: View) device.Error!void {
    const start: usize = @intCast(dst.layout.offset);
    var spill: matrix.Spill = undefined;
    var inputs = try matrix.Operands.init(.metal, dst, a, b, &spill);
    defer inputs.deinit();
    const plan = &inputs.plan;
    const left = &inputs.left;
    const right = &inputs.right;
    const pool = try compute.pool();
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
        const out = try bind(dst.data, offset_c, desc_c);
        defer send(void, out, "release", .{});
        send(void, op, "encodeToCommandBuffer:leftMatrix:rightMatrix:resultMatrix:", .{ command, lhs, rhs, out });
    }
    try compute.finish(command);
}
