//! Right-aligned broadcast planning. Logical inference needs only dimensions.
//! Physical planning also sees zero strides inherited from expanded views.
const std = @import("std");
const Shape = @import("shape.zig").Shape;
const Layout = @import("layout.zig").Layout;
const Error = error{ IncompatibleShape, Overflow };

pub inline fn bit(axis: usize) u32 {
    comptime std.debug.assert(Shape.max_rank == @bitSizeOf(u32));
    return @as(u32, 1) << @intCast(axis);
}

pub fn mask(dims: []const isize, strides: []const isize) u32 {
    var result: u32 = 0;
    for (dims, strides, 0..) |d, step, i| {
        if (d > 1 and step == 0) result |= bit(i);
    }
    return result;
}

pub fn BroadcastPlan(comptime n: usize) type {
    return struct {
        const Self = @This();
        shape: Shape,
        pad: [n]u8,
        // Shape changes include singleton padding and expansion from 1 to 0.
        expanded: [n]u32,
        // Physical repetitions also include earlier explicit expand() calls.
        repeated: [n]u32,

        pub fn infer(shapes: [n][]const isize, storage: ?*Shape.Axes) Error!Shape {
            return Shape.broadcastMany(&shapes, storage);
        }

        pub fn init(inputs: [n]*const Layout, storage: ?*Shape.Axes) Error!Self {
            var shapes: [n][]const isize = undefined;
            inline for (inputs, 0..) |input, i| shapes[i] = input.dims();
            return bindPrepared(try infer(shapes, storage), inputs, @splat(0));
        }

        /// Bind a validated result shape. Matrix operands omit their final
        /// core dimensions, retaining byte offsets into the original storage.
        pub fn bindPrepared(target: Shape, inputs: [n]*const Layout, core: [n]usize) error{Overflow}!Self {
            var plan = Self{ .shape = target, .pad = undefined, .expanded = @splat(0), .repeated = @splat(0) };
            for (inputs, core, 0..) |input, skip, i| {
                const rank = input.shape.rank - skip;
                std.debug.assert(Shape.canBroadcastTo(input.dims()[0..rank], target.dims()));
                const pad = target.rank - rank;
                plan.pad[i] = @intCast(pad);
                for (target.dims(), 0..) |d, axis| {
                    const changed = axis < pad or input.dims()[axis - pad] != d;
                    if (changed) plan.expanded[i] |= bit(axis);
                    if (d > 1 and (changed or input.steps()[axis - pad] == 0)) plan.repeated[i] |= bit(axis);
                }
                if (plan.expanded[i] != 0 and skip == 0)
                    _ = Shape.count(target.dims(), input.dtype.width()) orelse return error.Overflow;
            }
            return plan;
        }

        pub fn apply(self: *const Self, index: usize, input: *const Layout, extra: ?*Layout.Spill) Layout {
            var steps: Shape.Axes = undefined;
            for (steps[0..self.shape.rank], 0..) |*step, axis| {
                step.* = if (self.expanded[index] & bit(axis) != 0) 0 else input.steps()[axis - self.pad[index]];
            }
            return Layout.fromSlices(input.dtype, self.shape.dims(), steps[0..self.shape.rank], input.offset, extra);
        }
    };
}

test "three elementwise inputs share shape, promotion and physical iteration" {
    const View = @import("view.zig").View(.cpu);
    const Iterator = @import("iterator.zig").TensorIterator(4);
    const promotion = @import("../dispatch/promotion.zig");
    const add = comptime @import("../dispatch/primitive.zig").get(.add);
    const a = Layout.dense(.float32, &.{ 2, 1 }, null);
    const b = Layout.vector(.float32, 3).slice(2, 3, -1, null);
    const c = Layout.dense(.float32, &.{}, null);
    const types = try promotion.resolveElementwise(3, add, &.{ a.abstractify(), b.abstractify(), c.abstractify() });
    const plan = try BroadcastPlan(3).init(.{ &a, &b, &c }, null);
    const out = Layout.dense(types.result, plan.shape.dims(), null);
    try std.testing.expectEqualSlices(isize, &.{ 2, 3 }, out.dims());
    const x = plan.apply(0, &a, null);
    const y = plan.apply(1, &b, null);
    const z = plan.apply(2, &c, null);
    try std.testing.expectEqual(0b10, x.broadcastMask());
    try std.testing.expectEqual(0b01, y.broadcastMask());
    try std.testing.expectEqual(0b11, z.broadcastMask());
    var result: [6]f32 = undefined;
    const output = View{ .layout = &out, .data = @ptrCast(&result), .writable = true };
    const lhs = View{ .layout = &x, .data = @ptrCast(&[_]f32{ 10, 20 }) };
    const rhs = View{ .layout = &y, .data = @ptrCast(&[_]f32{ 1, 2, 3 }) };
    const scalar = View{ .layout = &z, .data = @ptrCast(&[_]f32{100}) };
    const it = Iterator.init(.{ &output, &lhs, &rhs, &scalar });
    var cursor = it.range(0, out.len());
    while (cursor.next()) |span| {
        for (0..span.len) |i| {
            const dst: *align(1) f32 = @ptrCast(span.output(i));
            dst.* = span.read(f32, 1, i) + span.read(f32, 2, i) + span.read(f32, 3, i);
        }
    }
    try std.testing.expectEqualSlices(f32, &.{ 113, 112, 111, 123, 122, 121 }, &result);
}

test "existing zero strides, final mask bit and empty axes" {
    var dims: Shape.Axes = @splat(1);
    dims[0] = 0;
    dims[31] = 7;
    var source: Layout.Spill = undefined;
    const expanded = Layout.dense(.float32, &.{}, null).broadcastTo(&dims, &source).?;
    var spill: Shape.Axes = undefined;
    const plan = try BroadcastPlan(1).init(.{&expanded}, &spill);
    try std.testing.expectEqual(0x80000000, plan.repeated[0]);
    try std.testing.expect(plan.expanded[0] == 0);
    var compact_storage: Layout.Spill = undefined;
    const compact = expanded.compactBroadcast(&compact_storage);
    try std.testing.expectEqual(0, compact.len());
    try std.testing.expectEqual(1, compact.dims()[31]);
    try std.testing.expectEqual(7, expanded.dims()[31]);
    try std.testing.expectError(error.IncompatibleShape, BroadcastPlan(3).infer(.{ &.{ 1, 2 }, &.{3}, &.{} }, null));
    const scalar = Layout.dense(.float64, &.{}, null);
    try std.testing.expect(scalar.broadcastTo(&.{std.math.maxInt(isize)}, null) == null);
}
