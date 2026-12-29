//! Normalize a GPU input to dense logical order without a host round trip.
//! The contracted offsets are computed by the same matmul plan for both
//! device backends. Only materialized operands own a temporary allocation.
const Layout = @import("../core/layout.zig").Layout;
const Storage = @import("../core/storage.zig").Storage;
const allocator = @import("../allocator.zig").allocator;
const View = @import("../core/view.zig").View;
const Backend = @import("../core/resource.zig").Backend;
const device = @import("../core/device.zig");
pub const Plan = @import("../ops/matmul.zig").Plan;

/// The submitting frame keeps all large-rank storage until the device finishes.
pub const Spill = struct {
    left: Layout.Spill,
    right: Layout.Spill,
    plan: Plan.Spill,
};

/// The packed inputs start at their own logical origins. Original byte
/// offsets are folded into the device pointers or MPS binding only once.
pub fn normalizedPlan(dst: *const Layout, a: *const Layout, b: *const Layout, spill: *Spill) Plan {
    const left = Layout.dense(a.dtype, a.dims(), &spill.left);
    const right = Layout.dense(b.dtype, b.dims(), &spill.right);
    return Plan.initPrepared(left, right, dst.dtype, dst.dims(), &spill.plan);
}

pub const Operands = struct {
    left: Input,
    right: Input,
    plan: Plan,

    pub fn init(comptime backend: Backend, dst: View(backend), a: View(backend), b: View(backend), spill: *Spill) device.Error!Operands {
        if (!dst.data.aligned(dst.layout)) return error.InvalidOperation;
        var left = try Input.init(a.layout, a.data);
        errdefer left.deinit();
        const right = try Input.init(b.layout, b.data);
        return .{ .left = left, .right = right, .plan = normalizedPlan(dst.layout, a.layout, b.layout, spill) };
    }

    pub fn deinit(self: *Operands) void {
        self.left.deinit();
        self.right.deinit();
    }
};

const Input = struct {
    buffer: device.Buffer,
    offset: usize,
    owned: ?Storage = null,

    pub fn init(src: *const Layout, buf: device.Buffer) device.Error!Input {
        const offset: usize = @intCast(src.offset);
        if (src.isContiguous() and buf.aligned(src))
            return .{ .buffer = buf, .offset = offset };
        const dev = device.Device{ .location = buf.location };
        var tmp = try dev.allocate(src.nbytes());
        errdefer tmp.deinit(allocator);
        const target = tmp.buffer().?;
        var spill: Layout.Spill = undefined;
        const packed_view = Layout.dense(src.dtype, src.dims(), &spill);
        try dev.copy(target, &packed_view, buf, src);
        return .{ .buffer = target, .offset = 0, .owned = tmp };
    }

    pub fn deinit(self: *Input) void {
        if (self.owned) |*owned| owned.deinit(allocator);
        self.* = undefined;
    }
};

test "normalized plans preserve distinct broadcast steps beyond four batch axes" {
    const testing = @import("std").testing;
    var source: [3]Layout.Spill = undefined;
    const left = Layout.dense(.float32, &.{ 2, 1, 1, 1, 3, 2, 3 }, &source[0]);
    const right = Layout.dense(.float32, &.{ 1, 2, 1, 1, 1, 3, 4 }, &source[1]);
    const out = Layout.dense(.float32, &.{ 2, 2, 1, 1, 3, 2, 4 }, &source[2]);
    var spill: Spill = undefined;
    const plan = normalizedPlan(&out, &left, &right, &spill);
    try testing.expectEqualSlices(isize, out.dims(), plan.dims());
    try testing.expectEqual(12, plan.left.len());
    for (0..12) |i| {
        const a: isize = @intCast((i / 6 * 3 + i % 3) * 6 * @sizeOf(f32));
        const b: isize = @intCast((i / 3 % 2) * 12 * @sizeOf(f32));
        try testing.expectEqual(a, plan.left.position(i));
        try testing.expectEqual(b, plan.right.position(i));
    }
}
