//! Pack strided inputs and convert dtypes on the selected CUDA device.
//! Scalar divisors are validated before acquiring device resources.
const CudaView = @import("../../core/view.zig").View(.cuda);
const std = @import("std");
const cuda = @import("../../runtime/cuda.zig");
const device = @import("../../core/device.zig");
const Shape = @import("../../core/shape.zig").Shape;
const Layout = @import("../../core/layout.zig").Layout;
const DType = @import("../../dtype.zig").DType;
const api = @import("../../dispatch/kernel_api.zig");
const frontend = @import("../../dispatch/registry.zig");
const Plan = @import("../../ops/reduction.zig").Plan;
const numeric = @import("numeric.zig");
const Dnn = @import("cudnn.zig");
const pointwise = @import("pointwise.zig");
const Ptr = [*]u8;
const Error = api.KernelError;
pub const directScalar = pointwise.directScalar;

pub const Scratch = struct {
    scope: cuda.Scope,
    dnn: ?Dnn = null,
    cutensor: ?pointwise.Lease = null,
    completed: bool = false,
    buffers: [12]cuda.memory.Block = undefined,
    count: usize = 0,

    pub fn deinit(self: *Scratch) void {
        if (self.dnn) |d| d.deinit(self.completed);
        if (self.cutensor) |lease| lease.release(self.completed);
        for (self.buffers[0..self.count]) |block| block.release();
    }

    pub fn handle(self: *Scratch) Error!Dnn {
        if (self.dnn == null) self.dnn = try Dnn.init(self.scope);
        return self.dnn.?;
    }

    pub fn alloc(self: *Scratch, dtype: DType, n: usize) Error!Ptr {
        if (cuda.isCapturing()) return error.InvalidOperation;
        if (self.count == self.buffers.len) return error.OutOfMemory;
        const block = try cuda.memory.Block.allocate(self.scope, try std.math.mul(usize, n, dtype.width()));
        self.buffers[self.count] = block;
        self.count += 1;
        return block.ptr;
    }

    pub fn input(self: *Scratch, view: CudaView, layout: *const Layout, dtype: DType) Error!Ptr {
        const n = layout.len();
        const raw = if (layout.isContiguous() and view.data.aligned(layout))
            address(view)
        else blk: {
            const ptr = try self.alloc(layout.dtype, n);
            const dev = device.Device{ .location = view.data.location };
            var spill: Layout.Spill = undefined;
            const dense = Layout.dense(layout.dtype, layout.dims(), &spill);
            try dev.copy(.{ .location = dev.location, .handle = ptr, .size = layout.nbytes(), .cuda_context_id = self.buffers[self.count - 1].contextId() }, &dense, view.data, layout);
            break :blk ptr;
        };
        if (layout.dtype == dtype) return raw;
        const cast = try self.alloc(dtype, n);
        try (try self.handle()).convert(raw, layout.dtype, cast, dtype, n);
        return cast;
    }
};

/// Cast into an independent dense device allocation. Input packing and
/// conversion share the same storage and handle policy as numerical kernels.
pub fn castInto(dst: CudaView, src: CudaView) Error!void {
    if (!dst.data.location.eql(src.data.location)) return error.DeviceMismatch;
    if (!dst.layout.dtype.isFloat() or !src.layout.dtype.isFloat() or !dst.isContiguous() or
        !dst.data.aligned(dst.layout) or dst.len() != src.len()) return error.InvalidOperation;
    if (dst.len() == 0) return;
    if (dst.len() > std.math.maxInt(c_int)) return error.Overflow;
    const scope = try cuda.Scope.enter(dst.data.location.cuda);
    defer scope.exit();
    const stream = try scope.currentStream();
    const enqueue = try scope.canEnqueue(&.{ dst.data.cuda_context_id, src.data.cuda_context_id });
    if (cuda.isCapturing()) return error.InvalidOperation;
    try dst.data.waitStream(stream);
    try src.data.waitStream(stream);
    var s = Scratch{ .scope = scope };
    defer s.deinit();
    errdefer stream.synchronize() catch {};
    const from = src.layout.dtype;
    const to = dst.layout.dtype;
    const intermediate = if (from.width() == 2 and to.width() == 2) DType.float32 else from;
    const input = try s.input(src, src.layout, intermediate);
    try (try s.handle()).convert(input, intermediate, address(dst), to, dst.len());
    try dst.data.recordStream(stream);
    try src.data.recordStream(stream);
    if (!enqueue) try stream.synchronize();
    s.completed = true;
}

pub fn address(view: CudaView) Ptr {
    return @as(Ptr, @ptrCast(view.data.handle)) + @as(usize, @intCast(view.layout.offset));
}

// Group the retained dimensions before the reduced dimensions so a multi-axis
// reduction is a single [rows, cols] operation. keepdim axes have extent one.
fn grouped(plan: *const Plan, spill: *Layout.Spill) Layout {
    var sizes: Shape.Axes = undefined;
    var steps: Shape.Axes = undefined;
    var rank: usize = 0;
    for ([_]*const Layout{ &plan.outer, &plan.inner }) |layout| {
        for (layout.dims(), layout.steps()) |d, stride| {
            if (d == 1) continue;
            sizes[rank] = d;
            steps[rank] = stride;
            rank += 1;
        }
    }
    return Layout.fromSlices(plan.inner.dtype, sizes[0..rank], steps[0..rank], plan.inner.offset, spill);
}

fn checkDivisor(s: *Scratch, dtype: DType, n: usize, y: Ptr) Error!void {
    // The Python contract raises before writing out=, including for -0.
    if (cuda.isCapturing()) return error.InvalidOperation;
    const smallest = if (n == 1) y else blk: {
        const absolute = try s.alloc(dtype, n);
        try pointwise.absolute(s.scope, dtype, n, y, absolute);
        const result = try s.alloc(dtype, 1);
        try (try s.handle()).reduce(.min, dtype, 1, n, absolute, result, false);
        break :blk result;
    };
    inline for (.{ f32, f64 }) |F| {
        if (@sizeOf(F) == dtype.width()) {
            var value: F = undefined;
            try s.scope.copyBytes(&value, smallest, @sizeOf(F), .download);
            if (value == 0) return error.DivisionByZero;
        }
    }
}

// cuDNN broadcasts the second input only. Collapse runs of equally
// broadcast axes so high rank vectors and scalars still fit a 4D descriptor.
fn compactBroadcast(layout: *const Layout, swapped: bool, compact: *Layout, spill: *Layout.Spill) ?Dnn.Broadcast {
    if (!layout.hasBroadcastAxis()) return null;
    var result = Dnn.Broadcast{ .swapped = swapped };
    var axis: usize = 0;
    var previous: ?bool = null;
    for (layout.dims(), layout.steps()) |size, step| {
        const repeated = step == 0;
        if (size == 1) continue;
        if (previous) |last| {
            if (repeated != last) axis += 1;
        }
        if (axis == result.full.len) return null;
        previous = repeated;
        result.full[axis] *= @intCast(size);
        if (!repeated) result.compact[axis] *= @intCast(size);
    }
    compact.* = compactLayout(layout, spill);
    return result;
}

fn compactLayout(layout: *const Layout, spill: *Layout.Spill) Layout {
    var dims: Shape.Axes = undefined;
    for (layout.dims(), layout.steps(), 0..) |dim, step, i| dims[i] = if (step == 0) 1 else dim;
    return Layout.fromSlices(layout.dtype, dims[0..layout.dims().len], layout.steps(), layout.offset, spill);
}

fn binary(s: *Scratch, op: api.Operator, a: CudaView, b: CudaView, dtype: DType, out: Ptr) Error!void {
    var spill: Layout.Spill = undefined;
    var compact: Layout = undefined;
    const broadcast = compactBroadcast(b.layout, false, &compact, &spill) orelse compactBroadcast(a.layout, true, &compact, &spill);
    // cuDNN needs one full input. When both repeat, or adjacent axis
    // coalescing exceeds its descriptor, pack only distinct values.
    const left = a.layout.hasBroadcastAxis();
    const right = b.layout.hasBroadcastAxis();
    if (((left and right) or (broadcast == null and (left or right))) and pointwise.supportsBroadcast()) {
        const spec = pointwise.Broadcast.init(op, dtype, a.layout, b.layout);
        var second: Layout.Spill = undefined;
        const x = try s.input(a, &compactLayout(a.layout, &spill), dtype);
        const y = try s.input(b, &compactLayout(b.layout, &second), dtype);
        return pointwise.broadcast(s.scope, &s.cutensor, spec, op == .sub, x, y, out);
    }
    const swapped = if (broadcast) |plan| plan.swapped else false;
    const full = if (swapped) b else a;
    const rhs = if (swapped) a else b;
    const x = try s.input(full, full.layout, dtype);
    const y = try s.input(rhs, if (broadcast != null) &compact else rhs.layout, dtype);
    try (try s.handle()).binary(op, dtype, a.len(), x, y, out, broadcast);
}

fn compute(comptime op: api.Operator, s: *Scratch, args: anytype, dtype: DType, out: Ptr) Error!void {
    const kind = comptime frontend.get(op).kind;
    const n = args.inputs[0].len();
    if (n == 0) {
        if (kind == .reduction) try s.scope.zero(out, args.detail.outer.len() * dtype.width());
        return;
    }
    if (kind == .binary) {
        if (args.weak) |index| {
            const other = args.inputs[1 - index];
            const x = try s.input(other, other.layout, dtype);
            const result = if (op == .floor_div) try s.alloc(dtype, n) else out;
            try pointwise.scalar(s.scope, op, index, dtype, n, x, args.inputs[index], result);
            if (op == .floor_div) try pointwise.unary(s.scope, &s.cutensor, .floor, dtype, n, result, out);
            return;
        }
    }
    if (kind == .binary and op != .div and op != .floor_div)
        return binary(s, op, args.inputs[0], args.inputs[1], dtype, out);
    var spill: Layout.Spill = undefined;
    const layout = if (kind == .reduction) grouped(args.detail, &spill) else args.inputs[0].layout.*;
    const x = try s.input(args.inputs[0], &layout, dtype);
    switch (kind) {
        .unary => if (op == .abs) try pointwise.absolute(s.scope, dtype, n, x, out) else try pointwise.unary(s.scope, &s.cutensor, @field(pointwise.Unary, @tagName(op)), dtype, n, x, out),
        .binary => {
            const y = try s.input(args.inputs[1], args.inputs[1].layout, dtype);
            // A device scalar repeated over the whole result only needs one check.
            const repeated = args.inputs[1].layout.hasBroadcastAxis() and compactLayout(args.inputs[1].layout, &spill).len() == 1;
            try checkDivisor(s, dtype, if (repeated) 1 else n, y);
            const quotient = if (op == .floor_div) try s.alloc(dtype, n) else out;
            try pointwise.divide(s.scope, dtype, n, x, y, quotient);
            if (op == .floor_div) try pointwise.unary(s.scope, &s.cutensor, .floor, dtype, n, quotient, out);
        },
        .reduction => {
            const dnn = try s.handle();
            const values = if (op == .squares) blk: {
                const sq = try s.alloc(dtype, n);
                try dnn.binary(op, dtype, n, x, x, sq, null);
                break :blk sq;
            } else x;
            const reduce = if (op == .squares) Dnn.Reduction.sum else @field(Dnn.Reduction, @tagName(op));
            try dnn.reduce(reduce, dtype, args.detail.outer.len(), args.detail.inner.len(), values, out, true);
        },
        else => unreachable,
    }
}

pub fn Kernel(comptime id: api.Operator) type {
    const kind = frontend.get(id).kind;
    const library = switch (id) {
        .abs, .div, .floor_div => "npp",
        .neg, .sqrt, .exp, .log => "cutensor",
        .add, .sub, .mul, .sum, .squares, .min, .max, .mean => "cudnn",
        else => @compileError("no NVIDIA tensor implementation for " ++ @tagName(id)),
    };
    return struct {
        pub const op = id;
        pub const backend = api.Backend.cuda;
        pub const coverage = api.Coverage.partial;
        pub const name = "cuda." ++ library ++ "." ++ @tagName(id) ++ ".resident";

        pub fn probe(q: *const api.Query(op)) ?api.RejectReason {
            if (kind == .binary and q.inputs[1].len() != q.inputs[0].len()) return .layout;
            const dst = q.dst;
            if (kind != .reduction and dst.len() != q.inputs[0].len()) return .layout;
            if (!dst.isContiguous()) return .layout;
            if (q.inputs[0].len() > std.math.maxInt(c_int)) return .layout;
            if (!q.inputs[0].dtype.isFloat()) return if (numeric.supports(op, q)) null else .dtype;
            if (kind == .binary and !q.inputs[1].dtype.isFloat()) return .dtype;
            if (!dst.dtype.isFloat() or q.compute != .dtype or (q.compute.dtype != .float32 and q.compute.dtype != .float64)) return .dtype;
            return null;
        }

        pub fn run(args: *const api.Prepared(op, backend)) Error!void {
            if (args.output.len() == 0) return;
            if ((op == .div or op == .floor_div) and args.weak == 1) {
                if (try pointwise.weakValue(f64, args.inputs[1]) == 0) return error.DivisionByZero;
            }
            const scope = args.context.scope;
            var s = Scratch{ .scope = scope };
            defer s.deinit();
            const stream = args.context.stream;
            errdefer if (!cuda.isCapturing()) stream.synchronize() catch {};
            const dst = args.output;
            const n = dst.len();

            var contexts: [args.inputs.len + 1]?u64 = undefined;
            contexts[0] = dst.data.cuda_context_id;
            inline for (args.inputs, 0..) |v, i| contexts[i + 1] = if (args.weak == i) contexts[0] else v.data.cuda_context_id;
            const enqueue = try scope.canEnqueue(&contexts);
            if (cuda.isCapturing() and !enqueue) return error.InvalidOperation;
            const out = address(dst);
            if (!args.inputs[0].layout.dtype.isFloat()) {
                var spill: Layout.Spill = undefined;
                const layout = if (kind == .reduction) grouped(args.detail, &spill) else args.inputs[0].layout.*;
                try numeric.run(op, &s, args, &layout, out);
                if (!enqueue) try stream.synchronize();
                s.completed = true;
                return;
            }
            const dtype = args.compute.dtype;
            const temp = if (dtype == dst.layout.dtype) out else try s.alloc(dtype, n);
            try compute(op, &s, args, dtype, temp);
            if (dtype != dst.layout.dtype) try (try s.handle()).convert(temp, dtype, out, dst.layout.dtype, n);
            if (!enqueue) try stream.synchronize();
            s.completed = true;
        }
    };
}

test "cuDNN broadcast packs only distinct values and preserves offsets" {
    var spill: Layout.Spill = undefined;
    var source: Layout.Spill = undefined;
    var compact: Layout = undefined;
    const input = Layout.fromSlices(.float32, &.{ 32, 16, 3, 4, 5 }, &.{ 0, 0, -16, 4, 0 }, 32, &source);
    const plan = compactBroadcast(&input, true, &compact, &spill).?;
    try std.testing.expectEqual([4]c_int{ 512, 12, 5, 1 }, plan.full);
    try std.testing.expectEqual([4]c_int{ 1, 12, 1, 1 }, plan.compact);
    try std.testing.expectEqual(12, compact.len());
    try std.testing.expectEqual(32, compact.offset);
    try std.testing.expectEqual(-16, compact.steps()[2]);
    const alternating = Layout.fromSlices(.float32, &.{ 2, 2, 2, 2, 2 }, &.{ 0, 8, 0, 4, 0 }, 0, &source);
    try std.testing.expect(compactBroadcast(&alternating, false, &compact, &spill) == null);
}
