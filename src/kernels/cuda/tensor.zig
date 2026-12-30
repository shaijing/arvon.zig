//! Pack strided inputs and convert dtypes on the selected CUDA device.
const CudaView = @import("../../core/view.zig").View(.cuda);
const std = @import("std");
const cuda = @import("../../runtime/cuda.zig");
const device = @import("../../core/device.zig");
const Shape = @import("../../core/shape.zig").Shape;
const axisBit = @import("../../core/broadcast.zig").bit;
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
        if (!layout.dtype.isFloat()) return numeric.widen(self, raw, layout, dtype);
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

// cuDNN needs one full input. cuTENSOR can omit modes from either input.
// NPP reads two dense arrays, so reuse a repeated leading block
// across calls instead of allocating a full-size copy of that input.
const Strategy = union(enum) {
    dense,
    materialize,
    cudnn: Dnn.Broadcast,
    cutensor: pointwise.Broadcast,
    npp: struct { block: usize, inputs: [2]Period },

    const Period = struct { prefix: usize = 0, len: usize };

    fn select(op: api.Operator, dtype: DType, a: *const Layout, masks: [2]u32) Strategy {
        if (dtype.isComplex() or op == .div or op == .floor_div) {
            const n = a.len();
            var inputs: [2]Period = @splat(.{ .len = n });
            var unit: usize = 0;
            for (masks, &inputs) |mask, *period| {
                if (mask == 0) continue;
                for (a.dims(), 0..) |d, i| {
                    if (d == 1) continue;
                    if (mask & axisBit(i) == 0) break;
                    period.prefix = i + 1;
                    period.len /= @intCast(d);
                }
                if (period.prefix != 0) unit = @max(unit, period.len);
            }
            // Periods are products of trailing dimensions. A block aligned
            // to the larger period also starts at the smaller period's origin.
            const target = 1024 * 1024 / dtype.width();
            const block = if (unit == 0)
                n
            else if (n / unit <= 8)
                unit
            else
                @min(n, @max(1, target / unit) * unit);
            return .{ .npp = .{ .block = block, .inputs = inputs } };
        }
        if (masks[0] | masks[1] == 0) return .dense;
        var buf: [Shape.max_rank]pointwise.Axis = undefined;
        const axes = pointwise.Axis.packedAxes(a.dims(), masks, &buf);
        if (axes.len <= 4 and (masks[0] == 0 or masks[1] == 0)) {
            const swapped = masks[0] != 0;
            var spec = Dnn.Broadcast{ .swapped = swapped };
            for (axes, 0..) |axis, i| {
                const pos = axes.len - 1 - i;
                spec.full[pos] = @intCast(axis.len);
                if (axis.step[@intFromBool(!swapped)] != 0) spec.compact[pos] = @intCast(axis.len);
            }
            return .{ .cudnn = spec };
        }
        if (pointwise.supportsBroadcast()) return .{ .cutensor = pointwise.Broadcast.init(op, dtype, axes) };
        return .materialize;
    }
};

fn nppInput(s: *Scratch, view: CudaView, dtype: DType, block: usize, period: Strategy.Period) Error!Ptr {
    if (period.prefix == 0 or block == view.len()) return s.input(view, view.layout, dtype);
    const layout = view.layout;
    var dims: Shape.Axes = undefined;
    var steps: Shape.Axes = undefined;
    const start = period.prefix;
    // Replace the entire repeated prefix with one zero-stride dimension.
    const rank = layout.shape.rank - start + 1;
    @memcpy(dims[1..rank], layout.dims()[start..]);
    @memcpy(steps[1..rank], layout.steps()[start..]);
    dims[0] = @intCast(@divExact(block, period.len));
    steps[0] = 0;
    var spill: Layout.Spill = undefined;
    const tile = Layout.fromSlices(layout.dtype, dims[0..rank], steps[0..rank], layout.offset, &spill);
    return s.input(view, &tile, dtype);
}

fn binary(s: *Scratch, op: api.Operator, a: CudaView, b: CudaView, masks: [2]u32, dtype: DType, out: Ptr) Error!void {
    var spill: Layout.Spill = undefined;
    const n = a.len();
    switch (Strategy.select(op, dtype, a.layout, masks)) {
        .npp => |plan| {
            const x = try nppInput(s, a, dtype, plan.block, plan.inputs[0]);
            const y = try nppInput(s, b, dtype, plan.block, plan.inputs[1]);
            const result = if (op == .floor_div) try s.alloc(dtype, n) else out;
            const npp = cuda.bindings.get(.npps) catch return error.NppUnavailable;
            const ctx = try pointwise.context(s.scope);
            var i: usize = 0;
            while (i < n) : (i += plan.block) {
                const offset = i * dtype.width();
                const lhs = if (plan.inputs[0].prefix != 0) x else x + offset;
                const rhs = if (plan.inputs[1].prefix != 0) y else y + offset;
                try numeric.nppBinary(npp, ctx, op, dtype, @min(n - i, plan.block), lhs, rhs, result + offset);
            }
            if (op == .floor_div) try pointwise.unary(s.scope, &s.cutensor, .floor, dtype, n, result, out);
        },
        .cutensor => |spec| {
            const x = try s.input(a, &a.layout.compactMasked(masks[0], &spill), dtype);
            const y = try s.input(b, &b.layout.compactMasked(masks[1], &spill), dtype);
            try pointwise.broadcast(s.scope, &s.cutensor, spec, op == .sub, x, y, out);
        },
        .cudnn => |spec| {
            const full = if (spec.swapped) b else a;
            const rhs = if (spec.swapped) a else b;
            const x = try s.input(full, full.layout, dtype);
            const y = try s.input(rhs, &rhs.layout.compactMasked(masks[@intFromBool(!spec.swapped)], &spill), dtype);
            try (try s.handle()).binary(op, dtype, n, x, y, out, spec);
        },
        .dense, .materialize => {
            const x = try s.input(a, a.layout, dtype);
            const y = try s.input(b, b.layout, dtype);
            try (try s.handle()).binary(op, dtype, n, x, y, out, null);
        },
    }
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
        return binary(s, op, args.inputs[0], args.inputs[1], args.detail.*, dtype, out);
    }
    var spill: Layout.Spill = undefined;
    const layout = if (kind == .reduction) grouped(args.detail, &spill) else args.inputs[0].layout.*;
    const x = try s.input(args.inputs[0], &layout, dtype);
    switch (kind) {
        .unary => if (op == .abs) try pointwise.absolute(s.scope, dtype, n, x, out) else try pointwise.unary(s.scope, &s.cutensor, @field(pointwise.Unary, @tagName(op)), dtype, n, x, out),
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

        pub fn policy(_: DType, out: ?DType) api.Policy {
            // Binary kernels perform their own checked conversion before writeback.
            return .{ .temporary_dtype = if (kind == .binary) out else null };
        }

        pub fn directScalar(dtype: DType, index: usize) bool {
            return kind == .binary and pointwise.directScalar(op, dtype, index);
        }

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
            const input = args.inputs[0].layout.dtype;
            if (kind != .binary and !input.isFloat()) {
                var spill: Layout.Spill = undefined;
                const layout = if (kind == .reduction) grouped(args.detail, &spill) else args.inputs[0].layout.*;
                try numeric.run(op, &s, args, &layout, out);
            } else {
                // Let the broadcast plan select compact layouts before widening.
                const integer = !input.isFloat() and !input.isComplex();
                const dtype: DType = if (integer) (if (input == .int32) .float64 else .float32) else args.compute.dtype;
                const temp = if (dtype == dst.layout.dtype) out else try s.alloc(dtype, n);
                try compute(op, &s, args, dtype, temp);
                if (integer) {
                    try numeric.writeInteger(&s, dtype, temp, n, dst.layout.dtype, out, true);
                } else if (dtype != dst.layout.dtype) {
                    try (try s.handle()).convert(temp, dtype, out, dst.layout.dtype, n);
                }
            }
            if (!enqueue) try stream.synchronize();
            s.completed = true;
        }
    };
}

test "cuDNN broadcast packs only distinct values and preserves offsets" {
    var spill: Layout.Spill = undefined;
    var source: Layout.Spill = undefined;
    const input = Layout.fromSlices(.float32, &.{ 32, 16, 3, 4, 5 }, &.{ 0, 0, -16, 4, 0 }, 32, &source);
    const compact = input.compactBroadcast(&spill);
    const plan = Strategy.select(.add, .float32, &input, .{ input.broadcastMask(), 0 }).cudnn;
    try std.testing.expectEqual([4]c_int{ 512, 12, 5, 1 }, plan.full);
    try std.testing.expectEqual([4]c_int{ 1, 12, 1, 1 }, plan.compact);
    try std.testing.expectEqual(12, compact.len());
    try std.testing.expectEqual(32, compact.offset);
    try std.testing.expectEqual(-16, compact.steps()[2]);
    const alternating = Layout.fromSlices(.float32, &.{ 2, 2, 2, 2, 2 }, &.{ 0, 8, 0, 4, 0 }, 0, &source);
    try std.testing.expect(Strategy.select(.mul, .float32, &alternating, .{ alternating.broadcastMask(), 0 }) != .cudnn);
}
