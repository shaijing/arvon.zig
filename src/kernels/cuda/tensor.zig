//! Pack strided inputs and convert dtypes on the selected CUDA device.
//! Scalar reductions and division checks read back one value.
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
const Dnn = @import("cudnn.zig");
const pointwise = @import("pointwise.zig");
const Ptr = [*]u8;
const Error = api.KernelError;

pub const Scratch = struct {
    scope: cuda.Scope,
    dnn: ?Dnn = null,
    buffers: [12]Ptr = undefined,
    count: usize = 0,

    pub fn deinit(self: *Scratch) void {
        if (self.dnn) |d| d.deinit();
        for (self.buffers[0..self.count]) |ptr| self.scope.free(ptr);
    }

    fn handle(self: *Scratch) Error!Dnn {
        if (self.dnn == null) self.dnn = try Dnn.init(self.scope);
        return self.dnn.?;
    }

    pub fn alloc(self: *Scratch, dtype: DType, n: usize) Error!Ptr {
        if (self.count == self.buffers.len) return error.OutOfMemory;
        const ptr = try self.scope.allocate(try std.math.mul(usize, n, dtype.width()));
        self.buffers[self.count] = ptr;
        self.count += 1;
        return ptr;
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
            try dev.copy(.{ .location = dev.location, .handle = ptr, .size = layout.nbytes() }, &dense, view.data, layout);
            break :blk ptr;
        };
        if (layout.dtype == dtype) return raw;
        const cast = try self.alloc(dtype, n);
        try (try self.handle()).convert(raw, layout.dtype, cast, dtype, n);
        return cast;
    }
};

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
    const absolute = try s.alloc(dtype, n);
    try pointwise.absolute(s.scope, dtype, n, y, absolute);
    const smallest = try s.alloc(dtype, 1);
    try (try s.handle()).reduce(.min, dtype, 1, n, absolute, smallest, false);
    inline for (.{ f32, f64 }) |F| {
        if (@sizeOf(F) == dtype.width()) {
            var value: F = undefined;
            try s.scope.copyBytes(&value, smallest, @sizeOf(F), .download);
            if (value == 0) return error.DivisionByZero;
        }
    }
}

fn compute(comptime op: api.Operator, s: *Scratch, args: anytype, dtype: DType, out: Ptr) Error!void {
    const kind = comptime frontend.get(op).kind;
    const n = args.a.len();
    if (n == 0) {
        if (kind == .reduction) try s.scope.zero(out, args.detail.outer.len() * dtype.width());
        return;
    }
    var spill: Layout.Spill = undefined;
    const layout = if (kind == .reduction) grouped(args.detail, &spill) else args.a.layout.*;
    const x = try s.input(args.a, &layout, dtype);
    switch (kind) {
        .unary => if (op == .abs) try pointwise.absolute(s.scope, dtype, n, x, out) else try pointwise.unary(@field(pointwise.Unary, @tagName(op)), dtype, n, x, out),
        .binary => {
            const y = try s.input(args.b.?, args.b.?.layout, dtype);
            if (op == .div or op == .floor_div) {
                try checkDivisor(s, dtype, n, y);
                const quotient = if (op == .floor_div) try s.alloc(dtype, n) else out;
                try pointwise.divide(s.scope, dtype, n, x, y, quotient);
                if (op == .floor_div) try pointwise.unary(.floor, dtype, n, quotient, out);
            } else try (try s.handle()).binary(op, dtype, n, x, y, out);
        },
        .reduction => {
            const dnn = try s.handle();
            const values = if (op == .squares) blk: {
                const sq = try s.alloc(dtype, n);
                try dnn.binary(op, dtype, n, x, x, sq);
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
        pub const priority: u16 = 100;

        pub fn probe(q: *const api.Query(op)) api.Decision {
            if (!q.resident) return .{ .reject = .placement };
            if (!q.a.dtype.isFloat() or (q.b != null and !q.b.?.dtype.isFloat())) return .{ .reject = .dtype };
            if (kind == .binary and q.b.?.len() != q.a.len()) return .{ .reject = .layout };
            if (q.dst) |dst| {
                if (kind != .reduction and dst.len() != q.a.len()) return .{ .reject = .layout };
                if (!dst.dtype.isFloat()) return .{ .reject = .dtype };
                if (!dst.isContiguous()) return .{ .reject = .layout };
            } else if (kind != .reduction) return .{ .reject = .layout };
            if (q.a.len() > std.math.maxInt(c_int)) return .{ .reject = .layout };
            return .{ .accept = .{} };
        }

        pub fn run(args: *const api.Prepared(op, backend), _: *api.Workspace) Error!void {
            const scope = try cuda.Scope.enter(args.a.data.location.cuda);
            defer scope.exit();
            var s = Scratch{ .scope = scope };
            defer s.deinit();
            errdefer scope.synchronizeDefault() catch {};
            const dst = if (kind == .reduction) switch (args.output) {
                .tensor => |v| v,
                .scalar => |result| {
                    const ptr = try s.alloc(.float64, 1);
                    try compute(op, &s, args, .float64, ptr);
                    var value: f64 = undefined;
                    try scope.copyBytes(&value, ptr, @sizeOf(f64), .download);
                    result.* = .{ .float = value };
                    return;
                },
            } else args.output;
            const n = dst.len();
            if (n == 0) return;
            const dtype: DType = if (kind == .reduction or dst.layout.dtype == .float64 or args.a.layout.dtype == .float64 or (kind == .binary and args.b.?.layout.dtype == .float64)) .float64 else .float32;
            const out = address(dst);
            const temp = if (dtype == dst.layout.dtype) out else try s.alloc(dtype, n);
            try compute(op, &s, args, dtype, temp);
            if (dtype != dst.layout.dtype) try (try s.handle()).convert(temp, dtype, out, dst.layout.dtype, n);
            try scope.synchronizeDefault();
        }
    };
}
