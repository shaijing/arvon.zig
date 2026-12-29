//! Typed frontend binding, ordered policies, and one-call execution plans.
//! All backend-specific calls cross the kernel registry boundary.
const std = @import("std");
const core = @import("../root.zig");
const View = core.CpuView;
const ids = @import("operator.zig");
const inference = @import("../ops/infer.zig");
const api = @import("kernel_api.zig");
const Recording = @import("autograd.zig").Recording;
pub const Operator = ids.Operator;
pub const DispatchKey = ids.DispatchKey;
pub const Backend = ids.Backend;
pub const Mode = ids.Mode;
pub const registry = @import("registry.zig");
pub const kernels = @import("kernel_registry.zig");
pub const custom = @import("custom.zig");
pub const context = @import("context.zig");
pub const promotion = @import("promotion.zig");
pub const placement = @import("placement.zig");
pub const autocast = @import("autocast.zig");
pub const AbstractValue = core.AbstractValue;
const Layout = core.Layout;
pub const Options = struct {
    backend: DispatchKey = .auto,
    mode: Mode = .functional,
    axes: [core.Shape.max_rank]bool = @splat(true),
    keep: bool = false,
    precision: ?core.DType = null,
    lhs: ?core.DeviceLocation = null,
    rhs: ?core.DeviceLocation = null,
    dst: ?core.DeviceLocation = null,
};

pub fn reductionId(comptime op: Operator) core.Reduction {
    return @field(core.Reduction, @tagName(op));
}

pub inline fn infer(comptime op: Operator, a: AbstractValue, b: ?AbstractValue, options: Options) !inference.Result {
    const P = registry.definition(op);
    if ((b != null) != (P.schema.arity() == 2)) return error.InvalidOperation;
    if (options.backend == .meta and options.mode != .functional) return error.InvalidOperation;
    const inputs: P.Inputs = if (comptime P.schema.arity() == 2) .{ .lhs = a, .rhs = b.? } else .{ .input = a };
    const attrs: P.Attrs = if (P.schema.kind == .reduction) .{ .axes = options.axes, .keep = options.keep } else .{};
    return P.infer(inputs, attrs, .{ .mode = options.mode, .precision = options.precision });
}

pub const Gradients = struct {
    parents: [2]?*core.GradNode = @splat(null),
    destination: ?*core.GradNode = null,
};

/// Owns residual references and autocast buffers until the synchronous
/// computation and optional graph recording have both finished.
pub const Bound = struct {
    output: inference.Result,
    options: Options,
    target: placement.Placement,
    recording: Recording = .{ .parents = @splat(null) },
    casts: autocast.Buffers = .{},

    pub fn deinit(self: *Bound) void {
        self.recording.deinit();
        self.casts.deinit();
    }

    /// Plan the effective layouts without loading data or allocating casts.
    pub inline fn prepare(self: *Bound, comptime op: Operator, a: *const Layout, b: ?*const Layout) !Plan(op) {
        if (comptime registry.get(op).autocast != .none) {
            const types = self.output.types;
            const lhs = self.casts.plan(0, a, types.lhs);
            const rhs = self.casts.plan(1, b.?, types.rhs.?);
            return Plan(op).prepare(lhs, rhs, self.options, self.target, self.output.result);
        }
        return Plan(op).prepare(a, b, self.options, self.target, self.output.result);
    }

    /// Run only after a successful probe, keeping the converted values alive
    /// for graph recording. Shape-only diagnostics never enter this path.
    pub inline fn materialize(self: *Bound, comptime op: Operator, plan: *const Plan(op), a: *?View, b: *?View) !void {
        if (comptime registry.get(op).autocast != .none) {
            if (self.target.resident()) return;
            a.* = try self.casts.convert(0, a.*.?, plan.a);
            b.* = try self.casts.convert(1, b.*.?, plan.b.?);
        }
    }

    pub fn record(self: *const Bound, comptime op: Operator, a: View, b: ?View, result: View) !?*core.GradNode {
        return self.recording.record(op, a, b, result, self.options.axes, self.options.keep);
    }
};

pub inline fn bind(comptime op: Operator, a: AbstractValue, b: ?AbstractValue, options: Options, gradients: Gradients) !Bound {
    const target = try placement.resolve(options.lhs, options.rhs, options.dst, options.backend);
    const grad = options.backend != .meta and (gradients.parents[0] != null or gradients.parents[1] != null or gradients.destination != null);
    const cast = registry.get(op).autocast != .none and options.precision != null;
    if (!grad and !cast) return planCall(op, try infer(op, a, b, options), options, target);
    const cursor = context.Cursor.init(&.{}, cast, grad, target.backend);
    return redispatch(op, cursor, a, b, options, target, gradients, null);
}

// Python tracers peel their own frame before invoking the native primitive.
// The remaining native layers consume a cursor by value.
fn redispatch(comptime op: Operator, cursor: context.Cursor, a: AbstractValue, b: ?AbstractValue, options: Options, target: placement.Placement, gradients: Gradients, inferred: ?*const inference.Result) anyerror!Bound {
    switch (cursor.current()) {
        .autocast => {
            // Infer once at the requested precision, before recording an AD node.
            const output = try infer(op, a, b, options);
            if (target.resident() and output.types.lhs != a.dtype) return error.UnsupportedDeviceCast;
            return redispatch(op, cursor.parent(), a, b, options, target, gradients, &output);
        },
        .autograd => {
            if (target.resident()) return error.UnsupportedGradient;
            var recording = try Recording.init(gradients.parents, options.mode != .functional, gradients.destination);
            errdefer recording.deinit();
            var bound = try redispatch(op, cursor.parent(), a, b, options, target, gradients, inferred);
            bound.recording = recording;
            return bound;
        },
        .cpu, .cuda, .metal => return planCall(op, if (inferred) |out| out.* else try infer(op, a, b, options), options, target),
        else => return error.InvalidOperation,
    }
}

inline fn planCall(comptime op: Operator, output: inference.Result, options: Options, target: placement.Placement) !Bound {
    if (options.backend != .meta and !kernels.supports(op, target.backend)) return error.UnsupportedBackend;
    return .{ .output = output, .options = options, .target = target };
}

fn unsafeAlias(dst: View, src: View) bool {
    return dst.overlaps(src) and !core.mutation.sameLayout(dst, src);
}

fn validateOutput(expected: *const AbstractValue, dst: *const Layout, mode: Mode) !void {
    if (dst.hasInternalOverlap()) return error.ReadOnly;
    if (!std.mem.eql(isize, expected.dims(), dst.dims())) return error.IncompatibleShape;
    if (dst.dtype == expected.dtype) return;
    if (mode != .inplace or (expected.dtype.isComplex() and !dst.dtype.isComplex()) or
        (expected.dtype.isFloat() and !dst.dtype.isFloat() and !dst.dtype.isComplex()) or dst.dtype == .boolean) return error.InvalidCast;
}

/// Plans borrow stable input layouts and own derived layouts. Never retain a
/// pointer to one of our own fields: returning a Plan by value may move it.
pub fn Plan(comptime op: Operator) type {
    const schema = registry.get(op);
    const expands = schema.kind == .binary or schema.kind == .mutation;
    return struct {
        output: AbstractValue,
        options: Options,
        target: placement.Placement,
        a: *const Layout,
        b: ?*const Layout,
        expanded: if (expands) [2]?Layout else void,
        detail: api.Detail(op),

        pub fn init(a: *const Layout, b: ?*const Layout, options: Options) !@This() {
            const target = try placement.resolve(options.lhs, options.rhs, options.dst, options.backend);
            const out = try infer(op, a.abstractify(), if (b) |rhs| rhs.abstractify() else null, options);
            if (out.types.lhs != a.dtype) return error.InvalidCast;
            return prepare(a, b, options, target, out.result);
        }

        inline fn prepare(a: *const Layout, b: ?*const Layout, options: Options, target: placement.Placement, output: AbstractValue) !@This() {
            var plan = @This(){ .output = output, .options = options, .target = target, .a = a, .b = b, .expanded = undefined, .detail = undefined };
            switch (schema.kind) {
                .binary, .mutation => {
                    inline for (.{ a, b.? }, 0..) |src, i| {
                        plan.expanded[i] = if (std.mem.eql(isize, src.dims(), output.dims())) null else src.broadcastTo(output.dims()) orelse return error.Overflow;
                    }
                },
                .unary => {},
                .reduction => plan.detail = core.ReductionPlan.initPrepared(a.*, reductionId(op), options.axes, options.keep, output.dtype),
                .matmul => plan.detail = core.MatmulPlan.initPrepared(a.*, b.?.*, output.dtype, output.dims()),
            }
            return plan;
        }

        pub inline fn left(self: *const @This()) *const Layout {
            if (expands) if (self.expanded[0]) |*layout| return layout;
            return self.a;
        }
        pub inline fn right(self: *const @This()) ?*const Layout {
            if (expands) if (self.expanded[1]) |*layout| return layout;
            return self.b;
        }

        pub fn input(self: *const @This(), comptime index: u1, view: View) View {
            const layout = if (index == 0) self.left() else self.right().?;
            return .{ .data = view.data, .layout = layout };
        }

        pub fn stageResident(self: *const @This(), dst: *const Layout) !bool {
            if (!self.target.resident()) return error.DeviceMismatch;
            try validateOutput(&self.output, dst, self.options.mode);
            return true;
        }

        pub fn stage(self: *const @This(), d: View, lhs: View, rhs: ?View) !bool {
            if (self.target.resident()) return error.DeviceMismatch;
            if (!d.writable) return error.ReadOnly;
            const dst = d.layout;
            try validateOutput(&self.output, dst, self.options.mode);
            if (dst.dtype != self.output.dtype) return true;
            if (schema.kind == .matmul) {
                // Each converted input has independent storage.
                return self.target.backend != .cpu or !dst.isContiguous() or
                    !(dst.dtype.isFloat() or dst.dtype.isComplex()) or
                    (self.a.dtype == lhs.layout.dtype and d.overlaps(lhs)) or
                    (self.b.?.dtype == rhs.?.layout.dtype and d.overlaps(rhs.?));
            }
            const a = self.input(0, lhs);
            const b = if (rhs) |v| self.input(1, v) else null;
            return switch (schema.kind) {
                .binary => unsafeAlias(d, a) or unsafeAlias(d, b.?),
                .unary => unsafeAlias(d, a) or (!dst.dtype.isFloat() and !dst.dtype.isComplex()),
                .matmul => unreachable,
                .reduction => self.target.backend != .cpu or !dst.isContiguous() or
                    !(dst.dtype.isFloat() or dst.dtype.isComplex()) or d.overlaps(a) or (b != null and d.overlaps(b.?)),
                .mutation => unsafeAlias(d, b.?) and !(d.isContiguous() and b.?.isContiguous()),
            };
        }

        pub fn scalar(self: *const @This(), a: View) !core.Result {
            if (self.options.backend == .meta or self.target.resident()) return error.InvalidOperation;
            return kernels.scalar(op, self.target.backend, a, &self.detail);
        }

        pub inline fn outputLayout(self: *const @This()) Layout {
            return Layout.dense(self.output.dtype, self.output.dims());
        }

        pub inline fn select(self: *const @This(), dst: *const Layout) !kernels.Selection(op) {
            if (self.options.backend == .meta) return error.InvalidOperation;
            return kernels.select(op, self.target.backend, self.left(), self.right(), dst, &self.detail, self.target.resident());
        }

        pub inline fn execute(self: *const @This(), selection: kernels.Selection(op), dst: View, a: View, b: ?View) !void {
            if (self.target.resident() or self.target.backend != std.meta.activeTag(selection)) return error.DeviceMismatch;
            try kernels.execute(op, selection, self.input(0, a), if (b) |v| self.input(1, v) else null, dst, &self.detail);
        }

        pub fn executeResident(self: *const @This(), selection: kernels.Selection(op), dst: *const Layout, buffers: api.Resident) !void {
            if (!self.target.resident() or self.target.backend != std.meta.activeTag(selection)) return error.DeviceMismatch;
            try kernels.executeResident(op, selection, self.left(), self.right(), dst, &self.detail, buffers);
        }
    };
}

test "metadata and in-place validation use the same operator schema" {
    const a = Layout.vector(.int64, 3);
    const b = Layout.vector(.int64, 1);
    const plan = try Plan(.div).init(&a, &b, .{ .backend = .meta });
    try std.testing.expectEqual(core.DType.float64, plan.output.dtype);
    try std.testing.expectEqualSlices(isize, &.{3}, plan.output.dims());
    const ip = try Plan(.div).init(&a, &b, .{ .mode = .inplace });
    try std.testing.expectError(error.InvalidCast, validateOutput(&ip.output, &a, .inplace));
    try std.testing.expectError(error.IncompatibleShape, Plan(.add).init(&b, &a, .{ .mode = .inplace }));
}

test "moving a plan keeps expanded layouts local and borrows unchanged layouts" {
    const a = Layout.vector(.float32, 3);
    const b = Layout.vector(.float32, 1);
    const plan = try Plan(.add).init(&a, &b, .{});
    const moved = plan;
    try std.testing.expect(moved.left() == &a);
    try std.testing.expect(moved.right().? == &moved.expanded[1].?);
    try std.testing.expectEqual(0, moved.right().?.strides[0]);
}
