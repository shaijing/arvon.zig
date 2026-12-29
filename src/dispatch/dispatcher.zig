//! Typed frontend binding, ordered policies, and one-call execution plans.
//! All backend-specific calls cross the kernel registry boundary.
const std = @import("std");
const core = @import("../root.zig");
const View = core.TensorView;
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
pub const meta = @import("meta.zig");
pub const AbstractValue = meta.AbstractValue;
pub const TensorMeta = meta.TensorMeta;
pub const Options = struct {
    backend: DispatchKey = .auto,
    mode: Mode = .functional,
    axes: [View.max_rank]bool = @splat(true),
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

    pub inline fn prepare(self: *Bound, comptime op: Operator, a: *View, b: *?View) !Plan(op) {
        const types = self.output.types;
        if (comptime registry.get(op).autocast != .none) {
            if (types.lhs != a.dtype) {
                a.* = try self.casts.convert(0, a.*, types.lhs);
                b.* = try self.casts.convert(1, b.*.?, types.rhs.?);
            }
        }
        return Plan(op).prepare(a.*, b.*, self.options, self.target, self.output.result.meta);
    }

    pub fn describe(self: *const Bound, comptime op: Operator, left: View, right: ?View) !Plan(op) {
        var a = left;
        var b = right;
        if (self.output.types.lhs != a.dtype) a = castLayout(left, self.output.types.lhs);
        if (right) |r| if (self.output.types.rhs.? != r.dtype) {
            b = castLayout(r, self.output.types.rhs.?);
        };
        return Plan(op).prepare(a, b, self.options, self.target, self.output.result.meta);
    }

    fn castLayout(view: View, dtype: core.DType) View {
        var result = View{ .data = view.data, .dtype = dtype };
        result.setContiguous(view.dims());
        return result;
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
            if (target.resident() and output.types.lhs != a.meta.dtype) return error.UnsupportedDeviceCast;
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

fn validateOutput(expected: *const TensorMeta, dst: View, mode: Mode) !void {
    if (!dst.writable or dst.hasInternalOverlap()) return error.ReadOnly;
    if (!std.mem.eql(isize, expected.dims(), dst.dims())) return error.IncompatibleShape;
    if (dst.dtype == expected.dtype) return;
    if (mode != .inplace or (expected.dtype.isComplex() and !dst.dtype.isComplex()) or
        (expected.dtype.isFloat() and !dst.dtype.isFloat() and !dst.dtype.isComplex()) or dst.dtype == .boolean) return error.InvalidCast;
}

pub fn Plan(comptime op: Operator) type {
    const schema = registry.get(op);
    return struct {
        meta: TensorMeta,
        options: Options,
        target: placement.Placement,
        a: View,
        b: ?View,
        detail: api.Detail(op),

        pub fn init(a: View, b: ?View, options: Options) !@This() {
            const target = try placement.resolve(options.lhs, options.rhs, options.dst, options.backend);
            const out = try infer(op, meta.abstractify(a), if (b) |rhs| meta.abstractify(rhs) else null, options);
            if (out.types.lhs != a.dtype) return error.InvalidCast; // use Bound for conversions
            return prepare(a, b, options, target, out.result.meta);
        }

        inline fn prepare(a: View, b: ?View, options: Options, target: placement.Placement, output: TensorMeta) !@This() {
            var x = a;
            var y = b;
            var detail: api.Detail(op) = undefined;
            switch (schema.kind) {
                .binary, .mutation => {
                    if (!std.mem.eql(isize, a.dims(), output.dims())) x = a.broadcastTo(output.dims()) orelse return error.Overflow;
                    if (!std.mem.eql(isize, b.?.dims(), output.dims())) y = b.?.broadcastTo(output.dims()) orelse return error.Overflow;
                },
                .unary => {},
                .reduction => detail = core.ReductionPlan.initPrepared(a, reductionId(op), options.axes, options.keep, output.dtype),
                .matmul => detail = core.MatmulPlan.initPrepared(a, b.?, output.dtype, output.dims()),
            }
            return .{ .meta = output, .options = options, .target = target, .a = x, .b = y, .detail = detail };
        }

        pub fn stage(self: *const @This(), dst: View) !bool {
            try validateOutput(&self.meta, dst, self.options.mode);
            if (self.target.resident() or dst.dtype != self.meta.dtype) return true;
            return switch (schema.kind) {
                .binary => unsafeAlias(dst, self.a) or unsafeAlias(dst, self.b.?),
                .unary => unsafeAlias(dst, self.a) or (!dst.dtype.isFloat() and !dst.dtype.isComplex()),
                .matmul, .reduction => self.target.backend != .cpu or !dst.isContiguous() or
                    !(dst.dtype.isFloat() or dst.dtype.isComplex()) or dst.overlaps(self.a) or
                    (self.b != null and dst.overlaps(self.b.?)),
                .mutation => unsafeAlias(dst, self.b.?) and !(dst.isContiguous() and self.b.?.isContiguous()),
            };
        }

        pub fn scalar(self: *const @This()) !core.Result {
            if (self.options.backend == .meta or self.target.resident()) return error.InvalidOperation;
            return kernels.scalar(op, self.target.backend, self.a, &self.detail);
        }

        pub inline fn outputLayout(self: *const @This()) View {
            var dst = View{ .data = (&[_]u8{}).ptr, .dtype = self.meta.dtype, .writable = true };
            dst.setContiguous(self.meta.dims());
            return dst;
        }

        pub inline fn select(self: *const @This(), dst: *const View) !kernels.Selection(op) {
            if (self.options.backend == .meta) return error.InvalidOperation;
            return kernels.select(op, self.target.backend, &self.a, if (self.b) |*b| b else null, dst, &self.detail, self.target.resident());
        }

        pub fn run(self: *const @This(), dst: View) !void {
            try validateOutput(&self.meta, dst, .out);
            try self.execute(try self.select(&dst), &dst, null);
        }

        /// The actual destination must match the layout used for selection.
        pub inline fn execute(self: *const @This(), selection: kernels.Selection(op), dst: *const View, buffers: ?api.Resident) !void {
            if (self.target.resident() != (buffers != null) or self.target.backend != std.meta.activeTag(selection)) return error.DeviceMismatch;
            try kernels.execute(op, selection, &self.a, if (self.b) |*b| b else null, dst, &self.detail, buffers);
        }
    };
}
test "metadata and in-place validation use the same operator schema" {
    var a = View.init(&.{ 1, 2, 3 });
    a.writable = true;
    const b = View.init(&.{2});
    const plan = try Plan(.div).init(a, b, .{ .backend = .meta });
    try std.testing.expectEqual(core.DType.float64, plan.meta.dtype);
    try std.testing.expectEqualSlices(isize, &.{3}, plan.meta.dims());
    const ip = try Plan(.div).init(a, b, .{ .mode = .inplace });
    try std.testing.expectError(error.InvalidCast, ip.stage(a));
    try std.testing.expectError(error.IncompatibleShape, Plan(.add).init(b, a, .{ .mode = .inplace }));
}
