//! Typed frontend binding, ordered policies, and one-call execution plans.
//! All backend-specific calls cross the kernel registry boundary.
const std = @import("std");
const allocator = @import("../allocator.zig").allocator;
const Shape = @import("../core/shape.zig").Shape;
const GradNode = @import("autograd.zig").Node;
const DType = @import("../dtype.zig").DType;
const Buffer = @import("../core/view.zig").Buffer;
const DeviceLocation = @import("../core/resource.zig").DeviceLocation;
const MatmulPlan = @import("../ops/matmul.zig").Plan;
const ReductionPlan = @import("../ops/reduction.zig").Plan;
const Result = @import("../ops/reduction.zig").Result;
const View = @import("../core/view.zig").View(.cpu);
const ids = @import("primitive.zig");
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
pub const AbstractValue = @import("abstract.zig").AbstractValue;
const Layout = @import("../core/layout.zig").Layout;
pub const OutputMode = enum { allocate, direct, temporary };

pub const Options = struct {
    backend: DispatchKey = .auto,
    mode: Mode = .functional,
    axes: [Shape.max_rank]bool = @splat(true),
    keep: bool = false,
    precision: ?DType = null,
    lhs: ?DeviceLocation = null,
    rhs: ?DeviceLocation = null,
    dst: ?DeviceLocation = null,
};

pub inline fn infer(comptime op: Operator, a: AbstractValue, b: ?AbstractValue, options: Options, axes: ?*Shape.Axes) !inference.Result {
    const P = registry.definition(op);
    if ((b != null) != (P.schema.arity() == 2)) return error.InvalidOperation;
    if (options.backend == .meta and options.mode != .functional) return error.InvalidOperation;
    const inputs: P.Inputs = if (comptime P.schema.arity() == 2) .{ .lhs = a, .rhs = b.? } else .{ .input = a };
    const attrs: P.Attrs = if (P.schema.kind == .reduction) .{ .axes = options.axes, .keep = options.keep } else .{};
    return P.infer(inputs, attrs, .{ .mode = options.mode, .precision = options.precision, .spill = axes });
}

pub const Gradients = struct {
    parents: [2]?*GradNode = @splat(null),
    destination: ?*GradNode = null,
};

/// Only Python owns explicit transformation frames. Each native policy
/// consumes one key before redispatch to the remaining policies.
pub inline fn bind(comptime op: Operator, a: AbstractValue, b: ?AbstractValue, options: Options, gradients: Gradients) !Call(op) {
    const target = try placement.resolve(options.lhs, options.rhs, options.dst, options.backend);
    const grad = options.backend != .meta and (gradients.parents[0] != null or gradients.parents[1] != null or gradients.destination != null);
    const cast = registry.get(op).autocast != .none and options.precision != null;
    const rank = @max(a.shape.rank, if (b) |rhs| rhs.shape.rank else 0);
    const extra = if (rank > Shape.inline_rank) try allocator.create(Call(op).Spill) else null;
    errdefer if (extra) |s| allocator.destroy(s);
    const axes = if (extra) |s| &s.output else null;
    var call = if (!grad and !cast)
        try Call(op).start(try infer(op, a, b, options, axes), options, target)
    else
        try redispatch(op, context.Cursor.init(cast, grad), a, b, options, target, gradients, axes);
    call.spill = extra;
    return call;
}

fn redispatch(comptime op: Operator, cursor: context.Cursor, a: AbstractValue, b: ?AbstractValue, options: Options, target: placement.Placement, gradients: Gradients, axes: ?*Shape.Axes) !Call(op) {
    var recording = Recording{ .parents = @splat(null) };
    errdefer recording.deinit();
    var inferred: ?inference.Result = null;
    var remaining = cursor;
    while (remaining.next()) |key| switch (key) {
        .autocast => {
            inferred = try infer(op, a, b, options, axes);
            if (target.resident() and inferred.?.types.lhs != a.dtype) return error.UnsupportedDeviceCast;
        },
        .autograd => {
            if (target.resident()) return error.UnsupportedGradient;
            recording = try Recording.init(gradients.parents, options.mode != .functional, gradients.destination);
        },
    };
    var call = try Call(op).start(inferred orelse try infer(op, a, b, options, axes), options, target);
    call.recording = recording;
    return call;
}

fn unsafeAlias(dst: View, src: View) bool {
    return dst.overlaps(src) and !dst.sameLayout(src);
}

fn validateOutput(expected: *const AbstractValue, dst: *const Layout, mode: Mode) !void {
    if (dst.hasInternalOverlap()) return error.ReadOnly;
    if (!std.mem.eql(isize, expected.dims(), dst.dims())) return error.IncompatibleShape;
    if (dst.dtype == expected.dtype) return;
    if (mode != .inplace or (expected.dtype.isComplex() and !dst.dtype.isComplex()) or
        (expected.dtype.isFloat() and !dst.dtype.isFloat() and !dst.dtype.isComplex()) or dst.dtype == .boolean) return error.InvalidCast;
}

/// One owner for inference, derived layouts, residuals and scratch. Only
/// caller-owned input pointers survive preparation. Resolve derived layouts
/// on demand so moving a call before execution cannot leave self-pointers.
pub fn Call(comptime op: Operator) type {
    const schema = registry.get(op);
    const casts_inputs = schema.autocast != .none;
    const derives = schema.kind == .binary or schema.kind == .mutation or casts_inputs;
    const reduction = schema.kind == .reduction;
    return struct {
        const Self = @This();
        // One stable allocation for all high-rank intermediates. The call
        // can be moved, but ownership must be transferred with it.
        const Spill = struct {
            output: Shape.Axes,
            derived: if (derives) [2]Layout.Spill else void,
            detail: switch (schema.kind) {
                .matmul => MatmulPlan.Spill,
                .reduction => ReductionPlan.Spill,
                else => void,
            },
        };
        spill: ?*Spill = null,
        output: AbstractValue,
        types: promotion.TypePlan,
        mode: Mode,
        meta: bool,
        target: placement.Placement,
        attrs: if (reduction) inference.ReductionAttrs else void,
        recording: Recording = .{ .parents = @splat(null) },
        casts: if (casts_inputs) autocast.Buffers else void = if (casts_inputs) .{} else {},
        a: *const Layout = undefined,
        b: ?*const Layout = undefined,
        derived: if (derives) [2]?Layout else void = undefined,
        detail: api.Detail(op) = undefined,

        inline fn start(out: inference.Result, options: Options, target: placement.Placement) !Self {
            if (options.backend != .meta and !kernels.supports(op, target.backend)) return error.UnsupportedBackend;
            return .{
                .output = out.result,
                .types = out.types,
                .mode = options.mode,
                .meta = options.backend == .meta,
                .target = target,
                .attrs = if (reduction) .{ .axes = options.axes, .keep = options.keep } else {},
            };
        }

        pub fn deinit(self: *Self) void {
            self.recording.deinit();
            if (casts_inputs) self.casts.deinit();
            if (self.spill) |s| allocator.destroy(s);
        }

        pub fn init(a: *const Layout, b: ?*const Layout, options: Options) !Self {
            var call = try bind(op, a.abstractify(), if (b) |rhs| rhs.abstractify() else null, options, .{});
            errdefer call.deinit();
            try call.prepare(a, b);
            return call;
        }

        pub inline fn prepare(self: *Self, a: *const Layout, b: ?*const Layout) !void {
            self.a = a;
            self.b = b;
            const output = &self.output;
            if (casts_inputs) {
                self.derived[0] = autocast.plan(a, self.types.lhs, if (self.spill) |s| &s.derived[0] else null);
                self.derived[1] = autocast.plan(b.?, self.types.rhs.?, if (self.spill) |s| &s.derived[1] else null);
            }
            switch (schema.kind) {
                .binary, .mutation => {
                    inline for (.{ a, b.? }, 0..) |src, i| {
                        self.derived[i] = if (std.mem.eql(isize, src.dims(), output.dims())) null else src.broadcastTo(output.dims(), if (self.spill) |s| &s.derived[i] else null) orelse return error.Overflow;
                    }
                },
                .unary => {},
                .reduction => self.detail = ReductionPlan.initPrepared(a.*, self.attrs.axes, self.attrs.keep, output.dtype, if (self.spill) |s| &s.detail else null),
                .matmul => self.detail = MatmulPlan.initPrepared(self.left().*, self.right().?.*, output.dtype, output.dims(), if (self.spill) |s| &s.detail else null),
            }
        }

        /// Only execute conversions after successful kernel selection.
        pub inline fn materialize(self: *Self, a: *?View, b: *?View) !void {
            if (casts_inputs and !self.target.resident()) {
                a.* = try self.casts.convert(0, a.*.?, self.left());
                b.* = try self.casts.convert(1, b.*.?, self.right().?);
            }
        }

        pub fn record(self: *const Self, a: View, b: ?View, result: View) !?*GradNode {
            return self.recording.record(op, a, b, result, if (reduction) self.attrs.axes else @splat(false), if (reduction) self.attrs.keep else false);
        }

        pub inline fn left(self: *const Self) *const Layout {
            if (derives) if (self.derived[0]) |*layout| return layout;
            return self.a;
        }
        pub inline fn right(self: *const Self) ?*const Layout {
            if (derives) if (self.derived[1]) |*layout| return layout;
            return self.b;
        }

        pub fn input(self: *const Self, comptime index: u1, view: View) View {
            const layout = if (index == 0) self.left() else self.right().?;
            return .{ .data = view.data, .layout = layout };
        }

        pub fn deviceOutput(self: *const Self, dst: *const Layout, out: Buffer, a: ?Buffer, b: ?Buffer) !OutputMode {
            if (!self.target.resident() or !out.location.eql(self.target.location)) return error.DeviceMismatch;
            if (!out.writable) return error.ReadOnly;
            try validateOutput(&self.output, dst, self.mode);
            try out.validate(dst);
            if (!dst.isContiguous() or !out.aligned(dst) or dst.dtype != self.output.dtype) return .temporary;
            if (a) |lhs| if (out.overlaps(dst, lhs, self.left())) return .temporary;
            if (b) |rhs| if (out.overlaps(dst, rhs, self.right().?)) return .temporary;
            return .direct;
        }

        pub fn hostOutput(self: *const Self, dst: View, lhs: View, rhs: ?View) !OutputMode {
            return if (try self.stage(dst, lhs, rhs)) .temporary else .direct;
        }

        fn stage(self: *const Self, d: View, lhs: View, rhs: ?View) !bool {
            if (self.target.resident()) return error.DeviceMismatch;
            if (!d.writable) return error.ReadOnly;
            const dst = d.layout;
            try validateOutput(&self.output, dst, self.mode);
            if (dst.dtype != self.output.dtype) return true;
            if (schema.kind == .matmul) {
                // Each converted input has independent storage.
                return self.target.backend != .cpu or !dst.isContiguous() or
                    !(dst.dtype.isFloat() or dst.dtype.isComplex()) or
                    (self.left().dtype == lhs.layout.dtype and d.overlaps(lhs)) or
                    (self.right().?.dtype == rhs.?.layout.dtype and d.overlaps(rhs.?));
            }
            if (self.target.backend != .cpu and !dst.isContiguous()) return true;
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

        pub fn scalar(self: *const Self, a: View) !Result {
            if (self.meta or self.target.resident()) return error.InvalidOperation;
            return kernels.scalar(op, self.target.backend, a, &self.detail);
        }

        pub fn scalarResident(self: *const Self, a: Buffer) !Result {
            if (self.meta or !self.target.resident()) return error.InvalidOperation;
            switch (self.target.backend) {
                .cpu => return error.DeviceMismatch,
                inline else => |backend| {
                    const V = @import("../core/view.zig").View(backend);
                    return kernels.scalar(op, backend, try V.device(self.left(), a, false), &self.detail);
                },
            }
        }

        pub inline fn outputLayout(self: *const Self, spill: ?*Layout.Spill) Layout {
            return Layout.dense(self.output.dtype, self.output.dims(), spill);
        }

        pub inline fn query(self: *const Self, dst: *const Layout) api.Query(op) {
            return api.Query(op).init(self.left(), self.right(), dst, &self.detail, self.target.resident());
        }

        pub inline fn select(self: *const Self, dst: *const Layout) !kernels.Selection(op) {
            if (self.meta) return error.InvalidOperation;
            return kernels.select(op, self.target.backend, &self.query(dst), null);
        }

        pub inline fn execute(self: *const Self, selection: kernels.Selection(op), dst: View, a: View, b: ?View) !void {
            if (self.target.resident() or self.target.backend != std.meta.activeTag(selection)) return error.DeviceMismatch;
            try kernels.execute(op, selection, self.input(0, a), if (b) |v| self.input(1, v) else null, dst, &self.detail);
        }

        pub fn executeResident(self: *const Self, selection: kernels.Selection(op), dst: *const Layout, a: Buffer, b: ?Buffer, out: Buffer) !void {
            if (!self.target.resident() or self.target.backend != std.meta.activeTag(selection)) return error.DeviceMismatch;
            try kernels.executeResident(op, selection, &self.query(dst), a, b, out);
        }
    };
}

test "metadata and in-place validation use the same operator schema" {
    const a = Layout.vector(.int64, 3);
    const b = Layout.vector(.int64, 1);
    const plan = try Call(.div).init(&a, &b, .{ .backend = .meta });
    try std.testing.expectEqual(DType.float64, plan.output.dtype);
    try std.testing.expectEqualSlices(isize, &.{3}, plan.output.dims());
    const ip = try Call(.div).init(&a, &b, .{ .mode = .inplace });
    try std.testing.expectError(error.InvalidCast, validateOutput(&ip.output, &a, .inplace));
    try std.testing.expectError(error.IncompatibleShape, Call(.add).init(&b, &a, .{ .mode = .inplace }));
}

test "moving a call keeps expanded layouts local and borrows unchanged layouts" {
    const a = Layout.vector(.float32, 3);
    const b = Layout.vector(.float32, 1);
    const plan = try Call(.add).init(&a, &b, .{});
    const moved = plan;
    try std.testing.expect(moved.spill == null);
    try std.testing.expect(moved.left() == &a);
    try std.testing.expect(moved.right().? == &moved.derived[1].?);
    try std.testing.expectEqual(0, moved.right().?.steps()[0]);
}

test "call storage follows the operator schema" {
    try std.testing.expect(@FieldType(Call(.add), "casts") == void);
    try std.testing.expect(@FieldType(Call(.matmul), "attrs") == void);
    try std.testing.expect(@FieldType(Call(.neg), "derived") == void);
    const a = try Layout.init(.float32, &.{ 2, 2 }, null);
    const original = try Call(.matmul).init(&a, &a, .{ .precision = .bfloat16 });
    var moved = original;
    defer moved.deinit();
    try std.testing.expect(moved.left() == &moved.derived[0].?);
    try std.testing.expect(moved.right().? == &moved.derived[1].?);
    try std.testing.expectEqual(DType.bfloat16, moved.left().dtype);
    try std.testing.expect(moved.casts.owned[0] == null);
}

test "a moved high-rank call owns distinct shapes for the result and broadcast operands" {
    var high: Layout.Spill = undefined;
    const a = try Layout.init(.float32, &.{ 2, 3, 1, 2, 1 }, &high);
    const b = Layout.vector(.float32, 4);
    const original = try Call(.add).init(&a, &b, .{});
    var moved = original;
    defer moved.deinit();
    try std.testing.expect(moved.spill != null);
    try std.testing.expectEqualSlices(isize, &.{ 2, 3, 1, 2, 4 }, moved.output.dims());
    try std.testing.expectEqualSlices(isize, &.{ 24, 8, 8, 4, 0 }, moved.left().steps());
    try std.testing.expectEqualSlices(isize, &.{ 0, 0, 0, 0, 4 }, moved.right().?.steps());
    try std.testing.expectError(error.IncompatibleShape, Call(.add).init(&a, &b, .{ .mode = .inplace }));
}
