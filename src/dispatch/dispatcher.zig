//! Typed frontend binding, ordered policies, and one-call execution plans.
//! All backend-specific calls cross the kernel registry boundary.
const std = @import("std");
const allocator = @import("../allocator.zig").allocator;
const Shape = @import("../core/shape.zig").Shape;
const DType = @import("../dtype.zig").DType;
const Buffer = @import("../core/view.zig").Buffer;
const DeviceLocation = @import("../core/resource.zig").DeviceLocation;
const MatmulPlan = @import("../ops/matmul.zig").Plan;
const ReductionPlan = @import("../ops/reduction.zig").Plan;
const Device = @import("../core/device.zig").Device;
const Storage = @import("../core/storage.zig").Storage;
const mutation = @import("../kernels/cpu/mutation.zig");
const View = @import("../core/view.zig").View(.cpu);
const ids = @import("primitive.zig");
const inference = @import("../ops/infer.zig");
const api = @import("kernel_api.zig");
pub const Operator = ids.Operator;
pub const DispatchKey = ids.DispatchKey;
pub const Backend = ids.Backend;
pub const Mode = ids.Mode;
pub const registry = @import("registry.zig");
pub const kernels = @import("kernel_registry.zig");
pub const promotion = @import("promotion.zig");
pub const placement = @import("placement.zig");
pub const autocast = @import("autocast.zig");
pub const AbstractValue = @import("abstract.zig").AbstractValue;
const Layout = @import("../core/layout.zig").Layout;
pub const OutputMode = enum { allocate, direct, temporary };

/// A borrowed allocation and its original (unbroadcast) layout.
pub const Operand = struct {
    layout: *const Layout,
    buffer: Buffer,

    pub fn host(v: View) !Operand {
        return .{ .layout = v.layout, .buffer = try Buffer.host(v) };
    }

    fn view(self: Operand) View {
        std.debug.assert(self.buffer.location == .cpu);
        return .{ .layout = self.layout, .data = @ptrCast(self.buffer.handle), .writable = self.buffer.writable };
    }

    fn upload(self: Operand, dev: Device, tmp: *?Storage) !Buffer {
        if (self.buffer.location.eql(dev.location)) return self.buffer;
        if (self.buffer.location != .cpu or self.layout.shape.rank != 0 or tmp.* != null) return error.DeviceMismatch;
        tmp.* = try dev.allocate(self.layout.nbytes());
        const buf = tmp.*.?.buffer().?;
        try dev.copy(buf, self.layout, self.buffer, self.layout);
        return buf;
    }
};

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

pub inline fn bind(comptime op: Operator, a: AbstractValue, b: ?AbstractValue, options: Options) !ExecutionPlan(op) {
    const target = try placement.resolve(options.lhs, options.rhs, options.dst, options.backend);
    const rank = @max(a.shape.rank, if (b) |rhs| rhs.shape.rank else 0);
    const extra = if (rank > Shape.inline_rank) try allocator.create(ExecutionPlan(op).Spill) else null;
    errdefer if (extra) |s| allocator.destroy(s);
    const axes = if (extra) |s| &s.output else null;
    const inferred = try infer(op, a, b, options, axes);
    if (target.resident() and registry.get(op).autocast != .none and options.precision != null and inferred.types.lhs != a.dtype)
        return error.UnsupportedDeviceCast;
    var call = try ExecutionPlan(op).start(inferred, options, target);
    call.spill = extra;
    if (comptime registry.get(op).kind == .binary) call.weak = if (a.weak_type) 0 else if (b.?.weak_type) 1 else null;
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
pub fn ExecutionPlan(comptime op: Operator) type {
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
            dense: Layout.Spill,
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
        target: DeviceLocation,
        attrs: if (reduction) inference.ReductionAttrs else void,
        casts: if (casts_inputs) autocast.Buffers else void = if (casts_inputs) .{} else {},
        a: *const Layout = undefined,
        b: ?*const Layout = undefined,
        derived: if (derives) [2]?Layout else void = undefined,
        detail: api.Detail(op) = undefined,
        output_mode: OutputMode = .allocate,
        dense: Layout = undefined,
        lhs: Operand = undefined,
        rhs: ?Operand = null,
        out: ?Operand = null,
        weak: ?u1 = null,

        inline fn start(out: inference.Result, options: Options, target: DeviceLocation) !Self {
            if (options.backend != .meta and !kernels.supports(op, target.backend())) return error.UnsupportedBackend;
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
            if (casts_inputs) self.casts.deinit();
            if (self.spill) |s| allocator.destroy(s);
        }

        fn init(a: *const Layout, b: ?*const Layout, options: Options) !Self {
            var call = try bind(op, a.abstractify(), if (b) |rhs| rhs.abstractify() else null, options);
            errdefer call.deinit();
            try call.deriveLayouts(a, b);
            return call;
        }

        inline fn deriveLayouts(self: *Self, a: *const Layout, b: ?*const Layout) !void {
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

        pub inline fn left(self: *const Self) *const Layout {
            if (derives) if (self.derived[0]) |*layout| return layout;
            return self.a;
        }
        pub inline fn right(self: *const Self) ?*const Layout {
            if (derives) if (self.derived[1]) |*layout| return layout;
            return self.b;
        }

        fn input(self: *const Self, comptime index: u1, view: View) View {
            const layout = if (index == 0) self.left() else self.right().?;
            return .{ .data = view.data, .layout = layout };
        }

        fn outputMode(self: *const Self, output: Operand) !OutputMode {
            const dst = output.layout;
            const out = output.buffer;
            if (!out.location.eql(self.target)) return error.DeviceMismatch;
            if (!out.writable) return error.ReadOnly;
            try validateOutput(&self.output, dst, self.mode);
            try out.validate(dst);
            if (dst.dtype != self.output.dtype) return .temporary;
            if (self.target.resident()) {
                // Device transfers accept strided targets. Their source is
                // snapshotted before broadcasting if the two buffers overlap.
                if (schema.kind == .mutation) return .direct;
                if (!dst.isContiguous() or !out.aligned(dst)) return .temporary;
                if (out.overlaps(dst, self.lhs.buffer, self.left())) return .temporary;
                if (self.rhs) |v| if (out.overlaps(dst, v.buffer, self.right().?)) return .temporary;
                return .direct;
            }
            return if (self.stage(output.view())) .temporary else .direct;
        }

        fn stage(self: *const Self, d: View) bool {
            const dst = d.layout;
            const lhs = self.lhs.view();
            const rhs = if (self.rhs) |v| v.view() else null;
            if (schema.kind == .matmul) {
                // Each converted input has independent storage.
                return !dst.isContiguous() or
                    !(dst.dtype.isFloat() or dst.dtype.isComplex()) or
                    (self.left().dtype == lhs.layout.dtype and d.overlaps(lhs)) or
                    (self.right().?.dtype == rhs.?.layout.dtype and d.overlaps(rhs.?));
            }
            const a = self.input(0, lhs);
            const b = if (rhs) |v| self.input(1, v) else null;
            return switch (schema.kind) {
                .binary => unsafeAlias(d, a) or unsafeAlias(d, b.?),
                .unary => unsafeAlias(d, a) or (!dst.dtype.isFloat() and !dst.dtype.isComplex()),
                .matmul => unreachable,
                .reduction => !dst.isContiguous() or
                    !(dst.dtype.isFloat() or dst.dtype.isComplex()) or d.overlaps(a) or (b != null and d.overlaps(b.?)),
                .mutation => unsafeAlias(d, b.?) and !(d.isContiguous() and b.?.isContiguous()),
            };
        }

        /// Bind storage after dtype inference so Python scalars can be unboxed
        /// directly into the promoted type. No allocation or transfer here.
        pub fn prepare(self: *Self, lhs: Operand, rhs: ?Operand, out: ?Operand) !void {
            if (self.meta or (rhs != null) != (schema.arity() == 2)) return error.InvalidOperation;
            inline for (.{ @as(?Operand, lhs), rhs }, 0..) |input_value, i| {
                if (input_value) |v| {
                    if (!v.buffer.location.eql(self.target) and
                        !(self.weak == @as(u1, i) and v.buffer.location == .cpu and v.layout.shape.rank == 0)) return error.DeviceMismatch;
                    try v.buffer.validate(v.layout);
                }
            }
            self.lhs = lhs;
            self.rhs = rhs;
            self.out = out;
            try self.deriveLayouts(lhs.layout, if (rhs) |v| v.layout else null);
            self.output_mode = if (out) |d| try self.outputMode(d) else .allocate;
            if (self.output_mode != .direct) {
                const dtype = if (self.target.resident() and schema.kind == .binary and out != null) out.?.layout.dtype else self.output.dtype;
                self.dense = Layout.dense(dtype, self.output.dims(), if (self.spill) |s| &s.dense else null);
            }
        }

        pub fn destination(self: *const Self) *const Layout {
            return if (self.output_mode == .direct) self.out.?.layout else &self.dense;
        }

        fn query(self: *const Self) api.Query(op) {
            return api.Query(op).init(self.left(), self.right(), self.destination(), &self.detail);
        }

        pub fn explain(self: *const Self) kernels.Report {
            return kernels.explain(op, self.target.backend(), &self.query());
        }

        pub fn select(self: *const Self) !void {
            if (self.meta) return error.InvalidOperation;
            try kernels.select(op, self.target.backend(), &self.query(), null);
        }

        pub fn run(self: *Self, fresh: ?Buffer) !void {
            const dev = Device{ .location = self.target };
            const dst = self.destination();
            var tmp: ?Storage = null;
            defer if (tmp) |*storage| storage.deinit(allocator);
            const output: Buffer = switch (self.output_mode) {
                .allocate => fresh orelse return error.InvalidOperation,
                .direct => self.out.?.buffer,
                .temporary => blk: {
                    tmp = try dev.allocate(dst.nbytes());
                    break :blk tmp.?.buffer() orelse try Buffer.host(.{ .layout = dst, .data = tmp.?.cpu.origin(), .writable = true });
                },
            };
            if (!output.location.eql(self.target)) return error.DeviceMismatch;
            try output.validate(dst);
            if (self.target.resident()) {
                var uploaded: ?Storage = null;
                defer if (uploaded) |*storage| storage.deinit(allocator);
                const a = try self.lhs.upload(dev, &uploaded);
                const b = if (self.rhs) |v| try v.upload(dev, &uploaded) else null;
                try kernels.executeResident(op, &self.query(), a, b, output);
                if (self.output_mode == .temporary) try dev.copy(self.out.?.buffer, self.out.?.layout, output, dst);
            } else {
                var a = self.lhs.view();
                var b = if (self.rhs) |v| v.view() else null;
                if (casts_inputs) {
                    a = try self.casts.convert(0, a, self.left());
                    b = try self.casts.convert(1, b.?, self.right().?);
                }
                const result = (Operand{ .layout = dst, .buffer = output }).view();
                try kernels.execute(op, self.input(0, a), if (b) |v| self.input(1, v) else null, result, &self.detail);
                if (self.output_mode == .temporary) try mutation.writeBack(self.out.?.view(), result);
            }
        }
    };
}

test "metadata and in-place validation use the same operator schema" {
    const a = Layout.vector(.int64, 3);
    const b = Layout.vector(.int64, 1);
    const plan = try ExecutionPlan(.div).init(&a, &b, .{ .backend = .meta });
    try std.testing.expectEqual(DType.float64, plan.output.dtype);
    try std.testing.expectEqualSlices(isize, &.{3}, plan.output.dims());
    const ip = try ExecutionPlan(.div).init(&a, &b, .{ .mode = .inplace });
    try std.testing.expectError(error.InvalidCast, validateOutput(&ip.output, &a, .inplace));
    try std.testing.expectError(error.IncompatibleShape, ExecutionPlan(.add).init(&b, &a, .{ .mode = .inplace }));
}

test "moving a call keeps expanded layouts local and borrows unchanged layouts" {
    const a = Layout.vector(.float32, 3);
    const b = Layout.vector(.float32, 1);
    const plan = try ExecutionPlan(.add).init(&a, &b, .{});
    const moved = plan;
    try std.testing.expect(moved.spill == null);
    try std.testing.expect(moved.left() == &a);
    try std.testing.expect(moved.right().? == &moved.derived[1].?);
    try std.testing.expectEqual(0, moved.right().?.steps()[0]);
}

test "call storage follows the operator schema" {
    try std.testing.expect(@FieldType(ExecutionPlan(.add), "casts") == void);
    try std.testing.expect(@FieldType(ExecutionPlan(.matmul), "attrs") == void);
    try std.testing.expect(@FieldType(ExecutionPlan(.neg), "derived") == void);
    const a = try Layout.init(.float32, &.{ 2, 2 }, null);
    const original = try ExecutionPlan(.matmul).init(&a, &a, .{ .precision = .bfloat16 });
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
    const original = try ExecutionPlan(.add).init(&a, &b, .{});
    var moved = original;
    defer moved.deinit();
    try std.testing.expect(moved.spill != null);
    try std.testing.expectEqualSlices(isize, &.{ 2, 3, 1, 2, 4 }, moved.output.dims());
    try std.testing.expectEqualSlices(isize, &.{ 24, 8, 8, 4, 0 }, moved.left().steps());
    try std.testing.expectEqualSlices(isize, &.{ 0, 0, 0, 0, 4 }, moved.right().?.steps());
    try std.testing.expectError(error.IncompatibleShape, ExecutionPlan(.add).init(&a, &b, .{ .mode = .inplace }));
}
