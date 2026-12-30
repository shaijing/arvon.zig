//! Typed frontend binding, ordered policies, and one-call execution plans.
//! All backend-specific calls cross the kernel registry boundary.
const std = @import("std");
const allocator = @import("../allocator.zig").allocator;
const BroadcastPlan = @import("../core/broadcast.zig").BroadcastPlan;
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
pub const Primitive = registry.Primitive;

/// A borrowed allocation and its original (unbroadcast) layout.
pub const Operand = struct {
    layout: *const Layout,
    buffer: Buffer,
    /// Native callers can supply a preconverted scalar and its original type.
    scalar_dtype: ?DType = null,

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

/// Copy or cast into freshly allocated storage on the source device.
pub fn castInto(dst: Operand, src: Operand) !void {
    const location = dst.buffer.location;
    if (!location.eql(src.buffer.location)) return error.DeviceMismatch;
    if (!std.mem.eql(isize, dst.layout.dims(), src.layout.dims())) return error.IncompatibleShape;
    if (!dst.buffer.writable or dst.layout.hasInternalOverlap()) return error.ReadOnly;
    try dst.buffer.validate(dst.layout);
    try src.buffer.validate(src.layout);
    if (dst.buffer.overlaps(dst.layout, src.buffer, src.layout)) return error.InvalidOperation;
    if (location == .cpu) return mutation.cast(dst.view(), src.view());
    if (dst.layout.dtype == src.layout.dtype) {
        const dev = Device{ .location = location };
        return dev.copy(dst.buffer, dst.layout, src.buffer, src.layout);
    }
    return kernels.castResident(dst.buffer, dst.layout, src.buffer, src.layout);
}

/// The caller chooses where the result belongs. The plan decides whether
/// that requires temporary storage. In-place calls always write to input 0.
pub const Output = union(Mode) {
    functional,
    inplace,
    out: Operand,
};

pub const Options = struct {
    backend: DispatchKey = .auto,
    axes: [Shape.max_rank]bool = @splat(true),
    keep: bool = false,
    precision: ?DType = null,
};

pub inline fn infer(comptime op: Operator, inputs: Primitive(op).Inputs, mode: Mode, options: Options, axes: ?*Shape.Axes) !Primitive(op).Result {
    const P = Primitive(op);
    if (options.backend == .meta and mode != .functional) return error.InvalidOperation;
    const attrs: P.Attrs = if (P.schema.kind == .reduction) .{ .axes = options.axes, .keep = options.keep } else .{};
    return P.infer(inputs, attrs, .{ .mode = mode, .precision = options.precision, .spill = axes });
}

pub const Destination = union(enum) {
    allocate: Layout,
    direct: Operand,
    temporary: struct { target: Operand, layout: Layout },

    pub fn layout(self: *const Destination) *const Layout {
        return switch (self.*) {
            .allocate => |*l| l,
            .direct => |v| v.layout,
            .temporary => |*tmp| &tmp.layout,
        };
    }
};

/// Only return a plan after its backend has accepted the actual layouts.
pub fn plan(comptime op: Operator, inputs: api.Inputs(op, Operand), output: Output, options: Options) !ExecutionPlan(op) {
    return planWithScalar(op, inputs, output, options, null);
}

/// A binary frontend may supply an optional pointer with index, dtype and
/// materialize(dtype) returning an Operand. The scalar replaces inputs[index].
/// Its materialized storage and layout must outlive the call.
pub fn planWithScalar(comptime op: Operator, inputs: api.Inputs(op, Operand), output: Output, options: Options, scalar: anytype) !ExecutionPlan(op) {
    var call = try ExecutionPlan(op).prepare(inputs, output, options, scalar);
    errdefer call.deinit();
    try kernels.select(op, call.target.backend(), &call.query(), null);
    return call;
}

/// Diagnostics borrow no input memory. High-rank output dimensions are copied
/// to the caller's axes so even a rejected probe can be inspected safely.
pub fn Diagnostic(comptime op: Operator) type {
    return struct {
        report: kernels.Report,
        output: AbstractValue,
        types: promotion.TypePlan(Primitive(op).arity),
        target: DeviceLocation,
        staged: bool,
        temporary_bytes: usize,
    };
}

pub fn explain(comptime op: Operator, inputs: api.Inputs(op, Operand), output: Output, options: Options, axes: *Shape.Axes) !Diagnostic(op) {
    return explainWithScalar(op, inputs, output, options, null, axes);
}

pub fn explainWithScalar(comptime op: Operator, inputs: api.Inputs(op, Operand), output: Output, options: Options, scalar: anytype, axes: *Shape.Axes) !Diagnostic(op) {
    var call = try ExecutionPlan(op).prepare(inputs, output, options, scalar);
    defer call.deinit();
    const staged = call.destination == .temporary;
    return .{
        .report = kernels.explain(op, call.target.backend(), &call.query()),
        .output = .{ .dtype = call.output.dtype, .shape = Shape.copy(call.output.dims(), axes) },
        .types = call.types,
        .target = call.target,
        .staged = staged,
        .temporary_bytes = if (staged) call.destination.layout().nbytes() else 0,
    };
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

/// Execution plan. Layouts borrowed from operands must outlive run().
/// Derived layouts are addressed on demand so the plan can move safely.
pub fn ExecutionPlan(comptime op: Operator) type {
    const P = Primitive(op);
    const schema = P.schema;
    const n = P.arity;
    const casts_inputs = schema.autocast() != .none;
    const broadcasts = schema.kind == .binary or schema.kind == .mutation;
    const derives = broadcasts or casts_inputs;
    return struct {
        const Self = @This();
        const Spill = struct {
            output: Shape.Axes,
            dense: Layout.Spill,
            derived: if (derives) [n]Layout.Spill else void,
            detail: switch (schema.kind) {
                .matmul => MatmulPlan.Spill,
                .reduction => ReductionPlan.Spill,
                else => void,
            },
        };

        inputs: [n]Operand,
        output: AbstractValue,
        types: promotion.TypePlan(n),
        target: DeviceLocation,
        destination: Destination,
        spill: ?*Spill,
        derived: if (derives) [n]?Layout else void,
        detail: api.Detail(op),

        pub fn deinit(self: *Self) void {
            if (self.spill) |s| allocator.destroy(s);
        }

        fn prepare(operands: [n]Operand, output: Output, options: Options, scalar: anytype) !Self {
            if (options.backend == .meta) return error.InvalidOperation;
            var inputs = operands;
            if (schema.kind != .binary and scalar != null) return error.InvalidOperation;
            const deferred = schema.kind == .binary and @TypeOf(scalar) != @TypeOf(null);
            const weak_index: ?usize = if (deferred and scalar != null) scalar.?.index else null;
            if (weak_index) |i| {
                if (i >= n or (output == .inplace and i == 0)) return error.InvalidOperation;
            }
            const mode: Mode = output;
            const out: ?Operand = switch (output) {
                .functional => null,
                .inplace => inputs[0],
                .out => |dst| dst,
            };
            var values: P.Inputs = undefined;
            var locations: [n]?DeviceLocation = undefined;
            var high = false;
            inline for (0..n) |i| {
                // A deferred slot has no physical operand until promotion is complete.
                const weak = if (deferred and weak_index == i) scalar.?.dtype else inputs[i].scalar_dtype;
                if (weak) |dtype| {
                    if (schema.kind != .binary) return error.InvalidOperation;
                    values[i] = AbstractValue.scalar(dtype);
                    locations[i] = null;
                } else {
                    const v = inputs[i];
                    values[i] = v.layout.abstractify();
                    locations[i] = v.buffer.location;
                    high = high or v.layout.shape.rank > Shape.inline_rank;
                    try v.buffer.validate(v.layout);
                }
            }
            const target = try placement.resolve(&locations, if (out) |v| v.buffer.location else null, options.backend);
            const spill = if (high) try allocator.create(Spill) else null;
            errdefer if (spill) |s| allocator.destroy(s);
            var result = try infer(op, values, mode, options, if (spill) |s| &s.output else null);
            const policy = try kernels.policy(op, target.backend(), result.types.inputs[0], if (out) |d| d.layout.dtype else null);
            if (policy.accumulator) |precision| {
                result.types.compute = precision;
                result.types.accumulator = precision;
            }
            if (schema.kind == .binary) if (result.types.weak) |i| {
                const dtype = result.types.inputs[i];
                if (deferred and weak_index == i) inputs[i] = try scalar.?.materialize(dtype);
                const v = inputs[i];
                if (v.layout.shape.rank != 0 or v.buffer.location != .cpu) return error.InvalidOperation;
                if (v.layout.dtype != dtype) return error.InvalidCast;
                try v.buffer.validate(v.layout);
            };

            var derived: if (derives) [n]?Layout else void = if (derives) @splat(null) else {};
            var layouts: [n]*const Layout = undefined;
            inline for (inputs, 0..) |v, i| layouts[i] = v.layout;
            const broadcast = if (broadcasts) try BroadcastPlan(n).bindPrepared(result.result.shape, layouts, @splat(0));
            if (derives) {
                inline for (inputs, 0..) |v, i| {
                    const axes = if (spill) |s| &s.derived[i] else null;
                    if (casts_inputs) {
                        if (!target.resident()) derived[i] = autocast.plan(v.layout, result.types.inputs[i], axes);
                    } else if (broadcast.expanded[i] != 0) {
                        derived[i] = broadcast.apply(i, v.layout, axes);
                    }
                    if (derived[i]) |*l| layouts[i] = l;
                }
            }
            const detail = switch (schema.kind) {
                .binary => broadcast.repeated,
                .reduction => ReductionPlan.initPrepared(layouts[0].*, options.axes, options.keep, result.result.dtype, if (spill) |s| &s.detail else null),
                .matmul => MatmulPlan.initPrepared(layouts[0].*, layouts[1].*, result.result.dtype, result.result.dims(), if (spill) |s| &s.detail else null),
                else => {},
            };
            const dest: Destination = blk: {
                if (out) |d| {
                    if (!d.buffer.writable) return error.ReadOnly;
                    try validateOutput(&result.result, d.layout, mode);
                    try d.buffer.validate(d.layout);
                    if (d.layout.dtype == result.result.dtype and !policy.stage and !requiresTemporary(inputs, layouts, d))
                        break :blk .{ .direct = d };
                }
                const dtype = policy.temporary_dtype orelse result.result.dtype;
                const dense = Layout.dense(dtype, result.result.dims(), if (spill) |s| &s.dense else null);
                if (out) |d| break :blk .{ .temporary = .{ .target = d, .layout = dense } };
                break :blk .{ .allocate = dense };
            };
            return .{ .inputs = inputs, .target = target, .spill = spill, .output = result.result, .types = result.types, .derived = derived, .detail = detail, .destination = dest };
        }

        fn requiresTemporary(inputs: [n]Operand, layouts: [n]*const Layout, output: Operand) bool {
            const dst = output.layout;
            const out = output.buffer;
            if (out.location.resident()) {
                // Transfers already snapshot aliased sources before expansion.
                if (schema.kind == .mutation) return false;
                if (!dst.isContiguous() or !out.aligned(dst)) return true;
                inline for (inputs, layouts) |v, l| if (out.overlaps(dst, v.buffer, l)) return true;
                return false;
            }
            const d = output.view();
            if (schema.kind == .matmul or schema.kind == .reduction) {
                if (!dst.isContiguous()) return true;
                inline for (inputs, layouts) |v, l| if (l.dtype == v.layout.dtype and d.overlaps(v.view())) return true;
                return false;
            }
            inline for (inputs, layouts) |v, l| {
                const input = v.view().withLayout(l);
                if (unsafeAlias(d, input) and !(schema.kind == .mutation and d.isContiguous() and input.isContiguous())) return true;
            }
            return false;
        }

        pub fn layout(self: *const Self, comptime i: usize) *const Layout {
            if (derives) if (self.derived[i]) |*l| return l;
            return self.inputs[i].layout;
        }

        fn query(self: *const Self) api.Query(op) {
            var layouts: [n]*const Layout = undefined;
            inline for (0..n) |i| layouts[i] = self.layout(i);
            var q = api.Query(op).init(layouts, self.destination.layout(), &self.detail, self.types.compute);
            if (self.target.resident()) {
                q.autocast = casts_inputs and self.types.inputs[0] != layouts[0].dtype;
            }
            return q;
        }

        pub fn run(self: *const Self, fresh: ?Buffer) !void {
            const dev = Device{ .location = self.target };
            const dst = self.destination.layout();
            var tmp: ?Storage = null;
            defer if (tmp) |*storage| storage.deinit(allocator);
            if ((fresh != null) != (self.destination == .allocate)) return error.InvalidOperation;
            const output: Buffer = switch (self.destination) {
                .allocate => fresh.?,
                .direct => |d| d.buffer,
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
                var buffers: [n]Buffer = undefined;
                var q = self.query();
                if (self.types.weak) |i| {
                    if (kernels.directScalar(op, self.target.backend(), q.dst.dtype, i)) q.weak = i;
                }
                inline for (self.inputs, 0..) |v, i| buffers[i] = if (q.weak == i) v.buffer else try v.upload(dev, &uploaded);
                try kernels.executeResident(op, &q, buffers, output);
                if (self.destination == .temporary) {
                    const target = self.destination.temporary.target;
                    if (target.layout.dtype != dst.dtype) {
                        try castInto(target, .{ .layout = dst, .buffer = output });
                    } else try dev.copy(target.buffer, target.layout, output, dst);
                }
            } else {
                var casts: if (casts_inputs) autocast.Buffers else void = if (casts_inputs) .{} else {};
                defer if (casts_inputs) casts.deinit();
                var views: [n]View = undefined;
                inline for (self.inputs, 0..) |v, i| {
                    views[i] = if (casts_inputs) try casts.convert(i, v.view(), self.layout(i)) else v.view().withLayout(self.layout(i));
                }
                const result = (Operand{ .layout = dst, .buffer = output }).view();
                try kernels.execute(op, views, result, &self.detail);
                if (self.destination == .temporary) try mutation.writeBack(self.destination.temporary.target.view(), result);
            }
        }
    };
}

fn testOperand(l: *const Layout) Operand {
    const Dummy = struct {
        var bytes: [512]u8 = @splat(0);
    };
    return .{ .layout = l, .buffer = .{ .location = .cpu, .handle = &Dummy.bytes, .size = Dummy.bytes.len } };
}

test "metadata and in-place validation use the same operator schema" {
    const a = Layout.vector(.int64, 3);
    const b = Layout.vector(.int64, 1);
    const meta = try infer(.div, .{ a.abstractify(), b.abstractify() }, .functional, .{ .backend = .meta }, null);
    try std.testing.expectEqual(DType.float64, meta.result.dtype);
    try std.testing.expectEqualSlices(isize, &.{3}, meta.result.dims());
    try std.testing.expectError(error.InvalidCast, plan(.div, .{ testOperand(&a), testOperand(&b) }, .inplace, .{}));
    try std.testing.expectError(error.IncompatibleShape, plan(.add, .{ testOperand(&b), testOperand(&a) }, .inplace, .{}));
}

test "inplace writes input zero and out writes the supplied buffer" {
    const l = Layout.vector(.float32, 1);
    var a: f32 = 2;
    const b: f32 = 3;
    var c: f32 = 0;
    const lhs = try Operand.host(.{ .layout = &l, .data = std.mem.asBytes(&a), .writable = true });
    const rhs = try Operand.host(.{ .layout = &l, .data = std.mem.asBytes(&b) });
    const dst = try Operand.host(.{ .layout = &l, .data = std.mem.asBytes(&c), .writable = true });
    var separate = try plan(.add, .{ lhs, rhs }, .{ .out = dst }, .{});
    defer separate.deinit();
    try separate.run(null);
    try std.testing.expectEqual(@as(f32, 2), a);
    try std.testing.expectEqual(@as(f32, 5), c);

    var update = try plan(.add, .{ lhs, rhs }, .inplace, .{});
    defer update.deinit();
    try update.run(null);
    try std.testing.expectEqual(@as(f32, 5), a);
    try std.testing.expectError(error.ReadOnly, plan(.add, .{ rhs, lhs }, .inplace, .{}));
}

test "preconverted scalars must match the promoted input dtype" {
    const vector = Layout.vector(.float32, 3);
    const f32_layout = Layout.dense(.float32, &.{}, null);
    const f64_layout = Layout.dense(.float64, &.{}, null);
    var scalar = testOperand(&f32_layout);
    scalar.scalar_dtype = .float64;
    var call = try plan(.sub, .{ scalar, testOperand(&vector) }, .functional, .{});
    defer call.deinit();
    try std.testing.expectEqual(@as(?usize, 0), call.types.weak);
    try std.testing.expectEqual(DType.float32, call.output.dtype);
    scalar.layout = &f64_layout;
    try std.testing.expectError(error.InvalidCast, plan(.add, .{ testOperand(&vector), scalar }, .functional, .{}));
}

test "backend policy adjusts reduction precision without touching device memory" {
    var axes: Shape.Axes = undefined;
    for ([_]DType{ .float16, .bfloat16, .float32, .float64 }) |dtype| {
        const layout = Layout.vector(dtype, 4);
        var input = testOperand(&layout);
        for ([_]DeviceLocation{ .cpu, .{ .cuda = 0 }, .{ .metal = 0 } }) |location| {
            input.buffer.location = location;
            const info = try explain(.sum, .{input}, .functional, .{}, &axes);
            const precision: DType = if (location == .metal and dtype != .float64) .float32 else .float64;
            try std.testing.expectEqual(dtype, info.output.dtype);
            try std.testing.expectEqual(precision, info.types.compute.dtype);
            try std.testing.expectEqual(precision, info.types.accumulator.?.dtype);
            try std.testing.expect(info.report.name != null);
        }
    }
}

test "checked Metal outputs stage even when disjoint and dense" {
    var axes: Shape.Axes = undefined;
    var backing: [64]u8 align(16) = undefined;
    const cases = [_]struct { Operator, DType, bool }{
        .{ .add, .int32, true },
        .{ .div, .complex64, true },
        .{ .add, .complex64, false },
        .{ .add, .float32, false },
    };
    inline for (cases) |case| {
        const op, const dtype, const staged = case;
        const layout = Layout.vector(dtype, 3);
        var input = testOperand(&layout);
        input.buffer.location = .{ .metal = 0 };
        var out = input;
        out.buffer.handle = &backing;
        out.buffer.size = backing.len;
        const info = try explain(op, .{ input, input }, .{ .out = out }, .{}, &axes);
        try std.testing.expect(info.report.name != null);
        try std.testing.expectEqual(staged, info.staged);
        try std.testing.expectEqual(if (staged) layout.nbytes() else 0, info.temporary_bytes);
    }
}

test "CUDA binary writeback uses the in-place destination dtype" {
    const narrow = Layout.vector(.float32, 4);
    const wide = Layout.vector(.float64, 4);
    var a = testOperand(&narrow);
    var b = testOperand(&wide);
    a.buffer.location = .{ .cuda = 0 };
    b.buffer.location = a.buffer.location;
    var call = try plan(.add, .{ a, b }, .inplace, .{});
    defer call.deinit();
    try std.testing.expectEqual(DType.float64, call.output.dtype);
    try std.testing.expectEqual(DType.float32, call.destination.temporary.layout.dtype);
}

test "moving a call keeps expanded layouts local and borrows unchanged layouts" {
    const a = Layout.vector(.float32, 3);
    const b = Layout.vector(.float32, 1);
    const original = try plan(.add, .{ testOperand(&a), testOperand(&b) }, .functional, .{});
    const moved = original;
    try std.testing.expect(moved.spill == null);
    try std.testing.expect(moved.layout(0) == &a);
    try std.testing.expect(moved.layout(1) == &moved.derived[1].?);
    try std.testing.expectEqual(0, moved.layout(1).steps()[0]);
    try std.testing.expectEqual([2]u32{ 0, 1 }, moved.detail);
}

test "kernel masks include inherited and newly broadcast axes" {
    const lhs = Layout.vector(.float32, 3).broadcastTo(&.{ 4, 3 }, null).?;
    const rhs = Layout.dense(.float32, &.{ 4, 1 }, null);
    var call = try plan(.add, .{ testOperand(&lhs), testOperand(&rhs) }, .functional, .{});
    defer call.deinit();
    try std.testing.expect(call.layout(0) == &lhs);
    try std.testing.expectEqual([2]u32{ 0b01, 0b10 }, call.query().detail.*);
}

test "call storage follows the operator schema" {
    try std.testing.expect(@FieldType(ExecutionPlan(.add), "inputs") == [2]Operand);
    try std.testing.expect(@FieldType(ExecutionPlan(.sum), "inputs") == [1]Operand);
    try std.testing.expect(@FieldType(ExecutionPlan(.neg), "derived") == void);
    const a = try Layout.init(.float32, &.{ 2, 2 }, null);
    const original = try plan(.matmul, .{ testOperand(&a), testOperand(&a) }, .functional, .{ .precision = .bfloat16 });
    var moved = original;
    defer moved.deinit();
    try std.testing.expect(moved.layout(0) == &moved.derived[0].?);
    try std.testing.expect(moved.layout(1) == &moved.derived[1].?);
    try std.testing.expectEqual(DType.bfloat16, moved.layout(0).dtype);
}

test "a moved high-rank call owns distinct shapes for the result and broadcast operands" {
    var high: Layout.Spill = undefined;
    const a = try Layout.init(.float32, &.{ 2, 3, 1, 2, 1 }, &high);
    const b = Layout.vector(.float32, 4);
    const original = try plan(.add, .{ testOperand(&a), testOperand(&b) }, .functional, .{});
    var moved = original;
    defer moved.deinit();
    try std.testing.expect(moved.spill != null);
    try std.testing.expectEqualSlices(isize, &.{ 2, 3, 1, 2, 4 }, moved.output.dims());
    try std.testing.expectEqualSlices(isize, &.{ 24, 8, 8, 4, 0 }, moved.layout(0).steps());
    try std.testing.expectEqualSlices(isize, &.{ 0, 0, 0, 0, 4 }, moved.layout(1).steps());
    try std.testing.expectError(error.IncompatibleShape, plan(.add, .{ testOperand(&a), testOperand(&b) }, .inplace, .{}));
}
