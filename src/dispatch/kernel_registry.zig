//! Static dispatch from frontend operators to typed backend implementations.
const std = @import("std");
const DeviceView = @import("../core/view.zig").View;
const MatmulPlan = @import("../ops/matmul.zig").Plan;
const memory = @import("../allocator.zig");
const frontend = @import("registry.zig");
const api = @import("kernel_api.zig");
const cpu = @import("../kernels/cpu/registry.zig");
const cuda = @import("../kernels/cuda/registry.zig");
const metal = @import("../kernels/metal/registry.zig");
const Operator = api.Operator;
const Backend = api.Backend;
const View = @import("../core/view.zig").View(.cpu);
const Layout = @import("../core/layout.zig").Layout;
const DType = @import("../dtype.zig").DType;

const runtime = @import("../runtime/cuda.zig");
pub const cudaAvailable = cuda.available;
pub const clearIdleHandles = cuda.clearIdleHandles;
const Buffer = @import("../core/view.zig").Buffer;
pub const Detail = api.Detail;
pub const Coverage = api.Coverage;
pub const Rejection = struct { name: [:0]const u8, reason: api.RejectReason };
pub const Report = struct {
    name: ?[:0]const u8 = null,
    rejection: ?Rejection = null,
};

fn Registry(comptime backend: Backend) type {
    return switch (backend) {
        .cpu => cpu,
        .cuda => cuda,
        .metal => metal,
    };
}

/// Coverage, planning, diagnostics and execution use the same implementation.
fn Kernel(comptime op: Operator, comptime backend: Backend) ?type {
    return Registry(backend).Kernel(op);
}

pub fn castResident(dst: Buffer, dst_layout: *const Layout, src: Buffer, src_layout: *const Layout) api.KernelError!void {
    switch (dst.location.backend()) {
        .cpu => return error.DeviceMismatch,
        inline else => |target| {
            const V = DeviceView(target);
            return Registry(target).castInto(try V.device(dst_layout, dst, true), try V.device(src_layout, src, false));
        },
    }
}

pub inline fn policy(comptime op: Operator, backend: Backend, input: DType, out: ?DType) api.KernelError!api.Policy {
    switch (backend) {
        inline else => |target| {
            const K = (comptime Kernel(op, target)) orelse return error.UnsupportedBackend;
            return if (@hasDecl(K, "policy")) K.policy(input, out) else .{};
        },
    }
}

/// A direct scalar may require a runtime library. Only query it at submission.
pub fn directScalar(comptime op: Operator, backend: Backend, dtype: DType, index: usize) bool {
    switch (backend) {
        inline else => |target| {
            const K = (comptime Kernel(op, target)) orelse return false;
            return @hasDecl(K, "directScalar") and K.directScalar(dtype, index);
        },
    }
}

const CoverageRow = std.enums.EnumArray(Backend, Coverage);
const coverage_table = blk: {
    @setEvalBranchQuota(100_000);
    var rows: [frontend.operators.len]CoverageRow = undefined;
    for (frontend.operators, &rows) |op, *row| {
        row.* = CoverageRow.initFill(.missing);
        for (std.meta.tags(Backend)) |backend| {
            const K = Kernel(op, backend) orelse continue;
            if (K.name.len == 0 or K.coverage == .missing or K.op != op or K.backend != backend)
                @compileError("invalid kernel declaration: " ++ @tagName(op) ++ "/" ++ @tagName(backend));
            if (@TypeOf(K.probe) != fn (*const api.Query(op)) ?api.RejectReason)
                @compileError("wrong probe signature: " ++ K.name);
            if (@TypeOf(K.run) != fn (*const api.Prepared(op, backend)) api.KernelError!void)
                @compileError("wrong run signature: " ++ K.name);
            if (@hasDecl(K, "policy") and @TypeOf(K.policy) != fn (DType, ?DType) api.Policy)
                @compileError("wrong policy signature: " ++ K.name);
            if (@hasDecl(K, "directScalar") and @TypeOf(K.directScalar) != fn (DType, usize) bool)
                @compileError("wrong directScalar signature: " ++ K.name);
            row.set(backend, K.coverage);
        }
        if (row.get(.cpu) != .full)
            @compileError("full kernel coverage required: " ++ @tagName(op) ++ "/cpu");
    }
    break :blk rows;
};

comptime {
    _ = coverage_table;
}

pub fn coverage(op: Operator, backend: Backend) Coverage {
    return coverage_table[@backingInt(op)].get(backend);
}

pub fn supports(op: Operator, backend: Backend) bool {
    return coverage(op, backend) != .missing;
}

pub inline fn select(comptime op: Operator, backend: Backend, q: *const api.Query(op), report: ?*Report) api.KernelError!void {
    if (report) |out| out.* = .{};
    switch (backend) {
        inline else => |target| {
            const K = (comptime Kernel(op, target)) orelse return error.UnsupportedBackend;
            if (K.probe(q)) |reason| {
                if (report) |out| out.rejection = .{ .name = K.name, .reason = reason };
                return error.InvalidOperation;
            }
            if (report) |out| out.name = if (@hasDecl(K, "nameFor")) K.nameFor(q) else K.name;
        },
    }
}

pub fn explain(comptime op: Operator, backend: Backend, q: *const api.Query(op)) Report {
    var report: Report = .{};
    select(op, backend, q, &report) catch return report;
    return report;
}

inline fn checkOutput(comptime op: Operator, dst: *const Layout, detail: *const Detail(op)) api.KernelError!void {
    const kind = comptime frontend.get(op).kind;
    if (kind == .matmul or kind == .reduction) {
        if (dst.dtype != detail.dtype or !std.mem.eql(isize, dst.dims(), detail.dims())) return error.InvalidOperation;
    }
}

pub inline fn execute(comptime op: Operator, inputs: api.Inputs(op, View), dst: View, detail: *const Detail(op)) api.KernelError!void {
    if (!dst.writable) return error.InvalidOperation;
    try checkOutput(op, dst.layout, detail);
    const K = comptime Kernel(op, .cpu).?;
    return K.run(&.{ .context = {}, .inputs = inputs, .detail = detail, .output = dst, .compute = {} });
}

/// Narrow opaque buffers to the output device only after a successful probe.
pub fn executeResident(comptime op: Operator, q: *const api.Query(op), inputs: api.Inputs(op, Buffer), dst: Buffer) api.KernelError!void {
    if (!dst.writable) return error.InvalidOperation;
    try checkOutput(op, q.dst, q.detail);
    for (inputs, 0..) |input, i| {
        if (q.weak == i) {
            if (input.location != .cpu or !directScalar(op, dst.location.backend(), q.dst.dtype, i)) return error.DeviceMismatch;
            try input.validate(q.inputs[i]);
        } else if (!input.location.eql(dst.location)) return error.DeviceMismatch;
    }
    switch (dst.location.backend()) {
        .cpu => return error.DeviceMismatch,
        inline else => |target| {
            const K = (comptime Kernel(op, target)) orelse return error.UnsupportedBackend;
            const V = DeviceView(target);
            var views: api.Inputs(op, V) = undefined;
            inline for (&views, q.inputs, inputs, 0..) |*v, layout, buffer, i| v.* = if (q.weak == i) .{ .layout = layout, .data = buffer } else try V.device(layout, buffer, false);
            const ctx = if (target == .cuda) try runtime.ExecutionContext.enter(dst.location.cuda) else {};
            defer if (target == .cuda) ctx.deinit();
            if (target == .cuda and !runtime.isCapturing()) {
                for (inputs) |input| try input.waitStream(ctx.stream);
                try dst.waitStream(ctx.stream);
            }
            try K.run(&.{
                .context = if (target == .cuda) &ctx else {},
                .weak = q.weak,
                .inputs = views,
                .detail = q.detail,
                .compute = q.compute,
                .output = try V.device(q.dst, dst, true),
            });
            if (target == .cuda and !runtime.isCapturing()) {
                for (inputs) |input| try input.recordStream(ctx.stream);
                try dst.recordStream(ctx.stream);
            }
        },
    }
}

test "coverage is per frontend operator and backend" {
    for (frontend.operators) |op| {
        try std.testing.expectEqual(Coverage.full, coverage(op, .cpu));
        try std.testing.expectEqual(Coverage.partial, coverage(op, .cuda));
        try std.testing.expectEqual(Coverage.partial, coverage(op, .metal));
    }
}

test "probe distinguishes unsupported layouts and dtypes" {
    const a = Layout.vector(.float32, 2).slice(1, 2, -1, null);
    const plan = try MatmulPlan.init(a, a, null);
    const dst = Layout.dense(.float32, &.{}, null);
    const gpu = explain(.matmul, .cuda, &api.Query(.matmul).init(.{ &a, &a }, &dst, &plan, .{ .dtype = .float32 }));
    try std.testing.expectEqualStrings("cuda.cublas.resident", gpu.name.?);
    try std.testing.expectEqual(null, gpu.rejection);
    const b = Layout.vector(.int64, 2);
    const mixed = explain(.matmul, .cuda, &api.Query(.matmul).init(.{ &a, &b }, &dst, &plan, .{ .dtype = .float32 }));
    try std.testing.expectEqual(null, mixed.name);
    try std.testing.expectEqual(api.RejectReason.dtype, mixed.rejection.?.reason);
    const strided = explain(.add, .metal, &api.Query(.add).init(.{ &a, &a }, &a, &.{ 0, 0 }, .{ .dtype = .float32 }));
    try std.testing.expectEqual(api.RejectReason.layout, strided.rejection.?.reason);
    const dense = Layout.vector(.float32, 2);
    const add = explain(.add, .metal, &api.Query(.add).init(.{ &a, &a }, &dense, &.{ 0, 0 }, .{ .dtype = .float32 }));
    try std.testing.expectEqualStrings("metal.compute.add", add.name.?);
}

test "resident accelerator matmul covers strided input and empty contraction" {
    const devices = @import("../core/device.zig");
    const is_macos = @import("builtin").os.tag == .macos;
    if (!is_macos and !cudaAvailable()) return error.SkipZigTest;
    const dev = devices.Device{ .location = if (is_macos) .{ .metal = 0 } else .{ .cuda = 0 } };
    const backend: Backend = if (is_macos) .metal else .cuda;
    const scope = dev.enter() catch return error.SkipZigTest;
    defer scope.exit();
    defer runtime.memory.emptyCache();
    defer clearIdleHandles();

    const input = [_]f32{ 1, 2, 3, 4, 5, 6 };
    const vector = [_]f32{ 0, 7, 8, 9 };
    const host = Layout.dense(.float32, &.{ 2, 3 }, null);
    const rhs = Layout.vector(.float32, 4);
    var values = [_]f32{ 0, 0 };
    const dst = Layout.vector(.float32, 2);
    const target = try devices.Buffer.host(.{ .layout = &dst, .data = std.mem.sliceAsBytes(&values).ptr, .writable = true });
    var lhs_store = try dev.allocate(host.nbytes());
    defer lhs_store.deinit(memory.allocator);
    var rhs_store = try dev.allocate(rhs.nbytes());
    defer rhs_store.deinit(memory.allocator);
    var output_store = try dev.allocate(dst.nbytes());
    defer output_store.deinit(memory.allocator);
    const lhs_buf = lhs_store.buffer().?;
    const rhs_buf = rhs_store.buffer().?;
    const dst_buf = output_store.buffer().?;
    try dev.copy(lhs_buf, &host, try devices.Buffer.host(.{ .layout = &host, .data = std.mem.sliceAsBytes(&input).ptr }), &host);
    try dev.copy(rhs_buf, &rhs, try devices.Buffer.host(.{ .layout = &rhs, .data = std.mem.sliceAsBytes(&vector).ptr }), &rhs);
    var a = host.slice(1, 2, -1, null);
    var b = rhs.slice(1, 3, 1, null);
    const plan = try MatmulPlan.init(a, b, null);
    const q = api.Query(.matmul).init(.{ &a, &b }, &dst, &plan, .{ .dtype = .float32 });
    try select(.matmul, backend, &q, null);
    const bad_dst = Layout.vector(.int32, 2);
    try std.testing.expectError(error.InvalidOperation, executeResident(.matmul, &api.Query(.matmul).init(.{ &a, &b }, &bad_dst, &plan, .{ .dtype = .float32 }), .{ lhs_buf, rhs_buf }, dst_buf));
    try executeResident(.matmul, &q, .{ lhs_buf, rhs_buf }, dst_buf);
    try dev.copy(target, &dst, dst_buf, &dst);
    try std.testing.expectEqualSlices(f32, &.{ 122, 50 }, &values);
    var wrong = lhs_buf;
    wrong.location = .cpu;
    try std.testing.expectError(error.DeviceMismatch, executeResident(.matmul, &q, .{ wrong, rhs_buf }, dst_buf));
    a.setContiguous(&.{ 2, 0 }, null);
    b.setContiguous(&.{0}, null);
    const empty = try MatmulPlan.init(a, b, null);
    const empty_query = api.Query(.matmul).init(.{ &a, &b }, &dst, &empty, .{ .dtype = .float32 });
    try select(.matmul, backend, &empty_query, null);
    try executeResident(.matmul, &empty_query, .{ lhs_buf, rhs_buf }, dst_buf);
    try dev.copy(target, &dst, dst_buf, &dst);
    try std.testing.expectEqualSlices(f32, &.{ 0, 0 }, &values);
}

test "CPU total reduction writes a zero-dimensional tensor with the planned dtype" {
    const input = [_]f32{ 16_777_216, 1 };
    const src = Layout.vector(.float32, input.len);
    const plan = try Detail(.sum).init(src, .sum, @splat(true), false, null);
    const dst = Layout.dense(plan.dtype, plan.dims(), null);
    try std.testing.expectEqual(0, dst.shape.rank);
    try std.testing.expectEqual(.float32, dst.dtype);
    var result = [_]f32{0};
    const a = View{ .layout = &src, .data = std.mem.sliceAsBytes(&input).ptr };
    const out = View{ .layout = &dst, .data = std.mem.sliceAsBytes(&result).ptr, .writable = true };
    try select(.sum, .cpu, &api.Query(.sum).init(.{&src}, &dst, &plan, .{ .dtype = .float64 }), null);
    try execute(.sum, .{a}, out, &plan);
    try std.testing.expectEqual(@as(f32, 16_777_216), result[0]);
}

test "unary kernels and fill use strided output spans" {
    const input = [_]i16{ -2, -3, -4 };
    const src = Layout.vector(.int16, 3);
    const dst = Layout.vector(.int16, 6).slice(5, 3, -2, null);
    var values: [6]i16 = @splat(0);
    const a = View{ .layout = &src, .data = std.mem.sliceAsBytes(&input).ptr };
    const out = View{ .layout = &dst, .data = std.mem.sliceAsBytes(&values).ptr, .writable = true };
    try execute(.abs, .{a}, out, &{});
    try std.testing.expectEqualSlices(i16, &.{ 0, 4, 0, 3, 0, 2 }, &values);
    const one = Layout.vector(.int16, 1);
    try execute(.fill, .{ out, a.withLayout(&one) }, out, &{});
    try std.testing.expectEqualSlices(i16, &.{ 0, -2, 0, -2, 0, -2 }, &values);
}
