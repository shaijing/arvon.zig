//! A closed, checked catalog of built-in implementations. Only the selected
//! (operator, backend) bucket is consulted for a call, without mutation,
//! callbacks through erased pointers or any runtime name lookup.
const std = @import("std");
const DeviceView = @import("../core/view.zig").View;
const MatmulPlan = @import("../ops/matmul.zig").Plan;
const Result = @import("../ops/reduction.zig").Result;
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
const catalog = cpu.entries ++ cuda.entries ++ metal.entries;

pub const cudaAvailable = cuda.available;
pub const clearIdleHandles = cuda.clearIdleHandles;
const Buffer = @import("../core/view.zig").Buffer;
pub const Detail = api.Detail;
pub const Coverage = api.Coverage;
pub const Rejection = struct { name: [:0]const u8, reason: api.RejectReason };
pub const Report = struct {
    name: ?[:0]const u8 = null,
    needs: api.Needs = .{},
    fallback: bool = false,
    rejected: [max_candidates]Rejection = undefined,
    count: usize = 0,
};

// A full implementation covers the group even if a specialized candidate
// runs first. Several partial kernels alone do not prove complete coverage.
fn combinedCoverage(comptime kernels: []const type) Coverage {
    if (kernels.len == 0) return .missing;
    var level: Coverage = .partial;
    inline for (kernels) |K| {
        switch (K.coverage) {
            .missing => @compileError("registered kernel cannot declare missing coverage: " ++ K.name),
            .partial => {},
            .full => level = .full,
        }
    }
    return level;
}

// Build the coverage matrix during the same pass that validates every bucket.
const CoverageRow = std.enums.EnumArray(Backend, Coverage);
const index = blk: {
    @setEvalBranchQuota(100_000);
    var rows: [frontend.operators.len]CoverageRow = undefined;
    var largest: usize = 0;
    for (frontend.operators, &rows) |op, *row| {
        row.* = CoverageRow.initUndefined();
        for (std.meta.tags(Backend)) |backend| {
            const kernels = collect(catalog, op, backend);
            const level = combinedCoverage(kernels);
            if (backend == .cpu and level != .full)
                @compileError("full kernel coverage required: " ++ @tagName(op) ++ "/cpu");
            row.set(backend, level);
            largest = @max(largest, kernels.len);
        }
    }
    break :blk .{ .rows = rows, .max_candidates = largest };
};

const coverage_table = index.rows;
const max_candidates = index.max_candidates;

comptime {
    _ = index;
}

pub fn coverage(op: Operator, backend: Backend) Coverage {
    return coverage_table[@backingInt(op)].get(backend);
}

pub fn supports(op: Operator, backend: Backend) bool {
    return coverage(op, backend) != .missing;
}

// The staged CUDA kernel consumes CPU views. All other candidates use
// the selected backend's native buffer type.
fn memoryOf(comptime K: type) Backend {
    return if (@hasDecl(K, "memory")) K.memory else K.backend;
}

// A backend fallback is an explicitly declared final implementation. It
// shares the typed kernel ABI and cannot restart selection or change the
// backend. Even a high priority fallback runs after all direct candidates.
fn isFallback(comptime K: type) bool {
    return @hasDecl(K, "fallback") and K.fallback;
}

fn precedes(comptime K: type, comptime previous: type) bool {
    if (isFallback(K) != isFallback(previous)) return !isFallback(K);
    return K.priority > previous.priority;
}

fn collect(comptime entries: anytype, comptime op: Operator, comptime backend: Backend) []const type {
    comptime {
        var sorted: [entries.len]type = undefined;
        var n: usize = 0;
        for (entries) |K| {
            if (K.op != op or K.backend != backend) continue;
            if (K.name.len == 0) @compileError("empty kernel name");
            if (@TypeOf(K.probe) != fn (*const api.Query(op)) api.Decision)
                @compileError("wrong probe signature: " ++ K.name);
            if (@TypeOf(K.run) != fn (*const api.Prepared(op, memoryOf(K)), *api.Workspace) api.KernelError!void)
                @compileError("wrong run signature: " ++ K.name);
            for (sorted[0..n]) |previous| {
                if (std.mem.eql(u8, K.name, previous.name)) @compileError("duplicate kernel: " ++ K.name);
                if (K.priority == previous.priority) @compileError("ambiguous priority: " ++ K.name);
            }
            var i = n;
            while (i > 0 and precedes(K, sorted[i - 1])) : (i -= 1) sorted[i] = sorted[i - 1];
            sorted[i] = K;
            n += 1;
        }
        const result = sorted[0..n].*;
        return &result;
    }
}

pub fn Bucket(comptime op: Operator, comptime backend: Backend) type {
    return CandidateSet(catalog, op, backend);
}

fn CandidateSet(comptime entries: anytype, comptime op: Operator, comptime backend: Backend) type {
    const kernels = comptime collect(entries, op, backend);
    return struct {
        pub const Choice = struct {
            pub const operator = op;
            pub const target = backend;
            index: usize,
            needs: api.Needs,
        };

        pub inline fn select(q: *const api.Query(op), report: ?*Report) ?Choice {
            if (report) |out| out.* = .{};
            inline for (kernels, 0..) |K, i| {
                const reason: api.RejectReason = switch (K.probe(q)) {
                    .accept => |needs| blk: {
                        if (needs.shared_bytes > q.workspace_limit) break :blk .workspace;
                        if (report) |out| {
                            out.name = K.name;
                            out.needs = needs;
                            out.fallback = isFallback(K);
                        }
                        return .{ .index = i, .needs = needs };
                    },
                    .reject => |reason| reason,
                };
                if (report) |out| {
                    out.rejected[out.count] = .{ .name = K.name, .reason = reason };
                    out.count += 1;
                }
            }
            return null;
        }

        // The only place that dispatches a numeric kernel. Once execution
        // starts, no alternate candidate may retry an operation.
        pub fn execute(choice: Choice, args: anytype) api.KernelError!void {
            var ws = try api.Workspace.init(choice.needs);
            defer ws.deinit();
            inline for (kernels, 0..) |K, i| {
                if (choice.index == i) {
                    if (comptime @TypeOf(args.*) != api.Prepared(op, memoryOf(K))) return error.DeviceMismatch;
                    return K.run(args, &ws);
                }
            }
            unreachable;
        }
    };
}

/// Retains only the typed candidate and its resource request. Query slices
/// can be released immediately, before allocating a contiguous result.
pub fn Selection(comptime op: Operator) type {
    return union(Backend) {
        cpu: Bucket(op, .cpu).Choice,
        cuda: Bucket(op, .cuda).Choice,
        metal: Bucket(op, .metal).Choice,
    };
}

/// Execution and diagnostics use exactly the same probe and workspace budget.
pub inline fn select(comptime op: Operator, backend: Backend, q: *const api.Query(op), report: ?*Report) api.KernelError!Selection(op) {
    if ((comptime frontend.get(op).arity() == 2) != (q.b != null)) return error.InvalidOperation;
    if (report) |out| out.* = .{};
    switch (backend) {
        inline else => |target| {
            if (comptime !supports(op, target)) return error.UnsupportedBackend;
            const choice = Bucket(op, target).select(q, report) orelse return error.InvalidOperation;
            return @unionInit(Selection(op), @tagName(target), choice);
        },
    }
}

pub fn explain(comptime op: Operator, backend: Backend, q: *const api.Query(op)) Report {
    var report: Report = .{};
    _ = select(op, backend, q, &report) catch return report;
    return report;
}

inline fn checkOutput(comptime op: Operator, dst: *const Layout, detail: *const Detail(op)) api.KernelError!void {
    const kind = comptime frontend.get(op).kind;
    if (kind == .matmul or kind == .reduction) {
        if (dst.dtype != detail.dtype or !std.mem.eql(isize, dst.dims(), detail.dims())) return error.InvalidOperation;
    }
}

pub inline fn execute(comptime op: Operator, selection: Selection(op), a: View, b: ?View, dst: View, detail: *const Detail(op)) api.KernelError!void {
    const kind = comptime frontend.get(op).kind;
    if (!dst.writable) return error.InvalidOperation;
    try checkOutput(op, dst.layout, detail);
    const args = api.Prepared(op, .cpu){ .a = a, .b = b, .detail = detail, .output = if (kind == .reduction) .{ .tensor = dst } else dst };
    switch (selection) {
        inline else => |choice, target| {
            if (comptime !supports(op, target)) return error.UnsupportedBackend;
            return Bucket(op, target).execute(choice, &args);
        },
    }
}

/// Narrow opaque buffers to the selected device only after a successful probe.
pub fn executeResident(comptime op: Operator, selection: Selection(op), q: *const api.Query(op), a: Buffer, b: ?Buffer, dst: Buffer) api.KernelError!void {
    if (!q.resident or !dst.writable or q.dst == null) return error.InvalidOperation;
    try checkOutput(op, q.dst.?, q.detail);
    if (!a.location.eql(dst.location)) return error.DeviceMismatch;
    if ((q.b != null) != (b != null)) return error.DeviceMismatch;
    if (b) |rhs| if (!rhs.location.eql(dst.location)) return error.DeviceMismatch;
    switch (selection) {
        .cpu => return error.DeviceMismatch,
        inline else => |choice, target| {
            if (comptime !supports(op, target)) return error.UnsupportedBackend;
            const V = DeviceView(target);
            const args = api.Prepared(op, target){
                .a = try V.device(q.a, a, false),
                .b = if (b) |rhs| try V.device(q.b.?, rhs, false) else null,
                .detail = q.detail,
                .output = if (comptime frontend.get(op).kind == .reduction) .{ .tensor = try V.device(q.dst.?, dst, true) } else try V.device(q.dst.?, dst, true),
            };
            return Bucket(op, target).execute(choice, &args);
        },
    }
}

pub fn run(comptime op: Operator, backend: Backend, a: View, b: ?View, dst: View, detail: *const Detail(op)) api.KernelError!void {
    const q = api.Query(op).init(a.layout, if (b) |v| v.layout else null, dst.layout, detail, false);
    const choice = try select(op, backend, &q, null);
    try execute(op, choice, a, b, dst, detail);
}

// Scalar reductions preserve the wide accumulator of the public Python
// API while still selecting the same registered reduction implementation.
pub fn scalar(comptime op: Operator, backend: Backend, a: anytype, detail: *const Detail(op)) api.KernelError!Result {
    const location = @TypeOf(a).target;
    if (detail.outer.shape.rank != 0 or detail.inner.len() != a.len()) return error.InvalidOperation;
    const q = api.Query(op).init(a.layout, null, null, detail, location != .cpu);
    const choice = try select(op, backend, &q, null);
    var value: Result = undefined;
    const args = api.Prepared(op, location){ .a = a, .b = null, .detail = detail, .output = .{ .scalar = &value } };
    switch (choice) {
        inline else => |selected, target| try Bucket(op, target).execute(selected, &args),
    }
    return value;
}

test "coverage combines candidates independently of priority" {
    const Partial = struct {
        pub const coverage = Coverage.partial;
    };
    const Full = struct {
        pub const coverage = Coverage.full;
    };
    try std.testing.expectEqual(Coverage.missing, combinedCoverage(&.{}));
    try std.testing.expectEqual(Coverage.partial, combinedCoverage(&.{ Partial, Partial }));
    try std.testing.expectEqual(Coverage.full, combinedCoverage(&.{ Partial, Full }));
    try std.testing.expectEqual(Coverage.full, combinedCoverage(&.{ Full, Partial }));
}

test "coverage is per frontend operator and backend" {
    for (frontend.operators) |op| {
        try std.testing.expectEqual(Coverage.full, coverage(op, .cpu));
        const expected: Coverage = if (op == .matmul) .partial else .missing;
        try std.testing.expectEqual(Coverage.partial, coverage(op, .cuda));
        try std.testing.expectEqual(expected, coverage(op, .metal));
    }
    try std.testing.expect(Bucket(.matmul, .cpu).Choice != Bucket(.matmul, .cuda).Choice);
    try std.testing.expect(Bucket(.add, .cpu).Choice != Bucket(.sub, .cpu).Choice);
}

test "selection is metadata-only, residence-aware and explains rejected candidates" {
    const a = Layout.vector(.float32, 2).slice(1, 2, -1, null);
    const plan = try MatmulPlan.init(a, a, null);
    const dst = Layout.dense(.float32, &.{}, null);
    const host = explain(.matmul, .cuda, &api.Query(.matmul).init(&a, &a, &dst, &plan, false));
    try std.testing.expectEqualStrings("cuda.cublas.staged", host.name.?);
    try std.testing.expect(host.fallback);
    try std.testing.expectEqual(api.RejectReason.placement, host.rejected[0].reason);
    try std.testing.expectEqual(8, host.needs.shared_bytes);
    const gpu = explain(.matmul, .cuda, &api.Query(.matmul).init(&a, &a, &dst, &plan, true));
    try std.testing.expectEqualStrings("cuda.cublas.resident", gpu.name.?);
    try std.testing.expect(!gpu.fallback);
    try std.testing.expectEqual(0, gpu.needs.shared_bytes);
    const b = Layout.vector(.int64, 2);
    const mixed = explain(.matmul, .cuda, &api.Query(.matmul).init(&a, &b, &dst, &plan, true));
    try std.testing.expectEqual(null, mixed.name);
    try std.testing.expectEqual(api.RejectReason.dtype, mixed.rejected[0].reason);
}

test "a rejected probe can fall back, a kernel error is final" {
    const Preferred = struct {
        pub const op = Operator.add;
        pub const backend = Backend.cpu;
        pub const name = "fast";
        pub const priority = 100;

        pub fn probe(_: *const api.Query(op)) api.Decision {
            return .{ .accept = .{ .shared_bytes = 64 } };
        }

        pub fn run(args: *const api.Prepared(op, backend), ws: *api.Workspace) api.KernelError!void {
            std.debug.assert(ws.shared.len == 64);
            args.output.mutableBytesAt(0)[0] = 42;
            return error.InvalidOperation;
        }
    };
    const Fallback = struct {
        pub const op = Operator.add;
        pub const backend = Backend.cpu;
        pub const name = "generic";
        pub const fallback = true;
        pub const priority = 200;

        pub fn probe(_: *const api.Query(op)) api.Decision {
            return .{ .accept = .{} };
        }

        pub fn run(args: *const api.Prepared(op, backend), _: *api.Workspace) api.KernelError!void {
            args.output.mutableBytesAt(0)[0] = 7;
        }
    };
    const B = CandidateSet(.{ Fallback, Preferred }, .add, .cpu);
    var data = [_]u8{0};
    const layout = Layout.vector(.uint8, 1);
    const v = View{ .layout = &layout, .data = &data, .writable = true };
    const detail = {};
    const args = api.Prepared(.add, .cpu){ .a = v, .b = v, .output = v, .detail = &detail };
    var q = api.Query(.add).init(&layout, &layout, &layout, &detail, false);
    var report: Report = .{};
    const choice = B.select(&q, &report).?;
    try std.testing.expectEqualStrings("fast", report.name.?);
    try std.testing.expectError(error.InvalidOperation, B.execute(choice, &args));
    try std.testing.expectEqual(42, data[0]);
    q.workspace_limit = 32;
    const fallback = B.select(&q, &report).?;
    try std.testing.expectEqualStrings("generic", report.name.?);
    try std.testing.expectEqual(api.RejectReason.workspace, report.rejected[0].reason);
    try B.execute(fallback, &args);
    try std.testing.expectEqual(7, data[0]);
}

test "resident accelerator matmul covers strided input and empty contraction" {
    const devices = @import("../core/device.zig");
    const is_macos = @import("builtin").os.tag == .macos;
    if (!is_macos and !cudaAvailable()) return error.SkipZigTest;
    const dev = devices.Device{ .location = if (is_macos) .{ .metal = 0 } else .{ .cuda = 0 } };
    const backend: Backend = if (is_macos) .metal else .cuda;
    const scope = dev.enter() catch return error.SkipZigTest;
    defer scope.exit();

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
    const q = api.Query(.matmul).init(&a, &b, &dst, &plan, true);
    const selected = try select(.matmul, backend, &q, null);
    const bad_dst = Layout.vector(.int32, 2);
    try std.testing.expectError(error.InvalidOperation, executeResident(.matmul, selected, &api.Query(.matmul).init(&a, &b, &bad_dst, &plan, true), lhs_buf, rhs_buf, dst_buf));
    try executeResident(.matmul, selected, &q, lhs_buf, rhs_buf, dst_buf);
    try dev.copy(target, &dst, dst_buf, &dst);
    try std.testing.expectEqualSlices(f32, &.{ 122, 50 }, &values);
    var wrong = lhs_buf;
    wrong.location = .cpu;
    try std.testing.expectError(error.DeviceMismatch, executeResident(.matmul, selected, &q, wrong, rhs_buf, dst_buf));
    a.setContiguous(&.{ 2, 0 }, null);
    b.setContiguous(&.{0}, null);
    const empty = try MatmulPlan.init(a, b, null);
    const empty_query = api.Query(.matmul).init(&a, &b, &dst, &empty, true);
    try executeResident(.matmul, try select(.matmul, backend, &empty_query, null), &empty_query, lhs_buf, rhs_buf, dst_buf);
    try dev.copy(target, &dst, dst_buf, &dst);
    try std.testing.expectEqualSlices(f32, &.{ 0, 0 }, &values);
}

test "unsupported accelerator calls never choose CPU or touch the destination" {
    const data = [_]i64{ 2, 3 };
    const layout = Layout.vector(.int64, 2);
    const a = View{ .layout = &layout, .data = std.mem.sliceAsBytes(&data).ptr };
    var value = [_]i64{42};
    const out = Layout.dense(.int64, &.{}, null);
    const dst = View{ .layout = &out, .data = std.mem.sliceAsBytes(&value).ptr, .writable = true };
    const detail = try MatmulPlan.init(layout, layout, null);
    for ([_]Backend{ .cuda, .metal }) |target| {
        const absent = explain(.add, target, &api.Query(.add).init(&layout, &layout, &out, &{}, false));
        try std.testing.expectEqual(null, absent.name);
        if (target == .cuda) {
            try std.testing.expectEqual(api.RejectReason.dtype, absent.rejected[1].reason);
            try std.testing.expectError(error.InvalidOperation, run(.add, target, a, a, dst, &{}));
        } else {
            try std.testing.expectEqual(0, absent.count);
            try std.testing.expectError(error.UnsupportedBackend, run(.add, target, a, a, dst, &{}));
        }
        const unsupported = explain(.matmul, target, &api.Query(.matmul).init(&layout, &layout, &out, &detail, true));
        try std.testing.expectEqual(null, unsupported.name);
        try std.testing.expectEqual(api.RejectReason.dtype, unsupported.rejected[0].reason);
        try std.testing.expectError(error.InvalidOperation, run(.matmul, target, a, a, dst, &detail));
        try std.testing.expectEqual(42, value[0]);
    }
}
