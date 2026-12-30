//! Shared kernel contract. A query borrows only layout metadata. Data
//! pointers and device handles are handed to the selected implementation
//! only for the duration of a synchronous execution.
const std = @import("std");
const DeviceView = @import("../core/view.zig").View;
const MatmulPlan = @import("../ops/matmul.zig").Plan;
const ReductionPlan = @import("../ops/reduction.zig").Plan;
const Result = @import("../ops/reduction.zig").Result;
const allocator = @import("../allocator.zig").allocator;
const registry = @import("registry.zig");
const Layout = @import("../core/layout.zig").Layout;
pub const Operator = @import("primitive.zig").Operator;
pub const Backend = @import("primitive.zig").Backend;
pub const Coverage = enum { full, partial, missing };
pub const RejectReason = enum { dtype, layout, placement, precision, workspace, unsupported_isa };
pub const Needs = struct { shared_bytes: usize = 0 };
pub const Decision = union(enum) { accept: Needs, reject: RejectReason };
pub const KernelError = error{
    InvalidOperation,
    UnsupportedBackend,
    Overflow,
    EmptyReduction,
    DivisionByZero,
    IncompatibleShape,
    DeviceMismatch,
    CudaUnavailable,
    CudnnUnavailable,
    CutensorUnavailable,
    NppUnavailable,
    CudaFailure,
    MetalUnavailable,
    MetalFailure,
    OutOfMemory,
};

pub const Workspace = struct {
    shared: []align(64) u8 = &.{},

    pub fn init(needs: Needs) !Workspace {
        if (needs.shared_bytes == 0) return .{};
        return .{ .shared = try allocator.alignedAlloc(u8, .@"64", needs.shared_bytes) };
    }

    pub fn deinit(self: *Workspace) void {
        if (self.shared.len != 0) allocator.free(self.shared);
        self.* = undefined;
    }
};

pub fn Detail(comptime op: Operator) type {
    return switch (registry.get(op).kind) {
        .matmul => MatmulPlan,
        .reduction => ReductionPlan,
        else => void,
    };
}

pub fn Query(comptime op: Operator) type {
    return struct {
        pub const operator = op;
        a: *const Layout,
        b: ?*const Layout,
        dst: ?*const Layout,
        resident: bool,
        detail: *const Detail(op),
        workspace_limit: usize = std.math.maxInt(usize),

        pub inline fn init(a: *const Layout, b: ?*const Layout, dst: ?*const Layout, detail: *const Detail(op), resident: bool) @This() {
            return .{
                .a = a,
                .b = b,
                .dst = dst,
                .resident = resident,
                .detail = detail,
            };
        }
    };
}

// Only CPU reductions can use the unrounded wide-scalar result path.
pub fn Prepared(comptime op: Operator, comptime memory: Backend) type {
    const V = DeviceView(memory);
    const ReductionTarget = union(enum) { tensor: V, scalar: *Result };
    return struct {
        pub const operator = op;
        pub const target = memory;
        a: V,
        b: ?V,
        detail: *const Detail(op),
        output: if (memory == .cpu and registry.get(op).kind == .reduction) ReductionTarget else V,
    };
}
