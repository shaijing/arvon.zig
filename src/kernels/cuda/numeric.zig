//! Additional CUDA types implemented with NVIDIA library primitives. Integer
//! arithmetic widens exactly and checks the output range before any writeback.
const std = @import("std");
const cuda = @import("../../runtime/cuda.zig");
const Layout = @import("../../core/layout.zig").Layout;
const DType = @import("../../dtype.zig").DType;
const api = @import("../../dispatch/kernel_api.zig");
const frontend = @import("../../dispatch/registry.zig");
const pointwise = @import("pointwise.zig");
const check = pointwise.check;
const Error = api.KernelError;
const Ptr = [*]u8;
const Npp = cuda.bindings.Npps;
const Context = cuda.bindings.NppContext;
const Args = api.Prepared;
const Operator = api.Operator;

pub fn supports(comptime op: Operator, q: *const api.Query(op)) bool {
    const d = q.inputs[0].dtype;
    for (q.inputs) |v| if (v.dtype != d) return false;
    if (d.isComplex()) {
        if (q.dst.dtype != d or q.inputs[0].len() > std.math.maxInt(c_int) / 2) return false;
        return switch (op) {
            .add, .sub, .mul, .neg, .sum, .mean, .squares => true,
            else => false,
        };
    }
    // Every successful elementwise result fits the source integer type.
    // For reductions, even the largest absolute partial sum must fit 53 bits.
    const bound: u64 = switch (d) {
        .int8 => 128,
        .uint8 => 255,
        .int16 => 32768,
        .int32 => 2147483648,
        else => return false,
    };
    return switch (op) {
        .neg, .abs, .add, .sub, .mul, .min, .max => q.dst.dtype == d,
        .sum, .mean, .squares => q.detail.inner.len() <= (@as(u64, 1) << 53) / (if (op == .squares) bound * bound else bound),
        else => false,
    };
}

pub fn nppBinary(npp: *const Npp, ctx: Context, op: Operator, d: DType, n: usize, a: Ptr, b: Ptr, out: Ptr) Error!void {
    // Both subtraction and division take their right argument first.
    const f = switch (op) {
        .div, .floor_div => if (d == .float64) npp.nppsDiv_64f_Ctx else npp.nppsDiv_32f_Ctx,
        .add => if (d == .complex64) npp.nppsAdd_32fc_Ctx else npp.nppsAdd_64fc_Ctx,
        .sub => if (d == .complex64) npp.nppsSub_32fc_Ctx else npp.nppsSub_64fc_Ctx,
        .mul, .squares => if (d == .complex64) npp.nppsMul_32fc_Ctx else npp.nppsMul_64fc_Ctx,
        else => return error.InvalidOperation,
    } orelse return error.NppUnavailable;
    try check(f(b, a, out, n, ctx));
}

fn complex(comptime op: Operator, s: anytype, args: *const Args(op, .cuda), layout: *const Layout, out: Ptr) Error!void {
    const d = layout.dtype;
    const n = layout.len();
    const a = try s.input(args.inputs[0], layout, d);
    const npp = cuda.bindings.get(.npps) catch return error.NppUnavailable;
    const ctx = try pointwise.context(s.scope);
    const component: DType = if (d == .complex64) .float32 else .float64;
    switch (op) {
        .neg => return pointwise.unary(s.scope, &s.cutensor, .neg, component, n * 2, a, out),
        .sum, .mean, .squares => {
            const dnn = try s.handle();
            const wide = if (component == .float64) a else blk: {
                const bytes = try s.alloc(.complex128, n);
                try dnn.convert(a, component, bytes, .float64, n * 2);
                break :blk bytes;
            };
            const values = if (op == .squares) blk: {
                const squared = try s.alloc(.complex128, n);
                try nppBinary(npp, ctx, op, .complex128, n, wide, wide, squared);
                break :blk squared;
            } else wide;
            const rows = args.detail.outer.len();
            const result = if (component == .float64) out else try s.alloc(.complex128, rows);
            try dnn.reduceComponents(if (op == .mean) .mean else .sum, .float64, rows, args.detail.inner.len(), 2, values, result, true);
            if (component != .float64) try dnn.convert(result, .float64, out, component, rows * 2);
        },
        else => return error.InvalidOperation,
    }
}

pub fn widen(s: anytype, raw: Ptr, layout: *const Layout, dtype: DType) Error!Ptr {
    const npp = cuda.bindings.get(.npps) catch return error.NppUnavailable;
    const ctx = try pointwise.context(s.scope);
    const n = layout.len();
    const natural: DType = if (layout.dtype == .int32) .float64 else .float32;
    const first = try s.alloc(natural, n);
    const transform = switch (layout.dtype) {
        .int8 => npp.nppsConvert_8s32f_Ctx,
        .uint8 => npp.nppsConvert_8u32f_Ctx,
        .int16 => npp.nppsConvert_16s32f_Ctx,
        .int32 => npp.nppsConvert_32s64f_Ctx,
        else => unreachable,
    } orelse return error.NppUnavailable;
    try check(transform(raw, first, n, ctx));
    if (dtype == natural) return first;
    const wide = try s.alloc(dtype, n);
    try (try s.handle()).convert(first, natural, wide, dtype, n);
    return wide;
}

fn validate(s: anytype, dtype: DType, values: Ptr, n: usize, target: DType) Error!void {
    const dnn = try s.handle();
    const bounds = try s.alloc(dtype, 2);
    try dnn.reduce(.min, dtype, 1, n, values, bounds, true);
    try dnn.reduce(.max, dtype, 1, n, values, bounds + dtype.width(), true);
    inline for (.{ f32, f64 }) |F| {
        if (@sizeOf(F) == dtype.width()) {
            var host: [2]F = undefined;
            try s.scope.copyBytes(&host, bounds, @sizeOf(@TypeOf(host)), .download);
            switch (target) {
                inline .int8, .uint8, .int16, .int32 => |d| {
                    const cast = @import("../../dtype.zig").cast;
                    _ = try cast(d.Type(), host[0]);
                    _ = try cast(d.Type(), host[1]);
                },
                else => unreachable,
            }
        }
    }
}

pub fn run(comptime op: Operator, s: anytype, args: *const Args(op, .cuda), layout: *const Layout, out: Ptr) Error!void {
    const n = layout.len();
    const dst = args.output;
    if (n == 0) return (try s.scope.currentStream()).zeroAsync(out, dst.nbytes());
    if (layout.dtype.isComplex()) return complex(op, s, args, layout, out);
    const d: DType = if (layout.dtype == .int32 or op == .sum or op == .squares or op == .mean) .float64 else .float32;
    const x = try s.input(args.inputs[0], layout, d);
    const result = if (op == .mean) out else try s.alloc(d, dst.len());
    switch (op) {
        .neg => try pointwise.unary(s.scope, &s.cutensor, .neg, d, n, x, result),
        .abs => try pointwise.absolute(s.scope, d, n, x, result),
        .min, .max, .sum, .squares, .mean => {
            const dnn = try s.handle();
            const values = if (op == .squares) blk: {
                const sq = try s.alloc(d, n);
                try dnn.binary(.mul, d, n, x, x, sq, null);
                break :blk sq;
            } else x;
            const reduce = if (op == .squares) .sum else @field(@import("cudnn.zig").Reduction, @tagName(op));
            try dnn.reduce(reduce, d, dst.len(), args.detail.inner.len(), values, result, true);
            if (op == .mean) return;
        },
        else => return error.InvalidOperation,
    }
    return writeInteger(s, d, result, dst.len(), dst.layout.dtype, out, frontend.get(op).kind != .reduction);
}

pub fn writeInteger(s: anytype, d: DType, result: Ptr, n: usize, target: DType, out: Ptr, checked: bool) Error!void {
    if (checked) try validate(s, d, result, n, target);
    const npp = cuda.bindings.get(.npps) catch return error.NppUnavailable;
    const ctx = try pointwise.context(s.scope);
    const narrow = switch (target) {
        .int8 => npp.nppsConvert_32f8s_Sfs_Ctx,
        .uint8 => npp.nppsConvert_32f8u_Sfs_Ctx,
        .int16 => npp.nppsConvert_32f16s_Sfs_Ctx,
        .int32 => npp.nppsConvert_64f32s_Sfs_Ctx,
        .int64, .uint64 => npp.nppsConvert_64f64s_Sfs_Ctx,
        else => unreachable,
    } orelse return error.NppUnavailable;
    try check(narrow(result, out, n, 0, 0, ctx));
}
