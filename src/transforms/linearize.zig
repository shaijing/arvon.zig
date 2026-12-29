//! Local derivatives for eager graphs. The same Jacobian entries are used
//! for forward propagation, transposition and the linear part of Taylor jets.
//! Node storage and topological traversal are owned by dispatch/autograd.zig.
const std = @import("std");
const View = @import("../core/view.zig").View(.cpu);
const Shape = @import("../core/shape.zig").Shape;
const alloc = @import("../allocator.zig").allocator;
const axes_count = Shape.max_rank;
const Operator = @import("../dispatch/primitive.zig").Operator;
const registry = @import("../dispatch/registry.zig");
const batch = @import("batch.zig");
const project = batch.project;
const jet = @import("jet.zig");
const transpose = @import("transpose.zig");

fn snapshot(view: View) ![]f64 {
    const values = try alloc.alloc(f64, view.len());
    for (values, 0..) |*v, i| v.* = view.readAs(f64, i) catch unreachable;
    return values;
}

pub fn save(node: anytype, op: Operator, a: View, b: ?View, result: View, axes: [axes_count]bool) !void {
    switch (op) {
        .add, .sub, .mul, .div, .matmul => {
            const rhs = b orelse return error.InvalidGradient;
            node.inputs[0] = try alloc.dupe(isize, a.dims());
            node.inputs[1] = try alloc.dupe(isize, rhs.dims());
            if (op == .mul or op == .div or op == .matmul) {
                if (node.parents[1] != null) node.saved[0] = try snapshot(a);
                if (node.parents[0] != null or op == .div) node.saved[1] = try snapshot(rhs);
            }
        },
        .neg, .abs, .sqrt, .exp, .log => {
            if (node.size != a.len()) return error.InvalidGradient;
            node.saved[0] = try alloc.alloc(f64, node.size);
            for (node.saved[0], 0..) |*slope, i| {
                const x = a.readAs(f64, i) catch unreachable;
                slope.* = switch (op) {
                    .neg => -1,
                    .abs => if (x < 0) -1 else if (x > 0) 1 else 0,
                    .sqrt => 0.5 / (result.readAs(f64, i) catch unreachable),
                    .exp => result.readAs(f64, i) catch unreachable,
                    .log => 1 / x,
                    else => unreachable,
                };
            }
        },
        .sum, .mean, .squares, .min, .max => try saveReduction(node, a, result, axes),
        .copy => if (a.len() != node.size) return error.InvalidGradient,
        else => return error.UnsupportedGradient,
    }
}

fn saveReduction(self: anytype, input: View, result: View, axes: [axes_count]bool) !void {
    const op = self.op.?;
    // Describe inverse broadcasting with singleton axes. A sum or mean
    // needs no per-element derivative array, even for a large input.
    const collapsed = try alloc.dupe(isize, input.dims());
    self.inputs[0] = collapsed;
    for (collapsed, 0..) |*d, i| {
        if (axes[i]) d.* = 1;
    }
    if ((Shape.count(collapsed, 1) orelse return error.InvalidGradient) != self.size)
        return error.InvalidGradient;
    if (op == .sum) return;
    if (op == .mean) {
        if (input.len() != 0)
            self.scale = @as(f64, @floatFromInt(self.size)) / @as(f64, @floatFromInt(input.len()));
        return;
    }
    self.saved[0] = try alloc.alloc(f64, input.len());
    if (op == .squares) {
        for (self.saved[0], 0..) |*slope, i| slope.* = 2 * (input.readAs(f64, i) catch unreachable);
        return;
    }
    // Split the gradient evenly among equal extrema.
    const ties = try alloc.alloc(usize, self.size);
    defer alloc.free(ties);
    @memset(ties, 0);
    for (self.saved[0], 0..) |*slope, i| {
        const idx = project(i, input.dims(), collapsed);
        const x = input.readAs(f64, i) catch unreachable;
        const y = result.readAs(f64, idx) catch unreachable;
        const selected = x == y or (std.math.isNan(x) and std.math.isNan(y));
        slope.* = if (selected) 1 else 0;
        if (selected) ties[idx] += 1;
    }
    for (self.saved[0], 0..) |*slope, i| {
        if (slope.* != 0) slope.* /= @floatFromInt(ties[project(i, input.dims(), collapsed)]);
    }
}

// The same local Jacobian entry pushes a tangent or pulls a cotangent.
// k is a zero-based index into the positive-order Taylor coefficients.
fn edge(self: anytype, comptime reverse: bool, k: usize, dst: usize, arg: usize, src: usize, slope: f64) void {
    const parent = self.parents[arg] orelse return;
    if (reverse) {
        transpose.accumulate(parent, src, self.work.?[dst], slope);
    } else if (parent.active) {
        jet.push(self, parent, k, dst, src, slope);
    }
}

fn product(self: anytype, comptime reverse: bool, k: usize, dst: usize, x: usize, y: usize) void {
    if (self.parents[0] != null) edge(self, reverse, k, dst, 0, x, self.saved[1][y]);
    if (self.parents[1] != null) edge(self, reverse, k, dst, 1, y, self.saved[0][x]);
    if (!reverse and k > 0 and self.depends(0) and self.depends(1)) {
        jet.product(self, k, dst, self.parents[0].?, x, self.parents[1].?, y);
    }
}

pub fn apply(self: anytype, comptime reverse: bool, k: usize) void {
    const op = self.op orelse return;
    const primitive = registry.get(op);
    const rule = primitive.rule;
    switch (primitive.kind) {
        .matmul => contract(self, reverse, k),
        .mutation => for (0..self.size) |i| edge(self, reverse, k, i, 0, if (self.indices.len > 0) self.indices[i] else i, 1),
        .unary => for (self.saved[0], 0..) |slope, i| {
            edge(self, reverse, k, i, 0, i, slope);
            if (!reverse and k > 0 and rule == .analytic) {
                jet.analytic(self, op, k, i, slope);
            }
        },
        .reduction => {
            const input = self.parents[0] orelse return;
            for (0..input.size) |i| {
                const dst = if (self.size == 1) 0 else project(i, input.shape, self.inputs[0]);
                const slope = if (self.saved[0].len == 0) self.scale else self.saved[0][i];
                edge(self, reverse, k, dst, 0, i, slope);
                if (!reverse and rule == .square) {
                    jet.product(self, k, dst, input, i, input, i);
                }
            }
        },
        .binary => for (0..self.size) |i| {
            const x = project(i, self.shape, self.inputs[0]);
            const y = project(i, self.shape, self.inputs[1]);
            switch (rule) {
                .bilinear => product(self, reverse, k, i, x, y),
                .linear => {
                    edge(self, reverse, k, i, 0, x, 1);
                    edge(self, reverse, k, i, 1, y, if (op == .sub) -1 else 1);
                },
                .quotient => {
                    const den = self.saved[1][y];
                    edge(self, reverse, k, i, 0, x, 1 / den);
                    if (self.parents[1] != null) edge(self, reverse, k, i, 1, y, -self.saved[0][x] / den / den);
                    if (!reverse and self.depends(1)) {
                        jet.quotient(self, k, i, y, den);
                    }
                },
                else => unreachable,
            }
        },
    }
}

fn contract(self: anytype, comptime reverse: bool, degree: usize) void {
    if (self.size == 0) return;
    const plan = batch.Contraction.init(self.inputs[0], self.inputs[1], self.shape);
    const rows = plan.rows;
    const cols = plan.cols;
    const inner = plan.inner;
    for (0..self.size / rows / cols) |index| {
        const ax, const by = plan.origins(index);
        for (0..rows) |i| {
            for (0..cols) |j| {
                const dst = (index * rows + i) * cols + j;
                for (0..inner) |k| {
                    const x = ax + i * inner + k;
                    const y = by + k * cols + j;
                    product(self, reverse, degree, dst, x, y);
                }
            }
        }
    }
}
