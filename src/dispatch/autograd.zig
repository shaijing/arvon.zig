//! Reverse-mode graph for real tensors. Nodes own their derivative data;
//! no borrowed tensor pointers survive the forward call.
const std = @import("std");
const core = @import("../root.zig");
const View = core.TensorView;
const registry = @import("registry.zig");
const Operator = @import("operator.zig").Operator;
const alloc = core.memory.allocator;
const axes_count = View.max_rank;

fn snapshot(view: View) ![]f64 {
    const values = try alloc.alloc(f64, view.len());
    for (values, 0..) |*v, i| v.* = view.readAs(f64, i) catch unreachable;
    return values;
}

// Map an output coordinate to a row-major input index, dropping padded and
// expanded dimensions. The same mapping applies to the batch axes of matmul.
fn project(linear: usize, output: []const isize, input: []const isize) usize {
    if (std.mem.eql(isize, output, input)) return linear;
    var rest = linear;
    var result: usize = 0;
    var stride: usize = 1;
    for (0..input.len) |k| {
        const n: usize = @intCast(output[output.len - 1 - k]);
        const d: usize = @intCast(input[input.len - 1 - k]);
        if (d != 1) result += (rest % n) * stride;
        stride *= d;
        rest /= n;
    }
    return result;
}

pub const Node = struct {
    refs: usize = 1,
    op: ?Operator = null,
    parents: [2]?*Node = .{ null, null },
    shape: []isize,
    size: usize,
    grad: ?[]f64 = null,

    // Binary ops save input geometry and only values needed by their VJP.
    // Unary ops and reductions save local slopes in saved[0].
    inputs: [2][]isize = .{ &.{}, &.{} },
    saved: [2][]f64 = .{ &.{}, &.{} },
    indices: []usize = &.{},
    scale: f64 = 1,

    // Temporary traversal state, serialized by the binding. The intrusive
    // next link also lets release walk long chains without recursion.
    next: ?*Node = null,
    pending: usize = 0,
    active: bool = false,
    work: ?[]f64 = null,

    pub fn leaf(view: View) !*Node {
        if (!view.dtype.isFloat()) return error.UnsupportedGradient;
        const node = try alloc.create(Node);
        errdefer alloc.destroy(node);
        node.* = .{ .shape = try alloc.dupe(isize, view.dims()), .size = view.len() };
        return node;
    }

    pub fn retain(self: *Node) *Node {
        self.refs += 1;
        return self;
    }

    pub fn release(self: *Node) void {
        self.refs -= 1;
        if (self.refs != 0) return;
        var head: ?*Node = self;
        while (head) |n| {
            head = n.next;
            for (n.parents) |maybe| {
                const parent = maybe orelse continue;
                parent.refs -= 1;
                if (parent.refs == 0) {
                    parent.next = head;
                    head = parent;
                }
            }
            for (n.inputs) |shape| alloc.free(shape);
            for (n.saved) |data| alloc.free(data);
            alloc.free(n.indices);
            alloc.free(n.shape);
            if (n.grad) |g| alloc.free(g);
            alloc.destroy(n);
        }
    }

    pub fn zeroGrad(self: *Node) void {
        if (self.grad) |g| @memset(g, 0);
    }

    pub fn record(op: Operator, a: View, b: ?View, result: View, parents: [2]?*Node, axes: [axes_count]bool, keep: bool) !*Node {
        // Keeping singleton reduction axes does not change the flat order.
        _ = keep;
        if (registry.get(op).rule == .unsupported) return error.UnsupportedGradient;
        if (a.dtype.isComplex() or (b != null and b.?.dtype.isComplex())) return error.UnsupportedGradient;
        const node = try leaf(result);
        errdefer node.release();
        node.op = op;
        for (parents, 0..) |maybe, i| {
            if (maybe) |parent| {
                const input = if (i == 0) a else b orelse return error.InvalidGradient;
                if (!std.mem.eql(isize, parent.shape, input.dims())) return error.InvalidGradient;
                node.parents[i] = parent.retain();
            }
        }
        switch (op) {
            .add, .sub, .mul, .div, .matmul => {
                const rhs = b orelse return error.InvalidGradient;
                node.inputs[0] = try alloc.dupe(isize, a.dims());
                node.inputs[1] = try alloc.dupe(isize, rhs.dims());
                if (op == .mul or op == .div or op == .matmul) {
                    if (parents[1] != null) node.saved[0] = try snapshot(a);
                    if (parents[0] != null or op == .div) node.saved[1] = try snapshot(rhs);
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
            .sum, .mean, .squares, .min, .max => try node.saveReduction(a, result, axes),
            .copy => if (a.len() != node.size) return error.InvalidGradient,
            else => return error.UnsupportedGradient,
        }
        return node;
    }

    fn saveReduction(self: *Node, input: View, result: View, axes: [axes_count]bool) !void {
        const op = self.op.?;
        // Describe inverse broadcasting with singleton axes. A sum or mean
        // needs no per-element derivative array, even for a large input.
        const collapsed = try alloc.dupe(isize, input.dims());
        self.inputs[0] = collapsed;
        for (collapsed, 0..) |*d, i| {
            if (axes[i]) d.* = 1;
        }
        if ((View.count(collapsed, 1) orelse return error.InvalidGradient) != self.size)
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

    // A slice of a broadcast tensor can select only some of several
    // elements sharing the same address. Use virtual dense coordinates,
    // with the original indexing operation applied by the binding.
    pub fn reindex(parent: *Node, dst: View, logical: View) !*Node {
        if (!std.mem.eql(isize, dst.dims(), logical.dims())) return error.InvalidGradient;
        const node = try leaf(dst);
        errdefer node.release();
        node.parents[0] = parent.retain();
        node.op = .copy;
        node.indices = try alloc.alloc(usize, dst.len());
        const width = logical.dtype.width();
        for (node.indices, 0..) |*index, i| {
            const pos = std.math.cast(usize, logical.position(i)) orelse return error.InvalidGradient;
            if (pos % width != 0 or pos / width >= parent.size) return error.InvalidGradient;
            index.* = pos / width;
        }
        return node;
    }

    // The same local Jacobian entry pushes a tangent or pulls a cotangent.
    // k is a zero-based index into the positive-order Taylor coefficients.
    fn edge(self: *Node, comptime reverse: bool, k: usize, dst: usize, arg: usize, src: usize, slope: f64) void {
        const parent = self.parents[arg] orelse return;
        if (reverse) {
            parent.work.?[src] += self.work.?[dst] * slope;
        } else if (parent.active) {
            self.work.?[k * self.size + dst] += parent.work.?[k * parent.size + src] * slope;
        }
    }

    fn product(self: *Node, comptime reverse: bool, k: usize, dst: usize, x: usize, y: usize) void {
        if (self.parents[0] != null) self.edge(reverse, k, dst, 0, x, self.saved[1][y]);
        if (self.parents[1] != null) self.edge(reverse, k, dst, 1, y, self.saved[0][x]);
        if (!reverse and k > 0 and self.depends(0) and self.depends(1)) {
            for (0..k) |j| self.work.?[k * self.size + dst] += self.parents[0].?.term(j, x) * self.parents[1].?.term(k - 1 - j, y);
        }
    }

    fn term(self: *const Node, k: usize, i: usize) f64 {
        return self.work.?[k * self.size + i];
    }

    fn depends(self: *const Node, arg: usize) bool {
        return if (self.parents[arg]) |parent| parent.active else false;
    }

    fn apply(self: *Node, comptime reverse: bool, k: usize) void {
        const op = self.op orelse return;
        const primitive = registry.get(op);
        const rule = primitive.rule;
        switch (primitive.kind) {
            .matmul => self.contract(reverse, k),
            .mutation => for (0..self.size) |i| self.edge(reverse, k, i, 0, if (self.indices.len > 0) self.indices[i] else i, 1),
            .unary => for (self.saved[0], 0..) |slope, i| {
                self.edge(reverse, k, i, 0, i, slope);
                if (!reverse and k > 0 and rule == .analytic) {
                    // Match coefficients in y'=yx', xy'=x' and y²=x.
                    const x = self.parents[0].?;
                    const n: f64 = @floatFromInt(k + 1);
                    for (0..k) |j| {
                        const weight = @as(f64, @floatFromInt(j + 1)) / n;
                        self.work.?[k * self.size + i] += switch (op) {
                            .exp => weight * x.term(j, i) * self.term(k - 1 - j, i),
                            .log => -slope * weight * self.term(j, i) * x.term(k - 1 - j, i),
                            .sqrt => -slope * self.term(j, i) * self.term(k - 1 - j, i),
                            else => unreachable,
                        };
                    }
                }
            },
            .reduction => {
                const input = self.parents[0] orelse return;
                for (0..input.size) |i| {
                    const dst = if (self.size == 1) 0 else project(i, input.shape, self.inputs[0]);
                    const slope = if (self.saved[0].len == 0) self.scale else self.saved[0][i];
                    self.edge(reverse, k, dst, 0, i, slope);
                    if (!reverse and rule == .square) {
                        for (0..k) |j| self.work.?[k * self.size + dst] += input.term(j, i) * input.term(k - 1 - j, i);
                    }
                }
            },
            .binary => for (0..self.size) |i| {
                const x = project(i, self.shape, self.inputs[0]);
                const y = project(i, self.shape, self.inputs[1]);
                switch (rule) {
                    .bilinear => self.product(reverse, k, i, x, y),
                    .linear => {
                        self.edge(reverse, k, i, 0, x, 1);
                        self.edge(reverse, k, i, 1, y, if (op == .sub) -1 else 1);
                    },
                    .quotient => {
                        const den = self.saved[1][y];
                        self.edge(reverse, k, i, 0, x, 1 / den);
                        if (self.parents[1] != null) self.edge(reverse, k, i, 1, y, -self.saved[0][x] / den / den);
                        if (!reverse and self.depends(1)) {
                            for (0..k) |j| self.work.?[k * self.size + i] -= self.term(j, i) * self.parents[1].?.term(k - 1 - j, y) / den;
                        }
                    },
                    else => unreachable,
                }
            },
        }
    }

    fn contract(self: *Node, comptime reverse: bool, degree: usize) void {
        if (self.size == 0) return;
        const a = self.inputs[0];
        const b = self.inputs[1];
        const rows: usize = if (a.len > 1) @intCast(a[a.len - 2]) else 1;
        const cols: usize = if (b.len > 1) @intCast(b[b.len - 1]) else 1;
        const inner: usize = @intCast(a[a.len - 1]);
        const batch_shape = self.shape[0 .. self.shape.len - @as(usize, @intFromBool(a.len > 1)) - @as(usize, @intFromBool(b.len > 1))];
        for (0..self.size / rows / cols) |batch| {
            const ax = project(batch, batch_shape, a[0..a.len -| 2]) * rows * inner;
            const by = project(batch, batch_shape, b[0..b.len -| 2]) * inner * cols;
            for (0..rows) |i| {
                for (0..cols) |j| {
                    const dst = (batch * rows + i) * cols + j;
                    for (0..inner) |k| {
                        const x = ax + i * inner + k;
                        const y = by + k * cols + j;
                        self.product(reverse, degree, dst, x, y);
                    }
                }
            }
        }
    }

    pub fn backward(self: *Node, seed: ?View) !void {
        var graph = try Graph.init(self, 1);
        defer graph.deinit();
        try graph.reverse(seed);
        for (graph.nodes.items) |node| {
            if (node.grad) |g| {
                for (g, node.work.?) |*dst, delta| dst.* += delta;
            } else {
                node.grad = node.work;
                node.work = null;
            }
        }
    }

    /// A functional VJP copies only the requested cotangents. Captured
    /// tensors and intermediate nodes keep their original .grad buffers.
    pub fn pullback(self: *Node, inputs: []const *Node, seed: View, linear: bool, dst: []f64) !void {
        var graph = try Graph.init(self, 1);
        defer graph.deinit();
        if (linear) try graph.activate(inputs, true);
        try graph.reverse(seed);
        var pos: usize = 0;
        for (inputs) |input| {
            const target = dst[pos..][0..input.size];
            if (input.work) |w| @memcpy(target, w) else @memset(target, 0);
            pos += input.size;
        }
    }

    /// A JVP is a Taylor jet of order one. Internally store coefficients
    /// divided by factorials so products reduce to ordinary convolution.
    pub fn jet(self: *Node, inputs: []const *Node, seeds: []const View, order: usize, scaled: bool, dst: []f64) !void {
        if (order == 0 or (scaled and order > 170) or seeds.len != try std.math.mul(usize, inputs.len, order)) return error.InvalidGradient;
        var graph = try Graph.init(self, order);
        defer graph.deinit();
        try graph.activate(inputs, false);
        var factor: f64 = 1;
        for (0..order) |k| {
            if (scaled) factor *= @floatFromInt(k + 1);
            for (inputs, 0..) |input, j| {
                const seed = seeds[j * order + k];
                if (!seed.dtype.isFloat() or !std.mem.eql(isize, input.shape, seed.dims())) return error.InvalidGradient;
                if (input.work) |w| {
                    for (0..input.size) |i| w[k * input.size + i] = (seed.readAs(f64, i) catch unreachable) / factor;
                }
            }
            var it = std.mem.reverseIterator(graph.nodes.items);
            while (it.next()) |node| if (node.active) node.apply(false, k);
            for (0..self.size) |i| dst[k * self.size + i] = self.term(k, i) * factor;
        }
    }
};

// One topological order serves both directions, including repeated operands
// and DAGs whose branches reconverge at different depths.
const Graph = struct {
    nodes: std.ArrayList(*Node) = .empty,

    fn init(root: *Node, order: usize) !Graph {
        var graph = Graph{};
        errdefer graph.deinit();
        try graph.add(root, order);
        var i: usize = 0;
        while (i < graph.nodes.items.len) : (i += 1) {
            for (graph.nodes.items[i].parents) |maybe| {
                const parent = maybe orelse continue;
                if (parent.work == null) try graph.add(parent, order);
                parent.pending += 1;
            }
        }
        var ready: ?*Node = root;
        i = 0;
        while (ready) |node| {
            ready = node.next;
            graph.nodes.items[i] = node;
            i += 1;
            for (node.parents) |maybe| {
                const parent = maybe orelse continue;
                parent.pending -= 1;
                if (parent.pending == 0) {
                    parent.next = ready;
                    ready = parent;
                }
            }
        }
        std.debug.assert(i == graph.nodes.items.len);
        return graph;
    }

    fn add(self: *Graph, node: *Node, order: usize) !void {
        try self.nodes.append(alloc, node);
        node.work = try alloc.alloc(f64, try std.math.mul(usize, node.size, order));
        @memset(node.work.?, 0);
    }

    fn deinit(self: *Graph) void {
        for (self.nodes.items) |node| {
            if (node.work) |work| alloc.free(work);
            node.work = null;
            node.pending = 0;
            node.next = null;
            node.active = false;
        }
        self.nodes.deinit(alloc);
    }

    fn activate(self: *Graph, inputs: []const *Node, linear: bool) !void {
        for (inputs) |input| {
            if (input.op != null) return error.InvalidGradient;
            if (input.work != null) input.active = true;
        }
        var it = std.mem.reverseIterator(self.nodes.items);
        while (it.next()) |node| {
            const op = node.op orelse continue;
            const a = node.depends(0);
            const b = node.depends(1);
            node.active = a or b;
            if (linear and node.active) switch (registry.get(op).rule) {
                .linear => {},
                .bilinear => if (a and b) return error.Nonlinear,
                .quotient => if (b) return error.Nonlinear,
                else => return error.Nonlinear,
            };
        }
    }

    fn reverse(self: *Graph, seed: ?View) !void {
        const root = self.nodes.items[0];
        if (seed) |s| {
            if (s.dtype.isComplex() or !std.mem.eql(isize, root.shape, s.dims())) return error.InvalidGradient;
            for (root.work.?, 0..) |*v, i| v.* = s.readAs(f64, i) catch unreachable;
        } else if (root.size == 1) {
            root.work.?[0] = 1;
        } else return error.InvalidGradient;
        for (self.nodes.items) |node| node.apply(true, 0);
    }
};

fn example(values: []const f64, shape: []const isize) View {
    return View.fromBytes(std.mem.sliceAsBytes(values), .float64).reshaped(shape).?;
}

test "shared operands and saved derivatives survive mutation and repeated backward" {
    var values = [_]f64{ 2, 3 };
    const a = example(&values, &.{2});
    const x = try Node.leaf(a);
    defer x.release();
    const xx = try Node.record(.mul, a, a, a, .{ x, x }, @splat(false), false);
    defer xx.release();
    const total = try Node.record(.add, a, a, a, .{ x, xx }, @splat(false), false);
    defer total.release();
    values[0] = 99;
    const seed = example(&.{ 1, 2 }, &.{2});
    try std.testing.expectError(error.InvalidGradient, total.backward(null));
    try total.backward(seed);
    try std.testing.expectEqualSlices(f64, &.{ 5, 14 }, x.grad.?);
    try total.backward(seed);
    try std.testing.expectEqualSlices(f64, &.{ 10, 28 }, x.grad.?);
    x.zeroGrad();
    try std.testing.expectEqualSlices(f64, &.{ 0, 0 }, x.grad.?);
}

test "broadcast, reduction, view and vector-matrix gradients" {
    const row = example(&.{ 1, 2 }, &.{2});
    const matrix = example(&.{ 1, 2, 3, 4 }, &.{ 2, 2 });
    const x = try Node.leaf(row);
    defer x.release();
    const w = try Node.leaf(matrix);
    defer w.release();
    const result = try Node.record(.matmul, row, matrix, row, .{ x, w }, @splat(false), false);
    defer result.release();
    try result.backward(example(&.{ 1, 1 }, &.{2}));
    try std.testing.expectEqualSlices(f64, &.{ 3, 7 }, x.grad.?);
    try std.testing.expectEqualSlices(f64, &.{ 1, 1, 2, 2 }, w.grad.?);
    x.zeroGrad();
    const expanded = try Node.record(.add, row, matrix, matrix, .{ x, null }, @splat(false), false);
    defer expanded.release();
    const reduced = try Node.record(.sum, matrix, null, example(&.{10}, &.{}), .{ expanded, null }, @splat(true), false);
    defer reduced.release();
    try reduced.backward(null);
    try std.testing.expectEqualSlices(f64, &.{ 2, 2 }, x.grad.?);
    x.zeroGrad();
    const reversed = try Node.reindex(x, row.slice(1, 2, -1), row.slice(1, 2, -1));
    defer reversed.release();
    try reversed.backward(row);
    try std.testing.expectEqualSlices(f64, &.{ 2, 1 }, x.grad.?);
}

test "axis reduction distributes gradients across ties and singleton axes" {
    const a = example(&.{ 2, 2, 3, 4 }, &.{ 2, 2 });
    const x = try Node.leaf(a);
    defer x.release();
    var axes: [axes_count]bool = @splat(false);
    axes[1] = true;
    const maxima = try Node.record(.max, a, null, example(&.{ 2, 4 }, &.{ 2, 1 }), .{ x, null }, axes, true);
    defer maxima.release();
    try maxima.backward(example(&.{ 4, 6 }, &.{ 2, 1 }));
    try std.testing.expectEqualSlices(f64, &.{ 2, 2, 0, 6 }, x.grad.?);
    x.zeroGrad();
    const means = try Node.record(.mean, a, null, example(&.{ 2, 3.5 }, &.{2}), .{ x, null }, axes, false);
    defer means.release();
    try means.backward(example(&.{ 4, 6 }, &.{2}));
    try std.testing.expectEqualSlices(f64, &.{ 2, 2, 3, 3 }, x.grad.?);
}

test "logical slices of expanded tensors preserve the selected rows" {
    const src = example(&.{ 1, 2 }, &.{ 1, 2 });
    const expanded = src.broadcastTo(&.{ 3, 2 }).?;
    const x = try Node.leaf(src);
    defer x.release();
    const rows = try Node.reindex(x, expanded, expanded);
    defer rows.release();
    var logical = expanded;
    logical.setContiguous(expanded.dims());
    const part = try Node.reindex(rows, expanded.slice(1, 2, 1), logical.slice(1, 2, 1));
    defer part.release();
    try part.backward(example(&.{ 2, 3, 5, 7 }, &.{ 2, 2 }));
    try std.testing.expectEqualSlices(f64, &.{ 0, 0, 2, 3, 5, 7 }, rows.grad.?);
    try std.testing.expectEqualSlices(f64, &.{ 7, 10 }, x.grad.?);
}

test "functional transforms share a DAG without mutating persistent gradients" {
    const x = example(&.{ 2, 3 }, &.{2});
    const dx = example(&.{ 1, 2 }, &.{2});
    const zero = example(&.{ 0, 0 }, &.{2});
    const input = try Node.leaf(x);
    defer input.release();
    try input.backward(dx);
    const square = try Node.record(.mul, x, x, x, .{ input, input }, @splat(false), false);
    defer square.release();
    const out = try Node.record(.add, x, x, x, .{ square, input }, @splat(false), false);
    defer out.release();
    var terms: [4]f64 = undefined;
    try out.jet(&.{input}, &.{ dx, zero }, 2, true, &terms);
    try std.testing.expectEqualSlices(f64, &.{ 5, 14, 2, 8 }, &terms);
    var grad: [2]f64 = undefined;
    try std.testing.expectError(error.Nonlinear, out.pullback(&.{input}, dx, true, &grad));
    try out.pullback(&.{input}, dx, false, &grad);
    try std.testing.expectEqualSlices(f64, &.{ 5, 14 }, &grad);
    try std.testing.expectEqualSlices(f64, &.{ 1, 2 }, input.grad.?);
    try std.testing.expect(out.work == null and square.work == null and input.work == null);
}
