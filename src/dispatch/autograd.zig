//! Reverse-mode graph for real tensors. Nodes own their derivative data;
//! no borrowed tensor pointers survive the forward call.
const std = @import("std");
const core = @import("../root.zig");
const View = core.TensorView;
const Operator = @import("operator.zig").Operator;
const alloc = if (@import("builtin").is_test) std.testing.allocator else std.heap.c_allocator;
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

    fn contribute(self: *Node, input: usize, index: usize, g: f64) void {
        if (self.parents[input]) |parent| parent.work.?[index] += g;
    }

    fn propagate(self: *Node) void {
        const op = self.op orelse return;
        const grads = self.work.?;
        switch (op) {
            .matmul => self.matmulGrad(grads),
            .copy => for (grads, 0..) |g, i| self.contribute(0, if (self.indices.len > 0) self.indices[i] else i, g),
            .neg, .abs, .sqrt, .exp, .log => for (grads, self.saved[0], 0..) |g, slope, i| self.contribute(0, i, g * slope),
            .min, .max, .mean, .sum, .squares => {
                const input = self.parents[0] orelse return;
                for (0..input.size) |i| {
                    const j = if (grads.len == 1) 0 else project(i, input.shape, self.inputs[0]);
                    const slope = if (self.saved[0].len == 0) self.scale else self.saved[0][i];
                    self.contribute(0, i, grads[j] * slope);
                }
            },
            .add, .sub, .mul, .div => for (grads, 0..) |g, i| {
                const x = project(i, self.shape, self.inputs[0]);
                const y = project(i, self.shape, self.inputs[1]);
                if (self.parents[0] != null) self.contribute(0, x, switch (op) {
                    .mul => g * self.saved[1][y],
                    .div => g / self.saved[1][y],
                    else => g,
                });
                if (self.parents[1] != null) self.contribute(1, y, switch (op) {
                    .sub => -g,
                    .mul => g * self.saved[0][x],
                    .div => -g * self.saved[0][x] / self.saved[1][y] / self.saved[1][y],
                    else => g,
                });
            },
            else => unreachable,
        }
    }

    fn matmulGrad(self: *Node, grads: []const f64) void {
        if (grads.len == 0) return;
        const a = self.inputs[0];
        const b = self.inputs[1];
        const rows: usize = if (a.len > 1) @intCast(a[a.len - 2]) else 1;
        const cols: usize = if (b.len > 1) @intCast(b[b.len - 1]) else 1;
        const inner: usize = @intCast(a[a.len - 1]);
        const batch_shape = self.shape[0 .. self.shape.len - @as(usize, @intFromBool(a.len > 1)) - @as(usize, @intFromBool(b.len > 1))];
        for (0..grads.len / rows / cols) |batch| {
            const ax = project(batch, batch_shape, a[0..a.len -| 2]) * rows * inner;
            const by = project(batch, batch_shape, b[0..b.len -| 2]) * inner * cols;
            for (0..rows) |i| {
                for (0..cols) |j| {
                    const g = grads[(batch * rows + i) * cols + j];
                    for (0..inner) |k| {
                        const x = ax + i * inner + k;
                        const y = by + k * cols + j;
                        if (self.parents[0] != null) self.contribute(0, x, g * self.saved[1][y]);
                        if (self.parents[1] != null) self.contribute(1, y, g * self.saved[0][x]);
                    }
                }
            }
        }
    }

    pub fn backward(self: *Node, seed: ?View) !void {
        if (seed) |s| {
            if (s.dtype.isComplex() or !std.mem.eql(isize, self.shape, s.dims())) return error.InvalidGradient;
        } else if (self.size != 1) return error.InvalidGradient;

        // Count downstream uses first. Each node propagates exactly once after
        // all its children have contributed, even when an operand occurs twice.
        var nodes: std.ArrayList(*Node) = .empty;
        defer {
            for (nodes.items) |node| {
                if (node.work) |work| alloc.free(work);
                node.work = null;
                node.pending = 0;
                node.next = null;
            }
            nodes.deinit(alloc);
        }
        try nodes.append(alloc, self);
        self.work = try alloc.alloc(f64, self.size);
        if (seed) |s| {
            for (self.work.?, 0..) |*v, i| v.* = s.readAs(f64, i) catch unreachable;
        } else self.work.?[0] = 1;
        var i: usize = 0;
        while (i < nodes.items.len) : (i += 1) {
            for (nodes.items[i].parents) |maybe| {
                const parent = maybe orelse continue;
                if (parent.work == null) {
                    try nodes.append(alloc, parent);
                    parent.work = try alloc.alloc(f64, parent.size);
                    @memset(parent.work.?, 0);
                }
                parent.pending += 1;
            }
        }
        var ready: ?*Node = self;
        while (ready) |node| {
            ready = node.next;
            node.propagate();
            for (node.parents) |maybe| {
                const parent = maybe orelse continue;
                parent.pending -= 1;
                if (parent.pending == 0) {
                    parent.next = ready;
                    ready = parent;
                }
            }
        }
        // Accumulate only the current pass; previous intermediate gradients
        // must never be fed back into the graph.
        for (nodes.items) |node| {
            if (node.grad) |g| {
                for (g, node.work.?) |*dst, delta| dst.* += delta;
            } else {
                node.grad = node.work;
                node.work = null;
            }
        }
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
