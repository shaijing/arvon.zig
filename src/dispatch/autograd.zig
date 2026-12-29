//! Reverse-mode graph for real tensors. Nodes own their derivative data;
//! no borrowed tensor pointers survive the forward call.
const std = @import("std");
const View = @import("../core/view.zig").View(.cpu);
const Layout = @import("../core/layout.zig").Layout;
const Shape = @import("../core/shape.zig").Shape;
const DType = @import("../dtype.zig").DType;
const registry = @import("registry.zig");
const rules = @import("../transforms/linearize.zig");
const transpose = @import("../transforms/transpose.zig");
const Operator = @import("primitive.zig").Operator;
const alloc = @import("../allocator.zig").allocator;
const axes_count = Shape.max_rank;

/// Owns the parent handles across allocations or callbacks. The graph keeps
/// independent references only after a successful forward computation.
pub const Recording = struct {
    parents: [2]?*Node,

    pub fn init(parents: [2]?*Node, writing: bool, destination: ?*Node) error{TrackedMutation}!Recording {
        const recording = Recording{ .parents = parents };
        if (writing and (recording.tracking() or destination != null)) return error.TrackedMutation;
        for (parents) |parent| if (parent) |node| {
            _ = node.retain();
        };
        return recording;
    }

    pub fn tracking(self: Recording) bool {
        return self.parents[0] != null or self.parents[1] != null;
    }

    pub fn record(self: Recording, op: Operator, a: View, b: ?View, result: View, axes: [axes_count]bool, keep: bool) !?*Node {
        if (!self.tracking()) return null;
        return try Node.record(op, a, b, result, self.parents, axes, keep);
    }

    pub fn deinit(self: *Recording) void {
        for (self.parents) |parent| if (parent) |node| node.release();
        self.parents = .{ null, null };
    }
};

pub const Node = struct {
    refs: usize = 1,
    op: ?Operator = null,
    parents: [2]?*Node = .{ null, null },
    shape: []isize,
    dtype: DType,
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
        if (!view.layout.dtype.isFloat()) return error.UnsupportedGradient;
        const node = try alloc.create(Node);
        errdefer alloc.destroy(node);
        node.* = .{ .shape = try alloc.dupe(isize, view.dims()), .dtype = view.layout.dtype, .size = view.len() };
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
        if (a.layout.dtype.isComplex() or (b != null and b.?.layout.dtype.isComplex())) return error.UnsupportedGradient;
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
        try rules.save(node, op, a, b, result, axes);
        return node;
    }

    // A slice of a broadcast tensor can select only some of several
    // elements sharing the same address. Use virtual dense coordinates,
    // with the original indexing operation applied by the binding.
    pub fn reindex(parent: *Node, dst: View, logical: *const Layout) !*Node {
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

    pub fn term(self: *const Node, k: usize, i: usize) f64 {
        return self.work.?[k * self.size + i];
    }

    pub fn depends(self: *const Node, arg: usize) bool {
        return if (self.parents[arg]) |parent| parent.active else false;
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
        var required: usize = 0;
        for (inputs) |input| required = try std.math.add(usize, required, input.size);
        if (required != dst.len) return error.InvalidGradient;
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
        if (try std.math.mul(usize, self.size, order) != dst.len) return error.InvalidGradient;
        var graph = try Graph.init(self, order);
        defer graph.deinit();
        try graph.activate(inputs, false);
        var factor: f64 = 1;
        for (0..order) |k| {
            if (scaled) factor *= @floatFromInt(k + 1);
            for (inputs, 0..) |input, j| {
                const seed = seeds[j * order + k];
                if (!seed.layout.dtype.isFloat() or !std.mem.eql(isize, input.shape, seed.dims())) return error.InvalidGradient;
                if (input.work) |w| {
                    for (0..input.size) |i| w[k * input.size + i] = (seed.readAs(f64, i) catch unreachable) / factor;
                }
            }
            var it = std.mem.reverseIterator(graph.nodes.items);
            while (it.next()) |node| if (node.active) rules.apply(node, false, k);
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
            if (linear and node.active) try transpose.check(registry.get(op).rule, a, b);
        }
    }

    fn reverse(self: *Graph, seed: ?View) !void {
        const root = self.nodes.items[0];
        if (seed) |s| {
            if (s.layout.dtype.isComplex() or !std.mem.eql(isize, root.shape, s.dims())) return error.InvalidGradient;
            for (root.work.?, 0..) |*v, i| v.* = s.readAs(f64, i) catch unreachable;
        } else if (root.size == 1) {
            root.work.?[0] = 1;
        } else return error.InvalidGradient;
        for (self.nodes.items) |node| rules.apply(node, true, 0);
    }
};

fn example(values: []const f64, comptime shape: []const isize) View {
    const layout = comptime Layout.dense(.float64, shape, null);
    return .{ .layout = &layout, .data = std.mem.sliceAsBytes(values).ptr };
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
    const rev = row.layout.slice(1, 2, -1, null);
    const reversed = try Node.reindex(x, row.withLayout(&rev), &rev);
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
    const expanded = src.layout.broadcastTo(&.{ 3, 2 }, null).?;
    const x = try Node.leaf(src);
    defer x.release();
    const rows = try Node.reindex(x, src.withLayout(&expanded), &expanded);
    defer rows.release();
    const logical = Layout.dense(expanded.dtype, expanded.dims(), null);
    const part = try Node.reindex(rows, src.withLayout(&expanded.slice(1, 2, 1, null)), &logical.slice(1, 2, 1, null));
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

test "recording guards mutations and releases duplicated parents after failure" {
    const v = example(&.{ 2, 4 }, &.{2});
    const root = try Node.leaf(v);
    defer root.release();
    try std.testing.expectError(error.TrackedMutation, Recording.init(.{ root, null }, true, null));
    try std.testing.expectError(error.TrackedMutation, Recording.init(.{ null, null }, true, root));
    try std.testing.expectEqual(1, root.refs);
    {
        var tape = try Recording.init(.{ root, root }, false, null);
        defer tape.deinit();
        try std.testing.expectEqual(3, root.refs);
        try std.testing.expectError(error.UnsupportedGradient, tape.record(.floor_div, v, v, v, @splat(false), false));
    }
    try std.testing.expectEqual(1, root.refs);
    var tape = try Recording.init(.{ root, root }, false, null);
    const y = (try tape.record(.mul, v, v, v, @splat(false), false)).?;
    defer y.release();
    tape.deinit();
    try std.testing.expectEqual(3, root.refs);
    try y.backward(v);
    try std.testing.expectEqualSlices(f64, &.{ 8, 32 }, root.grad.?);
}

test "functional derivatives reject undersized output buffers before graph work" {
    const x = example(&.{ 1, 2 }, &.{2});
    const root = try Node.leaf(x);
    defer root.release();
    var short: [1]f64 = undefined;
    try std.testing.expectError(error.InvalidGradient, root.pullback(&.{root}, x, false, &short));
    try std.testing.expectError(error.InvalidGradient, root.jet(&.{root}, &.{x}, 1, false, &short));
    try std.testing.expect(root.work == null);
}
