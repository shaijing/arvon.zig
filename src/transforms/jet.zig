//! Positive Taylor coefficients use ordinary powers. The caller handles
//! derivative/factorial conversion once at the transform boundary.
const Operator = @import("../dispatch/primitive.zig").Operator;

pub inline fn push(node: anytype, parent: anytype, k: usize, dst: usize, src: usize, slope: f64) void {
    node.work.?[k * node.size + dst] += parent.term(k, src) * slope;
}

pub fn product(node: anytype, k: usize, dst: usize, a: anytype, x: usize, b: anytype, y: usize) void {
    for (0..k) |j| node.work.?[k * node.size + dst] += a.term(j, x) * b.term(k - 1 - j, y);
}

pub fn quotient(node: anytype, k: usize, i: usize, y: usize, denominator: f64) void {
    const divisor = node.parents[1].?;
    for (0..k) |j| node.work.?[k * node.size + i] -= node.term(j, i) * divisor.term(k - 1 - j, y) / denominator;
}

pub fn analytic(self: anytype, op: Operator, k: usize, i: usize, slope: f64) void {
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
