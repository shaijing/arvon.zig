//! Pull back a linearization and reject unsupported nonlinear dependencies.
const Rule = @import("../dispatch/primitive.zig").Rule;

pub fn check(rule: Rule, left_active: bool, right_active: bool) error{Nonlinear}!void {
    switch (rule) {
        .linear => {},
        .bilinear => if (left_active and right_active) return error.Nonlinear,
        .quotient => if (right_active) return error.Nonlinear,
        else => return error.Nonlinear,
    }
}

pub inline fn accumulate(parent: anytype, src: usize, cotangent: f64, slope: f64) void {
    parent.work.?[src] += cotangent * slope;
}
