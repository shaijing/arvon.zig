//! Per-call right-hand panels. Preparation completes before consumers
//! start, so no lock or ready flag is needed in the K loop. Views can be
//! writable or externally owned; reuse capacity but repack every value.
const std = @import("std");
const parallel = @import("parallel.zig");
const Plan = @import("../../ops/matmul.zig").Plan;
const Schedule = @import("schedule.zig").Schedule;
const max_bytes = 8 * 1024 * 1024;

fn broadcast(plan: *const Plan) bool {
    for (plan.right.dims(), 0..) |dim, axis|
        if (dim > 1 and plan.right.steps()[axis] != 0) return false;
    return true;
}

pub fn Shared(comptime Input: type, comptime K: type) type {
    const Acc = if (@sizeOf(Input) == 2) f32 else Input;
    return struct {
        data: []align(64) Acc,
        pitch: usize,
        panels: usize,
        batch_step: usize,
        plan: *const Plan,
        right: [*]const u8,
        prefetch: bool,

        pub fn prepare(submission: *parallel.Submission, plan: *const Plan, right: [*]const u8, schedule: Schedule, mc: usize, prefetch: bool) ?@This() {
            if (schedule.workers == 1) return null;
            // Grid tasks pack contiguous right panels locally. Sharing a
            // strided right operand can still amortize its transpose.
            const contiguous = plan.col_step == @sizeOf(Input);
            if (schedule.isGrid() and contiguous) return null;
            const batches = plan.left.len();
            const same = broadcast(plan);
            const copies = if (same) 1 else batches;
            const groups = if (schedule.across > 1 and !schedule.isGrid())
                (plan.rows - 1) / mc + 1
            else
                schedule.tiles / schedule.across;
            const reuse = groups * (batches / copies);
            // Local packing is cheap for adjacent columns and a few users.
            if (reuse < 2 or (Input == Acc and contiguous and reuse < 6)) return null;
            if (contiguous and plan.rows <= 192 and batches == 1) return null;
            const panels = (plan.cols - 1) / K.nr + 1;
            const alignment = 64 / @sizeOf(Acc);
            if (plan.inner > max_bytes / @sizeOf(Acc) / K.nr) return null;
            const pitch = std.mem.alignForward(usize, plan.inner * K.nr, alignment);
            const units = copies * panels;
            if (units > max_bytes / @sizeOf(Acc) / pitch) return null;
            const data = submission.buffers().shared.reserve(Acc, units * pitch) catch return null;
            const shared = @This(){
                .data = data,
                .pitch = pitch,
                .panels = panels,
                .batch_step = if (same) 0 else panels,
                .plan = plan,
                .right = right,
                .prefetch = prefetch,
            };
            submission.submit(units, @min(units, schedule.workers), .dynamic, &shared, prepareRange) catch unreachable;
            return shared;
        }

        fn prepareRange(raw: *const anyopaque, _: usize, start: usize, end: usize) parallel.Error!void {
            const self: *const @This() = @ptrCast(@alignCast(raw));
            const p = self.plan;
            for (start..end) |i| {
                const batch = i / self.panels;
                const col = (i % self.panels) * K.nr;
                const offset = p.right.position(batch) + @as(isize, @intCast(col)) * p.col_step;
                K.pack(Input, self.data.ptr + i * self.pitch, self.right, offset, p.right_step, p.col_step, p.inner, @min(p.cols - col, K.nr), self.prefetch);
            }
        }

        pub fn at(self: *const @This(), batch: usize, col: usize, depth: usize) [*]align(64) const Acc {
            std.debug.assert(col % K.nr == 0);
            const i = batch * self.batch_step + col / K.nr;
            return @alignCast(self.data.ptr + i * self.pitch + depth * K.nr);
        }
    };
}
