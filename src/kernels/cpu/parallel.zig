//! Synchronous partitions for large CPU loops. Workers receive raw Zig
//! arguments only. All joins precede error propagation and return to Python.
const std = @import("std");
const builtin = @import("builtin");
pub const Error = error{ Overflow, DivisionByZero, InvalidOperation };
pub const Work = *const fn (*const anyopaque, usize, usize) Error!void;
const max_threads = 32;
const grain = 128 * 1024;

/// ZIGO_NUM_THREADS caps the number of participating threads including
/// the caller. One disables parallelism. Small loops run on the caller.
pub fn threadCount(n: usize) usize {
    if (builtin.single_threaded or n < 2 * grain) return 1;
    var cap: usize = 8;
    if (builtin.link_libc) {
        if (std.c.getenv("ZIGO_NUM_THREADS")) |raw| {
            const limit = std.fmt.parseInt(usize, std.mem.span(raw), 10) catch 0;
            if (limit > 0) cap = @min(limit, max_threads);
        }
    }
    if (cap == 1) return 1;
    return @max(1, @min(cap, n / grain, std.Thread.getCpuCount() catch 1));
}

const Task = struct {
    run: Work,
    context: *const anyopaque,
    start: usize,
    end: usize,
    failure: ?Error = null,
    thread: ?std.Thread = null,

    fn execute(self: *Task) void {
        self.run(self.context, self.start, self.end) catch |err| {
            self.failure = err;
        };
    }
};

pub fn forRange(n: usize, context: *const anyopaque, run: Work) Error!void {
    const count = threadCount(n);
    if (builtin.single_threaded or count == 1) return run(context, 0, n);
    var tasks: [max_threads]Task = undefined;
    const span = n / count;
    for (tasks[0..count], 0..) |*task, i| {
        task.* = .{ .context = context, .run = run, .start = i * span, .end = if (i == count - 1) n else (i + 1) * span };
        if (i + 1 < count) task.thread = std.Thread.spawn(.{}, Task.execute, .{task}) catch null;
        if (task.thread == null) task.execute();
    }
    for (tasks[0..count]) |*task| if (task.thread) |thread| thread.join();
    for (tasks[0..count]) |task| if (task.failure) |err| return err;
}

test "worker slices cover the tail and join even on failure" {
    const Probe = struct {
        var visits: [grain * 2 + 3]u8 = @splat(0);
        fn run(_: *const anyopaque, start: usize, end: usize) Error!void {
            for (visits[start..end]) |*v| v.* += 1;
            if (start == 0) return error.Overflow;
        }
    };
    try std.testing.expectError(error.Overflow, forRange(Probe.visits.len, &Probe.visits, Probe.run));
    for (Probe.visits) |v| try std.testing.expectEqual(1, v);
}
