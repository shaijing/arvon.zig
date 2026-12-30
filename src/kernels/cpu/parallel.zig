//! Synchronous partitions for large CPU loops. Workers receive raw Zig
//! arguments only. Each submission completes before errors propagate back to Python.
const std = @import("std");
const builtin = @import("builtin");
const pool = @import("pool.zig");
pub const Error = pool.Error;
pub const Work = pool.Work;
pub const shutdown = pool.shutdown;
pub const Submission = pool.Submission;
pub const emptyCache = pool.emptyCache;
const max_threads = pool.max_threads;
const grain = 128 * 1024;

/// ARVON_NUM_THREADS caps the number of participating threads including
/// the caller. One disables parallelism. Small loops run on the caller.
pub fn threadCount(n: usize) usize {
    return workerCount(n, grain);
}

pub fn workerCount(work: usize, per_worker: usize) usize {
    return workerCountWithDefault(work, per_worker, 8);
}

pub fn workerCountWithDefault(work: usize, per_worker: usize, default: usize) usize {
    if (builtin.single_threaded or work / per_worker < 2) return 1;
    var cap = @min(default, max_threads);
    if (builtin.link_libc) {
        if (std.c.getenv("ARVON_NUM_THREADS")) |raw| {
            const limit = std.fmt.parseInt(usize, std.mem.span(raw), 10) catch 0;
            if (limit > 0) cap = @min(limit, max_threads);
        }
    }
    if (cap == 1) return 1;
    return @max(1, @min(cap, work / per_worker, @import("topology.zig").cpuCount()));
}

pub fn forRange(n: usize, context: *const anyopaque, run: Work) Error!void {
    return partition(n, threadCount(n), context, run);
}

pub fn partition(n: usize, count: usize, context: *const anyopaque, run: Work) Error!void {
    return pool.dispatch(n, count, context, run, .static);
}

/// Distribute indivisible units among per-worker queues, with stealing.
/// A single-threaded submission processes the entire interval at once.
pub fn dynamic(n: usize, count: usize, context: *const anyopaque, run: Work) Error!void {
    return pool.dispatch(n, count, context, run, .dynamic);
}

test "worker slices cover the tail and join even on failure" {
    defer shutdown();
    const Probe = struct {
        var visits: [grain * 2 + 3]u8 = @splat(0);
        fn run(_: *const anyopaque, _: usize, start: usize, end: usize) Error!void {
            for (visits[start..end]) |*v| v.* += 1;
            if (start == 0) return error.Overflow;
        }
    };
    try std.testing.expectError(error.Overflow, forRange(Probe.visits.len, &Probe.visits, Probe.run));
    for (Probe.visits) |v| try std.testing.expectEqual(1, v);
}

test "recursive submissions remain synchronous and independent" {
    defer shutdown();
    const Probe = struct {
        var visited: [5][17]bool = undefined;
        fn nested(raw: *const anyopaque, _: usize, start: usize, end: usize) Error!void {
            const row: *[17]bool = @ptrCast(@constCast(raw));
            @memset(row[start..end], true);
        }
        fn outer(_: *const anyopaque, _: usize, start: usize, end: usize) Error!void {
            for (visited[start..end]) |*row| {
                @memset(row, false);
                try dynamic(row.len, 3, row, nested);
            }
        }
    };
    try partition(Probe.visited.len, 4, &Probe.visited, Probe.outer);
    for (Probe.visited) |row| try std.testing.expect(std.mem.allEqual(bool, &row, true));
}

test "worker count changes and errors never skip or duplicate dynamic units" {
    defer shutdown();
    const Probe = struct {
        var visits: [97]std.atomic.Value(u32) = undefined;
        fn check(_: *const anyopaque, _: usize, start: usize, end: usize) Error!void {
            for (visits[start..end]) |*v| _ = v.fetchAdd(1, .monotonic);
            if (start == 0) return error.DivisionByZero;
        }
    };
    for (0..128) |i| {
        for (&Probe.visits) |*v| v.* = .init(0);
        try std.testing.expectError(error.DivisionByZero, dynamic(Probe.visits.len, i % 4 + 1, &Probe.visits, Probe.check));
        for (&Probe.visits) |*v| try std.testing.expectEqual(1, v.load(.monotonic));
        if (i == 63) shutdown();
    }
}
