//! One synchronous submission at a time. A nested or concurrent submitter
//! works locally, so it never blocks on a worker waiting for its own caller.
const std = @import("std");
const builtin = @import("builtin");
const topology = @import("topology.zig");

pub const Error = error{ Overflow, DivisionByZero, InvalidOperation };
pub const Work = *const fn (context: *const anyopaque, worker: usize, start: usize, end: usize) Error!void;
pub const max_threads = 32;
const Atomic = std.atomic.Value;
const io = std.Io.Threaded.global_single_threaded.io();

// Each worker first consumes its own contiguous queue. Idle workers can
// claim remaining units from any other queue without moving or copying data.
const Range = struct {
    next: Atomic(usize) align(64),
    end: usize,
    failure: ?Error = null,

    fn claim(self: *Range) ?usize {
        var i = self.next.load(.monotonic);
        while (i < self.end) {
            i = self.next.cmpxchgWeak(i, i + 1, .monotonic, .monotonic) orelse return i;
        }
        return null;
    }
};

const Batch = struct {
    run: Work,
    context: *const anyopaque,
    layout: topology.Layout,
    count: usize,
    steal: bool,
    ranges: [max_threads]Range = undefined,

    fn execute(self: *Batch, id: usize) void {
        const own = &self.ranges[id];
        if (!self.steal) {
            self.run(self.context, id, own.next.load(.monotonic), own.end) catch |err| {
                own.failure = err;
            };
            return;
        }
        var target = id;
        for (0..self.count) |_| {
            while (self.ranges[target].claim()) |i| {
                self.run(self.context, id, i, i + 1) catch |err| {
                    if (own.failure == null) own.failure = err;
                };
            }
            target += 1;
            if (target == self.count) target = 0;
        }
    }
};

// A short spin keeps back-to-back calls off the kernel's wake-up path.
// Only the caller waits on .joining and only the worker waits on .parked.
const State = enum(u32) { idle, parked, active, joining, stop };
const Worker = struct {
    state: Atomic(State) align(64) = .init(.idle),
    thread: std.Thread = undefined,
    batch: *Batch = undefined,

    fn signal(self: *Worker, command: State) void {
        if (self.state.swap(command, .release) == .parked)
            io.futexWake(State, &self.state.raw, 1);
    }

    fn wait(self: *Worker) void {
        for (0..2048) |_| {
            if (self.state.load(.acquire) != .active) return;
            std.atomic.spinLoopHint();
        }
        if (self.state.cmpxchgStrong(.active, .joining, .acq_rel, .acquire) != null) return;
        while (self.state.load(.acquire) == .joining)
            io.futexWaitUncancelable(State, &self.state.raw, .joining);
    }

    fn loop(self: *Worker, id: usize) void {
        while (true) {
            for (0..4096) |_| {
                if (self.state.load(.acquire) != .idle) break;
                std.atomic.spinLoopHint();
            } else {
                _ = self.state.cmpxchgStrong(.idle, .parked, .acq_rel, .acquire);
            }
            while (self.state.load(.acquire) == .parked)
                io.futexWaitUncancelable(State, &self.state.raw, .parked);
            if (self.state.load(.acquire) == .stop) return;
            const batch = self.batch;
            batch.layout.bindWorker(id, batch.count);
            batch.execute(id);
            // No borrowed data may be touched after publishing completion.
            if (self.state.swap(.idle, .release) == .joining)
                io.futexWake(State, &self.state.raw, 1);
        }
    }
};

var workers: [max_threads - 1]Worker = undefined;
var live: usize = 0;
var owner: Atomic(u32) = .init(0);
const busy: u32 = 1 << 31;

fn acquire() ?u32 {
    const pid: u32 = if (builtin.os.tag == .linux)
        @intCast(std.os.linux.getpid())
    else if (builtin.link_libc and builtin.os.tag != .windows)
        @intCast(std.c.getpid())
    else
        1;
    const old = owner.load(.monotonic);
    if (old == pid | busy) return null;
    if (owner.cmpxchgStrong(old, pid | busy, .acquire, .monotonic) != null) return null;
    // A fork child inherits memory but no live background threads. Forget
    // even a busy parent's slots without joining or locking inherited state.
    if (old != pid) live = 0;
    return pid;
}

pub fn shutdown() callconv(.c) void {
    if (builtin.single_threaded) return;
    const pid = acquire() orelse return;
    defer owner.store(pid, .release);
    for (workers[0..live]) |*w| w.signal(.stop);
    for (workers[0..live]) |*w| w.thread.join();
    live = 0;
}

pub fn dispatch(n: usize, count: usize, context: *const anyopaque, run: Work, steal: bool) Error!void {
    std.debug.assert(count > 0 and count <= max_threads and (count == 1 or count <= n));
    if (builtin.single_threaded or count == 1) return run(context, 0, 0, n);
    const pid = acquire() orelse return run(context, 0, 0, n);
    defer owner.store(pid, .release);
    var batch = Batch{
        .run = run,
        .context = context,
        .layout = topology.current().*,
        .count = count,
        .steal = steal,
    };
    while (live + 1 < count) : (live += 1) {
        const worker = &workers[live];
        worker.* = .{};
        worker.thread = std.Thread.spawn(.{}, Worker.loop, .{ worker, live + 1 }) catch return run(context, 0, 0, n);
    }
    const span = n / count;
    var start: usize = 0;
    for (batch.ranges[0..count], 0..) |*range, i| {
        const end = start + span + @as(usize, @intFromBool(i < n % count));
        range.* = .{ .next = .init(start), .end = end };
        start = end;
    }
    const active = workers[0 .. count - 1];
    for (active) |*w| {
        w.batch = &batch;
        w.signal(.active);
    }
    batch.execute(0);
    for (active) |*w| w.wait();
    for (batch.ranges[0..count]) |*range| if (range.failure) |err| return err;
}

test "an idle worker can empty other ranges without moving their scratch indices" {
    const Probe = struct {
        var ids: [6]usize = @splat(0);
        fn record(_: *const anyopaque, id: usize, start: usize, end: usize) Error!void {
            @memset(ids[start..end], id);
        }
    };
    var batch = Batch{
        .run = Probe.record,
        .context = &Probe.ids,
        .layout = .{},
        .count = 3,
        .steal = true,
    };
    for (batch.ranges[0..3], 0..) |*range, id| {
        range.* = .{ .next = .init(id * 2), .end = id * 2 + 2 };
    }
    batch.execute(1);
    batch.execute(0);
    batch.execute(2);
    try std.testing.expect(std.mem.allEqual(usize, &Probe.ids, 1));
}
