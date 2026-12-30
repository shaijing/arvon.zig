//! One synchronous submission at a time. A nested or concurrent submitter
//! works locally, so it never blocks on a worker waiting for its own caller.
const std = @import("std");
const builtin = @import("builtin");
const topology = @import("topology.zig");
const allocator = @import("../../allocator.zig").allocator;

pub const Error = error{ Overflow, DivisionByZero, InvalidOperation };
pub const Work = *const fn (context: *const anyopaque, worker: usize, start: usize, end: usize) Error!void;
pub const max_threads = 32;
const Mode = enum { static, dynamic, cyclic };
const Atomic = std.atomic.Value;
const io = std.Io.Threaded.global_single_threaded.io();

// Each worker first consumes its own queue. Idle workers can
// claim remaining units from any other queue without moving or copying data.
const Range = struct {
    next: Atomic(usize) align(64),
    end: usize,
    step: usize = 1,
    failure: ?Error = null,

    fn claim(self: *Range) ?usize {
        var i = self.next.load(.monotonic);
        while (i < self.end) {
            i = self.next.cmpxchgWeak(i, i +| self.step, .monotonic, .monotonic) orelse return i;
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

// Each area grows only to its largest request. GEMM bounds the worker slab
// by max_threads * 768 KiB and the shared right panel area by 8 MiB.
const Buffer = struct {
    bytes: []align(64) u8 = &.{},

    pub fn reserve(self: *Buffer, comptime T: type, len: usize) ![]align(64) T {
        const size = try std.math.mul(usize, len, @sizeOf(T));
        if (self.bytes.len < size) {
            const next = try allocator.alignedAlloc(u8, .@"64", size);
            allocator.free(self.bytes);
            self.bytes = next;
        }
        return std.mem.bytesAsSlice(T, self.bytes[0..size]);
    }
};

const Scratch = struct {
    per_worker: Buffer = .{},
    shared: Buffer = .{},

    fn clear(self: *Scratch) void {
        allocator.free(self.per_worker.bytes);
        allocator.free(self.shared.bytes);
        self.* = .{};
    }
};

var scratch: Scratch = .{};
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
    if (old != pid) {
        live = 0;
        // An idle fork snapshot owns intact private copies of the buffers.
        // A busy snapshot can catch an allocation or a free mid-update.
        if (old & busy != 0) scratch = .{};
    }
    return pid;
}

/// One owner spans both the packing and multiplication phases. A nested
/// or concurrent caller runs serially with independent, short-lived memory.
pub const Submission = struct {
    pid: ?u32 = null,
    local: Scratch = .{},

    pub fn begin() Submission {
        return .{ .pid = acquire() };
    }

    pub fn buffers(self: *Submission) *Scratch {
        return if (self.pid != null) &scratch else &self.local;
    }

    pub fn end(self: *Submission) void {
        if (self.pid) |pid| owner.store(pid, .release) else self.local.clear();
    }

    pub fn submit(self: *const Submission, n: usize, count: usize, mode: Mode, context: *const anyopaque, run: Work) Error!void {
        if (builtin.single_threaded or count == 1 or self.pid == null) return run(context, 0, 0, n);
        return dispatchLocked(n, count, context, run, mode);
    }
};

pub fn emptyCache() void {
    const pid = acquire() orelse return;
    defer owner.store(pid, .release);
    scratch.clear();
}

pub fn shutdown() callconv(.c) void {
    const pid = acquire() orelse return;
    defer owner.store(pid, .release);
    scratch.clear();
    if (builtin.single_threaded) return;
    for (workers[0..live]) |*w| w.signal(.stop);
    for (workers[0..live]) |*w| w.thread.join();
    live = 0;
}

pub fn dispatch(n: usize, count: usize, context: *const anyopaque, run: Work, mode: Mode) Error!void {
    std.debug.assert(count > 0 and count <= max_threads and (count == 1 or count <= n));
    if (builtin.single_threaded or count == 1) return run(context, 0, 0, n);
    const pid = acquire() orelse return run(context, 0, 0, n);
    defer owner.store(pid, .release);
    return dispatchLocked(n, count, context, run, mode);
}

fn dispatchLocked(n: usize, count: usize, context: *const anyopaque, run: Work, mode: Mode) Error!void {
    var batch = Batch{
        .run = run,
        .context = context,
        .layout = topology.current().*,
        .count = count,
        .steal = mode != .static,
    };
    while (live + 1 < count) : (live += 1) {
        const worker = &workers[live];
        worker.* = .{};
        worker.thread = std.Thread.spawn(.{}, Worker.loop, .{ worker, live + 1 }) catch return run(context, 0, 0, n);
    }
    const span = n / count;
    var start: usize = 0;
    for (batch.ranges[0..count], 0..) |*range, i| {
        if (mode == .cyclic) {
            range.* = .{ .next = .init(i), .end = n, .step = count };
            continue;
        }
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

test "cyclic queues visit every unit once with an uneven final round" {
    defer shutdown();
    const Probe = struct {
        var visits: [97]Atomic(usize) = @splat(.init(0));
        fn record(_: *const anyopaque, _: usize, start: usize, end: usize) Error!void {
            for (visits[start..end]) |*v| _ = v.fetchAdd(1, .monotonic);
        }
    };
    try dispatch(Probe.visits.len, 4, &Probe.visits, Probe.record, .cyclic);
    for (&Probe.visits) |*v| try std.testing.expectEqual(1, v.load(.monotonic));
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

test "submissions retain aligned scratch, isolate nested users and release idle memory" {
    defer shutdown();
    {
        var outer = Submission.begin();
        defer outer.end();
        const worker = try outer.buffers().per_worker.reserve(f32, 256);
        const panels = try outer.buffers().shared.reserve(f32, 512);
        try std.testing.expectEqual(0, @intFromPtr(worker.ptr) % 64);
        try std.testing.expectEqual(0, @intFromPtr(panels.ptr) % 64);
        worker[0] = 42;
        var nested = Submission.begin();
        defer nested.end();
        const private = try nested.buffers().per_worker.reserve(f32, 256);
        private[0] = 3;
        emptyCache();
        try std.testing.expectEqual(42, worker[0]);
        try std.testing.expectEqual(3, private[0]);
    }
    const worker_address = @intFromPtr(scratch.per_worker.bytes.ptr);
    const panel_address = @intFromPtr(scratch.shared.bytes.ptr);
    try std.testing.expectEqual(1024, scratch.per_worker.bytes.len);
    try std.testing.expectEqual(2048, scratch.shared.bytes.len);
    {
        var next = Submission.begin();
        defer next.end();
        const buffers = next.buffers();
        const worker = try buffers.per_worker.reserve(f64, 64);
        const panels = try buffers.shared.reserve(f32, 512);
        try std.testing.expectEqual(worker_address, @intFromPtr(worker.ptr));
        try std.testing.expectEqual(panel_address, @intFromPtr(panels.ptr));
        try std.testing.expectEqual(64, worker.len);
        _ = try buffers.per_worker.reserve(f64, 512);
    }
    try std.testing.expectEqual(4096, scratch.per_worker.bytes.len);
    emptyCache();
    try std.testing.expectEqual(0, scratch.per_worker.bytes.len);
    try std.testing.expectEqual(0, scratch.shared.bytes.len);
}
