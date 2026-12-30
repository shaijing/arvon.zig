//! Time one real GEMM per call, never replaying a user's operation. Each
//! calling thread keeps a small fixed table, independent of data pointers.
const std = @import("std");
const builtin = @import("builtin");
const Plan = @import("../../ops/matmul.zig").Plan;
const Timestamp = std.Io.Timestamp;
const io = std.Io.Threaded.global_single_threaded.io();

pub const Choice = enum { default, pack_rhs, opposite_axis, shorter_depth, prefetch };
const Key = struct {
    batches: usize,
    m: usize,
    n: usize,
    k: usize,
    workers: usize,
    bytes: usize,
};

const Entry = struct {
    key: Key,
    choices: [4]Choice,
    count: usize,
    samples: [4][3]i96 = undefined,
    calls: usize = 0,
    best: Choice = .default,

    fn init(key: Key, direct: bool) Entry {
        var entry = Entry{ .key = key, .choices = @splat(.default), .count = 1 };
        if (key.workers > key.batches) {
            entry.choices[entry.count] = .opposite_axis;
            entry.count += 1;
        }
        if (direct or key.k >= 128) {
            entry.choices[entry.count] = if (direct) .pack_rhs else .shorter_depth;
            entry.count += 1;
        }
        if (!direct and key.k >= 64 and key.n >= 1024 / key.bytes) {
            entry.choices[entry.count] = .prefetch;
            entry.count += 1;
        }
        return entry;
    }

    fn record(self: *Entry, ns: i96) void {
        // Ignore the initial pool startup, then interleave candidates.
        const call = self.calls;
        self.calls += 1;
        if (call == 0) return;
        self.samples[(call - 1) % self.count][(call - 1) / self.count] = ns;
        if (call != self.count * 3) return;
        var best: i96 = std.math.maxInt(i96);
        for (self.samples[0..self.count], 0..) |sample, i| {
            const a, const b, const c = sample;
            const median = @max(@min(a, b), @min(@max(a, b), c));
            // Keep the simpler default when measurements are close.
            if (median < best - @divTrunc(best, 50)) {
                best = median;
                self.best = self.choices[i];
            }
        }
    }
};

threadlocal var entries: [31]?Entry = @splat(null);

pub const Trial = struct {
    choice: Choice = .default,
    entry: ?*Entry = null,
    start: Timestamp = .zero,

    pub fn finish(self: Trial) void {
        if (self.entry) |entry| {
            const ns = self.start.durationTo(Timestamp.now(io, .awake)).toNanoseconds();
            if (ns > 0) entry.record(ns);
        }
    }
};

pub fn begin(p: *const Plan, workers: usize, direct: bool) Trial {
    const batches = p.left.len();
    if (batches * p.rows * p.cols *| p.inner < 64 * 64 * 64) return .{};
    if (builtin.link_libc) {
        if (std.c.getenv("ARVON_GEMM_AUTOTUNE")) |value| {
            if (value[0] == '0') return .{};
        }
    }
    const key = Key{ .batches = batches, .m = p.rows, .n = p.cols, .k = p.inner, .workers = workers, .bytes = p.dtype.width() };
    const index = (key.m +% 3 *% key.n +% 7 *% key.k +% 11 *% workers +% batches +% key.bytes) % entries.len;
    const slot = &entries[index];
    if (slot.* == null or !std.meta.eql(slot.*.?.key, key)) slot.* = Entry.init(key, direct);
    const entry = &slot.*.?;
    if (entry.count == 1 or entry.calls > entry.count * 3) return .{ .choice = entry.best };
    const choice = entry.choices[(entry.calls -| 1) % entry.count];
    return .{ .choice = choice, .entry = entry, .start = Timestamp.now(io, .awake) };
}

test "tuner ignores startup and a timing outlier, preferring defaults for ties" {
    const key = Key{ .batches = 1, .m = 128, .n = 128, .k = 128, .workers = 8, .bytes = 4 };
    var entry = Entry.init(key, true);
    for ([_]i96{ 9000, 100, 80, 99, 100, 8000, 99, 100, 81, 99 }) |ns| entry.record(ns);
    try std.testing.expectEqual(Choice.opposite_axis, entry.best);
    entry = Entry.init(key, false);
    for ([_]i96{ 10, 100, 99, 99, 100, 99, 99, 100, 99, 99 }) |ns| entry.record(ns);
    try std.testing.expectEqual(Choice.default, entry.best);
}
