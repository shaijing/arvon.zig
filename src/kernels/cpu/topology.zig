//! Linux CPU preferences for the persistent worker pool. Keep the caller's
//! affinity intact and give workers distinct physical cores when possible.
const std = @import("std");
const builtin = @import("builtin");
const linux = std.os.linux;
const supported = builtin.os.tag == .linux and !builtin.single_threaded;
const Mask = std.bit_set.Static(1024);
threadlocal var cached: Layout = .{};
threadlocal var bound: Mask = .empty;

pub const Layout = struct {
    caller: usize = Mask.bit_length,
    count: usize = 1,
    fast: usize = 1,
    physical: usize = 1,
    allowed: Mask = .empty,
    performance: Mask = .empty,
    efficiency: Mask = .empty,
    siblings: Mask = .empty,

    fn init(allowed: Mask, primary: Mask, preferred: Mask) Layout {
        var fast = preferred.intersectWith(primary);
        if (fast.count() == 0) fast = primary;
        return .{
            .count = allowed.count(),
            .physical = primary.count(),
            .fast = fast.count(),
            .allowed = allowed,
            .performance = fast,
            .efficiency = primary.differenceWith(fast),
            .siblings = allowed.differenceWith(primary),
        };
    }

    fn target(self: *const Layout, worker: usize) *const Mask {
        if (worker < self.fast) return &self.performance;
        if (worker < self.physical) return &self.efficiency;
        if (worker < self.count) return &self.siblings;
        return &self.allowed;
    }

    fn placement(self: *const Layout, worker: usize) Mask {
        if (worker == 0) return self.allowed;
        if (worker >= self.fast) return self.target(worker).*;
        // Reserve the submitting CPU. When it moves, only the worker that
        // would otherwise land on that CPU needs the spare core.
        var cpus = self.performance.iterator(.{});
        const spare = cpus.next().?;
        var cpu = spare;
        for (0..worker) |_| cpu = cpus.next().?;
        var pin: Mask = .empty;
        pin.set(if (cpu == self.caller) spare else cpu);
        return pin;
    }

    /// Call only on background threads. Worker zero is the submitting thread.
    pub fn bindWorker(self: *const Layout, worker: usize, count: usize) void {
        if (!supported or worker == 0 or worker >= count) return;
        const mask = self.placement(worker);
        if (bound.eql(mask)) return;
        if (apply(&mask)) {
            bound = mask;
        } else if (apply(&self.allowed)) {
            bound = self.allowed;
        }
    }
};

fn apply(mask: *const Mask) bool {
    if (mask.count() == 0) return false;
    return linux.syscall3(.sched_setaffinity, 0, @sizeOf(Mask), @intFromPtr(mask)) == 0;
}

fn affinity() ?Mask {
    var result: Mask = .empty;
    if (linux.sched_getaffinity(0, @sizeOf(Mask), &result.masks) != 0) return null;
    return result;
}

pub fn cpuCount() usize {
    if (!supported) return std.Thread.getCpuCount() catch 1;
    return (affinity() orelse return 1).count();
}

/// Snapshot on the caller before publishing work. The caller must wait for
/// every worker to finish before refreshing its thread-local cache.
pub fn current() *const Layout {
    if (!supported) {
        const count = cpuCount();
        cached = .{ .count = count, .physical = count, .fast = count };
    } else if (affinity()) |allowed| {
        if (!cached.allowed.eql(allowed)) cached = detect(allowed);
        if (cached.fast > 1) {
            var cpu: usize = 0;
            cached.caller = if (linux.getcpu(&cpu, null) == 0) cpu else Mask.bit_length;
        }
    } else {
        cached = .{};
    }
    return &cached;
}

fn read(path: [:0]const u8, buf: []u8) []const u8 {
    const fd = linux.open(path, .{ .CLOEXEC = true }, 0);
    if (linux.errno(fd) != .SUCCESS) return "";
    defer _ = linux.close(@intCast(fd));
    const n = linux.read(@intCast(fd), buf.ptr, buf.len);
    if (n >= buf.len) return "";
    return std.mem.trim(u8, buf[0..n], " \n");
}

fn cpuInfo(cpu: usize, comptime name: []const u8, buf: []u8) []const u8 {
    var path: [128]u8 = undefined;
    const file = std.fmt.bufPrintSentinel(&path, "/sys/devices/system/cpu/cpu{d}/" ++ name, .{cpu}, 0) catch unreachable;
    return read(file, buf);
}

fn parseList(text: []const u8) Mask {
    var result: Mask = .empty;
    var items = std.mem.splitScalar(u8, text, ',');
    while (items.next()) |item| {
        var bounds = std.mem.splitScalar(u8, item, '-');
        const lo = std.fmt.parseInt(usize, bounds.first(), 10) catch return .empty;
        const hi = if (bounds.next()) |end| std.fmt.parseInt(usize, end, 10) catch return .empty else lo;
        if (lo > hi or hi >= Mask.bit_length or bounds.next() != null) return .empty;
        result.setRangeValue(.{ .start = lo, .end = hi + 1 }, true);
    }
    return result;
}

fn preferredCores(primary: Mask, scores: *const [Mask.bit_length]u32) Mask {
    var peak: u32 = 0;
    var cpus = primary.iterator(.{});
    while (cpus.next()) |cpu| {
        if (scores[cpu] == 0) return primary;
        peak = @max(peak, scores[cpu]);
    }
    // Keep turbo-bin differences within one tier.
    cpus = primary.iterator(.{});
    var result: Mask = .empty;
    while (cpus.next()) |cpu| {
        if (scores[cpu] >= peak - peak / 10) result.set(cpu);
    }
    return result;
}

fn detect(allowed: Mask) Layout {
    var buf: [4096]u8 = undefined;
    var primary: Mask = .empty;
    var cpus = allowed.iterator(.{});
    while (cpus.next()) |cpu| {
        const siblings = parseList(cpuInfo(cpu, "topology/thread_siblings_list", &buf));
        if (siblings.intersectWith(primary).count() == 0) primary.set(cpu);
    }
    const perf = parseList(read("/sys/bus/event_source/devices/cpu_core/cpus", &buf));
    if (perf.count() != 0) return Layout.init(allowed, primary, perf);

    // Linux scheduler capacity is more reliable than maximum frequency.
    // Only compare scores if all selected cores report the same metric.
    inline for (.{ "cpu_capacity", "cpufreq/cpuinfo_max_freq" }) |name| {
        var scores: [Mask.bit_length]u32 = undefined;
        cpus = primary.iterator(.{});
        while (cpus.next()) |cpu| {
            scores[cpu] = std.fmt.parseInt(u32, cpuInfo(cpu, name, &buf), 10) catch break;
        } else return Layout.init(allowed, primary, preferredCores(primary, &scores));
    }
    return Layout.init(allowed, primary, primary);
}

test "performance cores, efficiency cores and SMT siblings respect sparse affinity" {
    const allowed = parseList("1,3-4,7,10-11,66");
    const layout = Layout.init(allowed, parseList("1,3-4,7,66"), parseList("0-3,10-11"));
    try std.testing.expectEqual(7, layout.count);
    try std.testing.expectEqual(2, layout.fast);
    try std.testing.expectEqual(5, layout.physical);
    try std.testing.expect(layout.target(1).eql(parseList("1,3")));
    try std.testing.expect(layout.target(2).eql(parseList("4,7,66")));
    try std.testing.expect(layout.target(5).eql(parseList("10-11")));
    try std.testing.expect(Layout.init(allowed, allowed, .empty).target(1).eql(allowed));
}

test "hybrid performance workers leave the caller's core free" {
    const allowed = parseList("0-3,6-9");
    var layout = Layout.init(allowed, allowed, parseList("0-3"));
    layout.caller = 2;
    try std.testing.expect(layout.placement(0).eql(allowed));
    try std.testing.expect(layout.placement(1).eql(parseList("1")));
    try std.testing.expect(layout.placement(2).eql(parseList("0")));
    try std.testing.expect(layout.placement(3).eql(parseList("3")));
    try std.testing.expect(layout.placement(4).eql(parseList("6-9")));
}

test "capacity tiers tolerate turbo bin differences" {
    const primary = parseList("1-4");
    var scores: [Mask.bit_length]u32 = @splat(0);
    scores[1..5].* = .{ 1024, 1012, 768, 768 };
    try std.testing.expect(preferredCores(primary, &scores).eql(parseList("1-2")));
    scores[1] = 0;
    try std.testing.expect(preferredCores(primary, &scores).eql(primary));
}

test "worker affinity is scoped to the available CPUs without changing the caller" {
    if (!supported) return error.SkipZigTest;
    const original = affinity() orelse return error.SkipZigTest;
    const layout = current();
    try std.testing.expectEqual(original.count(), layout.count);
    layout.bindWorker(0, 2);
    try std.testing.expect(original.eql(affinity().?));
    if (layout.count < 2) return;
    const Worker = struct {
        fn run(l: *const Layout, after: *Mask) void {
            l.bindWorker(1, 2);
            after.* = affinity() orelse .empty;
            // Reuse the worker under a narrower caller cpuset and then
            // restore the original pool policy. Affinity may be prohibited
            // by a sandbox, in which case the OS keeps scheduling the worker.
            if (!bound.eql(l.placement(1))) return;
            var one: Mask = .empty;
            one.set(l.allowed.findLastSet().?);
            const narrow = Layout.init(one, one, one);
            narrow.bindWorker(1, 2);
            if (!current().allowed.eql(one)) after.* = .empty;
            l.bindWorker(1, 2);
            if (!current().allowed.eql(l.placement(1))) after.* = .empty;
        }
    };
    var after: Mask = .empty;
    const thread = try std.Thread.spawn(.{}, Worker.run, .{ layout, &after });
    thread.join();
    try std.testing.expect(after.count() > 0 and after.subsetOf(original));
    try std.testing.expect(original.eql(affinity().?));
}

test "a homogeneous CPU set also assigns distinct cores to workers" {
    const allowed = parseList("1,3,6,8");
    var layout = Layout.init(allowed, allowed, allowed);
    layout.caller = 6;
    try std.testing.expect(layout.placement(1).eql(parseList("3")));
    try std.testing.expect(layout.placement(2).eql(parseList("1")));
    try std.testing.expect(layout.placement(3).eql(parseList("8")));
    layout.caller = 3;
    try std.testing.expect(layout.placement(1).eql(parseList("1")));
    try std.testing.expect(layout.placement(2).eql(parseList("6")));
}
