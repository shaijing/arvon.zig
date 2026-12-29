//! Bounded pool for owned CPU Tensor bytes only. The slice exposed to a
//! Tensor always has its logical length; the size class recovers capacity
//! when the last owner releases the buffer.
const std = @import("std");
const memory = @import("../allocator.zig");
const backing = memory.allocator;
const Allocator = std.mem.Allocator;
const Alignment = std.mem.Alignment;
const Block = []align(64) u8;

pub const max_block_bytes: usize = if (memory.storage_cache_enabled) 1 << 20 else 0;
pub const cache_limit_bytes: usize = 16 * max_block_bytes;
const per_class = 16;

pub const Stats = struct {
    allocated_bytes: usize = 0,
    peak_allocated_bytes: usize = 0,
    reserved_bytes: usize = 0,
    peak_reserved_bytes: usize = 0,
    cached_bytes: usize = 0,
    cache_hits: usize = 0,
    cache_misses: usize = 0,

    fn record(self: *Stats, n: usize, capacity: usize, hit: bool) void {
        if (hit) {
            self.cached_bytes -= capacity;
            self.cache_hits +|= 1;
        } else {
            self.reserved_bytes += capacity;
            self.cache_misses +|= 1;
        }
        self.allocated_bytes += n;
        self.peak_allocated_bytes = @max(self.allocated_bytes, self.peak_allocated_bytes);
        self.peak_reserved_bytes = @max(self.reserved_bytes, self.peak_reserved_bytes);
    }
};

const Class = struct {
    index: usize,
    capacity: usize,

    // 64-byte increments through 256 bytes, then four classes per doubling.
    fn of(n: usize) Class {
        if (n <= 256) return .{ .index = (n - 1) / 64, .capacity = std.mem.alignForward(usize, n, 64) };
        const exponent = std.math.log2_int(usize, n - 1);
        const step = @as(usize, 1) << (exponent - 2);
        return .{
            .index = @as(usize, exponent - 8) * 4 + (n - 1) / step,
            .capacity = std.mem.alignForward(usize, n, step),
        };
    }
};

const Bin = struct {
    items: [per_class]Block = undefined,
    count: usize = 0,
};
const bin_count = if (max_block_bytes == 0) 0 else Class.of(max_block_bytes).index + 1;
var bins: [bin_count]Bin = @splat(.{});
var counters: Stats = .{};
var mutex: std.atomic.Mutex = .unlocked;

// The lock protects only accounting and fixed-size bin operations. Calls
// into the backend allocator always run outside the critical section.
fn lock() void {
    while (!mutex.tryLock()) std.atomic.spinLoopHint();
}

pub fn stats() Stats {
    lock();
    defer mutex.unlock();
    return counters;
}

pub fn resetPeak() void {
    lock();
    defer mutex.unlock();
    counters.peak_allocated_bytes = counters.allocated_bytes;
    counters.peak_reserved_bytes = counters.reserved_bytes;
}

pub fn emptyCache() void {
    if (bin_count == 0) return;
    lock();
    const old = bins;
    for (&bins) |*bin| bin.count = 0;
    counters.reserved_bytes -= counters.cached_bytes;
    counters.cached_bytes = 0;
    mutex.unlock();
    for (&old) |*bin| {
        for (bin.items[0..bin.count]) |block| backing.free(block);
    }
}

pub const allocator: Allocator = .{
    .ptr = undefined,
    .vtable = &.{
        .alloc = alloc,
        .resize = Allocator.noResize,
        .remap = Allocator.noRemap,
        .free = free,
    },
};

fn alloc(_: *anyopaque, n: usize, alignment: Alignment, _: usize) ?[*]u8 {
    if (alignment.toByteUnits() > 64) return null;
    var capacity = n;
    if (bin_count != 0 and n <= max_block_bytes) {
        const class = Class.of(n);
        capacity = class.capacity;
        lock();
        const bin = &bins[class.index];
        if (bin.count != 0) {
            bin.count -= 1;
            const block = bin.items[bin.count];
            counters.record(n, capacity, true);
            mutex.unlock();
            return block.ptr;
        }
        mutex.unlock();
    }
    const block = backing.alignedAlloc(u8, .@"64", capacity) catch return null;
    lock();
    counters.record(n, capacity, false);
    mutex.unlock();
    return block.ptr;
}

fn free(_: *anyopaque, bytes: []u8, _: Alignment, _: usize) void {
    const ptr: [*]align(64) u8 = @alignCast(bytes.ptr);
    var capacity = bytes.len;
    lock();
    counters.allocated_bytes -= bytes.len;
    if (bin_count != 0 and bytes.len <= max_block_bytes) {
        const class = Class.of(bytes.len);
        capacity = class.capacity;
        const bin = &bins[class.index];
        if (bin.count < per_class and counters.cached_bytes + capacity <= cache_limit_bytes) {
            bin.items[bin.count] = ptr[0..capacity];
            bin.count += 1;
            counters.cached_bytes += capacity;
            mutex.unlock();
            return;
        }
    }
    counters.reserved_bytes -= capacity;
    mutex.unlock();
    backing.free(ptr[0..capacity]);
}

test "classes cover the entire cache range without overlap" {
    var n: usize = 1;
    for (0..bin_count) |i| {
        const class = Class.of(n);
        try std.testing.expectEqual(i, class.index);
        try std.testing.expect(class.capacity >= n);
        try std.testing.expectEqual(0, class.capacity % 64);
        try std.testing.expectEqual(class, Class.of(class.capacity));
        n = class.capacity + 1;
    }
    try std.testing.expectEqual(max_block_bytes + 1, n);
}

test "logical bytes, capacity, reuse and peak reset are independent" {
    emptyCache();
    defer emptyCache();
    resetPeak();
    const before = stats();
    const empty = try allocator.alignedAlloc(u8, .@"64", 0);
    allocator.free(empty);
    try std.testing.expectEqual(before, stats());
    const a = try allocator.alignedAlloc(u8, .@"64", 73);
    const addr = @intFromPtr(a.ptr);
    try std.testing.expectEqual(0, addr % 64);
    try std.testing.expectEqual(73, stats().allocated_bytes);
    allocator.free(a);
    try std.testing.expectEqual(0, stats().allocated_bytes);
    try std.testing.expectEqual(73, stats().peak_allocated_bytes);
    try std.testing.expectEqual(before.cache_misses + 1, stats().cache_misses);
    try std.testing.expectEqual(if (bin_count != 0) 128 else 0, stats().cached_bytes);
    const b = try allocator.alignedAlloc(u8, .@"64", 65);
    defer allocator.free(b);
    if (bin_count != 0) {
        try std.testing.expectEqual(addr, @intFromPtr(b.ptr));
        try std.testing.expectEqual(before.cache_hits + 1, stats().cache_hits);
    }
    emptyCache();
    resetPeak();
    try std.testing.expectEqual(65, stats().peak_allocated_bytes);
    try std.testing.expectEqual(if (bin_count != 0) 128 else 65, stats().peak_reserved_bytes);
    b[64] = 1;
}

test "cache bounds limit retained capacity and oversized buffers bypass it" {
    emptyCache();
    defer emptyCache();
    var blocks: [per_class + 1]Block = undefined;
    for (&blocks) |*block| block.* = try allocator.alignedAlloc(u8, .@"64", 1);
    for (blocks) |block| allocator.free(block);
    try std.testing.expectEqual(if (bin_count != 0) per_class * 64 else 0, stats().cached_bytes);
    const large = try allocator.alignedAlloc(u8, .@"64", max_block_bytes + 1);
    allocator.free(large);
    try std.testing.expectEqual(stats().cached_bytes, stats().reserved_bytes);
    try std.testing.expectEqual(if (bin_count != 0) per_class * 64 else 0, stats().cached_bytes);
}

test "concurrent allocation and eviction keep live buffers and counters intact" {
    if (@import("builtin").single_threaded) return error.SkipZigTest;
    const Worker = struct {
        fn run(value: u8) void {
            for (0..256) |i| {
                const data = allocator.alignedAlloc(u8, .@"64", 257 + i % 63) catch @panic("allocation failed");
                defer allocator.free(data);
                @memset(data, value);
                if (i % 23 == 0) emptyCache();
                if (!std.mem.allEqual(u8, data, value)) @panic("live block was reused");
            }
        }
    };
    emptyCache();
    const before = stats();
    const thread = try std.Thread.spawn(.{}, Worker.run, .{1});
    Worker.run(2);
    thread.join();
    emptyCache();
    const after = stats();
    try std.testing.expectEqual(0, after.allocated_bytes);
    try std.testing.expectEqual(0, after.reserved_bytes);
    try std.testing.expectEqual(512, after.cache_hits - before.cache_hits + after.cache_misses - before.cache_misses);
}
