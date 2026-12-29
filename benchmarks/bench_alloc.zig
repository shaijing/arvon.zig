//! Time aligned allocation and release directly, without Tensor construction,
//! Storage caching or copying the payload. Keep a batch live simultaneously.
const std = @import("std");
const allocators = [_]std.mem.Allocator{ std.heap.c_allocator, @import("mi").allocator };
const batch = 16;
const repeats = 7;

fn sample(io: std.Io, allocator: std.mem.Allocator, bytes: usize, rounds: usize) !f64 {
    var blocks: [batch][]align(64) u8 = undefined;
    const start = std.Io.Timestamp.now(io, .awake);
    for (0..rounds) |_| {
        for (&blocks) |*block| block.* = try allocator.alignedAlloc(u8, .@"64", bytes);
        std.mem.doNotOptimizeAway(&blocks);
        for (blocks) |block| allocator.free(block);
    }
    const elapsed = start.durationTo(std.Io.Timestamp.now(io, .awake));
    return @as(f64, @floatFromInt(elapsed.toNanoseconds())) / @as(f64, @floatFromInt(batch * rounds));
}

pub fn main(init: std.process.Init) !void {
    std.debug.print("64-byte alignment, batch={d}, median of {d} rounds\n", .{ batch, repeats });
    std.debug.print("     bytes     libc ns/op  mimalloc ns/op    speedup\n", .{});
    for ([_]usize{ 64, 1024, 16384, 262144, 1048576 }) |bytes| {
        const rounds = std.math.clamp((128 << 20) / (batch * bytes), 64, 16384);
        var samples: [2][repeats]f64 = undefined;
        for (allocators) |allocator| _ = try sample(init.io, allocator, bytes, 8);
        for (0..repeats) |i| {
            for (0..2) |j| {
                const index = (i + j) % 2;
                samples[index][i] = try sample(init.io, allocators[index], bytes, rounds);
            }
        }
        for (&samples) |*times| std.mem.sort(f64, times, {}, std.sort.asc(f64));
        const libc = samples[0][repeats / 2];
        const mi = samples[1][repeats / 2];
        std.debug.print("{d:10}{d:15.1}{d:16.1}{d:10.2}x\n", .{ bytes, libc, mi, libc / mi });
    }
}
