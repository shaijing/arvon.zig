//! Choose GEMM work units in multiples of the register tile. A unit
//! always includes the entire reduction, so stealing cannot change sums.
const std = @import("std");
const parallel = @import("parallel.zig");
const cache = @import("cache.zig");
const mr = cache.mr;

pub const Schedule = struct {
    workers: usize,
    by_col: bool,
    grain: usize,
    stripes: usize,
    units: usize,

    pub fn init(batches: usize, m: usize, n: usize, k: usize, nr: usize, pack_a: bool) Schedule {
        // Budget work in pairs of vector multiply-adds. Very
        // short reductions need enough output per task to amortize dispatch.
        const panels = (n - 1) / nr + 1;
        const cost = batches * m * panels *| k;
        const min_work: usize = if (k < 32) 65536 else if (pack_a) 16384 else 24576;
        const limit = parallel.workerCount(cost, min_work);
        return split(batches, m, n, nr, pack_a, limit);
    }

    fn split(batches: usize, m: usize, n: usize, nr: usize, pack_a: bool, limit: usize) Schedule {
        // Giving each worker full B panels avoids packing them repeatedly.
        // When A needs conversion or transposition, avoid repeating it by using
        // row groups unless the output is particularly wide.
        const by_col = n / 2 > m or
            (!pack_a and m <= 2 * cache.max_mc and n / nr >= limit and n % nr == 0);
        const width = if (by_col) nr else mr;
        const length = if (by_col) n else m;
        const tiles = (length - 1) / width + 1;
        const target = if (limit == 1 or batches >= limit) 1 else (limit * 4 + batches - 1) / batches;
        const grain = if (target == 1) length else ((tiles - 1) / target + 1) * width;
        const stripes = (length - 1) / grain + 1;
        return .{
            .workers = @min(limit, batches * stripes),
            .by_col = by_col,
            .grain = grain,
            .stripes = stripes,
            .units = batches * stripes,
        };
    }
};

test "prefer independent batches and make complete panels stealable" {
    const batch = Schedule.split(12, 128, 128, 16, false, 8);
    try std.testing.expectEqual(@as(usize, 12), batch.units);
    const wide = Schedule.split(1, 64, 1025, 16, false, 8);
    try std.testing.expect(wide.by_col and wide.units > wide.workers and wide.grain % 16 == 0);
    const tall = Schedule.split(1, 1025, 64, 16, true, 8);
    try std.testing.expect(!tall.by_col and tall.units > tall.workers and tall.grain % mr == 0);
    const tiny = Schedule.init(1, 8, 16, 8, 16, false);
    try std.testing.expectEqual(@as(usize, 1), tiny.workers);
}
