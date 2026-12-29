//! Each task owns complete output tiles, including the entire reduction.
//! Batch groups, row bands and column panels can all be stolen independently.
const std = @import("std");
const parallel = @import("parallel.zig");
const cache = @import("cache.zig");
const topology = @import("topology.zig");
const mr = cache.mr;

pub const Schedule = struct {
    workers: usize,
    by_col: bool,
    grain: usize,
    stripes: usize,
    units: usize,
    // A task groups multiple consecutive batches only when stripes == 1.
    batch_grain: usize = 1,

    pub fn init(batches: usize, m: usize, n: usize, k: usize, nr: usize, pack_a: bool, direct: bool) Schedule {
        // Cost in pairs of vector multiply-adds. Four full 16-column panels
        // at 64x64 justify four workers. Keep very short isolated reductions
        // local, but combine small independent matrices into a single job.
        const panels = (n - 1) / nr + 1;
        const cost = m * panels *| k;
        const threshold: usize = if (k < 32 and batches == 1 and !direct) 65536 else if (pack_a) 8192 else 4096;
        const limit = parallel.workerCount(batches *| cost, threshold);
        if (batches >= limit) {
            // Amortize queue claims for tiny matrices while retaining at
            // least four groups per worker when enough batches are present.
            const group = if (cost < threshold) @max(1, batches / limit / 4) else 1;
            return .{
                .workers = limit,
                .by_col = false,
                .grain = m,
                .stripes = 1,
                .units = (batches - 1) / group + 1,
                .batch_grain = group,
            };
        }
        return split(batches, m, n, nr, pack_a, direct, limit);
    }

    fn split(batches: usize, m: usize, n: usize, nr: usize, pack_a: bool, direct: bool, limit: usize) Schedule {
        // Prefer complete column panels to avoid a separate shared B packing
        // pass. Split rows if each column task would need to convert A again.
        const per_batch = (limit - 1) / batches + 1;
        const by_col = n / 2 > m or
            (!pack_a and m <= 3 * cache.max_mc and n / nr >= per_batch and n % nr == 0);
        // When balanced workers can each handle a large strip, keep their
        // A and C blocks local across panels. Keep more stealable tasks on
        // heterogeneous CPUs or when the strips would be uneven.
        const whole_rows = !by_col and !pack_a and m > 3 * cache.max_mc and
            m % per_batch == 0 and batches * per_batch == limit and topology.current().fast >= limit;
        // Avoid tiny jobs for direct kernels. Two balanced groups per core
        // retain locality on large aligned column partitions (e.g. 1024²).
        const groups: usize = if (direct or whole_rows)
            1
        else if (by_col and n % (2 * nr * per_batch) == 0)
            2
        else
            4;
        return partition(batches, m, n, nr, by_col, limit, groups * per_batch);
    }

    fn partition(batches: usize, m: usize, n: usize, nr: usize, by_col: bool, limit: usize, target: usize) Schedule {
        const width = if (by_col) nr else mr;
        const length = if (by_col) n else m;
        const tiles = (length - 1) / width + 1;
        const grain = ((tiles - 1) / target + 1) * width;
        const stripes = (length - 1) / grain + 1;
        return .{
            .workers = @min(limit, batches * stripes),
            .by_col = by_col,
            .grain = grain,
            .stripes = stripes,
            .units = batches * stripes,
        };
    }

    pub fn alternate(self: Schedule, batches: usize, m: usize, n: usize, nr: usize) Schedule {
        if (self.workers <= batches) return self;
        return partition(batches, m, n, nr, !self.by_col, self.workers, (self.workers - 1) / batches + 1);
    }
};

test "small direct kernels distribute whole column panels across batches" {
    const tiny = Schedule.init(1, 8, 16, 8, 16, false, true);
    try std.testing.expectEqual(1, tiny.workers);
    const small = Schedule.split(1, 64, 64, 16, false, true, 4);
    try std.testing.expect(small.by_col and small.grain == 16 and small.units == 4);
    const batch = Schedule.split(2, 64, 64, 16, false, true, 8);
    try std.testing.expect(batch.by_col and batch.stripes == 4 and batch.units == 8);
}

test "tiny batches share claims while independent large batches remain stealable" {
    const many = Schedule.init(1025, 16, 16, 16, 16, false, true);
    try std.testing.expect(many.stripes == 1 and many.batch_grain > 1);
    try std.testing.expect((many.units - 1) * many.batch_grain < 1025);
    try std.testing.expect(many.units * many.batch_grain >= 1025);
    try std.testing.expectEqual(many, many.alternate(1025, 16, 16, 16));
    const batch = Schedule.init(64, 128, 128, 128, 16, false, false);
    try std.testing.expectEqual(64, batch.units);
}

test "aligned columns use balanced groups and alternatives change the partition axis" {
    const square = Schedule.split(1, 1024, 1024, 16, false, false, 8);
    try std.testing.expect(square.by_col and square.grain == 64 and square.units == 16);
    const alt = square.alternate(1, 1024, 1024, 16);
    try std.testing.expect(!alt.by_col and alt.grain % mr == 0 and alt.workers == 8);
    const wide = Schedule.split(1, 64, 1025, 16, false, false, 8);
    try std.testing.expect(wide.by_col and wide.units > wide.workers and wide.grain % 16 == 0);
    const tall = Schedule.split(1, 1025, 64, 16, true, false, 8);
    try std.testing.expect(!tall.by_col and tall.units > tall.workers and tall.grain % mr == 0);
}
