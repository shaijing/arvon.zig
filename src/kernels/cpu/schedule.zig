//! Each task owns complete output tiles, including the entire reduction.
//! Batch groups, row bands and column panels can all be stolen independently.
const std = @import("std");
const parallel = @import("parallel.zig");
const cache = @import("cache.zig");
const isa = @import("isa.zig");
const topology = @import("topology.zig");
const mr = cache.mr;

pub const Schedule = struct {
    pub const Left = enum { stream, transpose, pack };

    workers: usize,
    tile_rows: usize,
    tile_cols: usize,
    across: usize,
    tiles: usize, // Per batch, in row-major order.
    units: usize,
    // A task groups multiple consecutive batches only when tiles == 1.
    batch_grain: usize = 1,

    pub fn init(batches: usize, m: usize, n: usize, k: usize, nr: usize, left: Left, direct: bool) Schedule {
        const pack_a = left != .stream;
        // Cost in pairs of vector multiply-adds. Four full 16-column panels
        // at 64x64 justify four workers. Keep very short isolated reductions
        // local, but combine small independent matrices into a single job.
        const panels = (n - 1) / nr + 1;
        const cost = m * panels *| k;
        const threshold: usize = if (k < 32 and batches == 1 and !direct) 65536 else if (pack_a) 8192 else 4096;
        // The large cache on Arrow Lake-S P-cores is private, while four
        // E-cores share an L2. Keep the working set local and leave enough
        // tiles for the faster cores to steal as they finish their queues.
        if (isa.arrow_lake_s and left != .pack and !direct and batches == 1 and
            m >= 256 and n >= 256 and k >= 128 and m *| n *| k >= 256 * 256 * 256)
        {
            const layout = topology.current();
            if (layout.fast < layout.physical) {
                const workers = parallel.workerCountWithDefault(cost, threshold, layout.physical);
                if (workers > layout.fast) return hybrid(m, n, workers, left == .transpose);
            }
        }
        const limit = parallel.workerCount(batches *| cost, threshold);
        if (batches >= limit) {
            // Amortize queue claims for tiny matrices while retaining at
            // least four groups per worker when enough batches are present.
            const group = if (cost < threshold) @max(1, batches / limit / 4) else 1;
            return .{
                .workers = limit,
                .tile_rows = m,
                .tile_cols = n,
                .across = 1,
                .tiles = 1,
                .units = (batches - 1) / group + 1,
                .batch_grain = group,
            };
        }
        return split(batches, m, n, nr, pack_a, direct, limit);
    }

    fn hybrid(m: usize, n: usize, workers: usize, transpose: bool) Schedule {
        // Multiples of six rows and whole 64-byte AVX2 panels for both
        // precisions. Use finer subdivisions when there are fewer outputs.
        const area = m * n;
        const rows: usize = if (area <= 512 * 512) 48 else 96;
        const cols: usize = if (area < 512 * 512) 16 else if (area < 1024 * 1024) 32 else 64;
        // Wider tasks amortize transposing the same left rows.
        return tiled(1, m, n, rows, if (transpose) 2 * cols else cols, workers);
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
        return tiled(batches, m, n, if (by_col) m else grain, if (by_col) grain else n, limit);
    }

    fn tiled(batches: usize, m: usize, n: usize, rows: usize, cols: usize, limit: usize) Schedule {
        const across = (n - 1) / cols + 1;
        const tiles = ((m - 1) / rows + 1) * across;
        return .{
            .workers = @min(limit, batches * tiles),
            .tile_rows = rows,
            .tile_cols = cols,
            .across = across,
            .tiles = tiles,
            .units = batches * tiles,
        };
    }

    pub fn isGrid(self: Schedule) bool {
        return self.across > 1 and self.tiles > self.across;
    }

    pub fn origin(self: Schedule, unit: usize) struct { batch: usize, row: usize, col: usize } {
        const tile = unit % self.tiles;
        return .{
            .batch = unit / self.tiles,
            .row = tile / self.across * self.tile_rows,
            .col = tile % self.across * self.tile_cols,
        };
    }

    pub fn alternate(self: Schedule, batches: usize, m: usize, n: usize, nr: usize) Schedule {
        if (self.workers <= batches) return self;
        return partition(batches, m, n, nr, self.across == 1, self.workers, (self.workers - 1) / batches + 1);
    }
};

test "small direct kernels distribute whole column panels across batches" {
    const tiny = Schedule.init(1, 8, 16, 8, 16, .stream, true);
    try std.testing.expectEqual(1, tiny.workers);
    const small = Schedule.split(1, 64, 64, 16, false, true, 4);
    try std.testing.expect(small.across > 1 and small.tile_cols == 16 and small.units == 4);
    const batch = Schedule.split(2, 64, 64, 16, false, true, 8);
    try std.testing.expect(batch.across > 1 and batch.tiles == 4 and batch.units == 8);
}

test "tiny batches share claims while independent large batches remain stealable" {
    const many = Schedule.init(1025, 16, 16, 16, 16, .stream, true);
    try std.testing.expect(many.tiles == 1 and many.batch_grain > 1);
    try std.testing.expect((many.units - 1) * many.batch_grain < 1025);
    try std.testing.expect(many.units * many.batch_grain >= 1025);
    try std.testing.expectEqual(many, many.alternate(1025, 16, 16, 16));
    const batch = Schedule.init(64, 128, 128, 128, 16, .stream, false);
    try std.testing.expectEqual(64, batch.units);
}

test "aligned columns use balanced groups and alternatives change the partition axis" {
    const square = Schedule.split(1, 1024, 1024, 16, false, false, 8);
    try std.testing.expect(square.across > 1 and square.tile_cols == 64 and square.units == 16);
    const alt = square.alternate(1, 1024, 1024, 16);
    try std.testing.expect(alt.across == 1 and alt.tile_rows % mr == 0 and alt.workers == 8);
    const wide = Schedule.split(1, 64, 1025, 16, false, false, 8);
    try std.testing.expect(wide.across > 1 and wide.units > wide.workers and wide.tile_cols % 16 == 0);
    const tall = Schedule.split(1, 1025, 64, 16, true, false, 8);
    try std.testing.expect(tall.across == 1 and tall.units > tall.workers and tall.tile_rows % mr == 0);
}

test "hybrid grid covers partial rows and columns exactly once" {
    for ([_][2]usize{ .{ 257, 263 }, .{ 512, 512 }, .{ 773, 997 }, .{ 1031, 1029 } }) |shape| {
        const m, const n = shape;
        const grid = Schedule.hybrid(m, n, 24, false);
        try std.testing.expect(grid.isGrid());
        try std.testing.expectEqual(24, grid.workers);
        try std.testing.expectEqual(0, grid.tile_rows % mr);
        try std.testing.expectEqual(0, grid.tile_cols % 16);
        var covered: usize = 0;
        var row: usize = 0;
        var col: usize = 0;
        for (0..grid.units) |unit| {
            const start = grid.origin(unit);
            try std.testing.expect(start.batch == 0 and start.row == row and start.col == col);
            const rows = @min(grid.tile_rows, m - row);
            const cols = @min(grid.tile_cols, n - col);
            covered += rows * cols;
            col += cols;
            if (col == n) {
                row += rows;
                col = 0;
            }
        }
        try std.testing.expectEqual(m * n, covered);
    }
}
