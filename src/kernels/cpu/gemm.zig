//! CPU GEMM. Each worker owns complete output tiles, including the entire
//! reduction over K. No shared partial sums or cross-thread reductions.
const std = @import("std");
const small = @import("small.zig");
const tune = @import("tune.zig");
const avx2 = @import("avx2.zig");
const isa = @import("isa.zig");
const builtin = @import("builtin");
const cache = @import("cache.zig");
const half = @import("half.zig");
const Schedule = @import("schedule.zig").Schedule;
const Shared = @import("panels.zig").Shared;
const parallel = @import("parallel.zig");
const Plan = @import("../../ops/matmul.zig").Plan;

const mr = cache.mr;
const max_kc = cache.max_kc;
const max_mc = cache.max_mc;

const Matrix = struct {
    data: [*]const u8,
    row_step: isize,
    left_step: isize,
    cols: usize,
};

pub fn run(comptime T: type, plan: *const Plan, inputs: [2][*]const u8, out: [*]align(1) T) bool {
    const low = @sizeOf(T) == 2;
    const Acc = if (low) f32 else T;
    const lanes = comptime isa.vectorLength(Acc) orelse return false;
    if (plan.cols < lanes) return false;
    const K = Kernel(Acc, lanes, isa.has_bf16 and T == @import("../../bfloat16.zig").BFloat16);
    // Pack a transposed A once per row block instead of gathering it for
    // each column panel. Row tasks can then reuse it across the whole block.
    const transpose_a = isa.has_avx2 and plan.row_step == @sizeOf(T) and
        plan.left_step != @sizeOf(T) and plan.rows >= lanes and plan.inner >= lanes;
    const dense = small.eligible(T, plan);
    const batches = plan.left.len();
    var direct = dense and @max(plan.rows, plan.cols, plan.inner) <= @as(usize, if (T == f64) 128 else 192);
    var schedule = Schedule.init(batches, plan.rows, plan.cols, plan.inner, K.nr, low or transpose_a, direct);
    const trial = if (dense) tune.begin(plan, schedule.workers, direct) else tune.Trial{};
    if (trial.choice == .opposite_axis) schedule = schedule.alternate(batches, plan.rows, plan.cols, K.nr);
    if (trial.choice == .pack_rhs) direct = false;
    if (!low and direct and schedule.workers == 1) {
        for (0..batches) |batch| small.run(T, plan, inputs, out, batch, 0, 0, plan.rows, plan.cols);
        trial.finish();
        return true;
    }
    const blocks = cache.blocks(K.nr * @sizeOf(Acc), @sizeOf(Acc));
    const mc = @min(if (low) blocks.halfRows() else blocks.mc, plan.rows);
    const nc = if (low)
        @min(256, plan.cols)
    else if (transpose_a or direct)
        plan.cols
    else
        @min(plan.cols, cache.columnBlock(blocks, K.nr, @sizeOf(Acc), schedule.workers));
    const kc = if (trial.choice == .shorter_depth) @max(32, @min(blocks.kc, plan.inner) / 64 * 32) else @min(blocks.kc, plan.inner);
    const elements = if (low) mc * (kc + nc) else if (transpose_a) mc * kc else 0;
    // Keep workers on separate cache lines even for odd matrix dimensions.
    const scratch_len = std.mem.alignForward(usize, elements, 64 / @sizeOf(Acc));
    var submission: parallel.Submission = if (schedule.workers > 1 or scratch_len > 0) .begin() else .{};
    defer submission.end();
    const contended = schedule.workers > 1 and submission.pid == null;
    if (contended) schedule.workers = 1;
    const count = schedule.workers;
    // Reserve all slices before writing output so failure still permits a
    // scalar fallback. The shared B area is optional and repacked each call.
    const scratch = submission.buffers().per_worker.reserve(Acc, count * scratch_len) catch return false;
    const prefetch = trial.choice == .prefetch;
    const shared = if (direct) null else Shared(T, K).prepare(&submission, plan, inputs[1], schedule, mc, prefetch);
    const job = Job(T, K){
        .shared = shared,
        .direct = direct,
        .prefetch = prefetch,
        .transpose_a = transpose_a,
        .plan = plan,
        .inputs = inputs,
        .out = out,
        .mc = mc,
        .nc = nc,
        .kc = kc,
        .schedule = schedule,
        .scratch = scratch,
        .scratch_len = scratch_len,
    };
    submission.dynamic(schedule.units, count, &job, Job(T, K).execute) catch unreachable;
    if (!contended) trial.finish();
    return true;
}

fn Job(comptime T: type, comptime K: type) type {
    const low = @sizeOf(T) == 2;
    const Acc = if (low) f32 else T;
    return struct {
        plan: *const Plan,
        inputs: [2][*]const u8,
        out: [*]align(1) T,
        mc: usize,
        nc: usize,
        kc: usize,
        schedule: Schedule,
        transpose_a: bool,
        direct: bool,
        prefetch: bool,
        shared: ?Shared(T, K),
        scratch: []Acc,
        scratch_len: usize,

        fn execute(raw: *const anyopaque, worker: usize, first: usize, stop: usize) parallel.Error!void {
            const self: *const @This() = @ptrCast(@alignCast(raw));
            const p = self.plan;
            var unit = first * self.schedule.batch_grain;
            const end_unit = @min(stop *| self.schedule.batch_grain, p.left.len() * self.schedule.stripes);
            const scratch = self.scratch[worker * self.scratch_len ..][0..self.scratch_len];
            while (unit < end_unit) {
                const batch = unit / self.schedule.stripes;
                const offset = unit % self.schedule.stripes;
                const take = @min(end_unit - unit, self.schedule.stripes - offset);
                const start = offset * self.schedule.grain;
                const end = (offset + take) * self.schedule.grain;
                const row_end = if (self.schedule.by_col) p.rows else @min(end, p.rows);
                const col_end = if (self.schedule.by_col) @min(end, p.cols) else p.cols;
                var row: usize = if (self.schedule.by_col) 0 else start;
                while (row < row_end) : (row += self.mc) {
                    var col: usize = if (self.schedule.by_col) start else 0;
                    while (col < col_end) : (col += self.nc) {
                        self.block(batch, row, col, @min(self.mc, row_end - row), @min(self.nc, col_end - col), scratch);
                    }
                }
                unit += take;
            }
        }

        fn block(
            self: *const @This(),
            batch: usize,
            row: usize,
            col: usize,
            m: usize,
            n: usize,
            scratch: []Acc,
        ) void {
            const p = self.plan;
            if (!low and self.direct) return small.run(T, p, self.inputs, self.out, batch, row, col, m, n);
            const a = p.left.position(batch) + @as(isize, @intCast(row)) * p.row_step;
            const b = p.right.position(batch) + @as(isize, @intCast(col)) * p.col_step;
            const dst = self.out + (batch * p.rows + row) * p.cols + col;
            // Scratch holds a packed A block followed by the f32 output
            // block. Keep C alive across every depth slice.
            const c = if (low) scratch[m * self.kc ..].ptr else dst;
            var depth: usize = 0;
            while (depth < p.inner) : (depth += self.kc) {
                const size = @min(self.kc, p.inner - depth);
                const base = a + @as(isize, @intCast(depth)) * p.left_step;
                const pack_a = low or self.transpose_a;
                const mat = if (pack_a) blk: {
                    if (isa.has_avx2 and self.transpose_a) {
                        avx2.pack(T, Acc, scratch.ptr, size, m, size, self.inputs[0], base, p.left_step);
                    } else if (low) {
                        for (0..m) |i| {
                            half.widen(T, scratch[i * size ..][0..size], self.inputs[0], base + @as(isize, @intCast(i)) * p.row_step, p.left_step);
                        }
                    } else unreachable;
                    break :blk Matrix{ .data = @ptrCast(scratch.ptr), .row_step = @intCast(size * @sizeOf(Acc)), .left_step = @sizeOf(Acc), .cols = if (low) n else p.cols };
                } else Matrix{ .data = self.inputs[0], .row_step = p.row_step, .left_step = p.left_step, .cols = p.cols };
                var j: usize = 0;
                while (j < n) : (j += K.nr) {
                    const width = @min(K.nr, n - j);
                    const offset = b + @as(isize, @intCast(depth)) * p.right_step + @as(isize, @intCast(j)) * p.col_step;
                    var panel: [max_kc * K.nr]Acc align(64) = undefined;
                    const rhs = if (self.shared) |*buf| buf.at(batch, col + j, depth) else blk: {
                        K.pack(T, &panel, self.inputs[1], offset, p.right_step, p.col_step, size, width, self.prefetch);
                        break :blk &panel;
                    };
                    K.update(mat, if (pack_a) 0 else base, rhs, c + j, m, depth != 0, size, width);
                }
            }
            if (low) for (0..m) |i| half.narrow(T, dst + i * p.cols, c[i * n ..][0..n]);
        }
    };
}

fn Kernel(comptime T: type, comptime lanes: usize, comptime bf16: bool) type {
    const V = @Vector(lanes, T);
    const cpu = builtin.cpu;
    const fused = (cpu.arch.isX86() and cpu.has(.x86, .fma)) or
        (cpu.arch.isAARCH64() and cpu.has(.aarch64, .neon));
    return struct {
        pub const nr = 2 * lanes;

        fn gather(dst: []T, src: [*]const u8, offset: isize, stride: isize) void {
            for (dst, 0..) |*value, j| {
                const pos = offset + @as(isize, @intCast(j)) * stride;
                value.* = @as(*align(1) const T, @ptrCast(src + @as(usize, @intCast(pos)))).*;
            }
        }

        pub fn pack(comptime Input: type, dst: [*]T, src: [*]const u8, offset: isize, rs: isize, cs: isize, size: usize, width: usize, prefetch: bool) void {
            if (isa.has_avx2 and rs == @sizeOf(Input) and cs != @sizeOf(Input) and size >= lanes and width >= lanes)
                return avx2.pack(Input, T, dst, nr, size, width, src, offset, cs);
            // A large row stride defeats sequential hardware prefetch.
            // Hint only valid future rows of a full, contiguous B panel.
            if (prefetch and Input == T and cs == @sizeOf(T) and width == nr and rs >= 1024 and size >= 64) {
                const ahead = 8;
                for (0..size) |k| {
                    const row = src + @as(usize, @intCast(offset + @as(isize, @intCast(k)) * rs));
                    if (k + ahead < size) @prefetch(row + ahead * @as(usize, @intCast(rs)), .{ .locality = 1 });
                    @memcpy(dst[k * nr ..][0..nr], @as(*align(1) const [nr]T, @ptrCast(row)));
                }
                return;
            }
            for (0..size) |k| {
                const base = offset + @as(isize, @intCast(k)) * rs;
                const row = dst[k * nr ..][0..nr];
                if (Input != T) {
                    half.widen(Input, row[0..width], src, base, cs);
                } else if (cs == @sizeOf(T)) {
                    const p: [*]align(1) const T = @ptrCast(src + @as(usize, @intCast(base)));
                    if (width == nr) {
                        @memcpy(row, p[0..nr]);
                        continue;
                    }
                    @memcpy(row[0..width], p[0..width]);
                } else {
                    gather(row[0..width], src, base, cs);
                }
                @memset(row[width..], 0);
            }
        }

        fn update(
            plan: Matrix,
            a: isize,
            panel: [*]align(64) const T,
            c: [*]align(1) T,
            end: usize,
            accumulate: bool,
            size: usize,
            width: usize,
        ) void {
            const safe_rhs = if (bf16) isa.safeForDot(panel[0 .. size * nr]) else false;
            var i: usize = 0;
            while (i < end) : (i += mr) {
                var rows: [mr][*]align(1) const T = undefined;
                var gathered: [mr][max_kc]T = undefined;
                const count = @min(mr, end - i);
                for (0..count) |r| {
                    const start = a + @as(isize, @intCast(i + r)) * plan.row_step;
                    if (plan.left_step == @sizeOf(T)) {
                        rows[r] = @ptrCast(plan.data + @as(usize, @intCast(start)));
                    } else {
                        // Only gather when A cannot be streamed along K.
                        gather(gathered[r][0..size], plan.data, start, plan.left_step);
                        rows[r] = &gathered[r];
                    }
                }
                switch (count) {
                    inline 1...mr => |n| tile(n, &rows, panel, c + i * plan.cols, plan.cols, size, width, accumulate, safe_rhs),
                    else => unreachable,
                }
            }
        }

        // Keep one independent accumulator per output vector. Only the
        // final column tile needs bounded loads/stores for partial vectors.
        fn tile(
            comptime n: usize,
            rows: *const [mr][*]align(1) const T,
            panel: [*]align(64) const T,
            c: [*]align(1) T,
            ldc: usize,
            size: usize,
            width: usize,
            accumulate: bool,
            safe_rhs: bool,
        ) void {
            var acc: [n][2]V = @splat(@splat(@splat(0)));
            if (isa.has_avx2 and width == nr) {
                if (accumulate) {
                    inline for (0..n) |r| acc[r] = @as(*align(1) const [2]V, @ptrCast(c + r * ldc)).*;
                }
            } else if (accumulate) {
                inline for (0..n) |r| {
                    const values: *[nr]T = @ptrCast(&acc[r]);
                    @memcpy(values[0..width], c[r * ldc ..][0..width]);
                }
            }
            if (bf16) {
                isa.bf16Tile(n, rows, panel, size, &acc, safe_rhs);
            } else {
                const b: [*]const [2]V = @ptrCast(panel);
                for (0..size) |k| {
                    const rhs = b[k];
                    inline for (0..n) |r| {
                        const x: V = @splat(rows[r][k]);
                        inline for (0..2) |j| {
                            acc[r][j] = if (fused) @mulAdd(V, x, rhs[j], acc[r][j]) else x * rhs[j] + acc[r][j];
                        }
                    }
                }
            }
            if (isa.has_avx2 and width == nr) {
                inline for (0..n) |r| @as(*align(1) [2]V, @ptrCast(c + r * ldc)).* = acc[r];
                return;
            }
            inline for (0..n) |r| {
                const values: *const [nr]T = @ptrCast(&acc[r]);
                @memcpy(c[r * ldc ..][0..width], values[0..width]);
            }
        }
    };
}

test "packed GEMM covers row, depth and vector tails across blocks" {
    defer parallel.shutdown();
    const DType = @import("../../dtype.zig").DType;
    const Layout = @import("../../core/layout.zig").Layout;
    inline for (.{ DType.float32, DType.float64 }) |dtype| {
        const T = dtype.Type();
        const lanes = comptime isa.vectorLength(T) orelse return error.SkipZigTest;
        const n = 2 * lanes + 1;
        // Broadcast both inputs along K without allocating large fixtures.
        var x: [max_mc + 1]T = undefined;
        var y: [n]T = undefined;
        for (&x, 0..) |*v, i| v.* = @floatFromInt(i % 13);
        for (&y, 0..) |*v, i| v.* = @floatFromInt(i % 7);
        const left = Layout.dense(dtype, &.{ max_mc + 1, 1 }, null);
        const right = Layout.vector(dtype, n);
        const plan = try Plan.init(left.broadcastTo(&.{ max_mc + 1, max_kc + 1 }, null).?, right.broadcastTo(&.{ max_kc + 1, n }, null).?, null);
        var out: [x.len * n]T = @splat(std.math.nan(T));
        try std.testing.expect(run(T, &plan, .{ std.mem.sliceAsBytes(&x).ptr, std.mem.sliceAsBytes(&y).ptr }, &out));
        for (x, 0..) |a, i| {
            for (y, 0..) |b, j| try std.testing.expectEqual(a * b * (max_kc + 1), out[i * n + j]);
        }
    }
}

test "shared right panels are padded, batch-specific and bounded" {
    const Layout = @import("../../core/layout.zig").Layout;
    const K = Kernel(f32, 8, false);
    const Packed = Shared(f32, K);
    defer parallel.shutdown();
    var submission = parallel.Submission.begin();
    defer submission.end();

    // The B view is [2, 3, 17] with a non-unit column stride.
    var values: [2 * 17 * 3]f32 = undefined;
    for (&values, 0..) |*x, i| x.* = @floatFromInt(i);
    const right = Layout.dense(.float32, &.{ 2, 17, 3 }, null).transpose(1, 2, null);
    const scalar = Layout.vector(.float32, 1);
    const left = scalar.broadcastTo(&.{ 2, 96, 3 }, null).?;
    const plan = try Plan.init(left, right, null);
    const schedule = Schedule{ .workers = 4, .by_col = false, .grain = 24, .stripes = 4, .units = 8 };
    const shared = Packed.prepare(&submission, &plan, std.mem.sliceAsBytes(&values).ptr, schedule, 96, false) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(f32, 48), shared.at(0, 16, 0)[0]);
    try std.testing.expectEqual(@as(f32, 99), shared.at(1, 16, 0)[0]);
    try std.testing.expectEqual(@as(f32, 101), shared.at(1, 16, 0)[2 * K.nr]);
    try std.testing.expectEqual(@as(f32, 0), shared.at(1, 16, 0)[1]);

    values[0] = 123;
    const repeated = try Plan.init(left, right.select(0, 0, null), null);
    const reused = Packed.prepare(&submission, &repeated, std.mem.sliceAsBytes(&values).ptr, schedule, 96, false) orelse return error.TestUnexpectedResult;
    try std.testing.expect(reused.data.ptr == shared.data.ptr);
    try std.testing.expectEqual(@as(f32, 123), reused.at(0, 0, 0)[0]);
    try std.testing.expect(reused.at(0, 0, 0) == reused.at(1, 0, 0));
    const big = try Plan.init(scalar.broadcastTo(&.{ 2, 96, 4096 }, null).?, scalar.broadcastTo(&.{ 4096, 1024 }, null).?, null);
    try std.testing.expect(Packed.prepare(&submission, &big, std.mem.sliceAsBytes(&values).ptr, schedule, 96, false) == null);
}
