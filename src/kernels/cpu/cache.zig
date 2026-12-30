//! Cache sizes are hints only. Keep a conservative fallback for machines
//! without Linux sysfs, and publish all three sizes in a single atomic word.
const std = @import("std");
const builtin = @import("builtin");
const Cache = packed struct(u32) { l1_kib: u8 = 32, l2_kib: u16 = 512, l3_mib: u8 = 0 };
var cached = std.atomic.Value(u32).init(0);

fn read(comptime path: [:0]const u8, bytes: []u8) []const u8 {
    const linux = std.os.linux;
    const fd = linux.open(path, .{ .CLOEXEC = true }, 0);
    if (linux.errno(fd) != .SUCCESS) return "";
    defer _ = linux.close(@intCast(fd));
    const n = linux.read(@intCast(fd), bytes.ptr, bytes.len);
    if (n > bytes.len) return "";
    return std.mem.trim(u8, bytes[0..n], " \n");
}

fn detect() Cache {
    var result: Cache = .{};
    if (builtin.os.tag != .linux) return result;
    var buf: [32]u8 = undefined;
    inline for (0..4) |index| {
        const base = std.fmt.comptimePrint("/sys/devices/system/cpu/cpu0/cache/index{d}/", .{index});
        const kind = read(base ++ "type", &buf);
        if (std.mem.eql(u8, kind, "Data") or std.mem.eql(u8, kind, "Unified")) {
            const level = std.fmt.parseInt(u8, read(base ++ "level", &buf), 10) catch 0;
            const size = read(base ++ "size", &buf);
            if (std.mem.endsWith(u8, size, "K")) {
                const kib = std.fmt.parseInt(u32, size[0 .. size.len - 1], 10) catch 0;
                if (level == 1 and kib > 0) result.l1_kib = @intCast(@min(255, kib));
                if (level == 2 and kib > 0) result.l2_kib = @intCast(@min(65535, kib));
                if (level == 3) result.l3_mib = @intCast(@min(255, kib / 1024));
            }
        }
    }
    return result;
}

pub const mr = 6;
pub const max_kc = 256;
pub const max_mc = 384;

pub const Blocks = struct {
    mc: usize,
    kc: usize,

    // Spread K over the same number of panels to avoid a very short
    // final update. Preserve aligned panel starts and the scratch budget.
    pub fn depth(self: Blocks, k: usize, shorter: bool) usize {
        const limit = if (shorter) @max(32, @min(self.kc, k) / 64 * 32) else self.kc;
        if (k <= limit) return k;
        const count = (k - 1) / limit + 1;
        return std.mem.alignForward(usize, (k - 1) / count + 1, 16);
    }

    // Leave room for the f32 accumulator block alongside the widened A.
    pub fn halfRows(self: Blocks) usize {
        return self.mc / (2 * mr) * mr;
    }
};

fn choose(cache: Cache, row_bytes: usize, scalar_bytes: usize) Blocks {
    // Reserve at least half of L1 for A, the destination and other data.
    const budget = @as(usize, cache.l1_kib) * 512;
    const kc = std.math.clamp(budget / row_bytes / 32 * 32, 32, max_kc);
    const rows = @as(usize, cache.l2_kib) * 512 / (kc * scalar_bytes);
    return .{ .mc = std.math.clamp(rows / mr * mr, 48, max_mc), .kc = kc };
}

fn current() Cache {
    var raw = cached.load(.monotonic);
    if (raw == 0) {
        raw = @bitCast(detect());
        cached.store(raw, .monotonic);
    }
    return @bitCast(raw);
}

pub fn blocks(row_bytes: usize, scalar_bytes: usize) Blocks {
    return choose(current(), row_bytes, scalar_bytes);
}

pub fn columnBlock(b: Blocks, nr: usize, scalar_bytes: usize, workers: usize) usize {
    return columns(current(), b, nr, scalar_bytes, workers);
}

fn columns(cache: Cache, b: Blocks, nr: usize, scalar_bytes: usize, workers: usize) usize {
    // Retain C across depth passes in the half of L2 left by A. Budget
    // half the shared L3 for concurrent A, B and C working sets, counting
    // replicated reads conservatively even when threads share B.
    var n = @as(usize, cache.l2_kib) * 512 / (b.mc * scalar_bytes);
    if (cache.l3_mib != 0) {
        const elements = (@as(usize, cache.l3_mib) << 19) / (workers * scalar_bytes);
        n = @min(n, (elements -| b.mc * b.kc) / (b.mc + b.kc));
    }
    // Keep a few panels per pass and avoid skinny tails on common sizes.
    return nr * std.math.floorPowerOfTwo(usize, @max(4, n / nr));
}

test "cache budgets scale with panel width and element size" {
    const small = Cache{ .l1_kib = 16, .l2_kib = 128 };
    const large = Cache{ .l1_kib = 64, .l2_kib = 2048 };
    try std.testing.expectEqual(Blocks{ .mc = 126, .kc = 128 }, choose(small, 64, 4));
    try std.testing.expectEqual(Blocks{ .mc = 384, .kc = 256 }, choose(large, 64, 4));
    try std.testing.expectEqual(@as(usize, 128), choose(.{}, 128, 4).kc);
    try std.testing.expect(choose(.{}, 64, 8).mc < choose(.{}, 64, 4).mc);
}

test "column blocks fit local C and adapt to the shared cache budget" {
    const cache = Cache{ .l1_kib = 48, .l2_kib = 3072, .l3_mib = 36 };
    const b = choose(cache, 64, 4);
    try std.testing.expectEqual(1024, columns(cache, b, 16, 4, 1));
    try std.testing.expectEqual(512, columns(cache, b, 16, 4, 8));
    try std.testing.expectEqual(256, columns(cache, b, 8, 8, 8));
    try std.testing.expectEqual(1024, columns(.{ .l2_kib = 3072 }, b, 16, 4, 8));
    try std.testing.expectEqual(64, columns(.{ .l3_mib = 1 }, b, 16, 4, 32));
}

test "depth balancing preserves panel count, alignment and scratch bounds" {
    for ([_]usize{ 32, 96, 192, max_kc }) |kc| {
        const b = Blocks{ .mc = 96, .kc = kc };
        for (1..4 * kc + 1) |k| {
            for ([_]bool{ false, true }) |shorter| {
                const limit = if (shorter) @max(32, @min(kc, k) / 64 * 32) else kc;
                const size = b.depth(k, shorter);
                try std.testing.expect(size <= limit and size <= k);
                try std.testing.expect(size == k or size % 16 == 0);
                try std.testing.expectEqual((k - 1) / limit, (k - 1) / size);
            }
        }
    }
}
