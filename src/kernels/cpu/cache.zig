//! Cache sizes are hints only. Keep a conservative fallback for machines
//! without Linux sysfs, and publish both sizes in a single atomic word.
const std = @import("std");
const builtin = @import("builtin");
const Cache = packed struct(u32) { l1_kib: u16 = 32, l2_kib: u16 = 512 };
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
                const kib = std.fmt.parseInt(u16, size[0 .. size.len - 1], 10) catch 0;
                if (level == 1 and kib > 0) result.l1_kib = kib;
                if (level == 2 and kib > 0) result.l2_kib = kib;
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

pub fn blocks(row_bytes: usize, scalar_bytes: usize) Blocks {
    var raw = cached.load(.monotonic);
    if (raw == 0) {
        raw = @bitCast(detect());
        cached.store(raw, .monotonic);
    }
    return choose(@bitCast(raw), row_bytes, scalar_bytes);
}

test "cache budgets scale with panel width and element size" {
    const small = Cache{ .l1_kib = 16, .l2_kib = 128 };
    const large = Cache{ .l1_kib = 64, .l2_kib = 2048 };
    try std.testing.expectEqual(Blocks{ .mc = 126, .kc = 128 }, choose(small, 64, 4));
    try std.testing.expectEqual(Blocks{ .mc = 384, .kc = 256 }, choose(large, 64, 4));
    try std.testing.expectEqual(@as(usize, 128), choose(.{}, 128, 4).kc);
    try std.testing.expect(choose(.{}, 64, 8).mc < choose(.{}, 64, 4).mc);
}
