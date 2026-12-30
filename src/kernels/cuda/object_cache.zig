//! Host-side metadata attached to an exclusively leased vendor handle.
//! The list lock protects attachment only. A lease serializes accesses to
//! its own LRU, including destruction before the library handle is retired.
const std = @import("std");
const cuda = @import("../../runtime/cuda.zig");
const allocator = @import("../../allocator.zig").allocator;
const Handle = *anyopaque;
const Error = @import("../../dispatch/kernel_api.zig").KernelError;

pub fn Cache(comptime Key: type, comptime destroy: fn (Key, Handle) void) type {
    return struct {
        const Self = @This();
        const Entry = struct { key: Key, object: Handle };
        var first: ?*Self = null;
        var lock: std.atomic.Mutex = .unlocked;

        owner: Handle,
        next: ?*Self,
        entries: [16]Entry = undefined,
        count: usize = 0,

        pub fn forHandle(owner: Handle) Error!*Self {
            while (!lock.tryLock()) std.atomic.spinLoopHint();
            defer lock.unlock();
            var node = first;
            while (node) |item| : (node = item.next) {
                if (item.owner == owner) return item;
            }
            if (cuda.isCapturing()) return error.InvalidOperation;
            const item = try allocator.create(Self);
            item.* = .{ .owner = owner, .next = first };
            first = item;
            return item;
        }

        pub fn clearHandle(owner: Handle) void {
            while (!lock.tryLock()) std.atomic.spinLoopHint();
            var link = &first;
            while (link.*) |item| : (link = &item.next) {
                if (item.owner != owner) continue;
                link.* = item.next;
                lock.unlock();
                for (item.entries[0..item.count]) |entry| destroy(entry.key, entry.object);
                allocator.destroy(item);
                return;
            }
            lock.unlock();
        }

        /// Callers create missing objects only after capture has been ruled out.
        pub fn get(self: *Self, key: Key) Error!?Handle {
            for (self.entries[0..self.count], 0..) |entry, i| {
                if (!std.meta.eql(entry.key, key)) continue;
                const found = entry;
                @memmove(self.entries[1..][0..i], self.entries[0..i]);
                self.entries[0] = found;
                return found.object;
            }
            if (cuda.isCapturing()) return error.InvalidOperation;
            return null;
        }

        pub fn insert(self: *Self, key: Key, object: Handle) void {
            if (self.count == self.entries.len) {
                self.count -= 1;
                const last = self.entries[self.count];
                destroy(last.key, last.object);
            }
            @memmove(self.entries[1..][0..self.count], self.entries[0..self.count]);
            self.entries[0] = .{ .key = key, .object = object };
            self.count += 1;
        }
    };
}

test "LRU hits protect recently borrowed objects and owners retire independently" {
    const Objects = struct {
        fn release(_: usize, object: Handle) void {
            const count: *u8 = @ptrCast(object);
            count.* += 1;
        }
    };
    const TestCache = Cache(usize, Objects.release);
    var first_owner: u8 = 0;
    var second_owner: u8 = 0;
    var retired: [18]u8 = @splat(0);
    const a = try TestCache.forHandle(&first_owner);
    defer TestCache.clearHandle(&first_owner);
    const b = try TestCache.forHandle(&second_owner);
    defer TestCache.clearHandle(&second_owner);
    try std.testing.expect(a != b);
    for (0..16) |i| a.insert(i, &retired[i]);
    b.insert(0, &retired[17]);
    try std.testing.expect((try a.get(0)).? == @as(Handle, &retired[0]));
    a.insert(16, &retired[16]);
    try std.testing.expectEqual(1, retired[1]);
    try std.testing.expectEqual(null, try a.get(1));
    try std.testing.expectEqual(0, retired[0]);
    TestCache.clearHandle(&first_owner);
    try std.testing.expect(std.mem.allEqual(u8, retired[0..17], 1));
    try std.testing.expectEqual(0, retired[17]);
}
