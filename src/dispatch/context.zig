//! A dispatch cursor is a value. Branches of a JVP can share the parent
//! cursor without masking each other's transforms or mutating global state.
const std = @import("std");
const ids = @import("operator.zig");
pub const Key = enum { batch, jvp, vjp, transpose, jet, autocast, autograd, cpu, cuda, metal };
pub const DispatchKeySet = std.EnumSet(Key);
pub const Transform = enum { batch, jvp, vjp, transpose, jet };
pub const Frame = struct { transform: Transform, level: usize };
pub const Cursor = struct {
    frames: []const Frame,
    keys: DispatchKeySet,

    pub fn init(frames: []const Frame, cast: bool, grad: bool, backend: ids.Backend) Cursor {
        var keys = DispatchKeySet.initOne(switch (backend) {
            .cpu => .cpu,
            .cuda => .cuda,
            .metal => .metal,
        });
        if (cast) keys.insert(.autocast);
        if (grad) keys.insert(.autograd);
        for (frames) |f| keys.insert(frameKey(f.transform));
        return .{ .frames = frames, .keys = keys };
    }

    fn frameKey(t: Transform) Key {
        return switch (t) {
            inline else => |k| @field(Key, @tagName(k)),
        };
    }
    pub fn isPlainEager(self: Cursor) bool {
        return self.frames.len == 0 and !self.keys.contains(.autocast) and !self.keys.contains(.autograd);
    }
    pub fn current(self: Cursor) Key {
        if (self.frames.len > 0) return frameKey(self.frames[self.frames.len - 1].transform);
        inline for (.{ Key.autocast, Key.autograd, Key.cpu, Key.cuda, Key.metal }) |key| {
            if (self.keys.contains(key)) return key;
        }
        unreachable;
    }
    pub fn parent(self: Cursor) Cursor {
        const key = self.current();
        var next = self;
        if (self.frames.len > 0) {
            next.frames = self.frames[0 .. self.frames.len - 1];
            for (next.frames) |f| if (frameKey(f.transform) == key) return next;
        } else std.debug.assert(key == .autocast or key == .autograd);
        next.keys.remove(key);
        return next;
    }
};

test "nested frames survive repeated keys and sibling redispatch" {
    const cursor = Cursor.init(&.{ .{ .level = 1, .transform = .batch }, .{ .level = 2, .transform = .jvp }, .{ .level = 3, .transform = .batch } }, true, true, .cuda);
    try std.testing.expectEqual(Key.batch, cursor.current());
    const p = cursor.parent();
    try std.testing.expectEqual(Key.jvp, p.current());
    try std.testing.expectEqual(Key.batch, p.parent().current());
    try std.testing.expectEqual(Key.autocast, p.parent().parent().current());
    try std.testing.expectEqual(Key.autograd, p.parent().parent().parent().current());
    try std.testing.expectEqual(Key.cuda, p.parent().parent().parent().parent().current());
    try std.testing.expectEqual(Key.jvp, p.current());
}
