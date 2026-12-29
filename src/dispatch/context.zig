//! Python tracers own transform frames. Native redispatch only consumes
//! precision and recording policies before reaching the resolved backend.
const std = @import("std");
pub const Transform = enum { batch, jvp, vjp, transpose, jet };
pub const Key = enum { autocast, autograd };
pub const DispatchKeySet = std.EnumSet(Key);

pub const Cursor = struct {
    keys: DispatchKeySet = .{},

    pub fn init(cast: bool, grad: bool) Cursor {
        var cursor: Cursor = .{};
        if (cast) cursor.keys.insert(.autocast);
        if (grad) cursor.keys.insert(.autograd);
        return cursor;
    }

    pub fn next(self: *Cursor) ?Key {
        inline for (.{ Key.autocast, Key.autograd }) |key| {
            if (self.keys.contains(key)) {
                self.keys.remove(key);
                return key;
            }
        }
        return null;
    }
};

test "policy order is independent across redispatch branches" {
    var cursor = Cursor.init(true, true);
    try std.testing.expectEqual(Key.autocast, cursor.next().?);
    var sibling = cursor;
    try std.testing.expectEqual(Key.autograd, cursor.next().?);
    try std.testing.expect(cursor.next() == null);
    try std.testing.expectEqual(Key.autograd, sibling.next().?);
    var plain = Cursor.init(false, false);
    try std.testing.expect(plain.next() == null);
}
