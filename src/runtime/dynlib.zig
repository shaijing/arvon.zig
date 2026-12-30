//! Typed lookup for POSIX libraries opened by the runtime.
const std = @import("std");

pub fn lookup(handle: *anyopaque, comptime T: type, name: [*:0]const u8) ?T {
    const address = @call(.never_tail, std.c.dlsym, .{ handle, name }) orelse return null;
    return @ptrCast(@alignCast(address));
}
