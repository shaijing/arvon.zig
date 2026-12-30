//! Derive the backend from storage and validate explicit requests.
const std = @import("std");
const ids = @import("primitive.zig");
const Location = @import("../core/resource.zig").DeviceLocation;

pub fn resolve(input: ?Location, other: ?Location, output: ?Location, request: ids.DispatchKey) !Location {
    const location = input orelse other orelse .cpu;
    if (other) |rhs| if (!location.eql(rhs)) return error.DeviceMismatch;
    if (output) |dst| if (!location.eql(dst)) return error.DeviceMismatch;
    const natural = location.backend();
    const backend: ids.Backend = switch (request) {
        .auto, .meta => natural,
        .cpu => .cpu,
        .cuda => .cuda,
        .metal => .metal,
    };
    if (backend != natural) return error.DeviceMismatch;
    return location;
}

test "device resolution respects ordinal, weak operands and explicit backends" {
    try std.testing.expectEqual(ids.Backend.cuda, (try resolve(null, .{ .cuda = 1 }, null, .auto)).backend());
    try std.testing.expectError(error.DeviceMismatch, resolve(.cpu, .cpu, null, .cuda));
    try std.testing.expectError(error.DeviceMismatch, resolve(.{ .cuda = 0 }, .{ .cuda = 1 }, null, .auto));
    try std.testing.expectError(error.DeviceMismatch, resolve(.{ .cuda = 0 }, null, .cpu, .auto));
}
