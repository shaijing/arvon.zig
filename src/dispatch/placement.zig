//! Derive the backend from storage and validate explicit requests.
const std = @import("std");
const ids = @import("primitive.zig");
const Location = @import("../core/resource.zig").DeviceLocation;

pub fn resolve(inputs: []const ?Location, output: ?Location, request: ids.DispatchKey) !Location {
    var found: ?Location = null;
    for (inputs) |input| {
        const loc = input orelse continue;
        if (found) |prev| if (!loc.eql(prev)) return error.DeviceMismatch;
        found = loc;
    }
    const location = found orelse .cpu;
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
    try std.testing.expectEqual(ids.Backend.cuda, (try resolve(&.{ null, .{ .cuda = 1 } }, null, .auto)).backend());
    try std.testing.expectError(error.DeviceMismatch, resolve(&.{ .cpu, .cpu }, null, .cuda));
    try std.testing.expectError(error.DeviceMismatch, resolve(&.{ .{ .cuda = 0 }, .{ .cuda = 1 } }, null, .auto));
    try std.testing.expectError(error.DeviceMismatch, resolve(&.{ .{ .cuda = 0 }, null }, .cpu, .auto));
}
