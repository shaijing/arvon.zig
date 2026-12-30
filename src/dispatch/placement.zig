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
    if (request.conflictsWith(location.backend())) return error.DeviceMismatch;
    return location;
}

test "device resolution respects ordinal, weak operands and explicit backends" {
    for ([_]Location{ .cpu, .{ .cuda = 1 }, .{ .metal = 2 } }) |loc| {
        const request = ids.DispatchKey{ .backend = loc.backend() };
        try std.testing.expectEqual(loc, try resolve(&.{ null, loc }, null, .auto));
        try std.testing.expectEqual(loc, try resolve(&.{ loc, null }, loc, request));
    }
    try std.testing.expectError(error.DeviceMismatch, resolve(&.{ .cpu, .cpu }, null, .{ .backend = .cuda }));
    try std.testing.expectError(error.DeviceMismatch, resolve(&.{.{ .cuda = 1 }}, .{ .cuda = 0 }, .{ .backend = .cuda }));
    try std.testing.expectError(error.DeviceMismatch, resolve(&.{ .{ .cuda = 0 }, .{ .cuda = 1 } }, null, .auto));
    try std.testing.expectError(error.DeviceMismatch, resolve(&.{ .{ .cuda = 0 }, null }, .cpu, .auto));
}
