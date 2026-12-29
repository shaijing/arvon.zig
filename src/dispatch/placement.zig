//! Resolve storage identity independently of the selected compute backend.
const std = @import("std");
const ids = @import("operator.zig");
const Location = @import("../core/device.zig").DeviceLocation;
pub const Placement = struct {
    backend: ids.Backend,
    location: Location,

    pub fn resident(p: Placement) bool {
        return p.location != .cpu;
    }
};

pub fn resolve(input: ?Location, other: ?Location, output: ?Location, request: ids.DispatchKey) !Placement {
    const location = input orelse other orelse .cpu;
    if (other) |rhs| if (!location.eql(rhs)) return error.DeviceMismatch;
    if (output) |dst| if (!location.eql(dst)) return error.DeviceMismatch;
    const natural: ids.Backend = switch (location) {
        .cpu => .cpu,
        .cuda => .cuda,
        .metal => .metal,
    };
    const backend: ids.Backend = switch (request) {
        .auto, .meta => natural,
        .cpu => .cpu,
        .cuda => .cuda,
        .metal => .metal,
    };
    // The legacy cuBLAS entry explicitly stages CPU inputs and outputs.
    if (backend != natural and !(backend == .cuda and location == .cpu)) return error.DeviceMismatch;
    return .{ .backend = backend, .location = location };
}

test "device resolution respects ordinal, weak operands and staged CUDA" {
    try std.testing.expectEqual(ids.Backend.cuda, (try resolve(null, .{ .cuda = 1 }, null, .auto)).backend);
    try std.testing.expect(!(try resolve(.cpu, .cpu, null, .cuda)).resident());
    try std.testing.expectError(error.DeviceMismatch, resolve(.{ .cuda = 0 }, .{ .cuda = 1 }, null, .auto));
    try std.testing.expectError(error.DeviceMismatch, resolve(.{ .cuda = 0 }, null, .cpu, .auto));
}
