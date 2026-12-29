//! Runtime extensions use a separate, explicitly owned registry. No global
//! map or dynamic lookup participates in statically bound calls.
const std = @import("std");
const frontend = @import("registry.zig");
const Backend = @import("primitive.zig").Backend;
const Transform = @import("context.zig").Transform;
const Allocator = std.mem.Allocator;
pub const api_version = 1;
pub const Schema = struct {
    arity: usize,
    version: u32 = api_version,
};

/// A host stores its callback handles in Payload. Each registration holds a
/// single payload reference. A lease pins that reference across removal.
pub fn Registry(comptime Payload: type) type {
    return struct {
        const Self = @This();
        allocator: Allocator,
        table: std.StringHashMapUnmanaged(*Entry) = .empty,
        generation: u64 = 0,
        const Entry = struct {
            id: u64,
            name: []u8,
            refs: usize = 1,
            allocator: Allocator,
            schema: Schema,
            value: Payload,
            kernels: std.EnumSet(Backend) = .{},
            rules: std.EnumSet(Transform) = .{},

            fn release(entry: *Entry) void {
                entry.refs -= 1;
                if (entry.refs != 0) return;
                const a = entry.allocator;
                entry.value.deinit();
                a.free(entry.name);
                a.destroy(entry);
            }
        };
        pub const Lease = struct {
            entry: *Entry,
            pub fn payload(self: Lease) *Payload {
                return &self.entry.value;
            }
            pub fn deinit(self: *Lease) void {
                self.entry.release();
                self.* = undefined;
            }
        };
        pub fn deinit(self: *Self) void {
            var it = self.table.valueIterator();
            while (it.next()) |v| v.*.release();
            self.table.deinit(self.allocator);
            self.* = undefined;
        }
        pub fn registerPrimitive(self: *Self, name: []const u8, schema: Schema, value: Payload) !u64 {
            if (schema.version != api_version or schema.arity == 0) return error.InvalidSchema;
            if (frontend.lookup(name) != null or self.table.contains(name)) return error.DuplicatePrimitive;
            const sep = std.mem.indexOf(u8, name, "::") orelse return error.InvalidName;
            if (sep == 0 or sep + 2 == name.len or std.mem.indexOfScalar(u8, name[sep + 2 ..], ':') != null) return error.InvalidName;
            const entry = try self.allocator.create(Entry);
            errdefer self.allocator.destroy(entry);
            const key = try self.allocator.dupe(u8, name);
            errdefer self.allocator.free(key);
            try self.table.putNoClobber(self.allocator, key, entry);
            self.generation += 1;
            entry.* = .{ .name = key, .id = self.generation, .schema = schema, .value = value, .allocator = self.allocator };
            return entry.id;
        }
        fn get(self: *const Self, name: []const u8, id: u64) !*Entry {
            const entry = self.table.get(name) orelse return error.Unregistered;
            if (entry.id != id) return error.Unregistered;
            return entry;
        }
        pub fn registerKernel(self: *Self, name: []const u8, id: u64, backend: Backend) !void {
            const entry = try self.get(name, id);
            entry.kernels.insert(backend);
            self.generation += 1;
        }
        pub fn registerRule(self: *Self, name: []const u8, id: u64, transform: Transform) !void {
            const entry = try self.get(name, id);
            if (entry.rules.contains(transform)) return error.DuplicateRule;
            entry.rules.insert(transform);
            self.generation += 1;
        }
        pub fn acquire(self: *const Self, name: []const u8, id: u64, arity: usize, backend: ?Backend, rule: ?Transform) !Lease {
            const entry = try self.get(name, id);
            if (entry.schema.arity != arity) return error.InvalidSchema;
            if (backend) |b| if (!entry.kernels.contains(b)) return error.UnsupportedBackend;
            if (rule) |r| if (!entry.rules.contains(r)) return error.UnsupportedRule;
            entry.refs += 1;
            return .{ .entry = entry };
        }
        pub fn unregister(self: *Self, name: []const u8, id: u64) !void {
            const entry = try self.get(name, id);
            _ = self.table.remove(name);
            self.generation += 1;
            entry.release();
        }
    };
}

test "removing an extension invalidates old handles but retains in-flight calls" {
    const Payload = struct {
        count: *usize,
        pub fn deinit(self: @This()) void {
            self.count.* += 1;
        }
    };
    var count: usize = 0;
    var reg = Registry(Payload){ .allocator = std.testing.allocator };
    defer reg.deinit();
    const id = try reg.registerPrimitive("test::square", .{ .arity = 1 }, .{ .count = &count });
    try reg.registerKernel("test::square", id, .cpu);
    try reg.registerRule("test::square", id, .jvp);
    var lease = try reg.acquire("test::square", id, 1, .cpu, .jvp);
    try reg.unregister("test::square", id);
    _ = try reg.registerPrimitive("test::square", .{ .arity = 1 }, .{ .count = &count });
    try std.testing.expectError(error.Unregistered, reg.acquire("test::square", id, 1, .cpu, null));
    try std.testing.expectEqual(0, count);
    lease.deinit();
    try std.testing.expectEqual(1, count);
}
