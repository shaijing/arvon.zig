//! cuBLAS compatibility check and handle lease.
const std = @import("std");
const cuda = @import("../../runtime/cuda.zig");
const Error = @import("../../dispatch/kernel_api.zig").KernelError;
pub const DataType = cuda.bindings.DataType;
pub const Api = cuda.bindings.Cublas;

pub fn get(scope: cuda.Scope) Error!*const Api {
    const lib = cuda.LibraryId.cublas.open() catch return error.CudaUnavailable;
    // A standalone probe may have selected cuBLAS before the runtime.
    if (scope.suffix().len != 0 and !std.mem.endsWith(u8, lib.name, scope.suffix()) and
        !std.mem.endsWith(u8, lib.name, ".so")) return error.CudaUnavailable;
    return cuda.bindings.get(.cublas) catch error.CudaUnavailable;
}

pub const Lease = @import("handles.zig").Lease(.cublas);
pub const clearIdleHandles = @import("handles.zig").clearIdleHandles;

// Pinned staging lives on the exclusive cuBLAS lease. A slot is writable
// only once the upload has completed, even after switching streams.
const allocator = @import("../../allocator.zig").allocator;
const Tables = @import("object_cache.zig").Cache(u8, destroy);
pub const clearHandle = Tables.clearHandle;

fn destroy(_: u8, raw: *anyopaque) void {
    const table: *PointerTable = @ptrCast(@alignCast(raw));
    table.done.deinit();
    table.host.deinit();
    allocator.destroy(table);
}

pub const PointerTable = struct {
    pub const limit = 4096;
    host: cuda.PinnedHost,
    done: cuda.Event,
    used: usize = 0,

    pub fn acquire(scope: cuda.Scope, lease: Lease, contents: []const u8) Error!?*PointerTable {
        const cache = try Tables.forHandle(lease.handle);
        for (0..8) |i| {
            if (try cache.get(@intCast(i))) |raw| {
                const table: *PointerTable = @ptrCast(@alignCast(raw));
                if (table.used == contents.len and std.mem.eql(u8, table.host.bytes[0..table.used], contents)) {
                    // Immutable repeated submissions can share the same
                    // pinned source. Chain reads before replacing its event.
                    try lease.stream.wait(table.done);
                    return table;
                }
                if (try table.done.query()) {
                    @memcpy(table.host.bytes[0..contents.len], contents);
                    table.used = contents.len;
                    return table;
                }
                continue;
            }
            const table = try allocator.create(PointerTable);
            errdefer allocator.destroy(table);
            table.host = try scope.allocatePinned(limit * 3 * @sizeOf(usize));
            errdefer table.host.deinit();
            table.done = try scope.newEvent(.{});
            @memcpy(table.host.bytes[0..contents.len], contents);
            table.used = contents.len;
            cache.insert(@intCast(i), table);
            return table;
        }
        // Prefer the grouped path to waiting for a pending upload.
        return null;
    }
};
