//! cuBLAS compatibility check and handle lease.
const std = @import("std");
const cuda = @import("../../runtime/cuda.zig");
const Error = @import("../../core/resource.zig").Error;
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
