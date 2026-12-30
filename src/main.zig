const std = @import("std");
const tensor = @import("tensor.zig");
const py = @import("py");
const pyz = @import("python.zig");
const binding = @import("bindings/dispatch.zig");
const cuda = @import("bindings/cuda.zig");
const custom = @import("bindings/custom.zig");
const memory = @import("bindings/memory.zig");
const transforms = @import("bindings/transforms.zig");
const core = @import("arvon");
const ops = tensor.Ops.methods(true);
const methods = ops[0..ops.len].* ++ [_]py.PyMethodDef{
    .{ .ml_name = "broadcast_shapes", .ml_meth = @import("dimensions.zig").broadcastShapes, .ml_flags = py.METH_VARARGS, .ml_doc = "Return the common shape of zero or more shapes without allocating tensors." },
    pyz.unaryMethod("_normalize_aval", binding.normalizeAbstract, "Validate a logical shape and normalize dtype."),
    pyz.noArgs("_new_registry", custom.create, "Create an isolated runtime operator registry."),
    .{ .ml_name = "_check_custom_result", .ml_meth = custom.checkResult, .ml_flags = py.METH_VARARGS },
    .{ .ml_name = "_custom", .ml_meth = custom.command, .ml_flags = py.METH_VARARGS },
    pyz.keywords("explain", tensor.Ops.explain, 0, "Inspect operator and kernel selection without executing."),
    pyz.noArgs("_primitives", transforms.primitives, "Return the native primitive descriptors."),
    .{ .ml_name = "_transform", .ml_meth = transforms.transform, .ml_flags = py.METH_VARARGS },
    .{ .ml_name = "cuda_libraries", .ml_meth = cuda.libraries, .ml_flags = py.METH_VARARGS, .ml_doc = "Probe named CUDA libraries, or all registered components if no names are given." },
    pyz.keywords("configure_cuda_libraries", cuda.configure, 0, "Override automatic CUDA wheel discovery before the first user-space probe."),
    pyz.noArgs("cuda_available", binding.cudaAvailable, "Check availability of the optional CUDA matmul backend."),
    pyz.noArgs("memory_stats", memory.stats, "Return process-wide byte counts and cache statistics for owned CPU Tensor storage."),
    pyz.noArgs("reset_peak_memory_stats", memory.resetPeak, "Reset both CPU storage peaks to their current values."),
    pyz.noArgs("empty_cache", memory.emptyCache, "Return unused Tensor storage and idle GEMM scratch buffers to the allocator."),
};
const native = pyz.Module("arvon._native", &methods);

// Py_AtExit has a process-wide slot limit. Multiple interpreter imports
// share the native pool and require only one callback per runtime.
const Cleanup = enum(u8) { empty, registering, ready };
var cleanup: std.atomic.Value(Cleanup) = .init(.empty);

fn releaseResources() callconv(.c) void {
    core.shutdownThreadPool();
    core.dispatch.kernels.clearIdleHandles();
    core.storage_cache.emptyCache();
    cleanup.store(.empty, .release);
}

fn registerCleanup() bool {
    while (cleanup.cmpxchgStrong(.empty, .registering, .acq_rel, .acquire)) |state| {
        if (state == .ready) return true;
        std.atomic.spinLoopHint();
    }
    const ok = py.Py_AtExit(releaseResources) == 0;
    cleanup.store(if (ok) .ready else .empty, .release);
    return ok;
}

export fn PyInit__native() callconv(.c) pyz.Object {
    const module = native.create();
    if (module == null) return null;
    if (!tensor.register(module)) {
        pyz.decref(module);
        return null;
    }
    if (!registerCleanup()) {
        pyz.decref(module);
        return pyz.fail(py.PyExc_RuntimeError, "could not register native resource cleanup");
    }
    cuda.discoverWheelSites();
    return module;
}
