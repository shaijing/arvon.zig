const std = @import("std");
const tensor = @import("tensor.zig");
const py = @import("py");
const pyz = @import("python.zig");
const binding = @import("bindings/dispatch.zig");
const cuda = @import("bindings/cuda.zig");
const custom = @import("bindings/custom.zig");
const memory = @import("bindings/memory.zig");
const primitives = @import("bindings/primitives.zig");
const views = @import("bindings/view.zig");
const core = @import("arvon");
const ops = tensor.Ops.methods(true);
const methods = ops[0..ops.len].* ++ @import("bindings/cuda_control.zig").methods ++ [_]py.PyMethodDef{
    .{ .ml_name = "broadcast_shapes", .ml_meth = @import("dimensions.zig").broadcastShapes, .ml_flags = py.METH_VARARGS, .ml_doc = "Return the common shape of zero or more shapes without allocating tensors." },
    .{ .ml_name = "_view", .ml_meth = tensor.Indexing.traced, .ml_flags = py.METH_VARARGS },
    .{ .ml_name = "_batch_reduction", .ml_meth = views.batchReduction, .ml_flags = py.METH_VARARGS },
    .{ .ml_name = "_batch_empty", .ml_meth = tensor.Indexing.batchEmpty, .ml_flags = py.METH_VARARGS },
    .{ .ml_name = "_batch_matmul", .ml_meth = views.batchMatmul, .ml_flags = py.METH_VARARGS },
    pyz.unaryMethod("_normalize_aval", binding.normalizeAbstract, "Validate a logical shape and normalize dtype."),
    .{ .ml_name = "_check_custom_result", .ml_meth = custom.checkResult, .ml_flags = py.METH_VARARGS },
    pyz.keywords("explain", tensor.Ops.explain, 0, "Inspect operator and kernel selection without executing."),
    pyz.noArgs("_primitives", primitives.primitives, "Return the native primitive descriptors."),
    .{ .ml_name = "cuda_libraries", .ml_meth = cuda.libraries, .ml_flags = py.METH_VARARGS, .ml_doc = "Probe named CUDA libraries, or all registered components if no names are given." },
    pyz.keywords("configure_cuda_libraries", cuda.configure, 0, "Select CUDA major 12 or 13 and library search paths before the first user-space probe."),
    pyz.keywords("configure_cuda_allocator", memory.configureCudaAllocator, 0, "Select native or cudaMallocAsync allocation."),
    pyz.keywords("cuda_can_access_peer", memory.cudaCanAccessPeer, 0, "Check peer memory access."),
    pyz.unaryMethod("set_float32_matmul_precision", binding.setMatmulPrecision, "Select float32 matrix multiplication precision."),
    pyz.noArgs("get_float32_matmul_precision", binding.getMatmulPrecision, "Return float32 matrix multiplication precision."),
    pyz.keywords("cuda_synchronize", memory.cudaSynchronize, 0, "Wait for CUDA work on the selected device."),
    pyz.noArgs("cuda_memory_stats", memory.cudaStats, "CUDA allocator counters and cached bytes across devices."),
    pyz.noArgs("blas_available", binding.blasAvailable, "Check for an optional CPU CBLAS GEMM library."),
    pyz.noArgs("blas_info", binding.blasInfo, "Return the selected BLAS threading mode and thread count, or None."),
    pyz.noArgs("cuda_available", binding.cudaAvailable, "Check availability of the optional CUDA matmul backend."),
    pyz.noArgs("memory_stats", memory.stats, "Return process-wide byte counts and cache statistics for owned CPU Tensor storage."),
    pyz.noArgs("reset_peak_memory_stats", memory.resetPeak, "Reset both CPU storage peaks to their current values."),
    pyz.noArgs("empty_cache", memory.emptyCache, "Release unused Tensor storage, idle GEMM scratch buffers, cached CUDA memory and idle CUDA handles."),
};
const native = pyz.Module("arvon._native", &methods);

// Py_AtExit has a process-wide slot limit. Multiple interpreter imports
// share the native pool and require only one callback per runtime.
const Cleanup = enum(u8) { empty, registering, ready };
var cleanup: std.atomic.Value(Cleanup) = .init(.empty);

fn releaseResources() callconv(.c) void {
    core.shutdownThreadPool();
    core.dispatch.kernels.clearIdleHandles();
    core.cuda.memory.emptyCache();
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
    if (!tensor.register(module) or !primitives.registerBackends(module)) {
        pyz.decref(module);
        return null;
    }
    if (!registerCleanup()) {
        pyz.decref(module);
        return pyz.fail(py.PyExc_RuntimeError, "could not register native resource cleanup");
    }
    cuda.discoverWheelSites();
    if (!pyz.declareGilNotUsed(module)) {
        pyz.decref(module);
        return null;
    }
    return module;
}
