const std = @import("std");
const tensor = @import("tensor.zig");
const py = @import("py");
const pyz = @import("python.zig");
const binding = @import("bindings/dispatch.zig");
const core = @import("zigo");
const ops = tensor.Ops.methods(true);
const methods = ops[0..ops.len].* ++ [_]py.PyMethodDef{
    pyz.noArgs("cuda_available", binding.cudaAvailable, "Check availability of the optional CUDA matmul backend."),
};
const native = pyz.Module("zigo._native", &methods);

// Py_AtExit has a process-wide slot limit. Multiple interpreter imports
// share the native pool and require only one callback per runtime.
const Cleanup = enum(u8) { empty, registering, ready };
var cleanup: std.atomic.Value(Cleanup) = .init(.empty);

fn releaseWorkers() callconv(.c) void {
    core.shutdownThreadPool();
    cleanup.store(.empty, .release);
}

fn registerCleanup() bool {
    while (cleanup.cmpxchgStrong(.empty, .registering, .acq_rel, .acquire)) |state| {
        if (state == .ready) return true;
        std.atomic.spinLoopHint();
    }
    const ok = py.Py_AtExit(releaseWorkers) == 0;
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
        return pyz.fail(py.PyExc_RuntimeError, "could not register CPU thread pool cleanup");
    }
    return module;
}
