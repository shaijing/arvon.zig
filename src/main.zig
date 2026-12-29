const tensor = @import("tensor.zig");
const py = @import("py");
const pyz = @import("python.zig");
const binding = @import("bindings/dispatch.zig");
const ops = tensor.Ops.methods(true);
const methods = ops[0..ops.len].* ++ [_]py.PyMethodDef{
    pyz.noArgs("cuda_available", binding.cudaAvailable, "Check availability of the optional CUDA matmul backend."),
};
const native = pyz.Module("zigo._native", &methods);

export fn PyInit__native() callconv(.c) pyz.Object {
    const module = native.create();
    if (module == null) return null;
    if (!tensor.register(module)) {
        pyz.decref(module);
        return null;
    }
    return module;
}
