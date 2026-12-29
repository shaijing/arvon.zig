const tensor = @import("tensor.zig");
const py = @import("py");
const pyz = @import("python.zig");
const Buffer = @import("buffer.zig").Buffer;
const zigo = @import("zigo");
const binding = @import("bindings/dispatch.zig");
const ops = tensor.Ops.methods(true);
const methods = ops[0..ops.len].* ++ [_]py.PyMethodDef{
    pyz.unaryMethod("sum_i64", sum, "Sum a Tensor view or strided int64 buffer."),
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

fn sum(_: pyz.Object, obj: pyz.Object) callconv(.c) pyz.Object {
    var buffer: Buffer = undefined;
    const native_view = tensor.tensorView(obj);
    const view = native_view orelse blk: {
        if (!buffer.acquire(obj, null)) return null;
        break :blk buffer.layout() orelse return null;
    };
    defer if (native_view == null) buffer.release();
    if (view.dtype != .int64) return pyz.fail(py.PyExc_TypeError, "sum_i64 requires int64");
    const result = zigo.ReductionPlan.scalar(view, .sum) catch |err| return binding.failure(err);
    return pyz.integer(result.signed);
}
