//! Adapt Python arguments and output lifetimes to the static Zig dispatcher.
const std = @import("std");
const py = @import("py");
const pyz = @import("../python.zig");
const nd = @import("../dimensions.zig");
const scalar = @import("../scalar.zig");
const Buffer = @import("../buffer.zig").Buffer;
const core = @import("zigo");
const D = core.dispatch;
const Op = D.Operator;
const View = core.TensorView;
const Obj = pyz.Object;
const Node = core.GradNode;

pub fn failure(err: anyerror) Obj {
    return switch (err) {
        error.OutOfMemory => py.PyErr_NoMemory(),
        error.Overflow => pyz.overflow("result outside dtype or addressable range"),
        error.DivisionByZero => pyz.fail(py.PyExc_ZeroDivisionError, "division by zero"),
        error.InvalidOperation => pyz.fail(py.PyExc_TypeError, "unsupported dtype, layout or operation"),
        error.IncompatibleShape => pyz.fail(py.PyExc_ValueError, "incompatible tensor shapes"),
        error.EmptyReduction => pyz.fail(py.PyExc_ValueError, "empty reduction dimension"),
        error.ReadOnly => pyz.fail(py.PyExc_ValueError, "destination is read-only or internally overlapping"),
        error.InvalidCast => pyz.fail(py.PyExc_TypeError, "incompatible output dtype"),
        error.CudaUnavailable => pyz.fail(py.PyExc_RuntimeError, "CUDA runtime, cuBLAS or GPU unavailable"),
        error.CudaFailure => pyz.fail(py.PyExc_RuntimeError, "CUDA execution failed"),
        error.UnsupportedBackend => pyz.fail(py.PyExc_ValueError, "backend does not support this operation"),
        error.UnsupportedGradient => pyz.fail(py.PyExc_TypeError, "gradient unsupported for this operation or dtype"),
        error.Nonlinear => pyz.fail(py.PyExc_ValueError, "trans requires a linear function"),
        error.InvalidGradient => pyz.fail(py.PyExc_ValueError, "gradient must match the output shape; non-scalar outputs require a seed"),
        else => pyz.fail(py.PyExc_RuntimeError, "operator execution failed"),
    };
}

fn metaResult(meta: D.TensorMeta) Obj {
    const shape = nd.tuple(meta.dims());
    if (shape == null) return null;
    defer pyz.decref(shape);
    return py.Py_BuildValue("{s:O,s:s}", "shape", shape, "dtype", meta.dtype.name().ptr);
}

fn backend(arg: Obj) ?D.DispatchKey {
    if (arg == null or arg == &py._Py_NoneStruct) return .cpu;
    if (arg.*.ob_type == &py.PyUnicode_Type) {
        inline for (std.meta.tags(D.DispatchKey)) |key| {
            if (py.PyUnicode_CompareWithASCIIString(arg, @tagName(key).ptr) == 0) return key;
        }
    }
    _ = pyz.fail(py.PyExc_ValueError, "backend must be 'cpu', 'meta' or 'cuda'");
    return null;
}

fn axesFor(src: View, arg: Obj, options: *D.Options) bool {
    if (arg == null or arg == &py._Py_NoneStruct) return true;
    const seq = nd.sequence(arg);
    const n = if (seq) py.PyObject_Size(arg) else 1;
    if (n < 0) return false;
    if (n == 0) return true;
    options.axes = @splat(false);
    for (0..@intCast(n)) |i| {
        const k = if (seq) py.PySequence_GetItem(arg, @intCast(i)) else arg;
        if (k == null) return false;
        defer if (seq) pyz.decref(k);
        const axis = nd.axis(nd.integer(k) orelse return false, @max(1, src.ndim)) orelse return false;
        if (options.axes[axis]) {
            _ = pyz.fail(py.PyExc_ValueError, "duplicate reduction dimension");
            return false;
        }
        options.axes[axis] = true;
    }
    return true;
}

pub fn scalarView(bytes: *[16]u8, dtype: core.DType, arg: Obj) ?View {
    switch (dtype) {
        inline else => |d| {
            const val = scalar.unbox(d.Type(), arg) orelse return null;
            @memcpy(bytes[0..@sizeOf(d.Type())], std.mem.asBytes(&val));
        },
    }
    return .{ .data = bytes, .dtype = dtype };
}

const Params = struct {
    left: Obj = null,
    right: Obj = null,
    out: Obj = null,
    dim: Obj = null,
    keep: c_int = 0,
    key: Obj = null,
    mode: D.Mode = .functional,
    slot: bool = false,
};

// The binding type supplies storage allocation and the Python Tensor header.
// No CPython type object or Python reference is cached across interpreters.
pub fn Api(comptime T: type) type {
    return struct {
        fn execute(comptime op: Op, p: Params) Obj {
            const kind = comptime D.registry.get(op).kind;
            const out = if (p.mode == .inplace) p.left else if (p.out == &py._Py_NoneStruct) null else p.out;
            const mode = if (out != null and p.mode != .inplace) D.Mode.out else p.mode;
            var options = D.Options{ .mode = mode, .backend = backend(p.key) orelse return null, .keep = p.keep != 0 };
            const lhs = T.tensorView(p.left);
            const rhs = if (p.right != null) T.tensorView(p.right) else null;
            // Only foreign operands can be batch tracers. Keep ordinary Tensor
            // calls and Python numeric scalars on the native fast path.
            for ([_]Obj{ if (lhs == null) p.left else null, if (rhs == null) p.right else null }) |foreign| {
                if (foreign == null or foreign.*.ob_type == &py.PyLong_Type or foreign.*.ob_type == &py.PyFloat_Type) continue;
                var hook: Obj = null;
                const found = py.PyObject_GetOptionalAttrString(foreign, "__zigo_batch__", &hook);
                if (found < 0) return null;
                if (found == 1) {
                    defer pyz.decref(hook);
                    if (mode != .functional or options.backend != .cpu)
                        return pyz.fail(py.PyExc_TypeError, "batch requires functional CPU primitives");
                    const none = &py._Py_NoneStruct;
                    return py.PyObject_CallFunction(hook, "sOOOi", D.registry.get(op).name.ptr, p.left, if (p.right == null) none else p.right, if (p.dim == null) none else p.dim, p.keep);
                }
            }
            var buf: Buffer = undefined;
            var borrowed = false;
            defer if (borrowed) buf.release();
            var a = lhs;
            var b = rhs;
            if (kind == .reduction and a == null and py.PyObject_CheckBuffer(p.left) != 0) {
                if (!buf.acquireStrided(p.left)) return null;
                borrowed = true;
                a = buf.layout() orelse return null;
            }
            const owner = if (lhs != null) p.left else if (rhs != null) p.right else null;
            if ((a == null and b == null) or (kind == .matmul and (a == null or b == null))) {
                return if (p.slot) pyz.notImplemented() else pyz.fail(py.PyExc_TypeError, "expected Tensor operands");
            }
            if (out != null and T.tensorView(out) == null) return pyz.fail(py.PyExc_TypeError, "out must be a Tensor");
            var bytes: [16]u8 = undefined;
            if (kind == .binary and (a == null or b == null)) {
                const other = if (a == null) p.left else p.right;
                const weak = scalar.infer(other) orelse return if (p.slot and mode == .functional) pyz.notImplemented() else pyz.fail(py.PyExc_TypeError, "expected a numeric scalar or Tensor");
                const dtype = D.binaryType(op, (a orelse b.?).dtype, weak, 1) catch |err| return failure(err);
                const sv = if (options.backend == .meta) View{ .data = &bytes, .dtype = dtype } else scalarView(&bytes, dtype, other) orelse return null;
                if (a == null) a = sv else b = sv;
            }
            if (kind == .reduction and !axesFor(a.?, p.dim, &options)) return null;
            const parents = [2]?*Node{ if (lhs != null) T.header(p.left).node else null, if (rhs != null) T.header(p.right).node else null };
            for (parents) |parent| if (parent) |node| {
                _ = node.retain();
            };
            defer for (parents) |parent| {
                if (parent) |node| node.release();
            };
            const tracking = parents[0] != null or parents[1] != null;
            if (out != null and (tracking or T.header(out).node != null)) return pyz.fail(py.PyExc_RuntimeError, "in-place and out= are disabled while tracking gradients");
            var cast_a: Obj = null;
            var cast_b: Obj = null;
            defer if (cast_a != null) pyz.decref(cast_a);
            defer if (cast_b != null) pyz.decref(cast_b);
            if (op == .matmul and a.?.dtype == .float32 and b.?.dtype == .float32) {
                if (autocastDtype()) |dtype| {
                    if (options.backend == .meta) {
                        a.?.dtype = dtype;
                        b.?.dtype = dtype;
                    } else {
                        cast_a = T.convert(owner.*.ob_type, a.?, dtype);
                        if (cast_a == null) return null;
                        cast_b = T.convert(owner.*.ob_type, b.?, dtype);
                        if (cast_b == null) return null;
                        a = T.header(cast_a).view;
                        b = T.header(cast_b).view;
                    }
                } else if (py.PyErr_Occurred() != null) return null;
            }
            const plan = D.Plan(op).init(a.?, b, options) catch |err| return failure(err);
            if (options.backend == .meta) return metaResult(plan.meta);
            if (kind == .reduction and (p.dim == null or p.dim == &py._Py_NoneStruct) and !options.keep and out == null and !tracking) {
                const v = core.ReductionPlan.scalar(a.?, D.reductionId(op)) catch |err| return failure(err);
                return switch (v) {
                    inline else => |x| scalar.box(x),
                };
            }
            if (out != null) {
                if (!T.checkWritable(out)) return null;
                const dst = T.header(out).view;
                const stage = plan.stage(dst) catch |err| return failure(err);
                if (!stage) {
                    plan.run(dst) catch |err| return failure(err);
                    return T.retain(out);
                }
            }
            var cls: Obj = null;
            defer if (cls != null) pyz.decref(cls);
            const typ = if (owner != null) owner.*.ob_type else if (out != null) out.*.ob_type else blk: {
                // Only a module-level reduction over an external buffer has no Tensor operand.
                const mod = py.PyImport_AddModule("zigo._native");
                if (mod == null) return null;
                cls = py.PyObject_GetAttrString(mod, "Tensor");
                if (cls == null) return null;
                if (!T.isTensorType(cls)) return pyz.fail(py.PyExc_TypeError, "expected native Tensor type");
                break :blk @as([*c]py.PyTypeObject, @ptrCast(cls));
            };
            const result = T.allocateShape(typ, plan.meta.dims(), plan.meta.dtype);
            if (result == null) return null;
            const h = T.header(result);
            plan.run(h.view) catch |err| {
                pyz.decref(result);
                return failure(err);
            };
            if (out != null) {
                defer pyz.decref(result);
                return T.copyInPlace(out, result);
            }
            if (tracking) {
                h.node = Node.record(op, a.?, b, h.view, parents, options.axes, options.keep) catch |err| {
                    pyz.decref(result);
                    return failure(err);
                };
            }
            return result;
        }

        pub fn binary(comptime op: Op, comptime mode: D.Mode) py.binaryfunc {
            return struct {
                fn call(a: Obj, b: Obj) callconv(.c) Obj {
                    return execute(op, .{ .left = a, .right = b, .mode = mode, .slot = true });
                }
            }.call;
        }
        pub fn unary(comptime op: Op) py.unaryfunc {
            return struct {
                fn call(a: Obj) callconv(.c) Obj {
                    return execute(op, .{ .left = a, .slot = true });
                }
            }.call;
        }
        fn inplace(comptime op: Op) py.PyCFunction {
            return struct {
                fn call(obj: Obj, _: Obj) callconv(.c) Obj {
                    return execute(op, .{ .left = obj, .mode = .inplace });
                }
            }.call;
        }
        fn named(comptime op: Op, comptime module: bool) py.PyCFunctionWithKeywords {
            const schema = D.registry.get(op);
            return struct {
                fn call(obj: Obj, args: Obj, kwargs: Obj) callconv(.c) Obj {
                    var p = Params{ .left = if (module) null else obj };
                    const object_args = if (module) "O" else "";
                    const first: []const [:0]const u8 = if (module) &.{"input"} else &.{};
                    const common: []const [:0]const u8 = &.{ "out", "backend" };
                    const fmt = object_args ++ switch (schema.kind) {
                        .unary => "|$OO",
                        .reduction => "|Op$OO",
                        else => "O|$OO",
                    } ++ ":" ++ schema.name;
                    const names = pyz.keywordNames(first ++ switch (schema.kind) {
                        .unary => @as([]const [:0]const u8, &.{}),
                        .reduction => @as([]const [:0]const u8, &.{ "dim", "keepdim" }),
                        else => @as([]const [:0]const u8, &.{"other"}),
                    } ++ common);
                    const parsed = switch (schema.kind) {
                        .unary => if (module) py.PyArg_ParseTupleAndKeywords(args, kwargs, fmt, &names, &p.left, &p.out, &p.key) else py.PyArg_ParseTupleAndKeywords(args, kwargs, fmt, &names, &p.out, &p.key),
                        .reduction => if (module) py.PyArg_ParseTupleAndKeywords(args, kwargs, fmt, &names, &p.left, &p.dim, &p.keep, &p.out, &p.key) else py.PyArg_ParseTupleAndKeywords(args, kwargs, fmt, &names, &p.dim, &p.keep, &p.out, &p.key),
                        else => if (module) py.PyArg_ParseTupleAndKeywords(args, kwargs, fmt, &names, &p.left, &p.right, &p.out, &p.key) else py.PyArg_ParseTupleAndKeywords(args, kwargs, fmt, &names, &p.right, &p.out, &p.key),
                    };
                    if (parsed == 0) return null;
                    return execute(op, p);
                }
            }.call;
        }

        pub fn methods(comptime module: bool) []const py.PyMethodDef {
            @setEvalBranchQuota(20000);
            comptime var entries: []const py.PyMethodDef = &.{};
            inline for (D.registry.operators) |op| {
                const schema = comptime D.registry.get(op);
                if (schema.kind == .mutation) continue;
                entries = entries ++ [_]py.PyMethodDef{pyz.keywords(schema.name, named(op, module), 0, "Apply " ++ schema.name ++ " with optional out= and backend=.")};
                if (!module and schema.supports_inplace) {
                    const name = @tagName(op) ++ "_";
                    if (op == .floor_div) entries = entries ++ [_]py.PyMethodDef{pyz.unaryMethod(schema.name ++ "_", binary(op, .inplace), "Apply in place.")};
                    entries = entries ++ [_]py.PyMethodDef{if (schema.kind == .binary) pyz.unaryMethod(name, binary(op, .inplace), "Apply in place.") else pyz.noArgs(name, inplace(op), "Apply in place.")};
                }
            }
            return entries;
        }
    };
}

fn autocastDtype() ?core.DType {
    const module = py.PyImport_AddModule("zigo");
    if (module == null) return null;
    var ctx: Obj = null;
    if (py.PyObject_GetOptionalAttrString(module, "_autocast_dtype", &ctx) <= 0) return null;
    defer pyz.decref(ctx);
    var val: Obj = null;
    if (py.PyContextVar_Get(ctx, &py._Py_NoneStruct, &val) < 0 or val == null) return null;
    defer pyz.decref(val);
    if (val == &py._Py_NoneStruct) return null;
    const dtype = scalar.dtype(val) orelse return null;
    if (dtype == .float16 or dtype == .bfloat16) return dtype;
    _ = pyz.fail(py.PyExc_ValueError, "invalid autocast dtype");
    return null;
}

pub fn cudaAvailable(_: Obj, _: Obj) callconv(.c) Obj {
    return py.PyBool_FromLong(@intFromBool(D.cuda.available()));
}
