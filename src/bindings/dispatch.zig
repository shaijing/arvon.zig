//! Adapt Python arguments and output lifetimes to the static Zig dispatcher.
const std = @import("std");
const py = @import("py");
const pyz = @import("../python.zig");
const nd = @import("../dimensions.zig");
const scalar = @import("../scalar.zig");
const Storage = @import("../storage.zig").Storage;
const Buffer = @import("../buffer.zig").Buffer;
const core = @import("arvon");
const D = core.dispatch;
const Operator = D.Operator;
const View = core.CpuView;
const Obj = pyz.Object;

pub fn failure(err: anyerror) Obj {
    return switch (err) {
        error.ScalarConversion => null, // scalar.unbox set the Python exception.
        error.DeviceMismatch => pyz.fail(py.PyExc_ValueError, "tensor devices and backend must match; use .to(device) to move tensors explicitly"),
        error.MetalUnavailable => pyz.fail(py.PyExc_RuntimeError, "Metal or requested GPU unavailable"),
        error.MetalFailure => pyz.fail(py.PyExc_RuntimeError, "Metal execution failed"),
        error.OutOfMemory => py.PyErr_NoMemory(),
        error.Overflow => pyz.overflow("result outside dtype or addressable range"),
        error.DivisionByZero => pyz.fail(py.PyExc_ZeroDivisionError, "division by zero"),
        error.InvalidOperation => pyz.fail(py.PyExc_TypeError, "unsupported dtype, layout or operation"),
        error.IncompatibleShape => pyz.fail(py.PyExc_ValueError, "incompatible tensor shapes"),
        error.EmptyReduction => pyz.fail(py.PyExc_ValueError, "empty reduction dimension"),
        error.ReadOnly => pyz.fail(py.PyExc_ValueError, "destination is read-only or internally overlapping"),
        error.InvalidCast => pyz.fail(py.PyExc_TypeError, "incompatible output dtype"),
        error.CudnnUnavailable => pyz.fail(py.PyExc_RuntimeError, "cuDNN unavailable, install arvon[cuda12] or arvon[cuda13]"),
        error.CutensorUnavailable => pyz.fail(py.PyExc_RuntimeError, "cuTENSOR unavailable, install arvon[cuda12] or arvon[cuda13]"),
        error.NppUnavailable => pyz.fail(py.PyExc_RuntimeError, "NPP unavailable, install arvon[cuda12] or arvon[cuda13]"),
        error.CudaUnavailable => pyz.fail(py.PyExc_RuntimeError, "CUDA runtime, cuBLAS or GPU unavailable"),
        error.CudaFailure => pyz.fail(py.PyExc_RuntimeError, "CUDA execution failed"),
        error.UnsupportedBackend => pyz.fail(py.PyExc_ValueError, "backend does not support this operation"),
        else => pyz.fail(py.PyExc_RuntimeError, "operator execution failed"),
    };
}

fn metaResult(meta: D.AbstractValue) Obj {
    const shape = nd.tuple(meta.dims());
    if (shape == null) return null;
    defer pyz.decref(shape);
    return py.Py_BuildValue("{s:O,s:s}", "shape", shape, "dtype", meta.dtype.name().ptr);
}

fn backend(arg: Obj) ?D.DispatchKey {
    if (arg == null or arg == &py._Py_NoneStruct) return .auto;
    if (arg.*.ob_type == &py.PyUnicode_Type) {
        if (py.PyUnicode_CompareWithASCIIString(arg, "auto") == 0) return .auto;
        if (py.PyUnicode_CompareWithASCIIString(arg, "meta") == 0) return .meta;
        inline for (std.meta.tags(D.Backend)) |target| {
            if (py.PyUnicode_CompareWithASCIIString(arg, @tagName(target).ptr) == 0)
                return .{ .backend = target };
        }
    }
    const message = comptime blk: {
        var names: []const u8 = "expected auto";
        for (std.meta.tags(D.Backend)) |target| names = names ++ ", " ++ @tagName(target);
        break :blk names ++ " or meta backend";
    };
    _ = pyz.fail(py.PyExc_ValueError, message);
    return null;
}

pub fn axesFor(rank: usize, arg: Obj, options: *D.Options) bool {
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
        const axis = nd.axis(nd.integer(k) orelse return false, @max(1, rank)) orelse return false;
        if (options.axes[axis]) {
            _ = pyz.fail(py.PyExc_ValueError, "duplicate reduction dimension");
            return false;
        }
        options.axes[axis] = true;
    }
    return true;
}

pub fn scalarView(bytes: *[16]u8, layout: *const core.Layout, arg: Obj) ?View {
    const dtype = layout.dtype;
    switch (dtype) {
        inline else => |d| {
            const val = scalar.unbox(d.Type(), arg) orelse return null;
            @memcpy(bytes[0..@sizeOf(d.Type())], std.mem.asBytes(&val));
        },
    }
    return .{ .data = bytes, .layout = layout };
}

fn abstractInput(arg: Obj, axes: *core.Shape.Axes) ?D.AbstractValue {
    var data: Obj = null;
    if (py.PyObject_GetOptionalAttrString(arg, "__arvon_aval__", &data) <= 0) return null;
    defer pyz.decref(data);
    return parseAbstract(data, axes);
}

pub fn normalizeAbstract(_: Obj, data: Obj) callconv(.c) Obj {
    var sizes: core.Shape.Axes = undefined;
    const value = parseAbstract(data, &sizes) orelse return null;
    return py.PyUnicode_FromString(value.dtype.name().ptr);
}

fn parseAbstract(data: Obj, sizes: *core.Shape.Axes) ?D.AbstractValue {
    var dims: Obj = null;
    var dtype: Obj = null;
    var weak: c_int = 0;
    if (data.*.ob_type != &py.PyTuple_Type) {
        _ = pyz.fail(py.PyExc_TypeError, "expected __arvon_aval__ tuple");
        return null;
    }
    if (py.PyArg_ParseTuple(data, "OOp:__arvon_aval__", &dims, &dtype, &weak) == 0) return null;
    if (dims.*.ob_type != &py.PyTuple_Type or (weak != 0 and py.PyTuple_Size(dims) != 0)) {
        _ = pyz.fail(py.PyExc_TypeError, "expected a shape tuple and a scalar shape for weak types");
        return null;
    }
    const rank = py.PyTuple_Size(dims);
    if (rank < 0 or rank > core.Shape.max_rank) {
        _ = pyz.fail(py.PyExc_ValueError, "invalid abstract shape rank");
        return null;
    }
    const shape = sizes[0..@intCast(rank)];
    for (shape, 0..) |*axis, i| {
        axis.* = nd.integer(py.PyTuple_GetItem(dims, @intCast(i))) orelse return null;
        if (axis.* < 0) {
            _ = pyz.fail(py.PyExc_ValueError, "negative dimension in abstract shape");
            return null;
        }
    }
    var a = D.AbstractValue.init(scalar.dtype(dtype) orelse return null, shape) catch |err| {
        _ = failure(err);
        return null;
    };
    a.weak_type = weak != 0;
    return a;
}

fn diagnostic(comptime op: Operator, plan: *const D.Diagnostic(op)) Obj {
    const report = plan.report;
    const rejected = py.PyList_New(0);
    if (rejected == null) return null;
    defer pyz.decref(rejected);
    if (report.rejection) |r| {
        const entry = py.Py_BuildValue("(ss)", r.name.ptr, @tagName(r.reason).ptr);
        if (entry == null) return null;
        defer pyz.decref(entry);
        if (py.PyList_Append(rejected, entry) < 0) return null;
    }
    const shape = nd.tuple(plan.output.dims());
    if (shape == null) return null;
    defer pyz.decref(shape);
    const kernel: [*c]const u8 = if (report.name) |name| name.ptr else null;
    const acc: [*c]const u8 = if (plan.types.accumulator) |dtype| dtype.name().ptr else null;
    return py.Py_BuildValue(
        "{s:s,s:s,s:O,s:s,s:s,s:z,s:z,s:O,s:O,s:K}",
        "operator",
        D.registry.get(op).name.ptr,
        "backend",
        @tagName(plan.target.backend()).ptr,
        "shape",
        shape,
        "dtype",
        plan.output.dtype.name().ptr,
        "compute_dtype",
        plan.types.compute.name().ptr,
        "accumulator",
        acc,
        "kernel",
        kernel,
        "rejected",
        rejected,
        "staged",
        if (plan.staged) &py._Py_TrueStruct else &py._Py_FalseStruct,
        "output_temporary_bytes",
        @as(c_ulonglong, plan.temporary_bytes),
    );
}

const Params = struct {
    explain: bool = false,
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
        fn operand(obj: Obj) !D.Operand {
            const h = T.header(obj);
            return .{ .layout = &h.layout, .buffer = try h.resource() };
        }

        const WeakScalar = struct {
            index: u1,
            dtype: core.DType,
            value: Obj,
            out: Obj,
            layout: core.Layout = undefined,
            bytes: [16]u8 = undefined,

            pub fn materialize(self: *@This(), dtype: core.DType) !D.Operand {
                self.layout = core.Layout.dense(dtype, &.{}, null);
                const view = scalarView(&self.bytes, &self.layout, self.value) orelse return error.ScalarConversion;
                // Conversion can run Python after the output buffer was borrowed.
                if (self.out != null and !T.header(self.out).writable()) return error.ReadOnly;
                return D.Operand.host(view);
            }
        };

        fn execute(comptime op: Operator, p: Params) Obj {
            const schema = comptime D.registry.get(op);
            const kind = schema.kind;
            const out = if (p.mode == .inplace) p.left else if (p.out == &py._Py_NoneStruct) null else p.out;
            const mode = if (out != null and p.mode != .inplace) D.Mode.out else p.mode;
            var options = D.Options{ .backend = backend(p.key) orelse return null, .keep = p.keep != 0 };
            const lhs = p.left != null and T.isTensor(p.left);
            const rhs = p.right != null and T.isTensor(p.right);
            for ([_]Obj{ if (!lhs) p.left else null, if (!rhs) p.right else null }) |foreign| {
                if (options.backend == .meta) break;
                if (foreign == null or foreign.*.ob_type == &py.PyLong_Type or foreign.*.ob_type == &py.PyFloat_Type) continue;
                var hook: Obj = null;
                const found = py.PyObject_GetOptionalAttrString(foreign, "__arvon_dispatch__", &hook);
                if (found < 0) return null;
                if (found == 1) {
                    defer pyz.decref(hook);
                    if (mode != .functional or options.backend.conflictsWith(.cpu) or p.explain)
                        return pyz.fail(py.PyExc_TypeError, "tracing requires functional CPU primitives");
                    const none = &py._Py_NoneStruct;
                    return py.PyObject_CallFunction(hook, "sOOOi", schema.name.ptr, p.left, if (p.right == null) none else p.right, if (p.dim == null) none else p.dim, p.keep);
                }
            }
            var buf: Buffer = undefined;
            var borrowed = false;
            defer if (borrowed) buf.release();
            var temporary: core.Layout = undefined;
            var imported: core.Layout.Spill = undefined;
            var origin: usize = undefined;
            if (kind == .reduction and !lhs and py.PyObject_CheckBuffer(p.left) != 0) {
                if (!buf.acquireStrided(p.left)) return null;
                borrowed = true;
                temporary = buf.importLayout(&origin, &imported) orelse return null;
            }
            const owner = if (lhs) p.left else if (rhs) p.right else null;
            if (out != null and !T.isTensor(out)) return pyz.fail(py.PyExc_TypeError, "out must be a Tensor");
            const meta = options.backend == .meta;
            const n = comptime schema.arity();
            var inputs: [n]D.Operand = undefined;
            var values: [n]D.AbstractValue = undefined;
            var sizes: [n]core.Shape.Axes = undefined;
            var missing: ?u1 = null;
            // Eager calls borrow storage once. Only meta needs abstract inputs here.
            inline for (0..n) |i| {
                const obj = if (i == 0) p.left else p.right;
                const tensor = if (i == 0) lhs else rhs;
                if (tensor) {
                    if (meta) {
                        values[i] = T.header(obj).layout.abstractify();
                    } else inputs[i] = operand(obj) catch |err| return failure(err);
                } else if (i == 0 and borrowed) {
                    if (meta) {
                        values[i] = temporary.abstractify();
                    } else inputs[i] = D.Operand.host(.{ .data = @ptrFromInt(origin), .layout = &temporary }) catch |err| return failure(err);
                } else {
                    const abstract = if (meta) abstractInput(obj, &sizes[i]) else null;
                    if (meta and py.PyErr_Occurred() != null) return null;
                    if (abstract) |value| {
                        values[i] = value;
                    } else if (kind == .binary and missing == null) {
                        missing = i;
                    } else return if (p.slot) pyz.notImplemented() else pyz.fail(py.PyExc_TypeError, "expected Tensor operands");
                }
            }
            var scalar_arg: WeakScalar = undefined;
            const weak = if (kind == .binary) blk: {
                const i = missing orelse break :blk @as(?*WeakScalar, null);
                const other = if (i == 0) p.left else p.right;
                const dtype = scalar.infer(other) orelse return if (p.slot and mode == .functional) pyz.notImplemented() else pyz.fail(py.PyExc_TypeError, "expected a numeric scalar or Tensor");
                if (meta) values[i] = D.AbstractValue.scalar(dtype);
                scalar_arg = .{ .index = i, .dtype = dtype, .value = other, .out = out };
                break :blk &scalar_arg;
            } else null;
            if (kind == .reduction) {
                const rank = if (meta) values[0].shape.rank else inputs[0].layout.shape.rank;
                if (!axesFor(rank, p.dim, &options)) return null;
            }
            if (schema.autocast() != .none) {
                options.precision = autocastDtype(if (owner != null) T.header(owner).storage.backing.location().backend() else .cpu);
                if (py.PyErr_Occurred() != null) return null;
            }
            if (meta) {
                if (p.explain) return pyz.fail(py.PyExc_ValueError, "meta does not select kernels");
                var axes: core.Shape.Axes = undefined;
                const inferred = D.infer(op, values, mode, options, &axes) catch |err| return failure(err);
                return metaResult(inferred.result);
            }
            if (out != null and !T.checkWritable(out)) return null;
            const dest: D.Output = switch (mode) {
                .functional => .functional,
                .inplace => .inplace,
                .out => .{ .out = operand(out) catch |err| return failure(err) },
            };
            if (p.explain) {
                var axes: core.Shape.Axes = undefined;
                const info = D.explainWithScalar(op, inputs, dest, options, weak, &axes) catch |err| return failure(err);
                return diagnostic(op, &info);
            }
            var call = D.planWithScalar(op, inputs, dest, options, weak) catch |err| return failure(err);
            defer call.deinit();
            if (core.cuda.isCapturing()) {
                if (call.target != .cuda or call.destination != .direct) return pyz.fail(py.PyExc_RuntimeError, "CUDA graph capture requires a direct CUDA out= tensor");
                for ([_]Obj{ p.left, p.right, out }) |obj| if (!@import("cuda_control.zig").captureTensor(obj)) return null;
            }
            const borrowed_root = if (borrowed) T.Constructor.bufferRoot(buf.view.obj) else null;
            if (py.PyErr_Occurred() != null) return null;
            const resources = [_]?*Storage{
                if (lhs) T.header(p.left).storage else borrowed_root,
                if (rhs) T.header(p.right).storage else null,
                if (out != null) T.header(out).storage else null,
            };
            if (out != null) {
                const guard = T.Access.begin(&resources);
                const status = if (T.header(out).writable()) call.run(null) else error.ReadOnly;
                guard.end();
                status catch |err| return failure(err);
                return T.retain(out);
            }
            var cls: Obj = null;
            defer if (cls != null) pyz.decref(cls);
            const typ = if (owner != null) owner.*.ob_type else blk: {
                const mod = py.PyImport_AddModuleRef("arvon._native");
                if (mod == null) return null;
                defer pyz.decref(mod);
                cls = py.PyObject_GetAttrString(mod, "Tensor");
                if (cls == null) return null;
                if (!T.isTensorType(cls)) return pyz.fail(py.PyExc_TypeError, "expected native Tensor type");
                break :blk @as([*c]py.PyTypeObject, @ptrCast(cls));
            };
            const result = T.allocatePlanned(typ, call.destination.layout(), call.target);
            if (result == null) return null;
            const output = T.header(result).resource() catch |err| {
                pyz.decref(result);
                return failure(err);
            };
            const guard = T.Access.begin(&resources);
            const status = call.run(output);
            guard.end();
            status catch |err| {
                pyz.decref(result);
                return failure(err);
            };
            return result;
        }

        pub fn explain(_: Obj, args: Obj, kwargs: Obj) callconv(.c) Obj {
            var p = Params{ .explain = true };
            var name: [*c]const u8 = null;
            const names = pyz.keywordNames(&.{ "operator", "input", "other", "dim", "keepdim", "out", "backend" });
            if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "sO|O$OpOO:explain", &names, &name, &p.left, &p.right, &p.dim, &p.keep, &p.out, &p.key) == 0) return null;
            const id = D.registry.lookup(std.mem.span(name)) orelse return pyz.fail(py.PyExc_ValueError, "unknown primitive");
            switch (id) {
                inline else => |op| {
                    const schema = comptime D.registry.get(op);
                    if (schema.kind == .mutation or (p.right != null) != (schema.arity() == 2) or
                        (schema.kind != .reduction and (p.keep != 0 or p.dim != null)))
                        return pyz.fail(py.PyExc_TypeError, "arguments do not match primitive signature");
                    return execute(op, p);
                },
            }
        }

        pub fn slots() []const py.PyType_Slot {
            @setEvalBranchQuota(50000);
            comptime var entries: []const py.PyType_Slot = &.{};
            inline for (D.registry.operators) |op| {
                const s = comptime D.registry.get(op);
                if (s.slot) |slot| {
                    const id = @field(py, "Py_nb_" ++ @tagName(slot));
                    const ptr = if (comptime s.arity() == 1) unary(op).? else binary(op, .functional).?;
                    entries = entries ++ [_]py.PyType_Slot{.{ .slot = id, .pfunc = @ptrCast(@constCast(ptr)) }};
                    if (s.inplaceSlot()) {
                        const ip = @field(py, "Py_nb_inplace_" ++ @tagName(slot));
                        entries = entries ++ [_]py.PyType_Slot{.{ .slot = ip, .pfunc = @ptrCast(@constCast(binary(op, .inplace).?)) }};
                    }
                }
            }
            return entries;
        }

        pub fn binary(comptime op: Operator, comptime mode: D.Mode) py.binaryfunc {
            return struct {
                fn call(a: Obj, b: Obj) callconv(.c) Obj {
                    return execute(op, .{ .left = a, .right = b, .mode = mode, .slot = true });
                }
            }.call;
        }
        pub fn unary(comptime op: Operator) py.unaryfunc {
            return struct {
                fn call(a: Obj) callconv(.c) Obj {
                    return execute(op, .{ .left = a, .slot = true });
                }
            }.call;
        }
        fn inplace(comptime op: Operator) py.PyCFunction {
            return struct {
                fn call(obj: Obj, _: Obj) callconv(.c) Obj {
                    return execute(op, .{ .left = obj, .mode = .inplace });
                }
            }.call;
        }
        fn named(comptime op: Operator, comptime module: bool) py.PyCFunctionWithKeywords {
            const schema = D.registry.get(op);
            return struct {
                fn call(obj: Obj, args: Obj, kwargs: Obj) callconv(.c) Obj {
                    var p = Params{ .left = if (module) null else obj };
                    // Keep each format fragment, its keywords and its C arguments together.
                    const Names = []const [:0]const u8;
                    const first = if (module)
                        .{ .fmt = "O", .names = @as(Names, &.{"input"}), .refs = .{&p.left} }
                    else
                        .{ .fmt = "", .names = @as(Names, &.{}), .refs = .{} };
                    const params = switch (schema.kind) {
                        .unary => .{ .fmt = "|", .names = @as(Names, &.{}), .refs = .{} },
                        .reduction => .{ .fmt = "|Op", .names = @as(Names, &.{ "dim", "keepdim" }), .refs = .{ &p.dim, &p.keep } },
                        .binary, .matmul => .{ .fmt = "O|", .names = @as(Names, &.{"other"}), .refs = .{&p.right} },
                        .mutation => @compileError("mutation has a dedicated binding"),
                    };
                    const fmt = first.fmt ++ params.fmt ++ "$OO:" ++ schema.name;
                    const names = pyz.keywordNames(first.names ++ params.names ++ @as(Names, &.{ "out", "backend" }));
                    const refs = first.refs ++ params.refs ++ .{ &p.out, &p.key };
                    if (@call(.auto, py.PyArg_ParseTupleAndKeywords, .{ args, kwargs, fmt, &names } ++ refs) == 0) return null;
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
                if (!module and schema.supports(.inplace)) {
                    const name = @tagName(op) ++ "_";
                    if (op == .floor_div) entries = entries ++ [_]py.PyMethodDef{pyz.unaryMethod(schema.name ++ "_", binary(op, .inplace), "Apply in place.")};
                    entries = entries ++ [_]py.PyMethodDef{if (schema.kind == .binary) pyz.unaryMethod(name, binary(op, .inplace), "Apply in place.") else pyz.noArgs(name, inplace(op), "Apply in place.")};
                }
            }
            return entries;
        }
    };
}

fn autocastDtype(target: D.Backend) ?core.DType {
    const module = py.PyImport_AddModuleRef("arvon");
    if (module == null) return null;
    defer pyz.decref(module);
    var ctx: Obj = null;
    if (py.PyObject_GetOptionalAttrString(module, "_autocast_dtype", &ctx) <= 0) return null;
    defer pyz.decref(ctx);
    var val: Obj = null;
    if (py.PyContextVar_Get(ctx, &py._Py_NoneStruct, &val) < 0 or val == null) return null;
    defer pyz.decref(val);
    if (val == &py._Py_NoneStruct) return null;
    const key = py.PyObject_GetAttrString(module, "_autocast_device");
    if (key == null) return null;
    defer pyz.decref(key);
    var device: Obj = null;
    if (py.PyContextVar_Get(key, &py._Py_NoneStruct, &device) < 0 or device == null) return null;
    defer pyz.decref(device);
    if (py.PyUnicode_CompareWithASCIIString(device, @tagName(target)) != 0) return null;
    const dtype = scalar.dtype(val) orelse return null;
    if (dtype == .float16 or dtype == .bfloat16) return dtype;
    _ = pyz.fail(py.PyExc_ValueError, "invalid autocast dtype");
    return null;
}

pub fn blasAvailable(_: Obj, _: Obj) callconv(.c) Obj {
    return py.PyBool_FromLong(@intFromBool(core.blasAvailable()));
}

pub fn blasInfo(_: Obj, _: Obj) callconv(.c) Obj {
    const info = core.blasInfo() orelse return py.Py_NewRef(&py._Py_NoneStruct);
    const mode: ?[*:0]const u8 = if (info.threading) |t| @tagName(t).ptr else null;
    const count = if (info.num_threads) |n| pyz.integer(n) else py.Py_NewRef(&py._Py_NoneStruct);
    if (count == null) return null;
    defer pyz.decref(count);
    return py.Py_BuildValue("{s:z,s:O}", "threading", mode, "num_threads", count);
}

pub fn cudaAvailable(_: Obj, _: Obj) callconv(.c) Obj {
    return py.PyBool_FromLong(@intFromBool(D.kernels.cudaAvailable()));
}

pub fn setMatmulPrecision(_: Obj, value: Obj) callconv(.c) Obj {
    if (pyz.typeCheck(value, &py.PyUnicode_Type)) {
        inline for (std.meta.tags(core.cuda.MatmulPrecision)) |mode| {
            if (py.PyUnicode_CompareWithASCIIString(value, @tagName(mode)) == 0) {
                core.cuda.precision = mode;
                return py.Py_NewRef(&py._Py_NoneStruct);
            }
        }
    }
    return pyz.fail(py.PyExc_ValueError, "expected highest, high or medium");
}
pub fn getMatmulPrecision(_: Obj, _: Obj) callconv(.c) Obj {
    return py.PyUnicode_FromString(@tagName(core.cuda.precision));
}
