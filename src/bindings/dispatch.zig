//! Adapt Python arguments and output lifetimes to the static Zig dispatcher.
const std = @import("std");
const py = @import("py");
const pyz = @import("../python.zig");
const nd = @import("../dimensions.zig");
const scalar = @import("../scalar.zig");
const Buffer = @import("../buffer.zig").Buffer;
const core = @import("arvon");
const D = core.dispatch;
const Operator = D.Operator;
const View = core.CpuView;
const Obj = pyz.Object;

pub fn failure(err: anyerror) Obj {
    return switch (err) {
        error.UnsupportedDeviceCast => pyz.fail(py.PyExc_TypeError, "resident autocast requires a device conversion kernel"),
        error.TrackedMutation => pyz.fail(py.PyExc_RuntimeError, "in-place and out= are disabled while tracking gradients"),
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
        error.CudnnUnavailable => pyz.fail(py.PyExc_RuntimeError, "cuDNN unavailable, install arvon[cudnn]"),
        error.CutensorUnavailable => pyz.fail(py.PyExc_RuntimeError, "cuTENSOR unavailable, install arvon[cuda]"),
        error.NppUnavailable => pyz.fail(py.PyExc_RuntimeError, "NPP unavailable, install arvon[cuda]"),
        error.CudaUnavailable => pyz.fail(py.PyExc_RuntimeError, "CUDA runtime, cuBLAS or GPU unavailable"),
        error.CudaFailure => pyz.fail(py.PyExc_RuntimeError, "CUDA execution failed"),
        error.UnsupportedBackend => pyz.fail(py.PyExc_ValueError, "backend does not support this operation"),
        error.UnsupportedGradient => pyz.fail(py.PyExc_TypeError, "gradient unsupported for this operation or dtype"),
        error.Nonlinear => pyz.fail(py.PyExc_ValueError, "trans requires a linear function"),
        error.InvalidGradient => pyz.fail(py.PyExc_ValueError, "gradient must match the output shape; non-scalar outputs require a seed"),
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
        inline for (std.meta.tags(D.DispatchKey)) |key| {
            if (py.PyUnicode_CompareWithASCIIString(arg, @tagName(key).ptr) == 0) return key;
        }
    }
    _ = pyz.fail(py.PyExc_ValueError, "expected auto, cpu, cuda, metal or meta backend");
    return null;
}

fn axesFor(rank: usize, arg: Obj, options: *D.Options) bool {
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

fn diagnostic(comptime op: Operator, plan: *const D.Call(op), dst: *const core.Layout, mode: D.OutputMode) Obj {
    const report = D.kernels.explain(op, plan.target.backend, &plan.query(dst));
    const rejected = py.PyList_New(0);
    if (rejected == null) return null;
    defer pyz.decref(rejected);
    for (report.rejected[0..report.count]) |r| {
        const entry = py.Py_BuildValue("(ss)", r.name.ptr, @tagName(r.reason).ptr);
        if (entry == null) return null;
        defer pyz.decref(entry);
        if (py.PyList_Append(rejected, entry) < 0) return null;
    }
    const shape = nd.tuple(plan.output.dims());
    if (shape == null) return null;
    defer pyz.decref(shape);
    const kernel: [*c]const u8 = if (report.name) |name| name.ptr else null;
    return py.Py_BuildValue("{s:s,s:s,s:O,s:s,s:s,s:z,s:O,s:O,s:O,s:K}", "operator", D.registry.get(op).name.ptr, "backend", @tagName(plan.target.backend).ptr, "shape", shape, "dtype", plan.output.dtype.name().ptr, "accumulator", plan.types.accumulator.name().ptr, "kernel", kernel, "rejected", rejected, "staged", if (mode == .temporary) &py._Py_TrueStruct else &py._Py_FalseStruct, "fallback", if (report.fallback) &py._Py_TrueStruct else &py._Py_FalseStruct, "workspace_bytes", @as(c_ulonglong, report.needs.shared_bytes));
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
        fn execute(comptime op: Operator, p: Params) Obj {
            const schema = comptime D.registry.get(op);
            const kind = schema.kind;
            const out = if (p.mode == .inplace) p.left else if (p.out == &py._Py_NoneStruct) null else p.out;
            const mode = if (out != null and p.mode != .inplace) D.Mode.out else p.mode;
            var options = D.Options{ .mode = mode, .backend = backend(p.key) orelse return null, .keep = p.keep != 0 };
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
                    if (mode != .functional or (options.backend != .auto and options.backend != .cpu) or p.explain)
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
            var av: ?D.AbstractValue = if (lhs) T.header(p.left).layout.abstractify() else if (borrowed) temporary.abstractify() else null;
            var bv: ?D.AbstractValue = if (rhs) T.header(p.right).layout.abstractify() else null;
            var lhs_axes: core.Shape.Axes = undefined;
            var rhs_axes: core.Shape.Axes = undefined;
            if (options.backend == .meta) {
                if (av == null) av = abstractInput(p.left, &lhs_axes);
                if (py.PyErr_Occurred() != null) return null;
                if (bv == null and p.right != null) bv = abstractInput(p.right, &rhs_axes);
                if (py.PyErr_Occurred() != null) return null;
            }
            if ((av == null and bv == null) or (kind != .binary and (av == null or (schema.arity() == 2 and bv == null)))) {
                return if (p.slot) pyz.notImplemented() else pyz.fail(py.PyExc_TypeError, "expected Tensor operands");
            }
            if (kind == .binary and (av == null or bv == null)) {
                const other = if (av == null) p.left else p.right;
                const weak = scalar.infer(other) orelse return if (p.slot and mode == .functional) pyz.notImplemented() else pyz.fail(py.PyExc_TypeError, "expected a numeric scalar or Tensor");
                if (av == null) av = D.AbstractValue.scalar(weak) else bv = D.AbstractValue.scalar(weak);
            }
            if (kind == .reduction and !axesFor(av.?.shape.rank, p.dim, &options)) return null;
            if (schema.autocast != .none) {
                options.precision = autocastDtype();
                if (py.PyErr_Occurred() != null) return null;
            }
            if (options.backend == .meta) {
                if (p.explain) return pyz.fail(py.PyExc_ValueError, "meta does not select kernels");
                var axes: core.Shape.Axes = undefined;
                const inferred = D.infer(op, av.?, bv, options, &axes) catch |err| return failure(err);
                return metaResult(inferred.result);
            }
            if (lhs) options.lhs = T.header(p.left).storage.backing.location();
            if (rhs) options.rhs = T.header(p.right).storage.backing.location();
            if (out != null) options.dst = T.header(out).storage.backing.location();
            var call = D.bind(op, av.?, bv, options, .{
                .parents = .{ if (lhs) T.header(p.left).node else null, if (rhs) T.header(p.right).node else null },
                .destination = if (out != null) T.header(out).node else null,
            }) catch |err| return failure(err);
            defer call.deinit();
            var a: ?View = null;
            var b: ?View = null;
            var bytes: [16]u8 = undefined;
            const resident = call.target.resident();
            if (!resident) {
                if (lhs) a = T.header(p.left).view() else if (borrowed) a = .{ .data = @ptrFromInt(origin), .layout = &temporary };
                if (rhs) b = T.header(p.right).view();
            }
            if (kind == .binary and (!lhs or !rhs)) {
                temporary = core.Layout.dense(if (!lhs) call.types.lhs else call.types.rhs.?, &.{}, null);
                const sv = scalarView(&bytes, &temporary, if (!lhs) p.left else p.right) orelse return null;
                if (!lhs) a = sv else b = sv;
            }
            if (out != null and !T.checkWritable(out)) return null;
            const left = if (resident and lhs) &T.header(p.left).layout else a.?.layout;
            const right = if (resident and rhs) &T.header(p.right).layout else if (b) |v| v.layout else null;
            call.prepare(left, right) catch |err| return failure(err);
            if (kind == .reduction and !p.explain and (p.dim == null or p.dim == &py._Py_NoneStruct) and !options.keep and out == null and !call.recording.tracking()) {
                const value = if (resident)
                    call.scalarResident(T.buffer(p.left).?) catch |err| return failure(err)
                else
                    call.scalar(a.?) catch |err| return failure(err);
                return switch (value) {
                    inline else => |x| scalar.box(x),
                };
            }
            const host_out = if (out != null and !resident) T.header(out).view() else null;
            var device_a = if (resident and lhs) T.buffer(p.left) else null;
            var device_b = if (resident and rhs) T.buffer(p.right) else null;
            const device_out = if (resident and out != null) T.buffer(out) else null;
            const output_mode: D.OutputMode = if (out == null)
                .allocate
            else if (resident)
                call.deviceOutput(&T.header(out).layout, device_out.?, device_a, device_b) catch |err| return failure(err)
            else
                call.hostOutput(host_out.?, a.?, b) catch |err| return failure(err);
            var dense: core.Layout = undefined;
            var output_spill: core.Layout.Spill = undefined;
            const dst = if (output_mode == .direct) &T.header(out).layout else blk: {
                // Device kernels cast promoted in-place results before the byte copy.
                dense = if (resident and kind == .binary and output_mode == .temporary)
                    core.Layout.dense(T.header(out).layout.dtype, call.output.dims(), &output_spill)
                else
                    call.outputLayout(&output_spill);
                break :blk &dense;
            };
            if (p.explain) return diagnostic(op, &call, dst, output_mode);
            const choice = call.select(dst) catch |err| return failure(err);
            var uploaded: ?core.Storage = null;
            defer if (uploaded) |*storage| storage.deinit(core.memory.allocator);
            if (resident and kind == .binary and (!lhs or !rhs)) {
                const dev = core.Device{ .location = call.target.location };
                const sv = if (!lhs) a.? else b.?;
                const host = core.device.Buffer.host(sv) catch |err| return failure(err);
                uploaded = dev.allocate(sv.nbytes()) catch |err| return failure(err);
                const buffer = uploaded.?.buffer().?;
                dev.copy(buffer, sv.layout, host, sv.layout) catch |err| return failure(err);
                if (!lhs) device_a = buffer else device_b = buffer;
            }
            call.materialize(&a, &b) catch |err| return failure(err);
            if (output_mode == .direct) {
                const done = if (resident)
                    call.executeResident(choice, dst, device_a.?, device_b, device_out.?)
                else
                    call.execute(choice, host_out.?, a.?, b);
                done catch |err| return failure(err);
                return T.retain(out);
            }
            var cls: Obj = null;
            defer if (cls != null) pyz.decref(cls);
            const typ = if (owner != null) owner.*.ob_type else if (out != null) out.*.ob_type else blk: {
                const mod = py.PyImport_AddModule("arvon._native");
                if (mod == null) return null;
                cls = py.PyObject_GetAttrString(mod, "Tensor");
                if (cls == null) return null;
                if (!T.isTensorType(cls)) return pyz.fail(py.PyExc_TypeError, "expected native Tensor type");
                break :blk @as([*c]py.PyTypeObject, @ptrCast(cls));
            };
            const result = T.allocatePlanned(typ, dst, call.target.location);
            if (result == null) return null;
            const h = T.header(result);
            const done = if (resident) call.executeResident(choice, &h.layout, device_a.?, device_b, T.buffer(result).?) else call.execute(choice, h.view(), a.?, b);
            done catch |err| {
                pyz.decref(result);
                return failure(err);
            };
            if (output_mode == .temporary) {
                defer pyz.decref(result);
                if (!resident) return T.copyInPlace(out, result);
                // The result is a fresh allocation. A general assignment
                // would snapshot it again to protect potentially aliased imports.
                const dev = core.Device{ .location = call.target.location };
                dev.copy(device_out.?, &T.header(out).layout, T.buffer(result).?, &h.layout) catch |err| return failure(err);
                return T.retain(out);
            }
            if (call.recording.tracking()) h.node = call.record(a.?, b, h.view()) catch |err| {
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
            const schema = D.registry.get(id);
            if (schema.kind == .mutation or (p.right != null) != (schema.arity() == 2) or (schema.kind != .reduction and (p.keep != 0 or p.dim != null)))
                return pyz.fail(py.PyExc_TypeError, "arguments do not match primitive signature");
            return switch (id) {
                inline else => |op| execute(op, p),
            };
        }

        pub fn slots() []const py.PyType_Slot {
            @setEvalBranchQuota(50000);
            comptime var entries: []const py.PyType_Slot = &.{};
            inline for (D.registry.operators) |op| {
                const s = comptime D.registry.get(op);
                if (s.slots.functional) |slot| {
                    const id = @field(py, "Py_nb_" ++ @tagName(slot));
                    const ptr = if (comptime s.arity() == 1) unary(op).? else binary(op, .functional).?;
                    entries = entries ++ [_]py.PyType_Slot{.{ .slot = id, .pfunc = @ptrCast(@constCast(ptr)) }};
                    if (s.slots.inplace) {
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
    const module = py.PyImport_AddModule("arvon");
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
    return py.PyBool_FromLong(@intFromBool(D.kernels.cudaAvailable()));
}
