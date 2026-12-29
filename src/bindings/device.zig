//! CPython device names and explicit storage transfers. A resident operand
//! carries only layout metadata through Layout. All device access uses the
//! opaque handle owned by the root storage.
const std = @import("std");
const py = @import("py");
const pyz = @import("../python.zig");
const T = @import("../tensor.zig");
const core = @import("zigo");
const failure = @import("dispatch.zig").failure;
const Obj = pyz.Object;
const Location = core.DeviceLocation;
const Buffer = core.device.Buffer;
const Layout = core.Layout;

pub fn parse(obj: Obj) ?Location {
    if (py.PyType_IsSubtype(obj.*.ob_type, &py.PyUnicode_Type) == 0) {
        _ = pyz.fail(py.PyExc_TypeError, "expected a device string");
        return null;
    }
    var n: pyz.Count = 0;
    const s = py.PyUnicode_AsUTF8AndSize(obj, &n);
    if (s == null) return null;
    return Location.parse(s[0..@intCast(n)]) orelse {
        _ = pyz.fail(py.PyExc_ValueError, "device must be 'cpu', 'cuda[:index]' or 'metal[:index]'");
        return null;
    };
}

pub fn get(obj: Obj, _: ?*anyopaque) callconv(.c) Obj {
    return switch (T.location(obj)) {
        .cpu => py.PyUnicode_FromString("cpu"),
        .cuda => |id| py.PyUnicode_FromFormat("cuda:%u", id),
        .metal => |id| py.PyUnicode_FromFormat("metal:%u", id),
    };
}

/// Device-to-device assignment uses a snapshot because two imported
/// buffers can alias even if the two Python owners are unrelated.
pub fn assign(obj: Obj, out: *const Layout, src: Buffer, input: *const Layout) !void {
    const dst = try T.header(obj).resource();
    const dev = core.Device{ .location = dst.location };
    if (src.location == .cpu) return dev.copy(dst, out, src, input);
    if (!src.location.eql(dst.location)) return error.DeviceMismatch;
    var tmp = try dev.allocate(input.nbytes());
    defer tmp.deinit(core.memory.allocator);
    const dense = Layout.dense(input.dtype, input.dims());
    try dev.copy(tmp.buffer().?, &dense, src, input);
    return dev.copy(dst, out, tmp.buffer().?, &dense);
}

fn transferData(dst: Obj, src: Obj) !void {
    const out = T.header(dst);
    const input = T.header(src);
    const dev = core.Device{ .location = if (T.location(dst) == .cpu) T.location(src) else T.location(dst) };
    try dev.copy(try out.resource(), &out.layout, try input.resource(), &input.layout);
}

pub fn transfer(obj: Obj, target: Location, force_copy: bool) Obj {
    const h = T.header(obj);
    const from = T.location(obj);
    if (from.eql(target) and !force_copy) return T.retain(obj);
    if (from == .cpu and target == .cpu) return T.convert(obj.*.ob_type, h.view(), h.layout.dtype);
    if (h.node != null) return pyz.fail(py.PyExc_RuntimeError, "detach() before transferring a tensor that requires gradients");
    if (from != .cpu and target != .cpu and !from.eql(target))
        return pyz.fail(py.PyExc_ValueError, "transfer through cpu() before switching accelerators");
    const result = T.allocateAt(obj.*.ob_type, h.layout.dims(), h.layout.dtype, target);
    if (result == null) return null;
    transferData(result, obj) catch |err| {
        pyz.decref(result);
        return failure(err);
    };
    return result;
}

pub fn readItem(obj: Obj, layout: *const Layout, index: usize, out: []u8) !void {
    var scalar = Layout.dense(layout.dtype, &.{});
    scalar.offset = layout.position(index);
    const local = Layout.dense(layout.dtype, &.{});
    const dev = core.Device{ .location = T.location(obj) };
    const dst = try Buffer.host(.{ .data = out.ptr, .layout = &local, .writable = true });
    try dev.copy(dst, &local, try T.header(obj).resource(), &scalar);
}

fn to(obj: Obj, args: Obj, kwargs: Obj) callconv(.c) Obj {
    const names = pyz.keywordNames(&.{ "device", "copy" });
    var arg: Obj = null;
    var force: c_int = 0;
    if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "O|$p:to", &names, &arg, &force) == 0) return null;
    const target = parse(arg) orelse return null;
    if (target == .cpu and T.location(obj) == .cpu and force != 0) return T.copyTensor(obj, null);
    return transfer(obj, target, force != 0);
}

fn cpu(obj: Obj, _: Obj) callconv(.c) Obj {
    return transfer(obj, .cpu, false);
}

fn accelerator(comptime kind: std.meta.Tag(Location)) py.PyCFunctionWithKeywords {
    return struct {
        fn run(obj: Obj, args: Obj, kwargs: Obj) callconv(.c) Obj {
            const names = pyz.keywordNames(&.{"index"});
            var index: c_int = 0;
            if (py.PyArg_ParseTupleAndKeywords(args, kwargs, "|i", &names, &index) == 0) return null;
            if (index < 0) return pyz.fail(py.PyExc_ValueError, "device index must be nonnegative");
            return transfer(obj, @unionInit(Location, @tagName(kind), @intCast(index)), false);
        }
    }.run;
}

pub const methods = [_]py.PyMethodDef{
    pyz.keywords("to", to, 0, "Move to a device. copy=True forces an independent tensor."),
    pyz.noArgs("cpu", cpu, "Transfer to CPU memory."),
    pyz.keywords("cuda", accelerator(.cuda), 0, "Transfer to CUDA memory on the selected device."),
    pyz.keywords("metal", accelerator(.metal), 0, "Transfer to a Metal buffer on the selected device."),
};
