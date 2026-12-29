//! CPython device names and explicit storage transfers. A resident operand
//! carries only layout metadata through TensorView. All device access uses the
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
const View = core.TensorView;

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

fn copy(dst: ?Buffer, out: View, src: ?Buffer, in: View) !void {
    const dev = core.Device{ .location = if (dst) |buf| buf.location else src.?.location };
    try dev.copy(dst orelse try Buffer.host(out), out, src orelse try Buffer.host(in), in);
}

/// Copy into a device tensor. Snapshot a device source before writing an
/// arbitrary slice, since two DLPack leases may refer to the same allocation.
pub fn assign(obj: Obj, out: View, src: ?Buffer, in: View) !void {
    const dst = T.buffer(obj).?;
    if (src) |input| {
        if (!input.location.eql(dst.location)) return error.DeviceMismatch;
        const dev = core.Device{ .location = dst.location };
        var tmp = try dev.allocate(in.nbytes());
        defer tmp.deinit(core.memory.allocator);
        var dense = View{ .data = (&[_]u8{}).ptr, .dtype = in.dtype, .writable = true };
        dense.setContiguous(in.dims());
        try dev.copy(tmp.buffer().?, dense, input, in);
        return dev.copy(dst, out, tmp.buffer().?, dense);
    }
    try copy(dst, out, null, in);
}

pub fn transfer(obj: Obj, target: Location, force_copy: bool) Obj {
    const h = T.header(obj);
    const from = T.location(obj);
    if (from.eql(target) and !force_copy) return T.retain(obj);
    if (from == .cpu and target == .cpu) return T.convert(obj.*.ob_type, h.view(), h.desc.meta.dtype);
    if (h.node != null) return pyz.fail(py.PyExc_RuntimeError, "detach() before transferring a tensor that requires gradients");
    if (from != .cpu and target != .cpu and !from.eql(target))
        return pyz.fail(py.PyExc_ValueError, "transfer through cpu() before switching accelerators");
    const result = T.allocateAt(obj.*.ob_type, h.desc.meta.dims(), h.desc.meta.dtype, target);
    if (result == null) return null;
    copy(T.buffer(result), T.header(result).view(), T.buffer(obj), h.view()) catch |err| {
        pyz.decref(result);
        return failure(err);
    };
    return result;
}

pub fn readItem(obj: Obj, view: View, index: usize, out: []u8) !void {
    var scalar = view;
    scalar.offset = view.position(index);
    scalar.ndim = 0;
    var local = View.fromBytes(out, view.dtype);
    local.writable = true;
    try copy(null, local, T.buffer(obj), scalar);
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
