//! Python Tensor ties an independent layout to its storage lifetime.
const std = @import("std");
const py = @import("py");
const pyz = @import("python.zig");
const Buffer = @import("buffer.zig").Buffer;
const core = @import("arvon");
const DType = core.DType;
const binding = @import("bindings/dispatch.zig");
const Object = pyz.Object;
const Type = [*c]py.PyTypeObject;
const Storage = @import("storage.zig").Storage;
const Layout = core.Layout;
const Host = core.CpuView;

pub const Ops = binding.Api(@This());
pub const Constructor = @import("bindings/constructor.zig").Api(@This());
pub const Devices = @import("bindings/device.zig").Api(@This());
pub const Indexing = @import("bindings/indexing.zig").Api(@This());
pub const Mutation = @import("bindings/mutation.zig").Api(@This());
const Autograd = @import("bindings/autograd.zig").Api(@This());
const Properties = @import("bindings/properties.zig").Api(@This());

pub const convert = Constructor.convert;
pub const copyTensor = Devices.copyTensor;
pub const checkWritable = Mutation.checkWritable;
pub const copyInPlace = Mutation.copyInPlace;

const Header = extern struct {
    base: py.PyObject,
    storage: *Storage,
    layout: Layout,
    writable: bool,
    // Only a root owns storage. Views retain the root, never intermediate views.
    owner: Object,
    // A view created read-only cannot gain write access through a flag change.
    may_write: bool,
    node: ?*core.GradNode,

    /// Only borrow a CPU address after dispatch has established placement.
    pub fn view(self: *const Header) Host {
        return self.borrow(&self.layout);
    }

    pub fn borrow(self: *const Header, layout: *const Layout) Host {
        std.debug.assert(self.storage.backing == .cpu);
        return .{ .layout = layout, .data = self.storage.backing.cpu.origin(), .writable = self.writable };
    }

    pub fn resource(self: *const Header) !core.device.Buffer {
        if (self.storage.backing.buffer()) |buf| {
            var resource_buf = buf;
            resource_buf.writable = self.writable;
            return resource_buf;
        }
        return core.device.Buffer.host(self.view());
    }

    pub fn makeReadOnly(self: *Header) void {
        self.writable = false;
        self.may_write = false;
    }
};

/// A layout is immutable once installed. Py_buffer may borrow its fields
/// throughout the lifetime of this object, even after its source is gone.
fn create(t: Type, storage: *Storage, layout: Layout, source: Object) Object {
    // The input layout may point into temporary dispatch or indexing storage.
    // Allocate before tp_alloc so even a failed allocation leaves no GC object.
    const spill = if (layout.shape.rank > core.Shape.inline_rank)
        core.memory.allocator.create(Layout.Spill) catch return py.PyErr_NoMemory()
    else
        null;
    const obj = py.PyType_GenericAlloc(t, 0);
    if (obj == null) {
        if (spill) |axes| core.memory.allocator.destroy(axes);
        return null;
    }
    const h = header(obj);
    h.layout = layout.clone(spill);
    h.storage = storage;
    h.node = null;
    if (source != null) {
        const src = header(source);
        h.owner = retain(if (src.owner != null) src.owner else source);
        h.may_write = src.writable and !layout.hasInternalOverlap();
    } else {
        h.owner = null;
        h.may_write = storage.source == .owned or (storage.writable() and !layout.hasInternalOverlap());
    }
    h.writable = h.may_write;
    return obj;
}

/// Consume a newly acquired storage reference, including on allocation failure.
pub fn wrap(t: Type, storage: *Storage, layout: Layout) Object {
    const obj = create(t, storage, layout, null);
    if (obj == null) storage.destroy();
    return obj;
}

pub fn allocateShape(t: Type, shape: []const isize, dtype: DType) Object {
    return allocateAt(t, shape, dtype, .cpu);
}

pub fn location(obj: Object) core.DeviceLocation {
    if (obj == null or !isTensor(obj)) return .cpu;
    return header(obj).storage.backing.location();
}

pub fn buffer(obj: Object) ?core.device.Buffer {
    if (obj == null or !isTensor(obj) or header(obj).storage.backing == .cpu) return null;
    return header(obj).resource() catch unreachable;
}

pub fn allocateAt(t: Type, shape: []const isize, dtype: DType, target: core.DeviceLocation) Object {
    var spill: Layout.Spill = undefined;
    const layout = Layout.init(dtype, shape, &spill) catch return pyz.overflow("invalid or oversized tensor shape");
    return allocatePlanned(t, &layout, target);
}

/// Bind fresh storage to the exact contiguous layout used for selection.
/// The caller has already checked that the shape and byte count fit.
pub fn allocatePlanned(t: Type, view: *const Layout, target: core.DeviceLocation) Object {
    std.debug.assert(view.offset == 0 and view.isContiguous());
    const size = view.nbytes();
    const storage = if (target == .cpu)
        Storage.allocate(size) orelse return py.PyErr_NoMemory()
    else
        Storage.allocateDevice(target, size) catch |err| return binding.failure(err);
    return wrap(t, storage, view.*);
}

pub fn header(obj: Object) *Header {
    return @ptrCast(obj);
}

fn traverse(obj: Object, visit: py.visitproc, arg: ?*anyopaque) callconv(.c) c_int {
    const status = visit.?(@ptrCast(obj.*.ob_type), arg);
    if (status != 0) return status;
    const h = header(obj);
    const ref = if (h.owner != null) h.owner else h.storage.exporter();
    return if (ref != null) visit.?(ref, arg) else 0;
}

fn dealloc(obj: Object) callconv(.c) void {
    const t = obj.*.ob_type;
    py.PyObject_GC_UnTrack(obj);
    const h = header(obj);
    if (h.node) |node| node.release();
    if (h.layout.spill()) |axes| core.memory.allocator.destroy(axes);
    if (h.owner != null) pyz.decref(h.owner) else h.storage.destroy();
    py.PyObject_GC_Del(obj);
    pyz.decref(@ptrCast(t));
}

// Direct contiguous access for freshly allocated outputs only.
pub fn output(obj: Object, comptime T: type) []align(1) T {
    const h = header(obj);
    std.debug.assert(h.owner == null and h.layout.dtype.width() == @sizeOf(T));
    const ptr: [*]align(1) T = @ptrCast(h.storage.backing.cpu.owned.ptr);
    return ptr[0..h.layout.len()];
}

pub fn retain(obj: Object) Object {
    py.Py_IncRef(obj);
    return obj;
}

pub fn recordCopy(obj: Object, result: Object) Object {
    if (result == null) return null;
    const parent = header(obj).node orelse return result;
    const h = header(result);
    if (!h.layout.dtype.isFloat()) return result;
    h.node = core.GradNode.record(.copy, header(obj).view(), null, h.view(), .{ parent, null }, @splat(false), false) catch |err| {
        pyz.decref(result);
        return binding.failure(err);
    };
    return result;
}

pub fn trackedSlice(obj: Object, view: Layout, logical: Layout) Object {
    const parent = header(obj).node.?.retain();
    defer parent.release();
    const result = shareRaw(obj, view);
    if (result == null) return null;
    header(result).node = core.GradNode.reindex(parent, header(result).view(), &logical) catch |err| {
        pyz.decref(result);
        return binding.failure(err);
    };
    return result;
}

// Only for views that preserve logical element order.
pub fn share(obj: Object, view: Layout) Object {
    const result = shareRaw(obj, view);
    if (header(obj).layout.dtype != view.dtype) return result;
    return recordCopy(obj, result);
}

pub fn shareRaw(obj: Object, view: Layout) Object {
    return create(obj.*.ob_type, header(obj).storage, view, obj);
}

fn getBuffer(obj: Object, view: [*c]py.Py_buffer, flags: c_int) callconv(.c) c_int {
    if (location(obj) != .cpu) {
        py.PyErr_SetString(py.PyExc_BufferError, "device tensors have no Python buffer; use cpu() or DLPack");
        return -1;
    }
    const h = header(obj);
    return Buffer.exportView(obj, &h.layout, h.storage.backing.cpu.origin(), h.writable, view, flags);
}

pub fn isTensorType(cls: Object) bool {
    return py.PyType_IsSubtype(cls.*.ob_type, &py.PyType_Type) != 0 and
        py.PyType_GetSlot(@ptrCast(cls), py.Py_tp_new) == @as(*const anyopaque, @ptrCast(&Constructor.construct));
}

pub fn isTensor(obj: Object) bool {
    // Detect reflected operations without caching a type across interpreters.
    return py.PyType_GetSlot(obj.*.ob_type, py.Py_tp_new) == @as(*const anyopaque, @ptrCast(&Constructor.construct));
}

/// CPU data access only. A resident object must use buffer() for access.
pub fn cpuView(obj: Object) ?Host {
    if (obj == null or !isTensor(obj) or header(obj).storage.backing != .cpu) return null;
    return header(obj).view();
}

const numeric_methods = Ops.methods(false);
var methods = numeric_methods[0..numeric_methods.len].* ++
    Devices.methods ++ Autograd.methods ++ Indexing.methods ++
    Properties.methods ++ Mutation.methods ++ Constructor.methods ++
    [_]py.PyMethodDef{.{}};
var properties = [_]py.PyGetSetDef{
    .{ .name = "device", .get = Devices.get },
    .{ .name = "grad", .get = Autograd.getGrad },
    .{ .name = "requires_grad", .get = Autograd.getRequiresGrad },
    .{ .name = "writable", .get = Mutation.getWritable, .set = Mutation.setWritable },
    .{ .name = "writeable", .get = Mutation.getWritable, .set = Mutation.setWritable },
} ++ Properties.fields ++ [_]py.PyGetSetDef{.{}};

fn slot(id: c_int, ptr: anytype) py.PyType_Slot {
    return .{ .slot = id, .pfunc = @ptrCast(@constCast(ptr)) };
}

pub fn register(module: Object) bool {
    const numeric = comptime Ops.slots();
    var slots = [_]py.PyType_Slot{
        slot(py.Py_tp_new, &Constructor.construct),
        slot(py.Py_tp_traverse, &traverse),
        slot(py.Py_tp_dealloc, &dealloc),
        slot(py.Py_tp_methods, &methods),
        slot(py.Py_tp_getset, &properties),
        slot(py.Py_tp_repr, &Properties.repr),
        slot(py.Py_mp_subscript, &Indexing.subscript),
        slot(py.Py_mp_ass_subscript, &Mutation.setItem),
        slot(py.Py_sq_length, &Indexing.length),
        slot(py.Py_sq_item, &Indexing.getItem),
        slot(py.Py_bf_getbuffer, &getBuffer),
    } ++ numeric[0..numeric.len].* ++ [_]py.PyType_Slot{
        .{},
    };
    var spec = py.PyType_Spec{
        .name = "arvon.Tensor",
        .basicsize = @sizeOf(Header),

        .flags = py.Py_TPFLAGS_DEFAULT | py.Py_TPFLAGS_IMMUTABLETYPE | py.Py_TPFLAGS_HAVE_GC,
        .slots = &slots,
    };
    const t = py.PyType_FromSpec(&spec);
    if (t == null) return false;
    defer pyz.decref(t);
    return py.PyModule_AddObjectRef(module, "Tensor", t) == 0;
}
