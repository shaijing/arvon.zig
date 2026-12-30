//! Adapt CPython buffers to native tensor dtypes and layouts.
const std = @import("std");
const py = @import("py");
const pyz = @import("python.zig");
const core = @import("arvon");
const DType = core.DType;
const Count = pyz.Count;

/// Acquire in place and release once. Some exporters store shape and stride
/// data inside the Py_buffer itself, so the descriptor must not move.
pub const Buffer = struct {
    view: py.Py_buffer,
    dtype: DType,
    writable: bool,

    pub fn acquireStrided(self: *Buffer, obj: pyz.Object) bool {
        const v = &self.view;
        if (py.PyObject_GetBuffer(obj, v, py.PyBUF_FORMAT | py.PyBUF_STRIDES) != 0) return false;
        const dtype = if (v.format == null) null else DType.fromFormat(std.mem.span(v.format), v.itemsize);
        if (v.ndim < 0 or v.ndim > core.Shape.max_rank or (v.ndim > 0 and v.shape == null) or v.suboffsets != null or dtype == null or v.len < 0 or
            @rem(v.len, v.itemsize) != 0 or (v.len > 0 and v.buf == null))
        {
            self.release();
            py.PyErr_SetString(py.PyExc_TypeError, "expected a direct native-endian numeric buffer");
            return false;
        }
        self.writable = v.readonly == 0;
        self.dtype = dtype.?;
        return true;
    }

    pub fn acquire(self: *Buffer, obj: pyz.Object, raw: ?DType) bool {
        if (raw) |dtype| {
            // Do not expose writable object references as raw numeric data.
            if (py.PyObject_GetBuffer(obj, &self.view, py.PyBUF_FORMAT | py.PyBUF_C_CONTIGUOUS) != 0) {
                if (py.PyErr_ExceptionMatches(py.PyExc_BufferError) == 0) return false;
                py.PyErr_Clear();
                if (py.PyObject_GetBuffer(obj, &self.view, py.PyBUF_SIMPLE) != 0) return false;
                self.writable = false;
            } else {
                self.writable = self.view.readonly == 0 and self.view.format != null and
                    DType.fromFormat(std.mem.span(self.view.format), self.view.itemsize) != null;
            }
            if (self.view.len < 0 or (self.view.len > 0 and self.view.buf == null)) {
                self.release();
                py.PyErr_SetString(py.PyExc_BufferError, "invalid raw buffer");
                return false;
            }
            self.dtype = dtype;
            return true;
        }
        return self.acquireStrided(obj);
    }

    pub fn importLayout(self: *const Buffer, origin: *usize, spill: ?*core.Layout.Spill) ?core.Layout {
        const v = &self.view;
        const rank: usize = @intCast(v.ndim);
        const shape: []const isize = if (rank == 0) &.{} else v.shape[0..rank];
        const strides: []const isize = if (rank == 0 or v.strides == null) &.{} else v.strides[0..rank];
        if (core.Layout.external(self.dtype, @intFromPtr(v.buf), shape, strides, origin, spill)) |result| {
            if (result.nbytes() == v.len) return result;
        }
        py.PyErr_SetString(py.PyExc_BufferError, "invalid buffer layout");
        return null;
    }

    pub fn isContiguous(self: *const Buffer) bool {
        return py.PyBuffer_IsContiguous(&self.view, 'C') != 0;
    }

    /// The caller has validated count >= -1 and offset >= 0.
    pub fn rangeLength(nbytes: Count, dtype: DType, count: Count, offset: Count) ?Count {
        const width: Count = @intCast(dtype.width());
        const remaining = nbytes - offset;
        if (remaining < 0 or count > @divTrunc(remaining, width) or (count == -1 and @rem(remaining, width) != 0)) {
            _ = pyz.fail(py.PyExc_ValueError, "buffer range does not fit a whole number of requested elements");
            return null;
        }
        return if (count == -1) @divTrunc(remaining, width) else count;
    }

    pub fn range(self: *const Buffer, count: Count, offset: Count, origin: *usize) ?core.Layout {
        if (!self.isContiguous()) {
            py.PyErr_SetString(py.PyExc_BufferError, "a byte range requires contiguous data");
            return null;
        }
        const n = rangeLength(self.view.len, self.dtype, count, offset) orelse return null;
        origin.* = @intFromPtr(self.bytes().ptr);
        var view = core.Layout.vector(self.dtype, @intCast(n));
        view.offset = offset;
        return view;
    }

    pub fn bytes(self: *const Buffer) []const u8 {
        std.debug.assert(self.isContiguous());
        if (self.view.len == 0) return &.{};
        const data: [*]const u8 = @ptrCast(self.view.buf.?);
        return data[0..@intCast(self.view.len)];
    }

    pub fn release(self: *Buffer) void {
        py.PyBuffer_Release(&self.view);
    }

    /// The exporter owns the layout, including the shape and stride pointers.
    pub fn exportView(obj: pyz.Object, layout: *core.Layout, origin: [*]const u8, writable: bool, view: [*c]py.Py_buffer, flags: c_int) c_int {
        const tensor = core.CpuView{ .layout = layout, .data = origin, .writable = writable };
        if (flags & py.PyBUF_FORMAT != 0 and layout.dtype.format() == null) {
            py.PyErr_SetString(py.PyExc_BufferError, "no BF16 buffer format; use bf16_bits() or astype('float32')");
            return -1;
        }
        const wants_strides = flags & py.PyBUF_STRIDES == py.PyBUF_STRIDES;
        const c_order = tensor.isContiguous();
        const f_order = layout.contiguousOrder(true);
        if ((!c_order and (!wants_strides or flags & py.PyBUF_C_CONTIGUOUS == py.PyBUF_C_CONTIGUOUS)) or
            (!f_order and flags & py.PyBUF_F_CONTIGUOUS == py.PyBUF_F_CONTIGUOUS) or
            (!c_order and !f_order and flags & py.PyBUF_ANY_CONTIGUOUS == py.PyBUF_ANY_CONTIGUOUS))
        {
            py.PyErr_SetString(py.PyExc_BufferError, "a contiguous buffer requires a copy of this view");
            return -1;
        }
        if (py.PyBuffer_FillInfo(view, obj, @constCast(tensor.first()), @intCast(tensor.nbytes()), @intFromBool(!tensor.writable), flags) != 0) return -1;
        view.*.itemsize = @intCast(layout.dtype.width());
        if (flags & py.PyBUF_FORMAT != 0) view.*.format = @constCast(layout.dtype.format().?.ptr);
        if (flags & py.PyBUF_ND != 0) {
            view.*.ndim = @intCast(layout.shape.rank);
            view.*.shape = if (layout.shape.rank == 0) null else @constCast(layout.dims().ptr);
        }
        if (wants_strides and layout.shape.rank != 0) view.*.strides = @constCast(layout.steps().ptr);
        return 0;
    }
};
