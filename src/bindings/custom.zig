const py = @import("py");
const pyz = @import("../python.zig");
const Obj = pyz.Object;

/// A view of a newly computed tensor is a valid fresh result. A view of
/// an operand, including one re-imported through DLPack, is not.
pub fn checkResult(_: Obj, args: Obj) callconv(.c) Obj {
    const T = @import("../tensor.zig");
    const n = py.PyTuple_Size(args);
    if (n < 2) return pyz.fail(py.PyExc_TypeError, "expected a result and at least one input");
    const result = py.PyTuple_GetItem(args, 0);
    if (!T.isTensor(result)) return pyz.fail(py.PyExc_TypeError, "expected Tensor result");
    const h = T.header(result);
    const message = "custom kernel must return fresh storage";
    if (h.storage.source != .owned) return pyz.fail(py.PyExc_ValueError, message);
    for (1..@intCast(n)) |i| {
        const input = py.PyTuple_GetItem(args, @intCast(i));
        if (!T.isTensor(input)) return pyz.fail(py.PyExc_TypeError, "expected Tensor input");
        const other = T.header(input);
        if (h.storage == other.storage) return pyz.fail(py.PyExc_ValueError, message);
        if (h.storage.backing.buffer()) |dst| {
            const src = other.storage.backing.buffer() orelse continue;
            if (!dst.location.eql(src.location) or dst.size == 0 or src.size == 0) continue;
            const a = @intFromPtr(dst.handle);
            const b = @intFromPtr(src.handle);
            if (a < b +| src.size and b < a +| dst.size) return pyz.fail(py.PyExc_ValueError, message);
        } else if (other.storage.backing == .cpu and h.view().overlaps(other.view())) {
            return pyz.fail(py.PyExc_ValueError, message);
        }
    }
    return T.retain(result);
}
