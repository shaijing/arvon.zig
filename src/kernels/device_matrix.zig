//! Normalize a GPU input to dense logical order without a host round trip.
//! The contracted offsets are computed by the same matmul plan for both
//! device backends. Only materialized operands own a temporary allocation.
const core = @import("../root.zig");
const device = @import("../core/device.zig");
const View = core.TensorView;

pub fn dense(src: View) View {
    var result = View{ .data = (&[_]u8{}).ptr, .dtype = src.dtype };
    result.setContiguous(src.dims());
    return result;
}

pub const Input = struct {
    buffer: device.Buffer,
    offset: usize,
    owned: ?core.Storage = null,

    pub fn init(src: View, buf: device.Buffer) device.Error!Input {
        const offset: usize = @intCast(src.offset);
        const origin = if (buf.location == .cuda) @intFromPtr(buf.handle) else 0;
        if (src.isContiguous() and (origin + offset) % src.dtype.width() == 0)
            return .{ .buffer = buf, .offset = offset };
        const dev = device.Device{ .location = buf.location };
        var tmp = try dev.allocate(src.nbytes());
        errdefer tmp.deinit(core.memory.allocator);
        const target = tmp.buffer().?;
        var packed_view = dense(src);
        packed_view.writable = true;
        try dev.copy(target, packed_view, buf, src);
        return .{ .buffer = target, .offset = 0, .owned = tmp };
    }

    pub fn deinit(self: *Input) void {
        if (self.owned) |*owned| owned.deinit(core.memory.allocator);
        self.* = undefined;
    }
};
