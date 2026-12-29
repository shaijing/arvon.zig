//! Autocast chooses effective input types before inference. Temporary host
//! conversions live for exactly one call, including any residual snapshot.
const std = @import("std");
const core = @import("../root.zig");
const View = core.CpuView;
const DType = core.DType;
const Policy = @import("schema.zig").Autocast;

pub fn policy(rule: Policy, a: DType, b: ?DType, precision: ?DType) !?DType {
    const dtype = precision orelse return null;
    if (dtype != .float16 and dtype != .bfloat16) return error.InvalidCast;
    return switch (rule) {
        .none => null,
        .matmul_fp32_pair => if (a == .float32 and b == .float32) dtype else null,
    };
}

pub const Buffers = struct {
    layouts: [2]core.Layout = undefined,
    owned: [2]?[]align(64) u8 = @splat(null),
    pub fn plan(self: *Buffers, index: u1, src: *const core.Layout, dtype: DType) *const core.Layout {
        if (src.dtype == dtype) return src;
        self.layouts[index] = core.Layout.dense(dtype, src.dims());
        return &self.layouts[index];
    }

    pub fn convert(self: *Buffers, index: u1, src: View, layout: *const core.Layout) !View {
        if (src.layout.dtype == layout.dtype) return src;
        const dtype = layout.dtype;
        std.debug.assert(self.owned[index] == null and layout == &self.layouts[index]);
        if (src.layout.dtype != .float32 or (dtype != .bfloat16 and dtype != .float16)) return error.InvalidCast;
        const bytes = try core.storage_cache.allocator.alignedAlloc(u8, .@"64", src.len() * 2);
        self.owned[index] = bytes;
        switch (dtype) {
            inline .float16, .bfloat16 => |d| {
                const ptr: [*]d.Type() = @ptrCast(bytes.ptr);
                for (0..src.len()) |i| ptr[i] = try core.cast(d.Type(), src.read(f32, i));
            },
            else => unreachable,
        }
        return .{ .layout = layout, .data = bytes.ptr };
    }
    pub fn deinit(self: *Buffers) void {
        for (self.owned) |s| if (s) |bytes| core.storage_cache.allocator.free(bytes);
        self.* = .{};
    }
};

test "autocast only targets eligible pairs and reads strided data" {
    try std.testing.expect(try policy(.matmul_fp32_pair, .float32, .float64, .float16) == null);
    var values = [_]f32{ 1, 2, 3 };
    var buffers: Buffers = .{};
    defer core.storage_cache.emptyCache();
    defer buffers.deinit();
    const reversed = core.Layout.vector(.float32, 3).slice(2, 3, -1);
    const v = View{ .layout = &reversed, .data = std.mem.sliceAsBytes(&values).ptr };
    const layout = buffers.plan(0, v.layout, .float16);
    try std.testing.expect(buffers.owned[0] == null);
    const dst = try buffers.convert(0, v, layout);
    try std.testing.expectEqual(@as(f16, 3), dst.read(f16, 0));
}
