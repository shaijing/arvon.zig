//! Autocast chooses effective input types before inference. Temporary host
//! conversions live for exactly one call, including any residual snapshot.
const std = @import("std");
const core = @import("../root.zig");
const View = core.TensorView;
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
    owned: [2]?[]align(64) u8 = @splat(null),
    pub fn convert(self: *Buffers, index: u1, src: View, dtype: DType) !View {
        if (src.dtype == dtype) return src;
        if (src.dtype != .float32 or (dtype != .bfloat16 and dtype != .float16)) return error.InvalidCast;
        const bytes = try core.storage_cache.allocator.alignedAlloc(u8, .@"64", src.len() * 2);
        self.owned[index] = bytes;
        switch (dtype) {
            inline .float16, .bfloat16 => |d| {
                const ptr: [*]d.Type() = @ptrCast(bytes.ptr);
                for (0..src.len()) |i| ptr[i] = try core.cast(d.Type(), src.read(f32, i));
            },
            else => unreachable,
        }
        var view = View{ .dtype = dtype, .data = bytes.ptr };
        view.setContiguous(src.dims());
        return view;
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
    const v = View.fromBytes(std.mem.sliceAsBytes(&values), .float32).slice(2, 3, -1);
    const dst = try buffers.convert(0, v, .float16);
    try std.testing.expectEqual(@as(f16, 3), dst.read(f16, 0));
}
