//! Private mimalloc instance linked into the extension. Only blocks obtained
//! from this allocator may be passed to mi_free.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Alignment = std.mem.Alignment;

extern fn mi_malloc_aligned(size: usize, alignment: usize) ?[*]u8;
extern fn mi_free(ptr: [*]u8) void;

pub const allocator: Allocator = .{
    .ptr = undefined,
    .vtable = &.{
        .alloc = alloc,
        .resize = Allocator.noResize,
        .remap = Allocator.noRemap,
        .free = free,
    },
};

fn alloc(_: *anyopaque, len: usize, alignment: Alignment, _: usize) ?[*]u8 {
    return mi_malloc_aligned(len, alignment.toByteUnits());
}

fn free(_: *anyopaque, memory: []u8, _: Alignment, _: usize) void {
    mi_free(memory.ptr);
}
