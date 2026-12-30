//! Allocation policy for memory owned by arvon. Foreign buffers and device
//! pointers keep their original release callbacks.
const std = @import("std");
const builtin = @import("builtin");
const options = @import("build_options");

pub const storage_cache_enabled = builtin.is_test or options.storage_cache;

pub const allocator: std.mem.Allocator = if (builtin.is_test)
    std.testing.allocator
else if (options.mimalloc)
    @import("allocators/mimalloc.zig").allocator
else if (builtin.link_libc)
    std.heap.c_allocator
else
    std.heap.page_allocator;

pub const name: []const u8 = if (builtin.is_test)
    "testing"
else if (options.mimalloc)
    "mimalloc"
else if (builtin.link_libc)
    "libc"
else
    "page";
