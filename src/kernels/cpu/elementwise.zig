//! Common CPU loop for a writable output followed by zero or more inputs.
//! The operation supplies scalar evaluation and optionally a SIMD prefix.
//! A checked call completes a read-only pass before any worker writes.
const DType = @import("../../dtype.zig").DType;
const toType = @import("../../dtype.zig").cast;
const iterator = @import("../../core/iterator.zig");
const parallel = @import("parallel.zig");
const Error = parallel.Error;

pub fn ElementwiseKernel(comptime operands: usize, comptime Operation: type) type {
    const Iterator = iterator.TensorIterator(operands);
    return struct {
        const Self = @This();
        it: *const Iterator,
        op: Operation,
        check: bool,

        pub fn run(it: *const Iterator, op: Operation, check_first: bool) Error!void {
            if (it.len == 0) return;
            var job = Self{ .it = it, .op = op, .check = check_first };
            if (check_first) {
                try parallel.forRange(it.len, &job, execute);
                job.check = false;
            }
            try parallel.forRange(it.len, &job, execute);
        }

        fn execute(raw: *const anyopaque, _: usize, start: usize, end: usize) Error!void {
            const self: *const Self = @ptrCast(@alignCast(raw));
            var cursor = self.it.range(start, end);
            while (cursor.next()) |span| {
                const done = if (@hasDecl(Operation, "prefix") and self.it.pattern != .strided)
                    try self.op.prefix(&span, self.check)
                else
                    0;
                for (done..span.len) |i| {
                    const value = try self.op.scalar(&span, i);
                    if (!self.check) @as(*align(1) @TypeOf(value), @ptrCast(span.output(i))).* = value;
                }
            }
        }
    };
}

// Select the conversion once per input. Mixed arithmetic and dtype conversion
// use the same checked conversion without specializing the full loop on pairs.
pub fn Reader(comptime T: type) type {
    return *const fn ([*]const u8) error{Overflow}!T;
}

pub fn reader(comptime T: type, dtype: DType) Reader(T) {
    return switch (dtype) {
        inline else => |d| struct {
            fn cast(ptr: [*]const u8) error{Overflow}!T {
                return toType(T, iterator.load(d.Type(), ptr));
            }
        }.cast,
    };
}
