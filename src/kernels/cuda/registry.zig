//! cuBLAS accepts homogeneous floating inputs. A staged call packs host
//! memory, whereas a resident call retains and consumes CUDA allocations.
const api = @import("../../dispatch/kernel_api.zig");
const matmul = @import("matmul.zig");

pub const entries = .{ Cublas(false), Cublas(true) };
pub const available = matmul.available;
pub const clearIdleHandles = @import("cublas.zig").clearIdleHandles;

// Exhaustive by design. Adding a frontend op requires an explicit decision.
pub fn coverage(op: api.Operator) api.Coverage {
    return switch (op) {
        .matmul => .partial,
        .add, .sub, .mul, .div, .floor_div, .neg, .abs, .sqrt, .exp, .log, .sum, .squares, .mean, .min, .max, .fill, .copy => .missing,
    };
}

fn Cublas(comptime resident: bool) type {
    return struct {
        pub const op = api.Operator.matmul;
        pub const backend = api.Backend.cuda;
        pub const memory: api.Backend = if (resident) .cuda else .cpu;
        pub const name = if (resident) "cuda.cublas.resident" else "cuda.cublas.staged";
        pub const priority: u16 = if (resident) 100 else 10;
        // Explicit host-to-CUDA requests may stage after native candidates
        // decline. Device inputs never fall back to host staging.
        pub const fallback = !resident;

        pub fn probe(q: *const api.Query(op)) api.Decision {
            if (resident != q.resident) return .{ .reject = .placement };
            const dst = q.dst.?;
            const b = q.b.?;
            if (dst.dtype != q.a.dtype or dst.dtype != b.dtype or !dst.dtype.isFloat())
                return .{ .reject = .dtype };
            if (!dst.isContiguous()) return .{ .reject = .layout };
            // Uploads are serialized, so a single host packing area suffices.
            const bytes = if (resident or dst.nbytes() == 0 or q.detail.inner == 0) 0 else @max(if (q.a.isContiguous()) 0 else q.a.nbytes(), if (b.isContiguous()) 0 else b.nbytes());
            return .{ .accept = .{ .shared_bytes = bytes } };
        }

        pub fn run(args: *const api.Prepared(op, memory), ws: *api.Workspace) api.KernelError!void {
            if (resident) {
                return matmul.runResident(args.output, args.a, args.b.?);
            }
            return matmul.runStaged(args.output, args.a, args.b.?, ws.shared);
        }
    };
}
