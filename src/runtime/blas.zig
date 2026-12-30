//! Optional LP64 CBLAS. Keep the selected library open for the lifetime of
//! the process so calls from different threads can share the symbol table.
const std = @import("std");
const builtin = @import("builtin");
const lookup = @import("dynlib.zig").lookup;
const DType = @import("../dtype.zig").DType;

pub const Order = enum(c_int) { row_major = 101 };
pub const Transpose = enum(c_int) { none = 111, transpose = 112 };

fn Gemm(comptime d: DType) type {
    const T = d.Type();
    const Scale = if (d.isComplex()) *const T else T;
    return *const fn (
        Order,
        Transpose,
        Transpose,
        c_int,
        c_int,
        c_int,
        Scale,
        [*]const T,
        c_int,
        [*]const T,
        c_int,
        Scale,
        [*]T,
        c_int,
    ) callconv(.c) void;
}

const Symbols = struct {
    float32: ?Gemm(.float32),
    float64: ?Gemm(.float64),
    complex64: ?Gemm(.complex64),
    complex128: ?Gemm(.complex128),
};

pub const Threading = enum { serial, pthread, openmp };

pub const Info = struct {
    threading: ?Threading,
    num_threads: ?c_int,
};

const Query = *const fn () callconv(.c) c_int;
const Library = struct {
    handle: *anyopaque,
    symbols: Symbols,
    threading: ?Threading,
    get_threads: ?Query,

    fn close(self: Library) void {
        _ = std.c.dlclose(self.handle);
    }
};

// A pthread build limited to one worker is still a pthread build.
fn threadingMode(handle: *anyopaque) ?Threading {
    const get = lookup(handle, Query, "openblas_get_parallel") orelse return null;
    return switch (get()) {
        0 => .serial,
        1 => .pthread,
        2 => .openmp,
        else => null,
    };
}

fn open(path: [*:0]const u8) ?Library {
    const flags: std.c.RTLD = if (builtin.os.tag == .macos) .{ .NOW = true, .LOCAL = true } else .{ .NOW = true };
    const handle = std.c.dlopen(path, flags) orelse return null;
    if (bind(handle)) |symbols| return .{
        .handle = handle,
        .symbols = symbols,
        .threading = threadingMode(handle),
        .get_threads = lookup(handle, Query, "openblas_get_num_threads"),
    };
    _ = std.c.dlclose(handle);
    return null;
}

fn bind(handle: *anyopaque) ?Symbols {
    // OpenBLAS can export unsuffixed symbols even for 64-bit integers.
    if (lookup(handle, *const fn () callconv(.c) [*:0]const u8, "openblas_get_config")) |config| {
        if (std.mem.indexOf(u8, std.mem.span(config()), "USE64BITINT") != null) return null;
    }
    const symbols = Symbols{
        .float32 = lookup(handle, Gemm(.float32), "cblas_sgemm"),
        .float64 = lookup(handle, Gemm(.float64), "cblas_dgemm"),
        .complex64 = lookup(handle, Gemm(.complex64), "cblas_cgemm"),
        .complex128 = lookup(handle, Gemm(.complex128), "cblas_zgemm"),
    };
    if (symbols.float32 == null and symbols.float64 == null and
        symbols.complex64 == null and symbols.complex128 == null) return null;
    return symbols;
}

const Names = []const [*:0]const u8;

fn openBlas(wanted: ?Threading) ?Library {
    // Linux distributions may put any build behind the generic soname.
    // Search pthread first to avoid initializing a second OpenMP runtime.
    const pthread = [_][*:0]const u8{ "libopenblasp.so.0", "libopenblasp.so" };
    const generic = [_][*:0]const u8{ "libopenblas.so.0", "libopenblas.so" };
    const openmp = [_][*:0]const u8{ "libopenblaso.so.0", "libopenblaso.so" };
    const names: Names = if (builtin.os.tag == .macos)
        &.{"libopenblas.dylib"}
    else if (wanted) |mode| switch (mode) {
        .pthread => &(pthread ++ generic),
        .openmp => &(openmp ++ generic),
        .serial => &generic,
    } else &(pthread ++ generic ++ openmp);

    var fallback: ?Library = null;
    for (names) |name| {
        const lib = open(name) orelse continue;
        if (wanted) |mode| {
            if (lib.threading == mode) return lib;
        } else if (lib.threading == .pthread or lib.threading == .openmp) {
            if (fallback) |other| other.close();
            return lib;
        } else if (fallback == null) {
            fallback = lib;
            continue;
        }
        lib.close();
    }
    return fallback;
}

fn load() ?Library {
    const raw = std.c.getenv("ARVON_BLAS") orelse return null;
    const value = std.mem.span(raw);
    if (std.fs.path.isAbsolute(value)) return open(raw);
    if (std.meta.stringToEnum(Threading, value)) |mode| return openBlas(mode);
    if (!std.mem.eql(u8, value, "auto")) return null;
    if (builtin.os.tag == .macos) {
        return open("/System/Library/Frameworks/Accelerate.framework/Accelerate") orelse openBlas(null);
    }
    if (openBlas(null)) |lib| return lib;
    const system: Names = &.{ "libblas.so.3", "libcblas.so.3", "libcblas.so", "libblas.so" };
    for (system) |name| {
        if (open(name)) |lib| return lib;
    }
    return null;
}

var cached: ?Library = null;
var ready: std.atomic.Value(bool) = .init(false);
var lock: std.atomic.Mutex = .unlocked;

pub fn available() bool {
    if (!builtin.link_libc or (builtin.os.tag != .linux and builtin.os.tag != .macos)) return false;
    if (!ready.load(.acquire)) {
        while (!lock.tryLock()) std.atomic.spinLoopHint();
        defer lock.unlock();
        if (!ready.load(.acquire)) {
            cached = load();
            ready.store(true, .release);
        }
    }
    return cached != null;
}

pub fn info() ?Info {
    if (!available()) return null;
    const lib = &cached.?;
    return .{
        .threading = lib.threading,
        .num_threads = if (lib.get_threads) |get| get() else null,
    };
}

pub fn gemm(comptime d: DType) ?Gemm(d) {
    if (!available()) return null;
    return @field(cached.?.symbols, @tagName(d));
}
