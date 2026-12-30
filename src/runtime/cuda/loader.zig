//! Process-lifetime CUDA library registry. No SDK headers or link-time CUDA
//! dependencies. Only an explicit request can load a user-space library.
const std = @import("std");
const builtin = @import("builtin");
const supported = builtin.os.tag == .linux and builtin.link_libc;
const Handle = *anyopaque;
const Name = [:0]const u8;

pub const Policy = enum { system, prefer_wheel, wheel_only };
pub const Config = struct {
    policy: Policy = .system,
    nvidia_root: ?[]const u8 = null,
    directories: []const []const u8 = &.{},
};
pub const ConfigError = error{ AlreadyInitialized, InvalidDirectory, MissingDirectory, UnsupportedPlatform, OutOfMemory };
pub const Error = error{ LibraryUnavailable, LibraryLoadFailed, MissingSymbol, ConflictingLibrary, MissingDependency, UnsupportedPlatform };

const Names = struct {
    current: Name,
    previous: ?Name,
    plain: Name,

    fn init(comptime base: []const u8, comptime major: []const u8, comptime older: ?[]const u8) Names {
        return .{
            .current = "lib" ++ base ++ ".so." ++ major,
            .previous = if (older) |v| "lib" ++ base ++ ".so." ++ v else null,
            .plain = "lib" ++ base ++ ".so",
        };
    }
};

pub const LibraryId = enum {
    driver,
    runtime,
    cublas,
    cublaslt,
    nvrtc,
    nvjitlink,
    curand,
    cufft,
    cusparse,
    cusolver,
    cusolvermg,
    cudnn,
    nccl,
    cutensor,
    cupti,
    cufile,
    npps,

    pub const all = std.meta.tags(LibraryId);

    // SONAME versions are component-specific, even within one toolkit.
    fn names(id: LibraryId) Names {
        return switch (id) {
            .driver => Names.init("cuda", "1", null),
            .runtime => Names.init("cudart", "13", "12"),
            .cublas => Names.init("cublas", "13", "12"),
            .cublaslt => Names.init("cublasLt", "13", "12"),
            .nvrtc => Names.init("nvrtc", "13", "12"),
            .nvjitlink => Names.init("nvJitLink", "13", "12"),
            .curand => Names.init("curand", "10", null),
            .cufft => Names.init("cufft", "12", "11"),
            .cusparse => Names.init("cusparse", "12", null),
            .cusolver => Names.init("cusolver", "12", "11"),
            .cusolvermg => Names.init("cusolverMg", "12", "11"),
            .cudnn => Names.init("cudnn", "9", null),
            .nccl => Names.init("nccl", "2", null),
            .cutensor => Names.init("cutensor", "2", null),
            .cupti => Names.init("cupti", "13", "12"),
            .npps => Names.init("npps", "13", null),
            .cufile => Names.init("cufile", "0", null),
        };
    }

    pub fn soname(id: LibraryId) Name {
        return id.names().current;
    }

    fn dependencies(id: LibraryId) []const LibraryId {
        return switch (id) {
            .cublas, .cutensor => &.{.cublaslt},
            .cudnn => &.{.cublas},
            .cufft, .cusparse => &.{.nvjitlink},
            .cusolver => &.{ .nvjitlink, .cublas, .cusparse },
            .cusolvermg => &.{ .nvjitlink, .cublas },
            else => &.{},
        };
    }

    pub fn open(id: LibraryId) Error!*const Loaded {
        if (!supported) return error.UnsupportedPlatform;
        return registry.get(id);
    }

    pub fn isAvailable(id: LibraryId) bool {
        _ = id.open() catch return false;
        return true;
    }

    /// A snapshot of the loader namespace. Does not freeze the configuration.
    pub fn isLoaded(id: LibraryId) bool {
        if (!supported) return false;
        const nameset = id.names();
        for ([_]?Name{ nameset.current, nameset.previous, nameset.plain }) |maybe| {
            if (resident(maybe orelse continue)) |handle| {
                _ = std.c.dlclose(handle);
                return true;
            }
        }
        return false;
    }

    pub fn loadError(id: LibraryId) ?Name {
        if (!supported) return "CUDA requires Linux and libc";
        _ = id.open() catch return std.mem.sliceTo(&registry.slots[@backingInt(id)].message, 0);
        return null;
    }
};

pub const Loaded = struct {
    name: Name,
    handle: Handle,
    source: enum { system, resident, directory },

    pub fn lookup(self: *const Loaded, comptime T: type, name: Name) ?T {
        if (!supported) return null;
        const address = @call(.never_tail, std.c.dlsym, .{ self.handle, name.ptr }) orelse return null;
        return @ptrCast(@alignCast(address));
    }

    pub fn symbol(self: *const Loaded, comptime T: type, name: Name) Error!T {
        return self.lookup(T, name) orelse error.MissingSymbol;
    }

    /// Struct field names are C exports. Optional fields are allowed to be
    /// absent, so capabilities can be bound independently of the base API.
    pub fn table(self: *const Loaded, comptime T: type) Error!T {
        var result: T = undefined;
        inline for (@typeInfo(T).@"struct".field_names) |name| {
            const F = @FieldType(T, name);
            @field(result, name) = switch (@typeInfo(F)) {
                .optional => |o| self.lookup(o.child, name),
                else => try self.symbol(F, name),
            };
        }
        return result;
    }
};

const Mutex = if (supported) std.c.pthread_mutex_t else struct {};
const Slot = struct {
    mutex: Mutex = .{},
    done: std.atomic.Value(bool) = .init(false),
    value: Error!Loaded = undefined,
    message: [512:0]u8 = @splat(0),

    fn fail(self: *Slot, err: Error, comptime format: []const u8, args: anytype) Error {
        _ = std.fmt.bufPrintSentinel(&self.message, format, args, 0) catch {
            // The buffer has a permanent terminator even for a long dlerror.
            self.message[self.message.len - 1] = 0;
        };
        return err;
    }
};

var registry: Registry = .{};

/// Install trusted absolute paths before the first user-space request.
/// Copy all strings so temporary Zig slices and Python arguments may expire.
pub fn configure(config: Config) ConfigError!void {
    return install(config, null);
}

/// The host may provide package roots without consuming the caller's one
/// explicit configuration. No files are probed until a library is requested.
pub fn preferWheelSites(sites: []const []const u8) ConfigError!void {
    if (sites.len == 0) return;
    return install(.{ .policy = .prefer_wheel }, sites);
}

fn addNvidiaDirs(allocator: std.mem.Allocator, dirs: *std.ArrayList([]const u8), root: []const u8) !void {
    const components = [_][]const u8{ "cu13", "cuda_runtime", "cublas", "cuda_nvrtc", "nvjitlink", "curand", "cufft", "cusparse", "cusolver", "cudnn", "nccl", "cutensor", "cuda_cupti", "cufile" };
    for (components) |part| try dirs.append(allocator, try std.fmt.allocPrint(allocator, "{s}/{s}/lib", .{ root, part }));
}

fn install(config: Config, default_sites: ?[]const []const u8) ConfigError!void {
    if (!supported) return error.UnsupportedPlatform;
    _ = std.c.pthread_mutex_lock(&registry.config_mutex);
    defer _ = std.c.pthread_mutex_unlock(&registry.config_mutex);
    if (registry.frozen or (default_sites != null and registry.paths != null)) return error.AlreadyInitialized;
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    errdefer arena.deinit();
    const allocator = arena.allocator();
    var dirs: std.ArrayList([]const u8) = .empty;
    if (default_sites) |sites| {
        for (sites) |site| {
            validateDirectory(site) catch continue;
            try addNvidiaDirs(allocator, &dirs, try std.fmt.allocPrint(allocator, "{s}/nvidia", .{site}));
            try dirs.append(allocator, try std.fmt.allocPrint(allocator, "{s}/cutensor/lib", .{site}));
        }
    }
    if (config.nvidia_root) |root| {
        try validateDirectory(root);
        try addNvidiaDirs(allocator, &dirs, root);
    }
    for (config.directories) |dir| {
        try validateDirectory(dir);
        try dirs.append(allocator, try allocator.dupe(u8, dir));
    }
    if (config.policy != .system and dirs.items.len == 0) return error.MissingDirectory;
    // No library can be reading the old paths until the registry is frozen.
    if (registry.paths) |*old| old.deinit();
    registry.paths = arena;
    registry.dirs = dirs.items;
    registry.policy = config.policy;
    registry.frozen = default_sites == null;
}

fn validateDirectory(dir: []const u8) ConfigError!void {
    if (dir.len == 0 or dir[0] != '/' or dir.len > 4000 or std.mem.indexOfScalar(u8, dir, 0) != null) return error.InvalidDirectory;
}

fn resident(name: Name) ?Handle {
    return std.c.dlopen(name.ptr, .{ .LAZY = true, .NOLOAD = true });
}

// Never execute the constructors of another copy to check its identity.
fn matchingResident(name: Name, path: Name) error{ConflictingLibrary}!?Handle {
    const existing = resident(name) orelse return null;
    defer _ = std.c.dlclose(existing);
    const selected = resident(path) orelse return error.ConflictingLibrary;
    errdefer _ = std.c.dlclose(selected);
    if (selected != existing) return error.ConflictingLibrary;
    return selected;
}

fn system(name: Name) ?Loaded {
    const handle = std.c.dlopen(name.ptr, .{ .LAZY = true }) orelse return null;
    return .{ .name = name, .handle = handle, .source = .system };
}

fn lastError() []const u8 {
    return std.mem.span(std.c.dlerror() orelse return "dynamic loader failure");
}

const Registry = struct {
    config_mutex: Mutex = .{},
    frozen: bool = false,
    policy: Policy = .system,
    paths: ?std.heap.ArenaAllocator = null,
    dirs: []const []const u8 = &.{},
    slots: [LibraryId.all.len]Slot = @splat(.{}),

    fn get(self: *Registry, id: LibraryId) Error!*const Loaded {
        const slot = &self.slots[@backingInt(id)];
        if (!slot.done.load(.acquire)) {
            _ = std.c.pthread_mutex_lock(&slot.mutex);
            defer _ = std.c.pthread_mutex_unlock(&slot.mutex);
            if (!slot.done.load(.acquire)) {
                if (id != .driver) {
                    _ = std.c.pthread_mutex_lock(&self.config_mutex);
                    self.frozen = true;
                    _ = std.c.pthread_mutex_unlock(&self.config_mutex);
                }
                slot.value = self.load(id, slot);
                slot.done.store(true, .release);
            }
        }
        if (slot.value) |*loaded| return loaded else |err| return err;
    }

    /// A cuBLAS loaded on behalf of a CUDA 12 runtime must not take the
    /// machine's preferred CUDA 13 SONAME, or vice versa.
    fn candidates(self: *Registry, id: LibraryId) [2]?Name {
        const ns = id.names();
        if (id == .cublas or id == .cublaslt) {
            const runtime = &self.slots[@backingInt(LibraryId.runtime)];
            if (runtime.done.load(.acquire)) {
                if (runtime.value) |rt| {
                    if (std.mem.endsWith(u8, rt.name, ".12")) return .{ ns.previous, null };
                    if (std.mem.endsWith(u8, rt.name, ".13")) return .{ ns.current, null };
                } else |_| {}
            }
        }
        return .{ ns.current, ns.previous };
    }

    fn preload(self: *Registry, id: LibraryId, slot: *Slot) Error!void {
        for (id.dependencies()) |dep| {
            _ = self.get(dep) catch |err| {
                if (self.policy == .prefer_wheel and err == error.LibraryUnavailable) continue;
                const why = std.mem.sliceTo(&self.slots[@backingInt(dep)].message, 0);
                return slot.fail(error.MissingDependency, "{s} requires {s} ({s})", .{ @tagName(id), @tagName(dep), why });
            };
        }
    }

    fn fromDirectory(self: *Registry, id: ?LibraryId, slot: *Slot, name: Name) Error!?Loaded {
        var buffer: [4096]u8 = undefined;
        for (self.dirs) |dir| {
            const path = std.fmt.bufPrintSentinel(&buffer, "{s}/{s}", .{ dir, name }, 0) catch continue;
            // An existing but broken wheel must report its own loader error.
            if (std.c.errno(std.c.faccessat(std.c.AT.FDCWD, path.ptr, 0, std.c.AT.SYMLINK_NOFOLLOW)) == .NOENT) continue;
            if (self.policy == .wheel_only) {
                const loaded = matchingResident(name, path) catch
                    return slot.fail(error.ConflictingLibrary, "{s} is already loaded from another location", .{name});
                if (loaded) |existing| {
                    errdefer _ = std.c.dlclose(existing);
                    if (id) |lib| try self.preload(lib, slot);
                    return .{ .name = name, .handle = existing, .source = .resident };
                }
            }
            if (id) |lib| try self.preload(lib, slot);
            const handle = std.c.dlopen(path.ptr, .{ .LAZY = true }) orelse
                return slot.fail(error.LibraryLoadFailed, "{s} ({s})", .{ name, lastError() });
            return .{ .name = name, .handle = handle, .source = .directory };
        }
        return null;
    }

    fn load(self: *Registry, id: LibraryId, slot: *Slot) Error!Loaded {
        if (id == .driver) {
            for ([_]Name{ "libcuda.so.1", "/usr/lib/wsl/lib/libcuda.so.1", "libcuda.so" }) |name|
                if (system(name)) |lib| return lib;
            return slot.fail(error.LibraryUnavailable, "CUDA driver unavailable ({s})", .{lastError()});
        }
        const versions = self.candidates(id);
        if (self.policy != .system) {
            if (self.policy == .prefer_wheel) {
                for (versions) |maybe| {
                    const name = maybe orelse continue;
                    if (resident(name)) |handle| {
                        errdefer _ = std.c.dlclose(handle);
                        try self.preload(id, slot);
                        if (id == .nvrtc) try self.builtins(handle, slot);
                        return .{ .name = name, .handle = handle, .source = .resident };
                    }
                }
            }
            for (versions) |maybe| {
                if (try self.fromDirectory(id, slot, maybe orelse continue)) |lib| {
                    errdefer _ = std.c.dlclose(lib.handle);
                    if (id == .nvrtc) try self.builtins(lib.handle, slot);
                    return lib;
                }
            }
            if (self.policy == .wheel_only)
                return slot.fail(error.LibraryUnavailable, "{s} missing from configured directories", .{versions[0].?});
        }
        for (versions) |maybe| if (system(maybe orelse continue)) |lib| return lib;
        if (system(id.names().plain)) |lib| return lib;
        return slot.fail(error.LibraryUnavailable, "{s} unavailable ({s})", .{ versions[0].?, lastError() });
    }

    fn builtins(self: *Registry, handle: Handle, slot: *Slot) Error!void {
        const version: *const fn (*c_int, *c_int) callconv(.c) c_int = @ptrCast(std.c.dlsym(handle, "nvrtcVersion") orelse
            return slot.fail(error.MissingSymbol, "nvrtcVersion unavailable", .{}));
        var major: c_int = 0;
        var minor: c_int = 0;
        if (version(&major, &minor) != 0 or major <= 0 or minor < 0)
            return slot.fail(error.MissingDependency, "cannot determine NVRTC builtins version", .{});
        var buffer: [80]u8 = undefined;
        const name = std.fmt.bufPrintSentinel(&buffer, "libnvrtc-builtins.so.{d}.{d}", .{ major, minor }, 0) catch unreachable;
        if (self.policy == .prefer_wheel and resident(name) != null) return;
        if (try self.fromDirectory(null, slot, name) == null and self.policy == .wheel_only)
            return slot.fail(error.MissingDependency, "missing {s}", .{name});
    }
};
