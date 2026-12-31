const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const python = b.option([]const u8, "python", "CPython executable") orelse ".venv/bin/python";
    const mimalloc = b.option(bool, "mimalloc", "Use mimalloc for native allocations") orelse true;
    const storage_cache = b.option(bool, "storage-cache", "Reuse freed Tensor storage") orelse true;
    const options = b.addOptions();
    options.addOption(bool, "mimalloc", mimalloc);
    options.addOption(bool, "storage_cache", storage_cache);
    const config = b.run(&.{
        python, "-c",
        \\import os, sys, sysconfig as s
        \\if sys.implementation.name != 'cpython' or sys.version_info < (3, 13):
        \\    sys.exit(f'Arvon requires CPython 3.13 or later, got {sys.executable}')
        \\include = s.get_path('include')
        \\if not os.path.isfile(os.path.join(include, 'Python.h')):
        \\    sys.exit(f'Missing {include}/Python.h for {sys.executable}. Install the matching CPython development headers.')
        \\print(include)
        \\print(s.get_path('platinclude'))
        \\print(s.get_config_var('EXT_SUFFIX'))
        \\print(int(bool(s.get_config_var('Py_GIL_DISABLED'))))
    });
    var lines = std.mem.tokenizeAny(u8, config, "\r\n");
    const include = lines.next().?;
    const platinclude = lines.next().?;
    const filename = b.fmt("_native{s}", .{lines.next().?});

    // translate-c needs a typed initializer to expand PyModuleDef_HEAD_INIT.
    // Let the selected Python.h supply the object layout and reference count.
    const header = b.addWriteFiles().add("py.h",
        \\// Zig 0.17 checks each _Alignas separately on CPython 3.15t's ob_tid.
        \\// Express the same strictest alignment in one specifier.
        \\#define _Py_ALIGNED_DEF(N, T) _Alignas(_Alignof(T) > (N) ? _Alignof(T) : (N)) T
        \\#include <Python.h>
        \\static const PyModuleDef_Base pyz_module_head = PyModuleDef_HEAD_INIT;
    );
    const py = b.addTranslateC(.{
        .root_source_file = header,
        .target = target,
        .optimize = optimize,
    });
    // Some platforms require the interpreter's build flag to be passed
    // explicitly for Python.h to select the free-threaded object layout.
    if (std.mem.eql(u8, lines.next().?, "1")) py.defineCMacro("Py_GIL_DISABLED", "1");
    py.addIncludePath(.{ .cwd_relative = include });
    if (!std.mem.eql(u8, include, platinclude)) py.addIncludePath(.{ .cwd_relative = platinclude });

    const mod = b.addModule("arvon", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        // Enable dlopen in standalone Linux tests as well as the extension.
        // The CUDA toolkit and driver remain optional at runtime.
        .link_libc = if (target.result.os.tag == .linux) true else null,
    });
    mod.addOptions("build_options", options);
    // NVRTC compiles the embedded CUDA sources on demand.
    mod.addAnonymousImport("bf16.cu", .{ .root_source_file = b.path("csrc/cuda/bf16.cu") });
    mod.addAnonymousImport("tests/add.cu", .{ .root_source_file = b.path("csrc/cuda/tests/add.cu") });
    // Metal compiles the embedded shader on first use.
    mod.addAnonymousImport("tensor.metal", .{ .root_source_file = b.path("csrc/metal/tensor.metal") });
    const lib = b.addLibrary(.{
        .linkage = .dynamic,
        .name = "_native",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    const root = lib.root_module;
    root.addImport("arvon", mod);
    root.addImport("py", py.createModule());
    root.addCSourceFile(.{ .file = b.path("csrc/cuda/nvtx.c") });
    if (mimalloc) addMimalloc(b, root);

    const bench = b.addExecutable(.{
        .name = "bench-alloc",
        .root_module = b.createModule(.{
            .root_source_file = b.path("benchmarks/bench_alloc.zig"),
            .target = target,
            .optimize = .ReleaseFast,
            .link_libc = true,
        }),
    });
    bench.root_module.addImport("mi", b.createModule(.{
        .root_source_file = b.path("src/allocators/mimalloc.zig"),
        .target = target,
        .optimize = .ReleaseFast,
    }));
    addMimalloc(b, bench.root_module);
    b.step("bench-alloc", "Compare aligned libc and mimalloc allocation").dependOn(&b.addRunArtifact(bench).step);

    // CPython resolves the Python C API symbols when it loads the extension.
    lib.linker_allow_shlib_undefined = true;
    const install = b.addInstallFile(lib.getEmittedBin(), filename);
    b.step("extension", "Install the extension into the build prefix").dependOn(&install.step);

    const inplace = b.addUpdateSourceFiles();
    inplace.addCopyFileToSource(lib.getEmittedBin(), b.pathJoin(&.{ "python", "arvon", filename }));
    b.getInstallStep().dependOn(&inplace.step);

    const run = b.addSystemCommand(&.{python});
    run.step.dependOn(&inplace.step);
    run.setEnvironmentVariable("PYTHONPATH", "python");
    run.addPassthruArgs();
    b.step("run", "Run Python with the local package").dependOn(&run.step);

    const test_step = b.step("test", "Run Zig and Python tests");
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mod })).step);
    const integration = b.addSystemCommand(&.{python});
    integration.step.dependOn(&inplace.step);
    integration.setEnvironmentVariable("PYTHONPATH", "python");
    integration.addArgs(&.{ "-m", "unittest", "discover", "-s", "tests" });
    test_step.dependOn(&integration.step);
}

// Keep the allocator private to the extension. Never interpose on
// Python or another extension's libc allocation functions.
fn addMimalloc(b: *std.Build, root: *std.Build.Module) void {
    const mi = b.dependency("mimalloc", .{});
    root.addIncludePath(mi.path("include"));
    root.addCSourceFile(.{
        .file = mi.path("src/static.c"),
        .flags = &.{ "-DNDEBUG", "-fvisibility=hidden" },
    });
}
