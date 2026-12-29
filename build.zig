const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.graph.host;
    const optimize = b.standardOptimizeOption(.{});
    const python = b.option([]const u8, "python", "CPython executable") orelse ".venv/bin/python";
    const config = b.run(&.{
        python, "-c",
        \\import sys, sysconfig as s
        \\print(s.get_path('include'))
        \\print(s.get_config_var('EXT_SUFFIX'))
    });
    var lines = std.mem.tokenizeScalar(u8, config, '\n');
    const include = lines.next().?;
    const filename = b.fmt("_native{s}", .{lines.next().?});

    const py = b.addTranslateC(.{
        .root_source_file = .{ .cwd_relative = b.pathJoin(&.{ include, "Python.h" }) },
        .target = target,
        .optimize = optimize,
    });
    py.addIncludePath(.{ .cwd_relative = include });

    const mod = b.addModule("zigo", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });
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
    root.addImport("zigo", mod);
    root.addImport("py", py.createModule());
    root.addIncludePath(.{ .cwd_relative = include });
    root.addCSourceFile(.{ .file = b.path("csrc/module.c") });
    // CPython resolves the Python C API symbols when it loads the extension.
    lib.linker_allow_shlib_undefined = true;
    const install = b.addInstallFile(lib.getEmittedBin(), filename);
    b.step("extension", "Install the extension into the build prefix").dependOn(&install.step);

    const inplace = b.addUpdateSourceFiles();
    inplace.addCopyFileToSource(lib.getEmittedBin(), b.pathJoin(&.{ "python", "zigo", filename }));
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
    integration.addFileArg(b.path("tests/test_zigo.py"));
    test_step.dependOn(&integration.step);
}
