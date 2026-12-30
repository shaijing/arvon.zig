const std = @import("std");
const cuda = @import("cuda.zig");
const b = cuda.bindings;
const testing = std.testing;
const Handle = *anyopaque;

fn optional(comptime id: cuda.LibraryId) !*const b.Table(id) {
    return b.get(id) catch |err| switch (err) {
        error.LibraryUnavailable, error.UnsupportedPlatform => error.SkipZigTest,
        else => err,
    };
}

fn current() !cuda.Scope {
    return cuda.Scope.current() catch |err| switch (err) {
        error.CudaUnavailable => error.SkipZigTest,
        else => err,
    };
}

fn success(status: c_int) !void {
    try testing.expectEqual(0, status);
}

test "optional CUDA components have independent caches and native version queries" {
    inline for (cuda.LibraryId.all) |id| try checkLibrary(id);
}

fn checkLibrary(comptime id: cuda.LibraryId) !void {
    const lib = id.open() catch {
        try testing.expect(!id.isAvailable());
        try testing.expect(id.loadError() != null);
        return;
    };
    try testing.expect(id.isLoaded());
    try testing.expect(id.loadError() == null);
    try testing.expect(lib == try id.open());
    try testing.expectError(error.MissingSymbol, lib.symbol(*const anyopaque, "arvon_absent_symbol"));
    const api = try b.get(id);
    try testing.expect(api == try b.get(id));
    var v: c_int = 0;
    switch (id) {
        .driver => try success(api.cuDriverGetVersion(&v)),
        .runtime => if (api.cudaRuntimeGetVersion) |version| try success(version(&v)) else return,
        .nvrtc => {
            var minor: c_int = 0;
            try success(api.nvrtcVersion(&v, &minor));
        },
        .nvjitlink => {
            var major: c_uint = 0;
            var minor: c_uint = 0;
            try success(api.nvJitLinkVersion(&major, &minor));
            v = @intCast(major);
        },
        .curand => try success(api.curandGetVersion(&v)),
        .cublas => if (api.cublasGetCudartVersion) |version| {
            v = @intCast(version());
        } else return,
        .cublaslt => v = @intCast(api.cublasLtGetVersion()),
        .cufft => try success(api.cufftGetVersion(&v)),
        .cusparse => try success(api.cusparseGetProperty(0, &v)),
        .cusolver => try success(api.cusolverGetVersion(&v)),
        .cusolvermg => return, // This component has no separate version query.
        .cudnn => v = @intCast(api.cudnnGetVersion()),
        .nccl => try success(api.ncclGetVersion(&v)),
        .cutensor => {
            try testing.expect(api.CUTENSOR_COMPUTE_DESC_32F.* != null);
            v = @intCast(api.cutensorGetVersion());
        },
        .cupti => {
            var version: u32 = 0;
            try success(api.cuptiGetVersion(&version));
            v = @intCast(version);
        },
        .npps => return, // No version query in the signal processing library.
        .cufile => try success(api.cuFileGetVersion(&v).err),
    }
    try testing.expect(v > 0);
}

const source =
    \\extern "C" __global__ void add_one(int *data) {
    \\    data[threadIdx.x] += 1;
    \\}
;

test "NVRTC provides PTX and diagnostic logs without requiring a GPU" {
    _ = try optional(.nvrtc);
    var program = try cuda.nvrtc.Program.init(source, "add.cu");
    defer program.deinit();
    try testing.expectError(error.CompilationRequired, program.ptx(testing.allocator));
    try program.compile(&.{"--gpu-architecture=compute_75"});
    const ptx = try program.ptx(testing.allocator);
    defer testing.allocator.free(ptx);
    try testing.expect(std.mem.indexOf(u8, ptx, "add_one") != null);
    try testing.expectError(error.NoOutput, program.cubin(testing.allocator));
    try program.compile(&.{"--gpu-architecture=sm_75"});
    const binary = try program.cubin(testing.allocator);
    defer testing.allocator.free(binary);
    try testing.expect(std.mem.startsWith(u8, binary, "\x7fELF"));
    var failed = try cuda.nvrtc.Program.init("not valid C++", "bad.cu");
    defer failed.deinit();
    try testing.expectError(error.CompileFailed, failed.compile(&.{}));
    const log = try failed.log(testing.allocator);
    defer testing.allocator.free(log);
    try testing.expect(log.len > 0);
}

test "nvJitLink links NVRTC output and the module runs on the selected CUDA stream" {
    const scope = try current();
    _ = try optional(.nvrtc);
    const link = try optional(.nvjitlink);
    const driver = try optional(.driver);
    var major: c_int = 0;
    var minor: c_int = 0;
    try success(driver.cuDeviceGetAttribute(&major, 75, @intCast(scope.index)));
    try success(driver.cuDeviceGetAttribute(&minor, 76, @intCast(scope.index)));
    if (major < 7 or (major == 7 and minor < 5)) return error.SkipZigTest;
    var buf: [40]u8 = undefined;
    const arch = try std.fmt.bufPrintSentinel(&buf, "-arch=sm_{d}{d}", .{ major, minor }, 0);
    var program = try cuda.nvrtc.Program.init(source, "add.cu");
    defer program.deinit();
    try program.compile(&.{"--gpu-architecture=compute_75"});
    const ptx = try program.ptx(testing.allocator);
    defer testing.allocator.free(ptx);
    var linker: Handle = undefined;
    try success(link.nvJitLinkCreate(&linker, 1, &.{arch.ptr}));
    defer _ = link.nvJitLinkDestroy(&linker);
    try success(link.nvJitLinkAddData(linker, b.NvJitLink.ptx, ptx.ptr, ptx.len + 1, "add.ptx"));
    try success(link.nvJitLinkComplete(linker));
    var bytes: usize = 0;
    try success(link.nvJitLinkGetLinkedCubinSize(linker, &bytes));
    const cubin = try testing.allocator.alloc(u8, bytes);
    defer testing.allocator.free(cubin);
    try success(link.nvJitLinkGetLinkedCubin(linker, cubin.ptr));
    var module = try scope.loadModule(cubin);
    defer module.deinit();
    const kernel = try module.function("add_one");
    var stream = try scope.newStream(.{});
    defer stream.deinit();
    var data = [_]i32{ 0, 1, 2, 3 };
    const n = @sizeOf(@TypeOf(data));
    const device = try scope.allocate(n);
    defer scope.free(device);
    errdefer stream.synchronize() catch {};
    try stream.copyAsync(device, &data, n, .upload);
    try kernel.launchRaw(stream, .{ .grid = .{ 1, 1, 1 }, .block = .{ 4, 1, 1 } }, &.{@ptrCast(&device)});
    try stream.copyAsync(&data, device, n, .download);
    try stream.synchronize();
    try testing.expectEqual([4]i32{ 1, 2, 3, 4 }, data);
}

test "cuRAND produces uniform samples on a user stream" {
    const scope = try current();
    const rng = try optional(.curand);
    var stream = try scope.newStream(.{});
    defer stream.deinit();
    var gen: Handle = undefined;
    try success(rng.curandCreateGenerator(&gen, b.Curand.philox4_32_10));
    defer _ = rng.curandDestroyGenerator(gen);
    try success(rng.curandSetStream(gen, stream.handle));
    try success(rng.curandSetPseudoRandomGeneratorSeed(gen, 123));
    var result: [64]f32 = undefined;
    const n = @sizeOf(@TypeOf(result));
    const device = try scope.allocate(n);
    defer scope.free(device);
    errdefer stream.synchronize() catch {};
    try success(rng.curandGenerateUniform(gen, @ptrCast(@alignCast(device)), result.len));
    try stream.copyAsync(&result, device, n, .download);
    try stream.synchronize();
    for (result) |sample| try testing.expect(sample > 0 and sample <= 1);
    try testing.expect(result[0] != result[1]);
}

test "cuFFT transforms a complex impulse in place" {
    const scope = try current();
    const fft = try optional(.cufft);
    var stream = try scope.newStream(.{});
    defer stream.deinit();
    var plan: c_int = undefined;
    try success(fft.cufftPlan1d(&plan, 8, b.Cufft.c2c, 1));
    defer _ = fft.cufftDestroy(plan);
    try success(fft.cufftSetStream(plan, stream.handle));
    var data: [8]b.Cufft.Complex = @splat(.{ .x = 0, .y = 0 });
    data[0].x = 1;
    const n = @sizeOf(@TypeOf(data));
    const ptr: [*]b.Cufft.Complex = @ptrCast(@alignCast(try scope.allocate(n)));
    defer scope.free(ptr);
    errdefer stream.synchronize() catch {};
    try stream.copyAsync(ptr, &data, n, .upload);
    try success(fft.cufftExecC2C(plan, ptr, ptr, b.Cufft.forward));
    try stream.copyAsync(&data, ptr, n, .download);
    try stream.synchronize();
    for (data) |v| {
        try testing.expectApproxEqAbs(@as(f32, 1), v.x, 1e-6);
        try testing.expectApproxEqAbs(@as(f32, 0), v.y, 1e-6);
    }
}

test "cuBLASLt executes column-major matmul on a stream" {
    const scope = try current();
    const lt = try optional(.cublaslt);
    var handle: Handle = undefined;
    try success(lt.cublasLtCreate(&handle));
    defer _ = lt.cublasLtDestroy(handle);
    var layout: Handle = undefined;
    try success(lt.cublasLtMatrixLayoutCreate(&layout, 0, 2, 2, 2));
    defer _ = lt.cublasLtMatrixLayoutDestroy(layout);
    var matmul: Handle = undefined;
    try success(lt.cublasLtMatmulDescCreate(&matmul, @backingInt(b.Compute.f32), @backingInt(b.DataType.f32)));
    defer _ = lt.cublasLtMatmulDescDestroy(matmul);
    var stream = try scope.newStream(.{});
    defer stream.deinit();
    var a = [_]f32{ 1, 3, 2, 4 };
    const n = @sizeOf(@TypeOf(a));
    const ptr = try scope.allocate(2 * n);
    defer scope.free(ptr);
    const out = ptr + n;
    const alpha: f32 = 1;
    const beta: f32 = 0;
    errdefer stream.synchronize() catch {};
    try stream.copyAsync(ptr, &a, n, .upload);
    try success(lt.cublasLtMatmul(handle, matmul, &alpha, ptr, layout, ptr, layout, &beta, out, layout, out, layout, null, null, 0, stream.handle));
    try stream.copyAsync(&a, out, n, .download);
    try stream.synchronize();
    try testing.expectEqual([4]f32{ 7, 15, 10, 22 }, a);
}

test "cuSPARSE multiplies a two-row CSR matrix by a dense vector" {
    const scope = try current();
    const sp = try optional(.cusparse);
    var handle: Handle = undefined;
    try success(sp.cusparseCreate(&handle));
    defer _ = sp.cusparseDestroy(handle);
    var stream = try scope.newStream(.{});
    defer stream.deinit();
    try success(sp.cusparseSetStream(handle, stream.handle));
    const data = extern struct {
        offsets: [3]i32 = .{ 0, 2, 3 },
        columns: [3]i32 = .{ 0, 1, 1 },
        values: [3]f32 = .{ 1, 2, 3 },
        x: [2]f32 = .{ 4, 5 },
        y: [2]f32 = .{ 0, 0 },
    };
    const input: data = .{};
    const dev: *data = @ptrCast(@alignCast(try scope.allocate(@sizeOf(data))));
    defer scope.free(dev);
    var a: Handle = undefined;
    try success(sp.cusparseCreateCsr(&a, 2, 2, 3, &dev.offsets, &dev.columns, &dev.values, 2, 2, 0, 0));
    defer _ = sp.cusparseDestroySpMat(a);
    var x: Handle = undefined;
    try success(sp.cusparseCreateDnVec(&x, 2, &dev.x, 0));
    defer _ = sp.cusparseDestroyDnVec(x);
    var y: Handle = undefined;
    try success(sp.cusparseCreateDnVec(&y, 2, &dev.y, 0));
    defer _ = sp.cusparseDestroyDnVec(y);
    const alpha: f32 = 1;
    const beta: f32 = 0;
    var bytes: usize = 0;
    try success(sp.cusparseSpMV_bufferSize(handle, 0, &alpha, a, x, &beta, y, 0, 0, &bytes));
    const scratch = try scope.allocate(bytes);
    defer scope.free(scratch);
    var output: [2]f32 = undefined;
    errdefer stream.synchronize() catch {};
    try stream.copyAsync(dev, &input, @sizeOf(data), .upload);
    try success(sp.cusparseSpMV(handle, 0, &alpha, a, x, &beta, y, 0, 0, scratch));
    try stream.copyAsync(&output, &dev.y, @sizeOf(@TypeOf(output)), .download);
    try stream.synchronize();
    try testing.expectEqual([2]f32{ 14, 15 }, output);
}

test "cuSOLVER Cholesky returns the expected lower triangular factor" {
    const scope = try current();
    const solver = try optional(.cusolver);
    var handle: Handle = undefined;
    try success(solver.cusolverDnCreate(&handle));
    defer _ = solver.cusolverDnDestroy(handle);
    var stream = try scope.newStream(.{});
    defer stream.deinit();
    try success(solver.cusolverDnSetStream(handle, stream.handle));
    var data = [_]f32{ 4, 2, 2, 10 };
    const n = @sizeOf(@TypeOf(data));
    const ptr: [*]f32 = @ptrCast(@alignCast(try scope.allocate(n)));
    defer scope.free(ptr);
    const dev_info: *c_int = @ptrCast(@alignCast(try scope.allocate(@sizeOf(c_int))));
    defer scope.free(dev_info);
    var size: c_int = 0;
    try success(solver.cusolverDnSpotrf_bufferSize(handle, 0, 2, ptr, 2, &size));
    const scratch: [*]f32 = @ptrCast(@alignCast(try scope.allocate(@as(usize, @intCast(size)) * @sizeOf(f32))));
    defer scope.free(scratch);
    var info: c_int = -1;
    errdefer stream.synchronize() catch {};
    try stream.copyAsync(ptr, &data, n, .upload);
    try success(solver.cusolverDnSpotrf(handle, 0, 2, ptr, 2, scratch, size, dev_info));
    try stream.copyAsync(&info, dev_info, @sizeOf(c_int), .download);
    try stream.copyAsync(&data, ptr, n, .download);
    try stream.synchronize();
    try testing.expectEqual(0, info);
    try testing.expectEqual([3]f32{ 2, 1, 3 }, [3]f32{ data[0], data[1], data[3] });
}

test "cuSOLVERMg creates and releases a handle on a selected device" {
    const scope = try current();
    const mg = try optional(.cusolvermg);
    var handle: Handle = undefined;
    try success(mg.cusolverMgCreate(&handle));
    defer _ = mg.cusolverMgDestroy(handle);
    var devices = [_]c_int{@intCast(scope.index)};
    try success(mg.cusolverMgDeviceSelect(handle, 1, &devices));
}
