//! Small, typed C ABI tables for optional toolkit components. The low-level
//! functions return their native status codes. No SDK is needed at build time.
const std = @import("std");
const loader = @import("loader.zig");
const abi = @import("api.zig");
const LibraryId = loader.LibraryId;
const Handle = abi.Handle;
const Const = *const anyopaque;
const Stream = ?Handle;
const Status = c_int;
const String = [*:0]const u8;
const Strings = ?[*]const String;
const Version = *const fn (*c_int) callconv(.c) Status;
const VersionSize = *const fn () callconv(.c) usize;
const ErrorString = *const fn (Status) callconv(.c) ?String;
const Create = *const fn (*Handle) callconv(.c) Status;
const Destroy = *const fn (Handle) callconv(.c) Status;
const SetStream = *const fn (Handle, Stream) callconv(.c) Status;
const GetProperty = *const fn (c_int, *c_int) callconv(.c) Status;
const NoArgs = *const fn () callconv(.c) Status;

pub const Driver = struct {
    cuInit: *const fn (c_uint) callconv(.c) Status,
    cuDriverGetVersion: Version,
    cuDeviceGetCount: Version,
    cuDeviceGetAttribute: *const fn (*c_int, c_int, c_int) callconv(.c) Status,
    cuProfilerStart: ?NoArgs,
    cuProfilerStop: ?NoArgs,
};
pub const Runtime = abi.Runtime;

pub const Nvrtc = struct {
    nvrtcVersion: *const fn (*c_int, *c_int) callconv(.c) Status,
    nvrtcGetErrorString: ErrorString,
    nvrtcCreateProgram: *const fn (*Handle, String, ?String, c_int, Strings, Strings) callconv(.c) Status,
    nvrtcDestroyProgram: *const fn (*Handle) callconv(.c) Status,
    nvrtcCompileProgram: *const fn (Handle, c_int, Strings) callconv(.c) Status,
    nvrtcGetProgramLogSize: *const fn (Handle, *usize) callconv(.c) Status,
    nvrtcGetProgramLog: *const fn (Handle, [*]u8) callconv(.c) Status,
    nvrtcGetPTXSize: *const fn (Handle, *usize) callconv(.c) Status,
    nvrtcGetPTX: *const fn (Handle, [*]u8) callconv(.c) Status,
    nvrtcGetCUBINSize: ?*const fn (Handle, *usize) callconv(.c) Status,
    nvrtcGetCUBIN: ?*const fn (Handle, [*]u8) callconv(.c) Status,
};

pub const NvJitLink = struct {
    nvJitLinkVersion: *const fn (*c_uint, *c_uint) callconv(.c) Status,
    nvJitLinkCreate: *const fn (*Handle, u32, Strings) callconv(.c) Status,
    nvJitLinkDestroy: *const fn (*Handle) callconv(.c) Status,
    nvJitLinkAddData: *const fn (Handle, c_int, Const, usize, ?String) callconv(.c) Status,
    nvJitLinkComplete: *const fn (Handle) callconv(.c) Status,
    nvJitLinkGetLinkedCubinSize: *const fn (Handle, *usize) callconv(.c) Status,
    nvJitLinkGetLinkedCubin: *const fn (Handle, [*]u8) callconv(.c) Status,
    nvJitLinkGetErrorLogSize: *const fn (Handle, *usize) callconv(.c) Status,
    nvJitLinkGetErrorLog: *const fn (Handle, [*]u8) callconv(.c) Status,

    pub const ptx = 2;

    // nvJitLink's C header calls versioned exports. Both supported majors
    // retain the original major.0 entry points for the operations above.
    fn resolve(lib: *const loader.Loaded) loader.Error!NvJitLink {
        var result: NvJitLink = undefined;
        result.nvJitLinkVersion = try lib.symbol(@FieldType(NvJitLink, "nvJitLinkVersion"), "nvJitLinkVersion");
        var major: c_uint = 0;
        var minor: c_uint = 0;
        if (result.nvJitLinkVersion(&major, &minor) != 0) return error.MissingSymbol;
        inline for (@typeInfo(NvJitLink).@"struct".field_names[1..]) |name| {
            var storage: [96]u8 = undefined;
            const versioned = std.fmt.bufPrintSentinel(&storage, "__" ++ name ++ "_{d}_0", .{major}, 0) catch unreachable;
            const F = @FieldType(NvJitLink, name);
            @field(result, name) = lib.lookup(F, versioned) orelse try lib.symbol(F, name);
        }
        return result;
    }
};

pub const Curand = struct {
    curandGetVersion: Version,
    curandCreateGenerator: *const fn (*Handle, c_int) callconv(.c) Status,
    curandDestroyGenerator: Destroy,
    curandSetStream: SetStream,
    curandSetPseudoRandomGeneratorSeed: *const fn (Handle, u64) callconv(.c) Status,
    curandSetGeneratorOffset: *const fn (Handle, u64) callconv(.c) Status,
    curandGenerate: *const fn (Handle, [*]u32, usize) callconv(.c) Status,
    curandGenerateUniform: *const fn (Handle, [*]f32, usize) callconv(.c) Status,
    curandGenerateNormal: *const fn (Handle, [*]f32, usize, f32, f32) callconv(.c) Status,

    pub const pseudo_default = 100;
    pub const philox4_32_10 = 161;
};

pub const Cufft = struct {
    pub const Complex = extern struct { x: f32, y: f32 };
    pub const c2c = 0x29;
    pub const r2c = 0x2a;
    pub const c2r = 0x2c;
    pub const forward = -1;
    pub const inverse = 1;

    cufftGetVersion: Version,
    cufftPlan1d: *const fn (*c_int, c_int, c_int, c_int) callconv(.c) Status,
    cufftPlan2d: *const fn (*c_int, c_int, c_int, c_int) callconv(.c) Status,
    cufftSetStream: *const fn (c_int, Stream) callconv(.c) Status,
    cufftExecC2C: *const fn (c_int, [*]Complex, [*]Complex, c_int) callconv(.c) Status,
    cufftExecR2C: *const fn (c_int, [*]f32, [*]Complex) callconv(.c) Status,
    cufftExecC2R: *const fn (c_int, [*]Complex, [*]f32) callconv(.c) Status,
    cufftDestroy: *const fn (c_int) callconv(.c) Status,
};

pub const DataType = enum(c_int) { f32 = 0, f64 = 1, f16 = 2, bf16 = 14 };
pub const Compute = enum(c_int) { f32 = 68, f64 = 70, fast_bf16 = 75, fast_tf32 = 77 };
const Gemm = *const fn (
    Handle,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *const anyopaque,
    [*]const u8,
    DataType,
    c_int,
    i64,
    [*]const u8,
    DataType,
    c_int,
    i64,
    *const anyopaque,
    [*]u8,
    DataType,
    c_int,
    i64,
    c_int,
    Compute,
    c_int,
) callconv(.c) Status;

const GemmBatched = *const fn (
    Handle,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *const anyopaque,
    [*]const u8,
    DataType,
    c_int,
    [*]const u8,
    DataType,
    c_int,
    *const anyopaque,
    [*]u8,
    DataType,
    c_int,
    c_int,
    Compute,
    c_int,
) callconv(.c) Status;

pub const Cublas = struct {
    cublasCreate_v2: Create,
    cublasDestroy_v2: Destroy,
    cublasSetStream_v2: ?SetStream,
    cublasGetCudartVersion: ?VersionSize,
    cublasGemmStridedBatchedEx: Gemm,
    cublasGemmBatchedEx: ?GemmBatched,
};

pub const CublasLt = struct {
    cublasLtGetVersion: VersionSize,
    cublasLtGetCudartVersion: VersionSize,
    cublasLtCreate: Create,
    cublasLtDestroy: Destroy,
    cublasLtMatrixLayoutCreate: *const fn (*Handle, c_int, u64, u64, i64) callconv(.c) Status,
    cublasLtMatrixLayoutDestroy: Destroy,
    cublasLtMatrixLayoutSetAttribute: ?*const fn (Handle, c_int, Const, usize) callconv(.c) Status,
    cublasLtMatmulDescCreate: *const fn (*Handle, c_int, c_int) callconv(.c) Status,
    cublasLtMatmulDescDestroy: Destroy,
    cublasLtMatmulDescSetAttribute: *const fn (Handle, c_int, Const, usize) callconv(.c) Status,
    cublasLtMatmulPreferenceCreate: Create,
    cublasLtMatmulPreferenceDestroy: Destroy,
    cublasLtMatmulPreferenceSetAttribute: *const fn (Handle, c_int, Const, usize) callconv(.c) Status,
    cublasLtMatmulAlgoGetHeuristic: *const fn (Handle, Handle, Handle, Handle, Handle, Handle, Handle, c_int, Handle, *c_int) callconv(.c) Status,
    cublasLtMatmul: *const fn (Handle, Handle, Const, Const, Handle, Const, Handle, Const, Const, Handle, Handle, Handle, ?Const, ?Handle, usize, Stream) callconv(.c) Status,
};

pub const Cusparse = struct {
    cusparseGetProperty: GetProperty,
    cusparseGetErrorString: ErrorString,
    cusparseCreate: Create,
    cusparseDestroy: Destroy,
    cusparseSetStream: SetStream,
    cusparseCreateDnVec: *const fn (*Handle, i64, Handle, c_int) callconv(.c) Status,
    cusparseDestroyDnVec: Destroy,
    cusparseCreateCsr: *const fn (*Handle, i64, i64, i64, Handle, Handle, Handle, c_int, c_int, c_int, c_int) callconv(.c) Status,
    cusparseDestroySpMat: Destroy,
    cusparseSpMV_bufferSize: *const fn (Handle, c_int, Const, Handle, Handle, Const, Handle, c_int, c_int, *usize) callconv(.c) Status,
    cusparseSpMV: *const fn (Handle, c_int, Const, Handle, Handle, Const, Handle, c_int, c_int, ?Handle) callconv(.c) Status,
};

pub const Cusolver = struct {
    cusolverGetVersion: Version,
    cusolverGetProperty: GetProperty,
    cusolverDnCreate: Create,
    cusolverDnDestroy: Destroy,
    cusolverDnSetStream: SetStream,
    cusolverDnSpotrf_bufferSize: *const fn (Handle, c_int, c_int, [*]f32, c_int, *c_int) callconv(.c) Status,
    cusolverDnSpotrf: *const fn (Handle, c_int, c_int, [*]f32, c_int, [*]f32, c_int, *c_int) callconv(.c) Status,
};

pub const CusolverMg = struct {
    cusolverMgCreate: Create,
    cusolverMgDestroy: Destroy,
    cusolverMgDeviceSelect: *const fn (Handle, c_int, [*]c_int) callconv(.c) Status,
};

pub const Cudnn = struct {
    cudnnGetVersion: VersionSize,
    cudnnGetProperty: GetProperty,
    cudnnGetErrorString: ErrorString,
    cudnnCreate: Create,
    cudnnDestroy: Destroy,
    cudnnSetStream: SetStream,
    cudnnCreateTensorDescriptor: Create,
    cudnnDestroyTensorDescriptor: Destroy,
    cudnnSetTensor4dDescriptor: *const fn (Handle, c_int, c_int, c_int, c_int, c_int, c_int) callconv(.c) Status,
    cudnnTransformTensor: *const fn (Handle, Const, Handle, Const, Const, Handle, Handle) callconv(.c) Status,
    cudnnCreateOpTensorDescriptor: Create,
    cudnnDestroyOpTensorDescriptor: Destroy,
    cudnnSetOpTensorDescriptor: *const fn (Handle, c_int, c_int, c_int) callconv(.c) Status,
    cudnnOpTensor: *const fn (Handle, Handle, Const, Handle, Const, Const, Handle, Const, Const, Handle, Handle) callconv(.c) Status,
    cudnnCreateReduceTensorDescriptor: Create,
    cudnnDestroyReduceTensorDescriptor: Destroy,
    cudnnSetReduceTensorDescriptor: *const fn (Handle, c_int, c_int, c_int, c_int, c_int) callconv(.c) Status,
    cudnnGetReductionWorkspaceSize: *const fn (Handle, Handle, Handle, Handle, *usize) callconv(.c) Status,
    cudnnReduceTensor: *const fn (Handle, Handle, ?Handle, usize, ?Handle, usize, Const, Handle, Const, Const, Handle, Handle) callconv(.c) Status,
    cudnnBackendCreateDescriptor: *const fn (c_int, *Handle) callconv(.c) Status,
    cudnnBackendDestroyDescriptor: Destroy,
    cudnnBackendSetAttribute: *const fn (Handle, c_int, c_int, i64, Const) callconv(.c) Status,
    cudnnBackendFinalize: Destroy,
    cudnnBackendExecute: *const fn (Handle, Handle, Handle) callconv(.c) Status,
};

pub const Nccl = struct {
    ncclGetVersion: Version,
    ncclGetErrorString: ErrorString,
    ncclCommInitAll: *const fn ([*]Handle, c_int, ?[*]const c_int) callconv(.c) Status,
    ncclCommDestroy: Destroy,
    ncclCommAbort: Destroy,
    ncclGroupStart: NoArgs,
    ncclGroupEnd: NoArgs,
    ncclAllReduce: *const fn (Const, Handle, usize, c_int, c_int, Handle, Stream) callconv(.c) Status,
    ncclAllGather: *const fn (Const, Handle, usize, c_int, Handle, Stream) callconv(.c) Status,
};

pub const Cutensor = struct {
    cutensorGetVersion: VersionSize,
    cutensorGetCudartVersion: VersionSize,
    cutensorGetErrorString: ErrorString,
    cutensorCreate: Create,
    cutensorDestroy: Destroy,
    cutensorCreateTensorDescriptor: *const fn (Handle, *Handle, u32, [*]const i64, ?[*]const i64, c_int, u32) callconv(.c) Status,
    cutensorDestroyTensorDescriptor: Destroy,
    // Exported data, not a function. Dereference once to get the descriptor.
    CUTENSOR_COMPUTE_DESC_32F: *const ?Handle,
    CUTENSOR_COMPUTE_DESC_64F: *const ?Handle,
    cutensorCreatePermutation: *const fn (Handle, *Handle, Handle, [*]const i32, c_int, Handle, [*]const i32, Handle) callconv(.c) Status,
    cutensorCreateElementwiseTrinary: ?*const fn (Handle, *Handle, Handle, [*]const i32, c_int, Handle, [*]const i32, c_int, Handle, [*]const i32, c_int, Handle, [*]const i32, c_int, c_int, Handle) callconv(.c) Status,
    cutensorElementwiseTrinaryExecute: ?*const fn (Handle, Handle, Const, Const, Const, Const, Const, Const, Handle, Stream) callconv(.c) Status,
    cutensorDestroyOperationDescriptor: Destroy,
    cutensorCreatePlanPreference: *const fn (Handle, *Handle, c_int, c_int) callconv(.c) Status,
    cutensorDestroyPlanPreference: Destroy,
    cutensorCreatePlan: *const fn (Handle, *Handle, Handle, Handle, u64) callconv(.c) Status,
    cutensorDestroyPlan: Destroy,
    cutensorPermute: *const fn (Handle, Handle, Const, Const, Handle, Stream) callconv(.c) Status,
};

// NPP in CUDA 12.6+ and 13 uses size_t lengths and a by-value stream context.
pub const NppContext = extern struct {
    stream: Stream,
    device: c_int,
    multiprocessors: c_int,
    threads_per_sm: c_int,
    threads_per_block: c_int,
    shared_per_block: usize,
    major: c_int,
    minor: c_int,
    flags: c_uint,
    reserved: c_uint,
};
pub const Npps = struct {
    nppsAddC_32f_Ctx: ?*const fn (Const, f32, Handle, usize, NppContext) callconv(.c) Status,
    nppsSubC_32f_Ctx: ?*const fn (Const, f32, Handle, usize, NppContext) callconv(.c) Status,
    nppsSubCRev_32f_Ctx: ?*const fn (Const, f32, Handle, usize, NppContext) callconv(.c) Status,
    nppsMulC_32f_Ctx: ?*const fn (Const, f32, Handle, usize, NppContext) callconv(.c) Status,
    nppsDivC_32f_Ctx: ?*const fn (Const, f32, Handle, usize, NppContext) callconv(.c) Status,
    nppsAdd_32fc_Ctx: ?*const fn (Const, Const, Handle, usize, NppContext) callconv(.c) Status,
    nppsSub_32fc_Ctx: ?*const fn (Const, Const, Handle, usize, NppContext) callconv(.c) Status,
    nppsMul_32fc_Ctx: ?*const fn (Const, Const, Handle, usize, NppContext) callconv(.c) Status,
    nppsAddC_64f_Ctx: ?*const fn (Const, f64, Handle, usize, NppContext) callconv(.c) Status,
    nppsSubC_64f_Ctx: ?*const fn (Const, f64, Handle, usize, NppContext) callconv(.c) Status,
    nppsSubCRev_64f_Ctx: ?*const fn (Const, f64, Handle, usize, NppContext) callconv(.c) Status,
    nppsMulC_64f_Ctx: ?*const fn (Const, f64, Handle, usize, NppContext) callconv(.c) Status,
    nppsDivC_64f_Ctx: ?*const fn (Const, f64, Handle, usize, NppContext) callconv(.c) Status,
    nppsAdd_64fc_Ctx: ?*const fn (Const, Const, Handle, usize, NppContext) callconv(.c) Status,
    nppsSub_64fc_Ctx: ?*const fn (Const, Const, Handle, usize, NppContext) callconv(.c) Status,
    nppsMul_64fc_Ctx: ?*const fn (Const, Const, Handle, usize, NppContext) callconv(.c) Status,
    nppsConvert_8s32f_Ctx: ?*const fn (Const, Handle, usize, NppContext) callconv(.c) Status,
    nppsConvert_8u32f_Ctx: ?*const fn (Const, Handle, usize, NppContext) callconv(.c) Status,
    nppsConvert_16s32f_Ctx: ?*const fn (Const, Handle, usize, NppContext) callconv(.c) Status,
    nppsConvert_32s64f_Ctx: ?*const fn (Const, Handle, usize, NppContext) callconv(.c) Status,
    nppsConvert_32f8s_Sfs_Ctx: ?*const fn (Const, Handle, usize, c_int, c_int, NppContext) callconv(.c) Status,
    nppsConvert_32f8u_Sfs_Ctx: ?*const fn (Const, Handle, usize, c_int, c_int, NppContext) callconv(.c) Status,
    nppsConvert_32f16s_Sfs_Ctx: ?*const fn (Const, Handle, usize, c_int, c_int, NppContext) callconv(.c) Status,
    nppsConvert_64f32s_Sfs_Ctx: ?*const fn (Const, Handle, usize, c_int, c_int, NppContext) callconv(.c) Status,
    nppsConvert_64f64s_Sfs_Ctx: ?*const fn (Const, Handle, usize, c_int, c_int, NppContext) callconv(.c) Status,
    nppsAddC_32f_I_Ctx: *const fn (f32, Handle, usize, NppContext) callconv(.c) Status,
    nppsAddC_64f_I_Ctx: *const fn (f64, Handle, usize, NppContext) callconv(.c) Status,
    nppsAbs_32f_Ctx: *const fn (Const, Handle, usize, NppContext) callconv(.c) Status,
    nppsAbs_64f_Ctx: *const fn (Const, Handle, usize, NppContext) callconv(.c) Status,
    nppsDiv_32f_Ctx: *const fn (Const, Const, Handle, usize, NppContext) callconv(.c) Status,
    nppsDiv_64f_Ctx: *const fn (Const, Const, Handle, usize, NppContext) callconv(.c) Status,
};

pub const Cupti = struct {
    cuptiGetVersion: *const fn (*u32) callconv(.c) Status,
    cuptiGetTimestamp: *const fn (*u64) callconv(.c) Status,
    cuptiGetResultString: *const fn (Status, *String) callconv(.c) Status,
    cuptiActivityEnable: *const fn (c_int) callconv(.c) Status,
    cuptiActivityDisable: *const fn (c_int) callconv(.c) Status,
    cuptiActivityFlushAll: *const fn (u32) callconv(.c) Status,
};

pub const Cufile = struct {
    pub const Result = extern struct { err: c_int, cu_err: c_int };
    cuFileGetVersion: *const fn (*c_int) callconv(.c) Result,
    cuFileDriverOpen: *const fn () callconv(.c) Result,
    cuFileDriverClose_v2: *const fn () callconv(.c) Result,
    cuFileHandleRegister: *const fn (*Handle, Handle) callconv(.c) Result,
    cuFileHandleDeregister: *const fn (Handle) callconv(.c) void,
    cuFileBufRegister: *const fn (Const, usize, c_int) callconv(.c) Result,
    cuFileBufDeregister: *const fn (Const) callconv(.c) Result,
    cuFileRead: *const fn (Handle, Handle, usize, i64, i64) callconv(.c) isize,
    cuFileWrite: *const fn (Handle, Const, usize, i64, i64) callconv(.c) isize,
};

pub fn Table(comptime id: LibraryId) type {
    return switch (id) {
        .driver => Driver,
        .runtime => Runtime,
        .cublas => Cublas,
        .cublaslt => CublasLt,
        .curand => Curand,
        .nvrtc => Nvrtc,
        .nvjitlink => NvJitLink,
        .cudnn => Cudnn,
        .nccl => Nccl,
        .cufft => Cufft,
        .cusparse => Cusparse,
        .cusolver => Cusolver,
        .cusolvermg => CusolverMg,
        .cutensor => Cutensor,
        .cupti => Cupti,
        .cufile => Cufile,
        .npps => Npps,
    };
}

/// Resolve a complete table once. A missing export affects only this table.
/// Other symbols remain accessible through LibraryId.open().symbol().
pub fn get(comptime id: LibraryId) loader.Error!*const Table(id) {
    const T = Table(id);
    const cache = struct {
        var result: loader.Error!T = undefined;
        var ready: std.atomic.Value(bool) = .init(false);
        var mutex: std.atomic.Mutex = .unlocked;
    };
    if (!cache.ready.load(.acquire)) {
        const lib = try id.open();
        while (!cache.mutex.tryLock()) std.atomic.spinLoopHint();
        defer cache.mutex.unlock();
        if (!cache.ready.load(.acquire)) {
            cache.result = if (id == .nvjitlink) NvJitLink.resolve(lib) else lib.table(T);
            cache.ready.store(true, .release);
        }
    }
    if (cache.result) |*table| return table else |err| return err;
}

/// Keep probing opt-in. A partial table can still serve individual exports.
pub fn diagnostic(comptime id: LibraryId) ?[:0]const u8 {
    const lib = id.open() catch return id.loadError();
    _ = get(id) catch |err| {
        if (err == error.MissingSymbol and id != .nvjitlink) {
            const T = Table(id);
            inline for (@typeInfo(T).@"struct".field_names) |name| {
                const F = @FieldType(T, name);
                if (@typeInfo(F) != .optional and lib.lookup(F, name) == null)
                    return "MissingSymbol (" ++ name ++ ")";
            }
        }
        return @errorName(err);
    };
    return null;
}
