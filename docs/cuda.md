# Zig CUDA 运行时

从 `@import("arvon").cuda` 使用[运行时入口](../src/runtime/cuda.zig)。接口参考本地 `cuda-rust/cuda-core` 的 `stream.rs`、`event.rs`、`module.rs` 和 `launch.rs`。Zig 调用方使用 `defer` 显式释放资源。

Linux 上通过 `libcudart.so` 和 `libcuda.so.1` 按需加载符号，Zig 程序需要链接 libc。加载 PTX、cubin 或 fatbin 不依赖 cuBLAS，也不需要在构建 arvon 时安装 nvcc。Python 的 `arvon.cuda_available()` 仍检查矩阵乘法所需的 cuBLAS。以下接口用于 Zig，Python 的自有 CUDA 张量可以在操作提交后返回，读取结果或跨设备交接时等待完成。

Python 接口见[流、事件、计算图和性能分析](cuda-control.md)以及[显存分配与异步传输](cuda-memory.md)。

## 张量算子

使用 `uv sync --extra cuda12` 或 `uv sync --extra cuda13` 安装对应版本的计算库。用 `arvon.cuda_libraries("cudnn", "cutensor", "npps")` 检查扩展符号。缺少所需库时调用会报错，显式 CUDA 请求不会改在 CPU 上计算。

| 原语 | 使用的库 |
|---|---|
| `matmul` | cuBLASLt 或 cuBLAS，混合浮点输入先由 cuDNN 转换 |
| `add`、`sub`、`mul` | cuDNN、cuTENSOR 或 NPP |
| `sum`、`sum_squares`、`mean`、`min`、`max` | cuDNN |
| `neg`、`sqrt`、`exp`、`log` | cuTENSOR |
| `abs` | NPP |
| `div`、`floor_divide` | NPP 除法，向下取整还使用 cuTENSOR |
| `fill_`、`copy_` | CUDA Runtime，支持同类型设备拷贝和广播 |

计算支持 float16、bfloat16、float32 和 float64。逐元素运算将低精度输入扩展到 float32，归约使用 float64 累加，类型转换由 cuDNN 完成。张量结果写回前按前端推导的类型转换。矩阵乘法使用 cuBLAS 的相应输入类型，半精度和 BF16 以 float32 累加。输入已对齐且无需转换类型时，常规行主序矩阵、转置矩阵和带行间距的矩阵直接传给 cuBLAS。共享右矩阵时可将连续批次并入行维度，偏移规则的批次使用批量 GEMM，无法合并的 8 至 4096 个不规则批次在支持时通过 cuBLAS 指针数组提交，图捕获期间保留逐批提交路径。矩阵内负步长等不兼容布局在设备端打包。逐元素运算和归约的输入元素数上限为 `2^31 - 1`。

`x.astype(dtype)` 在当前设备内转换上述四种浮点类型，始终返回独立副本。同类型复制不依赖 cuDNN。

加、减、乘优先利用 cuDNN 单边广播。双边广播或复杂高秩布局可用 cuTENSOR 的模式标签表示，按需整理非连续输入，库无法表示时才在 GPU 展开。NPP 支持的浮点加、减、乘和右侧标量除法、整除直接按值传入 Python 数字，省去标量显存分配和上传。支持的整数加、减、乘也可以按值传入标量。NPP 除法按连续块处理重复的前导维度。少量重复可直接复用原块，大量重复按完整周期切块，目标大小为 1 MiB。内层零步长在必要时仍会展开。

整数和复数按同类型操作数提供部分支持，需要相应 NPP 和 cuDNN 接口。整数二元运算先选择广播布局再扩大精度，复数二元运算与除法共用 NPP 分块策略。

- `int8`、`uint8`、`int16`、`int32` 支持加、减、乘、取负、绝对值、最小值、最大值、求和和均值。写回前的范围检查可能同步。求和和平方和要求最坏情况下的整数部分和能用 float64 精确表示，例如非空 int32 的平方和会被拒绝。
- `complex64`、`complex128` 支持加、减、乘、取负、求和、均值和平方和。平方和计算 `sum(x * x)`。
- 不支持的类型组合会报错，CUDA 计算不会自动迁移到 CPU。

归约按保留轴和归约轴分组，支持多轴和 `keepdim`。全量归约将结果写入同设备的零维张量，保留输入浮点类型。调用 `.item()` 时才将该值读回为 Python 标量。浮点 `div` 和 `floor_divide` 对正负零产生有符号的无穷或 NaN。除法无需为检查除数发起归约或回传标量。

### 计算精度

```python
import arvon as z

x = z.Tensor([[1, 2], [3, 4]], "float32", device="cuda")
with z.autocast("bfloat16", device="cuda"):
    y = x @ x
assert y.dtype == "bfloat16" and x.dtype == "float32"

saved = z.get_float32_matmul_precision()
try:
    z.set_float32_matmul_precision("high")
    assert (x @ x).dtype == "float32"
finally:
    z.set_float32_matmul_precision(saved)
```

自动转换只对两个 float32 输入的矩阵乘法生效，可选 float16 或 bfloat16，使用 float32 累加。上下文按设备类型选择。float32 矩阵乘法精度策略按线程保存，`highest` 使用常规 FP32，`high` 允许 TF32，`medium` 允许 BF16 或 TF32 快速计算。具体算法取决于库和硬件，低精度策略可能改变舍入结果。

单矩阵且三个数据指针均按 256 字节对齐时，Arvon 按 cuBLASLt 的估计耗时顺序检查最多 8 个候选算法，选择首个可用且工作区不超过 8 MiB + 128 KiB 的算法。对 K 维较长的矩形矩阵，这允许库通过 split-K 并行计算部分和。归约顺序的变化可能造成浮点舍入差异。

缓存键包含形状、转置、主维步长、数据类型和计算模式。每次提交按所选算法的实际字节数申请临时显存，按当前流顺序回收。若首选算法需要工作区，预热时也会查询零工作区算法，供 CUDA Graph 捕获或临时显存不足时使用。批处理、未对齐地址或没有可用算法时使用 cuBLAS。已经提交的调用失败会直接报错。

### 异步执行与显存缓存

`ExecutionContext` 管理一次提交的设备作用域和当前流。cuBLAS、cuBLASLt、cuDNN、cuTENSOR 和 NPP 都使用该流。自有存储通过事件串联不同流上的访问。读取结果、整数范围检查、外部缓冲区和部分主机传输仍可能等待完成。

DLPack 消费者通过 `__dlpack_device__` 确认设备后向生产方传递当前流。导出时，`stream=1` 表示传统默认流，`2` 表示线程默认流，`-1` 表示调用方自行排序，`0` 无效。不同流之间通过事件交接。直接导入胶囊或生产方不支持流参数时保留设备同步。导出对象最终释放时，外部消费者可能已使用其他流，因此仍同步设备。

用 `arvon.cuda_synchronize(device=0)` 等待指定设备的工作完成，默认设备编号为 0。异步错误可能在后续调用或同步时报告。测量完成时间时在计时前后都要同步。

```python
import time
import arvon as z

a = z.Tensor(range(256), "float32").reshape(16, 16).cuda()
out = a @ a.T  # 预热
z.cuda_synchronize()
start = time.perf_counter()
for _ in range(100):
    z.matmul(a, a.T, out=out)
z.cuda_synchronize()
print((time.perf_counter() - start) / 100)
print(z.cuda_memory_stats())
```

`cuda_memory_stats()` 汇总进程内各 CUDA 设备的张量和临时工作区。它不包含库内部的分配、DLPack 导入或 Zig 直接申请的原始指针。`allocated_bytes` 统计仍在使用的块，零长度张量按一字节计。`cached_bytes` 和 `cached_blocks` 分别统计可复用字节数和块数。`cache_hits` 和 `cache_misses` 累积记录复用和新分配次数。

缓存仅复用同一设备、主上下文和容量等级的块，最多保存 128 块，所有设备共用 `cache_limit_bytes`（128 MiB）。申请显存不足时先释放缓存再重试一次。`arvon.empty_cache()` 清理空闲显存和句柄，保留仍有张量或视图引用的块。Zig 调用方可以单独使用 `arvon.cuda.memory.emptyCache()`。若通过 Zig 在外部流使用自有张量，须在交还给 Arvon 或释放前同步外部流，或将外部流的依赖加入当前流。

### 显式设备迁移

计算后端由输入张量的存储位置决定。所有张量输入和 `out` 必须在同一设备，Python 数字标量随张量所在设备处理。`backend="cuda"` 只检查设备是否匹配。对 CPU 张量指定 CUDA 后端时，计算和 `explain` 都会在分配输出前抛出 `ValueError`。

```python
import arvon as z

x = z.Tensor([[1, 2], [3, 4]], "float32").to(device="cuda:0")
y = (x @ x.T) + 1
assert y.device == x.device
total = y.sum()
assert total.shape == () and total.device == y.device
assert total.item() == 56
assert y.sum(dim=1).cpu().tolist() == [18, 38]
```

解释接口 `explain` 给出注册的内核入口，执行时仍可能按布局与标量选择其他 NVIDIA 库。同设备调用 `.to()` 默认复用原对象，`.to(copy=True)` 强制复制。`explain` 的 `staged` 字段表示需要在同设备使用临时输出，例如 `out` 与输入重叠。`output_temporary_bytes` 只统计这块临时输出，不包括输入整理、类型转换和库内部工作区。

## 按需加载 CUDA 动态库

[加载器](../src/runtime/cuda/loader.zig) 的组件划分和路径策略参考本地 `cuda-rust/cuda-bindings`。Linux 下按库名加载并缓存句柄，[Zig 绑定](../src/runtime/cuda/bindings.zig) 提供下表中的常用 C API。构建扩展时无需安装 CUDA SDK。NVTX 3 在参考项目中通过头文件编译，未列入动态库。

| 查询名 | 提供的接口 |
|---|---|
| `driver`、`runtime` | 设备查询、内存管理、上下文、流、事件、模块、Profiler |
| `nvrtc`、`nvjitlink` | CUDA C++ 编译、PTX 链接、cubin 和诊断日志 |
| `cublas`、`cublaslt` | 批量 GEMM、矩阵布局、矩阵乘法描述符和执行 |
| `curand`、`cufft` | 伪随机数生成器、均匀和正态分布、实数和复数 FFT |
| `cusparse`、`cusolver`、`cusolvermg` | CSR 稀疏矩阵与向量乘法、单精度 Cholesky 分解、多 GPU 设备选择 |
| `cudnn`、`cutensor` | cuDNN 张量转换、二元运算、归约和后端描述符，cuTENSOR 一元运算与执行计划 |
| `npps` | NPP 12/13 信号处理、绝对值和除法 |
| `nccl` | 通信器初始化、分组调用、AllReduce、AllGather |
| `cupti`、`cufile` | 时间戳、活动跟踪、文件和缓冲区注册、直接读写 |

### 在 Python 中检查依赖

```python
import arvon

for name, info in arvon.cuda_libraries("nvrtc", "cufft", "cudnn").items():
    print(name, info["soname"], info["source"], info["error"])
```

`import arvon` 不主动加载 CUDA。`cuda_libraries(*names)` 会尝试加载指定的库及其依赖，省略参数时检查整张表。`available` 表示库已打开，`bindings` 表示当前绑定需要的符号全部可用。`source` 取值为 `system`、`resident`、`directory` 或 `None`。`error` 给出文件、依赖、路径冲突或缺失符号的诊断，成功时为 `None`。检查库本身无法判定设备是否可用。检查现有矩阵乘法后端请调用 `arvon.cuda_available()`。

### 使用 NVIDIA wheel 或独立目录

在 Linux x86_64 或 aarch64 上，运行 `uv sync --extra cuda12` 安装 CUDA 12.6 及以上的 12.x 用户态库，或运行 `uv sync --extra cuda13` 安装 CUDA 13。两组选项互斥。请使用与同一环境中 PyTorch 等框架一致的 CUDA 主版本，并确保系统驱动支持所选运行时。
两组均包含 cuBLAS 和 cuDNN。若同时使用 NumPy，追加 `--extra numpy`。
安装后可直接用 `.venv/bin/python` 检查可用性或创建 CUDA 张量。

```python
import arvon

# 需要固定主版本时，在首次查询或创建 CUDA 张量前开启下面一行。
# arvon.configure_cuda_libraries(major=12)
print(arvon.cuda_available())
print(arvon.cuda_libraries("runtime", "cublas", "npps"))
```

Python 扩展默认使用 `prefer_wheel`。导入时按 `sys.path` 顺序记录以 `site-packages` 或 `dist-packages` 结尾的绝对目录。首次请求各组件时才查找其中的 `nvidia/cu13/lib`、`nvidia/<组件>/lib` 和 `cutensor/lib`。普通脚本目录和相对路径不参与自动搜索。仅安装部分 wheel 时，缺少的组件分别回退到系统。独立 Zig 程序默认使用 `system`。

带不同 SONAME 的组件按运行时主版本选择。例如 CUDA 12 使用 `libcublas.so.12`、`libcufft.so.11` 与 `nvidia/npp/lib/libnpps.so.12`。查询这些组件也会尝试解析运行时。cuDNN 和 cuTENSOR 在两代工具包中使用相同 SONAME，加载器会检查库提供的 CUDA 构建版本，主版本不一致时报错。

单独指定 `major=12` 或 `major=13` 会保留自动发现的目录。也可以指定 `policy="system", major=12`。若要从独立目录加载，请在新进程中先调用一次 `configure_cuda_libraries`，再使用 `cuda_available()`、查询用户态库或创建 CUDA 张量。显式配置替换自动发现的目录。

```python
import arvon

arvon.configure_cuda_libraries(
    policy="prefer_wheel",
    nvidia_root="/opt/cuda-wheels/nvidia",
    directories=["/opt/cuda-wheels/cutensor/lib"],
)
```

- `arvon.configure_cuda_libraries(policy="system")` 只使用系统搜索路径，未指定主版本时优先查找 CUDA 13 运行时，其次为 CUDA 12。主版本确定后，具有两套 SONAME 的组件只使用与之匹配的版本。
- `prefer_wheel` 优先复用进程里已加载的同名库，其次查找配置目录。找不到候选文件才回退到系统。已找到的文件损坏时会报告加载错误。
- `wheel_only` 要求配置目录提供带版本号的组件及加载器管理的依赖。同名库已从其他文件加载时会报错。NVRTC 还需要与它的主次版本匹配的 `libnvrtc-builtins.so`。库自身的其他依赖仍由系统动态链接器解析。
- Driver 始终走系统路径。仅查询 `driver` 不锁定配置。显式配置成功或首次请求任一用户态库后，搜索策略固定。各库的加载结果和错误在进程内缓存，变更安装或路径后需重启进程。

显式配置两个 wheel 策略时，至少指定一个可信的绝对路径。`nvidia_root` 指向 NVIDIA 包目录，自动展开 `cu13/lib` 和各组件的 `lib` 子目录。`directories` 直接列出存放 `.so` 的额外目录。Zig 调用方使用 `try cuda.loader.configure(.{ .policy = .prefer_wheel, .nvidia_root = "/opt/venv/site-packages/nvidia" });`。

### Zig 绑定与 NVRTC

`cuda.LibraryId.curand.isLoaded()` 仅查询进程已有的库。`try cuda.bindings.get(.curand)` 返回缓存的函数表，调用方检查原生状态码并释放创建的资源。单个可选符号可能为 `null`。需要表外的导出时，使用 `const lib = try cuda.LibraryId.curand.open();` 和 `lib.symbol(T, name)`，其中 `T` 必须与 C ABI 完全一致。

下面的程序在内存中编译 CUDA C++，生成 PTX 的过程无需 GPU。要加载到设备上，可以把 `ptx` 传给下节的 `scope.loadModule`。

```zig
const std = @import("std");
const cuda = @import("arvon").cuda;

pub fn main() !void {
    const allocator = std.heap.page_allocator;
    var program = try cuda.nvrtc.Program.init(
        \\extern "C" __global__ void add_one(int *data) {
        \\    data[threadIdx.x] += 1;
        \\}
    , "add.cu");
    defer program.deinit();
    try program.compile(&.{"--gpu-architecture=compute_75"});
    const ptx = try program.ptx(allocator);
    defer allocator.free(ptx);
    std.debug.print("PTX size = {d}\n", .{ptx.len});
}
```

编译出错后可用 `try program.log(allocator)` 读取诊断。指定物理架构如 `sm_75` 后可用 `try program.cubin(allocator)` 取得二进制。三个输出缓冲区分别由调用方释放。[集成测试](../src/runtime/cuda_bindings_test.zig) 演示了通过 nvJitLink 链接 PTX、加载模块、在指定流中执行并验证结果的完整过程。

## 在流上启动内核

下面的例子用 257 个字节演示主机上传、两个线程块的计算和结果下载。PTX 由驱动加载，末尾多出的线程由内核检查边界。

```zig
const cuda = @import("arvon").cuda;

const ptx =
    \\.version 7.0
    \\.target sm_75
    \\.address_size 64
    \\.visible .entry increment(.param .u64 data, .param .u32 n) {
    \\    .reg .pred p;
    \\    .reg .u32 r<6>;
    \\    .reg .u64 d<2>;
    \\    ld.param.u64 d0, [data];
    \\    ld.param.u32 r0, [n];
    \\    mov.u32 r1, %ctaid.x;
    \\    mov.u32 r2, %ntid.x;
    \\    mov.u32 r3, %tid.x;
    \\    mad.lo.u32 r4, r1, r2, r3;
    \\    setp.ge.u32 p, r4, r0;
    \\    @p bra done;
    \\    cvt.u64.u32 d1, r4;
    \\    add.u64 d1, d0, d1;
    \\    ld.global.u8 r5, [d1];
    \\    add.u32 r5, r5, 1;
    \\    st.global.u8 [d1], r5;
    \\done:
    \\    ret;
    \\}
;

pub fn main() !void {
    const scope = try cuda.Scope.enter(0);
    defer scope.exit();
    var stream = try scope.newStream(.{});
    defer stream.deinit();
    var module = try scope.loadModule(ptx);
    defer module.deinit();
    const kernel = try module.function("increment");
    const n: u32 = 257;
    var host = try scope.allocatePinned(n);
    defer host.deinit();
    const device = try scope.allocate(n);
    defer scope.free(device);

    @memset(host.bytes, 1);
    // If a later submission fails, finish earlier transfers before cleanup.
    errdefer stream.synchronize() catch {};
    try stream.copyAsync(device, host.bytes.ptr, n, .upload);
    try kernel.launch(stream, try cuda.LaunchConfig.forElements(n), .{ device, n });
    try stream.copyAsync(host.bytes.ptr, device, n, .download);
    try stream.synchronize();
    for (host.bytes) |v| if (v != 2) return error.WrongResult;
}
```

## 流与事件

| 接口 | 行为 |
|---|---|
| `scope.newStream(.{})` | 创建自有的非阻塞流。`.priority` 默认为 0，`stream.priority()` 返回设备实际采用的优先级 |
| `scope.defaultStream()`、`scope.borrowStream(handle)` | 借用默认流或外部流，`deinit` 保留外部句柄。借用非空句柄时需要驱动支持 `cuStreamGetCtx` |
| `stream.query()`、`stream.synchronize()` | 查询该流是否已完成，或等待该流完成。查询时只有未就绪返回 `false`，运行错误向上传递 |
| `stream.copyAsync`、`copy2DAsync`、`zeroAsync` | 在指定流中排队。复制方向为 `.upload`、`.download`、`.local`，宽度和行距均按字节计 |
| `stream.recordEvent(.{})`、`stream.wait(event)` | 记录完成点并在另一条流中排入等待。也可用 `scope.newEvent(.{})` 创建事件，随后用 `event.record(stream)` 反复记录 |
| `stream.fork()`、`stream.join(other)` | 新流先等待父流此前的工作。`join` 让当前流等待另一条流此前的工作，调用线程可以继续提交 |
| `start.elapsedMs(end)` | 两个事件均须启用 `.timing = true` 并已记录。时间戳尚未就绪时返回 `null`，可先调用 `end.synchronize()` |

同一条流里的操作按提交顺序执行。多流共享缓冲区时需要显式建立依赖。例如在 `parent` 上上传数据，调用 `var worker = try parent.fork()`，在 `worker` 上启动内核，然后调用 `try parent.join(worker)` 再让 `parent` 下载结果。应在所有访问完成后再读取、覆盖或释放缓冲区。普通主机内存可能触发同步暂存，`allocatePinned` 分配的页锁定内存适合异步传输。

## 模块与参数

- `scope.loadModule(image)` 和 `scope.loadModuleFile(path)` 接受完整、可信的 PTX、cubin 或 fatbin。加载后可释放原始镜像。`module.function(name)` 和 `module.global(name)` 按符号名查询，查找失败返回 `error.SymbolNotFound`。
- `Function` 和 `Global` 借用所属模块。全局符号的 `readAsync`、`writeAsync` 要求缓冲区长度与 `global.len` 相等。`kernel.attribute(.max_threads_per_block)` 等接口可查询线程、寄存器和共享内存限制。
- `LaunchConfig.forElements(n)` 为非空输入使用每块 256 个线程。也可指定 `grid`、`block` 三维数组和 `shared_bytes`。零元素输入应跳过启动。
- `kernel.launch` 接收 Zig 元组，按驱动元数据检查参数个数和字节宽度。标量需显式指定类型，指针需指向内核可访问的数据。相同字节宽度不能保证类型语义或指针有效，缓冲区范围与内核边界仍由调用方负责。
- 驱动缺少 `cuFuncGetParamInfo` 时，`launch` 返回 `error.CudaUnavailable`。`launchRaw` 直接接收各参数在主机上的存储地址，调用者必须确保参数数量、顺序、类型和存储宽度完全符合内核 ABI。

## 生命周期和同步范围

`Scope` 选择当前线程的设备，退出时恢复此前的设备或上下文。流、事件、模块借用创建时的 CUDA 上下文。外部上下文由调用者保活，即使设备序号相同，跨上下文使用也会返回 `error.DeviceMismatch`。自有资源只释放一次，复制 Zig 结构体不会增加引用计数。销毁流不保证已完成其中的工作。错误路径也要等已提交的操作结束再释放其依赖。

[CUDA 句柄池](../src/kernels/cuda/handles.zig) 按库、设备和主上下文区分句柄。cuBLAS、cuBLASLt、cuDNN 和 cuTENSOR 各自最多保留八个空闲句柄。调用独占句柄，成功提交并建立流依赖后归还，每次借出时绑定当前流。外部上下文的句柄仅供本次调用使用。调用 `arvon.empty_cache()` 或 Python 进程退出时会清空空闲句柄。Zig 调用方可用 `arvon.dispatch.kernels.clearIdleHandles()` 释放空闲句柄，已借出的句柄在归还时释放。

cuBLASLt 算法及布局、cuDNN 描述符和 cuTENSOR 计划均随句柄缓存，每类缓存最多保留 16 项，按最近使用顺序淘汰。销毁时先等待设备完成，再释放缓存对象和所属句柄。
