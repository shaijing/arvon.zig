# Zig CUDA 运行时

从 `@import("zigo").cuda` 使用[运行时入口](../src/runtime/cuda.zig)。接口参考本地 `cuda-rust/cuda-core` 的 `stream.rs`、`event.rs`、`module.rs` 和 `launch.rs`。Zig 调用方使用 `defer` 显式释放资源。

Linux 上通过 `libcudart.so` 和 `libcuda.so.1` 按需加载符号，Zig 程序需要链接 libc。加载 PTX、cubin 或 fatbin 不依赖 cuBLAS，也不需要在构建 zigo 时安装 nvcc。Python 的 `zigo.cuda_available()` 仍检查矩阵乘法所需的 cuBLAS。以下接口用于 Zig，Python 张量运算继续同步返回。

## 在流上启动内核

下面的例子用 257 个字节演示主机上传、两个线程块的计算和结果下载。PTX 由驱动加载，末尾多出的线程由内核检查边界。

```zig
const cuda = @import("zigo").cuda;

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

[cuBLAS 句柄池](../src/kernels/cuda/cublas.zig) 将句柄和专用流一起借出、回收。该流保留与传统默认流的顺序关系，确保此前的上传对计算可见。矩阵乘法等待本次提交的流，普通同步拷贝等待默认流。缺少流接口时沿用原有同步路径。显式设备同步和 DLPack 交接仍使用设备级同步。
