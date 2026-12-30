# CUDA 显存与传输

以下示例使用已安装 CUDA 运行时的 Arvon。设备编号从 0 开始。`"cuda"` 和无参数的 `.cuda()` 使用当前线程选定的 CUDA 设备。设备和流的选择见 [CUDA 运行时](cuda.md)。

## 显存分配

默认的 `native` 后端按设备、主上下文和容量等级复用显存。256 字节以内的申请按 64 字节向上取整，之后各个二次幂区间分为四档。超过 128 MiB 的块按实际大小分配，释放时直接归还。缓存最多保留 128 个块，所有设备共用 128 MiB 上限。申请显存不足时会先清空空闲缓存，再重试一次。

下例的两个张量分别需要 260 和 316 字节，都可以使用 320 字节的块。缓存容量不会改变张量可访问的范围。只要视图仍持有原始存储，块就不会被回收。

```python
import arvon as z

z.cuda.configure_allocator("native")
z.cuda.empty_cache()
x = z.Tensor(range(65), "float32").cuda()
assert x.nbytes == 260
del x
y = z.Tensor(range(79), "float32").cuda()
assert y.nbytes == 316
print(z.cuda.memory_stats())
```

在支持 CUDA 内存池的设备和运行时上可以选择 `cudaMallocAsync`。此时分配和释放通过 CUDA 流排序，绕过 Arvon 的空闲块缓存。切换后端会清理原有缓存，存活的块仍按各自的分配方式释放。后端设置影响整个进程。缺少相应运行时接口时，显式选择会报错。

```python
import arvon as z

previous = z.cuda.memory_stats()["backend"]
try:
    z.cuda.configure_allocator("cudaMallocAsync")
    x = z.Tensor([1, 2, 3], "float32").cuda()
    assert x.cpu().tolist() == [1, 2, 3]
finally:
    z.cuda.configure_allocator(previous)
```

`z.cuda.memory_stats()` 和 `z.cuda_memory_stats()` 统计进程内各设备的张量和临时工作区。统计范围不含导入的外部内存、页锁定主机内存、CUDA 库内部工作区和 Zig 调用方直接通过 `Scope.allocate` 申请的显存。

| 字段 | 含义 |
|---|---|
| `backend` | 新分配使用的后端 |
| `allocated_bytes` | 当前存活块申请的字节数，零长度张量按一字节计 |
| `reserved_bytes` | 存活块的分配容量与 Arvon 空闲缓存之和，包含容量取整的空间 |
| `peak_allocated_bytes`、`peak_reserved_bytes` | 对应指标自上次重置后的峰值 |
| `cached_bytes`、`cached_blocks`、`cache_limit_bytes` | Arvon 空闲缓存的容量、块数和容量上限 |
| `cache_hits`、`cache_misses` | 累计复用次数和成功新分配次数 |
| `async_allocations` | 累计成功调用 `cudaMallocAsync` 的次数 |

`z.cuda.reset_peak_memory_stats()` 将峰值重置为当前值。`z.cuda.empty_cache()` 释放 Arvon 的空闲缓存，保留活跃张量。CUDA 自身的内存池可能继续保留已释放的物理显存。查询设备剩余显存可用 `z.cuda.mem_get_info()`。

## 按流管理生命周期

自有 CUDA 存储由所有视图共享一个完成事件。运算提交前，当前流等待该存储的上一次使用。提交后，输入和输出都记录新的完成事件。即使最后一个 Python 引用在计算结束前消失，其他流复用这个块时也会等待事件。没有可用事件或上下文支持时，传输采用同步路径。

在 Arvon 内部切换流时会自动建立这些依赖。若在外部库中借用了设备指针，请先保证外部流可以读取已有数据。提交外部工作后，在释放张量之前调用 `tensor.record_stream(stream)`，让后续操作和内存复用都等待该流已提交的工作。`record_stream` 无法为已经发生的冲突访问补建依赖。

```python
import arvon as z

producer = z.cuda.Stream()
consumer = z.cuda.Stream()
with z.cuda.stream(producer):
    x = z.Tensor([1, 2, 3], "float32").cuda()
with z.cuda.stream(consumer):
    y = x.copy()
del x
assert y.tolist() == [1, 2, 3]
```

捕获 CUDA Graph 时应预先准备好输入、输出和所需资源。捕获期间禁止传输、`copy_`、显式记录流、切换分配后端和清空缓存。捕获所用的张量由图保留，回放时重新建立流依赖。捕获期间丢弃的其他 CUDA 张量和页锁定张量会在结束或中止捕获后回收。

## 页锁定内存和非阻塞传输

`pin_memory()` 将 CPU 张量复制到页锁定主机内存。已锁页的 CPU 张量返回自身，视图共享锁页状态，CUDA 张量调用此方法会报错。锁页会占用系统无法换出的物理内存，适合反复使用的传输缓冲区。

```python
import arvon as z

data = z.Tensor(range(128), "float32").reshape(16, 8).pin_memory()
assert data.is_pinned()
gpu = data.to("cuda", non_blocking=True)
gpu.copy_(data, non_blocking=True)
result = gpu.cpu(non_blocking=True)
assert result.is_pinned()
assert result.tolist() == data.tolist()
```

- 页锁定 CPU 张量上传到 CUDA 时，`non_blocking=True` 允许在复制完成前返回。普通 CPU 存储使用同步传输。
- 调用 `.cpu(non_blocking=True)` 或 `.to("cpu", non_blocking=True)` 下载时，新建的页锁定结果会在首次 CPU 读写、导出 Python 缓冲区或释放前等待复制完成。将其直接再次上传时，可通过流事件连接两次传输。
- 写入已有 CPU 张量的 `copy_` 会等待下载完成，已有的 `memoryview` 可能绕过张量的访问检查。上传期间也请勿通过此前导出的缓冲区或其他外部指针修改源数据。
- `.to(device=None, *, copy=False, dtype=None, non_blocking=False)` 在位置和类型都不变时默认返回原对象。`copy=True` 强制新建存储。类型转换可能产生临时张量或需要同步，`non_blocking=True` 不保证每次调用都立即返回。

## GPU 间传输

`can_device_access_peer(目标设备, 源设备)` 检查指定方向的访问能力。跨卡复制通过 `cudaMemcpyPeerAsync` 提交。两侧均可跟踪时，目标流等待源数据就绪，源流收到复制完成事件后才能复用源缓冲区。非连续布局在相应设备端整理。设备不支持所需方向的访问时会报错，可显式选择经 CPU 中转。

```python
import arvon as z

if z.cuda.device_count() >= 2:
    src = z.Tensor([1, 2, 3], "float32").cuda(0)
    if z.cuda.can_device_access_peer(1, 0):
        dst = src.to("cuda:1", non_blocking=True)
    else:
        dst = src.cpu().cuda(1)
    assert dst.device == "cuda:1"
    assert dst.tolist() == src.tolist()
```

CUDA 运算仍要求输入和输出位于同一设备。跨设备复制只在显式迁移或兼容的 `copy_` 中发生。
