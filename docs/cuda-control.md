# Python CUDA 控制接口

用 `import arvon as z` 后的 `z.cuda` 选择设备、管理执行流、测量 GPU 时间和重放计算图。导入该模块不会初始化 CUDA。底层运行时与安装说明见 [Zig CUDA 运行时](cuda.md)。

## 设备与显存

`z.cuda.device_count()` 返回 CUDA 运行时可见的设备数，运行时不可用时返回 0。`z.cuda.is_available()` 与 `z.cuda_available()` 一样，还检查矩阵乘法所需的库。设备参数可以是非负序号、`"cuda:0"` 等字符串，省略或传 `"cuda"` 时使用当前设备。

```python
import arvon as z

if z.cuda.is_available():
    with z.cuda.device(0):
        info = z.cuda.get_device_properties()
        print(info.name, info.total_memory, info.multi_processor_count)
        print(z.cuda.get_device_capability())  # (major, minor)
        free, total = z.cuda.mem_get_info()
        print(f"{free / total:.1%} free")
```

- `current_device()` 和 `set_device(index)` 读取和设置调用线程的默认设备。`with z.cuda.device(index)` 在退出时恢复之前的选择。
- `get_device_name()` 返回设备名称。`can_device_access_peer(device, peer_device)` 查询前者能否访问后者的显存。
- `mem_get_info()` 查询指定设备的可用和总显存，单位为字节。`memory_stats()` 汇总本进程所有设备上的 Arvon 分配器计数。`memory_allocated()`、`memory_reserved()` 及其 `max_` 前缀版本分别读取在用、保留和峰值字节数。
- `reset_peak_memory_stats()` 将 CUDA 峰值重置为当前值。`configure_allocator("native")` 和 `configure_allocator("cudaMallocAsync")` 选择分配后端。`empty_cache()` 调用全局缓存清理，也会释放闲置的 CPU 缓存和 CUDA 库句柄。

## 流与事件

`Stream(device=None, priority=0, non_blocking=True)` 创建队列。同一流内的工作有序执行。独立工作可以在不同流上并发提交，实际重叠程度取决于硬件、内核和依赖。当前流按线程和设备分别保存，`with z.cuda.stream(s)` 同时切换设备和流，离开作用域时恢复原选择。

```python
import arvon as z

producer = z.cuda.Stream()
consumer = z.cuda.Stream()
with z.cuda.stream(producer):
    x = z.Tensor([[1, 2], [3, 4]], "float32").cuda()
    y = x @ x
    ready = producer.record_event()

with z.cuda.stream(consumer):
    consumer.wait_event(ready)
    result = y @ x
    finished = consumer.record_event()

finished.synchronize()
assert result.cpu().tolist() == [[37, 54], [81, 118]]
```

`current_stream()` 返回选中流，初始为 `default_stream()`。`set_stream(s)` 持有流对象直至再次切换。`s.cuda_stream` 是借用的原生指针，默认流的值为 0。交给外部库时应保留 Python 流对象。外部库在流上提交对张量的访问后，用 `tensor.record_stream(s)` 告知分配器该存储仍在使用。

`s.wait_stream(other)` 等待另一条流已经提交的工作。`s.wait_event(e)` 与 `e.wait(s)` 等价，均只约束后续 GPU 工作。流和事件必须属于同一 CUDA 上下文。用 `query()` 检查是否完成，用流或事件的 `synchronize()` 阻塞等待。`z.cuda.synchronize(device)` 等待整个设备。

## CUDA Graph

先在非默认流上预热，再捕获一组能直接写入已分配输出的 CUDA 操作。重放时图使用固定的存储地址。要替换数据，用 `copy_` 更新已有张量，重新绑定 Python 变量不会改变图的输入。

```python
import arvon as z

x = z.Tensor([[1, 2], [3, 4]], "float32").cuda()
weight = x.copy()
out = x.copy()
s = z.cuda.Stream()
g = z.cuda.CUDAGraph()

with z.cuda.stream(s):
    z.matmul(x, weight, out=out)
with z.cuda.graph(g, stream=s):
    z.matmul(x, weight, out=out)

x.copy_(z.Tensor([[2, 0], [0, 2]], "float32").cuda())
g.replay()
assert out.cpu().tolist() == [[2, 4], [6, 8]]
g.reset()
```

- 捕获记录提交的工作。需要调用 `replay()` 执行，结果写回原输出。每次重放使用捕获设备上当前选中的流，并通过存储事件衔接其他流上的读写。
- 图保留相关张量的存储，直到 `reset()`、成功重新捕获或图对象释放。仅支持同一设备上 Arvon 自有的 CUDA 存储，拒绝外部 DLPack 存储。
- 捕获期要求直接写入目标。需要新分配、别名暂存、额外工作区、主机同步或设备传输的路径无法捕获。建议先用连续的同类型二维矩阵和 `out=` 验证。捕获时不要切换设备或流。
- `z.cuda.graph(g)` 省略流时会创建一条非默认流。作用域遇到异常自动中止捕获并恢复选择。手动调用 `g.capture_begin()` 和 `g.capture_end()` 时需要在同一线程、同一非默认流上配对使用。用 `z.cuda.is_current_stream_capturing()` 查询状态。

## 计时、Profiler 与 NVTX

用启用计时的事件测量 GPU 上的时间，结束事件完成后读取毫秒数。下例先预热，再用 CUDA Profiler 控制采集区间，用 NVTX 标记范围和时间点。

```python
import arvon as z

x = z.Tensor(range(256), "float32").reshape(16, 16).cuda()
out = x @ x
start = z.cuda.Event(enable_timing=True)
end = z.cuda.Event(enable_timing=True)
with z.cuda.profiler.profile():
    with z.cuda.nvtx.range("matmul loop"):
        start.record()
        for _ in range(20):
            z.matmul(x, x, out=out)
        end.record()
    end.synchronize()
    z.cuda.nvtx.mark("complete")
print(start.elapsed_time(end), "ms")
```

`profiler.start()` 和 `profiler.stop()` 控制外部 CUDA 分析器的采集范围。分析报告由采集工具生成。`nvtx.range_push(label)` 与 `nvtx.range_pop()` 必须在同一线程配对。构建时检测 NVTX 3 头文件，未找到时标记调用为空操作。未连接采集工具时，范围调用可能返回负值。
