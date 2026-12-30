# Arvon

使用 Zig 和 Python.h 编写的 CPython 原生扩展。普通 Python 解释器会自动加载
`arvon._native`，包入口导出 `Tensor`、张量算子和混合精度上下文。

## 目录结构

```text
python/arvon/      # Python 包和公开接口
src/               # Zig 计算逻辑、CPython 适配和模块注册
csrc/cuda/         # NVTX 接口和运行时编译的 CUDA 内核
csrc/cuda/tests/   # NVRTC 测试用 CUDA 源码
csrc/metal/        # 运行时编译的 Metal 计算着色器
tests/             # Python 集成测试
docs/op.md         # 算子声明、变换和后端注册设计
```

Zig 单元测试与对应的 Zig 源码放在一起。`uv sync` 通过 setuptools
执行可编辑安装，由 `setup.py` 调用 Zig 将扩展编译到 `python/arvon/` 下。

## 本地开发

已在 Linux x86_64、Zig 0.17.1 和 CPython 3.14.11 上验证。
源码构建需要 PATH 中有 Zig，并且所用的 Python 包含开发头文件。

```sh
uv sync
.venv/bin/python -c 'import arvon; print(arvon.Tensor([40, 2]).sum().item())'
zig build test
```

修改 Zig 源码后，运行 `uv run python -m unittest discover -s tests` 验证更新。
单独使用 Zig 构建时，可运行 `zig build` 直接更新 `python/arvon/` 中的扩展，
再启动新的 Python 进程。默认使用 `.venv/bin/python`，也可以用
`zig build -Dpython=/path/to/python` 指定解释器。

## Zig 原生张量

`arvon.Tensor` 是支持多维、默认可写的数值张量。它接受列表、元组、
`range`、生成器和其他数值可迭代对象。无参数构造得到空张量。

```python
import arvon
from arvon import Tensor

a = Tensor([1, 2, 3])
b = Tensor(range(3))
assert (a + b).tolist() == [1, 3, 5]
assert (10 - 2 * a).tolist() == [8, 6, 4]
assert (a // 2).tolist() == [0, 1, 1]
assert a[-1] == 3 and list(a[::-1]) == [3, 2, 1]
assert (a.min().item(), a.max().item(), a.mean().item()) == (1, 3, 2.0)
assert a.sum().item() == arvon.sum(a).item() == 6
assert a.sum_squares().item() == 14
view = memoryview(a)
assert not view.readonly and view.format == "q"
```

`Tensor(data)` 复制输入，兼容的连续缓冲区可以直接整块复制。元素由
独立的 `Storage` 管理。切片共享存储，读取时无需复制。
反复计算时请复用同一个张量，避免每次都从列表重新构造。

- `+`、`-`、`*`、`/`、`//` 支持可广播张量之间的逐元素运算和双向标量运算。
  算术运算返回独立张量。`//` 向下取整，复数不支持此运算。`/` 返回浮点或复数张量。
- 形状无法广播时抛出 ValueError，整数越界抛出 OverflowError。浮点真除法和浮点向下取整除法按 IEEE 754 处理正负零，非零有限数除以零得到带符号的无穷，零除以零得到 NaN。整数整除和复数除零仍抛出 ZeroDivisionError。
- 空张量求和、平方和得到 0，求最小值、最大值或平均值抛出 ValueError。
  `mean()` 返回 Python 浮点数或复数。

## 多维张量

支持标量（0 维）到 32 维。嵌套列表和元组需要形状规整，构造时自动推断形状和
元素类型。`Tensor(5)` 是标量，`Tensor([5])` 是长度为 1 的向量。

```python
from arvon import Tensor

a = Tensor([[1, 2, 3], [4, 5, 6]])
assert a.shape == a.size() == (2, 3)
assert a.ndim == a.dim() == 2
assert len(a) == 2 and a.numel() == 6
assert a.strides == (24, 8)   # 字节
assert a.stride() == (3, 1)   # 元素
assert a[1, -1] == 6
assert a[:, 1].tolist() == [2, 5]
assert a[None, ..., 1:].shape == (1, 2, 2)

b = a.transpose(0, 1)
b[1, 0] = 20
assert a[0, 1] == 20
assert b.T.tolist() == a.tolist()
assert not b.is_contiguous()
assert b.contiguous().is_contiguous()
```

- `len(t)` 返回第一个维度的大小，标量不支持 `len()`。迭代多维张量会沿第一维
  产生共享存储的子张量。完整整数索引返回 Python 标量，`item()` 提取唯一元素。
- 支持整数、步长切片、`...` 和 `None` 的组合。不支持布尔掩码或索引数组。
- `view(2, -1)` 和 `view((2, -1))` 只修改形状和步长，不能共享内存时抛出
  ValueError。`reshape()` 允许在必要时复制。形状中至多一个 `-1` 用于推断维度。
  传入类型时，`view("float32")` 仍然按位重解释数据。
- `transpose(dim0, dim1)` 交换两个轴，`permute(*dims)` 指定轴顺序，`.T`
  反转所有轴。`squeeze()` 移除大小为 1 的维度，`unsqueeze(dim)` 插入新维度。
  `flatten(start_dim=0, end_dim=-1)` 合并连续的一组轴。

### 广播、按轴归约和矩阵乘法

```python
from arvon import Tensor

x = Tensor(range(24)).reshape(2, 3, 4)
y = x + Tensor([10, 20, 30, 40])
assert y[0, 0].tolist() == [10, 21, 32, 43]
assert x.sum(dim=-1).tolist() == [[6, 22, 38], [54, 70, 86]]
assert x.mean(dim=(0, 2), keepdim=True).shape == (1, 3, 1)
assert (x @ x.transpose(-2, -1)).shape == (2, 3, 3)
assert (Tensor([1, 2]) @ Tensor([3, 4])).item() == 11
```

广播从末尾对齐各轴，缺失的前导轴按 1 处理。每个轴的长度必须相等或有一方为 1。
例如 `(0, 1)` 和 `(1, 3)` 得到 `(0, 3)`。原地操作和赋值不能扩大目标形状。

```python
import arvon as z

x = z.Tensor([[1], [2]])
y = z.Tensor([10, 20, 30])
assert z.broadcast_shapes(x.shape, y.shape, ()) == (2, 3)
a, b = z.broadcast_tensors(x, y)
assert (a + b).tolist() == [[11, 21, 31], [12, 22, 32]]
assert x.expand_as(b).shape == x.expand(-1, 3).shape
assert not z.broadcast_to(y, (2, 3)).writable
```

- `broadcast_shapes(*shapes)` 只推导形状，支持整数、形状序列和标量形状 `()`。
- `broadcast_tensors(*tensors)` 返回同形状的张量元组，保留各自的设备和 dtype。
  已经符合目标形状的张量直接复用，扩展轴采用零步长，共享位置的视图只读。
- `expand_as(other)` 使用另一个张量的形状。`expand` 中的 `-1` 保留已有轴的长度，不能用于新增的前导轴。
- `broadcast_to(x, shape)` 和 `x.broadcast_to(shape)` 返回只读视图，目标形状必须非负。
  `broadcast_arrays(*arrays)` 也接受数值和列表，返回同形状的只读视图元组。需要独立写入时调用 `.copy()`。

`sum`、`sum_squares`、`mean`、`min` 和 `max` 在 CPU、CUDA 和 Metal 上全量归约时都返回同设备的零维张量。
结果可直接参与后续运算，调用 `.item()` 可取回 Python 标量。外部缓冲区的归约返回 CPU 张量。
浮点结果按输出 dtype 舍入。例如两个 65504 的 float16 求和会得到 `inf`，需要更大范围时可在 CPU 上先调用 `.astype("float32")`。
指定 `dim` 或 `keepdim=True` 时返回张量。`dim` 可以是负数或多个轴的元组。
`min` 和 `max` 只返回值。整数求和使用 64 位输出，整数均值返回 float64。

`@` 和 `matmul()` 支持向量点积、矩阵与向量相乘、矩阵乘法和批次维广播。
向量点积得到 0 维张量。整数使用溢出检查，float16 和 BF16 使用 float32 累加。

## 算子调度

运算符、张量方法和模块函数共用同一个 Zig 算子定义。例如 `x + y`、
`x.add(y)` 和 `arvon.add(x, y)` 采用相同的广播和类型提升规则。
方法和模块函数接受仅限关键字的 `out=` 和 `backend=` 参数。

| 类别 | 函数和方法 |
| --- | --- |
| 二元 | `add`、`sub`、`mul`、`div`、`floor_divide` |
| 一元 | `neg`、`abs`、`sqrt`、`exp`、`log` |
| 归约 | `sum`、`sum_squares`、`mean`、`min`、`max` |
| 线性代数 | `matmul` |

```python
import arvon

x = arvon.Tensor([[1], [2]], "float32")
y = arvon.Tensor([3, 4], "float32")
assert x.add(y, backend="meta") == {"shape": (2, 2), "dtype": "float32"}
out = arvon.Tensor([[0, 0], [0, 0]], "float32")
assert arvon.add(x, y, out=out) is out
assert out.tolist() == [[4, 5], [5, 6]]
assert out.neg_() is out
assert (-out).sum().item() == 20
```

- `out` 必须是形状和 dtype 与推断结果一致、可写且内部无重叠的张量。
  支持非连续输出。输入和输出部分重叠时，必要的临时结果会在计算成功后写回。
  对全量归约传入零维 `out` 会返回该张量。
- 常驻 CUDA 和 Metal 的矩阵乘法可直接写入连续、按元素对齐且与输入无重叠的 `out`。
  其余合法目标通过临时结果写回。`arvon.explain(...)["staged"]` 可检查是否需要临时输出。
  直接写入时，提交后发生的设备错误可能使 `out` 只更新了一部分。
- 默认根据输入的 Storage 选择设备。`backend="meta"` 只推断形状和 dtype，
  不执行数值计算，不能搭配 `out`，也不会检测除零等数据相关错误。
- Linux 上可用 `arvon.cuda_available()` 检查 CUDA 运行时、cuBLAS 和 GPU。
  使用 `uv sync --extra cuda12` 或 `uv sync --extra cuda13` 安装[完整算子依赖](docs/cuda.md#张量算子)。
  CUDA 计算要求所有张量输入和 `out` 在同一张 GPU 上。先用 `.to("cuda")` 迁移输入。
  给 CPU 张量指定 `backend="cuda"` 会抛出 `ValueError`。
  同一 CUDA 设备上的张量直接使用显存，张量结果留在该设备。
- 一元和二元方法提供尾缀为 `_` 的原地版本。整数输入的 `sqrt`、`exp`、
  `log` 提升为 float64，复数的 `abs` 返回对应精度的实数。
- CPU 二元内核对适用的同类型连续区间使用 SIMD，大数组会分段并行。
  `ARVON_NUM_THREADS` 设置包括调用线程在内的线程上限，默认 8，最大 32，
  设为 1 关闭并行。可用以下命令比较不同入口、反向切片和广播的耗时。

```sh
zig build -Doptimize=ReleaseFast
ARVON_NUM_THREADS=1 .venv/bin/python benchmarks/bench_dispatch.py
ARVON_NUM_THREADS=8 .venv/bin/python benchmarks/bench_dispatch.py
```

### 设备和执行计划

`Tensor.device` 返回 `"cpu"`、`"cuda:0"` 或 `"metal:0"` 等位置。
`.to(device=None, *, copy=False)`、`.cpu()`、`.cuda(index)` 和 `.metal()` 执行显式传输。主机与设备之间的传输会等待完成。
省略设备或指定当前设备时默认返回原对象，可用 `.to(copy=True)` 请求独立副本。跨设备运算需要显式搬移数据。
CPU、CUDA 和 Metal 都注册了 18 个原语。CUDA 的逐元素运算、归约和矩阵乘法支持
float16、bfloat16、float32 和 float64，包括混合浮点输入。
CUDA 和 Metal 的 `fill_` 和同类型 `copy_` 也支持非浮点张量。

Metal 张量支持浮点、整数和复数算术，以及 `astype`。结果保留在原设备上。
用 `arvon.explain(...)["kernel"]` 查看执行路径。

- `metal.compute.*` 在 GPU 上执行 float16、bfloat16 和 float32 的逐元素运算及归约，
  同类型整数的加、减、乘、整除、取负和绝对值，以及 complex64 的加、减、乘、除和取负。
- `metal.mps` 在 GPU 上执行 float16、bfloat16 和 float32 矩阵乘法，使用 float32 累加。
- `metal.shared.cpu.*` 由 CPU 直接访问共享的 Metal 缓冲区，处理 float64、complex128、
  整数与复数的归约和矩阵乘法，以及着色器未覆盖的混合类型和其他运算。

```python
import arvon as z

a = z.Tensor([[1, 2], [3, 4]], "float32")
plan = z.explain("matmul", a, a, out=a)
assert plan["kernel"] == "cpu.matmul" and plan["staged"]
assert a[0, 0] == 1
if z.cuda_available():
    gpu = a.to("cuda:0")
    result = gpu @ gpu
    assert result.device == "cuda:0"
    assert result.cpu().tolist() == [[7, 10], [15, 22]]
```

`explain` 只进行静态选择，返回内核名称或拒绝原因、输出规格、累加类型和临时输出需求。
`output_temporary_bytes` 仅统计写回前的临时输出字节数，不含库工作区和输入转换。
`dtype` 为输出类型，`compute_dtype` 为计算类型。逐元素运算的 `accumulator` 为 `None`。
例如 float16 加法按 float32 计算后舍入，int64 求和使用 int128 累加并检查最终结果。
实际执行时才检查设备运行库和分配资源。省略 `out` 或传入不同布局的目标都可能改变计划。
仅做形状推导时可以传入无存储的抽象值。

```python
import arvon as z

a = z.AbstractValue((4, 2, 3), "float32")
b = z.AbstractValue((3, 5), "float32")
op = z.primitives["matmul"]
product = op.abstract_eval(a, b)
assert product == z.AbstractValue((4, 2, 5), "float32")
assert z.eval_shape(lambda x, y: (x @ y).sum(-1), a, b) == z.AbstractValue((4, 2), "float32")
assert op.coverage["cpu"] == "full"
```

## 混合精度

`arvon.autocast()` 仅影响两个输入都是 float32 的矩阵乘法，默认转换为
bfloat16，也可以指定 `"float16"`。两者都用 float32 累加。上下文可嵌套，
`arvon.autocast(None)` 临时关闭转换，退出时恢复之前的设置。

默认作用于 CPU。指定 `device="cuda"` 或 `device="metal"` 可在对应 GPU 上转换输入。
例如 `with arvon.autocast("float16", device="metal"):` 会先将两个 float32 输入按 float16 舍入，
以 float32 累加并返回 float16 结果。原张量保持不变。
`arvon.set_float32_matmul_precision("high")` 允许 CUDA 的 float32 矩阵乘法使用 TF32。
默认值为 `"highest"`。详见 [CUDA 计算精度](docs/cuda.md#计算精度)。

## Primitive 与函数变换

`arvon.primitives` 是从 Zig 静态注册表生成的只读映射。每条记录包含公开名称、
算子类别 `kind`、类型提升策略 `promotion` 和后端覆盖情况 `coverage`。函数式算子可通过 `bind` 执行，通过
`abstract_eval` 推断形状和类型。原地写入算子仅提供描述信息。
`abstract_eval` 返回的 `AbstractValue` 可以继续传给其他原语推导。`backend="meta"` 保留字典返回值。
`eval_shape` 执行纯 Python 函数，用抽象值追踪支持的算子和视图操作。请避免在函数中创建真实张量或依赖张量数据分支。
模块从原语表自动导出原生函数，Tensor 方法和运算符仍调用原生扩展。

```python
import arvon as z

x = z.Tensor([2.0, 3.0])
v = z.Tensor([1.0, 2.0])
mul = z.primitives["mul"]
assert mul.bind(x, v).tolist() == [2, 6]
assert mul.abstract_eval(x, v) == z.AbstractValue((2,), "float64")

w = z.Tensor([[1.0, 2.0], [3.0, 4.0]])
mapped = z.batch(lambda row, weight: row @ weight, in_axes=(0, None))
assert mapped(w, v).tolist() == [5, 11]
```

`batch(f, in_axes=0, out_axes=0, *, chunk_size=None)` 和 `vmap` 沿指定轴批量执行纯函数。
每个映射轴必须等长。位置参数中的 `None` 轴表示共享输入，关键字参数始终共享。
`in_axes` 和 `out_axes` 支持负轴、按参数指定的轴和与输入输出对应的嵌套字典、列表、元组。
给整个子树指定一个轴时，所有叶子都沿该轴映射。只有与当前映射轴无关的输出可用 `out_axes=None`。

默认一次执行整个批次。`chunk_size` 设为正整数后，每次最多处理这么多个样本，按块写入同设备输出，降低中间张量的峰值内存。
空批次仍会调用函数一次，`eval_shape` 也只推导一次。追踪期间不能按 Tensor 值执行 Python 分支。

```python
import arvon as z

def apply(item, *, scale):
    value = item["x"] * scale + item["bias"]
    return {"value": value, "total": value.sum()}

data = {"x": z.Tensor(range(15), "float32").reshape(5, 3),
        "bias": z.Tensor([1, 2, 3], "float32")}
mapped = z.vmap(apply, in_axes=({"x": 0, "bias": None},), chunk_size=2)
assert mapped(data, scale=2)["total"].shape == (5,)
assert z.eval_shape(mapped, data, scale=2)["value"].shape == (5, 3)
```

### 组合算子

`@composite` 将纯张量函数包装为支持 `bind` 和 `abstract_eval` 的组合算子。每一步仍按原语逐次执行。
内置的 `square(x)` 返回 `x * x`，`mean_square(x, dim=None, keepdim=False)` 先平方再求均值。
平方步骤按乘法的输出类型处理舍入和溢出。

```python
import arvon as z

@z.composite
def row_error(x, y):
    return z.mean_square(x - y, dim=-1)

a = z.Tensor([[1.0, 2.0], [3.0, 4.0]])
b = z.Tensor([1.0, 1.0])
assert row_error(a, b).tolist() == [0.5, 6.5]
assert row_error.abstract_eval(a, b) == z.AbstractValue((2,), "float64")
assert z.eval_shape(lambda x: x[:, ::-1].flatten(), a).shape == (4,)
```

`eval_shape` 和 `batch` 复用 Tensor 的索引、切片、转置、广播、`view`、`reshape` 和 `flatten` 规则。
传入真实张量时保留视图的步长，单独传入 `AbstractValue` 时按连续布局推导。

### 注册自定义原语

`register_primitive` 接受带命名空间的名称、签名和抽象求值函数。第一版支持位置参数
Tensor 和关键字属性，返回一个使用独立存储的 Tensor。内核按优先级从高到低筛选。
`supports` 接收抽象值，候选一旦开始执行，异常就直接传给调用方。

```python
import arvon as z

@z.custom_op("demo::twice")
def twice(x):
    return x * 2

@twice.register_meta
def twice_meta(x):
    return x

@twice.register_batch
def twice_batch(xs, axes):
    return twice(*xs), axes[0]

try:
    x = z.Tensor([2.0, 3.0])
    assert z.vmap(twice)(x).tolist() == [4, 6]
finally:
    z.unregister(twice)
```

`custom_op` 自动注册 CPU 内核，位置参数为 Tensor，关键字专用参数为属性。执行前需注册形状推导规则。
在 `batch` 或 `vmap` 中调用自定义原语需要注册批处理规则。更多细节见[算子设计](docs/op.md)。

## 修改张量与写权限

`Tensor(data)`、`copy()`、`astype()` 和普通算术结果拥有独立的可写内存。
索引和切片赋值直接写回原存储。切片的右侧可以是标量、序列或张量，
形状需要能广播到目标视图。不能删除元素。

```python
from arvon import Tensor

a = Tensor([1, 2, 3, 4])
b = a[::-2]
b.fill_(10)
assert a.tolist() == [1, 10, 3, 10]
a[1:] = a[:-1]
assert a.tolist() == [1, 1, 10, 3]
a[::2] += 2
assert a.tolist() == [3, 1, 12, 3]

r = a.readonly()
assert not r.writable and memoryview(r).readonly
a[0] = 42
assert r[0] == 42
a.setflags(write=False)
assert not a.writeable
a.writable = True
```

- `writable` 和 `writeable` 是同一权限的两种拼写。可用 `a.setflags(write=False)`
  或 `a.writable = False` 禁用当前视图的写入。创建时可写的视图可以恢复写权限。
- 切片、`view(dtype)` 和复数分量继承创建时的权限。后来锁定父张量不会撤销
  已有视图或已导出缓冲区的写权限。通过 `readonly()` 创建的视图不能解除只读。
  需要独立快照时用 `a.copy()`。
- `+=`、`-=`、`*=`、`/=`、`//=` 及对应的 `add_()`、`sub_()`、`mul_()`、
  `div_()`、`floor_div_()` 支持标量和可广播张量。原地运算保留目标的类型和存储，
  下划线方法返回自身。`fill_()` 填入标量，`zero_()` 清零，`copy_()` 写入新值。
- 原地算术拒绝将浮点结果写回整数、复数结果写回实数等不兼容转换。
  例如整数张量可用 `//=`，使用 `/=` 会抛出 TypeError。整数溢出、整数整除时除数为零或赋值
  转换失败时不写入部分结果。重叠赋值按更新前的值计算，必要时使用临时副本。

## 数据类型

`Tensor(data, dtype=None)` 可以显式指定元素类型。省略 `dtype` 时，纯布尔序列推断为
`bool`，普通整数序列和空序列默认用 `int64`，包含 Python 浮点数的序列用
`float64`，包含 Python 复数的序列用 `complex128`。从已有 Tensor、NumPy 数组或标准库缓冲区构造时保留受支持的类型。

| 类型 | 可用名称 | 每个元素的字节数 |
|---|---|---|
| 布尔 | `bool` | 1 |
| 有符号整数 | `int8`、`int16`、`int32`、`int64` | 1、2、4、8 |
| 无符号整数 | `uint8`、`uint16`、`uint32`、`uint64` | 1、2、4、8 |
| 浮点数 | `float16`、`bfloat16`、`float32`、`float64` | 2、2、4、8 |
| 复数 | `complex64`、`complex128` | 8、16 |

```python
from arvon import Tensor

a = Tensor([1, 2, 3], dtype="int16")
b = Tensor([0.5, 1.5, 2.5], dtype="float32")
assert a.nbytes == 6 and b.nbytes == 12
assert (a + b).dtype == "float32"
assert (a + b).tolist() == [1.5, 3.5, 5.5]
assert (a / 2).tolist() == [0.5, 1.0, 1.5]
assert b[::-1].strides == (-4,)
assert b.astype("int32").tolist() == [0, 1, 2]
```

`dtype` 可传表中的名称、Python 的 `int`、`float`、`complex`、`bool` 类型，以及受支持的
NumPy 标量类型或原生字节序的 `np.dtype` 实例。`a.dtype` 返回规范名称字符串。
`a.astype(dtype)` 始终创建独立副本。CUDA 支持通过 cuDNN 在设备内转换上述四种浮点类型。浮点到整数向零截断，越界、NaN 或无穷大
转整数时抛出 OverflowError。缩小浮点精度时可能发生舍入。

混合张量运算按类型提升。例如 `int16 + uint16` 得到 `int32`，
`float32 + int32` 和 `int64 + uint64` 得到 `float64`，后者可能损失整数精度。
Python 整数标量通常保留张量类型，整数张量和 Python 浮点标量运算得到
`float64`。布尔张量间的加法和乘法分别表示逻辑或和逻辑与，不支持布尔减法。

整数运算保留越界检查，不会自动回绕。整数求和和平方和的结果按有符号或
无符号 64 位检查，布尔求和返回真值个数。Metal 着色器使用 `float32` 累加浮点求和及平方和，其他浮点路径使用 `float64`。
本项目的溢出、除零和累加规则与 NumPy 部分默认行为不同。

### BFloat16

`dtype="bfloat16"` 和 `dtype="bf16"` 都使用 16 位 BF16，`.dtype` 返回
`"bfloat16"`。它有 8 位指数和 7 位显式尾数，指数范围接近 float32，精度低于
float16。实现完全使用 Zig，无需 Rust、NumPy 或专用 CPU 指令。

```python
from arvon import Tensor

a = Tensor([1.0, 1.5, -2.0], dtype="bf16")
assert a.nbytes == 6
assert a.bf16_bits().tolist() == [0x3f80, 0x3fc0, 0xc000]
assert (a * 2).tolist() == [2.0, 3.0, -4.0]
assert a.astype("float32").tolist() == a.tolist()
assert (a + a.astype("float16")).dtype == "float32"
```

从 float32 和 float64 转换时直接按最近值舍入，恰好在中点时选择尾数最低位
为偶数的结果。过大值变为带符号无穷，极小值可变为次正规数或带符号零。
数值转换将信号 NaN 静默化。BF16 算术使用 float32 计算后舍入，求和、平方和
及均值在 Metal 上使用 float32 累加，在 CPU 和 CUDA 上使用 float64 累加。与 8 位整数张量混算保留 BF16，与 float16、float32
或 16 位整数张量混算提升为 float32，与 32/64 位整数或 float64 张量混算提升为 float64。

Python 的标准缓冲区格式没有 BF16 编码，直接调用 `memoryview(a)` 会抛出
BufferError。使用 `bf16_bits()` 可获得共享内存的 uint16 视图，保留所有
原始位，包括 NaN 载荷。反向使用 `Tensor.from_bf16_bits(raw)`，可传入 uint16
的 Arvon 张量或原生字节序的 uint16 缓冲区。这两个接口只改变解释方式。
需要按数值转换时使用 `astype()`。

```python
from array import array
from arvon import Tensor

raw = array("H", [0x3f80, 0x4000])
a = Tensor.from_bf16_bits(raw)
assert a.tolist() == [1.0, 2.0]
raw[0] = 0x4040
assert a[0] == 3.0
assert not memoryview(a.bf16_bits()).readonly
```

与 NumPy 交换原始位时使用 `np.asarray(a.bf16_bits(), copy=False)`。
需要浮点数值时可先显式转换为 `a.astype("float32")`。

### 按位查看和借用原始字节

`a.view(dtype)` 共享内存，`a.astype(dtype)` 按数值转换并分配新张量。
元素宽度相同时，视图保留原有的偏移和步长，包括负步长。改变宽度要求最后一维
连续，最后一维的字节数和其他维度的步长都能被新元素宽度整除。

`Tensor.from_buffer(source, dtype=None, count=-1, offset=0)` 显式指定
`dtype` 时，按本机字节序解释 C 连续的原始字节，忽略源类型和形状。
`offset` 以字节为单位，`count` 以目标元素为单位，默认读取剩余的全部字节。
省略 `dtype` 时从源缓冲区推断类型。标准数值缓冲区继承导出者的写权限。
`bytes`、只读 `memoryview`、只读 NumPy 数组以及无法确认格式的原始缓冲区
都按只读处理。

```python
from array import array
from arvon import Tensor

raw = array("H", [0, 0x3F80, 0x4000])
a = Tensor.from_buffer(raw, dtype="bf16", offset=2, count=2)
assert a.tolist() == [1.0, 2.0]
assert a.view("uint16").tolist() == [0x3F80, 0x4000]
assert a.astype("uint16").tolist() == [1, 2]
raw[1] = 0x4040
assert a[0] == 3.0
```

### DLPack 与 PyTorch

`Tensor.from_dlpack(source)` 接受多维 CPU、CUDA 张量或只能消费一次的 DLPack
胶囊。Arvon 直接借用张量的内存，保留步长，最后一个视图销毁时释放借用。
CUDA 导入和导出支持 DLPack 流交接，直接导入旧胶囊时同步设备，Metal 暂未接入 DLPack。
支持 BF16，无需经过 NumPy 或转换为 float32。PyTorch 和 NumPy 都是可选的。

```python
import torch
from arvon import Tensor

t = torch.tensor([1, 2, 3], dtype=torch.bfloat16)
a = Tensor.from_dlpack(t[::2])
t[0] = 4
assert a.tolist() == [4.0, 3.0]
out = torch.from_dlpack(a)
assert out.dtype == torch.bfloat16
if a.writable:
    out[0] = 0
    assert a[0] == t[0].item() == 0.0
```

导入 DLPack 1.0 张量时遵守只读标记。旧版胶囊缺少写权限信息，按只读处理。
多个元素指向同一地址的零步长张量也按只读处理。

可写且步长非负的张量默认共享内存，`copy=True` 强制创建独立副本。
只读张量和负步长视图默认导出副本。显式指定 `copy=False` 时，消费者必须
支持相应的步长和权限。只读共享要求 DLPack 1.0，旧版请求抛出 `BufferError`。
PyTorch 2.10 不强制执行只读标记，向 PyTorch 导出只读或反向视图时请保留默认复制行为。

### 半精度和复数

```python
from arvon import Tensor

h = Tensor([1.5, 2.0], dtype="float16")
assert h.nbytes == 4
assert (h + 1j).dtype == "complex64"

z = Tensor([1+2j, 3-4j], dtype="complex64")
assert z.real.tolist() == [1.0, 3.0]
assert z.imag.tolist() == [2.0, -4.0]
assert z.conj().tolist() == [1-2j, 3+4j]
assert z.sum_squares().item() == -10-20j
assert (z * z.conj()).real.tolist() == [5.0, 25.0]
```

`float16` 每个元素占 2 字节，四则运算使用 `float32` 计算后舍入到半精度。
`complex64` 的实部和虚部各为 `float32`，`complex128` 的两个分量各为 `float64`。
复数张量的 `.real`、`.imag` 是共享存储的视图，可分别修改实部和虚部。实数张量的 `.imag` 是只读的零张量。`.conj()` 和 `.conjugate()`
返回独立张量。将复数张量用 `astype` 转为实数会丢弃虚部并发出 RuntimeWarning。
若只需要实部，可直接使用 `.real`。

复数求和、平方和与均值使用 `complex128` 累加。`sum_squares()` 计算各元素
自身平方之和。计算模长平方之和可用 `(z * z.conj()).real.sum()`。
`min()` 和 `max()` 先比较实部，实部相同时比较虚部。支持 NumPy 零拷贝导入
及导出，半精度和两种复数的缓冲区格式依次为 `e`、`Zf` 和 `Zd`。

## 存储与张量视图

`Storage` 管理自有内存、借用的缓冲区或 DLPack 张量的生命周期。
每个张量持有一份 `Layout`，保存形状、元素类型、字节步长和偏移。
0 至 4 维的形状与步长直接存入对象。5 至 32 维的张量为这两组数据单独分配一块内存。
切片只创建新布局和张量对象，多次切片仍直接引用同一个根张量。

算子推导使用 `AbstractValue`，只需要形状、元素类型和弱类型标志。
执行时 `View(backend)` 借用布局和数据。`CpuView` 包含主机地址，
CUDA 和 Metal 视图使用设备缓冲区句柄。详见[算子设计](docs/op.md#31-tensorlayoutview-与-abstractvalue)。

```python
from arvon import Tensor

a = Tensor(range(10))
b = a[1::2][::-1]
assert b.tolist() == [9, 7, 5, 3, 1]
assert b.base is a
assert b.shape == (5,) and b.strides == (-16,)
assert b.offset == 72                    # 首元素在原存储中的字节偏移
assert b.nbytes == 40                    # 5 个逻辑元素各占 8 字节
assert memoryview(b).strides == (-16,)
assert b.sum().item() == 25
c = b.copy()
assert c.base is None and c.strides == (8,)
```

切片和 `view(dtype)` 的 `base` 指向根张量。通过缓冲区借用的根张量，其 `base` 指向缓冲区导出对象。自有内存和外部 DLPack 导入的根张量的 `base` 为 `None`。
`offset` 相对于底层存储的起始地址。索引 `idx` 的字节位置为
`offset + sum(i * s for i, s in zip(idx, strides))`。`itemsize` 由 `dtype` 决定。上述属性只读。

切片会保留整块底层内存。若只想长期保留一个小片段，使用 `a[start:stop].copy()`
创建独立连续张量。只要仍有视图引用借用的存储，源数据的修改就能被视图看到。

## Zig CUDA 运行时

Linux x86_64 和 aarch64 可按需安装 CUDA 12 或 13 用户态库。默认安装不包含 CUDA，NVIDIA 驱动由系统提供。

根据环境选择一个 CUDA 主版本。两组都安装对应的 CUDA Runtime、cuBLAS、cuBLASLt、cuDNN、cuTENSOR、NPP 和其他已绑定的用户态库。

| CUDA 版本 | 开发环境 | 从源码安装 |
|---|---|---|
| 12.x（12.6 起） | `uv sync --extra cuda12` | `python -m pip install '.[cuda12]'` |
| 13.x | `uv sync --extra cuda13` | `python -m pip install '.[cuda13]'` |

多版本共存时可在首次 CUDA 调用前执行 `arvon.configure_cuda_libraries(major=12)`。Python 扩展自动发现当前环境中的 CUDA wheel，按库优先使用已加载的兼容版本和 wheel，缺少的组件再从系统查找。安装后即可调用 `arvon.cuda_available()` 或创建 CUDA 张量。使用自定义目录或仅使用系统库时，请参考[加载策略](docs/cuda.md#使用-nvidia-wheel-或独立目录)。

通过 `@import("arvon").cuda` 创建流、记录事件、分配页锁定主机内存，或用 NVRTC 编译 CUDA C++ 并加载自定义内核。
Linux 下按需加载 17 个 CUDA 动态库。Python 可用 `arvon.cuda_libraries("nvrtc", "cufft")` 检查指定组件，
或用 `arvon.cuda_libraries()` 查看全部组件。
[CUDA 运行时指南](docs/cuda.md) 包含库清单、路径策略、Zig 示例与多流同步说明。
Arvon 自有 CUDA 张量支持异步提交。矩阵乘法可直接读取兼容的转置和带行间距的矩阵。
读取数值、主机传输、外部缓冲区交接和整数范围检查仍可能等待 GPU。计时前后调用
`arvon.cuda_synchronize(device=0)`，确保计入实际执行时间。异步错误可能在后续同步时报告。
`arvon.cuda_memory_stats()` 返回各设备合计的显存占用、缓存容量和复用计数。
原生显存缓存最多保留 128 个块，合计上限 128 MiB，按容量等级、设备和主上下文匹配。
参见[显存分配与异步传输](docs/cuda-memory.md)和[流、事件、图回放与性能分析](docs/cuda-control.md)。

## CPU 内存管理

扩展默认静态编译随源码提供的 mimalloc 3.7.3，用于 Arvon 自己分配的原生内存。
CPython 对象仍由 Python 管理，外部缓冲区和 DLPack 张量保留原释放方式。
自有 Tensor 的数据起始地址按 64 字节对齐，切片首元素和外部数据可以有任意偏移。

最后一个视图或导出引用释放后，Storage 缓存可复用这块内存。默认缓存最多
16 MiB，每个容量档位最多 16 块，超过 1 MiB 的单块直接交还分配器。
小块按 64 字节向上取整，超过 256 字节后每翻倍划分为四档。

```python
import arvon

arvon.empty_cache()
arvon.reset_peak_memory_stats()
before = arvon.memory_stats()["allocated_bytes"]
a = arvon.Tensor(range(1024), "float32")
v = a[:4]
del a
assert arvon.memory_stats()["allocated_bytes"] == before + 4096
del v
print(arvon.memory_stats())
arvon.empty_cache()
```

`memory_stats()` 返回进程内自有 CPU Tensor 数据的快照。根存储只计一次。
统计范围不包括外部数据、对象元数据、GEMM 工作区和显存。

| 字段 | 含义 |
|---|---|
| `allocator` | 扩展使用的原生分配器，默认 `mimalloc` |
| `allocated_bytes`、`peak_allocated_bytes` | 活跃存储的逻辑字节数及其峰值 |
| `reserved_bytes`、`peak_reserved_bytes` | 活跃块容量与缓存块容量之和及其峰值，包含档位取整 |
| `cached_bytes` | 可复用的空闲块容量 |
| `cache_hits`、`cache_misses` | 累计复用和新分配次数，零长度请求不计数 |
| `cache_limit_bytes`、`max_block_bytes` | 空闲缓存总上限与单块上限，关闭缓存时均为 0 |

`reset_peak_memory_stats()` 将两个峰值重置为当前值，保留命中和未命中次数。
`empty_cache()` 将空闲 Storage 和空闲线程池的 GEMM 缓冲区交还原生分配器，
释放空闲 CUDA 显存和句柄，保留使用中的数据。分配器可能继续保留内存，因此进程常驻内存不一定立即下降。

### 构建开关与内存基准

`-Dmimalloc=false` 切换至 libc，`-Dstorage-cache=false` 关闭 Tensor 缓存。
两者独立，均在构建时生效。通过 setuptools 构建时可分别设置环境变量
`ARVON_MIMALLOC=false` 与 `ARVON_STORAGE_CACHE=false`。

```sh
zig build bench-alloc
.venv/bin/python benchmarks/bench_memory.py --sizes 64 1024 16384 262144 1048576 --batch 8 -r 7
```

第一个基准直接比较两种分配器的 64 字节对齐分配与释放，批量持有 16 块，
不读写数据区。第二个在临时目录中构建四种 ReleaseFast 扩展，分别在独立进程中
预热并计时 `Tensor.copy()` 和释放，包含 Python 调用与数据复制。大小以字节为单位，
`--batch` 指定同时存活的副本数。两者均报告每次操作的耗时中位数和 libc 耗时
除以 mimalloc 耗时的比值，基准不会替换本地扩展。

## NumPy 零拷贝互操作

NumPy 是可选依赖。开发时运行 `uv sync --extra numpy`，从源码安装可用
`python -m pip install '.[numpy]'`。Zig 通过 Python Buffer Protocol 读写
缓冲区描述信息，编译扩展无需 NumPy 头文件。

```python
import numpy as np
import arvon
from arvon import Tensor

source = np.arange(5, dtype=np.int64)
a = Tensor.from_buffer(source)       # 借用原内存
snapshot = Tensor(source)            # 独立副本
view = np.asarray(a, copy=False)    # 导出可写 NumPy 视图
assert np.shares_memory(source, view)
assert np.shares_memory(source, np.asarray(a[::-2], copy=False))
assert view.flags.writeable
assert not np.asarray(a.readonly(), copy=False).flags.writeable

source[0] = 10
assert a[0] == view[0] == 10
assert snapshot[0] == 0
assert a.sum().item() == arvon.sum(source).item() == 20
view[1] = 42
assert source[1] == a[1] == 42
```

默认情况下，`Tensor.from_buffer(source)` 保留源形状和字节步长，支持转置、
反向切片等非连续布局。源必须提供受支持的原生字节序数值格式。指定 `dtype`、
非默认 `count` 或非零 `offset` 时按一维字节范围借用，要求 C 连续。
无法确认元素互不重叠的布局会保守地设为只读。

借用期间，张量会持有源缓冲区，删除源变量不会使视图失效。源数组仍可修改，
共享内存时请避免并发读写，不要用 `resize(refcheck=False)` 强制重新分配源内存。
对具有标准缓冲区格式的类型，`np.asarray(a, copy=False)` 同样适用于拥有独立内存的 `Tensor`。带步长的切片也可零拷贝导出给支持步长的消费者。

运行包含 NumPy 的测试可用 `uv run --extra numpy python -m unittest discover -s tests`。

## 批量求和与平方和

```python
from array import array
import arvon

values = array("q", [-3, 4])
assert arvon.sum(values).item() == 1
assert arvon.sum_squares(values).item() == 25
```

`arvon.sum`、`arvon.sum_squares` 和张量方法 `a.sum()`、`a.sum_squares()`
支持所有已列出的类型。两个模块函数都接受带步长的 `arvon.Tensor` 视图，
外部缓冲区可使用多维步长，需为原生字节序。空张量的求和与平方和为 0。

```sh
uv sync --reinstall-package arvon
uv run python benchmarks/bench_batch.py
uv run python benchmarks/bench_batch.py --sizes 8 1024 1000000 -r 3
```

前两组测试复用同一个标准库数组，分别测求和与平方和。第三组从列表开始，分别计入
`array("q", data)` 和 `arvon.Tensor(data)` 的转换时间。第四组复用已构造的
`arvon.Tensor`，比较模块函数和直接调用张量方法的耗时。如果手上只有 Python 列表，
只需求和一次，直接使用内置 `sum(data)` 通常更快。

每组先校验结果并预热，再轮换执行顺序，默认取 9 轮耗时中位数。
`ns/call` 是每次调用的纳秒数，`ns/item` 是平均每个元素的纳秒数。
`speedup` 为首行耗时除以当前行耗时，大于 1 表示比首行快。

## CPU 矩阵乘法基准

同类型的 float16、bfloat16、float32 和 float64 矩阵乘法使用纯 Zig 分块内核，
无需外部 BLAS。归约轴上的连续数据直接读取或通过 SIMD 转换，其他步长按需收集。
常规内核将右矩阵按列分块打包。每个微内核计算最多 6 行、每行两个 SIMD 向量，
在 AVX2 上对应 float32 的 6×16 或 float64 的 6×8。

- 对于两个矩阵末两轴均连续、列数为 SIMD 宽度整数倍的输入，小矩阵专用内核
  可以直接读取右矩阵。float32 的 M、K、N 上限均为 192，float64 均为 128。
  批次轴仍可广播或具有负步长。
- 在支持 AVX2 的目标上，转置后行索引方向连续的输入可在 256 位寄存器中分块转置。
  float32 使用 8×8 块，float64 使用 4×4 块，float16 和 bfloat16 先扩展为 float32。
  左矩阵按行块和归约块打包，供多个列块复用。每个工作线程为此最多额外使用
  384 KiB（float32）或 768 KiB（float64），半精度输入复用已有缓冲区。
- float16 和 bfloat16 输入按块转换成 float32，在整个归约过程中保留 float32
  累加值，写回时才舍入到原类型。每个工作线程复用一块临时内存，最多 384 KiB。
- Linux 上首次使用时从 sysfs 读取 CPU 0 的 L1 数据缓存、L2 和 L3 容量。
  根据缓存容量、向量宽度和累加类型选择分块大小，归约块最多 256 个元素，
  行块最多 384 行。常规全精度内核还按 L2 余量和每个工作线程可用的 L3 估算列块宽度。
  读不到时按 L1 为 32 KiB、L2 为 512 KiB 估算，跳过 L3 限制。

### 并行调度与共享打包

- 二元运算和矩阵乘法共用常驻线程池。第一次并行调用按需创建后台线程，空闲时
  短暂自旋后休眠，解释器退出时回收。子进程在 fork 后按需重建线程池。
  `ARVON_NUM_THREADS` 控制每次计算的并行上限，含调用线程，默认 8，最大 32。
  设为 1 可串行运行，已创建的空闲线程会保留。
- 矩阵乘法根据批次数、行数、列数、归约长度、精度和 SIMD 宽度估计工作量。
  工作量较小时在调用线程计算。批次充足时优先按完整矩阵分配任务，极小矩阵合并
  相邻批次，降低领取任务的开销。其余情况按行或列切分，优先让每个线程处理完整的
  列块，减少重复打包。每个线程先处理
  自己的任务，完成后可从其他线程领取剩余任务。每块输出由同一线程沿整个归约轴累加。
- 当多个任务复用右矩阵且打包成本较高时，先并行打包，再共享只读数据。完全广播的
  右矩阵只需打包一份。每次调用最多为共享打包申请 8 MiB，超过预算或分配失败时
  各线程单独打包。每次调用重新读取输入并打包，避免复用旧值。
- 线程池跨调用复用按 64 字节对齐的工作区，每个线程独占一段。工作区和共享打包区
  按需增长，最多分别保留 24 MiB 和 8 MiB。嵌套调用或线程池忙时使用独立临时缓冲区。
  解释器退出时释放缓存，也可在空闲时调用 `arvon.empty_cache()`。
- Linux 上按调用线程允许使用的 CPU 集合选择核心。优先使用物理性能核，再使用
  能效核和 SMT 线程。工作线程尽量使用不同的物理性能核，并避开调用线程所在的核。
  调用线程的亲和性不变。其他系统由操作系统调度。

### 矩阵乘法自动调优

默认对列数满足向量宽度要求、末两轴连续的 float32 和 float64 输入启用在线调优。
当 `B × M × K × N` 达到 262144 时，按批次数、矩阵尺寸、精度和工作线程数选择候选。
候选包括默认策略、切换行列划分、小矩阵改用打包、缩短归约块以及软件预取。
对于右矩阵行距至少 1024 字节的完整打包块，预取候选会提前读取后面第 8 行的缓存行。

首次调用用于预热，随后在实际调用中交替测量最多四种策略，每种采样三次。
每次只执行一次乘法，最多 13 次调用后按耗时中位数选定策略。每个调用线程最多
保留 31 条记录，表项冲突时重新调优。首次运行或负载波动时延迟可能变化。
设置 `ARVON_GEMM_AUTOTUNE=0` 可关闭实测，直接使用按硬件和尺寸选择的默认策略。

### CPU 指令选择

构建时按目标 CPU 选择指令集。ReleaseFast 使用 LLVM 编译时，支持 AVX-512F 的
目标使用 512 位向量，每个微内核最多计算 6×32 个 float32 或 6×16 个 float64。
支持 AVX-512 BF16 的目标还可使用 `VDPBF16PS` 和 `VCVTNEPS2BF16`。
极小数可能受硬件下溢处理影响，内核会按需回退到 float32 融合乘加或修正转换结果。

其他目标沿用可用的 SIMD 宽度。融合乘加的舍入结果可能与分开乘加略有差异。
列数不足一个向量、无合适向量宽度、混合类型及其他 dtype 会使用通用内核。
构建默认针对本机 CPU，移到指令集不同的机器时建议重新构建。

### 运行基准

`benchmarks/bench_matmul.py` 比较 Arvon、NumPy 和 PyTorch 的 CPU 矩阵乘法。
在 Linux x86_64 上可以用以下命令临时加载对照库，项目依赖保持不变。

```sh
zig build -Doptimize=ReleaseFast
PYTHONPATH=python uv run --no-project --python .venv/bin/python \
    --with numpy==2.5.5 --with torch==2.10.0+cpu \
    --index https://download.pytorch.org/whl/cpu \
    python benchmarks/bench_matmul.py
```

默认运行 float32、单线程、复用输出的测试。各库使用数值相同的连续输入，
分别预热并校验结果，计时排除输入构造和转换。每轮轮换执行顺序，报告
7 轮耗时的中位数、按 `2 × B × M × K × N` 估算的 GFLOP/s 和相对 Arvon 的加速比。

- 多线程对比建议在不同进程中分别运行 `--library arvon` 和 `--library pytorch`，
  减少多个线程池之间的竞争。还可选择 `numpy` 或默认的 `all`。
  `--warmup` 默认 13 次，使常用形状在正式计时前完成调优。
- `--layout NN|TN|NT|TT` 的两个字母分别指定左、右矩阵的布局。`N` 表示连续输入，
  `T` 表示转置视图。例如 `--layout TN` 测试左矩阵转置，逻辑形状和数值保持不变。
- `--sizes 128 128x256x64 8x64x64x64` 分别指定方阵边长、`MxKxN` 和 `BxMxKxN`。
  左矩阵为 `M×K`，右矩阵为 `K×N`，`B` 表示批大小。
- `--mode out` 复用输出，`--mode alloc` 将每次分配结果的开销计入耗时。
- `--dtype` 可选 `float16`、`bfloat16`、`float32` 或 `float64`。BF16 测试跳过
  缺少内置 BF16 类型的 NumPy，比较 Arvon 和 PyTorch。
- `--threads 4` 为 Arvon、BLAS 和 PyTorch 请求 4 个线程，`-r 5` 设置为 5 轮。

### CUDA 矩阵乘法基准

`benchmarks/bench_cuda_matmul.py` 对比 Arvon 和 PyTorch 的 CUDA 矩阵乘法。
在安装了 CUDA 版 PyTorch 的 Python 3.14 环境中运行，建议使用空闲 GPU。

```sh
zig build -Doptimize=ReleaseFast
PYTHONPATH=python python benchmarks/bench_cuda_matmul.py
PYTHONPATH=python python benchmarks/bench_cuda_matmul.py --dtype float16 --sizes 1024 2048 4096
PYTHONPATH=python python benchmarks/bench_cuda_matmul.py --precision high --layout NT --mode alloc
PYTHONPATH=python python benchmarks/bench_cuda_matmul.py --sizes 1024x4096x1024 512x4096x1024 256x4096x2048 128x8192x512
PYTHONPATH=python python benchmarks/bench_cuda_matmul.py --batch-mode shared-rhs --sizes 128x32x64x64
PYTHONPATH=python python benchmarks/bench_cuda_matmul.py --batch-mode cross --sizes 16x32x64x64
```

两边使用相同的随机输入，计时前通过 DLPack 复制到各自持有的显存并校验输出。
默认使用 GPU 0、float32、`highest` 精度和复用输出的 `out` 模式。
`--precision high` 允许 FP32 使用 TF32。`--sizes`、`--dtype`、`--layout`
和 `--mode` 与 CPU 基准含义相同。

每个形状分别预热 10 次，自动选择每轮调用次数，交替执行 7 轮。
用 `--device`、`--warmup`、`--iterations` 和 `-r` 调整这些参数。
同一默认流上的 CUDA Event 测量整轮耗时，包含提交间隙，排除准备和校验。
输出每次调用耗时的中位数（微秒）、TFLOP/s 和两边耗时之比。
`Torch/Arvon` 大于 1 表示 Arvon 更快。

## 打包与安装

setuptools 根据 `MANIFEST.in` 将 Zig 源码打入源码包，再通过 `setup.py` 调用 Zig 构建原生 wheel。

```sh
uv build
```

`dist/` 中的 wheel 带有 CPython ABI 和平台标签。在匹配的环境中用
`python -m pip install <wheel文件路径>` 安装即可，无需 Zig。
从源码安装可运行 `python -m pip install .`。

### 构建 manylinux wheel

在使用 glibc 的 Linux 上，`uv build` 会直接生成最低支持 glibc 2.35 的 wheel。
`setup.py` 为 Zig 选择基线 CPU 指令集，并通过 `bdist_wheel.plat_name`
设置平台标签。可编辑安装和直接运行 `zig build` 仍针对本机 CPU 优化。

发布前用 `auditwheel show` 检查共享库依赖，并在隔离环境中验证安装。
工具根据实际引用的符号推算兼容范围，可能显示更低的 glibc 版本。
以下以 Linux x86_64 和 CPython 3.14 为例。

```sh
wheel=./dist/arvon-0.1.0-cp314-cp314-manylinux_2_35_x86_64.whl
uvx auditwheel show "$wheel"
unzip -p "$wheel" '*.dist-info/WHEEL'
uv run --isolated --no-project --python 3.14 --with "$wheel" \
  python -I -c 'from arvon import Tensor; assert Tensor([40, 2]).sum().item() == 42'
```

发布前确认目标仓库中的项目名和上传权限。用 `uv publish --dry-run "$wheel"`
预演，再用 `uv publish "$wheel"` 只上传验证过的文件。

## 接口与实现

- `build.zig` 从 sysconfig 读取头文件路径和扩展后缀，用 translate-c 导入 Python.h。
- `src/python.zig` 封装 CPython 宏的等价实现、参数解析、返回值和异常转换。
- `src/main.zig` 注册方法并导出 C 调用约定的 `PyInit__native` 入口。
- `src/bfloat16.zig` 实现 BF16 位布局与舍入转换。
- `src/complex.zig` 定义复数内存布局和算术运算。
- `src/dtype.zig` 定义类型、格式、类型提升及数值转换规则。
- `src/buffer.zig` 负责缓冲区的获取与释放、格式和类型映射、步长处理及读写权限传递。
- `src/scalar.zig` 处理 Python 标量与 Zig 数值之间的转换。
- `src/core/resource.zig` 定义设备位置和外部资源接口，`src/core/device.zig` 管理分配与传输。
- `src/core/storage/` 管理各设备的存储，`src/storage.zig` 适配 Python 资源。
- `src/runtime/cuda.zig` 和 `src/runtime/cuda/` 提供 CUDA 运行时及驱动接口，`src/runtime/metal.zig` 封装 Metal 运行时。
- `src/kernels/cuda/handles.zig` 管理 cuBLAS、cuBLASLt、cuDNN 和 cuTENSOR 句柄，提交使用当前流。
- `src/dlpack.zig` 处理 CPU、CUDA 张量与 DLPack 胶囊之间的导入和导出。
- `src/core/shape.zig` 和 `src/core/layout.zig` 负责维度校验、广播、切片组合和字节偏移计算。
- `src/core/view.zig` 定义各后端借用的视图和 CPU 元素访问接口。
- `src/dispatch/abstract.zig` 定义原语推导使用的逻辑类型。
- `src/dimensions.zig` 解析嵌套序列、维度参数和多维索引。
- `src/tensor.zig` 管理张量对象、布局、根引用、视图权限和槽位组装。
- `src/bindings/` 分别处理构造、索引、写入、属性和设备操作等 Python 接口。
- `src/bindings/dispatch.zig` 生成 Python 方法表和数值槽，处理参数和结果对象分配。
- `src/dispatch/primitive.zig` 声明内置算子并生成稳定的 Operator 枚举。
- `src/dispatch/` 管理前后端注册表、类型提升、设备选择、执行计划和写回。
- `src/bindings/view.zig` 为 Tensor 和函数变换提供共用的视图操作。
- `src/kernels/cpu/elementwise.zig` 统一逐元素内核的并行遍历、SIMD 前缀和标量尾部。
- `python/arvon/batching.py` 实现批量映射和轴变换。
- `src/ops/` 声明内置原语并完成抽象求值。
- `src/core/iterator.zig` 合并可连续遍历的轴，为二元内核生成带步长的区间。
- `src/kernels/cpu/` 实现 CPU 数值内核、SIMD 和并行分段。
- `src/kernels/cuda/` 和 `src/kernels/metal/` 分别注册 NVIDIA 库算子和 Metal 计算着色器、MPS 矩阵乘法及设备传输。
- `src/root.zig` 汇总 Zig 公共接口与测试入口。
