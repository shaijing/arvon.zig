# Arvon 算子注册与分发设计

**实现状态**　内置 18 个原语已迁入两张注册表。编译期根据内核注册项生成覆盖表。CPU 全部覆盖，CUDA 为全部 18 个原语提供部分覆盖，Metal 部分支持矩阵乘法。第 1 节列出实现入口与边界，第 9 节列出验收条件。文中的简化 Zig 片段用于解释接口，公开 Python 示例见第 7 节和 [README](../README.md)。

**Primitive Registry 负责前端定义，Kernel Registry 负责后端实现。** 前端为每个原语定义一次语义。每个后端都要逐项实现并验证前端声明的能力。后端可以选择不同算法，但必须遵守相同的输入输出、精度、别名、写入和错误约定。

| 层次 | 注册或查询的内容 | 以 `matmul` 为例 |
|---|---|---|
| 前端定义 · Primitive Registry | 按 `Operator` 注册签名、Schema、抽象求值和变换规则 | 定义 K 维匹配、批次广播、类型提升、`out=` 语义和求导规则 |
| 调度 · Dispatcher | 解释变换，生成执行要求，确定设备，向后端请求实现 | 把推导出的 M、N、K、类型计划、布局和输出要求交给选定后端 |
| 后端实现 · Kernel Registry | 按 `(Operator, Backend)` 汇总实现，检查前端声明的覆盖情况，选择适用内核 | CPU 注册 `cpu.matmul`，CUDA 区分常驻与暂存，Metal 注册 `metal.mps`。各后端分别验证对同一份声明的支持 |

Zig 在编译期用同一份原语目录检查各后端的注册关系，生成类型明确的调用入口。运行时只在选定的后端内匹配候选。普通 CPU 调用保留直接调用路径。第 3.1 节定义张量与抽象值的边界，第 6.1 节说明如何验证后端覆盖，九项工作的优先级见[迁移顺序与验收](#9-迁移顺序与验收)。

## 1. 当前实现与迁移边界

| 实现入口 | 职责 |
|---|---|
| [primitive.zig](../src/dispatch/primitive.zig)、[primitives.zig](../src/ops/primitives.zig)、[registry.zig](../src/dispatch/registry.zig) | 声明算子，校验稳定 ID、名称、效果、别名和数字槽，生成类型化的 `definition(op)` |
| [infer.zig](../src/ops/infer.zig)、[promotion.zig](../src/dispatch/promotion.zig) | 使用无地址的抽象值做形状推导、弱类型提升、精度规划和写入模式检查 |
| [dispatcher.zig](../src/dispatch/dispatcher.zig)、[context.zig](../src/dispatch/context.zig) | `bind` 解析位置与策略，`redispatch` 逐层处理，`Call(op)` 管理布局、写回与内核调用 |
| [kernel_registry.zig](../src/dispatch/kernel_registry.zig)、[kernel_api.zig](../src/dispatch/kernel_api.zig) | 编译期检查各后端的覆盖，按优先级查询和执行，同一套候选用于 `explain` |
| [tensor.zig](../src/tensor.zig)、[core/storage.zig](../src/core/storage.zig) | Tensor 持有布局和根引用，Storage 区分 CPU、CUDA 和 Metal 资源 |
| [bindings/dispatch.zig](../src/bindings/dispatch.zig)、[autograd.zig](../src/dispatch/autograd.zig)、[autocast.zig](../src/dispatch/autocast.zig) | 绑定层生成方法与数字槽，核心层处理记录、残差、类型转换和资源清理 |
| [tracing.py](../python/arvon/tracing.py)、[linearize.py](../python/arvon/linearize.py)、[transforms/](../src/transforms/) | 显式变换支持重复 batch、基础算子的嵌套求导及 Jet，原生图执行数值规则 |
| [custom.zig](../src/dispatch/custom.zig)、[custom.py](../python/arvon/custom.py) | 解释器内动态注册、候选筛选、变换规则和句柄生命周期 |

`arvon.add(a, b)`、`a.add(b)` 和 `a + b` 共用原生实现。`arvon.sum is arvon._native.sum` 等入口身份保持不变。设备计算采用同步提交。通用高阶变换、异步任务、第三方二进制 ABI 和 JIT 均不在当前接口范围内。

## 2. 三种设计各负责什么

- **JAX** 的 [Primitive.bind 与 Trace.process_primitive](https://github.com/jax-ml/jax/blob/907b63dcc5171b2d2c88ea857a337794878d137a/jax/_src/core.py#L641-L740) 将算子调用交给当前解释器。Arvon 借用这一边界，让 eager、形状推导、求导和批量映射共享入口。
- **PyTorch** 分开管理[算子声明](https://github.com/pytorch/pytorch/blob/baee9fdf968b24ba0c29f1c3cdd4741af43af78e/aten/src/ATen/native/native_functions.yaml#L3786-L3797)和[内核实现选择](https://github.com/pytorch/pytorch/blob/baee9fdf968b24ba0c29f1c3cdd4741af43af78e/aten/src/ATen/core/dispatch/OperatorEntry.cpp#L342-L400)。Arvon 借用后端注册、候选优先级和 [redispatch](https://github.com/pytorch/pytorch/blob/baee9fdf968b24ba0c29f1c3cdd4741af43af78e/aten/src/ATen/core/dispatch/Dispatcher.h#L839-L858)，让已处理的层可以继续向下分发。
- **Zig** 的 `comptime` 负责固定算子身份、签名检查、表生成和有限的类型特化。每次调用的形状、步长、别名、CPU 可用线程数与设备可用性留给运行时。

最重要的区别是**变换有顺序和重复次数，内核有适用条件和优先级**。一个位集合无法区分两层 batch，也无法区分先映射再求导与先求导再映射。因此变换使用有序栈，后端使用静态候选表。位集合只用于快速判断哪些能力处于激活状态。

## 3. 前端定义与 Primitive Registry

前端以原语声明作为唯一语义来源。Python 模块函数、Tensor 方法和数字槽都绑定到相同的 `Operator`。声明只依赖公共类型，独立于 Python 入口和具体设备实现。即使没有加载 CUDA，前端也能推导 `matmul` 的输出形状和 dtype。

| 部分 | 字段或函数 | 约束 |
|---|---|---|
| 身份与签名 | `id`、`name`、`Inputs`、`Attrs`、`Result` | 根据操作数数量生成输入类型，推导返回一个抽象值和类型计划 |
| Python 暴露 | 模块名、方法名、数字槽、原地别名 | 一个 ID 对应多个调用入口，别名需要显式声明 |
| 语义 | `infer`、`promotion`、`effects`、`alias` | 抽象求值只读元数据。声明结果是否为视图、哪些输入允许被写入 |
| 变换 | `rule` | 选择线性化、转置、批量及 Jet 规则族，或显式标记不支持 |
| 实现约束 | 后端单独注册候选并声明覆盖范围 | 每个实现都必须遵守同一份输出与副作用约定 |

[原语目录](../src/ops/primitives.zig) 用 `op(15, "matmul", .matmul, .standard, .bilinear, .matrix_multiply)` 声明矩阵乘法。公开名称默认与枚举标签相同，可用 `.named("sum_squares")` 等声明指定名称。`Primitive.define` 补齐写入模式、别名与精度策略。`registry.definition` 用该规格生成带类型的推导入口。

```zig
const P = core.dispatch.registry.definition(.matmul);
const inputs = P.Inputs{
    .lhs = try core.AbstractValue.init(.float32, &.{ 2, 3 }),
    .rhs = try core.AbstractValue.init(.float32, &.{ 3, 4 }),
};
const out = try P.infer(inputs, .{}, .{ .precision = .bfloat16 });
std.debug.assert(out.result.dtype == .bfloat16);
std.debug.assert(out.types.accumulator == .float32);
```

一元和归约原语的 `Inputs` 只有 `input` 字段，其他原语使用 `lhs` 与 `rhs`。只有归约的 `Attrs` 持有轴掩码和 `keep`。`promotion.resolve` 和形状推导读取同一组输入，统一返回 `Result{ result, types }`。

### 3.1 Tensor、Layout、View 与 AbstractValue

张量在 [Header](../src/tensor.zig) 内保存一份 `Layout`。推导时，`layout.abstractify()` 提取形状和元素类型。执行时，`View(backend)` 把这份布局的只读指针与对应设备上的数据绑定。两条路径都能处理没有独立存储的切片。

```zig
const values = [_]f32{ 1, 2, 3, 4, 5, 6 };
const layout = try core.Layout.init(.float32, &.{ 2, 3 }, null);
const aval = layout.abstractify();
const host = core.CpuView{
    .layout = &layout,
    .data = std.mem.sliceAsBytes(&values).ptr,
};
std.debug.assert(aval.shape.rank == 2 and host.read(f32, 4) == 5);
```

| 类型 | 职责与约束 |
|---|---|
| [`Shape`](../src/core/shape.zig) | 保存秩和有效维度。最多 32 维，检查负维度、广播和容量溢出。区分标量 `()` 和空张量 `(0, n)` |
| [`AbstractValue`](../src/dispatch/abstract.zig) | 原语推导使用 `shape`、`dtype`、`weak_type`。弱类型用于区分 Python 标量和零维张量。抽象值不持有张量数据地址、步长或写权限 |
| [`Layout`](../src/core/layout.zig) | 保存 `shape`、`dtype`、有符号字节步长和字节偏移 `offset`，通过 `dims()`、`steps()` 读取有效维度和步长。切片、轴变换、广播、零拷贝变形和 dtype 重解释都可独立于存储计算 |
| [`View(backend)`](../src/core/view.zig) | 同步执行期间借用 `*const Layout`、数据和有效写权限。`CpuView` 是 `View(.cpu)` 的别名。复制视图不会延长布局或存储的寿命 |
| [`Storage`](../src/core/storage.zig) | 按设备负责资源保活、释放和存储写权限上限。同一块内存可由不同 dtype 的布局解释 |
| [`Tensor`](../src/tensor.zig) | 持有 Storage 或根对象引用，保存本对象的布局、写权限上限、当前标记及可选梯度节点 |
| `Tracer` | 表示某层变换中的值，携带层级与该层数据，并能给出 aval。例如 batch 保存下一层的值和映射轴，JVP 保存原值与切向量。普通 Tensor 无需预留这些字段 |

这里沿用 [PyTorch TensorImpl 的存储与步长分工](https://github.com/pytorch/pytorch/blob/baee9fdf968b24ba0c29f1c3cdd4741af43af78e/c10/core/TensorImpl.h#L3016-L3053)，抽象求值参考 JAX 的 [ShapedArray](https://github.com/jax-ml/jax/blob/907b63dcc5171b2d2c88ea857a337794878d137a/jax/_src/core.py#L2434-L2450) 和 [BatchTracer](https://github.com/jax-ml/jax/blob/907b63dcc5171b2d2c88ea857a337794878d137a/jax/_src/interpreters/batching.py#L131-L164)。Arvon 首版只覆盖具体形状的稠密步长张量。以后需要符号维度时为推导层增加维度表达式，执行层继续使用已解析的整数尺寸。

#### 小维度内联与元数据寿命

`Shape.inline_rank` 为 4。0 至 4 维的形状和步长内联，按值复制即可独立使用。5 至 32 维的 `Shape.init`、`AbstractValue.init` 借用输入维度，调用者须保证其寿命。需要独立副本时使用 `Shape.initCopy`。高维 `Layout` 将维度和步长写入调用者提供的 `Layout.Spill`，两个同时使用的布局需各有一块缓冲区。

```zig
var axes: core.Layout.Spill = undefined;
var reversed_axes: core.Layout.Spill = undefined;
const x = try core.Layout.init(.float32, &.{ 1, 2, 1, 3, 4 }, &axes);
const y = x.sliceAxis(4, 3, 4, -1, &reversed_axes);
std.debug.assert(x.steps()[4] == 4 and y.steps()[4] == -4);
```

- `Layout.init` 的最后一个参数是可选的后备空间。结果确定在 4 维以内时可传 `null`。秩由输入决定时应提供空间，特别要考虑 `unsqueeze` 和广播造成的升维。`dense` 等无错误返回的内部构造函数要求调用前已验证容量和秩。
- 高维推导的 `Policy.spill` 接受 `*Shape.Axes`。纯 Meta 请求使用调用栈保存输入和结果。`Call(op)` 在任一输入超过 4 维时一次性分配该算子所需的元数据，并在 `deinit` 释放。
- 绑定层创建高维 Tensor 或视图时，将临时布局复制到该对象持有的 `Layout.Spill`。这只复制元数据。`memoryview` 持有导出对象，导出的形状与步长在释放前保持有效。

以下例子展示共享存储与逻辑形状的关系。

```python
import arvon as z

x = z.Tensor([[1, 2, 3], [4, 5, 6]], "float32")
v = x[:, ::-1]
c = v.copy()
assert x.shape == v.shape == c.shape == (2, 3)
assert x.dtype == v.dtype == c.dtype == "float32"
assert v.base is x and c.base is None
assert (v.strides, v.offset) == ((12, -4), 8)
assert (c.strides, c.offset) == ((12, 4), 0)
assert z.batch(lambda row: row.sum())(x).shape == (2,)
```

- 三者具有相同 aval。`x.view(6)` 和 `c.view(6)` 可以共享各自的存储。`v.view(6)` 必须报步长不兼容，`v.reshape(6)` 可以复制。仅用 aval 能验证元素数，并推导成功时的输出形状。要求零拷贝的操作还需布局检查，追踪时保留这项约束。
- `batch` 内部的 `row` 对应形状为 `(2, 3)` 的底层数据，函数体看到的 aval 形状为 `(3,)`。逐行求和得到标量，退出映射后恢复批次轴。变换层必须从当前 tracer 读取 aval，直接读取底层 Tensor 的 shape 会误消除映射轴。

**生命周期与寻址**　`Layout` 使用有符号字节步长。非空视图地址为 `origin + offset + Σ(index[i] * strides[i])`。导入负步长缓冲区时，原点取可达范围的最低地址。检查地址运算溢出，空张量跳过解引用。[外部存储](../src/core/storage.zig)可能只保证指定元素可访问，不能把逻辑字节数当成连续分配容量。导出的 Python buffer 始终引用被保活对象内的稳定元数据，内核通过指针借用布局。异步任务需要另外保活布局和存储，直到设备完成读取。

**存储共享与梯度**　Python 视图通过根对象保活，反向图保存直接父节点和逻辑索引映射。比如 `x[:1].expand(4, 3)` 的步长为 `(0, 4)`，禁止重叠写入，反向传播需要沿广播轴累加四行贡献。`detach()` 共享内存并断开求导关系。保留 [reindex 和必要的数值快照](../src/dispatch/autograd.zig)，未来即使给共享 Storage 增加写入版本号，也无法靠它检测所有外部写入。

#### 按设备拆分 Storage

参考本地 Candle 的 [Storage](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-core/src/storage.rs#L12-L16) 和 [DeviceLocation、Device](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-core/src/device.rs#L4-L20)。第一层按资源的访问方式分派，第二层在各实现内部处理自有分配和外部借用。比如 NumPy 零拷贝对应 CPU 外部存储，从 CUDA DLPack 导入的同设备数据对应 CUDA 外部存储。

```zig
pub const Storage = union(enum) {
    cpu: CpuStorage,
    cuda: CudaStorage,
    metal: MetalStorage,
};
```

| 实现 | 保活的资源 | 内核借用的视图 |
|---|---|---|
| `CpuStorage` | 64 字节对齐的自有内存，或外部地址原点和释放回调。自有块可进入现有 CPU 缓存池 | `View(.cpu)`，含主机可访问的地址 |
| `CudaStorage` | CUDA 设备引用、设备内存句柄及相应的释放策略 | `View(.cuda)`，包含设备缓冲区及布局指针 |
| `MetalStorage` | Metal 设备引用、buffer 对象及其存储模式 | `View(.metal)`，以 Metal 对象和字节偏移绑定 |

各后端共用 `Layout`，每次寻址只应用一次 `layout.offset`。切片、转置、`expand` 和可行的 dtype 重解释只生成新布局，继续共享原 Storage。构造设备视图时先检查设备类型、可达字节范围和写权限。Zig 在编译期限制主机解引用方法只能用于 `View(.cpu)`。

**与 Candle 的取舍**　Candle 的 [CpuStorage](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-core/src/cpu_backend/mod.rs#L23-L40) 按元素类型保存向量，[BackendStorage](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-core/src/backend.rs#L6-L33) 还定义了算子接口。Arvon 将 dtype 留在 `Layout`，让同一块内存支持 `view(dtype)` 和 BF16 位重解释。Storage 只提供设备查询、受控借用和释放等资源操作。分配和传输由设备实现负责，`add`、`matmul` 等计算统一在第 6.1 节的 Kernel Registry 注册。

**生命周期**　视图持有根对象，根对象负责释放底层资源。[Python 资源适配器](../src/storage.zig) 管理 Buffer 和 DLPack 生产方的释放回调。只有主机视图可以导出 Python buffer。[DLPack](../src/dlpack.zig) 支持 CPU 和 CUDA，CUDA 交接时同步设备，拒绝不合法的流标识。Metal 暂未接入 DLPack。

**常驻计算**　`Tensor(..., device="cuda:0")` 和 `t.to("metal:0")` 等入口按设备分配存储。同设备矩阵乘法复用常驻输入，输出留在原设备。跨设备传输需要明确请求。CPU 侧可复用原有 Storage 缓存，GPU 资源按各自的设备接口释放。

### 3.2 编译期注册

在 `src/ops/primitives.zig` 的 `declarations` 表中，每行声明一个内置原语。新增原语时在表尾追加连续 ID，保留已有 ID。`dispatch/primitive.zig` 用 `@Enum` 生成穷举的 `Operator`（底层类型为 `u16`）。`dispatch/registry.zig` 按 ID 生成两张表。运行时的 `entries` 保存原语描述，编译期的 `definitions` 保存 `inference.Definition` 生成的类型，提供 `Inputs`、`Attrs` 和 `infer`。

```zig
pub fn definition(comptime op: Operator) type {
    return definitions[@backingInt(op)];
}
```

构建时对完整注册表运行以下校验，失败时报告算子名、冲突规则或后端名称。

1. 每个 ID 恰好有一个定义。公开名称和数字槽无意外冲突，别名指向已有 ID。
2. `infer`、规则和内核入口类型与 `Inputs/Attrs/Result` 匹配。声明支持的能力必须有实现。
3. 对每个启用的后端，逐项检查前端声明的可执行原语能否在该后端完成。按第 6.1 节分别报告缺失实现和部分支持。纯元数据操作与只构造视图的路径由前端显式标记。
4. 同一算子和后端组内，候选名称和优先级分别唯一。多个实现可同时适用，用测试覆盖候选切换的边界。
5. 内置回退只能前进到同组的末位候选。运行时扩展在调用上下文中检测推导及内核回调的直接、间接递归。

建议让 `inline for` 只展开有限的原语和后端组合。dtype 特化放在内核内部，避免为每种秩、布局、变换顺序和线程数生成机器码。普通 Python 入口持有编译期 ID，动态查名只用于反射、调试和未来的扩展接口。

### 3.3 Schema 驱动的类型提升

[promotion.resolve](../src/dispatch/promotion.zig) 根据 Schema、输入 aval 和精度策略生成 `TypePlan`。Meta、真实执行、求导和 `out=` 校验共享同一份类型规则。绑定层在完成推导后，才将弱标量按计划物化。

| 决策 | 规则 |
|---|---|
| 输入 | 保留每个操作数的位置和 `weak_type`。先按 Schema 的 autocast 策略确定有效输入类型，再按提升规则确定需要的转换。标量在真正执行时才按目标类型检查数值范围并转换 |
| 计算与累加 | 区分输入转换、运算精度和累加精度。例如允许半精度矩阵乘法以 float32 累加。内核须满足声明的精度约束 |
| 结果 | `standard` 处理常规提升，`floating` 处理整数真除法，`magnitude` 将复数绝对值映射到实数。`reduction` 按操作区分整数求和、均值及极值。特殊限制由 Schema 引用的校验函数处理 |
| 写回 | 先确定数学结果的 dtype，再检查目标。沿用 `out=` 的精确匹配、原地转换限制和溢出检查。无轴全归约返回 Python 标量时保留现有宽累加值，单独声明返回方式 |

例如 `x` 为 float32 时，`x + 1.0` 保持 float32，`x + z.Tensor(1.0, "float64")` 得到 float64。两种右操作数的形状都是 `()`。切勿在参数解析时丢掉弱类型信息，或为 Meta 路径构造占位数据指针。

### 3.4 自动生成 CPython 运算符 Slot

Schema 仅声明与 Python 头文件无关的槽位枚举。例如加法声明 `.slots = .{ .functional = .add, .inplace = true }`。绑定层用 `comptime` 遍历原语，映射到 `py.Py_nb_*`，复用 [Ops.unary 和 Ops.binary](../src/bindings/dispatch.zig) 生成符合签名的回调。将结果与构造、GC、索引、Buffer 等手写槽位拼接，共用一个结束项。

- 编译时检查重复槽位、回调元数、原地能力。显式声明数字槽，避免给所有支持原地方法的原语生成运算符。
- 保留 CPython 传入的左右操作数次序，尤其是 `2 - x` 和 `2 / x`。遇到不支持的操作数类型，二元槽返回 `NotImplemented` 以允许反向运算。已支持类型的形状、数值错误照常上报。原地成功返回原对象。
- `src/python.zig` 保持通用。Slot 枚举到 CPython 常量的映射、Tensor 检查和原语调用都放在 `src/bindings/`。

## 4. 一次调用如何执行

```mermaid
flowchart TD
    A[模块函数 / Tensor 方法 / 数字槽] --> B[规范化参数和调用模式]
    B --> C{有活动的 Python 变换吗}
    C -->|有| D[当前层应用规则]
    D -->|交给父层| C
    C -->|无| E{只请求元数据吗}
    E -->|是| F[按 Schema 推导形状和 dtype 并返回]
    E -->|否| G[bind 解析设备与执行后端]
    G --> H[处理精度和求导策略，复用推导结果]
    H --> I[prepare 计算布局，检查输出与别名]
    I --> J[在选定后端内匹配候选]
    J -->|explain| M[返回候选和写回方案]
    J -->|执行| K[转换输入、准备输出和工作区]
    K --> L[执行成功后记录梯度节点或提交写回]
```

### 4.1 一次调用的计划与资源

`bind` 返回一个 `Call(op)`。编译期根据原语类别保留所需字段。归约保存轴属性，二元和写入算子保存广播布局，矩阵乘法保存精度转换缓冲区和批次计划。调用完成或出错时，所有者执行一次 `deinit()`。

| 阶段 | 输入 | 输出 | 生命周期 |
|---|---|---|---|
| `infer` | `AbstractValue`、属性和精度策略 | `TypePlan` 和输出 aval | 与实际地址、步长及数据值无关 |
| `prepare` 与候选选择 | 推导结果、输入布局、写入模式、上下文 | 广播或转换后的布局、内核选择、临时输出需求和工作区大小 | 单次调用 |
| `materialize` 与 `execute` | 已选定的计划、输入输出和工作区 | 必要的输入转换和数值结果 | 同步计算与梯度记录完成后释放临时资源 |

`backend="meta"` 保留兼容入口，内部作为推导请求处理。Meta 不分配结果 Storage、不加载 CUDA、不触发调优、不读取 Tensor 数据。抽象求值可发现维度不匹配，无法发现取决于实际数值的除零。

[Shape](../src/core/shape.zig) 检查形状，`Call.hostOutput` 与 `Call.deviceOutput` 检查目标和别名。以 matmul 为例，`infer` 检查 K、向量升维和批次广播，`prepare` 再读取矩阵步长、生成批次迭代参数。矩阵批次的步长与原始输入的逻辑形状各自独立。

`Call` 借用未变化的输入布局，并保存广播或类型转换产生的布局。`left()` 和 `right()` 在调用时取得派生布局的地址。可以在创建查询前转移 `Call` 的所有权。`Query` 及执行视图存续期间，调用对象与输入布局的地址必须保持稳定。

### 4.2 写入、别名与异常

- `functional` 默认产生新存储。Schema 区分 `fresh`、`must_alias(input)` 和 `may_alias(input)`。例如 `view` 必须共享，`reshape` 允许复制。执行计划确定实际共享关系，求导规则单独记录逻辑索引映射。
- `out` 和 `inplace` 是调用模式。先检查支持能力、形状、dtype、可写性和内部重叠，再决定是否需要中间结果。
- 有效写权限受限于 Storage、创建视图时继承的权限上限及对象当前写入标记。不同 Storage 也可能分别借用同一外部缓冲区。对相同地址空间中的实际可达范围保守检查重叠。
- 逐元素计算只在内核允许且输入输出布局相同时直接覆盖。错位切片、矩阵乘法有效输入与输出重叠、非连续输出以及可能失败的窄化转换按需暂存。若自动精度转换已为两个输入安排独立缓冲区，原输入和输出共享内存也能安全计算。
- `OutputMode` 分为 `allocate`、`direct`、`temporary`。常驻 CUDA 与 Metal 矩阵乘法共用同一套检查。连续、按元素对齐、类型匹配且与输入无重叠的目标可直接写入。其余合法目标在临时设备存储上计算，成功后由 `Device.copy` 写回一次。直接写入的内核若在提交后发生设备错误，目标可能已被部分修改。
- 涉及可失败转换时，先完成校验和转换再提交，不能在失败后只更新一部分用户输出。已经开始写入的内核失败后禁止盲目重试。
- 第一阶段保留当前求导期间禁止原地写入及 `out=` 的约束。未来若引入 functionalization，需要先定义视图别名、写入顺序和版本检查。

## 5. 函数变换与重新分发

[Python 变换栈](../python/arvon/tracing.py) 使用 `ContextVar` 管理每个显式变换的 level。最内层 tracer 应用规则后把新调用交给父层。只剩普通张量时，将位置、精度和梯度句柄传入 Zig。线程池接收已选定的内核和不可变执行参数，工作线程不读取 Python 上下文。

| 上下文信息 | 表示方式 | 用途 |
|---|---|---|
| 变换顺序 | `TraceFrame[]`，每层有独立 level 与父层 | 区分嵌套 batch、JVP、Jet 和记录求导图的作用域 |
| 快速检查 | `DispatchKeySet` | 记录尚未处理的 Autocast 和 Autograd 策略 |
| 精度与执行 | autocast 策略、后端请求、线程上限 | 推导前确定有效输入精度，执行时遵守设备策略 |
| 资源 | allocator、临时工作区、诊断钩子 | 统一资源管理，诊断默认关闭 |

### 5.1 DispatchKeySet 与优先级

`DispatchKeySet` 是 `std.EnumSet(context.Key)`。只有精度策略或梯度记录激活时才构造原生游标，显式变换的层级与重复次数由 Python 的 `ContextVar` 保存。`placement.resolve` 独立检查设备冲突，执行时由已确定的后端选择内核。

| 优先次序 | 处理层 | 下一步 |
|---|---|---|
| 1 | 显式变换栈 | 先处理最内层活动 frame。具体次序和重复次数由用户嵌套决定 |
| 2 | Autocast | 根据 Schema 和上下文确定有效精度策略，传给统一的 `infer`。只请求 Meta 时在推导完成后返回 |
| 3 | Autograd | 普通 eager 求导检查写入限制和残差需求，包住下层调用。成功后挂接节点 |
| 4 | 设备后端 | 解析出唯一执行后端，再由 Kernel Registry 在该后端内部选择候选 |

`out`、`inplace` 属于调用模式，`meta` 属于求值请求。AVX2、AVX512、连续布局等属于内核匹配条件。它们均无需占用变换层的 key。仅有 CPU 后端且无活动层时直接进入共享的推导和执行路径。

### 5.2 Redispatch 机制

`bind` 在没有活动策略时直接推导。否则 `redispatch` 按值接收 `context.Cursor`，依次消费 `autocast`、`autograd`。精度策略产生的推导结果会直接复用。分支各自持有剩余策略，出错时无需恢复全局状态。

- **按层递交**　处理一个 batch frame 后只移动一层。遇到 `batch(batch(f))` 时，下一层 batch 仍然有效。单个 batch 位无法表达这个差异。
- **按策略递交**　Autocast 传递精度策略并排除本次已处理的 Autocast。Autograd 排除本次记录层，调用下层一次。已经通过的层不能从输入或全局上下文重新激活。
- **规则生成新原语**　JVP 将 matmul 展开为乘法和加法时，新原语从同一父层进入，各自按所选 Schema 解析类型、参数和设备。内核分解在已处理的策略之下执行，防止重复转换或重复记录梯度。

### 5.3 将 Autograd 和 Autocast 移出 Python 绑定

[绑定层](../src/bindings/dispatch.zig) 和核心模块按下表分工。Python 上下文仍可以提供作用域，核心分发器只接受 Zig 值。

| 模块 | 职责 |
|---|---|
| Python 绑定 | 解析参数、读取当前上下文、借用输入和保活 Python 对象，向核心传入视图及可选节点句柄。按分配请求建立结果对象，接收返回的梯度节点，处理装箱与异常 |
| Autocast | 决定哪些输入符合策略。首版只对两个 float32 输入的 matmul 开启低精度转换。`prepare` 根据 `TypePlan` 推导转换后的布局，`materialize` 在候选选定后执行转换。Meta 和 `explain` 都无需分配转换缓冲区 |
| Autograd | 管理父节点引用、写入禁令、所需残差与图记录。保存有效输入和原始输入类型之间的转换关系，反向传播将梯度返回原始输入类型。失败时释放临时资源 |
| 内核 | 读取已验证视图和精度约束，执行数值计算。无须访问 Python 对象或求导图 |

普通 `requires_grad` 用现有反向图记录一次。显式 `vjp` 负责自己的私有叶节点与图生命周期，避免隐式求导重复记录。在 `autocast("bf16")` 内，两个 float32 输入做 matmul 时，Meta 和 eager 都应得到 bfloat16，原始叶节点的梯度仍为 float32。退出嵌套作用域或发生异常时恢复原有精度策略。

### 5.4 五类变换共用哪些规则

| 变换 | 原语规则 | 核心约束 |
|---|---|---|
| JVP | 局部线性化向前应用 | 未参与求导的输入使用零切向量，可延迟物化 |
| VJP | 保存线性化所需残差，反向应用局部转置 | 汇总所有下游贡献，反广播到输入形状，不写入用户 `.grad` |
| trans | 对线性函数应用转置 | 区分活动输入和常量，拒绝非线性依赖和非零截距 |
| batch | 轴映射、提升、广播和重排 | 归约不能误消除映射轴，向量点积须先提升维度 |
| Jet | 正阶幂级数系数递推 | 一阶与 JVP 一致，双线性算子使用卷积，边界处统一阶乘缩放 |

以 `C = A @ B` 为例，以下公式针对实数矩阵。向量先按 matmul 语义补齐矩阵轴，计算后恢复原秩。

- JVP 为 `dC = dA @ B + A @ dB`。
- VJP 接收 `G`，分别计算 `G @ Bᵀ` 和 `Aᵀ @ G`，随后沿广播轴求和并恢复对应输入形状。这里的转置只交换最后两个轴。
- 固定 `B` 时，`A ↦ A @ B` 是线性映射，其转置返回 `G @ Bᵀ` 并撤销广播。若两个输入都活动，完整乘法是双线性运算，应先在给定点线性化。
- Batch 将映射轴与矩阵内部批次轴分开处理。对于形状为 `[B,K]` 的两个按行映射的输入，每个样本是向量，目标输出为 `[B]`。
- Jet 采用普通幂级数系数时，`C[k] = sum(A[i] @ B[k-i], i=0..k)`，其中第零项是原值。

原生图用 Zig 规则计算数值结果。嵌套求导和 `@arvon.traceable` 函数走可组合规则，向父层分发基础原语。`add/mul/sum/matmul` 等规则支持组合。尚未覆盖的嵌套规则会明确报错，例如在嵌套求导中使用 `exp`。具体验收用例见 [test_transform_composition.py](../tests/test_transform_composition.py)。

## 6. 后端实现与 Kernel Registry

### 6.1 独立 Kernel Registry

后端通过稳定的 `Operator` ID 实现前端原语。一个声明可以对应多个内核，后端负责用这些内核共同覆盖前端允许的调用。前端完成形状推导、类型提升和变换，Dispatcher 处理设备选择与输出写回计划。后端接收明确的执行要求，不能自行改变结果 dtype、降低要求的累加精度或放宽别名限制。

#### 如何验证后端覆盖

[kernel_registry.zig](../src/dispatch/kernel_registry.zig) 在编译期遍历前端原语和后端，用 `collect` 收集每组候选，同时生成覆盖表并计算最大候选数。`coverage(op, backend)` 按算子 ID 和后端直接查表。覆盖状态描述已注册的能力，实际调用还要通过 `probe` 检查。

- 没有候选时自动标为 `missing`。已注册的内核不能声明 `missing`。
- 只有 `partial` 候选时保留 `partial`，候选数量和优先级不影响判断。
- 至少一个候选声明 `full` 时标为 `full`。CPU 的每个原语都必须达到这一标准，否则编译失败。

| 实现路径 | 满足前端声明的条件 |
|---|---|
| 专用或通用内核 | 同一后端的候选合起来能处理声明允许的输入与调用模式。专用内核拒绝的合法输入应有其他实现接手 |
| 等价分解 | 前端允许分解，所有子原语在目标后端都能执行。分解保留类型提升、精度、写入和异常语义，并通过无环检查 |
| 纯元数据或视图 | 该路径只计算描述符或共享存储，无需数值内核。若 `reshape` 需要复制，复制路径仍须有后端支持 |
| 部分支持或缺失 | 记录尚未覆盖的算子、dtype、布局或调用模式。其他后端已有实现无法补足本后端的缺口 |

CUDA 为计算原语注册常驻和暂存两种候选，为写入原语注册常驻候选，详见[依赖与类型范围](cuda.md#张量算子)。CUDA 和 Metal 的已注册候选均为 `partial`，未注册的组合自动标为 `missing`。请求未覆盖的后端会明确报错，禁止静默改用 CPU。

**编译期检查与运行时验证**　`comptime` 能检查注册项存在、签名、优先级和覆盖声明匹配，任意 `probe` 条件能否覆盖所有合法输入还需要测试。由前端提供共用测试用例，每个后端运行同一组用例，核对抽象求值结果、数值误差、输出身份、别名和失败后的写入状态。测试单独记录缺少设备或运行库导致的跳过。

以 `matmul` 为例，以下根据当前实现和 [CUDA 测试](../tests/test_cuda.py) 列出部分验收用例。这里把同一原语按输入条件展开，便于定位缺口。

| 前端声明的行为 | CPU | CUDA |
|---|---|---|
| float32 的 `[M, 0] @ [0, N]` 返回形状为 `[M, N]` 的全零结果 | 支持 | 支持 |
| 可写的 `out` 与输入重叠时，保留原输入直到计算结束，返回原输出对象 | 通过临时输出支持 | 通过临时输出支持 |
| float32 与 float64 相乘按类型提升规则返回 float64 | 支持 | cuDNN 提升输入类型后调用 cuBLAS |

#### 按什么粒度注册

编译期按 `(Operator, Backend)` 将候选分组。运行时只遍历当前组，检查 dtype、步长、精度和可用资源。设备编号属于实际执行上下文。AVX2、AVX512、打包、分块和线程数由对应内核决定。只有当两种实现有独立的适用条件、资源需求或维护边界时，才需要各占一个注册项。

| 首版注册项 | 接入点 | 保留在实现内部的选择 |
|---|---|---|
| `(add, cpu) → Cpu(.add)` | [binary.run](../src/kernels/cpu/binary.zig) | TensorIterator、SIMD 前缀、标量尾部、混合 dtype 及可失败写入前的检查。其他二元原语用同一个工厂生成各自的条目 |
| `(sum, cpu) → Cpu(.sum)` | [reduction.run](../src/kernels/cpu/reduction.zig) | 归约迭代与累加策略。按 Schema 区分宽标量返回和 Tensor 输出 |
| `(matmul, cpu) → Cpu(.matmul)` | [matmul.run](../src/kernels/cpu/matmul.zig) | 空输出、K 为零、[GEMM](../src/kernels/cpu/gemm.zig) 与通用乘法。GEMM 继续管理小矩阵、分块、打包、线程池和自动调优 |
| `(matmul, cuda) → cuda.cublas.staged` | [CUDA matmul](../src/kernels/cuda/matmul.zig) | 接受主机输入，按需整理步长、上传、执行 cuBLAS 和回传。支持混合实浮点输入 |
| `(matmul, cuda) → cuda.cublas.resident` | [CUDA matmul](../src/kernels/cuda/matmul.zig) | 在同一设备内计算，按需整理输入和临时输出 |
| `(matmul, metal) → metal.mps` | [Metal matmul](../src/kernels/metal/matmul.zig) | 通过 MPS 执行常驻 float32 矩阵乘法 |

CPU 候选表通过 `Cpu(.add)` 等条目显式注册实现，直接读取前端生成的 `schema.kind` 选择内核。CPU 声明完整覆盖，缺少候选时编译失败。若未来拆分 GEMM 和通用矩阵乘法候选，应先从 `gemm.run` 提取适用条件与工作区需求，避免重复选择。

#### 由谁注册

- `dispatch/kernel_api.zig` 定义公共签名。`kernels/{cpu,cuda,metal}/registry.zig` 导出编译期类型列表。每个实现声明 `op`、`backend`、`coverage`、`name`、`priority`、`probe`、`run`。`KernelSpec` 是这组声明的编译期契约。
- `dispatch/kernel_registry.zig` 汇总启用的列表。`collect(catalog, op, backend)` 在编译期过滤并按优先级降序排列，返回仅编译期可用的 `[]const type`。构建时显式遍历完整目录检查签名、同组重名和重复优先级，避免 Zig 延迟分析漏掉未调用的条目。
- 各后端只注册已实现的候选，无需单独维护不支持的算子清单。未启用的后端无需链接其 SDK。
- 通用 Dispatcher 调用注册表。[MatmulPlan](../src/ops/matmul.zig) 和 [ReductionPlan](../src/ops/reduction.zig) 只负责描述计算，具体执行入口由后端提供。

```zig
// kernels/cpu/registry.zig 中的部分条目
pub const entries = .{ Cpu(.add), Cpu(.sum), Cpu(.matmul) };

// dispatch/kernel_registry.zig 组合各后端声明
const catalog = cpu.entries ++ cuda.entries ++ metal.entries;
```

[CUDA Runtime](../src/runtime/cuda.zig) 按需加载，分配、复制、DLPack 同步和矩阵乘法共用设备作用域。[cuBLAS](../src/kernels/cuda/cublas.zig) 按设备编号和主上下文 ID 独占借用句柄，最多缓存 8 个空闲句柄。每个句柄可复用专用流，同步返回前等待此流，详见[流、事件与内核启动](cuda.md)。无法确认主上下文身份时仅使用一次，执行失败的句柄也会销毁。CUDA 的[输入整理与类型转换](../src/kernels/cuda/tensor.zig)由逐元素、归约和矩阵乘法共享，CUDA 和 Metal 共用[矩阵批次规划](../src/ops/matmul.zig)。

#### 查询、选择和执行

| 接口 | 数据与职责 |
|---|---|
| `Query(op)` | 通过 `*const Layout` 读取输入输出的类型和布局，同时提供常驻标记和工作区预算。通过 `*const Detail(op)` 借用矩阵或归约计划，其他原语的 `Detail` 为 `void`。查询不接触数据地址 |
| `K.probe(query) → Decision` | 一次返回 `accept(Needs)` 或 `reject(Reason)`。拒绝原因包括 dtype、布局、存储位置、硬件能力、精度或资源不匹配。只读已知信息，无分配、设备初始化、调优和数据写入 |
| `Choice` | 仅在当前算子和后端组内有效的候选索引与资源需求。`Needs.shared_bytes` 声明本次调用所需的共享工作区。现有 GEMM 自行管理的 scratch 不再由外层重复申请 |
| `Prepared(op, memory)` | 包含 `View(memory)` 和借用的算子计划。`memory` 默认为候选后端。暂存式 cuBLAS 接收主机视图，常驻式 cuBLAS 接收 CUDA 视图 |
| `K.run(args, workspace)` | 执行一次。错误直接向上传递。跨调用不得保存其中的视图或临时区地址 |

以下为静态候选选择的最小实现。省略目录构造、诊断收集和工作区分配。`Choice` 在类型声明中引用 `op` 与 `backend`，使不同组的选择结果在 Zig 中具有不同类型，无需为每次调用保存这两个运行时字段。

```zig
fn Bucket(comptime op: Operator, comptime backend: Backend) type {
    const kernels = comptime collect(op, backend);
    return struct {
        pub const Choice = struct {
            pub const operator = op;
            pub const target = backend;
            index: usize,
            needs: Needs,
        };

        pub fn select(q: *const Query(op)) ?Choice {
            inline for (kernels, 0..) |K, i| {
                switch (K.probe(q)) {
                    .accept => |needs| return .{ .index = i, .needs = needs },
                    .reject => {},
                }
            }
            return null;
        }

        pub fn run(
            choice: Choice,
            args: anytype,
            ws: *Workspace,
        ) KernelError!void {
            inline for (kernels, 0..) |K, i| {
                if (choice.index == i) {
                    if (comptime @TypeOf(args.*) != Prepared(op, memoryOf(K)))
                        return error.DeviceMismatch;
                    return K.run(args, ws);
                }
            }
            unreachable;
        }
    };
}
```

当 `op` 已由入口静态绑定时，对运行时的后端枚举做一次 `switch`，用 `inline else => |b|` 进入 `Bucket(op, b)`。组内的 `inline for` 为每个实现生成有限的直接调用分支，单候选可省去候选间的比较。运行时插件使用第 6.4 节的独立接口。普通调用无需字符串查找、全局锁或 `anyopaque` 参数数组。

**选择示例**　假设第二阶段已把 CPU matmul 拆为优先级 100 的 `Gemm` 和优先级 10 的 `Generic`。对于同类型 float32 的 `[1024, 512] @ [512, 256]`，两个候选都能满足要求时先选 `Gemm`。若列数小于本机向量宽度，`Gemm` 拒绝，改选 `Generic`。若 `out` 与输入重叠，先按第 4.2 节规划独立输出，两个候选都看到实际写入的临时目标。计算成功后由外层写回一次。

**失败边界**　`Bucket.select` 返回空值表示本组全部拒绝。普通执行与 `explain` 共用 `kernels.select`，只有诊断请求传入 `Report` 来收集拒绝原因、命中的候选和工作区需求。预算检查使用选型时的估计值。实际预留失败时，首版直接返回资源错误。将来若允许尝试更低优先级，必须在调用 `run` 前释放已预留资源，并从下一候选继续。任何 `run` 错误都终止这次执行，避免重复写入或重复提交 GPU 工作。

### 6.2 Device 自动识别

`DeviceLocation` 表示物理位置，如 `cpu` 或 `cuda:0`。`Device` 持有可操作该设备的运行时上下文，`Backend` 表示执行实现。Tensor 的位置从 Storage 推导，避免重复保存可独立修改的设备字段。即使位置相同，也要由对应实现检查上下文兼容性和同步条件。

| 调用 | 输入存储 | 执行实现 | 输出存储 |
|---|---|---|---|
| 当前默认 `a @ b` | CPU | CPU | CPU |
| 显式请求 [CUDA 计算](cuda.md#张量算子) | CPU | CUDA，临时上传并回传 | CPU |
| `a @ b`，两者常驻同一 CUDA 设备 | CUDA | CUDA，直接借用设备内存 | 同一 CUDA 设备 |
| `a @ b`，两者常驻兼容的 Metal 设备且有可用内核 | Metal | Metal | 同一 Metal 设备 |

[placement.resolve](../src/dispatch/placement.zig) 处理位置。未指定后端时，从有存储的输入推导唯一设备，Python 弱标量随目标设备物化。检查 `out` 和显式请求的一致性。没有张量输入的创建算子使用显式设备或默认 CPU。不同设备编号、跨 CPU 和 GPU 混用需要显式传输或算子声明的传输策略。设备缓冲区使用独立的设备访问接口，避免将设备地址传给主机 `CpuView`。Meta 仅在语义需要时检查可用的位置描述。

### 6.3 Backend Fallback 与失败边界

1. 先完成参数校验和语义推导。形状错误、只读目标或非法类型转换直接报错。
2. 确定执行后端。默认按输入存储推导，跨设备操作需显式传输。CPU 张量可以显式请求暂存式 CUDA 计算。
3. 在选定后端内按优先级过滤候选。相同结果语义的候选可交给调优器选择。硬件能力、精度与确定性约束优先于速度。
4. 候选全部明确拒绝且尚未执行时，查询选定后端的 `fallback`。回退使用同一组内排在最后的候选，不能重新发起选择或改变后端。当前没有启用递归分解，全部候选拒绝即报错。
5. 显式 CUDA 请求禁止静默切换到 CPU。区分 `UnsupportedBackend`、`CudaUnavailable`、`CudaFailure`。设备故障或已产生副作用后停止执行。

复合算子可通过小原语组成。例如 `sum_squares` 的数学表达式为 `sum(x * x)`，但整数乘法的中间溢出和低精度累加可能改变结果。只有证明类型提升、舍入、空输入和异常语义一致后才允许这种分解。保留专用内核作为性能路径。

### 6.4 自定义算子注册接口

运行时接口位于 [custom.py](../python/arvon/custom.py)。内置原语保持静态 ID 与编译期数字槽。每个解释器独立创建动态注册表，普通内置调用不查询该表。

| Python 接口 | 约定 |
|---|---|
| `register_primitive("ns::name", CustomSchema(arity), infer)` | 版本 1 接受位置参数 Tensor 和关键字属性。`infer` 接收抽象值，返回一个强类型 `AbstractValue` 或含 shape 和 dtype 的字典 |
| `register_kernel(op, backend, fn, name=..., priority=..., supports=...)` | 同组名称和优先级唯一。`supports` 接收抽象输入。执行后检查设备、结果规格和存储，结果可以是新分配张量的视图，禁止复用输入存储 |
| `register_rule(op, transform, fn)` | `jvp(xs, ds)` 返回值和切向量，`transpose(g, *xs)` 返回各输入余切，`batch(xs, axes)` 返回结果和映射轴，`jet(xs, rows)` 处理归一化的 Taylor 系数。规则接收算子关键字属性 |
| `unregister(op)` | 移除名称，已有句柄失效。正在执行的调用和已构建的拉回函数继续保有引用，再次注册同名原语会获得新的 ID |

自定义原语使用函数式变换，组合函数加 `@arvon.traceable`。线性原语声明 `CustomSchema(arity, linear=True)` 后可用 `trans`。未声明的变换会报错。注册、冲突、卸载和回调中的注销见 [test_registry.py](../tests/test_registry.py)。

### 6.5 缓存与可观测性

- 静态表缓存算子与候选范围。硬件探测缓存可用能力。实测调优只缓存候选标识和分块参数。
- 推导结果如需缓存，键包含原语、输入 aval（含弱类型标记）、属性及有效精度策略。内核选择另外考虑后端、设备、布局类别、转置或广播、线程上限及硬件能力。命中后重新校验实际步长、对齐、别名和资源限制。
- 禁止把 Python 对象、输入地址、借用的 `View(backend)` 或上次打包的数据保存在跨调用计划里。可复用工作区容量，每次重新填充数据。
- 保留 `ARVON_GEMM_AUTOTUNE=0`。调优只比较语义等价的有效实现，每次调用执行一次，避免重放有副作用的算子。
- `arvon.explain("matmul", a, b, out=a)` 输出后端、有效 dtype、累加类型、输出形状、候选拒绝原因、所选内核、临时输出标志、回退标志和共享工作区需求。它不启动内核或运行调优器。

## 7. 完整示例

以下示例覆盖抽象求值、原生调用、JVP 和重叠写回。

```python
import arvon as z

a = z.Tensor([[1., 2.], [3., 4.]], "float32")
b = z.Tensor([[2., 0.], [1., 3.]], "float32")
p = z.primitives["matmul"]

assert p.abstract_eval(a, b) == {"shape": (2, 2), "dtype": "float32"}
assert (a @ b).tolist() == [[4., 6.], [10., 12.]]

_, tangent = z.jvp(lambda x: x @ b, (a,), (a,))
assert tangent.tolist() == (a @ b).tolist()

# 输出覆盖了左输入，必须在完成计算后再写回。
assert z.matmul(a, b, out=a) is a
assert a.tolist() == [[4., 6.], [10., 12.]]
```

| 调用 | 分发过程 | 必须保持的约束 |
|---|---|---|
| `p.abstract_eval(a, b)` | 解析 matmul 签名，验证 K，生成输出规格后返回 | 无需数值内核 |
| `a @ b` | 数字槽绑定静态 ID，直接进入 CPU 计划 | 该示例只有两列，具体算法由 CPU 内核选择 |
| `jvp(lambda x: x @ b, ...)` | 将 `b` 视为常量，应用左输入的线性化规则 | 无需显式构造完整 Jacobian |
| `matmul(a, b, out=a)` | 发现别名，分配独立输出，完成后写回 | 返回原对象，保留输入直到计算结束 |

对于连续的 `[1024,1024]` float32 输入，前端调用相同。注册表选择 `cpu.matmul`，它内部尝试 GEMM，后续由 [schedule.zig](../src/kernels/cpu/schedule.zig)、[cache.zig](../src/kernels/cpu/cache.zig) 和 [tune.zig](../src/kernels/cpu/tune.zig) 决定分区与分块。原语层不应再保存一份矩阵尺寸阈值。

## 8. 目录与依赖方向

以下为 Zig 源码布局。Python 显式变换和动态回调位于 `python/arvon/`。

```text
src/
  core/
    shape.zig           Shape、广播和维度校验
    layout.zig          Layout、步长、轴变换与 abstractify
    view.zig            各后端借用的 View 与主机元素访问
    resource.zig        Backend、DeviceLocation、错误和外部释放接口
    device.zig          Device、作用域和跨设备传输
    storage.zig         Storage 标签联合与通用资源操作
    storage/{cpu,cuda,metal}.zig  各设备的资源、借用与释放
  tensor.zig            Python Tensor 身份、根对象引用与视图构造
  storage.zig           CPython 外部资源与核心 Storage 的适配
  dispatch/
    primitive.zig       Operator、执行模式、原语规格、效果与别名
    registry.zig        前端 Primitive Registry 与只读描述表
    kernel_api.zig      Query、Decision、Needs 与 Prepared 的公共定义
    kernel_registry.zig 后端 Kernel Registry、覆盖检查与候选匹配
    promotion.zig       Schema 驱动的 TypePlan 与转换规则
    abstract.zig        AbstractValue、弱标量与逻辑类型比较
    dispatcher.zig      bind、redispatch、Call(op) 与输出规划
    context.zig         原生策略集合与分发游标
    placement.zig       设备一致性检查与后端解析
    autocast.zig        精度策略与输入转换请求
    autograd.zig        图拓扑、残差生命周期和梯度累积
    custom.zig          运行时扩展句柄与动态注册表
  ops/                  原语定义、抽象求值、矩阵和归约计划
  runtime/              CUDA 与 Metal 运行时接口
  transforms/           局部线性化、转置、批量和 Jet 规则
  kernels/{cpu,cuda,metal}/  各后端候选列表、实现及回退规则
  bindings/             构造、索引、写入、属性、设备、求导、分发与槽位生成
  root.zig              公共接口导出与测试入口
  python.zig            通用 CPython API 封装
python/arvon/             公开函数、高阶函数入口及上下文适配
```

公共类型位于依赖底层。Primitive Registry 独立于所有后端。各后端依赖公共接口和前端声明的 `Operator`，由 Kernel Registry 汇总实现并对照原语目录验证覆盖范围。Dispatcher 使用两张表。原语定义不导入具体内核，内核也不反向导入 Kernel Registry。需要继续分发的规则接收显式的父上下文或调用接口。

`tensor.zig` 负责 CPython 对象布局、根引用、GC 和槽位组装。由 `tensor.zig` 装配的绑定模块通过 `Api(comptime T: type)` 接收所需对象操作，避免反向导入 `tensor.zig`。核心模块直接导入所需定义，`root.zig` 只做公共导出和测试汇总。

**Zig 调用方迁移**　标量、归约和张量算子共用 `core.Operator`。`Layout.init` 等构造函数新增最后一个后备空间参数，读取维度和步长改用 `dims()` 与 `steps()`。原有 `Bound` 和 `Plan(op)` 合并为 `core.dispatch.Call(op)`。已持有布局的调用方可用 `Call(op).init` 完成绑定和准备，随后注册 `defer call.deinit()`。Python 侧的构造、运算与互操作接口保持原有用法。

`src/python.zig` 只导入 `py` 和 `std`，不持有 Primitive、Tensor、DType 或任何业务回调。CPython 槽位映射和参数解析生成器放在绑定层。Python 公开导出可以由同一份声明生成并做一致性测试，保留原生函数对象。

## 9. 迁移顺序与验收

下表保留原有迁移优先级，作为后续修改的回归标准。执行 `zig build test` 同时运行 Zig 测试和 Python 集成测试。设备用例依赖相应硬件，跳过时不能视作设备验证通过。

| 优先级 | 工作项 | 设计章节 | 验收条件 |
|---|---|---|---|
| P0 | 独立 Kernel Registry | 3.2、6.1 | 从前端原语目录生成逐后端覆盖表。重名、签名错误和 CPU 覆盖不完整触发编译错误。新增同后端内核无需修改公共分发器 |
| P0 | 统一 Schema 驱动的类型提升 | 3.1、3.3、4.1 | 无需真实 Tensor 即可推导。弱标量、零维强类型、复数绝对值、整数归约和半精度 matmul 的 Meta 与实际结果约定一致 |
| P0 | 自动生成 CPython 运算符 Slot | 3.4 | 现有全部数字槽由声明生成，模块、方法、运算符、反向和原地调用有一致的数值与异常行为，验证外部类型的反向接管 |
| P1 | DispatchKeySet 与优先级 | 5.1 | 使用显式优先级，普通 CPU 调用不遍历变换栈。重复 batch 保留两个 level，并能区分求导与映射的嵌套次序 |
| P1 | Redispatch 机制 | 5.2、5.4 | 用基础原语验证嵌套、JVP/VJP 对偶性、Jet 一阶一致性。避免当前层重入，兄弟分支相互独立，异常后恢复上下文 |
| P1 | Autograd 和 Autocast 移出 Python Binding | 5.3 | 纯 Zig 测试可验证转换、图记录与失败清理。Python 端验证混合精度梯度、私有求导图隔离及写入禁令 |
| P2 | Backend Fallback | 6.3 | 模拟所有候选拒绝、仅末位回退可用与内核执行失败。仅在执行前允许回退，显式 CUDA 请求无隐式 CPU 回退 |
| P2 | 自定义算子注册接口 | 6.4 | 注册样例算子并运行 Meta、CPU 和已声明的变换。覆盖冲突、卸载、在途引用与缓存失效，内置算子不查询动态表 |
| P2 | Device 自动识别 | 3.1、6.2 | 先以 CpuStorage 验证零拷贝、负步长和外部资源只释放一次。加入常驻设备后验证同设备连续计算无主机往返、设备冲突、同步调用期间的资源保活、标量与 `out=` 归属以及显式传输 |

### 新增算子与接入后端

1. **新增前端原语**　以未来的 `sin` 为例，注册 ID、签名、浮点提升、逐元素形状推导和批量规则，提供各后端共用的验收用例。线性化可保存或重算 `cos(x)`，转置复用同一局部斜率。Jet 需要独立递推或经过验证的分解。
2. **补齐现有后端**　原语目录增加 `sin` 后，逐个后端注册实现或验证等价分解，运行共用测试。新增 CPU 内核只完成 CPU 一列。CUDA 和 Metal 暂未实现时无需修改它们的注册表。
3. **接入新后端**　从现有 Primitive Registry 取得完整清单，给覆盖表增加一列。逐项实现、验证并报告支持范围。新增后端无需复制前端 Schema、变换规则或 Python 入口。

### 回归与性能验证

- 使用 [test_dispatch.py](../tests/test_dispatch.py) 验证标量提升、广播、负步长、零长度、别名和原生 API 一致性。用 [test_modes.py](../tests/test_modes.py) 验证 Meta、混合精度和异常恢复。补充显式设备失败与异常时输出保持不变的测试。
- 使用 [test_transforms.py](../tests/test_transforms.py) 验证 `〈Jv,w〉 = 〈v,Jᵀw〉`、线性转置、Jet 阶乘缩放、批量结果与逐样本参考。使用 [test_autograd.py](../tests/test_autograd.py) 验证共享子图、视图和重复反传。
- 对照 [bench_dispatch.py](../benchmarks/bench_dispatch.py) 分别测量标量与小张量的调用开销。用 [bench_matmul.py](../benchmarks/bench_matmul.py) 记录独立进程的单线程和多线程结果，区分首次调优与稳定运行。跟踪 ReleaseFast 扩展大小与编译时间，防止过度特化。
- 第一阶段的完成标志是移植一个新算子时只修改原语定义、实现、规则及测试，普通 eager 路径仍可静态直达现有内核。
