# Arvon 算子注册与分发设计

**实现状态**　内置 18 个原语已迁入两张注册表。编译期根据内核注册项生成覆盖表。CPU 全部覆盖，CUDA 和 Metal 均为全部 18 个原语提供部分覆盖。第 1 节列出实现入口与边界，第 9 节列出验收条件。文中的简化 Zig 片段用于解释接口，公开 Python 示例见第 7 节和 [README](../README.md)。

**Primitive Registry 负责前端定义，Kernel Registry 负责后端实现。** 前端为每个原语定义一次语义。每个后端都要逐项实现并验证前端声明的能力。后端可以选择不同算法，但必须遵守相同的输入输出、精度、别名、写入和错误约定。

| 层次 | 注册或查询的内容 | 以 `matmul` 为例 |
|---|---|---|
| 前端定义 · Primitive Registry | 按 `Operator` 注册签名、Schema、抽象求值和变换规则 | 定义 K 维匹配、批次广播、类型提升、`out=` 语义 |
| 调度 · Dispatcher | 解释变换，生成执行要求，确定设备，向后端请求实现 | 把推导出的 M、N、K、类型计划、布局和输出要求交给选定后端 |
| 后端实现 · Kernel Registry | 按 `(Operator, Backend)` 汇总实现，检查前端声明的覆盖情况，选择适用内核 | CPU 注册 `cpu.matmul`，CUDA 注册 `cuda.cublas.resident`，Metal 注册 `metal.mps`。各后端分别验证对同一份声明的支持 |

Zig 在编译期用同一份原语目录检查各后端的注册关系，生成类型明确的调用入口。每个内置算子在每个后端最多对应一个实现类型。运行时检查输入限制后，直接调用该类型的函数。第 3.1 节定义张量与抽象值的边界，第 6.1 节说明如何验证后端覆盖，回归要求见[验收与扩展](#9-验收与扩展)。

## 1. 当前实现与迁移边界

| 实现入口 | 职责 |
|---|---|
| [primitive.zig](../src/dispatch/primitive.zig)、[registry.zig](../src/dispatch/registry.zig) | 声明算子，校验稳定 ID、名称、效果、别名和数字槽，提供类型化的 `Primitive(op)` |
| [infer.zig](../src/ops/infer.zig)、[promotion.zig](../src/dispatch/promotion.zig) | 使用无地址的抽象值做形状推导、弱类型提升、精度规划和写入模式检查 |
| [dispatcher.zig](../src/dispatch/dispatcher.zig) | `infer`、`plan`、`explain` 共用类型与形状推导。`ExecutionPlan(op)` 管理布局、写回与内核调用 |
| [kernel_registry.zig](../src/dispatch/kernel_registry.zig)、[kernel_api.zig](../src/dispatch/kernel_api.zig) | 编译期检查各后端的覆盖，执行与 `explain` 共享同一个探测函数 |
| [tensor.zig](../src/tensor.zig)、[core/storage.zig](../src/core/storage.zig) | Tensor 持有布局和根引用，Storage 区分 CPU、CUDA 和 Metal 资源 |
| [bindings/dispatch.zig](../src/bindings/dispatch.zig)、[autocast.zig](../src/dispatch/autocast.zig) | 绑定层提供方法与数字槽，核心层处理类型转换和资源清理 |
| [view.zig](../src/bindings/view.zig)、[abstract.py](../python/arvon/abstract.py) | 张量和变换共用布局运算，支持索引、变形和组合式形状推导 |
| [composite.py](../python/arvon/composite.py) | 复用已有原语的算子分解，支持形状推导与批量映射 |
| [tracing.py](../python/arvon/tracing.py)、[batching.py](../python/arvon/batching.py) | 解析批处理层级，调整映射轴，支持嵌套 batch |
| [custom.py](../python/arvon/custom.py)、[bindings/custom.zig](../src/bindings/custom.zig) | Python 管理动态注册和变换规则，Zig 校验结果存储 |

`arvon.add(a, b)`、`a.add(b)` 和 `a + b` 共用原生实现。`arvon.sum is arvon._native.sum` 等入口身份保持不变。CPU 内核同步完成，CUDA 自有存储上的连续计算通常在提交后返回，详见第 6.5 节。

## 2. 三种设计各负责什么

- **JAX** 的 [Primitive.bind 与 Trace.process_primitive](https://github.com/jax-ml/jax/blob/907b63dcc5171b2d2c88ea857a337794878d137a/jax/_src/core.py#L641-L740) 将算子调用交给当前解释器。Arvon 借用这一边界，让 eager、形状推导和批量映射共享入口。
- **PyTorch** 分开管理[算子声明](https://github.com/pytorch/pytorch/blob/baee9fdf968b24ba0c29f1c3cdd4741af43af78e/aten/src/ATen/native/native_functions.yaml#L3786-L3797)和[内核实现选择](https://github.com/pytorch/pytorch/blob/baee9fdf968b24ba0c29f1c3cdd4741af43af78e/aten/src/ATen/core/dispatch/OperatorEntry.cpp#L342-L400)。Arvon 用编译期映射关联内置原语和后端实现。
- **Zig** 的 `comptime` 负责固定算子身份、签名检查、表生成和有限的类型特化。每次调用的形状、步长、别名、CPU 可用线程数与设备可用性留给运行时。

嵌套批量映射通过有序栈区分每一层的映射轴。变换处理完成后，内核只看到本次执行所需的布局与参数。

## 3. 前端定义与 Primitive Registry

前端以原语声明作为唯一语义来源。Python 模块函数、Tensor 方法和数字槽都绑定到相同的 `Operator`。声明只依赖公共类型，独立于 Python 入口和具体设备实现。即使没有加载 CUDA，前端也能推导 `matmul` 的输出形状和 dtype。

| 部分 | 字段或函数 | 约束 |
|---|---|---|
| 身份与签名 | `id`、`name`、`Inputs`、`Attrs`、`Result` | 根据操作数数量生成输入类型，推导返回一个抽象值和类型计划 |
| Python 暴露 | 模块名、方法名、数字槽、原地别名 | 一个 ID 对应多个调用入口，别名需要显式声明 |
| 语义 | `infer`、`promotion`、`effects`、`alias` | 抽象求值只读元数据。声明结果是否为视图、哪些输入允许被写入 |
| 实现约束 | 后端提供实现类型并声明覆盖范围 | 每个实现都必须遵守同一份输出与副作用约定 |

[原语目录](../src/dispatch/primitive.zig) 用 `op(15, "matmul", .matmul, .standard, .matrix_multiply)` 声明矩阵乘法。公开名称默认与枚举标签相同，可用 `.named("sum_squares")` 等声明指定名称。`Schema` 根据 `kind` 派生 `arity()`、`supports(mode)`、`effects()`、`alias()`、`autocast()` 和 `inplaceSlot()`。[Primitive(op)](../src/ops/infer.zig) 将算子、输入数量和属性类型绑定在一起。

```zig
const P = core.dispatch.Primitive(.matmul);
const inputs = P.Inputs{
    try core.AbstractValue.init(.float32, &.{ 2, 3 }),
    try core.AbstractValue.init(.float32, &.{ 3, 4 }),
};
const out = try P.infer(inputs, .{}, .{ .precision = .bfloat16 });
std.debug.assert(out.result.dtype == .bfloat16);
std.debug.assert(out.types.compute.dtype == .float32);
std.debug.assert(out.types.accumulator.?.dtype == .float32);
```

`P.Inputs` 是 `[P.arity]AbstractValue`。一元和归约原语的元数为 1，二元、矩阵乘法、写入型原语的元数为 2。内核接口的 `Inputs(op, T)` 对布局指针、操作数、缓冲区和视图沿用同样的定长数组，二元输入顺序始终是左、右。只有归约的 `Attrs` 持有轴掩码和 `keep`。`promotion.resolve` 和形状推导读取同一组输入，统一返回 `Result{ result, types }`。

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
| [`View(backend)`](../src/core/view.zig) | 内核调用期间借用 `*const Layout`、数据和有效写权限。`CpuView` 是 `View(.cpu)` 的别名。复制视图不会延长布局或存储的寿命 |
| [`Storage`](../src/core/storage.zig) | 按设备负责资源保活、释放和存储写权限上限。同一块内存可由不同 dtype 的布局解释 |
| [`Tensor`](../src/tensor.zig) | 持有 Storage 或根对象引用，保存本对象的布局、写权限上限、当前标记 |
| `Tracer` | 保存当前批处理层级和下一层的数据，提供隐藏映射轴后的逻辑形状和类型 |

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
- 高维推导的 `Policy.spill` 接受 `*Shape.Axes`。纯 Meta 请求使用调用栈保存输入和结果。`ExecutionPlan(op)` 在任一输入超过 4 维时一次性分配该算子所需的元数据，并在 `deinit` 释放。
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
- `batch` 内部的 `row` 对应形状为 `(2, 3)` 的底层数据，函数体看到的 aval 形状为 `(3,)`。逐行求和得到零维张量，退出映射后恢复批次轴。变换层必须从当前 tracer 读取 aval，直接读取底层 Tensor 的 shape 会误消除映射轴。

**生命周期与寻址**　`Layout` 使用有符号字节步长。非空视图地址为 `origin + offset + Σ(index[i] * strides[i])`。导入负步长缓冲区时，原点取可达范围的最低地址。检查地址运算溢出，空张量跳过解引用。[外部存储](../src/core/storage.zig)可能只保证指定元素可访问，不能把逻辑字节数当成连续分配容量。导出的 Python buffer 始终引用被保活对象内的稳定元数据，内核通过指针借用布局。CUDA 提交结束后可以释放主机侧的临时布局。设备内存的安全复用依赖流顺序或显式同步。

**存储共享**　Python 视图通过根对象保活。广播视图可能让多个逻辑位置指向同一地址，这些视图禁止重叠写入。需要独立写入时使用 `copy()`。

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

**生命周期**　视图持有根对象，根对象负责释放底层资源。[Python 资源适配器](../src/storage.zig) 管理 Buffer 和 DLPack 生产方的释放回调。只有主机视图可以导出 Python buffer。[DLPack](../src/dlpack.zig) 支持 CPU 和 CUDA，CUDA 交接时传递当前流并用事件建立依赖，对无流信息的胶囊同步设备，拒绝不合法的流标识。Metal 暂未接入 DLPack。

**常驻计算**　`Tensor(..., device="cuda:0")` 和 `t.to("metal:0")` 等入口按设备分配存储。同设备计算复用常驻输入，输出留在原设备。跨设备传输需要明确请求。CPU 侧可复用原有 Storage 缓存，自有 CUDA 存储和设备工作区可以进入显存缓存。

### 3.2 编译期注册

在 `src/dispatch/primitive.zig` 的 `declarations` 中，每行是一条 `Schema`。新增原语时在表尾追加连续 ID，保留已有 ID。`@Enum` 从同一张表生成底层类型为 `u16` 的穷举枚举 `Operator`。`registry.get(op)` 直接按 ID 读取声明，`registry.lookup(name)` 用于按公开名称反查。`Primitive(op)` 在编译期生成 `Inputs`、`Attrs`、`Result` 和 `infer`，不需要额外维护类型映射表。

编译和模块初始化分别完成以下工作。

1. 原语 ID 按声明顺序连续编号。公开名称和数字槽唯一，槽位参数数量、原地能力、写入效果和别名声明一致。
2. 编译期遍历所有算子和后端，检查实现的身份、覆盖等级及 `probe` 和 `run` 签名。CPU 必须声明完整覆盖。运行时的 dtype 和布局限制通过实际调用验证。
3. [Python 导出](../python/arvon/__init__.py) 遍历由 `_native._primitives()` 构造的 `primitives`，把非 mutation 原语对应的原生函数加入模块和 `__all__`。例如 `sum_squares` 指向原生函数，`fill`、`copy` 走张量写入接口。

建议让 `inline for` 只展开有限的原语和后端组合。dtype 特化放在内核内部，避免为每种秩、布局、变换顺序和线程数生成机器码。普通 Python 入口持有编译期 ID，动态查名只用于反射、调试和未来的扩展接口。

### 3.3 Schema 驱动的类型提升

[promotion.resolve](../src/dispatch/promotion.zig) 根据 Schema、输入 aval 和精度策略生成 `TypePlan(arity)`。其中 `inputs` 记录有效输入类型，`weak` 是弱标量下标或 `null`，`compute` 和 `accumulator` 描述计算及累加精度，`result` 指定结果存储类型。Meta、真实执行和 `out=` 校验共享同一份规则。

[`BroadcastPlan(N)`](../src/core/broadcast.zig) 按尾轴对齐输入。形状推导只读取维度，绑定布局时再记录前导补维数和每个输入的 32 位重复轴掩码。最低位表示第一个轴，已有的零步长也参与判断。矩阵乘法通过 `MatmulSpec` 排除核心维度后复用同一计划。
CPU 和 CUDA 共享[相邻维度合并规则](../src/core/iteration.zig)。CPU 按输出步长排列轴，CUDA 描述符按紧凑输入的逻辑顺序计算步长。只有所有输入跨轴时的地址变化都连续，才会合并维度。

[DType.promote](../src/dtype.zig) 使用编译期生成的二维类型提升表。生成时检查提升的对称性和同类型提升结果。弱标量、真除法等算子规则在提升策略中单独处理。二元调用至多有一个弱标量，绑定层按计划解包它，并在 `Operand.scalar_dtype` 保存原 Python 数值类型供推导复核。

| 决策 | 规则 |
|---|---|
| 输入 | 保留每个操作数的位置和 `weak_type`。先按 Schema 的 autocast 策略确定有效输入类型，再按提升规则确定需要的转换。实际调用和诊断按目标类型检查数值范围，纯 Meta 只读描述符 |
| 计算与累加 | `Precision` 可表示存储 dtype 或宽整数 `int128`。矩阵乘法和归约提供累加精度，逐元素运算的 `accumulator` 为 `null`。例如 float16 矩阵乘法以 float32 累加，Metal 着色器以 float32 累加浮点归约，float64 输入由共享缓冲区上的 CPU 内核以 float64 累加 |
| 结果 | `standard` 处理常规提升，`floating` 处理整数真除法，`magnitude` 将复数绝对值映射到实数。`reduction` 按操作区分整数求和、均值及极值。特殊限制由 Schema 引用的校验函数处理 |
| 写回 | 先确定数学结果的 dtype，再检查目标。沿用 `out=` 的精确匹配、原地转换限制和溢出检查。CPU 和 CUDA 的全量归约在默认模式下均按结果 dtype 写入同设备零维张量。`keepdim=True` 保留归约轴 |

全量归约结果可以继续参与计算。调用 `.item()` 才读取 Python 标量，设备结果在这一步传回主机。宽累加值写入结果时可能舍入或溢出，例如两个值为 65504 的 float16 元素求和得到 float16 的正无穷。

例如 `x` 为 float32 时，`x + 1.0` 保持 float32，`x + z.Tensor(1.0, "float64")` 得到 float64。两种右操作数的形状都是 `()`。切勿在参数解析时丢掉弱类型信息，或为 Meta 路径构造占位数据指针。

### 3.4 自动生成 CPython 运算符 Slot

Schema 仅声明与 Python 头文件无关的槽位枚举。例如加法的 `slot` 是 `.add`，`inplaceSlot()` 根据二元类别和槽位推导原地槽。绑定层用 `comptime` 遍历原语，映射到 `py.Py_nb_*`，复用 [Ops.unary 和 Ops.binary](../src/bindings/dispatch.zig) 生成符合签名的回调。将结果与构造、GC、索引、Buffer 等手写槽位拼接，共用一个结束项。

- [Python 原语元数据](../src/bindings/primitives.zig) 同时导出 `slot` 和 `arity`。[transforms.py](../python/arvon/transforms.py) 根据槽名与元数为 `Tracer` 安装一元、二元和反向运算方法。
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
    E -->|否| G[构造 Operand 数组和可选输出]
    G --> H[解析位置并推导形状与类型]
    H --> I[派生布局，检查输出与别名]
    I --> J[探测目标后端的内核]
    J -->|explain| M[复制诊断信息并释放计划]
    J -->|plan 成功| K[按需创建结果对象]
    K --> L[run 执行内核并按需写回]
```

### 4.1 一次调用的计划与资源

[核心调度器](../src/dispatch/dispatcher.zig) 提供三个入口。纯元数据请求调用 `infer`。实际执行通过 `plan` 一次完成准备和内核探测，只有探测通过才交付 `ExecutionPlan(op)`。诊断调用 `explain`，可在内核因 dtype 或布局拒绝请求时保留拒绝原因。

| 阶段 | 工作 | 生命周期 |
|---|---|---|
| `infer` | 读取 `Primitive(op).Inputs`、属性和精度策略，返回抽象输出和 `TypePlan` | 高秩结果使用调用方提供的 `Shape.Axes` |
| `plan` | 校验 `[arity]Operand` 和可选输出，解析唯一的 `DeviceLocation`，推导结果、广播与转换布局，决定 `Destination` 并探测后端 | 借用输入和指定输出。计划拥有高秩元数据，失败时自动清理 |
| `run` | 获取输出缓冲区，按需转换 CPU 输入或上传弱标量，调用内核并写回 | 转换缓冲区、上传的标量和暂存输出属于这次执行 |
| `deinit` | 销毁计划拥有的高秩元数据 | 成功取得计划后由调用者执行一次，包括后续分配或执行失败的路径 |

`Operand` 封装原始布局和缓冲区。`layout(i)` 在调用时返回第 i 个派生或原始布局，`destination.layout()` 给出内核实际写入的布局。计划可转移所有权，不能重复释放。调用者需要保活原始布局、底层存储和指定输出，直到内核提交和写回完成。`run` 只在 `.allocate` 时接受新缓冲区，`.direct` 和 `.temporary` 必须传 `null`。

例如矩阵乘法先在 `infer` 检查 K、向量升维和批次广播，随后按输入步长生成批次计划。`Query` 只在探测或提交时借用布局。`explain` 返回独立的 `Diagnostic(op)`，高秩输出复制到调用方提供的轴数组，临时计划在返回前释放。

#### 组合式形状推导

`backend="meta"` 直接调用原生推导，返回包含 `shape` 和 `dtype` 的字典。它不分配结果存储、不加载设备库，也无法发现依赖实际数值的除零错误。`Primitive.abstract_eval` 把结果封装为 [AbstractValue](../python/arvon/abstract.py)，可作为下一次推导的输入。Python 的 `AbstractValue.from_value` 接受张量、数值标量以及提供 `__arvon_aval__` 的对象，保留弱标量信息。

`eval_shape(fn, *inputs)` 用携带抽象值的 tracer 运行纯张量函数，支持原语组合、常见形状变换和由列表、元组、字典构成的嵌套返回值。函数体中的 Python 代码仍会执行，应避免副作用和依赖张量数值的分支。

#### 视图与组合算子

[ViewOp](../src/bindings/view.zig) 为真实 Tensor、`eval_shape` 和批量映射共用索引、`view`、`reshape`、`flatten`、转置、轴增删与广播等布局规则。批量映射只操作可见轴，返回时恢复隐藏的前导轴。实际执行根据布局共享存储、生成只读视图或复制。抽象推导以 Tensor 的真实步长起步，只有 `AbstractValue` 时按稠密布局起步，在连续的视图操作间传递字节步长，因此可以识别 `x.T.view(-1)` 等不兼容的变形。公开的抽象结果仍只包含形状、dtype 和弱类型标记。

[`@arvon.composite`](../python/arvon/composite.py) 将纯张量函数包装成 `Composite`，直接调用函数体，`abstract_eval` 通过 `eval_shape` 组合推导。`square(x)` 展开为 `x * x`，`mean_square(x)` 再对乘积取均值。每个原语分别执行和应用变换规则，组合函数不占用原语 ID、不注册自定义内核，也不融合计算。

### 4.2 写入、别名与异常

- `functional` 默认产生新存储。写入型原语声明 `write_lhs` 和 `must_alias`。张量视图由布局接口处理，例如 `view` 必须共享存储，`reshape` 允许复制。
- `out` 和 `inplace` 是调用模式。先检查支持能力、形状、dtype、可写性和内部重叠，再决定是否需要中间结果。
- 有效写权限受限于 Storage、创建视图时继承的权限上限及对象当前写入标记。不同 Storage 也可能分别借用同一外部缓冲区。对相同地址空间中的实际可达范围保守检查重叠。
- 逐元素计算只在内核允许且输入输出布局相同时直接覆盖。错位切片、矩阵乘法有效输入与输出重叠、非连续输出以及可能失败的窄化转换按需暂存。若自动精度转换已为两个输入安排独立缓冲区，原输入和输出共享内存也能安全计算。
- `Destination` 是标签联合。`allocate` 保存新布局，`direct` 保存可直接写入的操作数，`temporary` 同时保存最终目标和临时布局。常驻 CUDA 与 Metal 矩阵乘法共用同一套检查。连续、按元素对齐、类型匹配且与输入无重叠的目标可直接写入。其余合法目标在临时设备存储上计算，成功后由 `Device.copy` 或带类型转换的 `castInto` 写回。Metal 的整数输出和复数除法也使用临时存储，避免溢出或除零时部分覆盖目标。直接写入的内核若在提交后发生设备错误，目标可能已被部分修改。
- 涉及可失败转换时，先完成校验和转换再提交，不能在失败后只更新一部分用户输出。已经开始写入的内核失败后禁止盲目重试。

## 5. 批量映射与混合精度

### 5.1 批量映射

`batch` 和 `vmap` 使用 [tracing.py](../python/arvon/tracing.py) 中的上下文栈维护映射层级。每次调用都创建独立的帧，退出或抛出异常时恢复父层。逃逸出对应作用域的 tracer 不能继续参与计算。

[batching.py](../python/arvon/batching.py) 将映射轴移动到首位。`Schema.batchRule()` 在编译期生成原语的 `batch_rule`。逐元素规则用一个视图在映射轴之后补齐所需的单例维度。归约复用原生轴解析逻辑，`AxisMap` 将函数可见的逻辑轴转换成物理轴，并在视图操作中保护隐藏的前导轴。矩阵乘法复用 `MatmulSpec` 判断向量升维，保留映射轴作为批次维。写入型原语禁止映射。嵌套时每层只解释自己的轴，并将操作交给父层或原生算子。

[tree.py](../python/arvon/tree.py) 在 `eval_shape` 与 `batch` 之间共享字典、元组和列表的展开与还原。映射轴可以按叶子指定，也可以给一棵子树指定一个共同的轴。所有映射轴严格等长，`in_axes=None` 对应的输入和关键字参数在本层共享。给定正数 `chunk_size` 后，首块决定各输出叶子的形状、设备和类型，解释器分配最终输出并逐块写入，只保留当前块的中间结果。非映射输出指定 `out_axes=None` 时返回首块的共享值。空批次及抽象求值都执行一次完整映射。

### 5.2 混合精度

`autocast` 在 Python 上下文中保存目标精度。`plan` 通过类型推导生成输入转换计划，内核选择成功后才转换 CPU 输入。转换缓冲区随调用释放。CUDA 自动混合精度由设备端 cuDNN 转换输入，保留原始张量及布局。显式调用 `astype` 时，`dispatch.castInto` 让 CPU 复用逐元素转换内核，CUDA 复用 cuDNN 的浮点转换和显存缓存，Metal 在 float16、bfloat16、float32 之间复用逐元素着色器，其他数值转换在共享缓冲区上完成。指定 `device="metal"` 的自动混合精度在输入转换着色器中先按目标类型舍入，再将 float32 数据交给 MPS。

## 6. 后端实现与 Kernel Registry

### 6.1 编译期分发与覆盖检查

[kernel_registry.zig](../src/dispatch/kernel_registry.zig) 按算子和后端取得具体实现类型。以下映射同时驱动覆盖表、诊断和执行。

```zig
fn Kernel(comptime op: Operator, comptime backend: Backend) ?type {
    return switch (backend) {
        .cpu => cpu.Kernel(op),
        .cuda => cuda.Kernel(op),
        .metal => metal.Kernel(op),
    };
}
```

[CPU 工厂](../src/kernels/cpu/registry.zig) 读取 `frontend.get(op).kind`，为每个声明生成入口。[CUDA](../src/kernels/cuda/registry.zig) 分别接入传输、矩阵乘法和张量运算。[Metal](../src/kernels/metal/registry.zig) 接入设备传输、MPS 矩阵乘法和 Metal 计算着色器。实现内部仍可按数据类型、布局和硬件能力选择算法。

| 注册项 | 接入点 | 实现内部负责的工作 |
|---|---|---|
| `cpu.add` | [binary.run](../src/kernels/cpu/binary.zig) | SIMD 前缀、标量尾部、混合 dtype 及写入前的溢出检查 |
| `cpu.sum` | [reduction.run](../src/kernels/cpu/reduction.zig) | 按归约计划遍历切片，累加后统一写入目标张量 |
| `cpu.matmul` | [matmul.run](../src/kernels/cpu/matmul.zig) | 空输出、零 K、通用乘法与 [GEMM](../src/kernels/cpu/gemm.zig) 的分块、打包、线程和调优 |
| `cuda.cublas.resident` | [CUDA matmul](../src/kernels/cuda/matmul.zig) | 在同一设备内计算，按需整理输入 |
| `metal.mps` | [Metal matmul](../src/kernels/metal/matmul.zig) | MPS 使用 float32 计算，低精度输入和输出在设备上转换 |
| `metal.compute.*` | [Metal 张量运算](../src/kernels/metal/tensor.zig) | [着色器](../csrc/metal/tensor.metal) 直接读取带步长的视图，支持 float16、bfloat16 和 float32 的逐元素运算与多轴归约，以及同类型整数和 complex64 的基本算术 |
| `metal.shared.cpu.*` | [共享存储运算](../src/kernels/metal/shared.zig) | CPU 直接访问共享 MTLBuffer，执行 float64、complex128、整数与复数归约及矩阵乘法等运算 |
| `metal.runtime.*` | [Metal 注册表](../src/kernels/metal/registry.zig) | 填充与同类型复制复用 `Device.copy` |

#### 覆盖与诊断

`coverage(op, backend)` 按稳定 ID 和后端查表。工厂返回 `null` 时该组合标为 `missing`，实现只可声明 `partial` 或 `full`。CPU 全部为 `full`，CUDA 和 Metal 全部为 `partial`。Python 可读取 `arvon.primitives["matmul"].coverage`。覆盖声明独立于运行时是否有设备和相关动态库，CUDA 类型范围见[张量算子](cuda.md#张量算子)。

[公共接口](../src/dispatch/kernel_api.zig) 将探测和执行分开。

- `Query(op)` 借用 `[arity]*const Layout`、必需的输出布局和 `Detail(op)`。矩阵乘法和归约有专用计划，其他原语的 `Detail` 为 `void`。
- `probe(*const Query(op)) ?RejectReason` 返回 `null` 表示接受，否则报告 `dtype` 或 `layout`。`select` 和 `explain` 共用这次检查。
- `run(*const Prepared(op, backend)) KernelError!void` 接收 `[arity]View(backend)`、输出视图与计划。CPU 通过 `execute` 调用。设备通过 `executeResident` 校验各缓冲区的位置后，将它们绑定到对应的 `View(backend)` 并直接调用实现。

编译期能验证签名和覆盖声明，实际支持范围需要测试。以 [CUDA 矩阵乘法测试](../tests/test_cuda.py) 为例，CPU 和 CUDA 均应支持 float32 的 `[M, 0] @ [0, N]` 返回全零矩阵、重叠 `out` 的暂存写回，以及 float32 和 float64 相乘得到 float64。设备缺失时单独记录跳过。

#### CPU 逐元素内核

[ElementwiseKernel](../src/kernels/cpu/elementwise.zig) 按操作数数量和操作类型生成统一的并行循环。每段先处理可用的 SIMD 前缀，再处理标量尾部。可失败的二元运算可以先做整轮只读检查，确保所有工作线程完成验证后才开始写入。整数一元运算写入已有目标时由执行计划暂存。

[一元 SIMD](../src/kernels/cpu/vectorized.zig) 使用 Zig 原生向量宽度，支持 float32、float64 的取负、绝对值、平方根、指数和对数，以及检查溢出的整数取负和绝对值。[转换、复制与填充](../src/kernels/cpu/mutation.zig) 共用逐元素遍历。构造张量、`astype`、自动精度转换和写回复用类型转换逻辑。窄化写回先检查整数范围，连续复制和填充保留批量内存操作。

[TensorIterator(N)](../src/core/iterator.zig) 的编译期参数包含输出。第 0 列是可写目标，其余列是已广播到共同形状的输入。填充、一元和二元内核分别使用 1、2、3 列。连续视图合为单段，其他布局按目标步长排序、规范负步长并合并相邻轴。工作线程可从扁平索引区间开始遍历，二元 SIMD 按零步长复制标量。

#### CUDA 广播

[CUDA 张量运算](../src/kernels/cuda/tensor.zig) 的加、减、乘利用 cuDNN 第二个输入的广播能力。相邻的同类广播轴可合并到四维描述符中，广播侧只需准备未重复的数据。必要时交换输入并调整减法符号。双边广播或高秩布局优先使用 cuTENSOR，超出库支持范围时在设备上展开。

### 6.2 Device 自动识别

`DeviceLocation` 表示物理位置，如 `cpu` 或 `cuda:0`。`Backend` 是该联合类型的标签。`Device` 基于位置提供分配、复制和进入设备作用域等操作。Tensor 的位置从 Storage 推导，避免重复保存可独立修改的设备字段。即使位置相同，也要由对应实现检查上下文兼容性和同步条件。

| 调用 | 输入存储 | 执行实现 | 输出存储 |
|---|---|---|---|
| 当前默认 `a @ b` | CPU | CPU | CPU |
| `matmul(a, b, backend="cuda")` | CPU | 设备不匹配，抛出 `ValueError` | 无 |
| `a @ b`，两者常驻同一 CUDA 设备 | CUDA | CUDA，直接借用设备内存 | 同一 CUDA 设备 |
| `a @ b`，两者常驻兼容的 Metal 设备且有可用内核 | Metal | MPS 或共享缓冲区上的 CPU 内核 | 同一 Metal 设备 |

[placement.resolve](../src/dispatch/placement.zig) 解析设备。未指定后端时，从有存储的输入推导唯一设备，Python 弱标量随目标设备物化。检查 `out` 和显式请求的一致性。没有张量输入的创建算子使用显式设备或默认 CPU。不同设备编号、跨 CPU 和 GPU 混用需要显式传输。设备缓冲区使用独立的设备访问接口，避免将设备地址传给主机 `CpuView`。Meta 仅在语义需要时检查可用的位置描述。

### 6.3 失败边界

设备不一致会触发 `DeviceMismatch`，跨设备时先[显式迁移](cuda.md#显式设备迁移)。缺失实现返回 `UnsupportedBackend`，探测拒绝返回 `InvalidOperation`。运行时还可能遇到 `CudaUnavailable`、`CudaFailure` 或特定厂商库不可用。内置分发不重试其他实现，也不自动迁回 CPU。

复合算子的分解需要保持类型提升、舍入、空输入和异常语义。例如 `sum_squares` 和 `sum(x * x)` 可能在整数中间溢出和低精度舍入上不同，因此保留专用归约。

### 6.4 自定义算子注册接口

[custom.py](../python/arvon/custom.py) 在解释器内管理名称、推导函数、内核和批处理规则。内置算子不查询动态注册表。[bindings/custom.zig](../src/bindings/custom.zig) 仅检查自定义结果使用自有存储且不与输入共享或重叠。结果可以是新计算张量的视图。

```python
import arvon as z

@z.custom_op("demo::double")
def double(x):
    return x + x

@double.register_meta
def infer_double(x):
    return x

try:
    x = z.Tensor([1., 2.], "float32")
    assert double(x).tolist() == [2., 4.]
    assert z.eval_shape(double, x) == z.AbstractValue((2,), "float32")
finally:
    z.unregister(double)
```

- `custom_op` 从固定位置参数推断张量数量并注册 CPU 实现。属性使用关键字专用参数。也可调用 `register_primitive("ns::name", CustomSchema(arity), infer)`。推导函数返回强类型 `AbstractValue` 或包含形状和类型的字典。
- `register_kernel(op, backend, fn, name=..., priority=..., supports=...)` 支持同一自定义算子在单个后端注册多个 Python 实现。名称和优先级在组内唯一。按优先级从高到低调用可选的 `supports` 检查抽象输入，执行后校验设备、形状、类型和存储。
- `@op.register_batch` 或 `register_rule(op, "batch", fn)` 提供批处理规则。`fn(xs, axes, **params)` 返回结果及其映射轴。缺少规则时批量映射报错。
- `unregister(op)` 移除名称，旧对象无法继续发起调用。已开始的调用保留回调快照，允许执行期间注销。冲突和生命周期测试见 [test_registry.py](../tests/test_registry.py)。

### 6.5 异步执行、缓存与可观测性

同一主上下文内，自有 CUDA 张量的逐元素运算、归约、矩阵乘法和设备内复制通常在提交后返回。执行上下文选择设备与当前流，CUDA 计算库共享这条流，跨流访问由存储上的事件排序。主机传输、读取数值、整数范围检查、DLPack 交接和使用外部缓冲区时可能等待完成。异步错误可能在后续调用或显式同步时报告，计时前后应调用 `arvon.cuda_synchronize(device=0)`。详见[异步执行与显存缓存](cuda.md#异步执行与显存缓存)。

- [CUDA 显存缓存](../src/runtime/cuda/memory.zig) 只复用设备、主上下文和容量等级一致的块。`arvon.cuda_memory_stats()` 汇总自有张量和临时工作区的已用、缓存字节及命中信息。`arvon.empty_cache()` 释放空闲块和句柄，仍被引用的存储继续有效。

- [CUDA 句柄池](../src/kernels/cuda/handles.zig) 按库、设备编号和主上下文标识复用 cuBLAS、cuBLASLt、cuDNN 和 cuTENSOR 句柄。每次调用独占借出的句柄，外部上下文的句柄不跨作用域保存。`arvon.empty_cache()` 会清除空闲句柄，清理前借出的句柄归还时不再入池。
- CPU GEMM 可复用临时存储容量，每次重新填充数据。可用 `ARVON_GEMM_AUTOTUNE=0` 关闭调优。跨调用缓存不应持有输入地址、借用视图或 Python 对象。
- `arvon.explain("matmul", a, b, out=a)` 返回算子、后端、输出 `dtype`、计算精度 `compute_dtype`、累加精度 `accumulator`（非矩阵乘法和归约时为 `None`）、形状、内核名、拒绝原因列表、`staged` 和 `output_temporary_bytes`。最后一个字段只计算暂存输出所需字节，不包含厂商库内部临时空间。诊断不启动数值内核。

## 7. 完整示例

以下示例覆盖抽象求值、原生调用、批量映射和重叠写回。

```python
import arvon as z

a = z.Tensor([[1., 2.], [3., 4.]], "float32")
b = z.Tensor([[2., 0.], [1., 3.]], "float32")
p = z.primitives["matmul"]

assert p.arity == 2 and p.slot == "matrix_multiply"
info = z.explain("add", a, b)
assert info["compute_dtype"] == "float32" and info["accumulator"] is None
assert z.mean_square.abstract_eval(a.T, dim=0) == z.AbstractValue((2,), "float32")
assert p.abstract_eval(a, b) == z.AbstractValue((2, 2), "float32")
assert z.eval_shape(lambda x, y: (x @ y).sum(), a, b) == z.AbstractValue((), "float32")
total = (a @ b).sum()
assert total.shape == () and total.item() == 32.
assert (a @ b).tolist() == [[4., 6.], [10., 12.]]

mapped = z.vmap(lambda row: row @ b)
assert mapped(a).tolist() == (a @ b).tolist()

# 输出覆盖了左输入，必须在完成计算后再写回。
assert z.matmul(a, b, out=a) is a
assert a.tolist() == [[4., 6.], [10., 12.]]
```

| 调用 | 分发过程 | 必须保持的约束 |
|---|---|---|
| `p.abstract_eval(a, b)` | 解析 matmul 签名，验证 K，生成输出规格后返回 | 无需数值内核 |
| `a @ b` | 数字槽绑定静态 ID，直接进入 CPU 计划 | 该示例只有两列，具体算法由 CPU 内核选择 |
| `mapped(a)` | 逐行解释矩阵乘法，右输入由各行共享 | 保持输出行顺序 |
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
    iterator.zig        参数化 TensorIterator、Span 和 Cursor
    resource.zig        Backend、DeviceLocation、错误和外部释放接口
    device.zig          Device、作用域和跨设备传输
    storage.zig         Storage 标签联合与通用资源操作
    storage/{cpu,cuda,metal}.zig  各设备的资源、借用与释放
  tensor.zig            Python Tensor 身份、根对象引用与视图构造
  storage.zig           CPython 外部资源与核心 Storage 的适配
  dispatch/
    primitive.zig       Operator、执行模式、原语规格、效果与别名
    registry.zig        前端 Primitive Registry 与只读描述表
    kernel_api.zig      Query、RejectReason 与 Prepared 的公共定义
    kernel_registry.zig 后端 Kernel Registry、覆盖检查与静态分发
    promotion.zig       Schema 驱动的 TypePlan 与转换规则
    abstract.zig        AbstractValue、弱标量与逻辑类型比较
    dispatcher.zig      infer、plan、explain、ExecutionPlan(op) 与 Destination
    placement.zig       设备一致性检查与后端解析
    autocast.zig        精度策略与输入转换请求
  ops/                  Primitive(op)、抽象求值、矩阵和归约计划
  runtime/              CUDA 与 Metal 运行时接口、CUDA 显存缓存
  kernels/{cpu,cuda,metal}/  各后端实现工厂和数值内核
  bindings/             构造、索引、ViewOp、写入、属性、设备、分发与槽位生成
  root.zig              公共接口导出与测试入口
  python.zig            通用 CPython API 封装
python/arvon/             公开函数、高阶函数入口及上下文适配
```

公共类型位于依赖底层。Primitive Registry 独立于所有后端。各后端依赖公共接口和前端声明的 `Operator`，由 Kernel Registry 汇总实现并对照原语目录验证覆盖范围。Dispatcher 使用两张表。原语定义不导入具体内核，内核也不反向导入 Kernel Registry。需要继续分发的规则接收显式的父上下文或调用接口。

`tensor.zig` 负责 CPython 对象布局、根引用、GC 和槽位组装。由 `tensor.zig` 装配的绑定模块通过 `Api(comptime T: type)` 接收所需对象操作，避免反向导入 `tensor.zig`。核心模块直接导入所需定义，`root.zig` 只做公共导出和测试汇总。

**Zig 调用方**　以下示例假设 `a`、`b` 和 `out` 已经是 `core.dispatch.Operand`，输入和输出位于同一设备，且目标可写。诊断使用独立的 `core.dispatch.explain`，纯形状推导调用 `core.dispatch.infer`。

```zig
var call = try core.dispatch.plan(.add, .{ a, b }, out, .{ .mode = .out });
defer call.deinit();
try call.run(null);
```

`src/python.zig` 只导入 `py` 和 `std`，不持有 Primitive、Tensor、DType 或业务回调。CPython 槽位映射和算子参数解析放在绑定层。

## 9. 验收与扩展

`zig build test` 同时运行 Zig 测试和 Python 集成测试。设备用例依赖相应硬件，跳过时不能视作设备验证通过。

| 领域 | 验收条件 |
|---|---|
| 编译期注册 | 稳定 ID、名称和签名检查生效。CPU 完整覆盖，其他后端如实报告支持范围。模块函数保留原生对象身份 |
| 抽象求值和变换 | 验证弱标量、零维强类型、复数绝对值、归约和混合精度矩阵乘法，核对嵌套批量映射、异常恢复及组合推导 |
| 执行计划 | 覆盖连续和负步长、广播、别名、暂存输出、失败清理、零维结果及显式 `.item()` |
| 设备执行 | 校验设备冲突、标量和 `out=` 归属、显式传输、句柄归还和广播。对照 CPU 检验支持的 dtype 和数值范围 |
| 动态注册 | 验证注册冲突、注销、在途引用、变换规则和自定义结果的存储约束 |

### 新增算子与接入后端

1. **新增前端原语**　以未来的 `sin` 为例，注册 ID、签名、浮点提升、逐元素形状推导和批量规则，提供各后端共用的验收用例。
2. **补齐现有后端**　原语目录增加 `sin` 后，逐个后端注册实现或验证等价分解，运行共用测试。新增 CPU 内核只完成 CPU 一列。暂未实现的后端应在工厂中返回 `null`，尤其需要检查 CUDA 工厂的默认分支。
3. **接入新后端**　从现有 Primitive Registry 取得完整清单，给覆盖表增加一列。逐项实现、验证并报告支持范围。新增后端无需复制前端 Schema、变换规则或 Python 入口。

### 回归与性能验证

- 使用 [test_elementwise.py](../tests/test_elementwise.py) 验证跨步构造、复制、填充和转换失败时原输出不变。使用 [test_view_transforms.py](../tests/test_view_transforms.py) 验证视图、组合函数和嵌套批量映射。
- 使用 [test_dispatch.py](../tests/test_dispatch.py) 验证标量提升、广播、负步长、零长度、别名和原生 API 一致性。用 [test_modes.py](../tests/test_modes.py) 验证 Meta、混合精度和异常恢复。补充显式设备失败与异常时输出保持不变的测试。
- 使用 [test_transforms.py](../tests/test_transforms.py) 和 [test_transform_composition.py](../tests/test_transform_composition.py) 验证映射轴、逐样本结果和嵌套作用域。
- 对照 [bench_dispatch.py](../benchmarks/bench_dispatch.py) 分别测量标量与小张量的调用开销。用 [bench_matmul.py](../benchmarks/bench_matmul.py) 记录独立进程的单线程和多线程结果，区分首次调优与稳定运行。跟踪 ReleaseFast 扩展大小与编译时间，防止过度特化。
- 新增普通算子时检查原语声明、实现、规则及测试，确认 eager 路径仍直接调用后端内核。
