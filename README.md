# zigo

使用 Zig 和 Python.h 编写的 CPython 原生扩展。普通 Python 解释器会自动加载
`zigo._native`，包入口导出 `zigo.add`。

## 目录结构

```text
python/zigo/       # Python 包和公开接口
src/               # Zig 计算逻辑、CPython 适配和模块注册
tests/             # Python 集成测试
```

Zig 单元测试与对应的 Zig 源码放在一起。`uv sync` 通过 setuptools
执行可编辑安装，由 `setup.py` 调用 Zig 将扩展编译到 `python/zigo/` 下。

## 本地开发

已在 Linux x86_64、Zig 0.17.1 和 CPython 3.14.11 上验证。
源码构建需要 PATH 中有 Zig，并且所用的 Python 包含开发头文件。

```sh
uv sync
.venv/bin/python -c 'import zigo; print(zigo.add(40, 2))'
zig build test
```

修改 Zig 源码后，运行 `uv run python tests/test_zigo.py` 验证更新。
单独使用 Zig 构建时，可运行 `zig build` 直接更新 `python/zigo/` 中的扩展，
再启动新的 Python 进程。默认使用 `.venv/bin/python`，也可以用
`zig build -Dpython=/path/to/python` 指定解释器。

## 加法基准测试

```sh
uv sync --reinstall-package zigo
uv run python benchmarks/bench_add.py
```

第一条命令用 setuptools 重新构建 ReleaseFast 扩展，避免测到 `zig build test`
留下的 Debug 版本。脚本用标准库 timeit 对比直接加法、纯 Python 函数和
`zigo.add`。两种函数都提前绑定到局部变量，计时包含调用和结果转换。

每组输入先校验结果并预热，默认测 9 轮，每轮 100 万次。可用
`-r 3 -n 100000` 缩短测试。结果以纳秒/次显示，最后一列是与纯 Python
函数的中位耗时之比，越小越快。所有输入和结果均在有符号 64 位范围内，
纯 Python 函数不做额外的溢出检查。

## 批量求和与平方和

```python
from array import array
import zigo

values = array("q", [-3, 4])
assert zigo.sum_i64(values) == 1
assert zigo.sum_squares(values) == 25
```

两个函数都接收一个位置参数。输入须为一维、连续、原生字节序的有符号
64 位整数缓冲区，格式为 `q`，可传 `array("q")` 或对应的 memoryview。
Zig 借用缓冲区，无需逐个转换 Python 对象。空数组返回 0，最终结果超出
有符号 64 位范围时抛出 OverflowError。求和使用 128 位累加器，允许中间和越界后抵消。

```sh
uv sync --reinstall-package zigo
uv run python benchmarks/bench_batch.py
uv run python benchmarks/bench_batch.py --sizes 8 1024 1000000 -r 3
```

前两组测试复用同一个数组，分别测求和与平方和。第三组从列表开始，将
`array("q", data)` 的转换时间计入 Zig 路径。如果手上只有 Python 列表，
只需求和一次，直接使用内置 `sum(data)` 通常更快。

每组先校验结果并预热，再轮换执行顺序，默认取 9 轮耗时中位数。
`ns/call` 是每次调用的纳秒数，`ns/item` 是平均每个元素的纳秒数。
`speedup` 为首行耗时除以当前行耗时，大于 1 表示比首行快。

## 打包与安装

setuptools 根据 `MANIFEST.in` 将 Zig 源码打入源码包，再通过 `setup.py` 调用 Zig 构建原生 wheel。

```sh
uv build
```

`dist/` 中的 wheel 带有 CPython ABI 和平台标签。在匹配的环境中用
`python -m pip install <wheel文件路径>` 安装即可，无需 Zig。
从源码安装可运行 `python -m pip install .`。

## 接口与实现

`zigo.add(a, b)` 通过 `METH_FASTCALL` 直接接收两个位置参数，返回有符号 64 位整数之和。
参数或结果越界会抛出 OverflowError，参数类型或数量错误会抛出 TypeError。

- `build.zig` 从 sysconfig 读取头文件路径和扩展后缀，用 translate-c 导入 Python.h。
- `src/python.zig` 封装 CPython 宏的等价实现、参数解析、返回值和异常转换。
- `src/main.zig` 注册方法并导出 C 调用约定的 `PyInit__native` 入口。
- `src/root.zig` 实现带溢出检查的加法、求和及平方和。
