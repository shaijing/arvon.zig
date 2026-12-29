# zigo

使用 Zig 和 Python.h 编写的 CPython 原生扩展。普通 Python 解释器会自动加载
`zigo._native`，包入口导出 `zigo.add`。

## 目录结构

```text
python/zigo/       # Python 包和公开接口
src/               # Zig 计算逻辑和 Python 参数转换
csrc/              # CPython 模块注册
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

修改 Zig 或 C 源码后，运行 `uv run python tests/test_zigo.py` 验证更新。
单独使用 Zig 构建时，可运行 `zig build` 直接更新 `python/zigo/` 中的扩展，
再启动新的 Python 进程。默认使用 `.venv/bin/python`，也可以用
`zig build -Dpython=/path/to/python` 指定解释器。

## 打包与安装

setuptools 根据 `MANIFEST.in` 将 Zig 和 C 源码打入源码包，再通过 `setup.py` 调用 Zig 构建原生 wheel。

```sh
uv build
```

`dist/` 中的 wheel 带有 CPython ABI 和平台标签。在匹配的环境中用
`python -m pip install <wheel文件路径>` 安装即可，无需 Zig。
从源码安装可运行 `python -m pip install .`。

## 接口与实现

`zigo.add(a, b)` 接收两个位置参数，返回有符号 64 位整数之和。
参数或结果越界会抛出 OverflowError，参数类型或数量错误会抛出 TypeError。

- `build.zig` 从 sysconfig 读取头文件路径和扩展后缀，用 translate-c 导入 Python.h。
- `csrc/module.c` 定义方法表和模块初始化入口 PyInit__native。
- `src/main.zig` 负责 CPython 参数、返回值和异常转换。
- `src/root.zig` 实现带溢出检查的加法。
