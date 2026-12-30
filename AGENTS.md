# CPython 封装层

- `src/python.zig`（`pyz`）只实现可在其他 CPython 扩展中复用的通用 API 封装，包括宏的等价实现、引用计数、模块与方法注册、参数解析和异常处理。
- `pyz` 只允许导入 `py`（由 `Python.h` 生成的绑定）和 Zig 标准库 `std`。禁止直接或间接依赖 `arvon` 或项目业务模块，也不得通过参数、返回值或回调引入业务类型和规则。
- 业务模块可以调用 `pyz`。缓冲区与 `DType` 的适配放在 `src/buffer.zig`，数值标量转换放在 `src/scalar.zig`，DLPack 互操作放在 `src/dlpack.zig`，张量和存储逻辑分别放在 `src/tensor.zig` 和 `src/storage.zig`。
- 修改 `pyz` 时，检查新增接口能否脱离 Arvon 独立使用。若实现同时涉及通用 CPython 操作和业务规则，只将通用部分放入 `pyz`。
