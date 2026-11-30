# 4.3 节：实现可复现的 JIT 特化和缓存

## 1. 这节课做什么

`S3-03` 沿用 Triton 自带的进程内 kernel cache 和编译产物 cache。把 Coral ABI 与 wrapper 身份接进现有键，随后用 `S3.cache` 的三次标准 JIT 调用验证 miss、hit、miss。

## 2. 在 compiler.py 生成签名和 ABI 元数据

引入 `from .runtime_abi import select_abi`。在现有 `CoralOptions` 加入下列字段，并在 `parse_options()` 拒绝现阶段没有实现的 instrumentation 模式。`abi_version=0` 表示根据运行时形参自动选择。

```python
    abi_version: int = 0
    num_ctas: int = 1
    enable_fp_fusion: bool = False
    launch_cooperative_grid: bool = False
    extern_libs: tuple = ()
    instrumentation_mode: str = ""
    fpsan_homomorphic_casts: bool = False
```

在 `parse_options()` 里构造 `CoralOptions` 后检查：

```python
    result = CoralOptions(**opts)
    if type(result.abi_version) is not int or result.abi_version not in (0, 2, 3):
      raise ValueError("NC_ABI_VERSION")
    if (result.num_warps != 1 or result.num_ctas != 1 or result.launch_cooperative_grid
        or result.enable_fp_fusion or result.extern_libs
        or result.instrumentation_mode or result.fpsan_homomorphic_casts):
      raise ValueError("NC_UNSUPPORTED_INSTRUMENTATION")
    return result
```

在 `make_ttir()` 的 inliner 之后，用实际 IR 函数的调用顺序替换原来的字符串正则和默认名字。`get_function_signature()` 返回去掉 constexpr 之后的类型。C++ lowering 仍负责核对指针空间和所用操作。

```python
    name = mod.get_entry_func_name()
    if not name:
      raise ValueError("expected one Coral kernel entry")
    kinds = mod.get_function_signature(mod.get_function(name))
    metadata["name"] = name
    metadata["coral_arg_kinds"] = list(kinds)
    metadata["abi_version"] = select_abi(kinds, options.abi_version)
    metadata["shared"] = 0
    metadata["warp_size"] = 1
    metadata["num_warps"] = 1
    return mod
```

> **衔接说明**：3.0 节已经统一使用了 `metadata["coral_arg_kinds"]` 与 `emit_entry()`；接入本节后只需把 `abi_version` 一并写入 `metadata` 并在 `make_elf()` 中传入 `emit_entry(name, metadata["coral_arg_kinds"], metadata["abi_version"])`，无需重命名旧字段。

六个运行时 i32 默认需要 v3，显式 `abi_version=2` 的 AOT 要报 `NC_ABI_CAPACITY`。

这些默认字段也供锁定 Triton 的 `JITFunction._call_hook()` 读取。缺少 `num_ctas` 或 `extern_libs` 时，产物可能已经编译成功，缓存事件 hook 仍会因 `AttributeError` 中断。完整设置见 [参考编译器](../../examples/ch04/compiler.py)。

## 3. 在既有键上加入 Coral 代码身份

保留 [2.5 的缓存身份](../ch02-scalar-single-core/05-runtime-wrapper-and-elf.md) 和 `CoralOptions.hash()`。先从仓库根目录将 LLVM 锁定文件同步到 backend 目录，避免运行时 `hash()` 报 `FileNotFoundError`：

```bash
cp cmake/llvm-info.json third_party/coral/backend/llvm-info.json
```

然后把 [2.5 节 `CoralBackend.hash()`](../ch02-scalar-single-core/05-runtime-wrapper-and-elf.md) 中单独哈希 `entry_codegen.py` 的 3 行，统一升级为下面这段（把 `compiler.py`、`entry_codegen.py`、`runtime_abi.py` 和 `llvm-info.json` 一次性纳入缓存键，避免重复哈希 `entry_codegen.py`）：

```python
    # [4.3 升级：替代 2.5 单独的 entry_codegen.py 摘要]
    for name in ("compiler.py", "entry_codegen.py", "runtime_abi.py"):
      # 生成入口或参数选择规则改变，旧 ELF 就可能不再满足调用契约。
      digest.update(name.encode("utf-8"))
      digest.update(hashlib.sha256((_BACKEND_DIR / name).read_bytes()).digest())
    sdk_lock = _BACKEND_DIR / "llvm-info.json"
    digest.update(hashlib.sha256(sdk_lock.read_bytes()).digest())
```

至此，第 4 章收口时的 `backend/compiler.py` 流水线契约完全稳定：`make_ttir()` 写入 `name` / `coral_arg_kinds` / `abi_version`，`make_llir()` 调用 3.1 的 `coral.passes.add_to_llvmir(pm)`，`make_elf()` 调用 4.2 的 `emit_entry(name, metadata["coral_arg_kinds"], metadata["abi_version"])`——第 5 章将在此基线上无痛追加结构化阶段。

把根目录 `cmake/llvm-info.json` 的锁定信息包含进已安装的 backend 包资源，并随 SDK 更新同步。目标及修订号的校验沿用项目中的 LLVM SDK 锁定规则。`CoralOptions.hash()` 会纳入 `abi_version`，因此强制 v2 和自动选择不会混用缓存。`N` 的普通运行时值和输入数据字节不应该进入这个层的缓存键。Triton 仍可能按值 1、类型或对齐做特化，确需保证动态 ABI 的形参用 `do_not_specialize` 标记。

## 4. 验证三次调用

```bash
"$CORAL_PYTHON" "$CORAL_TUTORIAL/run_stage.py" --stage S3 \
  --case S3.cache --emit-only --output "$CORAL_TEST_OUT/s3-cache-request"
```

查看相同形参与 dtype 的三步。第一、二步使用相同 `DELTA=1`，仅换输入内容，第三步用 `DELTA=7`。随后按 [4.4](04-jit-acceptance.md) 在同一会话、独立缓存目录中运行，检查编译次数、输出和镜像身份。切换 LLVM SDK、ABI 生成器或后端代码后重启 Triton 进程，确保新的进程内 kernel cache 使用当前实现。
