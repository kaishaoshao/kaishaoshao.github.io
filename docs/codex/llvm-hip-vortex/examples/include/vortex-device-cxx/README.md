# Freestanding device C++ headers (RV64 Vortex)

这两个文件是给**设备侧**编译用的极小 `<cstddef>` / `<cstdint>`：

- 设备 target 是 `riscv64-unknown-elf`，没有宿主 libstdc++/sysroot，直接 `-cc1 -fcuda-is-device` 编 `#include <cstddef>` 会报 `file not found`；
- 这里只提供 `examples/include/hip/hip_runtime.h` 与 `vortex_hip_device_runtime.h` 实际用到的符号（`size_t`、`ptrdiff_t`、定宽整数），全部基于编译器内建宏，没有额外依赖。

用法（只给设备侧加 `-isystem`，宿主侧不要用）：

```bash
clang -cc1 -triple riscv64-unknown-elf -target-cpu vortex ... \
  -fcuda-is-device -isystem examples/include/vortex-device-cxx \
  -I examples/include examples/l01/device_syntax_probe.hip -o /dev/null
```

详见 [L01.3 第四节](../../../chapters/01-hip-frontend/03-device-ir-and-headers.md)。
