# L02.2 发射并核对标记

让 Clang 在选定的 Vortex HIP device 上下文发射标记，为下游识别逻辑 kernel 提供稳定依据。

- **操作** 用同一份 HIP 输入写定向 CodeGen 测试，再实现目标限定的发射逻辑。若用 `xvortex` 作为设备开关，可先完成 L02.3 的 feature 识别，CPU 默认选项和正式 HIP driver 接入按各自步骤验收。
- **测试与通过标准** `-O0/-O2` 下，保留发射的 `store42` 定义带标记，helper 不带标记。host stub、标准 RV64 C/C++ 和未选择 Vortex 的路径用各自的负例检查。在 `clang/test/CodeGenHIP` 以函数范围匹配输出，避免被其他函数的同名属性误匹配。
- **实现注意** 逻辑标记服务于 HIP body。SDK 启动时需要接收参数区指针的 wrapper，直接把多形参 body 导出为 `vortex.kernel` 会让设备读错参数。

## 当前分支的发射逻辑

提交 `d558c7fd0` 在 RISC-V 的 `setTargetAttributes` 中加入下列逻辑。

```cpp
if (CGM.getLangOpts().CUDAIsDevice && FD->hasAttr<CUDAGlobalAttr>()) {
  Fn->addFnAttr("vortex-hip-kernel");
  Fn->addFnAttr(llvm::Attribute::NoInline);
}
```

2026-11-23 复跑 L01.3 时，`generic-rv64` 的 `store42` 实际带标记，说明目前的门控比项目约定更宽。修正前先保留这个复现。用相同输入做两组 HIP device 编译。一组选择 Vortex 且启用 `xvortex`，另一组使用 `generic-rv64`。修正后只在第一组的 kernel 属性组看到标记，两个组的 helper 都保持原样。再验证 Vortex CPU 下有效 feature 被显式关闭的情况，保证门控使用最终解析的能力。

`noinline` 控制内联。链接保留、SDK 入口导出和参数区解包在 L03 单独检查。[当前 IR 观察](../01-hip-frontend/03-device-ir.md)

---

[上一节 · L02.1](01-kernel-marker-design.md) · [本章目录](README.md) · [下一节 · L02.3](03-cpu-and-features.md)
