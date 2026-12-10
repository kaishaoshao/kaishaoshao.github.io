// Coral Ch10：将单核分块任务描述自动构造成可验证的 coral_mem + coral_rt 分层 DMA 计划。
// 对应硬件路径：HBF (只读) -> 3D DRAM (暂存) -> core0 DTCM -> core0 Kernel -> 3D DRAM (输出)。
// 本文件编译链接自 CoralMem.td 与 CoralRT.td 生成的 TableGen 头文件，零手拼文本 IR。

#include "CoralMem.h"
#include "CoralRT.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"

#include <cstdint>

namespace mlir::coral {

struct TieredTileSpec {
  uint32_t hbfInputAddr;     // HBF 只读源地址（如 0x80008000 + offset）
  uint32_t dramStageAddr;    // 3D DRAM 暂存地址（如 0x60010000）
  uint32_t dtcmInBusAddr;    // core0 DTCM 输入总线窗口（如 0x40010100）
  uint32_t dtcmOutBusAddr;   // core0 DTCM 输出总线窗口（如 0x40011000）
  uint32_t dramOutputAddr;   // 3D DRAM 最终输出地址（如 0x60020000 + offset）
  uint32_t localInAddr;      // core0 核内局部输入指针（0x00010100）
  uint32_t localOutAddr;     // core0 核内局部输出指针（0x00011000）
  uint32_t bytes;            // 本 tile 有效字节数（必须 > 0 且 4 字节对齐）
  uint32_t elemCount;        // 本 tile 有效元素数（传给 kernel 防越界）
  uint32_t totalElems;       // 全局张量元素数 N
  uint32_t gridX;            // 逻辑 Grid X 维大小
};

// 在单个 func::FuncOp 中按顺序发射一个 core0 分层 tile 的 5 条控制面 IR：
//   %e1 = coral_mem.copy  hbf -> dram
//   %e2 = coral_mem.copy  dram -> dtcm (owner=0, deps=[%e1])
//   %e3 = coral_rt.launch @kernel core_mask=1 (deps=[%e2])
//   %e4 = coral_mem.copy  dtcm -> dram (owner=0, deps=[%e3])
//         coral_rt.wait   %e4
// 生成完毕后自动受 CoralMem::CopyOp::verify() 与 CoralRT::LaunchOp::verify() 静态校验。
LogicalResult emitCore0TieredPlan(OpBuilder &builder,
                                  Location loc,
                                  StringRef kernelSymbol,
                                  const TieredTileSpec &tile) {
  if (tile.bytes == 0 || (tile.bytes & 3u) != 0)
    return failure();

  auto i32Ty = builder.getI32Type();
  auto eventTy = rt::EventType::get(builder.getContext());
  auto c32 = [&](uint32_t v) -> Value {
    return arith::ConstantIntOp::create(builder, loc, i32Ty, static_cast<int64_t>(v));
  };

  auto hbfAttr = builder.getStringAttr("hbf");
  auto dramAttr = builder.getStringAttr("dram");
  auto dtcmAttr = builder.getStringAttr("dtcm");
  auto bytesAttr = builder.getI32IntegerAttr(static_cast<int32_t>(tile.bytes));
  auto core0Owner = builder.getI32IntegerAttr(0);

  // Step 1: HBF -> 3D DRAM（无前驱依赖，不涉及 DTCM 故 owner 为空）
  auto copyInDram = mem::CopyOp::create(
      builder, loc, eventTy, c32(tile.hbfInputAddr), c32(tile.dramStageAddr),
      bytesAttr, hbfAttr, dramAttr, IntegerAttr{}, ValueRange{});

  // Step 2: 3D DRAM -> core0 DTCM（等待 Step 1 完成，强制标记 owner = 0）
  auto copyInDtcm = mem::CopyOp::create(
      builder, loc, eventTy, c32(tile.dramStageAddr), c32(tile.dtcmInBusAddr),
      bytesAttr, dramAttr, dtcmAttr, core0Owner, ValueRange{copyInDram.getDone()});

  // Step 3: 启动 core0 计算核（等待 Step 2 完成，core_mask = 1，传入核内局部地址）
  SmallVector<Value> kernelArgs = {
      c32(tile.localInAddr),
      c32(tile.localOutAddr),
      c32(tile.elemCount),
      c32(tile.totalElems),
  };
  auto launch = rt::LaunchOp::create(
      builder, loc, eventTy,
      FlatSymbolRefAttr::get(builder.getContext(), kernelSymbol),
      builder.getDenseI32ArrayAttr({static_cast<int32_t>(tile.gridX), 1, 1}),
      builder.getI32IntegerAttr(1), // core_mask = 0b0001（严格单核 core0）
      kernelArgs, ValueRange{copyInDtcm.getDone()});

  // Step 4: core0 DTCM -> 3D DRAM 回写（等待 core0 计算完成并进入 WFI）
  auto copyOutDram = mem::CopyOp::create(
      builder, loc, eventTy, c32(tile.dtcmOutBusAddr), c32(tile.dramOutputAddr),
      bytesAttr, dtcmAttr, dramAttr, core0Owner, ValueRange{launch.getDone()});

  // Step 5: 显式等待回写可见完成
  rt::WaitOp::create(builder, loc, copyOutDram.getDone());
  return success();
}

} // namespace mlir::coral
