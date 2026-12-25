# 一键编译并运行本教程全部 16 个零依赖 C++17 示例（适用于 Linux / WSL / macOS）
# 用法：
#   make all     # 编译全部 16 个程序到 build/ 目录
#   make run     # 编译并依次运行全部 16 个程序
#   make L1      # 只编译并运行 L1 全部示例（同样支持 L2 / L3 / L4 / L5）
#   make web     # 重新生成 web/ 离线静态网页版教程
#   make clean   # 清理编译产物

CXX      := g++
CXXFLAGS := -std=c++17 -O2 -Wall -Wextra
BUILD    := build

SRCS := $(sort $(wildcard examples/L*.cpp))
BINS := $(patsubst examples/%.cpp,$(BUILD)/%,$(SRCS))

.PHONY: all run web clean L1 L2 L3 L4 L5

all: $(BINS)

$(BUILD)/%: examples/%.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD):
	mkdir -p $(BUILD)

run: all
	@for bin in $(BINS); do \
		echo "==================== $$bin ===================="; \
		./$$bin; \
		echo ""; \
	done

L1 L2 L3 L4 L5: all
	@for bin in $(BUILD)/$@_*; do \
		echo "==================== $$bin ===================="; \
		./$$bin; \
		echo ""; \
	done

web:
	python3 -B scripts/build_web.py

clean:
	rm -rf $(BUILD)
