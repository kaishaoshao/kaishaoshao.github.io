#include <cstdint>

struct kernel_arg_t {
  uint64_t out_addr;
};

extern "C" void _Z7store42Pi(int* out);

extern "C" __attribute__((used, retain)) void kernel_main(kernel_arg_t* arg) {
  _Z7store42Pi(reinterpret_cast<int*>(arg->out_addr));
}

extern "C" __attribute__((used, retain)) void __vx_kentry_kernel_main(kernel_arg_t* arg)
    __attribute__((alias("kernel_main")));
