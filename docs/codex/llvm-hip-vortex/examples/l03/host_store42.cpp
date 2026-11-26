#include <cstdint>
#include <iostream>
#include <vortex2.h>

struct kernel_arg_t {
  uint64_t out_addr;
};

#define RT_CHECK(call) do {                                            \
  int err = (call);                                                    \
  if (err != 0) {                                                      \
    std::cerr << "Vortex error: " << err << " at line " << __LINE__    \
              << std::endl;                                            \
    return 1;                                                          \
  }                                                                    \
} while (false)

int main() {
  std::cout << ">>> [Host] Opening Vortex SimX device..." << std::endl;
  vx_device_h device = nullptr;
  RT_CHECK(vx_device_open(0, &device));

  vx_queue_h queue = nullptr;
  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  RT_CHECK(vx_queue_create(device, &qi, &queue));

  std::cout << ">>> [Host] Allocating device buffer..." << std::endl;
  vx_buffer_h dst_buf = nullptr;
  RT_CHECK(vx_buffer_create(device, sizeof(int), VX_MEM_WRITE, &dst_buf));

  kernel_arg_t args = {};
  RT_CHECK(vx_buffer_address(dst_buf, &args.out_addr));
  std::cout << ">>> [Host] Device buffer address: 0x" << std::hex
            << args.out_addr << std::dec << std::endl;

  std::cout << ">>> [Host] Loading kernel.vxbin..." << std::endl;
  vx_module_h module = nullptr;
  RT_CHECK(vx_module_load_file(device, "kernel.vxbin", &module));

  vx_kernel_h kernel = nullptr;
  RT_CHECK(vx_module_get_kernel(module, "main", &kernel));

  vx_launch_info_t li = {};
  li.struct_size  = sizeof(li);
  li.kernel       = kernel;
  li.args_host    = &args;
  li.args_size    = sizeof(args);
  li.ndim         = 1;
  li.grid_dim[0]  = 1;
  li.grid_dim[1]  = 1;
  li.grid_dim[2]  = 1;
  li.block_dim[0] = 1;
  li.block_dim[1] = 1;
  li.block_dim[2] = 1;

  std::cout << ">>> [Host] Enqueue launch on SimX..." << std::endl;
  vx_event_h launch_ev = nullptr;
  RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &launch_ev));

  int result = 0;
  vx_event_h read_ev = nullptr;
  RT_CHECK(vx_enqueue_read(queue, &result, dst_buf, 0, sizeof(int), 1,
                           &launch_ev, &read_ev));
  RT_CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));

  std::cout << ">>> [Host] Read back value from SimX: " << result << std::endl;

  int rc = 0;
  if (result == 42) {
    std::cout << "SUCCESS! SimX returned 42 from store42!" << std::endl;
  } else {
    std::cerr << "FAIL: expected 42, got " << result << std::endl;
    rc = 1;
  }

  vx_event_release(read_ev);
  vx_event_release(launch_ev);
  vx_buffer_release(dst_buf);
  vx_kernel_release(kernel);
  vx_module_release(module);
  vx_queue_release(queue);
  vx_device_release(device);
  return rc;
}
