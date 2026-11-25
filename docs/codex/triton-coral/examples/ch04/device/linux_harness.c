#include <stddef.h>
#include <stdint.h>

__attribute__((section(".shared"), aligned(16)))
static unsigned char shared[0x4000];

extern void kernel_entry(const void *frame);

static long io(long syscall_id, long fd, void *buffer, size_t size) {
  register long a0 __asm__("a0") = fd;
  register void *a1 __asm__("a1") = buffer;
  register long a2 __asm__("a2") = size;
  register long a7 __asm__("a7") = syscall_id;
  __asm__ volatile("ecall" : "+r"(a0) : "r"(a1), "r"(a2), "r"(a7) : "memory");
  return a0;
}

static int transfer(long syscall_id, long fd, void *buffer, size_t size) {
  unsigned char *current = buffer;
  while (size) {
    long bytes = io(syscall_id, fd, current, size);
    if (bytes <= 0)
      return 1;
    current += bytes;
    size -= (size_t)bytes;
  }
  return 0;
}

int run_fixture(void) {
  uint32_t frame[32];
  if (transfer(63, 0, frame, sizeof(frame)) || transfer(63, 0, shared, sizeof(shared)))
    return 2;
  // The fixed-address buffer above makes frame addresses usable by RV32 code.
  kernel_entry(frame);
  return transfer(64, 1, shared, sizeof(shared)) ? 3 : 0;
}
