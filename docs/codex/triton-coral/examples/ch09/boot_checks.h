/* Included after the plan, kernel image and independent expected output. */
void control_main(void) {
  const uint32_t csr = coral_address(0, CLUSTER_CSR_ADDRESS);
  const uint32_t output = 0x60020000u;
  const uint32_t guard = 0x5aa55aa5u;
  if (read32(SYSTEM_BASE + SYS_ID) != 0x434f5241u)
    die_finish(DIE_BAD_CONFIG);
  write32(csr, 3);
  for (unsigned i = 0; i < sizeof(kernel_segments) / sizeof(kernel_segments[0]); ++i) {
    const Segment *segment = &kernel_segments[i];
    for (unsigned j = 0; j < segment->words; ++j) {
      uint32_t addr = coral_address(0, segment->addr + 4u*j);
      write32(addr, segment->data[j]);
      if (read32(addr) != segment->data[j])
        die_finish(DIE_BAD_RESULT);
    }
  }
  write32(output - 4u, guard);
  write32(output + 4u * COUNT, guard);
  for (unsigned i = 0; i < COUNT; ++i)
    write32(output + 4u*i, 0xdeadbeefu);
  uint32_t before = read32(SYSTEM_BASE + SYS_LAUNCHES);
  uint32_t error = run_generated_plan(ENTRY);
  if (error)
    die_finish(error);
  if (read32(SYSTEM_BASE + SYS_LAUNCHES) - before != GRID ||
      read32(output - 4u) != guard || read32(output + 4u * COUNT) != guard)
    die_finish(DIE_BAD_RESULT);
  for (unsigned i = 0; i < COUNT; ++i)
    if (read32(output + 4u*i) != expected_output[i])
      die_finish(DIE_BAD_RESULT);
  die_finish(DIE_PASS);
}
