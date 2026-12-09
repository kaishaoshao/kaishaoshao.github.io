OUTPUT_ARCH(riscv)
ENTRY(_start)
PHDRS {
  text PT_LOAD FLAGS(5);
  local PT_LOAD FLAGS(6);
  shared PT_LOAD FLAGS(6);
}
SECTIONS {
  . = 0x10000;
  .text : { KEEP(*(.text.start)) *(.text .text.*) *(.rodata .rodata.* .srodata .srodata.*) } :text
  . = ALIGN(4096);
  .data : { *(.data .data.* .sdata .sdata.*) } :local
  .bss (NOLOAD) : { *(.bss .bss.* .sbss .sbss.*) } :local
  . = 0x20000000;
  .shared (NOLOAD) : { KEEP(*(.shared)) } :shared
  /DISCARD/ : { *(.comment .note.* .eh_frame) }
}
