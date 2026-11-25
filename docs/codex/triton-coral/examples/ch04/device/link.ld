OUTPUT_ARCH(riscv)
ENTRY(_start)
MEMORY {
  ITCM (rx) : ORIGIN = 0x00000000, LENGTH = 8K
  DATA (rw) : ORIGIN = 0x00010100, LENGTH = 0x6f00
}
PHDRS {
  text PT_LOAD FLAGS(5);
  data PT_LOAD FLAGS(6);
}
SECTIONS {
  .text : {
    KEEP(*(.text.start))
    *(.text .text.*)
    FILL(0x13000000)
    . = ALIGN(256);
  } > ITCM :text
  .data : {
    *(.rodata .rodata.* .srodata .srodata.*)
    *(.data .data.* .sdata .sdata.*)
    . = ALIGN(4);
  } > DATA :data
  .bss (NOLOAD) : {
    *(.bss .bss.* .sbss .sbss.*) *(COMMON)
    . = ALIGN(4);
  } > DATA :data
  .riscv.attributes 0 : { KEEP(*(.riscv.attributes)) } :NONE
  /DISCARD/ : { *(.comment .note.* .eh_frame) }
}
