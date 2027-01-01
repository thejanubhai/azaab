# RX24T backend implementation status

## Layer 1: cross-compiler bridge

This directory now contains a Makefile that:
1. asks AZAAB to validate and emit its existing C99 representation;
2. passes that C source to a user-selected RX cross-compiler;
3. emits a relocatable RX object file; and
4. lists unresolved symbols for the next integration stage.

This is a real cross-compilation bridge, but it is NOT yet a native AZAAB RXv2 instruction-selection backend. AZAAB still lowers through C99, and the external RX compiler performs instruction selection, register allocation, ABI lowering and object emission.

## Why CPU flags are not hard-coded

GCC RX documentation describes generic RX200/RX600 CPU selections, while RX assembler documentation also recognises RXv2. Toolchain distributions differ. The build therefore requires explicit RX_CPU_FLAGS instead of silently selecting a potentially incompatible ISA. Confirm the installed compiler options and inspect generated disassembly before using the object.

## Current command

```sh
make -C targets/rx24t compile \
  SOURCE=../../examples/rx24t_thermostat.azb \
  RX_CC=rx-elf-gcc \
  RX_CPU_FLAGS="<verified flags for the installed compiler>"
```

Inspect generated instructions:

```sh
make -C targets/rx24t inspect \
  SOURCE=../../examples/rx24t_thermostat.azb \
  RX_CC=rx-elf-gcc \
  RX_CPU_FLAGS="<verified flags for the installed compiler>"
```

## Not implemented yet

- Native AZAAB RXv2 instruction selection and encoding.
- RX24T-specific register allocator and calling convention.
- Linker script, reset/startup code, vector table and interrupt ABI.
- Concrete ADC, timer, watchdog, PWM and communication HAL.
- Final ELF/HEX/S-record image and programmer integration.

The RX24T C emitter excludes hosted stdio/stdlib trap handling and declares device methods as external HAL symbols. The current generated code still includes string.h for memory helpers; the final bare-metal runtime must provide those primitives, trap/watchdog policy and every declared HAL method. The relocatable-object stage deliberately does not claim to produce firmware.

Do not flash the object or connect it to the AC power stage.
