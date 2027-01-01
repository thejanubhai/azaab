# AZAAB RX24T bring-up: RX24T / RXv2

Status: **source-level prototype only**. This directory does not contain an RX24T
machine-code backend, verified startup code, linker script, peripheral drivers,
or a flashable image.

## Selected target

- Family: Renesas RX24T
- ISA: RXv2
- Intended first part: R5F524TAADFP#31
- Intended first milestone: compile and run a minimal program on a verified
  RX24T development board, then add peripheral access one interface at a time.

The exact orderable part number and its memory map must be checked against the
device marking and the matching Renesas hardware manual before a board profile
or linker script is frozen.

## What exists in this commit

- `examples/rx24t_thermostat.azb`: a bounded, ten-sample thermostat decision
  prototype using AZAAB's existing language syntax and capability declarations.
- It represents temperatures in centi-degrees Celsius.
- It calls abstract HAL capabilities. These declarations do not implement ADC,
  PWM, timers, serial communication, compressor control, or fault inputs.
- The ten-sample loop is deliberately bounded because the current AZAAB language
  specification has bounded `for` loops, not a bare-metal scheduler or a
  supported infinite `loop` construct.

## Required backend work

1. Add an RXv2 target model and instruction selection.
2. Define ABI, register allocation, calling convention, object format and relocations.
3. Implement reset/startup, interrupt vectors, exception/trap policy and linker layout
   from the exact Renesas hardware manual.
4. Integrate a verified RX toolchain for assembly/linking and compare generated output.
5. Implement board-specific ADC, timers, PWM and communication HAL drivers.
6. Run compiler tests, emulator or instruction-level tests where available, then
   development-board tests with non-hazardous GPIO/ADC workloads.
7. Only after independent safety review, consider an AC control interface.

## Safety boundary

Do not flash this prototype onto an AC controller. It is not a firmware image.
Do not connect its abstract compressor request to mains or inverter power-stage
hardware. Preserve the manufacturer's protection circuitry and firmware until
the board, pinout, communication protocol and safe test setup are verified.
