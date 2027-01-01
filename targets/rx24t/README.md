# AZAAB RX24T bring-up

Status: **source prototype plus RX cross-compiler bridge; native AZAAB RXv2 backend not implemented**.

## Target selection

- Family: Renesas RX24T
- ISA: RXv2
- Intended first part: R5F524TAADFP#31
- Intended first milestone: compile and run a minimal program on a verified
  RX24T development board.

Confirm the exact orderable part number, package, memory map, pinout and
peripheral availability against the chip marking and matching Renesas hardware
manual before freezing a board profile or linker script.

## Prototype

See `examples/rx24t_thermostat.azb`.

The source now includes:
- Centi-degree Celsius units and explicit room/target plausibility bounds.
- Separate hardware-fault and invalid-sensor paths.
- A 0.50 C deadband and staged cooling requests.
- A HAL validation function that returns bounded effective demands.
- A manufacturer-defined safe-state operation.
- Ten bounded samples for bring-up rather than an unsupported infinite loop.

The declared RAM budget is a language-level static budget. It is not yet a
complete proof of target stack, interrupt stack, runtime, HAL or compiler
scratch memory.

## HAL contract

The board-specific implementation of `validate_and_limit_demand` must reject
out-of-range requests and enforce the actual equipment's constraints, including
compressor minimum off-time, restart delays, current and temperature limits,
fan interlocks and permissible demand slew. These values must come from the
manufacturer's documentation and measured board behavior, not guessed constants.

`apply_oem_safe_state` must implement the manufacturer's documented fault
response. It must not assume that switching every fan off is always safe.

The abstract declarations are not drivers. They do not yet configure ADC,
PWM, timers, watchdog, serial links or outdoor inverter communication.

## Validation cases

| Case | Inputs | Expected controller path |
|---|---|---|
| Cool room | Room 23.00 C, target 24.00 C | Zero compressor request, baseline fan request |
| Deadband | Room 24.40 C, target 24.00 C | Zero compressor request |
| Low demand | Room 24.60 C, target 24.00 C | 25% requested compressor, 40% requested fan |
| Medium demand | Room 25.60 C, target 24.00 C | 50% requested compressor, 60% requested fan |
| High demand | Room 30.00 C, target 24.00 C | 100% requested compressor and fan; HAL may limit |
| Implausible room sensor | Room below -10.00 C or above 60.00 C | OEM safe state, status -2 |
| Implausible setpoint | Target below 16.00 C or above 30.00 C | OEM safe state, status -2 |
| Hardware fault | Fault input true | OEM safe state, status -1 |
| HAL rejects demand | Approval false | OEM safe state, status -3 |

These are expected source-level decisions, not test results from an AZAAB
compiler, RX24T emulator, development board or physical AC.

## Cross-compiler backend bridge (first implementation layer)

`Makefile`, `toolchain.env.example` and `BACKEND_STATUS.md` now provide a cross-compile path from AZAAB C99 output to an RX relocatable object. AZAAB now emits a freestanding C99 variant for this target: it excludes hosted stdio/stdlib trap handling and emits device methods as external HAL symbols rather than simulator stubs. This is still a bootstrap bridge, not direct RXv2 code generation: the external RX compiler performs instruction selection, register allocation, ABI lowering and object emission.

Run from the repository root:

```sh
make -C targets/rx24t compile \\
  SOURCE=../../examples/rx24t_thermostat.azb \\
  RX_CC=rx-elf-gcc \\
  RX_CPU_FLAGS="<verified flags for your installed compiler>"
```

The CPU flags are intentionally not guessed. Check the exact toolchain's supported RX CPU options, then inspect the object with the `inspect` target. `make -C targets/rx24t inspect-abi` builds a separate ABI probe and disassembles it; compare that output with `ABI.md` before selecting an ABI profile. The generated source still requires a board-provided implementation for every declared device method, a fail-stop/watchdog policy, and any C runtime primitives such as memory helpers used by generated code. This object stage is not a complete bare-metal link.

## ABI investigation

See `ABI.md` and `abi_probe.c`. The reference ABI facts are documented from Renesas CC-RX material, but GNU RX toolchains and their options must be checked independently. Do not wire the native backend to an assumed ABI until the probe is compiled and its disassembly is reviewed.

## Native backend work still required

1. RXv2 target model and instruction selection.
2. ABI, register allocation, calling convention, object format and relocations.
3. Reset/startup, interrupt vectors, trap policy and linker layout from the
   exact Renesas hardware manual.
4. Verified assembly/link integration and comparison against a known RX toolchain.
5. Board-specific ADC, timer, PWM, watchdog and communication drivers.
6. Compiler tests, instruction-level tests where available, then development-board
   tests with non-hazardous GPIO/ADC workloads.
7. Independent safety review before any AC control experiment.

## Safety boundary

Do not flash this prototype onto an AC controller. It is not a firmware image.
Do not connect its abstract compressor request to mains or inverter power-stage
hardware. Preserve the manufacturer's protection circuitry and firmware until
the board, pinout, communication protocol and safe test setup are verified.
