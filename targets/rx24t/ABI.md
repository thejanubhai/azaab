# RX24T ABI investigation

## Verified reference facts

The Renesas CC-RX V2.01.00 RX Coding manual, section 3.4, documents:

- R0 is the stack pointer.
- Scalar/pointer arguments are allocated in declaration order to R1 through R4 when eligible; remaining arguments spill to the caller-allocated parameter area.
- A scalar or pointer return value is placed in R1.
- R6 through R13 are preserved across calls in the documented default convention; R1 through R5, R14, R15, PSW and FPSW are not guaranteed preserved. R8 through R13 can be reserved by optional base/PID/high-speed interrupt settings.
- Stack and parameter-area ownership is split between caller and callee; the backend must implement the exact ABI selected by the toolchain.

These facts are taken from the Renesas CC-RX ABI reference. They are not yet asserted as identical to every GNU RX toolchain configuration. AZAAB must select one explicit ABI profile and validate it against the exact compiler/assembler version before native code generation.

## Probe

`abi_probe.c` is a tiny external-toolchain probe. Compile it with the intended RX compiler and inspect the generated assembly/object to confirm parameter registers, return register, saved-register set, stack adjustment and symbol naming.

Do not infer the ABI from a successful object build alone. Add golden disassembly checks for the selected toolchain and version.

## Backend implications

1. Reserve R0 for SP.
2. Use R1-R4 for eligible scalar/pointer arguments and R1 for scalar returns, subject to the selected ABI profile.
3. Treat R1-R5, R14-R15 and condition flags as caller-clobbered under the CC-RX reference profile.
4. Preserve any used callee-saved registers (R6-R13) and honour any registers reserved by interrupt/base/PID options.
5. Define stack argument layout, alignment, frame layout and call-site cleanup from the selected ABI, not from guessed offsets.
6. Keep interrupt entry/exit conventions separate from ordinary function calls.
