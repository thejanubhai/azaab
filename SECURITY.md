# Security Policy

## Threat Model

AZAAB targets resource-constrained and safety-critical local execution where silent memory exhaustion, heap fragmentation, buffer overflows, unbounded stack growth, data races, and unauthorized device/network exfiltration are unacceptable.

### Compile-Time Guarantees (v0.4.0 Alpha)
- **Memory Exhaustion:** Rejected statically when `peak(main) > budget ram`.
- **Unbounded Stack Growth:** Direct and mutual recursion are statically rejected.
- **Unauthorized I/O / Exfiltration:** Every hardware/OS interaction must be declared in a top-level `device` block. Undeclared devices or methods fail with `security error`.
- **Data Races:** Concurrent `par { left } { right }` blocks reject any variable mutated in one branch and read or written in the other.
- **Mutation & Aliasing Bugs:** Non-`mut` bindings, `const` tensors, and loop counters cannot be mutated or borrowed as `&mut`.

### Runtime Guarantees (Hardened C99 Backend)
- **Zero Dynamic Allocation:** No `malloc`, `calloc`, `realloc`, or `free` emitted.
- **Fail-Closed Traps:** Out-of-bounds tensor indexing, signed `i32` overflow, divide/remainder by zero, and malformed 2-bit `t2` codes print `AZAAB TRAP: ...` to `stderr` and terminate via `abort()`.

### Current Limitations (v0.4.0 Alpha)
- Native C99 output relies on the host C compiler (`clang`/`gcc`/`emcc`) and standard C runtime for program startup and stub printing.
- `load("...")` weight files currently emit zero-initialized `static const` arrays in v0.1 stubs; cryptographic weight verification arrives with `.azm` in v0.2.
- `par` blocks execute deterministically in isolated sequential scopes in the v0.1 C99 backend after static race verification.

## Reporting a Vulnerability

Please report security issues privately via GitHub Security Advisories on `https://github.com/thejanubhai/azaab` (do not open public issues for exploitable compiler bugs or trap bypasses). Include a minimal `.azb` reproducer, compiler version (`azaab --version`), and host OS/toolchain details.
