# AZAAB Architecture

AZAAB v0.1 is built around a small, auditable, zero-dependency compiler written in pure Rust `std`.

## Why Avoid LLVM & MLIR in v0.1?

1. **Instant Clean Builds:** Zero external crates means `cargo build --release` completes in seconds on both Windows and Linux with no gigabyte C++ toolchain download.
2. **Minimal Supply-Chain Surface:** Every line of compiler code lives in `src/` and is directly inspectable.
3. **Transparent Proofs:** Memory-budget accounting, `par` race checks, and capability gates require exact structural IR visibility rather than fighting optimization passes designed for unbounded heaps.
4. **Portable Output:** Hardened C99 compiles cleanly anywhere: desktop `clang`/`gcc`, embedded toolchains, and WebAssembly via `emcc`.

## Module Map

| File | Responsibility |
|---|---|
| `src/main.rs` | CLI entrypoint (`check`, `ir`, `build`, `run`, `--help`, `--version`) |
| `src/diagnostics.rs` | Source-annotated error renderer & JSON escaping |
| `src/lexer.rs` | Span-tracking tokenizer (line, col, byte offset) |
| `src/ast.rs` | AST definitions, fixed-shape `Type` system, `t2` packing math |
| `src/parser.rs` | Recursive-descent parser with top-level synchronization recovery |
| `src/sema.rs` | Type checker, immutability, aliasing, `par` race guard, DFS recursion blocker, capability gate |
| `src/ir/mod.rs` | 3-level IR pipeline orchestrator |
| `src/ir/system_graph.rs` | Level 1: trust boundary, Flash map, capabilities, acyclic call DAG |
| `src/ir/comp_ir.rs` | Level 2: structured ops, explicit loop bounds, `T2_LOAD`/`T2_STORE`, lifetimes |
| `src/ir/machine_ir.rs` | Level 3: concrete static slot offsets, `PAR_SUM_BARRIER`, `TDOT_MULFREE`, trap ops |
| `src/arena.rs` | Static Scratchpad Arena Optimizer (last-use liveness interval coloring) |
| `src/azm.rs` | Native `.azm` (`AZM1`) binary model format, FNV-1a checksum, AbsMean `i8 -> t2` quantizer |
| `src/bytecode.rs` | Native `.azbc` (`AZBC1`) portable bytecode compiler & tamper-checked serializer |
| `src/vm.rs` | Zero-heap sandboxed virtual machine executing `.azbc` in a fixed RAM arena |
| `src/budget.rs` | Static peak data-RAM verifier & witness path reporter |
| `src/codegen.rs` | Zero-heap hardened C99 emitter (with real `.azm` embedding & `azb_tdot_*`) & native/WASM driver |

## The 3-Level IR Pipeline

### Level 1: System Graph (`src/ir/system_graph.rs`)
Captures the program's entire security and resource boundary before looking inside instructions:
- Declared `budget ram` in raw units and exact bytes
- Flash/ROM constant inventory with packing format (`I2_S (4 weights/byte)` vs `dense`)
- Every declared `device.method` capability tagged `used` or `declared-unused`
- Function call DAG, topological evaluation order, and verified acyclicity

### Level 2: Computation IR (`src/ir/comp_ir.rs`)
Represents structured tensor and scalar computations with explicit scope lifetimes:
- Every `t2` tensor read/write lowers to explicit `T2_LOAD<t2>` / `T2_STORE<t2>` nodes
- Records each variable's scope depth, type, and register-only (`0 B`) vs stack footprint
- Preserves structured `FOR`, `IF`, `PAR`, `CALL`, and `CAP_CALL` boundaries for exact RAM accounting

### Level 3: Machine IR (`src/ir/machine_ir.rs`)
Assigns concrete static memory slot offsets and materializes safety traps:
- Sequential scopes reuse offset space; `par` places the right branch immediately after the left branch's peak offset so their footprints physically sum
- Emits explicit `ALLOC_FRAME`, `ZERO_SLOT`, `TRAP_BOUNDS`, `TRAP_OVERFLOW`, `TRAP_DIV_ZERO`, `T2_UNPACK`, `T2_PACK`, and `PAR_SUM_BARRIER` ops

## Bootstrap-to-Self-Hosting Plan

1. **Stage 0 (v0.1, current):** Pure-Rust compiler (`azaab`) compiles `.azb` → hardened C99 → native/WASM.
2. **Stage 1 (v0.2-v0.3):** Add fixed-capacity arena buffers, `.azm` zero-copy weight mapping, string slices, and richer control flow required to write compiler passes in `.azb`.
3. **Stage 2 (v1.0):** Rewrite the lexer, parser, semantic verifier, 3-level IR, RAM prover, and backend in `.azb` itself, compiled by Stage 0 into `azaab-stage1`. Verify deterministic fixed-point reproducibility (`azaab-stage1` compiles itself to identical output).
