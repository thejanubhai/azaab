<div align="center">

<img src="site/assets/logo.svg" alt="AZAAB Logo" width="110" />

# AZAAB

**Run AI anywhere. Prove your RAM before you run.**

*An open systems and AI programming language built for the hardware the world actually owns, not the data centers five corporations rent back to us.*

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-00D68F?style=flat-square)](LICENSE)
[![Release](https://img.shields.io/badge/Release-v0.4.0_Alpha-1E1B4B?style=flat-square)](https://github.com/thejanubhai/azaab/releases)
[![Zero Dependencies](https://img.shields.io/badge/Compiler_Deps-0_Crates-00D68F?style=flat-square)](Cargo.toml)
[![CI](https://img.shields.io/github/actions/workflow/status/thejanubhai/azaab/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/thejanubhai/azaab/actions)
[![Playground](https://img.shields.io/badge/Live_Playground-azaab.org-1E1B4B?style=flat-square)](https://azaab.org)

[Try the Playground](https://azaab.org) · [Vision](VISION.md) · [Language Spec](SPEC_v0.1.md) · [Binary Formats](FORMAT_AZM_AZBC.md) · [Mesh Spec](MESH_SPEC.md) · [Architecture](ARCHITECTURE.md) · [Roadmap](ROADMAP.md) · [Security](SECURITY.md)

</div>

---

## Why AZAAB Exists

Hardware got 1,000× faster over the last twenty years. Somehow, software got heavier, slower, and less reliable.

Today, running a basic intelligent app means renting GPUs by the token, shipping gigabytes of runtimes, praying your process doesn't crash with an Out-Of-Memory error at 3 AM, and sending private user data to someone else's cloud. Meanwhile, billions of people already carry capable CPUs in their pockets, on their desks, and inside tiny sensors.

**We believe intelligence should be a public tool, not a metered luxury.**

AZAAB starts from a different premise: **respect the machine, and prove your guarantees at compile time.**

1. **Software should fit where people actually live.** A budget laptop, an older phone, a Raspberry Pi, or a ₹300 microcontroller should be a first-class citizen, not an afterthought.
2. **RAM is not infinite.** Every AZAAB program declares an explicit `budget ram = ...`. If your code can exceed that limit, it does not crash in production. It refuses to compile.
3. **Local AI should be a native primitive, not a Python wrapper.** AZAAB treats 1.58-bit ternary weights (`t2`) as a built-in type, packing four neural weights into a single byte (`I2_S` layout) for CPU-first execution without GPU lock-in.
4. **Trust nothing by default.** No ambient filesystem or network access. If a program doesn't explicitly declare a `device` capability in its source, it cannot touch the outside world.

---

## See It in 10 Seconds

Declare a **512-byte** RAM budget for a 784 → 10 neural classifier layer in [`examples/digits.azb`](examples/digits.azb):

```rust
budget ram = 512 B

const W: Tensor[i8, 10, 784] = load("digits.i8.weights")

device board {
    fn read_image(out: &mut Tensor[i8, 784])
    fn show(digit: u32)
}

fn main() {
    let mut image: Tensor[i8, 784] = zeros()
    let mut scores: Tensor[i32, 10] = zeros()

    board.read_image(&mut image)

    for i in 0..10 {
        let mut acc: i32 = 0
        for j in 0..784 {
            acc = acc + i32(W[i, j]) * i32(image[j])
        }
        scores[i] = acc
    }

    board.show(argmax(&scores))
}
```

Run `azaab check examples/digits.azb`:

```text
error: program needs at least 828 B of data memory, budget is 512 B
 --> examples/digits.azb:4:1
  |
4 | budget ram = 512 B
  | ^^^^^^^^^^^^^^^^^^
  = note: image: 784 B (Tensor[i8, 784], scope: fn main)
  = note: scores: 40 B (Tensor[i32, 10], scope: fn main)
  = note: acc: 4 B (i32, scope: for i)
  = help: reduce peak data RAM by 316 B (e.g. quantize tensors to BitNet `t2` for 4x packing) or raise `budget ram`
```

No profiler. No runtime OOM. The compiler proves the exact peak RAM down to the byte and tells you who is spending it.

Now switch `i8` to AZAAB's native 1.58-bit BitNet ternary tensor `t2` ([`examples/bitnet.azb`](examples/bitnet.azb)) and run `azaab build examples/bitnet.azb`:

```text
OK: verified within RAM budget (240 B / 512 B data RAM, 1960 B flash constants)
  peak data RAM breakdown:
    - image: 196 B (Tensor[t2, 784], scope: fn main)
    - scores: 40 B (Tensor[i32, 10], scope: fn main)
    - acc: 4 B (i32, scope: for i)
emitted hardened C99: bitnet.c
built executable: bitnet
```

Same neural layer. **3.45× less Data RAM** (`828 B → 240 B`), **4× smaller Flash weights** (`7,840 B → 1,960 B`), zero heap allocations, bounds-checked, overflow-trapped, compiled to a standalone native binary.

---

## What Makes AZAAB Different

| Capability | Typical AI Stack (Python + C++) | Traditional Systems (C / C++) | **AZAAB v0.1** |
| :--- | :--- | :--- | :--- |
| **Compile-time RAM proof** | None (runtime OOM) | Manual | **Built-in (`budget ram`)** |
| **1.58-bit ternary (`t2`) tensors** | External libraries / kernels | Manual bit-packing | **Native language type** |
| **Dynamic heap bugs (UAF, leaks)** | GC / C++ extension risks | Common | **Eliminated (zero-heap)** |
| **Unbounded stack recursion** | Runtime stack overflow | Runtime stack overflow | **Rejected at compile time** |
| **Hardware / I/O security** | Full ambient access | Full ambient access | **Explicit `device` capability gate** |
| **Data-race safety in parallel code** | GIL / manual locks | Manual | **Static `par` write-disjointness** |
| **Compiler supply chain** | Hundreds of packages | Huge toolchains | **Zero external crates (`std` only)** |

### Four Pillars of the Language

* **Static RAM Proof:** Sequential scopes reuse memory (`max`); nested calls and live locals accumulate; `if`/`else` branches take `max`; `par { A } { B }` blocks sum both branches (`A + B`). Read-only `const` weights are accounted separately in Flash/ROM.
* **Native 1.58-bit BitNet (`t2`):** Ternary weights (`-1, 0, +1`) are first-class citizens packed 4-per-byte in memory (`I2_S` layout, `ceil(N / 4)` bytes), letting CPU-bound devices run dense inference without float overhead.
* **Capability-Based Security:** Code cannot touch an external interface unless the program declares a `device` capability block. Calling `network.exfiltrate(&image)` without a declared `network` device fails with a `security error` before any code is emitted.
* **Zero-Heap Hardening:** No `malloc`, `calloc`, `realloc`, or `free`, no garbage collector, no silent `i32` wraparound, and no unchecked tensor indexing. Generated C99 emits explicit traps (`azb_idx`, `azb_add_i32`, `azb_sub_i32`, `azb_mul_i32`, `azb_div_i32`, `azb_rem_i32`, `azb_t2_get`, `azb_t2_set`) that print `AZAAB TRAP:` to `stderr` and abort cleanly on fault instead of corrupting memory.

---

## Architecture: 3-Level IR Without the Bloat

Most modern compilers inherit tens of millions of lines of external infrastructure before compiling "Hello World." AZAAB keeps its core small enough for a single engineer to audit end-to-end:

```text
  .azb Source
       │
       ▼
  Lexer + Parser + Semantic & Borrow Checker
       │
       ▼
  ┌──────────────────────────────────────────────────────────┐
  │ Level 1: System Graph                                    │
  │ Trust boundary · Device capabilities · Acyclic Call DAG  │
  └──────────────────────────┬───────────────────────────────┘
                             ▼
  ┌──────────────────────────────────────────────────────────┐
  │ Level 2: Computation IR                                  │
  │ Fixed-shape tensors · Bounded loops · t2 ops · Lifetimes │
  └──────────────────────────┬───────────────────────────────┘
                             ▼
  ┌──────────────────────────────────────────────────────────┐
  │ Level 3: Machine IR                                      │
  │ Static RAM slot layout · Peak proof · Runtime trap ops   │
  └──────────────────────────┬───────────────────────────────┘
                             ▼
          Hardened Zero-Heap C99 ──► Native / WASM / MCU
```

The compiler is bootstrapped in pure Rust (`std` only, no external crates). Like early Rust (OCaml), Go (C), and Zig (C++), this gets AZAAB working on real hardware quickly while keeping a direct path to a **self-hosting compiler written in `.azb`**.

Inspect all three IR levels on any file directly from the CLI:

```bash
azaab ir examples/bitnet.azb
```

---

## Standalone Toolchain: Zero Borrowed Infrastructure

AZAAB does not depend on Python, PyTorch, safetensors, LLVM, MLIR, or even a C compiler to run local AI:

* **`.azm` (`AZM1`) Model Format (`src/azm.rs`):** 8-byte aligned binary weight container with `I2_S` 1.58-bit `t2` packing (4× smaller than `i8`), AbsMean quantization (`azaab pack`), FNV-1a 64-bit integrity checksums, illegal-trit verification, and compile-time shape/dtype checking.
* **`.azbc` (`AZBC1`) Portable Bytecode (`src/bytecode.rs`):** Compiles `.azb` + verified `.azm` weights directly into AZAAB's own compact integrity-checked bytecode with zero C compiler required (`--target azbc`).
* **Zero-Heap Sandboxed VM (`src/vm.rs`):** Runs `.azbc` inside a single fixed RAM buffer sized to the verified ceiling, enforcing the capability allowlist, bounds checks, overflow checks, and multiplication-free `tdot` execution at runtime.
* **Static Scratchpad Arena Coloring (`src/arena.rs`):** Automatically tracks last-use `[def..last_use]` lifetimes so dead buffers lend their exact RAM bytes to later tensors without modifying source code.
* **Hardened C99 Backend (`src/codegen.rs`):** Optional native/WASM codegen with real `.azm` embedding, `azb_tdot_*` helpers, and zero heap allocation (`malloc`/`free` never emitted).

Full binary layouts are specified in [FORMAT_AZM_AZBC.md](FORMAT_AZM_AZBC.md).

---

## Real Measured VM Benchmarks (No GPU, No C Compiler)

Captured directly with `azaab bench <file.azb>` on release build (`target/release/azaab.exe`, pure CPU, zero GPU):

| Example | Data RAM / Budget | Arena Saved | Flash `.azm` | Ternary Ops / Sparsity | Min / Avg Time | Output |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| [`examples/cctv_hdc.azb`](examples/cctv_hdc.azb) | **392 B** / 512 B | **8 B** | 0 B | `Hyper[512]` XOR/rotate/popcount (90 ops) | **3 µs / 3.3 µs** | `[cctv.normal_distance] 0 \| [cctv.anomaly_distance] 8 \| [cctv.alert] 1` |
| [`examples/flash_stream_llm.azb`](examples/flash_stream_llm.azb) | **708 B** / 1,024 B | 0 B | **25,088 B** (35× > RAM) | 100,352 (`stream_matvec` 4-row chunks) | **601 µs / 819.8 µs** | `[board.best_row] 5` |
| [`examples/bitnet_lut.azb`](examples/bitnet_lut.azb) | **236 B** / 512 B | 0 B | 1,960 B | 7,840 (T-MAC 256-entry LUT, `budget ops`) | **228 µs / 314.5 µs** | `[board.show] 3` |
| [`examples/train_on_device.azb`](examples/train_on_device.azb) | **72 B** / 256 B | 0 B | 0 B | Integer Perceptron (16 epochs) | **81 µs / 123.7 µs** | `[trainer.final_errors] 0 \| [trainer.converged] 1` |
| [`examples/bitnet_fast.azb`](examples/bitnet_fast.azb) | **236 B** / 512 B | 0 B | 1,960 B | 7,840 (`77.9%` zero-skips, SWAR) | **125 µs / 161.9 µs** *(was 268.9 µs pre-SWAR)* | `[board.show] 3` |
| [`examples/bitnet_fused.azb`](examples/bitnet_fused.azb) | **236 B** / 512 B | 0 B | 1,960 B | 7,840 (auto-selected SWAR for 10×784) | **131 µs / 190.0 µs** | `[board.show] 3` |
| [`examples/ssm_agent.azb`](examples/ssm_agent.azb) | **204 B** / 512 B | **64 B** (132 → 68 B) | 64 B | 16,384 (`77.3%` zero-skips) | **1,002 µs / 1,489.1 µs** | `[console.report] 1000` |

*Data-driven auto kernel selection:* `tmatvec` automatically picks **SWAR** for smaller output layers (`rows < 32`) where 256-entry LUT construction cost dominates, and **T-MAC LUT** for larger layers (`rows >= 32`) where LUT construction amortizes across outputs (for example `flash_stream_llm.azb` streaming 100,352 weights from disk in `601 µs` min inside `708 B` live Data RAM).

Every example produces byte-identical output on AZAAB's own VM (`--backend vm`) and native `clang` binaries (`--backend native`).

---

## Quickstart

**Requirements:** [Rust](https://rustup.rs) only to build the compiler, VM, disassembler, and model packer. (`clang`, `gcc`, or `emcc` are completely optional, only needed for `--target native` / `--target wasm`.)

```bash
git clone https://github.com/thejanubhai/azaab.git
cd azaab

# Run all 26 tests (security, IR, arena, AZM1, AZBC1 VM, SWAR, T-MAC LUT, StreamTensor, HDC, mesh, training, native E2E)
cargo test

# Watch the static RAM proof catch an 828 B over-budget program (exit 1)
cargo run -- check examples/digits.azb

# CCTV Hyperdimensional anomaly detector (392 B RAM, 3 us on CPU, zero floats)
cargo run -- run examples/cctv_hdc.azb --backend vm

# Stream a 25,088 B model inside 708 B of live Data RAM (35x larger than RAM!)
cargo run -- run examples/flash_stream_llm.azb --backend vm

# Automatic privacy-first mesh layer planner (LAN community + WAN overflow)
cargo run -- mesh plan demo
cargo run -- mesh plan internet

# Train an AI classifier in 72 bytes of RAM (no Python, no GPU, no heap)
cargo run -- run examples/train_on_device.azb --backend vm

# One-line fused SWAR BitNet inference (236 B / 512 B, real .azm weights)
cargo run -- run examples/bitnet_fused.azb --backend vm

# Constant-RAM Mamba/RWKV-style streaming loop (64 B O(1) hidden state, 64 B arena savings)
cargo run -- run examples/ssm_agent.azb --backend vm

# Build, inspect & disassemble AZAAB's own portable .azbc bytecode
cargo run -- build examples/bitnet_fused.azb --target azbc -o bitnet_fused.azbc
cargo run -- inspect bitnet_fused.azbc
cargo run -- disasm bitnet_fused.azbc
cargo run -- exec bitnet_fused.azbc

# Pack weights with AbsMean 1.58-bit quantization (4x smaller than i8)
cargo run -- pack demo -o my_model.azm --dtype t2 --shape 10,784
cargo run -- inspect my_model.azm

# Real measured wall-clock benchmark on AZAAB's VM
cargo run --release -- bench examples/bitnet_fast.azb --iters 500
```

No local setup right now? Test the RAM checker, 3-level IR, and C99 preview directly in your browser at **[azaab.org](https://azaab.org)** (the zero-dependency site also lives in [`site/`](site/) and works completely offline).

---

## Repository Examples

| File | What It Demonstrates | Result |
| :--- | :--- | :--- |
| [`examples/digits.azb`](examples/digits.azb) | Standard `i8` dense layer (784 → 10) | **FAIL**: `828 B > 512 B` budget |
| [`examples/bitnet.azb`](examples/bitnet.azb) | 1.58-bit BitNet `t2` dense layer (784 → 10) | **PASS**: `240 B / 512 B` RAM, `1,960 B` Flash |
| [`examples/bitnet_fast.azb`](examples/bitnet_fast.azb) | Real `.azm` weights + multiplication-free `tdot` | **PASS**: `236 B / 512 B` RAM, `[board.show] 3` |
| [`examples/bitnet_fused.azb`](examples/bitnet_fused.azb) | One-line fused SWAR `tmatvec` BitNet layer | **PASS**: `236 B / 512 B` RAM, `[board.show] 3` |
| [`examples/train_on_device.azb`](examples/train_on_device.azb) | **On-device AI training** (no Python/GPU/heap) | **PASS**: `72 B / 256 B` RAM, `0` errors converged |
| [`examples/ssm_agent.azb`](examples/ssm_agent.azb) | O(1) constant-RAM Mamba/RWKV loop + arena reuse | **PASS**: `204 B / 512 B` RAM (`64 B` saved), `[console.report] 1000` |
| [`examples/sensor_hub.azb`](examples/sensor_hub.azb) | Capability-gated sensor + `par` block summing | **PASS**: `60 B / 256 B` RAM |
| [`examples/unsafe_exfil.azb`](examples/unsafe_exfil.azb) | Undeclared `network.exfiltrate(&image)` call | **FAIL**: `security error: undeclared device` |

---

## Honest Status & Roadmap

AZAAB is early and under active construction. Here is what actually works today and what is planned next:

* **`v0.1.0 Alpha` (Shipped):** Pure-Rust zero-dep bootstrap compiler, 3-level IR, static RAM proof, native `t2` tensors, capability gates, recursion blocker, `par` race guard, hardened C99, `azaab.org` playground.
* **`v0.2.0 Alpha` (Shipped):**
  * Native `.azm` (`AZM1`) binary model format with AbsMean `i8 → t2` quantization & FNV-1a verification
  * Native `.azbc` (`AZBC1`) portable bytecode & zero-heap sandboxed VM (`exec`, `--backend vm`)
  * Multiplication-free `tdot(W, row, &x)` intrinsic with zero-skip sparsity
  * Static scratchpad arena optimizer (last-use liveness interval coloring)
  * Real wall-clock `bench`, `pack`, and `inspect` CLI tools
  * Constant-RAM SSM streaming demo (`examples/ssm_agent.azb`) & real `.azm` BitNet demo (`examples/bitnet_fast.azb`)
* **`v0.3.0 Alpha` (Shipped):**
  * **SWAR 32-weight (`u64`) zero-skip ternary kernel** (`1.43×` real speedup on `bitnet_fast.azb`: `268.9 µs → 188.5 µs`)
  * Fused zero-allocation **`tmatvec(W, &x, &mut out)`** + branchless safe **`clamp(v, lo, hi)`** built-ins across VM & C99
  * **`.azbc` bytecode disassembler (`azaab disasm`)** for full binary & capability-allowlist auditing
  * **On-device AI training in 72 bytes of RAM** ([`examples/train_on_device.azb`](examples/train_on_device.azb)), converging to `0` errors in `81 µs` min on both VM & native
  * Upgraded 8-preset interactive browser playground in [`site/`](site/)
* **`v0.4.0 Alpha` (Shipped):**
  * **Physics budgets (`budget flash`, `budget ops`)** alongside mandatory `budget ram`
  * **T-MAC style 256-entry byte-lookup ternary kernel (`src/lut.rs`)** with data-driven automatic kernel selection (`SWAR` for `rows < 32`, `LUT` for `rows >= 32`)
  * **Flash-paged `StreamTensor[t2, R, C, chunk_rows]`** + `AzmStreamReader` executing a **25,088 B** model inside **708 B** Data RAM ([`examples/flash_stream_llm.azb`](examples/flash_stream_llm.azb))
  * **Native Hyperdimensional Computing (`Hyper[N]`)** (`hbind`, `hpermute`, `hsim`, `hset`) running CCTV anomaly detection in **3 µs** and **392 B RAM** ([`examples/cctv_hdc.azb`](examples/cctv_hdc.azb))
  * **Privacy-first Mesh Layer Planner (`azaab mesh plan demo|internet`)** + formal [MESH_SPEC.md](MESH_SPEC.md)
  * Architectural manifesto [VISION.md](VISION.md) authored by Sheikh Muhammad Amir Arsalan Ullah Chishti
* **`v0.5` (Next: Direct Hardware & Live LAN Mesh Transport):**
  * Hardware SIMD kernels (ARM NEON, AVX2, WASM SIMD128)
  * Live UDP/TCP LAN capsule transport with Ed25519 signatures
  * Bounded speculative decoding + sparse MoE paging
  * First-class bare-metal ARM Cortex-M, ESP32-S3, & RISC-V targets
* **`v1.0` (Self-Hosting):**
  * The AZAAB compiler rewritten in `.azb`, verifying its own RAM budget

---

## Join the Open Effort

AZAAB is built in the open under the **Apache 2.0** license: no telemetry, no corporate gatekeeping, no paywalls.

If you are a systems programmer tired of fragile memory models, an embedded engineer fighting bloated SDKs, an AI researcher pushing local CPU inference, or someone who simply believes computing should belong to the people using it:

* Try breaking the compiler and open an [Issue](https://github.com/thejanubhai/azaab/issues).
* Propose language or IR ideas in [Discussions](https://github.com/thejanubhai/azaab/discussions).
* Read [CONTRIBUTING.md](CONTRIBUTING.md) and send a PR (all commits use DCO sign-off: `git commit -s`).

---

<div align="center">

**AZAAB** · Created by **Sheikh Muhammad Amir Arsalan Ullah Chishti** · Apache-2.0 · [Vision](VISION.md) · [Security](SECURITY.md) · [azaab.org](https://azaab.org)

*Small code. Proven memory. Open intelligence.*

</div>
