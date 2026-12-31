# AZAAB Roadmap

## v0.1.0 Alpha (Shipped)
- Zero-dependency pure-Rust bootstrap compiler (`std` only)
- Mandatory `budget ram` static verifier with byte-by-byte witness breakdown
- Native 1.58-bit BitNet `t2` tensors with `I2_S` 4-weights/byte packing
- Semantic security suite: strict types, immutability, call-site aliasing, `par` data-race guard, recursion blocker, capability gate
- Inspectable 3-level IR pipeline (System Graph → Computation IR → Machine IR)
- Zero-heap hardened C99 backend with explicit bounds, overflow, div-by-zero, and `t2` traps
- Cross-platform CLI (`check`, `ir`, `build`, `run`) and CI matrix (Linux + Windows)
- Zero-bloat `azaab.org` website and offline interactive playground

## v0.2: Standalone Toolchain & Constant-RAM AI Engine (Shipped)
- **Native `.azm` (`AZM1`) binary model format** with 8-byte aligned header, `I2_S` 4-weights/byte packing, FNV-1a integrity verification, illegal-trit scan, and AbsMean `i8 -> t2` quantizer (`azaab pack` / `azaab inspect`)
- **Native `.azbc` (`AZBC1`) portable bytecode compiler & zero-heap sandboxed VM** (`azaab build --target azbc`, `azaab exec`, `azaab run --backend vm`), with no C compiler needed
- **Multiplication-free `tdot(W, row, &x)` intrinsic** with automatic zero-skip sparsity across both the VM and hardened C99 backend
- **Static Scratchpad Arena Optimizer** (`src/arena.rs`) using last-use liveness interval coloring to automatically reuse dead buffer slots
- **Real measured benchmarking CLI** (`azaab bench <file.azb> --iters N`) reporting wall-clock microseconds, VM instructions, fixed RAM arena size, and ternary zero-skip sparsity
- Added `examples/bitnet_fast.azb` (real `.azm` + `tdot`) and `examples/ssm_agent.azb` (O(1) hidden-state streaming loop)

## v0.3.0 Alpha: SWAR Kernels, Fused Ops & On-Device Training (Shipped)
- SWAR 32-weight (`u64`) & 4-weight (`u8`) zero-skip ternary kernel inside AZAAB's VM (`1.43×` real measured speedup on `bitnet_fast.azb`)
- Fused zero-allocation `tmatvec(W, &x, &mut out)` and safe `clamp(val, lo, hi)` native AI built-ins across VM & C99
- Portable `.azbc` bytecode disassembler (`azaab disasm <file.azbc>`) for full binary & capability auditing
- On-device AI training example (`examples/train_on_device.azb`) converging to `0` errors inside **72 B data RAM** in `81 µs` min
- Upgraded 8-preset offline interactive browser playground in `site/`

## v0.4.0 Alpha: Physics Budgets, T-MAC LUT, Flash Streaming, HDC & Mesh Planner (Shipped)
- Optional compile-time `budget flash` and `budget ops` resource limits alongside mandatory `budget ram`
- Compiler-compiled T-MAC 256-entry byte-lookup ternary kernel (`src/lut.rs`) with automatic SWAR vs LUT selection tuned from live benchmarks
- `StreamTensor[t2, R, C, chunk_rows]` + zero-full-load `AzmStreamReader` executing a **25,088 B** model inside **708 B** Data RAM (`examples/flash_stream_llm.azb`)
- Native Hyperdimensional Computing (`Hyper[N]`, `hbind`, `hpermute`, `hsim`, `hset`) running CCTV anomaly detection in **3 us** and **392 B RAM** (`examples/cctv_hdc.azb`)
- Privacy-first automatic Mesh Layer Planner (`azaab mesh plan demo|internet`, `MESH_SPEC.md`) preferring Local/LAN before WAN relay overflow
- Architectural manifesto (`VISION.md`) and author attribution for Sheikh Muhammad Amir Arsalan Ullah Chishti

## v0.5: Hardware SIMD & Live LAN Mesh Transport (Next)
- Hardware SIMD packed ternary kernels (ARM NEON, AVX2, WASM SIMD128)
- Live LAN capsule transport with Ed25519 signatures and redundant spot-checks
- Bounded speculative decoding with static draft/state budgets
- First-class bare-metal ARM Cortex-M, ESP32-S3 & RISC-V targets

## v1.0: Self-Hosting Compiler
- Complete compiler frontend, 3-level IR, and RAM prover rewritten in `.azb`
- Reproducible Stage 0 → Stage 1 → Stage 2 bootstrap verification
- Frozen v1.0 language & memory-budget specification
