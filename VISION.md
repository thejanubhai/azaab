# AZAAB Vision & Design Manifesto

**Author:** Sheikh Muhammad Amir Arsalan Ullah Chishti
**Project:** AZAAB (`https://github.com/thejanubhai/azaab`, `https://azaab.org`)
**License:** Apache 2.0

## The Problem

Computing hardware got far faster over the past two decades, yet running intelligent software still depends on renting remote GPUs, installing gigabytes of dependencies, and shipping user data off-device. At the same time, billions of CPUs already sit idle in older laptops, phones, routers, Raspberry Pis, and low-cost CCTV microcontrollers.

Existing languages do not solve this gap:

- **Rust** gives memory safety and ownership, but has no compile-time ceiling on RAM, Flash, or worst-case ops, and no native types for sub-byte ternary weights, Flash-paged tensors, or hyperdimensional vectors.
- **Blood** (Anomaly, 2026) improves incremental feedback loops and typed effects for AI coding agents, but still depends on LLVM and treats AI models as external libraries assuming normal RAM.
- **Rattle** (Anthropic, 2026) uses dependent types and a proof assistant (`AnTT`) to verify functional correctness down to x86-64 AVX2 Linux bytes, but targets 64-bit servers and desktops rather than microcontrollers, Flash streaming, or ternary AI compute.

## The AZAAB Approach

AZAAB treats **physical hardware limits** as first-class language declarations and lets the compiler make kernel and layout decisions automatically:

1. **Physics Budgets (`budget ram`, `budget flash`, `budget ops`):** Every module states its exact Data RAM ceiling, and can also bound Flash ROM size and worst-case CPU operation count. If a program can exceed a declared limit, compilation fails before anything runs.
2. **Automatic Kernel Selection (T-MAC LUT vs SWAR):** Drawn from Microsoft Research's *T-MAC: CPU Renaissance via Table Lookup for Low-Bit LLM Deployment on Edge* (EuroSys 2025). Packed `I2_S` ternary bytes hold 4 weights each (`{-1, 0, +1}`). For any group of 4 activations, a 256-entry `i32` lookup table turns 4 weights into 1 array read and 1 add. The compiler automatically selects T-MAC LUT for multi-row dense matrices where table construction amortizes, and SWAR 32-weight zero-byte skipping for small or ultra-sparse layers.
3. **Compile-Time-Proved Flash Streaming (`StreamTensor`):** Drawn from *LLM in a Flash* (Apple) and *PowerInfer-2*. A model larger than physical SRAM streams contiguous row chunks from `.azm` Flash/SSD storage through a fixed double-buffered scratchpad (`chunk_rows * ceil(cols / 4)` bytes) whose RAM cost is proven statically inside `budget ram`.
4. **Native Hyperdimensional Computing (`Hyper[N]`):** Binary hypervectors (`bind = XOR`, `permute = rotate`, `similarity = popcount`) let low-cost CCTV and IoT chips learn anomalies in one shot using pure bitwise integer ops and a few hundred bytes of RAM.
5. **Zero-Heap Hardening & Capability Gates:** No `malloc`, `calloc`, `realloc`, or `free` in generated C99, and no dynamic growth in the `.azbc` VM. Undeclared device or network calls fail at compile time and are blocked again by the VM capability allowlist at runtime.
6. **AI Like the Internet (Mesh Layer Planning):** A single verified model can be partitioned into checksum-verified `.azbc` layer capsules across heterogeneous devices (LAN phones/laptops first, internet relay nodes later) so idle hardware pools RAM safely without trusting peers with OS access.

## Honest Scope

A ₹250 microcontroller with 512 KB SRAM cannot run a 70B conversational model at high token rates because SPI Flash bandwidth imposes hard physical limits. What AZAAB proves and ships is concrete:

- Sub-millisecond ternary and hyperdimensional inference and tiny on-device training on everyday CPUs with zero GPU.
- Deterministic execution of models strictly larger than Data RAM via verified sequential Flash streaming.
- Safe, checksum-verified partitioning of multi-layer models across multiple small devices over LAN or wider networks.

Every benchmark in this repository comes straight from `azaab bench` on real binaries.
