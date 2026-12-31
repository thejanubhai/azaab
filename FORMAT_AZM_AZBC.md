# AZAAB Native Binary Formats (`AZM1` & `AZBC1`)

To eliminate reliance on external ecosystems (Python pickle, PyTorch `.pt`, safetensors, LLVM bitcode, or third-party runtimes), AZAAB defines two minimal, auditable, FNV-1a integrity-checked binary formats implemented in pure Rust `std`.

---

## 1. `.azm` (`AZM1`): Native Model Weight Container

Used by `const W: Tensor[...] = load("model.azm")`, created with `azaab pack`, and inspected with `azaab inspect`.

### Binary Layout (little-endian, 8-byte aligned for zero-copy `mmap`)

| Byte Offset | Size | Field | Description |
| :--- | :--- | :--- | :--- |
| `0..4` | 4 B | `magic` | ASCII `AZM1` |
| `4..6` | 2 B | `version` | `u16 = 1` |
| `6` | 1 B | `dtype` | `1=t2 (I2_S)`, `2=i8`, `3=i32`, `4=u32`, `5=f32`, `6=f16`, `7=bool` |
| `7` | 1 B | `rank` | `u8` (`1..=8`) |
| `8..16` | 8 B | `payload_len` | `u64` exact byte length of payload |
| `16..24` | 8 B | `checksum` | `u64` FNV-1a checksum over payload |
| `24..24+rank*8` | `rank × 8` B | `dims` | Dimension sizes (`u64` each, must be `> 0`) |
| `..aligned(8)` | 0-7 B | `pad` | Zero padding to 8-byte boundary |
| `payload..` | `payload_len` B | `data` | Raw little-endian bytes (`I2_S` 4 weights/byte for `t2`) |

### Security & Integrity Checks on Load
1. Rejects bad magic, unsupported version, rank outside `1..=8`, or zero dimension.
2. Recomputes exact expected payload size (`ceil(count / 4)` for `t2`).
3. Verifies FNV-1a 64-bit checksum and rejects any flipped or tampered byte.
4. For `t2` payloads, scans every 2-bit slot and rejects illegal encoding `11`.
5. At compile time, verifies exact `dtype` and `shape` match against the `.azb` `const` declaration.

### AbsMean 1.58-bit Quantization (`azaab pack`)
When packing signed integer CSV weights with `--dtype t2`, AZAAB automatically applies BitNet b1.58 AbsMean thresholding (`threshold = max(1, mean(|x|) / 2)`), mapping values to `{-1, 0, +1}` and packing 4 weights per byte (**4× smaller than `i8`**).

---

## 2. `.azbc` (`AZBC1`): Portable Bytecode

Compiled directly by `azaab build <file.azb> --target azbc` and executed by AZAAB's own zero-heap sandboxed VM (`azaab exec <file.azbc>` or `azaab run <file.azb> --backend vm`). **No C compiler (`clang`/`gcc`) required.**

### Binary Layout (little-endian)

| Byte Offset | Size | Field | Description |
| :--- | :--- | :--- | :--- |
| `0..4` | 4 B | `magic` | ASCII `AZBC` |
| `4..6` | 2 B | `version` | `u16 = 1` |
| `6..8` | 2 B | `flags` | `u16 = 0` |
| `8..16` | 8 B | `checksum` | `u64` FNV-1a checksum over body |
| `16..` | variable | `body` | Budget metadata, constant pool (embedded verified `.azm` payloads), capability allowlist table, function table, and trap-safe opcodes |

### Runtime VM Guarantees (`src/vm.rs`)
- Allocates a **single fixed RAM buffer** sized to the program's budget/frame ceiling, with no dynamic growth during execution.
- Enforces the **capability allowlist** at runtime (even a tampered call cannot invoke undeclared I/O).
- Traps loudly (`AZAAB TRAP: ...`) on out-of-bounds tensor indexing, `i32` overflow, division/remainder by zero, invalid `t2` codes (`11`), or Flash write attempts.
- Executes `Op::TdotMulFree` natively: **zero multiplications** and automatic **zero-skipping** on sparse `0` ternary weights.
