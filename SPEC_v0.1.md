# AZAAB v0.1.0 Alpha: Formal Language & Memory-Budget Specification

## 1. Module Structure

Every `.azb` compilation unit consists of top-level declarations:

```ebnf
Program     := (BudgetDecl | ConstDecl | DeviceDecl | FunctionDecl)*
BudgetDecl  := "budget" "ram" "=" INT ("B" | "KiB" | "MiB" | "GiB")
ConstDecl   := "const" IDENT ":" Type "=" Expr
DeviceDecl  := "device" IDENT "{" DeviceMethod* "}"
DeviceMethod:= "fn" IDENT "(" ParamList? ")" ("->" Type)?
FunctionDecl:= "fn" IDENT "(" ParamList? ")" ("->" Type)? Block
ParamList   := Param ("," Param)* ","?
Param       := IDENT ":" Type
```

Requirements:
- Exactly one `budget ram = ...` declaration is mandatory per module.
- An entry point `fn main()` taking 0 parameters and returning unit `()` is mandatory.
- Statements may be separated by newlines or `;`.
- Comments support `//` line comments and nestable `/* ... */` block comments.

## 2. Type System & Exact Storage Sizes

### 2.1 Scalar Types

| Type | Description | Scalar Data RAM | C99 Representation |
|---|---|---|---|
| `bool` | Boolean (`true` / `false`) | 1 B | `bool` |
| `t2` | 1.58-bit BitNet ternary (`-1, 0, +1`) | 1 B | `int8_t` |
| `i8` | Signed 8-bit integer | 1 B | `int8_t` |
| `f16` | Half-precision float | 2 B | `float` (v0.1 C99) |
| `i32` | Signed 32-bit integer | 4 B | `int32_t` |
| `u32` | Unsigned 32-bit integer | 4 B | `uint32_t` |
| `f32` | Single-precision float | 4 B | `float` |

### 2.2 Fixed-Shape Tensors

```ebnf
Type := Scalar
      | "Tensor" "[" Scalar ("," INT)+ "]"
      | "&" "mut"? Type
```

All dimensions must be positive compile-time integer literals. For a tensor with element count $N = \prod_{k} d_k$:

- **Standard element types (`bool`, `i8`, `f16`, `i32`, `u32`, `f32`):**
  $$\text{bytes}(T) = N \times \text{size}(\text{elem})$$
- **BitNet ternary `t2` (I2_S 2-bit packing, 4 elements per byte):**
  $$\text{bytes}(\text{Tensor}[t2, d_1, \dots, d_k]) = \left\lceil \frac{N}{4} \right\rceil$$

### 2.3 References

Both `&T` and `&mut T` occupy **0 extra Data RAM bytes** in static budget accounting.

## 3. I2_S Ternary Encoding (`t2`)

Within a packed `uint8_t` buffer `buf`, element index `idx` resides at byte `idx >> 2`, bit shift `(idx & 3) * 2`:

| 2-bit Code | Logical Value |
|---|---|
| `00` | `0` |
| `01` | `+1` |
| `10` | `-1` |
| `11` | **Illegal (runtime `AZAAB TRAP`)** |

Compile-time checks also reject constant integer literals outside `{-1, 0, +1}` assigned or cast to `t2`.

## 4. Statements, Expressions & Built-ins

```ebnf
Stmt := "let" "mut"? IDENT (":" Type)? "=" Expr
      | AssignTarget "=" Expr
      | "for" IDENT "in" Expr ".." Expr Block
      | "if" Expr Block ("else" (IfStmt | Block))?
      | "par" Block Block
      | "return" Expr?
      | Expr
```

Built-in functions:
- `zeros()`: zero-initializes a scalar or tensor (requires explicit target type).
- `load("path")`: declares Flash/ROM constant weights (only valid in top-level `const`).
- `argmax(&tensor)`: returns `u32` index of the maximum element in a 1D numeric tensor.
- Scalar casts: `bool(x)`, `t2(x)`, `i8(x)`, `f16(x)`, `i32(x)`, `u32(x)`, `f32(x)`.

Loop index variables declared by `for i in start..end` are immutable `i32` values modeled as **register-only (0 B Data RAM)**.

## 5. Static Memory-Budget Equations

AZAAB separates **Flash/ROM Constants** (`const` declarations) from **Data RAM** (local mutable/immutable stack allocations).

For a block $B = [s_1, s_2, \dots, s_m]$ evaluated with live bytes $L$ and bottom-up callee peaks $\text{peak}(f)$:

1. **Sequential composition (`let x: T = init`):**
   - Check initializer peak: $L + \max\text{call}(\text{init})$
   - Advance live bytes: $L' = L + \text{bytes}(T)$
   - Update block peak: $P \leftarrow \max(P, L')$
2. **Scoped block reuse:** Upon exiting `{ ... }`, `for`, `if`, or `par`, bindings declared inside drop and their bytes return to the enclosing scope (sequential scopes take `max`).
3. **Conditional (`if c { A } else { B }`):**
   $$\text{RAM}(\text{if } c\; A\;\text{else}\;B) = L + \max(\text{peak}(A), \text{peak}(B))$$
4. **Bounded loop (`for i in s..e { A }`):**
   $$\text{RAM}(\text{for}) = L + \text{peak}(A)$$
5. **Parallel block (`par { A } { B }`):**
   $$\text{RAM}(\text{par } A\; B) = L + \text{peak}(A) + \text{peak}(B)$$
6. **Function call (`f(...)`):**
   $$\text{RAM}(\text{call } f) = L + \text{peak}(f)$$

A program is accepted iff:
$$\text{peak}(\text{main}) \le \text{budget\_bytes}$$

## 6. Semantic & Security Rules

1. **Strict Type Checking:** Tensor index arity must match tensor rank; indices must be integers; function and capability signatures must match exactly. (`&mut T` may coerce to `&T` for read-only parameters.)
2. **Immutability:** Assigning to or taking `&mut` of a `const`, a `for` loop index, or a non-`mut` `let` binding is a `borrow error`.
3. **Call-Site Aliasing:** Passing the same variable as two `&mut` arguments or both `&` and `&mut` in the same call is a `borrow error`.
4. **Data-Race-Free `par`:** If variable `v` is mutated (assigned, element-stored, or passed as `&mut`) in one `par` branch and read or mutated in the sibling branch, compilation fails with `data race error`. `return` is forbidden inside `par`.
5. **Acyclic Call Graph:** Direct and mutual recursion are rejected via 3-color DFS with `recursion error`.
6. **Capability Gate:** Every `object.method(...)` call must match a top-level `device object { fn method(...) }`. Undeclared devices or methods fail with `security error`.

## 7. Runtime Trap Definitions

Generated C99 code contains zero heap calls (`malloc`, `calloc`, `realloc`, `free`) and aborts with `AZAAB TRAP: <reason>` on `stderr` upon:
- Out-of-bounds tensor indexing (`i < 0 || i >= dim`)
- Signed `i32` addition, subtraction, multiplication, or `INT32_MIN / -1` overflow
- Integer division or remainder by zero
- Invalid 2-bit `t2` code (`11`) or out-of-range pack value outside `{-1, 0, +1}`
- `argmax` on an empty tensor
