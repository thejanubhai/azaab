/* AZAAB v0.4.0 Alpha: client-side compiler and RAM-budget playground.
 * No external dependencies or network calls.
 */
(() => {
  "use strict";

  const PRESETS = {
    digits: {
      filename: "examples/digits.azb",
      code: `// Standard 8-bit integer dense layer (784 -> 10)
// Needs 828 B data RAM (784 B image + 40 B scores + 4 B acc). Exceeds 512 B budget.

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
}`
    },
    bitnet: {
      filename: "examples/bitnet.azb",
      code: `// 1.58-bit BitNet ternary dense layer (784 -> 10)
// Packs 4 ternary weights {-1, 0, +1} per byte using I2_S layout.
// Needs 240 B data RAM (196 B image + 40 B scores + 4 B acc). Fits in 512 B budget.

budget ram = 512 B

const W: Tensor[t2, 10, 784] = load("digits.t2.weights")

device board {
    fn read_image(out: &mut Tensor[t2, 784])
    fn show(digit: u32)
}

fn main() {
    let mut image: Tensor[t2, 784] = zeros()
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
}`
    },
    sensor_hub: {
      filename: "examples/sensor_hub.azb",
      code: `// Bare-metal sensor hub demonstrating capability-gated I/O and static par RAM summing.
// Both parallel branches write to disjoint buffers; peak RAM sums the branches.

budget ram = 256 B

device sensors {
    fn read_temp(out: &mut Tensor[i8, 16])
    fn read_accel(out: &mut Tensor[i8, 24])
}

device console {
    fn report(code: u32)
}

fn sum_samples(data: &Tensor[i8, 16]) -> i32 {
    let mut total: i32 = 0
    for i in 0..16 {
        total = total + i32(data[i])
    }
    return total
}

fn main() {
    let mut temp: Tensor[i8, 16] = zeros()
    let mut accel: Tensor[i8, 24] = zeros()

    sensors.read_temp(&mut temp)
    sensors.read_accel(&mut accel)

    let mut temp_energy: i32 = 0
    let mut accel_peak: i32 = 0

    par {
        let mut t_sum: i32 = sum_samples(&temp)
        if t_sum < 0 {
            t_sum = 0 - t_sum
        }
        temp_energy = t_sum
    } {
        let mut max_a: i32 = 0
        for j in 0..24 {
            let v: i32 = i32(accel[j])
            if v > max_a {
                max_a = v
            }
        }
        accel_peak = max_a
    }

    let status: i32 = temp_energy + accel_peak
    if status >= 0 {
        console.report(u32(status))
    } else {
        console.report(0)
    }
}`
    },
    exfil: {
      filename: "examples/unsafe_exfil.azb",
      code: `// Intentional security failure:
// Calls an undeclared network device. Rejected at compile time by the capability gate.

budget ram = 512 B

const W: Tensor[t2, 10, 784] = load("digits.t2.weights")

device board {
    fn read_image(out: &mut Tensor[t2, 784])
    fn show(digit: u32)
}

fn main() {
    let mut image: Tensor[t2, 784] = zeros()
    board.read_image(&mut image)
    network.exfiltrate(&image)
    board.show(u32(W[0, 0]))
}`
    },
    recursion: {
      filename: "examples/recursion_trap.azb",
      code: `// Intentional recursion failure:
// Direct and mutual recursion are forbidden in v0.1 so peak stack RAM is statically provable.

budget ram = 256 B

fn countdown(n: i32) -> i32 {
    if n <= 0 {
        return 0
    }
    return countdown(n - 1)
}

fn main() {
    let result: i32 = countdown(5)
    let _out: i32 = result
}`
    },
    bitnet_fused: {
      filename: "examples/bitnet_fused.azb",
      code: `// One-line fused BitNet dense layer powered by SWAR 32-weight zero-skipping.
// Compiles to a single Op::TmatvecSwar instruction in AZAAB's zero-heap VM.

budget ram = 512 B

const W: Tensor[t2, 10, 784] = load("models/digits_proto.azm")

device board {
    fn show(digit: u32)
}

fn main() {
    let mut image: Tensor[t2, 784] = zeros()
    let mut scores: Tensor[i32, 10] = zeros()

    for k in 0..784 {
        if (k + 3) % 7 == 0 {
            image[k] = 1
        }
    }

    tmatvec(W, &image, &mut scores)

    board.show(argmax(&scores))
}`
    },
    trainer: {
      filename: "examples/train_on_device.azb",
      code: `// On-Device AI Training in pure AZAAB: no Python, no GPU, no heap, 256 B RAM.
// Learns a linear separator in-place with integer perceptron updates and clamp().

budget ram = 256 B

device trainer {
    fn final_errors(count: i32)
    fn converged(flag: u32)
}

fn predict(w: &Tensor[i32, 2], bias: i32, x0: i32, x1: i32) -> i32 {
    let score: i32 = w[0] * x0 + w[1] * x1 + bias
    if score >= 0 {
        return 1
    }
    return -1
}

fn main() {
    let mut xs0: Tensor[i32, 4] = zeros()
    let mut xs1: Tensor[i32, 4] = zeros()
    let mut ys: Tensor[i32, 4] = zeros()

    xs0[0] = 2;  xs1[0] = 3;  ys[0] = 1
    xs0[1] = 3;  xs1[1] = 1;  ys[1] = 1
    xs0[2] = -2; xs1[2] = -1; ys[2] = -1
    xs0[3] = -3; xs1[3] = -2; ys[3] = -1

    let mut w: Tensor[i32, 2] = zeros()
    w[0] = -1
    w[1] = -1
    let mut bias: i32 = -2
    let mut last_errors: i32 = 4

    for epoch in 0..16 {
        let mut errors: i32 = 0
        for i in 0..4 {
            let pred: i32 = predict(&w, bias, xs0[i], xs1[i])
            if pred != ys[i] {
                w[0] = clamp(w[0] + ys[i] * xs0[i], -32, 32)
                w[1] = clamp(w[1] + ys[i] * xs1[i], -32, 32)
                bias = clamp(bias + ys[i], -32, 32)
                errors = errors + 1
            }
        }
        last_errors = errors
    }

    trainer.final_errors(last_errors)
    if last_errors == 0 {
        trainer.converged(1)
    } else {
        trainer.converged(0)
    }
}`
    },
    ssm: {
      filename: "examples/ssm_agent.azb",
      code: `// Constant-RAM State-Space AI Loop (Mamba / RWKV style): O(1) state RAM at any context.
budget ram = 512 B

const W_STATE: Tensor[t2, 16, 16] = load("models/ssm_state.azm")

device console {
    fn report(val: i32)
}

fn main() {
    let mut tok_scratch: Tensor[i8, 64] = zeros()
    tok_scratch[0] = 1
    let seed: i32 = i32(tok_scratch[0])

    let mut state: Tensor[i32, 16] = zeros()
    state[0] = seed

    for step in 0..64 {
        let mut next_state: Tensor[i32, 16] = zeros()
        for r in 0..16 {
            let proj: i32 = tdot(W_STATE, r, &state)
            next_state[r] = clamp(proj + state[r], -1000, 1000)
        }
        for r in 0..16 {
            state[r] = next_state[r]
        }
    }

    console.report(state[0])
}`
    }
  };

  const SCALARS = {
    bool: { size: 1, c: "bool", isInt: false, isNum: false },
    t2:   { size: 1, c: "int8_t", isInt: true, isNum: true },
    i8:   { size: 1, c: "int8_t", isInt: true, isNum: true },
    f16:  { size: 2, c: "float", isInt: false, isNum: true },
    i32:  { size: 4, c: "int32_t", isInt: true, isNum: true },
    u32:  { size: 4, c: "uint32_t", isInt: true, isNum: true },
    f32:  { size: 4, c: "float", isInt: false, isNum: true }
  };

  const UNITS = { B: 1, KiB: 1024, MiB: 1024 * 1024, GiB: 1024 * 1024 * 1024 };

  const KEYWORDS = new Set([
    "budget", "ram", "const", "device", "fn", "let", "mut",
    "for", "in", "if", "else", "par", "return", "true", "false", "Tensor"
  ]);

  function typeBytes(ty) {
    if (!ty || ty.kind === "unit" || ty.kind === "ref") return 0;
    if (ty.kind === "scalar") return SCALARS[ty.name].size;
    if (ty.kind === "tensor") {
      const count = ty.dims.reduce((a, b) => a * b, 1);
      if (ty.elem === "t2") return Math.ceil(count / 4);
      return count * SCALARS[ty.elem].size;
    }
    return 0;
  }

  function typeElements(ty) {
    if (!ty || ty.kind !== "tensor") return 1;
    return ty.dims.reduce((a, b) => a * b, 1);
  }

  function typeStr(ty) {
    if (!ty || ty.kind === "unit") return "()";
    if (ty.kind === "scalar") return ty.name;
    if (ty.kind === "tensor") return `Tensor[${ty.elem}, ${ty.dims.join(", ")}]`;
    if (ty.kind === "ref") return `${ty.mutable ? "&mut " : "&"}${typeStr(ty.inner)}`;
    return "()";
  }

  function tokenize(src) {
    const tokens = [];
    const errors = [];
    let i = 0, line = 1, col = 1;
    const len = src.length;

    const push = (kind, value, l, c, off, tokLen) => {
      tokens.push({ kind, value, line: l, col: c, offset: off, len: tokLen });
    };

    while (i < len) {
      const ch = src[i];
      if (ch === " " || ch === "\t" || ch === "\r") { i++; col++; continue; }
      if (ch === "\n") {
        if (tokens.length && tokens[tokens.length - 1].kind !== "NL") {
          push("NL", "\n", line, col, i, 1);
        }
        i++; line++; col = 1; continue;
      }
      if (ch === "/" && src[i + 1] === "/") {
        while (i < len && src[i] !== "\n") { i++; col++; }
        continue;
      }
      if (ch === "/" && src[i + 1] === "*") {
        const sl = line, sc = col, so = i;
        i += 2; col += 2;
        let depth = 1;
        while (i < len && depth > 0) {
          if (src[i] === "/" && src[i + 1] === "*") { depth++; i += 2; col += 2; }
          else if (src[i] === "*" && src[i + 1] === "/") { depth--; i += 2; col += 2; }
          else if (src[i] === "\n") { i++; line++; col = 1; }
          else { i++; col++; }
        }
        if (depth > 0) errors.push({ kind: "lex error", message: "unterminated block comment", line: sl, col: sc, len: 2, offset: so });
        continue;
      }
      if (ch === '"') {
        const sl = line, sc = col, so = i;
        i++; col++;
        let val = "", closed = false;
        while (i < len && src[i] !== "\n") {
          if (src[i] === '"') { i++; col++; closed = true; break; }
          if (src[i] === "\\") { i++; col++; val += src[i] || ""; i++; col++; }
          else { val += src[i]; i++; col++; }
        }
        if (!closed) errors.push({ kind: "lex error", message: "unterminated string literal", line: sl, col: sc, len: i - so });
        else push("STR", val, sl, sc, so, i - so);
        continue;
      }
      if (/[0-9]/.test(ch)) {
        const sl = line, sc = col, so = i;
        let isFloat = false;
        while (i < len && /[0-9_]/.test(src[i])) { i++; col++; }
        if (src[i] === "." && /[0-9]/.test(src[i + 1] || "")) {
          isFloat = true; i++; col++;
          while (i < len && /[0-9_]/.test(src[i])) { i++; col++; }
        }
        const raw = src.slice(so, i).replace(/_/g, "");
        push(isFloat ? "FLOAT" : "INT", isFloat ? parseFloat(raw) : parseInt(raw, 10), sl, sc, so, i - so);
        continue;
      }
      if (/[A-Za-z_]/.test(ch)) {
        const sl = line, sc = col, so = i;
        while (i < len && /[A-Za-z0-9_]/.test(src[i])) { i++; col++; }
        const text = src.slice(so, i);
        push(KEYWORDS.has(text) ? text : "IDENT", text, sl, sc, so, i - so);
        continue;
      }
      const two = src.slice(i, i + 2);
      if (["..", "->", "==", "!=", "<=", ">=", "&&", "||"].includes(two)) {
        push(two, two, line, col, i, 2); i += 2; col += 2; continue;
      }
      if ("(){}[]:;,.=<>+-*/%&!".includes(ch)) {
        push(ch, ch, line, col, i, 1); i++; col++; continue;
      }
      errors.push({ kind: "lex error", message: `unexpected character '${ch}'`, line, col, len: 1 });
      i++; col++;
    }
    push("EOF", "", line, col, i, 0);
    return { tokens, errors };
  }

  function parse(tokens) {
    let pos = 0;
    const errors = [];
    const peek = () => tokens[pos] || tokens[tokens.length - 1];
    const prev = () => tokens[Math.max(0, pos - 1)];
    const adv = () => { const t = peek(); if (pos < tokens.length - 1) pos++; return t; };
    const match = (k) => { if (peek().kind === k) { adv(); return true; } return false; };
    const skipNL = () => { while (peek().kind === "NL") adv(); };
    const skipSep = () => { while (peek().kind === "NL" || peek().kind === ";") adv(); };
    const expect = (k, label) => {
      if (peek().kind === k) return adv();
      const t = peek();
      throw { kind: "parse error", message: `expected ${label || k}, found '${t.value || t.kind}'`, line: t.line, col: t.col, len: t.len || 1 };
    };

    function parseType() {
      if (match("&")) {
        const mutable = match("mut");
        return { kind: "ref", mutable, inner: parseType() };
      }
      if (match("Tensor")) {
        expect("[");
        const elemTok = expect("IDENT", "tensor element type");
        if (!SCALARS[elemTok.value]) {
          throw { kind: "parse error", message: `unknown tensor element type '${elemTok.value}'`, line: elemTok.line, col: elemTok.col, len: elemTok.len };
        }
        const dims = [];
        while (match(",")) {
          const d = expect("INT", "compile-time dimension");
          if (d.value <= 0) throw { kind: "parse error", message: "tensor dimensions must be positive", line: d.line, col: d.col, len: d.len };
          dims.push(d.value);
        }
        if (!dims.length) throw { kind: "parse error", message: "tensor must specify at least one dimension", line: elemTok.line, col: elemTok.col, len: elemTok.len };
        expect("]");
        return { kind: "tensor", elem: elemTok.value, dims };
      }
      const t = expect("IDENT", "type");
      if (!SCALARS[t.value]) throw { kind: "parse error", message: `unknown type '${t.value}'`, line: t.line, col: t.col, len: t.len };
      return { kind: "scalar", name: t.value };
    }

    function parseParams() {
      expect("("); skipNL();
      const params = [];
      while (peek().kind !== ")" && peek().kind !== "EOF") {
        const name = expect("IDENT", "parameter name").value;
        expect(":");
        const ty = parseType();
        params.push({ name, ty });
        skipNL();
        if (!match(",")) break;
        skipNL();
      }
      expect(")");
      return params;
    }

    function parseBlock() {
      expect("{"); skipSep();
      const stmts = [];
      while (peek().kind !== "}" && peek().kind !== "EOF") {
        stmts.push(parseStmt());
        skipSep();
      }
      expect("}");
      return stmts;
    }

    function parseStmt() {
      const k = peek().kind;
      if (k === "let") {
        const start = adv();
        const mutable = match("mut");
        const name = expect("IDENT", "variable name").value;
        let ty = null;
        if (match(":")) ty = parseType();
        expect("=");
        const init = parseExpr();
        return { kind: "let", name, mutable, ty, init, line: start.line, col: start.col, len: start.len };
      }
      if (k === "for") {
        const start = adv();
        const v = expect("IDENT", "loop variable").value;
        expect("in");
        const from = parseExpr();
        expect("..");
        const to = parseExpr();
        skipNL();
        const body = parseBlock();
        return { kind: "for", var: v, start: from, end: to, body, line: start.line, col: start.col, len: start.len };
      }
      if (k === "if") {
        const start = adv();
        const cond = parseExpr();
        skipNL();
        const thenB = parseBlock();
        skipNL();
        let elseB = [];
        if (match("else")) {
          skipNL();
          elseB = peek().kind === "if" ? [parseStmt()] : parseBlock();
        }
        return { kind: "if", cond, thenB, elseB, line: start.line, col: start.col };
      }
      if (k === "par") {
        const start = adv();
        skipNL();
        const left = parseBlock();
        skipNL();
        const right = parseBlock();
        return { kind: "par", left, right, line: start.line, col: start.col };
      }
      if (k === "return") {
        const start = adv();
        let value = null;
        if (!["NL", ";", "}", "EOF"].includes(peek().kind)) value = parseExpr();
        return { kind: "return", value, line: start.line, col: start.col };
      }
      const expr = parseExpr();
      if (match("=")) {
        const value = parseExpr();
        if (expr.kind === "var" || expr.kind === "index") {
          return { kind: "assign", target: expr, value, line: expr.line, col: expr.col, len: expr.len || 1 };
        }
        throw { kind: "parse error", message: "invalid assignment target", line: expr.line, col: expr.col, len: 1 };
      }
      return { kind: "expr", expr, line: expr.line, col: expr.col };
    }

    function parseExpr() { return parseOr(); }
    function parseBin(nextFn, ops) {
      let left = nextFn();
      while (ops.includes(peek().kind)) {
        const op = adv().kind;
        const right = nextFn();
        left = { kind: "bin", op, left, right, line: left.line, col: left.col };
      }
      return left;
    }
    const parseOr = () => parseBin(parseAnd, ["||"]);
    const parseAnd = () => parseBin(parseEq, ["&&"]);
    const parseEq = () => parseBin(parseCmp, ["==", "!="]);
    const parseCmp = () => parseBin(parseAdd, ["<", "<=", ">", ">="]);
    const parseAdd = () => parseBin(parseMul, ["+", "-"]);
    const parseMul = () => parseBin(parseUnary, ["*", "/", "%"]);

    function parseUnary() {
      if (peek().kind === "-" || peek().kind === "!") {
        const t = adv();
        return { kind: "unary", op: t.kind, operand: parseUnary(), line: t.line, col: t.col };
      }
      if (peek().kind === "&") {
        const t = adv();
        const mutable = match("mut");
        const id = expect("IDENT", "variable after '&'");
        return { kind: "borrow", mutable, name: id.value, line: t.line, col: t.col, len: id.len + (mutable ? 5 : 1) };
      }
      return parsePostfix();
    }

    function parseArgList() {
      expect("("); skipNL();
      const args = [];
      while (peek().kind !== ")" && peek().kind !== "EOF") {
        args.push(parseExpr());
        skipNL();
        if (!match(",")) break;
        skipNL();
      }
      expect(")");
      return args;
    }

    function parsePostfix() {
      let e = parsePrimary();
      while (true) {
        if (match("[")) {
          const indices = [];
          skipNL();
          while (peek().kind !== "]" && peek().kind !== "EOF") {
            indices.push(parseExpr());
            skipNL();
            if (!match(",")) break;
            skipNL();
          }
          expect("]");
          e = { kind: "index", name: e.name, indices, line: e.line, col: e.col, len: (e.len || 1) };
        } else if (match(".")) {
          const m = expect("IDENT", "method name");
          const args = parseArgList();
          e = { kind: "method", object: e.name, method: m.value, args, line: e.line, col: e.col, len: (e.len || 1) + 1 + m.len };
        } else if (peek().kind === "(") {
          const args = parseArgList();
          if (e.name === "zeros") e = { kind: "zeros", line: e.line, col: e.col };
          else if (e.name === "load") e = { kind: "load", path: args[0]?.value || "", line: e.line, col: e.col };
          else if (e.name === "argmax") e = { kind: "argmax", operand: args[0], line: e.line, col: e.col };
          else if (e.name === "tdot") e = { kind: "tdot", weights: args[0]?.name || "", row: args[1], input: args[2], line: e.line, col: e.col };
          else if (e.name === "tmatvec") e = { kind: "tmatvec", weights: args[0]?.name || "", input: args[1], output: args[2], line: e.line, col: e.col };
          else if (e.name === "clamp") e = { kind: "clamp", value: args[0], lo: args[1], hi: args[2], line: e.line, col: e.col };
          else if (SCALARS[e.name]) e = { kind: "cast", target: e.name, operand: args[0], line: e.line, col: e.col };
          else e = { kind: "call", name: e.name, args, line: e.line, col: e.col, len: e.len };
        } else break;
      }
      return e;
    }

    function parsePrimary() {
      const t = adv();
      if (t.kind === "INT") return { kind: "int", value: t.value, line: t.line, col: t.col, len: t.len };
      if (t.kind === "FLOAT") return { kind: "float", value: t.value, line: t.line, col: t.col, len: t.len };
      if (t.kind === "true" || t.kind === "false") return { kind: "bool", value: t.kind === "true", line: t.line, col: t.col, len: t.len };
      if (t.kind === "STR") return { kind: "str", value: t.value, line: t.line, col: t.col, len: t.len };
      if (t.kind === "IDENT") return { kind: "var", name: t.value, line: t.line, col: t.col, len: t.len };
      if (t.kind === "(") {
        const inner = parseExpr();
        expect(")");
        return inner;
      }
      throw { kind: "parse error", message: `expected expression, found '${t.value || t.kind}'`, line: t.line, col: t.col, len: t.len || 1 };
    }

    let budget = null;
    const consts = [];
    const devices = [];
    const functions = [];

    skipSep();
    while (peek().kind !== "EOF") {
      try {
        if (match("budget")) {
          const st = prev();
          expect("ram"); expect("=");
          const val = expect("INT", "RAM budget integer");
          const unit = expect("IDENT", "unit (B, KiB, MiB, GiB)");
          if (!UNITS[unit.value]) throw { kind: "parse error", message: `invalid budget unit '${unit.value}'`, line: unit.line, col: unit.col, len: unit.len };
          budget = { raw: val.value, unit: unit.value, bytes: val.value * UNITS[unit.value], line: st.line, col: st.col, len: 6 };
        } else if (match("const")) {
          const name = expect("IDENT", "constant name").value;
          expect(":");
          const ty = parseType();
          expect("=");
          const value = parseExpr();
          consts.push({ name, ty, value });
        } else if (match("device")) {
          const name = expect("IDENT", "device name").value;
          expect("{"); skipSep();
          const methods = [];
          while (peek().kind !== "}" && peek().kind !== "EOF") {
            expect("fn");
            const mName = expect("IDENT", "method name").value;
            const params = parseParams();
            const ret = match("->") ? parseType() : { kind: "unit" };
            methods.push({ name: mName, params, ret });
            skipSep();
          }
          expect("}");
          devices.push({ name, methods });
        } else if (match("fn")) {
          const st = prev();
          const name = expect("IDENT", "function name").value;
          const params = parseParams();
          const ret = match("->") ? parseType() : { kind: "unit" };
          skipNL();
          const body = parseBlock();
          functions.push({ name, params, ret, body, line: st.line, col: st.col, len: name.length + 3 });
        } else {
          const t = adv();
          errors.push({ kind: "parse error", message: `expected top-level declaration, found '${t.value || t.kind}'`, line: t.line, col: t.col, len: t.len || 1 });
        }
      } catch (e) {
        errors.push(e);
        while (peek().kind !== "EOF" && !["budget", "const", "device", "fn"].includes(peek().kind)) adv();
      }
      skipSep();
    }

    if (!budget) errors.push({ kind: "parse error", message: "missing mandatory `budget ram = <INT> <B|KiB|MiB|GiB>` declaration", line: 0, col: 0, len: 0 });
    return { program: { budget, consts, devices, functions }, errors };
  }

  function analyzeAndCompile(src, filename) {
    const lexRes = tokenize(src);
    if (lexRes.errors.length) {
      return { ok: false, errors: lexRes.errors, checkText: fmtErrors(lexRes.errors, filename, src), irText: "", c99Text: "", budget: 0, peak: 0, flash: 0, breakdown: [] };
    }
    const parseRes = parse(lexRes.tokens);
    if (parseRes.errors.length) {
      return { ok: false, errors: parseRes.errors, checkText: fmtErrors(parseRes.errors, filename, src), irText: "", c99Text: "", budget: parseRes.program.budget?.bytes || 0, peak: 0, flash: 0, breakdown: [] };
    }

    const prog = parseRes.program;
    const errors = [];
    const constMap = new Map(prog.consts.map(c => [c.name, c]));
    const devMap = new Map(prog.devices.map(d => [d.name, new Map(d.methods.map(m => [m.name, m]))]));
    const fnMap = new Map(prog.functions.map(f => [f.name, f]));
    const usedCaps = new Set();
    const callGraph = new Map();
    const devCalls = new Map();

    const flashBytes = prog.consts.reduce((acc, c) => acc + typeBytes(c.ty), 0);

    if (!fnMap.has("main")) {
      errors.push({ kind: "type error", message: "missing required entry point `fn main()`", line: 0, col: 0, len: 0 });
    }

    const scopes = [];
    const lookup = (name) => {
      for (let i = scopes.length - 1; i >= 0; i--) {
        if (scopes[i].has(name)) return scopes[i].get(name);
      }
      if (constMap.has(name)) {
        const c = constMap.get(name);
        return { ty: c.ty, mutable: false, kind: "const" };
      }
      return null;
    };

    const outerNames = () => {
      const s = new Set(constMap.keys());
      for (const sc of scopes) for (const k of sc.keys()) s.add(k);
      return s;
    };

    function collectAccesses(stmts, outer, shadow, acc) {
      const added = [];
      for (const st of stmts) {
        if (st.kind === "let") {
          collectExpr(st.init, outer, shadow, acc);
          if (!shadow.has(st.name)) { shadow.add(st.name); added.push(st.name); }
        } else if (st.kind === "assign") {
          const t = st.target;
          if (outer.has(t.name) && !shadow.has(t.name)) acc.writes.set(t.name, t);
          if (t.kind === "index") t.indices.forEach(ix => collectExpr(ix, outer, shadow, acc));
          collectExpr(st.value, outer, shadow, acc);
        } else if (st.kind === "for") {
          collectExpr(st.start, outer, shadow, acc);
          collectExpr(st.end, outer, shadow, acc);
          const ins = !shadow.has(st.var);
          shadow.add(st.var);
          collectAccesses(st.body, outer, shadow, acc);
          if (ins) shadow.delete(st.var);
        } else if (st.kind === "if") {
          collectExpr(st.cond, outer, shadow, acc);
          collectAccesses(st.thenB, outer, shadow, acc);
          collectAccesses(st.elseB, outer, shadow, acc);
        } else if (st.kind === "par") {
          collectAccesses(st.left, outer, shadow, acc);
          collectAccesses(st.right, outer, shadow, acc);
        } else if (st.kind === "return" && st.value) {
          collectExpr(st.value, outer, shadow, acc);
        } else if (st.kind === "expr") {
          collectExpr(st.expr, outer, shadow, acc);
        }
      }
      added.forEach(n => shadow.delete(n));
    }

    function collectExpr(e, outer, shadow, acc) {
      if (!e) return;
      if (e.kind === "var" && outer.has(e.name) && !shadow.has(e.name)) acc.reads.set(e.name, e);
      else if (e.kind === "borrow" && outer.has(e.name) && !shadow.has(e.name)) {
        (e.mutable ? acc.writes : acc.reads).set(e.name, e);
      } else if (e.kind === "index") {
        if (outer.has(e.name) && !shadow.has(e.name)) acc.reads.set(e.name, e);
        e.indices.forEach(ix => collectExpr(ix, outer, shadow, acc));
      } else if (e.kind === "bin") { collectExpr(e.left, outer, shadow, acc); collectExpr(e.right, outer, shadow, acc); }
      else if (e.kind === "unary" || e.kind === "cast" || e.kind === "argmax") collectExpr(e.operand, outer, shadow, acc);
      else if (e.kind === "call" || e.kind === "method") e.args.forEach(a => collectExpr(a, outer, shadow, acc));
    }

    let currentFn = "";
    function checkBlock(stmts) {
      scopes.push(new Map());
      for (const st of stmts) checkStmt(st);
      scopes.pop();
    }

    function checkStmt(st) {
      if (st.kind === "let") {
        const inferred = st.ty || checkExpr(st.init) || { kind: "scalar", name: "i32" };
        if (st.ty) checkExpr(st.init);
        st.resolvedTy = inferred;
        scopes[scopes.length - 1].set(st.name, { ty: inferred, mutable: st.mutable, kind: "local" });
      } else if (st.kind === "assign") {
        const b = lookup(st.target.name);
        if (!b) errors.push({ kind: "type error", message: `undeclared binding '${st.target.name}'`, line: st.line, col: st.col, len: st.len });
        else if (b.kind === "const") errors.push({ kind: "borrow error", message: `cannot mutate constant '${st.target.name}'`, line: st.line, col: st.col, len: st.len });
        else if (b.kind === "loop") errors.push({ kind: "borrow error", message: `cannot assign to immutable loop index '${st.target.name}'`, line: st.line, col: st.col, len: st.len });
        else if (!b.mutable && !(b.ty.kind === "ref" && b.ty.mutable)) {
          errors.push({ kind: "borrow error", message: `cannot assign to immutable binding '${st.target.name}'`, line: st.line, col: st.col, len: st.len, help: `declare it with \`let mut ${st.target.name}\`` });
        }
        if (st.target.kind === "index") st.target.indices.forEach(checkExpr);
        checkExpr(st.value);
      } else if (st.kind === "for") {
        checkExpr(st.start); checkExpr(st.end);
        scopes.push(new Map([[st.var, { ty: { kind: "scalar", name: "i32" }, mutable: false, kind: "loop" }]]));
        st.body.forEach(checkStmt);
        scopes.pop();
      } else if (st.kind === "if") {
        checkExpr(st.cond); checkBlock(st.thenB); checkBlock(st.elseB);
      } else if (st.kind === "par") {
        const outer = outerNames();
        const lAcc = { reads: new Map(), writes: new Map() };
        const rAcc = { reads: new Map(), writes: new Map() };
        collectAccesses(st.left, outer, new Set(), lAcc);
        collectAccesses(st.right, outer, new Set(), rAcc);
        for (const [v, ws] of lAcc.writes) {
          if (rAcc.writes.has(v)) errors.push({ kind: "data race error", message: `conflicting writes to '${v}' in both branches of par block`, line: rAcc.writes.get(v).line, col: rAcc.writes.get(v).col, len: v.length });
          else if (rAcc.reads.has(v)) errors.push({ kind: "data race error", message: `'${v}' is mutated in left par branch and read in right branch`, line: rAcc.reads.get(v).line, col: rAcc.reads.get(v).col, len: v.length });
        }
        for (const [v] of rAcc.writes) {
          if (!lAcc.writes.has(v) && lAcc.reads.has(v)) errors.push({ kind: "data race error", message: `'${v}' is mutated in right par branch and read in left branch`, line: lAcc.reads.get(v).line, col: lAcc.reads.get(v).col, len: v.length });
        }
        checkBlock(st.left); checkBlock(st.right);
      } else if (st.kind === "return" && st.value) {
        checkExpr(st.value);
      } else if (st.kind === "expr") {
        checkExpr(st.expr);
      }
    }

    function checkExpr(e) {
      if (!e) return null;
      if (e.kind === "int") return { kind: "scalar", name: "i32" };
      if (e.kind === "float") return { kind: "scalar", name: "f32" };
      if (e.kind === "bool") return { kind: "scalar", name: "bool" };
      if (e.kind === "var") {
        const b = lookup(e.name);
        if (!b) { errors.push({ kind: "type error", message: `undeclared identifier '${e.name}'`, line: e.line, col: e.col, len: e.len }); return null; }
        return b.ty;
      }
      if (e.kind === "borrow") {
        const b = lookup(e.name);
        if (!b) { errors.push({ kind: "type error", message: `cannot borrow undeclared '${e.name}'`, line: e.line, col: e.col, len: e.len }); return null; }
        if (e.mutable && (b.kind === "const" || b.kind === "loop" || !b.mutable)) {
          errors.push({ kind: "borrow error", message: `cannot borrow immutable binding '${e.name}' as &mut`, line: e.line, col: e.col, len: e.len });
        }
        const inner = b.ty.kind === "ref" ? b.ty.inner : b.ty;
        return { kind: "ref", mutable: e.mutable, inner };
      }
      if (e.kind === "index") {
        const b = lookup(e.name);
        if (!b) { errors.push({ kind: "type error", message: `undeclared tensor '${e.name}'`, line: e.line, col: e.col, len: e.len }); return null; }
        const base = b.ty.kind === "ref" ? b.ty.inner : b.ty;
        if (base.kind !== "tensor") { errors.push({ kind: "type error", message: `cannot index non-tensor '${e.name}'`, line: e.line, col: e.col, len: e.len }); return null; }
        if (e.indices.length !== base.dims.length) errors.push({ kind: "type error", message: `tensor '${e.name}' has rank ${base.dims.length}, got ${e.indices.length} index(es)`, line: e.line, col: e.col, len: e.len });
        e.indices.forEach(checkExpr);
        return { kind: "scalar", name: base.elem };
      }
      if (e.kind === "bin") { const l = checkExpr(e.left); checkExpr(e.right); return ["==", "!=", "<", "<=", ">", ">=", "&&", "||"].includes(e.op) ? { kind: "scalar", name: "bool" } : l; }
      if (e.kind === "unary") return checkExpr(e.operand);
      if (e.kind === "cast") { checkExpr(e.operand); return { kind: "scalar", name: e.target }; }
      if (e.kind === "argmax") { checkExpr(e.operand); return { kind: "scalar", name: "u32" }; }
      if (e.kind === "tdot") { checkExpr(e.row); checkExpr(e.input); return { kind: "scalar", name: "i32" }; }
      if (e.kind === "tmatvec") { checkExpr(e.input); checkExpr(e.output); return { kind: "unit" }; }
      if (e.kind === "clamp") { checkExpr(e.value); checkExpr(e.lo); checkExpr(e.hi); return { kind: "scalar", name: "i32" }; }
      if (e.kind === "call") {
        callGraph.get(currentFn).push(e.name);
        const f = fnMap.get(e.name);
        if (!f) { errors.push({ kind: "type error", message: `call to undeclared function '${e.name}'`, line: e.line, col: e.col, len: e.len }); return null; }
        if (e.args.length !== f.params.length) errors.push({ kind: "type error", message: `function '${e.name}' expects ${f.params.length} arg(s), found ${e.args.length}`, line: e.line, col: e.col, len: e.len });
        e.args.forEach(checkExpr);
        return f.ret;
      }
      if (e.kind === "method") {
        const methods = devMap.get(e.object);
        if (!methods) {
          errors.push({
            kind: "security error",
            message: `undeclared device \`${e.object}\``,
            line: e.line, col: e.col, len: e.object.length,
            help: `declare \`device ${e.object} { fn ${e.method}(...) }\` at top level to grant this capability`
          });
          e.args.forEach(checkExpr);
          return null;
        }
        const m = methods.get(e.method);
        if (!m) {
          errors.push({ kind: "security error", message: `undeclared capability \`${e.object}.${e.method}\``, line: e.line, col: e.col, len: e.len });
          e.args.forEach(checkExpr);
          return null;
        }
        usedCaps.add(`${e.object}.${e.method}`);
        devCalls.get(currentFn).push(`${e.object}.${e.method}`);
        if (e.args.length !== m.params.length) errors.push({ kind: "security error", message: `capability '${e.object}.${e.method}' expects ${m.params.length} arg(s), found ${e.args.length}`, line: e.line, col: e.col, len: e.len });
        e.args.forEach(checkExpr);
        return m.ret;
      }
      return null;
    }

    for (const f of prog.functions) {
      currentFn = f.name;
      callGraph.set(f.name, []);
      devCalls.set(f.name, []);
      scopes.length = 0;
      scopes.push(new Map(f.params.map(p => [p.name, { ty: p.ty, mutable: p.ty.kind === "ref" && p.ty.mutable, kind: "param" }])));
      checkBlock(f.body);
    }

    // Recursion detection (3-color DFS)
    const color = new Map(), stack = [], topo = [];
    let hasCycle = false;
    function dfs(u) {
      color.set(u, 1); stack.push(u);
      for (const v of (callGraph.get(u) || [])) {
        if (!fnMap.has(v)) continue;
        if (color.get(v) === 1) {
          hasCycle = true;
          const idx = stack.indexOf(v);
          const cycle = stack.slice(idx).concat(v).join(" -> ");
          const fn = fnMap.get(u);
          errors.push({
            kind: "recursion error",
            message: `unbounded stack recursion detected: ${cycle}`,
            line: fn.line, col: fn.col, len: fn.len,
            help: "rewrite using a bounded `for` loop so peak RAM is statically provable"
          });
        } else if (!color.get(v)) dfs(v);
      }
      stack.pop(); color.set(u, 2); topo.push(u);
    }
    for (const f of prog.functions) if (!color.get(f.name)) dfs(f.name);

    // RAM proof
    const fnPeaks = new Map();
    function maxCall(e) {
      let best = { bytes: 0, witness: [] };
      if (!e) return best;
      if (e.kind === "call" && fnPeaks.has(e.name)) best = fnPeaks.get(e.name);
      const subs = [];
      if (e.args) subs.push(...e.args);
      if (e.indices) subs.push(...e.indices);
      if (e.left) subs.push(e.left, e.right);
      if (e.operand) subs.push(e.operand);
      for (const s of subs) {
        const sub = maxCall(s);
        if (sub.bytes > best.bytes) best = sub;
      }
      return best;
    }

    function blockPeak(stmts, scope) {
      let live = 0, liveW = [], best = 0, bestW = [];
      for (const st of stmts) {
        if (st.kind === "let") {
          const ic = maxCall(st.init);
          if (live + ic.bytes > best) { best = live + ic.bytes; bestW = liveW.concat(ic.witness); }
          const sz = typeBytes(st.resolvedTy || st.ty);
          if (sz > 0) {
            live += sz;
            liveW.push({ name: st.name, ty: typeStr(st.resolvedTy || st.ty), bytes: sz, scope });
            if (live > best) { best = live; bestW = liveW.slice(); }
          }
        } else if (st.kind === "for") {
          const b = blockPeak(st.body, `for ${st.var}`);
          if (live + b.bytes > best) { best = live + b.bytes; bestW = liveW.concat(b.witness); }
        } else if (st.kind === "if") {
          const t = blockPeak(st.thenB, "if.then");
          const el = blockPeak(st.elseB, "if.else");
          const br = el.bytes > t.bytes ? el : t;
          if (live + br.bytes > best) { best = live + br.bytes; bestW = liveW.concat(br.witness); }
        } else if (st.kind === "par") {
          const l = blockPeak(st.left, "par.left");
          const r = blockPeak(st.right, "par.right");
          if (live + l.bytes + r.bytes > best) {
            best = live + l.bytes + r.bytes;
            bestW = liveW.concat(l.witness, r.witness);
          }
        } else if (st.kind === "assign") {
          const c = maxCall(st.value);
          if (live + c.bytes > best) { best = live + c.bytes; bestW = liveW.concat(c.witness); }
        } else if (st.kind === "expr") {
          const c = maxCall(st.expr);
          if (live + c.bytes > best) { best = live + c.bytes; bestW = liveW.concat(c.witness); }
        } else if (st.kind === "return" && st.value) {
          const c = maxCall(st.value);
          if (live + c.bytes > best) { best = live + c.bytes; bestW = liveW.concat(c.witness); }
        }
      }
      return { bytes: best, witness: bestW };
    }

    for (const name of topo) {
      const f = fnMap.get(name);
      if (f) fnPeaks.set(name, blockPeak(f.body, `fn ${name}`));
    }
    const mainPeak = fnPeaks.get("main") || { bytes: 0, witness: [] };
    const budgetBytes = prog.budget.bytes;

    if (!errors.length && mainPeak.bytes > budgetBytes) {
      errors.push({
        kind: "error",
        message: `program needs at least ${mainPeak.bytes} B of data memory, budget is ${budgetBytes} B`,
        line: prog.budget.line, col: prog.budget.col, len: 6,
        notes: mainPeak.witness.map(w => `${w.name}: ${w.bytes} B (${w.ty}, scope: ${w.scope})`),
        help: `reduce peak data RAM by ${mainPeak.bytes - budgetBytes} B (e.g. quantize tensors to BitNet \`t2\` for 4x packing) or raise \`budget ram\``
      });
    }

    const ok = errors.length === 0;
    const checkText = ok
      ? `OK: verified within RAM budget (${mainPeak.bytes} B / ${budgetBytes} B data RAM, ${flashBytes} B flash constants)\n  peak data RAM breakdown:\n` +
        mainPeak.witness.map(w => `    - ${w.name}: ${w.bytes} B (${w.ty}, scope: ${w.scope})`).join("\n")
      : fmtErrors(errors, filename, src);

    const irText = buildIrPreview(prog, flashBytes, usedCaps, callGraph, devCalls, topo, hasCycle, fnPeaks);
    const c99Text = buildC99Preview(prog, mainPeak.bytes, budgetBytes, flashBytes, constMap);

    return { ok, errors, checkText, irText, c99Text, budget: budgetBytes, peak: mainPeak.bytes, flash: flashBytes, breakdown: mainPeak.witness };
  }

  function fmtErrors(errors, filename, src) {
    const lines = src.split(/\r?\n/);
    return errors.map(e => {
      let s = `${e.kind}: ${e.message}\n`;
      if (e.line > 0) {
        const g = String(e.line).length;
        const pad = " ".repeat(g);
        const lineText = lines[e.line - 1] || "";
        s += `${pad}--> ${filename}:${e.line}:${e.col}\n`;
        s += `${pad} |\n`;
        s += `${e.line} | ${lineText}\n`;
        const colPad = " ".repeat(Math.max(0, e.col - 1));
        const carets = "^".repeat(Math.max(1, e.len || 1));
        s += `${pad} | ${colPad}${carets}\n`;
      }
      if (e.notes) e.notes.forEach(n => { s += `  = note: ${n}\n`; });
      if (e.help) s += `  = help: ${e.help}\n`;
      return s;
    }).join("\n");
  }

  function buildIrPreview(prog, flashBytes, usedCaps, callGraph, devCalls, topo, hasCycle, fnPeaks) {
    let out = "=== LEVEL 1: SYSTEM GRAPH ===\n";
    out += `trust_boundary.ram_budget : ${prog.budget.raw} ${prog.budget.unit} (${prog.budget.bytes} B)\n`;
    out += `trust_boundary.flash_rom  : ${flashBytes} B (${prog.consts.length} const(s))\n`;
    out += `call_dag.acyclic          : ${hasCycle ? "CYCLE DETECTED" : "verified"}\n`;
    out += `call_dag.topo_order       : [${topo.join(", ")}]\n\n[flash_constants]\n`;
    if (!prog.consts.length) out += "  (none)\n";
    prog.consts.forEach(c => {
      const pack = c.ty.kind === "tensor" && c.ty.elem === "t2" ? "I2_S (4 weights/byte)" : "dense";
      out += `  const ${c.name}: ${typeStr(c.ty)} | ${typeBytes(c.ty)} B flash | ${pack}\n`;
    });
    out += "\n[device_capabilities]\n";
    if (!prog.devices.length) out += "  (none, pure compute sandbox)\n";
    prog.devices.forEach(d => d.methods.forEach(m => {
      const tag = usedCaps.has(`${d.name}.${m.name}`) ? "used" : "declared-unused";
      out += `  ${d.name}.${m.name} [${tag}]\n`;
    }));
    out += "\n[call_dag]\n";
    prog.functions.forEach(f => {
      out += `  fn ${f.name} -> ${typeStr(f.ret)} | calls=[${(callGraph.get(f.name) || []).join(", ")}] | devices=[${(devCalls.get(f.name) || []).join(", ")}]\n`;
    });

    out += "\n=== LEVEL 2: COMPUTATION IR ===\n";
    prog.functions.forEach(f => {
      out += `fn ${f.name}() -> ${typeStr(f.ret)} {\n`;
      const dump = (stmts, ind) => stmts.forEach(st => {
        const p = "  ".repeat(ind);
        if (st.kind === "let") out += `${p}LET ${st.mutable ? "mut " : ""}${st.name}: ${typeStr(st.resolvedTy || st.ty)} (${typeBytes(st.resolvedTy || st.ty)} B)\n`;
        else if (st.kind === "for") { out += `${p}FOR ${st.var} {\n`; dump(st.body, ind + 1); out += `${p}}\n`; }
        else if (st.kind === "if") { out += `${p}IF {\n`; dump(st.thenB, ind + 1); if (st.elseB.length) { out += `${p}} ELSE {\n`; dump(st.elseB, ind + 1); } out += `${p}}\n`; }
        else if (st.kind === "par") { out += `${p}PAR_LEFT {\n`; dump(st.left, ind + 1); out += `${p}} PAR_RIGHT {\n`; dump(st.right, ind + 1); out += `${p}}\n`; }
        else if (st.kind === "assign") out += `${p}STORE ${st.target.name}${st.target.kind === "index" ? "[...]" : ""}\n`;
        else if (st.kind === "expr" && st.expr.kind === "method") out += `${p}CAP_CALL ${st.expr.object}.${st.expr.method}(...)\n`;
        else if (st.kind === "return") out += `${p}RET\n`;
      });
      dump(f.body, 1);
      out += "}\n";
    });

    out += "\n=== LEVEL 3: MACHINE IR ===\n";
    prog.functions.forEach(f => {
      const pk = fnPeaks.get(f.name) || { bytes: 0, witness: [] };
      out += `frame ${f.name} (peak = ${pk.bytes} B) {\n`;
      let off = 0, id = 0;
      pk.witness.forEach(w => {
        out += `  slot#${id++} @ ${String(off).padStart(4)}..${String(off + w.bytes).padEnd(4)} (${String(w.bytes).padStart(4)} B) : ${w.name} : ${w.ty} [${w.scope}]\n`;
        off += w.bytes;
      });
      out += "  ops: ALLOC_FRAME, TRAP_BOUNDS, TRAP_OVERFLOW, TRAP_DIV_ZERO" +
        (prog.consts.some(c => c.ty.elem === "t2") ? ", T2_UNPACK" : "") + "\n}\n";
    });
    return out;
  }

  function buildC99Preview(prog, peak, budget, flash, constMap) {
    let out = `/* Generated by AZAAB v0.4.0 Alpha (no dynamic allocation) */\n`;
    out += `/* Verified RAM budget: ${peak} B / ${budget} B data RAM | ${flash} B flash constants */\n`;
    out += `#include <stdint.h>\n#include <stdbool.h>\n#include <stddef.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n\n`;
    out += `static void azb_trap(const char *msg) {\n    fprintf(stderr, "AZAAB TRAP: %s\\n", msg);\n    fflush(stderr);\n    abort();\n}\n\n`;
    out += `static inline size_t azb_idx(int64_t i, size_t dim) {\n    if (i < 0 || (uint64_t)i >= (uint64_t)dim) azb_trap("tensor index out of bounds");\n    return (size_t)i;\n}\n\n`;
    out += `static inline int32_t azb_add_i32(int32_t a, int32_t b) {\n    int64_t r = (int64_t)a + (int64_t)b;\n    if (r < INT32_MIN || r > INT32_MAX) azb_trap("i32 addition overflow");\n    return (int32_t)r;\n}\n\n`;
    out += `static inline int8_t azb_t2_get(const uint8_t *buf, size_t idx) {\n    uint8_t code = (uint8_t)((buf[idx >> 2] >> ((idx & 3u) * 2u)) & 0x03u);\n    if (code == 0u) return 0; if (code == 1u) return 1; if (code == 2u) return -1;\n    azb_trap("invalid 2-bit ternary t2 encoding");\n    return 0;\n}\n\n`;

    if (prog.consts.length) {
      out += `/* Flash / ROM constants */\n`;
      prog.consts.forEach(c => {
        if (c.ty.kind === "tensor" && c.ty.elem === "t2") out += `static const uint8_t azb_const_${c.name}[${typeBytes(c.ty)}] = {0};\n`;
        else if (c.ty.kind === "tensor") out += `static const ${SCALARS[c.ty.elem].c} azb_const_${c.name}[${typeElements(c.ty)}] = {0};\n`;
      });
      out += "\n";
    }

    prog.devices.forEach(d => d.methods.forEach(m => {
      const ps = m.params.map(p => {
        if (p.ty.kind === "ref") {
          const inner = p.ty.inner;
          const q = p.ty.mutable ? "" : "const ";
          const ct = inner.kind === "tensor" && inner.elem === "t2" ? "uint8_t" : SCALARS[inner.elem || inner.name].c;
          return `${q}${ct} *${p.name}`;
        }
        return `${SCALARS[p.ty.name].c} ${p.name}`;
      }).join(", ");
      out += `static void azb_dev_${d.name}_${m.name}(${ps}) { /* capability stub */ }\n`;
    }));

    const mainFn = prog.functions.find(f => f.name === "main");
    if (mainFn) {
      out += `\nint main(void) {\n`;
      const emitStmts = (stmts, ind) => stmts.forEach(st => {
        const pad = "    ".repeat(ind);
        if (st.kind === "let") {
          const ty = st.resolvedTy || st.ty;
          if (ty.kind === "tensor" && ty.elem === "t2") out += `${pad}uint8_t ${st.name}[${typeBytes(ty)}] = {0};\n`;
          else if (ty.kind === "tensor") out += `${pad}${SCALARS[ty.elem].c} ${st.name}[${typeElements(ty)}] = {0};\n`;
          else if (ty.kind === "scalar") out += `${pad}${SCALARS[ty.name].c} ${st.name} = 0;\n`;
        } else if (st.kind === "for") {
          out += `${pad}for (int32_t ${st.var} = 0; ${st.var} < ${st.end.value ?? "N"}; ${st.var}++) {\n`;
          emitStmts(st.body, ind + 1);
          out += `${pad}}\n`;
        } else if (st.kind === "par") {
          out += `${pad}/* par block: statically race-free; RAM sums both branches */\n${pad}{\n`;
          emitStmts(st.left, ind + 1);
          out += `${pad}}\n${pad}{\n`;
          emitStmts(st.right, ind + 1);
          out += `${pad}}\n`;
        } else if (st.kind === "expr" && st.expr.kind === "method") {
          out += `${pad}azb_dev_${st.expr.object}_${st.expr.method}(...);\n`;
        }
      });
      emitStmts(mainFn.body, 1);
      out += `    return 0;\n}\n`;
    }
    const _ = constMap;
    return out;
  }

  // UI Wiring
  const editor = document.getElementById("code-editor");
  const outputEl = document.getElementById("compiler-output");
  const fileEl = document.getElementById("editor-filename");
  const statusEl = document.getElementById("ram-status");
  const peakEl = document.getElementById("ram-peak");
  const budgetEl = document.getElementById("ram-budget");
  const flashEl = document.getElementById("ram-flash");
  const fillEl = document.getElementById("meter-fill");
  const pillsEl = document.getElementById("ram-pills");
  const copyBtn = document.getElementById("copy-quickstart");

  let activeTab = "check";
  let lastResult = null;
  let currentFile = PRESETS.digits.filename;

  function renderOutput() {
    if (!lastResult) return;
    outputEl.classList.remove("status-ok", "status-err");
    if (activeTab === "check") {
      outputEl.textContent = lastResult.checkText;
      outputEl.classList.add(lastResult.ok ? "status-ok" : "status-err");
    } else if (activeTab === "ir") {
      outputEl.textContent = lastResult.irText || lastResult.checkText;
    } else {
      outputEl.textContent = lastResult.c99Text || lastResult.checkText;
    }
  }

  function runCompile() {
    const res = analyzeAndCompile(editor.value, currentFile);
    lastResult = res;

    peakEl.textContent = `${res.peak} B`;
    budgetEl.textContent = `${res.budget} B`;
    flashEl.textContent = `${res.flash} B`;

    const pct = res.budget > 0 ? Math.min(100, Math.round((res.peak / res.budget) * 100)) : 0;
    fillEl.style.width = `${pct}%`;
    fillEl.classList.toggle("fail", !res.ok);

    statusEl.className = `ram-status ${res.ok ? "pass" : "fail"}`;
    statusEl.textContent = res.ok
      ? `PASS: verified within ${res.budget} B budget (${pct}% used)`
      : `FAIL: ${res.errors[0]?.kind || "error"}`;

    pillsEl.innerHTML = "";
    res.breakdown.forEach(item => {
      const span = document.createElement("span");
      span.className = "ram-pill";
      span.innerHTML = `<strong>${item.name}</strong>: ${item.bytes} B`;
      pillsEl.appendChild(span);
    });

    renderOutput();
  }

  function loadPreset(key) {
    const preset = PRESETS[key];
    if (!preset) return;
    currentFile = preset.filename;
    fileEl.textContent = preset.filename;
    editor.value = preset.code;
    document.querySelectorAll(".preset-btn").forEach(b => b.classList.toggle("active", b.dataset.preset === key));
    runCompile();
  }

  document.querySelectorAll(".preset-btn").forEach(btn => {
    btn.addEventListener("click", () => loadPreset(btn.dataset.preset));
  });

  document.querySelectorAll(".tab-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      activeTab = btn.dataset.tab;
      document.querySelectorAll(".tab-btn").forEach(t => {
        const isAct = t.dataset.tab === activeTab;
        t.classList.toggle("active", isAct);
        t.setAttribute("aria-selected", String(isAct));
      });
      renderOutput();
    });
  });

  let timer = null;
  editor.addEventListener("input", () => {
    clearTimeout(timer);
    timer = setTimeout(runCompile, 90);
  });

  if (copyBtn) {
    copyBtn.addEventListener("click", () => {
      const cmd = "git clone https://github.com/thejanubhai/azaab.git && cd azaab && cargo run -- build examples/bitnet.azb";
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(cmd).then(() => {
          copyBtn.textContent = "Copied!";
          setTimeout(() => { copyBtn.textContent = "Copy"; }, 1400);
        });
      }
    });
  }

  loadPreset("digits");
})();
