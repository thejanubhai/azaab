# Contributing to AZAAB

Thank you for helping build open, verifiable, local-first software and AI tooling.

## Developer Certificate of Origin (DCO)

All commits must include a DCO sign-off confirming you have the right to contribute the work under Apache 2.0:

```bash
git commit -s -m "describe your change"
```

## Engineering Standards

- **Zero External Dependencies:** `Cargo.toml` must remain pure Rust `std` only.
- **Cross-Platform:** Changes must pass on both Linux (`ubuntu-latest`) and Windows (`windows-latest`).
- **No Placeholders or Fake Benchmarks:** Every reported byte count or measurement must come directly from compiler output.
- **Tests Required:** Bug fixes and new compiler checks must include focused tests in `tests/`.

## Before Opening a Pull Request

Run the full verification suite locally:

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --verbose
cargo build --release
```

## Playground Parity

Changes to language syntax, RAM-budget equations, or diagnostic messages should be mirrored in `site/playground.js` so the live browser playground on `azaab.org` stays accurate to `src/`.
