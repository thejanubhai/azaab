use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn azaab_bin() -> &'static str {
    env!("CARGO_BIN_EXE_azaab")
}

fn temp_dir(label: &str) -> PathBuf {
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir =
        std::env::temp_dir().join(format!("azaab_azm_{}_{}_{}", label, std::process::id(), id));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn packs_quantizes_verifies_and_rejects_corrupt_azm() {
    let dir = temp_dir("pack");
    let csv_path = dir.join("weights.csv");
    let azm_path = dir.join("weights.azm");

    // Raw i8 values -> should auto-quantize to 1.58-bit t2 (AbsMean) packing 4 weights/byte!
    fs::write(&csv_path, "120, -110, 5, -3, 95, -88, 0, 100").unwrap();

    let pack = Command::new(azaab_bin())
        .args([
            "pack",
            csv_path.to_str().unwrap(),
            "-o",
            azm_path.to_str().unwrap(),
            "--dtype",
            "t2",
            "--shape",
            "2,4",
        ])
        .output()
        .unwrap();
    assert!(
        pack.status.success(),
        "pack failed:\n{}",
        String::from_utf8_lossy(&pack.stderr)
    );
    let out = String::from_utf8_lossy(&pack.stdout);
    assert!(out.contains("AZM1 model file"));
    assert!(out.contains("payload       : 2 B (4.00x smaller than i8)"));
    assert!(out.contains("FNV-1a verified"));

    // Shape mismatch in .azb must fail compile-time verification!
    let bad_shape = dir.join("bad_shape.azb");
    fs::write(
        &bad_shape,
        r#"
budget ram = 128 B
const W: Tensor[t2, 3, 4] = load("weights.azm")
fn main() {
    let _v: t2 = W[0, 0]
}
"#,
    )
    .unwrap();
    let check_bad = Command::new(azaab_bin())
        .args(["check", bad_shape.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!check_bad.status.success());
    let err = String::from_utf8_lossy(&check_bad.stderr);
    assert!(
        err.contains("shape mismatch"),
        "expected shape mismatch, got:\n{}",
        err
    );

    // Corrupt a payload byte -> FNV-1a checksum must reject at compile time!
    let mut bytes = fs::read(&azm_path).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 0x01;
    fs::write(&azm_path, &bytes).unwrap();

    let insp = Command::new(azaab_bin())
        .args(["inspect", azm_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!insp.status.success());
    let insp_err = String::from_utf8_lossy(&insp.stderr);
    assert!(insp_err.contains("checksum mismatch"), "got:\n{}", insp_err);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn arena_liveness_coloring_reuses_dead_buffers() {
    let dir = temp_dir("arena");
    let azb = dir.join("pipeline.azb");
    fs::write(
        &azb,
        r#"
budget ram = 512 B
device out {
    fn show(x: i32)
}
fn main() {
    let mut stage1: Tensor[i8, 128] = zeros()
    stage1[0] = 7
    let a: i32 = i32(stage1[0])

    let mut stage2: Tensor[i8, 128] = zeros()
    stage2[0] = i8(a)
    out.show(i32(stage2[0]))
}
"#,
    )
    .unwrap();

    let check = Command::new(azaab_bin())
        .args(["check", azb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        check.status.success(),
        "check failed:\n{}",
        String::from_utf8_lossy(&check.stderr)
    );
    let stdout = String::from_utf8_lossy(&check.stdout);
    assert!(
        stdout.contains("saved 128 B automatically"),
        "expected arena to reuse stage1's 128 B slot for stage2, got:\n{}",
        stdout
    );

    let ir = Command::new(azaab_bin())
        .args(["ir", azb.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(ir.status.success());
    let ir_out = String::from_utf8_lossy(&ir.stdout);
    assert!(ir_out.contains("=== STATIC SCRATCHPAD ARENA (LIVENESS COLORING) ==="));
    assert!(ir_out.contains("[REUSES slot of `stage1`]"));

    let _ = fs::remove_dir_all(&dir);
}
