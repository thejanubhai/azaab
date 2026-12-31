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
        std::env::temp_dir().join(format!("azaab_vm_{}_{}_{}", label, std::process::id(), id));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn compiles_and_executes_azbc_bytecode_without_c_compiler() {
    let dir = temp_dir("azbc");
    let azbc_path = dir.join("bitnet.azbc");

    let build = Command::new(azaab_bin())
        .args([
            "build",
            "examples/bitnet.azb",
            "--target",
            "azbc",
            "-o",
            azbc_path.to_str().unwrap(),
        ])
        .output()
        .expect("build azbc");
    assert!(
        build.status.success(),
        "azbc build failed:\n{}",
        String::from_utf8_lossy(&build.stderr)
    );
    let build_stdout = String::from_utf8_lossy(&build.stdout);
    assert!(build_stdout.contains("emitted AZAAB bytecode:"));
    assert!(build_stdout.contains("checksum (FNV-1a):"));

    // Inspect binary metadata
    let inspect = Command::new(azaab_bin())
        .args(["inspect", azbc_path.to_str().unwrap()])
        .output()
        .expect("inspect azbc");
    assert!(inspect.status.success());
    let insp_out = String::from_utf8_lossy(&inspect.stdout);
    assert!(insp_out.contains("AZBC1 bytecode module"));
    assert!(insp_out.contains("ram_budget    : 512 B"));
    assert!(insp_out.contains("FNV-1a verified"));

    // Execute directly in AZAAB's zero-heap VM
    let exec = Command::new(azaab_bin())
        .args(["exec", azbc_path.to_str().unwrap()])
        .output()
        .expect("exec azbc");
    assert!(
        exec.status.success(),
        "azbc exec failed:\n{}",
        String::from_utf8_lossy(&exec.stderr)
    );
    let exec_out = String::from_utf8_lossy(&exec.stdout);
    assert!(
        exec_out.contains("[board.show] 0"),
        "expected `[board.show] 0`, got:\n{}",
        exec_out
    );

    // Tamper with a single byte in the bytecode payload -> checksum must reject!
    let mut raw = fs::read(&azbc_path).expect("read azbc");
    let last = raw.len() - 1;
    raw[last] ^= 0xFF;
    fs::write(&azbc_path, &raw).expect("write tampered azbc");

    let tampered = Command::new(azaab_bin())
        .args(["exec", azbc_path.to_str().unwrap()])
        .output()
        .expect("exec tampered azbc");
    assert!(
        !tampered.status.success(),
        "tampered .azbc must be rejected"
    );
    let err = String::from_utf8_lossy(&tampered.stderr);
    assert!(
        err.contains("checksum mismatch"),
        "expected checksum mismatch, got:\n{}",
        err
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn vm_runs_real_packed_azm_and_mulfree_tdot() {
    let dir = temp_dir("tdot");
    let azm_path = dir.join("w.azm");
    let azb_path = dir.join("cls.azb");

    // Pack real 4x8 ternary demo weights into .azm
    let pack = Command::new(azaab_bin())
        .args([
            "pack",
            "demo",
            "-o",
            azm_path.to_str().unwrap(),
            "--dtype",
            "t2",
            "--shape",
            "4,8",
        ])
        .output()
        .expect("pack demo azm");
    assert!(
        pack.status.success(),
        "pack failed:\n{}",
        String::from_utf8_lossy(&pack.stderr)
    );

    // Program activates indices where (k + 2) % 7 == 0 -> row 2 has strongest match!
    fs::write(
        &azb_path,
        r#"
budget ram = 256 B
const W: Tensor[t2, 4, 8] = load("w.azm")
device board {
    fn show(digit: u32)
}
fn main() {
    let mut x: Tensor[t2, 8] = zeros()
    let mut scores: Tensor[i32, 4] = zeros()
    x[5] = 1
    for i in 0..4 {
        scores[i] = tdot(W, i, &x)
    }
    board.show(argmax(&scores))
}
"#,
    )
    .expect("write cls.azb");

    // Run on AZAAB VM
    let vm_out = Command::new(azaab_bin())
        .args(["run", azb_path.to_str().unwrap(), "--backend", "vm"])
        .output()
        .expect("run vm");
    assert!(
        vm_out.status.success(),
        "vm run failed:\n{}",
        String::from_utf8_lossy(&vm_out.stderr)
    );
    let vm_stdout = String::from_utf8_lossy(&vm_out.stdout);
    assert!(
        vm_stdout.contains("[board.show] 2"),
        "expected row 2 match from real .azm weights, got:\n{}",
        vm_stdout
    );

    // Benchmark outputs real measured timing & sparsity stats
    let bench = Command::new(azaab_bin())
        .args(["bench", azb_path.to_str().unwrap(), "--iters", "10"])
        .output()
        .expect("bench");
    assert!(bench.status.success());
    let bench_out = String::from_utf8_lossy(&bench.stdout);
    assert!(bench_out.contains("AZAAB VM Benchmark"));
    assert!(bench_out.contains("ternary tdot"));
    assert!(bench_out.contains("mul-free sparsity"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn vm_traps_oob_and_div_zero() {
    let dir = temp_dir("vm_traps");
    let oob_path = dir.join("oob.azb");
    fs::write(
        &oob_path,
        r#"
budget ram = 128 B
fn main() {
    let buf: Tensor[i32, 4] = zeros()
    let _x: i32 = buf[9]
}
"#,
    )
    .unwrap();
    let out = Command::new(azaab_bin())
        .args(["run", oob_path.to_str().unwrap(), "--backend", "vm"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("AZAAB TRAP") && err.contains("out of bounds"),
        "got:\n{}",
        err
    );

    let divz_path = dir.join("divz.azb");
    fs::write(
        &divz_path,
        r#"
budget ram = 128 B
fn main() {
    let d: i32 = 0
    let _r: i32 = 42 / d
}
"#,
    )
    .unwrap();
    let out2 = Command::new(azaab_bin())
        .args(["run", divz_path.to_str().unwrap(), "--backend", "vm"])
        .output()
        .unwrap();
    assert!(!out2.status.success());
    let err2 = String::from_utf8_lossy(&out2.stderr);
    assert!(
        err2.contains("AZAAB TRAP") && err2.contains("division by zero"),
        "got:\n{}",
        err2
    );

    let _ = fs::remove_dir_all(&dir);
}
