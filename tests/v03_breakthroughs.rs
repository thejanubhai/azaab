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
        std::env::temp_dir().join(format!("azaab_v03_{}_{}_{}", label, std::process::id(), id));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn tmatvec_swar_matches_tdot_on_vm_and_native() {
    let vm = Command::new(azaab_bin())
        .args(["run", "examples/bitnet_fused.azb", "--backend", "vm"])
        .output()
        .expect("run bitnet_fused vm");
    assert!(
        vm.status.success(),
        "vm failed:\n{}",
        String::from_utf8_lossy(&vm.stderr)
    );
    assert!(
        String::from_utf8_lossy(&vm.stdout).contains("[board.show] 3"),
        "expected [board.show] 3, got:\n{}",
        String::from_utf8_lossy(&vm.stdout)
    );

    let native = Command::new(azaab_bin())
        .args(["run", "examples/bitnet_fused.azb", "--backend", "native"])
        .output()
        .expect("run bitnet_fused native");
    assert!(
        native.status.success(),
        "native failed:\n{}",
        String::from_utf8_lossy(&native.stderr)
    );
    assert!(
        String::from_utf8_lossy(&native.stdout).contains("[board.show] 3"),
        "expected [board.show] 3 on native, got:\n{}",
        String::from_utf8_lossy(&native.stdout)
    );
}

#[test]
fn on_device_training_converges_in_256_bytes_on_vm_and_native() {
    let check = Command::new(azaab_bin())
        .args(["check", "examples/train_on_device.azb"])
        .output()
        .expect("check train_on_device");
    assert!(
        check.status.success(),
        "check failed:\n{}",
        String::from_utf8_lossy(&check.stderr)
    );
    let check_out = String::from_utf8_lossy(&check.stdout);
    assert!(check_out.contains("/ 256 B data RAM"));

    for backend in ["vm", "native"] {
        let out = Command::new(azaab_bin())
            .args(["run", "examples/train_on_device.azb", "--backend", backend])
            .output()
            .expect("run train_on_device");
        assert!(
            out.status.success(),
            "backend {} failed:\n{}",
            backend,
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains("[trainer.final_errors] 0") && stdout.contains("[trainer.converged] 1"),
            "backend {} did not converge:\n{}",
            backend,
            stdout
        );
    }
}

#[test]
fn disasm_audits_azbc_bytecode_and_capabilities() {
    let dir = temp_dir("disasm");
    let azbc = dir.join("fused.azbc");

    let build = Command::new(azaab_bin())
        .args([
            "build",
            "examples/bitnet_fused.azb",
            "--target",
            "azbc",
            "-o",
            azbc.to_str().unwrap(),
        ])
        .output()
        .expect("build fused.azbc");
    assert!(build.status.success());

    let dis = Command::new(azaab_bin())
        .args(["disasm", azbc.to_str().unwrap()])
        .output()
        .expect("disasm");
    assert!(dis.status.success());
    let stdout = String::from_utf8_lossy(&dis.stdout);
    assert!(stdout.contains("=== AZAAB AZBC1 DISASSEMBLY ==="));
    assert!(stdout.contains("[const_pool]"));
    assert!(stdout.contains("[capability_allowlist]"));
    // Auto kernel selector picks SWAR for 10x784 (rows < 32), LUT for rows >= 32
    assert!(stdout.contains("TmatvecSwar"));
    assert!(stdout.contains("Argmax"));
    assert!(stdout.contains("board.show"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn clamp_traps_on_inverted_bounds() {
    let dir = temp_dir("clamp");
    let path = dir.join("bad_clamp.azb");
    fs::write(
        &path,
        r#"
budget ram = 128 B
fn main() {
    let _x: i32 = clamp(5, 10, 2)
}
"#,
    )
    .unwrap();
    let out = Command::new(azaab_bin())
        .args(["run", path.to_str().unwrap(), "--backend", "vm"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("AZAAB TRAP") && err.contains("clamp lower bound exceeds upper bound"),
        "got:\n{}",
        err
    );
    let _ = fs::remove_dir_all(&dir);
}
