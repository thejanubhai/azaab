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
        std::env::temp_dir().join(format!("azaab_v04_{}_{}_{}", label, std::process::id(), id));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn tmatvec_lut_matches_swar_and_tdot_bit_exact() {
    for backend in ["vm", "native"] {
        let out = Command::new(azaab_bin())
            .args(["run", "examples/bitnet_lut.azb", "--backend", backend])
            .output()
            .expect("run bitnet_lut");
        assert!(
            out.status.success(),
            "bitnet_lut {} failed:\n{}",
            backend,
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            String::from_utf8_lossy(&out.stdout).contains("[board.show] 3"),
            "backend {} expected [board.show] 3, got:\n{}",
            backend,
            String::from_utf8_lossy(&out.stdout)
        );
    }
}

#[test]
fn stream_tensor_runs_model_larger_than_ram_budget() {
    let dir = temp_dir("stream");
    let azm = dir.join("big.azm");
    let azb = dir.join("stream.azb");

    // Pack a 64x64 ternary matrix (1024 B packed payload) and execute inside 512 B Data RAM!
    let pack = Command::new(azaab_bin())
        .args([
            "pack",
            "demo",
            "-o",
            azm.to_str().unwrap(),
            "--dtype",
            "t2",
            "--shape",
            "64,64",
        ])
        .output()
        .expect("pack big.azm");
    assert!(pack.status.success());

    fs::write(
        &azb,
        r#"
budget ram = 512 B
budget flash = 2 KiB

const BIG: StreamTensor[t2, 64, 64, 4] = load("big.azm")

device board {
    fn best_row(idx: u32)
}

fn main() {
    let mut x: Tensor[t2, 64] = zeros()
    let mut out: Tensor[i32, 64] = zeros()
    x[4] = 1
    x[11] = 1
    x[18] = 1
    stream_matvec(BIG, &x, &mut out)
    board.best_row(argmax(&out))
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
        "stream check failed:\n{}",
        String::from_utf8_lossy(&check.stderr)
    );
    let check_out = String::from_utf8_lossy(&check.stdout);
    assert!(check_out.contains("1024 B flash constants"));
    assert!(check_out.contains("/ 512 B data RAM"));

    let run = Command::new(azaab_bin())
        .args(["run", azb.to_str().unwrap(), "--backend", "vm"])
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "stream vm run failed:\n{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(String::from_utf8_lossy(&run.stdout).contains("[board.best_row]"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn hyperdimensional_cctv_detects_anomaly_in_512_bytes() {
    for backend in ["vm", "native"] {
        let out = Command::new(azaab_bin())
            .args(["run", "examples/cctv_hdc.azb", "--backend", backend])
            .output()
            .expect("run cctv_hdc");
        assert!(
            out.status.success(),
            "cctv_hdc {} failed:\n{}",
            backend,
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains("[cctv.normal_distance] 0") && stdout.contains("[cctv.alert] 1"),
            "backend {} unexpected hdc output:\n{}",
            backend,
            stdout
        );
    }
}

#[test]
fn physics_budgets_reject_flash_and_ops_overflow() {
    let dir = temp_dir("physics");

    let bad_flash = dir.join("bad_flash.azb");
    fs::write(
        &bad_flash,
        r#"
budget ram = 1 KiB
budget flash = 100 B
const W: Tensor[t2, 10, 784] = load("w.bin")
fn main() {
    let _v: t2 = W[0, 0]
}
"#,
    )
    .unwrap();
    let out1 = Command::new(azaab_bin())
        .args(["check", bad_flash.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!out1.status.success());
    assert!(String::from_utf8_lossy(&out1.stderr).contains("flash budget is 100 B"));

    let bad_ops = dir.join("bad_ops.azb");
    fs::write(
        &bad_ops,
        r#"
budget ram = 1 KiB
budget ops = 10
fn main() {
    let mut acc: i32 = 0
    for i in 0..50 {
        acc = acc + i
    }
}
"#,
    )
    .unwrap();
    let out2 = Command::new(azaab_bin())
        .args(["check", bad_ops.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!out2.status.success());
    assert!(String::from_utf8_lossy(&out2.stderr).contains("ops budget is 10 ops"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn mesh_planner_partitions_model_across_community_nodes() {
    let out = Command::new(azaab_bin())
        .args(["mesh", "plan", "demo"])
        .output()
        .expect("run azaab mesh plan demo");
    assert!(
        out.status.success(),
        "mesh plan failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("AZAAB Mesh Execution Plan"));
    assert!(stdout.contains("lan-community-mesh"));
    assert!(stdout.contains("esp32_cam_01"));
    assert!(stdout.contains("phone_android_a"));
    assert!(stdout.contains("bitnet_block_5"));
}

#[test]
fn author_metadata_present() {
    let cargo = fs::read_to_string("Cargo.toml").unwrap();
    assert!(cargo.contains("Sheikh Muhammad Amir Arsalan Ullah Chishti"));
    let license = fs::read_to_string("LICENSE").unwrap();
    assert!(license.contains("Copyright 2026 Sheikh Muhammad Amir Arsalan Ullah Chishti"));
    let vision = fs::read_to_string("VISION.md").unwrap();
    assert!(vision.contains("Sheikh Muhammad Amir Arsalan Ullah Chishti"));
}
