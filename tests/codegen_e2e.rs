use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn azaab_bin() -> &'static str {
    env!("CARGO_BIN_EXE_azaab")
}

fn find_host_c_compiler() -> Option<PathBuf> {
    for tool in ["clang", "gcc"] {
        if Command::new(tool)
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
        {
            return Some(PathBuf::from(tool));
        }
    }
    if cfg!(windows) {
        for p in [
            r"C:\Program Files\LLVM\bin\clang.exe",
            r"C:\Program Files (x86)\LLVM\bin\clang.exe",
            r"C:\msys64\ucrt64\bin\gcc.exe",
            r"C:\msys64\mingw64\bin\gcc.exe",
            r"C:\mingw64\bin\gcc.exe",
        ] {
            let path = PathBuf::from(p);
            if path.exists() {
                return Some(path);
            }
        }
    }
    None
}

fn temp_dir(label: &str) -> PathBuf {
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir =
        std::env::temp_dir().join(format!("azaab_e2e_{}_{}_{}", label, std::process::id(), id));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn emits_hardened_c99_with_zero_heap_and_traps() {
    let dir = temp_dir("c99");
    let c_path = dir.join("bitnet.c");

    let out = Command::new(azaab_bin())
        .args([
            "build",
            "examples/bitnet.azb",
            "--target",
            "c99",
            "-o",
            c_path.to_str().unwrap(),
        ])
        .output()
        .expect("run azaab build --target c99");

    assert!(
        out.status.success(),
        "c99 build failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let c_src = fs::read_to_string(&c_path).expect("read generated C99");

    // Zero heap allocation invariant
    for forbidden in ["malloc", "calloc", "realloc", "free("] {
        assert!(
            !c_src.contains(forbidden),
            "generated C99 must never contain `{}`",
            forbidden
        );
    }

    // Hardened runtime safety helpers
    for helper in [
        "azb_idx(",
        "azb_add_i32(",
        "azb_sub_i32(",
        "azb_mul_i32(",
        "azb_div_i32(",
        "azb_t2_get(",
        "azb_t2_set(",
        "azb_argmax_i32(",
        "AZAAB TRAP:",
    ] {
        assert!(
            c_src.contains(helper),
            "generated C99 missing safety helper `{}`",
            helper
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn e2e_native_execution() {
    if find_host_c_compiler().is_none() {
        eprintln!("skipping e2e_native_execution: no clang/gcc toolchain found");
        return;
    }

    // 1. Run examples/bitnet.azb and verify exit 0 + [board.show] 0
    let run_out = Command::new(azaab_bin())
        .args(["run", "examples/bitnet.azb"])
        .output()
        .expect("run bitnet.azb");
    assert!(
        run_out.status.success(),
        "bitnet.azb run failed:\n{}",
        String::from_utf8_lossy(&run_out.stderr)
    );
    let stdout = String::from_utf8_lossy(&run_out.stdout);
    assert!(
        stdout.contains("[board.show] 0"),
        "expected `[board.show] 0`, got:\n{}",
        stdout
    );

    // 2. Deliberately out-of-bounds tensor access must trap with non-zero exit and AZAAB TRAP on stderr
    let dir = temp_dir("oob");
    let oob_path = dir.join("oob.azb");
    fs::write(
        &oob_path,
        r#"
budget ram = 128 B
device board {
    fn show(x: i32)
}
fn main() {
    let buf: Tensor[i32, 4] = zeros()
    let bad: i32 = buf[9]
    board.show(bad)
}
"#,
    )
    .expect("write oob.azb");

    let oob_out = Command::new(azaab_bin())
        .args(["run", oob_path.to_str().unwrap()])
        .output()
        .expect("run oob.azb");
    assert!(!oob_out.status.success(), "OOB access must exit non-zero");
    let oob_stderr = String::from_utf8_lossy(&oob_out.stderr);
    assert!(
        oob_stderr.contains("AZAAB TRAP") && oob_stderr.contains("out of bounds"),
        "expected bounds trap on stderr, got:\n{}",
        oob_stderr
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn check_json_output_is_structured() {
    let out = Command::new(azaab_bin())
        .args(["check", "examples/bitnet.azb", "--json"])
        .output()
        .expect("run check --json");
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("\"ok\":true"));
    assert!(stdout.contains("\"peak_data_bytes\":240"));
    assert!(stdout.contains("\"budget_bytes\":512"));
    assert!(stdout.contains("\"flash_const_bytes\":1960"));
}
