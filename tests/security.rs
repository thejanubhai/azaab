use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn azaab_bin() -> &'static str {
    env!("CARGO_BIN_EXE_azaab")
}

fn write_temp_azb(label: &str, code: &str) -> PathBuf {
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("azaab_sec_test_{}_{}", std::process::id(), id));
    fs::create_dir_all(&dir).expect("create temp test dir");
    let path = dir.join(format!("{}.azb", label));
    fs::write(&path, code).expect("write temp .azb");
    path
}

fn run_azaab(args: &[&str]) -> Output {
    Command::new(azaab_bin())
        .args(args)
        .output()
        .expect("run azaab binary")
}

#[test]
fn rejects_over_budget() {
    let out = run_azaab(&["check", "examples/digits.azb"]);
    assert!(!out.status.success(), "digits.azb must fail 512 B budget");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("error: program needs at least 828 B of data memory, budget is 512 B"),
        "unexpected stderr:\n{}",
        stderr
    );
    assert!(
        stderr.contains("image: 784 B"),
        "missing image breakdown:\n{}",
        stderr
    );
    assert!(
        stderr.contains("scores: 40 B"),
        "missing scores breakdown:\n{}",
        stderr
    );
    assert!(
        stderr.contains("acc: 4 B"),
        "missing acc breakdown:\n{}",
        stderr
    );
}

#[test]
fn accepts_bitnet_t2_budget() {
    let out = run_azaab(&["check", "examples/bitnet.azb"]);
    assert!(
        out.status.success(),
        "bitnet.azb must pass 512 B budget; stderr:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains(
            "OK: verified within RAM budget (240 B / 512 B data RAM, 1960 B flash constants)"
        ),
        "unexpected stdout:\n{}",
        stdout
    );
    assert!(
        stdout.contains("image: 196 B"),
        "missing image breakdown:\n{}",
        stdout
    );
    assert!(
        stdout.contains("scores: 40 B"),
        "missing scores breakdown:\n{}",
        stdout
    );
    assert!(
        stdout.contains("acc: 4 B"),
        "missing acc breakdown:\n{}",
        stdout
    );
}

#[test]
fn blocks_direct_and_mutual_recursion() {
    let direct = write_temp_azb(
        "direct_rec",
        r#"
budget ram = 256 B
fn spin(n: i32) -> i32 {
    if n <= 0 {
        return 0
    }
    return spin(n - 1)
}
fn main() {
    let x: i32 = spin(3)
    let _y: i32 = x
}
"#,
    );
    let out = run_azaab(&["check", direct.to_str().unwrap()]);
    assert!(!out.status.success(), "direct recursion must be rejected");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("recursion error:") && stderr.contains("spin -> spin"),
        "unexpected direct recursion stderr:\n{}",
        stderr
    );

    let mutual = write_temp_azb(
        "mutual_rec",
        r#"
budget ram = 256 B
fn alpha(n: i32) -> i32 {
    if n <= 0 {
        return 0
    }
    return beta(n - 1)
}
fn beta(n: i32) -> i32 {
    return alpha(n)
}
fn main() {
    let r: i32 = alpha(2)
    let _z: i32 = r
}
"#,
    );
    let out2 = run_azaab(&["check", mutual.to_str().unwrap()]);
    assert!(!out2.status.success(), "mutual recursion must be rejected");
    let stderr2 = String::from_utf8_lossy(&out2.stderr);
    assert!(
        stderr2.contains("recursion error:") && stderr2.contains("alpha -> beta -> alpha"),
        "unexpected mutual recursion stderr:\n{}",
        stderr2
    );

    let _ = fs::remove_dir_all(direct.parent().unwrap());
    let _ = fs::remove_dir_all(mutual.parent().unwrap());
}

#[test]
fn blocks_undeclared_device_and_method() {
    let out = run_azaab(&["check", "examples/unsafe_exfil.azb"]);
    assert!(!out.status.success(), "unsafe_exfil.azb must be rejected");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("security error:") && stderr.contains("undeclared device `network`"),
        "unexpected stderr:\n{}",
        stderr
    );

    let bad_method = write_temp_azb(
        "bad_method",
        r#"
budget ram = 256 B
device board {
    fn show(digit: u32)
}
fn main() {
    board.reboot()
}
"#,
    );
    let out2 = run_azaab(&["check", bad_method.to_str().unwrap()]);
    assert!(!out2.status.success(), "undeclared method must be rejected");
    let stderr2 = String::from_utf8_lossy(&out2.stderr);
    assert!(
        stderr2.contains("security error:")
            && stderr2.contains("undeclared capability `board.reboot`"),
        "unexpected stderr:\n{}",
        stderr2
    );

    let _ = fs::remove_dir_all(bad_method.parent().unwrap());
}

#[test]
fn blocks_immutable_assignment_and_mut_borrow() {
    let imm_assign = write_temp_azb(
        "imm_assign",
        r#"
budget ram = 256 B
fn main() {
    let x: i32 = 5
    x = 6
}
"#,
    );
    let out = run_azaab(&["check", imm_assign.to_str().unwrap()]);
    assert!(!out.status.success(), "assign to immutable must fail");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("borrow error:") && stderr.contains("immutable binding `x`"),
        "unexpected stderr:\n{}",
        stderr
    );

    let imm_borrow = write_temp_azb(
        "imm_borrow",
        r#"
budget ram = 256 B
device board {
    fn fill(out: &mut Tensor[i8, 4])
}
fn main() {
    let buf: Tensor[i8, 4] = zeros()
    board.fill(&mut buf)
}
"#,
    );
    let out2 = run_azaab(&["check", imm_borrow.to_str().unwrap()]);
    assert!(!out2.status.success(), "&mut borrow of immutable must fail");
    let stderr2 = String::from_utf8_lossy(&out2.stderr);
    assert!(
        stderr2.contains("borrow error:") && stderr2.contains("immutable binding `buf`"),
        "unexpected stderr:\n{}",
        stderr2
    );

    let const_write = write_temp_azb(
        "const_write",
        r#"
budget ram = 256 B
const W: Tensor[i8, 4] = load("w.bin")
fn main() {
    W[0] = 1
}
"#,
    );
    let out3 = run_azaab(&["check", const_write.to_str().unwrap()]);
    assert!(!out3.status.success(), "mutating const tensor must fail");
    let stderr3 = String::from_utf8_lossy(&out3.stderr);
    assert!(
        stderr3.contains("borrow error:") && stderr3.contains("constant tensor `W`"),
        "unexpected stderr:\n{}",
        stderr3
    );

    let _ = fs::remove_dir_all(imm_assign.parent().unwrap());
    let _ = fs::remove_dir_all(imm_borrow.parent().unwrap());
    let _ = fs::remove_dir_all(const_write.parent().unwrap());
}

#[test]
fn blocks_par_block_data_race_and_sums_par_ram() {
    let race = write_temp_azb(
        "par_race",
        r#"
budget ram = 256 B
fn main() {
    let mut shared: i32 = 1
    let mut other: i32 = 0
    par {
        shared = 42
    } {
        other = shared + 1
    }
}
"#,
    );
    let out = run_azaab(&["check", race.to_str().unwrap()]);
    assert!(!out.status.success(), "par data race must be rejected");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("data race error:") && stderr.contains("shared"),
        "unexpected stderr:\n{}",
        stderr
    );

    // Valid par program: RAM must SUM both branches (left 32 B + right 48 B = 80 B),
    // so a 64 B budget must fail even though max(32, 48) = 48 B would fit!
    let par_sum_fail = write_temp_azb(
        "par_sum_fail",
        r#"
budget ram = 64 B
fn main() {
    par {
        let a: Tensor[i8, 32] = zeros()
        let _x: i8 = a[0]
    } {
        let b: Tensor[i8, 48] = zeros()
        let _y: i8 = b[0]
    }
}
"#,
    );
    let out2 = run_azaab(&["check", par_sum_fail.to_str().unwrap()]);
    assert!(
        !out2.status.success(),
        "par sum 82 B must exceed 64 B budget"
    );
    let stderr2 = String::from_utf8_lossy(&out2.stderr);
    assert!(
        stderr2.contains("82 B of data memory, budget is 64 B"),
        "expected summed par RAM 82 B (32+1+48+1), got:\n{}",
        stderr2
    );

    // sensor_hub.azb passes cleanly within 256 B (48 B live + 4 B left + 8 B right = 60 B)
    let out3 = run_azaab(&["check", "examples/sensor_hub.azb"]);
    assert!(
        out3.status.success(),
        "sensor_hub.azb must pass; stderr:\n{}",
        String::from_utf8_lossy(&out3.stderr)
    );
    let stdout3 = String::from_utf8_lossy(&out3.stdout);
    assert!(
        stdout3.contains("60 B / 256 B data RAM"),
        "unexpected sensor_hub stdout:\n{}",
        stdout3
    );

    let _ = fs::remove_dir_all(race.parent().unwrap());
    let _ = fs::remove_dir_all(par_sum_fail.parent().unwrap());
}
