use std::process::Command;

fn azaab_bin() -> &'static str {
    env!("CARGO_BIN_EXE_azaab")
}

#[test]
fn ir_pipeline_produces_all_three_levels() {
    let out = Command::new(azaab_bin())
        .args(["ir", "examples/bitnet.azb"])
        .output()
        .expect("run azaab ir");

    assert!(
        out.status.success(),
        "azaab ir failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);

    // Level 1: System Graph
    assert!(stdout.contains("=== LEVEL 1: SYSTEM GRAPH ==="));
    assert!(stdout.contains("trust_boundary.ram_budget : 512 B (512 B)"));
    assert!(stdout.contains("trust_boundary.flash_rom  : 1960 B"));
    assert!(stdout.contains("call_dag.acyclic          : verified"));
    assert!(stdout.contains("I2_S (4 weights/byte)"));
    assert!(stdout.contains("board.read_image"));
    assert!(stdout.contains("board.show"));

    // Level 2: Computation IR
    assert!(stdout.contains("=== LEVEL 2: COMPUTATION IR ==="));
    assert!(stdout.contains("T2_LOAD<t2>(W[i, j])"));
    assert!(stdout.contains("T2_LOAD<t2>(image[j])"));
    assert!(stdout.contains("196 B stack"));
    assert!(stdout.contains("40 B stack"));
    assert!(stdout.contains("4 B stack"));

    // Level 3: Machine IR
    assert!(stdout.contains("=== LEVEL 3: MACHINE IR ==="));
    assert!(stdout.contains("frame main (peak = 240 B)"));
    assert!(stdout.contains("slot#0 @    0..196  ( 196 B)"));
    assert!(stdout.contains("slot#1 @  196..236  (  40 B)"));
    assert!(stdout.contains("slot#2 @  236..240  (   4 B)"));
    assert!(stdout.contains("TRAP_BOUNDS"));
    assert!(stdout.contains("TRAP_OVERFLOW"));
    assert!(stdout.contains("T2_UNPACK"));
}

#[test]
fn ir_pipeline_tracks_par_sum_barrier() {
    let out = Command::new(azaab_bin())
        .args(["ir", "examples/sensor_hub.azb"])
        .output()
        .expect("run azaab ir on sensor_hub");

    assert!(
        out.status.success(),
        "azaab ir sensor_hub failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("PAR_SUM_BARRIER left=4 B + right=8 B (= 12 B)"));
    assert!(stdout.contains("frame main (peak = 60 B)"));
}
