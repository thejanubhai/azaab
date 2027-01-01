mod arena;
mod ast;
mod azm;
mod budget;
mod bytecode;
mod codegen;
mod diagnostics;
mod ir;
mod lexer;
mod lut;
mod mesh;
mod parser;
mod sema;
mod vm;

use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{self, Command};

use ast::{ExprKind, ScalarType, Type};
use azm::{resolve_weight_path, AzmStreamReader, AzmTensor};
use budget::BudgetReport;
use bytecode::{compile_to_bytecode, BytecodeModule};
use codegen::{compile_c_file, emit_c99, emit_rx24t_c99, find_c_compiler, Target};
use diagnostics::{json_escape, render_diagnostics, Diagnostic, DiagnosticKind};
use ir::IrPipeline;
use lexer::Lexer;
use parser::Parser;
use sema::CheckedProgram;

const VERSION: &str = "0.4.0-alpha";

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_help();
        process::exit(1);
    }

    match args[0].as_str() {
        "--help" | "-h" | "help" => print_help(),
        "--version" | "-V" | "version" => println!("azaab {}", VERSION),
        "check" => cmd_check(&args[1..]),
        "ir" => cmd_ir(&args[1..]),
        "build" => cmd_build(&args[1..]),
        "run" => cmd_run(&args[1..]),
        "exec" => cmd_exec(&args[1..]),
        "pack" => cmd_pack(&args[1..]),
        "inspect" => cmd_inspect(&args[1..]),
        "disasm" => cmd_disasm(&args[1..]),
        "mesh" => cmd_mesh(&args[1..]),
        "bench" => cmd_bench(&args[1..]),
        other => {
            eprintln!("error: unknown command '{}'\n", other);
            print_help();
            process::exit(1);
        }
    }
}

fn print_help() {
    println!(
        "AZAAB v{}: RAM-budgeted systems and local AI language",
        VERSION
    );
    println!();
    println!("USAGE:");
    println!("  azaab check <file.azb> [--json]");
    println!("  azaab ir <file.azb>");
    println!("  azaab build <file.azb> [--target azbc|native|c99|wasm|rx24t] [-o <output>]");
    println!("  azaab run <file.azb> [--backend vm|native]");
    println!("  azaab exec <file.azbc>");
    println!("  azaab pack <demo|input.csv> -o <out.azm> --dtype t2|i8|i32 --shape d1,d2");
    println!("  azaab inspect <file.azm|file.azbc>");
    println!("  azaab disasm <file.azbc>");
    println!("  azaab mesh plan [demo|internet]");
    println!("  azaab bench <file.azb> [--iters N]");
    println!("  azaab --help | --version");
    println!();
    println!("NATIVE TOOLCHAIN (zero external compilers required):");
    println!("  .azm   AZAAB binary model container (I2_S 1.58-bit t2 packing + FNV-1a checksum)");
    println!("  .azbc  AZAAB portable bytecode executed inside the zero-heap sandboxed VM");
}

struct VerifiedArtifact {
    source: String,
    checked: CheckedProgram,
    ir: IrPipeline,
    report: BudgetReport,
    loaded_consts: HashMap<String, AzmTensor>,
}

fn verify_file(path: &str, json_mode: bool) -> Result<VerifiedArtifact, ()> {
    let source = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => {
            let diag = Diagnostic::new(
                DiagnosticKind::Io,
                format!("failed to read `{}`: {}", path, e),
                None,
            );
            emit_errors(&[diag], path, "", json_mode);
            return Err(());
        }
    };

    let tokens = match Lexer::new(&source).tokenize() {
        Ok(t) => t,
        Err(diags) => {
            emit_errors(&diags, path, &source, json_mode);
            return Err(());
        }
    };

    let program = match Parser::new(tokens).parse_program() {
        Ok(p) => p,
        Err(diags) => {
            emit_errors(&diags, path, &source, json_mode);
            return Err(());
        }
    };

    let checked = match sema::analyze(program) {
        Ok(c) => c,
        Err(diags) => {
            emit_errors(&diags, path, &source, json_mode);
            return Err(());
        }
    };

    // Load & integrity-verify any `.azm` Flash weights that exist on disk.
    let mut loaded_consts = HashMap::new();
    let mut weight_errors = Vec::new();
    let src_path = Path::new(path);
    for c in &checked.program.consts {
        if let ExprKind::Load(weight_ref) = &c.value.kind {
            let resolved = resolve_weight_path(src_path, weight_ref);
            if resolved.exists() && weight_ref.ends_with(".azm") {
                if let Type::StreamTensor {
                    elem, rows, cols, ..
                } = c.ty
                {
                    match AzmStreamReader::open(&resolved) {
                        Ok(reader) => {
                            if reader.dtype != elem || reader.dims != vec![rows, cols] {
                                weight_errors.push(Diagnostic::new(
                                    DiagnosticKind::Type,
                                    format!(
                                        ".azm stream mismatch for `{}`: expected {} [{}, {}], file has {} {:?}",
                                        c.name, elem, rows, cols, reader.dtype, reader.dims
                                    ),
                                    Some(c.span),
                                ));
                            }
                        }
                        Err(d) => weight_errors.push(d),
                    }
                } else {
                    match AzmTensor::load_file(&resolved) {
                        Ok(tensor) => match tensor.verify_matches_type(&c.ty, &c.name) {
                            Ok(()) => {
                                loaded_consts.insert(c.name.clone(), tensor);
                            }
                            Err(d) => weight_errors.push(d),
                        },
                        Err(d) => weight_errors.push(d),
                    }
                }
            }
        }
    }
    if !weight_errors.is_empty() {
        emit_errors(&weight_errors, path, &source, json_mode);
        return Err(());
    }

    let ir = ir::lower_to_ir(&checked);

    let report = match budget::verify_budget(&checked, &ir) {
        Ok(r) => r,
        Err(boxed) => {
            let (report, diag) = *boxed;
            if json_mode {
                let diag_json = diag.to_json(path);
                let budget_json = report.to_json(false, path);
                println!(
                    "{{\"ok\":false,\"budget\":{},\"diagnostics\":[{}]}}",
                    budget_json, diag_json
                );
            } else {
                eprint!("{}", diag.render(path, &source));
            }
            return Err(());
        }
    };

    Ok(VerifiedArtifact {
        source,
        checked,
        ir,
        report,
        loaded_consts,
    })
}

fn emit_errors(diags: &[Diagnostic], path: &str, source: &str, json_mode: bool) {
    if json_mode {
        let items = diags
            .iter()
            .map(|d| d.to_json(path))
            .collect::<Vec<_>>()
            .join(",");
        println!(
            "{{\"ok\":false,\"file\":\"{}\",\"diagnostics\":[{}]}}",
            json_escape(path),
            items
        );
    } else {
        eprint!("{}", render_diagnostics(diags, path, source));
    }
}

fn cmd_check(args: &[String]) {
    let mut file: Option<&str> = None;
    let mut json_mode = false;

    for arg in args {
        match arg.as_str() {
            "--json" => json_mode = true,
            flag if flag.starts_with('-') => {
                eprintln!("error: unknown flag '{}' for `check`", flag);
                process::exit(1);
            }
            path => {
                if file.is_some() {
                    eprintln!("error: unexpected extra argument '{}'", path);
                    process::exit(1);
                }
                file = Some(path);
            }
        }
    }

    let path = match file {
        Some(p) => p,
        None => {
            eprintln!("error: `azaab check` requires a `.azb` source file path");
            process::exit(1);
        }
    };

    match verify_file(path, json_mode) {
        Ok(artifact) => {
            if json_mode {
                println!(
                    "{{\"ok\":true,\"budget\":{},\"arena_saved_bytes\":{},\"verified_azm_consts\":{},\"diagnostics\":[]}}",
                    artifact.report.to_json(true, path),
                    artifact.ir.arena.main_saved_bytes,
                    artifact.loaded_consts.len()
                );
            } else {
                print!("{}", artifact.report.format_ok());
                if artifact.ir.arena.main_saved_bytes > 0 {
                    println!(
                        "  arena coloring: {} B naive -> {} B colored (saved {} B automatically)",
                        artifact.ir.arena.main_naive_bytes,
                        artifact.ir.arena.main_arena_bytes,
                        artifact.ir.arena.main_saved_bytes
                    );
                }
                for (name, azm) in &artifact.loaded_consts {
                    println!(
                        "  verified .azm : {} ({} {:?}, checksum 0x{:016x})",
                        name, azm.dtype, azm.dims, azm.checksum
                    );
                }
            }
        }
        Err(()) => process::exit(1),
    }
}

fn cmd_ir(args: &[String]) {
    if args.len() != 1 {
        eprintln!("error: usage: azaab ir <file.azb>");
        process::exit(1);
    }
    let path = &args[0];
    match verify_file(path, false) {
        Ok(artifact) => {
            print!("{}", artifact.ir.pretty_print());
            let _ = artifact.source;
        }
        Err(()) => process::exit(1),
    }
}

fn cmd_build(args: &[String]) {
    let mut file: Option<&str> = None;
    let mut target = Target::Native;
    let mut output: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--target" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("error: `--target` requires azbc, native, c99, wasm, or rx24t");
                    process::exit(1);
                };
                target = match Target::from_str(val) {
                    Some(t) => t,
                    None => {
                        eprintln!(
                            "error: invalid target '{}' (expected azbc, native, c99, wasm, or rx24t)",
                            val
                        );
                        process::exit(1);
                    }
                };
            }
            "-o" | "--output" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("error: `-o` requires an output file path");
                    process::exit(1);
                };
                output = Some(PathBuf::from(val));
            }
            flag if flag.starts_with('-') => {
                eprintln!("error: unknown flag '{}' for `build`", flag);
                process::exit(1);
            }
            path => {
                if file.is_some() {
                    eprintln!("error: unexpected extra argument '{}'", path);
                    process::exit(1);
                }
                file = Some(path);
            }
        }
        i += 1;
    }

    let path = match file {
        Some(p) => p,
        None => {
            eprintln!("error: `azaab build` requires a `.azb` source file path");
            process::exit(1);
        }
    };

    let artifact = match verify_file(path, false) {
        Ok(a) => a,
        Err(()) => process::exit(1),
    };

    let stem = Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("azaab_out");

    match target {
        Target::Azbc => {
            let bc = match compile_to_bytecode(
                &artifact.checked,
                &artifact.report,
                &artifact.loaded_consts,
                Some(Path::new(path)),
            ) {
                Ok(m) => m,
                Err(d) => {
                    eprint!("{}", d.render(path, &artifact.source));
                    process::exit(1);
                }
            };
            let out_path = output.unwrap_or_else(|| PathBuf::from(format!("{}.azbc", stem)));
            if let Err(d) = bc.save_file(&out_path) {
                eprint!("{}", d.render(path, &artifact.source));
                process::exit(1);
            }
            print!("{}", artifact.report.format_ok());
            println!("emitted AZAAB bytecode: {}", out_path.display());
            println!("checksum (FNV-1a): 0x{:016x}", bc.checksum);
        }
        Target::C99 => {
            let c_source = emit_c99(&artifact.checked, &artifact.report, &artifact.loaded_consts);
            let c_path = output.unwrap_or_else(|| PathBuf::from(format!("{}.c", stem)));
            if let Err(e) = fs::write(&c_path, c_source) {
                eprintln!("io error: failed to write `{}`: {}", c_path.display(), e);
                process::exit(1);
            }
            print!("{}", artifact.report.format_ok());
            println!("emitted hardened C99: {}", c_path.display());
        }
        Target::Rx24t => {
            let c_source = emit_rx24t_c99(
                &artifact.checked,
                &artifact.report,
                &artifact.loaded_consts,
            );
            let c_path = output.unwrap_or_else(|| PathBuf::from(format!("{}.rx24t.c", stem)));
            if let Err(e) = fs::write(&c_path, c_source) {
                eprintln!("io error: failed to write `{}`: {}", c_path.display(), e);
                process::exit(1);
            }
            print!("{}", artifact.report.format_ok());
            println!("emitted freestanding RX24T C99: {}", c_path.display());
            println!("note: external RX cross-compiler still performs machine-code generation");
        }
        Target::Native | Target::Wasm => {
            let c_source = emit_c99(&artifact.checked, &artifact.report, &artifact.loaded_consts);
            let bin_path = output.unwrap_or_else(|| match target {
                Target::Wasm => PathBuf::from(format!("{}.wasm", stem)),
                Target::Native if cfg!(windows) => PathBuf::from(format!("{}.exe", stem)),
                Target::Native => PathBuf::from(stem),
                _ => unreachable!(),
            });
            let c_path = bin_path.with_extension("c");
            if let Err(e) = fs::write(&c_path, c_source) {
                eprintln!("io error: failed to write `{}`: {}", c_path.display(), e);
                process::exit(1);
            }
            match compile_c_file(&c_path, &bin_path, target) {
                Ok(out) => {
                    print!("{}", artifact.report.format_ok());
                    println!("emitted hardened C99: {}", c_path.display());
                    println!("built executable: {}", out.display());
                }
                Err(diag) => {
                    eprint!("{}", diag.render(path, &artifact.source));
                    eprintln!(
                        "  = help: use `--target azbc` to build AZAAB's own portable bytecode without a C compiler"
                    );
                    process::exit(1);
                }
            }
        }
    }
}

fn cmd_run(args: &[String]) {
    let mut file: Option<&str> = None;
    let mut backend = "auto";

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--backend" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("error: `--backend` requires vm, native, or auto");
                    process::exit(1);
                };
                match val.as_str() {
                    "vm" => backend = "vm",
                    "native" => backend = "native",
                    "auto" => backend = "auto",
                    other => {
                        eprintln!("error: invalid backend '{}'", other);
                        process::exit(1);
                    }
                }
            }
            flag if flag.starts_with('-') => {
                eprintln!("error: unknown flag '{}' for `run`", flag);
                process::exit(1);
            }
            p => file = Some(p),
        }
        i += 1;
    }

    let Some(path) = file else {
        eprintln!("error: usage: azaab run <file.azb> [--backend vm|native]");
        process::exit(1);
    };

    let artifact = match verify_file(path, false) {
        Ok(a) => a,
        Err(()) => process::exit(1),
    };

    let use_vm = match backend {
        "vm" => true,
        "native" => false,
        _ => find_c_compiler(Target::Native).is_none(),
    };

    if use_vm {
        let bc = match compile_to_bytecode(
            &artifact.checked,
            &artifact.report,
            &artifact.loaded_consts,
            Some(Path::new(path)),
        ) {
            Ok(m) => m,
            Err(d) => {
                eprint!("{}", d.render(path, &artifact.source));
                process::exit(1);
            }
        };
        if let Err(trap) = vm::execute(&bc, true) {
            eprintln!("{}", trap);
            process::exit(1);
        }
        return;
    }

    let c_source = emit_c99(&artifact.checked, &artifact.report, &artifact.loaded_consts);
    let stem = Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("azaab_run");
    let pid = process::id();
    let temp_dir = env::temp_dir().join(format!("azaab_run_{}_{}", stem, pid));
    if let Err(e) = fs::create_dir_all(&temp_dir) {
        eprintln!("io error: failed to create temp directory: {}", e);
        process::exit(1);
    }
    let c_path = temp_dir.join(format!("{}.c", stem));
    let exe_name = if cfg!(windows) {
        format!("{}.exe", stem)
    } else {
        stem.to_string()
    };
    let bin_path = temp_dir.join(exe_name);

    if let Err(e) = fs::write(&c_path, c_source) {
        eprintln!("io error: failed to write temp C99 source: {}", e);
        let _ = fs::remove_dir_all(&temp_dir);
        process::exit(1);
    }

    if let Err(diag) = compile_c_file(&c_path, &bin_path, Target::Native) {
        eprint!("{}", diag.render(path, &artifact.source));
        let _ = fs::remove_dir_all(&temp_dir);
        process::exit(1);
    }

    let status = Command::new(&bin_path).status();
    let _ = fs::remove_dir_all(&temp_dir);

    match status {
        Ok(s) => {
            if !s.success() {
                process::exit(s.code().unwrap_or(1));
            }
        }
        Err(e) => {
            eprintln!("io error: failed to execute built binary: {}", e);
            process::exit(1);
        }
    }
}

fn cmd_exec(args: &[String]) {
    if args.len() != 1 {
        eprintln!("error: usage: azaab exec <file.azbc>");
        process::exit(1);
    }
    let path = Path::new(&args[0]);
    let bc = match BytecodeModule::load_file(path) {
        Ok(m) => m,
        Err(d) => {
            eprint!("{}", d.render(&args[0], ""));
            process::exit(1);
        }
    };
    if let Err(trap) = vm::execute(&bc, true) {
        eprintln!("{}", trap);
        process::exit(1);
    }
}

fn cmd_pack(args: &[String]) {
    let mut input: Option<&str> = None;
    let mut output: Option<PathBuf> = None;
    let mut dtype_str = "t2";
    let mut shape_str: Option<&str> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => {
                i += 1;
                output = args.get(i).map(PathBuf::from);
            }
            "--dtype" => {
                i += 1;
                if let Some(d) = args.get(i) {
                    dtype_str = d.as_str();
                }
            }
            "--shape" => {
                i += 1;
                shape_str = args.get(i).map(String::as_str);
            }
            flag if flag.starts_with('-') => {
                eprintln!("error: unknown flag '{}' for `pack`", flag);
                process::exit(1);
            }
            v => input = Some(v),
        }
        i += 1;
    }

    let (Some(inp), Some(out_path), Some(shape_s)) = (input, output, shape_str) else {
        eprintln!(
            "error: usage: azaab pack <demo|input.csv> -o <out.azm> --dtype t2|i8|i32 --shape d1,d2"
        );
        process::exit(1);
    };

    let dtype = match ScalarType::from_name(dtype_str) {
        Some(d) => d,
        None => {
            eprintln!("error: unknown dtype '{}'", dtype_str);
            process::exit(1);
        }
    };

    let dims: Vec<usize> = match shape_s
        .split(',')
        .map(|p| p.trim().parse::<usize>())
        .collect::<Result<Vec<_>, _>>()
    {
        Ok(d) if !d.is_empty() && !d.contains(&0) => d,
        _ => {
            eprintln!(
                "error: invalid --shape '{}' (use positive comma-separated integers, e.g. 10,784)",
                shape_s
            );
            process::exit(1);
        }
    };

    let tensor = if inp == "demo" {
        match AzmTensor::generate_demo_weights(dtype, dims) {
            Ok(t) => t,
            Err(d) => {
                eprint!("{}", d.render("demo", ""));
                process::exit(1);
            }
        }
    } else {
        let text = match fs::read_to_string(inp) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("io error: failed to read `{}`: {}", inp, e);
                process::exit(1);
            }
        };
        let nums: Vec<i32> = match text
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|s| !s.is_empty())
            .map(|s| s.parse::<i32>())
            .collect::<Result<Vec<_>, _>>()
        {
            Ok(n) => n,
            Err(e) => {
                eprintln!("parse error: invalid integer in `{}`: {}", inp, e);
                process::exit(1);
            }
        };
        let res = match dtype {
            ScalarType::T2 => {
                let i8s: Vec<i8> = nums
                    .iter()
                    .map(|&v| v.clamp(i8::MIN as i32, i8::MAX as i32) as i8)
                    .collect();
                let all_trits = nums.iter().all(|&v| (-1..=1).contains(&v));
                if all_trits {
                    AzmTensor::from_trits(&i8s, dims)
                } else {
                    Ok(AzmTensor::from_i8_quantized_t2(&i8s, dims))
                }
            }
            ScalarType::I8 => {
                let i8s: Vec<i8> = nums
                    .iter()
                    .map(|&v| v.clamp(i8::MIN as i32, i8::MAX as i32) as i8)
                    .collect();
                AzmTensor::from_i8(&i8s, dims)
            }
            ScalarType::I32 => AzmTensor::from_i32(&nums, dims),
            other => Err(Diagnostic::new(
                DiagnosticKind::Type,
                format!("pack currently supports t2, i8, or i32 (got `{}`)", other),
                None,
            )),
        };
        match res {
            Ok(t) => t,
            Err(d) => {
                eprint!("{}", d.render(inp, ""));
                process::exit(1);
            }
        }
    };

    if let Err(d) = tensor.save_file(&out_path) {
        eprint!("{}", d.render(&out_path.display().to_string(), ""));
        process::exit(1);
    }
    print!("{}", tensor.format_summary(&out_path));
}

fn cmd_inspect(args: &[String]) {
    if args.len() != 1 {
        eprintln!("error: usage: azaab inspect <file.azm|file.azbc>");
        process::exit(1);
    }
    let path = Path::new(&args[0]);
    match path.extension().and_then(|e| e.to_str()) {
        Some("azm") => match AzmTensor::load_file(path) {
            Ok(t) => print!("{}", t.format_summary(path)),
            Err(d) => {
                eprint!("{}", d.render(&args[0], ""));
                process::exit(1);
            }
        },
        Some("azbc") => match BytecodeModule::load_file(path) {
            Ok(m) => print!("{}", m.format_summary(path)),
            Err(d) => {
                eprint!("{}", d.render(&args[0], ""));
                process::exit(1);
            }
        },
        _ => {
            eprintln!("error: expected `.azm` or `.azbc` file extension");
            process::exit(1);
        }
    }
}

fn cmd_disasm(args: &[String]) {
    if args.len() != 1 {
        eprintln!("error: usage: azaab disasm <file.azbc>");
        process::exit(1);
    }
    let path = Path::new(&args[0]);
    match BytecodeModule::load_file(path) {
        Ok(m) => print!("{}", m.disassemble()),
        Err(d) => {
            eprint!("{}", d.render(&args[0], ""));
            process::exit(1);
        }
    }
}

fn cmd_mesh(args: &[String]) {
    if args.is_empty() || args[0] != "plan" {
        eprintln!("error: usage: azaab mesh plan [demo|internet]");
        process::exit(1);
    }
    let include_wan = args.get(1).is_some_and(|s| s == "internet" || s == "wan");
    let (layers, nodes) = mesh::demo_cluster_and_model(include_wan);
    match mesh::plan_mesh(&layers, &nodes) {
        Ok(plan) => print!("{}", plan.pretty_print()),
        Err(e) => {
            eprintln!("{}", e);
            process::exit(1);
        }
    }
}

fn cmd_bench(args: &[String]) {
    let mut file: Option<&str> = None;
    let mut iters: usize = 50;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--iters" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|s| s.parse::<usize>().ok()) {
                    iters = v.max(1);
                }
            }
            p => file = Some(p),
        }
        i += 1;
    }

    let Some(path) = file else {
        eprintln!("error: usage: azaab bench <file.azb> [--iters N]");
        process::exit(1);
    };

    let artifact = match verify_file(path, false) {
        Ok(a) => a,
        Err(()) => process::exit(1),
    };
    let bc = match compile_to_bytecode(
        &artifact.checked,
        &artifact.report,
        &artifact.loaded_consts,
        Some(Path::new(path)),
    ) {
        Ok(m) => m,
        Err(d) => {
            eprint!("{}", d.render(path, &artifact.source));
            process::exit(1);
        }
    };

    let mut total_us: u128 = 0;
    let mut min_us: u128 = u128::MAX;
    let mut last_stats = None;
    for _ in 0..iters {
        match vm::execute(&bc, false) {
            Ok(st) => {
                total_us += st.elapsed_micros;
                min_us = min_us.min(st.elapsed_micros);
                last_stats = Some(st);
            }
            Err(trap) => {
                eprintln!("{}", trap);
                process::exit(1);
            }
        }
    }

    let stats = last_stats.expect("at least 1 iter");
    let avg_us = (total_us as f64) / (iters as f64);
    println!("AZAAB VM Benchmark (real measured wall-clock, zero GPU):");
    println!("  source          : {}", path);
    println!("  iterations      : {}", iters);
    println!(
        "  data RAM budget : {} B / {} B (arena saved: {} B, VM fixed buffer: {} B)",
        artifact.report.peak_data_bytes,
        artifact.report.budget_bytes,
        artifact.ir.arena.main_saved_bytes,
        stats.ram_arena_bytes
    );
    println!(
        "  flash constants : {} B",
        artifact.report.flash_const_bytes
    );
    println!("  VM instructions : {} / run", stats.instructions);
    if stats.ternary_ops > 0 {
        let skip_pct = (stats.zero_skips as f64) * 100.0 / (stats.ternary_ops as f64);
        println!(
            "  ternary tdot    : {} ops ({} zero-skips = {:.1}% mul-free sparsity)",
            stats.ternary_ops, stats.zero_skips, skip_pct
        );
    }
    println!("  min / avg time  : {} us / {:.1} us", min_us, avg_us);
    if !stats.outputs.is_empty() {
        println!("  output          : {}", stats.outputs.join(" | "));
    }
}
