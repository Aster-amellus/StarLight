use std::env;
use std::fs;
use std::process::ExitCode;
use std::thread;

use starlight_compiler::{
    CompileOptions, compile_to_asm, compile_to_asm_via_mir, compile_to_hir_dump,
    compile_to_lir_dump, compile_to_mir_dump, compile_to_ssa_dump_with_options,
};

#[derive(Debug)]
struct Cli {
    input: String,
    output: String,
    optimize: bool,
    mode: OutputMode,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutputMode {
    Assembly,
    Hir,
    Lir,
    Mir,
    MirAssembly,
    Ssa,
}

fn main() -> ExitCode {
    let worker = thread::Builder::new()
        .name("compiler-main".to_string())
        .stack_size(64 * 1024 * 1024)
        .spawn(run);

    let result = match worker {
        Ok(handle) => match handle.join() {
            Ok(result) => result,
            Err(_) => Err("compiler thread panicked".to_string()),
        },
        Err(err) => Err(format!("failed to start compiler thread: {err}")),
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::from(1)
        }
    }
}

fn run() -> Result<(), String> {
    let cli = parse_cli(env::args().skip(1).collect())?;
    let source = fs::read_to_string(&cli.input)
        .map_err(|err| format!("failed to read '{}': {err}", cli.input))?;
    let output = match cli.mode {
        OutputMode::Assembly => compile_to_asm(
            &source,
            CompileOptions {
                optimize: cli.optimize,
            },
        ),
        OutputMode::Hir => compile_to_hir_dump(&source),
        OutputMode::Lir => compile_to_lir_dump(
            &source,
            CompileOptions {
                optimize: cli.optimize,
            },
        ),
        OutputMode::Mir => compile_to_mir_dump(&source),
        OutputMode::Ssa => compile_to_ssa_dump_with_options(
            &source,
            CompileOptions {
                optimize: cli.optimize,
            },
        ),
        OutputMode::MirAssembly => compile_to_asm_via_mir(
            &source,
            CompileOptions {
                optimize: cli.optimize,
            },
        ),
    }
    .map_err(|err| err.to_string())?;
    fs::write(&cli.output, output).map_err(|err| format!("failed to write '{}': {err}", cli.output))
}

fn parse_cli(args: Vec<String>) -> Result<Cli, String> {
    let mut input = None;
    let mut output = None;
    let mut mode = None;
    let mut optimize = false;
    let mut i = 0;

    while i < args.len() {
        match args[i].as_str() {
            "-S" => {
                set_output_mode(&mut mode, OutputMode::Assembly)?;
                i += 1;
            }
            "--emit-hir" => {
                set_output_mode(&mut mode, OutputMode::Hir)?;
                i += 1;
            }
            "--emit-mir" => {
                set_output_mode(&mut mode, OutputMode::Mir)?;
                i += 1;
            }
            "--emit-ssa" => {
                set_output_mode(&mut mode, OutputMode::Ssa)?;
                i += 1;
            }
            "--emit-lir" => {
                set_output_mode(&mut mode, OutputMode::Lir)?;
                i += 1;
            }
            "--emit-mir-asm" => {
                set_output_mode(&mut mode, OutputMode::MirAssembly)?;
                i += 1;
            }
            "-O1" => {
                optimize = true;
                i += 1;
            }
            "-o" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "-o requires an output path".to_string())?;
                output = Some(value.clone());
                i += 2;
            }
            arg if arg.starts_with('-') => {
                return Err(format!("unsupported option: {arg}"));
            }
            arg => {
                if input.replace(arg.to_string()).is_some() {
                    return Err("only one input file is supported".to_string());
                }
                i += 1;
            }
        }
    }

    Ok(Cli {
        input: input.ok_or_else(|| "missing input file".to_string())?,
        output: output.ok_or_else(|| "missing output path; pass -o <file>".to_string())?,
        optimize,
        mode: mode.ok_or_else(|| {
            "missing output mode; pass -S, --emit-hir, --emit-mir, --emit-ssa, --emit-lir, or --emit-mir-asm".to_string()
        })?,
    })
}

fn set_output_mode(mode: &mut Option<OutputMode>, new_mode: OutputMode) -> Result<(), String> {
    if let Some(old_mode) = mode {
        if *old_mode != new_mode {
            return Err(
                "-S, --emit-hir, --emit-mir, --emit-ssa, --emit-lir, and --emit-mir-asm are mutually exclusive"
                    .to_string(),
            );
        }
    } else {
        *mode = Some(new_mode);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{OutputMode, parse_cli};

    fn args(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_string()).collect()
    }

    #[test]
    fn parses_assembly_mode() {
        let cli = match parse_cli(args(&["testcase.sy", "-S", "-o", "testcase.s", "-O1"])) {
            Ok(cli) => cli,
            Err(err) => panic!("{err}"),
        };
        assert_eq!(cli.input, "testcase.sy");
        assert_eq!(cli.output, "testcase.s");
        assert!(cli.optimize);
        assert_eq!(cli.mode, OutputMode::Assembly);
    }

    #[test]
    fn parses_hir_mode() {
        let cli = match parse_cli(args(&["testcase.sy", "--emit-hir", "-o", "testcase.hir"])) {
            Ok(cli) => cli,
            Err(err) => panic!("{err}"),
        };
        assert_eq!(cli.input, "testcase.sy");
        assert_eq!(cli.output, "testcase.hir");
        assert!(!cli.optimize);
        assert_eq!(cli.mode, OutputMode::Hir);
    }

    #[test]
    fn parses_mir_mode() {
        let cli = match parse_cli(args(&["testcase.sy", "--emit-mir", "-o", "testcase.mir"])) {
            Ok(cli) => cli,
            Err(err) => panic!("{err}"),
        };
        assert_eq!(cli.input, "testcase.sy");
        assert_eq!(cli.output, "testcase.mir");
        assert!(!cli.optimize);
        assert_eq!(cli.mode, OutputMode::Mir);
    }

    #[test]
    fn parses_lir_mode() {
        let cli = match parse_cli(args(&[
            "testcase.sy",
            "--emit-lir",
            "-O1",
            "-o",
            "testcase.lir",
        ])) {
            Ok(cli) => cli,
            Err(err) => panic!("{err}"),
        };
        assert_eq!(cli.input, "testcase.sy");
        assert_eq!(cli.output, "testcase.lir");
        assert!(cli.optimize);
        assert_eq!(cli.mode, OutputMode::Lir);
    }

    #[test]
    fn parses_ssa_mode() {
        let cli = match parse_cli(args(&["testcase.sy", "--emit-ssa", "-o", "testcase.ssa"])) {
            Ok(cli) => cli,
            Err(err) => panic!("{err}"),
        };
        assert_eq!(cli.input, "testcase.sy");
        assert_eq!(cli.output, "testcase.ssa");
        assert!(!cli.optimize);
        assert_eq!(cli.mode, OutputMode::Ssa);
    }

    #[test]
    fn parses_mir_assembly_mode() {
        let cli = match parse_cli(args(&["testcase.sy", "--emit-mir-asm", "-o", "testcase.s"])) {
            Ok(cli) => cli,
            Err(err) => panic!("{err}"),
        };
        assert_eq!(cli.input, "testcase.sy");
        assert_eq!(cli.output, "testcase.s");
        assert!(!cli.optimize);
        assert_eq!(cli.mode, OutputMode::MirAssembly);
    }

    #[test]
    fn rejects_conflicting_output_modes() {
        let err = match parse_cli(args(&["testcase.sy", "-S", "--emit-hir", "-o", "out"])) {
            Ok(_) => panic!("expected parse_cli to reject conflicting output modes"),
            Err(err) => err,
        };
        assert!(err.contains("mutually exclusive"));
    }
}
