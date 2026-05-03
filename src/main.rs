use std::env;
use std::fs;
use std::process::ExitCode;
use std::thread;

use starlight_compiler::{CompileOptions, compile_to_asm};

#[derive(Debug)]
struct Cli {
    input: String,
    output: String,
    optimize: bool,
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
    let asm = compile_to_asm(
        &source,
        CompileOptions {
            optimize: cli.optimize,
        },
    )
    .map_err(|err| err.to_string())?;
    fs::write(&cli.output, asm).map_err(|err| format!("failed to write '{}': {err}", cli.output))
}

fn parse_cli(args: Vec<String>) -> Result<Cli, String> {
    let mut input = None;
    let mut output = None;
    let mut saw_assembly = false;
    let mut optimize = false;
    let mut i = 0;

    while i < args.len() {
        match args[i].as_str() {
            "-S" => {
                saw_assembly = true;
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

    if !saw_assembly {
        return Err("only assembly output is supported; pass -S".to_string());
    }

    Ok(Cli {
        input: input.ok_or_else(|| "missing input file".to_string())?,
        output: output.ok_or_else(|| "missing output path; pass -o <file>".to_string())?,
        optimize,
    })
}
