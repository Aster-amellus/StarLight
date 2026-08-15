#![cfg_attr(test, allow(clippy::expect_used, clippy::unwrap_used))]

use std::env;
use std::fs;
use std::process::ExitCode;
use std::thread;

use starlight_compiler::{
    BuiltinProfile, CommonCFeatureSet, CompileOptions, CompilerConfig, CompilerDebugOptions,
    LanguageProfile, compile_to_asm_with_config_and_debug, compile_to_hir_dump_with_config,
    compile_to_lir_dump_with_config_and_debug, compile_to_mir_dump_with_config_and_debug,
    compile_to_ssa_dump_with_config_and_debug,
};

#[derive(Debug)]
struct Cli {
    input: String,
    output: String,
    config: CompilerConfig,
    mode: OutputMode,
    debug: CompilerDebugOptions,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutputMode {
    Assembly,
    Hir,
    Lir,
    Mir,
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
        OutputMode::Assembly => {
            compile_to_asm_with_config_and_debug(&source, cli.config, &cli.debug)
        }
        OutputMode::Hir => compile_to_hir_dump_with_config(&source, cli.config),
        OutputMode::Lir => {
            compile_to_lir_dump_with_config_and_debug(&source, cli.config, &cli.debug)
        }
        OutputMode::Mir => {
            compile_to_mir_dump_with_config_and_debug(&source, cli.config, &cli.debug)
        }
        OutputMode::Ssa => {
            compile_to_ssa_dump_with_config_and_debug(&source, cli.config, &cli.debug)
        }
    }
    .map_err(|err| err.to_string())?;
    fs::write(&cli.output, output).map_err(|err| format!("failed to write '{}': {err}", cli.output))
}

fn parse_cli(args: Vec<String>) -> Result<Cli, String> {
    let mut input = None;
    let mut output = None;
    let mut mode = None;
    let mut optimize = false;
    let mut language_profile = LanguageProfile::default();
    let mut common_c_features = CommonCFeatureSet::default();
    let mut target = BuiltinProfile::ScalarRv64Gc;
    let mut require_vector = false;
    let mut debug = CompilerDebugOptions::default();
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
            "-O1" => {
                optimize = true;
                i += 1;
            }
            "--language-profile" => {
                let value = args.get(i + 1).ok_or_else(|| {
                    "--language-profile requires sysy2022 or common-c".to_string()
                })?;
                if value.starts_with('-') {
                    return Err("--language-profile requires sysy2022 or common-c".to_string());
                }
                language_profile = parse_language_profile(value)?;
                i += 2;
            }
            "--common-c-features" => {
                let value = args.get(i + 1).ok_or_else(|| {
                    "--common-c-features requires a CSV list, 'types', or 'all'".to_string()
                })?;
                if value.starts_with('-') {
                    return Err(
                        "--common-c-features requires a CSV list, 'types', or 'all'".to_string()
                    );
                }
                common_c_features = value
                    .parse::<CommonCFeatureSet>()
                    .map_err(|error| error.to_string())?;
                i += 2;
            }
            "--target" => {
                let value = args.get(i + 1).ok_or_else(|| {
                    "--target requires scalar-rv64gc, rvv10-fixed:<bits>, or rvv10-scalable:<minimum-bits>"
                        .to_string()
                })?;
                if value.starts_with('-') {
                    return Err(
                        "--target requires scalar-rv64gc, rvv10-fixed:<bits>, or rvv10-scalable:<minimum-bits>"
                            .to_string(),
                    );
                }
                target = parse_target(value)?;
                i += 2;
            }
            "--require-vector" => {
                require_vector = true;
                i += 1;
            }
            "--verify-each" => {
                debug.mir.verify_each = true;
                debug.verify_ssa = true;
                debug.verify_lir = true;
                i += 1;
            }
            "--verify-mir-each" => {
                debug.mir.verify_each = true;
                i += 1;
            }
            "--verify-ssa-each" => {
                debug.verify_ssa = true;
                i += 1;
            }
            "--verify-lir" => {
                debug.verify_lir = true;
                i += 1;
            }
            "--dump-before" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "--dump-before requires a pass name".to_string())?;
                if value.starts_with('-') {
                    return Err("--dump-before requires a pass name".to_string());
                }
                debug.mir.dump_before.push(value.clone());
                i += 2;
            }
            "--dump-after" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "--dump-after requires a pass name".to_string())?;
                if value.starts_with('-') {
                    return Err("--dump-after requires a pass name".to_string());
                }
                debug.mir.dump_after.push(value.clone());
                i += 2;
            }
            "--print-pass-stats" => {
                debug.mir.print_pass_stats = true;
                i += 1;
            }
            "--time-passes" => {
                debug.mir.time_passes = true;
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

    let mode = mode.ok_or_else(|| {
        "missing output mode; pass -S, --emit-hir, --emit-mir, --emit-ssa, or --emit-lir"
            .to_string()
    })?;
    if require_vector && mode != OutputMode::Assembly {
        return Err("--require-vector is only valid with -S assembly output".to_string());
    }
    if require_vector && !optimize {
        return Err("--require-vector requires -O1".to_string());
    }
    if common_c_features != CommonCFeatureSet::empty()
        && language_profile != LanguageProfile::CommonC
    {
        return Err("--common-c-features requires --language-profile common-c".to_string());
    }

    Ok(Cli {
        input: input.ok_or_else(|| "missing input file".to_string())?,
        output: output.ok_or_else(|| "missing output path; pass -o <file>".to_string())?,
        config: CompilerConfig::new()
            .with_compile_options(CompileOptions { optimize })
            .with_language_profile(language_profile)
            .with_common_c_features(common_c_features)
            .with_builtin_target(target)
            .with_require_vector(require_vector),
        mode,
        debug,
    })
}

fn parse_target(value: &str) -> Result<BuiltinProfile, String> {
    if matches!(value, "scalar" | "scalar-rv64gc") {
        return Ok(BuiltinProfile::ScalarRv64Gc);
    }
    if let Some(vector_bits) = value.strip_prefix("rvv10-fixed:") {
        let vector_bits = parse_vector_bits(value, vector_bits)?;
        return validate_target(value, BuiltinProfile::Rvv10Fixed { vector_bits });
    }
    if let Some(minimum_vector_bits) = value.strip_prefix("rvv10-scalable:") {
        let minimum_vector_bits = parse_vector_bits(value, minimum_vector_bits)?;
        return validate_target(
            value,
            BuiltinProfile::Rvv10Scalable {
                minimum_vector_bits,
            },
        );
    }
    Err(format!(
        "unsupported target '{value}'; expected scalar-rv64gc, rvv10-fixed:<bits>, or rvv10-scalable:<minimum-bits>"
    ))
}

fn validate_target(value: &str, profile: BuiltinProfile) -> Result<BuiltinProfile, String> {
    profile
        .executable()
        .map_err(|error| format!("invalid target '{value}': {error}"))?;
    Ok(profile)
}

fn parse_vector_bits(target: &str, value: &str) -> Result<u32, String> {
    match value.parse::<u32>() {
        Ok(bits) if bits != 0 => Ok(bits),
        Ok(_) | Err(_) => Err(format!(
            "invalid vector width in target '{target}'; expected a positive integer bit width"
        )),
    }
}

fn parse_language_profile(value: &str) -> Result<LanguageProfile, String> {
    match value {
        "sysy2022" => Ok(LanguageProfile::SysY2022),
        "common-c" => Ok(LanguageProfile::CommonC),
        _ => Err(format!(
            "unsupported language profile '{value}'; expected sysy2022 or common-c"
        )),
    }
}

fn set_output_mode(mode: &mut Option<OutputMode>, new_mode: OutputMode) -> Result<(), String> {
    if let Some(old_mode) = mode {
        if *old_mode != new_mode {
            return Err(
                "-S, --emit-hir, --emit-mir, --emit-ssa, and --emit-lir are mutually exclusive"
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
    use super::*;
    use starlight_compiler::TargetSelection;

    #[test]
    fn parse_cli_defaults_to_sysy2022_profile() {
        let cli = parse_cli(vec![
            "test.sy".to_string(),
            "-S".to_string(),
            "-o".to_string(),
            "test.s".to_string(),
        ])
        .unwrap_or_else(|error| panic!("parse_cli failed: {error}"));

        assert_eq!(cli.config.language_profile(), LanguageProfile::SysY2022);
        assert_eq!(cli.config.common_c_features(), CommonCFeatureSet::empty());
        assert!(!cli.config.compile_options().optimize);
        assert_eq!(
            cli.config.target(),
            &TargetSelection::Builtin(BuiltinProfile::ScalarRv64Gc)
        );
        assert!(!cli.config.require_vector());
    }

    #[test]
    fn parse_cli_accepts_common_c_profile() {
        let cli = parse_cli(vec![
            "test.c".to_string(),
            "--language-profile".to_string(),
            "common-c".to_string(),
            "--emit-mir".to_string(),
            "-O1".to_string(),
            "-o".to_string(),
            "test.mir".to_string(),
        ])
        .unwrap_or_else(|error| panic!("parse_cli failed: {error}"));

        assert_eq!(cli.config.language_profile(), LanguageProfile::CommonC);
        assert!(cli.config.compile_options().optimize);
    }

    #[test]
    fn parse_cli_accepts_common_c_feature_set() {
        let cli = parse_cli(vec![
            "test.c".to_string(),
            "--language-profile".to_string(),
            "common-c".to_string(),
            "--common-c-features".to_string(),
            "typedefs,structs".to_string(),
            "--emit-hir".to_string(),
            "-o".to_string(),
            "test.hir".to_string(),
        ])
        .unwrap_or_else(|error| panic!("parse_cli failed: {error}"));

        assert_eq!(
            cli.config.common_c_features().to_string(),
            "typedefs,structs"
        );
    }

    #[test]
    fn parse_cli_rejects_common_c_features_for_sysy() {
        let error = parse_cli(vec![
            "test.sy".to_string(),
            "--common-c-features".to_string(),
            "typedefs".to_string(),
            "-S".to_string(),
            "-o".to_string(),
            "test.s".to_string(),
        ])
        .unwrap_err();

        assert_eq!(
            error,
            "--common-c-features requires --language-profile common-c"
        );
    }

    #[test]
    fn parse_cli_rejects_invalid_common_c_feature_set() {
        let error = parse_cli(vec![
            "test.c".to_string(),
            "--language-profile".to_string(),
            "common-c".to_string(),
            "--common-c-features".to_string(),
            "bit-fields".to_string(),
            "-S".to_string(),
            "-o".to_string(),
            "test.s".to_string(),
        ])
        .unwrap_err();

        assert!(error.contains("bit-fields"), "{error}");
        assert!(error.contains("structs"), "{error}");
    }

    #[test]
    fn parse_cli_rejects_missing_language_profile_value() {
        let error = parse_cli(vec![
            "test.c".to_string(),
            "--language-profile".to_string(),
            "-S".to_string(),
            "-o".to_string(),
            "test.s".to_string(),
        ])
        .unwrap_err();

        assert_eq!(error, "--language-profile requires sysy2022 or common-c");
    }

    #[test]
    fn parse_cli_rejects_unknown_language_profile() {
        let error = parse_cli(vec![
            "test.c".to_string(),
            "--language-profile".to_string(),
            "gnu11".to_string(),
            "-S".to_string(),
            "-o".to_string(),
            "test.s".to_string(),
        ])
        .unwrap_err();

        assert_eq!(
            error,
            "unsupported language profile 'gnu11'; expected sysy2022 or common-c"
        );
    }

    #[test]
    fn parse_cli_accepts_fixed_and_scalable_rvv_targets() {
        let fixed = parse_cli(vec![
            "test.sy".to_string(),
            "-S".to_string(),
            "-O1".to_string(),
            "--target".to_string(),
            "rvv10-fixed:256".to_string(),
            "--require-vector".to_string(),
            "-o".to_string(),
            "test.s".to_string(),
        ])
        .unwrap_or_else(|error| panic!("parse_cli failed: {error}"));
        assert_eq!(
            fixed.config.target(),
            &TargetSelection::Builtin(BuiltinProfile::Rvv10Fixed { vector_bits: 256 })
        );
        assert!(fixed.config.require_vector());

        let scalable = parse_cli(vec![
            "test.sy".to_string(),
            "-S".to_string(),
            "--target".to_string(),
            "rvv10-scalable:128".to_string(),
            "-o".to_string(),
            "test.s".to_string(),
        ])
        .unwrap_or_else(|error| panic!("parse_cli failed: {error}"));
        assert_eq!(
            scalable.config.target(),
            &TargetSelection::Builtin(BuiltinProfile::Rvv10Scalable {
                minimum_vector_bits: 128,
            })
        );
        assert!(!scalable.config.require_vector());
    }

    #[test]
    fn parse_cli_rejects_invalid_rvv_target_width() {
        let error = parse_cli(vec![
            "test.sy".to_string(),
            "-S".to_string(),
            "--target".to_string(),
            "rvv10-fixed:0".to_string(),
            "-o".to_string(),
            "test.s".to_string(),
        ])
        .unwrap_err();

        assert_eq!(
            error,
            "invalid vector width in target 'rvv10-fixed:0'; expected a positive integer bit width"
        );
    }

    #[test]
    fn parse_cli_rejects_rvv_widths_outside_the_executable_spec() {
        for target in [
            "rvv10-fixed:96",
            "rvv10-fixed:64",
            "rvv10-fixed:131072",
            "rvv10-scalable:96",
            "rvv10-scalable:64",
            "rvv10-scalable:131072",
        ] {
            let error = parse_cli(vec![
                "test.sy".to_string(),
                "--emit-mir".to_string(),
                "--target".to_string(),
                target.to_string(),
                "-o".to_string(),
                "test.mir".to_string(),
            ])
            .unwrap_err();

            assert!(
                error.starts_with(&format!("invalid target '{target}': vector_length")),
                "unexpected diagnostic for {target}: {error}"
            );
        }
    }

    #[test]
    fn parse_cli_rejects_require_vector_for_ir_dump() {
        let error = parse_cli(vec![
            "test.sy".to_string(),
            "--emit-mir".to_string(),
            "--require-vector".to_string(),
            "-o".to_string(),
            "test.mir".to_string(),
        ])
        .unwrap_err();

        assert_eq!(
            error,
            "--require-vector is only valid with -S assembly output"
        );
    }

    #[test]
    fn parse_cli_rejects_require_vector_without_o1() {
        let error = parse_cli(vec![
            "test.sy".to_string(),
            "-S".to_string(),
            "--target".to_string(),
            "rvv10-fixed:128".to_string(),
            "--require-vector".to_string(),
            "-o".to_string(),
            "test.s".to_string(),
        ])
        .unwrap_err();

        assert_eq!(error, "--require-vector requires -O1");
    }
}
