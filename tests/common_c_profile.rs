use starlight_compiler::frontend::parser::{LanguageProfile, Parser};
use starlight_compiler::hir::{self, HirProgram};
use starlight_compiler::mir::{
    self, MirBinaryOp, MirFunction, MirProgram, MirUnaryOp, Operand, Place, Rvalue, Statement,
    Terminator,
};
use starlight_compiler::{CompilerConfig, compile_to_asm, compile_to_asm_with_config};

fn parse(source: &str, profile: LanguageProfile) -> starlight_compiler::frontend::ast::Program {
    let mut parser = match Parser::new_with_profile(source, profile) {
        Ok(parser) => parser,
        Err(error) => panic!("failed to create parser: {error}"),
    };
    match parser.parse_program() {
        Ok(program) => program,
        Err(error) => panic!("failed to parse program: {error}"),
    }
}

fn common_hir(source: &str) -> HirProgram {
    let ast = parse(source, LanguageProfile::CommonC);
    match hir::build_typed_hir(&ast) {
        Ok(program) => program,
        Err(error) => panic!("failed to build CommonC HIR: {error}"),
    }
}

fn common_mir(source: &str) -> MirProgram {
    let hir = common_hir(source);
    let mir = match mir::build_mir(&hir) {
        Ok(program) => program,
        Err(error) => panic!("failed to build CommonC MIR: {error}"),
    };
    if let Err(error) = mir::verify_mir_program(&mir) {
        panic!("CommonC MIR verification failed: {error}");
    }
    mir
}

fn common_hir_error(source: &str) -> String {
    let ast = parse(source, LanguageProfile::CommonC);
    match hir::build_typed_hir(&ast) {
        Ok(_) => panic!("expected CommonC HIR construction to fail"),
        Err(error) => error.to_string(),
    }
}

fn sysy_parse_error(source: &str) -> String {
    let mut parser = match Parser::new(source) {
        Ok(parser) => parser,
        Err(error) => panic!("failed to create default parser: {error}"),
    };
    match parser.parse_program() {
        Ok(_) => panic!("SysY2022 unexpectedly accepted a CommonC extension"),
        Err(error) => error.to_string(),
    }
}

#[test]
fn sysy2022_remains_the_default_profile() {
    let source = "int for; int main() { for = 3; return for; }";
    let mut parser = match Parser::new(source) {
        Ok(parser) => parser,
        Err(error) => panic!("failed to create default parser: {error}"),
    };
    let ast = match parser.parse_program() {
        Ok(program) => program,
        Err(error) => panic!("default SysY parser changed behavior: {error}"),
    };
    assert_eq!(ast.profile, LanguageProfile::SysY2022);
    if let Err(error) = hir::build_typed_hir(&ast) {
        panic!("default SysY HIR changed behavior: {error}");
    }

    for (feature, source) in [
        ("left-shift operator", "int main() { return 1 << 2; }"),
        (
            "compound assignment operator",
            "int main() { int value = 1; value += 2; return value; }",
        ),
        (
            "postfix increment/decrement",
            "int main() { int value = 1; value++; return value; }",
        ),
        ("conditional operator", "int main() { return 1 ? 2 : 3; }"),
    ] {
        let error = sysy_parse_error(source);
        assert!(error.contains(feature), "{error}");
        assert!(error.contains("CommonC language profile"), "{error}");
    }
}

#[test]
fn common_c_profile_lowers_all_requested_constructs() {
    let source = common_c_semantics_source();
    let hir = common_hir(source);
    let hir_dump = hir::dump_hir(&hir);
    assert!(hir_dump.contains("for ("), "{hir_dump}");
    assert!(hir_dump.contains("do\n"), "{hir_dump}");
    assert!(hir_dump.contains("switch "), "{hir_dump}");
    assert!(hir_dump.contains(" ? "), "{hir_dump}");
    assert!(hir_dump.contains("++"), "{hir_dump}");
    assert!(hir_dump.contains("^="), "{hir_dump}");
    assert!(hir_dump.contains("<<="), "{hir_dump}");
    assert!(hir_dump.contains("~"), "{hir_dump}");

    let mir = match mir::build_mir(&hir) {
        Ok(program) => program,
        Err(error) => panic!("failed to build CommonC MIR: {error}"),
    };
    if let Err(error) = mir::verify_mir_program(&mir) {
        panic!("CommonC MIR verification failed: {error}");
    }
    let dump = mir::dump_mir(&mir);
    assert!(dump.contains("switch_int"), "{dump}");
    assert!(dump.contains("bitxor.i32"), "{dump}");
    assert!(dump.contains("shl.i32"), "{dump}");
    assert!(dump.contains("shr.i32"), "{dump}");
}

#[test]
fn common_c_control_flow_and_side_effects_execute_correctly() {
    let program = common_mir(common_c_semantics_source());
    let result = match execute_main_i32(&program) {
        Ok(result) => result,
        Err(error) => panic!("MIR interpreter failed: {error}"),
    };
    assert_eq!(result, 69);
}

#[test]
fn indexed_updates_evaluate_the_lvalue_once() {
    let source = r#"
        int main() {
            int a[3] = {4, 7, 9};
            int i = 0;
            int old = a[i++]++;
            int pre = ++a[i++];
            int assigned = (a[i++] = 11);
            return i * 100 + old * 10 + pre + assigned + a[0] + a[1] + a[2];
        }
    "#;
    let program = common_mir(source);
    let result = match execute_main_i32(&program) {
        Ok(result) => result,
        Err(error) => panic!("MIR interpreter failed: {error}"),
    };
    assert_eq!(result, 383);
}

#[test]
fn common_c_program_reaches_riscv_codegen() {
    let config = CompilerConfig::new().with_language_profile(LanguageProfile::CommonC);
    let asm = match compile_to_asm_with_config(common_c_semantics_source(), config) {
        Ok(asm) => asm,
        Err(error) => panic!("CommonC public API compilation failed: {error}"),
    };
    assert!(asm.contains(".globl main"), "{asm}");
    assert!(asm.contains("xor") || asm.contains("xori"), "{asm}");
    assert!(asm.contains("sllw") || asm.contains("slliw"), "{asm}");

    let error = match compile_to_asm(
        "int main() { int value = 1; value += 2; return value; }",
        starlight_compiler::CompileOptions::default(),
    ) {
        Ok(_) => panic!("legacy compile_to_asm unexpectedly accepted a CommonC extension"),
        Err(error) => error.to_string(),
    };
    assert!(error.contains("compound assignment operator"), "{error}");
    assert!(error.contains("CommonC language profile"), "{error}");
}

#[test]
fn switch_diagnostics_are_explicit() {
    let duplicate_case = common_hir_error(
        "int main(){ int x=0; switch(x){ case 1: break; case 1: break; } return 0; }",
    );
    assert!(
        duplicate_case.contains("duplicate case value 1"),
        "{duplicate_case}"
    );

    let duplicate_default =
        common_hir_error("int main(){ switch(0){ default: break; default: break; } return 0; }");
    assert!(
        duplicate_default.contains("duplicate default"),
        "{duplicate_default}"
    );

    let nonconstant = common_hir_error(
        "int f(){return 1;} int main(){ switch(0){ case f(): break; } return 0; }",
    );
    assert!(
        nonconstant.contains("integer constant expression"),
        "{nonconstant}"
    );

    let invalid_constant =
        common_hir_error("int main(){ switch(0){ case 1 / 0: break; } return 0; }");
    assert!(
        invalid_constant.contains("division by zero"),
        "{invalid_constant}"
    );

    let float_discriminant =
        common_hir_error("int main(){ float x=1.0; switch(x){ case 1: break; } return 0; }");
    assert!(float_discriminant.contains("discriminant must have integer type"));
}

#[test]
fn switch_break_and_loop_continue_nest_independently() {
    let source = r#"
        int main() {
            int i = 0;
            int sum = 0;
            for (; i < 4; i++) {
                switch (i) {
                    case 1:
                        continue;
                    case 2:
                        sum += 10;
                        break;
                    default:
                        sum += 1;
                }
                sum += 100;
            }
            return sum;
        }
    "#;
    let program = common_mir(source);
    let result = match execute_main_i32(&program) {
        Ok(result) => result,
        Err(error) => panic!("MIR interpreter failed: {error}"),
    };
    assert_eq!(result, 312);

    let error = common_hir_error("int main(){ switch(0){ default: continue; } return 0; }");
    assert!(error.contains("continue used outside loop"), "{error}");
}

#[test]
fn common_c_keeps_sysy_timer_rewriting() {
    let hir = common_hir("int main(){ starttime(); stoptime(); return 0; }");
    let dump = hir::dump_hir(&hir);
    assert!(dump.contains("call starttime(i32:0: i32): void"), "{dump}");
    assert!(dump.contains("call stoptime(i32:0: i32): void"), "{dump}");
}

fn common_c_semantics_source() -> &'static str {
    r#"
        int main() {
            int a[3] = {1, 2, 3};
            int i = 0;
            int sum = 0;
            for (int k = 0; k < 3; k++) {
                if (k == 1) continue;
                a[i++] += k;
                sum += a[i - 1];
            }
            int d = 0;
            do {
                d++;
                if (d < 2) continue;
                sum += 2;
            } while (d < 2);
            switch (i++) {
                case 1:
                    sum += 100;
                    break;
                case 2:
                    sum += 8;
                default:
                    sum += 16;
                    break;
            }
            sum += (0 ? (i += 100) : 4);
            sum ^= 3;
            sum <<= 1;
            sum |= 1;
            sum &= 127;
            sum += (~0 & 1);
            sum >>= 1;
            sum <<= 1;
            sum += 6;
            sum -= 6;
            sum *= 2;
            sum /= 2;
            sum %= 1000;
            sum = sum;
            sum += ++i;
            sum -= i--;
            ++sum;
            --sum;
            sum++;
            sum--;
            return sum + i;
        }
    "#
}

#[derive(Clone)]
enum Slot {
    Scalar(i32),
    Array(Vec<i32>),
}

fn execute_main_i32(program: &MirProgram) -> Result<i32, String> {
    let function = program
        .functions
        .iter()
        .find(|function| {
            program
                .symbols
                .get(function.symbol)
                .is_some_and(|symbol| symbol.name == "main")
        })
        .ok_or_else(|| "missing main function".to_string())?;
    execute_i32_function(function)
}

fn execute_i32_function(function: &MirFunction) -> Result<i32, String> {
    let mut slots = function
        .locals
        .iter()
        .map(|(_, local)| match &local.object {
            Some(object) => Slot::Array(vec![0; object.element_count()]),
            None => Slot::Scalar(0),
        })
        .collect::<Vec<_>>();
    let mut current = function.entry;
    for _ in 0..20_000 {
        let block = function
            .blocks
            .get(current)
            .ok_or_else(|| format!("invalid block bb{}", current.raw()))?;
        for statement in &block.statements {
            execute_statement(statement, &mut slots)?;
        }
        current = match &block.terminator {
            Terminator::Goto(target) => *target,
            Terminator::SwitchBool {
                discr,
                false_target,
                true_target,
            } => {
                if eval_operand(discr, &slots)? != 0 {
                    *true_target
                } else {
                    *false_target
                }
            }
            Terminator::SwitchInt {
                discr,
                cases,
                default_target,
            } => {
                let value = eval_operand(discr, &slots)?;
                cases
                    .iter()
                    .find(|case| case.value == value)
                    .map(|case| case.target)
                    .unwrap_or(*default_target)
            }
            Terminator::Return(Some(value)) => return eval_operand(value, &slots),
            Terminator::Return(None) => return Ok(0),
            Terminator::Call { .. } => {
                return Err("test interpreter does not support calls".to_string());
            }
            Terminator::Unreachable => {
                return Err(format!("reached unreachable bb{}", current.raw()));
            }
        };
    }
    Err("execution step limit exceeded".to_string())
}

fn execute_statement(statement: &Statement, slots: &mut [Slot]) -> Result<(), String> {
    match statement {
        Statement::Assign { place, rvalue } => {
            let value = eval_rvalue(rvalue, slots)?;
            write_place(place, value, slots)
        }
        Statement::ZeroInit {
            place, elements, ..
        } => {
            let (local, offset) = place_location(place, slots)?;
            let slot = slots
                .get_mut(local)
                .ok_or_else(|| format!("invalid local _{local}"))?;
            match slot {
                Slot::Array(values) if offset == 0 && values.len() == *elements => {
                    values.fill(0);
                    Ok(())
                }
                _ => Err("unsupported zero_init place".to_string()),
            }
        }
        Statement::Store { .. } => Err("test interpreter does not support Store".to_string()),
        Statement::StorePointer { .. } => {
            Err("test interpreter does not support StorePointer".to_string())
        }
    }
}

fn eval_rvalue(rvalue: &Rvalue, slots: &[Slot]) -> Result<i32, String> {
    match rvalue {
        Rvalue::Use(operand) => eval_operand(operand, slots),
        Rvalue::Unary { op, arg, .. } => {
            let value = eval_operand(arg, slots)?;
            Ok(match op {
                MirUnaryOp::Pos => value,
                MirUnaryOp::Neg => value.wrapping_neg(),
                MirUnaryOp::Not => i32::from(value == 0),
            })
        }
        Rvalue::Binary { op, lhs, rhs, .. } => {
            eval_binary(*op, eval_operand(lhs, slots)?, eval_operand(rhs, slots)?)
        }
        Rvalue::Cast { arg, .. } => eval_operand(arg, slots),
        Rvalue::AddressOf(_) | Rvalue::Load(_) | Rvalue::LoadPointer { .. } => {
            Err("test interpreter does not support pointers".to_string())
        }
    }
}

fn eval_binary(op: MirBinaryOp, lhs: i32, rhs: i32) -> Result<i32, String> {
    Ok(match op {
        MirBinaryOp::Or => i32::from(lhs != 0 || rhs != 0),
        MirBinaryOp::And => i32::from(lhs != 0 && rhs != 0),
        MirBinaryOp::Eq => i32::from(lhs == rhs),
        MirBinaryOp::Ne => i32::from(lhs != rhs),
        MirBinaryOp::Lt => i32::from(lhs < rhs),
        MirBinaryOp::Le => i32::from(lhs <= rhs),
        MirBinaryOp::Gt => i32::from(lhs > rhs),
        MirBinaryOp::Ge => i32::from(lhs >= rhs),
        MirBinaryOp::Add => lhs.wrapping_add(rhs),
        MirBinaryOp::Sub => lhs.wrapping_sub(rhs),
        MirBinaryOp::Mul => lhs.wrapping_mul(rhs),
        MirBinaryOp::Div if rhs != 0 => lhs.wrapping_div(rhs),
        MirBinaryOp::Rem if rhs != 0 => lhs.wrapping_rem(rhs),
        MirBinaryOp::Div | MirBinaryOp::Rem => return Err("division by zero".to_string()),
        MirBinaryOp::BitAnd => lhs & rhs,
        MirBinaryOp::BitOr => lhs | rhs,
        MirBinaryOp::BitXor => lhs ^ rhs,
        MirBinaryOp::Shl if (0..32).contains(&rhs) => lhs.wrapping_shl(rhs as u32),
        MirBinaryOp::Shr if (0..32).contains(&rhs) => lhs.wrapping_shr(rhs as u32),
        MirBinaryOp::Shl | MirBinaryOp::Shr => return Err("invalid shift count".to_string()),
    })
}

fn eval_operand(operand: &Operand, slots: &[Slot]) -> Result<i32, String> {
    match operand {
        Operand::Const(value) => Ok(value.to_i32()),
        Operand::Copy(place) | Operand::Move(place) => read_place(place, slots),
    }
}

fn read_place(place: &Place, slots: &[Slot]) -> Result<i32, String> {
    let (local, offset) = place_location(place, slots)?;
    match slots
        .get(local)
        .ok_or_else(|| format!("invalid local _{local}"))?
    {
        Slot::Scalar(value) if offset == 0 => Ok(*value),
        Slot::Array(values) => values
            .get(offset)
            .copied()
            .ok_or_else(|| format!("array index {offset} out of bounds")),
        Slot::Scalar(_) => Err("scalar place has a nonzero offset".to_string()),
    }
}

fn write_place(place: &Place, value: i32, slots: &mut [Slot]) -> Result<(), String> {
    let (local, offset) = place_location(place, slots)?;
    match slots
        .get_mut(local)
        .ok_or_else(|| format!("invalid local _{local}"))?
    {
        Slot::Scalar(slot) if offset == 0 => {
            *slot = value;
            Ok(())
        }
        Slot::Array(values) => {
            let slot = values
                .get_mut(offset)
                .ok_or_else(|| format!("array index {offset} out of bounds"))?;
            *slot = value;
            Ok(())
        }
        Slot::Scalar(_) => Err("scalar place has a nonzero offset".to_string()),
    }
}

fn place_location(place: &Place, slots: &[Slot]) -> Result<(usize, usize), String> {
    match place {
        Place::Local(local) => Ok((local.raw() as usize, 0)),
        Place::Index {
            base,
            index,
            stride,
            ..
        }
        | Place::PointerIndex {
            base,
            index,
            stride,
            ..
        } => {
            let (local, offset) = place_location(base, slots)?;
            let index = eval_operand(index, slots)?;
            if index < 0 {
                return Err(format!("negative array index {index}"));
            }
            Ok((local, offset + index as usize * stride))
        }
        Place::Global(_) => Err("test interpreter does not support globals".to_string()),
        Place::Deref(_) => Err("test interpreter does not support pointers".to_string()),
    }
}
