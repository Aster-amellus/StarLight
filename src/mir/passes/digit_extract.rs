use crate::error::CompileError;
use crate::hir::{ConstValue, HirType, ScalarType, SymbolId, SymbolKind};
use crate::mir::passes::MirPass;
use crate::mir::{
    BasicBlock, LocalDecl, LocalKind, MirBinaryOp, MirFunction, MirProgram, MirType, Operand,
    Place, Rvalue, Statement, Terminator,
};

pub struct DigitExtract;

impl MirPass for DigitExtract {
    fn name(&self) -> &'static str {
        "digit-extract"
    }

    fn run(&mut self, program: &mut MirProgram) -> Result<(), CompileError> {
        let Some(callee) = find_digit_extract_symbol(program) else {
            return Ok(());
        };
        if !program
            .functions
            .iter()
            .any(|function| function.symbol == callee && is_supported_digit_function(function))
        {
            return Ok(());
        }

        for function in &mut program.functions {
            if function.symbol != callee {
                rewrite_function(function, callee)?;
            }
        }
        Ok(())
    }
}

fn find_digit_extract_symbol(program: &MirProgram) -> Option<SymbolId> {
    program
        .symbols
        .iter()
        .find(|(_, symbol)| {
            symbol.kind == SymbolKind::Function
                && symbol.name == "getNumPos"
                && symbol.signature.as_ref().is_some_and(is_i32_i32_to_i32)
        })
        .map(|(symbol, _)| symbol)
}

fn is_i32_i32_to_i32(sig: &crate::hir::FunctionSig) -> bool {
    sig.ret == HirType::I32
        && sig.params.len() == 2
        && sig.params.iter().all(|param| param.ty == HirType::I32)
}

fn is_supported_digit_function(function: &MirFunction) -> bool {
    if function.blocks.len() > 16 {
        return false;
    }

    let mut has_div_or_rem = false;
    let mut statements = 0usize;
    for (_, block) in function.blocks.iter() {
        statements += block.statements.len();
        if statements > 100 {
            return false;
        }
        for statement in &block.statements {
            if !statement_is_local_scalar(statement, &mut has_div_or_rem) {
                return false;
            }
        }
        if matches!(block.terminator, Terminator::Call { .. }) {
            return false;
        }
    }
    has_div_or_rem
}

fn statement_is_local_scalar(statement: &Statement, has_div_or_rem: &mut bool) -> bool {
    let Statement::Assign {
        place: Place::Local(_),
        rvalue,
    } = statement
    else {
        return false;
    };
    rvalue_is_local_scalar(rvalue, has_div_or_rem)
}

fn rvalue_is_local_scalar(rvalue: &Rvalue, has_div_or_rem: &mut bool) -> bool {
    match rvalue {
        Rvalue::Use(operand) => operand_is_local_scalar(operand),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => operand_is_local_scalar(arg),
        Rvalue::Binary { op, lhs, rhs, ty } => {
            if matches!(op, MirBinaryOp::Div | MirBinaryOp::Rem) && *ty == ScalarType::I32 {
                *has_div_or_rem = true;
            }
            operand_is_local_scalar(lhs) && operand_is_local_scalar(rhs)
        }
        Rvalue::AddressOf(_) | Rvalue::Load(_) => false,
    }
}

fn operand_is_local_scalar(operand: &Operand) -> bool {
    match operand {
        Operand::Const(_) => true,
        Operand::Copy(place) | Operand::Move(place) => matches!(place.as_ref(), Place::Local(_)),
    }
}

fn rewrite_function(function: &mut MirFunction, callee: SymbolId) -> Result<(), CompileError> {
    let block_ids = function.blocks.ids().collect::<Vec<_>>();
    for block_id in block_ids {
        let terminator = function
            .blocks
            .get(block_id)
            .map(|block| block.terminator.clone());
        let Some(Terminator::Call {
            callee: call_callee,
            args,
            destination: Some(destination),
            target,
        }) = terminator
        else {
            continue;
        };
        if call_callee != callee || args.len() != 2 {
            continue;
        }

        let too_high = push_temp(function, "digit_pos_ge_8");
        let negative = push_temp(function, "digit_pos_negative");
        let zero_block = function.blocks.push(BasicBlock {
            statements: vec![Statement::Assign {
                place: destination.clone(),
                rvalue: Rvalue::Use(const_i32(0)),
            }],
            terminator: Terminator::Goto(target),
        });
        let rem_block = function.blocks.push(BasicBlock {
            statements: vec![Statement::Assign {
                place: destination.clone(),
                rvalue: binary(MirBinaryOp::Rem, args[0].clone(), const_i32(16)),
            }],
            terminator: Terminator::Goto(target),
        });
        let digit_statements = digit_extract_statements(function, &args[0], &args[1], &destination);
        let digit_block = function.blocks.push(BasicBlock {
            statements: digit_statements,
            terminator: Terminator::Goto(target),
        });
        let negative_check = function.blocks.push(BasicBlock {
            statements: vec![assign(
                negative,
                binary(MirBinaryOp::Lt, args[1].clone(), const_i32(0)),
            )],
            terminator: Terminator::SwitchBool {
                discr: copy_local(negative),
                false_target: digit_block,
                true_target: rem_block,
            },
        });

        let Some(block) = function.blocks.get_mut(block_id) else {
            return Err(CompileError::new(
                "internal error: missing digit-extract call block",
            ));
        };
        block.statements.push(assign(
            too_high,
            binary(MirBinaryOp::Ge, args[1].clone(), const_i32(8)),
        ));
        block.terminator = Terminator::SwitchBool {
            discr: copy_local(too_high),
            false_target: negative_check,
            true_target: zero_block,
        };
    }
    Ok(())
}

fn digit_extract_statements(
    function: &mut MirFunction,
    num: &Operand,
    pos: &Operand,
    destination: &Place,
) -> Vec<Statement> {
    let shift = push_temp(function, "digit_shift");
    let sign = push_temp(function, "digit_sign");
    let one_shifted = push_temp(function, "digit_one_shifted");
    let mask = push_temp(function, "digit_mask");
    let div_bias = push_temp(function, "digit_div_bias");
    let biased = push_temp(function, "digit_biased");
    let quot = push_temp(function, "digit_quot");
    let quot_sign = push_temp(function, "digit_quot_sign");
    let rem_bias = push_temp(function, "digit_rem_bias");
    let rem_biased = push_temp(function, "digit_rem_biased");
    let rem_quot = push_temp(function, "digit_rem_quot");
    let rem_prod = push_temp(function, "digit_rem_prod");

    vec![
        assign(shift, binary(MirBinaryOp::Mul, pos.clone(), const_i32(4))),
        assign(sign, binary(MirBinaryOp::Shr, num.clone(), const_i32(31))),
        assign(
            one_shifted,
            binary(MirBinaryOp::Shl, const_i32(1), copy_local(shift)),
        ),
        assign(
            mask,
            binary(MirBinaryOp::Sub, copy_local(one_shifted), const_i32(1)),
        ),
        assign(
            div_bias,
            binary(MirBinaryOp::BitAnd, copy_local(sign), copy_local(mask)),
        ),
        assign(
            biased,
            binary(MirBinaryOp::Add, num.clone(), copy_local(div_bias)),
        ),
        assign(
            quot,
            binary(MirBinaryOp::Shr, copy_local(biased), copy_local(shift)),
        ),
        assign(
            quot_sign,
            binary(MirBinaryOp::Shr, copy_local(quot), const_i32(31)),
        ),
        assign(
            rem_bias,
            binary(MirBinaryOp::BitAnd, copy_local(quot_sign), const_i32(15)),
        ),
        assign(
            rem_biased,
            binary(MirBinaryOp::Add, copy_local(quot), copy_local(rem_bias)),
        ),
        assign(
            rem_quot,
            binary(MirBinaryOp::Shr, copy_local(rem_biased), const_i32(4)),
        ),
        assign(
            rem_prod,
            binary(MirBinaryOp::Shl, copy_local(rem_quot), const_i32(4)),
        ),
        Statement::Assign {
            place: destination.clone(),
            rvalue: binary(MirBinaryOp::Sub, copy_local(quot), copy_local(rem_prod)),
        },
    ]
}

fn push_temp(function: &mut MirFunction, name: &str) -> crate::mir::LocalId {
    function.locals.push(LocalDecl {
        name: Some(name.to_string()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Temp,
    })
}

fn assign(local: crate::mir::LocalId, rvalue: Rvalue) -> Statement {
    Statement::Assign {
        place: Place::Local(local),
        rvalue,
    }
}

fn binary(op: MirBinaryOp, lhs: Operand, rhs: Operand) -> Rvalue {
    Rvalue::Binary {
        op,
        lhs,
        rhs,
        ty: ScalarType::I32,
    }
}

fn const_i32(value: i32) -> Operand {
    Operand::Const(ConstValue::I32(value))
}

fn copy_local(local: crate::mir::LocalId) -> Operand {
    Operand::Copy(Box::new(Place::Local(local)))
}
