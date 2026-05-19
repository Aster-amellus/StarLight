use crate::error::CompileError;
use crate::hir::{ConstValue, ScalarType};
use crate::mir::passes::MirPass;
use crate::mir::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirProgram,
    MirType, Operand, Place, Rvalue, Statement, Terminator,
};

pub struct LargeZeroInitLoop;

const LARGE_ZERO_INIT_THRESHOLD: usize = 64;

impl MirPass for LargeZeroInitLoop {
    fn name(&self) -> &'static str {
        "large-zero-init-loop"
    }

    fn run(&mut self, program: &mut MirProgram) -> Result<(), CompileError> {
        for function in &mut program.functions {
            lower_function(function)?;
        }
        Ok(())
    }
}

fn lower_function(function: &mut MirFunction) -> Result<(), CompileError> {
    loop {
        let mut changed = false;
        let block_ids = function.blocks.ids().collect::<Vec<_>>();
        for block in block_ids {
            if lower_first_large_zero_init(function, block)? {
                changed = true;
                break;
            }
        }
        if !changed {
            return Ok(());
        }
    }
}

fn lower_first_large_zero_init(
    function: &mut MirFunction,
    block_id: BasicBlockId,
) -> Result<bool, CompileError> {
    let Some((statement_index, place, elements, element)) =
        first_large_zero_init(function, block_id)
    else {
        return Ok(false);
    };
    let Ok(elements_i32) = i32::try_from(elements) else {
        return Ok(false);
    };

    let ptr = new_temp(function, "zero.ptr", MirType::Pointer { pointee: element });
    let remaining = new_temp(function, "zero.remaining", MirType::I32);
    let cond = new_temp(function, "zero.cond", MirType::I32);

    let (tail, old_terminator) = split_zero_init_statement(function, block_id, statement_index)?;

    let header = function.blocks.next_id();
    let body = BasicBlockId::from_raw(header.raw() + 1);
    let exit = BasicBlockId::from_raw(header.raw() + 2);

    let Some(block) = function.blocks.get_mut(block_id) else {
        return Err(CompileError::new("internal error: missing zero-init block"));
    };
    block.statements.push(Statement::Assign {
        place: Place::Local(ptr),
        rvalue: Rvalue::AddressOf(place.clone()),
    });
    block.statements.push(Statement::Assign {
        place: Place::Local(remaining),
        rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(elements_i32))),
    });
    block.terminator = Terminator::Goto(header);

    function.blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(cond),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Ne,
                lhs: copy_local(remaining),
                rhs: Operand::Const(ConstValue::I32(0)),
                ty: ScalarType::I32,
            },
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cond),
            false_target: exit,
            true_target: body,
        },
    });
    function.blocks.push(BasicBlock {
        statements: vec![
            Statement::Store {
                address: copy_local(ptr),
                value: Operand::Const(ConstValue::zero(element)),
                ty: element,
            },
            Statement::Assign {
                place: Place::Local(ptr),
                rvalue: Rvalue::AddressOf(Place::Index {
                    base: Box::new(Place::Deref(ptr)),
                    index: Operand::Const(ConstValue::I32(1)),
                    stride: 1,
                    element,
                }),
            },
            Statement::Assign {
                place: Place::Local(remaining),
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Sub,
                    lhs: copy_local(remaining),
                    rhs: Operand::Const(ConstValue::I32(1)),
                    ty: ScalarType::I32,
                },
            },
        ],
        terminator: Terminator::Goto(header),
    });
    function.blocks.push(BasicBlock {
        statements: tail,
        terminator: old_terminator,
    });

    Ok(true)
}

fn first_large_zero_init(
    function: &MirFunction,
    block_id: BasicBlockId,
) -> Option<(usize, Place, usize, ScalarType)> {
    let block = function.blocks.get(block_id)?;
    block
        .statements
        .iter()
        .enumerate()
        .find_map(|(index, statement)| match statement {
            Statement::ZeroInit {
                place,
                elements,
                element,
            } if *elements > LARGE_ZERO_INIT_THRESHOLD => {
                Some((index, place.clone(), *elements, *element))
            }
            Statement::ZeroInit { .. } | Statement::Assign { .. } | Statement::Store { .. } => None,
        })
}

fn split_zero_init_statement(
    function: &mut MirFunction,
    block_id: BasicBlockId,
    statement_index: usize,
) -> Result<(Vec<Statement>, Terminator), CompileError> {
    let Some(block) = function.blocks.get_mut(block_id) else {
        return Err(CompileError::new("internal error: missing zero-init block"));
    };
    let tail = block.statements.split_off(statement_index + 1);
    let removed = block.statements.pop();
    if !matches!(removed, Some(Statement::ZeroInit { .. })) {
        return Err(CompileError::new(
            "internal error: expected large zero-init statement",
        ));
    }
    let old_terminator = std::mem::replace(&mut block.terminator, Terminator::Unreachable);
    Ok((tail, old_terminator))
}

fn new_temp(function: &mut MirFunction, name: &str, ty: MirType) -> LocalId {
    function.locals.push(LocalDecl {
        name: Some(name.to_string()),
        ty,
        object: None,
        kind: LocalKind::Temp,
    })
}

fn copy_local(local: LocalId) -> Operand {
    Operand::Copy(Box::new(Place::Local(local)))
}
