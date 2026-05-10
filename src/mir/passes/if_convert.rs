use crate::error::CompileError;
use crate::hir::types::ScalarType;
use crate::mir::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirFunction, MirType,
    MirUnaryOp, Operand, Place, Rvalue, Statement, Terminator,
};
use crate::mir::analysis::Cfg;

use super::MirPass;

pub struct IfConversion;

impl MirPass for IfConversion {
    fn name(&self) -> &'static str {
        "IfConversion"
    }

    fn run(&mut self, program: &mut crate::mir::MirProgram) -> Result<(), CompileError> {
        for function in &mut program.functions {
            self.convert_function(function)?;
        }
        Ok(())
    }
}

impl IfConversion {
    fn convert_function(&self, function: &mut MirFunction) -> Result<(), CompileError> {
        let cfg = Cfg::new(function);

        struct Conversion {
            block_id: BasicBlockId,
            join: BasicBlockId,
            dest_place: Place,
            true_rval: Rvalue,
            false_rval: Rvalue,
        }

        let mut conversions = Vec::new();

        for (block_id, block) in function.blocks.iter() {
            let Terminator::SwitchBool {
                discr: _discr,
                false_target,
                true_target,
            } = &block.terminator
            else {
                continue;
            };

            let false_bb = *false_target;
            let true_bb = *true_target;

            let Some(false_block) = function.blocks.get(false_bb) else { continue };
            let Some(true_block) = function.blocks.get(true_bb) else { continue };

            if false_block.statements.len() != 1 || true_block.statements.len() != 1 {
                continue;
            }

            let Terminator::Goto(false_next) = &false_block.terminator else { continue };
            let Terminator::Goto(true_next) = &true_block.terminator else { continue };

            if false_next != true_next {
                continue;
            }
            let join = *false_next;

            if cfg.predecessors(false_bb).len() != 1 || cfg.predecessors(true_bb).len() != 1 {
                continue;
            }

            let Statement::Assign { place: f_place, rvalue: f_rval } = &false_block.statements[0] else { continue };
            let Statement::Assign { place: t_place, rvalue: t_rval } = &true_block.statements[0] else { continue };

            if f_place != t_place {
                continue;
            }

            let has_side_effect = |rval: &Rvalue| {
                matches!(rval, Rvalue::Load(_) | Rvalue::AddressOf(Place::Deref(_)) | Rvalue::AddressOf(Place::Index { .. }))
            };
            if has_side_effect(f_rval) || has_side_effect(t_rval) {
                continue;
            }

            conversions.push(Conversion {
                block_id,
                join,
                dest_place: f_place.clone(),
                true_rval: t_rval.clone(),
                false_rval: f_rval.clone(),
            });
        }

        for conv in conversions {
            let discr_temp = function.locals.push(LocalDecl {
                name: None,
                ty: MirType::I32,
                object: None,
                kind: LocalKind::Temp,
            });

            let source_temp = function.locals.push(LocalDecl {
                name: None,
                ty: MirType::I32,
                object: None,
                kind: LocalKind::Temp,
            });

            let mut new_stmts = Vec::new();

            let block = function.blocks.get(conv.block_id).ok_or_else(|| {
                CompileError::new("internal error: missing block in if-conv")
            })?;
            let discr = match &block.terminator {
                Terminator::SwitchBool { discr, .. } => discr.clone(),
                _ => continue,
            };

            new_stmts.push(Statement::Assign {
                place: Place::Local(discr_temp),
                rvalue: Rvalue::Use(discr.clone()),
            });

            new_stmts.push(if needs_truth_mask(&conv.true_rval) || needs_truth_mask(&conv.false_rval) {
                Statement::Assign {
                    place: Place::Local(source_temp),
                    rvalue: Rvalue::Unary {
                        op: MirUnaryOp::Not,
                        arg: Operand::Copy(Box::new(Place::Local(discr_temp))),
                        ty: ScalarType::I32,
                    },
                }
            } else {
                Statement::Assign {
                    place: Place::Local(source_temp),
                    rvalue: Rvalue::Use(Operand::Copy(Box::new(Place::Local(discr_temp)))),
                }
            });

            new_stmts.push(Statement::Assign {
                place: conv.dest_place.clone(),
                rvalue: conv.true_rval.clone(),
            });

            new_stmts.push(Statement::Assign {
                place: conv.dest_place.clone(),
                rvalue: conv.false_rval.clone(),
            });

            let block_mut = function.blocks.get_mut(conv.block_id).ok_or_else(|| {
                CompileError::new("internal error: missing block in if-conv")
            })?;
            block_mut.statements = new_stmts;
            block_mut.terminator = Terminator::Goto(conv.join);
        }
        Ok(())
    }
}

fn needs_truth_mask(rval: &Rvalue) -> bool {
    !matches!(rval, Rvalue::Use(Operand::Const(_)))
}
