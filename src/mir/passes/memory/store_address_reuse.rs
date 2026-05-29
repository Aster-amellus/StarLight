use crate::error::CompileError;
use crate::hir::ScalarType;
use crate::mir::core::expr::{copy_local, operand_local};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::framework::{ChangeSet, PassInfo};
use crate::mir::{
    BasicBlock, LocalDecl, LocalId, LocalKind, MirProgram, MirType, Operand, Place, Rvalue,
    Statement,
};

pub struct ReuseUpdateStoreAddress;

impl MirPass for ReuseUpdateStoreAddress {
    fn info(&self) -> PassInfo {
        PassInfo::new("store-address-reuse")
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let mut rewrites = 0usize;
        for function in &mut program.functions {
            let locals = &mut function.locals;
            for (_, block) in function.blocks.iter_mut() {
                rewrites += rewrite_block(block, locals);
            }
        }
        ctx.stats.inc(self.info().name, "rewrites", rewrites);
        Ok(ChangeSet::memory()
            .union(ChangeSet::locals())
            .preserved_if(rewrites != 0))
    }
}

fn rewrite_block(
    block: &mut BasicBlock,
    locals: &mut crate::collection::Arena<LocalDecl>,
) -> usize {
    let mut rewritten = Vec::with_capacity(block.statements.len());
    let mut index = 0usize;
    let mut rewrites = 0usize;

    while index < block.statements.len() {
        if let Some(update) =
            update_store_pattern(block.statements.get(index), block.statements.get(index + 1))
        {
            let addr = locals.push(LocalDecl {
                name: Some("update.addr".to_string()),
                ty: MirType::Pointer {
                    pointee: update.element,
                },
                object: None,
                kind: LocalKind::Temp,
            });
            rewritten.push(Statement::Assign {
                place: Place::Local(addr),
                rvalue: Rvalue::AddressOf(update.place.clone()),
            });
            rewritten.push(Statement::Assign {
                place: Place::Local(update.value),
                rvalue: rewrite_rvalue_place_load(update.rvalue.clone(), &update.place, addr),
            });
            rewritten.push(Statement::Store {
                address: copy_local(addr),
                value: copy_local(update.value),
                ty: update.element,
            });
            rewrites += 1;
            index += 2;
            continue;
        }

        rewritten.push(block.statements[index].clone());
        index += 1;
    }

    block.statements = rewritten;
    rewrites
}

#[derive(Debug, Clone)]
struct UpdateStore {
    value: LocalId,
    place: Place,
    rvalue: Rvalue,
    element: ScalarType,
}

fn update_store_pattern(
    first: Option<&Statement>,
    second: Option<&Statement>,
) -> Option<UpdateStore> {
    let Statement::Assign {
        place: Place::Local(value),
        rvalue,
    } = first?
    else {
        return None;
    };
    let Statement::Assign {
        place,
        rvalue: Rvalue::Use(operand),
    } = second?
    else {
        return None;
    };
    let element = indexed_place_element(place)?;
    if operand_local(operand) != Some(*value) || !rvalue_reads_place(rvalue, place) {
        return None;
    }
    Some(UpdateStore {
        value: *value,
        place: place.clone(),
        rvalue: rvalue.clone(),
        element,
    })
}

fn rewrite_rvalue_place_load(rvalue: Rvalue, place: &Place, addr: LocalId) -> Rvalue {
    match rvalue {
        Rvalue::Use(operand) => Rvalue::Use(rewrite_operand_place_load(operand, place, addr)),
        Rvalue::Unary { op, arg, ty } => Rvalue::Unary {
            op,
            arg: rewrite_operand_place_load(arg, place, addr),
            ty,
        },
        Rvalue::Binary { op, lhs, rhs, ty } => Rvalue::Binary {
            op,
            lhs: rewrite_operand_place_load(lhs, place, addr),
            rhs: rewrite_operand_place_load(rhs, place, addr),
            ty,
        },
        Rvalue::Cast { arg, from, to } => Rvalue::Cast {
            arg: rewrite_operand_place_load(arg, place, addr),
            from,
            to,
        },
        Rvalue::AddressOf(_) | Rvalue::Load(_) => rvalue,
    }
}

fn rewrite_operand_place_load(operand: Operand, place: &Place, addr: LocalId) -> Operand {
    match operand {
        Operand::Copy(candidate) if candidate.as_ref() == place => {
            Operand::Copy(Box::new(Place::Deref(addr)))
        }
        Operand::Copy(candidate) => {
            Operand::Copy(Box::new(rewrite_place_operands(*candidate, place, addr)))
        }
        Operand::Move(candidate) => {
            Operand::Move(Box::new(rewrite_place_operands(*candidate, place, addr)))
        }
        Operand::Const(_) => operand,
    }
}

fn rewrite_place_operands(candidate: Place, place: &Place, addr: LocalId) -> Place {
    match candidate {
        Place::Index {
            base,
            index,
            stride,
            element,
        } => Place::Index {
            base: Box::new(rewrite_place_operands(*base, place, addr)),
            index: rewrite_operand_place_load(index, place, addr),
            stride,
            element,
        },
        Place::Local(_) | Place::Global(_) | Place::Deref(_) => candidate,
    }
}

fn rvalue_reads_place(rvalue: &Rvalue, place: &Place) -> bool {
    match rvalue {
        Rvalue::Use(operand) => operand_reads_place(operand, place),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => operand_reads_place(arg, place),
        Rvalue::Binary { lhs, rhs, .. } => {
            operand_reads_place(lhs, place) || operand_reads_place(rhs, place)
        }
        Rvalue::AddressOf(_) | Rvalue::Load(_) => false,
    }
}

fn operand_reads_place(operand: &Operand, place: &Place) -> bool {
    match operand {
        Operand::Copy(candidate) | Operand::Move(candidate) => candidate.as_ref() == place,
        Operand::Const(_) => false,
    }
}

fn indexed_place_element(place: &Place) -> Option<ScalarType> {
    match place {
        Place::Index { element, .. } => Some(*element),
        Place::Local(_) | Place::Global(_) | Place::Deref(_) => None,
    }
}
