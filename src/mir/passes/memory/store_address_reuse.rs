use crate::error::CompileError;
use crate::hir::ScalarType;
use crate::mir::core::expr::{copy_local, operand_local};
use crate::mir::core::visit::{CopyLoadKind, visit_rvalue_copy_loads, visit_rvalue_operands_mut};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::framework::{ChangeSet, PassInfo};
use crate::mir::{
    BasicBlock, LocalDecl, LocalId, MirProgram, MirType, Operand, Place, Rvalue, Statement,
};

pub struct ReuseUpdateStoreAddress;

struct UpdateStore(LocalId, Place, Rvalue, ScalarType);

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
    let mut index = 0;
    let mut rewrites = 0;

    while index + 1 < block.statements.len() {
        if let Some(update) =
            update_store_pattern(block.statements.get(index), block.statements.get(index + 1))
        {
            let UpdateStore(value, place, rvalue, element) = update;
            let addr = locals.push(LocalDecl::named_temp(
                "update.addr",
                MirType::Pointer { pointee: element },
            ));
            block.statements.splice(
                index..index + 2,
                [
                    Statement::Assign {
                        place: Place::Local(addr),
                        rvalue: Rvalue::AddressOf(place.clone()),
                    },
                    Statement::Assign {
                        place: Place::Local(value),
                        rvalue: rewrite_rvalue_place_load(rvalue, &place, addr),
                    },
                    Statement::Store {
                        address: copy_local(addr),
                        value: copy_local(value),
                        ty: element,
                    },
                ],
            );
            rewrites += 1;
            index += 3;
            continue;
        }
        index += 1;
    }
    rewrites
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
    let mut exact_copies = 0;
    visit_rvalue_copy_loads(rvalue, &mut |candidate, kind| {
        exact_copies += usize::from(kind == CopyLoadKind::OperandCopy && candidate == place);
        candidate == place
    });
    (operand_local(operand) == Some(*value) && exact_copies == 1)
        .then(|| UpdateStore(*value, place.clone(), rvalue.clone(), element))
}

fn rewrite_rvalue_place_load(rvalue: Rvalue, place: &Place, addr: LocalId) -> Rvalue {
    let mut rewritten = rvalue;
    visit_rvalue_operands_mut(&mut rewritten, &mut |operand| {
        if matches!(operand, Operand::Copy(candidate) if candidate.as_ref() == place) {
            *operand = Operand::Copy(Box::new(Place::Deref(addr)));
        }
    });
    rewritten
}

fn indexed_place_element(place: &Place) -> Option<ScalarType> {
    match place {
        Place::Index { element, .. } => Some(*element),
        Place::Local(_) | Place::Global(_) | Place::Deref(_) => None,
    }
}
