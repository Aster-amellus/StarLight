use crate::error::CompileError;
use crate::hir::ScalarType;
use crate::mir::analysis::alias::AliasFacts;
use crate::mir::core::expr::{copy_local, operand_local};
use crate::mir::core::visit::{
    CopyLoadKind, statement_def_place, visit_rvalue_copy_loads, visit_rvalue_operands_mut,
};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::framework::{ChangeSet, PassInfo};
use crate::mir::{
    BasicBlock, LocalDecl, LocalId, MirProgram, MirType, Operand, Place, Rvalue, Statement,
};

pub struct ReuseUpdateStoreAddress;

// PERF: Update expressions produced by the frontend are short scalar chains.
// Bounding the scan keeps this canonicalization linear while exposing the
// stable address to loop cursor formation without cloning the expression.
const MAX_UPDATE_CHAIN_STATEMENTS: usize = 8;

struct UpdateStore {
    end: usize,
    stored_value: LocalId,
    place: Place,
    rvalue: Rvalue,
    element: ScalarType,
}

impl MirPass for ReuseUpdateStoreAddress {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by(
            "store-address-reuse",
            "STARLIGHT_DISABLE_STORE_ADDRESS_REUSE",
        )
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let mut rewrites = 0usize;
        for function in &mut program.functions {
            let alias = AliasFacts::new(function);
            let locals = &mut function.locals;
            for (_, block) in function.blocks.iter_mut() {
                rewrites += rewrite_block(block, locals, &alias);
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
    alias: &AliasFacts,
) -> usize {
    let mut index = 0;
    let mut rewrites = 0;

    while index + 1 < block.statements.len() {
        if let Some(update) = update_store_pattern(&block.statements, index, alias) {
            let addr = locals.push(LocalDecl::named_temp(
                "update.addr",
                MirType::Pointer {
                    pointee: update.element,
                },
            ));
            let mut replacement = block.statements[index..=update.end].to_vec();
            let Some(Statement::Assign { rvalue, .. }) = replacement.first_mut() else {
                index += 1;
                continue;
            };
            *rvalue = rewrite_rvalue_place_load(update.rvalue, &update.place, addr);
            let Some(last) = replacement.last_mut() else {
                index += 1;
                continue;
            };
            *last = Statement::Store {
                address: copy_local(addr),
                value: copy_local(update.stored_value),
                ty: update.element,
            };
            replacement.insert(
                0,
                Statement::Assign {
                    place: Place::Local(addr),
                    rvalue: Rvalue::AddressOf(update.place),
                },
            );
            let replacement_len = replacement.len();
            block.statements.splice(index..=update.end, replacement);
            rewrites += 1;
            index += replacement_len;
            continue;
        }
        index += 1;
    }
    rewrites
}

fn update_store_pattern(
    statements: &[Statement],
    start: usize,
    alias: &AliasFacts,
) -> Option<UpdateStore> {
    let Statement::Assign {
        place: Place::Local(loaded_value),
        rvalue,
    } = statements.get(start)?
    else {
        return None;
    };
    let mut current_value = *loaded_value;
    let end_limit = statements
        .len()
        .min(start.saturating_add(MAX_UPDATE_CHAIN_STATEMENTS));
    for end in start + 1..end_limit {
        let statement = statements.get(end)?;
        if let Statement::Assign {
            place,
            rvalue: Rvalue::Use(operand),
        } = statement
        {
            if operand_local(operand) == Some(current_value) {
                if let Some(element) = indexed_place_element(place) {
                    let mut exact_copies = 0;
                    visit_rvalue_copy_loads(rvalue, &mut |candidate, kind| {
                        exact_copies +=
                            usize::from(kind == CopyLoadKind::OperandCopy && candidate == place);
                        candidate == place
                    });
                    if exact_copies == 1
                        // The rewrite freezes this address before the scalar
                        // update chain. Constants and non-address-exposed
                        // copied locals are the complete set of values that a
                        // direct definition scan can prove unchanged; memory
                        // reads, Moves, and exposed locals must reject.
                        && alias.locally_stable_exact_place_key(place).is_some()
                        && !place_uses_local(place, *loaded_value)
                        && statements[start + 1..end]
                            .iter()
                            .all(|statement| !statement_changes_place_address(statement, place))
                    {
                        return Some(UpdateStore {
                            end,
                            stored_value: current_value,
                            place: place.clone(),
                            rvalue: rvalue.clone(),
                            element,
                        });
                    }
                    return None;
                }
            }
        }

        let Statement::Assign {
            place: Place::Local(next_value),
            rvalue: next_rvalue,
        } = statement
        else {
            return None;
        };
        if rvalue_local_use_count(next_rvalue, current_value) != 1 {
            return None;
        }
        current_value = *next_value;
    }
    None
}

fn rvalue_local_use_count(rvalue: &Rvalue, local: LocalId) -> usize {
    let mut rvalue = rvalue.clone();
    let mut uses = 0;
    visit_rvalue_operands_mut(&mut rvalue, &mut |operand| {
        uses += usize::from(operand_local(operand) == Some(local));
    });
    uses
}

fn statement_changes_place_address(statement: &Statement, place: &Place) -> bool {
    let Some(Place::Local(destination)) = statement_def_place(statement) else {
        return false;
    };
    place_uses_local(place, *destination)
}

fn place_uses_local(place: &Place, local: LocalId) -> bool {
    match place {
        Place::Local(candidate) | Place::Deref(candidate) => *candidate == local,
        Place::Global(_) => false,
        Place::Index { base, index, .. } => {
            place_uses_local(base, local) || operand_uses_local(index, local)
        }
    }
}

fn operand_uses_local(operand: &Operand, local: LocalId) -> bool {
    match operand {
        Operand::Copy(place) | Operand::Move(place) => place_uses_local(place, local),
        Operand::Const(_) => false,
    }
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
