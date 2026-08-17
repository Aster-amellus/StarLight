use std::collections::{BTreeSet, HashSet};

use crate::error::CompileError;
use crate::hir::ScalarType;
use crate::mir::analysis::Cfg;
use crate::mir::core::expr::{copy_local, operand_local};
use crate::mir::core::visit::{
    CopyLoadKind, function_contains_move, statement_defines_local, visit_rvalue_copy_loads,
    visit_rvalue_operands_mut,
};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::PassCounters;
use crate::mir::passes::framework::{
    AnalysisSnapshot, AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo,
};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, MirFunction, MirProgram, MirType, Operand, Place,
    Rvalue, Statement,
};

pub struct ReuseUpdateStoreAddress;

// PERF: Update expressions produced by the frontend are short scalar chains.
// Bounding the scan keeps this canonicalization linear while exposing the
// stable address to loop cursor formation without cloning the expression.
const MAX_UPDATE_CHAIN_STATEMENTS: usize = 8;

struct UpdateStore {
    start: usize,
    end: usize,
    loaded_value: LocalId,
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
        FunctionPassDriver::new(
            self.info(),
            AnalysisUsage {
                cfg: true,
                ..AnalysisUsage::none()
            },
        )
        .run(program, ctx, rewrite_function)
    }
}

fn rewrite_function(
    function: &mut MirFunction,
    analyses: &AnalysisSnapshot,
    counters: &mut PassCounters,
) -> Result<ChangeSet, CompileError> {
    if function_contains_move(function) {
        return Ok(ChangeSet::none());
    }
    let reachable = reachable_blocks(function, analyses.cfg());

    // Discover every rewrite before mutating MIR so each query observes the
    // same function version as the cached analysis.
    let candidates = function
        .blocks
        .iter()
        .filter_map(|(block_id, block)| {
            let updates = if reachable.contains(&block_id) {
                collect_block_candidates(block)
            } else {
                Vec::new()
            };
            (!updates.is_empty()).then_some((block_id, updates))
        })
        .collect::<Vec<_>>();

    let rewrites = candidates.iter().map(|(_, updates)| updates.len()).sum();
    for (block_id, updates) in candidates {
        let Some(block) = function.blocks.get_mut(block_id) else {
            return Err(CompileError::new(
                "internal error: missing MIR block for store-address-reuse",
            ));
        };
        rewrite_block(block, &mut function.locals, updates)?;
    }

    counters.add("rewrites", rewrites);
    Ok(if rewrites == 0 {
        ChangeSet::none()
    } else {
        ChangeSet::memory().union(ChangeSet::locals())
    })
}

fn collect_block_candidates(block: &BasicBlock) -> Vec<UpdateStore> {
    let mut index = 0;
    let mut candidates = Vec::new();

    while index + 1 < block.statements.len() {
        if let Some(update) = update_store_pattern(&block.statements, index) {
            index = update.end.saturating_add(1);
            candidates.push(update);
            continue;
        }
        index += 1;
    }

    candidates
}

fn rewrite_block(
    block: &mut BasicBlock,
    locals: &mut crate::collection::Arena<LocalDecl>,
    updates: Vec<UpdateStore>,
) -> Result<(), CompileError> {
    for update in updates.into_iter().rev() {
        let Some(middle_start) = update.start.checked_add(1) else {
            return Err(CompileError::new(
                "internal error: invalid store-address-reuse statement range",
            ));
        };
        let Some(middle) = block.statements.get(middle_start..update.end) else {
            return Err(CompileError::new(
                "internal error: stale store-address-reuse candidate",
            ));
        };
        let middle = middle.to_vec();
        let addr = locals.push(LocalDecl::named_temp(
            "update.addr",
            MirType::Pointer {
                pointee: update.element,
            },
        ));
        let mut replacement = Vec::with_capacity(middle.len().saturating_add(3));
        // PERF: The Phase 2 RV64GC address harness measures this materialized
        // address at -3 hot-loop instructions and -1 load, with no added
        // store, branch, frame, or spill traffic.
        replacement.push(Statement::Assign {
            place: Place::Local(addr),
            rvalue: Rvalue::AddressOf(update.place.clone()),
        });
        replacement.push(Statement::Assign {
            place: Place::Local(update.loaded_value),
            rvalue: rewrite_rvalue_place_load(update.rvalue, &update.place, addr),
        });
        replacement.extend(middle);
        replacement.push(Statement::Store {
            address: copy_local(addr),
            value: copy_local(update.stored_value),
            ty: update.element,
        });
        block
            .statements
            .splice(update.start..=update.end, replacement);
    }
    Ok(())
}

fn update_store_pattern(statements: &[Statement], start: usize) -> Option<UpdateStore> {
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
                        && address_is_unchanged_between(statements, place, start, end)
                    {
                        return Some(UpdateStore {
                            start,
                            end,
                            loaded_value: *loaded_value,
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

fn reachable_blocks(function: &MirFunction, cfg: &Cfg) -> HashSet<BasicBlockId> {
    let mut reachable = HashSet::new();
    let mut worklist = vec![function.entry];
    while let Some(block) = worklist.pop() {
        if !reachable.insert(block) {
            continue;
        }
        worklist.extend(cfg.successors(block).iter().copied());
    }
    reachable
}

fn address_is_unchanged_between(
    statements: &[Statement],
    place: &Place,
    start: usize,
    end: usize,
) -> bool {
    let Some(dependencies) = address_dependencies(place) else {
        return false;
    };
    // PERF: The recognized update chain contains only local, side-effect-free
    // assignments and is bounded to eight statements. Proving its address
    // dependencies directly avoids building whole-function reaching-def,
    // MemorySSA, and value-stability for a local fact (YARPGen seed 284:
    // 3.0 s for one rewrite). Any memory-valued dependency remains rejected.
    statements.get(start..end).is_some_and(|range| {
        range.iter().all(|statement| {
            dependencies
                .iter()
                .all(|local| !statement_defines_local(statement, *local))
        })
    })
}

fn address_dependencies(place: &Place) -> Option<BTreeSet<LocalId>> {
    let mut dependencies = BTreeSet::new();
    collect_place_address_dependencies(place, &mut dependencies)?;
    Some(dependencies)
}

fn collect_place_address_dependencies(
    place: &Place,
    dependencies: &mut BTreeSet<LocalId>,
) -> Option<()> {
    match place {
        Place::Local(_) | Place::Global(_) => Some(()),
        Place::Deref(local) => {
            dependencies.insert(*local);
            Some(())
        }
        Place::Index { base, index, .. } | Place::PointerIndex { base, index, .. } => {
            collect_place_address_dependencies(base, dependencies)?;
            match index {
                Operand::Const(_) => Some(()),
                Operand::Copy(place) => {
                    let Place::Local(local) = place.as_ref() else {
                        return None;
                    };
                    dependencies.insert(*local);
                    Some(())
                }
                Operand::Move(_) => None,
            }
        }
    }
}

fn rvalue_local_use_count(rvalue: &Rvalue, local: LocalId) -> usize {
    let mut rvalue = rvalue.clone();
    let mut uses = 0;
    visit_rvalue_operands_mut(&mut rvalue, &mut |operand| {
        uses += usize::from(operand_local(operand) == Some(local));
    });
    uses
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
        Place::Local(_) | Place::Global(_) | Place::Deref(_) | Place::PointerIndex { .. } => None,
    }
}
