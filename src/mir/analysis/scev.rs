use std::collections::{BTreeMap, HashMap};

use crate::hir::symbol::SymbolId;
use crate::hir::{ConstValue, ScalarType};
use crate::mir::analysis::{Cfg, DominatorTree, LoopInfo, NaturalLoop};
use crate::mir::core::expr::local_address_is_taken;
use crate::mir::core::loop_facts::loop_local_def_counts;
use crate::mir::core::loop_shape::unique_external_predecessor;
use crate::mir::core::scalar_transfer::{ScalarBlockTransfer, ScalarValue, ScalarValueId};
use crate::mir::{
    BasicBlockId, LocalId, MirBinaryOp, MirFunction, Operand, Place, Rvalue, Statement,
};

#[derive(Debug, Clone, PartialEq)]
pub struct ScevAnalysis {
    add_recs: BTreeMap<(u32, u32), ScevAddRec>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScevAddRec {
    pub loop_header: BasicBlockId,
    pub latch: BasicBlockId,
    pub local: LocalId,
    pub start: ScevValue,
    pub start_definition: Option<BasicBlockId>,
    pub step: i32,
    pub update_statements: Vec<usize>,
}

/// A direct scalar-global state updated by one modular affine recurrence.
///
/// MemorySSA is deliberately not folded into scalar SCEV. This record only
/// describes the value equation; consumers must prove that the global's
/// MemorySSA key has exactly the represented read/write chain and no unknown
/// clobber before changing the loop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScevGlobalModRec {
    pub symbol: SymbolId,
    pub result: LocalId,
    pub increment: i32,
    pub modulus: i32,
    pub write_statement: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScevValue {
    ConstI32(i32),
    Local(LocalId),
    Unknown,
}

#[derive(Debug, Clone)]
struct Induction {
    local: LocalId,
    step: i32,
    update_statements: Vec<usize>,
}

impl ScevAnalysis {
    pub fn new(function: &MirFunction) -> Self {
        let cfg = Cfg::new(function);
        let doms = DominatorTree::new(function, &cfg);
        let loops = LoopInfo::new(function, &cfg, &doms);
        Self::new_with_loop_info(function, &cfg, &loops)
    }

    pub fn new_with_loop_info(function: &MirFunction, cfg: &Cfg, loops: &LoopInfo) -> Self {
        let mut add_recs = BTreeMap::new();
        for natural_loop in &loops.loops {
            let Some(latch) = natural_loop.unique_latch() else {
                continue;
            };
            let loop_blocks = natural_loop.blocks.iter().copied().collect();
            let Ok(def_counts) = loop_local_def_counts(function, &loop_blocks) else {
                continue;
            };
            for induction in loop_inductions(function, latch, &def_counts) {
                let (start, start_definition) =
                    loop_initial_value(function, cfg, natural_loop, induction.local);
                add_recs.insert(
                    (natural_loop.header.raw(), induction.local.raw()),
                    ScevAddRec {
                        loop_header: natural_loop.header,
                        latch,
                        local: induction.local,
                        start,
                        start_definition,
                        step: induction.step,
                        update_statements: induction.update_statements,
                    },
                );
            }
        }

        Self { add_recs }
    }

    pub fn add_rec(&self, loop_header: BasicBlockId, local: LocalId) -> Option<&ScevAddRec> {
        self.add_recs.get(&(loop_header.raw(), local.raw()))
    }

    pub fn loop_add_recs(
        &self,
        loop_header: BasicBlockId,
        latch: BasicBlockId,
    ) -> impl Iterator<Item = &ScevAddRec> {
        self.add_recs
            .values()
            .filter(move |add_rec| add_rec.loop_header == loop_header && add_rec.latch == latch)
    }

    pub fn add_recs(&self) -> impl Iterator<Item = &ScevAddRec> {
        self.add_recs.values()
    }

    pub fn loop_global_mod_recs(
        &self,
        function: &MirFunction,
        latch: BasicBlockId,
    ) -> Vec<ScevGlobalModRec> {
        let Some(block) = function.blocks.get(latch) else {
            return Vec::new();
        };
        block
            .statements
            .iter()
            .enumerate()
            .filter_map(|(write_statement, statement)| {
                let Statement::Assign {
                    place: Place::Global(symbol),
                    rvalue: Rvalue::Use(Operand::Copy(result_place)),
                } = statement
                else {
                    return None;
                };
                let Place::Local(result) = result_place.as_ref() else {
                    return None;
                };
                let transfer = ScalarBlockTransfer::analyze_statements_with_memory_inputs(
                    function,
                    &block.statements[..write_statement],
                )?;
                let memory_inputs = transfer.memory_inputs().collect::<Vec<_>>();
                if memory_inputs.len() != 1
                    || memory_inputs[0] != &Operand::Copy(Box::new(Place::Global(*symbol)))
                {
                    return None;
                }
                let remainder = transfer.output(*result)?;
                let (dividend, modulus) = transfer.binary(remainder, MirBinaryOp::Rem)?;
                let modulus = transfer.constant(modulus)?;
                let (lhs, rhs) = transfer.binary(dividend, MirBinaryOp::Add)?;
                let increment = match (
                    memory_input(&transfer, lhs),
                    transfer.constant(rhs),
                    transfer.constant(lhs),
                    memory_input(&transfer, rhs),
                ) {
                    (true, Some(increment), _, _) | (_, _, Some(increment), true) => increment,
                    _ => return None,
                };
                Some(ScevGlobalModRec {
                    symbol: *symbol,
                    result: *result,
                    increment,
                    modulus,
                    write_statement,
                })
            })
            .collect()
    }
}

fn memory_input(transfer: &ScalarBlockTransfer, value: ScalarValueId) -> bool {
    matches!(transfer.value(value), ScalarValue::MemoryInput)
}

fn loop_inductions(
    function: &MirFunction,
    latch: BasicBlockId,
    def_counts: &HashMap<LocalId, usize>,
) -> Vec<Induction> {
    let Some(block) = function.blocks.get(latch) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut block_defs = HashMap::<LocalId, (usize, &Rvalue)>::new();
    for (index, statement) in block.statements.iter().enumerate() {
        if let Some(induction) = direct_induction(index, statement, def_counts) {
            out.push(induction);
        } else if let Some(induction) =
            delayed_temp_induction(index, statement, &block_defs, def_counts)
        {
            out.push(induction);
        }
        if let Statement::Assign {
            place: Place::Local(local),
            rvalue,
        } = statement
        {
            block_defs.insert(*local, (index, rvalue));
        }
    }
    out.sort_by_key(|induction| induction.local.raw());
    out.dedup_by_key(|induction| induction.local.raw());
    out
}

fn direct_induction(
    index: usize,
    statement: &Statement,
    def_counts: &HashMap<LocalId, usize>,
) -> Option<Induction> {
    let Statement::Assign {
        place: Place::Local(local),
        rvalue,
    } = statement
    else {
        return None;
    };
    let step = induction_step(*local, rvalue)?;
    (def_counts.get(local).copied().unwrap_or(0) == 1).then_some(Induction {
        local: *local,
        step,
        update_statements: vec![index],
    })
}

fn delayed_temp_induction(
    index: usize,
    statement: &Statement,
    block_defs: &HashMap<LocalId, (usize, &Rvalue)>,
    def_counts: &HashMap<LocalId, usize>,
) -> Option<Induction> {
    let Statement::Assign {
        place: Place::Local(local),
        rvalue,
    } = statement
    else {
        return None;
    };
    if def_counts.get(local).copied().unwrap_or(0) != 1 {
        return None;
    }
    let source = local_from_use(rvalue)?;
    let (step, mut update_statements) =
        induction_step_through_defs(*local, source, index, block_defs)?;
    update_statements.push(index);
    Some(Induction {
        local: *local,
        step,
        update_statements,
    })
}

fn induction_step_through_defs(
    local: LocalId,
    mut source: LocalId,
    mut use_index: usize,
    block_defs: &HashMap<LocalId, (usize, &Rvalue)>,
) -> Option<(i32, Vec<usize>)> {
    let mut statements = Vec::new();
    loop {
        let (definition_index, rvalue) = block_defs.get(&source)?;
        // Each copy must consume a definition that precedes it in the latch.
        // Besides proving real block-local def-use, strict index descent makes
        // arbitrarily long chains finite without a sample-shaped depth cap.
        if *definition_index >= use_index {
            return None;
        }
        statements.push(*definition_index);
        if let Some(step) = induction_step(local, rvalue) {
            statements.reverse();
            return Some((step, statements));
        }
        source = local_from_use(rvalue)?;
        use_index = *definition_index;
    }
}

fn induction_step(local: LocalId, rvalue: &Rvalue) -> Option<i32> {
    let Rvalue::Binary {
        op,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return None;
    };
    match op {
        MirBinaryOp::Add => {
            if operand_is_local(lhs, local) {
                operand_i32_const(rhs)
            } else if operand_is_local(rhs, local) {
                operand_i32_const(lhs)
            } else {
                None
            }
        }
        MirBinaryOp::Sub if operand_is_local(lhs, local) => {
            operand_i32_const(rhs).and_then(i32::checked_neg)
        }
        _ => None,
    }
}

fn local_from_use(rvalue: &Rvalue) -> Option<LocalId> {
    let Rvalue::Use(Operand::Copy(place)) = rvalue else {
        return None;
    };
    let Place::Local(local) = place.as_ref() else {
        return None;
    };
    Some(*local)
}

fn loop_initial_value(
    function: &MirFunction,
    cfg: &Cfg,
    natural_loop: &NaturalLoop,
    local: LocalId,
) -> (ScevValue, Option<BasicBlockId>) {
    if local_address_is_taken(function, local) {
        return (ScevValue::Unknown, None);
    }
    let Some(mut block_id) = unique_external_predecessor(cfg, natural_loop) else {
        return (ScevValue::Unknown, None);
    };
    let mut seen = std::collections::HashSet::new();
    while seen.insert(block_id) && !natural_loop.blocks.contains(&block_id) {
        let Some(block) = function.blocks.get(block_id) else {
            break;
        };
        if matches!(
            block.terminator,
            crate::mir::Terminator::Call {
                destination: Some(Place::Local(dst)),
                ..
            } if dst == local
        ) {
            break;
        }
        if let Some(value) = block.statements.iter().rev().find_map(|statement| {
            let Statement::Assign {
                place: Place::Local(dst),
                rvalue,
            } = statement
            else {
                return None;
            };
            (*dst == local).then(|| scev_value_from_rvalue(rvalue))
        }) {
            return (value.unwrap_or(ScevValue::Unknown), Some(block_id));
        }
        let [predecessor] = cfg.predecessors(block_id) else {
            break;
        };
        block_id = *predecessor;
    }
    (ScevValue::Unknown, None)
}

fn scev_value_from_rvalue(rvalue: &Rvalue) -> Option<ScevValue> {
    let Rvalue::Use(operand) = rvalue else {
        return None;
    };
    scev_value_from_operand(operand)
}

fn scev_value_from_operand(operand: &Operand) -> Option<ScevValue> {
    match operand {
        Operand::Const(ConstValue::I32(value)) => Some(ScevValue::ConstI32(*value)),
        Operand::Copy(place) | Operand::Move(place) => match place.as_ref() {
            Place::Local(local) => Some(ScevValue::Local(*local)),
            Place::Global(_) | Place::Deref(_) | Place::Index { .. } => None,
        },
        Operand::Const(ConstValue::F32(_)) => None,
    }
}

fn operand_is_local(operand: &Operand, local: LocalId) -> bool {
    matches!(operand, Operand::Copy(place) if place.as_ref() == &Place::Local(local))
}

fn operand_i32_const(operand: &Operand) -> Option<i32> {
    match operand {
        Operand::Const(ConstValue::I32(value)) => Some(*value),
        Operand::Const(ConstValue::F32(_)) | Operand::Copy(_) | Operand::Move(_) => None,
    }
}
