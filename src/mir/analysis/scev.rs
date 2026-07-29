use std::collections::{BTreeMap, HashMap, HashSet};

use crate::hir::{ConstValue, ScalarType};
use crate::mir::analysis::affine::AffineExpr;
use crate::mir::analysis::{Cfg, DominatorTree, LoopInfo, NaturalLoop};
use crate::mir::{
    BasicBlockId, LocalId, MirBinaryOp, MirFunction, Operand, Place, Rvalue, Statement, Terminator,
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
    pub step: i32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScevValue {
    ConstI32(i32),
    Local(LocalId),
    Unknown,
}

#[derive(Debug, Clone, Copy)]
struct Induction {
    local: LocalId,
    step: i32,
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
            let loop_blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
            let def_counts = loop_local_def_counts(function, &loop_blocks);
            for induction in loop_inductions(function, latch, &def_counts) {
                let start = loop_initial_value(function, cfg, natural_loop, induction.local)
                    .unwrap_or(ScevValue::Unknown);
                add_recs.insert(
                    (natural_loop.header.raw(), induction.local.raw()),
                    ScevAddRec {
                        loop_header: natural_loop.header,
                        latch,
                        local: induction.local,
                        start,
                        step: induction.step,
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

    pub fn affine_for_operand(
        &self,
        loop_header: BasicBlockId,
        operand: &Operand,
    ) -> Option<AffineExpr> {
        match operand {
            Operand::Const(ConstValue::I32(value)) => Some(AffineExpr::constant(i64::from(*value))),
            Operand::Copy(place) | Operand::Move(place) => {
                self.affine_for_place(loop_header, place)
            }
            Operand::Const(ConstValue::F32(_)) => None,
        }
    }

    pub fn affine_for_place(&self, loop_header: BasicBlockId, place: &Place) -> Option<AffineExpr> {
        let Place::Local(local) = place else {
            return None;
        };

        // This query deliberately exposes only locals and recognized induction
        // variables. It gives LoopAccess/Dependence a common expression object
        // without pretending that arbitrary MIR rvalues have been proven affine.
        if self.add_rec(loop_header, *local).is_some() {
            return Some(AffineExpr::term(*local, 1));
        }
        Some(AffineExpr::term(*local, 1))
    }
}

fn loop_local_def_counts(
    function: &MirFunction,
    loop_blocks: &HashSet<BasicBlockId>,
) -> HashMap<LocalId, usize> {
    let mut counts = HashMap::new();
    for block_id in loop_blocks {
        let Some(block) = function.blocks.get(*block_id) else {
            continue;
        };
        for statement in &block.statements {
            if let Statement::Assign { place, .. } | Statement::ZeroInit { place, .. } = statement {
                count_place_definition(place, &mut counts);
            }
        }
        if let Terminator::Call {
            destination: Some(destination),
            ..
        } = &block.terminator
        {
            count_place_definition(destination, &mut counts);
        }
    }
    counts
}

fn count_place_definition(place: &Place, counts: &mut HashMap<LocalId, usize>) {
    match place {
        Place::Local(local) => {
            *counts.entry(*local).or_insert(0) += 1;
        }
        Place::Index { base, .. } => count_place_definition(base, counts),
        Place::Global(_) | Place::Deref(_) => {}
    }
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
    let mut block_defs = HashMap::<LocalId, &Rvalue>::new();
    for (index, statement) in block.statements.iter().enumerate() {
        if let Some(induction) = direct_induction(statement, def_counts) {
            out.push(induction);
        } else if let Some(induction) = delayed_temp_induction(statement, &block_defs, def_counts) {
            out.push(induction);
        } else if let Some(induction) = temp_induction(
            block.statements.get(index),
            block.statements.get(index + 1),
            def_counts,
        ) {
            out.push(induction);
        }
        if let Statement::Assign {
            place: Place::Local(local),
            rvalue,
        } = statement
        {
            block_defs.insert(*local, rvalue);
        }
    }
    out.sort_by_key(|induction| induction.local.raw());
    out.dedup_by_key(|induction| induction.local.raw());
    out
}

fn direct_induction(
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
    })
}

fn temp_induction(
    first: Option<&Statement>,
    second: Option<&Statement>,
    def_counts: &HashMap<LocalId, usize>,
) -> Option<Induction> {
    let Statement::Assign {
        place: Place::Local(temp),
        rvalue,
    } = first?
    else {
        return None;
    };
    let Statement::Assign {
        place: Place::Local(local),
        rvalue: Rvalue::Use(Operand::Copy(value)),
    } = second?
    else {
        return None;
    };
    if value.as_ref() != &Place::Local(*temp) {
        return None;
    }
    let step = induction_step(*local, rvalue)?;
    (def_counts.get(local).copied().unwrap_or(0) == 1).then_some(Induction {
        local: *local,
        step,
    })
}

fn delayed_temp_induction(
    statement: &Statement,
    block_defs: &HashMap<LocalId, &Rvalue>,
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
    let step = induction_step_through_defs(*local, source, block_defs, 0)?;
    Some(Induction {
        local: *local,
        step,
    })
}

fn induction_step_through_defs(
    local: LocalId,
    source: LocalId,
    block_defs: &HashMap<LocalId, &Rvalue>,
    depth: usize,
) -> Option<i32> {
    if depth > 4 {
        return None;
    }
    let rvalue = block_defs.get(&source)?;
    if let Some(step) = induction_step(local, rvalue) {
        return Some(step);
    }
    let next = local_from_use(rvalue)?;
    induction_step_through_defs(local, next, block_defs, depth + 1)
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
) -> Option<ScevValue> {
    let loop_blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
    let outside_preds = cfg
        .predecessors(natural_loop.header)
        .iter()
        .copied()
        .filter(|pred| !loop_blocks.contains(pred))
        .collect::<Vec<_>>();
    let [preheader] = outside_preds.as_slice() else {
        return None;
    };
    let block = function.blocks.get(*preheader)?;
    block.statements.iter().rev().find_map(|statement| {
        let Statement::Assign {
            place: Place::Local(dst),
            rvalue,
        } = statement
        else {
            return None;
        };
        (*dst == local)
            .then(|| scev_value_from_rvalue(rvalue))
            .flatten()
    })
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
