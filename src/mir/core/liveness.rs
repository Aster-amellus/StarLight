use std::collections::HashSet;

use crate::hir::ScalarType;
use crate::mir::analysis::Cfg;
use crate::mir::core::loop_shape::LaneFactor;
use crate::mir::core::visit::{visit_statement_use_locals, visit_terminator_use_locals};
use crate::mir::{BasicBlockId, LocalId, MirFunction, MirType, Place, Statement, Terminator};

const LOOP_INTEGER_PRESSURE_LIMIT: usize = 20;
// PERF: Lane rewrites are bounded locally before final assembly supplies the
// percentage-growth gate. These caps admit the bounded linear and factor-four
// conditional bodies, but prevent schedule construction from cloning an
// unbounded scalar region.
const MAX_LANE_CLONED_STATEMENTS: usize = 96;
const MAX_LANE_ADDED_BLOCKS: usize = 12;

#[derive(Clone, Default, PartialEq, Eq)]
struct BlockLocalLiveness {
    uses: HashSet<LocalId>,
    defs: HashSet<LocalId>,
    live_in: HashSet<LocalId>,
    live_out: HashSet<LocalId>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct RegisterPressure {
    pub(crate) integer: usize,
    pub(crate) float: usize,
}

/// Estimated dynamic work for one complete group of logical outer iterations.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct LoopDynamicCost {
    pub(crate) loads: usize,
    pub(crate) shared_loads: usize,
    pub(crate) stores: usize,
    pub(crate) branches: usize,
    pub(crate) div_rem: usize,
    pub(crate) calls: usize,
    pub(crate) independent_chains: usize,
    pub(crate) loop_carried_dependency_height: usize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct LoopCodeGrowth {
    cloned_statements: usize,
    added_blocks: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LaneBudget {
    growth: LoopCodeGrowth,
    original: LoopDynamicCost,
    candidate: LoopDynamicCost,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LoopTransformBudgetRejection {
    Unknown,
    Pressure,
    Growth,
    NoDynamicBenefit,
    ExpensiveOperation,
    DependencyHeight,
}

/// Exact pressure projection and structural work estimate for an admitted lane rewrite.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LoopTransformAssessment {
    pub(crate) original_pressure: RegisterPressure,
    pub(crate) candidate_pressure: RegisterPressure,
    pub(crate) cloned_statements: usize,
    pub(crate) added_blocks: usize,
    pub(crate) original: LoopDynamicCost,
    pub(crate) candidate: LoopDynamicCost,
}

impl LoopTransformAssessment {
    pub(crate) fn loads_saved_per_group(self) -> usize {
        self.original.loads.saturating_sub(self.candidate.loads)
    }

    pub(crate) fn branches_saved_per_group(self) -> usize {
        self.original
            .branches
            .saturating_sub(self.candidate.branches)
    }
}

/// Static register-pressure increment admitted for one loop rewrite.
///
/// This is a conservative MIR growth gate, not a substitute for checking the
/// final allocator result for spills and reloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LoopTransformBudget {
    additional: RegisterPressure,
    limit: RegisterPressure,
    lane: Option<LaneBudget>,
}

impl LoopTransformBudget {
    pub(crate) const fn integer(additional: usize) -> Self {
        Self {
            additional: RegisterPressure {
                integer: additional,
                float: 0,
            },
            limit: RegisterPressure {
                integer: LOOP_INTEGER_PRESSURE_LIMIT,
                float: usize::MAX,
            },
            lane: None,
        }
    }

    pub(crate) const fn integer_and_float(
        additional_integer: usize,
        additional_float: usize,
        float_limit: usize,
    ) -> Self {
        Self {
            additional: RegisterPressure {
                integer: additional_integer,
                float: additional_float,
            },
            limit: RegisterPressure {
                integer: LOOP_INTEGER_PRESSURE_LIMIT,
                float: float_limit,
            },
            lane: None,
        }
    }

    /// Extra live state for adjacent-lane integer reductions.
    pub(crate) fn grouped_reduction(factor: LaneFactor, promotion_count: usize) -> Self {
        let width = factor.width();
        let extra_lanes = factor.width() - 1;
        // Each additional lane carries one adjacent index and one accumulator.
        // The promoted invariant replaces the original direct memory operand
        // and dies with each inner-body replay.
        Self::integer(extra_lanes.saturating_mul(2)).with_lane_budget(LaneBudget {
            growth: LoopCodeGrowth {
                cloned_statements: width
                    .saturating_mul(3)
                    .saturating_add(width.saturating_sub(1))
                    .saturating_add(promotion_count)
                    .saturating_add(4),
                added_blocks: 5,
            },
            original: LoopDynamicCost {
                loads: width.saturating_mul(2),
                stores: width,
                branches: width,
                independent_chains: 1,
                loop_carried_dependency_height: 1,
                ..LoopDynamicCost::default()
            },
            candidate: LoopDynamicCost {
                loads: width.saturating_add(1),
                shared_loads: 1,
                stores: width,
                branches: 1,
                independent_chains: width,
                loop_carried_dependency_height: 1,
                ..LoopDynamicCost::default()
            },
        })
    }

    /// Extra live state when independent lane products are kept until every
    /// product in the group has been issued.
    pub(crate) fn grouped_reduction_interleaved(
        factor: LaneFactor,
        promotion_count: usize,
    ) -> Self {
        let mut budget = Self::grouped_reduction(factor, promotion_count);
        // PERF: The sequential schedule reuses one product temporary. The
        // interleaved schedule needs one product per lane so the backend can
        // issue independent multiplies before their accumulator consumers.
        // LaneFactor is restricted to 2/4/8, so this addition cannot overflow.
        budget.additional.integer += factor.width() - 1;
        budget
    }

    /// Extra live state for strict-FP pointwise lane replay.
    pub(crate) fn grouped_pointwise(
        factor: LaneFactor,
        float_limit: usize,
        lane_statement_count: usize,
        private_pressure: RegisterPressure,
    ) -> Self {
        let width = factor.width();
        let extra_lanes = factor.width() - 1;
        // One integer lane index is always widened. Every scalar temporary in
        // `private_pressure` also needs one copy for each additional lane.
        // The width lane operands and one shared value are new FP live ranges.
        let additional_integer = extra_lanes + extra_lanes * private_pressure.integer;
        let additional_float = width + 1 + extra_lanes * private_pressure.float;
        Self::integer_and_float(additional_integer, additional_float, float_limit).with_lane_budget(
            LaneBudget {
                growth: LoopCodeGrowth {
                    cloned_statements: width
                        .saturating_mul(lane_statement_count.saturating_add(3))
                        .saturating_add(4),
                    added_blocks: width.saturating_add(4),
                },
                original: LoopDynamicCost {
                    loads: width.saturating_mul(2),
                    stores: width,
                    branches: width,
                    independent_chains: 1,
                    loop_carried_dependency_height: 2,
                    ..LoopDynamicCost::default()
                },
                candidate: LoopDynamicCost {
                    loads: width.saturating_add(1),
                    shared_loads: 1,
                    stores: width,
                    branches: 1,
                    independent_chains: width,
                    loop_carried_dependency_height: 2,
                    ..LoopDynamicCost::default()
                },
            },
        )
    }

    /// Extra live state for an all-active predicated pointwise replay.
    pub(crate) fn grouped_predicated_pointwise(
        factor: LaneFactor,
        value_type: ScalarType,
        integer_limit: usize,
        float_limit: usize,
        lane_statement_count: usize,
        predicate_statement_count: usize,
        private_pressure: RegisterPressure,
    ) -> Self {
        let width = factor.width();
        let extra_lanes = width - 1;
        // PERF: Predicate values are materialized once per lane outside the
        // inner loop. Count them in their register class; the common value is
        // one additional live range shared by every replayed lane.
        let mut additional = RegisterPressure {
            integer: extra_lanes + extra_lanes * private_pressure.integer,
            float: extra_lanes * private_pressure.float,
        };
        match value_type {
            ScalarType::I32 | ScalarType::CInteger(_) => additional.integer += width + 1,
            ScalarType::F32 | ScalarType::F64 => additional.float += width + 1,
        }
        Self {
            additional,
            limit: RegisterPressure {
                integer: integer_limit,
                float: float_limit,
            },
            lane: None,
        }
        .with_lane_budget(LaneBudget {
            growth: LoopCodeGrowth {
                cloned_statements: width
                    .saturating_mul(
                        lane_statement_count
                            .saturating_add(predicate_statement_count)
                            .saturating_add(4),
                    )
                    .saturating_add(4),
                added_blocks: width.saturating_mul(2).saturating_add(4),
            },
            // Predicate loads and branches occur in both schedules. The hot
            // win is one shared common-row load and one inner backedge for the
            // all-active group; a failed predicate runs the scalar fallback.
            original: LoopDynamicCost {
                loads: width.saturating_mul(3),
                stores: width,
                branches: width.saturating_mul(2),
                independent_chains: 1,
                loop_carried_dependency_height: 2,
                ..LoopDynamicCost::default()
            },
            candidate: LoopDynamicCost {
                loads: width.saturating_mul(2).saturating_add(1),
                shared_loads: 1,
                stores: width,
                branches: width.saturating_add(1),
                independent_chains: width,
                loop_carried_dependency_height: 2,
                ..LoopDynamicCost::default()
            },
        })
    }

    /// Extra live state for a predicated integer lane schedule.
    pub(crate) fn grouped_conditional(
        factor: LaneFactor,
        predicate_statement_count: usize,
        promotion_count: usize,
    ) -> Self {
        let width = factor.width();
        let extra_lanes = factor.width() - 1;
        // Each additional lane carries one adjacent index and one accumulator;
        // four more values cover the predicate/product/address cohort.
        Self::integer(extra_lanes.saturating_mul(2).saturating_add(4)).with_lane_budget(
            LaneBudget {
                growth: LoopCodeGrowth {
                    cloned_statements: width
                        .saturating_mul(predicate_statement_count.saturating_add(4))
                        .saturating_add(promotion_count)
                        .saturating_add(4),
                    added_blocks: width.saturating_mul(2).saturating_add(4),
                },
                // Predicate loads remain lane-private. The quantified win here is
                // one shared loop backedge for the group, not speculative CSE.
                original: LoopDynamicCost {
                    stores: width,
                    branches: width.saturating_mul(2),
                    independent_chains: 1,
                    loop_carried_dependency_height: 2,
                    ..LoopDynamicCost::default()
                },
                candidate: LoopDynamicCost {
                    stores: width,
                    branches: width.saturating_add(1),
                    independent_chains: width,
                    loop_carried_dependency_height: 2,
                    ..LoopDynamicCost::default()
                },
            },
        )
    }

    /// Accounts for the wider steady state and scalar tail emitted by a
    /// bounded inner replay.
    pub(crate) fn with_inner_replay(mut self, additional_cloned_statements: usize) -> Self {
        // PERF: The loop-invariant replay limit is one additional integer live
        // range for either factor two or four. It consumes one target-reserved
        // control register rather than a lane-state slot, so move the
        // projection and cap together; final assembly remains the spill gate.
        self.additional.integer = self.additional.integer.saturating_add(1);
        self.limit.integer = self.limit.integer.saturating_add(1);
        if let Some(lane) = &mut self.lane {
            // PERF: The replay schedule batches backedges and cursor increments
            // at the cost of one cloned scalar tail and four CFG blocks. Final
            // assembly still owns the spill/frame gate.
            lane.growth.cloned_statements = lane
                .growth
                .cloned_statements
                .saturating_add(additional_cloned_statements);
            lane.growth.added_blocks = lane.growth.added_blocks.saturating_add(4);
        }
        self
    }

    pub(crate) fn admits(self, existing: RegisterPressure) -> bool {
        self.projected_pressure(existing)
            .is_some_and(|projected| self.pressure_admits(projected))
    }

    pub(crate) fn assess_lane(
        self,
        existing: RegisterPressure,
    ) -> Result<LoopTransformAssessment, LoopTransformBudgetRejection> {
        let projected = self
            .projected_pressure(existing)
            .ok_or(LoopTransformBudgetRejection::Unknown)?;
        if !self.pressure_admits(projected) {
            return Err(LoopTransformBudgetRejection::Pressure);
        }
        let lane = self.lane.ok_or(LoopTransformBudgetRejection::Unknown)?;
        if lane.growth.cloned_statements > MAX_LANE_CLONED_STATEMENTS
            || lane.growth.added_blocks > MAX_LANE_ADDED_BLOCKS
        {
            return Err(LoopTransformBudgetRejection::Growth);
        }
        if lane.candidate.loads >= lane.original.loads
            && lane.candidate.branches >= lane.original.branches
        {
            return Err(LoopTransformBudgetRejection::NoDynamicBenefit);
        }
        if lane.candidate.stores > lane.original.stores
            || lane.candidate.div_rem > lane.original.div_rem
            || lane.candidate.calls > lane.original.calls
        {
            return Err(LoopTransformBudgetRejection::ExpensiveOperation);
        }
        if lane.candidate.loop_carried_dependency_height
            > lane.original.loop_carried_dependency_height
        {
            return Err(LoopTransformBudgetRejection::DependencyHeight);
        }
        Ok(LoopTransformAssessment {
            original_pressure: existing,
            candidate_pressure: projected,
            cloned_statements: lane.growth.cloned_statements,
            added_blocks: lane.growth.added_blocks,
            original: lane.original,
            candidate: lane.candidate,
        })
    }

    fn with_lane_budget(mut self, lane: LaneBudget) -> Self {
        self.lane = Some(lane);
        self
    }

    fn projected_pressure(self, existing: RegisterPressure) -> Option<RegisterPressure> {
        Some(RegisterPressure {
            integer: existing.integer.checked_add(self.additional.integer)?,
            float: existing.float.checked_add(self.additional.float)?,
        })
    }

    fn pressure_admits(self, projected: RegisterPressure) -> bool {
        projected.integer <= self.limit.integer && projected.float <= self.limit.float
    }
}

/// Returns the peak simultaneously live MIR values by register class.
pub(crate) fn peak_register_pressure(
    function: &MirFunction,
    cfg: &Cfg,
    measured_blocks: &HashSet<BasicBlockId>,
) -> RegisterPressure {
    LocalLiveness::new(function, cfg).peak_in_blocks(function, measured_blocks)
}

/// Reusable whole-function scalar-local liveness.
///
/// The same fixed point serves loop-closed live-out queries and MIR
/// integer-pressure gates. A call's arguments are uses in the call block and
/// its destination is a definition before the normal successor, so an
/// incoming destination value remains live only when an argument reads it.
/// Every query must use the same, still-unmodified function and CFG that were
/// supplied to [`LocalLiveness::new`].
pub(crate) struct LocalLiveness {
    liveness: Vec<BlockLocalLiveness>,
}

impl LocalLiveness {
    pub(crate) fn new(function: &MirFunction, cfg: &Cfg) -> Self {
        let mut liveness = function
            .blocks
            .iter()
            .map(|(_, block)| {
                let mut data = BlockLocalLiveness::default();
                for statement in &block.statements {
                    let mut uses = Vec::new();
                    visit_statement_use_locals(statement, &mut |local| uses.push(local));
                    for local in uses {
                        if !data.defs.contains(&local) {
                            data.uses.insert(local);
                        }
                    }
                    if let Some(local) = statement_defined_local(statement) {
                        data.defs.insert(local);
                    }
                }
                let mut uses = Vec::new();
                visit_terminator_use_locals(&block.terminator, &mut |local| uses.push(local));
                for local in uses {
                    if !data.defs.contains(&local) {
                        data.uses.insert(local);
                    }
                }
                if let Some(local) = terminator_defined_local(&block.terminator) {
                    data.defs.insert(local);
                }
                data
            })
            .collect::<Vec<_>>();
        let block_ids = function
            .blocks
            .iter()
            .map(|(block_id, _)| block_id)
            .collect::<Vec<_>>();

        loop {
            let mut changed = false;
            for block_id in block_ids.iter().rev().copied() {
                let index = block_id.raw() as usize;
                let mut live_out = HashSet::new();
                for successor in cfg.successors(block_id) {
                    if let Some(successor_data) = liveness.get(successor.raw() as usize) {
                        live_out.extend(successor_data.live_in.iter().copied());
                    }
                }
                let mut live_in = liveness[index].uses.clone();
                live_in.extend(
                    live_out
                        .iter()
                        .filter(|local| !liveness[index].defs.contains(local))
                        .copied(),
                );
                if live_in != liveness[index].live_in || live_out != liveness[index].live_out {
                    liveness[index].live_in = live_in;
                    liveness[index].live_out = live_out;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        Self { liveness }
    }

    pub(crate) fn is_live_in(&self, block: BasicBlockId, local: LocalId) -> bool {
        self.liveness
            .get(block.raw() as usize)
            .is_none_or(|data| data.live_in.contains(&local))
    }

    pub(crate) fn peak_in_blocks(
        &self,
        function: &MirFunction,
        measured_blocks: &HashSet<BasicBlockId>,
    ) -> RegisterPressure {
        self.peak_in_blocks_with_forced_live(function, measured_blocks, &HashSet::new())
    }

    /// Projects pressure after existing locals become live throughout a region.
    ///
    /// This differs from adding one register per local: a local may already be
    /// live at the original peak, so the projection must take the union at
    /// every program point.
    pub(crate) fn peak_in_blocks_with_forced_live(
        &self,
        function: &MirFunction,
        measured_blocks: &HashSet<BasicBlockId>,
        forced_live: &HashSet<LocalId>,
    ) -> RegisterPressure {
        let mut peak = RegisterPressure::default();
        for block_id in measured_blocks {
            let Some(block) = function.blocks.get(*block_id) else {
                continue;
            };
            let Some(data) = self.liveness.get(block_id.raw() as usize) else {
                continue;
            };
            let mut live = data.live_out.clone();
            live.extend(forced_live.iter().copied());
            apply_terminator_liveness(&block.terminator, &mut live);
            live.extend(forced_live.iter().copied());
            peak.include(live_pressure(function, &live));
            for statement in block.statements.iter().rev() {
                if let Some(local) = statement_defined_local(statement) {
                    live.remove(&local);
                }
                visit_statement_use_locals(statement, &mut |local| {
                    live.insert(local);
                });
                live.extend(forced_live.iter().copied());
                peak.include(live_pressure(function, &live));
            }
        }
        peak
    }
}

impl RegisterPressure {
    fn include(&mut self, other: Self) {
        self.integer = self.integer.max(other.integer);
        self.float = self.float.max(other.float);
    }
}

fn apply_terminator_liveness(terminator: &Terminator, live: &mut HashSet<LocalId>) {
    if let Some(local) = terminator_defined_local(terminator) {
        live.remove(&local);
    }
    visit_terminator_use_locals(terminator, &mut |local| {
        live.insert(local);
    });
}

fn statement_defined_local(statement: &Statement) -> Option<LocalId> {
    match statement {
        Statement::Assign {
            place: Place::Local(local),
            ..
        }
        | Statement::StorePointer {
            place: Place::Local(local),
            ..
        }
        | Statement::ZeroInit {
            place: Place::Local(local),
            ..
        } => Some(*local),
        Statement::Assign { .. }
        | Statement::Store { .. }
        | Statement::StorePointer { .. }
        | Statement::ZeroInit { .. } => None,
    }
}

fn terminator_defined_local(terminator: &Terminator) -> Option<LocalId> {
    match terminator {
        Terminator::Call {
            destination: Some(Place::Local(local)),
            ..
        } => Some(*local),
        Terminator::Goto(_)
        | Terminator::SwitchBool { .. }
        | Terminator::SwitchInt { .. }
        | Terminator::Call { .. }
        | Terminator::Return(_)
        | Terminator::Unreachable => None,
    }
}

fn live_pressure(function: &MirFunction, live: &HashSet<LocalId>) -> RegisterPressure {
    let mut pressure = RegisterPressure::default();
    for local in live {
        match function.locals.get(*local).map(|decl| decl.ty) {
            Some(MirType::I32 | MirType::CInteger(_) | MirType::Pointer { .. }) => {
                pressure.integer += 1
            }
            Some(MirType::F32 | MirType::F64) => pressure.float += 1,
            Some(MirType::Vector(_) | MirType::Mask(_)) => pressure.integer += 1,
            Some(MirType::Void) | None => {}
        }
    }
    pressure
}

#[cfg(test)]
mod tests {
    use crate::collection::Arena;
    use crate::hir::{FunctionSig, HirType, SymbolId};
    use crate::mir::{
        BasicBlock, BasicBlockId, LocalDecl, MirFunction, MirType, Operand, Place, Terminator,
    };

    use crate::mir::analysis::Cfg;
    use crate::mir::core::loop_shape::LaneFactor;

    use super::{
        LaneBudget, LocalLiveness, LoopCodeGrowth, LoopDynamicCost, LoopTransformBudget,
        LoopTransformBudgetRejection, RegisterPressure,
    };

    #[test]
    fn lane_budget_records_dynamic_savings_and_projected_pressure() {
        let factor = LaneFactor::DESCENDING[1];
        let assessment = LoopTransformBudget::grouped_reduction(factor, 1)
            .assess_lane(RegisterPressure {
                integer: 10,
                float: 0,
            })
            .unwrap_or_else(|reject| panic!("unexpected budget rejection: {reject:?}"));

        assert_eq!(assessment.original_pressure.integer, 10);
        assert_eq!(assessment.candidate_pressure.integer, 16);
        assert_eq!(assessment.loads_saved_per_group(), 3);
        assert_eq!(assessment.branches_saved_per_group(), 3);
        assert_eq!(assessment.candidate.independent_chains, 4);

        let interleaved = LoopTransformBudget::grouped_reduction_interleaved(factor, 1)
            .assess_lane(RegisterPressure {
                integer: 10,
                float: 0,
            })
            .unwrap_or_else(|reject| panic!("unexpected budget rejection: {reject:?}"));
        assert_eq!(interleaved.candidate_pressure.integer, 19);

        let pointwise = LoopTransformBudget::grouped_pointwise(
            factor,
            24,
            5,
            RegisterPressure {
                integer: 1,
                float: 2,
            },
        )
        .assess_lane(RegisterPressure {
            integer: 8,
            float: 1,
        })
        .unwrap_or_else(|reject| panic!("unexpected budget rejection: {reject:?}"));
        assert_eq!(pointwise.candidate_pressure.integer, 14);
        assert_eq!(pointwise.candidate_pressure.float, 12);

        let paired = LoopTransformBudget::grouped_pointwise(
            factor,
            24,
            5,
            RegisterPressure {
                integer: 1,
                float: 2,
            },
        )
        .with_inner_replay(25)
        .assess_lane(RegisterPressure {
            integer: 8,
            float: 1,
        })
        .unwrap_or_else(|reject| panic!("unexpected pair budget rejection: {reject:?}"));
        assert_eq!(
            paired.candidate_pressure.integer,
            pointwise.candidate_pressure.integer + 1
        );
        assert_eq!(
            paired.candidate_pressure.float,
            pointwise.candidate_pressure.float
        );
        assert_eq!(paired.cloned_statements, pointwise.cloned_statements + 25);
        assert_eq!(paired.added_blocks, pointwise.added_blocks + 4);
    }

    #[test]
    fn lane_budget_rejects_pressure_growth_and_missing_dynamic_benefit() {
        let factor = LaneFactor::DESCENDING[0];
        assert_eq!(
            LoopTransformBudget::grouped_reduction(factor, 1).assess_lane(RegisterPressure {
                integer: 10,
                float: 0,
            }),
            Err(LoopTransformBudgetRejection::Pressure)
        );

        let no_benefit = LoopTransformBudget::integer(0).with_lane_budget(LaneBudget {
            growth: LoopCodeGrowth {
                cloned_statements: 1,
                added_blocks: 1,
            },
            original: LoopDynamicCost::default(),
            candidate: LoopDynamicCost::default(),
        });
        assert_eq!(
            no_benefit.assess_lane(RegisterPressure::default()),
            Err(LoopTransformBudgetRejection::NoDynamicBenefit)
        );

        let excessive_growth = LoopTransformBudget::integer(0).with_lane_budget(LaneBudget {
            growth: LoopCodeGrowth {
                cloned_statements: super::MAX_LANE_CLONED_STATEMENTS + 1,
                added_blocks: 1,
            },
            original: LoopDynamicCost {
                branches: 2,
                ..LoopDynamicCost::default()
            },
            candidate: LoopDynamicCost {
                branches: 1,
                ..LoopDynamicCost::default()
            },
        });
        assert_eq!(
            excessive_growth.assess_lane(RegisterPressure::default()),
            Err(LoopTransformBudgetRejection::Growth)
        );

        let predicated_factor_four = LoopTransformBudget::grouped_predicated_pointwise(
            LaneFactor::DESCENDING[1],
            crate::hir::ScalarType::I32,
            25,
            24,
            4,
            2,
            RegisterPressure {
                integer: 1,
                float: 0,
            },
        );
        assert_eq!(
            predicated_factor_four
                .with_inner_replay(1)
                .assess_lane(RegisterPressure {
                    integer: 8,
                    float: 0,
                }),
            Err(LoopTransformBudgetRejection::Growth),
            "a pair schedule must fall back when its four CFG blocks exceed the cap"
        );

        assert_eq!(
            LoopTransformBudget::grouped_reduction(LaneFactor::DESCENDING[2], 1).assess_lane(
                RegisterPressure {
                    integer: usize::MAX,
                    float: 0,
                }
            ),
            Err(LoopTransformBudgetRejection::Unknown)
        );
    }

    #[test]
    fn lane_budget_rejects_expensive_operations_and_longer_dependencies() {
        let expensive = LoopTransformBudget::integer(0).with_lane_budget(LaneBudget {
            growth: LoopCodeGrowth {
                cloned_statements: 1,
                added_blocks: 1,
            },
            original: LoopDynamicCost {
                branches: 2,
                ..LoopDynamicCost::default()
            },
            candidate: LoopDynamicCost {
                stores: 1,
                branches: 1,
                ..LoopDynamicCost::default()
            },
        });
        assert_eq!(
            expensive.assess_lane(RegisterPressure::default()),
            Err(LoopTransformBudgetRejection::ExpensiveOperation)
        );

        let longer_dependency = LoopTransformBudget::integer(0).with_lane_budget(LaneBudget {
            growth: LoopCodeGrowth {
                cloned_statements: 1,
                added_blocks: 1,
            },
            original: LoopDynamicCost {
                branches: 2,
                loop_carried_dependency_height: 1,
                ..LoopDynamicCost::default()
            },
            candidate: LoopDynamicCost {
                branches: 1,
                loop_carried_dependency_height: 2,
                ..LoopDynamicCost::default()
            },
        });
        assert_eq!(
            longer_dependency.assess_lane(RegisterPressure::default()),
            Err(LoopTransformBudgetRejection::DependencyHeight)
        );
    }

    #[test]
    fn call_destination_kills_the_incoming_value_after_argument_reads() {
        let mut locals = Arena::new();
        let value = locals.push(LocalDecl::named_temp("value", MirType::I32));
        let mut blocks = Arena::new();
        blocks.push(BasicBlock {
            statements: Vec::new(),
            terminator: Terminator::Call {
                callee: SymbolId::from_raw(1),
                args: Vec::new(),
                destination: Some(Place::Local(value)),
                target: BasicBlockId::from_raw(1),
            },
        });
        blocks.push(BasicBlock {
            statements: Vec::new(),
            terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(value))))),
        });
        let mut function = MirFunction {
            symbol: SymbolId::from_raw(0),
            sig: FunctionSig {
                params: Vec::new(),
                ret: HirType::I32,
            },
            locals,
            blocks,
            entry: BasicBlockId::from_raw(0),
        };

        let cfg = Cfg::new(&function);
        let liveness = LocalLiveness::new(&function, &cfg);
        assert!(!liveness.is_live_in(function.entry, value));

        let Some(entry) = function.blocks.get_mut(function.entry) else {
            panic!("missing entry block");
        };
        let Terminator::Call { args, .. } = &mut entry.terminator else {
            panic!("expected call entry");
        };
        args.push(Operand::Copy(Box::new(Place::Local(value))));
        let cfg = Cfg::new(&function);
        let liveness = LocalLiveness::new(&function, &cfg);
        assert!(liveness.is_live_in(function.entry, value));
    }
}
