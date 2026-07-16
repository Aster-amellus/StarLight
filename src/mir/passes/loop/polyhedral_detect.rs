use crate::error::CompileError;
use crate::mir::analysis::polyhedral::scop::{ScopAnalysis, ScopReject};
use crate::mir::analysis::polyhedral::{RegionProofReject, prove_identity_region};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::PassCounters;
use crate::mir::passes::framework::{AnalysisSnapshot, AnalysisUsage, PassInfo};
use crate::mir::{MirFunction, MirProgram};

/// Discovers strict static-control regions and reports their bounded analysis statistics.
pub struct PolyhedralDetect;

impl MirPass for PolyhedralDetect {
    fn info(&self) -> PassInfo {
        PassInfo::new("polyhedral-detect")
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let mut counters = PassCounters::default();
        for function in &program.functions {
            counters.inc("functions_seen");
            if let Err(reason) = ScopAnalysis::preflight(function) {
                counters.inc("regions_considered");
                counters.inc(rejection_counter(reason));
                continue;
            }

            // PERF: LoopNest parent discovery is quadratic in the number of
            // natural loops. Gate on cached LoopInfo before requesting the
            // full snapshot so adversarial CFGs never build that analysis.
            let loop_gate = {
                let loop_info = ctx.analyses.loop_info(function);
                ScopAnalysis::preflight_loop_info(loop_info)
            };
            if let Err(reason) = loop_gate {
                counters.inc("regions_considered");
                counters.inc(rejection_counter(reason));
                continue;
            }

            // PERF: PPoly-0 admits at most 1.5x compile time on the frozen
            // matrix set. Reuse pass-manager analyses instead of rebuilding
            // the O(B^2) dominator matrix in either loop-group round.
            let analyses = ctx.snapshot_function(function, POLYHEDRAL_ANALYSES);
            detect_function(function, &analyses, &mut counters)?;
        }
        counters.record(self.info().name, ctx);
        Ok(PreservedAnalyses::All)
    }
}

const POLYHEDRAL_ANALYSES: AnalysisUsage = AnalysisUsage {
    cfg: true,
    dom: true,
    loops: true,
    loop_nest: true,
    alias: true,
    range: true,
    scev: true,
    ..AnalysisUsage::none()
};

fn detect_function(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    counters: &mut PassCounters,
) -> Result<(), CompileError> {
    let Some(cfg) = analyses.cfg.as_ref() else {
        return Err(missing_analysis("cfg"));
    };
    let Some(dominators) = analyses.dom.as_ref() else {
        return Err(missing_analysis("dominator tree"));
    };
    let Some(loop_info) = analyses.loops.as_ref() else {
        return Err(missing_analysis("loop info"));
    };
    let Some(loop_nest) = analyses.loop_nest.as_ref() else {
        return Err(missing_analysis("loop nest"));
    };
    let Some(scev) = analyses.scev.as_ref() else {
        return Err(missing_analysis("SCEV"));
    };
    let Some(alias) = analyses.alias.as_ref() else {
        return Err(missing_analysis("alias facts"));
    };
    let Some(ranges) = analyses.range.as_ref() else {
        return Err(missing_analysis("range facts"));
    };

    let analysis = ScopAnalysis::from_analyses(
        function, cfg, dominators, loop_info, loop_nest, scev, alias, ranges,
    );
    let statistics = analysis.statistics();
    counters.add("regions_considered", statistics.considered());
    counters.add("regions_accepted", statistics.accepted());

    for region in analysis.regions() {
        counters.add("loops_detected", region.loops().len());
        counters.add("statements_detected", region.statements().len());
        for statement in region.statements() {
            counters.add("accesses_detected", statement.accesses().len());
        }
        match prove_identity_region(region) {
            Ok(summary) => {
                counters.inc("identity_schedule_proven");
                counters.add("dependence_pairs_analyzed", summary.access_pairs());
                counters.add(
                    "dependence_relations_proven_nonempty",
                    summary.dependence_relations(),
                );
                counters.add("schedule_work_units", summary.schedule_work());
            }
            Err(reason) => counters.inc(proof_rejection_counter(reason)),
        }
    }

    for (&reason, &count) in statistics.rejection_counts() {
        counters.add(rejection_counter(reason), count);
    }

    Ok(())
}

const fn proof_rejection_counter(reason: RegionProofReject) -> &'static str {
    match reason {
        RegionProofReject::ScheduleResourceLimit => "proof_rejected_schedule_resource_limit",
        RegionProofReject::ScheduleContract => "proof_rejected_schedule_contract",
        RegionProofReject::DependenceResourceLimit => "proof_rejected_dependence_resource_limit",
        RegionProofReject::DependenceContract => "proof_rejected_dependence_contract",
        RegionProofReject::DependenceUnknown => "proof_rejected_dependence_unknown",
        RegionProofReject::IllegalSchedule => "proof_rejected_illegal_identity_schedule",
        RegionProofReject::LegalityUnknown => "proof_rejected_legality_unknown",
        RegionProofReject::LegalityContract => "proof_rejected_legality_contract",
    }
}

fn missing_analysis(name: &str) -> CompileError {
    CompileError::new(format!(
        "internal error: polyhedral detection did not receive {name}"
    ))
}

const fn rejection_counter(reason: ScopReject) -> &'static str {
    match reason {
        ScopReject::DuplicateLoopHeader => "rejected_duplicate_loop_header",
        ScopReject::NonPerfectNest => "rejected_non_perfect_nest",
        ScopReject::OverlappingLoop => "rejected_overlapping_loop",
        ScopReject::ResidualCycle => "rejected_residual_cycle",
        ScopReject::MissingGotoPreheader => "rejected_missing_goto_preheader",
        ScopReject::NonGotoLatch => "rejected_non_goto_latch",
        ScopReject::MultipleLoopExits => "rejected_multiple_loop_exits",
        ScopReject::NonDedicatedExit => "rejected_non_dedicated_exit",
        ScopReject::UnsupportedInternalControl => "rejected_unsupported_internal_control",
        ScopReject::Call => "rejected_call",
        ScopReject::UnreachableHeader => "rejected_unreachable_header",
        ScopReject::MissingCountedInduction => "rejected_missing_counted_induction",
        ScopReject::AmbiguousCountedInduction => "rejected_ambiguous_counted_induction",
        ScopReject::UnsupportedInductionUpdate => "rejected_unsupported_induction_update",
        ScopReject::NonMonotoneGuard => "rejected_non_monotone_guard",
        ScopReject::NonAffineControl => "rejected_non_affine_control",
        ScopReject::StructuralValueEscape => "rejected_structural_value_escape",
        ScopReject::UnstableSymbol => "rejected_unstable_symbol",
        ScopReject::RawStore => "rejected_raw_store",
        ScopReject::ZeroInitialization => "rejected_zero_initialization",
        ScopReject::AddressTaken => "rejected_address_taken",
        ScopReject::MoveOperand => "rejected_move_operand",
        ScopReject::PointerValue => "rejected_pointer_value",
        ScopReject::UnknownMemoryBase => "rejected_unknown_memory_base",
        ScopReject::NonAffineAccess => "rejected_non_affine_access",
        ScopReject::EmptyRegion => "rejected_empty_region",
        ScopReject::MissingExactReachDomain => "rejected_missing_exact_reach_domain",
        ScopReject::PossibleI32Wrap => "rejected_possible_i32_wrap",
        ScopReject::SolverUnknown => "rejected_solver_unknown",
        ScopReject::RepresentationLimit => "rejected_representation_limit",
    }
}

#[cfg(test)]
mod tests {
    use crate::build_mir;
    use crate::mir::dump_mir;
    use crate::mir::passes::cfg::SimplifyCfg;
    use crate::mir::passes::copy_prop::CopyProp;
    use crate::mir::passes::dead_temp::DeadTempElim;
    use crate::mir::passes::loop_simplify::LoopSimplify;
    use crate::mir::passes::scalar_canonicalization::ScalarCanonicalization;

    use super::*;

    #[test]
    fn detection_preserves_mir_and_reports_positive_and_negative_shapes() {
        let mut positive = prepared_program(
            r#"
            int main() {
                int a[16];
                int i = 0;
                while (i < 16) {
                    a[i] = i + 1;
                    i = i + 1;
                }
                return a[0];
            }
            "#,
        );
        let positive_before = dump_mir(&positive);
        let mut positive_ctx = MirPassContext::default();
        let positive_preserved = run_detector(&mut positive, &mut positive_ctx);

        assert_eq!(positive_preserved, PreservedAnalyses::All);
        assert_eq!(dump_mir(&positive), positive_before);
        assert!(
            positive_ctx
                .stats
                .counter("polyhedral-detect", "regions_considered")
                >= 1
        );
        assert!(
            positive_ctx
                .stats
                .counter("polyhedral-detect", "regions_accepted")
                >= 1
        );
        assert!(
            positive_ctx
                .stats
                .counter("polyhedral-detect", "loops_detected")
                >= 1
        );
        assert!(
            positive_ctx
                .stats
                .counter("polyhedral-detect", "statements_detected")
                >= 1
        );
        assert!(
            positive_ctx
                .stats
                .counter("polyhedral-detect", "accesses_detected")
                >= 1
        );
        assert_eq!(
            positive_ctx
                .stats
                .counter("polyhedral-detect", "identity_schedule_proven"),
            1
        );
        assert!(
            positive_ctx
                .stats
                .counter("polyhedral-detect", "dependence_pairs_analyzed")
                >= 1
        );

        let mut negative = prepared_program(
            r#"
            int main() {
                int i = 0;
                while (i < 4) {
                    putint(i);
                    i = i + 1;
                }
                return 0;
            }
            "#,
        );
        let negative_before = dump_mir(&negative);
        let mut negative_ctx = MirPassContext::default();
        let negative_preserved = run_detector(&mut negative, &mut negative_ctx);

        assert_eq!(negative_preserved, PreservedAnalyses::All);
        assert_eq!(dump_mir(&negative), negative_before);
        assert!(
            negative_ctx
                .stats
                .counter("polyhedral-detect", "rejected_call")
                >= 1
        );
    }

    fn prepared_program(source: &str) -> MirProgram {
        let mut program = match build_mir(source) {
            Ok(program) => program,
            Err(error) => panic!("failed to build MIR fixture: {error}"),
        };
        let mut simplify_cfg = SimplifyCfg;
        if let Err(error) = simplify_cfg.run(&mut program) {
            panic!("failed to simplify MIR fixture CFG: {error}");
        }
        let mut canonicalize_scalars = ScalarCanonicalization;
        if let Err(error) = canonicalize_scalars.run(&mut program) {
            panic!("failed to canonicalize MIR fixture scalars: {error}");
        }
        let mut propagate_copies = CopyProp;
        if let Err(error) = propagate_copies.run(&mut program) {
            panic!("failed to propagate MIR fixture copies: {error}");
        }
        let mut eliminate_dead_temps = DeadTempElim;
        if let Err(error) = eliminate_dead_temps.run(&mut program) {
            panic!("failed to remove dead MIR fixture temps: {error}");
        }
        let mut simplify_loops = LoopSimplify;
        if let Err(error) = simplify_loops.run(&mut program) {
            panic!("failed to canonicalize MIR fixture loops: {error}");
        }
        program
    }

    fn run_detector(program: &mut MirProgram, ctx: &mut MirPassContext) -> PreservedAnalyses {
        let mut pass = PolyhedralDetect;
        match pass.run_with_context(program, ctx) {
            Ok(preserved) => preserved,
            Err(error) => panic!("polyhedral detection failed: {error}"),
        }
    }
}
