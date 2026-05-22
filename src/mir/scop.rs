use std::collections::{HashMap, HashSet};

use crate::hir::{ConstValue, ScalarType};
use crate::mir::affine::{
    AffineConstraint, AffineConstraintKind, AffineExpr, AffineMap, AffineVar, IntegerSet,
};
use crate::mir::analysis::alias::{AliasFacts, MemoryBase};
use crate::mir::analysis::scev::{ScevAddRec, ScevAnalysis, ScevValue};
use crate::mir::analysis::{Cfg, DominatorTree, LoopInfo, NaturalLoop};
use crate::mir::{
    BasicBlockId, LocalId, MirBinaryOp, MirFunction, Operand, Place, Rvalue, Statement, Terminator,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopAnalysis {
    scops: Vec<Scop>,
}

impl ScopAnalysis {
    pub fn new(function: &MirFunction) -> Self {
        let cfg = Cfg::new(function);
        let doms = DominatorTree::new(function, &cfg);
        let loops = LoopInfo::new(function, &cfg, &doms);
        let scev = ScevAnalysis::new(function);
        let alias = AliasFacts::new(function);
        Self::new_with_analyses(function, &cfg, &loops, &scev, &alias)
    }

    pub fn new_with_analyses(
        function: &MirFunction,
        cfg: &Cfg,
        loops: &LoopInfo,
        scev: &ScevAnalysis,
        alias: &AliasFacts,
    ) -> Self {
        let mut covered_loop_headers = HashSet::new();
        let mut scops = Vec::new();
        for natural_loop in &loops.loops {
            if let Some(scop) =
                detect_two_loop_scop(function, cfg, loops, scev, alias, natural_loop)
            {
                for scop_loop in &scop.loops {
                    covered_loop_headers.insert(scop_loop.header);
                }
                scops.push(scop);
            }
        }
        for natural_loop in &loops.loops {
            if covered_loop_headers.contains(&natural_loop.header) {
                continue;
            }
            if let Some(scop) = detect_single_loop_scop(function, cfg, scev, alias, natural_loop) {
                scops.push(scop);
            }
        }
        Self { scops }
    }

    pub fn scops(&self) -> &[Scop] {
        &self.scops
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Scop {
    pub header: BasicBlockId,
    pub latch: BasicBlockId,
    pub preheader: BasicBlockId,
    pub loops: Vec<ScopLoop>,
    pub statements: Vec<ScopStmt>,
    pub dependences: Vec<ScopDependence>,
}

impl Scop {
    pub fn interchange_legality(
        &self,
        outer_depth: usize,
        inner_depth: usize,
    ) -> ScopInterchangeLegality {
        if outer_depth + 1 != inner_depth || inner_depth >= self.loops.len() || self.loops.len() < 2
        {
            return ScopInterchangeLegality::Illegal(ScopInterchangeRejectReason::NonAdjacentLoops);
        }

        for (index, dependence) in self.dependences.iter().enumerate() {
            match dependence.distance_after_swap(outer_depth, inner_depth) {
                Some(swapped) if lexicographically_non_negative(&swapped) => {}
                Some(swapped) => {
                    return ScopInterchangeLegality::Illegal(
                        ScopInterchangeRejectReason::NegativeDependenceAfterSwap {
                            dependence: index,
                            distance: swapped,
                        },
                    );
                }
                None => {
                    return ScopInterchangeLegality::Illegal(
                        ScopInterchangeRejectReason::UnsupportedDependence { dependence: index },
                    );
                }
            }
        }

        ScopInterchangeLegality::Legal
    }

    pub fn can_interchange_loops(&self, outer_depth: usize, inner_depth: usize) -> bool {
        self.interchange_legality(outer_depth, inner_depth) == ScopInterchangeLegality::Legal
    }

    pub fn interchange_locality(
        &self,
        outer_depth: usize,
        inner_depth: usize,
    ) -> ScopInterchangeLocality {
        let legality = self.interchange_legality(outer_depth, inner_depth);
        let mut locality = ScopInterchangeLocality {
            legality,
            improved_accesses: 0,
            worsened_accesses: 0,
            unchanged_accesses: 0,
        };
        if locality.legality != ScopInterchangeLegality::Legal {
            return locality;
        }

        for access in self.affine_accesses() {
            match access_interchange_locality(access, outer_depth, inner_depth) {
                InterchangeAccessLocality::Improved => locality.improved_accesses += 1,
                InterchangeAccessLocality::Worsened => locality.worsened_accesses += 1,
                InterchangeAccessLocality::Unchanged => locality.unchanged_accesses += 1,
            }
        }
        locality
    }

    pub fn profitable_interchange_candidates(&self) -> Vec<ScopInterchangeCandidate> {
        if self.loops.len() < 2 {
            return Vec::new();
        }
        (0..self.loops.len() - 1)
            .filter_map(|outer_depth| {
                let inner_depth = outer_depth + 1;
                let locality = self.interchange_locality(outer_depth, inner_depth);
                locality
                    .is_profitable()
                    .then_some(ScopInterchangeCandidate {
                        outer_depth,
                        inner_depth,
                        locality,
                    })
            })
            .collect()
    }

    pub fn profitable_interchange_plans(&self) -> Vec<ScopInterchangePlan> {
        self.profitable_interchange_candidates()
            .into_iter()
            .map(|candidate| ScopInterchangePlan {
                before: ScopSchedule::identity(self.loops.len()),
                after: ScopSchedule::interchanged(
                    self.loops.len(),
                    candidate.outer_depth,
                    candidate.inner_depth,
                ),
                candidate,
            })
            .collect()
    }

    pub fn profitable_interchange_feature_vectors(&self) -> Vec<ScopInterchangeFeatureVector> {
        self.profitable_interchange_plans()
            .into_iter()
            .map(|plan| plan.feature_vector(self))
            .collect()
    }

    pub fn select_interchange_plans_with_tuning(
        &self,
        database: &ScopScheduleTuningDatabase,
        target_fingerprint: &str,
    ) -> Vec<ScopSelectedInterchangePlan> {
        self.profitable_interchange_plans()
            .into_iter()
            .map(|plan| {
                let selection = plan.select_with_tuning(self, database, target_fingerprint);
                ScopSelectedInterchangePlan { plan, selection }
            })
            .collect()
    }

    pub fn best_interchange_plan_with_tuning(
        &self,
        database: &ScopScheduleTuningDatabase,
        target_fingerprint: &str,
    ) -> Option<ScopSelectedInterchangePlan> {
        self.select_interchange_plans_with_tuning(database, target_fingerprint)
            .into_iter()
            .filter(|selected| selected.selection.decision.is_accept())
            .min_by(compare_selected_interchange_plans)
    }

    fn affine_accesses(&self) -> impl Iterator<Item = &AffineAccess> {
        self.statements
            .iter()
            .flat_map(|statement| statement.reads.iter().chain(statement.writes.iter()))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScopInterchangeLegality {
    Legal,
    Illegal(ScopInterchangeRejectReason),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScopInterchangeRejectReason {
    NonAdjacentLoops,
    UnsupportedDependence {
        dependence: usize,
    },
    NegativeDependenceAfterSwap {
        dependence: usize,
        distance: Vec<i64>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopInterchangeLocality {
    pub legality: ScopInterchangeLegality,
    pub improved_accesses: usize,
    pub worsened_accesses: usize,
    pub unchanged_accesses: usize,
}

impl ScopInterchangeLocality {
    pub fn is_profitable(&self) -> bool {
        self.legality == ScopInterchangeLegality::Legal
            && self.improved_accesses > self.worsened_accesses
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopInterchangeCandidate {
    pub outer_depth: usize,
    pub inner_depth: usize,
    pub locality: ScopInterchangeLocality,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopInterchangePlan {
    pub candidate: ScopInterchangeCandidate,
    pub before: ScopSchedule,
    pub after: ScopSchedule,
}

impl ScopInterchangePlan {
    pub fn trace(&self) -> ScopScheduleTrace {
        ScopScheduleTrace {
            loop_count: self.before.order.len(),
            ops: vec![ScopScheduleOp::Interchange {
                outer_depth: self.candidate.outer_depth,
                inner_depth: self.candidate.inner_depth,
            }],
            final_schedule: self.after.clone(),
        }
    }

    pub fn feature_vector(&self, scop: &Scop) -> ScopInterchangeFeatureVector {
        let mut features = ScopInterchangeFeatureVector {
            trace_key: self.trace().stable_key(),
            loop_count: scop.loops.len(),
            statement_count: scop.statements.len(),
            read_count: 0,
            write_count: 0,
            dependence_count: scop.dependences.len(),
            flow_dependences: 0,
            anti_dependences: 0,
            output_dependences: 0,
            loop_independent_dependences: 0,
            forward_dependences: 0,
            vector_dependences: 0,
            unknown_dependences: 0,
            outer_depth: self.candidate.outer_depth,
            inner_depth: self.candidate.inner_depth,
            improved_accesses: self.candidate.locality.improved_accesses,
            worsened_accesses: self.candidate.locality.worsened_accesses,
            unchanged_accesses: self.candidate.locality.unchanged_accesses,
        };

        for statement in &scop.statements {
            features.read_count += statement.reads.len();
            features.write_count += statement.writes.len();
        }
        for dependence in &scop.dependences {
            match dependence.kind {
                ScopDependenceKind::Flow => features.flow_dependences += 1,
                ScopDependenceKind::Anti => features.anti_dependences += 1,
                ScopDependenceKind::Output => features.output_dependences += 1,
            }
            match dependence.distance {
                ScopDependenceDistance::LoopIndependent => {
                    features.loop_independent_dependences += 1;
                }
                ScopDependenceDistance::Forward(_) => features.forward_dependences += 1,
                ScopDependenceDistance::Vector(_) => features.vector_dependences += 1,
                ScopDependenceDistance::Unknown => features.unknown_dependences += 1,
            }
        }

        features
    }

    pub fn select_with_tuning(
        &self,
        scop: &Scop,
        database: &ScopScheduleTuningDatabase,
        target_fingerprint: &str,
    ) -> ScopInterchangeSelection {
        let features = self.feature_vector(scop);
        let trace_key = features.trace_key.clone();
        let feature_key = features.stable_key();

        if !self.candidate.locality.is_profitable() {
            return ScopInterchangeSelection {
                trace_key,
                feature_key,
                decision: ScopInterchangeDecision::Reject {
                    reason: ScopInterchangeSelectionRejectReason::NotProfitable,
                },
            };
        }

        if let Some(record) = database.best_successful_record(target_fingerprint, &trace_key) {
            if let ScopScheduleTuningOutcome::Correct {
                median_ns,
                p95_ns,
                compile_ms,
            } = &record.outcome
            {
                return ScopInterchangeSelection {
                    trace_key,
                    feature_key,
                    decision: ScopInterchangeDecision::AcceptMeasured {
                        median_ns: *median_ns,
                        p95_ns: *p95_ns,
                        compile_ms: *compile_ms,
                    },
                };
            }
        }

        let known_failure = database
            .records_for(target_fingerprint, &trace_key)
            .find_map(|record| match &record.outcome {
                ScopScheduleTuningOutcome::Correct { .. } => None,
                ScopScheduleTuningOutcome::Incorrect => {
                    Some(ScopInterchangeSelectionRejectReason::KnownIncorrect)
                }
                ScopScheduleTuningOutcome::Rejected { reason } => {
                    Some(ScopInterchangeSelectionRejectReason::KnownRejected(*reason))
                }
            });
        if let Some(reason) = known_failure {
            return ScopInterchangeSelection {
                trace_key,
                feature_key,
                decision: ScopInterchangeDecision::Reject { reason },
            };
        }

        ScopInterchangeSelection {
            trace_key,
            feature_key,
            decision: ScopInterchangeDecision::AcceptHeuristic,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopSelectedInterchangePlan {
    pub plan: ScopInterchangePlan,
    pub selection: ScopInterchangeSelection,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopInterchangeFeatureVector {
    pub trace_key: String,
    pub loop_count: usize,
    pub statement_count: usize,
    pub read_count: usize,
    pub write_count: usize,
    pub dependence_count: usize,
    pub flow_dependences: usize,
    pub anti_dependences: usize,
    pub output_dependences: usize,
    pub loop_independent_dependences: usize,
    pub forward_dependences: usize,
    pub vector_dependences: usize,
    pub unknown_dependences: usize,
    pub outer_depth: usize,
    pub inner_depth: usize,
    pub improved_accesses: usize,
    pub worsened_accesses: usize,
    pub unchanged_accesses: usize,
}

impl ScopInterchangeFeatureVector {
    pub fn stable_key(&self) -> String {
        format!(
            concat!(
                "loops={};stmts={};reads={};writes={};deps={};",
                "flow={};anti={};output={};",
                "loop_independent={};forward={};vector={};unknown={};",
                "outer={};inner={};improved={};worsened={};unchanged={}"
            ),
            self.loop_count,
            self.statement_count,
            self.read_count,
            self.write_count,
            self.dependence_count,
            self.flow_dependences,
            self.anti_dependences,
            self.output_dependences,
            self.loop_independent_dependences,
            self.forward_dependences,
            self.vector_dependences,
            self.unknown_dependences,
            self.outer_depth,
            self.inner_depth,
            self.improved_accesses,
            self.worsened_accesses,
            self.unchanged_accesses
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopInterchangeSelection {
    pub trace_key: String,
    pub feature_key: String,
    pub decision: ScopInterchangeDecision,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScopInterchangeDecision {
    AcceptMeasured {
        median_ns: u64,
        p95_ns: u64,
        compile_ms: u64,
    },
    AcceptHeuristic,
    Reject {
        reason: ScopInterchangeSelectionRejectReason,
    },
}

impl ScopInterchangeDecision {
    pub fn is_accept(&self) -> bool {
        matches!(self, Self::AcceptMeasured { .. } | Self::AcceptHeuristic)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScopInterchangeSelectionRejectReason {
    NotProfitable,
    KnownIncorrect,
    KnownRejected(ScopScheduleRejectReason),
}

fn compare_selected_interchange_plans(
    left: &ScopSelectedInterchangePlan,
    right: &ScopSelectedInterchangePlan,
) -> std::cmp::Ordering {
    match (&left.selection.decision, &right.selection.decision) {
        (
            ScopInterchangeDecision::AcceptMeasured {
                median_ns: left_median,
                p95_ns: left_p95,
                compile_ms: left_compile,
            },
            ScopInterchangeDecision::AcceptMeasured {
                median_ns: right_median,
                p95_ns: right_p95,
                compile_ms: right_compile,
            },
        ) => (*left_median, *left_p95, *left_compile).cmp(&(
            *right_median,
            *right_p95,
            *right_compile,
        )),
        (
            ScopInterchangeDecision::AcceptMeasured { .. },
            ScopInterchangeDecision::AcceptHeuristic,
        ) => std::cmp::Ordering::Less,
        (
            ScopInterchangeDecision::AcceptHeuristic,
            ScopInterchangeDecision::AcceptMeasured { .. },
        ) => std::cmp::Ordering::Greater,
        (ScopInterchangeDecision::AcceptHeuristic, ScopInterchangeDecision::AcceptHeuristic) => {
            compare_heuristic_interchange_plans(&left.plan, &right.plan)
        }
        (ScopInterchangeDecision::Reject { .. }, _)
        | (_, ScopInterchangeDecision::Reject { .. }) => std::cmp::Ordering::Equal,
    }
}

fn compare_heuristic_interchange_plans(
    left: &ScopInterchangePlan,
    right: &ScopInterchangePlan,
) -> std::cmp::Ordering {
    heuristic_interchange_rank(right)
        .cmp(&heuristic_interchange_rank(left))
        .then_with(|| left.candidate.outer_depth.cmp(&right.candidate.outer_depth))
        .then_with(|| left.candidate.inner_depth.cmp(&right.candidate.inner_depth))
}

fn heuristic_interchange_rank(plan: &ScopInterchangePlan) -> (usize, usize, usize) {
    let locality = &plan.candidate.locality;
    (
        locality
            .improved_accesses
            .saturating_sub(locality.worsened_accesses),
        locality.improved_accesses,
        usize::MAX - locality.worsened_accesses,
    )
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopSchedule {
    pub order: Vec<usize>,
}

impl ScopSchedule {
    pub fn identity(loop_count: usize) -> Self {
        Self {
            order: (0..loop_count).collect(),
        }
    }

    fn interchanged(loop_count: usize, outer_depth: usize, inner_depth: usize) -> Self {
        let mut schedule = Self::identity(loop_count);
        schedule.order.swap(outer_depth, inner_depth);
        schedule
    }

    pub fn original_depth_at(&self, scheduled_depth: usize) -> Option<usize> {
        self.order.get(scheduled_depth).copied()
    }

    pub fn scheduled_depth_of(&self, original_depth: usize) -> Option<usize> {
        self.order.iter().position(|depth| *depth == original_depth)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopScheduleTrace {
    pub loop_count: usize,
    pub ops: Vec<ScopScheduleOp>,
    pub final_schedule: ScopSchedule,
}

impl ScopScheduleTrace {
    pub fn stable_key(&self) -> String {
        let ops = self
            .ops
            .iter()
            .map(ScopScheduleOp::stable_key)
            .collect::<Vec<_>>()
            .join(",");
        let order = self
            .final_schedule
            .order
            .iter()
            .map(|depth| depth.to_string())
            .collect::<Vec<_>>()
            .join(",");
        format!("loops={};ops=[{}];order=[{}]", self.loop_count, ops, order)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopScheduleTuningRecord {
    pub trace_key: String,
    pub target_fingerprint: String,
    pub outcome: ScopScheduleTuningOutcome,
}

impl ScopScheduleTuningRecord {
    pub const TEXT_FORMAT_VERSION: &'static str = "scop-tuning-v1";

    pub fn new(
        trace: &ScopScheduleTrace,
        target_fingerprint: impl Into<String>,
        outcome: ScopScheduleTuningOutcome,
    ) -> Self {
        Self {
            trace_key: trace.stable_key(),
            target_fingerprint: target_fingerprint.into(),
            outcome,
        }
    }

    pub fn stable_key(&self) -> String {
        format!(
            "target={};trace={}",
            self.target_fingerprint, self.trace_key
        )
    }

    pub fn is_successful(&self) -> bool {
        matches!(self.outcome, ScopScheduleTuningOutcome::Correct { .. })
    }

    pub fn to_text_record(&self) -> String {
        format!(
            "{}\ttarget={}\ttrace={}\toutcome={}",
            Self::TEXT_FORMAT_VERSION,
            escape_tuning_field(&self.target_fingerprint),
            escape_tuning_field(&self.trace_key),
            self.outcome.stable_key()
        )
    }

    pub fn from_text_record(line: &str) -> Result<Self, ScopScheduleTuningRecordParseError> {
        let mut fields = line.split('\t');
        let version = fields
            .next()
            .ok_or(ScopScheduleTuningRecordParseError::MissingField("version"))?;
        if version != Self::TEXT_FORMAT_VERSION {
            return Err(ScopScheduleTuningRecordParseError::BadVersion);
        }

        let target = parse_tuning_field(
            fields.next(),
            "target=",
            ScopScheduleTuningRecordParseError::MissingField("target"),
        )?;
        let trace = parse_tuning_field(
            fields.next(),
            "trace=",
            ScopScheduleTuningRecordParseError::MissingField("trace"),
        )?;
        let outcome_text = parse_tuning_field(
            fields.next(),
            "outcome=",
            ScopScheduleTuningRecordParseError::MissingField("outcome"),
        )?;
        if fields.next().is_some() {
            return Err(ScopScheduleTuningRecordParseError::TrailingField);
        }

        Ok(Self {
            trace_key: trace,
            target_fingerprint: target,
            outcome: ScopScheduleTuningOutcome::from_stable_key(&outcome_text)?,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScopScheduleTuningOutcome {
    Correct {
        median_ns: u64,
        p95_ns: u64,
        compile_ms: u64,
    },
    Incorrect,
    Rejected {
        reason: ScopScheduleRejectReason,
    },
}

impl ScopScheduleTuningOutcome {
    pub fn stable_key(&self) -> String {
        match self {
            Self::Correct {
                median_ns,
                p95_ns,
                compile_ms,
            } => format!("correct:{median_ns}:{p95_ns}:{compile_ms}"),
            Self::Incorrect => "incorrect".to_string(),
            Self::Rejected { reason } => format!("rejected:{}", reason.stable_key()),
        }
    }

    fn from_stable_key(text: &str) -> Result<Self, ScopScheduleTuningRecordParseError> {
        if text == "incorrect" {
            return Ok(Self::Incorrect);
        }

        if let Some(rest) = text.strip_prefix("correct:") {
            let mut parts = rest.split(':');
            let median_ns = parse_tuning_u64(parts.next(), "correct.median_ns")?;
            let p95_ns = parse_tuning_u64(parts.next(), "correct.p95_ns")?;
            let compile_ms = parse_tuning_u64(parts.next(), "correct.compile_ms")?;
            if parts.next().is_some() {
                return Err(ScopScheduleTuningRecordParseError::BadOutcome);
            }
            return Ok(Self::Correct {
                median_ns,
                p95_ns,
                compile_ms,
            });
        }

        if let Some(reason) = text.strip_prefix("rejected:") {
            return ScopScheduleRejectReason::from_stable_key(reason)
                .map(|reason| Self::Rejected { reason })
                .ok_or(ScopScheduleTuningRecordParseError::BadRejectReason);
        }

        Err(ScopScheduleTuningRecordParseError::BadOutcome)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScopScheduleRejectReason {
    IllegalDependence,
    NotProfitable,
    RewriteUnsupported,
    VerificationFailed,
    RuntimeRegression,
    Timeout,
}

impl ScopScheduleRejectReason {
    pub fn stable_key(self) -> &'static str {
        match self {
            Self::IllegalDependence => "illegal_dependence",
            Self::NotProfitable => "not_profitable",
            Self::RewriteUnsupported => "rewrite_unsupported",
            Self::VerificationFailed => "verification_failed",
            Self::RuntimeRegression => "runtime_regression",
            Self::Timeout => "timeout",
        }
    }

    fn from_stable_key(text: &str) -> Option<Self> {
        match text {
            "illegal_dependence" => Some(Self::IllegalDependence),
            "not_profitable" => Some(Self::NotProfitable),
            "rewrite_unsupported" => Some(Self::RewriteUnsupported),
            "verification_failed" => Some(Self::VerificationFailed),
            "runtime_regression" => Some(Self::RuntimeRegression),
            "timeout" => Some(Self::Timeout),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScopScheduleTuningRecordParseError {
    MissingField(&'static str),
    BadVersion,
    BadFieldPrefix(&'static str),
    BadEscape,
    BadNumber(&'static str),
    BadOutcome,
    BadRejectReason,
    TrailingField,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ScopScheduleTuningDatabase {
    records: Vec<ScopScheduleTuningRecord>,
}

impl ScopScheduleTuningDatabase {
    pub fn new() -> Self {
        Self {
            records: Vec::new(),
        }
    }

    pub fn from_records(records: Vec<ScopScheduleTuningRecord>) -> Self {
        Self { records }
    }

    pub fn records(&self) -> &[ScopScheduleTuningRecord] {
        &self.records
    }

    pub fn push(&mut self, record: ScopScheduleTuningRecord) {
        self.records.push(record);
    }

    pub fn best_successful_record(
        &self,
        target_fingerprint: &str,
        trace_key: &str,
    ) -> Option<&ScopScheduleTuningRecord> {
        self.records
            .iter()
            .filter(|record| {
                record.target_fingerprint == target_fingerprint && record.trace_key == trace_key
            })
            .filter_map(|record| successful_runtime_key(&record.outcome).map(|key| (key, record)))
            .min_by_key(|(key, _)| *key)
            .map(|(_, record)| record)
    }

    pub fn records_for(
        &self,
        target_fingerprint: &str,
        trace_key: &str,
    ) -> impl Iterator<Item = &ScopScheduleTuningRecord> {
        self.records.iter().filter(move |record| {
            record.target_fingerprint == target_fingerprint && record.trace_key == trace_key
        })
    }

    pub fn to_text(&self) -> String {
        let mut text = self
            .records
            .iter()
            .map(ScopScheduleTuningRecord::to_text_record)
            .collect::<Vec<_>>()
            .join("\n");
        if !text.is_empty() {
            text.push('\n');
        }
        text
    }

    pub fn from_text(text: &str) -> Result<Self, ScopScheduleTuningRecordParseError> {
        let mut records = Vec::new();
        for line in text.lines() {
            if line.trim().is_empty() {
                continue;
            }
            records.push(ScopScheduleTuningRecord::from_text_record(line)?);
        }
        Ok(Self { records })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScopScheduleOp {
    Interchange {
        outer_depth: usize,
        inner_depth: usize,
    },
}

impl ScopScheduleOp {
    fn stable_key(&self) -> String {
        match self {
            Self::Interchange {
                outer_depth,
                inner_depth,
            } => format!("interchange({outer_depth},{inner_depth})"),
        }
    }
}

fn successful_runtime_key(outcome: &ScopScheduleTuningOutcome) -> Option<(u64, u64, u64)> {
    match outcome {
        ScopScheduleTuningOutcome::Correct {
            median_ns,
            p95_ns,
            compile_ms,
        } => Some((*median_ns, *p95_ns, *compile_ms)),
        ScopScheduleTuningOutcome::Incorrect | ScopScheduleTuningOutcome::Rejected { .. } => None,
    }
}

fn parse_tuning_field(
    field: Option<&str>,
    prefix: &'static str,
    missing: ScopScheduleTuningRecordParseError,
) -> Result<String, ScopScheduleTuningRecordParseError> {
    let field = field.ok_or(missing)?;
    let value = field
        .strip_prefix(prefix)
        .ok_or(ScopScheduleTuningRecordParseError::BadFieldPrefix(prefix))?;
    unescape_tuning_field(value)
}

fn parse_tuning_u64(
    text: Option<&str>,
    field: &'static str,
) -> Result<u64, ScopScheduleTuningRecordParseError> {
    text.ok_or(ScopScheduleTuningRecordParseError::BadNumber(field))?
        .parse()
        .map_err(|_| ScopScheduleTuningRecordParseError::BadNumber(field))
}

fn escape_tuning_field(value: &str) -> String {
    let mut escaped = String::new();
    for ch in value.chars() {
        match ch {
            '%' => escaped.push_str("%25"),
            '\t' => escaped.push_str("%09"),
            '\n' => escaped.push_str("%0A"),
            '\r' => escaped.push_str("%0D"),
            _ => escaped.push(ch),
        }
    }
    escaped
}

fn unescape_tuning_field(value: &str) -> Result<String, ScopScheduleTuningRecordParseError> {
    let mut unescaped = String::new();
    let mut chars = value.chars();
    while let Some(ch) = chars.next() {
        if ch != '%' {
            unescaped.push(ch);
            continue;
        }

        let hi = chars
            .next()
            .ok_or(ScopScheduleTuningRecordParseError::BadEscape)?;
        let lo = chars
            .next()
            .ok_or(ScopScheduleTuningRecordParseError::BadEscape)?;
        let byte = decode_hex_byte(hi, lo).ok_or(ScopScheduleTuningRecordParseError::BadEscape)?;
        unescaped.push(char::from(byte));
    }
    Ok(unescaped)
}

fn decode_hex_byte(hi: char, lo: char) -> Option<u8> {
    let hi = hi.to_digit(16)?;
    let lo = lo.to_digit(16)?;
    Some(((hi << 4) | lo) as u8)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopLoop {
    pub header: BasicBlockId,
    pub induction: LocalId,
    pub step: i32,
    pub domain: IntegerSet,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopStmt {
    pub block: BasicBlockId,
    pub statement_index: usize,
    pub reads: Vec<AffineAccess>,
    pub writes: Vec<AffineAccess>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AffineAccess {
    pub base: MemoryBase,
    pub map: AffineMap,
    pub element: ScalarType,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopDependence {
    pub kind: ScopDependenceKind,
    pub distance: ScopDependenceDistance,
    pub source: ScopAccessRef,
    pub sink: ScopAccessRef,
}

impl ScopDependence {
    fn distance_after_swap(&self, outer_depth: usize, inner_depth: usize) -> Option<Vec<i64>> {
        match &self.distance {
            ScopDependenceDistance::LoopIndependent => Some(Vec::new()),
            ScopDependenceDistance::Forward(distance) => {
                if outer_depth == 0 && inner_depth == 1 {
                    Some(vec![0, *distance])
                } else {
                    None
                }
            }
            ScopDependenceDistance::Vector(distance) => {
                if inner_depth >= distance.len() {
                    return None;
                }
                let mut swapped = distance.clone();
                swapped.swap(outer_depth, inner_depth);
                Some(swapped)
            }
            ScopDependenceDistance::Unknown => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScopDependenceKind {
    Flow,
    Anti,
    Output,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScopDependenceDistance {
    LoopIndependent,
    Forward(i64),
    Vector(Vec<i64>),
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScopAccessRef {
    pub statement: usize,
    pub access: usize,
    pub kind: ScopAccessKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScopAccessKind {
    Read,
    Write,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CountedLoopCond {
    induction: LocalId,
    op: MirBinaryOp,
    bound: Bound,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Bound {
    Const(i32),
    Local(LocalId),
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct StatementAccesses {
    reads: Vec<AffineAccess>,
    writes: Vec<AffineAccess>,
}

fn detect_single_loop_scop(
    function: &MirFunction,
    cfg: &Cfg,
    scev: &ScevAnalysis,
    alias: &AliasFacts,
    natural_loop: &NaturalLoop,
) -> Option<Scop> {
    let preheader = unique_goto_preheader(function, cfg, natural_loop)?;
    let add_rec = only_positive_unit_induction(scev, natural_loop)?;
    let loop_blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
    let condition = counted_loop_condition(function, natural_loop, &loop_blocks, add_rec.local)?;
    let domain = loop_domain(add_rec, condition, 0)?;
    let induction_dims = [(add_rec.local, 0)];
    let skip_blocks = HashSet::from([natural_loop.header]);
    let statements =
        collect_scop_statements(function, alias, natural_loop, &skip_blocks, &induction_dims)?;
    let dependences = collect_dependences(&statements, &domain);
    Some(Scop {
        header: natural_loop.header,
        latch: natural_loop.latch,
        preheader,
        loops: vec![ScopLoop {
            header: natural_loop.header,
            induction: add_rec.local,
            step: add_rec.step,
            domain,
        }],
        statements,
        dependences,
    })
}

fn detect_two_loop_scop(
    function: &MirFunction,
    cfg: &Cfg,
    loops: &LoopInfo,
    scev: &ScevAnalysis,
    alias: &AliasFacts,
    outer_loop: &NaturalLoop,
) -> Option<Scop> {
    let inner_loop = only_nested_loop(loops, outer_loop)?;
    let preheader = unique_goto_preheader(function, cfg, outer_loop)?;
    let outer_add_rec = only_positive_unit_induction(scev, outer_loop)?;
    let inner_add_rec = only_positive_unit_induction(scev, inner_loop)?;
    if outer_add_rec.local == inner_add_rec.local {
        return None;
    }

    let outer_blocks = outer_loop.blocks.iter().copied().collect::<HashSet<_>>();
    let inner_blocks = inner_loop.blocks.iter().copied().collect::<HashSet<_>>();
    let outer_condition =
        counted_loop_condition(function, outer_loop, &outer_blocks, outer_add_rec.local)?;
    let inner_condition =
        counted_loop_condition(function, inner_loop, &inner_blocks, inner_add_rec.local)?;
    let outer_domain = loop_domain(outer_add_rec, outer_condition, 0)?;
    let inner_domain = loop_domain(inner_add_rec, inner_condition, 1)?;
    let domain = merge_domains([outer_domain.clone(), inner_domain.clone()]);
    let induction_dims = [(outer_add_rec.local, 0), (inner_add_rec.local, 1)];
    let skip_blocks = HashSet::from([outer_loop.header, inner_loop.header]);
    let statements =
        collect_scop_statements(function, alias, outer_loop, &skip_blocks, &induction_dims)?;
    if statements.is_empty() {
        return None;
    }
    let dependences = collect_dependences(&statements, &domain);
    Some(Scop {
        header: outer_loop.header,
        latch: outer_loop.latch,
        preheader,
        loops: vec![
            ScopLoop {
                header: outer_loop.header,
                induction: outer_add_rec.local,
                step: outer_add_rec.step,
                domain: outer_domain,
            },
            ScopLoop {
                header: inner_loop.header,
                induction: inner_add_rec.local,
                step: inner_add_rec.step,
                domain: inner_domain,
            },
        ],
        statements,
        dependences,
    })
}

fn only_nested_loop<'a>(loops: &'a LoopInfo, outer_loop: &NaturalLoop) -> Option<&'a NaturalLoop> {
    let outer_blocks = outer_loop.blocks.iter().copied().collect::<HashSet<_>>();
    let nested = loops
        .loops
        .iter()
        .filter(|candidate| candidate.header != outer_loop.header)
        .filter(|candidate| {
            candidate
                .blocks
                .iter()
                .all(|block| outer_blocks.contains(block))
        })
        .collect::<Vec<_>>();
    let [inner_loop] = nested.as_slice() else {
        return None;
    };
    Some(*inner_loop)
}

fn unique_goto_preheader(
    function: &MirFunction,
    cfg: &Cfg,
    natural_loop: &NaturalLoop,
) -> Option<BasicBlockId> {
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
    function.blocks.get(*preheader).and_then(|block| {
        matches!(block.terminator, Terminator::Goto(target) if target == natural_loop.header)
            .then_some(*preheader)
    })
}

fn only_positive_unit_induction<'a>(
    scev: &'a ScevAnalysis,
    natural_loop: &NaturalLoop,
) -> Option<&'a ScevAddRec> {
    let mut inductions = scev.loop_add_recs(natural_loop.header, natural_loop.latch);
    let add_rec = inductions.next()?;
    if inductions.next().is_some() || add_rec.step != 1 {
        return None;
    }
    Some(add_rec)
}

fn counted_loop_condition(
    function: &MirFunction,
    natural_loop: &NaturalLoop,
    loop_blocks: &HashSet<BasicBlockId>,
    induction: LocalId,
) -> Option<CountedLoopCond> {
    let header = function.blocks.get(natural_loop.header)?;
    let Terminator::SwitchBool {
        discr,
        false_target,
        true_target,
    } = &header.terminator
    else {
        return None;
    };
    let continue_on_true = loop_blocks.contains(true_target) && !loop_blocks.contains(false_target);
    let continue_on_false =
        loop_blocks.contains(false_target) && !loop_blocks.contains(true_target);
    if !continue_on_true && !continue_on_false {
        return None;
    }
    let mut condition = bool_condition_from_operand(&header.statements, discr)?;
    if continue_on_false {
        condition.op = invert_compare(condition.op)?;
    }
    normalize_induction_condition(condition, induction)
}

fn bool_condition_from_operand(
    statements: &[Statement],
    operand: &Operand,
) -> Option<CountedLoopCond> {
    let Operand::Copy(place) = operand else {
        return None;
    };
    let Place::Local(local) = place.as_ref() else {
        return None;
    };
    bool_condition_from_local(statements, *local, 0)
}

fn bool_condition_from_local(
    statements: &[Statement],
    local: LocalId,
    depth: usize,
) -> Option<CountedLoopCond> {
    if depth > 4 {
        return None;
    }
    let rvalue = local_definition_rvalue(statements, local)?;
    let Rvalue::Binary {
        op,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return None;
    };
    if matches!(
        op,
        MirBinaryOp::Lt | MirBinaryOp::Le | MirBinaryOp::Gt | MirBinaryOp::Ge
    ) {
        return comparison_condition(*op, lhs, rhs);
    }
    if *op == MirBinaryOp::Ne && operand_i32_const(rhs) == Some(0) {
        return bool_condition_from_operand(statements, lhs);
    }
    if *op == MirBinaryOp::Eq && operand_i32_const(rhs) == Some(0) {
        let mut condition = bool_condition_from_operand(statements, lhs)?;
        condition.op = invert_compare(condition.op)?;
        return Some(condition);
    }
    if let Some(next) = operand_local(lhs) {
        return bool_condition_from_local(statements, next, depth + 1);
    }
    None
}

fn local_definition_rvalue(statements: &[Statement], local: LocalId) -> Option<&Rvalue> {
    statements.iter().rev().find_map(|statement| {
        let Statement::Assign {
            place: Place::Local(dst),
            rvalue,
        } = statement
        else {
            return None;
        };
        (*dst == local).then_some(rvalue)
    })
}

fn comparison_condition(op: MirBinaryOp, lhs: &Operand, rhs: &Operand) -> Option<CountedLoopCond> {
    let lhs_local = operand_local(lhs);
    let rhs_local = operand_local(rhs);
    match (lhs_local, operand_bound(rhs), operand_bound(lhs), rhs_local) {
        (Some(induction), Some(bound), _, _) => Some(CountedLoopCond {
            induction,
            op,
            bound,
        }),
        (_, _, Some(bound), Some(induction)) => Some(CountedLoopCond {
            induction,
            op: swap_compare_operands(op)?,
            bound,
        }),
        _ => None,
    }
}

fn normalize_induction_condition(
    condition: CountedLoopCond,
    induction: LocalId,
) -> Option<CountedLoopCond> {
    if condition.induction != induction
        || !matches!(condition.op, MirBinaryOp::Lt | MirBinaryOp::Le)
    {
        return None;
    }
    Some(condition)
}

fn loop_domain(
    add_rec: &ScevAddRec,
    condition: CountedLoopCond,
    dim_index: u32,
) -> Option<IntegerSet> {
    let dim = AffineVar::Dim(dim_index);
    let start = scev_value_to_affine(&add_rec.start)?;
    let bound = bound_to_affine(condition.bound);
    let mut symbols = start
        .terms
        .iter()
        .chain(bound.terms.iter())
        .filter_map(|(var, _)| matches!(var, AffineVar::Symbol(_)).then_some(*var))
        .collect::<Vec<_>>();
    symbols.sort_by_key(|var| match *var {
        AffineVar::Dim(index) => (0, index),
        AffineVar::Symbol(local) => (1, local.raw()),
    });
    symbols.dedup();

    let mut domain = IntegerSet::new(vec![dim], symbols);
    domain.push_constraint(AffineConstraint::new(
        start,
        AffineConstraintKind::Le,
        AffineExpr::var(dim),
    ));
    domain.push_constraint(AffineConstraint::new(
        AffineExpr::var(dim),
        match condition.op {
            MirBinaryOp::Lt => AffineConstraintKind::Lt,
            MirBinaryOp::Le => AffineConstraintKind::Le,
            _ => return None,
        },
        bound,
    ));
    Some(domain)
}

fn merge_domains(domains: impl IntoIterator<Item = IntegerSet>) -> IntegerSet {
    let mut dims = Vec::new();
    let mut symbols = Vec::new();
    let mut constraints = Vec::new();
    for domain in domains {
        dims.extend(domain.dims);
        symbols.extend(domain.symbols);
        constraints.extend(domain.constraints);
    }
    dims.sort_by_key(|var| match *var {
        AffineVar::Dim(index) => (0, index),
        AffineVar::Symbol(local) => (1, local.raw()),
    });
    dims.dedup();
    symbols.sort_by_key(|var| match *var {
        AffineVar::Dim(index) => (0, index),
        AffineVar::Symbol(local) => (1, local.raw()),
    });
    symbols.dedup();
    IntegerSet {
        dims,
        symbols,
        constraints,
    }
}

fn collect_scop_statements(
    function: &MirFunction,
    alias: &AliasFacts,
    natural_loop: &NaturalLoop,
    skip_blocks: &HashSet<BasicBlockId>,
    induction_dims: &[(LocalId, u32)],
) -> Option<Vec<ScopStmt>> {
    let mut statements = Vec::new();
    let mut affine_defs = HashMap::new();
    for (induction, dim) in induction_dims {
        affine_defs.insert(*induction, AffineExpr::var(AffineVar::Dim(*dim)));
    }
    let induction_set = induction_dims
        .iter()
        .map(|(local, _)| *local)
        .collect::<HashSet<_>>();
    let map_inputs = induction_dims
        .iter()
        .map(|(_, dim)| AffineVar::Dim(*dim))
        .collect::<Vec<_>>();
    for block_id in &natural_loop.blocks {
        if skip_blocks.contains(block_id) {
            continue;
        }
        let block = function.blocks.get(*block_id)?;
        if matches!(block.terminator, Terminator::Call { .. }) {
            return None;
        }
        for (statement_index, statement) in block.statements.iter().enumerate() {
            record_affine_def(statement, &induction_set, &mut affine_defs);
            if is_induction_update(statement, &induction_set) {
                continue;
            }
            let accesses = statement_accesses(alias, statement, &affine_defs, &map_inputs)?;
            statements.push(ScopStmt {
                block: *block_id,
                statement_index,
                reads: accesses.reads,
                writes: accesses.writes,
            });
        }
    }
    Some(statements)
}

fn statement_accesses(
    alias: &AliasFacts,
    statement: &Statement,
    affine_defs: &HashMap<LocalId, AffineExpr>,
    map_inputs: &[AffineVar],
) -> Option<StatementAccesses> {
    let mut accesses = StatementAccesses {
        reads: Vec::new(),
        writes: Vec::new(),
    };
    match statement {
        Statement::Assign { place, rvalue } => {
            if let Some(access) = affine_place_access(alias, place, affine_defs, map_inputs) {
                accesses.writes.push(access);
            } else if !matches!(place, Place::Local(_)) {
                return None;
            }
            collect_rvalue_reads(alias, rvalue, affine_defs, map_inputs, &mut accesses.reads)?;
        }
        Statement::Store { .. } | Statement::ZeroInit { .. } => return None,
    }
    Some(accesses)
}

fn collect_rvalue_reads(
    alias: &AliasFacts,
    rvalue: &Rvalue,
    affine_defs: &HashMap<LocalId, AffineExpr>,
    map_inputs: &[AffineVar],
    reads: &mut Vec<AffineAccess>,
) -> Option<()> {
    match rvalue {
        Rvalue::Use(operand) => {
            collect_operand_reads(alias, operand, affine_defs, map_inputs, reads)
        }
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            collect_operand_reads(alias, arg, affine_defs, map_inputs, reads)
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            collect_operand_reads(alias, lhs, affine_defs, map_inputs, reads)?;
            collect_operand_reads(alias, rhs, affine_defs, map_inputs, reads)
        }
        Rvalue::AddressOf(_) => Some(()),
        Rvalue::Load(place) => {
            let access = affine_place_access(alias, place, affine_defs, map_inputs)?;
            reads.push(access);
            Some(())
        }
    }
}

fn collect_operand_reads(
    alias: &AliasFacts,
    operand: &Operand,
    affine_defs: &HashMap<LocalId, AffineExpr>,
    map_inputs: &[AffineVar],
    reads: &mut Vec<AffineAccess>,
) -> Option<()> {
    match operand {
        Operand::Copy(place) | Operand::Move(place) => {
            if let Some(access) = affine_place_access(alias, place, affine_defs, map_inputs) {
                reads.push(access);
            }
            Some(())
        }
        Operand::Const(_) => Some(()),
    }
}

fn affine_place_access(
    alias: &AliasFacts,
    place: &Place,
    affine_defs: &HashMap<LocalId, AffineExpr>,
    map_inputs: &[AffineVar],
) -> Option<AffineAccess> {
    let mut indices = Vec::new();
    let element = collect_affine_indices(place, affine_defs, &mut indices)?;
    if indices.is_empty() {
        return None;
    }
    let base = alias.place_base(place);
    if matches!(base, MemoryBase::Unknown | MemoryBase::DerefLocal(_)) {
        return None;
    }
    Some(AffineAccess {
        base,
        map: AffineMap::new(map_inputs.to_vec(), indices),
        element,
    })
}

#[derive(Debug, Clone, Copy)]
struct AccessEvent<'a> {
    reference: ScopAccessRef,
    order: usize,
    access: &'a AffineAccess,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum DistanceProof {
    Distance(ScopDependenceDistance),
    NoOverlap,
    Unknown,
}

fn collect_dependences(statements: &[ScopStmt], domain: &IntegerSet) -> Vec<ScopDependence> {
    let events = access_events(statements);
    let mut dependences = Vec::new();
    for (source_index, source) in events.iter().enumerate() {
        for (sink_index, sink) in events.iter().enumerate() {
            if source_index == sink_index {
                continue;
            }
            let Some(kind) = dependence_kind(source.reference.kind, sink.reference.kind) else {
                continue;
            };
            if source.access.base != sink.access.base
                || source.access.element != sink.access.element
            {
                continue;
            }
            match prove_distance(source.access, sink.access, domain) {
                DistanceProof::Distance(distance) => {
                    if !distance_is_in_original_order(&distance, source.order, sink.order) {
                        continue;
                    }
                    dependences.push(ScopDependence {
                        kind,
                        distance,
                        source: source.reference,
                        sink: sink.reference,
                    });
                }
                DistanceProof::Unknown => dependences.push(ScopDependence {
                    kind,
                    distance: ScopDependenceDistance::Unknown,
                    source: source.reference,
                    sink: sink.reference,
                }),
                DistanceProof::NoOverlap => {}
            }
        }
    }
    dependences
}

fn access_events(statements: &[ScopStmt]) -> Vec<AccessEvent<'_>> {
    let mut events = Vec::new();
    for (statement_index, statement) in statements.iter().enumerate() {
        for (access_index, access) in statement.reads.iter().enumerate() {
            events.push(AccessEvent {
                reference: ScopAccessRef {
                    statement: statement_index,
                    access: access_index,
                    kind: ScopAccessKind::Read,
                },
                order: events.len(),
                access,
            });
        }
        for (access_index, access) in statement.writes.iter().enumerate() {
            events.push(AccessEvent {
                reference: ScopAccessRef {
                    statement: statement_index,
                    access: access_index,
                    kind: ScopAccessKind::Write,
                },
                order: events.len(),
                access,
            });
        }
    }
    events
}

fn dependence_kind(source: ScopAccessKind, sink: ScopAccessKind) -> Option<ScopDependenceKind> {
    match (source, sink) {
        (ScopAccessKind::Write, ScopAccessKind::Read) => Some(ScopDependenceKind::Flow),
        (ScopAccessKind::Read, ScopAccessKind::Write) => Some(ScopDependenceKind::Anti),
        (ScopAccessKind::Write, ScopAccessKind::Write) => Some(ScopDependenceKind::Output),
        (ScopAccessKind::Read, ScopAccessKind::Read) => None,
    }
}

fn prove_distance(
    source: &AffineAccess,
    sink: &AffineAccess,
    domain: &IntegerSet,
) -> DistanceProof {
    let [source_expr] = source.map.outputs.as_slice() else {
        return DistanceProof::Unknown;
    };
    let [sink_expr] = sink.map.outputs.as_slice() else {
        return DistanceProof::Unknown;
    };
    if let (Some(source_form), Some(sink_form)) =
        (unit_dim_affine(source_expr), unit_dim_affine(sink_expr))
    {
        if source_form.symbols == sink_form.symbols
            && source_form.dim_coeff == 1
            && sink_form.dim_coeff == 1
        {
            let distance = source_form.constant - sink_form.constant;
            if distance < 0 || !distance_has_domain_overlap(distance, domain) {
                return DistanceProof::NoOverlap;
            }
            return DistanceProof::Distance(dependence_distance(distance));
        }
    }
    prove_row_major_2d_distance(source_expr, sink_expr, domain)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct UnitDimAffine {
    dim_coeff: i64,
    symbols: Vec<(LocalId, i64)>,
    constant: i64,
}

fn unit_dim_affine(expr: &AffineExpr) -> Option<UnitDimAffine> {
    let mut symbols = Vec::new();
    let mut dim_coeff = 0;
    for (var, coeff) in &expr.terms {
        match *var {
            AffineVar::Dim(0) => dim_coeff += *coeff,
            AffineVar::Dim(_) => return None,
            AffineVar::Symbol(local) => symbols.push((local, *coeff)),
        }
    }
    Some(UnitDimAffine {
        dim_coeff,
        symbols,
        constant: expr.constant,
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RowMajor2dAffine {
    outer_coeff: i64,
    inner_coeff: i64,
    symbols: Vec<(LocalId, i64)>,
    constant: i64,
}

fn prove_row_major_2d_distance(
    source_expr: &AffineExpr,
    sink_expr: &AffineExpr,
    domain: &IntegerSet,
) -> DistanceProof {
    let Some(source_form) = row_major_2d_affine(source_expr) else {
        return DistanceProof::Unknown;
    };
    let Some(sink_form) = row_major_2d_affine(sink_expr) else {
        return DistanceProof::Unknown;
    };
    if source_form.symbols != sink_form.symbols
        || source_form.outer_coeff != sink_form.outer_coeff
        || source_form.inner_coeff != sink_form.inner_coeff
    {
        return DistanceProof::Unknown;
    }
    let Some((outer_lower, outer_upper)) = constant_domain_bounds_for(domain, AffineVar::Dim(0))
    else {
        return DistanceProof::Unknown;
    };
    let Some((inner_lower, inner_upper)) = constant_domain_bounds_for(domain, AffineVar::Dim(1))
    else {
        return DistanceProof::Unknown;
    };
    let outer_extent = outer_upper.saturating_sub(outer_lower);
    let inner_extent = inner_upper.saturating_sub(inner_lower);
    if inner_lower != 0
        || outer_extent <= 0
        || inner_extent <= 0
        || source_form.inner_coeff != 1
        || source_form.outer_coeff != inner_extent
    {
        return DistanceProof::Unknown;
    }

    let distance = source_form.constant - sink_form.constant;
    if distance < 0 || distance >= outer_extent.saturating_mul(inner_extent) {
        return DistanceProof::NoOverlap;
    }
    let outer_distance = distance / inner_extent;
    let inner_distance = distance % inner_extent;
    if outer_distance == 0 && inner_distance == 0 {
        DistanceProof::Distance(ScopDependenceDistance::LoopIndependent)
    } else {
        DistanceProof::Distance(ScopDependenceDistance::Vector(vec![
            outer_distance,
            inner_distance,
        ]))
    }
}

fn row_major_2d_affine(expr: &AffineExpr) -> Option<RowMajor2dAffine> {
    let mut outer_coeff = 0;
    let mut inner_coeff = 0;
    let mut symbols = Vec::new();
    for (var, coeff) in &expr.terms {
        match *var {
            AffineVar::Dim(0) => outer_coeff += *coeff,
            AffineVar::Dim(1) => inner_coeff += *coeff,
            AffineVar::Dim(_) => return None,
            AffineVar::Symbol(local) => symbols.push((local, *coeff)),
        }
    }
    Some(RowMajor2dAffine {
        outer_coeff,
        inner_coeff,
        symbols,
        constant: expr.constant,
    })
}

fn distance_has_domain_overlap(distance: i64, domain: &IntegerSet) -> bool {
    let Some((lower, upper)) = constant_domain_bounds(domain) else {
        return true;
    };
    let trip_count = upper.saturating_sub(lower);
    trip_count > 0 && distance < trip_count
}

fn constant_domain_bounds(domain: &IntegerSet) -> Option<(i64, i64)> {
    let dim = *domain.dims.first()?;
    constant_domain_bounds_for(domain, dim)
}

fn constant_domain_bounds_for(domain: &IntegerSet, dim: AffineVar) -> Option<(i64, i64)> {
    let mut lower = None;
    let mut upper = None;
    for constraint in &domain.constraints {
        if constraint.rhs == AffineExpr::var(dim) && constraint.lhs.is_constant() {
            match constraint.kind {
                AffineConstraintKind::Le => {
                    lower = Some(lower.map_or(constraint.lhs.constant, |value: i64| {
                        value.max(constraint.lhs.constant)
                    }));
                }
                AffineConstraintKind::Lt => {
                    let bound = constraint.lhs.constant.saturating_add(1);
                    lower = Some(lower.map_or(bound, |value: i64| value.max(bound)));
                }
                AffineConstraintKind::Ge | AffineConstraintKind::Gt | AffineConstraintKind::Eq => {
                    return None;
                }
            }
        } else if constraint.lhs == AffineExpr::var(dim) && constraint.rhs.is_constant() {
            match constraint.kind {
                AffineConstraintKind::Lt => {
                    upper = Some(upper.map_or(constraint.rhs.constant, |value: i64| {
                        value.min(constraint.rhs.constant)
                    }));
                }
                AffineConstraintKind::Le => {
                    let bound = constraint.rhs.constant.saturating_add(1);
                    upper = Some(upper.map_or(bound, |value: i64| value.min(bound)));
                }
                AffineConstraintKind::Ge | AffineConstraintKind::Gt | AffineConstraintKind::Eq => {
                    return None;
                }
            }
        } else if expr_mentions_var(&constraint.lhs, dim) || expr_mentions_var(&constraint.rhs, dim)
        {
            return None;
        }
    }
    Some((lower?, upper?))
}

fn expr_mentions_var(expr: &AffineExpr, var: AffineVar) -> bool {
    expr.terms
        .iter()
        .any(|(term_var, coeff)| *term_var == var && *coeff != 0)
}

fn distance_is_in_original_order(
    distance: &ScopDependenceDistance,
    source_order: usize,
    sink_order: usize,
) -> bool {
    match distance {
        ScopDependenceDistance::LoopIndependent => source_order < sink_order,
        ScopDependenceDistance::Forward(distance) => *distance > 0,
        ScopDependenceDistance::Vector(distance) => {
            distance.iter().any(|component| *component > 0)
                || (distance.iter().all(|component| *component == 0) && source_order < sink_order)
        }
        ScopDependenceDistance::Unknown => false,
    }
}

fn lexicographically_non_negative(distance: &[i64]) -> bool {
    for component in distance {
        if *component > 0 {
            return true;
        }
        if *component < 0 {
            return false;
        }
    }
    true
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InterchangeAccessLocality {
    Improved,
    Worsened,
    Unchanged,
}

fn access_interchange_locality(
    access: &AffineAccess,
    outer_depth: usize,
    inner_depth: usize,
) -> InterchangeAccessLocality {
    let [expr] = access.map.outputs.as_slice() else {
        return InterchangeAccessLocality::Unchanged;
    };
    let before = abs_i64(expr.coefficient(AffineVar::Dim(inner_depth as u32)));
    let after = abs_i64(expr.coefficient(AffineVar::Dim(outer_depth as u32)));
    if before == 0 || after == 0 || before == after {
        return InterchangeAccessLocality::Unchanged;
    }
    if after < before {
        InterchangeAccessLocality::Improved
    } else {
        InterchangeAccessLocality::Worsened
    }
}

fn abs_i64(value: i64) -> i64 {
    if value == i64::MIN {
        i64::MAX
    } else {
        value.abs()
    }
}

fn dependence_distance(distance: i64) -> ScopDependenceDistance {
    if distance == 0 {
        ScopDependenceDistance::LoopIndependent
    } else {
        ScopDependenceDistance::Forward(distance)
    }
}

fn collect_affine_indices(
    place: &Place,
    affine_defs: &HashMap<LocalId, AffineExpr>,
    indices: &mut Vec<AffineExpr>,
) -> Option<ScalarType> {
    match place {
        Place::Index {
            base,
            index,
            element,
            ..
        } => {
            if matches!(base.as_ref(), Place::Index { .. }) {
                collect_affine_indices(base, affine_defs, indices)?;
            }
            indices.push(operand_to_affine(index, affine_defs)?);
            Some(*element)
        }
        Place::Local(_) | Place::Global(_) | Place::Deref(_) => None,
    }
}

fn operand_to_affine(
    operand: &Operand,
    affine_defs: &HashMap<LocalId, AffineExpr>,
) -> Option<AffineExpr> {
    match operand {
        Operand::Const(ConstValue::I32(value)) => Some(AffineExpr::constant(i64::from(*value))),
        Operand::Copy(place) | Operand::Move(place) => match place.as_ref() {
            Place::Local(local) if affine_defs.contains_key(local) => {
                affine_defs.get(local).cloned()
            }
            Place::Local(local) => Some(AffineExpr::var(AffineVar::Symbol(*local))),
            Place::Global(_) | Place::Deref(_) | Place::Index { .. } => None,
        },
        Operand::Const(ConstValue::F32(_)) => None,
    }
}

fn record_affine_def(
    statement: &Statement,
    induction_set: &HashSet<LocalId>,
    affine_defs: &mut HashMap<LocalId, AffineExpr>,
) {
    let Statement::Assign {
        place: Place::Local(dst),
        rvalue,
    } = statement
    else {
        return;
    };
    if induction_set.contains(dst) {
        return;
    }
    if let Some(expr) = rvalue_to_affine(rvalue, affine_defs) {
        affine_defs.insert(*dst, expr);
    } else {
        affine_defs.remove(dst);
    }
}

fn rvalue_to_affine(
    rvalue: &Rvalue,
    affine_defs: &HashMap<LocalId, AffineExpr>,
) -> Option<AffineExpr> {
    match rvalue {
        Rvalue::Use(operand) => operand_to_affine(operand, affine_defs),
        Rvalue::Binary {
            op,
            lhs,
            rhs,
            ty: ScalarType::I32,
        } => {
            let lhs = operand_to_affine(lhs, affine_defs)?;
            let rhs = operand_to_affine(rhs, affine_defs)?;
            match op {
                MirBinaryOp::Add => Some(lhs.add(&rhs)),
                MirBinaryOp::Sub => Some(lhs.sub(&rhs)),
                MirBinaryOp::Mul if lhs.is_constant() => Some(rhs.mul_const(lhs.constant)),
                MirBinaryOp::Mul if rhs.is_constant() => Some(lhs.mul_const(rhs.constant)),
                _ => None,
            }
        }
        Rvalue::Unary { .. }
        | Rvalue::Binary { .. }
        | Rvalue::Cast { .. }
        | Rvalue::AddressOf(_)
        | Rvalue::Load(_) => None,
    }
}

fn scev_value_to_affine(value: &ScevValue) -> Option<AffineExpr> {
    match value {
        ScevValue::ConstI32(value) => Some(AffineExpr::constant(i64::from(*value))),
        ScevValue::Local(local) => Some(AffineExpr::var(AffineVar::Symbol(*local))),
        ScevValue::Unknown => None,
    }
}

fn bound_to_affine(bound: Bound) -> AffineExpr {
    match bound {
        Bound::Const(value) => AffineExpr::constant(i64::from(value)),
        Bound::Local(local) => AffineExpr::var(AffineVar::Symbol(local)),
    }
}

fn operand_local(operand: &Operand) -> Option<LocalId> {
    let Operand::Copy(place) = operand else {
        return None;
    };
    let Place::Local(local) = place.as_ref() else {
        return None;
    };
    Some(*local)
}

fn operand_bound(operand: &Operand) -> Option<Bound> {
    match operand {
        Operand::Const(ConstValue::I32(value)) => Some(Bound::Const(*value)),
        Operand::Copy(place) => match place.as_ref() {
            Place::Local(local) => Some(Bound::Local(*local)),
            Place::Global(_) | Place::Deref(_) | Place::Index { .. } => None,
        },
        Operand::Const(ConstValue::F32(_)) | Operand::Move(_) => None,
    }
}

fn operand_i32_const(operand: &Operand) -> Option<i32> {
    match operand {
        Operand::Const(ConstValue::I32(value)) => Some(*value),
        Operand::Const(ConstValue::F32(_)) | Operand::Copy(_) | Operand::Move(_) => None,
    }
}

fn invert_compare(op: MirBinaryOp) -> Option<MirBinaryOp> {
    match op {
        MirBinaryOp::Lt => Some(MirBinaryOp::Ge),
        MirBinaryOp::Le => Some(MirBinaryOp::Gt),
        MirBinaryOp::Gt => Some(MirBinaryOp::Le),
        MirBinaryOp::Ge => Some(MirBinaryOp::Lt),
        _ => None,
    }
}

fn swap_compare_operands(op: MirBinaryOp) -> Option<MirBinaryOp> {
    match op {
        MirBinaryOp::Lt => Some(MirBinaryOp::Gt),
        MirBinaryOp::Le => Some(MirBinaryOp::Ge),
        MirBinaryOp::Gt => Some(MirBinaryOp::Lt),
        MirBinaryOp::Ge => Some(MirBinaryOp::Le),
        _ => None,
    }
}

fn is_induction_update(statement: &Statement, induction_set: &HashSet<LocalId>) -> bool {
    let Statement::Assign {
        place: Place::Local(dst),
        rvalue,
    } = statement
    else {
        return false;
    };
    if induction_set.contains(dst) {
        return true;
    }
    matches!(
        rvalue,
        Rvalue::Binary {
            op: MirBinaryOp::Add | MirBinaryOp::Sub,
            lhs,
            rhs,
            ty: ScalarType::I32,
        } if operand_local(lhs).is_some_and(|local| induction_set.contains(&local))
            || operand_local(rhs).is_some_and(|local| induction_set.contains(&local))
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build_mir;

    #[test]
    fn detects_simple_counted_loop_scop() {
        let program =
            build_mir("int main(){ int i=0; int s=0; while(i<10){ s=s+i; i=i+1; } return s; }")
                .expect("mir");
        let function = &program.functions[0];

        let analysis = ScopAnalysis::new(function);

        assert_eq!(analysis.scops().len(), 1);
        let scop = &analysis.scops()[0];
        assert_eq!(scop.loops.len(), 1);
        assert_eq!(scop.loops[0].step, 1);
        assert_eq!(scop.loops[0].domain.constraints.len(), 2);
        assert_eq!(scop.statements.len(), 1);
    }

    #[test]
    fn records_affine_local_array_write() {
        let program =
            build_mir("int main(){ int a[4]; int i=0; while(i<4){ a[i]=i; i=i+1; } return a[0]; }")
                .expect("mir");
        let function = &program.functions[0];

        let analysis = ScopAnalysis::new(function);

        assert_eq!(analysis.scops().len(), 1);
        assert_eq!(analysis.scops()[0].statements[0].writes.len(), 1);
        let write = &analysis.scops()[0].statements[0].writes[0];
        assert_eq!(write.map.outputs[0].coefficient(AffineVar::Dim(0)), 1);
    }

    #[test]
    fn records_loop_independent_flow_dependence() {
        let scop = only_main_scop(
            "int main(){ int a[4]; int i=0; int s=0; while(i<4){ a[i]=i; s=s+a[i]; i=i+1; } return s; }",
        );

        assert!(scop.dependences.iter().any(|dep| {
            dep.kind == ScopDependenceKind::Flow
                && dep.distance == ScopDependenceDistance::LoopIndependent
        }));
    }

    #[test]
    fn records_forward_loop_carried_flow_dependence() {
        let scop = only_main_scop(
            "int main(){ int a[8]; int i=0; while(i<4){ a[i+1]=a[i]; i=i+1; } return a[4]; }",
        );

        assert!(scop.dependences.iter().any(|dep| {
            dep.kind == ScopDependenceKind::Flow
                && dep.distance == ScopDependenceDistance::Forward(1)
        }));
    }

    #[test]
    fn skips_out_of_range_exact_dependence() {
        let scop = only_main_scop(
            "int main(){ int a[16]; int i=0; while(i<4){ a[i+4]=a[i]; i=i+1; } return a[0]; }",
        );

        assert!(
            !scop
                .dependences
                .iter()
                .any(|dep| dep.kind == ScopDependenceKind::Flow)
        );
    }

    #[test]
    fn records_unknown_dependence_for_symbolic_subscript() {
        let scop = only_main_scop(
            "int main(){ int a[8]; int i=0; int j=2; while(i<4){ a[j]=a[i]; i=i+1; } return a[0]; }",
        );

        assert!(
            scop.dependences
                .iter()
                .any(|dep| dep.distance == ScopDependenceDistance::Unknown)
        );
    }

    #[test]
    fn detects_two_level_affine_loop_nest() {
        let program = build_mir(
            "int main(){ int a[16]; int i=0; int j=0; while(i<4){ j=0; while(j<4){ a[i*4+j]=i+j; j=j+1; } i=i+1; } return a[0]; }",
        )
        .expect("mir");
        let function = &program.functions[0];

        let analysis = ScopAnalysis::new(function);

        let nested = analysis
            .scops()
            .iter()
            .find(|scop| scop.loops.len() == 2)
            .expect("nested scop");
        assert_eq!(nested.loops[0].domain.dims, vec![AffineVar::Dim(0)]);
        assert_eq!(nested.loops[1].domain.dims, vec![AffineVar::Dim(1)]);
        let write = nested
            .statements
            .iter()
            .flat_map(|statement| statement.writes.iter())
            .next()
            .expect("write");
        assert_eq!(write.map.inputs, vec![AffineVar::Dim(0), AffineVar::Dim(1)]);
        assert_eq!(write.map.outputs[0].coefficient(AffineVar::Dim(0)), 4);
        assert_eq!(write.map.outputs[0].coefficient(AffineVar::Dim(1)), 1);
    }

    #[test]
    fn records_inner_vector_dependence_in_two_level_scop() {
        let scop = only_nested_scop(
            "int main(){ int a[16]; int i=0; int j=0; int s=0; while(i<4){ j=0; while(j<4){ a[i*4+j]=i; s=s+a[i*4+j-1]; j=j+1; } i=i+1; } return s; }",
        );

        assert!(scop.dependences.iter().any(|dep| {
            dep.kind == ScopDependenceKind::Flow
                && dep.distance == ScopDependenceDistance::Vector(vec![0, 1])
        }));
    }

    #[test]
    fn records_outer_vector_dependence_in_two_level_scop() {
        let scop = only_nested_scop(
            "int main(){ int a[16]; int i=0; int j=0; int s=0; while(i<4){ j=0; while(j<4){ a[i*4+j]=i; s=s+a[(i-1)*4+j]; j=j+1; } i=i+1; } return s; }",
        );

        assert!(scop.dependences.iter().any(|dep| {
            dep.kind == ScopDependenceKind::Flow
                && dep.distance == ScopDependenceDistance::Vector(vec![1, 0])
        }));
    }

    #[test]
    fn allows_interchange_when_swapped_dependences_stay_forward() {
        let scop = manual_two_loop_scop(vec![ScopDependenceDistance::Vector(vec![0, 1])]);

        assert_eq!(
            scop.interchange_legality(0, 1),
            ScopInterchangeLegality::Legal
        );
        assert!(scop.can_interchange_loops(0, 1));
    }

    #[test]
    fn rejects_interchange_when_swap_makes_dependence_backward() {
        let scop = manual_two_loop_scop(vec![ScopDependenceDistance::Vector(vec![1, -1])]);

        assert_eq!(
            scop.interchange_legality(0, 1),
            ScopInterchangeLegality::Illegal(
                ScopInterchangeRejectReason::NegativeDependenceAfterSwap {
                    dependence: 0,
                    distance: vec![-1, 1],
                },
            )
        );
    }

    #[test]
    fn rejects_interchange_for_unknown_dependence() {
        let scop = manual_two_loop_scop(vec![ScopDependenceDistance::Unknown]);

        assert_eq!(
            scop.interchange_legality(0, 1),
            ScopInterchangeLegality::Illegal(ScopInterchangeRejectReason::UnsupportedDependence {
                dependence: 0
            },)
        );
    }

    #[test]
    fn interchange_locality_prefers_unit_stride_inner_loop() {
        let scop = only_nested_scop(
            "int main(){ int a[16]; int i=0; int j=0; while(i<4){ j=0; while(j<4){ a[j*4+i]=i+j; j=j+1; } i=i+1; } return a[0]; }",
        );

        let locality = scop.interchange_locality(0, 1);

        assert_eq!(locality.legality, ScopInterchangeLegality::Legal);
        assert!(locality.improved_accesses > 0);
        assert_eq!(locality.worsened_accesses, 0);
        assert!(locality.is_profitable());
    }

    #[test]
    fn interchange_locality_rejects_worsening_unit_stride_loop() {
        let scop = only_nested_scop(
            "int main(){ int a[16]; int i=0; int j=0; while(i<4){ j=0; while(j<4){ a[i*4+j]=i+j; j=j+1; } i=i+1; } return a[0]; }",
        );

        let locality = scop.interchange_locality(0, 1);

        assert_eq!(locality.legality, ScopInterchangeLegality::Legal);
        assert_eq!(locality.improved_accesses, 0);
        assert!(locality.worsened_accesses > 0);
        assert!(!locality.is_profitable());
    }

    #[test]
    fn interchange_locality_does_not_score_illegal_transform() {
        let scop = manual_two_loop_scop(vec![ScopDependenceDistance::Unknown]);

        let locality = scop.interchange_locality(0, 1);

        assert_ne!(locality.legality, ScopInterchangeLegality::Legal);
        assert_eq!(locality.improved_accesses, 0);
        assert_eq!(locality.worsened_accesses, 0);
        assert!(!locality.is_profitable());
    }

    #[test]
    fn records_only_profitable_interchange_candidates() {
        let profitable = only_nested_scop(
            "int main(){ int a[16]; int i=0; int j=0; while(i<4){ j=0; while(j<4){ a[j*4+i]=i+j; j=j+1; } i=i+1; } return a[0]; }",
        );
        let candidates = profitable.profitable_interchange_candidates();

        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].outer_depth, 0);
        assert_eq!(candidates[0].inner_depth, 1);
        assert!(candidates[0].locality.is_profitable());

        let already_unit_stride = only_nested_scop(
            "int main(){ int a[16]; int i=0; int j=0; while(i<4){ j=0; while(j<4){ a[i*4+j]=i+j; j=j+1; } i=i+1; } return a[0]; }",
        );
        assert!(
            already_unit_stride
                .profitable_interchange_candidates()
                .is_empty()
        );
    }

    #[test]
    fn records_interchange_plan_schedule_permutation() {
        let scop = only_nested_scop(
            "int main(){ int a[16]; int i=0; int j=0; while(i<4){ j=0; while(j<4){ a[j*4+i]=i+j; j=j+1; } i=i+1; } return a[0]; }",
        );

        let plans = scop.profitable_interchange_plans();

        assert_eq!(plans.len(), 1);
        assert_eq!(plans[0].before, ScopSchedule::identity(2));
        assert_eq!(plans[0].after.order, vec![1, 0]);
        assert_eq!(plans[0].after.original_depth_at(0), Some(1));
        assert_eq!(plans[0].after.scheduled_depth_of(0), Some(1));
        assert_eq!(plans[0].candidate.outer_depth, 0);
        assert_eq!(plans[0].candidate.inner_depth, 1);

        let trace = plans[0].trace();
        assert_eq!(trace.loop_count, 2);
        assert_eq!(
            trace.ops,
            vec![ScopScheduleOp::Interchange {
                outer_depth: 0,
                inner_depth: 1,
            }]
        );
        assert_eq!(trace.final_schedule.order, vec![1, 0]);
        assert_eq!(
            trace.stable_key(),
            "loops=2;ops=[interchange(0,1)];order=[1,0]"
        );

        let record = ScopScheduleTuningRecord::new(
            &trace,
            "rv64gc-boomv3",
            ScopScheduleTuningOutcome::Correct {
                median_ns: 100,
                p95_ns: 120,
                compile_ms: 3,
            },
        );
        assert_eq!(
            record.stable_key(),
            "target=rv64gc-boomv3;trace=loops=2;ops=[interchange(0,1)];order=[1,0]"
        );
        assert_eq!(record.outcome.stable_key(), "correct:100:120:3");
        assert!(record.is_successful());

        let rejected = ScopScheduleTuningRecord::new(
            &trace,
            "rv64gc-boomv3",
            ScopScheduleTuningOutcome::Rejected {
                reason: ScopScheduleRejectReason::RewriteUnsupported,
            },
        );
        assert_eq!(
            rejected.outcome.stable_key(),
            "rejected:rewrite_unsupported"
        );
        assert!(!rejected.is_successful());
    }

    #[test]
    fn records_interchange_feature_vector_for_profitable_plan() {
        let scop = only_nested_scop(
            "int main(){ int a[16]; int i=0; int j=0; while(i<4){ j=0; while(j<4){ a[j*4+i]=i+j; j=j+1; } i=i+1; } return a[0]; }",
        );

        let features = scop.profitable_interchange_feature_vectors();

        assert_eq!(features.len(), 1);
        assert_eq!(
            features[0].trace_key,
            "loops=2;ops=[interchange(0,1)];order=[1,0]"
        );
        assert_eq!(features[0].loop_count, 2);
        assert_eq!(features[0].statement_count, scop.statements.len());
        assert_eq!(
            features[0].read_count,
            scop.statements.iter().map(|stmt| stmt.reads.len()).sum()
        );
        assert_eq!(
            features[0].write_count,
            scop.statements.iter().map(|stmt| stmt.writes.len()).sum()
        );
        assert_eq!(features[0].outer_depth, 0);
        assert_eq!(features[0].inner_depth, 1);
        assert_eq!(features[0].improved_accesses, 1);
        assert_eq!(features[0].worsened_accesses, 0);
        assert!(features[0].stable_key().contains("loops=2;stmts="));
    }

    #[test]
    fn interchange_feature_vector_counts_dependence_shape() {
        let mut scop = manual_two_loop_scop(vec![
            ScopDependenceDistance::LoopIndependent,
            ScopDependenceDistance::Forward(1),
            ScopDependenceDistance::Vector(vec![0, 1]),
            ScopDependenceDistance::Unknown,
        ]);
        scop.dependences[1].kind = ScopDependenceKind::Anti;
        scop.dependences[2].kind = ScopDependenceKind::Output;
        let plan = ScopInterchangePlan {
            candidate: ScopInterchangeCandidate {
                outer_depth: 0,
                inner_depth: 1,
                locality: ScopInterchangeLocality {
                    legality: ScopInterchangeLegality::Legal,
                    improved_accesses: 3,
                    worsened_accesses: 1,
                    unchanged_accesses: 2,
                },
            },
            before: ScopSchedule::identity(2),
            after: ScopSchedule::interchanged(2, 0, 1),
        };

        let features = plan.feature_vector(&scop);

        assert_eq!(features.dependence_count, 4);
        assert_eq!(features.flow_dependences, 2);
        assert_eq!(features.anti_dependences, 1);
        assert_eq!(features.output_dependences, 1);
        assert_eq!(features.loop_independent_dependences, 1);
        assert_eq!(features.forward_dependences, 1);
        assert_eq!(features.vector_dependences, 1);
        assert_eq!(features.unknown_dependences, 1);
        assert_eq!(
            features.stable_key(),
            concat!(
                "loops=2;stmts=0;reads=0;writes=0;deps=4;",
                "flow=2;anti=1;output=1;",
                "loop_independent=1;forward=1;vector=1;unknown=1;",
                "outer=0;inner=1;improved=3;worsened=1;unchanged=2"
            )
        );
    }

    #[test]
    fn round_trips_scop_schedule_tuning_text_record() {
        let record = ScopScheduleTuningRecord {
            trace_key: "loops=2;ops=[interchange(0,1)];order=[1,0]".to_string(),
            target_fingerprint: "rv64gc\tboom%v3".to_string(),
            outcome: ScopScheduleTuningOutcome::Correct {
                median_ns: 100,
                p95_ns: 120,
                compile_ms: 3,
            },
        };

        let text = record.to_text_record();

        assert_eq!(text.matches('\t').count(), 3);
        assert!(text.contains("target=rv64gc%09boom%25v3"));
        assert_eq!(
            ScopScheduleTuningRecord::from_text_record(&text).expect("record"),
            record
        );
    }

    #[test]
    fn rejects_bad_scop_schedule_tuning_text_record() {
        assert_eq!(
            ScopScheduleTuningRecord::from_text_record("bad-version").unwrap_err(),
            ScopScheduleTuningRecordParseError::BadVersion
        );
        assert_eq!(
            ScopScheduleTuningRecord::from_text_record(
                "scop-tuning-v1\ttarget=x\ttrace=y\toutcome=rejected:unknown_reason",
            )
            .unwrap_err(),
            ScopScheduleTuningRecordParseError::BadRejectReason
        );
        assert_eq!(
            ScopScheduleTuningRecord::from_text_record(
                "scop-tuning-v1\ttarget=x\ttrace=y\toutcome=correct:1:2:not-a-number",
            )
            .unwrap_err(),
            ScopScheduleTuningRecordParseError::BadNumber("correct.compile_ms")
        );
    }

    #[test]
    fn tuning_database_round_trips_and_selects_best_success() {
        let trace_key = "loops=2;ops=[interchange(0,1)];order=[1,0]";
        let mut database = ScopScheduleTuningDatabase::new();
        database.push(ScopScheduleTuningRecord {
            trace_key: trace_key.to_string(),
            target_fingerprint: "rv64gc-boomv3".to_string(),
            outcome: ScopScheduleTuningOutcome::Correct {
                median_ns: 120,
                p95_ns: 130,
                compile_ms: 3,
            },
        });
        database.push(ScopScheduleTuningRecord {
            trace_key: trace_key.to_string(),
            target_fingerprint: "rv64gc-boomv3".to_string(),
            outcome: ScopScheduleTuningOutcome::Rejected {
                reason: ScopScheduleRejectReason::RuntimeRegression,
            },
        });
        database.push(ScopScheduleTuningRecord {
            trace_key: trace_key.to_string(),
            target_fingerprint: "rv64gc-boomv3".to_string(),
            outcome: ScopScheduleTuningOutcome::Correct {
                median_ns: 90,
                p95_ns: 110,
                compile_ms: 5,
            },
        });

        let text = database.to_text();
        let parsed = ScopScheduleTuningDatabase::from_text(&text).expect("database");
        let best = parsed
            .best_successful_record("rv64gc-boomv3", trace_key)
            .expect("best");

        assert_eq!(parsed.records(), database.records());
        assert_eq!(
            best.outcome,
            ScopScheduleTuningOutcome::Correct {
                median_ns: 90,
                p95_ns: 110,
                compile_ms: 5,
            }
        );
        assert!(
            parsed
                .best_successful_record("rv64gc-boomv3", "unknown-trace")
                .is_none()
        );
    }

    #[test]
    fn tuning_selector_prefers_measured_success() {
        let scop = only_nested_scop(
            "int main(){ int a[16]; int i=0; int j=0; while(i<4){ j=0; while(j<4){ a[j*4+i]=i+j; j=j+1; } i=i+1; } return a[0]; }",
        );
        let plan = &scop.profitable_interchange_plans()[0];
        let trace = plan.trace();
        let mut database = ScopScheduleTuningDatabase::new();
        database.push(ScopScheduleTuningRecord::new(
            &trace,
            "rv64gc-boomv3",
            ScopScheduleTuningOutcome::Correct {
                median_ns: 120,
                p95_ns: 140,
                compile_ms: 4,
            },
        ));
        database.push(ScopScheduleTuningRecord::new(
            &trace,
            "rv64gc-boomv3",
            ScopScheduleTuningOutcome::Rejected {
                reason: ScopScheduleRejectReason::RuntimeRegression,
            },
        ));
        database.push(ScopScheduleTuningRecord::new(
            &trace,
            "rv64gc-boomv3",
            ScopScheduleTuningOutcome::Correct {
                median_ns: 90,
                p95_ns: 110,
                compile_ms: 5,
            },
        ));

        let selection = plan.select_with_tuning(&scop, &database, "rv64gc-boomv3");

        assert_eq!(selection.trace_key, trace.stable_key());
        assert!(selection.feature_key.contains("improved=1;worsened=0"));
        assert_eq!(
            selection.decision,
            ScopInterchangeDecision::AcceptMeasured {
                median_ns: 90,
                p95_ns: 110,
                compile_ms: 5,
            }
        );
    }

    #[test]
    fn tuning_selector_uses_heuristic_without_measurement() {
        let scop = only_nested_scop(
            "int main(){ int a[16]; int i=0; int j=0; while(i<4){ j=0; while(j<4){ a[j*4+i]=i+j; j=j+1; } i=i+1; } return a[0]; }",
        );
        let plan = &scop.profitable_interchange_plans()[0];
        let database = ScopScheduleTuningDatabase::new();

        let selection = plan.select_with_tuning(&scop, &database, "rv64gc-boomv3");

        assert_eq!(selection.decision, ScopInterchangeDecision::AcceptHeuristic);
    }

    #[test]
    fn tuning_selector_rejects_known_failure_without_success() {
        let scop = only_nested_scop(
            "int main(){ int a[16]; int i=0; int j=0; while(i<4){ j=0; while(j<4){ a[j*4+i]=i+j; j=j+1; } i=i+1; } return a[0]; }",
        );
        let plan = &scop.profitable_interchange_plans()[0];
        let trace = plan.trace();
        let database =
            ScopScheduleTuningDatabase::from_records(vec![ScopScheduleTuningRecord::new(
                &trace,
                "rv64gc-boomv3",
                ScopScheduleTuningOutcome::Rejected {
                    reason: ScopScheduleRejectReason::RuntimeRegression,
                },
            )]);

        let selection = plan.select_with_tuning(&scop, &database, "rv64gc-boomv3");

        assert_eq!(
            selection.decision,
            ScopInterchangeDecision::Reject {
                reason: ScopInterchangeSelectionRejectReason::KnownRejected(
                    ScopScheduleRejectReason::RuntimeRegression,
                ),
            }
        );
    }

    #[test]
    fn tuning_selector_rejects_non_profitable_plan() {
        let scop = manual_two_loop_scop(Vec::new());
        let plan = ScopInterchangePlan {
            candidate: ScopInterchangeCandidate {
                outer_depth: 0,
                inner_depth: 1,
                locality: ScopInterchangeLocality {
                    legality: ScopInterchangeLegality::Legal,
                    improved_accesses: 0,
                    worsened_accesses: 1,
                    unchanged_accesses: 0,
                },
            },
            before: ScopSchedule::identity(2),
            after: ScopSchedule::interchanged(2, 0, 1),
        };
        let database = ScopScheduleTuningDatabase::new();

        let selection = plan.select_with_tuning(&scop, &database, "rv64gc-boomv3");

        assert_eq!(
            selection.decision,
            ScopInterchangeDecision::Reject {
                reason: ScopInterchangeSelectionRejectReason::NotProfitable,
            }
        );
    }

    #[test]
    fn scop_selector_returns_best_measured_interchange_plan() {
        let scop = only_nested_scop(
            "int main(){ int a[16]; int i=0; int j=0; while(i<4){ j=0; while(j<4){ a[j*4+i]=i+j; j=j+1; } i=i+1; } return a[0]; }",
        );
        let plan = &scop.profitable_interchange_plans()[0];
        let trace = plan.trace();
        let database =
            ScopScheduleTuningDatabase::from_records(vec![ScopScheduleTuningRecord::new(
                &trace,
                "rv64gc-boomv3",
                ScopScheduleTuningOutcome::Correct {
                    median_ns: 77,
                    p95_ns: 88,
                    compile_ms: 4,
                },
            )]);

        let selected = scop
            .best_interchange_plan_with_tuning(&database, "rv64gc-boomv3")
            .expect("selected");

        assert_eq!(selected.plan.after.order, vec![1, 0]);
        assert_eq!(
            selected.selection.decision,
            ScopInterchangeDecision::AcceptMeasured {
                median_ns: 77,
                p95_ns: 88,
                compile_ms: 4,
            }
        );
    }

    #[test]
    fn scop_selector_returns_heuristic_plan_without_measurement() {
        let scop = only_nested_scop(
            "int main(){ int a[16]; int i=0; int j=0; while(i<4){ j=0; while(j<4){ a[j*4+i]=i+j; j=j+1; } i=i+1; } return a[0]; }",
        );
        let database = ScopScheduleTuningDatabase::new();

        let selections = scop.select_interchange_plans_with_tuning(&database, "rv64gc-boomv3");
        let selected = scop
            .best_interchange_plan_with_tuning(&database, "rv64gc-boomv3")
            .expect("selected");

        assert_eq!(selections.len(), 1);
        assert_eq!(
            selected.selection.decision,
            ScopInterchangeDecision::AcceptHeuristic
        );
        assert_eq!(selected.plan.after.order, vec![1, 0]);
    }

    #[test]
    fn scop_selector_returns_none_when_all_plans_are_known_failures() {
        let scop = only_nested_scop(
            "int main(){ int a[16]; int i=0; int j=0; while(i<4){ j=0; while(j<4){ a[j*4+i]=i+j; j=j+1; } i=i+1; } return a[0]; }",
        );
        let plan = &scop.profitable_interchange_plans()[0];
        let trace = plan.trace();
        let database =
            ScopScheduleTuningDatabase::from_records(vec![ScopScheduleTuningRecord::new(
                &trace,
                "rv64gc-boomv3",
                ScopScheduleTuningOutcome::Incorrect,
            )]);

        let selections = scop.select_interchange_plans_with_tuning(&database, "rv64gc-boomv3");

        assert_eq!(selections.len(), 1);
        assert_eq!(
            selections[0].selection.decision,
            ScopInterchangeDecision::Reject {
                reason: ScopInterchangeSelectionRejectReason::KnownIncorrect,
            }
        );
        assert!(
            scop.best_interchange_plan_with_tuning(&database, "rv64gc-boomv3")
                .is_none()
        );
    }

    #[test]
    fn rejects_parameter_array_without_noalias_proof() {
        let program = build_mir(
            "void f(int a[]){ int i=0; while(i<4){ a[i]=i; i=i+1; } } int main(){ int a[4]; f(a); return 0; }",
        )
        .expect("mir");
        let function = program
            .functions
            .iter()
            .find(|function| {
                program
                    .symbols
                    .get(function.symbol)
                    .is_some_and(|symbol| symbol.name == "f")
            })
            .expect("f");

        let analysis = ScopAnalysis::new(function);

        assert_eq!(analysis.scops().len(), 0);
    }

    fn only_main_scop(source: &str) -> Scop {
        let program = build_mir(source).expect("mir");
        let function = &program.functions[0];
        let analysis = ScopAnalysis::new(function);
        assert_eq!(analysis.scops().len(), 1);
        analysis.scops()[0].clone()
    }

    fn only_nested_scop(source: &str) -> Scop {
        let program = build_mir(source).expect("mir");
        let function = &program.functions[0];
        let analysis = ScopAnalysis::new(function);
        analysis
            .scops()
            .iter()
            .find(|scop| scop.loops.len() == 2)
            .cloned()
            .expect("nested scop")
    }

    fn manual_two_loop_scop(distances: Vec<ScopDependenceDistance>) -> Scop {
        let loops = vec![
            ScopLoop {
                header: BasicBlockId::from_raw(0),
                induction: LocalId::from_raw(0),
                step: 1,
                domain: IntegerSet::new(vec![AffineVar::Dim(0)], Vec::new()),
            },
            ScopLoop {
                header: BasicBlockId::from_raw(1),
                induction: LocalId::from_raw(1),
                step: 1,
                domain: IntegerSet::new(vec![AffineVar::Dim(1)], Vec::new()),
            },
        ];
        let dependences = distances
            .into_iter()
            .map(|distance| ScopDependence {
                kind: ScopDependenceKind::Flow,
                distance,
                source: dummy_access_ref(ScopAccessKind::Write),
                sink: dummy_access_ref(ScopAccessKind::Read),
            })
            .collect();
        Scop {
            header: BasicBlockId::from_raw(0),
            latch: BasicBlockId::from_raw(1),
            preheader: BasicBlockId::from_raw(2),
            loops,
            statements: Vec::new(),
            dependences,
        }
    }

    fn dummy_access_ref(kind: ScopAccessKind) -> ScopAccessRef {
        ScopAccessRef {
            statement: 0,
            access: 0,
            kind,
        }
    }
}
