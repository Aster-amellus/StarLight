use std::collections::{BTreeMap, HashSet};

use crate::hir::{ConstValue, ScalarType};
use crate::mir::core::expr::{copy_local, local_address_is_taken, operand_const_i32};
use crate::mir::core::loop_shape::{CountedLoop, LoopConditionForm, analyze_counted_loop};
use crate::mir::core::visit::{
    LocalAccessCounts, visit_statement_read_places, visit_terminator_read_places,
};
use crate::mir::{
    BasicBlockId, LocalId, MirBinaryOp, MirFunction, MirType, Operand, Place, Rvalue, Statement,
    Terminator,
};

use super::alias::{AliasFacts, AliasResult, StaticObjectFacts};
use super::bounded_integer::{
    BoundedIntegerSystem, Feasibility as BoundedFeasibility, LinearConstraint,
};
use super::loop_nest::LoopNestAnalysis;
use super::range::{I32NoWrapFact, IntRangeFact, RangeFacts, prove_i32_binary_no_wrap_facts};
use super::reaching_definition::{
    DefLocation, ProgramPoint, ReachingDefinitionAnalysis, ReachingOrigin,
};
use super::scev::ScevAnalysis;
use super::{Cfg, DominatorTree, LoopId, LoopInfo};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AffineFeasibility {
    Empty,
    NonEmpty,
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AffineVariableBound {
    pub local: LocalId,
    pub lower: i64,
    pub upper: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AffineConstraint {
    Equality(AffineExpr),
    GreaterEqual(AffineExpr),
}

/// Integer affine expression of the form `constant + Σ coeff(local) * local`.
///
/// The expression is a fact object for legality analyses, not a rewrite by
/// itself. Arithmetic overflow is therefore tracked explicitly so later loop
/// transforms can reject the candidate instead of silently trusting a wrapped
/// coefficient.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AffineExpr {
    constant: i64,
    terms: BTreeMap<LocalId, i64>,
    overflowed: bool,
}

impl AffineExpr {
    pub fn constant(value: i64) -> Self {
        Self {
            constant: value,
            terms: BTreeMap::new(),
            overflowed: false,
        }
    }

    pub fn term(local: LocalId, coeff: i64) -> Self {
        let mut out = Self::constant(0);
        out.add_term(local, coeff);
        out
    }

    pub fn zero() -> Self {
        Self::constant(0)
    }

    pub fn constant_value(&self) -> i64 {
        self.constant
    }

    pub fn coeff(&self, local: LocalId) -> i64 {
        self.terms.get(&local).copied().unwrap_or(0)
    }

    pub fn locals(&self) -> Vec<LocalId> {
        self.terms.keys().copied().collect()
    }

    pub fn is_constant(&self) -> bool {
        self.terms.is_empty()
    }

    pub fn overflowed(&self) -> bool {
        self.overflowed
    }

    pub fn unit_local(&self) -> Option<LocalId> {
        let (local, offset) = self.unit_local_with_offset()?;
        (offset == 0).then_some(local)
    }

    pub fn unit_local_with_offset(&self) -> Option<(LocalId, i64)> {
        let (local, coeff) = self.terms.first_key_value()?;
        (!self.overflowed && self.terms.len() == 1 && *coeff == 1)
            .then_some((*local, self.constant))
    }

    /// Substitutes `local + distance` for `local`.
    pub fn shift(&self, local: LocalId, distance: i64) -> Self {
        self.clone()
            .add(Self::constant(self.coeff(local)).scale(distance))
    }

    pub fn add(mut self, rhs: Self) -> Self {
        self.overflowed |= rhs.overflowed;
        self.constant = match self.constant.checked_add(rhs.constant) {
            Some(value) => value,
            None => {
                self.overflowed = true;
                0
            }
        };
        for (local, coeff) in rhs.terms {
            self.add_term(local, coeff);
        }
        self
    }

    pub fn sub(self, rhs: Self) -> Self {
        self.add(rhs.scale(-1))
    }

    pub fn scale(mut self, factor: i64) -> Self {
        if factor == 0 {
            return Self::zero();
        }
        self.constant = match self.constant.checked_mul(factor) {
            Some(value) => value,
            None => {
                self.overflowed = true;
                0
            }
        };
        for coeff in self.terms.values_mut() {
            *coeff = match coeff.checked_mul(factor) {
                Some(value) => value,
                None => {
                    self.overflowed = true;
                    0
                }
            };
        }
        self.terms.retain(|_, coeff| *coeff != 0);
        self
    }

    fn add_term(&mut self, local: LocalId, coeff: i64) {
        if coeff == 0 {
            return;
        }
        let entry = self.terms.entry(local).or_insert(0);
        *entry = match entry.checked_add(coeff) {
            Some(value) => value,
            None => {
                self.overflowed = true;
                0
            }
        };
        if *entry == 0 {
            self.terms.remove(&local);
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AffineIndex {
    expr: AffineExpr,
    stride: usize,
}

impl AffineIndex {
    pub fn expr(&self) -> &AffineExpr {
        &self.expr
    }

    pub fn stride(&self) -> usize {
        self.stride
    }
}

/// An affine memory access with both its flattened offset and source
/// dimensions. Keeping the two views together lets legality checks reason
/// about object shape without reparsing MIR places.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AffineMemoryAccess {
    root: Place,
    offset: AffineExpr,
    indices: Vec<AffineIndex>,
    element: ScalarType,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AffineAccessKind {
    Read,
    Write,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DependenceKind {
    Raw,
    War,
    Waw,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DependenceResult {
    Empty,
    Counterexample(DependenceKind),
    Unknown,
}

/// One affine access under both the original and a candidate schedule.
///
/// The original schedule is lexicographic `(lane, original_order)`. The
/// candidate schedule is lexicographic
/// `(scheduled_phase, scheduled_order, lane)`. Consumers use phases to model
/// bounded templates such as delaying all lane outputs until after the jammed
/// body without introducing an arbitrary schedule tree.
#[derive(Debug, Clone)]
pub(crate) struct AffineScheduleAccess {
    kind: AffineAccessKind,
    original_order: usize,
    scheduled_phase: usize,
    scheduled_order: usize,
    access: AffineMemoryAccess,
    require_lane_disjoint: bool,
}

impl AffineScheduleAccess {
    pub(crate) fn new(
        kind: AffineAccessKind,
        original_order: usize,
        scheduled_phase: usize,
        scheduled_order: usize,
        access: AffineMemoryAccess,
    ) -> Self {
        Self {
            kind,
            original_order,
            scheduled_phase,
            scheduled_order,
            access,
            require_lane_disjoint: false,
        }
    }

    fn requiring_lane_disjoint(mut self) -> Self {
        self.require_lane_disjoint = true;
        self
    }
}

/// Bounded affine domain and access order for one adjacent-lane template.
#[derive(Debug, Clone)]
pub(crate) struct AffineScheduleRegion {
    lane_induction: LocalId,
    lane_count: i32,
    accesses: Vec<AffineScheduleAccess>,
    domain: Vec<AffineConstraint>,
    bounds: Vec<AffineVariableBound>,
}

impl AffineScheduleRegion {
    pub(crate) fn new(
        lane_induction: LocalId,
        lane_count: i32,
        accesses: Vec<AffineScheduleAccess>,
        domain: Vec<AffineConstraint>,
        bounds: Vec<AffineVariableBound>,
    ) -> Self {
        Self {
            lane_induction,
            lane_count,
            accesses,
            domain,
            bounds,
        }
    }
}

/// Searches one bounded schedule template for a RAW, WAR, or WAW
/// counterexample. Only `Empty` is a legality proof.
pub(crate) struct DependenceQuery<'a> {
    alias: &'a AliasFacts,
    region: &'a AffineScheduleRegion,
}

impl<'a> DependenceQuery<'a> {
    pub(crate) fn new(alias: &'a AliasFacts, region: &'a AffineScheduleRegion) -> Self {
        Self { alias, region }
    }

    pub(crate) fn solve(&self) -> DependenceResult {
        if self.region.lane_count < 1 {
            return DependenceResult::Unknown;
        }
        let mut saw_unknown = false;
        for (source_index, source) in self.region.accesses.iter().enumerate() {
            if source.require_lane_disjoint && source.kind == AffineAccessKind::Write {
                match self.lane_disjointness(source) {
                    DependenceResult::Empty => {}
                    DependenceResult::Unknown => saw_unknown = true,
                    counterexample @ DependenceResult::Counterexample(_) => {
                        return counterexample;
                    }
                }
            }
            for (sink_index, sink) in self.region.accesses.iter().enumerate() {
                if source.kind == AffineAccessKind::Read && sink.kind == AffineAccessKind::Read {
                    continue;
                }
                let Some(kind) = dependence_kind(source.kind, sink.kind) else {
                    continue;
                };
                let source_base = self.alias.place_base(source.access.root());
                let sink_base = self.alias.place_base(sink.access.root());
                if self.alias.bases_alias(source_base, sink_base) == AliasResult::NoAlias {
                    continue;
                }
                if !source_base.is_precise() || !sink_base.is_precise() {
                    saw_unknown = true;
                    continue;
                }
                for source_lane in 0..self.region.lane_count {
                    for sink_lane in 0..self.region.lane_count {
                        if source_index == sink_index && source_lane == sink_lane {
                            continue;
                        }
                        if !original_precedes(source, source_lane, sink, sink_lane)
                            || !candidate_violates(source, source_lane, sink, sink_lane)
                        {
                            continue;
                        }
                        match self.same_address(
                            &source.access,
                            source_lane,
                            &sink.access,
                            sink_lane,
                        ) {
                            AffineFeasibility::Empty => {}
                            AffineFeasibility::NonEmpty => {
                                return DependenceResult::Counterexample(kind);
                            }
                            AffineFeasibility::Unknown => saw_unknown = true,
                        }
                    }
                }
            }
        }
        if saw_unknown {
            DependenceResult::Unknown
        } else {
            DependenceResult::Empty
        }
    }

    fn lane_disjointness(&self, access: &AffineScheduleAccess) -> DependenceResult {
        let base = self.alias.place_base(access.access.root());
        if !base.is_precise() {
            return DependenceResult::Unknown;
        }
        let mut saw_unknown = false;
        for source_lane in 0..self.region.lane_count {
            for sink_lane in (source_lane + 1)..self.region.lane_count {
                match self.same_address(&access.access, source_lane, &access.access, sink_lane) {
                    AffineFeasibility::Empty => {}
                    AffineFeasibility::NonEmpty => {
                        return DependenceResult::Counterexample(DependenceKind::Waw);
                    }
                    AffineFeasibility::Unknown => saw_unknown = true,
                }
            }
        }
        if saw_unknown {
            DependenceResult::Unknown
        } else {
            DependenceResult::Empty
        }
    }

    fn same_address(
        &self,
        source: &AffineMemoryAccess,
        source_lane: i32,
        sink: &AffineMemoryAccess,
        sink_lane: i32,
    ) -> AffineFeasibility {
        let mut constraints = self.region.domain.clone();
        constraints.push(AffineConstraint::Equality(
            source
                .offset()
                .shift(self.region.lane_induction, i64::from(source_lane))
                .sub(
                    sink.offset()
                        .shift(self.region.lane_induction, i64::from(sink_lane)),
                ),
        ));
        affine_integer_set_feasibility(&constraints, &self.region.bounds)
    }
}

fn dependence_kind(source: AffineAccessKind, sink: AffineAccessKind) -> Option<DependenceKind> {
    match (source, sink) {
        (AffineAccessKind::Write, AffineAccessKind::Read) => Some(DependenceKind::Raw),
        (AffineAccessKind::Read, AffineAccessKind::Write) => Some(DependenceKind::War),
        (AffineAccessKind::Write, AffineAccessKind::Write) => Some(DependenceKind::Waw),
        (AffineAccessKind::Read, AffineAccessKind::Read) => None,
    }
}

fn original_precedes(
    source: &AffineScheduleAccess,
    source_lane: i32,
    sink: &AffineScheduleAccess,
    sink_lane: i32,
) -> bool {
    (source_lane, source.original_order) < (sink_lane, sink.original_order)
}

fn candidate_violates(
    source: &AffineScheduleAccess,
    source_lane: i32,
    sink: &AffineScheduleAccess,
    sink_lane: i32,
) -> bool {
    (source.scheduled_phase, source.scheduled_order, source_lane)
        >= (sink.scheduled_phase, sink.scheduled_order, sink_lane)
}

/// One exact affine memory access in a side-effect-free MIR region.
#[derive(Debug, Clone)]
pub struct AffineAccessSite {
    pub block: BasicBlockId,
    pub statement: usize,
    pub kind: AffineAccessKind,
    pub place: Place,
    pub access: AffineMemoryAccess,
}

/// Complete affine memory footprint of a call-free MIR block region.
///
/// Construction rejects raw stores, zero-initialization, calls, non-affine
/// memory places, and memory reads in terminators. Consumers can therefore
/// reason over `accesses` without rescanning MIR and accidentally weakening an
/// unsupported effect to "no access".
#[derive(Debug, Clone)]
pub struct AffineRegionFootprint {
    pub accesses: Vec<AffineAccessSite>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum AffineLoopBound {
    Const(i32),
    Local(LocalId),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AffineLoopLowerBound {
    Zero,
    ParentPlus { parent: LocalId, offset: i32 },
}

/// Canonical unit-step affine loop domain nested inside one root region.
#[derive(Debug, Clone)]
pub struct AffineLoopDomain {
    pub loop_id: LoopId,
    pub header: BasicBlockId,
    pub latch: BasicBlockId,
    pub preheader: BasicBlockId,
    pub body: BasicBlockId,
    pub exit: BasicBlockId,
    pub induction: LocalId,
    pub lower: AffineLoopLowerBound,
    pub upper: AffineLoopBound,
    pub depth: usize,
    pub blocks: HashSet<BasicBlockId>,
}

impl AffineRegionFootprint {
    pub fn analyze(
        function: &MirFunction,
        blocks: impl IntoIterator<Item = BasicBlockId>,
    ) -> Option<Self> {
        let mut accesses = Vec::new();
        for block_id in blocks {
            let block = function.blocks.get(block_id)?;
            if matches!(block.terminator, Terminator::Call { .. }) {
                return None;
            }
            let mut terminator_memory_read = false;
            visit_terminator_read_places(&block.terminator, &mut |place| {
                terminator_memory_read |= !matches!(place, Place::Local(_));
            });
            if terminator_memory_read {
                return None;
            }
            for (statement, node) in block.statements.iter().enumerate() {
                let Statement::Assign { place, .. } = node else {
                    return None;
                };
                if !matches!(place, Place::Local(_)) {
                    accesses.push(AffineAccessSite {
                        block: block_id,
                        statement,
                        kind: AffineAccessKind::Write,
                        place: place.clone(),
                        access: AffineMemoryAccess::from_typed_place(function, place)?,
                    });
                }
                let mut valid = true;
                visit_statement_read_places(node, &mut |place| {
                    if matches!(place, Place::Local(_)) {
                        return;
                    }
                    let Some(access) = AffineMemoryAccess::from_typed_place(function, place) else {
                        valid = false;
                        return;
                    };
                    accesses.push(AffineAccessSite {
                        block: block_id,
                        statement,
                        kind: AffineAccessKind::Read,
                        place: place.clone(),
                        access,
                    });
                });
                if !valid {
                    return None;
                }
            }
        }
        Some(Self { accesses })
    }
}

/// Extracts canonical affine domains strictly nested in `root_loop`.
///
/// Bounds may reference only constants or scalar locals defined outside the
/// root region. Lower bounds are zero or an outer induction plus a
/// non-negative constant. Unsupported loops are omitted; consumers that need
/// complete coverage must check the returned loop ids against their nest.
#[allow(clippy::too_many_arguments)]
pub fn nested_affine_loop_domains(
    function: &MirFunction,
    cfg: &Cfg,
    dom: &DominatorTree,
    loops: &LoopInfo,
    nest: &LoopNestAnalysis,
    scev: &ScevAnalysis,
    root_loop: LoopId,
    root_blocks: &HashSet<BasicBlockId>,
    local_counts: &LocalAccessCounts,
) -> Vec<AffineLoopDomain> {
    loops
        .loops
        .iter()
        .enumerate()
        .filter(|(loop_id, natural_loop)| {
            *loop_id != root_loop
                && natural_loop
                    .blocks
                    .iter()
                    .all(|block| root_blocks.contains(block))
        })
        .filter_map(|(loop_id, natural_loop)| {
            let control = analyze_counted_loop(function, cfg, natural_loop, scev)?;
            if !control.has_forward_lt_guard()
                || control.condition_form != LoopConditionForm::Direct
                || control.step != 1
                || !control.has_closed_induction_update(function, local_counts)
            {
                return None;
            }
            let lower = affine_loop_lower_bound(function, dom, scev, &control)?;
            let upper =
                affine_loop_upper_bound(function, dom, root_blocks, local_counts, &control)?;
            Some(AffineLoopDomain {
                loop_id,
                header: control.header,
                latch: control.latch,
                preheader: control.preheader,
                body: control.body,
                exit: control.exit,
                induction: control.induction,
                lower,
                upper,
                depth: nest.depth(loop_id)?,
                blocks: natural_loop.blocks.iter().copied().collect(),
            })
        })
        .collect()
}

impl AffineLoopDomain {
    /// Returns the most deeply nested domain active at `block`.
    pub fn active_at<'a>(
        domains: &'a [Self],
        dom: &DominatorTree,
        block: BasicBlockId,
        induction: LocalId,
    ) -> Option<&'a Self> {
        domains
            .iter()
            .filter(|domain| {
                domain.induction == induction
                    && domain.blocks.contains(&block)
                    && dom.dominates(domain.body, block)
            })
            .max_by_key(|domain| domain.depth)
    }
}

fn affine_loop_lower_bound(
    function: &MirFunction,
    dom: &DominatorTree,
    scev: &ScevAnalysis,
    control: &CountedLoop,
) -> Option<AffineLoopLowerBound> {
    let variables = scev
        .add_recs()
        .map(|add_rec| add_rec.local)
        .filter(|local| *local != control.induction)
        .collect::<Vec<_>>();
    let expression = AffineResolver::at_block_end(function, dom, control.preheader)?
        .resolve(control.induction, &variables)?;
    if expression.is_constant() && expression.constant_value() == 0 {
        return Some(AffineLoopLowerBound::Zero);
    }
    let (outer, offset) = expression.unit_local_with_offset()?;
    let offset = i32::try_from(offset).ok()?;
    (offset >= 0).then_some(AffineLoopLowerBound::ParentPlus {
        parent: outer,
        offset,
    })
}

fn affine_loop_upper_bound(
    function: &MirFunction,
    dom: &DominatorTree,
    root_blocks: &HashSet<BasicBlockId>,
    local_counts: &LocalAccessCounts,
    control: &CountedLoop,
) -> Option<AffineLoopBound> {
    let variables = function
        .locals
        .iter()
        .map(|(local, _)| local)
        .filter(|local| {
            !local_address_is_taken(function, *local)
                && local_counts
                    .definition_sites(*local)
                    .iter()
                    .all(|site| !root_blocks.contains(&site.block()))
        })
        .collect::<Vec<_>>();
    let header = function.blocks.get(control.header)?;
    let prefix = header.statements.get(..control.comparison_statement)?;
    let expression = AffineResolver::after_prefix(function, dom, control.header, prefix)
        .resolve_operand(&control.bound, &variables)?;
    if expression.is_constant() {
        return i32::try_from(expression.constant_value())
            .ok()
            .map(AffineLoopBound::Const);
    }
    expression.unit_local().map(AffineLoopBound::Local)
}

/// Operand roles for a grouped schedule over one induction variable.
#[derive(Debug, Clone)]
pub struct LaneOperands {
    pub invariant: Operand,
    pub varying: Operand,
    pub invariant_access: AffineMemoryAccess,
    pub varying_access: AffineMemoryAccess,
    pub invariant_is_lhs: bool,
}

/// Affine access roles plus a dependence proof for one grouped schedule.
#[derive(Debug, Clone)]
pub struct GroupedLaneAccesses {
    pub roles: Vec<LaneOperands>,
}

impl GroupedLaneAccesses {
    #[allow(clippy::too_many_arguments)]
    pub fn analyze(
        alias: &AliasFacts,
        output: &Place,
        operand_pairs: &[(&Operand, &Operand)],
        region_defs: &HashSet<LocalId>,
        lane_induction: LocalId,
        iteration_variables: &[LocalId],
        lane_count: i32,
        element: ScalarType,
        domain: &[AffineConstraint],
        bounds: &[AffineVariableBound],
    ) -> Option<Self> {
        let output = AffineMemoryAccess::from_place(output)?;
        let roles = operand_pairs
            .iter()
            .map(|(lhs, rhs)| {
                lane_operands(lhs, rhs, region_defs, lane_induction, iteration_variables)
            })
            .collect::<Option<Vec<_>>>()?;
        if output.element() != element
            || access_uses_variant_symbol(&output, region_defs, iteration_variables)
            || roles.iter().any(|role| {
                role.invariant_access.element() != element
                    || role.varying_access.element() != element
            })
        {
            return None;
        }
        let reads = roles
            .iter()
            .flat_map(|role| [&role.invariant_access, &role.varying_access])
            .collect::<Vec<_>>();
        let mut accesses = reads
            .iter()
            .enumerate()
            .map(|(order, access)| {
                AffineScheduleAccess::new(
                    AffineAccessKind::Read,
                    order,
                    0,
                    order,
                    (*access).clone(),
                )
            })
            .collect::<Vec<_>>();
        accesses.push(
            AffineScheduleAccess::new(AffineAccessKind::Write, reads.len(), 1, 0, output.clone())
                .requiring_lane_disjoint(),
        );
        let region = AffineScheduleRegion::new(
            lane_induction,
            lane_count,
            accesses,
            domain.to_vec(),
            bounds.to_vec(),
        );
        (DependenceQuery::new(alias, &region).solve() == DependenceResult::Empty)
            .then_some(Self { roles })
    }
}

impl AffineMemoryAccess {
    pub fn from_operand(operand: &Operand) -> Option<Self> {
        let Operand::Copy(place) = operand else {
            return None;
        };
        Self::from_place(place)
    }

    pub fn from_place(place: &Place) -> Option<Self> {
        let mut element = None;
        let mut indices = Vec::new();
        let (root, offset) = flatten_place(place, &mut element, &mut indices)?;
        Some(Self {
            root,
            offset,
            indices,
            element: element?,
        })
    }

    /// Builds an access after recovering the scalar type of a bare pointer
    /// dereference from the MIR local declaration.
    ///
    /// Indexed places carry their element type in the place itself. A cursor
    /// stream also uses `Deref(pointer)` for offset zero, so analyses comparing
    /// that access with `pointer[constant]` need one typed representation.
    pub(crate) fn from_typed_place(function: &MirFunction, place: &Place) -> Option<Self> {
        let mut element = None;
        let mut indices = Vec::new();
        let (root, offset) = flatten_place(place, &mut element, &mut indices)?;
        let element = element.or_else(|| match root {
            Place::Deref(pointer) => match function.locals.get(pointer)?.ty {
                MirType::Pointer { pointee } => Some(pointee),
                MirType::Void
                | MirType::I32
                | MirType::F32
                | MirType::F64
                | MirType::CInteger(_) => None,
                MirType::Vector(_) | MirType::Mask(_) => None,
            },
            Place::Local(_)
            | Place::Global(_)
            | Place::Index { .. }
            | Place::PointerIndex { .. } => None,
        })?;
        Some(Self {
            root,
            offset,
            indices,
            element,
        })
    }

    pub fn root(&self) -> &Place {
        &self.root
    }

    pub fn offset(&self) -> &AffineExpr {
        &self.offset
    }

    pub fn indices(&self) -> &[AffineIndex] {
        &self.indices
    }

    pub fn has_row_major_shape(&self, dimensions: &[usize]) -> bool {
        self.indices.len() == dimensions.len()
            && self.indices.iter().enumerate().all(|(dimension, index)| {
                dimensions[dimension + 1..]
                    .iter()
                    .try_fold(1usize, |product, extent| product.checked_mul(*extent))
                    == Some(index.stride)
            })
    }

    pub fn element(&self) -> ScalarType {
        self.element
    }

    pub fn shifted(&self, local: LocalId, distance: i64) -> Self {
        Self {
            root: self.root.clone(),
            offset: self.offset.shift(local, distance),
            indices: self
                .indices
                .iter()
                .map(|index| AffineIndex {
                    expr: index.expr.shift(local, distance),
                    stride: index.stride,
                })
                .collect(),
            element: self.element,
        }
    }
}

/// Classifies one pair by whether its address changes across grouped lanes.
///
/// Symbols defined inside the rewritten region are rejected unless they are
/// the lane induction itself. This keeps promotion independent of mutable MIR
/// temporaries without imposing a matrix-specific row/column formula.
pub fn lane_operands(
    lhs: &Operand,
    rhs: &Operand,
    region_defs: &HashSet<LocalId>,
    lane_induction: LocalId,
    iteration_variables: &[LocalId],
) -> Option<LaneOperands> {
    let lhs_access = AffineMemoryAccess::from_operand(lhs)?;
    let rhs_access = AffineMemoryAccess::from_operand(rhs)?;
    if access_uses_variant_symbol(&lhs_access, region_defs, iteration_variables)
        || access_uses_variant_symbol(&rhs_access, region_defs, iteration_variables)
    {
        return None;
    }
    let lhs_is_invariant = lhs_access.offset().coeff(lane_induction) == 0;
    let rhs_is_invariant = rhs_access.offset().coeff(lane_induction) == 0;
    if lhs_is_invariant == rhs_is_invariant {
        return None;
    }
    let (invariant, varying, invariant_access, varying_access) = if lhs_is_invariant {
        (lhs, rhs, lhs_access, rhs_access)
    } else {
        (rhs, lhs, rhs_access, lhs_access)
    };
    Some(LaneOperands {
        invariant: invariant.clone(),
        varying: varying.clone(),
        invariant_access,
        varying_access,
        invariant_is_lhs: lhs_is_invariant,
    })
}

fn access_uses_variant_symbol(
    access: &AffineMemoryAccess,
    region_defs: &HashSet<LocalId>,
    iteration_variables: &[LocalId],
) -> bool {
    access
        .offset()
        .locals()
        .into_iter()
        .any(|local| region_defs.contains(&local) && !iteration_variables.contains(&local))
}

fn static_object_dimensions<'a>(
    function: &'a MirFunction,
    alias: &AliasFacts,
    objects: &'a StaticObjectFacts,
    access: &AffineMemoryAccess,
) -> Option<&'a [usize]> {
    let base = match access.root() {
        Place::Global(_) | Place::Local(_) => alias.place_base(access.root()),
        Place::Deref(_) | Place::Index { .. } | Place::PointerIndex { .. } => return None,
    };
    let object = objects.object(function, base)?;
    (object.element == access.element()).then_some(object.dims.as_slice())
}

/// Returns whether both accesses use the same flattened index in objects with
/// the same static shape.
///
/// This is the legality condition for speculating `candidate` beside an
/// already-executed `guard`: if the guard address is within its object, the
/// candidate address is within an equal-shaped object as well. Pointer-derived
/// objects and unequal index equations fail closed.
pub fn have_same_static_index_domain(
    function: &MirFunction,
    alias: &AliasFacts,
    objects: &StaticObjectFacts,
    guard: &AffineMemoryAccess,
    candidate: &AffineMemoryAccess,
) -> bool {
    let Some(guard_dimensions) = static_object_dimensions(function, alias, objects, guard) else {
        return false;
    };
    guard.element() == candidate.element()
        && guard.offset() == candidate.offset()
        && Some(guard_dimensions) == static_object_dimensions(function, alias, objects, candidate)
}

fn symbolic_constraints_are_contradictory(constraints: &[AffineConstraint]) -> bool {
    for constraint in constraints {
        match constraint {
            AffineConstraint::Equality(expression) => {
                if integer_equality_is_impossible(expression, &AffineExpr::zero()) {
                    return true;
                }
            }
            AffineConstraint::GreaterEqual(expression) => {
                if expression.is_constant() && expression.constant_value() < 0 {
                    return true;
                }
            }
        }
    }
    constraints.iter().any(|equality| {
        let AffineConstraint::Equality(equality) = equality else {
            return false;
        };
        constraints.iter().any(|inequality| {
            let AffineConstraint::GreaterEqual(inequality) = inequality else {
                return false;
            };
            proportional_inequality_is_negative(equality, inequality)
        })
    })
}

fn proportional_inequality_is_negative(equality: &AffineExpr, inequality: &AffineExpr) -> bool {
    let Some((&pivot, _)) = equality.terms.first_key_value() else {
        return false;
    };
    let equality_pivot = i128::from(equality.coeff(pivot));
    let inequality_pivot = i128::from(inequality.coeff(pivot));
    if inequality
        .terms
        .keys()
        .any(|local| !equality.terms.contains_key(local))
        || equality.terms.iter().any(|(local, coefficient)| {
            i128::from(inequality.coeff(*local))
                .checked_mul(equality_pivot)
                .zip(i128::from(*coefficient).checked_mul(inequality_pivot))
                .is_none_or(|(lhs, rhs)| lhs != rhs)
        })
    {
        return false;
    }
    let Some(numerator) = i128::from(inequality.constant_value())
        .checked_mul(equality_pivot)
        .and_then(|value| {
            i128::from(equality.constant_value())
                .checked_mul(inequality_pivot)
                .and_then(|subtrahend| value.checked_sub(subtrahend))
        })
    else {
        return false;
    };
    (numerator < 0) != (equality_pivot < 0)
}

/// Proves that two affine integer expressions cannot be equal.
///
/// For `c + Σ(ai*xi) = 0`, an integer solution requires `gcd(ai)` to divide
/// `c`. This deliberately answers only the impossible case; callers must
/// remain conservative when the divisibility condition holds.
pub fn integer_equality_is_impossible(lhs: &AffineExpr, rhs: &AffineExpr) -> bool {
    let difference = lhs.clone().sub(rhs.clone());
    if difference.overflowed() {
        return false;
    }
    let divisor = difference.terms.values().fold(0, |gcd, coefficient| {
        gcd_u64(gcd, coefficient.unsigned_abs())
    });
    if divisor == 0 {
        return difference.constant != 0;
    }
    difference.constant.unsigned_abs() % divisor != 0
}

/// Decides whether two affine expressions can be equal in one finite domain.
///
/// GCD divisibility is checked first and needs no variable bounds. The bounded
/// solver is exact within its deterministic budget; missing bounds, arithmetic
/// overflow, or budget exhaustion return `Unknown`. Transformations must use
/// only `Empty` as a proof that reordering two accesses is legal.
pub fn affine_equality_feasibility(
    lhs: &AffineExpr,
    rhs: &AffineExpr,
    bounds: &[AffineVariableBound],
) -> AffineFeasibility {
    let difference = lhs.clone().sub(rhs.clone());
    affine_integer_set_feasibility(&[AffineConstraint::Equality(difference)], bounds)
}

/// Decides the integer feasibility of a finite conjunction of affine
/// equalities and `>= 0` inequalities.
pub fn affine_integer_set_feasibility(
    constraints: &[AffineConstraint],
    bounds: &[AffineVariableBound],
) -> AffineFeasibility {
    if constraints.iter().any(|constraint| match constraint {
        AffineConstraint::Equality(expression) | AffineConstraint::GreaterEqual(expression) => {
            expression.overflowed()
        }
    }) {
        return AffineFeasibility::Unknown;
    }
    if symbolic_constraints_are_contradictory(constraints) {
        return AffineFeasibility::Empty;
    }
    let mut variables = constraints
        .iter()
        .flat_map(|constraint| match constraint {
            AffineConstraint::Equality(expression) | AffineConstraint::GreaterEqual(expression) => {
                expression.locals()
            }
        })
        .collect::<Vec<_>>();
    variables.sort_by_key(|local| local.raw());
    variables.dedup();
    let mut variable_bounds = Vec::with_capacity(variables.len());
    for local in &variables {
        let Some(bound) = bounds.iter().find(|bound| bound.local == *local) else {
            return AffineFeasibility::Unknown;
        };
        variable_bounds.push((i128::from(bound.lower), i128::from(bound.upper)));
    }
    let constraints = constraints
        .iter()
        .map(|constraint| {
            let expression = match constraint {
                AffineConstraint::Equality(expression)
                | AffineConstraint::GreaterEqual(expression) => expression,
            };
            let coefficients = variables
                .iter()
                .map(|local| i128::from(expression.coeff(*local)))
                .collect();
            match constraint {
                AffineConstraint::Equality(_) => LinearConstraint::equality(
                    coefficients,
                    i128::from(expression.constant_value()),
                ),
                AffineConstraint::GreaterEqual(_) => LinearConstraint::greater_equal(
                    coefficients,
                    i128::from(expression.constant_value()),
                ),
            }
        })
        .collect();
    match BoundedIntegerSystem::new(variable_bounds, constraints).feasibility() {
        BoundedFeasibility::Empty => AffineFeasibility::Empty,
        BoundedFeasibility::NonEmpty => AffineFeasibility::NonEmpty,
        BoundedFeasibility::Unknown => AffineFeasibility::Unknown,
    }
}

fn flatten_place(
    place: &Place,
    element: &mut Option<ScalarType>,
    indices: &mut Vec<AffineIndex>,
) -> Option<(Place, AffineExpr)> {
    let Place::Index {
        base,
        index,
        stride,
        element: index_element,
    } = place
    else {
        if matches!(place, Place::PointerIndex { .. }) {
            return None;
        }
        return Some((place.clone(), AffineExpr::zero()));
    };
    if element.is_some_and(|element| element != *index_element) {
        return None;
    }
    *element = Some(*index_element);
    let (root, base_offset) = flatten_place(base, element, indices)?;
    let affine_index = match index {
        Operand::Const(ConstValue::I32(value)) => AffineExpr::constant(i64::from(*value)),
        Operand::Copy(place) => match place.as_ref() {
            Place::Local(local) => AffineExpr::term(*local, 1),
            Place::Global(_)
            | Place::Deref(_)
            | Place::Index { .. }
            | Place::PointerIndex { .. } => {
                return None;
            }
        },
        Operand::Const(ConstValue::F32(_) | ConstValue::F64(_) | ConstValue::Integer { .. })
        | Operand::Move(_) => {
            return None;
        }
    };
    indices.push(AffineIndex {
        expr: affine_index.clone(),
        stride: *stride,
    });
    let stride = i64::try_from(*stride).ok()?;
    let offset = base_offset.add(affine_index.scale(stride));
    (!offset.overflowed()).then_some((root, offset))
}

const fn gcd_u64(mut lhs: u64, mut rhs: u64) -> u64 {
    while rhs != 0 {
        let remainder = lhs % rhs;
        lhs = rhs;
        rhs = remainder;
    }
    lhs
}

/// One point-specific affine value and its arithmetic proof.
///
/// `every_i32_node_no_wrap` is true only when range facts prove every add,
/// subtract, and multiply followed through reaching definitions. Checking only
/// the flattened expression would be unsound because an intermediate MIR node
/// may wrap even when later arithmetic cancels it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AffineValue {
    expression: AffineExpr,
    every_i32_node_no_wrap: bool,
}

impl AffineValue {
    pub fn expression(&self) -> &AffineExpr {
        &self.expression
    }

    pub const fn proves_i32_no_wrap(&self) -> bool {
        self.every_i32_node_no_wrap
    }

    pub fn into_expression(self) -> AffineExpr {
        self.expression
    }
}

/// Result of a point-specific affine query. `Unknown` never authorizes a
/// rewrite; it covers invalid/unreachable points, non-unique definitions,
/// indirect clobbers, calls, `Move`, cycles, and unsupported rvalues.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AffineValueFact {
    Proven(AffineValue),
    Unknown,
}

/// Point-specific proof that an operand is `induction * scale + prefix`.
///
/// `scale` is either an i32 constant or a copied caller-supplied invariant
/// local. `prefix` is absent, an i32 constant, or a copied caller-supplied
/// invariant local. The proof is valid only when every traversed i32 add and
/// multiply MIR node is proven non-wrapping at its own program point.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeAffineIndex {
    induction: LocalId,
    scale: Operand,
    prefix: Option<Operand>,
}

impl RuntimeAffineIndex {
    pub fn induction(&self) -> LocalId {
        self.induction
    }

    pub fn scale(&self) -> &Operand {
        &self.scale
    }

    pub fn prefix(&self) -> Option<&Operand> {
        self.prefix.as_ref()
    }

    /// Proves that materializing this canonical index at `point` is exact i32
    /// arithmetic. This is distinct from the proof over the original MIR
    /// definition chain: a consumer may synthesize the product and prefix add
    /// at a seed or use boundary where operand ranges differ.
    pub fn proves_i32_no_wrap_at(
        &self,
        function: &MirFunction,
        range: &RangeFacts,
        point: ProgramPoint,
    ) -> bool {
        matches!(
            prove_i32_affine_no_wrap_at(
                function,
                range,
                point,
                self.induction,
                &self.scale,
                self.prefix.as_ref(),
                0,
            ),
            I32NoWrapFact::Proven(_)
        )
    }
}

/// Proves the synthesized i32 sequence
/// `induction * scale + optional_prefix + offset` at one MIR boundary.
///
/// Each operation is checked in evaluation order. `Unknown` is returned for an
/// invalid/unreachable point or the first operation whose full input range may
/// wrap. This query is shared by affine consumers that materialize a canonical
/// expression rather than replaying the original definition chain.
pub fn prove_i32_affine_no_wrap_at(
    function: &MirFunction,
    range: &RangeFacts,
    point: ProgramPoint,
    induction: LocalId,
    scale: &Operand,
    prefix: Option<&Operand>,
    offset: i32,
) -> I32NoWrapFact {
    let Some(state) = range.state_at(function, point) else {
        return I32NoWrapFact::Unknown;
    };
    let Some(product) = state
        .prove_i32_binary_no_wrap(MirBinaryOp::Mul, &copy_local(induction), scale)
        .result()
    else {
        return I32NoWrapFact::Unknown;
    };
    let prefix = prefix.map_or(IntRangeFact::exact(0), |operand| {
        state.operand_fact(operand)
    });
    let Some(base) = prove_i32_binary_no_wrap_facts(MirBinaryOp::Add, product, prefix).result()
    else {
        return I32NoWrapFact::Unknown;
    };
    prove_i32_binary_no_wrap_facts(MirBinaryOp::Add, base, IntRangeFact::exact(offset))
}

/// Result of a runtime affine index query. `Unknown` is the closed result for
/// invalid points, non-unique reaching definitions, calls, indirect clobbers,
/// `Move`, cycles, unsupported rvalues, and any unproved wrapping add/mul.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RuntimeAffineIndexFact {
    Proven(RuntimeAffineIndex),
    Unknown,
}

enum ResolverScope<'a> {
    /// Legacy syntactic scope retained for consumers that do not yet request
    /// reaching definitions. It recovers an expression but cannot prove the
    /// arithmetic nodes exact.
    Syntactic {
        doms: &'a DominatorTree,
        block: BasicBlockId,
        statements: &'a [Statement],
    },
    /// Shared proof scope at one real MIR boundary.
    ProgramPoint {
        reaching: &'a ReachingDefinitionAnalysis,
        range: &'a RangeFacts,
        point: ProgramPoint,
    },
}

/// Recovers a scalar affine expression at one exact statement boundary.
///
/// The program-point constructor follows the unique reaching definition of
/// every non-symbolic local and uses range facts at each definition boundary.
/// The older syntactic constructors remain for analysis clients that only need
/// expression recovery; their result never carries a no-wrap proof.
pub struct AffineResolver<'a> {
    function: &'a MirFunction,
    scope: ResolverScope<'a>,
}

impl<'a> AffineResolver<'a> {
    pub fn at_block_end(
        function: &'a MirFunction,
        doms: &'a DominatorTree,
        block: BasicBlockId,
    ) -> Option<Self> {
        Some(Self {
            function,
            scope: ResolverScope::Syntactic {
                doms,
                block,
                statements: &function.blocks.get(block)?.statements,
            },
        })
    }

    pub fn after_prefix(
        function: &'a MirFunction,
        doms: &'a DominatorTree,
        block: BasicBlockId,
        statements: &'a [Statement],
    ) -> Self {
        Self {
            function,
            scope: ResolverScope::Syntactic {
                doms,
                block,
                statements,
            },
        }
    }

    /// Creates a proof resolver at one real MIR statement boundary.
    pub fn at_program_point(
        function: &'a MirFunction,
        reaching: &'a ReachingDefinitionAnalysis,
        range: &'a RangeFacts,
        point: ProgramPoint,
    ) -> Option<Self> {
        let block = function.blocks.get(point.block)?;
        if point.statement_boundary > block.statements.len() {
            return None;
        }
        Some(Self {
            function,
            scope: ResolverScope::ProgramPoint {
                reaching,
                range,
                point,
            },
        })
    }

    pub fn resolve(&self, target: LocalId, variables: &[LocalId]) -> Option<AffineExpr> {
        let mut state = ResolveState {
            variables,
            visiting: HashSet::new(),
        };
        let value = self.local(target, &mut state)?;
        (!value.expression.overflowed()).then_some(value.expression)
    }

    /// Resolves an operand at this resolver's exact statement boundary.
    pub fn resolve_operand(&self, operand: &Operand, variables: &[LocalId]) -> Option<AffineExpr> {
        let mut state = ResolveState {
            variables,
            visiting: HashSet::new(),
        };
        let value = self.operand(operand, &mut state)?;
        (!value.expression.overflowed()).then_some(value.expression)
    }

    /// Resolves an operand and records whether every traversed i32 arithmetic
    /// node is proved non-wrapping at its own definition boundary.
    pub fn resolve_operand_fact(
        &self,
        operand: &Operand,
        variables: &[LocalId],
    ) -> AffineValueFact {
        if !matches!(self.scope, ResolverScope::ProgramPoint { .. }) {
            return AffineValueFact::Unknown;
        }
        let mut state = ResolveState {
            variables,
            visiting: HashSet::new(),
        };
        match self.operand(operand, &mut state) {
            Some(value) if !value.expression.overflowed() => AffineValueFact::Proven(value),
            Some(_) | None => AffineValueFact::Unknown,
        }
    }

    /// Proves a runtime affine index of the form
    /// `induction * scale + optional_prefix` at this resolver's exact program
    /// point.
    ///
    /// The caller supplies locals whose scalar values are invariant across the
    /// intended rewrite region. Other locals must be the induction itself or
    /// resolve through one unique reaching scalar definition. Every actual MIR
    /// `Add` and `Mul` node followed by the proof must have a RangeFacts
    /// no-wrap proof at that node's statement boundary.
    pub fn resolve_runtime_index_fact(
        &self,
        operand: &Operand,
        induction: LocalId,
        invariant_locals: &[LocalId],
    ) -> RuntimeAffineIndexFact {
        if !matches!(self.scope, ResolverScope::ProgramPoint { .. }) {
            return RuntimeAffineIndexFact::Unknown;
        }
        let mut state = RuntimeIndexResolveState {
            induction,
            invariant_locals,
            visiting: HashSet::new(),
        };
        match self.runtime_operand(operand, &mut state) {
            Some(RuntimeAffineTerm::Index(index)) => RuntimeAffineIndexFact::Proven(index),
            Some(RuntimeAffineTerm::Invariant(_)) | None => RuntimeAffineIndexFact::Unknown,
        }
    }

    fn local(&self, local: LocalId, state: &mut ResolveState<'_>) -> Option<AffineValue> {
        if state.variables.contains(&local) {
            return Some(AffineValue {
                expression: AffineExpr::term(local, 1),
                every_i32_node_no_wrap: true,
            });
        }
        if !state.visiting.insert(local) {
            return None;
        }
        let result = match &self.scope {
            ResolverScope::Syntactic {
                doms,
                block,
                statements,
            } => match unique_local_definition(statements, local) {
                Ok(Some(definition)) => self
                    .before_statement(*block, definition.statement_index)?
                    .rvalue(definition.rvalue, state),
                Err(()) => None,
                Ok(None) => {
                    let definition = unique_function_definition(self.function, local).ok()??;
                    if definition.block == *block || !doms.dominates(definition.block, *block) {
                        None
                    } else {
                        self.before_statement(definition.block, definition.statement_index)?
                            .rvalue(definition.rvalue, state)
                    }
                }
            },
            ResolverScope::ProgramPoint {
                reaching, point, ..
            } => match reaching.origin_at(self.function, local, *point) {
                ReachingOrigin::InitialZero(initial) if initial == local => Some(AffineValue {
                    expression: AffineExpr::constant(0),
                    every_i32_node_no_wrap: true,
                }),
                ReachingOrigin::Unique(definition) => {
                    let DefLocation::Statement { block, statement } = definition.location else {
                        return None;
                    };
                    let rvalue = reaching.definition_rvalue(self.function, definition)?;
                    self.before_statement(block, statement)?
                        .rvalue(rvalue, state)
                }
                ReachingOrigin::EntryParam(_)
                | ReachingOrigin::InitialZero(_)
                | ReachingOrigin::Conflict
                | ReachingOrigin::Unknown(_) => None,
            },
        };
        state.visiting.remove(&local);
        result
    }

    fn before_statement(&self, block: BasicBlockId, statement_index: usize) -> Option<Self> {
        let scope = match &self.scope {
            ResolverScope::Syntactic { doms, .. } => ResolverScope::Syntactic {
                doms,
                block,
                statements: self
                    .function
                    .blocks
                    .get(block)?
                    .statements
                    .get(..statement_index)?,
            },
            ResolverScope::ProgramPoint {
                reaching, range, ..
            } => ResolverScope::ProgramPoint {
                reaching,
                range,
                point: ProgramPoint::before_statement(block, statement_index),
            },
        };
        Some(Self {
            function: self.function,
            scope,
        })
    }

    fn rvalue(&self, rvalue: &Rvalue, state: &mut ResolveState<'_>) -> Option<AffineValue> {
        match rvalue {
            Rvalue::Use(operand) => self.operand(operand, state),
            Rvalue::Binary {
                op: op @ (MirBinaryOp::Add | MirBinaryOp::Sub),
                lhs,
                rhs,
                ty: ScalarType::I32,
            } => {
                let lhs_value = self.operand(lhs, state)?;
                let rhs_value = self.operand(rhs, state)?;
                let expression = if *op == MirBinaryOp::Add {
                    lhs_value.expression.add(rhs_value.expression)
                } else {
                    lhs_value.expression.sub(rhs_value.expression)
                };
                Some(AffineValue {
                    expression,
                    every_i32_node_no_wrap: lhs_value.every_i32_node_no_wrap
                        && rhs_value.every_i32_node_no_wrap
                        && self.binary_node_is_no_wrap(*op, lhs, rhs),
                })
            }
            Rvalue::Binary {
                op: MirBinaryOp::Mul,
                lhs,
                rhs,
                ty: ScalarType::I32,
            } => {
                let lhs_value = self.operand(lhs, state)?;
                let rhs_value = self.operand(rhs, state)?;
                let expression = if lhs_value.expression.is_constant() {
                    rhs_value
                        .expression
                        .scale(lhs_value.expression.constant_value())
                } else if rhs_value.expression.is_constant() {
                    lhs_value
                        .expression
                        .scale(rhs_value.expression.constant_value())
                } else {
                    return None;
                };
                Some(AffineValue {
                    expression,
                    every_i32_node_no_wrap: lhs_value.every_i32_node_no_wrap
                        && rhs_value.every_i32_node_no_wrap
                        && self.binary_node_is_no_wrap(MirBinaryOp::Mul, lhs, rhs),
                })
            }
            _ => None,
        }
    }

    fn operand(&self, operand: &Operand, state: &mut ResolveState<'_>) -> Option<AffineValue> {
        match operand {
            Operand::Const(ConstValue::I32(value)) => Some(AffineValue {
                expression: AffineExpr::constant(i64::from(*value)),
                every_i32_node_no_wrap: true,
            }),
            Operand::Copy(place) => match place.as_ref() {
                Place::Local(local) => self.local(*local, state),
                Place::Global(_)
                | Place::Deref(_)
                | Place::Index { .. }
                | Place::PointerIndex { .. } => None,
            },
            Operand::Const(
                ConstValue::F32(_) | ConstValue::F64(_) | ConstValue::Integer { .. },
            )
            | Operand::Move(_) => None,
        }
    }

    fn binary_node_is_no_wrap(&self, op: MirBinaryOp, lhs: &Operand, rhs: &Operand) -> bool {
        let ResolverScope::ProgramPoint { range, point, .. } = &self.scope else {
            return false;
        };
        range.state_at(self.function, *point).is_some_and(|state| {
            matches!(
                state.prove_i32_binary_no_wrap(op, lhs, rhs),
                I32NoWrapFact::Proven(_)
            )
        })
    }

    fn runtime_local(
        &self,
        local: LocalId,
        state: &mut RuntimeIndexResolveState<'_>,
    ) -> Option<RuntimeAffineTerm> {
        if local == state.induction {
            return Some(RuntimeAffineTerm::Index(RuntimeAffineIndex {
                induction: local,
                scale: Operand::Const(ConstValue::I32(1)),
                prefix: None,
            }));
        }
        if state.invariant_locals.contains(&local) {
            return Some(RuntimeAffineTerm::Invariant(copy_local(local)));
        }
        if !state.visiting.insert(local) {
            return None;
        }
        let result = match &self.scope {
            ResolverScope::ProgramPoint {
                reaching, point, ..
            } => match reaching.origin_at(self.function, local, *point) {
                ReachingOrigin::InitialZero(initial) if initial == local => Some(
                    RuntimeAffineTerm::Invariant(Operand::Const(ConstValue::I32(0))),
                ),
                ReachingOrigin::Unique(definition) => {
                    let DefLocation::Statement { block, statement } = definition.location else {
                        return None;
                    };
                    let rvalue = reaching.definition_rvalue(self.function, definition)?;
                    self.before_statement(block, statement)?
                        .runtime_rvalue(rvalue, state)
                }
                ReachingOrigin::EntryParam(_)
                | ReachingOrigin::InitialZero(_)
                | ReachingOrigin::Conflict
                | ReachingOrigin::Unknown(_) => None,
            },
            ResolverScope::Syntactic { .. } => None,
        };
        state.visiting.remove(&local);
        result
    }

    fn runtime_rvalue(
        &self,
        rvalue: &Rvalue,
        state: &mut RuntimeIndexResolveState<'_>,
    ) -> Option<RuntimeAffineTerm> {
        match rvalue {
            Rvalue::Use(operand) => self.runtime_operand(operand, state),
            Rvalue::Binary {
                op: MirBinaryOp::Add,
                lhs,
                rhs,
                ty: ScalarType::I32,
            } => {
                if !self.binary_node_is_no_wrap(MirBinaryOp::Add, lhs, rhs) {
                    return None;
                }
                let lhs = self.runtime_operand(lhs, state)?;
                let rhs = self.runtime_operand(rhs, state)?;
                runtime_add(lhs, rhs)
            }
            Rvalue::Binary {
                op: MirBinaryOp::Mul,
                lhs,
                rhs,
                ty: ScalarType::I32,
            } => {
                if !self.binary_node_is_no_wrap(MirBinaryOp::Mul, lhs, rhs) {
                    return None;
                }
                let lhs = self.runtime_operand(lhs, state)?;
                let rhs = self.runtime_operand(rhs, state)?;
                runtime_mul(lhs, rhs)
            }
            Rvalue::Binary { .. }
            | Rvalue::Unary { .. }
            | Rvalue::Cast { .. }
            | Rvalue::AddressOf(_)
            | Rvalue::Load(_)
            | Rvalue::LoadPointer { .. } => None,
        }
    }

    fn runtime_operand(
        &self,
        operand: &Operand,
        state: &mut RuntimeIndexResolveState<'_>,
    ) -> Option<RuntimeAffineTerm> {
        match operand {
            Operand::Const(ConstValue::I32(value)) => Some(RuntimeAffineTerm::Invariant(
                Operand::Const(ConstValue::I32(*value)),
            )),
            Operand::Copy(place) => match place.as_ref() {
                Place::Local(local) => self.runtime_local(*local, state),
                Place::Global(_)
                | Place::Deref(_)
                | Place::Index { .. }
                | Place::PointerIndex { .. } => None,
            },
            Operand::Const(
                ConstValue::F32(_) | ConstValue::F64(_) | ConstValue::Integer { .. },
            )
            | Operand::Move(_) => None,
        }
    }
}

struct ResolveState<'a> {
    variables: &'a [LocalId],
    visiting: HashSet<LocalId>,
}

struct RuntimeIndexResolveState<'a> {
    induction: LocalId,
    invariant_locals: &'a [LocalId],
    visiting: HashSet<LocalId>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum RuntimeAffineTerm {
    Index(RuntimeAffineIndex),
    Invariant(Operand),
}

fn runtime_add(lhs: RuntimeAffineTerm, rhs: RuntimeAffineTerm) -> Option<RuntimeAffineTerm> {
    match (lhs, rhs) {
        (RuntimeAffineTerm::Index(index), RuntimeAffineTerm::Invariant(prefix))
        | (RuntimeAffineTerm::Invariant(prefix), RuntimeAffineTerm::Index(index)) => {
            add_runtime_prefix(index, prefix).map(RuntimeAffineTerm::Index)
        }
        (RuntimeAffineTerm::Index(lhs), RuntimeAffineTerm::Index(rhs)) => {
            add_runtime_indices(lhs, rhs).map(RuntimeAffineTerm::Index)
        }
        (RuntimeAffineTerm::Invariant(lhs), RuntimeAffineTerm::Invariant(rhs)) => {
            add_invariant_operands(lhs, rhs).map(RuntimeAffineTerm::Invariant)
        }
    }
}

fn runtime_mul(lhs: RuntimeAffineTerm, rhs: RuntimeAffineTerm) -> Option<RuntimeAffineTerm> {
    match (lhs, rhs) {
        (RuntimeAffineTerm::Index(index), RuntimeAffineTerm::Invariant(scale))
        | (RuntimeAffineTerm::Invariant(scale), RuntimeAffineTerm::Index(index)) => {
            multiply_runtime_index(index, scale).map(RuntimeAffineTerm::Index)
        }
        (RuntimeAffineTerm::Invariant(lhs), RuntimeAffineTerm::Invariant(rhs)) => {
            multiply_invariant_operands(lhs, rhs).map(RuntimeAffineTerm::Invariant)
        }
        (RuntimeAffineTerm::Index(_), RuntimeAffineTerm::Index(_)) => None,
    }
}

fn multiply_runtime_index(
    mut index: RuntimeAffineIndex,
    scale: Operand,
) -> Option<RuntimeAffineIndex> {
    if index.prefix.is_some() || operand_const_i32(&index.scale)? != 1 {
        return None;
    }
    if operand_const_i32(&scale) == Some(0) {
        return None;
    }
    index.scale = scale;
    Some(index)
}

fn add_runtime_prefix(
    mut index: RuntimeAffineIndex,
    prefix: Operand,
) -> Option<RuntimeAffineIndex> {
    if operand_const_i32(&prefix) == Some(0) {
        return Some(index);
    }
    index.prefix = match index.prefix.take() {
        None => Some(prefix),
        Some(previous) => Some(add_invariant_operands(previous, prefix)?),
    };
    Some(index)
}

fn add_runtime_indices(
    lhs: RuntimeAffineIndex,
    rhs: RuntimeAffineIndex,
) -> Option<RuntimeAffineIndex> {
    if lhs.induction != rhs.induction || lhs.prefix.is_some() || rhs.prefix.is_some() {
        return None;
    }
    let scale = operand_const_i32(&lhs.scale)?.checked_add(operand_const_i32(&rhs.scale)?)?;
    (scale != 0).then_some(RuntimeAffineIndex {
        induction: lhs.induction,
        scale: Operand::Const(ConstValue::I32(scale)),
        prefix: None,
    })
}

fn add_invariant_operands(lhs: Operand, rhs: Operand) -> Option<Operand> {
    match (operand_const_i32(&lhs), operand_const_i32(&rhs)) {
        (Some(0), _) => Some(rhs),
        (_, Some(0)) => Some(lhs),
        (Some(lhs), Some(rhs)) => lhs
            .checked_add(rhs)
            .map(|value| Operand::Const(ConstValue::I32(value))),
        (None, _) | (_, None) => None,
    }
}

fn multiply_invariant_operands(lhs: Operand, rhs: Operand) -> Option<Operand> {
    match (operand_const_i32(&lhs), operand_const_i32(&rhs)) {
        (Some(1), _) => Some(rhs),
        (_, Some(1)) => Some(lhs),
        (Some(0), _) | (_, Some(0)) => Some(Operand::Const(ConstValue::I32(0))),
        (Some(lhs), Some(rhs)) => lhs
            .checked_mul(rhs)
            .map(|value| Operand::Const(ConstValue::I32(value))),
        (None, _) | (_, None) => None,
    }
}

#[derive(Clone, Copy)]
struct LocalDefinition<'a> {
    statement_index: usize,
    rvalue: &'a Rvalue,
}

fn unique_local_definition(
    statements: &[Statement],
    local: LocalId,
) -> Result<Option<LocalDefinition<'_>>, ()> {
    let mut definition = None;
    for (statement_index, statement) in statements.iter().enumerate() {
        match statement {
            Statement::Assign {
                place: Place::Local(destination),
                rvalue,
            } if *destination == local => {
                if definition.is_some() {
                    return Err(());
                }
                definition = Some(LocalDefinition {
                    statement_index,
                    rvalue,
                });
            }
            Statement::ZeroInit {
                place: Place::Local(destination),
                ..
            } if *destination == local => return Err(()),
            Statement::Assign { .. }
            | Statement::ZeroInit { .. }
            | Statement::Store { .. }
            | Statement::StorePointer { .. } => {}
        }
    }
    Ok(definition)
}

#[derive(Clone, Copy)]
struct FunctionDefinition<'a> {
    block: BasicBlockId,
    statement_index: usize,
    rvalue: &'a Rvalue,
}

fn unique_function_definition(
    function: &MirFunction,
    local: LocalId,
) -> Result<Option<FunctionDefinition<'_>>, ()> {
    let mut definition = None;
    for (block_id, block) in function.blocks.iter() {
        for (statement_index, statement) in block.statements.iter().enumerate() {
            match statement {
                Statement::Assign {
                    place: Place::Local(destination),
                    rvalue,
                } if *destination == local => {
                    if definition.is_some() {
                        return Err(());
                    }
                    definition = Some(FunctionDefinition {
                        block: block_id,
                        statement_index,
                        rvalue,
                    });
                }
                Statement::ZeroInit {
                    place: Place::Local(destination),
                    ..
                } if *destination == local => return Err(()),
                Statement::Assign { .. }
                | Statement::ZeroInit { .. }
                | Statement::Store { .. }
                | Statement::StorePointer { .. } => {}
            }
        }
        if matches!(
            block.terminator,
            Terminator::Call {
                destination: Some(Place::Local(destination)),
                ..
            } if destination == local
        ) {
            return Err(());
        }
    }
    Ok(definition)
}

#[cfg(test)]
mod schedule_tests {
    use crate::collection::Arena;
    use crate::hir::{ConstValue, FunctionSig, HirType, ScalarType, SymbolId};
    use crate::mir::analysis::alias::AliasFacts;
    use crate::mir::{
        BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirFunction, MirObjectType,
        MirType, Operand, Place, Terminator,
    };

    use super::{
        AffineAccessKind, AffineMemoryAccess, AffineScheduleAccess, AffineScheduleRegion,
        DependenceKind, DependenceQuery, DependenceResult,
    };

    #[test]
    fn distinguishes_raw_war_and_waw() {
        let (function, induction, first, _) = schedule_function();
        let alias = AliasFacts::new(&function);
        let access = AffineMemoryAccess::from_place(&test_index(first, induction, 1, 0))
            .unwrap_or_else(|| panic!("expected affine test access"));

        let solve = |source_kind, sink_kind| {
            let region = AffineScheduleRegion::new(
                induction,
                2,
                vec![
                    AffineScheduleAccess::new(source_kind, 0, 1, 0, access.clone()),
                    AffineScheduleAccess::new(sink_kind, 1, 0, 0, access.clone()),
                ],
                Vec::new(),
                Vec::new(),
            );
            DependenceQuery::new(&alias, &region).solve()
        };

        assert_eq!(
            solve(AffineAccessKind::Write, AffineAccessKind::Read),
            DependenceResult::Counterexample(DependenceKind::Raw)
        );
        assert_eq!(
            solve(AffineAccessKind::Read, AffineAccessKind::Write),
            DependenceResult::Counterexample(DependenceKind::War)
        );
        assert_eq!(
            solve(AffineAccessKind::Write, AffineAccessKind::Write),
            DependenceResult::Counterexample(DependenceKind::Waw)
        );
    }

    #[test]
    fn skips_noalias_and_fails_closed_on_unknown_base() {
        let (function, induction, first, second) = schedule_function();
        let alias = AliasFacts::new(&function);
        let first = AffineMemoryAccess::from_place(&test_index(first, induction, 1, 0))
            .unwrap_or_else(|| panic!("expected first affine access"));
        let second = AffineMemoryAccess::from_place(&test_index(second, induction, 1, 0))
            .unwrap_or_else(|| panic!("expected second affine access"));
        let noalias = AffineScheduleRegion::new(
            induction,
            2,
            vec![
                AffineScheduleAccess::new(AffineAccessKind::Write, 0, 1, 0, first),
                AffineScheduleAccess::new(AffineAccessKind::Read, 1, 0, 0, second),
            ],
            Vec::new(),
            Vec::new(),
        );
        assert_eq!(
            DependenceQuery::new(&alias, &noalias).solve(),
            DependenceResult::Empty
        );

        let pointer = LocalId::from_raw(3);
        let dereference = AffineMemoryAccess::from_place(&Place::Index {
            base: Box::new(Place::Deref(pointer)),
            index: Operand::Copy(Box::new(Place::Local(induction))),
            stride: 1,
            element: ScalarType::I32,
        })
        .unwrap_or_else(|| panic!("expected pointer affine access"));
        let unknown = AffineScheduleRegion::new(
            induction,
            2,
            vec![
                AffineScheduleAccess::new(AffineAccessKind::Write, 0, 1, 0, dereference.clone()),
                AffineScheduleAccess::new(AffineAccessKind::Read, 1, 0, 0, dereference),
            ],
            Vec::new(),
            Vec::new(),
        );
        assert_eq!(
            DependenceQuery::new(&alias, &unknown).solve(),
            DependenceResult::Unknown
        );
    }

    #[test]
    fn uses_integer_infeasibility() {
        let (function, induction, first, _) = schedule_function();
        let alias = AliasFacts::new(&function);
        let even = AffineMemoryAccess::from_place(&test_index(first, induction, 2, 0))
            .unwrap_or_else(|| panic!("expected even affine access"));
        let odd = AffineMemoryAccess::from_place(&test_index(first, induction, 2, 1))
            .unwrap_or_else(|| panic!("expected odd affine access"));
        let region = AffineScheduleRegion::new(
            induction,
            2,
            vec![
                AffineScheduleAccess::new(AffineAccessKind::Write, 0, 1, 0, even),
                AffineScheduleAccess::new(AffineAccessKind::Read, 1, 0, 0, odd),
            ],
            Vec::new(),
            Vec::new(),
        );

        assert_eq!(
            DependenceQuery::new(&alias, &region).solve(),
            DependenceResult::Empty
        );
    }

    fn schedule_function() -> (MirFunction, LocalId, LocalId, LocalId) {
        let mut locals = Arena::new();
        let induction = push_local(&mut locals, "i", MirType::I32, None);
        let first = push_local(
            &mut locals,
            "first",
            MirType::I32,
            Some(MirObjectType {
                element: ScalarType::I32,
                dims: vec![32],
                layout: None,
            }),
        );
        let second = push_local(
            &mut locals,
            "second",
            MirType::I32,
            Some(MirObjectType {
                element: ScalarType::I32,
                dims: vec![32],
                layout: None,
            }),
        );
        push_local(
            &mut locals,
            "pointer",
            MirType::Pointer {
                pointee: ScalarType::I32,
            },
            None,
        );
        let mut blocks = Arena::new();
        blocks.push(BasicBlock {
            statements: Vec::new(),
            terminator: Terminator::Return(None),
        });
        (
            MirFunction {
                symbol: SymbolId::from_raw(0),
                sig: FunctionSig {
                    params: Vec::new(),
                    ret: HirType::Void,
                },
                locals,
                blocks,
                entry: BasicBlockId::from_raw(0),
            },
            induction,
            first,
            second,
        )
    }

    fn push_local(
        locals: &mut Arena<LocalDecl>,
        name: &str,
        ty: MirType,
        object: Option<MirObjectType>,
    ) -> LocalId {
        locals.push(LocalDecl {
            name: Some(name.to_string()),
            ty,
            object,
            kind: LocalKind::Source,
        })
    }

    fn test_index(root: LocalId, induction: LocalId, stride: usize, offset: i32) -> Place {
        let base = Place::Index {
            base: Box::new(Place::Local(root)),
            index: Operand::Copy(Box::new(Place::Local(induction))),
            stride,
            element: ScalarType::I32,
        };
        if offset == 0 {
            base
        } else {
            Place::Index {
                base: Box::new(base),
                index: Operand::Const(ConstValue::I32(offset)),
                stride: 1,
                element: ScalarType::I32,
            }
        }
    }
}
