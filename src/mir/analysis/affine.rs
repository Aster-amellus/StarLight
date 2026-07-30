use std::collections::{BTreeMap, HashSet};

use crate::hir::{ConstValue, ScalarType};
use crate::mir::core::expr::local_address_is_taken;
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
        grouped_lane_memory_is_independent(
            alias,
            &output,
            &reads,
            lane_induction,
            lane_count,
            domain,
            bounds,
        )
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
                MirType::Void | MirType::I32 | MirType::F32 => None,
            },
            Place::Local(_) | Place::Global(_) | Place::Index { .. } => None,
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
        Place::Deref(_) | Place::Index { .. } => return None,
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

/// Proves that grouping adjacent outer-loop lanes cannot move a final output
/// write across a potentially aliasing read from a later lane.
///
/// The grouped schedules using this query preserve read order inside each lane
/// and emit lane outputs in their original order. Their only reversed memory
/// pair is therefore an earlier lane's final write versus a later lane's read.
/// `Empty` is the sole proof result: imprecise provenance, arithmetic overflow,
/// or an equality that needs unavailable symbolic bounds rejects the schedule.
fn grouped_lane_memory_is_independent(
    alias: &AliasFacts,
    output: &AffineMemoryAccess,
    reads: &[&AffineMemoryAccess],
    lane_induction: LocalId,
    lane_count: i32,
    domain: &[AffineConstraint],
    bounds: &[AffineVariableBound],
) -> bool {
    let output_base = alias.place_base(output.root());
    if !output_base.is_precise() || lane_count < 2 {
        return false;
    }
    for earlier_lane in 0..lane_count {
        for later_lane in (earlier_lane + 1)..lane_count {
            if accesses_may_equal(
                output,
                earlier_lane,
                output,
                later_lane,
                lane_induction,
                domain,
                bounds,
            ) {
                return false;
            }
        }
    }
    for read in reads {
        let read_base = alias.place_base(read.root());
        if !read_base.is_precise() {
            return false;
        }
        if alias.bases_alias(output_base, read_base) == AliasResult::NoAlias {
            continue;
        }
        for earlier_lane in 0..lane_count {
            for later_lane in (earlier_lane + 1)..lane_count {
                if accesses_may_equal(
                    output,
                    earlier_lane,
                    read,
                    later_lane,
                    lane_induction,
                    domain,
                    bounds,
                ) {
                    return false;
                }
            }
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn accesses_may_equal(
    lhs: &AffineMemoryAccess,
    lhs_lane: i32,
    rhs: &AffineMemoryAccess,
    rhs_lane: i32,
    lane_induction: LocalId,
    domain: &[AffineConstraint],
    bounds: &[AffineVariableBound],
) -> bool {
    let mut constraints = domain.to_vec();
    constraints.push(AffineConstraint::Equality(
        lhs.offset()
            .shift(lane_induction, i64::from(lhs_lane))
            .sub(rhs.offset().shift(lane_induction, i64::from(rhs_lane))),
    ));
    affine_integer_set_feasibility(&constraints, bounds) != AffineFeasibility::Empty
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
            Place::Global(_) | Place::Deref(_) | Place::Index { .. } => return None,
        },
        Operand::Const(ConstValue::F32(_)) | Operand::Move(_) => return None,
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

/// Recovers a scalar affine expression at one exact statement boundary.
///
/// This is intentionally a syntactic, use-point query. It accepts only i32
/// constants, caller-approved variables, copies, and i32 add/sub chains.
/// Same-block definitions must precede the use; a cross-block value must have
/// one function-wide definition that dominates the use. The result is not a
/// memory-dependence or no-wrap proof.
pub struct AffineResolver<'a> {
    function: &'a MirFunction,
    doms: &'a DominatorTree,
    block: BasicBlockId,
    statements: &'a [Statement],
}

impl<'a> AffineResolver<'a> {
    pub fn at_block_end(
        function: &'a MirFunction,
        doms: &'a DominatorTree,
        block: BasicBlockId,
    ) -> Option<Self> {
        Some(Self {
            function,
            doms,
            block,
            statements: &function.blocks.get(block)?.statements,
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
            doms,
            block,
            statements,
        }
    }

    pub fn resolve(&self, target: LocalId, variables: &[LocalId]) -> Option<AffineExpr> {
        // The target is used after this prefix. Resolve its operands at the
        // target definition point so a later assignment cannot satisfy an
        // earlier use.
        let definition = unique_local_definition(self.statements, target).ok()??;
        let mut state = ResolveState {
            variables,
            visiting: HashSet::from([target]),
        };
        let expression = self
            .before_statement(self.block, definition.statement_index)?
            .rvalue(definition.rvalue, &mut state)?;
        (!expression.overflowed()).then_some(expression)
    }

    /// Resolves an operand at this resolver's exact statement boundary.
    pub fn resolve_operand(&self, operand: &Operand, variables: &[LocalId]) -> Option<AffineExpr> {
        let mut state = ResolveState {
            variables,
            visiting: HashSet::new(),
        };
        let expression = self.operand(operand, &mut state)?;
        (!expression.overflowed()).then_some(expression)
    }

    fn local(&self, local: LocalId, state: &mut ResolveState<'_>) -> Option<AffineExpr> {
        if state.variables.contains(&local) {
            return Some(AffineExpr::term(local, 1));
        }
        if !state.visiting.insert(local) {
            return None;
        }
        let result = match unique_local_definition(self.statements, local) {
            Ok(Some(definition)) => self
                .before_statement(self.block, definition.statement_index)?
                .rvalue(definition.rvalue, state),
            Err(()) => None,
            Ok(None) => {
                let definition = unique_function_definition(self.function, local).ok()??;
                if definition.block == self.block
                    || !self.doms.dominates(definition.block, self.block)
                {
                    None
                } else {
                    self.before_statement(definition.block, definition.statement_index)?
                        .rvalue(definition.rvalue, state)
                }
            }
        };
        state.visiting.remove(&local);
        result
    }

    fn before_statement(&self, block: BasicBlockId, statement_index: usize) -> Option<Self> {
        Some(Self {
            function: self.function,
            doms: self.doms,
            block,
            statements: self
                .function
                .blocks
                .get(block)?
                .statements
                .get(..statement_index)?,
        })
    }

    fn rvalue(&self, rvalue: &Rvalue, state: &mut ResolveState<'_>) -> Option<AffineExpr> {
        match rvalue {
            Rvalue::Use(operand) => self.operand(operand, state),
            Rvalue::Binary {
                op: MirBinaryOp::Add,
                lhs,
                rhs,
                ty: ScalarType::I32,
            } => Some(self.operand(lhs, state)?.add(self.operand(rhs, state)?)),
            Rvalue::Binary {
                op: MirBinaryOp::Sub,
                lhs,
                rhs,
                ty: ScalarType::I32,
            } => Some(self.operand(lhs, state)?.sub(self.operand(rhs, state)?)),
            Rvalue::Binary {
                op: MirBinaryOp::Mul,
                lhs,
                rhs,
                ty: ScalarType::I32,
            } => {
                let lhs = self.operand(lhs, state)?;
                let rhs = self.operand(rhs, state)?;
                if lhs.is_constant() {
                    Some(rhs.scale(lhs.constant_value()))
                } else if rhs.is_constant() {
                    Some(lhs.scale(rhs.constant_value()))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn operand(&self, operand: &Operand, state: &mut ResolveState<'_>) -> Option<AffineExpr> {
        match operand {
            Operand::Const(ConstValue::I32(value)) => Some(AffineExpr::constant(i64::from(*value))),
            Operand::Copy(place) => match place.as_ref() {
                Place::Local(local) => self.local(*local, state),
                Place::Global(_) | Place::Deref(_) | Place::Index { .. } => None,
            },
            Operand::Const(ConstValue::F32(_)) | Operand::Move(_) => None,
        }
    }
}

struct ResolveState<'a> {
    variables: &'a [LocalId],
    visiting: HashSet<LocalId>,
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
            Statement::Assign { .. } | Statement::ZeroInit { .. } | Statement::Store { .. } => {}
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
                Statement::Assign { .. } | Statement::ZeroInit { .. } | Statement::Store { .. } => {
                }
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
