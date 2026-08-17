use std::collections::HashMap;

use crate::hir::{ConstValue, ScalarType};
use crate::mir::analysis::NaturalLoop;
use crate::mir::analysis::affine::AffineAccessSite;
use crate::mir::analysis::affine::{AffineAccessKind, AffineMemoryAccess, AffineRegionFootprint};
use crate::mir::analysis::alias::{AliasFacts, MemoryClobber, MemoryKey};
use crate::mir::analysis::memory_effects::RegionMemoryEffects;
use crate::mir::analysis::memory_ssa::{MemoryAccessKind, MemoryLocation, MemorySsaLite};
use crate::mir::core::expr::local_is_plain_scalar;
use crate::mir::core::scalar_transfer::{ScalarBlockTransfer, ScalarValueId};
use crate::mir::core::visit::{CopyLoadKind, visit_statement_copy_loads};
use crate::mir::{
    BasicBlockId, LocalId, MirBinaryOp, MirFunction, MirType, MirUnaryOp, Operand, Place, Rvalue,
    Statement,
};

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StateKey {
    Local(LocalId),
    Memory(MemoryKey),
}

/// One scalar state value and its exact next-iteration expression.
///
/// Discovery is syntactic and does not authorize loop rewriting. Consumers
/// must additionally prove the loop boundary, live-out, and arithmetic rules
/// required by their transform.
pub struct LoopTransition {
    state: StateKey,
    result: LocalId,
    write_place: Place,
    write_statement: usize,
    state_input: ScalarValueId,
    next: ScalarValueId,
    transfer: ScalarBlockTransfer,
}

enum LoopTransitionSetKind {
    Local {
        transfer: ScalarBlockTransfer,
        roots: Vec<ScalarValueId>,
    },
    Memory(LoopTransition),
}

/// Ordered entry-to-next equations for every state carried by one loop body.
///
/// Discovery preserves statement order through [`ScalarBlockTransfer`].
/// Consumers still own loop-boundary, observability, alias, and profitability
/// proofs before replacing the original loop.
pub(crate) struct LoopTransitionSet {
    states: Vec<StateKey>,
    kind: LoopTransitionSetKind,
}

/// A constant-coefficient wrapping-i32 vector transition.
///
/// The square matrix uses homogeneous coordinates: the final row preserves
/// the implicit constant `1`. Matrix arithmetic is performed in the i32
/// wrapping ring, matching RV64 `addw`/`mulw` behavior.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LinearTransition {
    dimension: usize,
    matrix: Vec<i32>,
}

/// A distance-one value flow through an affine pointer stream.
///
/// The transition is expressed by relative element offsets rather than one
/// hard-coded MIR place:
///
/// `pointer[n + 1] = pointer[n] + step`
/// `read_offset + step = write_offset`
///
/// Discovery proves only the straight-line value relation and exact access
/// order. Consumers must additionally prove the surrounding loop boundary,
/// alias isolation, and profitability before rewriting it.
#[derive(Debug, Clone)]
pub(crate) struct LoopMemoryStreamTransition {
    pub(crate) block: BasicBlockId,
    pub(crate) element: ScalarType,
    pub(crate) read_place: Place,
    pub(crate) read_statement: usize,
    pub(crate) write_place: Place,
    pub(crate) write_statement: usize,
    pub(crate) stored_value: Operand,
}

impl LoopTransitionSet {
    pub(crate) fn analyze_local_block(
        function: &MirFunction,
        block: BasicBlockId,
        states: impl IntoIterator<Item = LocalId>,
    ) -> Option<Self> {
        let block = function.blocks.get(block)?;
        let transfer = ScalarBlockTransfer::analyze(function, block)?;
        let mut locals = states.into_iter().collect::<Vec<_>>();
        locals.sort_by_key(|local| local.raw());
        locals.dedup();
        if !(2..=4).contains(&locals.len()) {
            return None;
        }
        let roots = locals
            .iter()
            .map(|local| transfer.output(*local))
            .collect::<Option<Vec<_>>>()?;
        Some(Self {
            states: locals.iter().copied().map(StateKey::Local).collect(),
            kind: LoopTransitionSetKind::Local { transfer, roots },
        })
    }

    pub(crate) fn from_memory_transition(transition: LoopTransition) -> Self {
        Self {
            states: vec![transition.state.clone()],
            kind: LoopTransitionSetKind::Memory(transition),
        }
    }

    pub(crate) fn analyze_memory_block(
        function: &MirFunction,
        block: BasicBlockId,
        alias: &AliasFacts,
    ) -> Vec<Self> {
        LoopTransition::analyze_block(function, block, alias)
            .into_iter()
            .map(Self::from_memory_transition)
            .collect()
    }

    pub(crate) fn into_memory_transition(self) -> Option<LoopTransition> {
        match self.kind {
            LoopTransitionSetKind::Memory(transition) => Some(transition),
            LoopTransitionSetKind::Local { .. } => None,
        }
    }
}

impl LinearTransition {
    pub(crate) fn analyze(transitions: &LoopTransitionSet) -> Option<Self> {
        let LoopTransitionSetKind::Local { transfer, roots } = &transitions.kind else {
            return None;
        };
        let locals = transitions
            .states
            .iter()
            .map(|state| match state {
                StateKey::Local(local) => Some(*local),
                StateKey::Memory(_) => None,
            })
            .collect::<Option<Vec<_>>>()?;
        let dimension = locals.len();
        let side = dimension.checked_add(1)?;
        let cells = side.checked_mul(side)?;
        let mut matrix = vec![0i32; cells];
        let mut cache = HashMap::<ScalarValueId, Vec<i32>>::new();
        for (row, root) in roots.iter().copied().enumerate() {
            let coefficients = linearize_value(transfer, root, &locals, &mut cache, dimension)?;
            matrix[row * side..(row + 1) * side].copy_from_slice(&coefficients);
        }
        matrix[dimension * side + dimension] = 1;
        Some(Self { dimension, matrix })
    }

    pub(crate) const fn dimension(&self) -> usize {
        self.dimension
    }

    pub(crate) fn table_key(&self) -> Vec<i32> {
        self.matrix.clone()
    }

    /// Returns the state rows of `T^(2^bit)` for every positive i32 bit.
    pub(crate) fn power_table_words(&self) -> Vec<u32> {
        const I32_POSITIVE_BITS: usize = 31;
        let side = self.dimension + 1;
        let mut power = self.matrix.clone();
        let mut words = Vec::with_capacity(I32_POSITIVE_BITS * self.dimension * side);
        for _ in 0..I32_POSITIVE_BITS {
            for row in 0..self.dimension {
                words.extend(
                    power[row * side..(row + 1) * side]
                        .iter()
                        .map(|value| *value as u32),
                );
            }
            power = wrapping_matrix_product(&power, &power, side);
        }
        words
    }
}

fn linearize_value(
    transfer: &ScalarBlockTransfer,
    value: ScalarValueId,
    states: &[LocalId],
    cache: &mut HashMap<ScalarValueId, Vec<i32>>,
    dimension: usize,
) -> Option<Vec<i32>> {
    if let Some(coefficients) = cache.get(&value) {
        return Some(coefficients.clone());
    }
    let mut coefficients = match transfer.value(value) {
        crate::mir::core::scalar_transfer::ScalarValue::Input(local) => {
            let mut coefficients = vec![0; dimension + 1];
            let index = states.iter().position(|state| *state == local)?;
            coefficients[index] = 1;
            coefficients
        }
        crate::mir::core::scalar_transfer::ScalarValue::Const(constant) => {
            let mut coefficients = vec![0; dimension + 1];
            coefficients[dimension] = constant;
            coefficients
        }
        crate::mir::core::scalar_transfer::ScalarValue::Unary { op, arg } => {
            let coefficients = linearize_value(transfer, arg, states, cache, dimension)?;
            match op {
                MirUnaryOp::Pos => coefficients,
                MirUnaryOp::Neg => coefficients.into_iter().map(i32::wrapping_neg).collect(),
                MirUnaryOp::Not => return None,
            }
        }
        crate::mir::core::scalar_transfer::ScalarValue::Binary { op, lhs, rhs } => {
            let lhs = linearize_value(transfer, lhs, states, cache, dimension)?;
            let rhs = linearize_value(transfer, rhs, states, cache, dimension)?;
            match op {
                MirBinaryOp::Add => combine_coefficients(lhs, rhs, i32::wrapping_add),
                MirBinaryOp::Sub => combine_coefficients(lhs, rhs, i32::wrapping_sub),
                MirBinaryOp::Mul => multiply_linear_coefficients(lhs, rhs, dimension)?,
                _ => return None,
            }
        }
        crate::mir::core::scalar_transfer::ScalarValue::MemoryInput
        | crate::mir::core::scalar_transfer::ScalarValue::Select { .. } => return None,
    };
    if coefficients.len() != dimension + 1 {
        return None;
    }
    cache.insert(value, coefficients.clone());
    Some(std::mem::take(&mut coefficients))
}

fn combine_coefficients(lhs: Vec<i32>, rhs: Vec<i32>, combine: fn(i32, i32) -> i32) -> Vec<i32> {
    lhs.into_iter()
        .zip(rhs)
        .map(|(lhs, rhs)| combine(lhs, rhs))
        .collect()
}

fn multiply_linear_coefficients(
    lhs: Vec<i32>,
    rhs: Vec<i32>,
    dimension: usize,
) -> Option<Vec<i32>> {
    let lhs_constant = lhs[..dimension].iter().all(|coefficient| *coefficient == 0);
    let rhs_constant = rhs[..dimension].iter().all(|coefficient| *coefficient == 0);
    match (lhs_constant, rhs_constant) {
        (true, _) => Some(
            rhs.into_iter()
                .map(|coefficient| coefficient.wrapping_mul(lhs[dimension]))
                .collect(),
        ),
        (_, true) => Some(
            lhs.into_iter()
                .map(|coefficient| coefficient.wrapping_mul(rhs[dimension]))
                .collect(),
        ),
        (false, false) => None,
    }
}

fn wrapping_matrix_product(lhs: &[i32], rhs: &[i32], side: usize) -> Vec<i32> {
    let mut product = vec![0i32; side * side];
    for row in 0..side {
        for column in 0..side {
            let mut cell = 0i32;
            for inner in 0..side {
                cell = cell
                    .wrapping_add(lhs[row * side + inner].wrapping_mul(rhs[inner * side + column]));
            }
            product[row * side + column] = cell;
        }
    }
    product
}

#[cfg(test)]
mod linear_transition_tests {
    use super::LinearTransition;

    #[test]
    fn power_table_uses_wrapping_i32_matrix_arithmetic() {
        let transition = LinearTransition {
            dimension: 2,
            matrix: vec![i32::MAX, 0, 1, 0, 1, 0, 0, 0, 1],
        };
        let words = transition.power_table_words();

        assert_eq!(
            &words[..6],
            &[i32::MAX as u32, 0, 1, 0, 1, 0],
            "the first table row group is the original transition"
        );
        assert_eq!(
            &words[6..12],
            &[1, 0, i32::MIN as u32, 0, 1, 0],
            "T^2 must wrap both multiplication and addition in the i32 ring"
        );
    }

    #[test]
    fn bit_scanned_power_table_matches_iterated_transition() {
        let transition = LinearTransition {
            dimension: 2,
            matrix: vec![i32::MAX, -3, 17, 5, i32::MIN, -11, 0, 0, 1],
        };
        for iterations in [0, 1, 2, 3, 7, 31, 64, 127, 257] {
            for initial in [[0, 0], [1, -1], [i32::MIN, i32::MAX]] {
                assert_eq!(
                    apply_power_table(&transition, initial, iterations),
                    iterate_transition(&transition, initial, iterations),
                    "iterations={iterations} initial={initial:?}"
                );
            }
        }
    }

    #[test]
    fn power_table_matches_deterministic_random_counterexamples() {
        let mut bits = 0x7c4a_7f9d_1234_5678_u64;
        let mut next_i32 = || {
            bits ^= bits << 13;
            bits ^= bits >> 7;
            bits ^= bits << 17;
            bits as i32
        };

        for case in 0..256 {
            let transition = LinearTransition {
                dimension: 2,
                matrix: vec![
                    next_i32(),
                    next_i32(),
                    next_i32(),
                    next_i32(),
                    next_i32(),
                    next_i32(),
                    0,
                    0,
                    1,
                ],
            };
            let initial = [next_i32(), next_i32()];
            let iterations = (next_i32() as u32) & 1023;
            assert_eq!(
                apply_power_table(&transition, initial, iterations),
                iterate_transition(&transition, initial, iterations),
                "case={case} iterations={iterations} initial={initial:?}"
            );
        }
    }

    fn apply_power_table(
        transition: &LinearTransition,
        mut state: [i32; 2],
        mut iterations: u32,
    ) -> [i32; 2] {
        let words = transition.power_table_words();
        let row_words = transition.dimension + 1;
        let power_words = transition.dimension * row_words;
        let mut power = 0usize;
        while iterations != 0 {
            if iterations & 1 != 0 {
                let old = state;
                for row in 0..transition.dimension {
                    let mut value = 0i32;
                    for (column, input) in old.into_iter().enumerate() {
                        value = value.wrapping_add(
                            (words[power * power_words + row * row_words + column] as i32)
                                .wrapping_mul(input),
                        );
                    }
                    state[row] = value.wrapping_add(
                        words[power * power_words + row * row_words + transition.dimension] as i32,
                    );
                }
            }
            iterations >>= 1;
            power += 1;
        }
        state
    }

    fn iterate_transition(
        transition: &LinearTransition,
        mut state: [i32; 2],
        iterations: u32,
    ) -> [i32; 2] {
        let row_words = transition.dimension + 1;
        for _ in 0..iterations {
            let old = state;
            for row in 0..transition.dimension {
                let mut value = 0i32;
                for (column, input) in old.into_iter().enumerate() {
                    value = value.wrapping_add(
                        transition.matrix[row * row_words + column].wrapping_mul(input),
                    );
                }
                state[row] =
                    value.wrapping_add(transition.matrix[row * row_words + transition.dimension]);
            }
        }
        state
    }
}

impl LoopTransition {
    pub fn analyze_block(
        function: &MirFunction,
        block: BasicBlockId,
        alias: &AliasFacts,
    ) -> Vec<Self> {
        let Some(block) = function.blocks.get(block) else {
            return Vec::new();
        };
        let mut transitions = Vec::new();
        let mut segment_start = 0;
        for (index, statement) in block.statements.iter().enumerate() {
            let Statement::Assign { place, rvalue } = statement else {
                segment_start = index + 1;
                continue;
            };
            if matches!(place, Place::Local(_)) {
                continue;
            }
            if let Some(transition) = Self::memory_transition(
                function,
                &block.statements[segment_start..index],
                index,
                place,
                rvalue,
                alias,
            ) {
                transitions.push(transition);
            }
            segment_start = index + 1;
        }
        transitions
    }

    pub fn state(&self) -> &StateKey {
        &self.state
    }

    pub fn result(&self) -> LocalId {
        self.result
    }

    pub fn write_place(&self) -> &Place {
        &self.write_place
    }

    pub fn write_statement(&self) -> usize {
        self.write_statement
    }

    pub fn has_isolated_memory_state(
        &self,
        memory: &MemorySsaLite,
        natural_loop: &NaturalLoop,
    ) -> bool {
        let StateKey::Memory(state) = &self.state else {
            return false;
        };
        let mut reads = 0;
        let mut writes = 0;
        for block in &natural_loop.blocks {
            let Some(accesses) = memory.accesses_in_block(*block) else {
                return false;
            };
            for access in accesses {
                match &access.kind {
                    MemoryAccessKind::Use {
                        key: Some(MemoryKey::Local(_)),
                        ..
                    } => {}
                    MemoryAccessKind::Use { key: Some(key), .. } if key == state => reads += 1,
                    MemoryAccessKind::Def {
                        clobber:
                            MemoryClobber::Exact {
                                key: MemoryKey::Local(_),
                                clobbers_unknown: false,
                                ..
                            },
                    } => {}
                    MemoryAccessKind::Def {
                        clobber:
                            MemoryClobber::Exact {
                                key,
                                clobbers_unknown: false,
                                ..
                            },
                    } if key == state => writes += 1,
                    _ => return false,
                }
            }
        }
        reads == 1 && writes == 1
    }

    pub(crate) fn root(&self) -> ScalarValueId {
        self.next
    }

    pub(crate) fn constant(&self, value: ScalarValueId) -> Option<i32> {
        self.transfer.constant(value)
    }

    pub(crate) fn binary(
        &self,
        value: ScalarValueId,
        op: MirBinaryOp,
    ) -> Option<(ScalarValueId, ScalarValueId)> {
        self.transfer.binary(value, op)
    }

    pub(crate) fn is_state_input(&self, value: ScalarValueId) -> bool {
        value == self.state_input
    }

    fn memory_transition(
        function: &MirFunction,
        statements: &[Statement],
        write_statement: usize,
        write_place: &Place,
        rvalue: &Rvalue,
        alias: &AliasFacts,
    ) -> Option<Self> {
        let Rvalue::Use(Operand::Copy(result)) = rvalue else {
            return None;
        };
        let Place::Local(result) = result.as_ref() else {
            return None;
        };
        let state = alias
            .precise_place_key(write_place)
            .or_else(|| alias.exact_place_key(write_place))?;
        let transfer =
            ScalarBlockTransfer::analyze_statements_with_memory_inputs(function, statements)?;
        let next = transfer.output(*result)?;
        let state_input = transfer.memory_inputs().find_map(|operand| {
            let matches_state = copied_place(operand)
                .and_then(|place| {
                    alias
                        .precise_place_key(place)
                        .or_else(|| alias.exact_place_key(place))
                })
                .as_ref()
                == Some(&state);
            matches_state
                .then(|| transfer.memory_input_value(operand))
                .flatten()
        });
        let state_input = state_input?;
        transfer.depends_on(next, state_input).then(|| Self {
            state: StateKey::Memory(state),
            result: *result,
            write_place: write_place.clone(),
            write_statement,
            state_input,
            next,
            transfer,
        })
    }
}

impl LoopMemoryStreamTransition {
    pub(crate) fn block_has_stream_transition(function: &MirFunction, block: BasicBlockId) -> bool {
        let Some(body) = function.blocks.get(block) else {
            return false;
        };
        let assumed_unique = body
            .statements
            .iter()
            .filter_map(|statement| pointer_add_rec(function, statement))
            .map(|(pointer, _, _)| (pointer, 1))
            .collect();
        Self::analyze_block(function, block, &assumed_unique).is_some()
    }

    pub(crate) fn analyze_block(
        function: &MirFunction,
        block: BasicBlockId,
        loop_def_counts: &HashMap<LocalId, usize>,
    ) -> Option<Self> {
        let Some(body) = function.blocks.get(block) else {
            return None;
        };
        let footprint = AffineRegionFootprint::analyze(function, [block])?;

        for (update_statement, statement) in body.statements.iter().enumerate() {
            let Some((pointer, step, element)) = pointer_add_rec(function, statement) else {
                continue;
            };
            if loop_def_counts.get(&pointer).copied() != Some(1) {
                continue;
            }
            let root = Place::Deref(pointer);
            for write in footprint.accesses.iter().filter(|site| {
                site.kind == AffineAccessKind::Write
                    && site.statement < update_statement
                    && is_constant_stream_access(&site.access, &root, element)
            }) {
                let write_offset = write.access.offset().constant_value();
                let Some(read_offset) = write_offset.checked_sub(step) else {
                    continue;
                };
                let matching = |site: &&AffineAccessSite, kind, offset| {
                    site.kind == kind
                        && is_constant_stream_access(&site.access, &root, element)
                        && site.access.offset().constant_value() == offset
                };
                let mut reads = footprint
                    .accesses
                    .iter()
                    .filter(|site| matching(site, AffineAccessKind::Read, read_offset));
                let Some(read) = reads.next() else {
                    continue;
                };
                if reads.next().is_some()
                    || read.statement >= write.statement
                    || footprint
                        .accesses
                        .iter()
                        .filter(|site| matching(site, AffineAccessKind::Write, write_offset))
                        .count()
                        != 1
                {
                    continue;
                }
                let mut exact_copies = 0;
                visit_statement_copy_loads(&body.statements[read.statement], &mut |place, kind| {
                    exact_copies +=
                        usize::from(kind == CopyLoadKind::OperandCopy && place == &read.place);
                    place == &read.place
                });
                let Statement::Assign {
                    rvalue: Rvalue::Use(stored_value),
                    ..
                } = &body.statements[write.statement]
                else {
                    continue;
                };
                if exact_copies != 1 || !plain_scalar_operand(function, stored_value, element) {
                    continue;
                }
                return Some(Self {
                    block,
                    element,
                    read_place: read.place.clone(),
                    read_statement: read.statement,
                    write_place: write.place.clone(),
                    write_statement: write.statement,
                    stored_value: stored_value.clone(),
                });
            }
        }

        None
    }

    pub(crate) fn has_isolated_memory_state(
        &self,
        alias: &AliasFacts,
        memory: &MemorySsaLite,
        natural_loop: &NaturalLoop,
    ) -> bool {
        let Some(target) = alias.exact_place_key(&self.write_place) else {
            return false;
        };
        let excluded = MemoryLocation::Statement {
            block: self.block.raw(),
            index: self.write_statement,
        };
        RegionMemoryEffects::from_memory_ssa(
            memory,
            natural_loop.blocks.iter().copied(),
            Some(excluded),
        )
        .is_some_and(|effects| !effects.may_clobber(alias, &target))
    }
}

fn pointer_add_rec(
    function: &MirFunction,
    statement: &Statement,
) -> Option<(LocalId, i64, ScalarType)> {
    let Statement::Assign {
        place: Place::Local(pointer),
        rvalue: Rvalue::AddressOf(address),
    } = statement
    else {
        return None;
    };
    let MirType::Pointer { pointee } = function.locals.get(*pointer)?.ty else {
        return None;
    };
    let access = AffineMemoryAccess::from_typed_place(function, address)?;
    let offset = access.offset();
    (access.root() == &Place::Deref(*pointer)
        && access.element() == pointee
        && offset.is_constant()
        && !offset.overflowed()
        && offset.constant_value() != 0)
        .then_some((*pointer, offset.constant_value(), pointee))
}

fn is_constant_stream_access(
    access: &AffineMemoryAccess,
    root: &Place,
    element: ScalarType,
) -> bool {
    access.root() == root
        && access.element() == element
        && access.offset().is_constant()
        && !access.offset().overflowed()
}

fn plain_scalar_operand(function: &MirFunction, value: &Operand, element: ScalarType) -> bool {
    match value {
        Operand::Const(ConstValue::I32(_)) => element == ScalarType::I32,
        Operand::Const(ConstValue::F32(_)) => element == ScalarType::F32,
        Operand::Const(ConstValue::F64(_)) => element == ScalarType::F64,
        Operand::Const(ConstValue::Integer { ty, .. }) => element == *ty,
        Operand::Copy(place) => matches!(
            place.as_ref(),
            Place::Local(local) if local_is_plain_scalar(function, *local, element)
        ),
        Operand::Move(_) => false,
    }
}

fn copied_place(operand: &Operand) -> Option<&Place> {
    let Operand::Copy(place) = operand else {
        return None;
    };
    Some(place)
}
