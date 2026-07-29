use std::collections::{BTreeMap, HashSet};

use crate::hir::{ConstValue, ScalarType};
use crate::mir::{
    BasicBlockId, LocalId, MirBinaryOp, MirFunction, Operand, Place, Rvalue, Statement, Terminator,
};

use super::DominatorTree;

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
        if self.constant != 0 || self.overflowed || self.terms.len() != 1 {
            return None;
        }
        self.terms
            .first_key_value()
            .and_then(|(local, coeff)| (*coeff == 1).then_some(*local))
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
/// Same-block definitions must precede the use; a cross-block value must be a
/// unique dominating constant. The result is not a memory-dependence or
/// no-wrap proof.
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
        let expression =
            self.rvalue(definition.rvalue, definition.statement_index, &mut state, 0)?;
        (!expression.overflowed()).then_some(expression)
    }

    fn local(
        &self,
        local: LocalId,
        use_index: usize,
        state: &mut ResolveState<'_>,
        depth: usize,
    ) -> Option<AffineExpr> {
        if state.variables.contains(&local) {
            return Some(AffineExpr::term(local, 1));
        }
        if depth > 16 || !state.visiting.insert(local) {
            return None;
        }
        let result = match unique_local_definition(self.statements, local) {
            Ok(Some(definition)) if definition.statement_index < use_index => self.rvalue(
                definition.rvalue,
                definition.statement_index,
                state,
                depth + 1,
            ),
            Ok(Some(_)) | Err(()) => None,
            Ok(None) => self
                .dominating_const(local, use_index)
                .map(|value| AffineExpr::constant(i64::from(value))),
        };
        state.visiting.remove(&local);
        result
    }

    fn rvalue(
        &self,
        rvalue: &Rvalue,
        use_index: usize,
        state: &mut ResolveState<'_>,
        depth: usize,
    ) -> Option<AffineExpr> {
        match rvalue {
            Rvalue::Use(operand) => self.operand(operand, use_index, state, depth),
            Rvalue::Binary {
                op: MirBinaryOp::Add,
                lhs,
                rhs,
                ty: ScalarType::I32,
            } => Some(
                self.operand(lhs, use_index, state, depth)?
                    .add(self.operand(rhs, use_index, state, depth)?),
            ),
            Rvalue::Binary {
                op: MirBinaryOp::Sub,
                lhs,
                rhs,
                ty: ScalarType::I32,
            } => Some(
                self.operand(lhs, use_index, state, depth)?
                    .sub(self.operand(rhs, use_index, state, depth)?),
            ),
            _ => None,
        }
    }

    fn operand(
        &self,
        operand: &Operand,
        use_index: usize,
        state: &mut ResolveState<'_>,
        depth: usize,
    ) -> Option<AffineExpr> {
        match operand {
            Operand::Const(ConstValue::I32(value)) => Some(AffineExpr::constant(i64::from(*value))),
            Operand::Copy(place) => match place.as_ref() {
                Place::Local(local) => self.local(*local, use_index, state, depth),
                Place::Global(_) | Place::Deref(_) | Place::Index { .. } => None,
            },
            Operand::Const(ConstValue::F32(_)) | Operand::Move(_) => None,
        }
    }

    fn dominating_const(&self, local: LocalId, use_index: usize) -> Option<i32> {
        let mut definition = None;
        for (block_id, block) in self.function.blocks.iter() {
            for (statement_index, statement) in block.statements.iter().enumerate() {
                match statement {
                    Statement::Assign {
                        place: Place::Local(destination),
                        rvalue,
                    } if *destination == local => {
                        let Rvalue::Use(Operand::Const(ConstValue::I32(value))) = rvalue else {
                            return None;
                        };
                        if definition
                            .replace((block_id, statement_index, *value))
                            .is_some()
                        {
                            return None;
                        }
                    }
                    Statement::ZeroInit {
                        place: Place::Local(destination),
                        ..
                    } if *destination == local => return None,
                    Statement::Assign { .. }
                    | Statement::ZeroInit { .. }
                    | Statement::Store { .. } => {}
                }
            }
            if matches!(
                block.terminator,
                Terminator::Call {
                    destination: Some(Place::Local(destination)),
                    ..
                } if destination == local
            ) {
                return None;
            }
        }
        let (definition_block, definition_index, value) = definition?;
        if definition_block == self.block {
            return (definition_index < use_index).then_some(value);
        }
        self.doms
            .dominates(definition_block, self.block)
            .then_some(value)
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
