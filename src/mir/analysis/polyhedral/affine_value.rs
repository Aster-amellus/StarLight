use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;

use crate::hir::types::{ConstValue, ScalarType};
use crate::mir::analysis::DominatorTree;
use crate::mir::{
    BasicBlockId, LocalId, MirBinaryOp, MirFunction, MirType, Operand, Place, Rvalue, Statement,
    Terminator,
};

use super::exact_int::{ExactBudget, ExactInt};
use super::presburger::{LinearExpr, PresburgerError, PresburgerSpace, Variable};

/// Maximum number of scalar definitions followed while resolving one value.
///
/// This is a structural cutoff in addition to [`ExactBudget`]: exact
/// arithmetic bounds coefficient work, while this bound prevents a malformed
/// or adversarial MIR def-use chain from consuming unbounded stack space.
const MAX_AFFINE_RESOLUTION_DEPTH: usize = 128;

/// Hard bound on proof obligations produced by one affine-value query.
///
/// Definition DAGs can duplicate a shared subexpression when followed from
/// both operands. Bounding the accumulated obligations prevents that shape
/// from turning a shallow MIR expression into unbounded analysis storage.
const MAX_AFFINE_NO_WRAP_OBLIGATIONS: usize = 256;

/// Why a MIR value could not be proven to be an affine integer expression.
///
/// Rejection is deliberately precise because SCoP discovery uses these cases
/// to distinguish an unsupported expression from malformed def-use shape. A
/// rejection never means that the source program is invalid; it only means
/// that the polyhedral pipeline must leave this value unchanged.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AffineReject {
    Presburger(PresburgerError),
    InvalidProgramPoint {
        block: BasicBlockId,
        statement_index: usize,
    },
    UnknownLocal {
        local: LocalId,
    },
    NonScalarI32Local {
        local: LocalId,
    },
    FloatingPointConstant,
    MoveOperand,
    UnsupportedPlace,
    UnsupportedUnary,
    UnsupportedBinary {
        op: MirBinaryOp,
    },
    NonIntegerBinary {
        op: MirBinaryOp,
    },
    NonConstantProduct,
    NonIdentityCast {
        from: ScalarType,
        to: ScalarType,
    },
    AddressValue,
    MemoryRead,
    MissingDefinition {
        local: LocalId,
    },
    MultipleDefinitions {
        local: LocalId,
    },
    UnsupportedDefinition {
        local: LocalId,
    },
    DefinitionDoesNotDominate {
        local: LocalId,
        definition_block: BasicBlockId,
        use_block: BasicBlockId,
    },
    DefinitionAfterUse {
        local: LocalId,
        definition_index: usize,
        use_index: usize,
    },
    CyclicDefinition {
        local: LocalId,
    },
    ResolutionDepthExceeded {
        limit: usize,
    },
    NoWrapObligationLimitExceeded {
        requested: usize,
        limit: usize,
    },
}

impl fmt::Display for AffineReject {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Presburger(error) => error.fmt(formatter),
            Self::InvalidProgramPoint {
                block,
                statement_index,
            } => write!(
                formatter,
                "invalid MIR program point {block:?}:{statement_index}"
            ),
            Self::UnknownLocal { local } => write!(formatter, "unknown MIR local {local:?}"),
            Self::NonScalarI32Local { local } => {
                write!(formatter, "MIR local {local:?} is not a scalar i32 value")
            }
            Self::FloatingPointConstant => {
                formatter.write_str("floating-point constants are not affine integers")
            }
            Self::MoveOperand => {
                formatter.write_str("move operands are not followed as affine values")
            }
            Self::UnsupportedPlace => {
                formatter.write_str("only an exact local place can denote an affine scalar")
            }
            Self::UnsupportedUnary => {
                formatter.write_str("unary MIR operations are not in the affine resolver contract")
            }
            Self::UnsupportedBinary { op } => {
                write!(formatter, "MIR binary operation {op:?} is not affine")
            }
            Self::NonIntegerBinary { op } => {
                write!(formatter, "MIR binary operation {op:?} is not typed as i32")
            }
            Self::NonConstantProduct => {
                formatter.write_str("an affine product must have one literal integer operand")
            }
            Self::NonIdentityCast { from, to } => write!(
                formatter,
                "cast from {from:?} to {to:?} is not an identity i32 cast"
            ),
            Self::AddressValue => formatter.write_str("addresses are not affine scalar values"),
            Self::MemoryRead => {
                formatter.write_str("memory loads are not followed by the affine scalar resolver")
            }
            Self::MissingDefinition { local } => {
                write!(
                    formatter,
                    "MIR local {local:?} has no proven affine binding or definition"
                )
            }
            Self::MultipleDefinitions { local } => write!(
                formatter,
                "MIR local {local:?} has multiple exact definitions"
            ),
            Self::UnsupportedDefinition { local } => write!(
                formatter,
                "MIR local {local:?} is defined by an operation without an affine rvalue"
            ),
            Self::DefinitionDoesNotDominate {
                local,
                definition_block,
                use_block,
            } => write!(
                formatter,
                "definition of {local:?} in {definition_block:?} does not dominate use in {use_block:?}"
            ),
            Self::DefinitionAfterUse {
                local,
                definition_index,
                use_index,
            } => write!(
                formatter,
                "definition of {local:?} at statement {definition_index} does not precede use at statement {use_index}"
            ),
            Self::CyclicDefinition { local } => {
                write!(formatter, "cyclic affine definition reaches {local:?}")
            }
            Self::ResolutionDepthExceeded { limit } => write!(
                formatter,
                "affine definition chain exceeds the depth limit of {limit}"
            ),
            Self::NoWrapObligationLimitExceeded { requested, limit } => write!(
                formatter,
                "affine value requires {requested} no-wrap obligations, exceeding the limit of {limit}"
            ),
        }
    }
}

impl Error for AffineReject {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Presburger(error) => Some(error),
            Self::InvalidProgramPoint { .. }
            | Self::UnknownLocal { .. }
            | Self::NonScalarI32Local { .. }
            | Self::FloatingPointConstant
            | Self::MoveOperand
            | Self::UnsupportedPlace
            | Self::UnsupportedUnary
            | Self::UnsupportedBinary { .. }
            | Self::NonIntegerBinary { .. }
            | Self::NonConstantProduct
            | Self::NonIdentityCast { .. }
            | Self::AddressValue
            | Self::MemoryRead
            | Self::MissingDefinition { .. }
            | Self::MultipleDefinitions { .. }
            | Self::UnsupportedDefinition { .. }
            | Self::DefinitionDoesNotDominate { .. }
            | Self::DefinitionAfterUse { .. }
            | Self::CyclicDefinition { .. }
            | Self::ResolutionDepthExceeded { .. }
            | Self::NoWrapObligationLimitExceeded { .. } => None,
        }
    }
}

impl From<PresburgerError> for AffineReject {
    fn from(error: PresburgerError) -> Self {
        Self::Presburger(error)
    }
}

/// Statement boundary at which an affine MIR operation is evaluated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ProgramPoint {
    block: BasicBlockId,
    statement_index: usize,
}

impl ProgramPoint {
    pub const fn new(block: BasicBlockId, statement_index: usize) -> Self {
        Self {
            block,
            statement_index,
        }
    }

    pub const fn block(self) -> BasicBlockId {
        self.block
    }

    pub const fn statement_index(self) -> usize {
        self.statement_index
    }
}

/// Exact i32 operation whose mathematical result must fit in signed 32 bits.
///
/// The resolver records an obligation instead of assuming MIR arithmetic is
/// unbounded. A later SCoP legality phase proves these obligations over the
/// statement domain before it may use the mathematical affine expression.
#[derive(Debug, PartialEq, Eq)]
pub enum NoWrapOperation {
    Add,
    Sub,
    MulByConstant { factor: ExactInt },
}

/// One deferred proof that an intermediate MIR i32 result does not overflow.
#[derive(Debug, PartialEq, Eq)]
pub struct NoWrapObligation {
    point: ProgramPoint,
    operation: NoWrapOperation,
    result: LinearExpr,
}

impl NoWrapObligation {
    pub const fn point(&self) -> ProgramPoint {
        self.point
    }

    pub const fn operation(&self) -> &NoWrapOperation {
        &self.operation
    }

    pub const fn result(&self) -> &LinearExpr {
        &self.result
    }
}

/// Exact affine value together with all transitive i32 no-wrap obligations.
///
/// This type intentionally does not implement `Clone`: copying an exact
/// expression must consume an [`ExactBudget`] through `LinearExpr` APIs.
#[derive(Debug, PartialEq, Eq)]
pub struct AffineCandidate {
    expression: LinearExpr,
    no_wrap_obligations: Vec<NoWrapObligation>,
}

impl AffineCandidate {
    fn from_expression(expression: LinearExpr) -> Self {
        Self {
            expression,
            no_wrap_obligations: Vec::new(),
        }
    }

    pub const fn expression(&self) -> &LinearExpr {
        &self.expression
    }

    pub fn no_wrap_obligations(&self) -> &[NoWrapObligation] {
        &self.no_wrap_obligations
    }

    pub fn into_parts(self) -> (LinearExpr, Vec<NoWrapObligation>) {
        (self.expression, self.no_wrap_obligations)
    }

    /// Scales an affine i32 value while retaining a proof obligation for the
    /// word-sized multiply used by RV64 address lowering.
    pub(crate) fn scale_with_i32_obligation(
        self,
        factor: ExactInt,
        point: ProgramPoint,
        budget: &mut ExactBudget,
    ) -> Result<Self, AffineReject> {
        let result = self.expression.scale(&factor, budget)?;
        self.with_unary_operation(
            result,
            point,
            NoWrapOperation::MulByConstant { factor },
            budget,
        )
    }

    fn with_unary_operation(
        mut self,
        result: LinearExpr,
        point: ProgramPoint,
        operation: NoWrapOperation,
        budget: &mut ExactBudget,
    ) -> Result<Self, AffineReject> {
        let requested = self.no_wrap_obligations.len().saturating_add(1);
        require_obligation_capacity(requested)?;
        let obligation_result = result.lift_locals(result.space(), budget)?;
        self.no_wrap_obligations.push(NoWrapObligation {
            point,
            operation,
            result: obligation_result,
        });
        self.expression = result;
        Ok(self)
    }

    fn with_binary_operation(
        mut lhs: Self,
        mut rhs: Self,
        result: LinearExpr,
        point: ProgramPoint,
        operation: NoWrapOperation,
        budget: &mut ExactBudget,
    ) -> Result<Self, AffineReject> {
        let requested = lhs
            .no_wrap_obligations
            .len()
            .saturating_add(rhs.no_wrap_obligations.len())
            .saturating_add(1);
        require_obligation_capacity(requested)?;
        let obligation_result = result.lift_locals(result.space(), budget)?;

        // Preserve a deterministic post-order: lhs dependencies, rhs
        // dependencies, then the operation that consumes both values.
        lhs.no_wrap_obligations.append(&mut rhs.no_wrap_obligations);
        lhs.no_wrap_obligations.push(NoWrapObligation {
            point,
            operation,
            result: obligation_result,
        });
        lhs.expression = result;
        Ok(lhs)
    }
}

fn require_obligation_capacity(requested: usize) -> Result<(), AffineReject> {
    if requested <= MAX_AFFINE_NO_WRAP_OBLIGATIONS {
        Ok(())
    } else {
        Err(AffineReject::NoWrapObligationLimitExceeded {
            requested,
            limit: MAX_AFFINE_NO_WRAP_OBLIGATIONS,
        })
    }
}

#[derive(Debug, Clone, Copy)]
enum DefinitionValue<'a> {
    Rvalue(&'a Rvalue),
    Unsupported,
}

#[derive(Debug, Clone, Copy)]
struct DefinitionSite<'a> {
    point: ProgramPoint,
    value: DefinitionValue<'a>,
}

#[derive(Debug, Clone, Copy)]
enum DefinitionState<'a> {
    Unique(DefinitionSite<'a>),
    Multiple,
}

/// Resolves order-sensitive MIR scalar values into exact affine expressions.
///
/// `bindings` is the only way an otherwise mutable MIR local may become a
/// Presburger dimension. Callers must populate it from separately proven loop
/// iterators and invariant parameters. Every other local is followed only when
/// it has one exact function-wide definition and that definition dominates the
/// queried program point.
pub struct AffineValueResolver<'a> {
    function: &'a MirFunction,
    dominators: &'a DominatorTree,
    space: PresburgerSpace,
    bindings: BTreeMap<LocalId, Variable>,
    definitions: BTreeMap<LocalId, DefinitionState<'a>>,
}

impl<'a> AffineValueResolver<'a> {
    pub fn new(
        function: &'a MirFunction,
        dominators: &'a DominatorTree,
        space: PresburgerSpace,
        bindings: BTreeMap<LocalId, Variable>,
    ) -> Result<Self, AffineReject> {
        for (local, variable) in &bindings {
            require_scalar_i32_local(function, *local)?;
            space.validate(*variable)?;
        }

        Ok(Self {
            function,
            dominators,
            space,
            bindings,
            definitions: collect_exact_definitions(function),
        })
    }

    /// Resolves an operand at a statement boundary.
    ///
    /// `statement_index == block.statements.len()` denotes the terminator
    /// boundary. Larger indices are rejected rather than silently clamped.
    pub fn resolve_operand_at(
        &self,
        operand: &Operand,
        block: BasicBlockId,
        statement_index: usize,
        budget: &mut ExactBudget,
    ) -> Result<AffineCandidate, AffineReject> {
        let point = self.validate_point(block, statement_index)?;
        let mut active = BTreeSet::new();
        self.resolve_operand(operand, point, budget, &mut active, 0)
    }

    /// Resolves one local at a statement boundary.
    pub fn resolve_local_at(
        &self,
        local: LocalId,
        block: BasicBlockId,
        statement_index: usize,
        budget: &mut ExactBudget,
    ) -> Result<AffineCandidate, AffineReject> {
        let point = self.validate_point(block, statement_index)?;
        let mut active = BTreeSet::new();
        self.resolve_local(local, point, budget, &mut active, 0)
    }

    /// Resolves an rvalue whose operands are read at a statement boundary.
    pub fn resolve_rvalue_at(
        &self,
        rvalue: &Rvalue,
        block: BasicBlockId,
        statement_index: usize,
        budget: &mut ExactBudget,
    ) -> Result<AffineCandidate, AffineReject> {
        let point = self.validate_point(block, statement_index)?;
        let mut active = BTreeSet::new();
        self.resolve_rvalue(rvalue, point, budget, &mut active, 0)
    }

    fn validate_point(
        &self,
        block: BasicBlockId,
        statement_index: usize,
    ) -> Result<ProgramPoint, AffineReject> {
        let Some(body) = self.function.blocks.get(block) else {
            return Err(AffineReject::InvalidProgramPoint {
                block,
                statement_index,
            });
        };
        if statement_index > body.statements.len() {
            return Err(AffineReject::InvalidProgramPoint {
                block,
                statement_index,
            });
        }
        Ok(ProgramPoint {
            block,
            statement_index,
        })
    }

    fn resolve_operand(
        &self,
        operand: &Operand,
        point: ProgramPoint,
        budget: &mut ExactBudget,
        active: &mut BTreeSet<LocalId>,
        depth: usize,
    ) -> Result<AffineCandidate, AffineReject> {
        match operand {
            Operand::Const(ConstValue::I32(value)) => Ok(AffineCandidate::from_expression(
                LinearExpr::from_constant(self.space, ExactInt::from_i128(i128::from(*value))),
            )),
            Operand::Const(ConstValue::F32(_)) => Err(AffineReject::FloatingPointConstant),
            Operand::Copy(place) => match place.as_ref() {
                Place::Local(local) => self.resolve_local(*local, point, budget, active, depth),
                Place::Global(_) | Place::Deref(_) | Place::Index { .. } => {
                    Err(AffineReject::UnsupportedPlace)
                }
            },
            Operand::Move(_) => Err(AffineReject::MoveOperand),
        }
    }

    fn resolve_local(
        &self,
        local: LocalId,
        point: ProgramPoint,
        budget: &mut ExactBudget,
        active: &mut BTreeSet<LocalId>,
        depth: usize,
    ) -> Result<AffineCandidate, AffineReject> {
        require_scalar_i32_local(self.function, local)?;

        if let Some(variable) = self.bindings.get(&local) {
            return Ok(AffineCandidate::from_expression(LinearExpr::from_variable(
                self.space, *variable, budget,
            )?));
        }
        if depth >= MAX_AFFINE_RESOLUTION_DEPTH {
            return Err(AffineReject::ResolutionDepthExceeded {
                limit: MAX_AFFINE_RESOLUTION_DEPTH,
            });
        }
        // Check the active chain before ordering. A self-referential assignment
        // is both a same-statement use and a cycle; reporting the cycle makes
        // the violated def-use invariant explicit.
        if !active.insert(local) {
            return Err(AffineReject::CyclicDefinition { local });
        }

        let result = self.resolve_unique_definition(local, point, budget, active, depth);
        active.remove(&local);
        result
    }

    fn resolve_unique_definition(
        &self,
        local: LocalId,
        point: ProgramPoint,
        budget: &mut ExactBudget,
        active: &mut BTreeSet<LocalId>,
        depth: usize,
    ) -> Result<AffineCandidate, AffineReject> {
        let Some(state) = self.definitions.get(&local) else {
            return Err(AffineReject::MissingDefinition { local });
        };
        let site = match state {
            DefinitionState::Unique(site) => *site,
            DefinitionState::Multiple => {
                return Err(AffineReject::MultipleDefinitions { local });
            }
        };

        if site.point.block == point.block {
            if site.point.statement_index >= point.statement_index {
                return Err(AffineReject::DefinitionAfterUse {
                    local,
                    definition_index: site.point.statement_index,
                    use_index: point.statement_index,
                });
            }
        } else if !self.dominators.dominates(site.point.block, point.block) {
            return Err(AffineReject::DefinitionDoesNotDominate {
                local,
                definition_block: site.point.block,
                use_block: point.block,
            });
        }

        match site.value {
            DefinitionValue::Rvalue(rvalue) => {
                self.resolve_rvalue(rvalue, site.point, budget, active, depth + 1)
            }
            DefinitionValue::Unsupported => Err(AffineReject::UnsupportedDefinition { local }),
        }
    }

    fn resolve_rvalue(
        &self,
        rvalue: &Rvalue,
        point: ProgramPoint,
        budget: &mut ExactBudget,
        active: &mut BTreeSet<LocalId>,
        depth: usize,
    ) -> Result<AffineCandidate, AffineReject> {
        match rvalue {
            Rvalue::Use(operand) => self.resolve_operand(operand, point, budget, active, depth),
            Rvalue::Binary { op, lhs, rhs, ty } => {
                if *ty != ScalarType::I32 {
                    return Err(AffineReject::NonIntegerBinary { op: *op });
                }
                match op {
                    MirBinaryOp::Add => {
                        let lhs = self.resolve_operand(lhs, point, budget, active, depth)?;
                        let rhs = self.resolve_operand(rhs, point, budget, active, depth)?;
                        let result = lhs.expression.add(&rhs.expression, budget)?;
                        AffineCandidate::with_binary_operation(
                            lhs,
                            rhs,
                            result,
                            point,
                            NoWrapOperation::Add,
                            budget,
                        )
                    }
                    MirBinaryOp::Sub => {
                        let lhs = self.resolve_operand(lhs, point, budget, active, depth)?;
                        let rhs = self.resolve_operand(rhs, point, budget, active, depth)?;
                        let result = lhs.expression.sub(&rhs.expression, budget)?;
                        AffineCandidate::with_binary_operation(
                            lhs,
                            rhs,
                            result,
                            point,
                            NoWrapOperation::Sub,
                            budget,
                        )
                    }
                    MirBinaryOp::Mul => {
                        if let Some(factor) = literal_i32(lhs) {
                            let candidate =
                                self.resolve_operand(rhs, point, budget, active, depth)?;
                            let result = candidate.expression.scale(&factor, budget)?;
                            return candidate.with_unary_operation(
                                result,
                                point,
                                NoWrapOperation::MulByConstant { factor },
                                budget,
                            );
                        }
                        if let Some(factor) = literal_i32(rhs) {
                            let candidate =
                                self.resolve_operand(lhs, point, budget, active, depth)?;
                            let result = candidate.expression.scale(&factor, budget)?;
                            return candidate.with_unary_operation(
                                result,
                                point,
                                NoWrapOperation::MulByConstant { factor },
                                budget,
                            );
                        }
                        Err(AffineReject::NonConstantProduct)
                    }
                    MirBinaryOp::Or
                    | MirBinaryOp::And
                    | MirBinaryOp::Eq
                    | MirBinaryOp::Ne
                    | MirBinaryOp::Lt
                    | MirBinaryOp::Le
                    | MirBinaryOp::Gt
                    | MirBinaryOp::Ge
                    | MirBinaryOp::Div
                    | MirBinaryOp::Rem
                    | MirBinaryOp::BitAnd
                    | MirBinaryOp::BitOr
                    | MirBinaryOp::BitXor
                    | MirBinaryOp::Shl
                    | MirBinaryOp::Shr => Err(AffineReject::UnsupportedBinary { op: *op }),
                }
            }
            Rvalue::Cast { arg, from, to }
                if *from == ScalarType::I32 && *to == ScalarType::I32 =>
            {
                self.resolve_operand(arg, point, budget, active, depth)
            }
            Rvalue::Cast { from, to, .. } => Err(AffineReject::NonIdentityCast {
                from: *from,
                to: *to,
            }),
            Rvalue::Unary { .. } => Err(AffineReject::UnsupportedUnary),
            Rvalue::AddressOf(_) => Err(AffineReject::AddressValue),
            Rvalue::Load(_) => Err(AffineReject::MemoryRead),
        }
    }
}

fn require_scalar_i32_local(function: &MirFunction, local: LocalId) -> Result<(), AffineReject> {
    let Some(declaration) = function.locals.get(local) else {
        return Err(AffineReject::UnknownLocal { local });
    };
    if declaration.ty != MirType::I32 || declaration.object.is_some() {
        return Err(AffineReject::NonScalarI32Local { local });
    }
    Ok(())
}

fn literal_i32(operand: &Operand) -> Option<ExactInt> {
    match operand {
        Operand::Const(ConstValue::I32(value)) => Some(ExactInt::from_i128(i128::from(*value))),
        Operand::Const(ConstValue::F32(_)) | Operand::Copy(_) | Operand::Move(_) => None,
    }
}

fn collect_exact_definitions<'a>(
    function: &'a MirFunction,
) -> BTreeMap<LocalId, DefinitionState<'a>> {
    let mut definitions = BTreeMap::new();
    for (block_id, block) in function.blocks.iter() {
        for (statement_index, statement) in block.statements.iter().enumerate() {
            match statement {
                Statement::Assign {
                    place: Place::Local(local),
                    rvalue,
                } => record_definition(
                    &mut definitions,
                    *local,
                    DefinitionSite {
                        point: ProgramPoint {
                            block: block_id,
                            statement_index,
                        },
                        value: DefinitionValue::Rvalue(rvalue),
                    },
                ),
                Statement::ZeroInit {
                    place: Place::Local(local),
                    ..
                } => record_definition(
                    &mut definitions,
                    *local,
                    DefinitionSite {
                        point: ProgramPoint {
                            block: block_id,
                            statement_index,
                        },
                        value: DefinitionValue::Unsupported,
                    },
                ),
                Statement::Assign { .. } | Statement::Store { .. } | Statement::ZeroInit { .. } => {
                }
            }
        }
        if let Terminator::Call {
            destination: Some(Place::Local(local)),
            ..
        } = &block.terminator
        {
            record_definition(
                &mut definitions,
                *local,
                DefinitionSite {
                    point: ProgramPoint {
                        block: block_id,
                        statement_index: block.statements.len(),
                    },
                    value: DefinitionValue::Unsupported,
                },
            );
        }
    }
    definitions
}

fn record_definition<'a>(
    definitions: &mut BTreeMap<LocalId, DefinitionState<'a>>,
    local: LocalId,
    site: DefinitionSite<'a>,
) {
    match definitions.entry(local) {
        std::collections::btree_map::Entry::Vacant(entry) => {
            entry.insert(DefinitionState::Unique(site));
        }
        std::collections::btree_map::Entry::Occupied(mut entry) => {
            entry.insert(DefinitionState::Multiple);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use crate::collection::Arena;
    use crate::hir::symbol::{FunctionSig, SymbolId};
    use crate::hir::types::{ConstValue, HirType, ScalarType};
    use crate::mir::analysis::{Cfg, DominatorTree};
    use crate::mir::{
        BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirType,
        Operand, Place, Rvalue, Statement, Terminator,
    };

    use super::{
        AffineReject, AffineValueResolver, ExactBudget, ExactInt, MAX_AFFINE_NO_WRAP_OBLIGATIONS,
        NoWrapOperation,
    };
    use crate::mir::analysis::polyhedral::presburger::{PresburgerSpace, SpaceId, Variable};

    const TEST_BUDGET: u64 = 100_000;

    #[test]
    fn resolves_ordered_affine_chain() -> Result<(), AffineReject> {
        let mut locals = Arena::new();
        let iterator = push_i32_local(&mut locals, "i");
        let parameter = push_i32_local(&mut locals, "n");
        let doubled = push_i32_local(&mut locals, "doubled");
        let sum = push_i32_local(&mut locals, "sum");
        let result = push_i32_local(&mut locals, "result");
        let mut blocks = Arena::new();
        let entry = blocks.push(BasicBlock {
            statements: vec![
                assign(
                    doubled,
                    Rvalue::Binary {
                        op: MirBinaryOp::Mul,
                        lhs: copy(iterator),
                        rhs: int(2),
                        ty: ScalarType::I32,
                    },
                ),
                assign(
                    sum,
                    Rvalue::Binary {
                        op: MirBinaryOp::Add,
                        lhs: copy(doubled),
                        rhs: copy(parameter),
                        ty: ScalarType::I32,
                    },
                ),
                assign(
                    result,
                    Rvalue::Binary {
                        op: MirBinaryOp::Add,
                        lhs: copy(sum),
                        rhs: int(1),
                        ty: ScalarType::I32,
                    },
                ),
            ],
            terminator: Terminator::Return(None),
        });
        let function = function(locals, blocks, entry);
        let cfg = Cfg::new(&function);
        let dominators = DominatorTree::new(&function, &cfg);
        let space = PresburgerSpace::set(SpaceId::new(1), 1, 1, 0)?;
        let bindings = BTreeMap::from([
            (iterator, Variable::Domain(0)),
            (parameter, Variable::Symbol(0)),
        ]);
        let resolver = AffineValueResolver::new(&function, &dominators, space, bindings)?;
        let mut budget = ExactBudget::new(TEST_BUDGET);

        let candidate = resolver.resolve_local_at(result, entry, 3, &mut budget)?;
        let expression = candidate.expression();

        assert_eq!(
            expression.coefficient(Variable::Domain(0)),
            Some(&ExactInt::from_i128(2))
        );
        assert_eq!(
            expression.coefficient(Variable::Symbol(0)),
            Some(&ExactInt::ONE)
        );
        assert_eq!(expression.constant_term(), &ExactInt::ONE);
        let obligations = candidate.no_wrap_obligations();
        assert_eq!(obligations.len(), 3);
        assert_eq!(obligations[0].point().block(), entry);
        assert_eq!(obligations[0].point().statement_index(), 0);
        assert_eq!(
            obligations[0].operation(),
            &NoWrapOperation::MulByConstant {
                factor: ExactInt::from_i128(2),
            }
        );
        assert_eq!(obligations[0].result().constant_term(), &ExactInt::ZERO);
        assert_eq!(
            obligations[0].result().coefficient(Variable::Domain(0)),
            Some(&ExactInt::from_i128(2))
        );
        assert_eq!(obligations[1].point().statement_index(), 1);
        assert_eq!(obligations[1].operation(), &NoWrapOperation::Add);
        assert_eq!(obligations[2].point().statement_index(), 2);
        assert_eq!(obligations[2].operation(), &NoWrapOperation::Add);
        assert_eq!(obligations[2].result(), expression);
        assert!(budget.spent() > 0);
        Ok(())
    }

    #[test]
    fn retains_intermediate_obligation_after_affine_cancellation() -> Result<(), AffineReject> {
        let mut locals = Arena::new();
        let iterator = push_i32_local(&mut locals, "i");
        let offset = push_i32_local(&mut locals, "offset");
        let restored = push_i32_local(&mut locals, "restored");
        let mut blocks = Arena::new();
        let entry = blocks.push(BasicBlock {
            statements: vec![
                assign(
                    offset,
                    Rvalue::Binary {
                        op: MirBinaryOp::Add,
                        lhs: copy(iterator),
                        rhs: int(i32::MAX),
                        ty: ScalarType::I32,
                    },
                ),
                assign(
                    restored,
                    Rvalue::Binary {
                        op: MirBinaryOp::Sub,
                        lhs: copy(offset),
                        rhs: int(i32::MAX),
                        ty: ScalarType::I32,
                    },
                ),
            ],
            terminator: Terminator::Return(None),
        });
        let function = function(locals, blocks, entry);
        let cfg = Cfg::new(&function);
        let dominators = DominatorTree::new(&function, &cfg);
        let space = PresburgerSpace::set(SpaceId::new(8), 1, 0, 0)?;
        let bindings = BTreeMap::from([(iterator, Variable::Domain(0))]);
        let resolver = AffineValueResolver::new(&function, &dominators, space, bindings)?;
        let mut budget = ExactBudget::new(TEST_BUDGET);

        let candidate = resolver.resolve_local_at(restored, entry, 2, &mut budget)?;

        assert_eq!(candidate.no_wrap_obligations().len(), 2);
        let intermediate = candidate.no_wrap_obligations()[0].result();
        assert_eq!(
            intermediate.coefficient(Variable::Domain(0)),
            Some(&ExactInt::ONE)
        );
        assert_eq!(
            intermediate.constant_term(),
            &ExactInt::from_i128(i128::from(i32::MAX))
        );
        assert_eq!(
            candidate.expression().coefficient(Variable::Domain(0)),
            Some(&ExactInt::ONE)
        );
        assert_eq!(candidate.expression().constant_term(), &ExactInt::ZERO);
        Ok(())
    }

    #[test]
    fn bare_binding_has_no_no_wrap_obligation() -> Result<(), AffineReject> {
        let mut locals = Arena::new();
        let iterator = push_i32_local(&mut locals, "i");
        let mut blocks = Arena::new();
        let entry = blocks.push(BasicBlock {
            statements: Vec::new(),
            terminator: Terminator::Return(None),
        });
        let function = function(locals, blocks, entry);
        let cfg = Cfg::new(&function);
        let dominators = DominatorTree::new(&function, &cfg);
        let space = PresburgerSpace::set(SpaceId::new(9), 1, 0, 0)?;
        let bindings = BTreeMap::from([(iterator, Variable::Domain(0))]);
        let resolver = AffineValueResolver::new(&function, &dominators, space, bindings)?;
        let mut budget = ExactBudget::new(TEST_BUDGET);

        let candidate = resolver.resolve_local_at(iterator, entry, 0, &mut budget)?;

        assert!(candidate.no_wrap_obligations().is_empty());
        Ok(())
    }

    #[test]
    fn rejects_excessive_no_wrap_obligations() -> Result<(), AffineReject> {
        let mut locals = Arena::new();
        let iterator = push_i32_local(&mut locals, "i");
        let mut statements = Vec::new();
        let mut previous = iterator;
        for index in 0..9 {
            let next = push_i32_local(&mut locals, &format!("sum_{index}"));
            statements.push(assign(
                next,
                Rvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs: copy(previous),
                    rhs: copy(previous),
                    ty: ScalarType::I32,
                },
            ));
            previous = next;
        }
        let statement_count = statements.len();
        let mut blocks = Arena::new();
        let entry = blocks.push(BasicBlock {
            statements,
            terminator: Terminator::Return(None),
        });
        let function = function(locals, blocks, entry);
        let cfg = Cfg::new(&function);
        let dominators = DominatorTree::new(&function, &cfg);
        let space = PresburgerSpace::set(SpaceId::new(10), 1, 0, 0)?;
        let bindings = BTreeMap::from([(iterator, Variable::Domain(0))]);
        let resolver = AffineValueResolver::new(&function, &dominators, space, bindings)?;
        let mut budget = ExactBudget::new(10_000_000);

        assert!(matches!(
            resolver.resolve_local_at(previous, entry, statement_count, &mut budget),
            Err(AffineReject::NoWrapObligationLimitExceeded {
                requested: 511,
                limit: MAX_AFFINE_NO_WRAP_OBLIGATIONS,
            })
        ));
        Ok(())
    }

    #[test]
    fn charges_budget_before_cloning_obligation_result() -> Result<(), AffineReject> {
        let mut locals = Arena::new();
        let iterator = push_i32_local(&mut locals, "i");
        let mut blocks = Arena::new();
        let entry = blocks.push(BasicBlock {
            statements: Vec::new(),
            terminator: Terminator::Return(None),
        });
        let function = function(locals, blocks, entry);
        let cfg = Cfg::new(&function);
        let dominators = DominatorTree::new(&function, &cfg);
        let space = PresburgerSpace::set(SpaceId::new(11), 1, 0, 0)?;
        let bindings = BTreeMap::from([(iterator, Variable::Domain(0))]);
        let resolver = AffineValueResolver::new(&function, &dominators, space, bindings)?;
        let mut budget = ExactBudget::new(3);
        let addition = Rvalue::Binary {
            op: MirBinaryOp::Add,
            lhs: copy(iterator),
            rhs: int(1),
            ty: ScalarType::I32,
        };

        assert!(matches!(
            resolver.resolve_rvalue_at(&addition, entry, 0, &mut budget),
            Err(AffineReject::Presburger(
                crate::mir::analysis::polyhedral::presburger::PresburgerError::Exact(
                    crate::mir::analysis::polyhedral::exact_int::ExactError::BudgetExceeded {
                        remaining: 0,
                        ..
                    }
                )
            ))
        ));
        Ok(())
    }

    #[test]
    fn rejects_variable_product_and_memory_load() -> Result<(), AffineReject> {
        let mut locals = Arena::new();
        let iterator = push_i32_local(&mut locals, "i");
        let parameter = push_i32_local(&mut locals, "n");
        let mut blocks = Arena::new();
        let entry = blocks.push(BasicBlock {
            statements: Vec::new(),
            terminator: Terminator::Return(None),
        });
        let function = function(locals, blocks, entry);
        let cfg = Cfg::new(&function);
        let dominators = DominatorTree::new(&function, &cfg);
        let space = PresburgerSpace::set(SpaceId::new(2), 1, 1, 0)?;
        let bindings = BTreeMap::from([
            (iterator, Variable::Domain(0)),
            (parameter, Variable::Symbol(0)),
        ]);
        let resolver = AffineValueResolver::new(&function, &dominators, space, bindings)?;
        let mut budget = ExactBudget::new(TEST_BUDGET);
        let product = Rvalue::Binary {
            op: MirBinaryOp::Mul,
            lhs: copy(iterator),
            rhs: copy(parameter),
            ty: ScalarType::I32,
        };

        let iterator_candidate =
            resolver.resolve_operand_at(&copy(iterator), entry, 0, &mut budget)?;
        assert_eq!(
            iterator_candidate
                .expression()
                .coefficient(Variable::Domain(0)),
            Some(&ExactInt::ONE)
        );
        assert!(iterator_candidate.no_wrap_obligations().is_empty());
        assert!(matches!(
            resolver.resolve_rvalue_at(&product, entry, 0, &mut budget),
            Err(AffineReject::NonConstantProduct)
        ));
        assert!(matches!(
            resolver.resolve_rvalue_at(
                &Rvalue::Load(Place::Local(iterator)),
                entry,
                0,
                &mut budget
            ),
            Err(AffineReject::MemoryRead)
        ));
        Ok(())
    }

    #[test]
    fn rejects_multiple_exact_definitions() -> Result<(), AffineReject> {
        let mut locals = Arena::new();
        let value = push_i32_local(&mut locals, "value");
        let mut blocks = Arena::new();
        let entry = blocks.push(BasicBlock {
            statements: vec![
                assign(value, Rvalue::Use(int(1))),
                assign(value, Rvalue::Use(int(2))),
            ],
            terminator: Terminator::Return(None),
        });
        let function = function(locals, blocks, entry);
        let cfg = Cfg::new(&function);
        let dominators = DominatorTree::new(&function, &cfg);
        let space = PresburgerSpace::set(SpaceId::new(3), 0, 0, 0)?;
        let resolver = AffineValueResolver::new(&function, &dominators, space, BTreeMap::new())?;
        let mut budget = ExactBudget::new(TEST_BUDGET);

        assert!(matches!(
            resolver.resolve_local_at(value, entry, 2, &mut budget),
            Err(AffineReject::MultipleDefinitions { local }) if local == value
        ));
        Ok(())
    }

    #[test]
    fn rejects_non_dominating_definition() -> Result<(), AffineReject> {
        let mut locals = Arena::new();
        let value = push_i32_local(&mut locals, "value");
        let mut blocks = Arena::new();
        let entry = blocks.push(BasicBlock {
            statements: Vec::new(),
            terminator: Terminator::SwitchBool {
                discr: int(1),
                false_target: BasicBlockId::from_raw(1),
                true_target: BasicBlockId::from_raw(2),
            },
        });
        let defining = blocks.push(BasicBlock {
            statements: vec![assign(value, Rvalue::Use(int(7)))],
            terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
        });
        let using = blocks.push(BasicBlock {
            statements: Vec::new(),
            terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
        });
        blocks.push(BasicBlock {
            statements: Vec::new(),
            terminator: Terminator::Return(None),
        });
        let function = function(locals, blocks, entry);
        let cfg = Cfg::new(&function);
        let dominators = DominatorTree::new(&function, &cfg);
        let space = PresburgerSpace::set(SpaceId::new(4), 0, 0, 0)?;
        let resolver = AffineValueResolver::new(&function, &dominators, space, BTreeMap::new())?;
        let mut budget = ExactBudget::new(TEST_BUDGET);

        assert!(matches!(
            resolver.resolve_local_at(value, using, 0, &mut budget),
            Err(AffineReject::DefinitionDoesNotDominate {
                local,
                definition_block,
                use_block,
            }) if local == value && definition_block == defining && use_block == using
        ));
        Ok(())
    }

    #[test]
    fn rejects_use_before_definition() -> Result<(), AffineReject> {
        let mut locals = Arena::new();
        let value = push_i32_local(&mut locals, "value");
        let sink = push_i32_local(&mut locals, "sink");
        let mut blocks = Arena::new();
        let entry = blocks.push(BasicBlock {
            statements: vec![
                assign(sink, Rvalue::Use(copy(value))),
                assign(value, Rvalue::Use(int(9))),
            ],
            terminator: Terminator::Return(None),
        });
        let function = function(locals, blocks, entry);
        let cfg = Cfg::new(&function);
        let dominators = DominatorTree::new(&function, &cfg);
        let space = PresburgerSpace::set(SpaceId::new(5), 0, 0, 0)?;
        let resolver = AffineValueResolver::new(&function, &dominators, space, BTreeMap::new())?;
        let mut budget = ExactBudget::new(TEST_BUDGET);

        assert!(matches!(
            resolver.resolve_local_at(sink, entry, 2, &mut budget),
            Err(AffineReject::DefinitionAfterUse {
                local,
                definition_index: 1,
                use_index: 0,
            }) if local == value
        ));
        Ok(())
    }

    #[test]
    fn rejects_cyclic_definition() -> Result<(), AffineReject> {
        let mut locals = Arena::new();
        let value = push_i32_local(&mut locals, "value");
        let mut blocks = Arena::new();
        let entry = blocks.push(BasicBlock {
            statements: vec![assign(
                value,
                Rvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs: copy(value),
                    rhs: int(1),
                    ty: ScalarType::I32,
                },
            )],
            terminator: Terminator::Return(None),
        });
        let function = function(locals, blocks, entry);
        let cfg = Cfg::new(&function);
        let dominators = DominatorTree::new(&function, &cfg);
        let space = PresburgerSpace::set(SpaceId::new(6), 0, 0, 0)?;
        let resolver = AffineValueResolver::new(&function, &dominators, space, BTreeMap::new())?;
        let mut budget = ExactBudget::new(TEST_BUDGET);

        assert!(matches!(
            resolver.resolve_local_at(value, entry, 1, &mut budget),
            Err(AffineReject::CyclicDefinition { local }) if local == value
        ));
        Ok(())
    }

    #[test]
    fn rejects_excessive_definition_depth() -> Result<(), AffineReject> {
        let mut locals = Arena::new();
        let values = (0..130)
            .map(|index| push_i32_local(&mut locals, &format!("value_{index}")))
            .collect::<Vec<_>>();
        let mut statements = Vec::with_capacity(values.len());
        for (index, value) in values.iter().copied().enumerate() {
            let rvalue = if index == 0 {
                Rvalue::Use(int(0))
            } else {
                Rvalue::Use(copy(values[index - 1]))
            };
            statements.push(assign(value, rvalue));
        }
        let mut blocks = Arena::new();
        let entry = blocks.push(BasicBlock {
            statements,
            terminator: Terminator::Return(None),
        });
        let function = function(locals, blocks, entry);
        let cfg = Cfg::new(&function);
        let dominators = DominatorTree::new(&function, &cfg);
        let space = PresburgerSpace::set(SpaceId::new(7), 0, 0, 0)?;
        let resolver = AffineValueResolver::new(&function, &dominators, space, BTreeMap::new())?;
        let mut budget = ExactBudget::new(TEST_BUDGET);

        assert!(matches!(
            resolver.resolve_local_at(values[129], entry, 130, &mut budget),
            Err(AffineReject::ResolutionDepthExceeded { limit: 128 })
        ));
        Ok(())
    }

    fn function(
        locals: Arena<LocalDecl>,
        blocks: Arena<BasicBlock>,
        entry: BasicBlockId,
    ) -> MirFunction {
        MirFunction {
            symbol: SymbolId::from_raw(0),
            sig: FunctionSig {
                ret: HirType::I32,
                params: Vec::new(),
            },
            locals,
            blocks,
            entry,
        }
    }

    fn push_i32_local(locals: &mut Arena<LocalDecl>, name: &str) -> LocalId {
        locals.push(LocalDecl {
            name: Some(name.to_string()),
            ty: MirType::I32,
            object: None,
            kind: LocalKind::Temp,
        })
    }

    fn int(value: i32) -> Operand {
        Operand::Const(ConstValue::I32(value))
    }

    fn copy(local: LocalId) -> Operand {
        Operand::Copy(Box::new(Place::Local(local)))
    }

    fn assign(local: LocalId, rvalue: Rvalue) -> Statement {
        Statement::Assign {
            place: Place::Local(local),
            rvalue,
        }
    }
}
