use std::collections::{BTreeSet, HashMap};

use crate::hir::{ConstValue, ScalarType};
use crate::mir::analysis::Cfg;
use crate::mir::core::expr::{
    binary_operation_is_total, local_is_plain_i32, operand_evaluation_is_discardable,
    place_address_evaluation_is_discardable,
};
use crate::mir::core::visit::LocalAccessCounts;
use crate::mir::{
    BasicBlock, BasicBlockId, LocalId, LocalKind, MirBinaryOp, MirFunction, MirType, MirUnaryOp,
    Operand, Place, Rvalue, Statement, Terminator,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct ScalarValueId(usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScalarValue {
    Input(LocalId),
    MemoryInput,
    Const(i32),
    Unary {
        op: MirUnaryOp,
        arg: ScalarValueId,
    },
    Binary {
        op: MirBinaryOp,
        lhs: ScalarValueId,
        rhs: ScalarValueId,
    },
    Select {
        condition: ScalarValueId,
        true_value: ScalarValueId,
        false_value: ScalarValueId,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BoolCombine {
    And,
    Or,
}

#[derive(Debug, Clone)]
pub(crate) enum ConditionalPredicate {
    Direct {
        condition: Operand,
        update_on_true: bool,
    },
    ShortCircuit {
        kind: BoolCombine,
        second: BasicBlockId,
        first_condition: Operand,
        second_condition: Operand,
    },
}

impl ConditionalPredicate {
    pub(crate) fn extra_block(&self) -> Option<BasicBlockId> {
        match self {
            Self::Direct { .. } => None,
            Self::ShortCircuit { second, .. } => Some(*second),
        }
    }
}

struct ScalarConditionalRegion {
    update: BasicBlockId,
    join: BasicBlockId,
    predicate: ConditionalPredicate,
}

/// Symbolic equations for one exact acyclic conditional region.
///
/// The graph represents every update-block local as a `Select` between its
/// value on region entry and the value computed by the selected arm. The CFG
/// matcher is deliberately confined here; consumers match equations rather
/// than block counts, temporary names, or copy-chain depth.
pub(crate) struct ScalarRegionTransfer {
    pub(crate) entry: BasicBlockId,
    pub(crate) update: BasicBlockId,
    pub(crate) join: BasicBlockId,
    pub(crate) predicate: ConditionalPredicate,
    pub(crate) replay: Vec<Statement>,
    transfer: ScalarBlockTransfer,
}

/// A total scalar predicate lowered to an equation graph.
///
/// Consumers receive semantic inputs and defined locals without depending on
/// the predicate's temporary or copy-chain spelling. Exact memory operands are
/// inputs only; this analysis does not authorize moving or duplicating them.
pub(crate) struct ScalarPredicateTransfer {
    pub(crate) condition: LocalId,
    pub(crate) statements: Vec<Statement>,
    pub(crate) local_inputs: Vec<LocalId>,
    pub(crate) memory_inputs: Vec<Operand>,
    pub(crate) defined_locals: Vec<LocalId>,
}

pub(crate) struct ConditionalAddReduction {
    pub(crate) accumulator: LocalId,
    pub(crate) contribution: Operand,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScalarRegionAnalysisError {
    Control,
    Predicate,
    Update,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScalarReplayPolicy {
    /// Copy local values or form addresses, but never consume a moved value.
    LocalOrAddress,
    /// Copy direct local/global scalar values.
    DirectCopy,
    /// Copy or move direct local/global scalar values.
    DirectValue,
    /// Copy scalar locals, affine indexed values, or one proven local address.
    IndexedOrLocal { address: LocalId },
}

impl ScalarReplayPolicy {
    pub(crate) fn accepts_rvalue(self, rvalue: &Rvalue) -> bool {
        match rvalue {
            Rvalue::Use(operand)
            | Rvalue::Unary { arg: operand, .. }
            | Rvalue::Cast { arg: operand, .. } => self.accepts_operand(operand),
            Rvalue::Binary {
                op, lhs, rhs, ty, ..
            } => {
                binary_operation_is_total(*op, *ty, rhs)
                    && self.accepts_operand(lhs)
                    && self.accepts_operand(rhs)
            }
            Rvalue::AddressOf(place) => {
                matches!(self, Self::LocalOrAddress | Self::IndexedOrLocal { .. })
                    && place_address_evaluation_is_discardable(place)
            }
            Rvalue::Load(_) | Rvalue::LoadPointer { .. } => false,
        }
    }

    pub(crate) fn accepts_operand(self, operand: &Operand) -> bool {
        match operand {
            Operand::Const(_) => true,
            Operand::Copy(place) => {
                if !operand_evaluation_is_discardable(operand) {
                    return false;
                }
                match self {
                    Self::LocalOrAddress => matches!(place.as_ref(), Place::Local(_)),
                    Self::DirectCopy | Self::DirectValue => {
                        matches!(place.as_ref(), Place::Local(_) | Place::Global(_))
                    }
                    Self::IndexedOrLocal { address } => match place.as_ref() {
                        Place::Local(_) | Place::Index { .. } | Place::PointerIndex { .. } => true,
                        Place::Deref(local) => *local == address,
                        Place::Global(_) => false,
                    },
                }
            }
            Operand::Move(place) => {
                self == Self::DirectValue
                    && matches!(place.as_ref(), Place::Local(_) | Place::Global(_))
            }
        }
    }
}

impl ScalarConditionalRegion {
    fn analyze(function: &MirFunction, cfg: &Cfg, entry: BasicBlockId) -> Option<Self> {
        Self::direct(function, cfg, entry).or_else(|| Self::short_circuit(function, cfg, entry))
    }

    fn direct(function: &MirFunction, cfg: &Cfg, entry: BasicBlockId) -> Option<Self> {
        let Terminator::SwitchBool {
            discr,
            false_target,
            true_target,
        } = &function.blocks.get(entry)?.terminator
        else {
            return None;
        };
        let (update, join, update_on_true) =
            if goto_target(function, *true_target) == Some(*false_target) {
                (*true_target, *false_target, true)
            } else if goto_target(function, *false_target) == Some(*true_target) {
                (*false_target, *true_target, false)
            } else {
                return None;
            };
        exact_region(
            cfg,
            &[entry, update, join],
            &[(update, &[entry]), (join, &[entry, update])],
        )?;
        Some(Self {
            update,
            join,
            predicate: ConditionalPredicate::Direct {
                condition: discr.clone(),
                update_on_true,
            },
        })
    }

    fn short_circuit(function: &MirFunction, cfg: &Cfg, entry: BasicBlockId) -> Option<Self> {
        let (first_condition, first_false, first_true) = bool_targets(function, entry)?;
        let (kind, second, update, join, second_condition) = if let Some((
            condition,
            second_false,
            second_true,
        )) =
            bool_targets(function, first_true)
        {
            (second_false == first_false).then_some((
                BoolCombine::And,
                first_true,
                second_true,
                first_false,
                condition,
            ))
        } else {
            None
        }
        .or_else(|| {
            let (condition, second_false, second_true) = bool_targets(function, first_false)?;
            (second_true == first_true).then_some((
                BoolCombine::Or,
                first_false,
                first_true,
                second_false,
                condition,
            ))
        })?;
        let update_predecessors = match kind {
            BoolCombine::And => &[second][..],
            BoolCombine::Or => &[entry, second][..],
        };
        if goto_target(function, update) != Some(join) {
            return None;
        }
        exact_region(
            cfg,
            &[entry, second, update, join],
            &[(second, &[entry]), (update, update_predecessors)],
        )?;
        Some(Self {
            update,
            join,
            predicate: ConditionalPredicate::ShortCircuit {
                kind,
                second,
                first_condition,
                second_condition,
            },
        })
    }
}

fn goto_target(function: &MirFunction, block: BasicBlockId) -> Option<BasicBlockId> {
    match function.blocks.get(block)?.terminator {
        Terminator::Goto(target) => Some(target),
        _ => None,
    }
}

fn bool_targets(
    function: &MirFunction,
    block: BasicBlockId,
) -> Option<(Operand, BasicBlockId, BasicBlockId)> {
    match &function.blocks.get(block)?.terminator {
        Terminator::SwitchBool {
            discr,
            false_target,
            true_target,
        } => Some((discr.clone(), *false_target, *true_target)),
        _ => None,
    }
}

fn exact_region(
    cfg: &Cfg,
    blocks: &[BasicBlockId],
    predecessors: &[(BasicBlockId, &[BasicBlockId])],
) -> Option<()> {
    (blocks.iter().copied().collect::<BTreeSet<_>>().len() == blocks.len()
        && predecessors.iter().all(|(block, expected)| {
            cfg.predecessors(*block).len() == expected.len()
                && expected
                    .iter()
                    .all(|predecessor| cfg.predecessors(*block).contains(predecessor))
        }))
    .then_some(())
}

impl ScalarRegionTransfer {
    pub(crate) fn analyze(
        function: &MirFunction,
        cfg: &Cfg,
        counts: &LocalAccessCounts,
        entry: BasicBlockId,
    ) -> Option<Self> {
        Self::analyze_impl(
            function,
            cfg,
            counts,
            entry,
            false,
            true,
            &mut ScalarRegionAnalysisError::Control,
        )
        .map(|(region, _)| region)
    }

    /// Builds a conditional transfer whose selected arm may consume exact
    /// memory operands as symbolic leaves.
    ///
    /// The result still grants no permission to speculate, duplicate, or
    /// reorder those reads. A transforming consumer must separately prove
    /// alias and execution-order legality.
    pub(crate) fn analyze_with_memory_inputs(
        function: &MirFunction,
        cfg: &Cfg,
        counts: &LocalAccessCounts,
        entry: BasicBlockId,
    ) -> Result<(Self, ScalarPredicateTransfer), ScalarRegionAnalysisError> {
        let mut error = ScalarRegionAnalysisError::Control;
        Self::analyze_impl(function, cfg, counts, entry, true, false, &mut error).ok_or(error)
    }

    fn analyze_impl(
        function: &MirFunction,
        cfg: &Cfg,
        counts: &LocalAccessCounts,
        entry: BasicBlockId,
        allow_update_memory_inputs: bool,
        require_private_predicate: bool,
        error: &mut ScalarRegionAnalysisError,
    ) -> Option<(Self, ScalarPredicateTransfer)> {
        let shape = ScalarConditionalRegion::analyze(function, cfg, entry)?;
        *error = ScalarRegionAnalysisError::Predicate;
        let (first_predicate, replay) = match &shape.predicate {
            ConditionalPredicate::Direct { condition, .. } => (
                analyze_region_predicate(
                    function,
                    function.blocks.get(entry)?,
                    condition,
                    true,
                    counts,
                    require_private_predicate,
                )?,
                Vec::new(),
            ),
            ConditionalPredicate::ShortCircuit {
                second,
                first_condition,
                second_condition,
                ..
            } => {
                let first_condition = analyze_region_predicate(
                    function,
                    function.blocks.get(entry)?,
                    first_condition,
                    true,
                    counts,
                    require_private_predicate,
                )?;
                let second = analyze_region_predicate(
                    function,
                    function.blocks.get(*second)?,
                    second_condition,
                    false,
                    counts,
                    require_private_predicate,
                )?;
                if first_condition.condition == second.condition {
                    return None;
                }
                let replay = second.statements;
                (first_condition, replay)
            }
        };

        *error = ScalarRegionAnalysisError::Update;
        let update_block = function.blocks.get(shape.update)?;
        let mut transfer = if allow_update_memory_inputs {
            ScalarBlockTransfer::analyze_with_memory_inputs(function, update_block)
        } else {
            ScalarBlockTransfer::analyze(function, update_block)
        }?;
        let condition = match &shape.predicate {
            ConditionalPredicate::Direct { condition, .. } => {
                transfer.input_value(copied_local(condition)?)
            }
            ConditionalPredicate::ShortCircuit {
                kind,
                first_condition,
                second_condition,
                ..
            } => {
                let lhs = transfer.input_value(copied_local(first_condition)?);
                let rhs = transfer.input_value(copied_local(second_condition)?);
                transfer.push(ScalarValue::Binary {
                    op: match kind {
                        BoolCombine::And => MirBinaryOp::BitAnd,
                        BoolCombine::Or => MirBinaryOp::BitOr,
                    },
                    lhs,
                    rhs,
                })
            }
        };
        let update_on_true = !matches!(
            &shape.predicate,
            ConditionalPredicate::Direct {
                update_on_true: false,
                ..
            }
        );
        let updated_locals = transfer.defined_locals().collect::<Vec<_>>();
        for local in updated_locals {
            let updated = transfer.output(local)?;
            let unchanged = transfer.input_value(local);
            let (true_value, false_value) = if update_on_true {
                (updated, unchanged)
            } else {
                (unchanged, updated)
            };
            let selected = transfer.push(ScalarValue::Select {
                condition,
                true_value,
                false_value,
            });
            transfer.outputs.insert(local, selected);
        }
        Some((
            Self {
                entry,
                update: shape.update,
                join: shape.join,
                predicate: shape.predicate,
                replay,
                transfer,
            },
            first_predicate,
        ))
    }

    /// Finds one selected `acc' = acc + contribution` equation.
    ///
    /// The contribution remains a graph value so a consumer may either require
    /// a leaf operand or continue matching a higher-level algebraic operation.
    pub(crate) fn conditional_add_reduction(&self) -> Option<ConditionalAddReduction> {
        let mut reductions = self.transfer.defined_locals().filter_map(|accumulator| {
            let ScalarValue::Select {
                true_value,
                false_value,
                ..
            } = self.transfer.value(self.transfer.output(accumulator)?)
            else {
                return None;
            };
            let updated = if self.transfer.input(false_value) == Some(accumulator) {
                true_value
            } else if self.transfer.input(true_value) == Some(accumulator) {
                false_value
            } else {
                return None;
            };
            let (lhs, rhs) = self.transfer.binary(updated, MirBinaryOp::Add)?;
            let contribution = if self.transfer.input(lhs) == Some(accumulator) {
                rhs
            } else if self.transfer.input(rhs) == Some(accumulator) {
                lhs
            } else {
                return None;
            };
            Some(ConditionalAddReduction {
                accumulator,
                contribution: self.transfer.operand(contribution)?,
            })
        });
        let reduction = reductions.next()?;
        reductions.next().is_none().then_some(reduction)
    }

    pub(crate) fn defined_locals(&self) -> impl Iterator<Item = LocalId> + '_ {
        self.transfer.defined_locals()
    }
}

impl ScalarPredicateTransfer {
    pub(crate) fn analyze(
        function: &MirFunction,
        block: &BasicBlock,
        discr: &Operand,
        allow_memory_inputs: bool,
    ) -> Option<Self> {
        let transfer = if allow_memory_inputs {
            ScalarBlockTransfer::analyze_with_memory_inputs(function, block)?
        } else {
            ScalarBlockTransfer::analyze(function, block)?
        };
        let condition = copied_local(discr)?;
        let root = transfer.output(condition)?;
        let ScalarValue::Binary { op, .. } = transfer.value(root) else {
            return None;
        };
        if !is_comparison(op) {
            return None;
        }
        let mut local_inputs = transfer.input_locals().collect::<Vec<_>>();
        local_inputs.sort_by_key(|local| local.raw());
        let mut defined_locals = transfer.defined_locals().collect::<Vec<_>>();
        defined_locals.sort_by_key(|local| local.raw());
        Some(Self {
            condition,
            statements: block.statements.clone(),
            local_inputs,
            memory_inputs: transfer.memory_inputs().cloned().collect(),
            defined_locals,
        })
    }
}

fn analyze_region_predicate(
    function: &MirFunction,
    block: &BasicBlock,
    condition: &Operand,
    allow_memory_inputs: bool,
    counts: &LocalAccessCounts,
    require_private: bool,
) -> Option<ScalarPredicateTransfer> {
    let predicate =
        ScalarPredicateTransfer::analyze(function, block, condition, allow_memory_inputs)?;
    if !require_private || is_fresh_predicate_temp(function, counts, predicate.condition) {
        Some(predicate)
    } else {
        None
    }
}

fn is_fresh_predicate_temp(
    function: &MirFunction,
    counts: &LocalAccessCounts,
    local: LocalId,
) -> bool {
    counts.is_single_def_single_use(local)
        && function.locals.get(local).is_some_and(|declaration| {
            declaration.ty == MirType::I32
                && declaration.object.is_none()
                && declaration.kind == LocalKind::Temp
        })
}

fn is_comparison(op: MirBinaryOp) -> bool {
    matches!(
        op,
        MirBinaryOp::Eq
            | MirBinaryOp::Ne
            | MirBinaryOp::Lt
            | MirBinaryOp::Le
            | MirBinaryOp::Gt
            | MirBinaryOp::Ge
    )
}

fn copied_local(operand: &Operand) -> Option<LocalId> {
    let Operand::Copy(place) = operand else {
        return None;
    };
    let Place::Local(local) = place.as_ref() else {
        return None;
    };
    Some(*local)
}

/// Symbolically executes one straight-line block of total i32 assignments.
///
/// Each `Input` is the value on block entry; `output(local)` is the value after
/// the last assignment. Copies alias an existing node, so consumers can match
/// recurrence equations without depending on temporary names or copy depth.
/// Loads, moves, memory writes, casts, and potentially trapping div/rem are
/// rejected because deleting or replaying such a transfer is not generally
/// valid.
pub(crate) struct ScalarBlockTransfer {
    nodes: Vec<ScalarValue>,
    inputs: HashMap<LocalId, ScalarValueId>,
    memory_inputs: Vec<(Operand, ScalarValueId)>,
    outputs: HashMap<LocalId, ScalarValueId>,
    allow_memory_inputs: bool,
}

impl ScalarBlockTransfer {
    pub(crate) fn analyze(function: &MirFunction, block: &BasicBlock) -> Option<Self> {
        Self::analyze_impl(function, &block.statements, false)
    }

    /// Symbolically analyzes exact memory operands as immutable DAG inputs.
    ///
    /// This does not prove that a caller may move or duplicate those reads.
    /// Consumers must separately establish alias, dominance, and speculation
    /// legality before replaying the represented expression.
    pub(crate) fn analyze_with_memory_inputs(
        function: &MirFunction,
        block: &BasicBlock,
    ) -> Option<Self> {
        Self::analyze_impl(function, &block.statements, true)
    }

    /// Analyzes one contiguous statement range while treating exact memory
    /// operands as symbolic inputs.
    ///
    /// Consumers use this for a scalar transfer that ends in a separately
    /// modeled memory write. The range itself must still contain only total
    /// local i32 assignments.
    pub(crate) fn analyze_statements_with_memory_inputs(
        function: &MirFunction,
        statements: &[Statement],
    ) -> Option<Self> {
        Self::analyze_impl(function, statements, true)
    }

    fn analyze_impl(
        function: &MirFunction,
        statements: &[Statement],
        allow_memory_inputs: bool,
    ) -> Option<Self> {
        let mut transfer = Self {
            nodes: Vec::new(),
            inputs: HashMap::new(),
            memory_inputs: Vec::new(),
            outputs: HashMap::new(),
            allow_memory_inputs,
        };
        for statement in statements {
            let Statement::Assign {
                place: Place::Local(destination),
                rvalue,
            } = statement
            else {
                return None;
            };
            if !local_is_plain_i32(function, *destination) {
                return None;
            }
            let value = transfer.lower_rvalue(function, rvalue)?;
            transfer.outputs.insert(*destination, value);
        }
        Some(transfer)
    }

    pub(crate) fn output(&self, local: LocalId) -> Option<ScalarValueId> {
        self.outputs.get(&local).copied()
    }

    pub(crate) fn value(&self, id: ScalarValueId) -> ScalarValue {
        self.nodes[id.0]
    }

    pub(crate) fn input(&self, id: ScalarValueId) -> Option<LocalId> {
        match self.value(id) {
            ScalarValue::Input(local) => Some(local),
            _ => None,
        }
    }

    fn input_value(&mut self, local: LocalId) -> ScalarValueId {
        if let Some(value) = self.inputs.get(&local).copied() {
            return value;
        }
        let value = self.push(ScalarValue::Input(local));
        self.inputs.insert(local, value);
        value
    }

    pub(crate) fn constant(&self, id: ScalarValueId) -> Option<i32> {
        match self.value(id) {
            ScalarValue::Const(value) => Some(value),
            _ => None,
        }
    }

    pub(crate) fn unary(&self, id: ScalarValueId, expected: MirUnaryOp) -> Option<ScalarValueId> {
        match self.value(id) {
            ScalarValue::Unary { op, arg } if op == expected => Some(arg),
            _ => None,
        }
    }

    pub(crate) fn binary(
        &self,
        id: ScalarValueId,
        expected: MirBinaryOp,
    ) -> Option<(ScalarValueId, ScalarValueId)> {
        match self.value(id) {
            ScalarValue::Binary { op, lhs, rhs } if op == expected => Some((lhs, rhs)),
            _ => None,
        }
    }

    pub(crate) fn input_locals(&self) -> impl Iterator<Item = LocalId> + '_ {
        self.inputs.keys().copied()
    }

    pub(crate) fn memory_inputs(&self) -> impl Iterator<Item = &Operand> {
        self.memory_inputs.iter().map(|(operand, _)| operand)
    }

    pub(crate) fn memory_input_value(&self, operand: &Operand) -> Option<ScalarValueId> {
        self.memory_inputs
            .iter()
            .find_map(|(input, value)| (input == operand).then_some(*value))
    }

    /// Recovers a leaf operand without exposing the graph's temporary spelling.
    pub(crate) fn operand(&self, id: ScalarValueId) -> Option<Operand> {
        match self.value(id) {
            ScalarValue::Input(local) => Some(crate::mir::core::expr::copy_local(local)),
            ScalarValue::MemoryInput => self
                .memory_inputs
                .iter()
                .find_map(|(operand, value)| (*value == id).then(|| operand.clone())),
            ScalarValue::Const(value) => Some(crate::mir::core::expr::const_i32(value)),
            ScalarValue::Unary { .. } | ScalarValue::Binary { .. } | ScalarValue::Select { .. } => {
                None
            }
        }
    }

    pub(crate) fn depends_on(&self, value: ScalarValueId, input: ScalarValueId) -> bool {
        if value == input {
            return true;
        }
        match self.value(value) {
            ScalarValue::Unary { arg, .. } => self.depends_on(arg, input),
            ScalarValue::Binary { lhs, rhs, .. } => {
                self.depends_on(lhs, input) || self.depends_on(rhs, input)
            }
            ScalarValue::Select {
                condition,
                true_value,
                false_value,
            } => {
                self.depends_on(condition, input)
                    || self.depends_on(true_value, input)
                    || self.depends_on(false_value, input)
            }
            ScalarValue::Input(_) | ScalarValue::MemoryInput | ScalarValue::Const(_) => false,
        }
    }

    pub(crate) fn defined_locals(&self) -> impl Iterator<Item = LocalId> + '_ {
        self.outputs.keys().copied()
    }

    fn lower_rvalue(&mut self, function: &MirFunction, rvalue: &Rvalue) -> Option<ScalarValueId> {
        match rvalue {
            Rvalue::Use(operand) => self.lower_operand(function, operand),
            Rvalue::Unary {
                op,
                arg,
                ty: ScalarType::I32,
            } => {
                let arg = self.lower_operand(function, arg)?;
                Some(self.push(ScalarValue::Unary { op: *op, arg }))
            }
            Rvalue::Binary {
                op,
                lhs,
                rhs,
                ty: ScalarType::I32,
            } => {
                if !binary_operation_is_total(*op, ScalarType::I32, rhs) {
                    return None;
                }
                let lhs = self.lower_operand(function, lhs)?;
                let rhs = self.lower_operand(function, rhs)?;
                Some(self.push(ScalarValue::Binary { op: *op, lhs, rhs }))
            }
            Rvalue::Unary { .. }
            | Rvalue::Binary { .. }
            | Rvalue::Cast { .. }
            | Rvalue::AddressOf(_)
            | Rvalue::Load(_)
            | Rvalue::LoadPointer { .. } => None,
        }
    }

    fn lower_operand(
        &mut self,
        function: &MirFunction,
        operand: &Operand,
    ) -> Option<ScalarValueId> {
        match operand {
            Operand::Const(ConstValue::I32(value)) => Some(self.push(ScalarValue::Const(*value))),
            Operand::Copy(place) => match place.as_ref() {
                Place::Local(local) => {
                    if !local_is_plain_i32(function, *local) {
                        return None;
                    }
                    if let Some(value) = self.outputs.get(local).copied() {
                        return Some(value);
                    }
                    Some(self.input_value(*local))
                }
                _ if self.allow_memory_inputs => {
                    if let Some((_, value)) = self
                        .memory_inputs
                        .iter()
                        .find(|(input, _)| input == operand)
                    {
                        return Some(*value);
                    }
                    let value = self.push(ScalarValue::MemoryInput);
                    self.memory_inputs.push((operand.clone(), value));
                    Some(value)
                }
                _ => None,
            },
            Operand::Const(_) | Operand::Move(_) => None,
        }
    }

    fn push(&mut self, value: ScalarValue) -> ScalarValueId {
        let id = ScalarValueId(self.nodes.len());
        self.nodes.push(value);
        id
    }
}
