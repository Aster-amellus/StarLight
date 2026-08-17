//! Target-neutral vector IR shared by loop and SLP producers.
//!
//! VIR is the boundary between MIR legality and target lowering. Producers may
//! describe loop chunks or straight-line SLP packs, but target adapters consume
//! only verified and legalized [`VirExecutablePlan`] values derived from a
//! validated [`crate::codegen::target::ExecutableSpec`].

use crate::codegen::target::ExecutableSpec;
use crate::codegen::vector::{ElementWidth, Lmul, TailPolicy, VectorMemoryMode, VectorOperation};
use crate::hir::{ConstValue, ScalarType, SymbolId};
use crate::mir::analysis::{
    ScalarStatementRef, VectorBinaryOp, VectorLoweringNodeKind, VectorLoweringPlan,
};
use crate::mir::{
    BasicBlockId, LocalId, LocalKind, MirBinaryOp, MirFunction, Operand, Place, Rvalue, Statement,
    Terminator,
};

const MIN_SLP_LANES: u16 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VirProducer {
    Loop {
        loop_id: usize,
    },
    Slp {
        block: BasicBlockId,
        first_statement: usize,
        statements_per_lane: u16,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VirVectorLength {
    Scalable,
    Fixed { lanes: u16 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VirTail {
    ActiveMask,
    Exact,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VirValueId(u32);

impl VirValueId {
    pub fn raw(self) -> u32 {
        self.0
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VirNodeKind {
    UnitStrideLoadI32 {
        place: Place,
        memory_access: usize,
    },
    SlpUnitStrideLoadI32 {
        place: Place,
        lanes: u16,
    },
    ScalarSplatI32 {
        operand: Operand,
    },
    BinaryI32 {
        op: VectorBinaryOp,
        lhs: VirValueId,
        rhs: VirValueId,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VirNode {
    id: VirValueId,
    kind: VirNodeKind,
}

impl VirNode {
    pub fn id(&self) -> VirValueId {
        self.id
    }

    pub fn kind(&self) -> &VirNodeKind {
        &self.kind
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VirStoreKind {
    UnitStrideI32 {
        place: Place,
        value: VirValueId,
        memory_access: usize,
    },
    SlpUnitStrideI32 {
        place: Place,
        value: VirValueId,
        lanes: u16,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VirStore {
    kind: VirStoreKind,
}

impl VirStore {
    pub fn kind(&self) -> &VirStoreKind {
        &self.kind
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VirFunctionPlan {
    function: SymbolId,
    producer: VirProducer,
    vector_length: VirVectorLength,
    tail: VirTail,
    nodes: Vec<VirNode>,
    stores: Vec<VirStore>,
}

impl VirFunctionPlan {
    pub fn from_loop_lowering_plan(plan: &VectorLoweringPlan) -> Self {
        let nodes = plan
            .nodes()
            .iter()
            .map(|node| VirNode {
                id: VirValueId(node.id().raw()),
                kind: match node.kind() {
                    VectorLoweringNodeKind::UnitStrideLoadI32 {
                        place,
                        memory_access,
                    } => VirNodeKind::UnitStrideLoadI32 {
                        place: place.clone(),
                        memory_access: *memory_access,
                    },
                    VectorLoweringNodeKind::ScalarSplatI32 { operand } => {
                        VirNodeKind::ScalarSplatI32 {
                            operand: operand.clone(),
                        }
                    }
                    VectorLoweringNodeKind::BinaryI32 { op, lhs, rhs } => VirNodeKind::BinaryI32 {
                        op: *op,
                        lhs: VirValueId(lhs.raw()),
                        rhs: VirValueId(rhs.raw()),
                    },
                },
            })
            .collect();
        let stores = plan
            .stores()
            .iter()
            .map(|store| VirStore {
                kind: VirStoreKind::UnitStrideI32 {
                    place: store.place().clone(),
                    value: VirValueId(store.value().raw()),
                    memory_access: store.memory_access(),
                },
            })
            .collect();
        Self {
            function: plan.function(),
            producer: VirProducer::Loop {
                loop_id: plan.loop_id(),
            },
            vector_length: VirVectorLength::Scalable,
            tail: VirTail::ActiveMask,
            nodes,
            stores,
        }
    }

    pub fn function(&self) -> SymbolId {
        self.function
    }

    pub fn producer(&self) -> VirProducer {
        self.producer
    }

    pub fn nodes(&self) -> &[VirNode] {
        &self.nodes
    }

    pub fn stores(&self) -> &[VirStore] {
        &self.stores
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VirExecutablePlan {
    plan: VirFunctionPlan,
}

impl VirExecutablePlan {
    pub fn plan(&self) -> &VirFunctionPlan {
        &self.plan
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VirRejectReason {
    EmptyPlan,
    NodeIdMismatch { expected: u32, actual: u32 },
    UnknownValue { value: VirValueId },
    InvalidLaneCount { lanes: u16 },
    UnsupportedProducer,
    ProducerShapeMismatch,
    UnsupportedTargetProfile,
    VectorLengthMismatch,
    UnsupportedVectorType,
    UnsupportedTailPolicy,
    UnsupportedMemoryMode,
    MissingCapability(VectorOperation),
    UnsupportedSlpStatement { site: ScalarStatementRef },
    UnsupportedSlpShape { block: BasicBlockId },
    UnsupportedStatementSpan { statements_per_lane: u16 },
    InconsistentLaneCount,
    FixedLanesExceedTarget { lanes: u16, minimum_bits: u32 },
    UnsupportedStoreValue,
    UnsupportedMemoryPlace,
    NodeLimitExceeded,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VirCost {
    pub scalar_work: u32,
    pub vector_work: u32,
    pub vector_registers: u32,
    pub vsetups: u32,
}

pub fn verify_vir_plan(plan: &VirFunctionPlan) -> Result<(), VirRejectReason> {
    if plan.nodes.is_empty() || plan.stores.is_empty() {
        return Err(VirRejectReason::EmptyPlan);
    }
    match plan.producer {
        VirProducer::Loop { .. } => {
            if !matches!(plan.vector_length, VirVectorLength::Scalable)
                || !matches!(plan.tail, VirTail::ActiveMask)
            {
                return Err(VirRejectReason::VectorLengthMismatch);
            }
        }
        VirProducer::Slp {
            statements_per_lane,
            ..
        } => {
            if !(1..=2).contains(&statements_per_lane) {
                return Err(VirRejectReason::UnsupportedStatementSpan {
                    statements_per_lane,
                });
            }
            if !matches!(plan.vector_length, VirVectorLength::Fixed { .. })
                || !matches!(plan.tail, VirTail::Exact)
            {
                return Err(VirRejectReason::VectorLengthMismatch);
            }
        }
    }
    let mut slp_lanes = None;
    for (expected, node) in plan.nodes.iter().enumerate() {
        let expected = u32::try_from(expected).map_err(|_| VirRejectReason::NodeLimitExceeded)?;
        if node.id.raw() != expected {
            return Err(VirRejectReason::NodeIdMismatch {
                expected,
                actual: node.id.raw(),
            });
        }
        match &node.kind {
            VirNodeKind::BinaryI32 { lhs, rhs, .. } => {
                require_defined(*lhs, expected)?;
                require_defined(*rhs, expected)?;
            }
            VirNodeKind::SlpUnitStrideLoadI32 { place, lanes } => {
                if !matches!(plan.producer, VirProducer::Slp { .. }) {
                    return Err(VirRejectReason::ProducerShapeMismatch);
                }
                require_slp_lanes(*lanes)?;
                require_slp_memory_place(place)?;
                record_slp_lanes(&mut slp_lanes, *lanes)?;
            }
            VirNodeKind::UnitStrideLoadI32 { place, .. } => {
                if !matches!(plan.producer, VirProducer::Loop { .. }) {
                    return Err(VirRejectReason::ProducerShapeMismatch);
                }
                require_loop_memory_place(place)?;
            }
            VirNodeKind::ScalarSplatI32 { .. } => {}
        }
    }
    for store in &plan.stores {
        match &store.kind {
            VirStoreKind::UnitStrideI32 { place, value, .. } => {
                if !matches!(plan.producer, VirProducer::Loop { .. }) {
                    return Err(VirRejectReason::ProducerShapeMismatch);
                }
                require_loop_memory_place(place)?;
                require_defined(*value, plan.nodes.len() as u32)?;
            }
            VirStoreKind::SlpUnitStrideI32 {
                place,
                value,
                lanes,
            } => {
                if !matches!(plan.producer, VirProducer::Slp { .. }) {
                    return Err(VirRejectReason::ProducerShapeMismatch);
                }
                require_slp_lanes(*lanes)?;
                require_slp_memory_place(place)?;
                record_slp_lanes(&mut slp_lanes, *lanes)?;
                require_defined(*value, plan.nodes.len() as u32)?;
                if !matches!(
                    plan.nodes[value.raw() as usize].kind,
                    VirNodeKind::BinaryI32 { .. }
                ) {
                    return Err(VirRejectReason::UnsupportedStoreValue);
                }
            }
        }
    }
    Ok(())
}

pub fn legalize_vir_plan(
    target: &ExecutableSpec,
    plan: &VirFunctionPlan,
) -> Result<VirExecutablePlan, VirRejectReason> {
    verify_vir_plan(plan)?;
    if !target.supports_vector_type(ElementWidth::Bits32, Lmul::One) {
        return Err(VirRejectReason::UnsupportedVectorType);
    }
    if let VirVectorLength::Fixed { lanes } = plan.vector_length {
        let Some(minimum_bits) = target.vector_length().minimum_vector_bits() else {
            return Err(VirRejectReason::UnsupportedVectorType);
        };
        if u32::from(lanes) * u32::from(ElementWidth::Bits32.bits()) > minimum_bits {
            return Err(VirRejectReason::FixedLanesExceedTarget {
                lanes,
                minimum_bits,
            });
        }
    }
    if !target
        .memory()
        .modes
        .contains(&VectorMemoryMode::UnitStride)
    {
        return Err(VirRejectReason::UnsupportedMemoryMode);
    }
    if !target.tail().policies.contains(&TailPolicy::Agnostic) {
        return Err(VirRejectReason::UnsupportedTailPolicy);
    }

    require_capability(target, VectorOperation::ConfigureVectorLength, None)?;
    if matches!(plan.vector_length, VirVectorLength::Fixed { .. }) {
        require_capability(
            target,
            VectorOperation::ConfigureVectorLengthImmediate,
            None,
        )?;
    }
    for node in &plan.nodes {
        match &node.kind {
            VirNodeKind::UnitStrideLoadI32 { .. } | VirNodeKind::SlpUnitStrideLoadI32 { .. } => {
                require_capability(
                    target,
                    VectorOperation::UnitStrideLoad,
                    Some(ElementWidth::Bits32),
                )?;
            }
            VirNodeKind::ScalarSplatI32 { .. } => {
                require_capability(
                    target,
                    VectorOperation::BroadcastScalar,
                    Some(ElementWidth::Bits32),
                )?;
            }
            VirNodeKind::BinaryI32 { op, .. } => {
                require_capability(target, binary_operation(*op), Some(ElementWidth::Bits32))?;
            }
        }
    }
    for store in &plan.stores {
        match store.kind {
            VirStoreKind::UnitStrideI32 { .. } | VirStoreKind::SlpUnitStrideI32 { .. } => {
                require_capability(
                    target,
                    VectorOperation::UnitStrideStore,
                    Some(ElementWidth::Bits32),
                )?;
            }
        }
    }
    Ok(VirExecutablePlan { plan: plan.clone() })
}

pub fn estimate_vir_cost(plan: &VirExecutablePlan) -> VirCost {
    let mut scalar_work = 0u32;
    let mut vector_work = 1u32;
    let mut vector_registers = 0u32;
    for node in &plan.plan.nodes {
        vector_work += 1;
        vector_registers += 1;
        scalar_work += match node.kind {
            VirNodeKind::UnitStrideLoadI32 { .. } | VirNodeKind::SlpUnitStrideLoadI32 { .. } => 1,
            VirNodeKind::ScalarSplatI32 { .. } => 1,
            VirNodeKind::BinaryI32 { .. } => 1,
        };
    }
    scalar_work += plan.plan.stores.len() as u32;
    vector_work += plan.plan.stores.len() as u32;
    VirCost {
        scalar_work,
        vector_work,
        vector_registers,
        vsetups: 1,
    }
}

pub fn build_slp_vir_slices(function: &MirFunction) -> Vec<VirFunctionPlan> {
    let mut slices = Vec::new();
    for (block_id, block) in function.blocks.iter() {
        let mut index = 0usize;
        while index < block.statements.len() {
            let Some(seed) = SlpStatement::parse(function, block_id, index, &block.statements)
            else {
                index += 1;
                continue;
            };
            let statements_per_lane = seed.statements_per_lane;
            let mut lanes = 1u16;
            while let Some(next_index) =
                index.checked_add(usize::from(lanes) * usize::from(statements_per_lane))
            {
                if next_index >= block.statements.len() {
                    break;
                }
                let Some(next) =
                    SlpStatement::parse(function, block_id, next_index, &block.statements)
                else {
                    break;
                };
                if !seed.extends(&next, lanes) {
                    break;
                }
                let Some(next_lanes) = lanes.checked_add(1) else {
                    break;
                };
                lanes = next_lanes;
            }
            if lanes >= MIN_SLP_LANES {
                if let Ok(plan) = seed.into_plan(function.symbol, lanes) {
                    slices.push(plan);
                }
            }
            index += usize::from(lanes) * usize::from(statements_per_lane);
        }
    }
    slices
}

fn require_defined(value: VirValueId, limit: u32) -> Result<(), VirRejectReason> {
    if value.raw() < limit {
        Ok(())
    } else {
        Err(VirRejectReason::UnknownValue { value })
    }
}

fn require_slp_lanes(lanes: u16) -> Result<(), VirRejectReason> {
    if lanes >= MIN_SLP_LANES {
        Ok(())
    } else {
        Err(VirRejectReason::InvalidLaneCount { lanes })
    }
}

fn record_slp_lanes(slot: &mut Option<u16>, lanes: u16) -> Result<(), VirRejectReason> {
    match *slot {
        Some(existing) if existing != lanes => Err(VirRejectReason::InconsistentLaneCount),
        Some(_) => Ok(()),
        None => {
            *slot = Some(lanes);
            Ok(())
        }
    }
}

fn require_loop_memory_place(place: &Place) -> Result<(), VirRejectReason> {
    let Place::Index {
        index: Operand::Copy(_),
        stride: 1,
        element: ScalarType::I32,
        ..
    } = place
    else {
        return Err(VirRejectReason::UnsupportedMemoryPlace);
    };
    Ok(())
}

fn require_slp_memory_place(place: &Place) -> Result<(), VirRejectReason> {
    let Place::Index {
        base,
        index: Operand::Const(ConstValue::I32(_)),
        stride: 1,
        element: ScalarType::I32,
    } = place
    else {
        return Err(VirRejectReason::UnsupportedMemoryPlace);
    };
    if matches!(base.as_ref(), Place::Global(_)) {
        Ok(())
    } else {
        Err(VirRejectReason::UnsupportedMemoryPlace)
    }
}

fn require_capability(
    target: &ExecutableSpec,
    operation: VectorOperation,
    width: Option<ElementWidth>,
) -> Result<(), VirRejectReason> {
    if target.opcode_for(operation, width, false).is_some() {
        Ok(())
    } else {
        Err(VirRejectReason::MissingCapability(operation))
    }
}

fn binary_operation(op: VectorBinaryOp) -> VectorOperation {
    match op {
        VectorBinaryOp::Add => VectorOperation::IntegerAdd,
        VectorBinaryOp::Sub => VectorOperation::IntegerSubtract,
        VectorBinaryOp::Mul => VectorOperation::IntegerMultiply,
        VectorBinaryOp::BitAnd => VectorOperation::BitwiseAnd,
        VectorBinaryOp::BitOr => VectorOperation::BitwiseOr,
        VectorBinaryOp::BitXor => VectorOperation::BitwiseXor,
    }
}

#[derive(Debug, Clone)]
struct SlpStatement {
    site: ScalarStatementRef,
    statements_per_lane: u16,
    output: SymbolId,
    index: i32,
    op: VectorBinaryOp,
    lhs: SlpOperand,
    rhs: SlpOperand,
    output_place: Place,
}

impl SlpStatement {
    fn parse(
        function: &MirFunction,
        block: BasicBlockId,
        statement: usize,
        statements: &[Statement],
    ) -> Option<Self> {
        Self::parse_direct(block, statement, statements)
            .or_else(|| Self::parse_temp_store(function, block, statement, statements))
    }

    fn parse_direct(
        block: BasicBlockId,
        statement: usize,
        statements: &[Statement],
    ) -> Option<Self> {
        let Statement::Assign { place, rvalue } = statements.get(statement)? else {
            return None;
        };
        let (output, index) = indexed_global_const_i32(place)?;
        let Rvalue::Binary {
            op,
            lhs,
            rhs,
            ty: ScalarType::I32,
        } = rvalue
        else {
            return None;
        };
        Some(Self {
            site: ScalarStatementRef { block, statement },
            statements_per_lane: 1,
            output,
            index,
            op: vector_binary_op(*op)?,
            lhs: SlpOperand::parse(lhs, index)?,
            rhs: SlpOperand::parse(rhs, index)?,
            output_place: place.clone(),
        })
    }

    fn parse_temp_store(
        function: &MirFunction,
        block: BasicBlockId,
        statement: usize,
        statements: &[Statement],
    ) -> Option<Self> {
        let Statement::Assign {
            place: Place::Local(temp),
            rvalue,
        } = statements.get(statement)?
        else {
            return None;
        };
        let Statement::Assign {
            place,
            rvalue: Rvalue::Use(Operand::Copy(stored)),
        } = statements.get(statement + 1)?
        else {
            return None;
        };
        let Place::Local(stored_temp) = stored.as_ref() else {
            return None;
        };
        if temp != stored_temp {
            return None;
        }
        if function
            .locals
            .get(*temp)
            .is_none_or(|decl| decl.kind != LocalKind::Temp)
        {
            return None;
        }
        if !local_is_private_to_temp_store(function, block, statement, *temp) {
            return None;
        }
        let (output, index) = indexed_global_const_i32(place)?;
        let Rvalue::Binary {
            op,
            lhs,
            rhs,
            ty: ScalarType::I32,
        } = rvalue
        else {
            return None;
        };
        Some(Self {
            site: ScalarStatementRef { block, statement },
            statements_per_lane: 2,
            output,
            index,
            op: vector_binary_op(*op)?,
            lhs: SlpOperand::parse(lhs, index)?,
            rhs: SlpOperand::parse(rhs, index)?,
            output_place: place.clone(),
        })
    }

    fn extends(&self, next: &Self, offset: u16) -> bool {
        self.output == next.output
            && self.statements_per_lane == next.statements_per_lane
            && self.index + i32::from(offset) == next.index
            && self.op == next.op
            && self.lhs.same_stream(&next.lhs, self.index, next.index)
            && self.rhs.same_stream(&next.rhs, self.index, next.index)
    }

    fn into_plan(self, function: SymbolId, lanes: u16) -> Result<VirFunctionPlan, VirRejectReason> {
        let mut nodes = Vec::new();
        let lhs = push_slp_operand(&mut nodes, self.lhs, lanes)?;
        let rhs = push_slp_operand(&mut nodes, self.rhs, lanes)?;
        let binary = push_node(
            &mut nodes,
            VirNodeKind::BinaryI32 {
                op: self.op,
                lhs,
                rhs,
            },
        )?;
        Ok(VirFunctionPlan {
            function,
            producer: VirProducer::Slp {
                block: self.site.block,
                first_statement: self.site.statement,
                statements_per_lane: self.statements_per_lane,
            },
            vector_length: VirVectorLength::Fixed { lanes },
            tail: VirTail::Exact,
            nodes,
            stores: vec![VirStore {
                kind: VirStoreKind::SlpUnitStrideI32 {
                    place: self.output_place,
                    value: binary,
                    lanes,
                },
            }],
        })
    }
}

#[derive(Debug, Clone)]
enum SlpOperand {
    Const(Operand),
    Load { symbol: SymbolId, start_index: i32 },
}

impl SlpOperand {
    fn parse(operand: &Operand, lane_index: i32) -> Option<Self> {
        match operand {
            Operand::Const(ConstValue::I32(_)) => Some(Self::Const(operand.clone())),
            Operand::Copy(place) => {
                let (symbol, index) = indexed_global_const_i32(place)?;
                (index == lane_index).then_some(Self::Load {
                    symbol,
                    start_index: index,
                })
            }
            Operand::Const(
                ConstValue::F32(_) | ConstValue::F64(_) | ConstValue::Integer { .. },
            )
            | Operand::Move(_) => None,
        }
    }

    fn same_stream(&self, next: &Self, base_index: i32, next_index: i32) -> bool {
        match (self, next) {
            (Self::Const(lhs), Self::Const(rhs)) => lhs == rhs,
            (
                Self::Load {
                    symbol: lhs,
                    start_index,
                },
                Self::Load { symbol: rhs, .. },
            ) => lhs == rhs && *start_index == base_index && next_index > base_index,
            (Self::Const(_), Self::Load { .. }) | (Self::Load { .. }, Self::Const(_)) => false,
        }
    }
}

fn push_slp_operand(
    nodes: &mut Vec<VirNode>,
    operand: SlpOperand,
    lanes: u16,
) -> Result<VirValueId, VirRejectReason> {
    let kind = match operand {
        SlpOperand::Const(operand) => VirNodeKind::ScalarSplatI32 { operand },
        SlpOperand::Load {
            symbol,
            start_index,
        } => VirNodeKind::SlpUnitStrideLoadI32 {
            place: Place::Index {
                base: Box::new(Place::Global(symbol)),
                index: Operand::Const(ConstValue::I32(start_index)),
                stride: 1,
                element: ScalarType::I32,
            },
            lanes,
        },
    };
    push_node(nodes, kind)
}

fn push_node(nodes: &mut Vec<VirNode>, kind: VirNodeKind) -> Result<VirValueId, VirRejectReason> {
    let raw = u32::try_from(nodes.len()).map_err(|_| VirRejectReason::NodeLimitExceeded)?;
    let id = VirValueId(raw);
    nodes.push(VirNode { id, kind });
    Ok(id)
}

fn local_is_private_to_temp_store(
    function: &MirFunction,
    source_block: BasicBlockId,
    source_statement: usize,
    temp: LocalId,
) -> bool {
    for (block_id, block) in function.blocks.iter() {
        for (statement_index, statement) in block.statements.iter().enumerate() {
            let allowed_definition =
                block_id == source_block && statement_index == source_statement;
            let allowed_store = block_id == source_block && statement_index == source_statement + 1;
            if statement_mentions_local(statement, temp, allowed_definition, allowed_store) {
                return false;
            }
        }
        if terminator_mentions_local(&block.terminator, temp) {
            return false;
        }
    }
    true
}

fn statement_mentions_local(
    statement: &Statement,
    local: LocalId,
    allow_assignment_place: bool,
    allow_rvalue_copy: bool,
) -> bool {
    match statement {
        Statement::Assign { place, rvalue } => {
            if !allow_assignment_place && place_mentions_local(place, local) {
                return true;
            }
            rvalue_mentions_local(rvalue, local, allow_rvalue_copy)
        }
        Statement::Store { address, value, .. } => {
            operand_mentions_local(address, local, false)
                || operand_mentions_local(value, local, false)
        }
        Statement::StorePointer { place, value, .. } => {
            place_mentions_local(place, local) || operand_mentions_local(value, local, false)
        }
        Statement::ZeroInit { place, .. } => place_mentions_local(place, local),
    }
}

fn rvalue_mentions_local(rvalue: &Rvalue, local: LocalId, allow_copy: bool) -> bool {
    match rvalue {
        Rvalue::Use(operand) => operand_mentions_local(operand, local, allow_copy),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            operand_mentions_local(arg, local, false)
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            operand_mentions_local(lhs, local, false) || operand_mentions_local(rhs, local, false)
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) | Rvalue::LoadPointer { place, .. } => {
            place_mentions_local(place, local)
        }
    }
}

fn terminator_mentions_local(terminator: &Terminator, local: LocalId) -> bool {
    match terminator {
        Terminator::Goto(_) | Terminator::Unreachable => false,
        Terminator::SwitchBool { discr, .. } | Terminator::SwitchInt { discr, .. } => {
            operand_mentions_local(discr, local, false)
        }
        Terminator::Call {
            args, destination, ..
        } => {
            args.iter()
                .any(|arg| operand_mentions_local(arg, local, false))
                || destination
                    .as_ref()
                    .is_some_and(|place| place_mentions_local(place, local))
        }
        Terminator::Return(value) => value
            .as_ref()
            .is_some_and(|operand| operand_mentions_local(operand, local, false)),
    }
}

fn operand_mentions_local(operand: &Operand, local: LocalId, allow_exact_copy: bool) -> bool {
    match operand {
        Operand::Const(_) => false,
        Operand::Copy(place) => {
            if allow_exact_copy
                && matches!(place.as_ref(), Place::Local(candidate) if *candidate == local)
            {
                return false;
            }
            place_mentions_local(place, local)
        }
        Operand::Move(place) => place_mentions_local(place, local),
    }
}

fn place_mentions_local(place: &Place, local: LocalId) -> bool {
    match place {
        Place::Local(candidate) | Place::Deref(candidate) => *candidate == local,
        Place::Global(_) => false,
        Place::Index { base, index, .. } | Place::PointerIndex { base, index, .. } => {
            place_mentions_local(base, local) || operand_mentions_local(index, local, false)
        }
    }
}

fn indexed_global_const_i32(place: &Place) -> Option<(SymbolId, i32)> {
    let Place::Index {
        base,
        index: Operand::Const(ConstValue::I32(index)),
        stride: 1,
        element: ScalarType::I32,
    } = place
    else {
        return None;
    };
    let Place::Global(symbol) = base.as_ref() else {
        return None;
    };
    Some((*symbol, *index))
}

fn vector_binary_op(op: MirBinaryOp) -> Option<VectorBinaryOp> {
    match op {
        MirBinaryOp::Add => Some(VectorBinaryOp::Add),
        MirBinaryOp::Sub => Some(VectorBinaryOp::Sub),
        MirBinaryOp::Mul => Some(VectorBinaryOp::Mul),
        MirBinaryOp::BitAnd => Some(VectorBinaryOp::BitAnd),
        MirBinaryOp::BitOr => Some(VectorBinaryOp::BitOr),
        MirBinaryOp::BitXor => Some(VectorBinaryOp::BitXor),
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
        | MirBinaryOp::Shl
        | MirBinaryOp::Shr => None,
    }
}

pub fn admitted_vir_cost(cost: VirCost) -> bool {
    // PERF: The first VIR cost gate is intentionally structural. A legal
    // loop/SLP chunk must replace at least one scalar memory op plus arithmetic
    // with one vset and vector ops, and must stay below the 32-register RVV m1
    // data bank so GreedyRA can still reject real pressure later.
    cost.scalar_work >= 2 && cost.vector_registers < 32 && cost.vsetups == 1
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::target::BuiltinProfile;
    use crate::mir::LocalId;

    #[test]
    fn verifier_rejects_forward_value_use() {
        let plan = VirFunctionPlan {
            function: SymbolId::from_raw(0),
            producer: VirProducer::Loop { loop_id: 0 },
            vector_length: VirVectorLength::Scalable,
            tail: VirTail::ActiveMask,
            nodes: vec![VirNode {
                id: VirValueId(0),
                kind: VirNodeKind::BinaryI32 {
                    op: VectorBinaryOp::Add,
                    lhs: VirValueId(1),
                    rhs: VirValueId(1),
                },
            }],
            stores: vec![VirStore {
                kind: VirStoreKind::UnitStrideI32 {
                    place: Place::Global(SymbolId::from_raw(1)),
                    value: VirValueId(0),
                    memory_access: 0,
                },
            }],
        };
        assert_eq!(
            verify_vir_plan(&plan),
            Err(VirRejectReason::UnknownValue {
                value: VirValueId(1)
            })
        );
    }

    #[test]
    fn legalization_rejects_scalar_target_fail_closed() {
        let induction = LocalId::from_raw(0);
        let plan = VirFunctionPlan {
            function: SymbolId::from_raw(0),
            producer: VirProducer::Loop { loop_id: 0 },
            vector_length: VirVectorLength::Scalable,
            tail: VirTail::ActiveMask,
            nodes: vec![VirNode {
                id: VirValueId(0),
                kind: VirNodeKind::ScalarSplatI32 {
                    operand: Operand::Const(ConstValue::I32(1)),
                },
            }],
            stores: vec![VirStore {
                kind: VirStoreKind::UnitStrideI32 {
                    place: Place::Index {
                        base: Box::new(Place::Global(SymbolId::from_raw(1))),
                        index: Operand::Copy(Box::new(Place::Local(induction))),
                        stride: 1,
                        element: ScalarType::I32,
                    },
                    value: VirValueId(0),
                    memory_access: 0,
                },
            }],
        };
        let target = BuiltinProfile::ScalarRv64Gc
            .executable()
            .unwrap_or_else(|error| panic!("target validation failed: {error}"));
        assert_eq!(
            legalize_vir_plan(&target, &plan),
            Err(VirRejectReason::UnsupportedVectorType)
        );
    }

    #[test]
    fn pointer_load_counts_as_private_temp_use() {
        let local = LocalId::from_raw(3);
        let pointer_load = Rvalue::LoadPointer {
            place: Place::Deref(local),
            pointee: ScalarType::I32,
        };

        assert!(rvalue_mentions_local(&pointer_load, local, false));
    }

    #[test]
    fn pointer_store_counts_address_and_value_temp_uses() {
        let address = LocalId::from_raw(3);
        let value = LocalId::from_raw(4);
        let index = LocalId::from_raw(5);
        let pointer_store = Statement::StorePointer {
            place: Place::PointerIndex {
                base: Box::new(Place::Deref(address)),
                index: Operand::Copy(Box::new(Place::Local(index))),
                stride: 1,
                pointee: ScalarType::I32,
            },
            value: Operand::Copy(Box::new(Place::Local(value))),
            pointee: ScalarType::I32,
        };

        assert!(statement_mentions_local(
            &pointer_store,
            address,
            false,
            false
        ));
        assert!(statement_mentions_local(
            &pointer_store,
            value,
            false,
            false
        ));
        assert!(statement_mentions_local(
            &pointer_store,
            index,
            false,
            false
        ));
        assert!(!statement_mentions_local(
            &pointer_store,
            LocalId::from_raw(6),
            false,
            false
        ));
    }
}
