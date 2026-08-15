//! Target-neutral vector IR shared by loop and SLP producers.
//!
//! VIR is the boundary between MIR legality and target lowering. Producers may
//! describe loop chunks or straight-line SLP packs, but target adapters consume
//! only verified and legalized [`VirExecutablePlan`] values derived from a
//! validated [`crate::codegen::target::ExecutableSpec`].

use crate::codegen::target::{ExecutableSpec, TargetProfile};
use crate::codegen::vector::{ElementWidth, Lmul, TailPolicy, VectorMemoryMode, VectorOperation};
use crate::hir::{ConstValue, ScalarType, SymbolId};
use crate::mir::analysis::{
    ScalarStatementRef, VectorBinaryOp, VectorLoweringNodeKind, VectorLoweringPlan,
};
use crate::mir::{BasicBlockId, MirBinaryOp, MirFunction, Operand, Place, Rvalue, Statement};

const MIN_SLP_LANES: u8 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VirProducer {
    Loop {
        loop_id: usize,
    },
    Slp {
        block: BasicBlockId,
        first_statement: usize,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VirVectorLength {
    Scalable,
    Fixed { lanes: u8 },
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
        lanes: u8,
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
        lanes: u8,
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
    InvalidLaneCount { lanes: u8 },
    UnsupportedProducer,
    UnsupportedTargetProfile,
    UnsupportedVectorType,
    UnsupportedTailPolicy,
    UnsupportedMemoryMode,
    MissingCapability(VectorOperation),
    UnsupportedSlpStatement { site: ScalarStatementRef },
    UnsupportedSlpShape { block: BasicBlockId },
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
            VirNodeKind::SlpUnitStrideLoadI32 { lanes, .. } => require_slp_lanes(*lanes)?,
            VirNodeKind::UnitStrideLoadI32 { .. } | VirNodeKind::ScalarSplatI32 { .. } => {}
        }
    }
    for store in &plan.stores {
        match &store.kind {
            VirStoreKind::UnitStrideI32 { value, .. } => {
                require_defined(*value, plan.nodes.len() as u32)?;
            }
            VirStoreKind::SlpUnitStrideI32 { value, lanes, .. } => {
                require_slp_lanes(*lanes)?;
                require_defined(*value, plan.nodes.len() as u32)?;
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
    match target.profile() {
        TargetProfile::Rvv10Fixed | TargetProfile::Rvv10Scalable => {}
        TargetProfile::ScalarRv64Gc | TargetProfile::CustomPredicated { .. } => {
            return Err(VirRejectReason::UnsupportedTargetProfile);
        }
    }
    if !target.supports_vector_type(ElementWidth::Bits32, Lmul::One) {
        return Err(VirRejectReason::UnsupportedVectorType);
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
            let Some(seed) = SlpStatement::parse(block_id, index, &block.statements[index]) else {
                index += 1;
                continue;
            };
            let mut lanes = 1u8;
            while index + usize::from(lanes) < block.statements.len() {
                let next_index = index + usize::from(lanes);
                let Some(next) =
                    SlpStatement::parse(block_id, next_index, &block.statements[next_index])
                else {
                    break;
                };
                if !seed.extends(&next, lanes) {
                    break;
                }
                lanes += 1;
            }
            if lanes >= MIN_SLP_LANES {
                if let Ok(plan) = seed.into_plan(function.symbol, lanes) {
                    slices.push(plan);
                }
            }
            index += usize::from(lanes);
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

fn require_slp_lanes(lanes: u8) -> Result<(), VirRejectReason> {
    if lanes >= MIN_SLP_LANES {
        Ok(())
    } else {
        Err(VirRejectReason::InvalidLaneCount { lanes })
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
    output: SymbolId,
    index: i32,
    op: VectorBinaryOp,
    lhs: SlpOperand,
    rhs: SlpOperand,
    output_place: Place,
}

impl SlpStatement {
    fn parse(block: BasicBlockId, statement: usize, stmt: &Statement) -> Option<Self> {
        let Statement::Assign { place, rvalue } = stmt else {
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
            output,
            index,
            op: vector_binary_op(*op)?,
            lhs: SlpOperand::parse(lhs, index)?,
            rhs: SlpOperand::parse(rhs, index)?,
            output_place: place.clone(),
        })
    }

    fn extends(&self, next: &Self, offset: u8) -> bool {
        self.output == next.output
            && self.index + i32::from(offset) == next.index
            && self.op == next.op
            && self.lhs.same_stream(&next.lhs, self.index, next.index)
            && self.rhs.same_stream(&next.rhs, self.index, next.index)
    }

    fn into_plan(self, function: SymbolId, lanes: u8) -> Result<VirFunctionPlan, VirRejectReason> {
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
            Operand::Const(ConstValue::F32(_)) | Operand::Move(_) => None,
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
    lanes: u8,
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
                    place: Place::Global(SymbolId::from_raw(1)),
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
            Err(VirRejectReason::UnsupportedTargetProfile)
        );
    }
}
