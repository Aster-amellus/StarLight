//! Owned MIR vector lowering recipes.
//!
//! [`VectorPlan`] is a legality sidecar over one immutable MIR snapshot. This
//! module consumes that sidecar immediately and builds an owned expression DAG
//! that downstream lowering can carry past MIR-to-SSA/LIR transitions without
//! dereferencing scalar statement indices again.

use std::collections::{BTreeMap, BTreeSet};

use crate::hir::{ConstValue, ScalarType, SymbolId};
use crate::mir::analysis::{
    LoopId, ScalarStatementRef, VectorAccessKind, VectorPlan, VectorScalarBoundaryProof,
};
use crate::mir::{
    BasicBlockId, LocalId, LocalKind, MirBinaryOp, MirFunction, MirType, Operand, Place, Rvalue,
    Statement,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VectorLoweringNodeId(u32);

impl VectorLoweringNodeId {
    pub fn raw(self) -> u32 {
        self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorBinaryOp {
    Add,
    Sub,
    Mul,
    BitAnd,
    BitOr,
    BitXor,
}

impl VectorBinaryOp {
    fn from_mir(op: MirBinaryOp) -> Option<Self> {
        match op {
            MirBinaryOp::Add => Some(Self::Add),
            MirBinaryOp::Sub => Some(Self::Sub),
            MirBinaryOp::Mul => Some(Self::Mul),
            MirBinaryOp::BitAnd => Some(Self::BitAnd),
            MirBinaryOp::BitOr => Some(Self::BitOr),
            MirBinaryOp::BitXor => Some(Self::BitXor),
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
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorLoweringRegion {
    blocks: Vec<BasicBlockId>,
    preheader: BasicBlockId,
    header: BasicBlockId,
    body: BasicBlockId,
    latch: BasicBlockId,
    exit: BasicBlockId,
}

impl VectorLoweringRegion {
    pub fn blocks(&self) -> &[BasicBlockId] {
        &self.blocks
    }

    pub fn preheader(&self) -> BasicBlockId {
        self.preheader
    }

    pub fn header(&self) -> BasicBlockId {
        self.header
    }

    pub fn body(&self) -> BasicBlockId {
        self.body
    }

    pub fn latch(&self) -> BasicBlockId {
        self.latch
    }

    pub fn exit(&self) -> BasicBlockId {
        self.exit
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VectorLoweringNodeKind {
    UnitStrideLoadI32 {
        place: Place,
        memory_access: usize,
    },
    ScalarSplatI32 {
        operand: Operand,
    },
    BinaryI32 {
        op: VectorBinaryOp,
        lhs: VectorLoweringNodeId,
        rhs: VectorLoweringNodeId,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorLoweringNode {
    id: VectorLoweringNodeId,
    kind: VectorLoweringNodeKind,
}

impl VectorLoweringNode {
    pub fn id(&self) -> VectorLoweringNodeId {
        self.id
    }

    pub fn kind(&self) -> &VectorLoweringNodeKind {
        &self.kind
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorLoweringStore {
    place: Place,
    value: VectorLoweringNodeId,
    memory_access: usize,
}

impl VectorLoweringStore {
    pub fn place(&self) -> &Place {
        &self.place
    }

    pub fn value(&self) -> VectorLoweringNodeId {
        self.value
    }

    pub fn memory_access(&self) -> usize {
        self.memory_access
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorLoweringPlan {
    function: SymbolId,
    loop_id: LoopId,
    region: VectorLoweringRegion,
    trip_start: i32,
    trip_bound: Operand,
    induction: LocalId,
    nodes: Vec<VectorLoweringNode>,
    stores: Vec<VectorLoweringStore>,
}

impl VectorLoweringPlan {
    pub fn function(&self) -> SymbolId {
        self.function
    }

    pub fn loop_id(&self) -> LoopId {
        self.loop_id
    }

    pub fn region(&self) -> &VectorLoweringRegion {
        &self.region
    }

    pub fn trip_start(&self) -> i32 {
        self.trip_start
    }

    pub fn trip_bound(&self) -> &Operand {
        &self.trip_bound
    }

    pub fn induction(&self) -> LocalId {
        self.induction
    }

    pub fn nodes(&self) -> &[VectorLoweringNode] {
        &self.nodes
    }

    pub fn stores(&self) -> &[VectorLoweringStore] {
        &self.stores
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VectorLoweringRejectReason {
    MissingStatement {
        site: ScalarStatementRef,
    },
    UnsupportedStatement {
        site: ScalarStatementRef,
    },
    UnsupportedOutput {
        site: ScalarStatementRef,
    },
    UnsupportedRvalue {
        site: ScalarStatementRef,
    },
    UnsupportedOperand {
        site: ScalarStatementRef,
    },
    UnsupportedBinaryOp {
        site: ScalarStatementRef,
        op: MirBinaryOp,
    },
    UnsupportedType {
        site: ScalarStatementRef,
    },
    UnsupportedPlace {
        site: ScalarStatementRef,
    },
    UndefinedTemp {
        site: ScalarStatementRef,
        local: LocalId,
    },
    CyclicTemp {
        site: ScalarStatementRef,
        local: LocalId,
    },
    DuplicateTempDefinition {
        site: ScalarStatementRef,
        local: LocalId,
    },
    MemoryAccessMismatch {
        site: ScalarStatementRef,
    },
    UnconsumedMemoryAccess {
        access: usize,
    },
    UnconsumedWorkStatement {
        site: ScalarStatementRef,
    },
    NodeLimitExceeded,
}

pub fn build_vector_lowering_plan(
    function: &MirFunction,
    plan: &VectorPlan,
) -> Result<VectorLoweringPlan, VectorLoweringRejectReason> {
    let mut builder = LoweringBuilder::new(function, plan);
    builder.build()
}

struct LoweringBuilder<'a> {
    function: &'a MirFunction,
    plan: &'a VectorPlan,
    nodes: Vec<VectorLoweringNode>,
    stores: Vec<VectorLoweringStore>,
    local_defs: BTreeMap<LocalId, LocalDefinition>,
    visiting: BTreeSet<LocalId>,
    used_accesses: Vec<bool>,
}

#[derive(Debug, Clone, Copy)]
struct LocalDefinition {
    site: ScalarStatementRef,
    node: VectorLoweringNodeId,
    used: bool,
}

impl<'a> LoweringBuilder<'a> {
    fn new(function: &'a MirFunction, plan: &'a VectorPlan) -> Self {
        Self {
            function,
            plan,
            nodes: Vec::new(),
            stores: Vec::new(),
            local_defs: BTreeMap::new(),
            visiting: BTreeSet::new(),
            used_accesses: vec![false; plan.accesses().len()],
        }
    }

    fn build(&mut self) -> Result<VectorLoweringPlan, VectorLoweringRejectReason> {
        for site in self.plan.scalar_region().work() {
            let statement = self.statement(*site)?.clone();
            match &statement {
                Statement::Assign { place, rvalue } => {
                    self.lower_assign(*site, place, rvalue)?;
                }
                Statement::Store { .. }
                | Statement::StorePointer { .. }
                | Statement::ZeroInit { .. } => {
                    return Err(VectorLoweringRejectReason::UnsupportedStatement { site: *site });
                }
            }
        }

        for (index, used) in self.used_accesses.iter().copied().enumerate() {
            if !used {
                return Err(VectorLoweringRejectReason::UnconsumedMemoryAccess { access: index });
            }
        }
        for def in self.local_defs.values() {
            if !def.used {
                return Err(VectorLoweringRejectReason::UnconsumedWorkStatement { site: def.site });
            }
        }

        Ok(VectorLoweringPlan {
            function: self.function.symbol,
            loop_id: self.plan.loop_id(),
            region: VectorLoweringRegion {
                blocks: self.plan.scalar_region().blocks().to_vec(),
                preheader: self.plan.scalar_region().preheader(),
                header: self.plan.scalar_region().header(),
                body: self.plan.scalar_region().body(),
                latch: self.plan.scalar_region().latch(),
                exit: self.plan.scalar_region().exit(),
            },
            trip_start: self.plan.iteration_space().trip().start(),
            trip_bound: self.plan.iteration_space().trip().exclusive_bound().clone(),
            induction: self.plan.scev_proof().induction(),
            nodes: std::mem::take(&mut self.nodes),
            stores: std::mem::take(&mut self.stores),
        })
    }

    fn statement(
        &self,
        site: ScalarStatementRef,
    ) -> Result<&Statement, VectorLoweringRejectReason> {
        self.function
            .blocks
            .get(site.block)
            .and_then(|block| block.statements.get(site.statement))
            .ok_or(VectorLoweringRejectReason::MissingStatement { site })
    }

    fn lower_assign(
        &mut self,
        site: ScalarStatementRef,
        place: &Place,
        rvalue: &Rvalue,
    ) -> Result<(), VectorLoweringRejectReason> {
        if let Some(local) = local_place(place) {
            if self.local_defs.contains_key(&local) {
                return Err(VectorLoweringRejectReason::DuplicateTempDefinition { site, local });
            }
            self.visiting.insert(local);
            let node = self.lower_rvalue(site, rvalue)?;
            self.visiting.remove(&local);
            self.local_defs.insert(
                local,
                LocalDefinition {
                    site,
                    node,
                    used: false,
                },
            );
            return Ok(());
        }

        if !unit_stride_i32_place(place, self.plan.scev_proof().induction()) {
            return Err(VectorLoweringRejectReason::UnsupportedOutput { site });
        }
        let value = self.lower_rvalue(site, rvalue)?;
        let access = self.match_access(site, VectorAccessKind::Write, place)?;
        self.stores.push(VectorLoweringStore {
            place: place.clone(),
            value,
            memory_access: access,
        });
        Ok(())
    }

    fn lower_rvalue(
        &mut self,
        site: ScalarStatementRef,
        rvalue: &Rvalue,
    ) -> Result<VectorLoweringNodeId, VectorLoweringRejectReason> {
        match rvalue {
            Rvalue::Use(operand) => self.lower_operand(site, operand),
            Rvalue::Binary { op, lhs, rhs, ty } => {
                if *ty != ScalarType::I32 {
                    return Err(VectorLoweringRejectReason::UnsupportedType { site });
                }
                let op = VectorBinaryOp::from_mir(*op)
                    .ok_or(VectorLoweringRejectReason::UnsupportedBinaryOp { site, op: *op })?;
                let lhs = self.lower_operand(site, lhs)?;
                let rhs = self.lower_operand(site, rhs)?;
                self.push_node(VectorLoweringNodeKind::BinaryI32 { op, lhs, rhs })
            }
            Rvalue::Unary { .. }
            | Rvalue::Cast { .. }
            | Rvalue::AddressOf(_)
            | Rvalue::Load(_)
            | Rvalue::LoadPointer { .. } => {
                Err(VectorLoweringRejectReason::UnsupportedRvalue { site })
            }
        }
    }

    fn lower_operand(
        &mut self,
        site: ScalarStatementRef,
        operand: &Operand,
    ) -> Result<VectorLoweringNodeId, VectorLoweringRejectReason> {
        match operand {
            Operand::Const(ConstValue::I32(_)) => {
                self.push_node(VectorLoweringNodeKind::ScalarSplatI32 {
                    operand: operand.clone(),
                })
            }
            Operand::Const(
                ConstValue::F32(_) | ConstValue::F64(_) | ConstValue::Integer { .. },
            )
            | Operand::Move(_) => Err(VectorLoweringRejectReason::UnsupportedOperand { site }),
            Operand::Copy(place) => self.lower_copy_operand(site, place, operand),
        }
    }

    fn lower_copy_operand(
        &mut self,
        site: ScalarStatementRef,
        place: &Place,
        operand: &Operand,
    ) -> Result<VectorLoweringNodeId, VectorLoweringRejectReason> {
        if unit_stride_i32_place(place, self.plan.scev_proof().induction()) {
            let access = self.match_access(site, VectorAccessKind::Read, place)?;
            return self.push_node(VectorLoweringNodeKind::UnitStrideLoadI32 {
                place: place.clone(),
                memory_access: access,
            });
        }

        let Some(local) = local_place(place) else {
            return Err(VectorLoweringRejectReason::UnsupportedPlace { site });
        };
        if self.visiting.contains(&local) {
            return Err(VectorLoweringRejectReason::CyclicTemp { site, local });
        }
        if let Some(def) = self.local_defs.get_mut(&local) {
            def.used = true;
            return Ok(def.node);
        }
        if local == self.plan.scev_proof().induction() {
            return Err(VectorLoweringRejectReason::UnsupportedOperand { site });
        }
        if !stable_splat_operand(
            self.function,
            self.plan.scalar_boundary_proof(),
            local,
            operand,
        ) {
            return Err(VectorLoweringRejectReason::UndefinedTemp { site, local });
        }
        self.push_node(VectorLoweringNodeKind::ScalarSplatI32 {
            operand: operand.clone(),
        })
    }

    fn match_access(
        &mut self,
        site: ScalarStatementRef,
        kind: VectorAccessKind,
        place: &Place,
    ) -> Result<usize, VectorLoweringRejectReason> {
        let mut matched = None;
        for (index, access) in self.plan.accesses().iter().enumerate() {
            if self.used_accesses[index]
                || access.site() != site
                || access.kind() != kind
                || access.place() != place
                || access.lane_stride() != 1
            {
                continue;
            }
            if matched.is_some() {
                return Err(VectorLoweringRejectReason::MemoryAccessMismatch { site });
            }
            matched = Some(index);
        }
        let Some(index) = matched else {
            return Err(VectorLoweringRejectReason::MemoryAccessMismatch { site });
        };
        self.used_accesses[index] = true;
        Ok(index)
    }

    fn push_node(
        &mut self,
        kind: VectorLoweringNodeKind,
    ) -> Result<VectorLoweringNodeId, VectorLoweringRejectReason> {
        let raw = u32::try_from(self.nodes.len())
            .map_err(|_| VectorLoweringRejectReason::NodeLimitExceeded)?;
        let id = VectorLoweringNodeId(raw);
        self.nodes.push(VectorLoweringNode { id, kind });
        Ok(id)
    }
}

fn local_place(place: &Place) -> Option<LocalId> {
    match place {
        Place::Local(local) => Some(*local),
        Place::Global(_) | Place::Deref(_) | Place::Index { .. } | Place::PointerIndex { .. } => {
            None
        }
    }
}

fn unit_stride_i32_place(place: &Place, induction: LocalId) -> bool {
    matches!(
        place,
        Place::Index {
            index: Operand::Copy(index_place),
            stride: 1,
            element: ScalarType::I32,
            ..
        } if matches!(index_place.as_ref(), Place::Local(local) if *local == induction)
    )
}

fn stable_splat_operand(
    function: &MirFunction,
    boundary: &VectorScalarBoundaryProof,
    local: LocalId,
    operand: &Operand,
) -> bool {
    if boundary.carried().contains(&local) || boundary.outputs().contains(&local) {
        return false;
    }
    let Some(decl) = function.locals.get(local) else {
        return false;
    };
    matches!(operand, Operand::Copy(_))
        && decl.ty == MirType::I32
        && matches!(decl.kind, LocalKind::Param | LocalKind::Source)
}
