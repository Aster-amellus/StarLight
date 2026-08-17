use std::collections::HashMap;

use super::liveness::collect_inst_accesses;
use super::sched_model::{InstructionSchedClass, MachineSchedModel, SchedModelError};
use super::{MachineInst, MachineOpcode, MachineOperand, MachineReg, MachineRegAccess, RvOpcode};
use crate::codegen::riscv::machine::ir::MachineMemoryObject;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct SchedNodeId(pub(crate) usize);

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SchedNode {
    pub(crate) id: SchedNodeId,
    pub(crate) original_index: usize,
    pub(crate) class: InstructionSchedClass,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum SchedEdgeKind {
    Data,
    Anti,
    Output,
    Memory,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SchedEdgeReason {
    Register(MachineReg),
    UnknownMemory,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SchedEdge {
    pub(crate) source: SchedNodeId,
    pub(crate) sink: SchedNodeId,
    pub(crate) kind: SchedEdgeKind,
    pub(crate) latency: u32,
    pub(crate) iteration_distance: u32,
    pub(crate) reason: SchedEdgeReason,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ScheduleDag {
    pub(crate) nodes: Vec<SchedNode>,
    pub(crate) edges: Vec<SchedEdge>,
    pub(crate) is_loop: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ScheduleDagError {
    Model(SchedModelError),
    EmptyRegion,
    InvalidNode(SchedNodeId),
    ZeroDistanceSelfEdge(SchedNodeId),
    UnexpectedLoopDistance,
    DistanceZeroCycle,
    IncompleteDependences,
}

impl From<SchedModelError> for ScheduleDagError {
    fn from(error: SchedModelError) -> Self {
        Self::Model(error)
    }
}

#[derive(Debug, Clone, Default)]
struct RegAccesses {
    uses: Vec<MachineReg>,
    defs: Vec<MachineReg>,
}

#[derive(Debug, Clone, Copy)]
struct MemoryAccess {
    node: usize,
    writes: bool,
    base: Option<MachineReg>,
    offset: i64,
    width: i64,
    memory_object: Option<MachineMemoryObject>,
}

impl ScheduleDag {
    #[cfg(test)]
    pub(crate) fn build_region(
        insts: &[MachineInst],
        model: &MachineSchedModel,
    ) -> Result<Self, ScheduleDagError> {
        Self::build(insts, model, false)
    }

    pub(crate) fn build_loop(
        insts: &[MachineInst],
        model: &MachineSchedModel,
    ) -> Result<Self, ScheduleDagError> {
        Self::build(insts, model, true)
    }

    fn build(
        insts: &[MachineInst],
        model: &MachineSchedModel,
        is_loop: bool,
    ) -> Result<Self, ScheduleDagError> {
        if insts.is_empty() {
            return Err(ScheduleDagError::EmptyRegion);
        }
        model.validate()?;
        let mut nodes = Vec::with_capacity(insts.len());
        let mut accesses = Vec::with_capacity(insts.len());
        for (index, inst) in insts.iter().enumerate() {
            nodes.push(SchedNode {
                id: SchedNodeId(index),
                original_index: index,
                class: model.class(inst)?,
            });
            accesses.push(reg_accesses(inst));
        }
        let mut dag = Self {
            nodes,
            edges: Vec::new(),
            is_loop,
        };
        if is_loop {
            dag.build_loop_register_edges(&accesses);
        } else {
            dag.build_region_register_edges(&accesses);
        }
        dag.build_memory_edges(insts);
        dag.sort_edges();
        dag.verify()?;
        Ok(dag)
    }

    pub(crate) fn verify(&self) -> Result<(), ScheduleDagError> {
        for (index, node) in self.nodes.iter().enumerate() {
            if node.id != SchedNodeId(index) || node.original_index != index {
                return Err(ScheduleDagError::InvalidNode(node.id));
            }
        }
        for edge in &self.edges {
            if edge.source.0 >= self.nodes.len() || edge.sink.0 >= self.nodes.len() {
                return Err(ScheduleDagError::InvalidNode(
                    if edge.source.0 >= self.nodes.len() {
                        edge.source
                    } else {
                        edge.sink
                    },
                ));
            }
            if edge.source == edge.sink && edge.iteration_distance == 0 {
                return Err(ScheduleDagError::ZeroDistanceSelfEdge(edge.source));
            }
            if !self.is_loop && edge.iteration_distance != 0 {
                return Err(ScheduleDagError::UnexpectedLoopDistance);
            }
        }
        if has_distance_zero_cycle(self.nodes.len(), &self.edges) {
            return Err(ScheduleDagError::DistanceZeroCycle);
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn verify_complete(
        &self,
        insts: &[MachineInst],
        model: &MachineSchedModel,
    ) -> Result<(), ScheduleDagError> {
        let rebuilt = Self::build(insts, model, self.is_loop)?;
        if *self != rebuilt {
            return Err(ScheduleDagError::IncompleteDependences);
        }
        Ok(())
    }

    fn build_region_register_edges(&mut self, accesses: &[RegAccesses]) {
        let registers = distinct_registers(accesses);
        for reg in registers {
            let mut last_def = None;
            let mut uses_since_def = Vec::new();
            for (index, access) in accesses.iter().enumerate() {
                let node = SchedNodeId(index);
                if access.uses.contains(&reg) {
                    if let Some(definition) = last_def {
                        self.add_edge(definition, node, SchedEdgeKind::Data, reg, 0);
                    }
                    uses_since_def.push(node);
                }
                if access.defs.contains(&reg) {
                    if let Some(definition) = last_def {
                        self.add_edge(definition, node, SchedEdgeKind::Output, reg, 0);
                    }
                    for use_node in uses_since_def.drain(..) {
                        if use_node != node {
                            self.add_edge(use_node, node, SchedEdgeKind::Anti, reg, 0);
                        }
                    }
                    last_def = Some(node);
                }
            }
        }
    }

    fn build_loop_register_edges(&mut self, accesses: &[RegAccesses]) {
        for reg in distinct_registers(accesses) {
            let definitions = accesses
                .iter()
                .enumerate()
                .filter_map(|(index, access)| access.defs.contains(&reg).then_some(index))
                .collect::<Vec<_>>();
            if definitions.is_empty() {
                continue;
            }
            for (use_index, access) in accesses.iter().enumerate() {
                if !access.uses.contains(&reg) {
                    continue;
                }
                let (definition, distance) = preceding_cyclic(&definitions, use_index);
                self.add_edge(
                    SchedNodeId(definition),
                    SchedNodeId(use_index),
                    SchedEdgeKind::Data,
                    reg,
                    distance,
                );
            }
        }
    }

    fn build_memory_edges(&mut self, insts: &[MachineInst]) {
        let memory = insts
            .iter()
            .enumerate()
            .filter_map(|(index, inst)| memory_access(index, inst))
            .collect::<Vec<_>>();
        let strides = loop_strides(insts);
        for (position, earlier) in memory.iter().copied().enumerate() {
            for later in memory.iter().copied().skip(position + 1) {
                if !earlier.writes && !later.writes {
                    continue;
                }
                if let (Some(lhs), Some(rhs)) = (earlier.memory_object, later.memory_object) {
                    if lhs != rhs {
                        continue;
                    }
                }
                if memory_may_alias_same_iteration(earlier, later, &strides) {
                    self.add_memory_edge(earlier.node, later.node, 0);
                }
            }
        }
        if !self.is_loop {
            return;
        }
        for source in &memory {
            for sink in &memory {
                if !source.writes && !sink.writes {
                    continue;
                }
                if let (Some(lhs), Some(rhs)) = (source.memory_object, sink.memory_object) {
                    if lhs != rhs {
                        continue;
                    }
                }
                match affine_alias_distances(*source, *sink, &strides) {
                    Some(distances) => {
                        for distance in distances {
                            self.add_memory_edge(source.node, sink.node, distance);
                        }
                    }
                    None => self.add_memory_edge(source.node, sink.node, 1),
                }
            }
        }
    }

    fn add_edge(
        &mut self,
        source: SchedNodeId,
        sink: SchedNodeId,
        kind: SchedEdgeKind,
        reg: MachineReg,
        iteration_distance: u32,
    ) {
        let latency = match kind {
            SchedEdgeKind::Data => self.nodes[source.0].class.latency,
            SchedEdgeKind::Anti | SchedEdgeKind::Output | SchedEdgeKind::Memory => 0,
        };
        self.insert_edge(SchedEdge {
            source,
            sink,
            kind,
            latency,
            iteration_distance,
            reason: SchedEdgeReason::Register(reg),
        });
    }

    fn add_memory_edge(&mut self, source: usize, sink: usize, iteration_distance: u32) {
        self.insert_edge(SchedEdge {
            source: SchedNodeId(source),
            sink: SchedNodeId(sink),
            kind: SchedEdgeKind::Memory,
            // Unknown-alias memory operations must remain in strict program
            // order. A zero-cycle constraint would let the cyclic edge from a
            // later operation in iteration i to an earlier operation in i+1
            // tie in one modulo slot; the emitted tie-break order would then
            // put the earlier static instruction first and reverse the required
            // dynamic order.
            latency: 1,
            iteration_distance,
            reason: SchedEdgeReason::UnknownMemory,
        });
    }

    fn insert_edge(&mut self, edge: SchedEdge) {
        if !self.edges.contains(&edge) {
            self.edges.push(edge);
        }
    }

    fn sort_edges(&mut self) {
        self.edges
            .sort_by_key(|edge| (edge.source, edge.sink, edge.kind, edge.iteration_distance));
    }
}

fn reg_accesses(inst: &MachineInst) -> RegAccesses {
    let mut result = RegAccesses::default();
    for access in collect_inst_accesses(inst) {
        match access {
            MachineRegAccess::Use(vreg) => push_unique(&mut result.uses, MachineReg::virt(vreg)),
            MachineRegAccess::Def(vreg) => push_unique(&mut result.defs, MachineReg::virt(vreg)),
            MachineRegAccess::FixedUse(reg) => {
                push_unique(&mut result.uses, MachineReg::phys(reg));
            }
            MachineRegAccess::FixedDef(reg) => {
                push_unique(&mut result.defs, MachineReg::phys(reg));
            }
        }
    }
    result
}

fn push_unique(registers: &mut Vec<MachineReg>, reg: MachineReg) {
    if !registers.contains(&reg) {
        registers.push(reg);
    }
}

fn distinct_registers(accesses: &[RegAccesses]) -> Vec<MachineReg> {
    let mut registers = Vec::new();
    for access in accesses {
        for reg in access.uses.iter().chain(&access.defs).copied() {
            push_unique(&mut registers, reg);
        }
    }
    registers
}

fn preceding_cyclic(definitions: &[usize], use_index: usize) -> (usize, u32) {
    if let Some(definition) = definitions
        .iter()
        .rev()
        .copied()
        .find(|definition| *definition < use_index)
    {
        (definition, 0)
    } else {
        (definitions[definitions.len() - 1], 1)
    }
}

fn has_distance_zero_cycle(node_count: usize, edges: &[SchedEdge]) -> bool {
    let mut indegree = vec![0usize; node_count];
    let mut successors = vec![Vec::new(); node_count];
    for edge in edges.iter().filter(|edge| edge.iteration_distance == 0) {
        indegree[edge.sink.0] += 1;
        successors[edge.source.0].push(edge.sink.0);
    }
    let mut ready = indegree
        .iter()
        .enumerate()
        .filter_map(|(index, count)| (*count == 0).then_some(index))
        .collect::<Vec<_>>();
    let mut visited = 0usize;
    while let Some(node) = ready.pop() {
        visited += 1;
        for successor in &successors[node] {
            indegree[*successor] -= 1;
            if indegree[*successor] == 0 {
                ready.push(*successor);
            }
        }
    }
    visited != node_count
}

fn memory_access(node: usize, inst: &MachineInst) -> Option<MemoryAccess> {
    if !inst.may_load() && !inst.may_store() {
        return None;
    }
    let writes = inst.may_store();
    let Some((width, base_index, offset_index)) = (match inst.opcode {
        MachineOpcode::Rv(RvOpcode::Lb | RvOpcode::Lbu) => Some((1, 1, 2)),
        MachineOpcode::Rv(RvOpcode::Lh | RvOpcode::Lhu) => Some((2, 1, 2)),
        MachineOpcode::Rv(RvOpcode::Lw | RvOpcode::Lwu) => Some((4, 1, 2)),
        MachineOpcode::Rv(RvOpcode::Ld) => Some((8, 1, 2)),
        MachineOpcode::Rv(RvOpcode::Sb) => Some((1, 1, 2)),
        MachineOpcode::Rv(RvOpcode::Sh) => Some((2, 1, 2)),
        MachineOpcode::Rv(RvOpcode::Sw) => Some((4, 1, 2)),
        MachineOpcode::Rv(RvOpcode::Sd) => Some((8, 1, 2)),
        _ => None,
    }) else {
        return Some(MemoryAccess {
            node,
            writes,
            base: None,
            offset: 0,
            width: 1,
            memory_object: inst.memory_object,
        });
    };
    let (Some(MachineOperand::Reg(base)), Some(MachineOperand::Imm(offset))) = (
        inst.operands.get(base_index),
        inst.operands.get(offset_index),
    ) else {
        return Some(MemoryAccess {
            node,
            writes,
            base: None,
            offset: 0,
            width: 1,
            memory_object: inst.memory_object,
        });
    };
    Some(MemoryAccess {
        node,
        writes,
        base: Some(*base),
        offset: *offset,
        width,
        memory_object: inst.memory_object,
    })
}

fn loop_strides(insts: &[MachineInst]) -> HashMap<MachineReg, i64> {
    let mut definitions = HashMap::<MachineReg, Vec<&MachineInst>>::new();
    for inst in insts {
        for access in collect_inst_accesses(inst) {
            let register = match access {
                MachineRegAccess::Def(vreg) => MachineReg::virt(vreg),
                MachineRegAccess::FixedDef(reg) => MachineReg::phys(reg),
                MachineRegAccess::Use(_) | MachineRegAccess::FixedUse(_) => continue,
            };
            definitions.entry(register).or_default().push(inst);
        }
    }
    let mut strides = HashMap::new();
    for (register, defs) in definitions {
        let [definition] = defs.as_slice() else {
            continue;
        };
        let (
            MachineOpcode::Rv(RvOpcode::Addi),
            [
                MachineOperand::Reg(destination),
                MachineOperand::Reg(source),
                MachineOperand::Imm(step),
            ],
        ) = (definition.opcode, definition.operands.as_slice())
        else {
            continue;
        };
        if *destination == register && *source == register && *step > 0 {
            strides.insert(register, *step);
        }
    }
    strides
}

fn memory_may_alias_same_iteration(
    lhs: MemoryAccess,
    rhs: MemoryAccess,
    strides: &HashMap<MachineReg, i64>,
) -> bool {
    let (Some(lhs_base), Some(rhs_base)) = (lhs.base, rhs.base) else {
        return true;
    };
    if lhs_base != rhs_base || !strides.contains_key(&lhs_base) {
        return true;
    }
    byte_ranges_overlap(lhs.offset, lhs.width, rhs.offset, rhs.width)
}

fn affine_alias_distances(
    source: MemoryAccess,
    sink: MemoryAccess,
    strides: &HashMap<MachineReg, i64>,
) -> Option<Vec<u32>> {
    let (Some(source_base), Some(sink_base)) = (source.base, sink.base) else {
        return None;
    };
    if source_base != sink_base {
        return None;
    }
    let step = i128::from(*strides.get(&source_base)?);
    let source_start = i128::from(source.offset);
    let source_end = source_start.checked_add(i128::from(source.width))?;
    let sink_start = i128::from(sink.offset);
    let sink_width = i128::from(sink.width);

    let first = ((source_start - sink_width - sink_start).div_euclid(step) + 1).max(1);
    let last = ceil_div_i128(source_end - sink_start, step) - 1;
    if first > last {
        return Some(Vec::new());
    }
    let mut distances = Vec::new();
    for distance in first..=last {
        distances.push(u32::try_from(distance).ok()?);
    }
    Some(distances)
}

fn byte_ranges_overlap(lhs: i64, lhs_width: i64, rhs: i64, rhs_width: i64) -> bool {
    let lhs = i128::from(lhs);
    let rhs = i128::from(rhs);
    lhs < rhs + i128::from(rhs_width) && rhs < lhs + i128::from(lhs_width)
}

fn ceil_div_i128(numerator: i128, denominator: i128) -> i128 {
    -((-numerator).div_euclid(denominator))
}

#[cfg(test)]
mod tests {
    use super::{SchedEdgeKind, ScheduleDag};
    use crate::codegen::riscv::machine::sched_model::MachineSchedModel;
    use crate::codegen::riscv::machine::{
        MachineFrameObjectId, MachineFunction, MachineInst, MachineOpcode, MachineOperand,
        MachineReg, RvOpcode,
    };
    use crate::hir::symbol::SymbolId;

    #[test]
    fn loop_dag_records_two_address_recurrence_distance() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "recurrence");
        let accumulator =
            function.add_vreg(crate::codegen::riscv::machine::RegClass::Int, None, None);
        let inst = MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addi),
            vec![
                MachineOperand::reg(MachineReg::virt(accumulator)),
                MachineOperand::reg(MachineReg::virt(accumulator)),
                MachineOperand::imm(1),
            ],
        );
        let model = MachineSchedModel::behavior_preserving();
        let dag = ScheduleDag::build_loop(&[inst], &model).assert_ok();
        assert!(dag.edges.iter().any(|edge| {
            edge.kind == SchedEdgeKind::Data
                && edge.source == edge.sink
                && edge.iteration_distance == 1
                && edge.latency == 1
        }));
    }

    #[test]
    fn local_dag_keeps_unknown_store_order() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "memory");
        let base = function.add_vreg(crate::codegen::riscv::machine::RegClass::Int, None, None);
        let value = function.add_vreg(crate::codegen::riscv::machine::RegClass::Int, None, None);
        let store = |offset| {
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Sw),
                vec![
                    MachineOperand::reg(MachineReg::virt(value)),
                    MachineOperand::reg(MachineReg::virt(base)),
                    MachineOperand::imm(offset),
                ],
            )
        };
        let model = MachineSchedModel::behavior_preserving();
        let dag = ScheduleDag::build_region(&[store(0), store(4)], &model).assert_ok();
        assert!(dag.edges.iter().any(|edge| {
            edge.kind == SchedEdgeKind::Memory
                && edge.source.0 == 0
                && edge.sink.0 == 1
                && edge.iteration_distance == 0
                && edge.latency == 1
        }));
        assert!(dag.verify_complete(&[store(0), store(4)], &model).is_ok());
    }

    #[test]
    fn local_dag_skips_memory_edges_for_known_different_objects() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "memory-objects");
        let base = function.add_vreg(crate::codegen::riscv::machine::RegClass::Int, None, None);
        let value = function.add_vreg(crate::codegen::riscv::machine::RegClass::Int, None, None);
        let first = function.add_frame_object(16, 8, Some("first".into()));
        let second = function.add_frame_object(16, 8, Some("second".into()));
        let store = |base: crate::codegen::riscv::machine::MachineVRegId,
                     value: crate::codegen::riscv::machine::MachineVRegId,
                     object: Option<MachineFrameObjectId>| {
            let mut inst = MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Sw),
                vec![
                    MachineOperand::reg(MachineReg::virt(value)),
                    MachineOperand::reg(MachineReg::virt(base)),
                    MachineOperand::imm(0),
                ],
            );
            if let Some(frame) = object {
                inst = inst.with_memory_object(Some(
                    crate::codegen::riscv::machine::ir::MachineMemoryObject::Frame(frame),
                ));
            }
            inst
        };
        let model = MachineSchedModel::behavior_preserving();
        let dag = ScheduleDag::build_region(
            &[
                store(base, value, Some(first)),
                store(base, value, Some(second)),
            ],
            &model,
        )
        .assert_ok();
        assert!(
            !dag.edges
                .iter()
                .any(|edge| edge.kind == SchedEdgeKind::Memory)
        );
    }

    #[test]
    fn loop_dag_keeps_cross_iteration_store_order_strict() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "loop-memory");
        let base = function.add_vreg(crate::codegen::riscv::machine::RegClass::Int, None, None);
        let value = function.add_vreg(crate::codegen::riscv::machine::RegClass::Int, None, None);
        let store = |offset| {
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Sw),
                vec![
                    MachineOperand::reg(MachineReg::virt(value)),
                    MachineOperand::reg(MachineReg::virt(base)),
                    MachineOperand::imm(offset),
                ],
            )
        };
        let model = MachineSchedModel::behavior_preserving();
        let dag = ScheduleDag::build_loop(&[store(0), store(4)], &model).assert_ok();
        assert!(dag.edges.iter().any(|edge| {
            edge.kind == SchedEdgeKind::Memory
                && edge.source.0 == 1
                && edge.sink.0 == 0
                && edge.iteration_distance == 1
                && edge.latency == 1
        }));
    }

    #[test]
    fn affine_pointer_stride_distinguishes_disjoint_and_distance_one_accesses() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "affine-memory");
        let cursor = function.add_vreg(crate::codegen::riscv::machine::RegClass::Int, None, None);
        let value = function.add_vreg(crate::codegen::riscv::machine::RegClass::Int, None, None);
        let load = MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Lw),
            vec![
                MachineOperand::reg(MachineReg::virt(value)),
                MachineOperand::reg(MachineReg::virt(cursor)),
                MachineOperand::imm(0),
            ],
        );
        let store = |offset| {
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Sw),
                vec![
                    MachineOperand::reg(MachineReg::virt(value)),
                    MachineOperand::reg(MachineReg::virt(cursor)),
                    MachineOperand::imm(offset),
                ],
            )
        };
        let advance = MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addi),
            vec![
                MachineOperand::reg(MachineReg::virt(cursor)),
                MachineOperand::reg(MachineReg::virt(cursor)),
                MachineOperand::imm(4),
            ],
        );
        let model = MachineSchedModel::behavior_preserving();

        let disjoint =
            ScheduleDag::build_loop(&[load.clone(), store(0), advance.clone()], &model).assert_ok();
        assert!(disjoint.edges.iter().any(|edge| {
            edge.kind == SchedEdgeKind::Memory
                && edge.source.0 == 0
                && edge.sink.0 == 1
                && edge.iteration_distance == 0
        }));
        assert!(
            !disjoint
                .edges
                .iter()
                .any(|edge| edge.kind == SchedEdgeKind::Memory && edge.iteration_distance != 0)
        );

        let distance_one = ScheduleDag::build_loop(&[load, store(4), advance], &model).assert_ok();
        assert!(distance_one.edges.iter().any(|edge| {
            edge.kind == SchedEdgeKind::Memory
                && edge.source.0 == 1
                && edge.sink.0 == 0
                && edge.iteration_distance == 1
        }));
    }

    trait AssertOk<T> {
        fn assert_ok(self) -> T;
    }

    impl<T, E: std::fmt::Debug> AssertOk<T> for Result<T, E> {
        fn assert_ok(self) -> T {
            match self {
                Ok(value) => value,
                Err(error) => panic!("expected Ok, got {error:?}"),
            }
        }
    }
}
