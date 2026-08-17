use std::collections::{BTreeMap, BTreeSet};

use crate::collection::{Arena, Id};
use crate::hir::symbol::SymbolId;
use crate::lir::LirBlockId;
use crate::mir::MirType;

use super::{MachineOpcode, MachineRegBank, PhysReg, RegClass, opcode::OperandRole};

pub type MachineVRegId = Id<MachineVRegDecl>;
pub type MachineFrameObjectId = Id<MachineFrameObject>;
pub type MachineBlockId = Id<MachineBlock>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MachineReg {
    Phys(PhysReg),
    Virt(MachineVRegId),
}

impl MachineReg {
    pub fn phys(reg: PhysReg) -> Self {
        Self::Phys(reg)
    }

    pub fn virt(reg: MachineVRegId) -> Self {
        Self::Virt(reg)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineVRegDecl {
    pub class: RegClass,
    pub bank: MachineRegBank,
    pub ty: Option<MirType>,
    pub vector_lmul: Option<VectorLmul>,
    pub name: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VectorLmul {
    M1,
    M2,
    M4,
    M8,
}

impl VectorLmul {
    pub const fn register_count(self) -> usize {
        match self {
            Self::M1 => 1,
            Self::M2 => 2,
            Self::M4 => 4,
            Self::M8 => 8,
        }
    }
}

/// Machine-level vector ABI declaration.
///
/// RVV machine support currently admits only internal values. Calls are
/// allowed at caller-saved boundaries, while the verifier rejects vector or
/// mask parameters, returns, and values that remain live across a call.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MachineVectorAbi {
    pub vector_parameter_count: usize,
    pub mask_parameter_count: usize,
    pub returns_vector: bool,
    pub returns_mask: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineFrameObject {
    pub bytes: i64,
    pub align: i64,
    pub name: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MachineMemoryObject {
    Frame(MachineFrameObjectId),
    Global(SymbolId),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MachineOperand {
    Reg(MachineReg),
    Imm(i64),
    Block(MachineBlockId),
    FrameIndex(MachineFrameObjectId),
    Symbol(SymbolId),
    Label(String),
}

impl MachineOperand {
    pub fn reg(reg: MachineReg) -> Self {
        Self::Reg(reg)
    }

    pub fn imm(value: i64) -> Self {
        Self::Imm(value)
    }

    pub fn block(block: MachineBlockId) -> Self {
        Self::Block(block)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineInst {
    pub opcode: MachineOpcode,
    pub operands: Vec<MachineOperand>,
    pub memory_object: Option<MachineMemoryObject>,
    pub implicit_uses: Vec<PhysReg>,
    pub implicit_defs: Vec<PhysReg>,
    /// Scalar widths for copy pairs, in bits. Empty means the legacy 32-bit
    /// scalar-float behavior; integer and vector moves ignore the width.
    pub copy_widths: Vec<u8>,
}

impl MachineInst {
    pub fn new(opcode: MachineOpcode, operands: Vec<MachineOperand>) -> Self {
        Self {
            opcode,
            operands,
            memory_object: None,
            implicit_uses: Vec::new(),
            implicit_defs: Vec::new(),
            copy_widths: Vec::new(),
        }
    }

    pub fn with_implicits(
        mut self,
        implicit_uses: Vec<PhysReg>,
        implicit_defs: Vec<PhysReg>,
    ) -> Self {
        self.implicit_uses = implicit_uses;
        self.implicit_defs = implicit_defs;
        self
    }

    pub fn with_memory_object(mut self, memory_object: Option<MachineMemoryObject>) -> Self {
        self.memory_object = memory_object;
        self
    }

    pub fn with_copy_widths(mut self, copy_widths: Vec<u8>) -> Self {
        self.copy_widths = copy_widths;
        self
    }

    pub(super) fn operand_roles(&self) -> impl Iterator<Item = (usize, OperandRole)> + use<> {
        let opcode = self.opcode;
        // PERF: spill rewriting visits every explicit operand; keep this query
        // allocation-free instead of rebuilding a role vector per instruction.
        (0..self.operands.len())
            .filter_map(move |index| opcode.operand_role(index).map(|role| (index, role)))
    }

    pub fn is_call(&self) -> bool {
        matches!(
            self.opcode,
            MachineOpcode::Pseudo(super::PseudoOpcode::Call)
        )
    }

    pub fn is_branch(&self) -> bool {
        match self.opcode {
            MachineOpcode::Rv(opcode) => opcode.is_branch(),
            MachineOpcode::Pseudo(super::PseudoOpcode::Return | super::PseudoOpcode::JumpTable) => {
                true
            }
            MachineOpcode::Pseudo(_) => false,
        }
    }

    pub fn may_load(&self) -> bool {
        match self.opcode {
            MachineOpcode::Rv(opcode) => opcode.may_load(),
            MachineOpcode::Pseudo(super::PseudoOpcode::SpillLoad) => true,
            MachineOpcode::Pseudo(_) => false,
        }
    }

    pub fn may_store(&self) -> bool {
        match self.opcode {
            MachineOpcode::Rv(opcode) => opcode.may_store(),
            MachineOpcode::Pseudo(super::PseudoOpcode::SpillStore) => true,
            MachineOpcode::Pseudo(_) => false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineBlock {
    pub lir_source: Option<LirBlockId>,
    pub label: Option<String>,
    pub insts: Vec<MachineInst>,
}

impl MachineBlock {
    pub fn new(label: impl Into<Option<String>>) -> Self {
        Self {
            lir_source: None,
            label: label.into(),
            insts: Vec::new(),
        }
    }

    /// Collects every explicit branch target in the block.
    ///
    /// Unlike [`MachineFunction::block_successors`], this scans through
    /// non-terminator instructions so legality checks can detect sparse switch
    /// edges separated by immediate materialization.
    pub(crate) fn explicit_successors(&self) -> Vec<MachineBlockId> {
        let mut successors = Vec::new();
        for inst in &self.insts {
            if !matches!(
                inst.opcode,
                MachineOpcode::Rv(opcode) if opcode.is_branch()
            ) && inst.opcode != MachineOpcode::Pseudo(super::PseudoOpcode::JumpTable)
            {
                continue;
            }
            for operand in &inst.operands {
                let MachineOperand::Block(target) = operand else {
                    continue;
                };
                if !successors.contains(target) {
                    successors.push(*target);
                }
            }
        }
        successors
    }

    pub(crate) fn has_explicit_successors(&self, expected: &[MachineBlockId]) -> bool {
        let mut actual = self.explicit_successors();
        let mut expected = expected.to_vec();
        actual.sort_unstable();
        expected.sort_unstable();
        actual == expected
    }
}

#[derive(Debug, Clone)]
pub struct MachineFunction {
    pub symbol: SymbolId,
    pub name: String,
    pub vregs: Arena<MachineVRegDecl>,
    pub frame_objects: Arena<MachineFrameObject>,
    pub blocks: Arena<MachineBlock>,
    pub entry: MachineBlockId,
    pub max_outgoing_arg_bytes: i64,
    pub vector_abi: MachineVectorAbi,
    schedule_locks: BTreeSet<MachineBlockId>,
}

impl MachineFunction {
    pub fn new(symbol: SymbolId, name: impl Into<String>) -> Self {
        let mut blocks = Arena::new();
        let entry = blocks.push(MachineBlock::new(Some("entry".to_string())));
        Self {
            symbol,
            name: name.into(),
            vregs: Arena::new(),
            frame_objects: Arena::new(),
            blocks,
            entry,
            max_outgoing_arg_bytes: 0,
            vector_abi: MachineVectorAbi::default(),
            schedule_locks: BTreeSet::new(),
        }
    }

    pub fn append_block(&mut self, label: impl Into<Option<String>>) -> MachineBlockId {
        self.blocks.push(MachineBlock::new(label))
    }

    pub fn append_inst(&mut self, block: MachineBlockId, inst: MachineInst) {
        if let Some(block) = self.blocks.get_mut(block) {
            block.insts.push(inst);
        }
    }

    pub(crate) fn lock_block_schedule(&mut self, block: MachineBlockId) -> bool {
        if self.blocks.get(block).is_none() {
            return false;
        }
        self.schedule_locks.insert(block);
        true
    }

    pub(crate) fn block_schedule_is_locked(&self, block: MachineBlockId) -> bool {
        self.schedule_locks.contains(&block)
    }

    pub fn add_vreg(
        &mut self,
        class: RegClass,
        ty: Option<MirType>,
        name: impl Into<Option<String>>,
    ) -> MachineVRegId {
        self.vregs.push(MachineVRegDecl {
            class,
            bank: MachineRegBank::Scalar,
            ty,
            vector_lmul: None,
            name: name.into(),
        })
    }

    pub fn add_vector_vreg(&mut self, name: impl Into<Option<String>>) -> MachineVRegId {
        self.add_vector_vreg_with_lmul(VectorLmul::M1, name)
    }

    pub fn add_vector_vreg_with_lmul(
        &mut self,
        lmul: VectorLmul,
        name: impl Into<Option<String>>,
    ) -> MachineVRegId {
        self.add_typed_vector_vreg(MirType::I32, lmul, name)
    }

    pub fn add_typed_vector_vreg(
        &mut self,
        ty: MirType,
        lmul: VectorLmul,
        name: impl Into<Option<String>>,
    ) -> MachineVRegId {
        self.vregs.push(MachineVRegDecl {
            class: RegClass::Int,
            bank: MachineRegBank::Vector,
            ty: Some(ty),
            vector_lmul: Some(lmul),
            name: name.into(),
        })
    }

    pub fn add_mask_vreg(&mut self, name: impl Into<Option<String>>) -> MachineVRegId {
        self.vregs.push(MachineVRegDecl {
            class: RegClass::Int,
            bank: MachineRegBank::Mask,
            ty: None,
            vector_lmul: Some(VectorLmul::M1),
            name: name.into(),
        })
    }

    pub fn add_frame_object(
        &mut self,
        bytes: i64,
        align: i64,
        name: impl Into<Option<String>>,
    ) -> MachineFrameObjectId {
        self.frame_objects.push(MachineFrameObject {
            bytes,
            align,
            name: name.into(),
        })
    }

    pub fn block_successors(&self, block: &MachineBlock) -> Vec<MachineBlockId> {
        let mut successors = Vec::new();
        for inst in block.insts.iter().rev() {
            match inst.opcode {
                MachineOpcode::Rv(opcode) if opcode.is_branch() => {
                    for operand in &inst.operands {
                        let MachineOperand::Block(block) = operand else {
                            continue;
                        };
                        if !successors.contains(block) {
                            successors.push(*block);
                        }
                    }
                }
                MachineOpcode::Pseudo(super::PseudoOpcode::JumpTable) => {
                    for operand in &inst.operands {
                        let MachineOperand::Block(block) = operand else {
                            continue;
                        };
                        if !successors.contains(block) {
                            successors.push(*block);
                        }
                    }
                }
                MachineOpcode::Pseudo(super::PseudoOpcode::Return) => break,
                _ if successors.is_empty() => continue,
                _ => break,
            }
        }
        successors
    }

    pub(crate) fn explicit_predecessors(&self) -> BTreeMap<MachineBlockId, Vec<MachineBlockId>> {
        let mut predecessors = self
            .blocks
            .iter()
            .map(|(block, _)| (block, Vec::new()))
            .collect::<BTreeMap<_, _>>();
        for (block, data) in self.blocks.iter() {
            for successor in data.explicit_successors() {
                let entries = predecessors.entry(successor).or_default();
                if !entries.contains(&block) {
                    entries.push(block);
                }
            }
        }
        predecessors
    }
}
