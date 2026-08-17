use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::error::CompileError;

use super::opcode::{OperandProfile, RegConstraint};
use super::target::{T4, T5, V0, is_legal_vector_group};
use super::{
    MachineFunction, MachineOpcode, MachineOperand, MachineRegBank, PseudoOpcode, RegClass,
    VectorLmul, analyze_machine_liveness,
};
use super::{MachineRegAccess, liveness::collect_inst_accesses};

pub fn verify_machine_function(function: &MachineFunction) -> Result<(), CompileError> {
    MachineVerifier { function }.verify()
}

struct MachineVerifier<'a> {
    function: &'a MachineFunction,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MachineRegKind {
    class: RegClass,
    bank: MachineRegBank,
    vector_lmul: Option<VectorLmul>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct VectorPolicies {
    tail_agnostic: bool,
    mask_agnostic: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VectorState {
    Unconfigured,
    Configured(VectorPolicies),
    MissingConfigurationPath,
    PolicyConflict,
}

impl VectorState {
    fn join(self, incoming: Self) -> Self {
        if self == incoming {
            return self;
        }
        match (self, incoming) {
            (Self::MissingConfigurationPath, _)
            | (_, Self::MissingConfigurationPath)
            | (Self::Unconfigured, Self::PolicyConflict)
            | (Self::PolicyConflict, Self::Unconfigured)
            | (Self::Unconfigured, Self::Configured(_))
            | (Self::Configured(_), Self::Unconfigured) => Self::MissingConfigurationPath,
            (Self::Configured(_), Self::Configured(_))
            | (Self::Configured(_), Self::PolicyConflict)
            | (Self::PolicyConflict, Self::Configured(_)) => Self::PolicyConflict,
            (Self::Unconfigured, Self::Unconfigured)
            | (Self::PolicyConflict, Self::PolicyConflict) => self,
        }
    }
}

impl MachineVerifier<'_> {
    fn verify(&self) -> Result<(), CompileError> {
        if self.function.blocks.get(self.function.entry).is_none() {
            return Err(self.error("entry block is missing"));
        }
        self.verify_vreg_declarations()?;
        for (block_id, block) in self.function.blocks.iter() {
            for (inst_index, inst) in block.insts.iter().enumerate() {
                self.verify_inst(block_id.raw(), inst_index, inst)?;
            }
        }
        self.verify_vector_abi_and_calls()?;
        self.verify_vector_state()?;
        Ok(())
    }

    fn verify_vreg_declarations(&self) -> Result<(), CompileError> {
        for (vreg, decl) in self.function.vregs.iter() {
            let valid = match decl.bank {
                MachineRegBank::Scalar => decl.vector_lmul.is_none(),
                MachineRegBank::Vector => {
                    let supported_ty = match decl.ty {
                        Some(crate::mir::MirType::I32) => true,
                        Some(crate::mir::MirType::Vector(vector)) => {
                            vector == crate::hir::types::VectorType::rvv_i8m1()
                                || vector == crate::hir::types::VectorType::rvv_i16m1()
                                || vector == crate::hir::types::VectorType::rvv_i32m1()
                                || vector == crate::hir::types::VectorType::rvv_i64m1()
                        }
                        _ => false,
                    };
                    decl.class == RegClass::Int
                        && supported_ty
                        && decl.vector_lmul == Some(VectorLmul::M1)
                }
                MachineRegBank::Mask => {
                    decl.class == RegClass::Int
                        && decl.ty.is_none()
                        && decl.vector_lmul == Some(VectorLmul::M1)
                }
            };
            if !valid {
                return Err(self.error(format!(
                    "vreg {} has invalid {:?} declaration; RVV machine values require integer SEW 8/16/32/64 with LMUL=1 and scalar values must not carry LMUL",
                    vreg.raw(), decl.bank
                )));
            }
        }
        Ok(())
    }

    fn verify_vector_abi_and_calls(&self) -> Result<(), CompileError> {
        let abi = self.function.vector_abi;
        if abi.vector_parameter_count != 0 || abi.mask_parameter_count != 0 {
            return Err(
                self.error("RVV machine functions do not yet support vector or mask parameters")
            );
        }
        if abi.returns_vector || abi.returns_mask {
            return Err(
                self.error("RVV machine functions do not yet support vector or mask returns")
            );
        }

        let uses_vector =
            self.function.vregs.iter().any(|(_, decl)| {
                matches!(decl.bank, MachineRegBank::Vector | MachineRegBank::Mask)
            }) || self.function.blocks.iter().any(|(_, block)| {
                block.insts.iter().any(|inst| {
                    matches!(
                        inst.opcode,
                        MachineOpcode::Rv(opcode) if opcode.extension() == super::RvExtension::V
                    ) || inst.operands.iter().any(|operand| {
                        matches!(
                            operand,
                            MachineOperand::Reg(super::MachineReg::Phys(reg))
                                if reg.bank() != MachineRegBank::Scalar
                        )
                    }) || inst
                        .implicit_uses
                        .iter()
                        .chain(inst.implicit_defs.iter())
                        .any(|reg| reg.bank() != MachineRegBank::Scalar)
                })
            });
        if !uses_vector {
            return Ok(());
        }

        let liveness = analyze_machine_liveness(self.function);
        if let Some(entry) = liveness.block_liveness.get(&self.function.entry.raw()) {
            for raw in &entry.live_in {
                if self
                    .function
                    .vregs
                    .get(super::MachineVRegId::from_raw(*raw))
                    .is_some_and(|decl| decl.bank != MachineRegBank::Scalar)
                {
                    return Err(self.error(format!(
                        "vector vreg {raw} is live into entry; vector parameters are unsupported"
                    )));
                }
            }
        }

        self.verify_fixed_vector_definitions()?;

        if let Some(interval) = liveness
            .intervals
            .values()
            .find(|interval| interval.bank != MachineRegBank::Scalar && interval.crosses_call)
        {
            return Err(self.error(format!(
                "vector vreg {} is live across a call",
                interval.vreg.raw()
            )));
        }

        Ok(())
    }

    fn verify_fixed_vector_definitions(&self) -> Result<(), CompileError> {
        let mut incoming = BTreeMap::<super::MachineBlockId, BTreeSet<&'static str>>::new();
        incoming.insert(self.function.entry, BTreeSet::new());
        let mut pending = VecDeque::from([self.function.entry]);

        while let Some(block) = pending.pop_front() {
            let Some(mut defined) = incoming.get(&block).cloned() else {
                continue;
            };
            let Some(data) = self.function.blocks.get(block) else {
                continue;
            };
            for (inst_index, inst) in data.insts.iter().enumerate() {
                let accesses = collect_inst_accesses(inst);
                for access in &accesses {
                    let MachineRegAccess::FixedUse(reg) = access else {
                        continue;
                    };
                    if reg.bank() != MachineRegBank::Scalar && !defined.contains(reg.name()) {
                        return Err(self.error_at(
                            block.raw(),
                            inst_index,
                            format!(
                                "physical vector register {} is used before a definition on every path; vector parameters and values live across calls are unsupported",
                                reg.name()
                            ),
                        ));
                    }
                }
                for access in accesses {
                    if let MachineRegAccess::FixedDef(reg) = access {
                        if reg.bank() != MachineRegBank::Scalar {
                            defined.insert(reg.name());
                        }
                    }
                }

                if inst.is_call() {
                    // The standard RISC-V ABI makes vector registers
                    // caller-saved. A later fixed-register use therefore
                    // needs a new machine definition after every call.
                    defined.clear();
                }

                if inst.is_branch() {
                    for operand in &inst.operands {
                        if let MachineOperand::Block(target) = operand {
                            Self::propagate_fixed_vector_definitions(
                                *target,
                                &defined,
                                &mut incoming,
                                &mut pending,
                            );
                        }
                    }
                }

                if matches!(
                    inst.opcode,
                    MachineOpcode::Rv(super::RvOpcode::Jal | super::RvOpcode::Jalr)
                        | MachineOpcode::Pseudo(PseudoOpcode::Return | PseudoOpcode::JumpTable)
                ) {
                    break;
                }
            }
        }
        Ok(())
    }

    fn propagate_fixed_vector_definitions(
        block: super::MachineBlockId,
        defined: &BTreeSet<&'static str>,
        incoming: &mut BTreeMap<super::MachineBlockId, BTreeSet<&'static str>>,
        pending: &mut VecDeque<super::MachineBlockId>,
    ) {
        let next = incoming.get(&block).map_or_else(
            || defined.clone(),
            |current| current.intersection(defined).copied().collect(),
        );
        if incoming.get(&block) != Some(&next) {
            incoming.insert(block, next);
            pending.push_back(block);
        }
    }

    fn verify_vector_state(&self) -> Result<(), CompileError> {
        let mut incoming = BTreeMap::new();
        incoming.insert(self.function.entry, VectorState::Unconfigured);
        let mut pending = VecDeque::from([self.function.entry]);

        while let Some(block) = pending.pop_front() {
            let Some(mut state) = incoming.get(&block).copied() else {
                continue;
            };
            let Some(data) = self.function.blocks.get(block) else {
                continue;
            };
            for (inst_index, inst) in data.insts.iter().enumerate() {
                if let MachineOpcode::Rv(opcode) = inst.opcode {
                    if opcode.writes_vector_state() {
                        state = VectorState::Configured(self.vector_policies(
                            block.raw(),
                            inst_index,
                            inst,
                        )?);
                    } else if opcode.requires_vector_state() {
                        self.verify_vector_operation_state(
                            block.raw(),
                            inst_index,
                            opcode,
                            inst,
                            state,
                        )?;
                    }
                }

                if inst.is_call() {
                    // Calls clobber both vector registers and the implicit
                    // vector configuration under the standard RISC-V ABI.
                    state = VectorState::Unconfigured;
                }

                if inst.is_branch() {
                    for operand in &inst.operands {
                        if let MachineOperand::Block(target) = operand {
                            Self::propagate_vector_state(
                                *target,
                                state,
                                &mut incoming,
                                &mut pending,
                            );
                        }
                    }
                }

                if matches!(
                    inst.opcode,
                    MachineOpcode::Rv(super::RvOpcode::Jal | super::RvOpcode::Jalr)
                        | MachineOpcode::Pseudo(PseudoOpcode::Return | PseudoOpcode::JumpTable)
                ) {
                    break;
                }
            }
        }
        Ok(())
    }

    fn propagate_vector_state(
        block: super::MachineBlockId,
        state: VectorState,
        incoming: &mut BTreeMap<super::MachineBlockId, VectorState>,
        pending: &mut VecDeque<super::MachineBlockId>,
    ) {
        let next = incoming
            .get(&block)
            .copied()
            .map_or(state, |current| current.join(state));
        if incoming.get(&block).copied() != Some(next) {
            incoming.insert(block, next);
            pending.push_back(block);
        }
    }

    fn vector_policies(
        &self,
        block_raw: u32,
        inst_index: usize,
        inst: &super::MachineInst,
    ) -> Result<VectorPolicies, CompileError> {
        let Some(MachineOperand::Imm(tail)) = inst.operands.get(4) else {
            return Err(self.error_at(
                block_raw,
                inst_index,
                "vset is missing its tail policy operand",
            ));
        };
        let Some(MachineOperand::Imm(mask)) = inst.operands.get(5) else {
            return Err(self.error_at(
                block_raw,
                inst_index,
                "vset is missing its mask policy operand",
            ));
        };
        Ok(VectorPolicies {
            tail_agnostic: *tail == 1,
            mask_agnostic: *mask == 1,
        })
    }

    fn verify_vector_operation_state(
        &self,
        block_raw: u32,
        inst_index: usize,
        opcode: super::RvOpcode,
        inst: &super::MachineInst,
        state: VectorState,
    ) -> Result<(), CompileError> {
        let policies = match state {
            VectorState::Configured(policies) => policies,
            VectorState::Unconfigured | VectorState::MissingConfigurationPath => {
                return Err(self.error_at(
                    block_raw,
                    inst_index,
                    format!("{} requires a dominating e32,m1 vset", opcode.mnemonic()),
                ));
            }
            VectorState::PolicyConflict => {
                return Err(self.error_at(
                    block_raw,
                    inst_index,
                    format!(
                        "{} reaches conflicting vector policies; insert a dominating vset",
                        opcode.mnemonic()
                    ),
                ));
            }
        };

        let profile = opcode.profile();
        let (merge_index, masked) = match profile {
            OperandProfile::VectorLoad { masked } => (Some(if masked { 3 } else { 2 }), masked),
            OperandProfile::VectorAlu {
                rd: RegConstraint::Vector,
                masked,
                allows_merge: true,
                ..
            } => (Some(if masked { 4 } else { 3 }), masked),
            OperandProfile::VectorUnary {
                rd: RegConstraint::Vector,
                allows_merge: true,
                ..
            } => (Some(2), false),
            _ => (None, false),
        };
        if let Some(merge_index) = merge_index {
            let needs_merge = !policies.tail_agnostic || masked && !policies.mask_agnostic;
            let merge = inst.operands.get(merge_index);
            if needs_merge && merge.is_none() {
                return Err(self.error_at(
                    block_raw,
                    inst_index,
                    format!(
                        "{} requires an old-vd merge operand under undisturbed vector policy",
                        opcode.mnemonic()
                    ),
                ));
            }
            if !needs_merge && merge.is_some() {
                return Err(self.error_at(
                    block_raw,
                    inst_index,
                    format!(
                        "{} must not carry an old-vd merge under agnostic vector policy",
                        opcode.mnemonic()
                    ),
                ));
            }
        }

        // RVV mask destinations always have agnostic tail elements. Under
        // mask-undisturbed policy, a masked comparison still needs the old
        // destination. This target has a single mask register (v0), so the
        // encoded predicate use is also the old-vd use and must be two-address.
        if matches!(
            profile,
            OperandProfile::VectorAlu {
                rd: RegConstraint::Mask,
                masked: true,
                ..
            }
        ) && !policies.mask_agnostic
            && inst.operands.first() != inst.operands.get(3)
        {
            return Err(self.error_at(
                block_raw,
                inst_index,
                format!(
                    "{} destination must match its v0 predicate under mask-undisturbed policy",
                    opcode.mnemonic()
                ),
            ));
        }
        Ok(())
    }

    fn verify_implicit_registers(
        &self,
        block_raw: u32,
        inst_index: usize,
        inst: &super::MachineInst,
    ) -> Result<(), CompileError> {
        for reg in inst.implicit_uses.iter().chain(inst.implicit_defs.iter()) {
            self.verify_physical_reg(block_raw, inst_index, *reg)?;
        }
        if matches!(inst.opcode, MachineOpcode::Pseudo(PseudoOpcode::Return))
            && inst
                .implicit_uses
                .iter()
                .chain(inst.implicit_defs.iter())
                .any(|reg| reg.bank() != MachineRegBank::Scalar)
        {
            return Err(self.error_at(
                block_raw,
                inst_index,
                "return pseudo cannot carry a vector or mask ABI register",
            ));
        }
        Ok(())
    }

    fn verify_inst(
        &self,
        block_raw: u32,
        inst_index: usize,
        inst: &super::MachineInst,
    ) -> Result<(), CompileError> {
        let result = match inst.opcode {
            MachineOpcode::Rv(opcode) => self.verify_profile(
                block_raw,
                inst_index,
                opcode.profile(),
                &inst.operands,
                opcode.mnemonic(),
            ),
            MachineOpcode::Pseudo(opcode) => {
                self.verify_pseudo(block_raw, inst_index, opcode, inst)
            }
        };
        result?;
        self.verify_implicit_registers(block_raw, inst_index, inst)
    }

    fn verify_pseudo(
        &self,
        block_raw: u32,
        inst_index: usize,
        opcode: PseudoOpcode,
        inst: &super::MachineInst,
    ) -> Result<(), CompileError> {
        let operands = inst.operands.as_slice();
        match opcode {
            PseudoOpcode::Copy => {
                self.expect_len(block_raw, inst_index, opcode.mnemonic(), operands, 2)?;
                if inst.copy_widths.len() > 1
                    || inst
                        .copy_widths
                        .iter()
                        .any(|width| !matches!(width, 32 | 64))
                {
                    return Err(self.error_at(
                        block_raw,
                        inst_index,
                        "copy width metadata must contain at most one 32- or 64-bit width",
                    ));
                }
                let dst =
                    self.reg_operand(block_raw, inst_index, opcode.mnemonic(), operands, 0)?;
                let src =
                    self.reg_operand(block_raw, inst_index, opcode.mnemonic(), operands, 1)?;
                if dst != src {
                    return Err(self.error_at(
                        block_raw,
                        inst_index,
                        "copy source and destination must have the same register class, bank, and LMUL",
                    ));
                }
                Ok(())
            }
            PseudoOpcode::LoadImm => {
                self.expect_len(block_raw, inst_index, opcode.mnemonic(), operands, 2)?;
                self.expect_reg_class(
                    block_raw,
                    inst_index,
                    opcode.mnemonic(),
                    operands,
                    0,
                    RegConstraint::Int,
                )?;
                self.expect_imm(block_raw, inst_index, opcode.mnemonic(), operands, 1)?;
                Ok(())
            }
            PseudoOpcode::LoadAddress => {
                self.expect_len(block_raw, inst_index, opcode.mnemonic(), operands, 2)?;
                self.expect_reg_class(
                    block_raw,
                    inst_index,
                    opcode.mnemonic(),
                    operands,
                    0,
                    RegConstraint::Int,
                )?;
                match operands.get(1) {
                    Some(MachineOperand::Symbol(_) | MachineOperand::Label(_)) => Ok(()),
                    _ => Err(self.error_at(
                        block_raw,
                        inst_index,
                        "load-address pseudo expects symbol or local label operand",
                    )),
                }
            }
            PseudoOpcode::FrameAddress => {
                self.expect_len(block_raw, inst_index, opcode.mnemonic(), operands, 2)?;
                self.expect_reg_class(
                    block_raw,
                    inst_index,
                    opcode.mnemonic(),
                    operands,
                    0,
                    RegConstraint::Int,
                )?;
                match operands.get(1) {
                    Some(MachineOperand::FrameIndex(_)) => Ok(()),
                    _ => Err(self.error_at(
                        block_raw,
                        inst_index,
                        "frame-address pseudo expects frame index operand",
                    )),
                }
            }
            PseudoOpcode::SpillLoad => {
                self.expect_len(block_raw, inst_index, opcode.mnemonic(), operands, 2)?;
                let kind =
                    self.reg_operand(block_raw, inst_index, opcode.mnemonic(), operands, 0)?;
                if kind.bank != MachineRegBank::Scalar {
                    return Err(self.error_at(
                        block_raw,
                        inst_index,
                        "vector and mask registers are non-spillable",
                    ));
                }
                self.expect_frame_index(block_raw, inst_index, opcode.mnemonic(), operands, 1)
            }
            PseudoOpcode::SpillStore => {
                self.expect_len(block_raw, inst_index, opcode.mnemonic(), operands, 2)?;
                let kind =
                    self.reg_operand(block_raw, inst_index, opcode.mnemonic(), operands, 0)?;
                if kind.bank != MachineRegBank::Scalar {
                    return Err(self.error_at(
                        block_raw,
                        inst_index,
                        "vector and mask registers are non-spillable",
                    ));
                }
                self.expect_frame_index(block_raw, inst_index, opcode.mnemonic(), operands, 1)
            }
            PseudoOpcode::Call => {
                if operands.len() != 1 {
                    return Err(self.error_at(
                        block_raw,
                        inst_index,
                        "call pseudo expects one symbol operand",
                    ));
                }
                match operands.first() {
                    Some(MachineOperand::Symbol(_)) => Ok(()),
                    _ => Err(self.error_at(
                        block_raw,
                        inst_index,
                        "call pseudo expects symbol operand",
                    )),
                }
            }
            PseudoOpcode::Return => {
                if operands.is_empty() {
                    Ok(())
                } else {
                    Err(self.error_at(
                        block_raw,
                        inst_index,
                        "return pseudo does not carry explicit operands",
                    ))
                }
            }
            PseudoOpcode::ParallelCopy => {
                if operands.len() % 2 != 0 {
                    return Err(self.error_at(
                        block_raw,
                        inst_index,
                        "parallel copy expects destination/source pairs",
                    ));
                }
                if (!inst.copy_widths.is_empty() && inst.copy_widths.len() != operands.len() / 2)
                    || inst
                        .copy_widths
                        .iter()
                        .any(|width| !matches!(width, 32 | 64))
                {
                    return Err(self.error_at(
                        block_raw,
                        inst_index,
                        "parallel copy width metadata must contain one 32- or 64-bit width per pair",
                    ));
                }
                for pair in operands.chunks(2) {
                    let [dst, src] = pair else {
                        continue;
                    };
                    let dst =
                        self.reg_kind_from_operand(block_raw, inst_index, "parallelcopy", dst)?;
                    let src =
                        self.reg_kind_from_operand(block_raw, inst_index, "parallelcopy", src)?;
                    if dst != src {
                        return Err(self.error_at(
                            block_raw,
                            inst_index,
                            "parallel copy pair has mismatched register class, bank, or LMUL",
                        ));
                    }
                    if dst.bank != MachineRegBank::Scalar {
                        return Err(self.error_at(
                            block_raw,
                            inst_index,
                            "vector and mask parallel copies require an allocated scratch register",
                        ));
                    }
                }
                Ok(())
            }
            PseudoOpcode::JumpTable => {
                if !inst.implicit_uses.is_empty() {
                    return Err(self.error_at(
                        block_raw,
                        inst_index,
                        "jump table pseudo expects no implicit uses",
                    ));
                }
                if inst.implicit_defs.as_slice() != [T4, T5] {
                    return Err(self.error_at(
                        block_raw,
                        inst_index,
                        format!(
                            "jump table pseudo expects implicit definitions [t4, t5], got {:?}",
                            inst.implicit_defs
                        ),
                    ));
                }
                if operands.len() < 6 {
                    return Err(self.error_at(
                        block_raw,
                        inst_index,
                        "jump table pseudo expects discr, min, span, default, label, and slots",
                    ));
                }
                self.expect_reg_class(
                    block_raw,
                    inst_index,
                    opcode.mnemonic(),
                    operands,
                    0,
                    RegConstraint::Int,
                )?;
                self.expect_imm(block_raw, inst_index, opcode.mnemonic(), operands, 1)?;
                self.expect_imm(block_raw, inst_index, opcode.mnemonic(), operands, 2)?;
                self.expect_block(block_raw, inst_index, opcode.mnemonic(), operands, 3)?;
                match operands.get(4) {
                    Some(MachineOperand::Label(_)) => {}
                    _ => {
                        return Err(self.error_at(
                            block_raw,
                            inst_index,
                            "jump table pseudo expects a label operand",
                        ));
                    }
                }
                for index in 5..operands.len() {
                    self.expect_block(block_raw, inst_index, opcode.mnemonic(), operands, index)?;
                }
                Ok(())
            }
        }
    }

    fn verify_profile(
        &self,
        block_raw: u32,
        inst_index: usize,
        profile: OperandProfile,
        operands: &[MachineOperand],
        mnemonic: &'static str,
    ) -> Result<(), CompileError> {
        match profile {
            OperandProfile::None | OperandProfile::Fence => {
                self.expect_len(block_raw, inst_index, mnemonic, operands, 0)
            }
            OperandProfile::R { rd, rs1, rs2 } => {
                self.expect_len(block_raw, inst_index, mnemonic, operands, 3)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 0, rd)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 1, rs1)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 2, rs2)
            }
            OperandProfile::R4 { rd, rs1, rs2, rs3 } => {
                self.expect_len(block_raw, inst_index, mnemonic, operands, 4)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 0, rd)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 1, rs1)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 2, rs2)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 3, rs3)
            }
            OperandProfile::I { rd, rs1, imm } => {
                self.expect_len(block_raw, inst_index, mnemonic, operands, 3)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 0, rd)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 1, rs1)?;
                self.expect_imm_constraint(block_raw, inst_index, mnemonic, operands, 2, imm)
            }
            OperandProfile::Unary { rd, rs1 } => {
                self.expect_len(block_raw, inst_index, mnemonic, operands, 2)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 0, rd)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 1, rs1)
            }
            OperandProfile::Load { rd, base, offset } => {
                self.expect_len(block_raw, inst_index, mnemonic, operands, 3)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 0, rd)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 1, base)?;
                if matches!(operands.get(2), Some(MachineOperand::FrameIndex(_))) {
                    Ok(())
                } else {
                    let _ = offset;
                    self.expect_imm(block_raw, inst_index, mnemonic, operands, 2)
                }
            }
            OperandProfile::Store { src, base, offset } => {
                self.expect_len(block_raw, inst_index, mnemonic, operands, 3)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 0, src)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 1, base)?;
                if matches!(operands.get(2), Some(MachineOperand::FrameIndex(_))) {
                    Ok(())
                } else {
                    let _ = offset;
                    self.expect_imm(block_raw, inst_index, mnemonic, operands, 2)
                }
            }
            OperandProfile::Branch { rs1, rs2 } => {
                self.expect_len(block_raw, inst_index, mnemonic, operands, 3)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 0, rs1)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 1, rs2)?;
                self.expect_block(block_raw, inst_index, mnemonic, operands, 2)
            }
            OperandProfile::U { rd, imm } => {
                self.expect_len(block_raw, inst_index, mnemonic, operands, 2)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 0, rd)?;
                self.expect_imm_constraint(block_raw, inst_index, mnemonic, operands, 1, imm)
            }
            OperandProfile::J { rd } => {
                self.expect_len(block_raw, inst_index, mnemonic, operands, 2)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 0, rd)?;
                self.expect_block(block_raw, inst_index, mnemonic, operands, 1)
            }
            OperandProfile::Jalr { rd, base, offset } => {
                self.expect_len(block_raw, inst_index, mnemonic, operands, 3)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 0, rd)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 1, base)?;
                self.expect_imm_constraint(block_raw, inst_index, mnemonic, operands, 2, offset)
            }
            OperandProfile::Csr { rd, rs1 } => {
                self.expect_len(block_raw, inst_index, mnemonic, operands, 3)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 0, rd)?;
                self.expect_imm_constraint(
                    block_raw,
                    inst_index,
                    mnemonic,
                    operands,
                    1,
                    super::opcode::ImmConstraint::Csr,
                )?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 2, rs1)
            }
            OperandProfile::CsrImm { rd, imm } => {
                self.expect_len(block_raw, inst_index, mnemonic, operands, 3)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 0, rd)?;
                self.expect_imm_constraint(
                    block_raw,
                    inst_index,
                    mnemonic,
                    operands,
                    1,
                    super::opcode::ImmConstraint::Csr,
                )?;
                self.expect_imm_constraint(block_raw, inst_index, mnemonic, operands, 2, imm)
            }
            OperandProfile::AtomicLoad { rd, base } => {
                self.expect_len(block_raw, inst_index, mnemonic, operands, 2)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 0, rd)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 1, base)
            }
            OperandProfile::AtomicStore { rd, src, base } => {
                self.expect_len(block_raw, inst_index, mnemonic, operands, 3)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 0, rd)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 1, src)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 2, base)
            }
            OperandProfile::VectorSetVl => {
                self.expect_len(block_raw, inst_index, mnemonic, operands, 6)?;
                self.expect_reg_class(
                    block_raw,
                    inst_index,
                    mnemonic,
                    operands,
                    0,
                    RegConstraint::Int,
                )?;
                self.expect_reg_class(
                    block_raw,
                    inst_index,
                    mnemonic,
                    operands,
                    1,
                    RegConstraint::Int,
                )?;
                self.verify_vector_config_immediates(block_raw, inst_index, mnemonic, operands)
            }
            OperandProfile::VectorSetIvli => {
                self.expect_len(block_raw, inst_index, mnemonic, operands, 6)?;
                self.expect_reg_class(
                    block_raw,
                    inst_index,
                    mnemonic,
                    operands,
                    0,
                    RegConstraint::Int,
                )?;
                self.expect_imm_constraint(
                    block_raw,
                    inst_index,
                    mnemonic,
                    operands,
                    1,
                    super::opcode::ImmConstraint::UImm5,
                )?;
                self.verify_vector_config_immediates(block_raw, inst_index, mnemonic, operands)
            }
            OperandProfile::VectorLoad { masked } => {
                let base_len = if masked { 3 } else { 2 };
                self.expect_optional_merge_len(
                    block_raw, inst_index, mnemonic, operands, base_len, true,
                )?;
                self.expect_reg_class(
                    block_raw,
                    inst_index,
                    mnemonic,
                    operands,
                    0,
                    RegConstraint::Vector,
                )?;
                self.expect_reg_class(
                    block_raw,
                    inst_index,
                    mnemonic,
                    operands,
                    1,
                    RegConstraint::Int,
                )?;
                if masked {
                    self.expect_reg_class(
                        block_raw,
                        inst_index,
                        mnemonic,
                        operands,
                        2,
                        RegConstraint::Mask,
                    )?;
                }
                if operands.len() == base_len + 1 {
                    self.expect_reg_class(
                        block_raw,
                        inst_index,
                        mnemonic,
                        operands,
                        base_len,
                        RegConstraint::Vector,
                    )?;
                    self.expect_old_vd_tie(block_raw, inst_index, mnemonic, operands, base_len)?;
                }
                Ok(())
            }
            OperandProfile::VectorStore { masked } => {
                self.expect_len(
                    block_raw,
                    inst_index,
                    mnemonic,
                    operands,
                    if masked { 3 } else { 2 },
                )?;
                self.expect_reg_class(
                    block_raw,
                    inst_index,
                    mnemonic,
                    operands,
                    0,
                    RegConstraint::Vector,
                )?;
                self.expect_reg_class(
                    block_raw,
                    inst_index,
                    mnemonic,
                    operands,
                    1,
                    RegConstraint::Int,
                )?;
                if masked {
                    self.expect_reg_class(
                        block_raw,
                        inst_index,
                        mnemonic,
                        operands,
                        2,
                        RegConstraint::Mask,
                    )?;
                }
                Ok(())
            }
            OperandProfile::VectorAlu {
                rd,
                lhs,
                rhs,
                masked,
                allows_merge,
            } => {
                let base_len = if masked { 4 } else { 3 };
                self.expect_optional_merge_len(
                    block_raw,
                    inst_index,
                    mnemonic,
                    operands,
                    base_len,
                    allows_merge,
                )?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 0, rd)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 1, lhs)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 2, rhs)?;
                if masked {
                    self.expect_reg_class(
                        block_raw,
                        inst_index,
                        mnemonic,
                        operands,
                        3,
                        RegConstraint::Mask,
                    )?;
                }
                if allows_merge && operands.len() == base_len + 1 {
                    self.expect_reg_class(
                        block_raw,
                        inst_index,
                        mnemonic,
                        operands,
                        base_len,
                        RegConstraint::Vector,
                    )?;
                    self.expect_old_vd_tie(block_raw, inst_index, mnemonic, operands, base_len)?;
                }
                Ok(())
            }
            OperandProfile::VectorUnary {
                rd,
                src,
                allows_merge,
            } => {
                let base_len = 2;
                self.expect_optional_merge_len(
                    block_raw,
                    inst_index,
                    mnemonic,
                    operands,
                    base_len,
                    allows_merge,
                )?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 0, rd)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 1, src)?;
                if allows_merge && operands.len() == base_len + 1 {
                    self.expect_reg_class(
                        block_raw,
                        inst_index,
                        mnemonic,
                        operands,
                        base_len,
                        RegConstraint::Vector,
                    )?;
                    self.expect_old_vd_tie(block_raw, inst_index, mnemonic, operands, base_len)?;
                }
                Ok(())
            }
        }
    }

    fn expect_old_vd_tie(
        &self,
        block_raw: u32,
        inst_index: usize,
        mnemonic: &str,
        operands: &[MachineOperand],
        merge_index: usize,
    ) -> Result<(), CompileError> {
        if operands.first() == operands.get(merge_index) {
            return Ok(());
        }
        Err(self.error_at(
            block_raw,
            inst_index,
            format!("{mnemonic} old-vd merge must be the same register as its destination"),
        ))
    }

    fn expect_optional_merge_len(
        &self,
        block_raw: u32,
        inst_index: usize,
        mnemonic: &str,
        operands: &[MachineOperand],
        base_len: usize,
        allows_merge: bool,
    ) -> Result<(), CompileError> {
        if operands.len() == base_len || allows_merge && operands.len() == base_len + 1 {
            return Ok(());
        }
        let expected = if allows_merge {
            format!(
                "{base_len} operands, or {} with an old-vd merge",
                base_len + 1
            )
        } else {
            format!("{base_len} operands")
        };
        Err(self.error_at(
            block_raw,
            inst_index,
            format!("{mnemonic} expects {expected}, got {}", operands.len()),
        ))
    }

    fn verify_vector_config_immediates(
        &self,
        block_raw: u32,
        inst_index: usize,
        mnemonic: &str,
        operands: &[MachineOperand],
    ) -> Result<(), CompileError> {
        for (index, constraint) in [
            (2, super::opcode::ImmConstraint::VectorSew),
            (3, super::opcode::ImmConstraint::VectorLmul),
            (4, super::opcode::ImmConstraint::VectorPolicy),
            (5, super::opcode::ImmConstraint::VectorPolicy),
        ] {
            self.expect_imm_constraint(
                block_raw, inst_index, mnemonic, operands, index, constraint,
            )?;
        }
        Ok(())
    }

    fn expect_len(
        &self,
        block_raw: u32,
        inst_index: usize,
        mnemonic: &str,
        operands: &[MachineOperand],
        expected: usize,
    ) -> Result<(), CompileError> {
        if operands.len() == expected {
            Ok(())
        } else {
            Err(self.error_at(
                block_raw,
                inst_index,
                format!(
                    "{mnemonic} expects {expected} operands, got {}",
                    operands.len()
                ),
            ))
        }
    }

    fn expect_reg_class(
        &self,
        block_raw: u32,
        inst_index: usize,
        mnemonic: &str,
        operands: &[MachineOperand],
        index: usize,
        class: RegConstraint,
    ) -> Result<(), CompileError> {
        let reg = self.reg_operand(block_raw, inst_index, mnemonic, operands, index)?;
        if class.matches(reg.class, reg.bank) {
            Ok(())
        } else {
            Err(self.error_at(
                block_raw,
                inst_index,
                format!("{mnemonic} operand {index} has wrong register class"),
            ))
        }
    }

    fn reg_operand(
        &self,
        block_raw: u32,
        inst_index: usize,
        mnemonic: &str,
        operands: &[MachineOperand],
        index: usize,
    ) -> Result<MachineRegKind, CompileError> {
        let Some(operand) = operands.get(index) else {
            return Err(self.error_at(
                block_raw,
                inst_index,
                format!("{mnemonic} missing register operand {index}"),
            ));
        };
        match operand {
            MachineOperand::Reg(super::MachineReg::Phys(reg)) => {
                self.verify_physical_reg(block_raw, inst_index, *reg)?;
                Ok(MachineRegKind {
                    class: reg.class(),
                    bank: reg.bank(),
                    vector_lmul: (reg.bank() != MachineRegBank::Scalar).then_some(VectorLmul::M1),
                })
            }
            MachineOperand::Reg(super::MachineReg::Virt(vreg)) => {
                let Some(decl) = self.function.vregs.get(*vreg) else {
                    return Err(self.error_at(
                        block_raw,
                        inst_index,
                        format!("{mnemonic} references missing vreg {}", vreg.raw()),
                    ));
                };
                Ok(MachineRegKind {
                    class: decl.class,
                    bank: decl.bank,
                    vector_lmul: decl.vector_lmul,
                })
            }
            _ => Err(self.error_at(
                block_raw,
                inst_index,
                format!("{mnemonic} expects register operand"),
            )),
        }
    }

    fn reg_kind_from_operand(
        &self,
        block_raw: u32,
        inst_index: usize,
        mnemonic: &str,
        operand: &MachineOperand,
    ) -> Result<MachineRegKind, CompileError> {
        match operand {
            MachineOperand::Reg(super::MachineReg::Phys(reg)) => {
                self.verify_physical_reg(block_raw, inst_index, *reg)?;
                Ok(MachineRegKind {
                    class: reg.class(),
                    bank: reg.bank(),
                    vector_lmul: (reg.bank() != MachineRegBank::Scalar).then_some(VectorLmul::M1),
                })
            }
            MachineOperand::Reg(super::MachineReg::Virt(vreg)) => {
                let Some(decl) = self.function.vregs.get(*vreg) else {
                    return Err(self.error_at(
                        block_raw,
                        inst_index,
                        format!("{mnemonic} references missing vreg {}", vreg.raw()),
                    ));
                };
                Ok(MachineRegKind {
                    class: decl.class,
                    bank: decl.bank,
                    vector_lmul: decl.vector_lmul,
                })
            }
            _ => Err(self.error_at(
                block_raw,
                inst_index,
                format!("{mnemonic} expects register operand"),
            )),
        }
    }

    fn verify_physical_reg(
        &self,
        block_raw: u32,
        inst_index: usize,
        reg: super::PhysReg,
    ) -> Result<(), CompileError> {
        let valid = match reg.bank() {
            MachineRegBank::Scalar => true,
            MachineRegBank::Vector => is_legal_vector_group(reg, VectorLmul::M1),
            MachineRegBank::Mask => reg == V0,
        };
        if valid {
            Ok(())
        } else {
            Err(self.error_at(
                block_raw,
                inst_index,
                format!(
                    "physical register {} is not a legal LMUL=1 {:?} register",
                    reg.name(),
                    reg.bank()
                ),
            ))
        }
    }

    fn expect_imm_constraint(
        &self,
        block_raw: u32,
        inst_index: usize,
        mnemonic: &str,
        operands: &[MachineOperand],
        index: usize,
        constraint: super::opcode::ImmConstraint,
    ) -> Result<(), CompileError> {
        let Some(MachineOperand::Imm(value)) = operands.get(index) else {
            return Err(self.error_at(
                block_raw,
                inst_index,
                format!("{mnemonic} expects immediate operand {index}"),
            ));
        };
        if constraint.contains(*value) {
            Ok(())
        } else {
            Err(self.error_at(
                block_raw,
                inst_index,
                format!("{mnemonic} immediate {value} does not satisfy {constraint:?}"),
            ))
        }
    }

    fn expect_imm(
        &self,
        block_raw: u32,
        inst_index: usize,
        mnemonic: &str,
        operands: &[MachineOperand],
        index: usize,
    ) -> Result<(), CompileError> {
        if matches!(operands.get(index), Some(MachineOperand::Imm(_))) {
            Ok(())
        } else {
            Err(self.error_at(
                block_raw,
                inst_index,
                format!("{mnemonic} expects immediate operand {index}"),
            ))
        }
    }

    fn expect_block(
        &self,
        block_raw: u32,
        inst_index: usize,
        mnemonic: &str,
        operands: &[MachineOperand],
        index: usize,
    ) -> Result<(), CompileError> {
        let Some(MachineOperand::Block(block)) = operands.get(index) else {
            return Err(self.error_at(
                block_raw,
                inst_index,
                format!("{mnemonic} expects block operand {index}"),
            ));
        };
        if self.function.blocks.get(*block).is_some() {
            Ok(())
        } else {
            Err(self.error_at(
                block_raw,
                inst_index,
                format!("{mnemonic} references missing block {}", block.raw()),
            ))
        }
    }

    fn expect_frame_index(
        &self,
        block_raw: u32,
        inst_index: usize,
        mnemonic: &str,
        operands: &[MachineOperand],
        index: usize,
    ) -> Result<(), CompileError> {
        let Some(MachineOperand::FrameIndex(frame)) = operands.get(index) else {
            return Err(self.error_at(
                block_raw,
                inst_index,
                format!("{mnemonic} expects frame index operand {index}"),
            ));
        };
        if self.function.frame_objects.get(*frame).is_some() {
            Ok(())
        } else {
            Err(self.error_at(
                block_raw,
                inst_index,
                format!("{mnemonic} references missing frame object {}", frame.raw()),
            ))
        }
    }

    fn error(&self, message: impl Into<String>) -> CompileError {
        CompileError::new(format!(
            "machine verifier error in {}: {}",
            self.function.name,
            message.into()
        ))
    }

    fn error_at(
        &self,
        block_raw: u32,
        inst_index: usize,
        message: impl Into<String>,
    ) -> CompileError {
        self.error(format!("bb{block_raw}:{inst_index}: {}", message.into()))
    }
}
