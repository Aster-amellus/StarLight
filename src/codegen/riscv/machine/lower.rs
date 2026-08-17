use std::collections::{BTreeMap, BTreeSet};

use crate::codegen::riscv::abi::{
    BoundReturn, Rv64ArgLocation, Rv64CallLayout, Rv64ReturnLocation, bind_rv64_call_layout,
    scalar_abi_mir_type,
};
use crate::error::CompileError;
use crate::hir::abi::{AbiExtension, ScalarAbi};
use crate::hir::symbol::{FunctionSig, SymbolId, SymbolTable};
use crate::hir::tree::{VectorBinaryOp, VectorCompareOp, VectorIntrinsic};
use crate::hir::types::{CIntegerKind, ConstValue, HirType, ScalarType};
use crate::lir::tree::LirMemoryObject;
use crate::lir::{
    FrameObjectId, LirBlockId, LirFunction, LirOperand, LirPlace, LirRvalue, LirStatement,
    LirTerminator, VRegId,
};
use crate::mir::{LocalKind, MirBinaryOp, MirType, MirUnaryOp};

use super::ir::MachineMemoryObject;
use super::target::{T4, T5, ZERO};
use super::{
    MachineBlockId, MachineFrameObjectId, MachineFunction, MachineInst, MachineOpcode,
    MachineOperand, MachineReg, MachineVRegId, PhysReg, PseudoOpcode, RegClass, RvOpcode,
    VectorLmul,
};

const MIN_JUMP_TABLE_CASES: usize = 4;
const MAX_JUMP_TABLE_SPAN: usize = 256;
const JUMP_TABLE_MIN_DENSITY_NUM: usize = 2;
const JUMP_TABLE_MIN_DENSITY_DEN: usize = 5;

#[derive(Debug, Clone, Copy)]
enum ParamTarget {
    VReg(MachineVRegId),
    Frame(MachineFrameObjectId),
}

#[derive(Debug, Clone, Copy)]
enum CapturedParam {
    Reg {
        target: ParamTarget,
        ty: MirType,
        value: MachineReg,
        int_bits_to_float: bool,
    },
    Stack {
        target: ParamTarget,
        ty: MirType,
        offset: i64,
    },
}

#[derive(Debug)]
struct LowerContext<'a> {
    symbols: &'a SymbolTable,
    lir: &'a LirFunction,
    machine: MachineFunction,
    vregs: BTreeMap<u32, MachineVRegId>,
    frames: BTreeMap<u32, MachineFrameObjectId>,
    blocks: BTreeMap<u32, MachineBlockId>,
    statement_inst_ranges: BTreeMap<(u32, usize), MachineStatementInstRange>,
    current_block: MachineBlockId,
    temp_index: usize,
    abi_layout: Rv64CallLayout,
}

#[derive(Debug, Clone)]
pub(crate) struct MachineLoweringOutput {
    pub function: MachineFunction,
    pub lir_vregs: BTreeMap<VRegId, MachineVRegId>,
    pub lir_blocks: BTreeMap<LirBlockId, MachineBlockId>,
    pub statement_inst_ranges: BTreeMap<(LirBlockId, usize), MachineStatementInstRange>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MachineStatementInstRange {
    pub block: MachineBlockId,
    pub start: usize,
    pub end: usize,
}

pub fn lower_lir_function_to_machine(
    symbols: &SymbolTable,
    function: &LirFunction,
) -> Result<MachineFunction, CompileError> {
    Ok(lower_lir_function_to_machine_with_maps(symbols, function)?.function)
}

pub(crate) fn lower_lir_function_to_machine_with_maps(
    symbols: &SymbolTable,
    function: &LirFunction,
) -> Result<MachineLoweringOutput, CompileError> {
    let name = symbols
        .get(function.symbol)
        .map(|symbol| symbol.name.clone())
        .ok_or_else(|| CompileError::new("internal error: invalid function symbol"))?;
    let mut cx = LowerContext::new(symbols, function, name)?;
    cx.lower_params()?;
    let vreg_uses = lir_vreg_use_counts(function);
    let block_ids = function.blocks.ids().collect::<Vec<_>>();
    for block_id in block_ids {
        cx.current_block = cx.block(block_id)?;
        let Some(block) = function.blocks.get(block_id) else {
            return Err(CompileError::new("internal error: missing LIR block"));
        };
        if let LirTerminator::SwitchBool {
            discr,
            false_target,
            true_target,
        } = &block.terminator
        {
            if let Some(fused) = find_fused_compare_branch(discr, &block.statements, &vreg_uses) {
                for (index, statement) in block.statements.iter().enumerate() {
                    if fused.skip_statement_indices.contains(&index) {
                        continue;
                    }
                    cx.lower_statement_with_source(block_id, index, statement)?;
                }
                match fused.kind {
                    FusedBranchKind::Compare { op, lhs, rhs } => {
                        cx.lower_compare_branch(op, lhs, rhs, *false_target, *true_target)?;
                    }
                    FusedBranchKind::RemPow2Zero { op, value, mask } => {
                        cx.lower_rem_pow2_zero_branch(
                            op,
                            value,
                            mask,
                            *false_target,
                            *true_target,
                        )?;
                    }
                    FusedBranchKind::MulParityZero { op, lhs, rhs } => {
                        cx.lower_mul_parity_zero_branch(op, lhs, rhs, *false_target, *true_target)?;
                    }
                }
                continue;
            }
        }
        for (index, statement) in block.statements.iter().enumerate() {
            cx.lower_statement_with_source(block_id, index, statement)?;
        }
        cx.lower_terminator(&block.terminator)?;
    }
    let lir_vregs = cx
        .vregs
        .iter()
        .map(|(lir, machine)| (VRegId::from_raw(*lir), *machine))
        .collect();
    let lir_blocks = cx
        .blocks
        .iter()
        .map(|(lir, machine)| (LirBlockId::from_raw(*lir), *machine))
        .collect();
    let statement_inst_ranges = cx
        .statement_inst_ranges
        .iter()
        .map(|((block, index), range)| ((LirBlockId::from_raw(*block), *index), *range))
        .collect();
    Ok(MachineLoweringOutput {
        function: cx.machine,
        lir_vregs,
        lir_blocks,
        statement_inst_ranges,
    })
}

impl<'a> LowerContext<'a> {
    fn new(
        symbols: &'a SymbolTable,
        lir: &'a LirFunction,
        name: String,
    ) -> Result<Self, CompileError> {
        let mut machine = MachineFunction::new(lir.symbol, name.clone());
        let mut vregs = BTreeMap::new();
        for (id, vreg) in lir.vregs.iter() {
            let machine_id = match vreg.ty {
                MirType::Vector(vector) => machine.add_typed_vector_vreg(
                    MirType::Vector(vector),
                    VectorLmul::M1,
                    vreg.name.clone(),
                ),
                MirType::Mask(_) => machine.add_mask_vreg(vreg.name.clone()),
                _ => {
                    let Some(class) = reg_class_for_type(vreg.ty) else {
                        continue;
                    };
                    machine.add_vreg(class, Some(vreg.ty), vreg.name.clone())
                }
            };
            vregs.insert(id.raw(), machine_id);
        }
        let mut frames = BTreeMap::new();
        for (id, object) in lir.frame_objects.iter() {
            let frame = machine.add_frame_object(object.bytes, object.align, object.name.clone());
            frames.insert(id.raw(), frame);
        }
        let mut blocks = BTreeMap::new();
        for (id, _) in lir.blocks.iter() {
            let block = machine.append_block(Some(format!("bb{}", id.raw())));
            if let Some(machine_block) = machine.blocks.get_mut(block) {
                machine_block.lir_source = Some(id);
            }
            blocks.insert(id.raw(), block);
        }
        let current_block = machine.entry;
        let abi_plan = symbols.resolve_function_abi_plan(lir.symbol)?;
        verify_function_abi_matches_lir_sig(&abi_plan, &lir.sig, &name)?;
        let abi_layout = bind_rv64_call_layout(&abi_plan)?;
        Ok(Self {
            symbols,
            lir,
            machine,
            vregs,
            frames,
            blocks,
            statement_inst_ranges: BTreeMap::new(),
            current_block,
            temp_index: 0,
            abi_layout,
        })
    }

    fn lower_params(&mut self) -> Result<(), CompileError> {
        let params = self.param_targets();
        if self.lir.sig.params.len() != self.abi_layout.args.len() {
            return Err(CompileError::new(format!(
                "ABI plan arity mismatch for callee '{}': LIR has {} params, plan has {}",
                self.machine.name,
                self.lir.sig.params.len(),
                self.abi_layout.args.len()
            )));
        }
        let mut captured = Vec::new();
        let mut parallel_copies = Vec::new();
        for index in 0..self.abi_layout.args.len() {
            let bound = self.abi_layout.args[index];
            let target = params.get(index).copied().flatten();
            let ty = scalar_abi_mir_type(bound.abi);
            let Some(target) = target else {
                continue;
            };
            let target_ty = self.param_target_type(target)?;
            if !abi_types_compatible(ty, target_ty) {
                return Err(CompileError::new(format!(
                    "function '{}' ABI param {index} has type {:?} but LIR storage has {:?}",
                    self.machine.name, ty, target_ty
                )));
            }
            match bound.location {
                Rv64ArgLocation::FloatReg(src) => {
                    let tmp = self.temp(RegClass::Float, Some(ty), "param_float_capture");
                    parallel_copies.push(reg(MachineReg::virt(tmp)));
                    parallel_copies.push(reg(MachineReg::phys(src)));
                    captured.push(CapturedParam::Reg {
                        target,
                        ty,
                        value: MachineReg::virt(tmp),
                        int_bits_to_float: false,
                    });
                }
                Rv64ArgLocation::IntReg(src) if matches!(ty, MirType::F32 | MirType::F64) => {
                    let bits_ty = if ty == MirType::F64 {
                        MirType::CInteger(CIntegerKind::Long(crate::hir::IntSign::Unsigned))
                    } else {
                        MirType::I32
                    };
                    let tmp = self.temp(RegClass::Int, Some(bits_ty), "param_int_bits");
                    parallel_copies.push(reg(MachineReg::virt(tmp)));
                    parallel_copies.push(reg(MachineReg::phys(src)));
                    captured.push(CapturedParam::Reg {
                        target,
                        ty,
                        value: MachineReg::virt(tmp),
                        int_bits_to_float: true,
                    });
                }
                Rv64ArgLocation::IntReg(src) => {
                    let tmp = self.temp(RegClass::Int, Some(ty), "param_int_capture");
                    parallel_copies.push(reg(MachineReg::virt(tmp)));
                    parallel_copies.push(reg(MachineReg::phys(src)));
                    captured.push(CapturedParam::Reg {
                        target,
                        ty,
                        value: MachineReg::virt(tmp),
                        int_bits_to_float: false,
                    });
                }
                Rv64ArgLocation::Stack { byte_offset } => {
                    captured.push(CapturedParam::Stack {
                        target,
                        ty,
                        offset: byte_offset,
                    });
                }
            }
        }
        if !parallel_copies.is_empty() {
            self.inst(
                MachineOpcode::Pseudo(PseudoOpcode::ParallelCopy),
                parallel_copies,
            );
        }
        for param in captured {
            match param {
                CapturedParam::Reg {
                    target,
                    ty,
                    value,
                    int_bits_to_float,
                } => {
                    let value = if int_bits_to_float {
                        let tmp = self.temp(RegClass::Float, Some(ty), "param_float_bits");
                        // The integer fallback carries the IEEE-754 payload, not a
                        // numerically converted integer. The matching `fmv.*.x`
                        // restores all source-format bits in the FP register class.
                        self.inst(
                            MachineOpcode::Rv(if ty == MirType::F64 {
                                RvOpcode::FmvDX
                            } else {
                                RvOpcode::FmvWX
                            }),
                            vec![reg(MachineReg::virt(tmp)), reg(value)],
                        );
                        MachineReg::virt(tmp)
                    } else {
                        self.normalize_abi_input(value, ty)
                    };
                    self.store_param(target, value, ty)?;
                }
                CapturedParam::Stack { target, ty, offset } => {
                    let (class, opcode, name) = match ty {
                        MirType::F32 => (RegClass::Float, RvOpcode::Flw, "param_stack_float"),
                        MirType::F64 => (RegClass::Float, RvOpcode::Fld, "param_stack_double"),
                        MirType::I32 | MirType::CInteger(_) | MirType::Pointer { .. } => {
                            (RegClass::Int, RvOpcode::Ld, "param_stack_int")
                        }
                        MirType::Void => continue,
                        MirType::Vector(_) | MirType::Mask(_) => {
                            return Err(CompileError::new(
                                "vector and predicate parameters are not supported by the ABI",
                            ));
                        }
                    };
                    let tmp = self.temp(class, Some(ty), name);
                    self.inst(
                        MachineOpcode::Rv(opcode),
                        vec![
                            reg(MachineReg::virt(tmp)),
                            reg(MachineReg::phys(super::target::S0)),
                            MachineOperand::imm(offset),
                        ],
                    );
                    let value = self.normalize_abi_input(MachineReg::virt(tmp), ty);
                    self.store_param(target, value, ty)?;
                }
            }
        }
        self.jump(self.lir.entry)?;
        Ok(())
    }

    fn store_param(
        &mut self,
        target: ParamTarget,
        src: MachineReg,
        param_ty: MirType,
    ) -> Result<(), CompileError> {
        match target {
            ParamTarget::VReg(dst) => {
                self.inst(
                    MachineOpcode::Pseudo(PseudoOpcode::Copy),
                    vec![reg(MachineReg::virt(dst)), reg(src)],
                );
            }
            ParamTarget::Frame(frame) => {
                let ty = self
                    .lir_frame_by_machine(frame)
                    .map(|(_, object)| object.ty)
                    .ok_or_else(|| {
                        CompileError::new(format!(
                            "internal error: missing frame object for parameter {:?} with type {}",
                            frame,
                            param_ty.name()
                        ))
                    })?;
                self.store_to_frame(frame, src, ty, Some(MachineMemoryObject::Frame(frame)));
            }
        }
        Ok(())
    }

    fn lower_statement_with_source(
        &mut self,
        block: LirBlockId,
        statement_index: usize,
        statement: &LirStatement,
    ) -> Result<(), CompileError> {
        let start = self
            .machine
            .blocks
            .get(self.current_block)
            .map(|block| block.insts.len())
            .ok_or_else(|| CompileError::new("internal error: missing current machine block"))?;
        self.lower_statement(statement)?;
        let end = self
            .machine
            .blocks
            .get(self.current_block)
            .map(|block| block.insts.len())
            .ok_or_else(|| CompileError::new("internal error: missing current machine block"))?;
        self.statement_inst_ranges.insert(
            (block.raw(), statement_index),
            MachineStatementInstRange {
                block: self.current_block,
                start,
                end,
            },
        );
        Ok(())
    }

    fn lower_statement(&mut self, statement: &LirStatement) -> Result<(), CompileError> {
        match statement {
            LirStatement::Assign { place, rvalue } => {
                let ty = self.place_type(place)?;
                if let Some(dst) = self.place_vreg(place) {
                    let value = self.lower_rvalue(rvalue, ty)?;
                    self.inst(
                        MachineOpcode::Pseudo(PseudoOpcode::Copy),
                        vec![reg(MachineReg::virt(dst)), reg(value)],
                    );
                    return Ok(());
                }
                let value = self.lower_rvalue(rvalue, ty)?;
                let object = self.memory_object_for_place(place);
                self.store_place(place, value, ty, object)
            }
            LirStatement::Store { address, value, ty } => {
                let addr = self.lower_operand(address, MirType::Pointer { pointee: *ty })?;
                let memory_object = self.memory_object_for_operand(address);
                let val = self.lower_operand(value, scalar_mir_type(*ty))?;
                self.store_addr(addr, val, scalar_mir_type(*ty), memory_object);
                Ok(())
            }
            LirStatement::StorePointer {
                place,
                value,
                pointee,
            } => {
                let ty = MirType::Pointer { pointee: *pointee };
                let val = self.lower_operand(value, ty)?;
                let memory_object = self.memory_object_for_place(place);
                self.store_place(place, val, ty, memory_object)
            }
            LirStatement::ZeroInit {
                place,
                elements,
                element,
            } => {
                let base = self.place_address(place)?;
                let zero = self.zero_value(scalar_mir_type(*element));
                let bytes = i64::try_from(element.storage_bytes())
                    .map_err(|_| CompileError::new("zero-init element size overflows i64"))?;
                for index in 0..*elements {
                    let offset = i64::try_from(index)
                        .map_err(|_| CompileError::new("zero-init index overflows i64"))?
                        .checked_mul(bytes)
                        .ok_or_else(|| CompileError::new("zero-init byte offset overflows i64"))?;
                    self.store_addr_offset(
                        base,
                        zero,
                        scalar_mir_type(*element),
                        offset,
                        self.memory_object_for_place(place),
                    );
                }
                Ok(())
            }
        }
    }

    fn lower_terminator(&mut self, terminator: &LirTerminator) -> Result<(), CompileError> {
        match terminator {
            LirTerminator::Goto(target) => {
                self.jump(*target)?;
            }
            LirTerminator::SwitchBool {
                discr,
                false_target,
                true_target,
            } => {
                let value = self.lower_operand(discr, MirType::I32)?;
                if self.block(*true_target)? == self.current_block {
                    self.inst(
                        MachineOpcode::Rv(RvOpcode::Bne),
                        vec![
                            reg(value),
                            reg(MachineReg::phys(ZERO)),
                            MachineOperand::block(self.block(*true_target)?),
                        ],
                    );
                    self.jump(*false_target)?;
                } else {
                    self.inst(
                        MachineOpcode::Rv(RvOpcode::Beq),
                        vec![
                            reg(value),
                            reg(MachineReg::phys(ZERO)),
                            MachineOperand::block(self.block(*false_target)?),
                        ],
                    );
                    self.jump(*true_target)?;
                }
            }
            LirTerminator::SwitchInt {
                discr,
                cases,
                default_target,
            } => {
                self.lower_switch_int(discr, cases, *default_target)?;
            }
            LirTerminator::Call {
                callee,
                args,
                destination,
                target,
            } => {
                if !self.lower_rvv_intrinsic_call(*callee, args, destination.as_ref())? {
                    self.lower_call(*callee, args, destination.as_ref())?;
                }
                self.jump(*target)?;
            }
            LirTerminator::Return(Some(value)) => {
                let BoundReturn::Direct {
                    abi: ret_abi,
                    location: Rv64ReturnLocation::Reg { reg: ret_reg, .. },
                } = self.abi_layout.ret
                else {
                    return Err(CompileError::new(format!(
                        "function '{}' returns a value but ABI plan returns void",
                        self.machine.name
                    )));
                };
                let ret_ty = scalar_abi_mir_type(ret_abi);
                let actual_ty = self.operand_type(value)?;
                if !abi_types_compatible(ret_ty, actual_ty) {
                    return Err(CompileError::new(format!(
                        "function '{}' ABI return has type {:?} but LIR operand has {:?}",
                        self.machine.name, ret_ty, actual_ty
                    )));
                }
                let mut reg_value = self.lower_operand(value, ret_ty)?;
                if ret_abi.class == crate::hir::abi::ScalarAbiClass::Integer {
                    reg_value = self.extend_scalar_for_abi(reg_value, ret_ty, ret_abi);
                }
                self.inst(
                    MachineOpcode::Pseudo(PseudoOpcode::Copy),
                    vec![reg(MachineReg::phys(ret_reg)), reg(reg_value)],
                );
                self.inst_with_implicits(
                    MachineOpcode::Pseudo(PseudoOpcode::Return),
                    Vec::new(),
                    self.abi_layout.return_implicit_uses(),
                    Vec::new(),
                );
            }
            LirTerminator::Return(None) => {
                if !matches!(self.abi_layout.ret, BoundReturn::Void) {
                    return Err(CompileError::new(format!(
                        "function '{}' returns no value but ABI plan requires a return value",
                        self.machine.name
                    )));
                }
                self.inst_with_implicits(
                    MachineOpcode::Pseudo(PseudoOpcode::Return),
                    Vec::new(),
                    self.abi_layout.return_implicit_uses(),
                    Vec::new(),
                );
            }
            LirTerminator::Unreachable => {}
        }
        Ok(())
    }

    fn lower_switch_int(
        &mut self,
        discr: &LirOperand,
        cases: &[crate::lir::LirSwitchIntCase],
        default_target: LirBlockId,
    ) -> Result<(), CompileError> {
        let value = self.lower_operand(discr, MirType::I32)?;
        if let Some((min, slots)) = jump_table_slots(cases, default_target) {
            let label = format!(".L_{}_jt{}", self.machine.name, self.current_block.raw());
            let mut operands = vec![
                reg(value),
                MachineOperand::imm(i64::from(min)),
                MachineOperand::imm(slots.len() as i64),
                MachineOperand::block(self.block(default_target)?),
                MachineOperand::Label(label),
            ];
            for target in slots {
                operands.push(MachineOperand::block(self.block(target)?));
            }
            self.inst_with_implicits(
                MachineOpcode::Pseudo(PseudoOpcode::JumpTable),
                operands,
                Vec::new(),
                vec![T4, T5],
            );
            return Ok(());
        }

        let mut sorted = cases.to_vec();
        sorted.sort_by_key(|case| case.value);
        for case in sorted {
            let rhs = self.const_reg(ConstValue::I32(case.value), MirType::I32);
            self.inst(
                MachineOpcode::Rv(RvOpcode::Beq),
                vec![
                    reg(value),
                    reg(rhs),
                    MachineOperand::block(self.block(case.target)?),
                ],
            );
        }
        self.jump(default_target)
    }

    fn lower_compare_branch(
        &mut self,
        op: MirBinaryOp,
        lhs: &LirOperand,
        rhs: &LirOperand,
        false_target: LirBlockId,
        true_target: LirBlockId,
    ) -> Result<(), CompileError> {
        if const_i32(rhs) == Some(0) {
            let lhs = self.lower_operand(lhs, MirType::I32)?;
            self.emit_zero_compare_branch(op, lhs, false_target, true_target)?;
            return Ok(());
        }
        if const_i32(lhs) == Some(0) {
            let rhs = self.lower_operand(rhs, MirType::I32)?;
            self.emit_zero_compare_branch(reverse_compare(op), rhs, false_target, true_target)?;
            return Ok(());
        }

        let lhs = self.lower_operand(lhs, MirType::I32)?;
        let rhs = self.lower_operand(rhs, MirType::I32)?;
        if self.block(true_target)? == self.current_block {
            let (opcode, lhs, rhs) = true_compare_branch(op, lhs, rhs);
            self.inst(
                MachineOpcode::Rv(opcode),
                vec![
                    reg(lhs),
                    reg(rhs),
                    MachineOperand::block(self.block(true_target)?),
                ],
            );
            self.jump(false_target)?;
            return Ok(());
        }
        let (opcode, lhs, rhs) = false_compare_branch(op, lhs, rhs);
        self.inst(
            MachineOpcode::Rv(opcode),
            vec![
                reg(lhs),
                reg(rhs),
                MachineOperand::block(self.block(false_target)?),
            ],
        );
        self.jump(true_target)?;
        Ok(())
    }

    fn lower_rem_pow2_zero_branch(
        &mut self,
        op: MirBinaryOp,
        value: &LirOperand,
        mask: i32,
        false_target: LirBlockId,
        true_target: LirBlockId,
    ) -> Result<(), CompileError> {
        let value = self.lower_operand(value, MirType::I32)?;
        let masked = self.temp(RegClass::Int, Some(MirType::I32), "rem_zero_mask");
        if is_imm12(i64::from(mask)) {
            self.inst(
                MachineOpcode::Rv(RvOpcode::Andi),
                vec![
                    reg(MachineReg::virt(masked)),
                    reg(value),
                    MachineOperand::imm(i64::from(mask)),
                ],
            );
        } else {
            let mask = self.const_reg(ConstValue::I32(mask), MirType::I32);
            self.inst(
                MachineOpcode::Rv(RvOpcode::And),
                vec![reg(MachineReg::virt(masked)), reg(value), reg(mask)],
            );
        }
        self.emit_zero_compare_branch(op, MachineReg::virt(masked), false_target, true_target)
    }

    fn lower_mul_parity_zero_branch(
        &mut self,
        op: MirBinaryOp,
        lhs: &LirOperand,
        rhs: &LirOperand,
        false_target: LirBlockId,
        true_target: LirBlockId,
    ) -> Result<(), CompileError> {
        let lhs = self.lower_operand(lhs, MirType::I32)?;
        let rhs = self.lower_operand(rhs, MirType::I32)?;
        let both_odd = self.temp(RegClass::Int, Some(MirType::I32), "mul_parity_and");
        let parity = self.temp(RegClass::Int, Some(MirType::I32), "mul_parity_bit");
        self.inst(
            MachineOpcode::Rv(RvOpcode::And),
            vec![reg(MachineReg::virt(both_odd)), reg(lhs), reg(rhs)],
        );
        self.inst(
            MachineOpcode::Rv(RvOpcode::Andi),
            vec![
                reg(MachineReg::virt(parity)),
                reg(MachineReg::virt(both_odd)),
                MachineOperand::imm(1),
            ],
        );
        self.emit_zero_compare_branch(op, MachineReg::virt(parity), false_target, true_target)
    }

    fn emit_zero_compare_branch(
        &mut self,
        op: MirBinaryOp,
        value: MachineReg,
        false_target: LirBlockId,
        true_target: LirBlockId,
    ) -> Result<(), CompileError> {
        let (opcode, lhs, rhs) = false_zero_compare_branch(op, value);
        if self.block(true_target)? == self.current_block {
            let (opcode, lhs, rhs) = true_zero_compare_branch(op, value);
            self.inst(
                MachineOpcode::Rv(opcode),
                vec![
                    reg(lhs),
                    reg(rhs),
                    MachineOperand::block(self.block(true_target)?),
                ],
            );
            self.jump(false_target)?;
            return Ok(());
        }
        self.inst(
            MachineOpcode::Rv(opcode),
            vec![
                reg(lhs),
                reg(rhs),
                MachineOperand::block(self.block(false_target)?),
            ],
        );
        self.jump(true_target)?;
        Ok(())
    }

    fn lower_call(
        &mut self,
        callee: SymbolId,
        args: &[LirOperand],
        destination: Option<&LirPlace>,
    ) -> Result<(), CompileError> {
        let plan = self.symbols.resolve_function_abi_plan(callee)?;
        let callee_name = {
            let symbol = self
                .symbols
                .get(callee)
                .ok_or_else(|| CompileError::new("internal error: invalid call target symbol"))?;
            let sig = symbol.signature.as_ref().ok_or_else(|| {
                CompileError::new(format!(
                    "function '{}' has no ABI-checkable call signature",
                    symbol.name
                ))
            })?;
            verify_function_abi_matches_lir_sig(&plan, sig, &symbol.name)?;
            symbol.name.clone()
        };
        let layout = bind_rv64_call_layout(&plan)?;
        if args.len() != layout.args.len() {
            return Err(CompileError::new(format!(
                "ABI call arity mismatch for '{callee_name}': call has {} args, plan has {}",
                args.len(),
                layout.args.len()
            )));
        }
        self.stage_call_args(args, &layout)?;
        self.inst_with_implicits(
            MachineOpcode::Pseudo(PseudoOpcode::Call),
            vec![MachineOperand::Symbol(callee)],
            layout.implicit_arg_uses(),
            layout.call_clobber_defs(),
        );
        if let Some(destination) = destination {
            let (ret_ty, src) = match layout.ret {
                BoundReturn::Direct {
                    abi,
                    location: Rv64ReturnLocation::Reg { reg, .. },
                } => {
                    let ret_ty = scalar_abi_mir_type(abi);
                    (
                        ret_ty,
                        self.normalize_abi_input(MachineReg::phys(reg), ret_ty),
                    )
                }
                BoundReturn::Void => {
                    return Err(CompileError::new(format!(
                        "call to '{callee_name}' has a destination but ABI plan returns void"
                    )));
                }
            };
            let destination_ty = self.place_type(destination)?;
            if !abi_types_compatible(ret_ty, destination_ty) {
                return Err(CompileError::new(format!(
                    "call to '{callee_name}' ABI return has type {:?} but destination has {:?}",
                    ret_ty, destination_ty
                )));
            }
            if let Some(dst) = self.place_vreg(destination) {
                self.inst(
                    MachineOpcode::Pseudo(PseudoOpcode::Copy),
                    vec![reg(MachineReg::virt(dst)), reg(src)],
                );
            } else {
                self.store_place(
                    destination,
                    src,
                    ret_ty,
                    self.memory_object_for_place(destination),
                )?;
            }
        }
        Ok(())
    }

    fn lower_rvv_intrinsic_call(
        &mut self,
        callee: SymbolId,
        args: &[LirOperand],
        destination: Option<&LirPlace>,
    ) -> Result<bool, CompileError> {
        let Some(name) = self.symbols.get(callee).map(|symbol| symbol.name.as_str()) else {
            return Err(CompileError::new(
                "internal error: invalid call target symbol",
            ));
        };
        if !name.starts_with("__riscv_") {
            return Ok(false);
        }

        let Some(intrinsic) = VectorIntrinsic::from_source_name(name) else {
            return Err(CompileError::new(format!(
                "RVV intrinsic '{name}' reached code generation without an implementation"
            )));
        };
        let vector_ty = MirType::Vector(intrinsic.vector_type());
        let mask_ty = MirType::Mask(intrinsic.mask_type());
        let sew = i64::from(intrinsic.rvv_type().sew());
        let require_arity = |expected: usize| -> Result<(), CompileError> {
            if args.len() == expected {
                Ok(())
            } else {
                Err(CompileError::new(format!(
                    "malformed RVV intrinsic '{name}': expected {expected} arguments, got {}",
                    args.len()
                )))
            }
        };
        let destination_vreg =
            |cx: &Self, expected: MirType| -> Result<MachineVRegId, CompileError> {
                let destination = destination.ok_or_else(|| {
                    CompileError::new(format!("RVV intrinsic '{name}' requires a destination"))
                })?;
                let ty = cx.place_type(destination)?;
                if ty != expected {
                    return Err(CompileError::new(format!(
                        "RVV intrinsic '{name}' destination has type {}, expected {}",
                        ty.name(),
                        expected.name()
                    )));
                }
                cx.place_vreg(destination).ok_or_else(|| {
                    CompileError::new(
                        "RVV values must remain in virtual registers; frame spills are unsupported",
                    )
                })
            };
        let operand = |cx: &mut Self, index: usize| -> Result<MachineReg, CompileError> {
            let argument = args.get(index).ok_or_else(|| {
                CompileError::new(format!("malformed RVV intrinsic '{name}' argument list"))
            })?;
            let ty = cx.operand_type(argument)?;
            cx.lower_operand(argument, ty)
        };
        let configure_vl = |cx: &mut Self, vl: MachineReg, dst: MachineReg| {
            cx.inst(
                MachineOpcode::Rv(RvOpcode::Vsetvli),
                vec![
                    reg(dst),
                    reg(vl),
                    MachineOperand::imm(sew),
                    MachineOperand::imm(1),
                    MachineOperand::imm(1),
                    MachineOperand::imm(1),
                ],
            );
        };

        match intrinsic {
            VectorIntrinsic::SetVl { .. } => {
                require_arity(1)?;
                let destination = destination.ok_or_else(|| {
                    CompileError::new("RVV vsetvl intrinsic requires a scalar destination")
                })?;
                let destination_ty = self.place_type(destination)?;
                if !matches!(destination_ty, MirType::I32 | MirType::CInteger(_)) {
                    return Err(CompileError::new(
                        "RVV vsetvl destination must be an integer scalar",
                    ));
                }
                let dst = self.place_vreg(destination).unwrap_or_else(|| {
                    self.temp(RegClass::Int, Some(destination_ty), "rvv_vl_result")
                });
                let avl = operand(self, 0)?;
                configure_vl(self, avl, MachineReg::virt(dst));
                if self.place_vreg(destination).is_none() {
                    self.store_place(
                        destination,
                        MachineReg::virt(dst),
                        destination_ty,
                        self.memory_object_for_place(destination),
                    )?;
                }
            }
            VectorIntrinsic::Load { ty } => {
                require_arity(2)?;
                let dst = destination_vreg(self, vector_ty)?;
                let address = operand(self, 0)?;
                let vl = operand(self, 1)?;
                configure_vl(self, vl, MachineReg::phys(ZERO));
                let opcode = match ty {
                    crate::hir::tree::RvvVectorType::I8M1 => RvOpcode::Vle8V,
                    crate::hir::tree::RvvVectorType::I16M1 => RvOpcode::Vle16V,
                    crate::hir::tree::RvvVectorType::I32M1 => RvOpcode::Vle32V,
                    crate::hir::tree::RvvVectorType::I64M1 => RvOpcode::Vle64V,
                };
                self.inst(
                    MachineOpcode::Rv(opcode),
                    vec![reg(MachineReg::virt(dst)), reg(address)],
                );
            }
            VectorIntrinsic::Store { ty } => {
                require_arity(3)?;
                if destination.is_some() {
                    return Err(CompileError::new(
                        "RVV store intrinsic must not have a destination",
                    ));
                }
                let address = operand(self, 0)?;
                let value = operand(self, 1)?;
                let vl = operand(self, 2)?;
                configure_vl(self, vl, MachineReg::phys(ZERO));
                let opcode = match ty {
                    crate::hir::tree::RvvVectorType::I8M1 => RvOpcode::Vse8V,
                    crate::hir::tree::RvvVectorType::I16M1 => RvOpcode::Vse16V,
                    crate::hir::tree::RvvVectorType::I32M1 => RvOpcode::Vse32V,
                    crate::hir::tree::RvvVectorType::I64M1 => RvOpcode::Vse64V,
                };
                self.inst(MachineOpcode::Rv(opcode), vec![reg(value), reg(address)]);
            }
            VectorIntrinsic::MaskedStore { ty } => {
                require_arity(4)?;
                if destination.is_some() {
                    return Err(CompileError::new(
                        "RVV masked store intrinsic must not have a destination",
                    ));
                }
                let mask = operand(self, 0)?;
                let address = operand(self, 1)?;
                let value = operand(self, 2)?;
                let vl = operand(self, 3)?;
                configure_vl(self, vl, MachineReg::phys(ZERO));
                let opcode = match ty {
                    crate::hir::tree::RvvVectorType::I8M1 => RvOpcode::Vse8VMasked,
                    crate::hir::tree::RvvVectorType::I16M1 => RvOpcode::Vse16VMasked,
                    crate::hir::tree::RvvVectorType::I32M1 => RvOpcode::Vse32VMasked,
                    crate::hir::tree::RvvVectorType::I64M1 => RvOpcode::Vse64VMasked,
                };
                self.inst(
                    MachineOpcode::Rv(opcode),
                    vec![reg(value), reg(address), reg(mask)],
                );
            }
            VectorIntrinsic::Splat { .. } => {
                require_arity(2)?;
                let dst = destination_vreg(self, vector_ty)?;
                let scalar = operand(self, 0)?;
                let vl = operand(self, 1)?;
                configure_vl(self, vl, MachineReg::phys(ZERO));
                self.inst(
                    MachineOpcode::Rv(RvOpcode::VmvVx),
                    vec![reg(MachineReg::virt(dst)), reg(scalar)],
                );
            }
            VectorIntrinsic::Binary { op, .. } => {
                require_arity(3)?;
                let dst = destination_vreg(self, vector_ty)?;
                let lhs = operand(self, 0)?;
                let rhs = operand(self, 1)?;
                let vl = operand(self, 2)?;
                configure_vl(self, vl, MachineReg::phys(ZERO));
                let opcode = match op {
                    VectorBinaryOp::Add => RvOpcode::VaddVv,
                    VectorBinaryOp::Sub => RvOpcode::VsubVv,
                    VectorBinaryOp::Mul => RvOpcode::VmulVv,
                    VectorBinaryOp::BitAnd => RvOpcode::VandVv,
                    VectorBinaryOp::BitOr => RvOpcode::VorVv,
                    VectorBinaryOp::BitXor => RvOpcode::VxorVv,
                };
                self.inst(
                    MachineOpcode::Rv(opcode),
                    vec![reg(MachineReg::virt(dst)), reg(lhs), reg(rhs)],
                );
            }
            VectorIntrinsic::Compare { op, .. } => {
                require_arity(3)?;
                let dst = destination_vreg(self, mask_ty)?;
                let lhs = operand(self, 0)?;
                let rhs = operand(self, 1)?;
                let vl = operand(self, 2)?;
                configure_vl(self, vl, MachineReg::phys(ZERO));
                let opcode = match op {
                    VectorCompareOp::Equal => RvOpcode::VmseqVv,
                };
                self.inst(
                    MachineOpcode::Rv(opcode),
                    vec![reg(MachineReg::virt(dst)), reg(lhs), reg(rhs)],
                );
            }
        }
        Ok(true)
    }

    fn stage_call_args(
        &mut self,
        args: &[LirOperand],
        layout: &Rv64CallLayout,
    ) -> Result<(), CompileError> {
        if args.len() != layout.args.len() {
            return Err(CompileError::new(format!(
                "ABI argument layout mismatch: {} args, {} locations",
                args.len(),
                layout.args.len()
            )));
        }
        if layout.outgoing_stack_bytes > self.machine.max_outgoing_arg_bytes {
            self.machine.max_outgoing_arg_bytes = layout.outgoing_stack_bytes;
        }

        for (index, (arg, bound)) in args.iter().zip(layout.args.iter().copied()).enumerate() {
            let expected = scalar_abi_mir_type(bound.abi);
            let actual = self.operand_type(arg)?;
            if !abi_types_compatible(expected, actual) {
                return Err(CompileError::new(format!(
                    "ABI call argument {index} has type {:?} but plan requires {:?}",
                    actual, expected
                )));
            }
        }

        let values = args
            .iter()
            .zip(layout.args.iter().copied())
            .map(|(arg, bound)| {
                let ty = scalar_abi_mir_type(bound.abi);
                self.lower_operand(arg, ty).map(|value| (value, ty))
            })
            .collect::<Result<Vec<_>, _>>()?;

        for ((value, ty), bound) in values.iter().copied().zip(layout.args.iter().copied()) {
            if let Rv64ArgLocation::Stack { byte_offset } = bound.location {
                self.store_outgoing_stack_arg(value, ty, bound.abi, byte_offset);
            }
        }

        let mut copies = Vec::new();
        for ((value, ty), bound) in values.into_iter().zip(layout.args.iter().copied()) {
            match bound.location {
                Rv64ArgLocation::FloatReg(dst) => {
                    copies.push(reg(MachineReg::phys(dst)));
                    copies.push(reg(value));
                }
                Rv64ArgLocation::IntReg(dst) => {
                    let value = if matches!(ty, MirType::F32 | MirType::F64) {
                        let bits_ty = if ty == MirType::F64 {
                            MirType::CInteger(CIntegerKind::Long(crate::hir::IntSign::Unsigned))
                        } else {
                            MirType::I32
                        };
                        let bits = self.temp(RegClass::Int, Some(bits_ty), "float_arg_bits");
                        // Preserve the float bit pattern while changing only
                        // register classes for the integer-convention fallback.
                        self.inst(
                            MachineOpcode::Rv(if ty == MirType::F64 {
                                RvOpcode::FmvXD
                            } else {
                                RvOpcode::FmvXW
                            }),
                            vec![reg(MachineReg::virt(bits)), reg(value)],
                        );
                        MachineReg::virt(bits)
                    } else {
                        self.extend_scalar_for_abi(value, ty, bound.abi)
                    };
                    copies.push(reg(MachineReg::phys(dst)));
                    copies.push(reg(value));
                }
                Rv64ArgLocation::Stack { .. } => {}
            }
        }
        self.inst(MachineOpcode::Pseudo(PseudoOpcode::ParallelCopy), copies);
        Ok(())
    }

    fn store_outgoing_stack_arg(
        &mut self,
        value: MachineReg,
        ty: MirType,
        abi: ScalarAbi,
        offset: i64,
    ) {
        let value = match ty {
            MirType::F32 | MirType::F64 | MirType::Pointer { .. } => value,
            MirType::I32 | MirType::CInteger(_) => self.extend_scalar_for_abi(value, ty, abi),
            MirType::Void => return,
            MirType::Vector(_) | MirType::Mask(_) => return,
        };
        self.inst(
            MachineOpcode::Rv(match ty {
                MirType::F32 => RvOpcode::Fsw,
                MirType::F64 => RvOpcode::Fsd,
                MirType::I32 | MirType::CInteger(_) | MirType::Pointer { .. } => RvOpcode::Sd,
                MirType::Void => return,
                MirType::Vector(_) | MirType::Mask(_) => return,
            }),
            vec![
                reg(value),
                reg(MachineReg::phys(super::target::SP)),
                MachineOperand::imm(offset),
            ],
        );
    }

    fn extend_scalar_for_abi(
        &mut self,
        value: MachineReg,
        ty: MirType,
        abi: ScalarAbi,
    ) -> MachineReg {
        if abi.class != crate::hir::abi::ScalarAbiClass::Integer {
            return value;
        }
        match abi.extension {
            AbiExtension::None => value,
            // PERF: RV64 I32 producers already maintain the psABI-required sign-extended
            // representation (word arithmetic, `lw`, constants, and ABI inputs). Avoiding
            // a redundant `addiw rd, rs, 0` removes one instruction at every legacy I32
            // call/return boundary; `mir_riscv` locks the producer and ABI paths.
            AbiExtension::SignExtend32To64 if ty == MirType::I32 => value,
            AbiExtension::SignExtend32To64 => self.sign_extend_i32_to_i64(value),
            AbiExtension::SignExtendTo32ThenSignExtend64
            | AbiExtension::ZeroExtendTo32ThenSignExtend64 => {
                let normalized = self.normalize_abi_input(value, ty);
                self.sign_extend_i32_to_i64(normalized)
            }
        }
    }

    fn sign_extend_i32_to_i64(&mut self, value: MachineReg) -> MachineReg {
        let dst = self.temp(RegClass::Int, Some(MirType::I32), "sext_i32");
        self.inst(
            MachineOpcode::Rv(RvOpcode::Addiw),
            vec![
                reg(MachineReg::virt(dst)),
                reg(value),
                MachineOperand::imm(0),
            ],
        );
        MachineReg::virt(dst)
    }

    fn normalize_integer_value(&mut self, value: MachineReg, ty: ScalarType) -> MachineReg {
        if ty == ScalarType::CInteger(CIntegerKind::Bool) {
            let dst = self.temp(RegClass::Int, Some(scalar_mir_type(ty)), "bool_norm");
            self.inst(
                MachineOpcode::Rv(RvOpcode::Sltu),
                vec![
                    reg(MachineReg::virt(dst)),
                    reg(MachineReg::phys(ZERO)),
                    reg(value),
                ],
            );
            return MachineReg::virt(dst);
        }
        let bits = integer_scalar_bits(ty);
        if bits >= 64 {
            return value;
        }
        if integer_scalar_is_signed(ty) && bits == 32 {
            return self.sign_extend_i32_to_i64(value);
        }
        let left = self.temp(RegClass::Int, Some(scalar_mir_type(ty)), "int_norm_l");
        self.inst(
            MachineOpcode::Rv(RvOpcode::Slli),
            vec![
                reg(MachineReg::virt(left)),
                reg(value),
                MachineOperand::imm(i64::from(64 - bits)),
            ],
        );
        let dst = self.temp(RegClass::Int, Some(scalar_mir_type(ty)), "int_norm");
        let opcode = if integer_scalar_is_signed(ty) {
            RvOpcode::Srai
        } else {
            RvOpcode::Srli
        };
        self.inst(
            MachineOpcode::Rv(opcode),
            vec![
                reg(MachineReg::virt(dst)),
                reg(MachineReg::virt(left)),
                MachineOperand::imm(i64::from(64 - bits)),
            ],
        );
        MachineReg::virt(dst)
    }

    fn normalize_abi_input(&mut self, value: MachineReg, ty: MirType) -> MachineReg {
        match ty {
            MirType::CInteger(kind) => {
                self.normalize_integer_value(value, ScalarType::CInteger(kind))
            }
            MirType::Void
            | MirType::I32
            | MirType::F32
            | MirType::F64
            | MirType::Pointer { .. }
            | MirType::Vector(_)
            | MirType::Mask(_) => value,
        }
    }

    fn lower_rvalue(
        &mut self,
        rvalue: &LirRvalue,
        expected: MirType,
    ) -> Result<MachineReg, CompileError> {
        match rvalue {
            LirRvalue::Use(operand) => self.lower_operand(operand, expected),
            LirRvalue::Unary { op, arg, ty } => {
                let arg = self.lower_operand(arg, scalar_mir_type(*ty))?;
                let dst = self.temp(
                    reg_class_for_scalar(*ty),
                    Some(scalar_mir_type(*ty)),
                    "unary",
                );
                match (op, ty) {
                    (MirUnaryOp::Pos, _) => self.inst(
                        MachineOpcode::Pseudo(PseudoOpcode::Copy),
                        vec![reg(MachineReg::virt(dst)), reg(arg)],
                    ),
                    (MirUnaryOp::Neg, ScalarType::I32 | ScalarType::CInteger(_)) => self.inst(
                        MachineOpcode::Rv(integer_sub_opcode(*ty)),
                        vec![
                            reg(MachineReg::virt(dst)),
                            reg(MachineReg::phys(ZERO)),
                            reg(arg),
                        ],
                    ),
                    (MirUnaryOp::Neg, ScalarType::F32) => self.inst(
                        MachineOpcode::Rv(RvOpcode::FsgnjnS),
                        vec![reg(MachineReg::virt(dst)), reg(arg), reg(arg)],
                    ),
                    (MirUnaryOp::Neg, ScalarType::F64) => self.inst(
                        MachineOpcode::Rv(RvOpcode::FsgnjnD),
                        vec![reg(MachineReg::virt(dst)), reg(arg), reg(arg)],
                    ),
                    (MirUnaryOp::Not, ScalarType::I32 | ScalarType::CInteger(_)) => self.inst(
                        MachineOpcode::Rv(RvOpcode::Sltiu),
                        vec![reg(MachineReg::virt(dst)), reg(arg), MachineOperand::imm(1)],
                    ),
                    (MirUnaryOp::Not, ScalarType::F32) => {
                        let zero = self.temp(RegClass::Float, Some(MirType::F32), "fzero");
                        let eq = self.temp(RegClass::Int, Some(MirType::I32), "feqz");
                        self.inst(
                            MachineOpcode::Rv(RvOpcode::FcvtSW),
                            vec![reg(MachineReg::virt(zero)), reg(MachineReg::phys(ZERO))],
                        );
                        self.inst(
                            MachineOpcode::Rv(RvOpcode::FeqS),
                            vec![
                                reg(MachineReg::virt(eq)),
                                reg(arg),
                                reg(MachineReg::virt(zero)),
                            ],
                        );
                        return Ok(MachineReg::virt(eq));
                    }
                    (MirUnaryOp::Not, ScalarType::F64) => {
                        let zero = self.temp(RegClass::Float, Some(MirType::F64), "dzero");
                        let eq = self.temp(RegClass::Int, Some(MirType::I32), "deqz");
                        self.inst(
                            MachineOpcode::Rv(RvOpcode::FmvDX),
                            vec![reg(MachineReg::virt(zero)), reg(MachineReg::phys(ZERO))],
                        );
                        self.inst(
                            MachineOpcode::Rv(RvOpcode::FeqD),
                            vec![
                                reg(MachineReg::virt(eq)),
                                reg(arg),
                                reg(MachineReg::virt(zero)),
                            ],
                        );
                        return Ok(MachineReg::virt(eq));
                    }
                }
                Ok(MachineReg::virt(dst))
            }
            LirRvalue::Binary { op, lhs, rhs, ty } => self.lower_binary(*op, lhs, rhs, *ty),
            LirRvalue::Cast { arg, from, to } => self.lower_cast(arg, *from, *to),
            LirRvalue::AddressOf(place) => self.place_address(place),
            LirRvalue::Load(place) => self.load_place(place, expected),
            LirRvalue::LoadPointer { place, pointee } => {
                self.load_place(place, MirType::Pointer { pointee: *pointee })
            }
        }
    }

    fn lower_binary(
        &mut self,
        op: MirBinaryOp,
        lhs: &LirOperand,
        rhs: &LirOperand,
        ty: ScalarType,
    ) -> Result<MachineReg, CompileError> {
        let mir_ty = scalar_mir_type(ty);
        if ty == ScalarType::I32 {
            if let Some(value) = const_i32(rhs) {
                if let Some(result) = self.lower_i32_const_rhs_binary(op, lhs, value)? {
                    return Ok(result);
                }
            }
            if op == MirBinaryOp::Sub && const_i32(lhs) == Some(0) {
                let rhs = self.lower_operand(rhs, MirType::I32)?;
                let dst = self.temp(RegClass::Int, Some(MirType::I32), "neg");
                // PERF: x0 is the architectural i32 zero, so using it as the
                // minuend removes one LoadImm and its integer live range.
                self.rv3(RvOpcode::Subw, dst, MachineReg::phys(ZERO), rhs);
                return Ok(MachineReg::virt(dst));
            }
            if matches!(
                op,
                MirBinaryOp::Add
                    | MirBinaryOp::Mul
                    | MirBinaryOp::BitAnd
                    | MirBinaryOp::BitOr
                    | MirBinaryOp::BitXor
                    | MirBinaryOp::Eq
                    | MirBinaryOp::Ne
            ) {
                if let Some(value) = const_i32(lhs) {
                    if let Some(result) = self.lower_i32_const_rhs_binary(op, rhs, value)? {
                        return Ok(result);
                    }
                }
            }
            if is_comparison_op(op) {
                if let Some(value) = const_i32(lhs) {
                    if let Some(result) =
                        self.lower_i32_const_rhs_binary(reverse_compare(op), rhs, value)?
                    {
                        return Ok(result);
                    }
                }
            }
        }
        let mut lhs = self.lower_operand(lhs, mir_ty)?;
        let mut rhs = self.lower_operand(rhs, mir_ty)?;
        if matches!(ty, ScalarType::CInteger(_)) {
            lhs = self.normalize_integer_value(lhs, ty);
            rhs = self.normalize_integer_value(rhs, ty);
        }
        let result_ty = if is_comparison_op(op) {
            MirType::I32
        } else {
            mir_ty
        };
        let dst = self.temp(
            reg_class_for_type(result_ty).unwrap_or_else(|| reg_class_for_scalar(ty)),
            Some(result_ty),
            "bin",
        );
        match (op, ty) {
            (MirBinaryOp::Eq, ScalarType::I32 | ScalarType::CInteger(_)) => {
                let tmp = self.temp(RegClass::Int, Some(MirType::I32), "cmp");
                self.inst(
                    MachineOpcode::Rv(RvOpcode::Sub),
                    vec![reg(MachineReg::virt(tmp)), reg(lhs), reg(rhs)],
                );
                self.inst(
                    MachineOpcode::Rv(RvOpcode::Sltiu),
                    vec![
                        reg(MachineReg::virt(dst)),
                        reg(MachineReg::virt(tmp)),
                        MachineOperand::imm(1),
                    ],
                );
            }
            (MirBinaryOp::Ne, ScalarType::I32 | ScalarType::CInteger(_)) => {
                let tmp = self.temp(RegClass::Int, Some(MirType::I32), "cmp");
                self.inst(
                    MachineOpcode::Rv(RvOpcode::Sub),
                    vec![reg(MachineReg::virt(tmp)), reg(lhs), reg(rhs)],
                );
                self.inst(
                    MachineOpcode::Rv(RvOpcode::Sltu),
                    vec![
                        reg(MachineReg::virt(dst)),
                        reg(MachineReg::phys(ZERO)),
                        reg(MachineReg::virt(tmp)),
                    ],
                );
            }
            (MirBinaryOp::Lt, ScalarType::I32 | ScalarType::CInteger(_)) => {
                self.rv3(integer_slt_opcode(ty), dst, lhs, rhs)
            }
            (MirBinaryOp::Le, ScalarType::I32 | ScalarType::CInteger(_)) => {
                self.rv3(integer_slt_opcode(ty), dst, rhs, lhs);
                self.inst(
                    MachineOpcode::Rv(RvOpcode::Xori),
                    vec![
                        reg(MachineReg::virt(dst)),
                        reg(MachineReg::virt(dst)),
                        MachineOperand::imm(1),
                    ],
                );
            }
            (MirBinaryOp::Gt, ScalarType::I32 | ScalarType::CInteger(_)) => {
                self.rv3(integer_slt_opcode(ty), dst, rhs, lhs)
            }
            (MirBinaryOp::Ge, ScalarType::I32 | ScalarType::CInteger(_)) => {
                self.rv3(integer_slt_opcode(ty), dst, lhs, rhs);
                self.inst(
                    MachineOpcode::Rv(RvOpcode::Xori),
                    vec![
                        reg(MachineReg::virt(dst)),
                        reg(MachineReg::virt(dst)),
                        MachineOperand::imm(1),
                    ],
                );
            }
            (MirBinaryOp::Add, ScalarType::I32 | ScalarType::CInteger(_)) => {
                self.rv3(integer_add_opcode(ty), dst, lhs, rhs)
            }
            (MirBinaryOp::Sub, ScalarType::I32 | ScalarType::CInteger(_)) => {
                self.rv3(integer_sub_opcode(ty), dst, lhs, rhs)
            }
            (MirBinaryOp::Mul, ScalarType::I32 | ScalarType::CInteger(_)) => {
                self.rv3(integer_mul_opcode(ty), dst, lhs, rhs)
            }
            (MirBinaryOp::Div, ScalarType::I32 | ScalarType::CInteger(_)) => {
                self.rv3(integer_div_opcode(ty), dst, lhs, rhs)
            }
            (MirBinaryOp::Rem, ScalarType::I32 | ScalarType::CInteger(_)) => {
                self.rv3(integer_rem_opcode(ty), dst, lhs, rhs)
            }
            (MirBinaryOp::BitAnd, ScalarType::I32 | ScalarType::CInteger(_)) => {
                self.rv3(RvOpcode::And, dst, lhs, rhs)
            }
            (MirBinaryOp::BitOr, ScalarType::I32 | ScalarType::CInteger(_)) => {
                self.rv3(RvOpcode::Or, dst, lhs, rhs)
            }
            (MirBinaryOp::BitXor, ScalarType::I32 | ScalarType::CInteger(_)) => {
                self.rv3(RvOpcode::Xor, dst, lhs, rhs)
            }
            (MirBinaryOp::Shl, ScalarType::I32 | ScalarType::CInteger(_)) => {
                self.rv3(integer_sll_opcode(ty), dst, lhs, rhs)
            }
            (MirBinaryOp::Shr, ScalarType::I32 | ScalarType::CInteger(_)) => {
                self.rv3(integer_srl_or_sra_opcode(ty), dst, lhs, rhs)
            }
            (MirBinaryOp::Eq, ScalarType::F32) => self.rv3(RvOpcode::FeqS, dst, lhs, rhs),
            (MirBinaryOp::Ne, ScalarType::F32) => {
                self.rv3(RvOpcode::FeqS, dst, lhs, rhs);
                self.inst(
                    MachineOpcode::Rv(RvOpcode::Xori),
                    vec![
                        reg(MachineReg::virt(dst)),
                        reg(MachineReg::virt(dst)),
                        MachineOperand::imm(1),
                    ],
                );
            }
            (MirBinaryOp::Lt, ScalarType::F32) => self.rv3(RvOpcode::FltS, dst, lhs, rhs),
            (MirBinaryOp::Le, ScalarType::F32) => self.rv3(RvOpcode::FleS, dst, lhs, rhs),
            (MirBinaryOp::Gt, ScalarType::F32) => self.rv3(RvOpcode::FltS, dst, rhs, lhs),
            (MirBinaryOp::Ge, ScalarType::F32) => self.rv3(RvOpcode::FleS, dst, rhs, lhs),
            (MirBinaryOp::Add, ScalarType::F32) => self.rv3(RvOpcode::FaddS, dst, lhs, rhs),
            (MirBinaryOp::Sub, ScalarType::F32) => self.rv3(RvOpcode::FsubS, dst, lhs, rhs),
            (MirBinaryOp::Mul, ScalarType::F32) => self.rv3(RvOpcode::FmulS, dst, lhs, rhs),
            (MirBinaryOp::Div, ScalarType::F32) => self.rv3(RvOpcode::FdivS, dst, lhs, rhs),
            (MirBinaryOp::Eq, ScalarType::F64) => self.rv3(RvOpcode::FeqD, dst, lhs, rhs),
            (MirBinaryOp::Ne, ScalarType::F64) => {
                self.rv3(RvOpcode::FeqD, dst, lhs, rhs);
                self.inst(
                    MachineOpcode::Rv(RvOpcode::Xori),
                    vec![
                        reg(MachineReg::virt(dst)),
                        reg(MachineReg::virt(dst)),
                        MachineOperand::imm(1),
                    ],
                );
            }
            (MirBinaryOp::Lt, ScalarType::F64) => self.rv3(RvOpcode::FltD, dst, lhs, rhs),
            (MirBinaryOp::Le, ScalarType::F64) => self.rv3(RvOpcode::FleD, dst, lhs, rhs),
            (MirBinaryOp::Gt, ScalarType::F64) => self.rv3(RvOpcode::FltD, dst, rhs, lhs),
            (MirBinaryOp::Ge, ScalarType::F64) => self.rv3(RvOpcode::FleD, dst, rhs, lhs),
            (MirBinaryOp::Add, ScalarType::F64) => self.rv3(RvOpcode::FaddD, dst, lhs, rhs),
            (MirBinaryOp::Sub, ScalarType::F64) => self.rv3(RvOpcode::FsubD, dst, lhs, rhs),
            (MirBinaryOp::Mul, ScalarType::F64) => self.rv3(RvOpcode::FmulD, dst, lhs, rhs),
            (MirBinaryOp::Div, ScalarType::F64) => self.rv3(RvOpcode::FdivD, dst, lhs, rhs),
            (MirBinaryOp::And | MirBinaryOp::Or, _) => {
                return Err(CompileError::new(
                    "internal error: short-circuit op should not reach machine lowering",
                ));
            }
            (
                MirBinaryOp::Rem
                | MirBinaryOp::BitAnd
                | MirBinaryOp::BitOr
                | MirBinaryOp::BitXor
                | MirBinaryOp::Shl
                | MirBinaryOp::Shr,
                ScalarType::F32 | ScalarType::F64,
            ) => {
                return Err(CompileError::new("internal error: invalid float binary op"));
            }
        }
        Ok(MachineReg::virt(dst))
    }

    fn lower_i32_const_rhs_binary(
        &mut self,
        op: MirBinaryOp,
        lhs: &LirOperand,
        value: i32,
    ) -> Result<Option<MachineReg>, CompileError> {
        if !i32_const_rhs_binary_is_lowerable(op, value) {
            return Ok(None);
        }
        let lhs = self.lower_operand(lhs, MirType::I32)?;
        let dst = self.temp(RegClass::Int, Some(MirType::I32), "bin_imm");
        match op {
            MirBinaryOp::Add => {
                self.inst(
                    MachineOpcode::Rv(RvOpcode::Addiw),
                    vec![
                        reg(MachineReg::virt(dst)),
                        reg(lhs),
                        MachineOperand::imm(i64::from(value)),
                    ],
                );
            }
            MirBinaryOp::Sub => {
                self.inst(
                    MachineOpcode::Rv(RvOpcode::Addiw),
                    vec![
                        reg(MachineReg::virt(dst)),
                        reg(lhs),
                        MachineOperand::imm(-i64::from(value)),
                    ],
                );
            }
            MirBinaryOp::BitAnd if is_imm12(i64::from(value)) => {
                self.rv_imm12(RvOpcode::Andi, dst, lhs, i64::from(value))
            }
            MirBinaryOp::BitOr if is_imm12(i64::from(value)) => {
                self.rv_imm12(RvOpcode::Ori, dst, lhs, i64::from(value));
            }
            MirBinaryOp::BitXor if is_imm12(i64::from(value)) => {
                self.rv_imm12(RvOpcode::Xori, dst, lhs, i64::from(value))
            }
            MirBinaryOp::BitAnd => {
                self.rv_i32_const_reg_op(RvOpcode::And, dst, lhs, value);
            }
            MirBinaryOp::BitOr => {
                self.rv_i32_const_reg_op(RvOpcode::Or, dst, lhs, value);
            }
            MirBinaryOp::BitXor => {
                self.rv_i32_const_reg_op(RvOpcode::Xor, dst, lhs, value);
            }
            MirBinaryOp::Shl => {
                self.inst(
                    MachineOpcode::Rv(RvOpcode::Slliw),
                    vec![
                        reg(MachineReg::virt(dst)),
                        reg(lhs),
                        MachineOperand::imm(i64::from(value)),
                    ],
                );
            }
            MirBinaryOp::Shr => {
                self.inst(
                    MachineOpcode::Rv(RvOpcode::Sraiw),
                    vec![
                        reg(MachineReg::virt(dst)),
                        reg(lhs),
                        MachineOperand::imm(i64::from(value)),
                    ],
                );
            }
            MirBinaryOp::Mul => {
                let lowered = self.lower_i32_mul_const(lhs, dst, value);
                debug_assert!(lowered);
            }
            MirBinaryOp::Div if value == 3 => {
                self.lower_i32_div_three(lhs, dst);
            }
            MirBinaryOp::Div if is_positive_power_of_two_i32(value) => {
                self.lower_i32_div_pow2(lhs, dst, value);
            }
            MirBinaryOp::Div => {
                if !self.lower_i32_div_magic(lhs, dst, value) {
                    return Ok(None);
                }
            }
            MirBinaryOp::Rem if is_positive_power_of_two_i32(value) => {
                self.lower_i32_rem_pow2(lhs, dst, value);
            }
            MirBinaryOp::Rem => {
                if !self.lower_i32_rem_magic(lhs, dst, value) {
                    return Ok(None);
                }
            }
            MirBinaryOp::Eq if value == 0 => {
                // Unsigned x < 1 is true only for zero, avoiding a subtract-by-zero temp.
                self.inst(
                    MachineOpcode::Rv(RvOpcode::Sltiu),
                    vec![reg(MachineReg::virt(dst)), reg(lhs), MachineOperand::imm(1)],
                );
            }
            MirBinaryOp::Ne if value == 0 => {
                // Unsigned 0 < x is true for every nonzero bit pattern.
                self.inst(
                    MachineOpcode::Rv(RvOpcode::Sltu),
                    vec![
                        reg(MachineReg::virt(dst)),
                        reg(MachineReg::phys(ZERO)),
                        reg(lhs),
                    ],
                );
            }
            MirBinaryOp::Lt | MirBinaryOp::Le | MirBinaryOp::Gt | MirBinaryOp::Ge if value == 0 => {
                let zero = MachineReg::phys(ZERO);
                let (slt_lhs, slt_rhs, invert) = match op {
                    MirBinaryOp::Lt => (lhs, zero, false),
                    MirBinaryOp::Le => (zero, lhs, true),
                    MirBinaryOp::Gt => (zero, lhs, false),
                    MirBinaryOp::Ge => (lhs, zero, true),
                    _ => unreachable!(),
                };
                // Use x0 directly; loading integer zero only lengthens the compare live range.
                self.inst(
                    MachineOpcode::Rv(RvOpcode::Slt),
                    vec![reg(MachineReg::virt(dst)), reg(slt_lhs), reg(slt_rhs)],
                );
                if invert {
                    self.inst(
                        MachineOpcode::Rv(RvOpcode::Xori),
                        vec![
                            reg(MachineReg::virt(dst)),
                            reg(MachineReg::virt(dst)),
                            MachineOperand::imm(1),
                        ],
                    );
                }
            }
            _ => return Ok(None),
        }
        Ok(Some(MachineReg::virt(dst)))
    }

    fn rv_imm12(&mut self, opcode: RvOpcode, dst: MachineVRegId, lhs: MachineReg, imm: i64) {
        self.inst(
            MachineOpcode::Rv(opcode),
            vec![
                reg(MachineReg::virt(dst)),
                reg(lhs),
                MachineOperand::imm(imm),
            ],
        );
    }

    fn rv_i32_const_reg_op(
        &mut self,
        opcode: RvOpcode,
        dst: MachineVRegId,
        lhs: MachineReg,
        value: i32,
    ) {
        let rhs = self.const_reg(ConstValue::I32(value), MirType::I32);
        self.inst(
            MachineOpcode::Rv(opcode),
            vec![reg(MachineReg::virt(dst)), reg(lhs), reg(rhs)],
        );
    }

    fn lower_i32_mul_const(&mut self, lhs: MachineReg, dst: MachineVRegId, value: i32) -> bool {
        if value == 0 {
            self.inst(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![reg(MachineReg::virt(dst)), MachineOperand::imm(0)],
            );
            return true;
        }
        if value == 1 {
            self.inst(
                MachineOpcode::Pseudo(PseudoOpcode::Copy),
                vec![reg(MachineReg::virt(dst)), reg(lhs)],
            );
            return true;
        }
        if value == -1 {
            self.inst(
                MachineOpcode::Rv(RvOpcode::Subw),
                vec![
                    reg(MachineReg::virt(dst)),
                    reg(MachineReg::phys(ZERO)),
                    reg(lhs),
                ],
            );
            return true;
        }
        if value <= 0 {
            return false;
        }
        let value = value as u32;
        if value.is_power_of_two() {
            self.inst(
                MachineOpcode::Rv(RvOpcode::Slliw),
                vec![
                    reg(MachineReg::virt(dst)),
                    reg(lhs),
                    MachineOperand::imm(i64::from(value.trailing_zeros())),
                ],
            );
            return true;
        }
        if let Some(parts) = shift_add_parts(value, 3) {
            let result = self.lower_shift_add(lhs, &parts);
            self.inst(
                MachineOpcode::Pseudo(PseudoOpcode::Copy),
                vec![reg(MachineReg::virt(dst)), reg(result)],
            );
            return true;
        }
        if let Some((base_shift, subtract_parts)) = shift_sub_parts(value, 2) {
            let base = self.shift_i32_left(lhs, base_shift);
            let subtract = self.lower_shift_add(lhs, &subtract_parts);
            self.inst(
                MachineOpcode::Rv(RvOpcode::Subw),
                vec![reg(MachineReg::virt(dst)), reg(base), reg(subtract)],
            );
            return true;
        }
        false
    }

    fn lower_i32_div_three(&mut self, lhs: MachineReg, dst: MachineVRegId) {
        let magic = self.const_reg(ConstValue::I32(0x5555_5556), MirType::I32);
        let product = self.temp(RegClass::Int, None, "div3_product");
        let high = self.temp(RegClass::Int, Some(MirType::I32), "div3_high");
        let sign = self.temp(RegClass::Int, Some(MirType::I32), "div3_sign");
        self.inst(
            MachineOpcode::Rv(RvOpcode::Mul),
            vec![reg(MachineReg::virt(product)), reg(lhs), reg(magic)],
        );
        self.inst(
            MachineOpcode::Rv(RvOpcode::Srai),
            vec![
                reg(MachineReg::virt(high)),
                reg(MachineReg::virt(product)),
                MachineOperand::imm(32),
            ],
        );
        self.inst(
            MachineOpcode::Rv(RvOpcode::Sraiw),
            vec![
                reg(MachineReg::virt(sign)),
                reg(lhs),
                MachineOperand::imm(31),
            ],
        );
        self.inst(
            MachineOpcode::Rv(RvOpcode::Subw),
            vec![
                reg(MachineReg::virt(dst)),
                reg(MachineReg::virt(high)),
                reg(MachineReg::virt(sign)),
            ],
        );
    }

    fn lower_i32_div_magic(&mut self, lhs: MachineReg, dst: MachineVRegId, divisor: i32) -> bool {
        let Some(magic) = signed_div_magic_positive(divisor) else {
            return false;
        };
        self.lower_i32_magic_quotient(lhs, dst, magic);
        true
    }

    fn lower_i32_rem_magic(&mut self, lhs: MachineReg, dst: MachineVRegId, divisor: i32) -> bool {
        let Some(magic) = signed_div_magic_positive(divisor) else {
            return false;
        };
        let quotient = self.temp(RegClass::Int, Some(MirType::I32), "rem_magic_quotient");
        self.lower_i32_magic_quotient(lhs, quotient, magic);

        let scaled = self.temp(RegClass::Int, Some(MirType::I32), "rem_magic_scaled");
        // PERF: Two-bit constants need at most two dependent ALU operations
        // (one shift and one add when bit zero is present). Wider constants
        // use MULW to cap code size, live ranges, and critical-path depth.
        let cheaply_scaled = (divisor as u32).count_ones() <= 2
            && self.lower_i32_mul_const(MachineReg::virt(quotient), scaled, divisor);
        if !cheaply_scaled {
            let divisor = self.const_reg(ConstValue::I32(divisor), MirType::I32);
            self.inst(
                MachineOpcode::Rv(RvOpcode::Mulw),
                vec![
                    reg(MachineReg::virt(scaled)),
                    reg(MachineReg::virt(quotient)),
                    reg(divisor),
                ],
            );
        }
        self.inst(
            MachineOpcode::Rv(RvOpcode::Subw),
            vec![
                reg(MachineReg::virt(dst)),
                reg(lhs),
                reg(MachineReg::virt(scaled)),
            ],
        );
        true
    }

    fn lower_i32_magic_quotient(
        &mut self,
        lhs: MachineReg,
        dst: MachineVRegId,
        magic: SignedDivMagic,
    ) {
        let multiplier = self.const_reg(ConstValue::I32(magic.multiplier), MirType::I32);
        let product = self.temp(RegClass::Int, None, "div_magic_product");
        let high = self.temp(RegClass::Int, Some(MirType::I32), "div_magic_high");
        self.inst(
            MachineOpcode::Rv(RvOpcode::Mul),
            vec![reg(MachineReg::virt(product)), reg(lhs), reg(multiplier)],
        );
        self.inst(
            MachineOpcode::Rv(RvOpcode::Srai),
            vec![
                reg(MachineReg::virt(high)),
                reg(MachineReg::virt(product)),
                MachineOperand::imm(32),
            ],
        );

        let mut quotient = MachineReg::virt(high);
        if magic.multiplier < 0 {
            let adjusted = self.temp(RegClass::Int, Some(MirType::I32), "div_magic_adjusted");
            self.inst(
                MachineOpcode::Rv(RvOpcode::Addw),
                vec![reg(MachineReg::virt(adjusted)), reg(quotient), reg(lhs)],
            );
            quotient = MachineReg::virt(adjusted);
        }
        if magic.shift != 0 {
            let shifted = self.temp(RegClass::Int, Some(MirType::I32), "div_magic_shifted");
            self.inst(
                MachineOpcode::Rv(RvOpcode::Sraiw),
                vec![
                    reg(MachineReg::virt(shifted)),
                    reg(quotient),
                    MachineOperand::imm(i64::from(magic.shift)),
                ],
            );
            quotient = MachineReg::virt(shifted);
        }

        let negative = self.temp(RegClass::Int, Some(MirType::I32), "div_magic_negative");
        self.inst(
            MachineOpcode::Rv(RvOpcode::Srliw),
            vec![
                reg(MachineReg::virt(negative)),
                reg(quotient),
                MachineOperand::imm(31),
            ],
        );
        self.inst(
            MachineOpcode::Rv(RvOpcode::Addw),
            vec![
                reg(MachineReg::virt(dst)),
                reg(quotient),
                reg(MachineReg::virt(negative)),
            ],
        );
    }

    fn lower_shift_add(&mut self, value: MachineReg, shifts: &[u32]) -> MachineReg {
        let mut iter = shifts.iter().copied();
        let mut acc = self.shift_i32_left(value, iter.next().unwrap_or(0));
        for shift in iter {
            let rhs = self.shift_i32_left(value, shift);
            let dst = self.temp(RegClass::Int, Some(MirType::I32), "mul_add");
            self.inst(
                MachineOpcode::Rv(RvOpcode::Addw),
                vec![reg(MachineReg::virt(dst)), reg(acc), reg(rhs)],
            );
            acc = MachineReg::virt(dst);
        }
        acc
    }

    fn shift_i32_left(&mut self, value: MachineReg, shift: u32) -> MachineReg {
        if shift == 0 {
            return value;
        }
        let dst = self.temp(RegClass::Int, Some(MirType::I32), "mul_shift");
        self.inst(
            MachineOpcode::Rv(RvOpcode::Slliw),
            vec![
                reg(MachineReg::virt(dst)),
                reg(value),
                MachineOperand::imm(i64::from(shift)),
            ],
        );
        MachineReg::virt(dst)
    }

    fn lower_i32_div_pow2(&mut self, lhs: MachineReg, dst: MachineVRegId, divisor: i32) {
        if divisor == 1 {
            self.inst(
                MachineOpcode::Pseudo(PseudoOpcode::Copy),
                vec![reg(MachineReg::virt(dst)), reg(lhs)],
            );
            return;
        }
        let shift = divisor.trailing_zeros();
        let (adjusted, _) = self.signed_div_pow2_adjusted(lhs, shift);
        self.inst(
            MachineOpcode::Rv(RvOpcode::Sraiw),
            vec![
                reg(MachineReg::virt(dst)),
                reg(adjusted),
                MachineOperand::imm(i64::from(shift)),
            ],
        );
    }

    fn lower_i32_rem_pow2(&mut self, lhs: MachineReg, dst: MachineVRegId, divisor: i32) {
        if divisor == 1 {
            self.inst(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![reg(MachineReg::virt(dst)), MachineOperand::imm(0)],
            );
            return;
        }
        if divisor == 2 {
            self.lower_i32_rem_two(lhs, dst);
            return;
        }
        let shift = divisor.trailing_zeros();
        let mask = divisor - 1;
        let (adjusted, bias) = self.signed_div_pow2_adjusted(lhs, shift);
        if is_imm12(i64::from(mask)) {
            // PERF: `adjusted` has a non-negative low-bit remainder. Masking
            // it and subtracting the same truncation bias saves the quotient
            // SRAIW/SLLIW pair's SLLIW (crypto-1 `% 256`: one instruction per
            // hot iteration) without materializing another constant.
            let magnitude = self.temp(RegClass::Int, Some(MirType::I32), "rem_magnitude");
            self.inst(
                MachineOpcode::Rv(RvOpcode::Andi),
                vec![
                    reg(MachineReg::virt(magnitude)),
                    reg(adjusted),
                    MachineOperand::imm(i64::from(mask)),
                ],
            );
            self.inst(
                MachineOpcode::Rv(RvOpcode::Subw),
                vec![
                    reg(MachineReg::virt(dst)),
                    reg(MachineReg::virt(magnitude)),
                    reg(bias),
                ],
            );
            return;
        }
        let quotient_scaled = self.temp(RegClass::Int, Some(MirType::I32), "rem_scaled");
        self.inst(
            MachineOpcode::Rv(RvOpcode::Sraiw),
            vec![
                reg(MachineReg::virt(quotient_scaled)),
                reg(adjusted),
                MachineOperand::imm(i64::from(shift)),
            ],
        );
        self.inst(
            MachineOpcode::Rv(RvOpcode::Slliw),
            vec![
                reg(MachineReg::virt(quotient_scaled)),
                reg(MachineReg::virt(quotient_scaled)),
                MachineOperand::imm(i64::from(shift)),
            ],
        );
        self.inst(
            MachineOpcode::Rv(RvOpcode::Subw),
            vec![
                reg(MachineReg::virt(dst)),
                reg(lhs),
                reg(MachineReg::virt(quotient_scaled)),
            ],
        );
    }

    fn lower_i32_rem_two(&mut self, lhs: MachineReg, dst: MachineVRegId) {
        let low = self.temp(RegClass::Int, Some(MirType::I32), "rem_lowbit");
        let sign = self.temp(RegClass::Int, Some(MirType::I32), "rem_sign");
        self.inst(
            MachineOpcode::Rv(RvOpcode::Andi),
            vec![reg(MachineReg::virt(low)), reg(lhs), MachineOperand::imm(1)],
        );
        self.inst(
            MachineOpcode::Rv(RvOpcode::Sraiw),
            vec![
                reg(MachineReg::virt(sign)),
                reg(lhs),
                MachineOperand::imm(31),
            ],
        );
        self.inst(
            MachineOpcode::Rv(RvOpcode::Xor),
            vec![
                reg(MachineReg::virt(dst)),
                reg(MachineReg::virt(low)),
                reg(MachineReg::virt(sign)),
            ],
        );
        self.inst(
            MachineOpcode::Rv(RvOpcode::Subw),
            vec![
                reg(MachineReg::virt(dst)),
                reg(MachineReg::virt(dst)),
                reg(MachineReg::virt(sign)),
            ],
        );
    }

    fn signed_div_pow2_adjusted(
        &mut self,
        lhs: MachineReg,
        shift: u32,
    ) -> (MachineReg, MachineReg) {
        debug_assert!((1..32).contains(&shift));
        let sign = self.temp(RegClass::Int, Some(MirType::I32), "div_sign");
        let bias = self.temp(RegClass::Int, Some(MirType::I32), "div_bias");
        let adjusted = self.temp(RegClass::Int, Some(MirType::I32), "div_adjusted");
        self.inst(
            MachineOpcode::Rv(RvOpcode::Sraiw),
            vec![
                reg(MachineReg::virt(sign)),
                reg(lhs),
                MachineOperand::imm(31),
            ],
        );
        // PERF: `sign` is exactly 0 or -1. A logical word shift therefore
        // materializes the truncation bias 0 or `2^shift - 1` in one
        // instruction, avoiding both a large mask register and its extended
        // loop live range (crypto-1 divides by 131072 in the hot RNG loop).
        self.inst(
            MachineOpcode::Rv(RvOpcode::Srliw),
            vec![
                reg(MachineReg::virt(bias)),
                reg(MachineReg::virt(sign)),
                MachineOperand::imm(i64::from(32 - shift)),
            ],
        );
        self.inst(
            MachineOpcode::Rv(RvOpcode::Addw),
            vec![
                reg(MachineReg::virt(adjusted)),
                reg(lhs),
                reg(MachineReg::virt(bias)),
            ],
        );
        (MachineReg::virt(adjusted), MachineReg::virt(bias))
    }

    fn lower_cast(
        &mut self,
        arg: &LirOperand,
        from: ScalarType,
        to: ScalarType,
    ) -> Result<MachineReg, CompileError> {
        let value = self.lower_operand(arg, scalar_mir_type(from))?;
        if from == to {
            return Ok(value);
        }
        if matches!(from, ScalarType::I32 | ScalarType::CInteger(_))
            && matches!(to, ScalarType::I32 | ScalarType::CInteger(_))
        {
            let value = self.normalize_integer_value(value, from);
            return Ok(self.normalize_integer_value(value, to));
        }
        if matches!(from, ScalarType::F32 | ScalarType::F64)
            && to == ScalarType::CInteger(CIntegerKind::Bool)
        {
            let zero = self.temp(RegClass::Float, Some(scalar_mir_type(from)), "fzero");
            self.inst(
                MachineOpcode::Rv(if from == ScalarType::F64 {
                    RvOpcode::FmvDX
                } else {
                    RvOpcode::FmvWX
                }),
                vec![
                    reg(MachineReg::virt(zero)),
                    reg(MachineReg::phys(super::target::ZERO)),
                ],
            );
            let eq = self.temp(RegClass::Int, Some(MirType::I32), "fbool_eqz");
            self.inst(
                MachineOpcode::Rv(if from == ScalarType::F64 {
                    RvOpcode::FeqD
                } else {
                    RvOpcode::FeqS
                }),
                vec![
                    reg(MachineReg::virt(eq)),
                    reg(value),
                    reg(MachineReg::virt(zero)),
                ],
            );
            let dst = self.temp(RegClass::Int, Some(scalar_mir_type(to)), "fbool");
            self.inst(
                MachineOpcode::Rv(RvOpcode::Xori),
                vec![
                    reg(MachineReg::virt(dst)),
                    reg(MachineReg::virt(eq)),
                    MachineOperand::imm(1),
                ],
            );
            return Ok(MachineReg::virt(dst));
        }
        let dst = self.temp(reg_class_for_scalar(to), Some(scalar_mir_type(to)), "cast");
        match (from, to) {
            (ScalarType::I32, ScalarType::F32) => self.inst(
                MachineOpcode::Rv(RvOpcode::FcvtSW),
                vec![reg(MachineReg::virt(dst)), reg(value)],
            ),
            (ScalarType::F32, ScalarType::I32) => self.inst(
                MachineOpcode::Rv(RvOpcode::FcvtWS),
                vec![reg(MachineReg::virt(dst)), reg(value)],
            ),
            (ScalarType::I32, ScalarType::F64) => self.inst(
                MachineOpcode::Rv(RvOpcode::FcvtDW),
                vec![reg(MachineReg::virt(dst)), reg(value)],
            ),
            (ScalarType::F64, ScalarType::I32) => self.inst(
                MachineOpcode::Rv(RvOpcode::FcvtWD),
                vec![reg(MachineReg::virt(dst)), reg(value)],
            ),
            (ScalarType::F32, ScalarType::F64) => self.inst(
                MachineOpcode::Rv(RvOpcode::FcvtDS),
                vec![reg(MachineReg::virt(dst)), reg(value)],
            ),
            (ScalarType::F64, ScalarType::F32) => self.inst(
                MachineOpcode::Rv(RvOpcode::FcvtSD),
                vec![reg(MachineReg::virt(dst)), reg(value)],
            ),
            (ScalarType::CInteger(_), ScalarType::F32) => {
                let value = self.normalize_integer_value(value, from);
                self.inst(
                    MachineOpcode::Rv(float_from_integer_opcode(from)),
                    vec![reg(MachineReg::virt(dst)), reg(value)],
                );
            }
            (ScalarType::F32, ScalarType::CInteger(_)) => {
                self.inst(
                    MachineOpcode::Rv(integer_from_float_opcode(to)),
                    vec![reg(MachineReg::virt(dst)), reg(value)],
                );
                return Ok(self.normalize_integer_value(MachineReg::virt(dst), to));
            }
            (ScalarType::CInteger(_), ScalarType::F64) => {
                let value = self.normalize_integer_value(value, from);
                self.inst(
                    MachineOpcode::Rv(double_from_integer_opcode(from)),
                    vec![reg(MachineReg::virt(dst)), reg(value)],
                );
            }
            (ScalarType::F64, ScalarType::CInteger(_)) => {
                self.inst(
                    MachineOpcode::Rv(integer_from_double_opcode(to)),
                    vec![reg(MachineReg::virt(dst)), reg(value)],
                );
                return Ok(self.normalize_integer_value(MachineReg::virt(dst), to));
            }
            _ => {
                return Err(CompileError::new(format!(
                    "unsupported scalar cast from {} to {}",
                    from.name(),
                    to.name()
                )));
            }
        }
        Ok(MachineReg::virt(dst))
    }

    fn lower_operand(
        &mut self,
        operand: &LirOperand,
        expected: MirType,
    ) -> Result<MachineReg, CompileError> {
        match operand {
            LirOperand::Const(value) => Ok(self.const_reg(*value, expected)),
            LirOperand::Copy(place) | LirOperand::Move(place) => self.place_value(place, expected),
        }
    }

    fn const_reg(&mut self, value: ConstValue, expected: MirType) -> MachineReg {
        match expected {
            MirType::F32 => {
                let dst = self.temp(RegClass::Float, Some(MirType::F32), "fconst");
                if value == ConstValue::F32(0) {
                    // PERF: exact +0.0 has the all-zero IEEE-754 bit pattern;
                    // moving x0 avoids a LoadImm and an integer live range.
                    self.inst(
                        MachineOpcode::Rv(RvOpcode::FmvWX),
                        vec![reg(MachineReg::virt(dst)), reg(MachineReg::phys(ZERO))],
                    );
                    return MachineReg::virt(dst);
                }
                let bits = match value {
                    ConstValue::F32(bits) => bits as i32,
                    ConstValue::F64(_) => value.to_f32().to_bits() as i32,
                    ConstValue::I32(value) => value,
                    ConstValue::Integer { .. } => value.to_i32(),
                };
                let int_tmp = self.temp(RegClass::Int, Some(MirType::I32), "fconst_bits");
                self.inst(
                    MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                    vec![
                        reg(MachineReg::virt(int_tmp)),
                        MachineOperand::imm(i64::from(bits)),
                    ],
                );
                match value {
                    ConstValue::F32(_) | ConstValue::F64(_) => self.inst(
                        MachineOpcode::Rv(RvOpcode::FmvWX),
                        vec![reg(MachineReg::virt(dst)), reg(MachineReg::virt(int_tmp))],
                    ),
                    ConstValue::I32(_) | ConstValue::Integer { .. } => self.inst(
                        MachineOpcode::Rv(RvOpcode::FcvtSW),
                        vec![reg(MachineReg::virt(dst)), reg(MachineReg::virt(int_tmp))],
                    ),
                }
                MachineReg::virt(dst)
            }
            MirType::F64 => {
                let dst = self.temp(RegClass::Float, Some(MirType::F64), "dconst");
                let bits = match value {
                    ConstValue::F64(bits) => bits,
                    _ => value.to_f64().to_bits(),
                };
                if bits == 0 {
                    self.inst(
                        MachineOpcode::Rv(RvOpcode::FmvDX),
                        vec![reg(MachineReg::virt(dst)), reg(MachineReg::phys(ZERO))],
                    );
                    return MachineReg::virt(dst);
                }
                let int_ty = MirType::CInteger(CIntegerKind::Long(crate::hir::IntSign::Unsigned));
                let int_tmp = self.temp(RegClass::Int, Some(int_ty), "dconst_bits");
                self.inst(
                    MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                    vec![
                        reg(MachineReg::virt(int_tmp)),
                        MachineOperand::imm(bits as i64),
                    ],
                );
                self.inst(
                    MachineOpcode::Rv(RvOpcode::FmvDX),
                    vec![reg(MachineReg::virt(dst)), reg(MachineReg::virt(int_tmp))],
                );
                MachineReg::virt(dst)
            }
            MirType::I32 | MirType::CInteger(_) | MirType::Pointer { .. } => {
                let dst = self.temp(RegClass::Int, Some(expected), "const");
                let immediate = if expected == MirType::I32 {
                    i64::from(value.to_i32())
                } else {
                    value.to_u64_bits() as i64
                };
                self.inst(
                    MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                    vec![reg(MachineReg::virt(dst)), MachineOperand::imm(immediate)],
                );
                MachineReg::virt(dst)
            }
            MirType::Void => MachineReg::phys(ZERO),
            MirType::Vector(_) | MirType::Mask(_) => MachineReg::phys(ZERO),
        }
    }

    fn zero_value(&mut self, ty: MirType) -> MachineReg {
        match ty {
            MirType::F32 => {
                let dst = self.temp(RegClass::Float, Some(MirType::F32), "fzero");
                self.inst(
                    MachineOpcode::Rv(RvOpcode::FmvWX),
                    vec![reg(MachineReg::virt(dst)), reg(MachineReg::phys(ZERO))],
                );
                MachineReg::virt(dst)
            }
            MirType::F64 => {
                let dst = self.temp(RegClass::Float, Some(MirType::F64), "dzero");
                self.inst(
                    MachineOpcode::Rv(RvOpcode::FmvDX),
                    vec![reg(MachineReg::virt(dst)), reg(MachineReg::phys(ZERO))],
                );
                MachineReg::virt(dst)
            }
            MirType::I32 | MirType::CInteger(_) | MirType::Pointer { .. } => MachineReg::phys(ZERO),
            MirType::Void => MachineReg::phys(ZERO),
            MirType::Vector(_) | MirType::Mask(_) => MachineReg::phys(ZERO),
        }
    }

    fn place_value(
        &mut self,
        place: &LirPlace,
        expected: MirType,
    ) -> Result<MachineReg, CompileError> {
        if let Some(vreg) = self.place_vreg(place) {
            return Ok(MachineReg::virt(vreg));
        }
        if matches!(expected, MirType::Pointer { .. }) && self.place_is_object(place) {
            return self.place_address(place);
        }
        self.load_place(place, expected)
    }

    fn load_place(
        &mut self,
        place: &LirPlace,
        expected: MirType,
    ) -> Result<MachineReg, CompileError> {
        if let Some((base, offset)) = self.const_index_base_offset(place)? {
            return Ok(self.load_addr_offset(
                base,
                expected,
                offset,
                self.memory_object_for_place(place),
            ));
        }
        let addr = self.place_address(place)?;
        let object = self.memory_object_for_place(place);
        Ok(self.load_addr(addr, expected, object))
    }

    fn store_place(
        &mut self,
        place: &LirPlace,
        value: MachineReg,
        ty: MirType,
        object: Option<MachineMemoryObject>,
    ) -> Result<(), CompileError> {
        if let Some(vreg) = self.place_vreg(place) {
            self.inst(
                MachineOpcode::Pseudo(PseudoOpcode::Copy),
                vec![reg(MachineReg::virt(vreg)), reg(value)],
            );
            return Ok(());
        }
        if let LirPlace::FrameObject(frame) = place {
            if self
                .lir
                .frame_objects
                .get(*frame)
                .is_some_and(|object| object.object.is_none())
            {
                self.store_to_frame(self.frame(*frame)?, value, ty, object);
                return Ok(());
            }
        }
        if let Some((base, offset)) = self.const_index_base_offset(place)? {
            self.store_addr_offset(base, value, ty, offset, object);
            return Ok(());
        }
        let addr = self.place_address(place)?;
        self.store_addr(addr, value, ty, object);
        Ok(())
    }

    fn const_index_base_offset(
        &mut self,
        place: &LirPlace,
    ) -> Result<Option<(MachineReg, i64)>, CompileError> {
        let (base, index, scale) = match place {
            LirPlace::Index {
                base,
                index: LirOperand::Const(ConstValue::I32(index)),
                stride,
                element,
            } => (
                base,
                index,
                address_scale(*stride, element.storage_bytes(), "LIR index")?,
            ),
            LirPlace::PointerIndex {
                base,
                index: LirOperand::Const(ConstValue::I32(index)),
                stride,
                ..
            } => (base, index, address_scale(*stride, 8, "LIR pointer index")?),
            _ => return Ok(None),
        };
        let offset = i64::from(*index)
            .checked_mul(scale)
            .ok_or_else(|| CompileError::new("constant LIR index byte offset overflows i64"))?;
        if !is_imm12(offset) {
            return Ok(None);
        }
        Ok(Some((self.place_address(base)?, offset)))
    }

    fn place_address(&mut self, place: &LirPlace) -> Result<MachineReg, CompileError> {
        match place {
            LirPlace::VReg(_) => Err(CompileError::new(
                "internal error: vreg unexpectedly needs an address",
            )),
            LirPlace::FrameObject(frame) => {
                let dst = self.temp(
                    RegClass::Int,
                    Some(MirType::Pointer {
                        pointee: ScalarType::I32,
                    }),
                    "frameaddr",
                );
                self.inst(
                    MachineOpcode::Pseudo(PseudoOpcode::FrameAddress),
                    vec![
                        reg(MachineReg::virt(dst)),
                        MachineOperand::FrameIndex(self.frame(*frame)?),
                    ],
                );
                Ok(MachineReg::virt(dst))
            }
            LirPlace::Global(symbol) => {
                let dst = self.temp(
                    RegClass::Int,
                    Some(MirType::Pointer {
                        pointee: ScalarType::I32,
                    }),
                    "globaladdr",
                );
                self.inst(
                    MachineOpcode::Pseudo(PseudoOpcode::LoadAddress),
                    vec![reg(MachineReg::virt(dst)), MachineOperand::Symbol(*symbol)],
                );
                Ok(MachineReg::virt(dst))
            }
            LirPlace::Deref(address) => self.lower_operand(
                address,
                MirType::Pointer {
                    pointee: ScalarType::I32,
                },
            ),
            LirPlace::Index {
                base,
                index,
                stride,
                element,
            } => {
                let scale = address_scale(*stride, element.storage_bytes(), "LIR index")?;
                self.place_index_address(base, index, scale)
            }
            LirPlace::PointerIndex {
                base,
                index,
                stride,
                ..
            } => {
                let scale = address_scale(*stride, 8, "LIR pointer index")?;
                self.place_index_address(base, index, scale)
            }
        }
    }

    fn place_index_address(
        &mut self,
        base: &LirPlace,
        index: &LirOperand,
        scale: i64,
    ) -> Result<MachineReg, CompileError> {
        if let LirOperand::Const(ConstValue::I32(index)) = index {
            let offset = i64::from(*index)
                .checked_mul(scale)
                .ok_or_else(|| CompileError::new("constant LIR index byte offset overflows i64"))?;
            if is_imm12(offset) {
                let base = self.place_address(base)?;
                if offset == 0 {
                    return Ok(base);
                }
                let dst = self.temp(
                    RegClass::Int,
                    Some(MirType::Pointer {
                        pointee: ScalarType::I32,
                    }),
                    "idxaddr",
                );
                self.inst(
                    MachineOpcode::Rv(RvOpcode::Addi),
                    vec![
                        reg(MachineReg::virt(dst)),
                        reg(base),
                        MachineOperand::imm(offset),
                    ],
                );
                return Ok(MachineReg::virt(dst));
            }
            if let Ok(offset) = i32::try_from(offset) {
                let base = self.place_address(base)?;
                let byte_offset = self.const_reg(ConstValue::I32(offset), MirType::I32);
                let dst = self.temp(
                    RegClass::Int,
                    Some(MirType::Pointer {
                        pointee: ScalarType::I32,
                    }),
                    "idxaddr",
                );
                // PERF: Loop strength reduction represents a constant cursor step as
                // Index(base, 1, stride). Materializing the final byte displacement
                // turns a 4096-byte step from `li 1; slli 12; add` into `li 4096; add`;
                // many_mat-cal-2 executes this path once per innermost iteration.
                self.inst(
                    MachineOpcode::Rv(RvOpcode::Add),
                    vec![reg(MachineReg::virt(dst)), reg(base), reg(byte_offset)],
                );
                return Ok(MachineReg::virt(dst));
            }
        }

        let base = self.place_address(base)?;
        let index = self.lower_operand(index, MirType::I32)?;
        let scaled = self.temp(RegClass::Int, Some(MirType::I32), "idxscale");
        if scale > 0 && (scale & (scale - 1)) == 0 {
            self.inst(
                MachineOpcode::Rv(RvOpcode::Slli),
                vec![
                    reg(MachineReg::virt(scaled)),
                    reg(index),
                    MachineOperand::imm(i64::from(scale.trailing_zeros())),
                ],
            );
        } else {
            let lowered = i32::try_from(scale)
                .ok()
                .is_some_and(|scale| self.lower_i32_mul_const(index, scaled, scale));
            if !lowered {
                let scale = i32::try_from(scale)
                    .map_err(|_| CompileError::new("dynamic LIR index scale overflows i32"))?;
                let scale_reg = self.const_reg(ConstValue::I32(scale), MirType::I32);
                self.inst(
                    MachineOpcode::Rv(RvOpcode::Mulw),
                    vec![reg(MachineReg::virt(scaled)), reg(index), reg(scale_reg)],
                );
            }
        }
        let dst = self.temp(
            RegClass::Int,
            Some(MirType::Pointer {
                pointee: ScalarType::I32,
            }),
            "idxaddr",
        );
        self.inst(
            MachineOpcode::Rv(RvOpcode::Add),
            vec![
                reg(MachineReg::virt(dst)),
                reg(base),
                reg(MachineReg::virt(scaled)),
            ],
        );
        Ok(MachineReg::virt(dst))
    }

    fn load_addr(
        &mut self,
        addr: MachineReg,
        ty: MirType,
        memory_object: Option<MachineMemoryObject>,
    ) -> MachineReg {
        self.load_addr_offset(addr, ty, 0, memory_object)
    }

    fn load_addr_offset(
        &mut self,
        addr: MachineReg,
        ty: MirType,
        offset: i64,
        memory_object: Option<MachineMemoryObject>,
    ) -> MachineReg {
        let class = reg_class_for_type(ty).unwrap_or(RegClass::Int);
        let dst = self.temp(class, Some(ty), "load");
        let opcode = match ty {
            MirType::I32 => RvOpcode::Lw,
            MirType::CInteger(kind) => c_integer_load_opcode(kind),
            MirType::Pointer { .. } => RvOpcode::Ld,
            MirType::F32 => RvOpcode::Flw,
            MirType::F64 => RvOpcode::Fld,
            MirType::Void => return MachineReg::phys(ZERO),
            MirType::Vector(_) | MirType::Mask(_) => return MachineReg::phys(ZERO),
        };
        self.machine.append_inst(
            self.current_block,
            MachineInst::new(
                MachineOpcode::Rv(opcode),
                vec![
                    reg(MachineReg::virt(dst)),
                    reg(addr),
                    MachineOperand::imm(offset),
                ],
            )
            .with_memory_object(memory_object),
        );
        MachineReg::virt(dst)
    }

    fn store_addr(
        &mut self,
        addr: MachineReg,
        value: MachineReg,
        ty: MirType,
        memory_object: Option<MachineMemoryObject>,
    ) {
        self.store_addr_offset(addr, value, ty, 0, memory_object);
    }

    fn store_addr_offset(
        &mut self,
        addr: MachineReg,
        value: MachineReg,
        ty: MirType,
        offset: i64,
        memory_object: Option<MachineMemoryObject>,
    ) {
        let opcode = match ty {
            MirType::I32 => RvOpcode::Sw,
            MirType::CInteger(kind) => c_integer_store_opcode(kind),
            MirType::Pointer { .. } => RvOpcode::Sd,
            MirType::F32 => RvOpcode::Fsw,
            MirType::F64 => RvOpcode::Fsd,
            MirType::Void => return,
            MirType::Vector(_) | MirType::Mask(_) => return,
        };
        self.machine.append_inst(
            self.current_block,
            MachineInst::new(
                MachineOpcode::Rv(opcode),
                vec![reg(value), reg(addr), MachineOperand::imm(offset)],
            )
            .with_memory_object(memory_object),
        );
    }

    fn store_to_frame(
        &mut self,
        frame: MachineFrameObjectId,
        value: MachineReg,
        ty: MirType,
        memory_object: Option<MachineMemoryObject>,
    ) {
        let addr = self.temp(
            RegClass::Int,
            Some(MirType::Pointer {
                pointee: ScalarType::I32,
            }),
            "frameaddr",
        );
        self.inst(
            MachineOpcode::Pseudo(PseudoOpcode::FrameAddress),
            vec![
                reg(MachineReg::virt(addr)),
                MachineOperand::FrameIndex(frame),
            ],
        );
        self.store_addr(MachineReg::virt(addr), value, ty, memory_object);
    }

    fn memory_object_for_operand(&self, operand: &LirOperand) -> Option<MachineMemoryObject> {
        match operand {
            LirOperand::Const(_) => None,
            // Only an SSA value carries pointee provenance. Copying from a
            // frame/global/dereference is a pointer load and needs an exact
            // MemorySSA store-to-load proof before it can be refined.
            LirOperand::Copy(place) | LirOperand::Move(place) => match place.as_ref() {
                LirPlace::VReg(_) => self.memory_object_for_place(place),
                _ => None,
            },
        }
    }

    fn memory_object_for_place(&self, place: &LirPlace) -> Option<MachineMemoryObject> {
        match place {
            LirPlace::VReg(vreg) => self.lir.vregs.get(*vreg).and_then(|vreg| {
                vreg.memory_object
                    .and_then(|object| self.machine_memory_object(object))
            }),
            LirPlace::FrameObject(frame) => self.frame(*frame).ok().map(MachineMemoryObject::Frame),
            LirPlace::Global(symbol) => Some(MachineMemoryObject::Global(*symbol)),
            LirPlace::Deref(address) => self.memory_object_for_operand(address),
            LirPlace::Index { base, .. } => self.memory_object_for_place(base),
            LirPlace::PointerIndex { base, .. } => self.memory_object_for_place(base),
        }
    }

    fn machine_memory_object(&self, object: LirMemoryObject) -> Option<MachineMemoryObject> {
        match object {
            LirMemoryObject::FrameObject(frame) => {
                Some(MachineMemoryObject::Frame(self.frame(frame).ok()?))
            }
            LirMemoryObject::Global(symbol) => Some(MachineMemoryObject::Global(symbol)),
        }
    }

    fn jump(&mut self, target: LirBlockId) -> Result<(), CompileError> {
        self.inst(
            MachineOpcode::Rv(RvOpcode::Jal),
            vec![
                reg(MachineReg::phys(ZERO)),
                MachineOperand::block(self.block(target)?),
            ],
        );
        Ok(())
    }

    fn rv3(&mut self, opcode: RvOpcode, dst: MachineVRegId, lhs: MachineReg, rhs: MachineReg) {
        self.inst(
            MachineOpcode::Rv(opcode),
            vec![reg(MachineReg::virt(dst)), reg(lhs), reg(rhs)],
        );
    }

    fn inst(&mut self, opcode: MachineOpcode, operands: Vec<MachineOperand>) {
        let copy_widths = match opcode {
            MachineOpcode::Pseudo(PseudoOpcode::Copy) => operands
                .chunks(2)
                .map(|pair| self.copy_pair_width(pair))
                .collect(),
            MachineOpcode::Pseudo(PseudoOpcode::ParallelCopy) => operands
                .chunks(2)
                .map(|pair| self.copy_pair_width(pair))
                .collect(),
            _ => Vec::new(),
        };
        self.machine.append_inst(
            self.current_block,
            MachineInst::new(opcode, operands).with_copy_widths(copy_widths),
        );
    }

    fn copy_pair_width(&self, pair: &[MachineOperand]) -> u8 {
        pair.iter()
            .filter_map(|operand| match operand {
                MachineOperand::Reg(MachineReg::Virt(vreg)) => {
                    self.machine.vregs.get(*vreg).and_then(|decl| decl.ty)
                }
                _ => None,
            })
            .any(|ty| ty == MirType::F64)
            .then_some(64)
            .unwrap_or(32)
    }

    fn inst_with_implicits(
        &mut self,
        opcode: MachineOpcode,
        operands: Vec<MachineOperand>,
        implicit_uses: Vec<PhysReg>,
        implicit_defs: Vec<PhysReg>,
    ) {
        self.machine.append_inst(
            self.current_block,
            MachineInst::new(opcode, operands).with_implicits(implicit_uses, implicit_defs),
        );
    }

    fn temp(&mut self, class: RegClass, ty: Option<MirType>, prefix: &str) -> MachineVRegId {
        let index = self.temp_index;
        self.temp_index += 1;
        self.machine
            .add_vreg(class, ty, Some(format!("{prefix}.{index}")))
    }

    fn place_vreg(&self, place: &LirPlace) -> Option<MachineVRegId> {
        let LirPlace::VReg(vreg) = place else {
            return None;
        };
        self.vregs.get(&vreg.raw()).copied()
    }

    fn frame(&self, frame: FrameObjectId) -> Result<MachineFrameObjectId, CompileError> {
        self.frames
            .get(&frame.raw())
            .copied()
            .ok_or_else(|| CompileError::new("internal error: missing machine frame object"))
    }

    fn block(&self, block: LirBlockId) -> Result<MachineBlockId, CompileError> {
        self.blocks
            .get(&block.raw())
            .copied()
            .ok_or_else(|| CompileError::new("internal error: missing machine block"))
    }

    fn param_targets(&self) -> Vec<Option<ParamTarget>> {
        let mut params = vec![None; self.lir.sig.params.len()];
        for (id, vreg) in self.lir.vregs.iter() {
            if vreg.kind == LocalKind::Param {
                if let (Some(source), Some(machine)) = (vreg.source, self.vregs.get(&id.raw())) {
                    if let Some(slot) = params.get_mut(source.raw() as usize) {
                        *slot = Some(ParamTarget::VReg(*machine));
                    }
                }
            }
        }
        for (id, object) in self.lir.frame_objects.iter() {
            if object.kind == LocalKind::Param {
                if let (Some(source), Some(machine)) = (object.source, self.frames.get(&id.raw())) {
                    if let Some(slot) = params.get_mut(source.raw() as usize) {
                        *slot = Some(ParamTarget::Frame(*machine));
                    }
                }
            }
        }
        params
    }

    fn param_target_type(&self, target: ParamTarget) -> Result<MirType, CompileError> {
        match target {
            ParamTarget::VReg(vreg) => self
                .machine
                .vregs
                .get(vreg)
                .and_then(|decl| decl.ty)
                .ok_or_else(|| CompileError::new("internal error: invalid ABI parameter vreg")),
            ParamTarget::Frame(frame) => self
                .lir_frame_by_machine(frame)
                .map(|(_, object)| object.ty)
                .ok_or_else(|| CompileError::new("internal error: invalid ABI parameter frame")),
        }
    }

    fn place_type(&self, place: &LirPlace) -> Result<MirType, CompileError> {
        match place {
            LirPlace::VReg(vreg) => self
                .lir
                .vregs
                .get(*vreg)
                .map(|vreg| vreg.ty)
                .ok_or_else(|| CompileError::new("internal error: invalid LIR vreg")),
            LirPlace::FrameObject(frame) => self
                .lir
                .frame_objects
                .get(*frame)
                .map(|object| object.ty)
                .ok_or_else(|| CompileError::new("internal error: invalid LIR frame object")),
            LirPlace::Global(symbol) => self
                .symbols
                .get(*symbol)
                .map(|symbol| MirType::from_hir(symbol.ty))
                .ok_or_else(|| CompileError::new("internal error: invalid global symbol")),
            LirPlace::Deref(address) => Ok(match self.operand_type(address)? {
                MirType::Pointer { pointee } => scalar_mir_type(pointee),
                _ => MirType::I32,
            }),
            LirPlace::Index { element, .. } => Ok(scalar_mir_type(*element)),
            LirPlace::PointerIndex { pointee, .. } => Ok(MirType::Pointer { pointee: *pointee }),
        }
    }

    fn operand_type(&self, operand: &LirOperand) -> Result<MirType, CompileError> {
        match operand {
            LirOperand::Const(value) => Ok(match value {
                ConstValue::I32(_) => MirType::I32,
                ConstValue::Integer { ty, .. } => scalar_mir_type(*ty),
                ConstValue::F32(_) => MirType::F32,
                ConstValue::F64(_) => MirType::F64,
            }),
            LirOperand::Copy(place) | LirOperand::Move(place) => self.place_type(place),
        }
    }

    fn place_is_object(&self, place: &LirPlace) -> bool {
        match place {
            LirPlace::FrameObject(frame) => {
                self.lir.frame_objects.get(*frame).is_some_and(|object| {
                    object.object.is_some() && !matches!(object.ty, MirType::Pointer { .. })
                })
            }
            LirPlace::Global(symbol) => self
                .symbols
                .get(*symbol)
                .is_some_and(|symbol| symbol.array.is_some()),
            LirPlace::VReg(_)
            | LirPlace::Deref(_)
            | LirPlace::Index { .. }
            | LirPlace::PointerIndex { .. } => false,
        }
    }

    fn lir_frame_by_machine(
        &self,
        frame: MachineFrameObjectId,
    ) -> Option<(FrameObjectId, &crate::lir::FrameObject)> {
        self.frames.iter().find_map(|(lir_raw, machine)| {
            (*machine == frame).then(|| {
                let id = FrameObjectId::from_raw(*lir_raw);
                self.lir.frame_objects.get(id).map(|object| (id, object))
            })?
        })
    }
}

fn verify_function_abi_matches_lir_sig(
    plan: &crate::hir::abi::FunctionAbiPlan,
    sig: &FunctionSig,
    name: &str,
) -> Result<(), CompileError> {
    if plan.params.len() != sig.params.len() {
        return Err(CompileError::new(format!(
            "ABI plan for '{name}' has {} params but LIR signature has {}",
            plan.params.len(),
            sig.params.len()
        )));
    }
    for (index, (abi, param)) in plan.params.iter().zip(&sig.params).enumerate() {
        let actual = scalar_abi_mir_type(*abi);
        let expected = MirType::from_hir(param.ty);
        if !abi_types_compatible(actual, expected) {
            return Err(CompileError::new(format!(
                "ABI plan for '{name}' param {index} has type {:?} but LIR signature has {:?}",
                actual, expected
            )));
        }
    }
    match (&plan.ret, sig.ret) {
        (crate::hir::abi::ReturnAbi::Void, HirType::Void) => Ok(()),
        (crate::hir::abi::ReturnAbi::Direct(abi), ret) => {
            let actual = scalar_abi_mir_type(*abi);
            let expected = MirType::from_hir(ret);
            if abi_types_compatible(actual, expected) {
                Ok(())
            } else {
                Err(CompileError::new(format!(
                    "ABI plan for '{name}' returns {:?} but LIR signature returns {:?}",
                    actual, expected
                )))
            }
        }
        (crate::hir::abi::ReturnAbi::Void, ret) => Err(CompileError::new(format!(
            "ABI plan for '{name}' returns void but LIR signature returns {:?}",
            MirType::from_hir(ret)
        ))),
    }
}

fn abi_types_compatible(actual: MirType, expected: MirType) -> bool {
    match (actual, expected) {
        (MirType::Pointer { .. }, MirType::Pointer { .. }) => true,
        _ => actual == expected,
    }
}

fn reg(reg_value: MachineReg) -> MachineOperand {
    MachineOperand::reg(reg_value)
}

fn reg_class_for_type(ty: MirType) -> Option<RegClass> {
    match ty {
        MirType::I32 | MirType::CInteger(_) | MirType::Pointer { .. } => Some(RegClass::Int),
        MirType::F32 | MirType::F64 => Some(RegClass::Float),
        MirType::Void => None,
        MirType::Vector(_) | MirType::Mask(_) => Some(RegClass::Int),
    }
}

fn reg_class_for_scalar(ty: ScalarType) -> RegClass {
    match ty {
        ScalarType::I32 | ScalarType::CInteger(_) => RegClass::Int,
        ScalarType::F32 | ScalarType::F64 => RegClass::Float,
    }
}

fn integer_scalar_bits(ty: ScalarType) -> u8 {
    match ty {
        ScalarType::I32 => 32,
        ScalarType::CInteger(kind) => kind.bits(),
        ScalarType::F32 => 32,
        ScalarType::F64 => 64,
    }
}

fn integer_scalar_is_signed(ty: ScalarType) -> bool {
    match ty {
        ScalarType::I32 => true,
        ScalarType::CInteger(kind) => kind.is_signed(),
        ScalarType::F32 | ScalarType::F64 => false,
    }
}

fn integer_scalar_is_64_bit(ty: ScalarType) -> bool {
    integer_scalar_bits(ty) == 64
}

fn integer_slt_opcode(ty: ScalarType) -> RvOpcode {
    if integer_scalar_is_signed(ty) {
        RvOpcode::Slt
    } else {
        RvOpcode::Sltu
    }
}

fn integer_add_opcode(ty: ScalarType) -> RvOpcode {
    if integer_scalar_is_64_bit(ty) {
        RvOpcode::Add
    } else {
        RvOpcode::Addw
    }
}

fn integer_sub_opcode(ty: ScalarType) -> RvOpcode {
    if integer_scalar_is_64_bit(ty) {
        RvOpcode::Sub
    } else {
        RvOpcode::Subw
    }
}

fn integer_mul_opcode(ty: ScalarType) -> RvOpcode {
    if integer_scalar_is_64_bit(ty) {
        RvOpcode::Mul
    } else {
        RvOpcode::Mulw
    }
}

fn integer_div_opcode(ty: ScalarType) -> RvOpcode {
    match (integer_scalar_is_64_bit(ty), integer_scalar_is_signed(ty)) {
        (true, true) => RvOpcode::Div,
        (true, false) => RvOpcode::Divu,
        (false, true) => RvOpcode::Divw,
        (false, false) => RvOpcode::Divuw,
    }
}

fn integer_rem_opcode(ty: ScalarType) -> RvOpcode {
    match (integer_scalar_is_64_bit(ty), integer_scalar_is_signed(ty)) {
        (true, true) => RvOpcode::Rem,
        (true, false) => RvOpcode::Remu,
        (false, true) => RvOpcode::Remw,
        (false, false) => RvOpcode::Remuw,
    }
}

fn integer_sll_opcode(ty: ScalarType) -> RvOpcode {
    if integer_scalar_is_64_bit(ty) {
        RvOpcode::Sll
    } else {
        RvOpcode::Sllw
    }
}

fn integer_srl_or_sra_opcode(ty: ScalarType) -> RvOpcode {
    match (integer_scalar_is_64_bit(ty), integer_scalar_is_signed(ty)) {
        (true, true) => RvOpcode::Sra,
        (true, false) => RvOpcode::Srl,
        (false, true) => RvOpcode::Sraw,
        (false, false) => RvOpcode::Srlw,
    }
}

fn float_from_integer_opcode(ty: ScalarType) -> RvOpcode {
    match (integer_scalar_is_64_bit(ty), integer_scalar_is_signed(ty)) {
        (true, true) => RvOpcode::FcvtSL,
        (true, false) => RvOpcode::FcvtSLu,
        (false, true) => RvOpcode::FcvtSW,
        (false, false) => RvOpcode::FcvtSWu,
    }
}

fn double_from_integer_opcode(ty: ScalarType) -> RvOpcode {
    match (integer_scalar_is_64_bit(ty), integer_scalar_is_signed(ty)) {
        (true, true) => RvOpcode::FcvtDL,
        (true, false) => RvOpcode::FcvtDLu,
        (false, true) => RvOpcode::FcvtDW,
        (false, false) => RvOpcode::FcvtDWu,
    }
}

fn integer_from_float_opcode(ty: ScalarType) -> RvOpcode {
    match (integer_scalar_is_64_bit(ty), integer_scalar_is_signed(ty)) {
        (true, true) => RvOpcode::FcvtLS,
        (true, false) => RvOpcode::FcvtLuS,
        (false, true) => RvOpcode::FcvtWS,
        (false, false) => RvOpcode::FcvtWuS,
    }
}

fn integer_from_double_opcode(ty: ScalarType) -> RvOpcode {
    match (integer_scalar_is_64_bit(ty), integer_scalar_is_signed(ty)) {
        (true, true) => RvOpcode::FcvtLD,
        (true, false) => RvOpcode::FcvtLuD,
        (false, true) => RvOpcode::FcvtWD,
        (false, false) => RvOpcode::FcvtWuD,
    }
}

fn c_integer_load_opcode(kind: CIntegerKind) -> RvOpcode {
    match kind {
        CIntegerKind::Bool
        | CIntegerKind::PlainChar
        | CIntegerKind::Char(crate::hir::IntSign::Unsigned) => RvOpcode::Lbu,
        CIntegerKind::Char(crate::hir::IntSign::Signed) => RvOpcode::Lb,
        CIntegerKind::Short(crate::hir::IntSign::Signed) => RvOpcode::Lh,
        CIntegerKind::Short(crate::hir::IntSign::Unsigned) => RvOpcode::Lhu,
        CIntegerKind::Int(crate::hir::IntSign::Signed) => RvOpcode::Lw,
        CIntegerKind::Int(crate::hir::IntSign::Unsigned) => RvOpcode::Lwu,
        CIntegerKind::Long(_) | CIntegerKind::LongLong(_) => RvOpcode::Ld,
    }
}

fn c_integer_store_opcode(kind: CIntegerKind) -> RvOpcode {
    match kind {
        CIntegerKind::Bool | CIntegerKind::PlainChar | CIntegerKind::Char(_) => RvOpcode::Sb,
        CIntegerKind::Short(_) => RvOpcode::Sh,
        CIntegerKind::Int(_) => RvOpcode::Sw,
        CIntegerKind::Long(_) | CIntegerKind::LongLong(_) => RvOpcode::Sd,
    }
}

fn is_comparison_op(op: MirBinaryOp) -> bool {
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

#[derive(Debug)]
struct FusedCompareBranch<'a> {
    skip_statement_indices: BTreeSet<usize>,
    kind: FusedBranchKind<'a>,
}

#[derive(Debug)]
enum FusedBranchKind<'a> {
    Compare {
        op: MirBinaryOp,
        lhs: &'a LirOperand,
        rhs: &'a LirOperand,
    },
    RemPow2Zero {
        op: MirBinaryOp,
        value: &'a LirOperand,
        mask: i32,
    },
    MulParityZero {
        op: MirBinaryOp,
        lhs: &'a LirOperand,
        rhs: &'a LirOperand,
    },
}

struct RemPow2ZeroBranch<'a> {
    rem_statement_index: usize,
    op: MirBinaryOp,
    kind: RemPow2ZeroBranchKind<'a>,
}

enum RemPow2ZeroBranchKind<'a> {
    MaskedValue {
        value: &'a LirOperand,
        mask: i32,
    },
    MulParity {
        product_statement_index: usize,
        lhs: &'a LirOperand,
        rhs: &'a LirOperand,
    },
}

fn find_fused_compare_branch<'a>(
    discr: &LirOperand,
    statements: &'a [LirStatement],
    vreg_uses: &[usize],
) -> Option<FusedCompareBranch<'a>> {
    let LirOperand::Copy(discr) = discr else {
        return None;
    };
    let LirPlace::VReg(discr) = discr.as_ref() else {
        return None;
    };

    let mut current = *discr;
    let mut skip_statement_indices = BTreeSet::new();
    for _ in 0..=4 {
        if vreg_uses.get(current.raw() as usize).copied() != Some(1) {
            return None;
        }
        let (index, statement) = statements.iter().enumerate().rev().find(|(_, statement)| {
            matches!(
                statement,
                LirStatement::Assign {
                    place: LirPlace::VReg(vreg),
                    ..
                } if *vreg == current
            )
        })?;

        match statement {
            LirStatement::Assign {
                rvalue: LirRvalue::Use(LirOperand::Copy(src)),
                ..
            } => {
                skip_statement_indices.insert(index);
                let LirPlace::VReg(src) = src.as_ref() else {
                    return None;
                };
                current = *src;
            }
            LirStatement::Assign {
                rvalue:
                    LirRvalue::Binary {
                        op,
                        lhs,
                        rhs,
                        ty: ScalarType::I32,
                    },
                ..
            } if is_comparison_op(*op) => {
                if let Some(rem_branch) =
                    fused_rem_pow2_zero_branch(*op, lhs, rhs, index, statements, vreg_uses)
                {
                    skip_statement_indices.insert(index);
                    skip_statement_indices.insert(rem_branch.rem_statement_index);
                    if let RemPow2ZeroBranchKind::MulParity {
                        product_statement_index,
                        ..
                    } = rem_branch.kind
                    {
                        skip_statement_indices.insert(product_statement_index);
                    }
                    let kind = match rem_branch.kind {
                        RemPow2ZeroBranchKind::MaskedValue { value, mask } => {
                            FusedBranchKind::RemPow2Zero {
                                op: rem_branch.op,
                                value,
                                mask,
                            }
                        }
                        RemPow2ZeroBranchKind::MulParity { lhs, rhs, .. } => {
                            FusedBranchKind::MulParityZero {
                                op: rem_branch.op,
                                lhs,
                                rhs,
                            }
                        }
                    };
                    return Some(FusedCompareBranch {
                        skip_statement_indices,
                        kind,
                    });
                }
                skip_statement_indices.insert(index);
                return Some(FusedCompareBranch {
                    skip_statement_indices,
                    kind: FusedBranchKind::Compare { op: *op, lhs, rhs },
                });
            }
            _ => return None,
        }
    }
    None
}

fn fused_rem_pow2_zero_branch<'a>(
    compare_op: MirBinaryOp,
    lhs: &LirOperand,
    rhs: &LirOperand,
    compare_index: usize,
    statements: &'a [LirStatement],
    vreg_uses: &[usize],
) -> Option<RemPow2ZeroBranch<'a>> {
    let (op, rem_operand) = zero_compare_operand(compare_op, lhs, rhs)?;
    let rem_vreg = operand_vreg(rem_operand)?;
    if vreg_uses.get(rem_vreg.raw() as usize).copied() != Some(1) {
        return None;
    }
    let (rem_statement_index, rem_statement) = statements[..compare_index]
        .iter()
        .enumerate()
        .rev()
        .find(|(_, statement)| {
            matches!(
                statement,
                LirStatement::Assign {
                    place: LirPlace::VReg(vreg),
                    ..
                } if *vreg == rem_vreg
            )
        })?;
    let LirStatement::Assign {
        rvalue:
            LirRvalue::Binary {
                op: MirBinaryOp::Rem,
                lhs: value,
                rhs: LirOperand::Const(ConstValue::I32(divisor)),
                ty: ScalarType::I32,
            },
        ..
    } = rem_statement
    else {
        return None;
    };
    if *divisor <= 1 || !is_positive_power_of_two_i32(*divisor) {
        return None;
    }
    if *divisor == 2 {
        if let Some((product_statement_index, lhs, rhs)) =
            fused_mul_parity_operands(value, rem_statement_index, statements, vreg_uses)
        {
            // A product is odd iff both operands are odd. For a `% 2 == 0`
            // branch, testing `(lhs & rhs) & 1` avoids the multiply without
            // changing signed remainder materialization elsewhere.
            return Some(RemPow2ZeroBranch {
                rem_statement_index,
                op,
                kind: RemPow2ZeroBranchKind::MulParity {
                    product_statement_index,
                    lhs,
                    rhs,
                },
            });
        }
    }
    // For two's-complement i32, `x % 2^k == 0` is exactly "the low k bits
    // are zero", even when x is negative. This shortcut is only for the
    // zero-test branch, not for materializing the signed remainder value.
    Some(RemPow2ZeroBranch {
        rem_statement_index,
        op,
        kind: RemPow2ZeroBranchKind::MaskedValue {
            value,
            mask: divisor - 1,
        },
    })
}

fn fused_mul_parity_operands<'a>(
    value: &'a LirOperand,
    rem_statement_index: usize,
    statements: &'a [LirStatement],
    vreg_uses: &[usize],
) -> Option<(usize, &'a LirOperand, &'a LirOperand)> {
    let product_vreg = operand_vreg(value)?;
    if vreg_uses.get(product_vreg.raw() as usize).copied() != Some(1) {
        return None;
    }
    let product_statement_index = rem_statement_index.checked_sub(1)?;
    let LirStatement::Assign {
        place: LirPlace::VReg(vreg),
        rvalue:
            LirRvalue::Binary {
                op: MirBinaryOp::Mul,
                lhs,
                rhs,
                ty: ScalarType::I32,
            },
    } = &statements[product_statement_index]
    else {
        return None;
    };
    (*vreg == product_vreg).then_some((product_statement_index, lhs, rhs))
}

fn zero_compare_operand<'a>(
    op: MirBinaryOp,
    lhs: &'a LirOperand,
    rhs: &'a LirOperand,
) -> Option<(MirBinaryOp, &'a LirOperand)> {
    if !matches!(op, MirBinaryOp::Eq | MirBinaryOp::Ne) {
        return None;
    }
    if const_i32(rhs) == Some(0) {
        Some((op, lhs))
    } else if const_i32(lhs) == Some(0) {
        Some((reverse_compare(op), rhs))
    } else {
        None
    }
}

fn operand_vreg(operand: &LirOperand) -> Option<VRegId> {
    let LirOperand::Copy(place) = operand else {
        return None;
    };
    let LirPlace::VReg(vreg) = place.as_ref() else {
        return None;
    };
    Some(*vreg)
}

fn jump_table_slots(
    cases: &[crate::lir::LirSwitchIntCase],
    default_target: LirBlockId,
) -> Option<(i32, Vec<LirBlockId>)> {
    if cases.len() < MIN_JUMP_TABLE_CASES {
        return None;
    }
    let mut by_value = BTreeMap::new();
    for case in cases {
        by_value.insert(case.value, case.target);
    }
    if by_value.len() < MIN_JUMP_TABLE_CASES {
        return None;
    }
    let min = *by_value.keys().next()?;
    let max = *by_value.keys().next_back()?;
    let span_i64 = i64::from(max) - i64::from(min) + 1;
    if span_i64 <= 0 {
        return None;
    }
    let span = usize::try_from(span_i64).ok()?;
    if span > MAX_JUMP_TABLE_SPAN {
        return None;
    }
    if by_value.len() * JUMP_TABLE_MIN_DENSITY_DEN < span * JUMP_TABLE_MIN_DENSITY_NUM {
        return None;
    }

    let mut slots = Vec::with_capacity(span);
    for offset in 0..span {
        // `span` was computed in i64 and capped above, so every enumerated
        // slot lies in the inclusive signed range `[min, max]`.
        let value = i32::try_from(i64::from(min) + offset as i64).ok()?;
        slots.push(by_value.get(&value).copied().unwrap_or(default_target));
    }
    Some((min, slots))
}

fn lir_vreg_use_counts(function: &LirFunction) -> Vec<usize> {
    let mut counts = vec![0; function.vregs.len()];
    for (_, block) in function.blocks.iter() {
        for statement in &block.statements {
            count_statement_vreg_uses(statement, &mut counts);
        }
        count_terminator_vreg_uses(&block.terminator, &mut counts);
    }
    counts
}

fn count_statement_vreg_uses(statement: &LirStatement, counts: &mut [usize]) {
    match statement {
        LirStatement::Assign { place, rvalue } => {
            count_place_address_vreg_uses(place, counts);
            count_rvalue_vreg_uses(rvalue, counts);
        }
        LirStatement::Store { address, value, .. } => {
            count_operand_vreg_uses(address, counts);
            count_operand_vreg_uses(value, counts);
        }
        LirStatement::StorePointer { place, value, .. } => {
            count_place_address_vreg_uses(place, counts);
            count_operand_vreg_uses(value, counts);
        }
        LirStatement::ZeroInit { place, .. } => count_place_address_vreg_uses(place, counts),
    }
}

fn count_terminator_vreg_uses(terminator: &LirTerminator, counts: &mut [usize]) {
    match terminator {
        LirTerminator::SwitchBool { discr, .. } => count_operand_vreg_uses(discr, counts),
        LirTerminator::SwitchInt { discr, .. } => count_operand_vreg_uses(discr, counts),
        LirTerminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                count_operand_vreg_uses(arg, counts);
            }
            if let Some(destination) = destination {
                count_place_address_vreg_uses(destination, counts);
            }
        }
        LirTerminator::Return(Some(value)) => count_operand_vreg_uses(value, counts),
        LirTerminator::Goto(_) | LirTerminator::Return(None) | LirTerminator::Unreachable => {}
    }
}

fn count_rvalue_vreg_uses(rvalue: &LirRvalue, counts: &mut [usize]) {
    match rvalue {
        LirRvalue::Use(operand) => count_operand_vreg_uses(operand, counts),
        LirRvalue::Unary { arg, .. } | LirRvalue::Cast { arg, .. } => {
            count_operand_vreg_uses(arg, counts);
        }
        LirRvalue::Binary { lhs, rhs, .. } => {
            count_operand_vreg_uses(lhs, counts);
            count_operand_vreg_uses(rhs, counts);
        }
        LirRvalue::AddressOf(place)
        | LirRvalue::Load(place)
        | LirRvalue::LoadPointer { place, .. } => {
            count_place_address_vreg_uses(place, counts);
        }
    }
}

fn count_operand_vreg_uses(operand: &LirOperand, counts: &mut [usize]) {
    match operand {
        LirOperand::Const(_) => {}
        LirOperand::Copy(place) | LirOperand::Move(place) => {
            count_place_value_vreg_uses(place, counts);
        }
    }
}

fn count_place_value_vreg_uses(place: &LirPlace, counts: &mut [usize]) {
    match place {
        LirPlace::VReg(vreg) => {
            if let Some(count) = counts.get_mut(vreg.raw() as usize) {
                *count += 1;
            }
        }
        LirPlace::Deref(address) => count_operand_vreg_uses(address, counts),
        LirPlace::Index { base, index, .. } | LirPlace::PointerIndex { base, index, .. } => {
            count_place_value_vreg_uses(base, counts);
            count_operand_vreg_uses(index, counts);
        }
        LirPlace::FrameObject(_) | LirPlace::Global(_) => {}
    }
}

fn count_place_address_vreg_uses(place: &LirPlace, counts: &mut [usize]) {
    match place {
        LirPlace::Deref(address) => count_operand_vreg_uses(address, counts),
        LirPlace::Index { base, index, .. } | LirPlace::PointerIndex { base, index, .. } => {
            count_place_address_vreg_uses(base, counts);
            count_operand_vreg_uses(index, counts);
        }
        LirPlace::VReg(_) | LirPlace::FrameObject(_) | LirPlace::Global(_) => {}
    }
}

fn false_compare_branch(
    op: MirBinaryOp,
    lhs: MachineReg,
    rhs: MachineReg,
) -> (RvOpcode, MachineReg, MachineReg) {
    match op {
        MirBinaryOp::Eq => (RvOpcode::Bne, lhs, rhs),
        MirBinaryOp::Ne => (RvOpcode::Beq, lhs, rhs),
        MirBinaryOp::Lt => (RvOpcode::Bge, lhs, rhs),
        MirBinaryOp::Le => (RvOpcode::Blt, rhs, lhs),
        MirBinaryOp::Gt => (RvOpcode::Bge, rhs, lhs),
        MirBinaryOp::Ge => (RvOpcode::Blt, lhs, rhs),
        _ => unreachable!("is_comparison_op filtered non-compare op"),
    }
}

fn true_compare_branch(
    op: MirBinaryOp,
    lhs: MachineReg,
    rhs: MachineReg,
) -> (RvOpcode, MachineReg, MachineReg) {
    match op {
        MirBinaryOp::Eq => (RvOpcode::Beq, lhs, rhs),
        MirBinaryOp::Ne => (RvOpcode::Bne, lhs, rhs),
        MirBinaryOp::Lt => (RvOpcode::Blt, lhs, rhs),
        MirBinaryOp::Le => (RvOpcode::Bge, rhs, lhs),
        MirBinaryOp::Gt => (RvOpcode::Blt, rhs, lhs),
        MirBinaryOp::Ge => (RvOpcode::Bge, lhs, rhs),
        _ => unreachable!("is_comparison_op filtered non-compare op"),
    }
}

fn false_zero_compare_branch(
    op: MirBinaryOp,
    value: MachineReg,
) -> (RvOpcode, MachineReg, MachineReg) {
    match op {
        MirBinaryOp::Eq => (RvOpcode::Bne, value, MachineReg::phys(ZERO)),
        MirBinaryOp::Ne => (RvOpcode::Beq, value, MachineReg::phys(ZERO)),
        MirBinaryOp::Lt => (RvOpcode::Bge, value, MachineReg::phys(ZERO)),
        MirBinaryOp::Le => (RvOpcode::Blt, MachineReg::phys(ZERO), value),
        MirBinaryOp::Gt => (RvOpcode::Bge, MachineReg::phys(ZERO), value),
        MirBinaryOp::Ge => (RvOpcode::Blt, value, MachineReg::phys(ZERO)),
        _ => unreachable!("is_comparison_op filtered non-compare op"),
    }
}

fn true_zero_compare_branch(
    op: MirBinaryOp,
    value: MachineReg,
) -> (RvOpcode, MachineReg, MachineReg) {
    match op {
        MirBinaryOp::Eq => (RvOpcode::Beq, value, MachineReg::phys(ZERO)),
        MirBinaryOp::Ne => (RvOpcode::Bne, value, MachineReg::phys(ZERO)),
        MirBinaryOp::Lt => (RvOpcode::Blt, value, MachineReg::phys(ZERO)),
        MirBinaryOp::Le => (RvOpcode::Bge, MachineReg::phys(ZERO), value),
        MirBinaryOp::Gt => (RvOpcode::Blt, MachineReg::phys(ZERO), value),
        MirBinaryOp::Ge => (RvOpcode::Bge, value, MachineReg::phys(ZERO)),
        _ => unreachable!("is_comparison_op filtered non-compare op"),
    }
}

fn reverse_compare(op: MirBinaryOp) -> MirBinaryOp {
    match op {
        MirBinaryOp::Eq => MirBinaryOp::Eq,
        MirBinaryOp::Ne => MirBinaryOp::Ne,
        MirBinaryOp::Lt => MirBinaryOp::Gt,
        MirBinaryOp::Le => MirBinaryOp::Ge,
        MirBinaryOp::Gt => MirBinaryOp::Lt,
        MirBinaryOp::Ge => MirBinaryOp::Le,
        _ => unreachable!("is_comparison_op filtered non-compare op"),
    }
}

fn scalar_mir_type(ty: ScalarType) -> MirType {
    match ty {
        ScalarType::I32 => MirType::I32,
        ScalarType::CInteger(kind) => MirType::CInteger(kind),
        ScalarType::F32 => MirType::F32,
        ScalarType::F64 => MirType::F64,
    }
}

fn const_i32(operand: &LirOperand) -> Option<i32> {
    let LirOperand::Const(value) = operand else {
        return None;
    };
    Some(value.to_i32())
}

fn address_scale(stride: usize, element_bytes: u64, context: &str) -> Result<i64, CompileError> {
    let stride = u64::try_from(stride)
        .map_err(|_| CompileError::new(format!("{context} stride overflows u64")))?;
    let scale = stride
        .checked_mul(element_bytes)
        .ok_or_else(|| CompileError::new(format!("{context} byte scale overflows u64")))?;
    i64::try_from(scale)
        .map_err(|_| CompileError::new(format!("{context} byte scale overflows i64")))
}

fn is_imm12(value: i64) -> bool {
    (-2048..=2047).contains(&value)
}

fn is_positive_power_of_two_i32(value: i32) -> bool {
    value > 0 && (value & (value - 1)) == 0
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SignedDivMagic {
    multiplier: i32,
    shift: u32,
}

/// Computes the exact multiplier for truncating signed i32 division by a
/// positive, non-power-of-two constant.
///
/// The construction is the classic dual-remainder proof: it advances powers
/// of two until the multiplier's rounding error is too small to change any
/// i32 quotient. The lowering still applies the signed high-product and
/// toward-zero corrections; this helper does not assume a non-negative input.
fn signed_div_magic_positive(divisor: i32) -> Option<SignedDivMagic> {
    if divisor <= 1 || is_positive_power_of_two_i32(divisor) {
        return None;
    }

    let divisor = divisor as u64;
    let two_to_31 = 1_u64 << 31;
    let adjusted_nc = two_to_31 - 1 - (two_to_31 % divisor);
    let mut exponent = 31_u32;
    let mut quotient_nc = two_to_31 / adjusted_nc;
    let mut remainder_nc = two_to_31 % adjusted_nc;
    let mut quotient_d = two_to_31 / divisor;
    let mut remainder_d = two_to_31 % divisor;

    loop {
        exponent += 1;
        quotient_nc *= 2;
        remainder_nc *= 2;
        if remainder_nc >= adjusted_nc {
            quotient_nc += 1;
            remainder_nc -= adjusted_nc;
        }
        quotient_d *= 2;
        remainder_d *= 2;
        if remainder_d >= divisor {
            quotient_d += 1;
            remainder_d -= divisor;
        }

        let delta = divisor - remainder_d;
        if quotient_nc > delta || (quotient_nc == delta && remainder_nc != 0) {
            break;
        }
    }

    Some(SignedDivMagic {
        multiplier: (quotient_d + 1) as u32 as i32,
        shift: exponent - 32,
    })
}

fn i32_const_rhs_binary_is_lowerable(op: MirBinaryOp, value: i32) -> bool {
    match op {
        MirBinaryOp::Add => is_imm12(i64::from(value)),
        MirBinaryOp::Sub => is_imm12(-i64::from(value)),
        MirBinaryOp::BitAnd | MirBinaryOp::BitOr | MirBinaryOp::BitXor => true,
        MirBinaryOp::Shl | MirBinaryOp::Shr => (0..32).contains(&value),
        MirBinaryOp::Mul => can_lower_i32_mul_const(value),
        // PERF: Positive constants have an exact bounded signed-magic
        // sequence. Zero and negative divisors retain DIVW/REMW so this local
        // lowering never changes their exceptional or overflow behavior.
        MirBinaryOp::Div | MirBinaryOp::Rem => value > 0,
        MirBinaryOp::Eq
        | MirBinaryOp::Ne
        | MirBinaryOp::Lt
        | MirBinaryOp::Le
        | MirBinaryOp::Gt
        | MirBinaryOp::Ge => value == 0,
        MirBinaryOp::Or | MirBinaryOp::And => false,
    }
}

fn can_lower_i32_mul_const(value: i32) -> bool {
    if matches!(value, -1..=1) {
        return true;
    }
    if value <= 0 {
        return false;
    }
    let value = value as u32;
    value.is_power_of_two()
        || shift_add_parts(value, 3).is_some()
        || shift_sub_parts(value, 2).is_some()
}

fn shift_add_parts(value: u32, max_parts: u32) -> Option<Vec<u32>> {
    let parts = (0..32)
        .filter(|bit| (value & (1u32 << bit)) != 0)
        .collect::<Vec<_>>();
    if parts.len() <= max_parts as usize {
        Some(parts)
    } else {
        None
    }
}

fn shift_sub_parts(value: u32, max_sub_parts: u32) -> Option<(u32, Vec<u32>)> {
    let base_shift = 32 - value.leading_zeros();
    if base_shift >= 31 {
        return None;
    }
    let base = 1u32 << base_shift;
    let diff = base.checked_sub(value)?;
    let parts = shift_add_parts(diff, max_sub_parts)?;
    Some((base_shift, parts))
}

#[cfg(test)]
mod tests {
    use crate::lir::{LirBlockId, LirSwitchIntCase};

    use super::{SignedDivMagic, jump_table_slots, signed_div_magic_positive};

    #[test]
    fn jump_table_slots_handle_signed_i32_boundaries_without_wrapping() {
        let default_target = LirBlockId::from_raw(0);
        let targets = [
            LirBlockId::from_raw(1),
            LirBlockId::from_raw(2),
            LirBlockId::from_raw(3),
            LirBlockId::from_raw(4),
        ];
        for values in [
            [i32::MIN, i32::MIN + 1, i32::MIN + 2, i32::MIN + 3],
            [i32::MAX - 3, i32::MAX - 2, i32::MAX - 1, i32::MAX],
        ] {
            let cases = values
                .into_iter()
                .zip(targets)
                .map(|(value, target)| LirSwitchIntCase { value, target })
                .collect::<Vec<_>>();
            assert_eq!(
                jump_table_slots(&cases, default_target),
                Some((values[0], targets.to_vec()))
            );
        }

        let wide_cases = [
            (i32::MIN, targets[0]),
            (i32::MIN + 1, targets[1]),
            (i32::MAX - 1, targets[2]),
            (i32::MAX, targets[3]),
        ]
        .into_iter()
        .map(|(value, target)| LirSwitchIntCase { value, target })
        .collect::<Vec<_>>();
        assert!(jump_table_slots(&wide_cases, default_target).is_none());
    }

    fn apply_signed_pow2(dividend: i32, divisor: i32) -> (i32, i32) {
        let shift = divisor.trailing_zeros();
        let sign = dividend >> 31;
        let bias = ((sign as u32) >> (32 - shift)) as i32;
        let adjusted = dividend.wrapping_add(bias);
        let quotient = adjusted >> shift;
        let magnitude = ((adjusted as u32) & (divisor - 1) as u32) as i32;
        (quotient, magnitude.wrapping_sub(bias))
    }

    fn apply_signed_magic(dividend: i32, magic: SignedDivMagic) -> i32 {
        let product = i64::from(dividend) * i64::from(magic.multiplier);
        let mut quotient = (product >> 32) as i32;
        if magic.multiplier < 0 {
            quotient = quotient.wrapping_add(dividend);
        }
        quotient >>= magic.shift;
        quotient.wrapping_add(((quotient as u32) >> 31) as i32)
    }

    #[test]
    fn signed_magic_matches_truncating_division_and_remainder() {
        let divisors = [
            3,
            5,
            7,
            10,
            31,
            50,
            100,
            255,
            1_000,
            65_535,
            65_537,
            1_073_741_823,
            i32::MAX,
        ];
        let edges = [
            i32::MIN,
            i32::MIN + 1,
            -1_000_000_007,
            -101,
            -100,
            -99,
            -2,
            -1,
            0,
            1,
            2,
            99,
            100,
            101,
            1_000_000_007,
            i32::MAX - 1,
            i32::MAX,
        ];

        for divisor in divisors {
            let Some(magic) = signed_div_magic_positive(divisor) else {
                assert!(false, "missing signed magic for divisor {divisor}");
                continue;
            };
            for dividend in edges {
                assert_magic_result(dividend, divisor, magic);
            }

            // Deterministic full-width samples exercise multiplier sign and
            // rounding boundaries without making the backend test expensive.
            let mut state = 0x9e37_79b9_u32 ^ divisor as u32;
            for _ in 0..4_096 {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                assert_magic_result(state as i32, divisor, magic);
            }
        }
    }

    #[test]
    fn signed_pow2_bias_matches_truncating_division_and_remainder() {
        let divisors = [2, 4, 8, 16, 256, 2_048, 4_096, 131_072, 1 << 30];

        for divisor in divisors {
            let edges = [
                i32::MIN,
                i32::MIN + 1,
                -divisor - 1,
                -divisor,
                -divisor + 1,
                -1,
                0,
                1,
                divisor - 1,
                divisor,
                divisor + 1,
                i32::MAX - 1,
                i32::MAX,
            ];
            for dividend in edges {
                assert_signed_pow2_result(dividend, divisor);
            }

            // Deterministic full-width samples cover all sign patterns while
            // keeping the backend legality test independent of QEMU timing.
            let mut state = 0x517c_c1b7_u32 ^ divisor as u32;
            for _ in 0..4_096 {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                assert_signed_pow2_result(state as i32, divisor);
            }
        }
    }

    fn assert_signed_pow2_result(dividend: i32, divisor: i32) {
        let (quotient, remainder) = apply_signed_pow2(dividend, divisor);
        assert_eq!(
            quotient,
            dividend / divisor,
            "quotient mismatch for {dividend} / {divisor}"
        );
        assert_eq!(
            remainder,
            dividend % divisor,
            "remainder mismatch for {dividend} % {divisor}"
        );
    }

    fn assert_magic_result(dividend: i32, divisor: i32, magic: SignedDivMagic) {
        let quotient = apply_signed_magic(dividend, magic);
        assert_eq!(
            quotient,
            dividend / divisor,
            "quotient mismatch for {dividend} / {divisor}: {magic:?}"
        );
        assert_eq!(
            dividend.wrapping_sub(quotient.wrapping_mul(divisor)),
            dividend % divisor,
            "remainder mismatch for {dividend} % {divisor}: {magic:?}"
        );
    }
}
