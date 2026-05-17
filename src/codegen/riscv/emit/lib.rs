use std::collections::BTreeMap;

mod abi;
mod branch;
mod context;
mod function;
mod place;
mod program;
mod statement;
mod util;
mod value;

use crate::CompileOptions;
use crate::error::CompileError;
use crate::hir::symbol::{ParamSig, SymbolId};
use crate::hir::tree::GlobalInit;
use crate::hir::types::{ConstValue, ScalarType};
use crate::lir::{
    FrameObjectId, LirBlock, LirBlockId, LirFunction, LirOperand, LirPlace, LirProgram, LirRvalue,
    LirStatement, LirTerminator, VRegId,
};
use crate::mir::{LocalKind, MirBinaryOp, MirType, MirUnaryOp};

use super::asm::{
    align_to, cleanup_asm_lines, emit_addi_or_li_add, emit_adjust_sp, emit_and_imm_or_li_and,
    emit_const_words, emit_load_double, emit_load_float, emit_load_reg, emit_load_word,
    emit_move_float_reg, emit_or_imm_or_li_or, emit_signed_div_pow2, emit_signed_rem_pow2,
    emit_store_double, emit_store_float, emit_store_reg, emit_store_word, emit_xor_imm_or_li_xor,
};
use super::machine::{PhysReg, RegClass};
use super::regalloc::allocate_lir_function_registers;
use context::{LirFunctionContext, LirSlot};

pub(super) struct BinaryArgs<'a> {
    pub(super) op: MirBinaryOp,
    pub(super) lhs: &'a LirOperand,
    pub(super) rhs: &'a LirOperand,
    pub(super) ty: ScalarType,
}

pub(super) struct DirectI32BinaryArgs<'a> {
    pub(super) dst_vreg: VRegId,
    pub(super) dst: &'a str,
    pub(super) op: MirBinaryOp,
    pub(super) lhs: &'a LirOperand,
    pub(super) rhs: &'a LirOperand,
}

pub(super) struct CompareBranchArgs<'a> {
    pub(super) op: MirBinaryOp,
    pub(super) lhs: &'a LirOperand,
    pub(super) rhs: &'a LirOperand,
    pub(super) false_label: String,
    pub(super) true_label: String,
    pub(super) next_label: Option<String>,
}

pub(super) struct StagedCallArgs<'a> {
    pub(super) program: &'a LirProgram,
    pub(super) function: &'a LirFunction,
    pub(super) callee_name: &'a str,
    pub(super) args: &'a [LirOperand],
    pub(super) destination: Option<&'a LirPlace>,
    pub(super) arg_tys: &'a [MirType],
    pub(super) stage_flags: &'a [bool],
    pub(super) ret_ty: MirType,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ParamTarget {
    VReg(VRegId),
    Frame(FrameObjectId),
}

#[derive(Debug, Clone, Copy)]
pub(super) struct AbiArgReg {
    pub(super) name: &'static str,
    pub(super) class: RegClass,
}

pub(super) const INT_ARG_REGS: [&str; 8] = ["a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7"];
pub(super) const FLOAT_ARG_REGS: [&str; 8] =
    ["fa0", "fa1", "fa2", "fa3", "fa4", "fa5", "fa6", "fa7"];

pub struct LirRiscvCodegen {
    options: CompileOptions,
}

impl LirRiscvCodegen {
    pub fn new(options: CompileOptions) -> Self {
        Self { options }
    }
}
