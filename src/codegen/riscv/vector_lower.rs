use std::collections::{BTreeMap, BTreeSet};

use crate::CompileOptions;
use crate::codegen::target::{ExecutableSpec, TargetProfile};
use crate::codegen::vector::{ElementWidth, Lmul, VectorOperation};
use crate::error::CompileError;
use crate::hir::{ConstValue, SymbolId};
use crate::lir::{
    LirBlockId, LirFunction, LirOperand, LirPlace, LirProgram, LirRvalue, LirStatement, VRegId,
};
use crate::mir::analysis::{
    VectorBinaryOp, VectorLoweringNodeId, VectorLoweringNodeKind, VectorLoweringPlan,
    VirFunctionPlan, VirNodeKind, VirProducer, VirStoreKind, VirValueId, admitted_vir_cost,
    estimate_vir_cost, legalize_vir_plan,
};
use crate::mir::{BasicBlockId, LocalId, MirBinaryOp, MirType, Operand, Place};

use super::emit_program;
use super::machine::lower_lir_function_to_machine_with_maps;
use super::machine::target::ZERO;
use super::machine::{
    MachineBlockId, MachineFunction, MachineInst, MachineOpcode, MachineOperand, MachineReg,
    MachineVRegId, PseudoOpcode, RegClass, RiscvModuloSchedulerConfig, RvOpcode,
    analyze_machine_liveness,
};
use super::vector_adapter::{Rvv10BackendAdapter, RvvBackendCapabilities, RvvBackendCapability};
use super::{ProgramEmitError, emit_program_with_classified_lowerer_and_modulo_scheduler};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VectorEmitStats {
    pub candidates: usize,
    pub lowered: usize,
    pub rejected: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorEmitResult {
    pub asm: String,
    pub stats: VectorEmitStats,
}

pub(crate) enum VectorEmitAttempt {
    Emitted(VectorEmitResult),
    Rejected(VectorEmitStats),
}

pub(crate) struct VectorEmitOptions<'a> {
    pub(crate) require_vector: bool,
    pub(crate) modulo_scheduler: &'a RiscvModuloSchedulerConfig,
}

enum VectorPatchError {
    Rejected(CompileError),
    Internal(CompileError),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RvvKernelVectorLength {
    FixedLanes(u16),
    ScalableFromReg(MachineReg),
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RvvKernelBindings {
    memory_bases: Vec<MachineReg>,
    scalar_inputs: BTreeMap<u32, MachineReg>,
}

impl RvvKernelBindings {
    pub fn new(memory_bases: Vec<MachineReg>) -> Self {
        Self {
            memory_bases,
            scalar_inputs: BTreeMap::new(),
        }
    }

    pub fn with_scalar_input(mut self, local: LocalId, reg: MachineReg) -> Self {
        self.scalar_inputs.insert(local.raw(), reg);
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RvvKernelLoweringError {
    UnsupportedTargetProfile,
    MissingCapability(VectorOperation),
    UnsupportedVectorType,
    InvalidFixedLanes { lanes: u16 },
    MissingMemoryBinding { access: usize },
    MissingScalarBinding { local: LocalId },
    UnsupportedScalarOperand,
    UnsupportedMemoryPlace,
    UnknownNode { node: VectorLoweringNodeId },
}

pub fn emit_program_with_vector_plans(
    program: &LirProgram,
    options: CompileOptions,
    target: &ExecutableSpec,
    plans: &[VectorLoweringPlan],
    slp_plans: &[VirFunctionPlan],
    require_vector: bool,
) -> Result<VectorEmitResult, CompileError> {
    let capabilities = RvvBackendCapabilities::current();
    emit_program_with_vector_plans_and_capabilities(
        program,
        options,
        target,
        &capabilities,
        plans,
        slp_plans,
        require_vector,
    )
}

pub fn emit_program_with_vector_plans_and_capabilities(
    program: &LirProgram,
    options: CompileOptions,
    target: &ExecutableSpec,
    capabilities: &RvvBackendCapabilities,
    plans: &[VectorLoweringPlan],
    slp_plans: &[VirFunctionPlan],
    require_vector: bool,
) -> Result<VectorEmitResult, CompileError> {
    let modulo_scheduler = RiscvModuloSchedulerConfig::default();
    match try_emit_program_with_vector_plans_and_capabilities(
        program,
        options,
        target,
        capabilities,
        plans,
        slp_plans,
        VectorEmitOptions {
            require_vector,
            modulo_scheduler: &modulo_scheduler,
        },
    )? {
        VectorEmitAttempt::Emitted(result) => Ok(result),
        VectorEmitAttempt::Rejected(stats) => Ok(VectorEmitResult {
            asm: emit_program(program, options)?,
            stats,
        }),
    }
}

pub(crate) fn try_emit_program_with_vector_plans_and_capabilities(
    program: &LirProgram,
    options: CompileOptions,
    target: &ExecutableSpec,
    capabilities: &RvvBackendCapabilities,
    plans: &[VectorLoweringPlan],
    slp_plans: &[VirFunctionPlan],
    emit_options: VectorEmitOptions<'_>,
) -> Result<VectorEmitAttempt, CompileError> {
    let mut stats = VectorEmitStats {
        candidates: plans.len() + slp_plans.len(),
        lowered: 0,
        rejected: 0,
    };

    if plans.is_empty() && slp_plans.is_empty() {
        if emit_options.require_vector {
            return Err(CompileError::new(
                "vector lowering required but no vector lowering plans were provided",
            ));
        }
        return Ok(VectorEmitAttempt::Rejected(stats));
    }

    validate_rvv10_target(target)?;
    let adapter = Rvv10BackendAdapter::new(target, capabilities)
        .map_err(|error| CompileError::new(error.to_string()))?;

    let mut rejection = None;
    let mut staged_lowered = 0;
    let mut patched_functions = BTreeMap::new();
    for function in &program.functions {
        let function_plans = plans
            .iter()
            .filter(|plan| plan.function() == function.symbol)
            .collect::<Vec<_>>();
        let function_slp_plans = slp_plans
            .iter()
            .filter(|plan| plan.function() == function.symbol)
            .collect::<Vec<_>>();
        if function_plans.is_empty() && function_slp_plans.is_empty() {
            continue;
        }
        let mut output = lower_lir_function_to_machine_with_maps(&program.symbols, function)?;
        let mut function_lowered = 0;
        for plan in function_plans {
            let mut candidate = output.clone();
            match patch_machine_function_with_plan(function, &mut candidate, target, &adapter, plan)
            {
                Ok(()) => {
                    output = candidate;
                    staged_lowered += 1;
                    function_lowered += 1;
                }
                Err(VectorPatchError::Rejected(error)) => {
                    stats.rejected += 1;
                    if rejection.is_none() {
                        rejection = Some(error.to_string());
                    }
                }
                Err(VectorPatchError::Internal(error)) => return Err(error),
            }
        }
        let mut function_slp_plans = function_slp_plans;
        function_slp_plans.sort_by_key(|plan| match plan.producer() {
            VirProducer::Slp {
                block,
                first_statement,
                ..
            } => (block.raw(), first_statement),
            VirProducer::Loop { .. } => (0, 0),
        });
        for plan in function_slp_plans.into_iter().rev() {
            let mut candidate = output.clone();
            match patch_machine_function_with_slp(function, &mut candidate, target, &adapter, plan)
            {
                Ok(()) => {
                    output = candidate;
                    staged_lowered += 1;
                    function_lowered += 1;
                }
                Err(VectorPatchError::Rejected(error)) => {
                    stats.rejected += 1;
                    if rejection.is_none() {
                        rejection = Some(error.to_string());
                    }
                }
                Err(VectorPatchError::Internal(error)) => return Err(error),
            }
        }
        if function_lowered != 0 {
            patched_functions.insert(function.symbol.raw(), output.function);
        }
    }

    if emit_options.require_vector && staged_lowered == 0 {
        return Err(CompileError::new(format!(
            "vector lowering required but no candidates were emitted: {}",
            rejection.unwrap_or_else(|| "all candidates rejected".to_string())
        )));
    }

    if staged_lowered == 0 {
        return Ok(VectorEmitAttempt::Rejected(stats));
    }

    let vector_asm = emit_program_with_classified_lowerer_and_modulo_scheduler(
        program,
        options,
        emit_options.modulo_scheduler,
        |program, function| {
            if let Some(machine) = patched_functions.remove(&function.symbol.raw()) {
                Ok(machine)
            } else {
                lower_lir_function_to_machine_with_maps(&program.symbols, function)
                    .map(|output| output.function)
            }
        },
    );
    match vector_asm {
        Ok(asm) => {
            stats.lowered = staged_lowered;
            Ok(VectorEmitAttempt::Emitted(VectorEmitResult { asm, stats }))
        }
        Err(ProgramEmitError::VectorResourceRejected { .. }) if !emit_options.require_vector => {
            stats.rejected += staged_lowered;
            Ok(VectorEmitAttempt::Rejected(stats))
        }
        Err(error) => Err(error.into_compile_error()),
    }
}

fn validate_loop_vir_plan(
    target: &ExecutableSpec,
    plan: &VectorLoweringPlan,
) -> Result<(), CompileError> {
    let vir = VirFunctionPlan::from_loop_lowering_plan(plan);
    validate_single_vir_plan(target, &vir).map_err(|error| {
        CompileError::new(format!(
            "vector VIR rejected function #{} loop {}: {error}",
            plan.function().raw(),
            plan.loop_id()
        ))
    })
}

fn validate_single_slp_vir_plan(
    target: &ExecutableSpec,
    plan: &VirFunctionPlan,
) -> Result<(), CompileError> {
    validate_single_vir_plan(target, plan).map_err(|error| {
        CompileError::new(format!(
            "SLP VIR rejected function #{}: {error}",
            plan.function().raw()
        ))
    })
}

fn validate_single_vir_plan(
    target: &ExecutableSpec,
    plan: &VirFunctionPlan,
) -> Result<(), CompileError> {
    let executable = legalize_vir_plan(target, plan)
        .map_err(|reason| CompileError::new(format!("legalization failed: {reason:?}")))?;
    let cost = estimate_vir_cost(&executable);
    if !admitted_vir_cost(cost) {
        return Err(CompileError::new(format!("cost rejected: {cost:?}")));
    }
    Ok(())
}

fn patch_machine_function_with_plan(
    function: &LirFunction,
    output: &mut super::machine::MachineLoweringOutput,
    target: &ExecutableSpec,
    adapter: &Rvv10BackendAdapter<'_>,
    plan: &VectorLoweringPlan,
) -> Result<(), VectorPatchError> {
    validate_patch_target(target).map_err(VectorPatchError::Internal)?;
    validate_loop_vir_plan(target, plan).map_err(VectorPatchError::Rejected)?;
    validate_loop_plan_capabilities(adapter, plan).map_err(VectorPatchError::Rejected)?;
    let binding =
        bind_plan_to_lir_machine(function, output, plan).map_err(VectorPatchError::Internal)?;
    let vector_block = output
        .function
        .append_block(Some(format!("rvv_loop{}_body", plan.loop_id())));
    redirect_header_body_edge(
        &mut output.function,
        binding.machine_header,
        binding.machine_body,
        vector_block,
    )
    .map_err(VectorPatchError::Internal)?;
    emit_vector_loop_body(&mut output.function, vector_block, binding, plan)
        .map_err(VectorPatchError::Internal)
}

fn patch_machine_function_with_slp(
    function: &LirFunction,
    output: &mut super::machine::MachineLoweringOutput,
    target: &ExecutableSpec,
    adapter: &Rvv10BackendAdapter<'_>,
    plan: &VirFunctionPlan,
) -> Result<(), VectorPatchError> {
    validate_patch_target(target).map_err(VectorPatchError::Internal)?;
    validate_single_slp_vir_plan(target, plan).map_err(VectorPatchError::Rejected)?;
    validate_slp_plan_capabilities(adapter, plan).map_err(VectorPatchError::Rejected)?;
    let VirProducer::Slp {
        block,
        first_statement,
        statements_per_lane,
    } = plan.producer()
    else {
        return Err(VectorPatchError::Internal(CompileError::new(
            "SLP patch requires an SLP VIR producer",
        )));
    };
    let binding = bind_slp_to_lir_machine(
        function,
        output,
        plan,
        block,
        first_statement,
        statements_per_lane,
    )
    .map_err(VectorPatchError::Internal)?;
    validate_slp_scalar_defs_dead_after_slice(&output.function, binding)
        .map_err(VectorPatchError::Rejected)?;
    let mut insts = lower_slp_vir_to_machine_insts(&mut output.function, plan, binding.lanes)
        .map_err(VectorPatchError::Internal)?;
    let Some(machine_block) = output.function.blocks.get_mut(binding.machine_block) else {
        return Err(VectorPatchError::Internal(CompileError::new(
            "SLP machine block is missing",
        )));
    };
    machine_block
        .insts
        .splice(binding.start..binding.end, insts.drain(..));
    Ok(())
}

#[derive(Debug, Clone, Copy)]
struct SlpPatchBinding {
    machine_block: MachineBlockId,
    start: usize,
    end: usize,
    lanes: u16,
}

fn bind_slp_to_lir_machine(
    function: &LirFunction,
    output: &super::machine::MachineLoweringOutput,
    plan: &VirFunctionPlan,
    source_block: BasicBlockId,
    first_statement: usize,
    statements_per_lane: u16,
) -> Result<SlpPatchBinding, CompileError> {
    let lanes = slp_plan_lanes(plan)?;
    let lir_block = unique_lir_block(function, source_block, "SLP block")?;
    validate_lir_slp_statements(
        function,
        lir_block,
        first_statement,
        lanes,
        statements_per_lane,
    )?;

    let mut ranges = Vec::new();
    let statement_count = usize::from(lanes) * usize::from(statements_per_lane);
    for offset in 0..statement_count {
        let index = first_statement + offset;
        let range = output
            .statement_inst_ranges
            .get(&(lir_block, index))
            .copied()
            .ok_or_else(|| {
                CompileError::new(format!(
                    "SLP statement {} in LIR block {:?} has no machine range",
                    index, lir_block
                ))
            })?;
        ranges.push(range);
    }
    let Some(first) = ranges.first().copied() else {
        return Err(CompileError::new("SLP patch requires at least one lane"));
    };
    let mut end = first.end;
    for range in ranges.iter().skip(1) {
        if range.block != first.block || range.start != end {
            return Err(CompileError::new(
                "SLP scalar machine ranges must be contiguous in one block",
            ));
        }
        end = range.end;
    }
    Ok(SlpPatchBinding {
        machine_block: first.block,
        start: first.start,
        end,
        lanes,
    })
}

fn validate_slp_scalar_defs_dead_after_slice(
    function: &MachineFunction,
    binding: SlpPatchBinding,
) -> Result<(), CompileError> {
    let Some(block) = function.blocks.get(binding.machine_block) else {
        return Err(CompileError::new("SLP machine block is missing"));
    };
    let Some(slice) = block.insts.get(binding.start..binding.end) else {
        return Err(CompileError::new(
            "SLP machine range is outside the target block",
        ));
    };
    let mut defs = Vec::new();
    for inst in slice {
        collect_machine_inst_defs(inst, &mut defs);
    }
    if defs.is_empty() {
        return Ok(());
    }
    let liveness = analyze_machine_liveness(function);
    if let Some(block_liveness) = liveness.block_liveness.get(&binding.machine_block.raw()) {
        for def in &defs {
            if let MachineReg::Virt(vreg) = def {
                if block_liveness.live_out.contains(&vreg.raw()) {
                    return Err(CompileError::new(
                        "SLP scalar machine slice leaves replaced definitions live",
                    ));
                }
            }
        }
    }
    for inst in block.insts.iter().skip(binding.end) {
        if machine_inst_uses_any(inst, &defs) {
            return Err(CompileError::new(
                "SLP scalar machine slice leaves replaced definitions live",
            ));
        }
    }
    Ok(())
}

fn collect_machine_inst_defs(inst: &MachineInst, defs: &mut Vec<MachineReg>) {
    match inst.opcode {
        MachineOpcode::Pseudo(PseudoOpcode::ParallelCopy) => {
            for pair in inst.operands.chunks(2) {
                if let Some(MachineOperand::Reg(reg)) = pair.first() {
                    push_unique_reg(defs, *reg);
                }
            }
        }
        MachineOpcode::Pseudo(
            PseudoOpcode::Copy
            | PseudoOpcode::LoadImm
            | PseudoOpcode::LoadAddress
            | PseudoOpcode::FrameAddress
            | PseudoOpcode::SpillLoad,
        ) => {
            if let Some(MachineOperand::Reg(reg)) = inst.operands.first() {
                push_unique_reg(defs, *reg);
            }
        }
        MachineOpcode::Pseudo(
            PseudoOpcode::SpillStore
            | PseudoOpcode::Call
            | PseudoOpcode::Return
            | PseudoOpcode::JumpTable,
        ) => {}
        MachineOpcode::Rv(opcode) => {
            if rv_opcode_defines_first_operand(opcode) {
                if let Some(MachineOperand::Reg(reg)) = inst.operands.first() {
                    push_unique_reg(defs, *reg);
                }
            }
        }
    }
    for reg in &inst.implicit_defs {
        push_unique_reg(defs, MachineReg::phys(*reg));
    }
}

fn machine_inst_uses_any(inst: &MachineInst, defs: &[MachineReg]) -> bool {
    let mut uses = Vec::new();
    collect_machine_inst_uses(inst, &mut uses);
    uses.iter().any(|use_| defs.contains(use_))
}

fn collect_machine_inst_uses(inst: &MachineInst, uses: &mut Vec<MachineReg>) {
    match inst.opcode {
        MachineOpcode::Pseudo(PseudoOpcode::ParallelCopy) => {
            for pair in inst.operands.chunks(2) {
                if let Some(MachineOperand::Reg(reg)) = pair.get(1) {
                    push_unique_reg(uses, *reg);
                }
            }
        }
        MachineOpcode::Pseudo(PseudoOpcode::Copy) => {
            if let Some(MachineOperand::Reg(reg)) = inst.operands.get(1) {
                push_unique_reg(uses, *reg);
            }
        }
        MachineOpcode::Pseudo(PseudoOpcode::SpillStore | PseudoOpcode::JumpTable) => {
            for operand in &inst.operands {
                if let MachineOperand::Reg(reg) = operand {
                    push_unique_reg(uses, *reg);
                }
            }
        }
        MachineOpcode::Pseudo(PseudoOpcode::Call | PseudoOpcode::Return) => {
            for operand in &inst.operands {
                if let MachineOperand::Reg(reg) = operand {
                    push_unique_reg(uses, *reg);
                }
            }
        }
        MachineOpcode::Pseudo(
            PseudoOpcode::LoadImm
            | PseudoOpcode::LoadAddress
            | PseudoOpcode::FrameAddress
            | PseudoOpcode::SpillLoad,
        ) => {}
        MachineOpcode::Rv(opcode) => {
            let first_def = rv_opcode_defines_first_operand(opcode);
            for (index, operand) in inst.operands.iter().enumerate() {
                if first_def && index == 0 {
                    continue;
                }
                if let MachineOperand::Reg(reg) = operand {
                    push_unique_reg(uses, *reg);
                }
            }
        }
    }
    for reg in &inst.implicit_uses {
        push_unique_reg(uses, MachineReg::phys(*reg));
    }
}

fn rv_opcode_defines_first_operand(opcode: RvOpcode) -> bool {
    !matches!(
        opcode,
        RvOpcode::Sb
            | RvOpcode::Sh
            | RvOpcode::Sw
            | RvOpcode::Sd
            | RvOpcode::Fsw
            | RvOpcode::Fsd
            | RvOpcode::Beq
            | RvOpcode::Bne
            | RvOpcode::Blt
            | RvOpcode::Bge
            | RvOpcode::Bltu
            | RvOpcode::Bgeu
            | RvOpcode::Fence
            | RvOpcode::FenceI
            | RvOpcode::Ecall
            | RvOpcode::Ebreak
            | RvOpcode::Vse8V
            | RvOpcode::Vse8VMasked
            | RvOpcode::Vse16V
            | RvOpcode::Vse16VMasked
            | RvOpcode::Vse32V
            | RvOpcode::Vse32VMasked
            | RvOpcode::Vse64V
            | RvOpcode::Vse64VMasked
    )
}

fn push_unique_reg(regs: &mut Vec<MachineReg>, reg: MachineReg) {
    if !regs.contains(&reg) {
        regs.push(reg);
    }
}

fn validate_lir_slp_statements(
    function: &LirFunction,
    block: LirBlockId,
    first_statement: usize,
    lanes: u16,
    statements_per_lane: u16,
) -> Result<(), CompileError> {
    let Some(block) = function.blocks.get(block) else {
        return Err(CompileError::new("SLP LIR block is missing"));
    };
    let Some(_) = block.statements.get(first_statement) else {
        return Err(CompileError::new("SLP first statement is missing"));
    };
    let seed = parse_lir_slp_statement(&block.statements, first_statement, statements_per_lane)
        .ok_or_else(|| CompileError::new("SLP first statement has unsupported LIR shape"))?;
    for offset in 0..usize::from(lanes) {
        let statement_index = first_statement + offset * usize::from(statements_per_lane);
        let Some(_) = block.statements.get(statement_index) else {
            return Err(CompileError::new(format!(
                "SLP lane {offset} statement is missing"
            )));
        };
        let current =
            parse_lir_slp_statement(&block.statements, statement_index, statements_per_lane)
                .ok_or_else(|| {
                    CompileError::new(format!(
                        "SLP lane {offset} statement has unsupported LIR shape"
                    ))
                })?;
        if !seed.lir_lane_matches(&current, offset as i32) {
            return Err(CompileError::new(format!(
                "SLP lane {offset} does not match the contiguous source slice"
            )));
        }
    }
    Ok(())
}

#[derive(Debug, Clone)]
struct LirSlpStatement {
    output: SymbolId,
    index: i32,
    op: VectorBinaryOp,
    lhs: LirSlpOperand,
    rhs: LirSlpOperand,
}

impl LirSlpStatement {
    fn lir_lane_matches(&self, current: &Self, offset: i32) -> bool {
        self.output == current.output
            && self.index + offset == current.index
            && self.op == current.op
            && self.lhs.lir_lane_matches(&current.lhs, self.index, offset)
            && self.rhs.lir_lane_matches(&current.rhs, self.index, offset)
    }
}

#[derive(Debug, Clone)]
enum LirSlpOperand {
    Const(ConstValue),
    Load { symbol: SymbolId },
}

impl LirSlpOperand {
    fn parse(operand: &LirOperand, lane_index: i32) -> Option<Self> {
        match operand {
            LirOperand::Const(value @ ConstValue::I32(_)) => Some(Self::Const(*value)),
            LirOperand::Copy(place) => {
                let (symbol, index) = indexed_lir_global_const_i32(place)?;
                (index == lane_index).then_some(Self::Load { symbol })
            }
            LirOperand::Const(
                ConstValue::F32(_) | ConstValue::F64(_) | ConstValue::Integer { .. },
            )
            | LirOperand::Move(_) => None,
        }
    }

    fn lir_lane_matches(&self, current: &Self, base_index: i32, offset: i32) -> bool {
        match (self, current) {
            (Self::Const(lhs), Self::Const(rhs)) => lhs == rhs,
            (Self::Load { symbol: lhs }, Self::Load { symbol: rhs }) => {
                lhs == rhs && offset >= 0 && base_index.checked_add(offset).is_some()
            }
            (Self::Const(_), Self::Load { .. }) | (Self::Load { .. }, Self::Const(_)) => false,
        }
    }
}

fn parse_lir_slp_statement(
    statements: &[LirStatement],
    statement_index: usize,
    statements_per_lane: u16,
) -> Option<LirSlpStatement> {
    let (place, rvalue) = match statements_per_lane {
        1 => {
            let LirStatement::Assign { place, rvalue } = statements.get(statement_index)? else {
                return None;
            };
            (place, rvalue)
        }
        2 => {
            let LirStatement::Assign {
                place: LirPlace::VReg(temp),
                rvalue,
            } = statements.get(statement_index)?
            else {
                return None;
            };
            let LirStatement::Assign {
                place,
                rvalue: LirRvalue::Use(LirOperand::Copy(stored)),
            } = statements.get(statement_index + 1)?
            else {
                return None;
            };
            let LirPlace::VReg(stored_temp) = stored.as_ref() else {
                return None;
            };
            if temp != stored_temp {
                return None;
            }
            (place, rvalue)
        }
        _ => return None,
    };
    let (output, index) = indexed_lir_global_const_i32(place)?;
    let LirRvalue::Binary {
        op,
        lhs,
        rhs,
        ty: crate::hir::ScalarType::I32,
    } = rvalue
    else {
        return None;
    };
    let op = match op {
        MirBinaryOp::Add => VectorBinaryOp::Add,
        MirBinaryOp::Sub => VectorBinaryOp::Sub,
        MirBinaryOp::Mul => VectorBinaryOp::Mul,
        MirBinaryOp::BitAnd => VectorBinaryOp::BitAnd,
        MirBinaryOp::BitOr => VectorBinaryOp::BitOr,
        MirBinaryOp::BitXor => VectorBinaryOp::BitXor,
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
        | MirBinaryOp::Shr => return None,
    };
    Some(LirSlpStatement {
        output,
        index,
        op,
        lhs: LirSlpOperand::parse(lhs, index)?,
        rhs: LirSlpOperand::parse(rhs, index)?,
    })
}

fn indexed_lir_global_const_i32(place: &LirPlace) -> Option<(SymbolId, i32)> {
    let LirPlace::Index {
        base,
        index: LirOperand::Const(ConstValue::I32(index)),
        stride: 1,
        element: crate::hir::ScalarType::I32,
    } = place
    else {
        return None;
    };
    let LirPlace::Global(symbol) = base.as_ref() else {
        return None;
    };
    Some((*symbol, *index))
}

fn slp_plan_lanes(plan: &VirFunctionPlan) -> Result<u16, CompileError> {
    let mut lanes = None;
    for node in plan.nodes() {
        if let VirNodeKind::SlpUnitStrideLoadI32 {
            lanes: node_lanes, ..
        } = node.kind()
        {
            if lanes
                .replace(*node_lanes)
                .is_some_and(|old| old != *node_lanes)
            {
                return Err(CompileError::new("SLP VIR has inconsistent lane counts"));
            }
        }
    }
    for store in plan.stores() {
        if let VirStoreKind::SlpUnitStrideI32 {
            lanes: store_lanes, ..
        } = store.kind()
        {
            if lanes
                .replace(*store_lanes)
                .is_some_and(|old| old != *store_lanes)
            {
                return Err(CompileError::new("SLP VIR has inconsistent lane counts"));
            }
        }
    }
    lanes.ok_or_else(|| CompileError::new("SLP VIR has no lane count"))
}

fn lower_slp_vir_to_machine_insts(
    function: &mut MachineFunction,
    plan: &VirFunctionPlan,
    lanes: u16,
) -> Result<Vec<MachineInst>, CompileError> {
    let mut insts = Vec::new();
    emit_vset_insts(
        function,
        &mut insts,
        RvvKernelVectorLength::FixedLanes(lanes),
    );
    let mut values = vec![None; plan.nodes().len()];
    for node in plan.nodes() {
        let value = match node.kind() {
            VirNodeKind::SlpUnitStrideLoadI32 { place, lanes: _ } => {
                let addr = emit_slp_address_insts(function, &mut insts, place)?;
                let dst = function.add_vector_vreg(Some(format!("slp_load{}", node.id().raw())));
                insts.push(MachineInst::new(
                    MachineOpcode::Rv(RvOpcode::Vle32V),
                    vec![vreg(dst), MachineOperand::reg(addr)],
                ));
                dst
            }
            VirNodeKind::ScalarSplatI32 { operand } => {
                let scalar = emit_slp_scalar_operand(function, &mut insts, operand)?;
                let dst = function.add_vector_vreg(Some(format!("slp_splat{}", node.id().raw())));
                insts.push(MachineInst::new(
                    MachineOpcode::Rv(RvOpcode::VmvVx),
                    vec![vreg(dst), MachineOperand::reg(scalar)],
                ));
                dst
            }
            VirNodeKind::BinaryI32 { op, lhs, rhs } => {
                let lhs = vir_node_value(*lhs, &values)?;
                let rhs = vir_node_value(*rhs, &values)?;
                let dst = function.add_vector_vreg(Some(format!("slp_bin{}", node.id().raw())));
                insts.push(MachineInst::new(
                    MachineOpcode::Rv(rvv_binary_opcode(*op)),
                    vec![vreg(dst), vreg(lhs), vreg(rhs)],
                ));
                dst
            }
            VirNodeKind::UnitStrideLoadI32 { .. } => {
                return Err(CompileError::new("SLP lowering requires SLP load nodes"));
            }
        };
        let Some(slot) = values.get_mut(node.id().raw() as usize) else {
            return Err(CompileError::new("SLP VIR node id is out of range"));
        };
        *slot = Some(value);
    }
    for store in plan.stores() {
        let VirStoreKind::SlpUnitStrideI32 { place, value, .. } = store.kind() else {
            return Err(CompileError::new("SLP lowering requires SLP store nodes"));
        };
        let addr = emit_slp_address_insts(function, &mut insts, place)?;
        let value = vir_node_value(*value, &values)?;
        insts.push(MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Vse32V),
            vec![vreg(value), MachineOperand::reg(addr)],
        ));
    }
    Ok(insts)
}

fn emit_slp_scalar_operand(
    function: &mut MachineFunction,
    insts: &mut Vec<MachineInst>,
    operand: &Operand,
) -> Result<MachineReg, CompileError> {
    let Operand::Const(ConstValue::I32(value)) = operand else {
        return Err(CompileError::new(
            "SLP scalar splat supports only i32 constants",
        ));
    };
    let reg = function.add_vreg(
        RegClass::Int,
        Some(MirType::I32),
        Some("slp_splat_scalar".to_string()),
    );
    insts.push(MachineInst::new(
        MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
        vec![
            MachineOperand::reg(MachineReg::virt(reg)),
            MachineOperand::imm(i64::from(*value)),
        ],
    ));
    Ok(MachineReg::virt(reg))
}

fn emit_slp_address_insts(
    function: &mut MachineFunction,
    insts: &mut Vec<MachineInst>,
    place: &Place,
) -> Result<MachineReg, CompileError> {
    let Place::Index {
        base,
        index: Operand::Const(ConstValue::I32(index)),
        stride: 1,
        element: crate::hir::ScalarType::I32,
    } = place
    else {
        return Err(CompileError::new(
            "SLP memory place must be a direct unit-stride i32 global index",
        ));
    };
    let Place::Global(symbol) = base.as_ref() else {
        return Err(CompileError::new(
            "SLP memory place must use a direct global base",
        ));
    };
    let byte_offset = i64::from(*index)
        .checked_mul(4)
        .ok_or_else(|| CompileError::new("SLP memory byte offset overflowed"))?;
    if !(-2048..=2047).contains(&byte_offset) {
        return Err(CompileError::new(
            "SLP memory byte offset is outside the current addi range",
        ));
    }
    let base_reg = function.add_vreg(
        RegClass::Int,
        Some(MirType::Pointer {
            pointee: crate::hir::ScalarType::I32,
        }),
        Some("slp_base".to_string()),
    );
    insts.push(MachineInst::new(
        MachineOpcode::Pseudo(PseudoOpcode::LoadAddress),
        vec![
            MachineOperand::reg(MachineReg::virt(base_reg)),
            MachineOperand::Symbol(*symbol),
        ],
    ));
    if byte_offset == 0 {
        return Ok(MachineReg::virt(base_reg));
    }
    let addr = function.add_vreg(
        RegClass::Int,
        Some(MirType::Pointer {
            pointee: crate::hir::ScalarType::I32,
        }),
        Some("slp_addr".to_string()),
    );
    insts.push(MachineInst::new(
        MachineOpcode::Rv(RvOpcode::Addi),
        vec![
            MachineOperand::reg(MachineReg::virt(addr)),
            MachineOperand::reg(MachineReg::virt(base_reg)),
            MachineOperand::imm(byte_offset),
        ],
    ));
    Ok(MachineReg::virt(addr))
}

#[derive(Debug, Clone)]
struct MachinePlanBinding {
    machine_header: MachineBlockId,
    machine_body: MachineBlockId,
    induction: MachineVRegId,
    bound: BoundBinding,
    locals: BTreeMap<u32, MachineVRegId>,
}

#[derive(Debug, Clone)]
enum BoundBinding {
    Const(i32),
    Reg(MachineVRegId),
}

fn validate_patch_target(target: &ExecutableSpec) -> Result<(), CompileError> {
    match target.profile() {
        TargetProfile::Rvv10Fixed | TargetProfile::Rvv10Scalable => Ok(()),
        TargetProfile::ScalarRv64Gc | TargetProfile::CustomPredicated { .. } => Err(
            CompileError::new("vector machine patch requires an RVV target profile"),
        ),
    }
}

fn bind_plan_to_lir_machine(
    function: &LirFunction,
    output: &super::machine::MachineLoweringOutput,
    plan: &VectorLoweringPlan,
) -> Result<MachinePlanBinding, CompileError> {
    let header_lir = unique_lir_block(function, plan.region().header(), "header")?;
    let body_lir = unique_lir_block(function, plan.region().body(), "body")?;
    let latch_lir = unique_lir_block(function, plan.region().latch(), "latch")?;
    let machine_header = machine_block(output, header_lir, "header")?;
    let machine_body = machine_block(output, body_lir, "body")?;
    let machine_latch = machine_block(output, latch_lir, "latch")?;
    let comparison = unique_header_lt_binding(function, header_lir, plan)?;
    let induction_lir = comparison.induction;
    let induction = machine_vreg(output, induction_lir, "induction")?;
    let bound = bind_trip_bound(function, output, plan.trip_bound(), comparison.bound)?;
    require_loop_edge_shape(
        &output.function,
        machine_header,
        machine_body,
        machine_latch,
    )?;
    let locals = unique_local_machine_bindings(function, output)?;
    Ok(MachinePlanBinding {
        machine_header,
        machine_body,
        induction,
        bound,
        locals,
    })
}

fn unique_lir_block(
    function: &LirFunction,
    source: BasicBlockId,
    role: &str,
) -> Result<LirBlockId, CompileError> {
    let matches = function
        .blocks
        .iter()
        .filter_map(|(id, block)| (block.source == source).then_some(id))
        .collect::<Vec<_>>();
    if matches.len() != 1 {
        return Err(CompileError::new(format!(
            "vector plan has {} LIR {role} bindings for MIR block {:?}",
            matches.len(),
            source
        )));
    }
    Ok(matches[0])
}

fn unique_lir_vreg(
    function: &LirFunction,
    source: LocalId,
    role: &str,
) -> Result<VRegId, CompileError> {
    let matches = function
        .vregs
        .iter()
        .filter_map(|(id, decl)| (decl.source == Some(source)).then_some(id))
        .collect::<Vec<_>>();
    if matches.len() != 1 {
        return Err(CompileError::new(format!(
            "vector plan has {} LIR {role} vreg bindings for local {:?}",
            matches.len(),
            source
        )));
    }
    Ok(matches[0])
}

fn machine_block(
    output: &super::machine::MachineLoweringOutput,
    block: LirBlockId,
    role: &str,
) -> Result<MachineBlockId, CompileError> {
    output.lir_blocks.get(&block).copied().ok_or_else(|| {
        CompileError::new(format!(
            "vector plan LIR {role} block {:?} was not lowered to machine",
            block
        ))
    })
}

fn machine_vreg(
    output: &super::machine::MachineLoweringOutput,
    vreg_id: VRegId,
    role: &str,
) -> Result<MachineVRegId, CompileError> {
    output.lir_vregs.get(&vreg_id).copied().ok_or_else(|| {
        CompileError::new(format!(
            "vector plan LIR {role} vreg {:?} was not lowered to machine",
            vreg_id
        ))
    })
}

fn unique_local_machine_bindings(
    function: &LirFunction,
    output: &super::machine::MachineLoweringOutput,
) -> Result<BTreeMap<u32, MachineVRegId>, CompileError> {
    let mut seen = BTreeSet::new();
    let mut duplicates = BTreeSet::new();
    for (_, decl) in function.vregs.iter() {
        if let Some(source) = decl.source {
            if !seen.insert(source.raw()) {
                duplicates.insert(source.raw());
            }
        }
    }
    let mut locals = BTreeMap::new();
    for (lir, decl) in function.vregs.iter() {
        let Some(source) = decl.source else {
            continue;
        };
        if duplicates.contains(&source.raw()) {
            continue;
        }
        if let Some(machine) = output.lir_vregs.get(&lir) {
            locals.insert(source.raw(), *machine);
        }
    }
    Ok(locals)
}

fn bind_trip_bound(
    function: &LirFunction,
    output: &super::machine::MachineLoweringOutput,
    operand: &Operand,
    comparison_bound: Option<VRegId>,
) -> Result<BoundBinding, CompileError> {
    match operand {
        Operand::Const(ConstValue::I32(value)) => Ok(BoundBinding::Const(*value)),
        Operand::Copy(place) => {
            let Place::Local(local) = place.as_ref() else {
                return Err(CompileError::new(
                    "vector trip bound must be an i32 local or constant",
                ));
            };
            let lir = comparison_bound
                .or_else(|| unique_lir_vreg(function, *local, "trip-bound").ok())
                .ok_or_else(|| {
                    CompileError::new(format!(
                        "vector trip bound local {:?} has no exact LIR binding",
                        local
                    ))
                })?;
            Ok(BoundBinding::Reg(machine_vreg(output, lir, "trip-bound")?))
        }
        Operand::Const(ConstValue::F32(_) | ConstValue::F64(_) | ConstValue::Integer { .. })
        | Operand::Move(_) => Err(CompileError::new(
            "vector trip bound must be an i32 local or constant",
        )),
    }
}

#[derive(Debug, Clone, Copy)]
struct HeaderLtBinding {
    induction: VRegId,
    bound: Option<VRegId>,
}

fn unique_header_lt_binding(
    function: &LirFunction,
    header: LirBlockId,
    plan: &VectorLoweringPlan,
) -> Result<HeaderLtBinding, CompileError> {
    let Some(block) = function.blocks.get(header) else {
        return Err(CompileError::new("vector header LIR block is missing"));
    };
    let mut binding = None;
    for statement in &block.statements {
        let LirStatement::Assign {
            rvalue:
                LirRvalue::Binary {
                    op: MirBinaryOp::Lt,
                    lhs,
                    rhs,
                    ty: crate::hir::ScalarType::I32,
                },
            ..
        } = statement
        else {
            continue;
        };
        let Some(induction) = lir_operand_vreg(lhs) else {
            continue;
        };
        if function
            .vregs
            .get(induction)
            .is_none_or(|decl| decl.source != Some(plan.induction()))
        {
            continue;
        }
        if lir_operand_matches_mir(function, rhs, plan.trip_bound()) {
            let next = HeaderLtBinding {
                induction,
                bound: lir_operand_vreg(rhs),
            };
            if binding.replace(next).is_some() {
                return Err(CompileError::new(
                    "vector header has multiple signed i32 induction < bound compares",
                ));
            }
        }
    }
    binding.ok_or_else(|| {
        CompileError::new("vector header must contain a signed i32 induction < bound compare")
    })
}

fn lir_operand_vreg(operand: &LirOperand) -> Option<VRegId> {
    let (LirOperand::Copy(place) | LirOperand::Move(place)) = operand else {
        return None;
    };
    let LirPlace::VReg(vreg) = place.as_ref() else {
        return None;
    };
    Some(*vreg)
}

fn lir_operand_matches_mir(function: &LirFunction, lir: &LirOperand, mir: &Operand) -> bool {
    match (lir, mir) {
        (LirOperand::Const(ConstValue::I32(lhs)), Operand::Const(ConstValue::I32(rhs))) => {
            lhs == rhs
        }
        (LirOperand::Copy(place) | LirOperand::Move(place), Operand::Copy(mir_place)) => {
            let LirPlace::VReg(vreg) = place.as_ref() else {
                return false;
            };
            let Place::Local(local) = mir_place.as_ref() else {
                return false;
            };
            function
                .vregs
                .get(*vreg)
                .is_some_and(|decl| decl.source == Some(*local))
        }
        _ => false,
    }
}

fn require_loop_edge_shape(
    function: &MachineFunction,
    header: MachineBlockId,
    body: MachineBlockId,
    latch: MachineBlockId,
) -> Result<(), CompileError> {
    let Some(header_block) = function.blocks.get(header) else {
        return Err(CompileError::new("vector header machine block is missing"));
    };
    let header_edges = header_block.explicit_successors();
    let body_edges = header_edges
        .iter()
        .filter(|target| **target == body)
        .count();
    if body_edges != 1 {
        return Err(CompileError::new(format!(
            "vector header must have exactly one edge to scalar body, found {body_edges}",
        )));
    }
    let Some(latch_block) = function.blocks.get(latch) else {
        return Err(CompileError::new("vector latch machine block is missing"));
    };
    let back_edges = latch_block
        .explicit_successors()
        .iter()
        .filter(|target| **target == header)
        .count();
    if back_edges != 1 {
        return Err(CompileError::new(format!(
            "vector latch must have exactly one backedge to header, found {back_edges}",
        )));
    }
    Ok(())
}

fn materialize_bound(
    function: &mut MachineFunction,
    block: MachineBlockId,
    bound: &BoundBinding,
) -> MachineReg {
    match bound {
        BoundBinding::Const(value) => {
            let reg = function.add_vreg(
                RegClass::Int,
                Some(MirType::I32),
                Some("rvv_bound".to_string()),
            );
            function.append_inst(
                block,
                MachineInst::new(
                    MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                    vec![
                        MachineOperand::reg(MachineReg::virt(reg)),
                        MachineOperand::imm(i64::from(*value)),
                    ],
                ),
            );
            MachineReg::virt(reg)
        }
        BoundBinding::Reg(reg) => MachineReg::virt(*reg),
    }
}

fn redirect_header_body_edge(
    function: &mut MachineFunction,
    header: MachineBlockId,
    old_body: MachineBlockId,
    vector_body: MachineBlockId,
) -> Result<(), CompileError> {
    let Some(block) = function.blocks.get_mut(header) else {
        return Err(CompileError::new("vector header machine block is missing"));
    };
    let mut rewrites = 0usize;
    for inst in &mut block.insts {
        for operand in &mut inst.operands {
            if *operand == MachineOperand::Block(old_body) {
                *operand = MachineOperand::Block(vector_body);
                rewrites += 1;
            }
        }
    }
    if rewrites != 1 {
        return Err(CompileError::new(format!(
            "vector header edge rewrite expected one target, rewrote {rewrites}",
        )));
    }
    Ok(())
}

fn emit_scalar_operand(
    function: &mut MachineFunction,
    block: MachineBlockId,
    operand: &Operand,
    binding: &MachinePlanBinding,
) -> Result<MachineReg, CompileError> {
    match operand {
        Operand::Const(ConstValue::I32(value)) => {
            let reg = function.add_vreg(
                RegClass::Int,
                Some(MirType::I32),
                Some("rvv_splat_scalar".to_string()),
            );
            function.append_inst(
                block,
                MachineInst::new(
                    MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                    vec![
                        MachineOperand::reg(MachineReg::virt(reg)),
                        MachineOperand::imm(i64::from(*value)),
                    ],
                ),
            );
            Ok(MachineReg::virt(reg))
        }
        Operand::Copy(place) => {
            let Place::Local(local) = place.as_ref() else {
                return Err(CompileError::new(
                    "vector scalar splat supports only local i32 operands",
                ));
            };
            binding
                .locals
                .get(&local.raw())
                .copied()
                .map(MachineReg::virt)
                .ok_or_else(|| {
                    CompileError::new(format!(
                        "vector scalar splat local {:?} has no unique machine binding",
                        local
                    ))
                })
        }
        Operand::Const(ConstValue::F32(_) | ConstValue::F64(_) | ConstValue::Integer { .. })
        | Operand::Move(_) => Err(CompileError::new(
            "vector scalar splat supports only i32 constants and locals",
        )),
    }
}

fn emit_indexed_global_address(
    function: &mut MachineFunction,
    block: MachineBlockId,
    place: &Place,
    induction: MachineReg,
    plan: &VectorLoweringPlan,
) -> Result<MachineReg, CompileError> {
    let Place::Index {
        base,
        index,
        stride: 1,
        element: crate::hir::ScalarType::I32,
    } = place
    else {
        return Err(CompileError::new(
            "vector memory place must be a unit-stride i32 index",
        ));
    };
    let Operand::Copy(index_place) = index else {
        return Err(CompileError::new(
            "vector memory index must be the loop induction local",
        ));
    };
    let Place::Local(index_local) = index_place.as_ref() else {
        return Err(CompileError::new(
            "vector memory index must be the loop induction local",
        ));
    };
    if *index_local != plan.induction() {
        return Err(CompileError::new(
            "vector memory index does not match loop induction",
        ));
    }
    let Place::Global(symbol) = base.as_ref() else {
        return Err(CompileError::new(
            "vector memory base must be a direct global symbol",
        ));
    };
    let base_reg = function.add_vreg(
        RegClass::Int,
        Some(MirType::Pointer {
            pointee: crate::hir::ScalarType::I32,
        }),
        Some("rvv_base".to_string()),
    );
    function.append_inst(
        block,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::LoadAddress),
            vec![
                MachineOperand::reg(MachineReg::virt(base_reg)),
                MachineOperand::Symbol(*symbol),
            ],
        ),
    );
    let scaled = function.add_vreg(
        RegClass::Int,
        Some(MirType::I32),
        Some("rvv_index_bytes".to_string()),
    );
    function.append_inst(
        block,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Slli),
            vec![
                MachineOperand::reg(MachineReg::virt(scaled)),
                MachineOperand::reg(induction),
                MachineOperand::imm(2),
            ],
        ),
    );
    let addr = function.add_vreg(
        RegClass::Int,
        Some(MirType::Pointer {
            pointee: crate::hir::ScalarType::I32,
        }),
        Some("rvv_addr".to_string()),
    );
    function.append_inst(
        block,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Add),
            vec![
                MachineOperand::reg(MachineReg::virt(addr)),
                MachineOperand::reg(MachineReg::virt(base_reg)),
                MachineOperand::reg(MachineReg::virt(scaled)),
            ],
        ),
    );
    Ok(MachineReg::virt(addr))
}

fn kernel_error(error: RvvKernelLoweringError) -> CompileError {
    CompileError::new(format!("vector kernel lowering failed: {error:?}"))
}

fn emit_vector_loop_body(
    function: &mut MachineFunction,
    block: MachineBlockId,
    binding: MachinePlanBinding,
    plan: &VectorLoweringPlan,
) -> Result<(), CompileError> {
    let induction = MachineReg::virt(binding.induction);
    let bound = materialize_bound(function, block, &binding.bound);
    let remaining = function.add_vreg(
        RegClass::Int,
        Some(MirType::I32),
        Some("rvv_remaining".to_string()),
    );
    function.append_inst(
        block,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Subw),
            vec![
                MachineOperand::reg(MachineReg::virt(remaining)),
                MachineOperand::reg(bound),
                MachineOperand::reg(induction),
            ],
        ),
    );
    let vl = function.add_vreg(
        RegClass::Int,
        Some(MirType::I32),
        Some("rvv_vl".to_string()),
    );
    function.append_inst(
        block,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Vsetvli),
            vec![
                MachineOperand::reg(MachineReg::virt(vl)),
                MachineOperand::reg(MachineReg::virt(remaining)),
                MachineOperand::imm(32),
                MachineOperand::imm(1),
                MachineOperand::imm(1),
                MachineOperand::imm(1),
            ],
        ),
    );

    let mut values = vec![None; plan.nodes().len()];
    for node in plan.nodes() {
        let value = match node.kind() {
            VectorLoweringNodeKind::UnitStrideLoadI32 { place, .. } => {
                let addr = emit_indexed_global_address(function, block, place, induction, plan)?;
                let dst = function.add_vector_vreg(Some(format!("rvv_load{}", node.id().raw())));
                function.append_inst(
                    block,
                    MachineInst::new(
                        MachineOpcode::Rv(RvOpcode::Vle32V),
                        vec![vreg(dst), MachineOperand::reg(addr)],
                    ),
                );
                dst
            }
            VectorLoweringNodeKind::ScalarSplatI32 { operand } => {
                let scalar = emit_scalar_operand(function, block, operand, &binding)?;
                let dst = function.add_vector_vreg(Some(format!("rvv_splat{}", node.id().raw())));
                function.append_inst(
                    block,
                    MachineInst::new(
                        MachineOpcode::Rv(RvOpcode::VmvVx),
                        vec![vreg(dst), MachineOperand::reg(scalar)],
                    ),
                );
                dst
            }
            VectorLoweringNodeKind::BinaryI32 { op, lhs, rhs } => {
                let lhs = node_value(*lhs, &values).map_err(kernel_error)?;
                let rhs = node_value(*rhs, &values).map_err(kernel_error)?;
                let dst = function.add_vector_vreg(Some(format!("rvv_bin{}", node.id().raw())));
                function.append_inst(
                    block,
                    MachineInst::new(
                        MachineOpcode::Rv(rvv_binary_opcode(*op)),
                        vec![vreg(dst), vreg(lhs), vreg(rhs)],
                    ),
                );
                dst
            }
        };
        let Some(slot) = values.get_mut(node.id().raw() as usize) else {
            return Err(CompileError::new("vector lowering node id is out of range"));
        };
        *slot = Some(value);
    }

    for store in plan.stores() {
        let addr = emit_indexed_global_address(function, block, store.place(), induction, plan)?;
        let value = node_value(store.value(), &values).map_err(kernel_error)?;
        function.append_inst(
            block,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Vse32V),
                vec![vreg(value), MachineOperand::reg(addr)],
            ),
        );
    }

    function.append_inst(
        block,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addw),
            vec![
                MachineOperand::reg(induction),
                MachineOperand::reg(induction),
                MachineOperand::reg(MachineReg::virt(vl)),
            ],
        ),
    );
    function.append_inst(
        block,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Jal),
            vec![
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::block(binding.machine_header),
            ],
        ),
    );
    Ok(())
}

pub fn lower_rvv10_kernel_chunk(
    target: &ExecutableSpec,
    plan: &VectorLoweringPlan,
    bindings: &RvvKernelBindings,
    vl: RvvKernelVectorLength,
    name: impl Into<String>,
) -> Result<MachineFunction, RvvKernelLoweringError> {
    let capabilities = RvvBackendCapabilities::current();
    lower_rvv10_kernel_chunk_with_capabilities(target, &capabilities, plan, bindings, vl, name)
}

pub fn lower_rvv10_kernel_chunk_with_capabilities(
    target: &ExecutableSpec,
    capabilities: &RvvBackendCapabilities,
    plan: &VectorLoweringPlan,
    bindings: &RvvKernelBindings,
    vl: RvvKernelVectorLength,
    name: impl Into<String>,
) -> Result<MachineFunction, RvvKernelLoweringError> {
    validate_rvv10_kernel_target(target, capabilities, plan, vl)?;

    let mut function = MachineFunction::new(plan.function(), name);
    let entry = function.entry;
    emit_vset(&mut function, entry, vl);

    let mut values = vec![None; plan.nodes().len()];
    for node in plan.nodes() {
        let value = match node.kind() {
            VectorLoweringNodeKind::UnitStrideLoadI32 {
                place,
                memory_access,
            } => {
                require_direct_unit_stride_global(place)?;
                let base = memory_base(bindings, *memory_access)?;
                let dst = function.add_vector_vreg(Some(format!("vload{}", node.id().raw())));
                function.append_inst(
                    entry,
                    MachineInst::new(
                        MachineOpcode::Rv(RvOpcode::Vle32V),
                        vec![vreg(dst), MachineOperand::reg(base)],
                    ),
                );
                dst
            }
            VectorLoweringNodeKind::ScalarSplatI32 { operand } => {
                let src = lower_scalar_operand(&mut function, entry, bindings, operand)?;
                let dst = function.add_vector_vreg(Some(format!("vsplat{}", node.id().raw())));
                function.append_inst(
                    entry,
                    MachineInst::new(
                        MachineOpcode::Rv(RvOpcode::VmvVx),
                        vec![vreg(dst), MachineOperand::reg(src)],
                    ),
                );
                dst
            }
            VectorLoweringNodeKind::BinaryI32 { op, lhs, rhs } => {
                let lhs = node_value(*lhs, &values)?;
                let rhs = node_value(*rhs, &values)?;
                let dst = function.add_vector_vreg(Some(format!("vbin{}", node.id().raw())));
                function.append_inst(
                    entry,
                    MachineInst::new(
                        MachineOpcode::Rv(rvv_binary_opcode(*op)),
                        vec![vreg(dst), vreg(lhs), vreg(rhs)],
                    ),
                );
                dst
            }
        };
        let Some(slot) = values.get_mut(node.id().raw() as usize) else {
            return Err(RvvKernelLoweringError::UnknownNode { node: node.id() });
        };
        *slot = Some(value);
    }

    for store in plan.stores() {
        require_direct_unit_stride_global(store.place())?;
        let base = memory_base(bindings, store.memory_access())?;
        let value = node_value(store.value(), &values)?;
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Vse32V),
                vec![vreg(value), MachineOperand::reg(base)],
            ),
        );
    }
    function.append_inst(
        entry,
        MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::Return), Vec::new()),
    );
    Ok(function)
}

fn validate_rvv10_target(target: &ExecutableSpec) -> Result<(), CompileError> {
    match target.profile() {
        TargetProfile::Rvv10Fixed | TargetProfile::Rvv10Scalable => {}
        TargetProfile::ScalarRv64Gc => {
            return Err(CompileError::new(
                "vector emitter requires an RVV 1.0 target; scalar RV64GC cannot emit vectors",
            ));
        }
        TargetProfile::CustomPredicated { .. } => {
            return Err(CompileError::new(
                "vector emitter does not lower custom predicated targets without a complete backend adapter",
            ));
        }
    }

    if !target.supports_vector_type(ElementWidth::Bits32, Lmul::One) {
        return Err(CompileError::new(
            "vector emitter requires RVV e32,m1 support",
        ));
    }

    Ok(())
}

fn validate_rvv10_kernel_target(
    target: &ExecutableSpec,
    capabilities: &RvvBackendCapabilities,
    plan: &VectorLoweringPlan,
    vl: RvvKernelVectorLength,
) -> Result<(), RvvKernelLoweringError> {
    match target.profile() {
        TargetProfile::Rvv10Fixed => {
            let RvvKernelVectorLength::FixedLanes(lanes) = vl else {
                return Err(RvvKernelLoweringError::UnsupportedTargetProfile);
            };
            let Some(maximum_lanes) = fixed_i32_lanes(target) else {
                return Err(RvvKernelLoweringError::UnsupportedVectorType);
            };
            if lanes == 0 || lanes > maximum_lanes {
                return Err(RvvKernelLoweringError::InvalidFixedLanes { lanes });
            }
        }
        TargetProfile::Rvv10Scalable => {
            if !matches!(vl, RvvKernelVectorLength::ScalableFromReg(_)) {
                return Err(RvvKernelLoweringError::UnsupportedTargetProfile);
            }
        }
        TargetProfile::ScalarRv64Gc | TargetProfile::CustomPredicated { .. } => {
            return Err(RvvKernelLoweringError::UnsupportedTargetProfile);
        }
    }
    if !target.supports_vector_type(ElementWidth::Bits32, Lmul::One) {
        return Err(RvvKernelLoweringError::UnsupportedVectorType);
    }
    let adapter = Rvv10BackendAdapter::new(target, capabilities)
        .map_err(|_| RvvKernelLoweringError::UnsupportedVectorType)?;
    let mut requirements = Vec::new();
    push_vl_requirement(&mut requirements, vl);
    collect_loop_plan_requirements(plan, &mut requirements);
    for requirement in requirements {
        adapter
            .opcode(requirement)
            .map_err(|_| RvvKernelLoweringError::MissingCapability(requirement.operation()))?;
    }
    Ok(())
}

fn fixed_i32_lanes(target: &ExecutableSpec) -> Option<u16> {
    let bits = target.vector_length().minimum_vector_bits()?;
    u16::try_from(bits / 32).ok()
}

fn emit_vset(function: &mut MachineFunction, block: MachineBlockId, vl: RvvKernelVectorLength) {
    let mut insts = Vec::new();
    emit_vset_insts(function, &mut insts, vl);
    for inst in insts {
        function.append_inst(block, inst);
    }
}

fn emit_vset_insts(
    function: &mut MachineFunction,
    insts: &mut Vec<MachineInst>,
    vl: RvvKernelVectorLength,
) {
    match vl {
        RvvKernelVectorLength::FixedLanes(lanes) if lanes <= 31 => {
            insts.push(MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Vsetivli),
                vec![
                    MachineOperand::reg(MachineReg::phys(ZERO)),
                    MachineOperand::imm(i64::from(lanes)),
                    MachineOperand::imm(32),
                    MachineOperand::imm(1),
                    MachineOperand::imm(1),
                    MachineOperand::imm(1),
                ],
            ));
        }
        RvvKernelVectorLength::FixedLanes(lanes) => {
            let avl = function.add_vreg(
                RegClass::Int,
                Some(MirType::I32),
                Some("rvv_fixed_lanes".to_string()),
            );
            insts.push(MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(avl)),
                    MachineOperand::imm(i64::from(lanes)),
                ],
            ));
            insts.push(MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Vsetvli),
                vec![
                    MachineOperand::reg(MachineReg::phys(ZERO)),
                    MachineOperand::reg(MachineReg::virt(avl)),
                    MachineOperand::imm(32),
                    MachineOperand::imm(1),
                    MachineOperand::imm(1),
                    MachineOperand::imm(1),
                ],
            ));
        }
        RvvKernelVectorLength::ScalableFromReg(reg) => {
            insts.push(MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Vsetvli),
                vec![
                    MachineOperand::reg(MachineReg::phys(ZERO)),
                    MachineOperand::reg(reg),
                    MachineOperand::imm(32),
                    MachineOperand::imm(1),
                    MachineOperand::imm(1),
                    MachineOperand::imm(1),
                ],
            ));
        }
    }
}

fn lower_scalar_operand(
    function: &mut MachineFunction,
    block: MachineBlockId,
    bindings: &RvvKernelBindings,
    operand: &Operand,
) -> Result<MachineReg, RvvKernelLoweringError> {
    match operand {
        Operand::Const(ConstValue::I32(value)) => {
            let reg =
                function.add_vreg(RegClass::Int, Some(MirType::I32), Some("splat".to_string()));
            function.append_inst(
                block,
                MachineInst::new(
                    MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                    vec![
                        MachineOperand::reg(MachineReg::virt(reg)),
                        MachineOperand::imm(i64::from(*value)),
                    ],
                ),
            );
            Ok(MachineReg::virt(reg))
        }
        Operand::Copy(place) => {
            let Place::Local(local) = place.as_ref() else {
                return Err(RvvKernelLoweringError::UnsupportedScalarOperand);
            };
            bindings
                .scalar_inputs
                .get(&local.raw())
                .copied()
                .ok_or(RvvKernelLoweringError::MissingScalarBinding { local: *local })
        }
        Operand::Const(ConstValue::F32(_) | ConstValue::F64(_) | ConstValue::Integer { .. })
        | Operand::Move(_) => Err(RvvKernelLoweringError::UnsupportedScalarOperand),
    }
}

fn memory_base(
    bindings: &RvvKernelBindings,
    access: usize,
) -> Result<MachineReg, RvvKernelLoweringError> {
    bindings
        .memory_bases
        .get(access)
        .copied()
        .ok_or(RvvKernelLoweringError::MissingMemoryBinding { access })
}

fn node_value(
    node: VectorLoweringNodeId,
    values: &[Option<MachineVRegId>],
) -> Result<MachineVRegId, RvvKernelLoweringError> {
    values
        .get(node.raw() as usize)
        .copied()
        .flatten()
        .ok_or(RvvKernelLoweringError::UnknownNode { node })
}

fn vir_node_value(
    node: VirValueId,
    values: &[Option<MachineVRegId>],
) -> Result<MachineVRegId, CompileError> {
    values
        .get(node.raw() as usize)
        .copied()
        .flatten()
        .ok_or_else(|| CompileError::new("SLP VIR node id is unknown"))
}

fn require_direct_unit_stride_global(place: &Place) -> Result<(), RvvKernelLoweringError> {
    let Place::Index {
        base,
        stride: 1,
        element: crate::hir::ScalarType::I32,
        ..
    } = place
    else {
        return Err(RvvKernelLoweringError::UnsupportedMemoryPlace);
    };
    if matches!(base.as_ref(), Place::Global(_)) {
        Ok(())
    } else {
        Err(RvvKernelLoweringError::UnsupportedMemoryPlace)
    }
}

fn rvv_binary_opcode(op: VectorBinaryOp) -> RvOpcode {
    match op {
        VectorBinaryOp::Add => RvOpcode::VaddVv,
        VectorBinaryOp::Sub => RvOpcode::VsubVv,
        VectorBinaryOp::Mul => RvOpcode::VmulVv,
        VectorBinaryOp::BitAnd => RvOpcode::VandVv,
        VectorBinaryOp::BitOr => RvOpcode::VorVv,
        VectorBinaryOp::BitXor => RvOpcode::VxorVv,
    }
}

fn vreg(reg: MachineVRegId) -> MachineOperand {
    MachineOperand::reg(MachineReg::virt(reg))
}

fn validate_loop_plan_capabilities(
    adapter: &Rvv10BackendAdapter<'_>,
    plan: &VectorLoweringPlan,
) -> Result<(), CompileError> {
    let mut requirements = Vec::new();
    push_requirement(
        &mut requirements,
        e32m1_capability(VectorOperation::ConfigureVectorLength),
    );
    collect_loop_plan_requirements(plan, &mut requirements);
    validate_rvv_backend_requirements(adapter, &requirements)
}

fn validate_slp_plan_capabilities(
    adapter: &Rvv10BackendAdapter<'_>,
    plan: &VirFunctionPlan,
) -> Result<(), CompileError> {
    let mut requirements = Vec::new();
    let lanes = slp_plan_lanes(plan)?;
    push_vl_requirement(&mut requirements, RvvKernelVectorLength::FixedLanes(lanes));
    for node in plan.nodes() {
        match node.kind() {
            VirNodeKind::SlpUnitStrideLoadI32 { .. } => {
                push_requirement(
                    &mut requirements,
                    e32m1_capability(VectorOperation::UnitStrideLoad),
                );
            }
            VirNodeKind::ScalarSplatI32 { .. } => {
                push_requirement(
                    &mut requirements,
                    e32m1_capability(VectorOperation::BroadcastScalar),
                );
            }
            VirNodeKind::BinaryI32 { op, .. } => {
                push_requirement(&mut requirements, e32m1_capability(binary_operation(*op)));
            }
            VirNodeKind::UnitStrideLoadI32 { .. } => {
                return Err(CompileError::new(
                    "SLP capability validation requires SLP load nodes",
                ));
            }
        }
    }
    for store in plan.stores() {
        let VirStoreKind::SlpUnitStrideI32 { .. } = store.kind() else {
            return Err(CompileError::new(
                "SLP capability validation requires SLP store nodes",
            ));
        };
        push_requirement(
            &mut requirements,
            e32m1_capability(VectorOperation::UnitStrideStore),
        );
    }
    validate_rvv_backend_requirements(adapter, &requirements)
}

fn collect_loop_plan_requirements(
    plan: &VectorLoweringPlan,
    requirements: &mut Vec<RvvBackendCapability>,
) {
    for node in plan.nodes() {
        match node.kind() {
            VectorLoweringNodeKind::UnitStrideLoadI32 { .. } => {
                push_requirement(
                    requirements,
                    e32m1_capability(VectorOperation::UnitStrideLoad),
                );
            }
            VectorLoweringNodeKind::ScalarSplatI32 { .. } => {
                push_requirement(
                    requirements,
                    e32m1_capability(VectorOperation::BroadcastScalar),
                );
            }
            VectorLoweringNodeKind::BinaryI32 { op, .. } => {
                push_requirement(requirements, e32m1_capability(binary_operation(*op)));
            }
        }
    }
    for _ in plan.stores() {
        push_requirement(
            requirements,
            e32m1_capability(VectorOperation::UnitStrideStore),
        );
    }
}

fn push_vl_requirement(requirements: &mut Vec<RvvBackendCapability>, vl: RvvKernelVectorLength) {
    match vl {
        RvvKernelVectorLength::FixedLanes(lanes) if lanes <= 31 => {
            push_requirement(
                requirements,
                e32m1_capability(VectorOperation::ConfigureVectorLengthImmediate),
            );
        }
        RvvKernelVectorLength::FixedLanes(_) | RvvKernelVectorLength::ScalableFromReg(_) => {
            push_requirement(
                requirements,
                e32m1_capability(VectorOperation::ConfigureVectorLength),
            );
        }
    }
}

fn push_requirement(
    requirements: &mut Vec<RvvBackendCapability>,
    requirement: RvvBackendCapability,
) {
    if !requirements.contains(&requirement) {
        requirements.push(requirement);
    }
}

fn validate_rvv_backend_requirements(
    adapter: &Rvv10BackendAdapter<'_>,
    requirements: &[RvvBackendCapability],
) -> Result<(), CompileError> {
    for requirement in requirements {
        adapter
            .opcode(*requirement)
            .map_err(|error| CompileError::new(error.to_string()))?;
    }
    Ok(())
}

const fn e32m1_capability(operation: VectorOperation) -> RvvBackendCapability {
    RvvBackendCapability::new(operation, ElementWidth::Bits32, Lmul::One, false)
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
