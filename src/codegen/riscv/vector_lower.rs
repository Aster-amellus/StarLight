use std::collections::{BTreeMap, BTreeSet};

use crate::CompileOptions;
use crate::codegen::target::{ExecutableSpec, TargetProfile};
use crate::codegen::vector::{ElementWidth, Lmul, OpcodeEncoding, VectorOperation};
use crate::error::CompileError;
use crate::hir::ConstValue;
use crate::lir::{
    LirBlockId, LirFunction, LirOperand, LirPlace, LirProgram, LirRvalue, LirStatement, VRegId,
};
use crate::mir::analysis::{
    VectorBinaryOp, VectorLoweringNodeId, VectorLoweringNodeKind, VectorLoweringPlan,
    VirFunctionPlan, admitted_vir_cost, estimate_vir_cost, legalize_vir_plan,
};
use crate::mir::{BasicBlockId, LocalId, MirBinaryOp, MirType, Operand, Place};

use super::emit_program;
use super::emit_program_with_lowerer;
use super::machine::lower_lir_function_to_machine_with_maps;
use super::machine::target::ZERO;
use super::machine::{
    MachineBlockId, MachineFunction, MachineInst, MachineOpcode, MachineOperand, MachineReg,
    MachineVRegId, PseudoOpcode, RegClass, RvOpcode,
};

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RvvKernelVectorLength {
    FixedLanes(u8),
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
    InvalidFixedLanes { lanes: u8 },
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
    require_vector: bool,
) -> Result<VectorEmitResult, CompileError> {
    let mut stats = VectorEmitStats {
        candidates: plans.len(),
        lowered: 0,
        rejected: 0,
    };

    if plans.is_empty() {
        if require_vector {
            return Err(CompileError::new(
                "vector lowering required but no vector lowering plans were provided",
            ));
        }
        return Ok(VectorEmitResult {
            asm: emit_program(program, options)?,
            stats,
        });
    }

    validate_rvv10_target(target)?;
    validate_vir_plans(target, plans)?;
    validate_plan_capabilities(target, plans)?;

    let mut rejection = None;
    let mut patched_functions = BTreeMap::new();
    for function in &program.functions {
        let function_plans = plans
            .iter()
            .filter(|plan| plan.function() == function.symbol)
            .collect::<Vec<_>>();
        if function_plans.is_empty() {
            continue;
        }
        let mut output = lower_lir_function_to_machine_with_maps(&program.symbols, function)?;
        let mut function_lowered = 0;
        for plan in function_plans {
            let mut candidate = output.clone();
            match patch_machine_function_with_plan(function, &mut candidate, target, plan) {
                Ok(()) => {
                    output = candidate;
                    stats.lowered += 1;
                    function_lowered += 1;
                }
                Err(error) => {
                    stats.rejected += 1;
                    if rejection.is_none() {
                        rejection = Some(error.to_string());
                    }
                }
            }
        }
        if function_lowered != 0 {
            patched_functions.insert(function.symbol.raw(), output.function);
        }
    }

    if require_vector && stats.lowered == 0 {
        return Err(CompileError::new(format!(
            "vector lowering required but no candidates were emitted: {}",
            rejection.unwrap_or_else(|| "all candidates rejected".to_string())
        )));
    }

    if stats.lowered == 0 {
        return Ok(VectorEmitResult {
            asm: emit_program(program, options)?,
            stats,
        });
    }

    Ok(VectorEmitResult {
        asm: emit_program_with_lowerer(program, options, |program, function| {
            if let Some(machine) = patched_functions.remove(&function.symbol.raw()) {
                Ok(machine)
            } else {
                lower_lir_function_to_machine_with_maps(&program.symbols, function)
                    .map(|output| output.function)
            }
        })?,
        stats,
    })
}

fn validate_vir_plans(
    target: &ExecutableSpec,
    plans: &[VectorLoweringPlan],
) -> Result<(), CompileError> {
    for plan in plans {
        let vir = VirFunctionPlan::from_loop_lowering_plan(plan);
        let executable = legalize_vir_plan(target, &vir).map_err(|reason| {
            CompileError::new(format!(
                "vector VIR legalization rejected function #{} loop {}: {reason:?}",
                plan.function().raw(),
                plan.loop_id()
            ))
        })?;
        let cost = estimate_vir_cost(&executable);
        if !admitted_vir_cost(cost) {
            return Err(CompileError::new(format!(
                "vector VIR cost rejected function #{} loop {}: {cost:?}",
                plan.function().raw(),
                plan.loop_id()
            )));
        }
    }
    Ok(())
}

fn patch_machine_function_with_plan(
    function: &LirFunction,
    output: &mut super::machine::MachineLoweringOutput,
    target: &ExecutableSpec,
    plan: &VectorLoweringPlan,
) -> Result<(), CompileError> {
    validate_patch_target(target)?;
    let binding = bind_plan_to_lir_machine(function, output, plan)?;
    let vector_block = output
        .function
        .append_block(Some(format!("rvv_loop{}_body", plan.loop_id())));
    redirect_header_body_edge(
        &mut output.function,
        binding.machine_header,
        binding.machine_body,
        vector_block,
    )?;
    emit_vector_loop_body(&mut output.function, vector_block, binding, plan)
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
        Operand::Const(ConstValue::F32(_)) | Operand::Move(_) => Err(CompileError::new(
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
        Operand::Const(ConstValue::F32(_)) | Operand::Move(_) => Err(CompileError::new(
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
    validate_rvv10_kernel_target(target, vl)?;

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

    for (operation, width, mnemonic) in REQUIRED_RVV_MNEMONICS {
        require_mnemonic(target, *operation, *width, mnemonic)?;
    }
    Ok(())
}

fn validate_rvv10_kernel_target(
    target: &ExecutableSpec,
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
    for (operation, width, _) in REQUIRED_RVV_MNEMONICS {
        if target.opcode_for(*operation, *width, false).is_none() {
            return Err(RvvKernelLoweringError::MissingCapability(*operation));
        }
    }
    for operation in [
        VectorOperation::IntegerAdd,
        VectorOperation::IntegerSubtract,
        VectorOperation::IntegerMultiply,
        VectorOperation::BitwiseAnd,
        VectorOperation::BitwiseOr,
        VectorOperation::BitwiseXor,
    ] {
        if target
            .opcode_for(operation, Some(ElementWidth::Bits32), false)
            .is_none()
        {
            return Err(RvvKernelLoweringError::MissingCapability(operation));
        }
    }
    Ok(())
}

fn fixed_i32_lanes(target: &ExecutableSpec) -> Option<u8> {
    let bits = target.vector_length().minimum_vector_bits()?;
    u8::try_from(bits / 32).ok()
}

fn emit_vset(function: &mut MachineFunction, block: MachineBlockId, vl: RvvKernelVectorLength) {
    let (opcode, operands) = match vl {
        RvvKernelVectorLength::FixedLanes(lanes) => (
            RvOpcode::Vsetivli,
            vec![
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::imm(i64::from(lanes)),
                MachineOperand::imm(32),
                MachineOperand::imm(1),
                MachineOperand::imm(1),
                MachineOperand::imm(1),
            ],
        ),
        RvvKernelVectorLength::ScalableFromReg(reg) => (
            RvOpcode::Vsetvli,
            vec![
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::reg(reg),
                MachineOperand::imm(32),
                MachineOperand::imm(1),
                MachineOperand::imm(1),
                MachineOperand::imm(1),
            ],
        ),
    };
    function.append_inst(block, MachineInst::new(MachineOpcode::Rv(opcode), operands));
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
        Operand::Const(ConstValue::F32(_)) | Operand::Move(_) => {
            Err(RvvKernelLoweringError::UnsupportedScalarOperand)
        }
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

fn validate_plan_capabilities(
    target: &ExecutableSpec,
    plans: &[VectorLoweringPlan],
) -> Result<(), CompileError> {
    for plan in plans {
        require_mnemonic(
            target,
            VectorOperation::ConfigureVectorLength,
            None,
            "vsetvli",
        )?;
        require_mnemonic(
            target,
            VectorOperation::UnitStrideStore,
            Some(ElementWidth::Bits32),
            "vse32.v",
        )?;
        for node in plan.nodes() {
            match node.kind() {
                VectorLoweringNodeKind::UnitStrideLoadI32 { .. } => {
                    require_mnemonic(
                        target,
                        VectorOperation::UnitStrideLoad,
                        Some(ElementWidth::Bits32),
                        "vle32.v",
                    )?;
                }
                VectorLoweringNodeKind::ScalarSplatI32 { .. } => {
                    require_mnemonic(
                        target,
                        VectorOperation::BroadcastScalar,
                        Some(ElementWidth::Bits32),
                        "vmv.v.x",
                    )?;
                }
                VectorLoweringNodeKind::BinaryI32 { op, .. } => {
                    require_mnemonic(
                        target,
                        binary_operation(*op),
                        Some(ElementWidth::Bits32),
                        binary_mnemonic(*op),
                    )?;
                }
            }
        }
    }
    Ok(())
}

fn require_mnemonic(
    target: &ExecutableSpec,
    operation: VectorOperation,
    width: Option<ElementWidth>,
    expected: &str,
) -> Result<(), CompileError> {
    let Some(opcode) = target.opcode_for(operation, width, false) else {
        return Err(CompileError::new(format!(
            "target lacks required vector operation {operation:?}"
        )));
    };
    let OpcodeEncoding::Mnemonic(encoding) = &opcode.encoding else {
        return Err(CompileError::new(format!(
            "target operation {operation:?} is not a mnemonic encoding"
        )));
    };
    if encoding.mnemonic != expected {
        return Err(CompileError::new(format!(
            "target operation {operation:?} maps to '{}', expected '{expected}'",
            encoding.mnemonic
        )));
    }
    Ok(())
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

fn binary_mnemonic(op: VectorBinaryOp) -> &'static str {
    match op {
        VectorBinaryOp::Add => "vadd.vv",
        VectorBinaryOp::Sub => "vsub.vv",
        VectorBinaryOp::Mul => "vmul.vv",
        VectorBinaryOp::BitAnd => "vand.vv",
        VectorBinaryOp::BitOr => "vor.vv",
        VectorBinaryOp::BitXor => "vxor.vv",
    }
}

const REQUIRED_RVV_MNEMONICS: &[(VectorOperation, Option<ElementWidth>, &str)] = &[
    (VectorOperation::ConfigureVectorLength, None, "vsetvli"),
    (
        VectorOperation::ConfigureVectorLengthImmediate,
        None,
        "vsetivli",
    ),
    (
        VectorOperation::BroadcastScalar,
        Some(ElementWidth::Bits32),
        "vmv.v.x",
    ),
    (
        VectorOperation::UnitStrideLoad,
        Some(ElementWidth::Bits32),
        "vle32.v",
    ),
    (
        VectorOperation::UnitStrideStore,
        Some(ElementWidth::Bits32),
        "vse32.v",
    ),
];
