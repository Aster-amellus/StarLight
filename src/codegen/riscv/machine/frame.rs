use std::collections::{BTreeMap, BTreeSet, VecDeque};

use super::target::{S0, SP, ZERO};
use super::{
    MachineBlock, MachineBlockId, MachineFrameObjectId, MachineFunction, MachineInst,
    MachineOpcode, MachineOperand, MachineReg, MachineRegAccess, MachineVRegId, PhysReg,
    PseudoOpcode, RegClass, RvExtension, RvOpcode, analyze_machine_liveness, is_callee_saved,
};
use crate::codegen::riscv::asm::align_to;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineFrameLayout {
    pub frame_size: i64,
    pub frame_offsets: BTreeMap<u32, i64>,
    pub saved_int_offsets: Vec<(PhysReg, i64)>,
    pub saved_float_offsets: Vec<(PhysReg, i64)>,
}

impl MachineFrameLayout {
    pub fn frame_offset(&self, frame: MachineFrameObjectId) -> Option<i64> {
        self.frame_offsets.get(&frame.raw()).copied()
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MachineFrameGuardSplitStats {
    pub blocks_cloned: usize,
    pub live_ranges_split: usize,
    pub(crate) frame_gate: Option<MachineBlockId>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MachineFramePlan {
    Entry,
    ShrinkWrapped {
        prologue_block: MachineBlockId,
        framed_blocks: BTreeSet<MachineBlockId>,
        direct_return_blocks: BTreeSet<MachineBlockId>,
    },
}

impl MachineFramePlan {
    pub fn prologue_block(&self) -> Option<MachineBlockId> {
        match self {
            Self::Entry => None,
            Self::ShrinkWrapped { prologue_block, .. } => Some(*prologue_block),
        }
    }

    pub fn return_is_unframed(&self, block: MachineBlockId) -> bool {
        match self {
            Self::Entry => false,
            Self::ShrinkWrapped {
                direct_return_blocks,
                ..
            } => direct_return_blocks.contains(&block),
        }
    }
}

const MAX_GUARD_BLOCKS: usize = 8;
const MAX_GUARD_INSTS: usize = 32;
const MAX_GUARD_SPLITS: usize = 4;
const MAX_SHRINK_WRAP_BLOCKS: usize = 256;

pub fn layout_machine_frame(
    function: &MachineFunction,
    saved_regs: &[PhysReg],
) -> MachineFrameLayout {
    let mut used = 16i64;
    let mut saved_int_offsets = Vec::new();
    let mut saved_float_offsets = Vec::new();
    for reg in saved_regs {
        used += 8;
        match reg.class() {
            RegClass::Int => saved_int_offsets.push((*reg, -used)),
            RegClass::Float => saved_float_offsets.push((*reg, -used)),
        }
    }

    let mut frame_offsets = BTreeMap::new();
    for (id, object) in function.frame_objects.iter() {
        used = align_to(used, object.align.max(1));
        used += align_to(object.bytes.max(1), object.align.max(1));
        frame_offsets.insert(id.raw(), -used);
    }

    let outgoing = align_to(function.max_outgoing_arg_bytes.max(0), 16);
    MachineFrameLayout {
        frame_size: align_to(used + outgoing, 16),
        frame_offsets,
        saved_int_offsets,
        saved_float_offsets,
    }
}

/// Isolates a small entry guard from the call-containing frame region.
///
/// Tail-recursion cleanup can make the steady path jump back through the same
/// guard blocks used at entry. Those shared blocks are cloned for the unframed
/// entry path before a one-shot boundary block is inserted. ABI captures live
/// across that boundary are then split so their unframed ranges do not inherit
/// the call-crossing allocation required by the framed body.
pub fn split_machine_frame_guard_live_ranges(
    function: &mut MachineFunction,
) -> MachineFrameGuardSplitStats {
    if function.blocks.len() > MAX_SHRINK_WRAP_BLOCKS {
        return MachineFrameGuardSplitStats::default();
    }

    let mut rewritten = function.clone();
    let Some(stats) = try_split_machine_frame_guard(&mut rewritten) else {
        return MachineFrameGuardSplitStats::default();
    };
    *function = rewritten;
    stats
}

fn try_split_machine_frame_guard(
    function: &mut MachineFunction,
) -> Option<MachineFrameGuardSplitStats> {
    let trace = std::env::var_os("STARLIGHT_MACHINE_FRAME_GUARD_TRACE").is_some();
    let cfg = MachineCfgFacts::new(function)?;
    let call_blocks = cfg
        .reachable
        .iter()
        .copied()
        .filter(|block| block_has_call(function, *block))
        .collect::<Vec<_>>();
    if call_blocks.is_empty() || call_blocks.len() > 16 {
        if trace {
            eprintln!(
                "machine-frame-guard-reject\tcall-count={}",
                call_blocks.len()
            );
        }
        return None;
    }

    // PERF: The deepest common call dominator may sit below an otherwise
    // profitable guard load. Try its dominator ancestors in depth order and
    // commit only the first fully proven candidate, so a non-cloneable deeper
    // prefix cannot hide a legal earlier frame boundary.
    for continuation in cfg
        .common_dominators_deepest_first(&call_blocks)
        .into_iter()
        .filter(|continuation| *continuation != function.entry)
    {
        let mut candidate = function.clone();
        if let Some(stats) =
            try_split_machine_frame_guard_at(&mut candidate, &call_blocks, continuation, trace)
        {
            *function = candidate;
            return Some(stats);
        }
    }
    if trace {
        eprintln!("machine-frame-guard-reject\tno-admissible-dominator");
    }
    None
}

fn try_split_machine_frame_guard_at(
    function: &mut MachineFunction,
    call_blocks: &[MachineBlockId],
    continuation: MachineBlockId,
    trace: bool,
) -> Option<MachineFrameGuardSplitStats> {
    let cfg = MachineCfgFacts::new(function)?;
    let prefix = cfg.reachable_without(continuation);
    let from_continuation = cfg.reachable_from(continuation);
    if from_continuation.contains(&function.entry)
        || prefix.len() > MAX_GUARD_BLOCKS
        || prefix
            .iter()
            .filter_map(|block| function.blocks.get(*block))
            .map(|block| block.insts.len())
            .sum::<usize>()
            > MAX_GUARD_INSTS
        || !prefix
            .iter()
            .all(|block| block_is_cloneable_guard(function, *block))
        || !prefix
            .iter()
            .any(|block| block_has_return(function, *block))
    {
        if trace {
            let non_cloneable = prefix
                .iter()
                .copied()
                .filter(|block| !block_is_cloneable_guard(function, *block))
                .map(|block| block.raw())
                .collect::<Vec<_>>();
            eprintln!(
                "machine-frame-guard-reject\tprefix-blocks={}\tprefix-insts={}\tcontinuation={}\treenters-entry={}\thas-return={}\tnon-cloneable={non_cloneable:?}",
                prefix.len(),
                prefix
                    .iter()
                    .filter_map(|block| function.blocks.get(*block))
                    .map(|block| block.insts.len())
                    .sum::<usize>(),
                continuation.raw(),
                usize::from(from_continuation.contains(&function.entry)),
                usize::from(
                    prefix
                        .iter()
                        .any(|block| block_has_return(function, *block))
                ),
            );
        }
        return None;
    }

    let shared_guard = prefix
        .intersection(&from_continuation)
        .copied()
        .filter(|block| *block != function.entry && *block != continuation)
        .collect::<BTreeSet<_>>();
    let clone_map = clone_unframed_guard_blocks(function, &prefix, &shared_guard)?;

    let cfg = MachineCfgFacts::new(function)?;
    let outside_predecessors = cfg
        .predecessors(continuation)
        .iter()
        .copied()
        .filter(|predecessor| !cfg.dominates(continuation, *predecessor))
        .collect::<Vec<_>>();
    if outside_predecessors.is_empty() || outside_predecessors.len() > 4 {
        if trace {
            eprintln!(
                "machine-frame-guard-reject\toutside-predecessors={}",
                outside_predecessors.len(),
            );
        }
        return None;
    }

    let boundary = function.append_block(Some("frame_gate".to_string()));
    function.append_inst(
        boundary,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Jal),
            vec![
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::block(continuation),
            ],
        ),
    );
    for predecessor in outside_predecessors {
        rewrite_block_target(function, predecessor, continuation, boundary)?;
    }

    let cfg = MachineCfgFacts::new(function)?;
    if !cfg.dominates(boundary, continuation)
        || call_blocks
            .iter()
            .any(|block| !cfg.dominates(boundary, *block))
    {
        if trace {
            eprintln!("machine-frame-guard-reject\tboundary-does-not-dominate");
        }
        return None;
    }
    let framed_blocks = cfg.dominated_by(boundary);
    if !frame_region_is_closed(&cfg, boundary, &framed_blocks)
        || !cfg
            .reachable
            .iter()
            .copied()
            .any(|block| !framed_blocks.contains(&block) && block_has_return(function, block))
    {
        if trace {
            eprintln!("machine-frame-guard-reject\tframe-region-not-closed");
        }
        return None;
    }

    let liveness = analyze_machine_liveness(function);
    let boundary_live_in = liveness.block_liveness.get(&boundary.raw())?;
    let has_sequential_self_calls =
        has_sequential_direct_self_calls(function, &cfg, &framed_blocks);
    let mut captures = Vec::new();
    for (captured, decl) in function.vregs.iter() {
        let Some(interval) = liveness.intervals.get(&captured.raw()) else {
            continue;
        };
        let used_in_frame = vreg_occurs_in_blocks(function, captured, &framed_blocks);
        let definition_blocks = vreg_definition_blocks(function, captured);
        let use_blocks = vreg_use_blocks(function, captured);
        let defined_before_frame = definition_blocks
            .iter()
            .any(|block| !framed_blocks.contains(block));
        let used_outside_frame = use_blocks
            .iter()
            .any(|block| !framed_blocks.contains(block));
        // PERF: Body-only ABI captures are the important case here: without a
        // split, RA may put the capture in sN before the guard because its uses
        // cross calls, forcing the base case to create a frame merely to save
        // that register. `boundary_live_in` excludes values redefined before
        // every framed use, while the closed frame region makes one boundary
        // definition sufficient for every rewritten occurrence. Restricting
        // this to call-crossing intervals avoids moves for short body values
        // that already remain eligible for caller-saved allocation.
        //
        // Two provably sequential direct self calls are bounded structural
        // evidence for branching recursion: one block either contains both
        // calls or dominates the other call block, so a path reaching the
        // second call must execute the first. This admits FFT while rejecting
        // mutually exclusive recursive branches, whose dynamic shape remains
        // unary. Unary recursion pays the new gate edge on every non-base level
        // for one unframed leaf, so keep the previous profitability domain
        // there unless separate evidence admits it.
        if decl.class == RegClass::Int
            && boundary_live_in.live_in.contains(&captured.raw())
            && defined_before_frame
            && used_in_frame
            && interval.crosses_call
            && (used_outside_frame || has_sequential_self_calls)
        {
            captures.push((captured, interval.crosses_call));
        }
    }
    captures.sort_by_key(|(vreg, _)| vreg.raw());
    captures.dedup_by_key(|(vreg, _)| vreg.raw());
    if captures.is_empty() || captures.len() > MAX_GUARD_SPLITS {
        if trace {
            eprintln!(
                "machine-frame-guard-reject\tcaptures={}\tids={:?}",
                captures.len(),
                captures
                    .iter()
                    .map(|(vreg, _)| vreg.raw())
                    .collect::<Vec<_>>(),
            );
        }
        return None;
    }

    let mut split_pairs = Vec::new();
    for (captured, crossed_call) in captures {
        let decl = function.vregs.get(captured)?.clone();
        if decl.class != RegClass::Int {
            return None;
        }
        let name = decl
            .name
            .as_deref()
            .map(|name| format!("{name}.framed"))
            .unwrap_or_else(|| format!("v{}.framed", captured.raw()));
        let framed = function.add_vreg(decl.class, decl.ty, Some(name));
        replace_vreg_in_blocks(function, captured, framed, &framed_blocks);
        split_pairs.push((captured, framed, crossed_call));
    }

    let boundary_block = function.blocks.get_mut(boundary)?;
    let mut boundary_insts = Vec::with_capacity(split_pairs.len() + boundary_block.insts.len());
    for (guard, framed, _) in &split_pairs {
        // PERF: An integer add-immediate with zero is deliberately not a
        // coalescable pseudo-copy. It keeps the ABI-affine guard interval in a
        // caller-saved register while the call-crossing interval can use sN.
        boundary_insts.push(MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addi),
            vec![
                MachineOperand::reg(MachineReg::virt(*framed)),
                MachineOperand::reg(MachineReg::virt(*guard)),
                MachineOperand::imm(0),
            ],
        ));
    }
    boundary_insts.append(&mut boundary_block.insts);
    boundary_block.insts = boundary_insts;

    let split_liveness = analyze_machine_liveness(function);
    if split_pairs.iter().any(|(guard, framed, crossed_call)| {
        split_liveness
            .intervals
            .get(&guard.raw())
            .is_none_or(|interval| interval.crosses_call)
            || split_liveness
                .intervals
                .get(&framed.raw())
                .is_none_or(|interval| *crossed_call && !interval.crosses_call)
    }) {
        if trace {
            eprintln!("machine-frame-guard-reject\tlive-range-proof");
        }
        return None;
    }

    Some(MachineFrameGuardSplitStats {
        blocks_cloned: clone_map.len(),
        live_ranges_split: split_pairs.len(),
        frame_gate: Some(boundary),
    })
}

/// Computes a post-allocation frame placement plan.
///
/// Every call, frame reference, stack/frame-pointer use, and callee-saved
/// physical register must be dominated by the selected frame gate. The region
/// must be closed so a framed path cannot reconverge with an unframed return.
pub fn plan_machine_frame(function: &MachineFunction) -> MachineFramePlan {
    if function.blocks.len() > MAX_SHRINK_WRAP_BLOCKS {
        return MachineFramePlan::Entry;
    }
    let Some(cfg) = MachineCfgFacts::new(function) else {
        return MachineFramePlan::Entry;
    };
    // Raw indirect transfers have no explicit Machine CFG successor. A framed
    // path could otherwise leave the function without running the epilogue.
    // Current lowering uses Return/Call pseudos, so keep shrink wrapping closed
    // until an indirect-exit representation carries explicit unwind semantics.
    if cfg
        .reachable
        .iter()
        .copied()
        .any(|block| block_has_indirect_exit(function, block))
    {
        return MachineFramePlan::Entry;
    }
    if function
        .blocks
        .ids()
        .any(|block| !cfg.reachable.contains(&block) && block_requires_frame(function, block))
    {
        return MachineFramePlan::Entry;
    }
    let required = cfg
        .reachable
        .iter()
        .copied()
        .filter(|block| block_requires_frame(function, *block))
        .collect::<Vec<_>>();
    let Some(prologue_block) = cfg.deepest_common_dominator(&required) else {
        return MachineFramePlan::Entry;
    };
    if prologue_block == function.entry {
        return MachineFramePlan::Entry;
    }

    let framed_blocks = cfg.dominated_by(prologue_block);
    if required.iter().any(|block| !framed_blocks.contains(block))
        || !frame_region_is_closed(&cfg, prologue_block, &framed_blocks)
        || cfg
            .reachable
            .iter()
            .copied()
            .any(|block| !framed_blocks.contains(&block) && block_requires_frame(function, block))
    {
        return MachineFramePlan::Entry;
    }

    let direct_return_blocks = cfg
        .reachable
        .iter()
        .copied()
        .filter(|block| !framed_blocks.contains(block) && block_has_return(function, *block))
        .collect::<BTreeSet<_>>();
    if direct_return_blocks.is_empty() {
        return MachineFramePlan::Entry;
    }

    MachineFramePlan::ShrinkWrapped {
        prologue_block,
        framed_blocks,
        direct_return_blocks,
    }
}

pub(crate) fn frame_plan_follows_guard_gate(
    function: &MachineFunction,
    frame_gate: MachineBlockId,
    plan: &MachineFramePlan,
) -> bool {
    let MachineFramePlan::ShrinkWrapped { prologue_block, .. } = plan else {
        return false;
    };
    MachineCfgFacts::new(function).is_some_and(|cfg| cfg.dominates(frame_gate, *prologue_block))
}

fn clone_unframed_guard_blocks(
    function: &mut MachineFunction,
    prefix: &BTreeSet<MachineBlockId>,
    shared_guard: &BTreeSet<MachineBlockId>,
) -> Option<BTreeMap<MachineBlockId, MachineBlockId>> {
    let mut clone_map = BTreeMap::new();
    for original in shared_guard {
        let mut cloned = function.blocks.get(*original)?.clone();
        cloned.label = cloned
            .label
            .as_deref()
            .map(|label| format!("{label}.unframed"));
        let clone = function.blocks.push(cloned);
        clone_map.insert(*original, clone);
    }

    for clone in clone_map.values().copied().collect::<Vec<_>>() {
        let block = function.blocks.get_mut(clone)?;
        rewrite_targets_with_map(block, &clone_map);
    }
    for predecessor in prefix.difference(shared_guard).copied() {
        let block = function.blocks.get_mut(predecessor)?;
        rewrite_targets_with_map(block, &clone_map);
    }
    Some(clone_map)
}

fn rewrite_targets_with_map(
    block: &mut MachineBlock,
    replacements: &BTreeMap<MachineBlockId, MachineBlockId>,
) {
    for inst in &mut block.insts {
        for operand in &mut inst.operands {
            let MachineOperand::Block(target) = operand else {
                continue;
            };
            if let Some(replacement) = replacements.get(target).copied() {
                *target = replacement;
            }
        }
    }
}

fn rewrite_block_target(
    function: &mut MachineFunction,
    block: MachineBlockId,
    old: MachineBlockId,
    new: MachineBlockId,
) -> Option<()> {
    let block = function.blocks.get_mut(block)?;
    let mut replaced = false;
    for inst in &mut block.insts {
        for operand in &mut inst.operands {
            if matches!(operand, MachineOperand::Block(target) if *target == old) {
                *operand = MachineOperand::block(new);
                replaced = true;
            }
        }
    }
    replaced.then_some(())
}

fn replace_vreg_in_blocks(
    function: &mut MachineFunction,
    old: MachineVRegId,
    new: MachineVRegId,
    blocks: &BTreeSet<MachineBlockId>,
) {
    for block in blocks {
        let Some(block) = function.blocks.get_mut(*block) else {
            continue;
        };
        for inst in &mut block.insts {
            for operand in &mut inst.operands {
                if matches!(operand, MachineOperand::Reg(MachineReg::Virt(vreg)) if *vreg == old) {
                    *operand = MachineOperand::reg(MachineReg::virt(new));
                }
            }
        }
    }
}

fn vreg_definition_blocks(
    function: &MachineFunction,
    vreg: MachineVRegId,
) -> BTreeSet<MachineBlockId> {
    function
        .blocks
        .iter()
        .filter_map(|(block_id, block)| {
            block
                .insts
                .iter()
                .flat_map(super::liveness::collect_inst_accesses)
                .any(|access| matches!(access, MachineRegAccess::Def(candidate) if candidate == vreg))
                .then_some(block_id)
        })
        .collect()
}

fn vreg_use_blocks(function: &MachineFunction, vreg: MachineVRegId) -> BTreeSet<MachineBlockId> {
    function
        .blocks
        .iter()
        .filter_map(|(block_id, block)| {
            block
                .insts
                .iter()
                .flat_map(super::liveness::collect_inst_accesses)
                .any(|access| matches!(access, MachineRegAccess::Use(candidate) if candidate == vreg))
                .then_some(block_id)
        })
        .collect()
}

fn has_sequential_direct_self_calls(
    function: &MachineFunction,
    cfg: &MachineCfgFacts,
    framed_blocks: &BTreeSet<MachineBlockId>,
) -> bool {
    let mut calls_by_block = BTreeMap::<MachineBlockId, usize>::new();
    for block in framed_blocks.iter().copied() {
        let Some(block_data) = function.blocks.get(block) else {
            continue;
        };
        let count = block_data
            .insts
            .iter()
            // Instructions after the first control transfer execute only on
            // its fallthrough edge. Count the unconditional block prefix so
            // domination also proves that the call itself was executed.
            .take_while(|inst| !inst.is_branch())
            .filter(|inst| {
                inst.opcode == MachineOpcode::Pseudo(PseudoOpcode::Call)
                    && inst.operands.iter().any(
                        |operand| matches!(operand, MachineOperand::Symbol(symbol) if *symbol == function.symbol),
                    )
            })
            .count();
        if count >= 2 {
            return true;
        }
        if count == 1 {
            calls_by_block.insert(block, count);
        }
    }

    let call_blocks = calls_by_block.keys().copied().collect::<Vec<_>>();
    call_blocks.iter().copied().any(|first| {
        call_blocks
            .iter()
            .copied()
            .any(|second| first != second && cfg.dominates(first, second))
    })
}

fn vreg_occurs_in_blocks(
    function: &MachineFunction,
    vreg: MachineVRegId,
    blocks: &BTreeSet<MachineBlockId>,
) -> bool {
    blocks
        .iter()
        .copied()
        .any(|block| vreg_occurs_in_block(function, vreg, block))
}

fn vreg_occurs_in_block(
    function: &MachineFunction,
    vreg: MachineVRegId,
    block: MachineBlockId,
) -> bool {
    function.blocks.get(block).is_some_and(|block| {
        block.insts.iter().any(|inst| {
            inst.operands.iter().any(|operand| {
                matches!(operand, MachineOperand::Reg(MachineReg::Virt(candidate)) if *candidate == vreg)
            })
        })
    })
}

fn block_is_cloneable_guard(function: &MachineFunction, block: MachineBlockId) -> bool {
    function
        .blocks
        .get(block)
        .is_some_and(|block| block.insts.iter().all(guard_inst_is_cloneable))
}

fn guard_inst_is_cloneable(inst: &MachineInst) -> bool {
    if inst.is_call()
        || inst.may_load()
        || inst.may_store()
        || !inst.implicit_uses.is_empty()
        || !inst.implicit_defs.is_empty()
        || inst.operands.iter().any(|operand| match operand {
            MachineOperand::FrameIndex(_) => true,
            MachineOperand::Reg(MachineReg::Phys(reg)) => {
                *reg == SP || *reg == S0 || is_callee_saved(*reg)
            }
            MachineOperand::Reg(MachineReg::Virt(_))
            | MachineOperand::Imm(_)
            | MachineOperand::Block(_)
            | MachineOperand::Symbol(_)
            | MachineOperand::Label(_) => false,
        })
    {
        return false;
    }

    // AUIPC is otherwise a pure RV64I instruction, but cloning it at a new PC
    // changes the computed address. Keep all PC-relative producers out of the
    // guard clone whitelist.
    match inst.opcode {
        MachineOpcode::Pseudo(
            PseudoOpcode::Copy
            | PseudoOpcode::LoadImm
            | PseudoOpcode::Return
            | PseudoOpcode::ParallelCopy,
        ) => true,
        MachineOpcode::Rv(opcode)
            if opcode.extension() == RvExtension::I
                && !matches!(
                    opcode,
                    RvOpcode::Ecall
                        | RvOpcode::Ebreak
                        | RvOpcode::Fence
                        | RvOpcode::FenceI
                        | RvOpcode::Auipc
                        | RvOpcode::Jalr
                ) =>
        {
            !matches!(opcode, RvOpcode::Jal)
                || matches!(
                    inst.operands.first(),
                    Some(MachineOperand::Reg(MachineReg::Phys(reg))) if *reg == ZERO
                )
        }
        MachineOpcode::Rv(_) | MachineOpcode::Pseudo(_) => false,
    }
}

fn block_has_call(function: &MachineFunction, block: MachineBlockId) -> bool {
    function
        .blocks
        .get(block)
        .is_some_and(|block| block.insts.iter().any(MachineInst::is_call))
}

fn block_has_return(function: &MachineFunction, block: MachineBlockId) -> bool {
    function.blocks.get(block).is_some_and(|block| {
        block
            .insts
            .iter()
            .any(|inst| inst.opcode == MachineOpcode::Pseudo(PseudoOpcode::Return))
    })
}

fn block_has_indirect_exit(function: &MachineFunction, block: MachineBlockId) -> bool {
    function.blocks.get(block).is_some_and(|block| {
        block
            .insts
            .iter()
            .any(|inst| inst.opcode == MachineOpcode::Rv(RvOpcode::Jalr))
    })
}

fn block_requires_frame(function: &MachineFunction, block: MachineBlockId) -> bool {
    function.blocks.get(block).is_none_or(|block| {
        block.insts.iter().any(|inst| {
            inst.is_call()
                || inst.operands.iter().any(machine_operand_requires_frame)
                || inst
                    .implicit_uses
                    .iter()
                    .chain(&inst.implicit_defs)
                    .any(|reg| *reg == SP || *reg == S0 || is_callee_saved(*reg))
        })
    })
}

fn machine_operand_requires_frame(operand: &MachineOperand) -> bool {
    match operand {
        MachineOperand::FrameIndex(_) | MachineOperand::Reg(MachineReg::Virt(_)) => true,
        MachineOperand::Reg(MachineReg::Phys(reg)) => {
            *reg == SP || *reg == S0 || is_callee_saved(*reg)
        }
        MachineOperand::Imm(_)
        | MachineOperand::Block(_)
        | MachineOperand::Symbol(_)
        | MachineOperand::Label(_) => false,
    }
}

fn frame_region_is_closed(
    cfg: &MachineCfgFacts,
    prologue_block: MachineBlockId,
    framed_blocks: &BTreeSet<MachineBlockId>,
) -> bool {
    !cfg.predecessors(prologue_block)
        .iter()
        .any(|predecessor| framed_blocks.contains(predecessor))
        && framed_blocks.iter().copied().all(|block| {
            cfg.successors(block)
                .iter()
                .all(|successor| framed_blocks.contains(successor))
        })
}

#[derive(Debug, Clone)]
pub(super) struct MachineCfgFacts {
    entry: MachineBlockId,
    reachable: BTreeSet<MachineBlockId>,
    successors: BTreeMap<MachineBlockId, Vec<MachineBlockId>>,
    predecessors: BTreeMap<MachineBlockId, Vec<MachineBlockId>>,
    dominators: BTreeMap<MachineBlockId, BTreeSet<MachineBlockId>>,
}

impl MachineCfgFacts {
    pub(super) fn new(function: &MachineFunction) -> Option<Self> {
        // `block_successors` intentionally models only a contiguous trailing
        // terminator bundle, while sparse SwitchInt lowering can interleave
        // earlier branches with constant materialization. Liveness and RA use
        // that same bounded CFG, so consuming the extra edges only here would
        // make their live-range proofs disagree. Conservatively reject such a
        // function until all Machine CFG consumers share the complete model.
        if !machine_cfg_matches_explicit_successors(function) {
            return None;
        }
        let mut reachable = BTreeSet::new();
        let mut successors = BTreeMap::new();
        let mut worklist = VecDeque::from([function.entry]);
        while let Some(block) = worklist.pop_front() {
            if !reachable.insert(block) {
                continue;
            }
            let block_data = function.blocks.get(block)?;
            let block_successors = function.block_successors(block_data);
            for successor in &block_successors {
                if function.blocks.get(*successor).is_none() {
                    return None;
                }
                if !reachable.contains(successor) {
                    worklist.push_back(*successor);
                }
            }
            successors.insert(block, block_successors);
        }

        let mut predecessors = reachable
            .iter()
            .copied()
            .map(|block| (block, Vec::new()))
            .collect::<BTreeMap<_, _>>();
        for (block, block_successors) in &successors {
            for successor in block_successors {
                if let Some(entries) = predecessors.get_mut(successor) {
                    if !entries.contains(block) {
                        entries.push(*block);
                    }
                }
            }
        }
        for entries in predecessors.values_mut() {
            entries.sort_by_key(|block| block.raw());
        }

        let mut dominators = reachable
            .iter()
            .copied()
            .map(|block| {
                let initial = if block == function.entry {
                    BTreeSet::from([function.entry])
                } else {
                    reachable.clone()
                };
                (block, initial)
            })
            .collect::<BTreeMap<_, _>>();
        loop {
            let mut changed = false;
            for block in reachable
                .iter()
                .copied()
                .filter(|block| *block != function.entry)
            {
                let block_predecessors = predecessors.get(&block)?;
                let mut next = if let Some(first) = block_predecessors.first() {
                    dominators.get(first)?.clone()
                } else {
                    BTreeSet::new()
                };
                for predecessor in block_predecessors.iter().skip(1) {
                    let predecessor_dominators = dominators.get(predecessor)?;
                    next.retain(|candidate| predecessor_dominators.contains(candidate));
                }
                next.insert(block);
                if dominators.get(&block) != Some(&next) {
                    dominators.insert(block, next);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        Some(Self {
            entry: function.entry,
            reachable,
            successors,
            predecessors,
            dominators,
        })
    }

    pub(super) fn successors(&self, block: MachineBlockId) -> &[MachineBlockId] {
        self.successors.get(&block).map_or(&[], Vec::as_slice)
    }

    pub(super) fn predecessors(&self, block: MachineBlockId) -> &[MachineBlockId] {
        self.predecessors.get(&block).map_or(&[], Vec::as_slice)
    }

    pub(super) fn dominates(&self, dominator: MachineBlockId, block: MachineBlockId) -> bool {
        self.dominators
            .get(&block)
            .is_some_and(|dominators| dominators.contains(&dominator))
    }

    /// Reachable blocks in deterministic identifier order.
    ///
    /// Machine transforms share this set with the successor and dominator
    /// facts above so they cannot accidentally reason about unreachable CFG.
    pub(super) fn reachable_blocks(&self) -> impl Iterator<Item = MachineBlockId> + '_ {
        self.reachable.iter().copied()
    }

    fn deepest_common_dominator(&self, blocks: &[MachineBlockId]) -> Option<MachineBlockId> {
        self.common_dominators_deepest_first(blocks)
            .into_iter()
            .next()
    }

    fn common_dominators_deepest_first(&self, blocks: &[MachineBlockId]) -> Vec<MachineBlockId> {
        let Some(first) = blocks.first().copied() else {
            return Vec::new();
        };
        let Some(mut common) = self.dominators.get(&first).cloned() else {
            return Vec::new();
        };
        for block in blocks.iter().copied().skip(1) {
            let Some(dominators) = self.dominators.get(&block) else {
                return Vec::new();
            };
            common.retain(|candidate| dominators.contains(candidate));
        }
        let mut common = common.into_iter().collect::<Vec<_>>();
        common.sort_by_key(|candidate| {
            (
                std::cmp::Reverse(self.dominators.get(candidate).map_or(0, BTreeSet::len)),
                candidate.raw(),
            )
        });
        common
    }

    fn reachable_without(&self, stop: MachineBlockId) -> BTreeSet<MachineBlockId> {
        let mut reached = BTreeSet::new();
        let mut worklist = VecDeque::from([self.entry]);
        while let Some(block) = worklist.pop_front() {
            if block == stop || !reached.insert(block) {
                continue;
            }
            for successor in self.successors(block) {
                if *successor != stop {
                    worklist.push_back(*successor);
                }
            }
        }
        reached
    }

    fn reachable_from(&self, start: MachineBlockId) -> BTreeSet<MachineBlockId> {
        let mut reached = BTreeSet::new();
        let mut worklist = VecDeque::from([start]);
        while let Some(block) = worklist.pop_front() {
            if !reached.insert(block) {
                continue;
            }
            for successor in self.successors(block) {
                worklist.push_back(*successor);
            }
        }
        reached
    }

    fn dominated_by(&self, dominator: MachineBlockId) -> BTreeSet<MachineBlockId> {
        self.reachable
            .iter()
            .copied()
            .filter(|block| self.dominates(dominator, *block))
            .collect()
    }
}

/// Whether every explicit Machine branch edge is represented by the bounded
/// successor model used by liveness and register allocation.
pub(super) fn machine_cfg_matches_explicit_successors(function: &MachineFunction) -> bool {
    function.blocks.get(function.entry).is_some()
        && function.blocks.iter().all(|(_, block)| {
            let explicit = explicit_block_successors(block);
            explicit
                .iter()
                .all(|target| function.blocks.get(*target).is_some())
                && same_block_successors(explicit, function.block_successors(block))
        })
}

fn explicit_block_successors(block: &MachineBlock) -> Vec<MachineBlockId> {
    let mut successors = Vec::new();
    for inst in &block.insts {
        let has_block_targets = match inst.opcode {
            MachineOpcode::Rv(opcode) => opcode.is_branch(),
            MachineOpcode::Pseudo(PseudoOpcode::JumpTable) => true,
            MachineOpcode::Pseudo(_) => false,
        };
        if !has_block_targets {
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

fn same_block_successors(mut lhs: Vec<MachineBlockId>, mut rhs: Vec<MachineBlockId>) -> bool {
    lhs.sort_unstable();
    rhs.sort_unstable();
    lhs == rhs
}
