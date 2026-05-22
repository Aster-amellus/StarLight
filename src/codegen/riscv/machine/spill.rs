use std::collections::{BTreeMap, BTreeSet};

use super::{
    MachineBlockId, MachineFrameObjectId, MachineFunction, MachineInst, MachineLiveInterval,
    MachineLiveIntervals, MachineOpcode, MachineOperand, MachineReg, MachineVRegId, PseudoOpcode,
    RegClass, RvOpcode, SlotIndex, analyze_machine_liveness,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineSpillRewriteResult {
    pub frame_slots: BTreeMap<u32, MachineFrameObjectId>,
    pub new_vregs: Vec<MachineVRegId>,
    pub loads_inserted: usize,
    pub stores_inserted: usize,
    pub rematerialized_inserted: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineLiveRangeSplitResult {
    pub frame_slots: BTreeMap<u32, MachineFrameObjectId>,
    pub new_vregs: Vec<MachineVRegId>,
    pub candidates_seen: usize,
    pub plans_built: usize,
    pub rejected_missing_interval: usize,
    pub rejected_not_call_crossing: usize,
    pub rejected_multi_def: usize,
    pub rejected_call_count: usize,
    pub rejected_def_not_before_call: usize,
    pub rejected_cfg_shape: usize,
    pub rejected_use_shape: usize,
    pub rejected_no_post_call_use: usize,
    pub splits_inserted: usize,
    pub loads_inserted: usize,
    pub stores_inserted: usize,
}

pub fn split_machine_live_ranges_around_calls(
    function: &mut MachineFunction,
    candidates: &[MachineVRegId],
) -> MachineLiveRangeSplitResult {
    let mut result = MachineLiveRangeSplitResult {
        frame_slots: BTreeMap::new(),
        new_vregs: Vec::new(),
        candidates_seen: 0,
        plans_built: 0,
        rejected_missing_interval: 0,
        rejected_not_call_crossing: 0,
        rejected_multi_def: 0,
        rejected_call_count: 0,
        rejected_def_not_before_call: 0,
        rejected_cfg_shape: 0,
        rejected_use_shape: 0,
        rejected_no_post_call_use: 0,
        splits_inserted: 0,
        loads_inserted: 0,
        stores_inserted: 0,
    };
    let candidates = candidates
        .iter()
        .map(|vreg| vreg.raw())
        .collect::<BTreeSet<_>>();
    for raw in candidates {
        result.candidates_seen += 1;
        let liveness = analyze_machine_liveness(function);
        let Some(interval) = liveness.intervals.get(&raw) else {
            result.rejected_missing_interval += 1;
            continue;
        };
        match plan_call_boundary_split(function, &liveness, interval) {
            Ok(plan) => {
                result.plans_built += 1;
                apply_call_boundary_split(function, plan, &mut result);
            }
            Err(reason) => result.record_reject(reason),
        }
    }
    result
}

impl MachineLiveRangeSplitResult {
    fn record_reject(&mut self, reason: CallBoundarySplitRejectReason) {
        match reason {
            CallBoundarySplitRejectReason::NotCallCrossing => {
                self.rejected_not_call_crossing += 1;
            }
            CallBoundarySplitRejectReason::MultiDef => {
                self.rejected_multi_def += 1;
            }
            CallBoundarySplitRejectReason::CallCount => {
                self.rejected_call_count += 1;
            }
            CallBoundarySplitRejectReason::DefNotBeforeCall => {
                self.rejected_def_not_before_call += 1;
            }
            CallBoundarySplitRejectReason::CfgShape => {
                self.rejected_cfg_shape += 1;
            }
            CallBoundarySplitRejectReason::UseShape => {
                self.rejected_use_shape += 1;
            }
            CallBoundarySplitRejectReason::NoPostCallUse => {
                self.rejected_no_post_call_use += 1;
            }
        }
    }
}

pub fn rewrite_machine_spills(
    function: &mut MachineFunction,
    spilled: &[MachineVRegId],
) -> MachineSpillRewriteResult {
    let spilled_set = spilled
        .iter()
        .map(|vreg| vreg.raw())
        .collect::<BTreeSet<_>>();
    let rematerialized = collect_rematerialized_values(function, &spilled_set);
    let mut frame_slots = BTreeMap::new();
    for raw in &spilled_set {
        if rematerialized.contains_key(raw) {
            continue;
        }
        let Some(decl) = function.vregs.get(MachineVRegId::from_raw(*raw)) else {
            continue;
        };
        let slot = function.add_frame_object(
            spill_bytes(decl.ty),
            spill_align(decl.ty),
            Some(format!("spill_v{raw}")),
        );
        frame_slots.insert(*raw, slot);
    }

    let mut rewriter = SpillRewriter {
        spilled: spilled_set,
        frame_slots: frame_slots.clone(),
        rematerialized,
        new_vregs: Vec::new(),
        loads_inserted: 0,
        stores_inserted: 0,
        rematerialized_inserted: 0,
    };
    let block_ids = function.blocks.ids().collect::<Vec<_>>();
    for block_id in block_ids {
        let Some(block) = function.blocks.get(block_id) else {
            continue;
        };
        let old_insts = block.insts.clone();
        let mut new_insts = Vec::new();
        for inst in old_insts {
            rewriter.rewrite_inst(function, inst, &mut new_insts);
        }
        if let Some(block) = function.blocks.get_mut(block_id) {
            block.insts = new_insts;
        }
    }

    MachineSpillRewriteResult {
        frame_slots,
        new_vregs: rewriter.new_vregs,
        loads_inserted: rewriter.loads_inserted,
        stores_inserted: rewriter.stores_inserted,
        rematerialized_inserted: rewriter.rematerialized_inserted,
    }
}

fn collect_rematerialized_values(
    function: &MachineFunction,
    spilled: &BTreeSet<u32>,
) -> BTreeMap<u32, RematerializedTemplate> {
    let summaries = collect_vreg_summaries(function);
    spilled
        .iter()
        .filter_map(|raw| {
            let source = MachineVRegId::from_raw(*raw);
            let summary = summaries.get(raw)?;
            let candidate = RematerializedCandidate {
                def_count: summary.def_count,
                use_count: summary.use_count,
                template: rematerialized_template(summary.def_inst.as_ref()?, source).or_else(
                    || {
                        rematerialized_expression_template(
                            function,
                            summary.def_inst.as_ref()?,
                            source,
                            &summaries,
                            spilled,
                        )
                    },
                ),
            };
            if candidate.is_profitable() {
                candidate.template.map(|template| (*raw, template))
            } else {
                None
            }
        })
        .collect()
}

fn collect_vreg_summaries(function: &MachineFunction) -> BTreeMap<u32, VRegSummary> {
    let mut summaries = BTreeMap::<u32, VRegSummary>::new();
    for (_, block) in function.blocks.iter() {
        for inst in &block.insts {
            for (index, role) in operand_roles(inst).into_iter().enumerate() {
                let Some(MachineOperand::Reg(MachineReg::Virt(vreg))) = inst.operands.get(index)
                else {
                    continue;
                };
                let summary = summaries.entry(vreg.raw()).or_default();
                match role {
                    OperandRole::Use => summary.use_count += 1,
                    OperandRole::Def => summary.record_def(inst),
                }
            }
        }
    }
    summaries
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct VRegSummary {
    def_count: usize,
    use_count: usize,
    def_inst: Option<MachineInst>,
}

impl VRegSummary {
    fn record_def(&mut self, inst: &MachineInst) {
        self.def_count += 1;
        self.def_inst = match self.def_inst.take() {
            None if self.def_count == 1 => Some(inst.clone()),
            _ => None,
        };
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RematerializedTemplate {
    insts: Vec<MachineInst>,
    removed_defs: Vec<MachineInst>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct RematerializedCandidate {
    def_count: usize,
    use_count: usize,
    template: Option<RematerializedTemplate>,
}

impl RematerializedCandidate {
    fn is_profitable(&self) -> bool {
        let Some(template) = &self.template else {
            return false;
        };
        if self.def_count != 1 || self.use_count == 0 {
            return false;
        }
        let Some(inst) = template.insts.last() else {
            return false;
        };
        match inst.opcode {
            MachineOpcode::Pseudo(PseudoOpcode::LoadImm) => true,
            MachineOpcode::Pseudo(PseudoOpcode::LoadAddress | PseudoOpcode::FrameAddress) => {
                self.use_count == 1
            }
            MachineOpcode::Rv(_) => self.use_count == 1,
            MachineOpcode::Pseudo(_) => false,
        }
    }
}

fn rematerialized_template(
    inst: &MachineInst,
    source: MachineVRegId,
) -> Option<RematerializedTemplate> {
    if !inst.implicit_uses.is_empty() || !inst.implicit_defs.is_empty() {
        return None;
    }
    match inst.opcode {
        MachineOpcode::Pseudo(PseudoOpcode::LoadImm) => match inst.operands.as_slice() {
            [
                MachineOperand::Reg(MachineReg::Virt(dst)),
                MachineOperand::Imm(_),
            ] if *dst == source => Some(RematerializedTemplate {
                insts: vec![inst.clone()],
                removed_defs: vec![inst.clone()],
            }),
            _ => None,
        },
        MachineOpcode::Pseudo(PseudoOpcode::LoadAddress | PseudoOpcode::FrameAddress) => {
            match inst.operands.as_slice() {
                [
                    MachineOperand::Reg(MachineReg::Virt(dst)),
                    MachineOperand::Symbol(_) | MachineOperand::FrameIndex(_),
                ] if *dst == source => Some(RematerializedTemplate {
                    insts: vec![inst.clone()],
                    removed_defs: vec![inst.clone()],
                }),
                _ => None,
            }
        }
        MachineOpcode::Pseudo(_) | MachineOpcode::Rv(_) => None,
    }
}

fn rematerialized_expression_template(
    function: &MachineFunction,
    inst: &MachineInst,
    source: MachineVRegId,
    summaries: &BTreeMap<u32, VRegSummary>,
    spilled: &BTreeSet<u32>,
) -> Option<RematerializedTemplate> {
    let MachineOpcode::Rv(opcode) = inst.opcode else {
        return None;
    };
    if opcode.may_load()
        || opcode.may_store()
        || opcode.is_branch()
        || !inst.implicit_uses.is_empty()
        || !inst.implicit_defs.is_empty()
    {
        return None;
    }
    if !is_rematerializable_predicate_opcode(opcode)
        || function
            .vregs
            .get(source)
            .is_none_or(|decl| decl.class != RegClass::Int)
    {
        return None;
    }
    let mut source_defs = 0usize;
    let mut included_load_imm = false;
    let mut insts = Vec::new();
    let mut removed_defs = Vec::new();
    for (index, role) in operand_roles(inst).into_iter().enumerate() {
        let Some(MachineOperand::Reg(MachineReg::Virt(vreg))) = inst.operands.get(index) else {
            continue;
        };
        match role {
            OperandRole::Def => {
                if *vreg != source {
                    return None;
                }
                source_defs += 1;
            }
            OperandRole::Use => {
                if *vreg == source {
                    return None;
                }
                if spilled.contains(&vreg.raw()) {
                    return None;
                }
                if let Some(load_imm) = single_use_load_imm_def(*vreg, summaries) {
                    insts.push(load_imm.clone());
                    removed_defs.push(load_imm);
                    included_load_imm = true;
                } else if summaries
                    .get(&vreg.raw())
                    .is_none_or(|summary| summary.def_count != 1)
                {
                    return None;
                }
            }
        }
    }
    if source_defs != 1 || !included_load_imm {
        return None;
    }
    insts.push(inst.clone());
    removed_defs.push(inst.clone());
    Some(RematerializedTemplate {
        insts,
        removed_defs,
    })
}

fn single_use_load_imm_def(
    vreg: MachineVRegId,
    summaries: &BTreeMap<u32, VRegSummary>,
) -> Option<MachineInst> {
    let summary = summaries.get(&vreg.raw())?;
    if summary.def_count != 1 || summary.use_count != 1 {
        return None;
    }
    match summary.def_inst.as_ref()?.operands.as_slice() {
        [
            MachineOperand::Reg(MachineReg::Virt(dst)),
            MachineOperand::Imm(_),
        ] if *dst == vreg
            && matches!(
                summary.def_inst.as_ref()?.opcode,
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm)
            ) =>
        {
            summary.def_inst.clone()
        }
        _ => None,
    }
}

fn is_rematerializable_predicate_opcode(opcode: RvOpcode) -> bool {
    matches!(opcode, RvOpcode::Slt | RvOpcode::Sltu)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CallBoundarySplitPlan {
    source: MachineVRegId,
    block: MachineBlockId,
    call_index: usize,
    post_call_blocks: BTreeSet<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CallBoundarySplitRejectReason {
    NotCallCrossing,
    MultiDef,
    CallCount,
    DefNotBeforeCall,
    CfgShape,
    UseShape,
    NoPostCallUse,
}

fn plan_call_boundary_split(
    function: &MachineFunction,
    liveness: &MachineLiveIntervals,
    interval: &MachineLiveInterval,
) -> Result<CallBoundarySplitPlan, CallBoundarySplitRejectReason> {
    if !interval.crosses_call || interval.defs.len() != 1 {
        return if !interval.crosses_call {
            Err(CallBoundarySplitRejectReason::NotCallCrossing)
        } else {
            Err(CallBoundarySplitRejectReason::MultiDef)
        };
    }
    let def_slot = interval.defs[0];
    let call_indices = call_crossing_indices(function, liveness, interval.vreg);
    let [(call_block, call_index)] = call_indices.as_slice() else {
        return Err(CallBoundarySplitRejectReason::CallCount);
    };
    let call_slot = SlotIndex::early(*call_block, *call_index);
    if def_slot.block == *call_block && def_slot >= call_slot {
        return Err(CallBoundarySplitRejectReason::DefNotBeforeCall);
    }
    let post_call_blocks =
        post_call_region(function, *call_block).ok_or(CallBoundarySplitRejectReason::CfgShape)?;
    if post_call_blocks.contains(&call_block.raw())
        || post_call_blocks.contains(&def_slot.block.raw())
    {
        return Err(CallBoundarySplitRejectReason::CfgShape);
    }
    if !has_single_entry_region(function, *call_block, &post_call_blocks) {
        return Err(CallBoundarySplitRejectReason::CfgShape);
    }

    let mut post_call_uses = 0usize;
    for use_slot in &interval.uses {
        if use_slot.block == *call_block {
            if *use_slot > call_slot {
                post_call_uses += 1;
            }
            continue;
        }
        if post_call_blocks.contains(&use_slot.block.raw()) {
            post_call_uses += 1;
            continue;
        }
        return Err(CallBoundarySplitRejectReason::UseShape);
    }
    if post_call_uses == 0 {
        return Err(CallBoundarySplitRejectReason::NoPostCallUse);
    }

    Ok(CallBoundarySplitPlan {
        source: interval.vreg,
        block: *call_block,
        call_index: *call_index,
        post_call_blocks,
    })
}

fn call_crossing_indices(
    function: &MachineFunction,
    liveness: &MachineLiveIntervals,
    source: MachineVRegId,
) -> Vec<(MachineBlockId, usize)> {
    let mut result = Vec::new();
    for (block_id, block) in function.blocks.iter() {
        let mut live = liveness
            .block_liveness
            .get(&block_id.raw())
            .map(|block| block.live_out.clone())
            .unwrap_or_default();
        for index in (0..block.insts.len()).rev() {
            let inst = &block.insts[index];
            if inst.is_call() && live.contains(&source.raw()) {
                result.push((block_id, index));
            }
            apply_reverse_vreg_transfer(&mut live, inst);
        }
    }
    result
}

fn apply_reverse_vreg_transfer(live: &mut BTreeSet<u32>, inst: &MachineInst) {
    for (index, role) in operand_roles(inst).into_iter().enumerate() {
        if role != OperandRole::Def {
            continue;
        }
        if let Some(MachineOperand::Reg(MachineReg::Virt(vreg))) = inst.operands.get(index) {
            live.remove(&vreg.raw());
        }
    }
    for (index, role) in operand_roles(inst).into_iter().enumerate() {
        if role != OperandRole::Use {
            continue;
        }
        if let Some(MachineOperand::Reg(MachineReg::Virt(vreg))) = inst.operands.get(index) {
            live.insert(vreg.raw());
        }
    }
}

fn post_call_region(
    function: &MachineFunction,
    call_block: MachineBlockId,
) -> Option<BTreeSet<u32>> {
    let block = function.blocks.get(call_block)?;
    let mut visited = BTreeSet::new();
    let mut worklist = function.block_successors(block);
    while let Some(block_id) = worklist.pop() {
        if !visited.insert(block_id.raw()) {
            continue;
        }
        let block = function.blocks.get(block_id)?;
        worklist.extend(function.block_successors(block));
    }
    Some(visited)
}

fn has_single_entry_region(
    function: &MachineFunction,
    entry_block: MachineBlockId,
    region: &BTreeSet<u32>,
) -> bool {
    if region.is_empty() {
        return true;
    }
    for (block_id, block) in function.blocks.iter() {
        for succ in function.block_successors(block) {
            if !region.contains(&succ.raw()) {
                continue;
            }
            if block_id != entry_block && !region.contains(&block_id.raw()) {
                return false;
            }
        }
    }
    true
}

fn apply_call_boundary_split(
    function: &mut MachineFunction,
    plan: CallBoundarySplitPlan,
    result: &mut MachineLiveRangeSplitResult,
) {
    let Some(block) = function.blocks.get(plan.block) else {
        return;
    };
    let old_insts = block.insts.clone();
    let Some(decl) = function.vregs.get(plan.source).cloned() else {
        return;
    };
    let slot = function.add_frame_object(
        spill_bytes(decl.ty),
        spill_align(decl.ty),
        Some(format!("split_v{}", plan.source.raw())),
    );
    let split_name = decl
        .name
        .as_deref()
        .map(|name| format!("split_{name}"))
        .unwrap_or_else(|| format!("split_v{}", plan.source.raw()));
    let split_vreg = function.add_vreg(decl.class, decl.ty, Some(split_name));
    let mut new_insts = Vec::with_capacity(old_insts.len() + 2);
    for (index, inst) in old_insts.into_iter().enumerate() {
        if index == plan.call_index {
            new_insts.push(MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::SpillStore),
                vec![
                    MachineOperand::reg(MachineReg::virt(plan.source)),
                    MachineOperand::FrameIndex(slot),
                ],
            ));
            result.stores_inserted += 1;
        }
        let inst = if index > plan.call_index {
            rewrite_use_operands(inst, plan.source, split_vreg)
        } else {
            inst
        };
        new_insts.push(inst);
        if index == plan.call_index {
            new_insts.push(MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::SpillLoad),
                vec![
                    MachineOperand::reg(MachineReg::virt(split_vreg)),
                    MachineOperand::FrameIndex(slot),
                ],
            ));
            result.loads_inserted += 1;
        }
    }
    if let Some(block) = function.blocks.get_mut(plan.block) {
        block.insts = new_insts;
    }
    for raw in &plan.post_call_blocks {
        let block_id = MachineBlockId::from_raw(*raw);
        let Some(block) = function.blocks.get(block_id) else {
            continue;
        };
        let old_insts = block.insts.clone();
        let new_insts = old_insts
            .into_iter()
            .map(|inst| rewrite_use_operands(inst, plan.source, split_vreg))
            .collect();
        if let Some(block) = function.blocks.get_mut(block_id) {
            block.insts = new_insts;
        }
    }
    result.frame_slots.insert(plan.source.raw(), slot);
    result.new_vregs.push(split_vreg);
    result.splits_inserted += 1;
}

fn rewrite_use_operands(
    inst: MachineInst,
    source: MachineVRegId,
    replacement: MachineVRegId,
) -> MachineInst {
    let mut operands = inst.operands.clone();
    for (index, role) in operand_roles(&inst).into_iter().enumerate() {
        if role != OperandRole::Use {
            continue;
        }
        if matches!(
            operands.get(index),
            Some(MachineOperand::Reg(MachineReg::Virt(vreg))) if *vreg == source
        ) {
            operands[index] = MachineOperand::reg(MachineReg::virt(replacement));
        }
    }
    MachineInst { operands, ..inst }
}

struct SpillRewriter {
    spilled: BTreeSet<u32>,
    frame_slots: BTreeMap<u32, MachineFrameObjectId>,
    rematerialized: BTreeMap<u32, RematerializedTemplate>,
    new_vregs: Vec<MachineVRegId>,
    loads_inserted: usize,
    stores_inserted: usize,
    rematerialized_inserted: usize,
}

impl SpillRewriter {
    fn rewrite_inst(
        &mut self,
        function: &mut MachineFunction,
        inst: MachineInst,
        out: &mut Vec<MachineInst>,
    ) {
        if matches!(
            inst.opcode,
            super::MachineOpcode::Pseudo(PseudoOpcode::SpillLoad | PseudoOpcode::SpillStore)
        ) {
            out.push(inst);
            return;
        }
        if self.is_rematerialized_def(&inst) {
            return;
        }

        let mut operands = inst.operands.clone();
        let mut stores = Vec::new();
        for (index, role) in operand_roles(&inst).into_iter().enumerate() {
            let Some(MachineOperand::Reg(MachineReg::Virt(vreg))) = operands.get(index) else {
                continue;
            };
            let vreg = *vreg;
            if !self.spilled.contains(&vreg.raw()) {
                continue;
            }
            if role == OperandRole::Use {
                if let Some(remat) = self.rematerialize(function, vreg) {
                    out.extend(remat.insts);
                    operands[index] = MachineOperand::reg(MachineReg::virt(remat.vreg));
                    continue;
                }
            }
            let Some(slot) = self.frame_slots.get(&vreg.raw()).copied() else {
                continue;
            };
            match role {
                OperandRole::Use => {
                    let reload = self.clone_vreg(function, vreg, "reload");
                    out.push(MachineInst::new(
                        super::MachineOpcode::Pseudo(PseudoOpcode::SpillLoad),
                        vec![
                            MachineOperand::reg(MachineReg::virt(reload)),
                            MachineOperand::FrameIndex(slot),
                        ],
                    ));
                    self.loads_inserted += 1;
                    operands[index] = MachineOperand::reg(MachineReg::virt(reload));
                }
                OperandRole::Def => {
                    let def = self.clone_vreg(function, vreg, "spill_def");
                    operands[index] = MachineOperand::reg(MachineReg::virt(def));
                    stores.push((def, slot));
                }
            }
        }

        let rewritten = MachineInst { operands, ..inst };
        out.push(rewritten);
        for (vreg, slot) in stores {
            out.push(MachineInst::new(
                super::MachineOpcode::Pseudo(PseudoOpcode::SpillStore),
                vec![
                    MachineOperand::reg(MachineReg::virt(vreg)),
                    MachineOperand::FrameIndex(slot),
                ],
            ));
            self.stores_inserted += 1;
        }
    }

    fn is_rematerialized_def(&self, inst: &MachineInst) -> bool {
        self.rematerialized
            .values()
            .any(|template| template.removed_defs.iter().any(|def| def == inst))
    }

    fn rematerialize(
        &mut self,
        function: &mut MachineFunction,
        source: MachineVRegId,
    ) -> Option<RematerializedUse> {
        let template = self.rematerialized.get(&source.raw())?.clone();
        let mut replacements = BTreeMap::<u32, MachineVRegId>::new();
        let mut remat_vreg = None;
        let mut insts = Vec::new();
        for inst in template.insts {
            let mut operands = inst.operands.clone();
            for (index, role) in operand_roles(&inst).into_iter().enumerate() {
                if role != OperandRole::Def {
                    continue;
                }
                let Some(MachineOperand::Reg(MachineReg::Virt(vreg))) = operands.get(index) else {
                    continue;
                };
                let replacement = self.clone_vreg(function, *vreg, "remat");
                if *vreg == source {
                    remat_vreg = Some(replacement);
                }
                replacements.insert(vreg.raw(), replacement);
                operands[index] = MachineOperand::reg(MachineReg::virt(replacement));
            }
            for operand in &mut operands {
                let MachineOperand::Reg(MachineReg::Virt(vreg)) = operand else {
                    continue;
                };
                if let Some(replacement) = replacements.get(&vreg.raw()).copied() {
                    *operand = MachineOperand::reg(MachineReg::virt(replacement));
                }
            }
            insts.push(MachineInst { operands, ..inst });
        }
        let remat = remat_vreg?;
        self.rematerialized_inserted += insts.len();
        Some(RematerializedUse { vreg: remat, insts })
    }

    fn clone_vreg(
        &mut self,
        function: &mut MachineFunction,
        source: MachineVRegId,
        prefix: &str,
    ) -> MachineVRegId {
        let Some(decl) = function.vregs.get(source).cloned() else {
            return source;
        };
        let name = decl
            .name
            .as_deref()
            .map(|name| format!("{prefix}_{name}"))
            .unwrap_or_else(|| format!("{prefix}_v{}", source.raw()));
        let new_vreg = function.add_vreg(decl.class, decl.ty, Some(name));
        self.new_vregs.push(new_vreg);
        new_vreg
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RematerializedUse {
    vreg: MachineVRegId,
    insts: Vec<MachineInst>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OperandRole {
    Use,
    Def,
}

fn operand_roles(inst: &MachineInst) -> Vec<OperandRole> {
    match inst.opcode {
        super::MachineOpcode::Rv(opcode) => rv_operand_roles(opcode.profile()),
        super::MachineOpcode::Pseudo(opcode) => pseudo_operand_roles(opcode, inst.operands.len()),
    }
}

fn rv_operand_roles(profile: super::OperandProfile) -> Vec<OperandRole> {
    use super::OperandProfile;
    match profile {
        OperandProfile::R { .. } => vec![OperandRole::Def, OperandRole::Use, OperandRole::Use],
        OperandProfile::R4 { .. } => vec![
            OperandRole::Def,
            OperandRole::Use,
            OperandRole::Use,
            OperandRole::Use,
        ],
        OperandProfile::I { .. }
        | OperandProfile::Unary { .. }
        | OperandProfile::Load { .. }
        | OperandProfile::Jalr { .. } => vec![OperandRole::Def, OperandRole::Use],
        OperandProfile::Store { .. } | OperandProfile::Branch { .. } => {
            vec![OperandRole::Use, OperandRole::Use]
        }
        OperandProfile::U { .. } | OperandProfile::J { .. } => vec![OperandRole::Def],
        OperandProfile::Csr { .. } => vec![OperandRole::Def, OperandRole::Use, OperandRole::Use],
        OperandProfile::CsrImm { .. } => vec![OperandRole::Def],
        OperandProfile::AtomicLoad { .. } => vec![OperandRole::Def, OperandRole::Use],
        OperandProfile::AtomicStore { .. } => {
            vec![OperandRole::Def, OperandRole::Use, OperandRole::Use]
        }
        OperandProfile::None | OperandProfile::Fence | OperandProfile::Compressed(_) => Vec::new(),
    }
}

fn pseudo_operand_roles(opcode: PseudoOpcode, operand_count: usize) -> Vec<OperandRole> {
    match opcode {
        PseudoOpcode::Copy => vec![OperandRole::Def, OperandRole::Use],
        PseudoOpcode::LoadImm | PseudoOpcode::LoadAddress | PseudoOpcode::FrameAddress => {
            vec![OperandRole::Def]
        }
        PseudoOpcode::SpillLoad => vec![OperandRole::Def],
        PseudoOpcode::SpillStore => vec![OperandRole::Use],
        PseudoOpcode::Call | PseudoOpcode::Return => Vec::new(),
        PseudoOpcode::ParallelCopy => (0..operand_count)
            .map(|index| {
                if index % 2 == 0 {
                    OperandRole::Def
                } else {
                    OperandRole::Use
                }
            })
            .collect(),
    }
}

fn spill_bytes(ty: Option<crate::mir::MirType>) -> i64 {
    match ty {
        Some(crate::mir::MirType::F32) | Some(crate::mir::MirType::I32) => 4,
        Some(crate::mir::MirType::Pointer { .. }) => 8,
        Some(crate::mir::MirType::Void) | None => 8,
    }
}

fn spill_align(ty: Option<crate::mir::MirType>) -> i64 {
    spill_bytes(ty).min(8)
}

#[cfg(test)]
mod tests {
    use crate::hir::symbol::SymbolId;

    use super::super::target::{A0, ZERO};
    use super::super::{
        MachineFunction, MachineInst, MachineOpcode, MachineOperand, MachineReg, PseudoOpcode,
        RegClass, RvOpcode, verify_machine_function,
    };
    use super::*;

    #[test]
    fn rewrites_spilled_use_and_def_through_frame_slot() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "spill");
        let entry = function.entry;
        let value = function.add_vreg(RegClass::Int, None, Some("value".to_string()));
        let rhs = function.add_vreg(RegClass::Int, None, Some("rhs".to_string()));
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Addw),
                vec![
                    MachineOperand::reg(MachineReg::virt(value)),
                    MachineOperand::reg(MachineReg::virt(value)),
                    MachineOperand::reg(MachineReg::virt(rhs)),
                ],
            ),
        );

        let result = rewrite_machine_spills(&mut function, &[value]);
        let block = function.blocks.get(entry).expect("entry");

        assert_eq!(result.frame_slots.len(), 1);
        assert_eq!(result.loads_inserted, 1);
        assert_eq!(result.stores_inserted, 1);
        assert_eq!(block.insts.len(), 3);
        assert!(matches!(
            block.insts[0].opcode,
            MachineOpcode::Pseudo(PseudoOpcode::SpillLoad)
        ));
        assert!(matches!(
            block.insts[1].opcode,
            MachineOpcode::Rv(RvOpcode::Addw)
        ));
        assert!(matches!(
            block.insts[2].opcode,
            MachineOpcode::Pseudo(PseudoOpcode::SpillStore)
        ));
        assert!(verify_machine_function(&function).is_ok());
    }

    #[test]
    fn does_not_rewrite_existing_spill_pseudos() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "existing_spill");
        let entry = function.entry;
        let value = function.add_vreg(RegClass::Int, None, Some("value".to_string()));
        let slot = function.add_frame_object(4, 4, Some("slot".to_string()));
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::SpillLoad),
                vec![
                    MachineOperand::reg(MachineReg::virt(value)),
                    MachineOperand::FrameIndex(slot),
                ],
            ),
        );

        let result = rewrite_machine_spills(&mut function, &[value]);
        let block = function.blocks.get(entry).expect("entry");

        assert_eq!(block.insts.len(), 1);
        assert_eq!(result.loads_inserted, 0);
        assert_eq!(result.stores_inserted, 0);
    }

    #[test]
    fn rematerializes_spilled_load_imm_without_frame_slot() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "remat");
        let entry = function.entry;
        let value = function.add_vreg(RegClass::Int, None, Some("value".to_string()));
        let sink = function.add_vreg(RegClass::Int, None, Some("sink".to_string()));
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(value)),
                    MachineOperand::imm(42),
                ],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(sink)),
                    MachineOperand::imm(0),
                ],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Addw),
                vec![
                    MachineOperand::reg(MachineReg::virt(sink)),
                    MachineOperand::reg(MachineReg::virt(sink)),
                    MachineOperand::reg(MachineReg::virt(value)),
                ],
            ),
        );

        let result = rewrite_machine_spills(&mut function, &[value]);
        let block = function.blocks.get(entry).expect("entry");

        assert!(result.frame_slots.is_empty());
        assert_eq!(result.loads_inserted, 0);
        assert_eq!(result.stores_inserted, 0);
        assert_eq!(result.rematerialized_inserted, 1);
        assert_eq!(result.new_vregs.len(), 1);
        assert_eq!(block.insts.len(), 3);
        assert!(matches!(
            block.insts[1].opcode,
            MachineOpcode::Pseudo(PseudoOpcode::LoadImm)
        ));
        let remat = result.new_vregs[0];
        assert!(block.insts[2].operands.iter().any(|operand| {
            matches!(operand, MachineOperand::Reg(MachineReg::Virt(vreg)) if *vreg == remat)
        }));
        assert!(block.insts.iter().all(|inst| {
            inst.operands.iter().all(|operand| {
                !matches!(operand, MachineOperand::Reg(MachineReg::Virt(vreg)) if *vreg == value)
            })
        }));
        assert!(verify_machine_function(&function).is_ok());
    }

    #[test]
    fn rematerializes_single_use_expression_with_load_imm_operand() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "remat_expr");
        let entry = function.entry;
        let arg = function.add_vreg(RegClass::Int, None, Some("arg".to_string()));
        let imm = function.add_vreg(RegClass::Int, None, Some("imm".to_string()));
        let pred = function.add_vreg(RegClass::Int, None, Some("pred".to_string()));
        let sink = function.add_vreg(RegClass::Int, None, Some("sink".to_string()));
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::Copy),
                vec![
                    MachineOperand::reg(MachineReg::virt(arg)),
                    MachineOperand::reg(MachineReg::phys(A0)),
                ],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(imm)),
                    MachineOperand::imm(7),
                ],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Slt),
                vec![
                    MachineOperand::reg(MachineReg::virt(pred)),
                    MachineOperand::reg(MachineReg::virt(imm)),
                    MachineOperand::reg(MachineReg::virt(arg)),
                ],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::Copy),
                vec![
                    MachineOperand::reg(MachineReg::virt(sink)),
                    MachineOperand::reg(MachineReg::virt(pred)),
                ],
            ),
        );

        let result = rewrite_machine_spills(&mut function, &[pred]);
        let block = function.blocks.get(entry).expect("entry");

        assert!(result.frame_slots.is_empty());
        assert_eq!(result.loads_inserted, 0);
        assert_eq!(result.stores_inserted, 0);
        assert_eq!(result.rematerialized_inserted, 2);
        assert_eq!(result.new_vregs.len(), 2);
        assert_eq!(block.insts.len(), 4);
        assert!(matches!(
            block.insts[1].opcode,
            MachineOpcode::Pseudo(PseudoOpcode::LoadImm)
        ));
        assert!(matches!(
            block.insts[2].opcode,
            MachineOpcode::Rv(RvOpcode::Slt)
        ));
        let remat_pred = result.new_vregs[1];
        assert!(block.insts[3].operands.iter().any(|operand| {
            matches!(operand, MachineOperand::Reg(MachineReg::Virt(vreg)) if *vreg == remat_pred)
        }));
        assert!(block.insts.iter().all(|inst| {
            inst.operands.iter().all(|operand| {
                !matches!(operand, MachineOperand::Reg(MachineReg::Virt(vreg)) if *vreg == pred || *vreg == imm)
            })
        }));
        assert!(verify_machine_function(&function).is_ok());
    }

    #[test]
    fn does_not_rematerialize_general_integer_expression() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "no_remat_add");
        let entry = function.entry;
        let lhs = function.add_vreg(RegClass::Int, None, Some("lhs".to_string()));
        let imm = function.add_vreg(RegClass::Int, None, Some("imm".to_string()));
        let sum = function.add_vreg(RegClass::Int, None, Some("sum".to_string()));
        let sink = function.add_vreg(RegClass::Int, None, Some("sink".to_string()));
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::Copy),
                vec![
                    MachineOperand::reg(MachineReg::virt(lhs)),
                    MachineOperand::reg(MachineReg::phys(A0)),
                ],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(imm)),
                    MachineOperand::imm(4),
                ],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Add),
                vec![
                    MachineOperand::reg(MachineReg::virt(sum)),
                    MachineOperand::reg(MachineReg::virt(lhs)),
                    MachineOperand::reg(MachineReg::virt(imm)),
                ],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::Copy),
                vec![
                    MachineOperand::reg(MachineReg::virt(sink)),
                    MachineOperand::reg(MachineReg::virt(sum)),
                ],
            ),
        );

        let result = rewrite_machine_spills(&mut function, &[sum]);
        let block = function.blocks.get(entry).expect("entry");

        assert_eq!(result.frame_slots.len(), 1);
        assert_eq!(result.loads_inserted, 1);
        assert_eq!(result.stores_inserted, 1);
        assert_eq!(result.rematerialized_inserted, 0);
        assert!(
            block
                .insts
                .iter()
                .any(|inst| matches!(inst.opcode, MachineOpcode::Pseudo(PseudoOpcode::SpillStore)))
        );
        assert!(
            block
                .insts
                .iter()
                .any(|inst| matches!(inst.opcode, MachineOpcode::Pseudo(PseudoOpcode::SpillLoad)))
        );
        assert!(verify_machine_function(&function).is_ok());
    }

    #[test]
    fn rematerializes_single_use_load_address_without_frame_slot() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "remat_global_addr");
        let entry = function.entry;
        let addr = function.add_vreg(RegClass::Int, None, Some("addr".to_string()));
        let sink = function.add_vreg(RegClass::Int, None, Some("sink".to_string()));
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadAddress),
                vec![
                    MachineOperand::reg(MachineReg::virt(addr)),
                    MachineOperand::Symbol(SymbolId::from_raw(1)),
                ],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::Copy),
                vec![
                    MachineOperand::reg(MachineReg::virt(sink)),
                    MachineOperand::reg(MachineReg::virt(addr)),
                ],
            ),
        );

        let result = rewrite_machine_spills(&mut function, &[addr]);
        let block = function.blocks.get(entry).expect("entry");

        assert!(result.frame_slots.is_empty());
        assert_eq!(result.loads_inserted, 0);
        assert_eq!(result.stores_inserted, 0);
        assert_eq!(result.rematerialized_inserted, 1);
        assert!(matches!(
            block.insts[0].opcode,
            MachineOpcode::Pseudo(PseudoOpcode::LoadAddress)
        ));
        assert!(matches!(
            block.insts[1].opcode,
            MachineOpcode::Pseudo(PseudoOpcode::Copy)
        ));
        assert!(verify_machine_function(&function).is_ok());
    }

    #[test]
    fn rematerializes_single_use_frame_address_without_frame_slot() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "remat_frame_addr");
        let entry = function.entry;
        let frame = function.add_frame_object(4, 4, Some("local".to_string()));
        let addr = function.add_vreg(RegClass::Int, None, Some("addr".to_string()));
        let sink = function.add_vreg(RegClass::Int, None, Some("sink".to_string()));
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::FrameAddress),
                vec![
                    MachineOperand::reg(MachineReg::virt(addr)),
                    MachineOperand::FrameIndex(frame),
                ],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::Copy),
                vec![
                    MachineOperand::reg(MachineReg::virt(sink)),
                    MachineOperand::reg(MachineReg::virt(addr)),
                ],
            ),
        );

        let result = rewrite_machine_spills(&mut function, &[addr]);
        let block = function.blocks.get(entry).expect("entry");

        assert!(result.frame_slots.is_empty());
        assert_eq!(result.rematerialized_inserted, 1);
        assert!(matches!(
            block.insts[0].opcode,
            MachineOpcode::Pseudo(PseudoOpcode::FrameAddress)
        ));
        assert!(verify_machine_function(&function).is_ok());
    }

    #[test]
    fn keeps_multi_use_load_address_spilled() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "multi_use_addr");
        let entry = function.entry;
        let addr = function.add_vreg(RegClass::Int, None, Some("addr".to_string()));
        let sink0 = function.add_vreg(RegClass::Int, None, Some("sink0".to_string()));
        let sink1 = function.add_vreg(RegClass::Int, None, Some("sink1".to_string()));
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadAddress),
                vec![
                    MachineOperand::reg(MachineReg::virt(addr)),
                    MachineOperand::Symbol(SymbolId::from_raw(1)),
                ],
            ),
        );
        for sink in [sink0, sink1] {
            function.append_inst(
                entry,
                MachineInst::new(
                    MachineOpcode::Pseudo(PseudoOpcode::Copy),
                    vec![
                        MachineOperand::reg(MachineReg::virt(sink)),
                        MachineOperand::reg(MachineReg::virt(addr)),
                    ],
                ),
            );
        }

        let result = rewrite_machine_spills(&mut function, &[addr]);

        assert_eq!(result.frame_slots.len(), 1);
        assert_eq!(result.loads_inserted, 2);
        assert_eq!(result.stores_inserted, 1);
        assert_eq!(result.rematerialized_inserted, 0);
        assert!(verify_machine_function(&function).is_ok());
    }

    #[test]
    fn splits_single_block_call_crossing_live_range() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "split_call");
        let entry = function.entry;
        let value = function.add_vreg(RegClass::Int, None, Some("value".to_string()));
        let sink = function.add_vreg(RegClass::Int, None, Some("sink".to_string()));
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(value)),
                    MachineOperand::imm(1),
                ],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::Call),
                vec![MachineOperand::Symbol(SymbolId::from_raw(1))],
            )
            .with_implicits(Vec::new(), vec![A0]),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(sink)),
                    MachineOperand::imm(0),
                ],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Addw),
                vec![
                    MachineOperand::reg(MachineReg::virt(sink)),
                    MachineOperand::reg(MachineReg::virt(sink)),
                    MachineOperand::reg(MachineReg::virt(value)),
                ],
            ),
        );

        let result = split_machine_live_ranges_around_calls(&mut function, &[value]);
        let block = function.blocks.get(entry).expect("entry");

        assert_eq!(result.candidates_seen, 1);
        assert_eq!(result.plans_built, 1);
        assert_eq!(result.splits_inserted, 1);
        assert_eq!(result.loads_inserted, 1);
        assert_eq!(result.stores_inserted, 1);
        assert_eq!(result.new_vregs.len(), 1);
        assert!(matches!(
            block.insts[1].opcode,
            MachineOpcode::Pseudo(PseudoOpcode::SpillStore)
        ));
        assert!(matches!(
            block.insts[2].opcode,
            MachineOpcode::Pseudo(PseudoOpcode::Call)
        ));
        assert!(matches!(
            block.insts[3].opcode,
            MachineOpcode::Pseudo(PseudoOpcode::SpillLoad)
        ));
        let split = result.new_vregs[0];
        assert!(block.insts[5].operands.iter().any(|operand| {
            matches!(operand, MachineOperand::Reg(MachineReg::Virt(vreg)) if *vreg == split)
        }));
        assert!(verify_machine_function(&function).is_ok());
    }

    #[test]
    fn splits_call_crossing_live_range_into_successor_region() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "split_call_successor");
        let entry = function.entry;
        let use_block = function.append_block(Some("use".to_string()));
        let value = function.add_vreg(RegClass::Int, None, Some("value".to_string()));
        let sink = function.add_vreg(RegClass::Int, None, Some("sink".to_string()));
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(value)),
                    MachineOperand::imm(1),
                ],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::Call),
                vec![MachineOperand::Symbol(SymbolId::from_raw(1))],
            )
            .with_implicits(Vec::new(), vec![A0]),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Jal),
                vec![
                    MachineOperand::reg(MachineReg::phys(ZERO)),
                    MachineOperand::block(use_block),
                ],
            ),
        );
        function.append_inst(
            use_block,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(sink)),
                    MachineOperand::imm(0),
                ],
            ),
        );
        function.append_inst(
            use_block,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Addw),
                vec![
                    MachineOperand::reg(MachineReg::virt(sink)),
                    MachineOperand::reg(MachineReg::virt(sink)),
                    MachineOperand::reg(MachineReg::virt(value)),
                ],
            ),
        );

        let result = split_machine_live_ranges_around_calls(&mut function, &[value]);
        let entry_block = function.blocks.get(entry).expect("entry");
        let use_block = function.blocks.get(use_block).expect("use block");
        let split = result.new_vregs[0];
        let liveness = analyze_machine_liveness(&function);

        assert_eq!(result.candidates_seen, 1);
        assert_eq!(result.plans_built, 1);
        assert_eq!(result.splits_inserted, 1);
        assert_eq!(result.loads_inserted, 1);
        assert_eq!(result.stores_inserted, 1);
        assert!(matches!(
            entry_block.insts[1].opcode,
            MachineOpcode::Pseudo(PseudoOpcode::SpillStore)
        ));
        assert!(matches!(
            entry_block.insts[2].opcode,
            MachineOpcode::Pseudo(PseudoOpcode::Call)
        ));
        assert!(matches!(
            entry_block.insts[3].opcode,
            MachineOpcode::Pseudo(PseudoOpcode::SpillLoad)
        ));
        assert!(use_block.insts[1].operands.iter().any(|operand| {
            matches!(operand, MachineOperand::Reg(MachineReg::Virt(vreg)) if *vreg == split)
        }));
        assert!(
            !liveness
                .intervals
                .get(&value.raw())
                .expect("source interval")
                .crosses_call
        );
        assert!(verify_machine_function(&function).is_ok());
    }

    #[test]
    fn records_call_split_reject_reason_for_non_crossing_value() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "split_reject");
        let entry = function.entry;
        let value = function.add_vreg(RegClass::Int, None, Some("value".to_string()));
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(value)),
                    MachineOperand::imm(1),
                ],
            ),
        );

        let result = split_machine_live_ranges_around_calls(&mut function, &[value]);

        assert_eq!(result.candidates_seen, 1);
        assert_eq!(result.plans_built, 0);
        assert_eq!(result.rejected_not_call_crossing, 1);
        assert_eq!(result.splits_inserted, 0);
    }
}
