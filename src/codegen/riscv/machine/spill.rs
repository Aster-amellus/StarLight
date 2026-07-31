use std::collections::{BTreeMap, BTreeSet};

use super::liveness::{
    MachineVRegSummary as VRegSummary, machine_inst_at,
    summarize_machine_vregs as collect_vreg_summaries,
};
use super::{
    MachineFrameObjectId, MachineFunction, MachineInst, MachineOpcode, MachineOperand, MachineReg,
    MachineVRegId, PseudoOpcode, RegClass, RvOpcode, opcode::OperandRole,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineSpillRewriteResult {
    pub frame_slots: BTreeMap<u32, MachineFrameObjectId>,
    pub new_vregs: Vec<MachineVRegId>,
    pub loads_inserted: usize,
    pub stores_inserted: usize,
    pub rematerialized_inserted: usize,
}

pub fn rewrite_machine_spills(
    function: &mut MachineFunction,
    spilled: &[MachineVRegId],
) -> MachineSpillRewriteResult {
    let spilled_set = spilled
        .iter()
        .map(|vreg| vreg.raw())
        .collect::<BTreeSet<_>>();
    let summaries = collect_vreg_summaries(function);
    let rematerialized = collect_rematerialized_values(function, &spilled_set, &summaries);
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
    summaries: &BTreeMap<u32, VRegSummary>,
) -> BTreeMap<u32, RematerializedTemplate> {
    spilled
        .iter()
        .filter_map(|raw| {
            let source = MachineVRegId::from_raw(*raw);
            let summary = summaries.get(raw)?;
            let def_inst = machine_inst_at(function, *summary.defs.first()?)?;
            let candidate = RematerializedCandidate {
                def_count: summary.defs.len(),
                use_count: summary.uses.len(),
                template: rematerialized_template(def_inst, source).or_else(|| {
                    rematerialized_expression_template(
                        function, def_inst, source, summaries, spilled,
                    )
                }),
            };
            if candidate.is_profitable() {
                candidate.template.map(|template| (*raw, template))
            } else {
                None
            }
        })
        .collect()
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
        MachineOpcode::Pseudo(PseudoOpcode::LoadAddress) => match inst.operands.as_slice() {
            [
                MachineOperand::Reg(MachineReg::Virt(dst)),
                MachineOperand::Symbol(_) | MachineOperand::Label(_),
            ] if *dst == source => Some(RematerializedTemplate {
                insts: vec![inst.clone()],
                removed_defs: vec![inst.clone()],
            }),
            _ => None,
        },
        MachineOpcode::Pseudo(PseudoOpcode::FrameAddress) => match inst.operands.as_slice() {
            [
                MachineOperand::Reg(MachineReg::Virt(dst)),
                MachineOperand::FrameIndex(_),
            ] if *dst == source => Some(RematerializedTemplate {
                insts: vec![inst.clone()],
                removed_defs: vec![inst.clone()],
            }),
            _ => None,
        },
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
    for (index, role) in inst.operand_roles() {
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
                if let Some(load_imm) = single_use_load_imm_def(function, *vreg, summaries) {
                    insts.push(load_imm.clone());
                    removed_defs.push(load_imm);
                    included_load_imm = true;
                } else if summaries
                    .get(&vreg.raw())
                    .is_none_or(|summary| summary.defs.len() != 1)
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
    function: &MachineFunction,
    vreg: MachineVRegId,
    summaries: &BTreeMap<u32, VRegSummary>,
) -> Option<MachineInst> {
    let summary = summaries.get(&vreg.raw())?;
    if summary.defs.len() != 1 || summary.uses.len() != 1 {
        return None;
    }
    let def_inst = machine_inst_at(function, summary.defs[0])?;
    match def_inst.operands.as_slice() {
        [
            MachineOperand::Reg(MachineReg::Virt(dst)),
            MachineOperand::Imm(_),
        ] if *dst == vreg
            && matches!(
                def_inst.opcode,
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm)
            ) =>
        {
            Some(def_inst.clone())
        }
        _ => None,
    }
}

fn is_rematerializable_predicate_opcode(opcode: RvOpcode) -> bool {
    matches!(opcode, RvOpcode::Slt | RvOpcode::Sltu)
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
        for (index, role) in inst.operand_roles() {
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
            for (index, role) in inst.operand_roles() {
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
