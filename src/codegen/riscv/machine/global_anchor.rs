use std::collections::{BTreeMap, BTreeSet};

use crate::codegen::riscv::asm::align_to;
use crate::hir::symbol::SymbolId;
use crate::hir::tree::GlobalInit;
use crate::lir::LirGlobal;

use super::cfg::MachineCfgFacts;
use super::{
    MachineBlockId, MachineFunction, MachineInst, MachineOpcode, MachineOperand, MachineReg,
    MachineVRegId, OperandProfile, PseudoOpcode, RegClass, RvOpcode,
};

// PERF: Candidate discovery is linear in Machine operands, but CFG dominators
// use set intersections. Bound both dimensions so generated sources cannot turn
// this target combine into unbounded compile-time work.
const MAX_ADDRESS_DEFS: usize = 4096;
const MAX_REFERENCED_GLOBALS: usize = 256;
const MAX_CFG_BLOCKS: usize = 256;
// PERF: The seed is one `lla` (two final instructions). Require four remaining
// static instructions of headroom before paying for its longer live range.
const MIN_ADDRESS_INSTRUCTIONS_SAVED: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum GlobalSection {
    Data,
    Bss,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlobalAddress {
    pub section: GlobalSection,
    pub offset: i64,
    pub bytes: i64,
    pub align: i64,
    pub local_label: String,
}

/// Exact compiler-owned global layout shared by assembly emission and address
/// localization.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GlobalAddressLayout {
    entries: BTreeMap<u32, GlobalAddress>,
}

impl GlobalAddressLayout {
    pub fn new(globals: &[LirGlobal]) -> Self {
        let mut layout = Self::default();
        layout.add_section(globals, GlobalSection::Data);
        layout.add_section(globals, GlobalSection::Bss);
        layout
    }

    pub fn get(&self, symbol: SymbolId) -> Option<&GlobalAddress> {
        self.entries.get(&symbol.raw())
    }

    fn add_section(&mut self, globals: &[LirGlobal], section: GlobalSection) {
        let mut next_offset = 0i64;
        for global in globals {
            if global_section(global) != section {
                continue;
            }
            let bytes = global_bytes(global);
            let align = global_align(bytes);
            let offset = align_to(next_offset, align);
            self.entries.insert(
                global.symbol.raw(),
                GlobalAddress {
                    section,
                    offset,
                    bytes,
                    align,
                    local_label: format!(".L_starlight_global_{}", global.symbol.raw()),
                },
            );
            next_offset = offset.saturating_add(bytes);
        }
    }
}

pub fn global_bytes(global: &LirGlobal) -> i64 {
    global
        .object
        .as_ref()
        .map(|object| object.element_count() as i64 * 4)
        .unwrap_or(4)
}

pub fn global_align(bytes: i64) -> i64 {
    if bytes >= 8 { 8 } else { 4 }
}

fn global_section(global: &LirGlobal) -> GlobalSection {
    match global.init {
        GlobalInit::ConstWords(_) => GlobalSection::Data,
        GlobalInit::Zero => GlobalSection::Bss,
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GlobalAnchorStats {
    pub localized_addresses: usize,
    pub anchors_created: usize,
    pub direct_accesses_folded: usize,
    pub rebased_addresses: usize,
    pub estimated_address_instructions_saved: usize,
    pub rejected_unowned_addresses: usize,
    pub rejected_complexity: usize,
    pub rejected_unprofitable: usize,
    pub rejected_cfg: usize,
}

impl GlobalAnchorStats {
    pub fn add(&mut self, other: &Self) {
        self.localized_addresses += other.localized_addresses;
        self.anchors_created += other.anchors_created;
        self.direct_accesses_folded += other.direct_accesses_folded;
        self.rebased_addresses += other.rebased_addresses;
        self.estimated_address_instructions_saved += other.estimated_address_instructions_saved;
        self.rejected_unowned_addresses += other.rejected_unowned_addresses;
        self.rejected_complexity += other.rejected_complexity;
        self.rejected_unprofitable += other.rejected_unprofitable;
        self.rejected_cfg += other.rejected_cfg;
    }
}

/// Replaces compiler-owned global symbols with same-address local aliases.
///
/// PERF: Under the contest PIE link contract, `la global` becomes
/// `auipc + ld(GOT)`. A local alias lets the emitter select `lla`, replacing
/// the dependent GOT load with PC-relative integer arithmetic without
/// extending any live range.
pub fn localize_owned_global_addresses(
    function: &mut MachineFunction,
    layout: &GlobalAddressLayout,
) -> GlobalAnchorStats {
    let mut stats = GlobalAnchorStats::default();
    for (_, block) in function.blocks.iter_mut() {
        for inst in &mut block.insts {
            if !matches!(
                inst.opcode,
                MachineOpcode::Pseudo(PseudoOpcode::LoadAddress)
            ) {
                continue;
            }
            let Some(operand) = inst.operands.get_mut(1) else {
                continue;
            };
            let MachineOperand::Symbol(symbol) = operand else {
                continue;
            };
            let Some(address) = layout.get(*symbol) else {
                stats.rejected_unowned_addresses += 1;
                continue;
            };
            *operand = MachineOperand::Label(address.local_label.clone());
            stats.localized_addresses += 1;
        }
    }
    stats
}

#[derive(Debug, Clone, Copy)]
struct DirectUse {
    block: MachineBlockId,
    inst_index: usize,
    offset: i64,
}

#[derive(Debug, Clone)]
struct AddressDef {
    block: MachineBlockId,
    inst_index: usize,
    dst: MachineVRegId,
    symbol: SymbolId,
    direct_use: Option<DirectUse>,
}

#[derive(Debug, Clone)]
struct AnchorCandidate {
    base: SymbolId,
    members: BTreeSet<u32>,
    savings: usize,
    direct_folds: usize,
}

/// Shares one dominating base among profitable nearby compiler-owned globals.
///
/// The transform is independent of source names and loop shapes. Legality is
/// determined only by exact emitted layout, signed-imm12 reachability, Machine
/// CFG dominance, and a post-transform register-allocation transaction owned by
/// the caller.
pub fn share_dominating_global_anchor(
    function: &mut MachineFunction,
    layout: &GlobalAddressLayout,
) -> (GlobalAnchorStats, Option<MachineFunction>) {
    let mut stats = GlobalAnchorStats::default();
    if function.blocks.len() > MAX_CFG_BLOCKS {
        stats.rejected_complexity += 1;
        return (stats, None);
    }
    let Some(cfg) = MachineCfgFacts::new(function) else {
        stats.rejected_cfg += 1;
        return (stats, None);
    };
    let Some(defs) = collect_address_defs(function, layout, &mut stats) else {
        return (stats, None);
    };
    let Some(candidate) = choose_candidate(&defs, layout, &mut stats) else {
        return (stats, None);
    };
    let demand_blocks = defs
        .iter()
        .filter(|def| candidate.members.contains(&def.symbol.raw()))
        .map(|def| def.block)
        .collect::<Vec<_>>();
    let Some(common_dominator) = cfg.deepest_common_dominator(&demand_blocks) else {
        stats.rejected_cfg += 1;
        return (stats, None);
    };
    let insertion_block = unique_loop_preheader(&cfg, common_dominator).unwrap_or(common_dominator);
    let Some(base_address) = layout.get(candidate.base) else {
        stats.rejected_cfg += 1;
        return (stats, None);
    };

    // Clone only after layout, profitability, and dominance are proven. The
    // caller uses this exact state for the post-RA rollback gate.
    let baseline = function.clone();
    let anchor = function.add_vreg(RegClass::Int, None, Some(".global.anchor".to_string()));
    let mut deleted = BTreeMap::<u32, Vec<usize>>::new();

    for def in defs
        .iter()
        .filter(|def| candidate.members.contains(&def.symbol.raw()))
    {
        let Some(address) = layout.get(def.symbol) else {
            continue;
        };
        let delta = address.offset - base_address.offset;
        if let Some(direct) = def.direct_use {
            let adjusted = direct.offset + delta;
            if is_imm12(adjusted) {
                if let Some(inst) = function
                    .blocks
                    .get_mut(direct.block)
                    .and_then(|block| block.insts.get_mut(direct.inst_index))
                {
                    if let Some(base) = inst.operands.get_mut(1) {
                        *base = MachineOperand::reg(MachineReg::virt(anchor));
                    }
                    if let Some(offset) = inst.operands.get_mut(2) {
                        *offset = MachineOperand::imm(adjusted);
                    }
                    deleted
                        .entry(def.block.raw())
                        .or_default()
                        .push(def.inst_index);
                    stats.direct_accesses_folded += 1;
                    continue;
                }
            }
        }

        let Some(inst) = function
            .blocks
            .get_mut(def.block)
            .and_then(|block| block.insts.get_mut(def.inst_index))
        else {
            continue;
        };
        if delta == 0 {
            inst.opcode = MachineOpcode::Pseudo(PseudoOpcode::Copy);
            inst.operands = vec![
                MachineOperand::reg(MachineReg::virt(def.dst)),
                MachineOperand::reg(MachineReg::virt(anchor)),
            ];
        } else {
            inst.opcode = MachineOpcode::Rv(RvOpcode::Addi);
            inst.operands = vec![
                MachineOperand::reg(MachineReg::virt(def.dst)),
                MachineOperand::reg(MachineReg::virt(anchor)),
                MachineOperand::imm(delta),
            ];
        }
        inst.implicit_uses.clear();
        inst.implicit_defs.clear();
        stats.rebased_addresses += 1;
    }

    for (block_raw, mut indices) in deleted {
        indices.sort_unstable();
        indices.dedup();
        indices.reverse();
        let Some(block) = function.blocks.get_mut(MachineBlockId::from_raw(block_raw)) else {
            continue;
        };
        for index in indices {
            if index < block.insts.len() {
                block.insts.remove(index);
            }
        }
    }

    let Some(block) = function.blocks.get_mut(insertion_block) else {
        *function = baseline;
        stats.rejected_cfg += 1;
        return (stats, None);
    };
    let insertion_index = block
        .insts
        .iter()
        .position(|inst| {
            inst.operands
                .iter()
                .any(|operand| *operand == MachineOperand::reg(MachineReg::virt(anchor)))
        })
        .unwrap_or_else(|| terminal_insertion_index(block));
    block.insts.insert(
        insertion_index,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::LoadAddress),
            vec![
                MachineOperand::reg(MachineReg::virt(anchor)),
                MachineOperand::Label(base_address.local_label.clone()),
            ],
        ),
    );
    stats.anchors_created = 1;
    stats.estimated_address_instructions_saved = candidate.savings;
    (stats, Some(baseline))
}

fn terminal_insertion_index(block: &super::MachineBlock) -> usize {
    block
        .insts
        .iter()
        .position(MachineInst::is_branch)
        .unwrap_or(block.insts.len())
}

fn unique_loop_preheader(cfg: &MachineCfgFacts, header: MachineBlockId) -> Option<MachineBlockId> {
    let predecessors = cfg.predecessors(header);
    if !predecessors
        .iter()
        .copied()
        .any(|predecessor| cfg.dominates(header, predecessor))
    {
        return None;
    }
    let mut outside = predecessors
        .iter()
        .copied()
        .filter(|predecessor| !cfg.dominates(header, *predecessor));
    let preheader = outside.next()?;
    if outside.next().is_some() || cfg.successors(preheader) != [header] {
        return None;
    }
    // PERF: Seed a loop-wide address base on the unique entry edge instead of
    // executing the same `lla` at every header visit.
    Some(preheader)
}

fn collect_address_defs(
    function: &MachineFunction,
    layout: &GlobalAddressLayout,
    stats: &mut GlobalAnchorStats,
) -> Option<Vec<AddressDef>> {
    let occurrences = collect_vreg_occurrences(function);
    let mut defs = Vec::new();
    for (block, block_data) in function.blocks.iter() {
        for (inst_index, inst) in block_data.insts.iter().enumerate() {
            if !matches!(
                inst.opcode,
                MachineOpcode::Pseudo(PseudoOpcode::LoadAddress)
            ) {
                continue;
            }
            let (
                Some(MachineOperand::Reg(MachineReg::Virt(dst))),
                Some(MachineOperand::Symbol(symbol)),
            ) = (inst.operands.first(), inst.operands.get(1))
            else {
                continue;
            };
            if layout.get(*symbol).is_none() {
                continue;
            }
            if defs.len() == MAX_ADDRESS_DEFS {
                stats.rejected_complexity += 1;
                return None;
            }
            defs.push(AddressDef {
                block,
                inst_index,
                dst: *dst,
                symbol: *symbol,
                direct_use: find_unique_direct_use(function, &occurrences, block, inst_index, *dst),
            });
        }
    }
    Some(defs)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct OperandOccurrence {
    block: MachineBlockId,
    inst_index: usize,
    operand_index: usize,
}

fn collect_vreg_occurrences(function: &MachineFunction) -> Vec<Vec<OperandOccurrence>> {
    let mut occurrences = vec![Vec::new(); function.vregs.len()];
    for (block, block_data) in function.blocks.iter() {
        for (inst_index, inst) in block_data.insts.iter().enumerate() {
            for (operand_index, operand) in inst.operands.iter().enumerate() {
                let MachineOperand::Reg(MachineReg::Virt(vreg)) = operand else {
                    continue;
                };
                if let Some(vreg_occurrences) = occurrences.get_mut(vreg.raw() as usize) {
                    vreg_occurrences.push(OperandOccurrence {
                        block,
                        inst_index,
                        operand_index,
                    });
                }
            }
        }
    }
    occurrences
}

fn find_unique_direct_use(
    function: &MachineFunction,
    occurrences: &[Vec<OperandOccurrence>],
    def_block: MachineBlockId,
    def_index: usize,
    dst: MachineVRegId,
) -> Option<DirectUse> {
    let definition = OperandOccurrence {
        block: def_block,
        inst_index: def_index,
        operand_index: 0,
    };
    let uses = occurrences.get(dst.raw() as usize)?;
    if uses.len() != 2 {
        return None;
    }
    let use_occurrence = uses.iter().copied().find(|use_| *use_ != definition)?;
    if use_occurrence.operand_index != 1 {
        return None;
    }
    let inst = function
        .blocks
        .get(use_occurrence.block)?
        .insts
        .get(use_occurrence.inst_index)?;
    let MachineOpcode::Rv(opcode) = inst.opcode else {
        return None;
    };
    if !matches!(
        opcode.profile(),
        OperandProfile::Load { .. } | OperandProfile::Store { .. }
    ) {
        return None;
    }
    let MachineOperand::Imm(offset) = inst.operands.get(2)? else {
        return None;
    };
    Some(DirectUse {
        block: use_occurrence.block,
        inst_index: use_occurrence.inst_index,
        offset: *offset,
    })
}

fn choose_candidate(
    defs: &[AddressDef],
    layout: &GlobalAddressLayout,
    stats: &mut GlobalAnchorStats,
) -> Option<AnchorCandidate> {
    let referenced = defs.iter().map(|def| def.symbol).collect::<BTreeSet<_>>();
    if referenced.len() > MAX_REFERENCED_GLOBALS {
        stats.rejected_complexity += 1;
        return None;
    }
    let mut candidates = Vec::new();
    for base in &referenced {
        let Some(base_address) = layout.get(*base) else {
            continue;
        };
        let members = referenced
            .iter()
            .filter_map(|symbol| {
                let address = layout.get(*symbol)?;
                (address.section == base_address.section
                    && is_imm12(address.offset - base_address.offset))
                .then_some(symbol.raw())
            })
            .collect::<BTreeSet<_>>();
        if members.len() < 2 {
            continue;
        }
        let mut gross_savings = 0usize;
        let mut direct_folds = 0usize;
        for def in defs
            .iter()
            .filter(|def| members.contains(&def.symbol.raw()))
        {
            let Some(address) = layout.get(def.symbol) else {
                continue;
            };
            let delta = address.offset - base_address.offset;
            if def
                .direct_use
                .is_some_and(|direct| is_imm12(direct.offset + delta))
            {
                gross_savings += 2;
                direct_folds += 1;
            } else {
                gross_savings += 1;
            }
        }
        let savings = gross_savings.saturating_sub(2);
        if savings >= MIN_ADDRESS_INSTRUCTIONS_SAVED {
            candidates.push(AnchorCandidate {
                base: *base,
                members,
                savings,
                direct_folds,
            });
        }
    }
    candidates.sort_by(|lhs, rhs| {
        rhs.savings
            .cmp(&lhs.savings)
            .then_with(|| rhs.direct_folds.cmp(&lhs.direct_folds))
            .then_with(|| rhs.members.len().cmp(&lhs.members.len()))
            .then_with(|| lhs.base.raw().cmp(&rhs.base.raw()))
    });
    if candidates.is_empty() && !defs.is_empty() {
        stats.rejected_unprofitable += 1;
    }
    candidates.into_iter().next()
}

fn is_imm12(value: i64) -> bool {
    (-2048..=2047).contains(&value)
}

#[cfg(test)]
mod tests {
    use crate::hir::types::ScalarType;
    use crate::mir::MirType;

    use super::*;

    fn global(symbol: u32, init: GlobalInit) -> LirGlobal {
        LirGlobal {
            symbol: SymbolId::from_raw(symbol),
            ty: MirType::I32,
            object: None,
            init,
            compiler_internal: false,
        }
    }

    fn append_global_load(function: &mut MachineFunction, symbol: u32) {
        let address = function.add_vreg(
            RegClass::Int,
            Some(MirType::Pointer {
                pointee: ScalarType::I32,
            }),
            None,
        );
        let value = function.add_vreg(RegClass::Int, Some(MirType::I32), None);
        let entry = function.entry;
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadAddress),
                vec![
                    MachineOperand::reg(MachineReg::virt(address)),
                    MachineOperand::Symbol(SymbolId::from_raw(symbol)),
                ],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Lw),
                vec![
                    MachineOperand::reg(MachineReg::virt(value)),
                    MachineOperand::reg(MachineReg::virt(address)),
                    MachineOperand::imm(0),
                ],
            ),
        );
    }

    #[test]
    fn shares_profitable_nearby_globals_at_the_common_dominator() {
        let layout =
            GlobalAddressLayout::new(&[global(1, GlobalInit::Zero), global(2, GlobalInit::Zero)]);
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "nearby");
        for _ in 0..3 {
            append_global_load(&mut function, 1);
            append_global_load(&mut function, 2);
        }
        let entry = function.entry;
        function.append_inst(
            entry,
            MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::Return), Vec::new()),
        );

        let (stats, baseline) = share_dominating_global_anchor(&mut function, &layout);

        assert!(baseline.is_some());
        assert_eq!(stats.anchors_created, 1);
        assert_eq!(stats.direct_accesses_folded, 6);
        assert!(stats.estimated_address_instructions_saved >= 4);
        let Some(block) = function.blocks.get(entry) else {
            assert!(false, "entry block must remain present");
            return;
        };
        assert!(matches!(
            block.insts.first(),
            Some(MachineInst {
                opcode: MachineOpcode::Pseudo(PseudoOpcode::LoadAddress),
                operands,
                ..
            }) if matches!(operands.get(1), Some(MachineOperand::Label(_)))
        ));
        assert_eq!(
            block
                .insts
                .iter()
                .filter(|inst| matches!(
                    inst.opcode,
                    MachineOpcode::Pseudo(PseudoOpcode::LoadAddress)
                ))
                .count(),
            1
        );
    }

    #[test]
    fn rejects_small_or_cross_section_cohorts_without_mutation() {
        let layout = GlobalAddressLayout::new(&[
            global(1, GlobalInit::Zero),
            global(2, GlobalInit::ConstWords(vec![1])),
        ]);
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "separate");
        append_global_load(&mut function, 1);
        append_global_load(&mut function, 2);
        let before_insts = function
            .blocks
            .iter()
            .map(|(_, block)| block.insts.clone())
            .collect::<Vec<_>>();
        let before_vregs = function.vregs.len();

        let (stats, baseline) = share_dominating_global_anchor(&mut function, &layout);

        assert!(baseline.is_none());
        assert_eq!(stats.anchors_created, 0);
        assert_eq!(
            function
                .blocks
                .iter()
                .map(|(_, block)| block.insts.clone())
                .collect::<Vec<_>>(),
            before_insts
        );
        assert_eq!(function.vregs.len(), before_vregs);
    }
}
