use std::collections::{BTreeMap, BTreeSet};

use crate::codegen::riscv::asm::align_to;
use crate::hir::symbol::SymbolId;
use crate::hir::tree::GlobalInit;
use crate::lir::LirGlobal;

use super::{
    MachineBlockId, MachineFunction, MachineInst, MachineOpcode, MachineOperand, MachineReg,
    MachineVRegId, OperandProfile, PseudoOpcode, RegClass, RvOpcode,
};

// PERF: An accepted cohort must remove at least four final address-forming
// instructions before RA. This leaves room for one save/restore pair in a
// call-containing function while retaining a strictly positive static gain.
const MIN_ANCHOR_SAVINGS: usize = 4;
// PERF: Discovery is linear in Machine operands; candidate scoring is bounded
// by these limits so a generated file with thousands of globals cannot turn a
// target peephole into an unbounded compile-time search.
const MAX_GLOBAL_ADDRESS_DEFS: usize = 4096;
const MAX_REFERENCED_GLOBALS: usize = 256;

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

/// Exact compiler-owned global layout used by both assembly emission and
/// machine address formation.
///
/// Keeping one layout object is a correctness requirement: an anchor offset
/// is legal only if it describes the same section order and padding that the
/// emitter will eventually materialize.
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
    pub rejected_single_symbol: usize,
    pub rejected_out_of_range: usize,
    pub rejected_unprofitable: usize,
    pub rejected_direct_offset: usize,
    pub rejected_alternative_bases: usize,
    pub rejected_complexity: usize,
}

impl GlobalAnchorStats {
    pub fn add(&mut self, other: &Self) {
        self.localized_addresses += other.localized_addresses;
        self.anchors_created += other.anchors_created;
        self.direct_accesses_folded += other.direct_accesses_folded;
        self.rebased_addresses += other.rebased_addresses;
        self.estimated_address_instructions_saved += other.estimated_address_instructions_saved;
        self.rejected_unowned_addresses += other.rejected_unowned_addresses;
        self.rejected_single_symbol += other.rejected_single_symbol;
        self.rejected_out_of_range += other.rejected_out_of_range;
        self.rejected_unprofitable += other.rejected_unprofitable;
        self.rejected_direct_offset += other.rejected_direct_offset;
        self.rejected_alternative_bases += other.rejected_alternative_bases;
        self.rejected_complexity += other.rejected_complexity;
    }
}

/// Replaces compiler-owned global symbols with same-address local aliases.
///
/// PERF: Under the contest PIE link contract, `la global` becomes
/// `auipc + ld(GOT)`. A local alias lets the emitter select `lla`, replacing
/// the dependent GOT load with PC-relative integer arithmetic without changing
/// instruction count or extending any live range.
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
    foldable: usize,
}

/// Shares one bounded base among nearby globals in a function.
///
/// The pass never moves a load or store. It only replaces its address-forming
/// input, and it admits at most one same-section cohort whose displacements fit
/// signed imm12. A successful rewrite returns its exact pre-transform baseline
/// so register allocation can prove that the longer anchor live range did not
/// add a spill or an unprofitable frame; rejected discovery does not clone the
/// function.
pub fn share_bounded_global_anchor(
    function: &mut MachineFunction,
    layout: &GlobalAddressLayout,
) -> (GlobalAnchorStats, Option<MachineFunction>) {
    let mut stats = GlobalAnchorStats::default();
    let Some(address_defs) = collect_address_defs(function, layout, &mut stats) else {
        return (stats, None);
    };
    let Some(candidate) = choose_candidate(&address_defs, layout, &mut stats) else {
        return (stats, None);
    };
    let Some(base_address) = layout.get(candidate.base) else {
        return (stats, None);
    };
    if function.blocks.get(function.entry).is_none() {
        return (stats, None);
    }

    // Clone only after discovery proves a profitable cohort exists. The
    // caller needs this exact pre-transform baseline for the post-RA gate.
    let baseline = function.clone();

    let anchor = function.add_vreg(RegClass::Int, None, Some(".global.anchor".to_string()));
    let mut deleted = BTreeMap::<u32, Vec<usize>>::new();

    for address_def in address_defs
        .iter()
        .filter(|address| candidate.members.contains(&address.symbol.raw()))
    {
        let Some(address) = layout.get(address_def.symbol) else {
            continue;
        };
        let delta = address.offset - base_address.offset;
        let mut folded = false;
        if let Some(direct) = address_def.direct_use {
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
                        .entry(address_def.block.raw())
                        .or_default()
                        .push(address_def.inst_index);
                    stats.direct_accesses_folded += 1;
                    folded = true;
                }
            } else {
                stats.rejected_direct_offset += 1;
            }
        }
        if folded {
            continue;
        }

        let Some(inst) = function
            .blocks
            .get_mut(address_def.block)
            .and_then(|block| block.insts.get_mut(address_def.inst_index))
        else {
            continue;
        };
        if delta == 0 {
            inst.opcode = MachineOpcode::Pseudo(PseudoOpcode::Copy);
            inst.operands = vec![
                MachineOperand::reg(MachineReg::virt(address_def.dst)),
                MachineOperand::reg(MachineReg::virt(anchor)),
            ];
        } else {
            inst.opcode = MachineOpcode::Rv(RvOpcode::Addi);
            inst.operands = vec![
                MachineOperand::reg(MachineReg::virt(address_def.dst)),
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
        let block_id = MachineBlockId::from_raw(block_raw);
        let Some(block) = function.blocks.get_mut(block_id) else {
            continue;
        };
        for index in indices {
            if index < block.insts.len() {
                block.insts.remove(index);
            }
        }
    }

    let anchor_inst = MachineInst::new(
        MachineOpcode::Pseudo(PseudoOpcode::LoadAddress),
        vec![
            MachineOperand::reg(MachineReg::virt(anchor)),
            MachineOperand::Label(base_address.local_label.clone()),
        ],
    );
    let Some(entry) = function.blocks.get_mut(function.entry) else {
        *function = baseline;
        return (stats, None);
    };
    entry.insts.insert(0, anchor_inst);
    stats.anchors_created = 1;
    stats.estimated_address_instructions_saved = candidate.savings;
    (stats, Some(baseline))
}

fn collect_address_defs(
    function: &MachineFunction,
    layout: &GlobalAddressLayout,
    stats: &mut GlobalAnchorStats,
) -> Option<Vec<AddressDef>> {
    let occurrences = collect_vreg_occurrences(function);
    let mut defs = Vec::new();
    for (block_id, block) in function.blocks.iter() {
        for (inst_index, inst) in block.insts.iter().enumerate() {
            if !matches!(
                inst.opcode,
                MachineOpcode::Pseudo(PseudoOpcode::LoadAddress)
            ) {
                continue;
            }
            let Some(MachineOperand::Reg(MachineReg::Virt(dst))) = inst.operands.first() else {
                continue;
            };
            let Some(MachineOperand::Symbol(symbol)) = inst.operands.get(1) else {
                continue;
            };
            if layout.get(*symbol).is_none() {
                continue;
            }
            if defs.len() == MAX_GLOBAL_ADDRESS_DEFS {
                stats.rejected_complexity += 1;
                return None;
            }
            defs.push(AddressDef {
                block: block_id,
                inst_index,
                dst: *dst,
                symbol: *symbol,
                direct_use: find_unique_direct_use(
                    function,
                    &occurrences,
                    block_id,
                    inst_index,
                    *dst,
                ),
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

#[derive(Debug, Clone, Copy, Default)]
struct VRegOccurrences {
    count: usize,
    first: Option<OperandOccurrence>,
    second: Option<OperandOccurrence>,
}

impl VRegOccurrences {
    fn record(&mut self, occurrence: OperandOccurrence) {
        match self.count {
            0 => self.first = Some(occurrence),
            1 => self.second = Some(occurrence),
            _ => {}
        }
        self.count += 1;
    }

    fn unique_other_than(self, definition: OperandOccurrence) -> Option<OperandOccurrence> {
        if self.count != 2 {
            return None;
        }
        match (self.first, self.second) {
            (Some(first), Some(second)) if first == definition => Some(second),
            (Some(first), Some(second)) if second == definition => Some(first),
            _ => None,
        }
    }
}

fn collect_vreg_occurrences(function: &MachineFunction) -> Vec<VRegOccurrences> {
    let mut occurrences = vec![VRegOccurrences::default(); function.vregs.len()];
    for (block, machine_block) in function.blocks.iter() {
        for (inst_index, inst) in machine_block.insts.iter().enumerate() {
            for (operand_index, operand) in inst.operands.iter().enumerate() {
                let MachineOperand::Reg(MachineReg::Virt(vreg)) = operand else {
                    continue;
                };
                if let Some(summary) = occurrences.get_mut(vreg.raw() as usize) {
                    summary.record(OperandOccurrence {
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
    occurrences: &[VRegOccurrences],
    def_block: MachineBlockId,
    def_index: usize,
    dst: MachineVRegId,
) -> Option<DirectUse> {
    let definition = OperandOccurrence {
        block: def_block,
        inst_index: def_index,
        operand_index: 0,
    };
    let use_occurrence = occurrences
        .get(dst.raw() as usize)
        .copied()?
        .unique_other_than(definition)?;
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
    let referenced = defs
        .iter()
        .map(|address| address.symbol)
        .collect::<BTreeSet<_>>();
    if referenced.len() > MAX_REFERENCED_GLOBALS {
        stats.rejected_complexity += 1;
        return None;
    }
    let mut candidates = Vec::new();
    for base in &referenced {
        let Some(base_address) = layout.get(*base) else {
            continue;
        };
        let same_section_peer_exists = referenced.iter().any(|symbol| {
            *symbol != *base
                && layout
                    .get(*symbol)
                    .is_some_and(|address| address.section == base_address.section)
        });
        let members = referenced
            .iter()
            .filter_map(|symbol| {
                let address = layout.get(*symbol)?;
                let delta = address.offset - base_address.offset;
                if address.section == base_address.section && is_imm12(delta) {
                    Some(symbol.raw())
                } else {
                    None
                }
            })
            .collect::<BTreeSet<_>>();
        if members.len() < 2 {
            if same_section_peer_exists {
                stats.rejected_out_of_range += 1;
            } else {
                stats.rejected_single_symbol += 1;
            }
            continue;
        }
        let mut gross_savings = 0usize;
        let mut foldable = 0usize;
        for address_def in defs
            .iter()
            .filter(|address| members.contains(&address.symbol.raw()))
        {
            let Some(address) = layout.get(address_def.symbol) else {
                continue;
            };
            let delta = address.offset - base_address.offset;
            let direct_folds = address_def
                .direct_use
                .is_some_and(|direct| is_imm12(direct.offset + delta));
            if direct_folds {
                gross_savings += 2;
                foldable += 1;
            } else {
                gross_savings += 1;
            }
        }
        let savings = gross_savings.saturating_sub(2);
        if savings < MIN_ANCHOR_SAVINGS {
            stats.rejected_unprofitable += 1;
            continue;
        }
        candidates.push(AnchorCandidate {
            base: *base,
            members,
            savings,
            foldable,
        });
    }
    candidates.sort_by(|lhs, rhs| {
        rhs.savings
            .cmp(&lhs.savings)
            .then_with(|| rhs.foldable.cmp(&lhs.foldable))
            .then_with(|| rhs.members.len().cmp(&lhs.members.len()))
            .then_with(|| lhs.base.raw().cmp(&rhs.base.raw()))
    });
    if candidates.len() > 1 {
        stats.rejected_alternative_bases += candidates.len() - 1;
    }
    candidates.into_iter().next()
}

fn is_imm12(value: i64) -> bool {
    (-2048..=2047).contains(&value)
}

#[cfg(test)]
mod tests {
    use crate::hir::types::ScalarType;
    use crate::lir::LirGlobal;
    use crate::mir::{MirObjectType, MirType};

    use super::*;

    fn zero_global(symbol: u32, elements: Option<usize>) -> LirGlobal {
        LirGlobal {
            symbol: SymbolId::from_raw(symbol),
            ty: MirType::I32,
            object: elements.map(|elements| MirObjectType {
                element: ScalarType::I32,
                dims: vec![elements],
            }),
            init: GlobalInit::Zero,
        }
    }

    #[test]
    fn layout_keeps_sections_separate_and_applies_emitter_alignment() {
        let globals = vec![
            zero_global(1, None),
            LirGlobal {
                init: GlobalInit::ConstWords(vec![1]),
                ..zero_global(2, None)
            },
            zero_global(3, Some(3)),
            zero_global(4, None),
        ];
        let layout = GlobalAddressLayout::new(&globals);
        assert_eq!(
            layout
                .get(SymbolId::from_raw(1))
                .map(|address| (address.section, address.offset)),
            Some((GlobalSection::Bss, 0))
        );
        assert_eq!(
            layout
                .get(SymbolId::from_raw(2))
                .map(|address| (address.section, address.offset)),
            Some((GlobalSection::Data, 0))
        );
        assert_eq!(
            layout
                .get(SymbolId::from_raw(3))
                .map(|address| (address.align, address.offset)),
            Some((8, 8))
        );
        assert_eq!(
            layout
                .get(SymbolId::from_raw(4))
                .map(|address| address.offset),
            Some(20)
        );
    }
}
