use std::collections::{BTreeMap, BTreeSet};

use crate::error::CompileError;
use crate::hir::symbol::SymbolId;
use crate::hir::tree::GlobalInit;
use crate::hir::types::ScalarType;
use crate::lir::LirGlobal;
use crate::mir::MirType;

use super::cfg::MachineCfgFacts;
use super::loop_info::MachineLoopInfo;
use super::opcode::OperandRole;
use super::target::ZERO;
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
// PERF: A loop-local seed is one `lla` (two final instructions). Require at
// least two further static instructions of headroom, in addition to repeated
// execution savings, before extending one address through a natural loop.
const MIN_LOOP_ADDRESS_INSTRUCTIONS_SAVED: usize = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum GlobalSection {
    Data,
    Rodata,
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
    pub fn new(globals: &[LirGlobal]) -> Result<Self, CompileError> {
        let mut layout = Self::default();
        layout.add_section(globals, GlobalSection::Data)?;
        layout.add_section(globals, GlobalSection::Rodata)?;
        layout.add_section(globals, GlobalSection::Bss)?;
        Ok(layout)
    }

    pub fn get(&self, symbol: SymbolId) -> Option<&GlobalAddress> {
        self.entries.get(&symbol.raw())
    }

    fn symbol_for_address_operand(&self, operand: &MachineOperand) -> Option<SymbolId> {
        match operand {
            MachineOperand::Symbol(symbol) if self.get(*symbol).is_some() => Some(*symbol),
            MachineOperand::Label(label) => self.entries.iter().find_map(|(raw, address)| {
                (address.local_label == *label).then_some(SymbolId::from_raw(*raw))
            }),
            _ => None,
        }
    }

    fn add_section(
        &mut self,
        globals: &[LirGlobal],
        section: GlobalSection,
    ) -> Result<(), CompileError> {
        let mut next_offset = 0i64;
        for global in globals {
            if global_section(global) != section {
                continue;
            }
            let bytes = global_bytes(global)?;
            let align = global_align(global)?;
            let offset = checked_align_to(next_offset, align)?;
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
            next_offset = offset
                .checked_add(bytes)
                .ok_or_else(|| CompileError::new("global address layout overflows i64"))?;
        }
        Ok(())
    }
}

pub fn global_bytes(global: &LirGlobal) -> Result<i64, CompileError> {
    if let Some(layout) = global.layout {
        return i64::try_from(layout.size)
            .map_err(|_| CompileError::new("global exact layout size overflows i64"));
    }
    match &global.object {
        Some(object) if matches!(object.element, ScalarType::CInteger(_)) => legacy_object_bytes(
            object.element_count(),
            i64::try_from(object.element.storage_bytes())
                .map_err(|_| CompileError::new("global scalar size overflows i64"))?,
        ),
        Some(object) => legacy_object_bytes(object.element_count(), 4),
        None => Ok(match global.ty {
            MirType::CInteger(kind) => i64::from((kind.bits() + 7) / 8),
            MirType::Void => 0,
            MirType::I32 | MirType::F32 | MirType::Pointer { .. } => 4,
            MirType::Vector(_) | MirType::Mask(_) => {
                return Err(CompileError::new(
                    "vector and predicate globals are not supported",
                ));
            }
        }),
    }
}

pub fn global_align(global: &LirGlobal) -> Result<i64, CompileError> {
    if let Some(layout) = global.layout {
        return i64::try_from(layout.align)
            .map_err(|_| CompileError::new("global exact layout alignment overflows i64"));
    }
    if let Some(object) = &global.object {
        if matches!(object.element, ScalarType::CInteger(_)) {
            return Ok(scalar_align(object.element));
        }
        return Ok(legacy_global_align(global_bytes(global)?));
    }
    Ok(match global.ty {
        MirType::CInteger(kind) => scalar_align(ScalarType::CInteger(kind)),
        _ => legacy_global_align(global_bytes(global)?),
    })
}

fn global_section(global: &LirGlobal) -> GlobalSection {
    match (&global.init, global.compiler_internal) {
        (GlobalInit::ConstWords(_) | GlobalInit::ConstBytes(_), true) => GlobalSection::Rodata,
        (GlobalInit::ConstWords(_) | GlobalInit::ConstBytes(_), false) => GlobalSection::Data,
        (GlobalInit::Zero, _) => GlobalSection::Bss,
    }
}

fn scalar_align(ty: ScalarType) -> i64 {
    match ty.storage_bytes() {
        0 | 1 => 1,
        2 => 2,
        3 | 4 => 4,
        _ => 8,
    }
}

fn legacy_global_align(bytes: i64) -> i64 {
    if bytes >= 8 { 8 } else { 4 }
}

fn legacy_object_bytes(count: usize, element_bytes: i64) -> Result<i64, CompileError> {
    i64::try_from(count)
        .map_err(|_| CompileError::new("legacy global object element count overflows i64"))?
        .checked_mul(element_bytes)
        .ok_or_else(|| CompileError::new("legacy global object size overflows i64"))
}

fn checked_align_to(value: i64, align: i64) -> Result<i64, CompileError> {
    if align <= 0 {
        return Err(CompileError::new("global alignment must be positive"));
    }
    let biased = value
        .checked_add(align - 1)
        .ok_or_else(|| CompileError::new("global address alignment overflows i64"))?;
    biased
        .checked_div(align)
        .and_then(|quotient| quotient.checked_mul(align))
        .ok_or_else(|| CompileError::new("global address alignment overflows i64"))
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GlobalAnchorStats {
    pub localized_addresses: usize,
    pub block_local_addresses_reused: usize,
    pub natural_loops_seen: usize,
    pub loop_candidates_seen: usize,
    pub loop_anchors_created: usize,
    pub anchors_created: usize,
    pub direct_accesses_folded: usize,
    pub rebased_addresses: usize,
    pub estimated_address_instructions_saved: usize,
    pub rejected_unowned_addresses: usize,
    pub rejected_complexity: usize,
    pub rejected_unprofitable: usize,
    pub rejected_cfg: usize,
    pub rejected_preheader: usize,
    pub rejected_call: usize,
    pub rejected_allocation: usize,
}

impl GlobalAnchorStats {
    pub fn add(&mut self, other: &Self) {
        self.localized_addresses += other.localized_addresses;
        self.block_local_addresses_reused += other.block_local_addresses_reused;
        self.natural_loops_seen += other.natural_loops_seen;
        self.loop_candidates_seen += other.loop_candidates_seen;
        self.loop_anchors_created += other.loop_anchors_created;
        self.anchors_created += other.anchors_created;
        self.direct_accesses_folded += other.direct_accesses_folded;
        self.rebased_addresses += other.rebased_addresses;
        self.estimated_address_instructions_saved += other.estimated_address_instructions_saved;
        self.rejected_unowned_addresses += other.rejected_unowned_addresses;
        self.rejected_complexity += other.rejected_complexity;
        self.rejected_unprofitable += other.rejected_unprofitable;
        self.rejected_cfg += other.rejected_cfg;
        self.rejected_preheader += other.rejected_preheader;
        self.rejected_call += other.rejected_call;
        self.rejected_allocation += other.rejected_allocation;
    }
}

/// Reuses an exact compiler-owned global address within one call-free Machine
/// block segment.
///
/// Calls deliberately break the segment so the canonical address never gains
/// an ABI-crossing live range. The caller retains the returned baseline until
/// GreedyRA proves that even the bounded within-block extension is free of
/// spill, save/restore, split, and frame regressions.
pub(crate) fn share_block_local_global_addresses(
    function: &mut MachineFunction,
    layout: &GlobalAddressLayout,
) -> (GlobalAnchorStats, Option<MachineFunction>) {
    let occurrences = collect_vreg_occurrences(function);
    let mut reusable = BTreeSet::<(u32, usize)>::new();
    for (block_id, block) in function.blocks.iter() {
        let mut available = BTreeSet::new();
        for (inst_index, inst) in block.insts.iter().enumerate() {
            if inst.is_call() {
                available.clear();
                continue;
            }
            let [
                MachineOperand::Reg(MachineReg::Virt(_)),
                MachineOperand::Symbol(symbol),
            ] = inst.operands.as_slice()
            else {
                continue;
            };
            if inst.opcode != MachineOpcode::Pseudo(PseudoOpcode::LoadAddress)
                || layout.get(*symbol).is_none()
            {
                continue;
            }
            if !available.insert(symbol.raw())
                && find_unique_direct_use(
                    function,
                    &occurrences,
                    block_id,
                    inst_index,
                    match inst.operands.first() {
                        Some(MachineOperand::Reg(MachineReg::Virt(destination))) => *destination,
                        _ => continue,
                    },
                )
                .is_none()
            {
                reusable.insert((block_id.raw(), inst_index));
            }
        }
    }
    if reusable.is_empty() {
        return (GlobalAnchorStats::default(), None);
    }

    let baseline = function.clone();
    let mut stats = GlobalAnchorStats::default();
    for (block_id, block) in function.blocks.iter_mut() {
        let mut available = BTreeMap::<u32, MachineVRegId>::new();
        for (inst_index, inst) in block.insts.iter_mut().enumerate() {
            if inst.is_call() {
                available.clear();
                continue;
            }
            let [
                MachineOperand::Reg(MachineReg::Virt(destination)),
                MachineOperand::Symbol(symbol),
            ] = inst.operands.as_slice()
            else {
                continue;
            };
            if inst.opcode != MachineOpcode::Pseudo(PseudoOpcode::LoadAddress)
                || layout.get(*symbol).is_none()
            {
                continue;
            }
            let destination = *destination;
            let symbol_raw = symbol.raw();
            let Some(canonical) = available.get(&symbol_raw).copied() else {
                available.insert(symbol_raw, destination);
                continue;
            };
            if !reusable.contains(&(block_id.raw(), inst_index)) {
                continue;
            }
            // PERF: A later `lla` expands to two dependent PC-relative
            // instructions. One coalescible copy reuses the earlier exact
            // address; the post-RA transaction rejects any offsetting pressure.
            inst.opcode = MachineOpcode::Pseudo(PseudoOpcode::Copy);
            inst.operands = vec![
                MachineOperand::reg(MachineReg::virt(destination)),
                MachineOperand::reg(MachineReg::virt(canonical)),
            ];
            inst.implicit_uses.clear();
            inst.implicit_defs.clear();
            stats.block_local_addresses_reused += 1;
        }
    }
    (stats, Some(baseline))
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
    address_operand: MachineOperand,
    direct_use: Option<DirectUse>,
    uses: Vec<OperandOccurrence>,
    unique_definition: bool,
    replace_all_uses: bool,
}

#[derive(Debug, Clone)]
struct AnchorCandidate {
    base: SymbolId,
    members: BTreeSet<u32>,
    savings: usize,
    direct_folds: usize,
}

#[derive(Debug, Clone)]
struct LoopAddressCandidate {
    header: MachineBlockId,
    preheader: MachineBlockId,
    insert_index: usize,
    symbol: SymbolId,
    defs: Vec<AddressDef>,
    savings: usize,
    direct_folds: usize,
    nesting_depth: u32,
}

/// Shares one exact global address inside a call-free natural loop.
///
/// The seed is placed on the unique true-entry edge, after any zero-trip
/// branch and immediately before the final jump to the loop header. At most
/// one candidate is accepted per invocation; the caller must retain the
/// returned baseline until real GreedyRA proves that the longer live range is
/// free. The bounded batch entry point below selects disjoint candidates from
/// these same immutable CFG facts rather than analyzing rewritten terminators.
pub(crate) fn share_natural_loop_global_addresses(
    function: &mut MachineFunction,
    layout: &GlobalAddressLayout,
) -> (GlobalAnchorStats, Option<MachineFunction>) {
    share_bounded_natural_loop_global_addresses(function, layout, 1)
}

/// Shares a bounded set of independent exact addresses discovered from one
/// immutable Machine CFG. Candidates whose rewritten instruction blocks
/// overlap are skipped so every recorded operand index remains valid.
pub(crate) fn share_bounded_natural_loop_global_addresses(
    function: &mut MachineFunction,
    layout: &GlobalAddressLayout,
    max_candidates: usize,
) -> (GlobalAnchorStats, Option<MachineFunction>) {
    let mut stats = GlobalAnchorStats::default();
    let max_candidates = max_candidates.min(2);
    if max_candidates == 0 {
        return (stats, None);
    }
    let has_owned_address = function.blocks.iter().any(|(_, block)| {
        block.insts.iter().any(|inst| {
            let [MachineOperand::Reg(MachineReg::Virt(_)), address_operand] =
                inst.operands.as_slice()
            else {
                return false;
            };
            inst.opcode == MachineOpcode::Pseudo(PseudoOpcode::LoadAddress)
                && layout.symbol_for_address_operand(address_operand).is_some()
        })
    });
    if !has_owned_address {
        return (stats, None);
    }
    if function.blocks.len() > MAX_CFG_BLOCKS {
        stats.rejected_complexity += 1;
        return (stats, None);
    }
    let Some(loop_info) = MachineLoopInfo::new(function) else {
        stats.rejected_cfg += 1;
        return (stats, None);
    };
    let Some(defs) = collect_address_defs(function, layout, &mut stats) else {
        return (stats, None);
    };

    let mut candidates = Vec::new();
    for natural in loop_info.loops() {
        stats.natural_loops_seen += 1;
        let mut by_symbol = BTreeMap::<u32, Vec<AddressDef>>::new();
        for def in defs
            .iter()
            .filter(|def| natural.blocks.contains(&def.block))
        {
            by_symbol
                .entry(def.symbol.raw())
                .or_default()
                .push(def.clone());
        }
        for (_, mut loop_defs) in by_symbol {
            stats.loop_candidates_seen += 1;
            for def in &mut loop_defs {
                def.replace_all_uses = def.unique_definition
                    && def.uses.iter().all(|use_| {
                        natural.blocks.contains(&use_.block)
                            && loop_info.cfg().dominates(def.block, use_.block)
                            && (def.block != use_.block || def.inst_index < use_.inst_index)
                    });
                if def.direct_use.is_some_and(|direct| {
                    !natural.blocks.contains(&direct.block)
                        || !loop_info.cfg().dominates(def.block, direct.block)
                        || (def.block == direct.block && def.inst_index >= direct.inst_index)
                }) {
                    def.direct_use = None;
                }
            }
            let direct_folds = loop_defs
                .iter()
                .filter(|def| def.replace_all_uses && def.direct_use.is_some())
                .count();
            let fully_replaced = loop_defs.iter().filter(|def| def.replace_all_uses).count();
            if fully_replaced == 0 {
                stats.rejected_cfg += 1;
                continue;
            }
            let recurrent_singleton = loop_defs.len() == 1
                && loop_defs.first().is_some_and(|def| {
                    natural
                        .latches
                        .iter()
                        .all(|latch| loop_info.cfg().dominates(def.block, *latch))
                });
            let gross_savings = fully_replaced
                .saturating_mul(2)
                .saturating_add(loop_defs.len().saturating_sub(fully_replaced));
            // PERF: A singleton definition that dominates every backedge is
            // paid once on the true-entry edge and removes one `lla`
            // (AUIPC+ADDI) from every repeated iteration. Static code size is
            // unchanged; rank it by the two instructions saved per backedge.
            // The post-RA transaction below still rejects any longer-live
            // pointer that adds a save, frame slot, split, spill, or weighted
            // instruction cost.
            let savings = if recurrent_singleton {
                2
            } else {
                gross_savings.saturating_sub(2)
            };
            if savings < MIN_LOOP_ADDRESS_INSTRUCTIONS_SAVED {
                stats.rejected_unprofitable += 1;
                continue;
            }
            let Some(preheader) = natural.preheader else {
                stats.rejected_preheader += 1;
                continue;
            };
            let Some(insert_index) = true_entry_insert_index(function, preheader, natural.header)
            else {
                stats.rejected_preheader += 1;
                continue;
            };
            if !natural
                .blocks
                .iter()
                .all(|block| loop_info.cfg().dominates(natural.header, *block))
            {
                stats.rejected_cfg += 1;
                continue;
            }
            if natural.blocks.iter().chain([&preheader]).any(|block| {
                function
                    .blocks
                    .get(*block)
                    .is_none_or(|data| data.insts.iter().any(MachineInst::is_call))
            }) {
                stats.rejected_call += 1;
                continue;
            }
            let Some(symbol) = loop_defs.first().map(|def| def.symbol) else {
                stats.rejected_cfg += 1;
                continue;
            };
            candidates.push(LoopAddressCandidate {
                header: natural.header,
                preheader,
                insert_index,
                symbol,
                defs: loop_defs,
                savings,
                direct_folds,
                nesting_depth: natural.nesting_depth,
            });
        }
    }
    candidates.sort_by(|lhs, rhs| {
        rhs.savings
            .cmp(&lhs.savings)
            .then_with(|| rhs.direct_folds.cmp(&lhs.direct_folds))
            .then_with(|| rhs.nesting_depth.cmp(&lhs.nesting_depth))
            .then_with(|| lhs.header.raw().cmp(&rhs.header.raw()))
            .then_with(|| lhs.symbol.raw().cmp(&rhs.symbol.raw()))
    });
    let mut selected = Vec::new();
    let mut touched_blocks = BTreeSet::new();
    for candidate in candidates {
        let candidate_blocks = loop_address_candidate_touched_blocks(&candidate);
        if candidate_blocks
            .iter()
            .any(|block| touched_blocks.contains(block))
        {
            continue;
        }
        touched_blocks.extend(candidate_blocks);
        selected.push(candidate);
        if selected.len() == max_candidates {
            break;
        }
    }
    if selected.is_empty() {
        return (stats, None);
    }

    let baseline = function.clone();
    let mut direct_folds = 0usize;
    let mut rebased = 0usize;
    let mut savings = 0usize;
    for candidate in &selected {
        let Some((candidate_direct_folds, candidate_rebased)) =
            rewrite_natural_loop_global_address_candidate(function, candidate)
        else {
            *function = baseline;
            stats.rejected_cfg += 1;
            return (stats, None);
        };
        direct_folds += candidate_direct_folds;
        rebased += candidate_rebased;
        savings += candidate.savings;
    }
    stats.loop_anchors_created = selected.len();
    stats.direct_accesses_folded += direct_folds;
    stats.rebased_addresses += rebased;
    stats.estimated_address_instructions_saved += savings;
    (stats, Some(baseline))
}

fn loop_address_candidate_touched_blocks(
    candidate: &LoopAddressCandidate,
) -> BTreeSet<MachineBlockId> {
    let mut blocks = BTreeSet::from([candidate.preheader]);
    for def in &candidate.defs {
        blocks.insert(def.block);
        blocks.extend(def.uses.iter().map(|use_| use_.block));
    }
    blocks
}

fn rewrite_natural_loop_global_address_candidate(
    function: &mut MachineFunction,
    candidate: &LoopAddressCandidate,
) -> Option<(usize, usize)> {
    let anchor = candidate
        .defs
        .iter()
        .find(|def| def.replace_all_uses)
        .map(|def| def.dst)?;
    let mut deleted = BTreeMap::<u32, Vec<usize>>::new();
    let mut direct_folds = 0usize;
    let mut rebased = 0usize;

    for def in &candidate.defs {
        let inst = function.blocks.get(def.block)?.insts.get(def.inst_index)?;
        if inst.opcode != MachineOpcode::Pseudo(PseudoOpcode::LoadAddress)
            || inst.operands.as_slice()
                != [
                    MachineOperand::reg(MachineReg::virt(def.dst)),
                    def.address_operand.clone(),
                ]
        {
            return None;
        }
        if def.replace_all_uses {
            for use_ in &def.uses {
                let use_inst = function
                    .blocks
                    .get(use_.block)?
                    .insts
                    .get(use_.inst_index)?;
                if use_inst.opcode.operand_role(use_.operand_index) != Some(OperandRole::Use)
                    || use_inst.operands.get(use_.operand_index)
                        != Some(&MachineOperand::reg(MachineReg::virt(def.dst)))
                {
                    return None;
                }
            }
        }
    }

    for def in &candidate.defs {
        if def.replace_all_uses {
            if def.dst != anchor {
                for use_ in &def.uses {
                    let use_inst = function
                        .blocks
                        .get_mut(use_.block)?
                        .insts
                        .get_mut(use_.inst_index)?;
                    use_inst.operands[use_.operand_index] =
                        MachineOperand::reg(MachineReg::virt(anchor));
                }
                rebased += 1;
            }
            deleted
                .entry(def.block.raw())
                .or_default()
                .push(def.inst_index);
            if def.direct_use.is_some() {
                direct_folds += 1;
            }
            continue;
        }

        let inst = function
            .blocks
            .get_mut(def.block)?
            .insts
            .get_mut(def.inst_index)?;
        inst.opcode = MachineOpcode::Pseudo(PseudoOpcode::Copy);
        inst.operands = vec![
            MachineOperand::reg(MachineReg::virt(def.dst)),
            MachineOperand::reg(MachineReg::virt(anchor)),
        ];
        inst.implicit_uses.clear();
        inst.implicit_defs.clear();
        rebased += 1;
    }

    for (block_raw, mut indices) in deleted {
        indices.sort_unstable();
        indices.dedup();
        indices.reverse();
        let block = function
            .blocks
            .get_mut(MachineBlockId::from_raw(block_raw))?;
        for index in indices {
            if index >= block.insts.len() {
                return None;
            }
            block.insts.remove(index);
        }
    }
    let preheader = function.blocks.get_mut(candidate.preheader)?;
    if candidate.insert_index > preheader.insts.len() {
        return None;
    }
    preheader.insts.insert(
        candidate.insert_index,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::LoadAddress),
            vec![
                MachineOperand::reg(MachineReg::virt(anchor)),
                candidate.defs.first()?.address_operand.clone(),
            ],
        ),
    );
    Some((direct_folds, rebased))
}

fn true_entry_insert_index(
    function: &MachineFunction,
    preheader: MachineBlockId,
    header: MachineBlockId,
) -> Option<usize> {
    let data = function.blocks.get(preheader)?;
    let (index, branch) = data
        .insts
        .iter()
        .enumerate()
        .rev()
        .find(|(_, inst)| inst.is_branch())?;
    let [
        MachineOperand::Reg(MachineReg::Phys(register)),
        MachineOperand::Block(target),
    ] = branch.operands.as_slice()
    else {
        return None;
    };
    (branch.opcode == MachineOpcode::Rv(RvOpcode::Jal) && *register == ZERO && *target == header)
        .then_some(index)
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
            let (Some(MachineOperand::Reg(MachineReg::Virt(dst))), Some(address_operand)) =
                (inst.operands.first(), inst.operands.get(1))
            else {
                continue;
            };
            let Some(symbol) = layout.symbol_for_address_operand(address_operand) else {
                continue;
            };
            if defs.len() == MAX_ADDRESS_DEFS {
                stats.rejected_complexity += 1;
                return None;
            }
            defs.push(AddressDef {
                block,
                inst_index,
                dst: *dst,
                symbol,
                address_operand: address_operand.clone(),
                direct_use: find_unique_direct_use(function, &occurrences, block, inst_index, *dst),
                uses: collect_vreg_uses(function, &occurrences, block, inst_index, *dst),
                unique_definition: has_unique_vreg_definition(
                    function,
                    &occurrences,
                    block,
                    inst_index,
                    *dst,
                ),
                replace_all_uses: false,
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

fn collect_vreg_uses(
    function: &MachineFunction,
    occurrences: &[Vec<OperandOccurrence>],
    def_block: MachineBlockId,
    def_index: usize,
    dst: MachineVRegId,
) -> Vec<OperandOccurrence> {
    occurrences
        .get(dst.raw() as usize)
        .into_iter()
        .flatten()
        .copied()
        .filter(|occurrence| {
            if occurrence.block == def_block
                && occurrence.inst_index == def_index
                && occurrence.operand_index == 0
            {
                return false;
            }
            function
                .blocks
                .get(occurrence.block)
                .and_then(|block| block.insts.get(occurrence.inst_index))
                .is_some_and(|inst| {
                    inst.opcode.operand_role(occurrence.operand_index) == Some(OperandRole::Use)
                })
        })
        .collect()
}

fn has_unique_vreg_definition(
    function: &MachineFunction,
    occurrences: &[Vec<OperandOccurrence>],
    def_block: MachineBlockId,
    def_index: usize,
    dst: MachineVRegId,
) -> bool {
    occurrences
        .get(dst.raw() as usize)
        .into_iter()
        .flatten()
        .filter(|occurrence| {
            function
                .blocks
                .get(occurrence.block)
                .and_then(|block| block.insts.get(occurrence.inst_index))
                .is_some_and(|inst| {
                    inst.opcode.operand_role(occurrence.operand_index) == Some(OperandRole::Def)
                })
        })
        .all(|occurrence| {
            occurrence.block == def_block
                && occurrence.inst_index == def_index
                && occurrence.operand_index == 0
        })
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
    use crate::codegen::riscv::machine::target::{A0, ZERO};
    use crate::hir::types::ScalarType;
    use crate::mir::MirType;

    use super::*;

    fn global(symbol: u32, init: GlobalInit) -> LirGlobal {
        LirGlobal {
            symbol: SymbolId::from_raw(symbol),
            ty: MirType::I32,
            object: None,
            layout: None,
            init,
            compiler_internal: false,
        }
    }

    fn test_layout(globals: &[LirGlobal]) -> GlobalAddressLayout {
        match GlobalAddressLayout::new(globals) {
            Ok(layout) => layout,
            Err(error) => {
                assert!(false, "global address layout failed: {error}");
                GlobalAddressLayout::default()
            }
        }
    }

    fn append_global_load(function: &mut MachineFunction, symbol: u32) {
        append_global_load_in_block(function, function.entry, symbol);
    }

    fn append_global_load_in_block(
        function: &mut MachineFunction,
        block: MachineBlockId,
        symbol: u32,
    ) {
        let address = function.add_vreg(
            RegClass::Int,
            Some(MirType::Pointer {
                pointee: ScalarType::I32,
            }),
            None,
        );
        let value = function.add_vreg(RegClass::Int, Some(MirType::I32), None);
        function.append_inst(
            block,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadAddress),
                vec![
                    MachineOperand::reg(MachineReg::virt(address)),
                    MachineOperand::Symbol(SymbolId::from_raw(symbol)),
                ],
            ),
        );
        function.append_inst(
            block,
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

    fn append_global_address_use_in_block(
        function: &mut MachineFunction,
        block: MachineBlockId,
        symbol: u32,
    ) {
        let address = function.add_vreg(
            RegClass::Int,
            Some(MirType::Pointer {
                pointee: ScalarType::I32,
            }),
            None,
        );
        let adjusted = function.add_vreg(
            RegClass::Int,
            Some(MirType::Pointer {
                pointee: ScalarType::I32,
            }),
            None,
        );
        function.append_inst(
            block,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadAddress),
                vec![
                    MachineOperand::reg(MachineReg::virt(address)),
                    MachineOperand::Symbol(SymbolId::from_raw(symbol)),
                ],
            ),
        );
        function.append_inst(
            block,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Addi),
                vec![
                    MachineOperand::reg(MachineReg::virt(adjusted)),
                    MachineOperand::reg(MachineReg::virt(address)),
                    MachineOperand::imm(4),
                ],
            ),
        );
    }

    fn zero_jump(target: MachineBlockId) -> MachineInst {
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Jal),
            vec![
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::block(target),
            ],
        )
    }

    fn nonzero_branch(target: MachineBlockId) -> MachineInst {
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Bne),
            vec![
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::block(target),
            ],
        )
    }

    fn guarded_self_loop(name: &str) -> (MachineFunction, MachineBlockId, MachineBlockId) {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), name);
        let header = function.append_block(Some("loop.header".to_string()));
        let exit = function.append_block(Some("exit".to_string()));
        function.append_inst(function.entry, nonzero_branch(exit));
        function.append_inst(function.entry, zero_jump(header));
        function.append_inst(
            exit,
            MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::Return), Vec::new()),
        );
        (function, header, exit)
    }

    fn finish_self_loop(
        function: &mut MachineFunction,
        header: MachineBlockId,
        exit: MachineBlockId,
    ) {
        function.append_inst(header, nonzero_branch(header));
        function.append_inst(header, zero_jump(exit));
    }

    fn append_global_address(function: &mut MachineFunction, symbol: u32) {
        let address = function.add_vreg(
            RegClass::Int,
            Some(MirType::Pointer {
                pointee: ScalarType::I32,
            }),
            None,
        );
        function.append_inst(
            function.entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadAddress),
                vec![
                    MachineOperand::reg(MachineReg::virt(address)),
                    MachineOperand::Symbol(SymbolId::from_raw(symbol)),
                ],
            ),
        );
    }

    #[test]
    fn shares_profitable_nearby_globals_at_the_common_dominator() {
        let layout = test_layout(&[global(1, GlobalInit::Zero), global(2, GlobalInit::Zero)]);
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
    fn reuses_same_global_address_within_one_call_free_block() {
        let layout = test_layout(&[global(1, GlobalInit::Zero)]);
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "local");
        for _ in 0..3 {
            append_global_address(&mut function, 1);
        }

        let (stats, baseline) = share_block_local_global_addresses(&mut function, &layout);

        assert!(baseline.is_some());
        assert_eq!(stats.block_local_addresses_reused, 2);
        let Some(block) = function.blocks.get(function.entry) else {
            assert!(false, "entry block must remain present");
            return;
        };
        assert_eq!(
            block
                .insts
                .iter()
                .filter(|inst| inst.opcode == MachineOpcode::Pseudo(PseudoOpcode::LoadAddress))
                .count(),
            1
        );
        assert_eq!(
            block
                .insts
                .iter()
                .filter(|inst| inst.opcode == MachineOpcode::Pseudo(PseudoOpcode::Copy))
                .count(),
            2
        );
    }

    #[test]
    fn block_local_address_reuse_stops_at_calls() {
        let layout = test_layout(&[global(1, GlobalInit::Zero)]);
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "call_barrier");
        append_global_address(&mut function, 1);
        let entry = function.entry;
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::Call),
                vec![MachineOperand::Symbol(SymbolId::from_raw(2))],
            ),
        );
        append_global_address(&mut function, 1);

        let (stats, baseline) = share_block_local_global_addresses(&mut function, &layout);

        assert!(baseline.is_none());
        assert_eq!(stats.block_local_addresses_reused, 0);
        assert_eq!(
            function
                .blocks
                .get(entry)
                .map(|block| {
                    block
                        .insts
                        .iter()
                        .filter(|inst| {
                            inst.opcode == MachineOpcode::Pseudo(PseudoOpcode::LoadAddress)
                        })
                        .count()
                })
                .unwrap_or_default(),
            2
        );
    }

    #[test]
    fn block_local_address_reuse_leaves_direct_memory_folds_available() {
        let layout = test_layout(&[global(1, GlobalInit::Zero)]);
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "direct");
        append_global_load(&mut function, 1);
        append_global_load(&mut function, 1);

        let (stats, baseline) = share_block_local_global_addresses(&mut function, &layout);

        assert!(baseline.is_none());
        assert_eq!(stats.block_local_addresses_reused, 0);
    }

    #[test]
    fn rejects_small_or_cross_section_cohorts_without_mutation() {
        let layout = test_layout(&[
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

    #[test]
    fn shares_localized_same_symbol_addresses_inside_a_guarded_natural_loop() {
        let layout = test_layout(&[global(1, GlobalInit::Zero)]);
        let (mut function, header, exit) = guarded_self_loop("natural_direct");
        append_global_load_in_block(&mut function, header, 1);
        append_global_load_in_block(&mut function, header, 1);
        finish_self_loop(&mut function, header, exit);
        let localized = localize_owned_global_addresses(&mut function, &layout);

        let (stats, baseline) = share_natural_loop_global_addresses(&mut function, &layout);

        assert_eq!(localized.localized_addresses, 2);
        assert!(baseline.is_some());
        assert_eq!(stats.loop_anchors_created, 1);
        assert_eq!(stats.direct_accesses_folded, 2);
        assert_eq!(stats.estimated_address_instructions_saved, 2);
        assert_eq!(
            function
                .blocks
                .get(header)
                .map(|block| {
                    block
                        .insts
                        .iter()
                        .filter(|inst| {
                            inst.opcode == MachineOpcode::Pseudo(PseudoOpcode::LoadAddress)
                        })
                        .count()
                })
                .unwrap_or_default(),
            0
        );
        let preheader = function.entry;
        let Some(preheader_data) = function.blocks.get(preheader) else {
            assert!(false, "preheader must remain present");
            return;
        };
        assert!(matches!(
            preheader_data.insts.get(preheader_data.insts.len().saturating_sub(2)),
            Some(MachineInst {
                opcode: MachineOpcode::Pseudo(PseudoOpcode::LoadAddress),
                operands,
                ..
            }) if matches!(operands.get(1), Some(MachineOperand::Label(label)) if label == ".L_starlight_global_1")
        ));
    }

    #[test]
    fn rewrites_non_direct_loop_address_uses_to_the_anchor() {
        let layout = test_layout(&[global(1, GlobalInit::Zero)]);
        let (mut function, header, exit) = guarded_self_loop("natural_copy");
        for _ in 0..4 {
            append_global_address_use_in_block(&mut function, header, 1);
        }
        finish_self_loop(&mut function, header, exit);

        let (stats, baseline) = share_natural_loop_global_addresses(&mut function, &layout);

        assert!(baseline.is_some());
        assert_eq!(stats.loop_anchors_created, 1);
        assert_eq!(stats.rebased_addresses, 3);
        assert_eq!(stats.estimated_address_instructions_saved, 6);
        assert_eq!(
            function
                .blocks
                .get(header)
                .map(|block| {
                    block
                        .insts
                        .iter()
                        .filter(|inst| inst.opcode == MachineOpcode::Pseudo(PseudoOpcode::Copy))
                        .count()
                })
                .unwrap_or_default(),
            0
        );
    }

    #[test]
    fn rejects_same_symbol_loop_reuse_across_a_call() {
        let layout = test_layout(&[global(1, GlobalInit::Zero)]);
        let (mut function, header, exit) = guarded_self_loop("natural_call");
        append_global_load_in_block(&mut function, header, 1);
        function.append_inst(
            header,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::Call),
                vec![MachineOperand::Symbol(SymbolId::from_raw(9))],
            ),
        );
        append_global_load_in_block(&mut function, header, 1);
        finish_self_loop(&mut function, header, exit);
        let before = function.clone();

        let (stats, baseline) = share_natural_loop_global_addresses(&mut function, &layout);

        assert!(baseline.is_none());
        assert_eq!(stats.loop_anchors_created, 0);
        assert!(stats.rejected_call > 0);
        assert_eq!(
            function
                .blocks
                .iter()
                .map(|(_, block)| block.insts.clone())
                .collect::<Vec<_>>(),
            before
                .blocks
                .iter()
                .map(|(_, block)| block.insts.clone())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn hoists_a_single_backedge_dominating_loop_address() {
        let layout = test_layout(&[global(1, GlobalInit::Zero)]);
        let (mut function, header, exit) = guarded_self_loop("natural_single");
        append_global_load_in_block(&mut function, header, 1);
        finish_self_loop(&mut function, header, exit);

        let (stats, baseline) = share_natural_loop_global_addresses(&mut function, &layout);

        assert!(baseline.is_some());
        assert_eq!(stats.loop_anchors_created, 1);
        assert_eq!(stats.estimated_address_instructions_saved, 2);
        assert_eq!(
            function
                .blocks
                .get(header)
                .map(|block| {
                    block
                        .insts
                        .iter()
                        .filter(|inst| {
                            inst.opcode == MachineOpcode::Pseudo(PseudoOpcode::LoadAddress)
                        })
                        .count()
                })
                .unwrap_or_default(),
            0
        );
        let Some(preheader) = function.blocks.get(function.entry) else {
            assert!(false, "preheader must remain present");
            return;
        };
        let guard = preheader
            .insts
            .iter()
            .position(|inst| inst.opcode == MachineOpcode::Rv(RvOpcode::Bne));
        let anchor = preheader
            .insts
            .iter()
            .position(|inst| inst.opcode == MachineOpcode::Pseudo(PseudoOpcode::LoadAddress));
        let jump = preheader
            .insts
            .iter()
            .position(|inst| inst.opcode == MachineOpcode::Rv(RvOpcode::Jal));
        assert!(matches!((guard, anchor, jump), (Some(g), Some(a), Some(j)) if g < a && a < j));
    }

    #[test]
    fn rejects_a_single_conditional_address_that_does_not_dominate_the_latch() {
        let layout = test_layout(&[global(1, GlobalInit::Zero)]);
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "conditional_single");
        let header = function.append_block(Some("loop.header".to_string()));
        let with_address = function.append_block(Some("loop.with_address".to_string()));
        let latch = function.append_block(Some("loop.latch".to_string()));
        let exit = function.append_block(Some("exit".to_string()));
        function.append_inst(function.entry, nonzero_branch(exit));
        function.append_inst(function.entry, zero_jump(header));
        function.append_inst(header, nonzero_branch(with_address));
        function.append_inst(header, zero_jump(latch));
        append_global_load_in_block(&mut function, with_address, 1);
        function.append_inst(with_address, zero_jump(latch));
        function.append_inst(latch, nonzero_branch(header));
        function.append_inst(latch, zero_jump(exit));
        function.append_inst(
            exit,
            MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::Return), Vec::new()),
        );
        let before = function.clone();

        let (stats, baseline) = share_natural_loop_global_addresses(&mut function, &layout);

        assert!(baseline.is_none());
        assert_eq!(stats.loop_anchors_created, 0);
        assert!(stats.rejected_unprofitable > 0);
        assert_eq!(
            function
                .blocks
                .iter()
                .map(|(_, block)| block.insts.clone())
                .collect::<Vec<_>>(),
            before
                .blocks
                .iter()
                .map(|(_, block)| block.insts.clone())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn bounded_loop_address_batch_rejects_overlapping_nested_candidates() {
        let layout = test_layout(&[global(1, GlobalInit::Zero)]);
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "nested_overlap");
        let outer_header = function.append_block(Some("outer.header".to_string()));
        let inner_preheader = function.append_block(Some("inner.preheader".to_string()));
        let inner_header = function.append_block(Some("inner.header".to_string()));
        let outer_latch = function.append_block(Some("outer.latch".to_string()));
        let exit = function.append_block(Some("exit".to_string()));
        function.append_inst(function.entry, nonzero_branch(exit));
        function.append_inst(function.entry, zero_jump(outer_header));
        function.append_inst(outer_header, zero_jump(inner_preheader));
        function.append_inst(inner_preheader, nonzero_branch(outer_latch));
        function.append_inst(inner_preheader, zero_jump(inner_header));
        append_global_load_in_block(&mut function, inner_header, 1);
        function.append_inst(inner_header, nonzero_branch(inner_header));
        function.append_inst(inner_header, zero_jump(outer_latch));
        function.append_inst(outer_latch, nonzero_branch(outer_header));
        function.append_inst(outer_latch, zero_jump(exit));
        function.append_inst(
            exit,
            MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::Return), Vec::new()),
        );

        let (stats, baseline) =
            share_bounded_natural_loop_global_addresses(&mut function, &layout, 2);

        assert!(baseline.is_some());
        assert_eq!(stats.loop_candidates_seen, 2);
        assert_eq!(stats.loop_anchors_created, 1);
        assert_eq!(
            function
                .blocks
                .iter()
                .flat_map(|(_, block)| block.insts.iter())
                .filter(|inst| { inst.opcode == MachineOpcode::Pseudo(PseudoOpcode::LoadAddress) })
                .count(),
            1
        );
    }

    #[test]
    fn rejects_natural_loop_without_an_outside_preheader() {
        let layout = test_layout(&[global(1, GlobalInit::Zero)]);
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "natural_two_entries");
        let entry = function.entry;
        let left = function.append_block(Some("left".to_string()));
        let right = function.append_block(Some("right".to_string()));
        let header = function.append_block(Some("loop.header".to_string()));
        let exit = function.append_block(Some("exit".to_string()));
        function.append_inst(entry, nonzero_branch(left));
        function.append_inst(entry, zero_jump(right));
        function.append_inst(left, zero_jump(header));
        function.append_inst(right, zero_jump(header));
        append_global_load_in_block(&mut function, header, 1);
        append_global_load_in_block(&mut function, header, 1);
        finish_self_loop(&mut function, header, exit);
        function.append_inst(
            exit,
            MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::Return), Vec::new()),
        );
        let before = function.clone();

        let (stats, baseline) = share_natural_loop_global_addresses(&mut function, &layout);

        assert!(baseline.is_none());
        assert_eq!(stats.loop_anchors_created, 0);
        assert!(stats.rejected_preheader > 0);
        assert_eq!(
            function
                .blocks
                .iter()
                .map(|(_, block)| block.insts.clone())
                .collect::<Vec<_>>(),
            before
                .blocks
                .iter()
                .map(|(_, block)| block.insts.clone())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn rejects_unowned_loop_address_without_mutation() {
        let layout = test_layout(&[global(1, GlobalInit::Zero)]);
        let (mut function, header, exit) = guarded_self_loop("natural_unowned");
        append_global_load_in_block(&mut function, header, 9);
        append_global_load_in_block(&mut function, header, 9);
        finish_self_loop(&mut function, header, exit);
        let before = function.clone();

        let (stats, baseline) = share_natural_loop_global_addresses(&mut function, &layout);

        assert!(baseline.is_none());
        assert_eq!(stats.loop_anchors_created, 0);
        assert_eq!(
            function
                .blocks
                .iter()
                .map(|(_, block)| block.insts.clone())
                .collect::<Vec<_>>(),
            before
                .blocks
                .iter()
                .map(|(_, block)| block.insts.clone())
                .collect::<Vec<_>>()
        );
    }
}
