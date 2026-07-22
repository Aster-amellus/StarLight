use std::collections::{BTreeMap, BTreeSet};

use crate::codegen::riscv::asm::align_to;
use crate::hir::symbol::SymbolId;
use crate::hir::tree::GlobalInit;
use crate::lir::LirGlobal;

use super::frame::{MachineCfgFacts, machine_cfg_matches_explicit_successors};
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
// PERF: Regional placement computes exact Machine dominators with set
// intersections. Keep that compile-time work bounded; larger functions retain
// the already-safe entry placement and its post-RA transaction.
const MAX_LOOP_SCOPE_BLOCKS: usize = 512;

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
    pub loop_scoped_anchors: usize,
    pub direct_accesses_folded: usize,
    pub rebased_addresses: usize,
    pub estimated_address_instructions_saved: usize,
    pub loop_scope_members_pruned: usize,
    pub rejected_unowned_addresses: usize,
    pub rejected_single_symbol: usize,
    pub rejected_out_of_range: usize,
    pub rejected_unprofitable: usize,
    pub rejected_direct_offset: usize,
    pub rejected_alternative_bases: usize,
    pub rejected_complexity: usize,
    pub rejected_incomplete_cfg: usize,
    pub rejected_loop_scope_cfg: usize,
    pub rejected_loop_scope_call: usize,
    pub rejected_loop_scope_complexity: usize,
}

impl GlobalAnchorStats {
    pub fn add(&mut self, other: &Self) {
        self.localized_addresses += other.localized_addresses;
        self.anchors_created += other.anchors_created;
        self.loop_scoped_anchors += other.loop_scoped_anchors;
        self.direct_accesses_folded += other.direct_accesses_folded;
        self.rebased_addresses += other.rebased_addresses;
        self.estimated_address_instructions_saved += other.estimated_address_instructions_saved;
        self.loop_scope_members_pruned += other.loop_scope_members_pruned;
        self.rejected_unowned_addresses += other.rejected_unowned_addresses;
        self.rejected_single_symbol += other.rejected_single_symbol;
        self.rejected_out_of_range += other.rejected_out_of_range;
        self.rejected_unprofitable += other.rejected_unprofitable;
        self.rejected_direct_offset += other.rejected_direct_offset;
        self.rejected_alternative_bases += other.rejected_alternative_bases;
        self.rejected_complexity += other.rejected_complexity;
        self.rejected_incomplete_cfg += other.rejected_incomplete_cfg;
        self.rejected_loop_scope_cfg += other.rejected_loop_scope_cfg;
        self.rejected_loop_scope_call += other.rejected_loop_scope_call;
        self.rejected_loop_scope_complexity += other.rejected_loop_scope_complexity;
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

#[derive(Debug, Clone, Copy)]
enum AnchorInsertion {
    Entry,
    LoopPreheader(MachineBlockId),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LoopScopeRejection {
    Cfg,
    Call,
    Complexity,
}

#[derive(Debug, Clone)]
struct NaturalLoopRegion {
    preheader: MachineBlockId,
    blocks: BTreeSet<MachineBlockId>,
}

#[derive(Debug, Clone)]
struct LoopAnchorPlan {
    candidate: AnchorCandidate,
    preheader: MachineBlockId,
    region_size: usize,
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
    let Some(mut candidate) = choose_candidate(&address_defs, layout, &mut stats) else {
        return (stats, None);
    };
    // An entry anchor can be live through every block in the function. Refuse
    // the rewrite when liveness/RA cannot see all explicit branch edges;
    // otherwise a sparse switch could assign the anchor over a hidden use.
    if !machine_cfg_matches_explicit_successors(function) {
        stats.rejected_incomplete_cfg += 1;
        return (stats, None);
    }
    let insertion = match plan_anchor_insertion(function, &address_defs, &candidate, layout) {
        Ok(plan) => {
            stats.loop_scope_members_pruned += candidate
                .members
                .len()
                .saturating_sub(plan.candidate.members.len());
            candidate = plan.candidate;
            AnchorInsertion::LoopPreheader(plan.preheader)
        }
        Err(rejection) => {
            match rejection {
                LoopScopeRejection::Cfg => stats.rejected_loop_scope_cfg += 1,
                LoopScopeRejection::Call => stats.rejected_loop_scope_call += 1,
                LoopScopeRejection::Complexity => {
                    stats.rejected_loop_scope_complexity += 1;
                }
            }
            AnchorInsertion::Entry
        }
    };
    let Some(base_address) = layout.get(candidate.base) else {
        return (stats, None);
    };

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
    let inserted = match insertion {
        AnchorInsertion::Entry => function
            .blocks
            .get_mut(function.entry)
            .is_some_and(|entry| {
                entry.insts.insert(0, anchor_inst);
                true
            }),
        AnchorInsertion::LoopPreheader(block) => {
            function.blocks.get_mut(block).is_some_and(|preheader| {
                // Direct folding may have deleted an address definition from
                // this preheader. Recompute the boundary after those deletes
                // so the seed can never drift past its terminal jump.
                let Some(inst_index) = terminal_insertion_index(preheader) else {
                    return false;
                };
                // PERF: Seed the shared base once on the unique loop-entry
                // edge. Inserting immediately before the terminal jump keeps
                // preheader copies/definitions in order while avoiding every
                // repeated `lla` in the call-free loop.
                preheader.insts.insert(inst_index, anchor_inst);
                true
            })
        }
    };
    if !inserted {
        *function = baseline;
        return (stats, None);
    }
    stats.anchors_created = 1;
    stats.loop_scoped_anchors = usize::from(matches!(insertion, AnchorInsertion::LoopPreheader(_)));
    stats.estimated_address_instructions_saved = candidate.savings;
    (stats, Some(baseline))
}

fn plan_anchor_insertion(
    function: &MachineFunction,
    defs: &[AddressDef],
    candidate: &AnchorCandidate,
    layout: &GlobalAddressLayout,
) -> Result<LoopAnchorPlan, LoopScopeRejection> {
    if function.blocks.len() > MAX_LOOP_SCOPE_BLOCKS {
        return Err(LoopScopeRejection::Complexity);
    }
    let base_address = layout.get(candidate.base).ok_or(LoopScopeRejection::Cfg)?;
    let use_blocks =
        anchor_use_blocks(defs, candidate, layout, base_address).ok_or(LoopScopeRejection::Cfg)?;
    if use_blocks.is_empty() {
        return Err(LoopScopeRejection::Cfg);
    }

    // Reuse the same bounded CFG model as frame placement. Its constructor
    // rejects sparse branch bundles that `MachineFunction::block_successors`
    // cannot represent, preventing a falsely optimistic dominance proof.
    let cfg = MachineCfgFacts::new(function).ok_or(LoopScopeRejection::Cfg)?;
    if use_blocks
        .iter()
        .any(|block| !cfg.reachable_blocks().any(|reachable| reachable == *block))
    {
        return Err(LoopScopeRejection::Cfg);
    }
    let regions = collect_strict_natural_loop_regions(function, &cfg);
    let full_rejection = match common_loop_preheader(function, &regions, &use_blocks) {
        Ok(preheader) => {
            let region_size = regions
                .iter()
                .filter(|region| region.preheader == preheader)
                .map(|region| region.blocks.len())
                .max()
                .unwrap_or_default();
            return Ok(LoopAnchorPlan {
                candidate: candidate.clone(),
                preheader,
                region_size,
            });
        }
        Err(rejection) => rejection,
    };

    // PERF: A cold or outer-scope global must not force an otherwise hot
    // same-section cohort to use a function-entry anchor. Refine the already
    // selected cohort once by strict natural-loop scope, retain symbols only
    // when every rewritten address use is inside that scope, and recompute the
    // exact static saving. Excluded symbols keep their independent `lla`.
    choose_regional_subset(function, defs, candidate, layout, base_address, &regions)
        .ok_or(full_rejection)
}

fn collect_strict_natural_loop_regions(
    function: &MachineFunction,
    cfg: &MachineCfgFacts,
) -> Vec<NaturalLoopRegion> {
    let mut backedges = BTreeMap::<MachineBlockId, Vec<MachineBlockId>>::new();
    for latch in cfg.reachable_blocks() {
        for header in cfg.successors(latch) {
            if cfg.dominates(*header, latch) {
                let header_backedges = backedges.entry(*header).or_default();
                if !header_backedges.contains(&latch) {
                    header_backedges.push(latch);
                }
            }
        }
    }
    let mut regions = Vec::new();
    for (header, latches) in backedges {
        let [latch] = latches.as_slice() else {
            continue;
        };
        let Some(region) = strict_natural_loop_region(function, cfg, header, *latch) else {
            continue;
        };
        regions.push(region);
    }
    regions
}

fn common_loop_preheader(
    function: &MachineFunction,
    regions: &[NaturalLoopRegion],
    use_blocks: &BTreeSet<MachineBlockId>,
) -> Result<MachineBlockId, LoopScopeRejection> {
    let mut common_regions = Vec::<&NaturalLoopRegion>::new();
    let mut common_loop_had_call = false;
    for region in regions {
        if !use_blocks.iter().all(|block| region.blocks.contains(block)) {
            continue;
        }
        if region_has_call(function, region) {
            common_loop_had_call = true;
            continue;
        }
        common_regions.push(region);
    }

    if common_regions.is_empty() {
        return Err(if common_loop_had_call {
            LoopScopeRejection::Call
        } else {
            LoopScopeRejection::Cfg
        });
    }

    // Reducible nested loops have a unique region containing every narrower
    // candidate. Refuse incomparable common loops instead of guessing which
    // preheader executes less often.
    let mut outermost = common_regions.iter().filter(|candidate| {
        common_regions
            .iter()
            .all(|other| other.blocks.is_subset(&candidate.blocks))
    });
    let Some(region) = outermost.next() else {
        return Err(LoopScopeRejection::Cfg);
    };
    if outermost.next().is_some() {
        return Err(LoopScopeRejection::Cfg);
    }
    let preheader = function
        .blocks
        .get(region.preheader)
        .ok_or(LoopScopeRejection::Cfg)?;
    terminal_insertion_index(preheader).ok_or(LoopScopeRejection::Cfg)?;
    Ok(region.preheader)
}

fn region_has_call(function: &MachineFunction, region: &NaturalLoopRegion) -> bool {
    region.blocks.iter().any(|block| {
        function
            .blocks
            .get(*block)
            .is_some_and(|block| block.insts.iter().any(MachineInst::is_call))
    })
}

fn choose_regional_subset(
    function: &MachineFunction,
    defs: &[AddressDef],
    candidate: &AnchorCandidate,
    layout: &GlobalAddressLayout,
    base_address: &GlobalAddress,
    regions: &[NaturalLoopRegion],
) -> Option<LoopAnchorPlan> {
    let use_blocks = anchor_use_blocks_by_symbol(defs, candidate, layout, base_address)?;
    let mut plans = Vec::new();
    for region in regions {
        if region_has_call(function, region)
            || function
                .blocks
                .get(region.preheader)
                .and_then(terminal_insertion_index)
                .is_none()
        {
            continue;
        }
        let members = use_blocks
            .iter()
            .filter(|(_, blocks)| blocks.iter().all(|block| region.blocks.contains(block)))
            .map(|(symbol, _)| *symbol)
            .collect::<BTreeSet<_>>();
        if members == candidate.members {
            continue;
        }
        let Some(regional) = score_candidate_members(candidate.base, members, defs, layout) else {
            continue;
        };
        plans.push(LoopAnchorPlan {
            candidate: regional,
            preheader: region.preheader,
            region_size: region.blocks.len(),
        });
    }
    plans.sort_by(|lhs, rhs| {
        rhs.candidate
            .savings
            .cmp(&lhs.candidate.savings)
            .then_with(|| rhs.candidate.foldable.cmp(&lhs.candidate.foldable))
            .then_with(|| {
                rhs.candidate
                    .members
                    .len()
                    .cmp(&lhs.candidate.members.len())
            })
            // For the same static rewrite, the outer preheader executes no
            // more often than a nested one and keeps the anchor available to
            // the whole accepted region.
            .then_with(|| rhs.region_size.cmp(&lhs.region_size))
            .then_with(|| lhs.preheader.raw().cmp(&rhs.preheader.raw()))
    });
    plans.into_iter().next()
}

fn anchor_use_blocks(
    defs: &[AddressDef],
    candidate: &AnchorCandidate,
    layout: &GlobalAddressLayout,
    base_address: &GlobalAddress,
) -> Option<BTreeSet<MachineBlockId>> {
    let mut blocks = BTreeSet::new();
    for address_def in defs
        .iter()
        .filter(|address| candidate.members.contains(&address.symbol.raw()))
    {
        let address = layout.get(address_def.symbol)?;
        let delta = address.offset - base_address.offset;
        let block = address_def
            .direct_use
            .filter(|direct| is_imm12(direct.offset + delta))
            .map_or(address_def.block, |direct| direct.block);
        blocks.insert(block);
    }
    Some(blocks)
}

fn anchor_use_blocks_by_symbol(
    defs: &[AddressDef],
    candidate: &AnchorCandidate,
    layout: &GlobalAddressLayout,
    base_address: &GlobalAddress,
) -> Option<BTreeMap<u32, BTreeSet<MachineBlockId>>> {
    let mut blocks = BTreeMap::<u32, BTreeSet<MachineBlockId>>::new();
    for address_def in defs
        .iter()
        .filter(|address| candidate.members.contains(&address.symbol.raw()))
    {
        let address = layout.get(address_def.symbol)?;
        let delta = address.offset - base_address.offset;
        let block = address_def
            .direct_use
            .filter(|direct| is_imm12(direct.offset + delta))
            .map_or(address_def.block, |direct| direct.block);
        blocks
            .entry(address_def.symbol.raw())
            .or_default()
            .insert(block);
    }
    Some(blocks)
}

fn strict_natural_loop_region(
    function: &MachineFunction,
    cfg: &MachineCfgFacts,
    header: MachineBlockId,
    latch: MachineBlockId,
) -> Option<NaturalLoopRegion> {
    let mut blocks = BTreeSet::from([header, latch]);
    let mut worklist = vec![latch];
    while let Some(block) = worklist.pop() {
        for predecessor in cfg.predecessors(block) {
            if *predecessor == header || blocks.contains(predecessor) {
                continue;
            }
            if !cfg.dominates(header, *predecessor) {
                return None;
            }
            blocks.insert(*predecessor);
            worklist.push(*predecessor);
        }
    }

    if blocks.iter().any(|block| !cfg.dominates(header, *block)) {
        return None;
    }
    let header_predecessors = cfg.predecessors(header);
    let inside = header_predecessors
        .iter()
        .filter(|predecessor| blocks.contains(predecessor))
        .copied()
        .collect::<Vec<_>>();
    let outside = header_predecessors
        .iter()
        .filter(|predecessor| !blocks.contains(predecessor))
        .copied()
        .collect::<Vec<_>>();
    if inside.as_slice() != [latch] {
        return None;
    }
    let [preheader] = outside.as_slice() else {
        return None;
    };
    if cfg.successors(*preheader) != [header] {
        return None;
    }

    // Header dominance plus the reverse predecessor closure above proves that
    // no non-header block has a side entry. Requiring a unique outside edge
    // gives one point that executes before every accepted anchor use.
    if function.blocks.get(*preheader).is_none() {
        return None;
    }
    Some(NaturalLoopRegion {
        preheader: *preheader,
        blocks,
    })
}

fn terminal_insertion_index(block: &super::MachineBlock) -> Option<usize> {
    let mut index = block.insts.len();
    while index != 0 && block.insts[index - 1].is_branch() {
        index -= 1;
    }
    (index != block.insts.len()).then_some(index)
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
        let Some(candidate) = score_candidate_members(*base, members, defs, layout) else {
            stats.rejected_unprofitable += 1;
            continue;
        };
        candidates.push(candidate);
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

fn score_candidate_members(
    base: SymbolId,
    members: BTreeSet<u32>,
    defs: &[AddressDef],
    layout: &GlobalAddressLayout,
) -> Option<AnchorCandidate> {
    if members.len() < 2 {
        return None;
    }
    let base_address = layout.get(base)?;
    let mut gross_savings = 0usize;
    let mut foldable = 0usize;
    for address_def in defs
        .iter()
        .filter(|address| members.contains(&address.symbol.raw()))
    {
        let address = layout.get(address_def.symbol)?;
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
    (savings >= MIN_ANCHOR_SAVINGS).then_some(AnchorCandidate {
        base,
        members,
        savings,
        foldable,
    })
}

fn is_imm12(value: i64) -> bool {
    (-2048..=2047).contains(&value)
}

#[cfg(test)]
mod tests {
    use crate::codegen::riscv::machine::target::{A0, A1, ZERO};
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

    fn jump(target: MachineBlockId) -> MachineInst {
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Jal),
            vec![
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::block(target),
            ],
        )
    }

    fn append_global_load(
        function: &mut MachineFunction,
        def_block: MachineBlockId,
        use_block: MachineBlockId,
        symbol: u32,
    ) {
        let address = function.add_vreg(RegClass::Int, None, None);
        let value = function.add_vreg(RegClass::Int, Some(MirType::I32), None);
        function.append_inst(
            def_block,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadAddress),
                vec![
                    MachineOperand::reg(MachineReg::virt(address)),
                    MachineOperand::Symbol(SymbolId::from_raw(symbol)),
                ],
            ),
        );
        function.append_inst(
            use_block,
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

    fn insert_global_load_before_terminal(
        function: &mut MachineFunction,
        block: MachineBlockId,
        symbol: u32,
    ) -> bool {
        let address = function.add_vreg(RegClass::Int, None, None);
        let value = function.add_vreg(RegClass::Int, Some(MirType::I32), None);
        let Some(block) = function.blocks.get_mut(block) else {
            return false;
        };
        let Some(index) = terminal_insertion_index(block) else {
            return false;
        };
        block.insts.insert(
            index,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadAddress),
                vec![
                    MachineOperand::reg(MachineReg::virt(address)),
                    MachineOperand::Symbol(SymbolId::from_raw(symbol)),
                ],
            ),
        );
        block.insts.insert(
            index + 1,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Lw),
                vec![
                    MachineOperand::reg(MachineReg::virt(value)),
                    MachineOperand::reg(MachineReg::virt(address)),
                    MachineOperand::imm(0),
                ],
            ),
        );
        true
    }

    fn loop_anchor_fixture(
        side_entry: bool,
        loop_call: bool,
        cross_block_defs: bool,
    ) -> (MachineFunction, MachineBlockId) {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "anchor_loop");
        let entry = function.entry;
        let preheader = function.append_block(Some("preheader".to_string()));
        let header = function.append_block(Some("header".to_string()));
        let body = function.append_block(Some("body".to_string()));
        let exit = function.append_block(Some("exit".to_string()));

        if side_entry {
            let bypass = function.append_block(Some("bypass".to_string()));
            function.append_inst(
                entry,
                MachineInst::new(
                    MachineOpcode::Rv(RvOpcode::Bne),
                    vec![
                        MachineOperand::reg(MachineReg::phys(A0)),
                        MachineOperand::reg(MachineReg::phys(A1)),
                        MachineOperand::block(preheader),
                    ],
                ),
            );
            function.append_inst(entry, jump(bypass));
            function.append_inst(bypass, jump(body));
        } else {
            function.append_inst(entry, jump(preheader));
        }

        let marker = function.add_vreg(RegClass::Int, Some(MirType::I32), None);
        function.append_inst(
            preheader,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(marker)),
                    MachineOperand::imm(7),
                ],
            ),
        );
        if cross_block_defs {
            for symbol in 1..=3 {
                append_global_load(&mut function, preheader, body, symbol);
            }
        }
        function.append_inst(preheader, jump(header));
        function.append_inst(
            header,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Bne),
                vec![
                    MachineOperand::reg(MachineReg::phys(A0)),
                    MachineOperand::reg(MachineReg::phys(A1)),
                    MachineOperand::block(body),
                ],
            ),
        );
        function.append_inst(header, jump(exit));
        if !cross_block_defs {
            for symbol in 1..=3 {
                append_global_load(&mut function, body, body, symbol);
            }
        }
        if loop_call {
            function.append_inst(
                body,
                MachineInst::new(
                    MachineOpcode::Pseudo(PseudoOpcode::Call),
                    vec![MachineOperand::Symbol(SymbolId::from_raw(99))],
                ),
            );
        }
        function.append_inst(body, jump(header));
        function.append_inst(
            exit,
            MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::Return), Vec::new()),
        );
        (function, preheader)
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

    #[test]
    fn shared_anchor_is_seeded_after_preheader_definitions() {
        let globals = (1..=3)
            .map(|symbol| zero_global(symbol, None))
            .collect::<Vec<_>>();
        let layout = GlobalAddressLayout::new(&globals);
        let (mut function, preheader) = loop_anchor_fixture(false, false, false);

        let (stats, baseline) = share_bounded_global_anchor(&mut function, &layout);

        assert!(baseline.is_some());
        assert_eq!(stats.loop_scoped_anchors, 1);
        assert_eq!(stats.loop_scope_members_pruned, 0);
        assert_eq!(stats.direct_accesses_folded, 3);
        let opcodes = function
            .blocks
            .get(preheader)
            .map(|block| {
                block
                    .insts
                    .iter()
                    .map(|inst| inst.opcode)
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        assert_eq!(
            opcodes,
            vec![
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                MachineOpcode::Pseudo(PseudoOpcode::LoadAddress),
                MachineOpcode::Rv(RvOpcode::Jal),
            ]
        );
    }

    #[test]
    fn shared_anchor_recomputes_preheader_boundary_after_folding_defs() {
        let globals = (1..=3)
            .map(|symbol| zero_global(symbol, None))
            .collect::<Vec<_>>();
        let layout = GlobalAddressLayout::new(&globals);
        let (mut function, preheader) = loop_anchor_fixture(false, false, true);

        let (stats, baseline) = share_bounded_global_anchor(&mut function, &layout);

        assert!(baseline.is_some());
        assert_eq!(stats.loop_scoped_anchors, 1);
        assert_eq!(stats.loop_scope_members_pruned, 0);
        assert_eq!(stats.direct_accesses_folded, 3);
        let opcodes = function
            .blocks
            .get(preheader)
            .map(|block| {
                block
                    .insts
                    .iter()
                    .map(|inst| inst.opcode)
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        // All three original definitions were removed from this block. The
        // replacement anchor must still precede, rather than follow, its jump.
        assert_eq!(
            opcodes,
            vec![
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                MachineOpcode::Pseudo(PseudoOpcode::LoadAddress),
                MachineOpcode::Rv(RvOpcode::Jal),
            ]
        );
    }

    #[test]
    fn shared_anchor_prunes_a_cold_member_outside_the_loop_scope() {
        let globals = (1..=4)
            .map(|symbol| zero_global(symbol, None))
            .collect::<Vec<_>>();
        let layout = GlobalAddressLayout::new(&globals);
        let (mut function, preheader) = loop_anchor_fixture(false, false, false);
        let exit = function
            .blocks
            .iter()
            .find_map(|(id, block)| (block.label.as_deref() == Some("exit")).then_some(id));
        assert!(exit.is_some_and(|exit| insert_global_load_before_terminal(
            &mut function,
            exit,
            4
        )));

        let (stats, baseline) = share_bounded_global_anchor(&mut function, &layout);

        assert!(baseline.is_some());
        assert_eq!(stats.loop_scoped_anchors, 1);
        assert_eq!(stats.loop_scope_members_pruned, 1);
        assert_eq!(stats.direct_accesses_folded, 3);
        assert_eq!(stats.rejected_loop_scope_cfg, 0);
        let preheader_addresses = function.blocks.get(preheader).map_or(0, |block| {
            block
                .insts
                .iter()
                .filter(|inst| inst.opcode == MachineOpcode::Pseudo(PseudoOpcode::LoadAddress))
                .count()
        });
        let cold_addresses = function
            .blocks
            .iter()
            .filter(|(_, block)| block.label.as_deref() == Some("exit"))
            .flat_map(|(_, block)| &block.insts)
            .filter(|inst| {
                inst.opcode == MachineOpcode::Pseudo(PseudoOpcode::LoadAddress)
                    && inst.operands.get(1) == Some(&MachineOperand::Symbol(SymbolId::from_raw(4)))
            })
            .count();
        assert_eq!(preheader_addresses, 1);
        assert_eq!(cold_addresses, 1);
    }

    #[test]
    fn shared_anchor_prunes_a_symbol_as_one_indivisible_member() {
        let globals = (1..=3)
            .map(|symbol| zero_global(symbol, None))
            .collect::<Vec<_>>();
        let layout = GlobalAddressLayout::new(&globals);
        let (mut function, preheader) = loop_anchor_fixture(false, false, false);
        let body = function
            .blocks
            .iter()
            .find_map(|(id, block)| (block.label.as_deref() == Some("body")).then_some(id));
        let exit = function
            .blocks
            .iter()
            .find_map(|(id, block)| (block.label.as_deref() == Some("exit")).then_some(id));
        assert!(body.is_some_and(|body| {
            insert_global_load_before_terminal(&mut function, body, 2)
                && insert_global_load_before_terminal(&mut function, body, 3)
        }));
        assert!(exit.is_some_and(|exit| insert_global_load_before_terminal(
            &mut function,
            exit,
            1
        )));

        let (stats, baseline) = share_bounded_global_anchor(&mut function, &layout);

        assert!(baseline.is_some());
        assert_eq!(stats.loop_scoped_anchors, 1);
        assert_eq!(stats.loop_scope_members_pruned, 1);
        assert_eq!(stats.direct_accesses_folded, 4);
        assert_eq!(stats.estimated_address_instructions_saved, 6);
        let retained_symbol_one = function
            .blocks
            .iter()
            .flat_map(|(_, block)| &block.insts)
            .filter(|inst| {
                inst.opcode == MachineOpcode::Pseudo(PseudoOpcode::LoadAddress)
                    && inst.operands.get(1) == Some(&MachineOperand::Symbol(SymbolId::from_raw(1)))
            })
            .count();
        // The symbol has one hot and one cold address definition. Rewriting
        // only the hot definition would leave a member with split ownership
        // and make later scope reasoning unsound, so both definitions stay.
        assert_eq!(retained_symbol_one, 2);

        let anchor = function
            .blocks
            .get(preheader)
            .and_then(|block| {
                block
                    .insts
                    .iter()
                    .find(|inst| inst.opcode == MachineOpcode::Pseudo(PseudoOpcode::LoadAddress))
            })
            .expect("regional anchor must be inserted in the loop preheader");
        assert_eq!(
            anchor.operands.get(1),
            Some(&MachineOperand::Label(".L_starlight_global_1".to_string()))
        );
        let Some(MachineOperand::Reg(anchor_reg)) = anchor.operands.first() else {
            panic!("regional anchor must define one register");
        };
        let mut folded_offsets = function
            .blocks
            .iter()
            .flat_map(|(_, block)| &block.insts)
            .filter_map(|inst| {
                (inst.opcode == MachineOpcode::Rv(RvOpcode::Lw)
                    && inst.operands.get(1) == Some(&MachineOperand::Reg(*anchor_reg)))
                .then(|| match inst.operands.get(2) {
                    Some(MachineOperand::Imm(offset)) => Some(*offset),
                    _ => None,
                })
                .flatten()
            })
            .collect::<Vec<_>>();
        folded_offsets.sort_unstable();
        // The chosen label may belong to the excluded symbol: layout still
        // proves the retained symbols are the same-section +4/+8 neighbors.
        assert_eq!(folded_offsets, vec![4, 4, 8, 8]);
    }

    #[test]
    fn shared_anchor_rejects_a_loop_side_entry() {
        let globals = (1..=3)
            .map(|symbol| zero_global(symbol, None))
            .collect::<Vec<_>>();
        let layout = GlobalAddressLayout::new(&globals);
        let (mut function, _) = loop_anchor_fixture(true, false, false);

        let (stats, baseline) = share_bounded_global_anchor(&mut function, &layout);

        assert!(baseline.is_some());
        assert_eq!(stats.loop_scoped_anchors, 0);
        assert_eq!(stats.rejected_loop_scope_cfg, 1);
        assert!(
            function
                .blocks
                .get(function.entry)
                .and_then(|block| block.insts.first())
                .is_some_and(|inst| {
                    inst.opcode == MachineOpcode::Pseudo(PseudoOpcode::LoadAddress)
                })
        );
    }

    #[test]
    fn shared_anchor_rejects_a_call_crossing_loop_scope() {
        let globals = (1..=3)
            .map(|symbol| zero_global(symbol, None))
            .collect::<Vec<_>>();
        let layout = GlobalAddressLayout::new(&globals);
        let (mut function, _) = loop_anchor_fixture(false, true, false);

        let (stats, baseline) = share_bounded_global_anchor(&mut function, &layout);

        assert!(baseline.is_some());
        assert_eq!(stats.loop_scoped_anchors, 0);
        assert_eq!(stats.rejected_loop_scope_call, 1);
    }

    #[test]
    fn shared_anchor_rejects_edges_hidden_from_machine_liveness() {
        let globals = (1..=3)
            .map(|symbol| zero_global(symbol, None))
            .collect::<Vec<_>>();
        let layout = GlobalAddressLayout::new(&globals);
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "sparse_cfg");
        let entry = function.entry;
        let hidden = function.append_block(Some("hidden".to_string()));
        let exit = function.append_block(Some("exit".to_string()));
        for symbol in 1..=3 {
            append_global_load(&mut function, entry, entry, symbol);
        }
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Bne),
                vec![
                    MachineOperand::reg(MachineReg::phys(A0)),
                    MachineOperand::reg(MachineReg::phys(A1)),
                    MachineOperand::block(hidden),
                ],
            ),
        );
        let separator = function.add_vreg(RegClass::Int, Some(MirType::I32), None);
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(separator)),
                    MachineOperand::imm(1),
                ],
            ),
        );
        function.append_inst(entry, jump(exit));
        function.append_inst(
            hidden,
            MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::Return), Vec::new()),
        );
        function.append_inst(
            exit,
            MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::Return), Vec::new()),
        );

        let (stats, baseline) = share_bounded_global_anchor(&mut function, &layout);

        assert!(baseline.is_none());
        assert_eq!(stats.anchors_created, 0);
        assert_eq!(stats.rejected_incomplete_cfg, 1);
        let retained_addresses = function
            .blocks
            .get(entry)
            .map(|block| {
                block
                    .insts
                    .iter()
                    .filter(|inst| inst.opcode == MachineOpcode::Pseudo(PseudoOpcode::LoadAddress))
                    .count()
            })
            .unwrap_or_default();
        assert_eq!(retained_addresses, 3);
    }
}
