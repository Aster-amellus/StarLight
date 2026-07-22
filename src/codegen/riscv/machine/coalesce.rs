use std::collections::{BTreeMap, BTreeSet};

use super::frame::MachineCfgFacts;
use super::liveness::collect_inst_accesses;
use super::{
    MachineBlockId, MachineFunction, MachineInst, MachineLiveSegment, MachineOpcode,
    MachineOperand, MachineReg, MachineRegAccess, MachineVRegId, PseudoOpcode, RvOpcode, SlotIndex,
    analyze_machine_liveness, target::ZERO,
};

// PERF: Natural-loop reconstruction is linear in the accepted region for each
// copy-only backedge. The useful kernels are small; bounding the region avoids
// turning coalescing into unbounded CFG work on generated functions.
const MAX_BACKEDGE_COALESCE_BLOCKS: usize = 32;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MachineCopyCoalesceStats {
    pub merged_pairs: usize,
    pub removed_copies: usize,
}

pub fn coalesce_machine_copies(function: &mut MachineFunction) -> MachineCopyCoalesceStats {
    if function.vregs.len() > 4096 {
        return MachineCopyCoalesceStats::default();
    }

    let liveness = analyze_machine_liveness(function);
    let copy_pairs = collect_copy_pairs(function);
    if copy_pairs.is_empty() {
        return MachineCopyCoalesceStats::default();
    }
    let backedge_loops = collect_split_backedge_loops(function, &copy_pairs);

    let mut classes = vec![None; function.vregs.len()];
    let mut segments = vec![Vec::new(); function.vregs.len()];
    for (vreg, decl) in function.vregs.iter() {
        classes[vreg.raw() as usize] = Some(decl.class);
    }
    for interval in liveness.intervals.values() {
        segments[interval.vreg.raw() as usize] = interval.segments.clone();
    }

    let mut union_find = UnionFind::new(function.vregs.len());
    let mut merged_pairs = 0usize;
    for copy in copy_pairs {
        let dst_root = union_find.find(copy.dst.raw() as usize);
        let src_root = union_find.find(copy.src.raw() as usize);
        let ordinary_single_def_pair = all_members_single_def(&union_find, &liveness, dst_root)
            && all_members_single_def(&union_find, &liveness, src_root);
        let exact_loop_carrier = dst_root == copy.dst.raw() as usize
            && src_root == copy.src.raw() as usize
            && backedge_loops.as_ref().is_some_and(|loop_facts| {
                loop_facts
                    .by_latch
                    .get(&copy.block)
                    .is_some_and(|loop_region| {
                        split_backedge_phi_copy_is_safe(
                            function,
                            &liveness,
                            copy,
                            loop_region,
                            &loop_facts.cfg,
                        )
                    })
            });
        if dst_root == src_root
            || classes.get(dst_root).copied().flatten() != classes.get(src_root).copied().flatten()
            || (!ordinary_single_def_pair && !exact_loop_carrier)
            || segment_sets_overlap(&segments[dst_root], &segments[src_root])
        {
            continue;
        }
        let (root, absorbed) = union_find.union(dst_root, src_root);
        let mut merged_segments = segments[root].clone();
        merged_segments.extend(segments[absorbed].iter().copied());
        merged_segments.sort_by_key(|segment| segment.start);
        segments[root] = merge_segments(&merged_segments);
        segments[absorbed].clear();
        merged_pairs += 1;
    }

    let removed_copies = rewrite_coalesced_vregs(function, &mut union_find);
    // Coalescing a split backedge can leave a jump-only edge block. Threading
    // its users lets final layout turn `branch exit; jump loop` into one direct
    // conditional backedge without changing or deleting Machine block IDs.
    thread_trivial_jump_targets(function);
    MachineCopyCoalesceStats {
        merged_pairs,
        removed_copies,
    }
}

#[derive(Debug, Clone, Copy)]
struct CopyPair {
    block: MachineBlockId,
    inst_index: usize,
    dst: MachineVRegId,
    src: MachineVRegId,
}

#[derive(Debug, Clone)]
struct SplitBackedgeLoop {
    header: MachineBlockId,
    preheader: MachineBlockId,
    blocks: BTreeSet<MachineBlockId>,
    topological_blocks: Vec<MachineBlockId>,
}

#[derive(Debug, Clone)]
struct SplitBackedgeLoopFacts {
    cfg: MachineCfgFacts,
    by_latch: BTreeMap<MachineBlockId, SplitBackedgeLoop>,
}

fn collect_split_backedge_loops(
    function: &MachineFunction,
    copy_pairs: &[CopyPair],
) -> Option<SplitBackedgeLoopFacts> {
    let Some(cfg) = MachineCfgFacts::new(function) else {
        return None;
    };
    let candidate_blocks = copy_pairs
        .iter()
        .map(|copy| copy.block)
        .collect::<BTreeSet<_>>();
    let by_latch = candidate_blocks
        .into_iter()
        .filter_map(|latch| {
            split_backedge_loop(function, &cfg, latch).map(|loop_region| (latch, loop_region))
        })
        .collect();
    Some(SplitBackedgeLoopFacts { cfg, by_latch })
}

fn split_backedge_loop(
    function: &MachineFunction,
    cfg: &MachineCfgFacts,
    latch: MachineBlockId,
) -> Option<SplitBackedgeLoop> {
    let latch_block = function.blocks.get(latch)?;
    let (jump, prefix) = latch_block.insts.split_last()?;
    let header = zero_jump_target(jump)?;
    if prefix.is_empty()
        || !prefix.iter().all(|inst| {
            inst.opcode == MachineOpcode::Pseudo(PseudoOpcode::Copy)
                && inst.implicit_uses.is_empty()
                && inst.implicit_defs.is_empty()
        })
        || cfg.successors(latch) != [header]
        || !cfg.dominates(header, latch)
    {
        return None;
    }

    // Walk predecessors from the dedicated copy latch, but stop at the
    // header. Header dominance then turns this reverse closure into a
    // single-entry natural-loop region and rejects hidden side entries.
    let mut blocks = BTreeSet::from([header, latch]);
    let mut worklist = vec![latch];
    while let Some(block) = worklist.pop() {
        for predecessor in cfg.predecessors(block) {
            if *predecessor == header || blocks.contains(predecessor) {
                continue;
            }
            if blocks.len() == MAX_BACKEDGE_COALESCE_BLOCKS || !cfg.dominates(header, *predecessor)
            {
                return None;
            }
            blocks.insert(*predecessor);
            worklist.push(*predecessor);
        }
    }
    // A second recurrence would require nested loop-phi reasoning. Removing
    // the one proven latch edge must therefore leave an acyclic region.
    if blocks.len() > MAX_BACKEDGE_COALESCE_BLOCKS
        || blocks.iter().any(|block| {
            !cfg.dominates(header, *block)
                || function
                    .blocks
                    .get(*block)
                    .is_none_or(|data| data.insts.iter().any(MachineInst::is_call))
        })
    {
        return None;
    }
    let topological_blocks = loop_topological_order_without_backedge(cfg, &blocks, latch, header)?;

    let inside_predecessors = cfg
        .predecessors(header)
        .iter()
        .filter(|predecessor| blocks.contains(predecessor))
        .copied()
        .collect::<Vec<_>>();
    let outside_predecessors = cfg
        .predecessors(header)
        .iter()
        .filter(|predecessor| !blocks.contains(predecessor))
        .copied()
        .collect::<Vec<_>>();
    let ([inside_latch], [preheader]) = (
        inside_predecessors.as_slice(),
        outside_predecessors.as_slice(),
    ) else {
        return None;
    };
    // A unique dedicated preheader provides the sole seed definition; the
    // copy latch is the sole in-loop predecessor of the header.
    if *inside_latch != latch || cfg.successors(*preheader) != [header] {
        return None;
    }

    Some(SplitBackedgeLoop {
        header,
        preheader: *preheader,
        blocks,
        topological_blocks,
    })
}

fn loop_topological_order_without_backedge(
    cfg: &MachineCfgFacts,
    blocks: &BTreeSet<MachineBlockId>,
    latch: MachineBlockId,
    header: MachineBlockId,
) -> Option<Vec<MachineBlockId>> {
    let mut indegree = blocks
        .iter()
        .map(|block| (*block, 0usize))
        .collect::<BTreeMap<_, _>>();
    for block in blocks {
        for successor in cfg.successors(*block) {
            if *block == latch && *successor == header {
                continue;
            }
            if let Some(count) = indegree.get_mut(successor) {
                *count += 1;
            }
        }
    }
    let mut worklist = indegree
        .iter()
        .filter_map(|(block, count)| (*count == 0).then_some(*block))
        .collect::<Vec<_>>();
    let mut order = Vec::with_capacity(blocks.len());
    while let Some(block) = worklist.pop() {
        order.push(block);
        for successor in cfg.successors(block) {
            if block == latch && *successor == header {
                continue;
            }
            let Some(count) = indegree.get_mut(successor) else {
                continue;
            };
            *count -= 1;
            if *count == 0 {
                worklist.push(*successor);
            }
        }
    }
    (order.len() == blocks.len()).then_some(order)
}

fn split_backedge_phi_copy_is_safe(
    function: &MachineFunction,
    liveness: &super::MachineLiveIntervals,
    copy: CopyPair,
    loop_region: &SplitBackedgeLoop,
    cfg: &MachineCfgFacts,
) -> bool {
    let (Some(dst_decl), Some(src_decl)) =
        (function.vregs.get(copy.dst), function.vregs.get(copy.src))
    else {
        return false;
    };
    // The union keeps one vreg declaration, and spill rewriting derives the
    // stack-slot width from that declaration. Equal types prevent an i32 root
    // from later truncating a coalesced 64-bit pointer if pressure causes a
    // spill; register-class equality alone is not sufficient for Int vregs.
    if dst_decl.ty != src_decl.ty {
        return false;
    }
    let Some(split_block) = function.blocks.get(copy.block) else {
        return false;
    };
    let Some((jump, prefix)) = split_block.insts.split_last() else {
        return false;
    };
    let Some(header) = zero_jump_target(jump) else {
        return false;
    };
    if header != loop_region.header
        || copy.inst_index >= prefix.len()
        || prefix.iter().enumerate().any(|(inst_index, inst)| {
            inst_index != copy.inst_index
                && inst
                    .operands
                    .iter()
                    .filter_map(operand_vreg)
                    .any(|vreg| vreg == copy.dst || vreg == copy.src)
        })
    {
        return false;
    }

    let Some(dst) = liveness.intervals.get(&copy.dst.raw()) else {
        return false;
    };
    let Some(src) = liveness.intervals.get(&copy.src.raw()) else {
        return false;
    };
    let candidate_def = SlotIndex::late(copy.block, copy.inst_index);
    let dst_loop_defs = dst
        .defs
        .iter()
        .filter(|slot| loop_region.blocks.contains(&slot.block))
        .copied()
        .collect::<Vec<_>>();
    let dst_seed_defs = dst
        .defs
        .iter()
        .filter(|slot| !loop_region.blocks.contains(&slot.block))
        .copied()
        .collect::<Vec<_>>();
    let [seed_def] = dst_seed_defs.as_slice() else {
        return false;
    };
    let single_definition_source = src.defs.len() == 1
        && loop_region.blocks.contains(&src.defs[0].block)
        && src.defs[0].block != copy.block
        && src
            .uses
            .iter()
            .all(|use_slot| loop_region.blocks.contains(&use_slot.block))
        && source_definition_dominates_uses(cfg, src);
    let path_complete_source = src.defs.len() > 1
        && path_complete_source_web_is_safe(function, liveness, copy, loop_region, cfg, src);
    if dst_loop_defs != [candidate_def]
        || seed_def.block != loop_region.preheader
        || liveness
            .block_liveness
            .get(&loop_region.header.raw())
            .is_some_and(|facts| facts.live_in.contains(&copy.src.raw()))
        || !dst
            .uses
            .iter()
            .all(|use_slot| destination_use_is_local(loop_region, *seed_def, *use_slot))
        || !dst
            .uses
            .iter()
            .any(|use_slot| loop_region.blocks.contains(&use_slot.block))
        || (!single_definition_source && !path_complete_source)
    {
        return false;
    }

    // PERF: This is the non-SSA equivalent of coalescing one natural-loop phi
    // input. A single definition must dominate its uses; a multi-definition
    // web must instead define exactly once on every acyclic path before the
    // latch or sealed exit. The surrounding interval gate still proves that
    // the two values never need distinct registers. This removes one move per
    // hot backedge without treating arbitrary multi-definition values as SSA.
    true
}

const PATH_WITHOUT_SOURCE_DEF: u8 = 1;
const PATH_WITH_SOURCE_DEF: u8 = 2;

fn path_complete_source_web_is_safe(
    function: &MachineFunction,
    liveness: &super::MachineLiveIntervals,
    copy: CopyPair,
    loop_region: &SplitBackedgeLoop,
    cfg: &MachineCfgFacts,
    source: &super::MachineLiveInterval,
) -> bool {
    if source.defs.iter().any(|definition| {
        definition.block == copy.block || !loop_region.blocks.contains(&definition.block)
    }) {
        return false;
    }

    let mut entry_states = BTreeMap::from([(loop_region.header, PATH_WITHOUT_SOURCE_DEF)]);
    let mut exit_states = BTreeMap::<MachineBlockId, u8>::new();
    for block in &loop_region.topological_blocks {
        let Some(mut state) = entry_states.get(block).copied() else {
            return false;
        };
        let Some(block_data) = function.blocks.get(*block) else {
            return false;
        };
        for (inst_index, inst) in block_data.insts.iter().enumerate() {
            let accesses = collect_inst_accesses(inst);
            // Machine uses happen at the early slot. A carrier read is safe
            // only before this path has produced the next value; a source read
            // is safe only afterwards. This admits `next = f(carrier)` because
            // its late definition has not happened at the early-use slot.
            for access in &accesses {
                match access {
                    MachineRegAccess::Use(vreg)
                        if *vreg == copy.dst && state & PATH_WITH_SOURCE_DEF != 0 =>
                    {
                        return false;
                    }
                    MachineRegAccess::Use(vreg)
                        if *vreg == copy.src && state & PATH_WITHOUT_SOURCE_DEF != 0 =>
                    {
                        return false;
                    }
                    MachineRegAccess::Use(_)
                    | MachineRegAccess::Def(_)
                    | MachineRegAccess::FixedUse(_)
                    | MachineRegAccess::FixedDef(_) => {}
                }
            }
            // Definitions happen at the late slot. Every accepted path
            // produces the source exactly once, while the carrier may only be
            // redefined by the candidate copy in the dedicated latch.
            for access in accesses {
                match access {
                    MachineRegAccess::Def(vreg) if vreg == copy.src => {
                        if state & PATH_WITH_SOURCE_DEF != 0 {
                            return false;
                        }
                        state = PATH_WITH_SOURCE_DEF;
                    }
                    MachineRegAccess::Def(vreg)
                        if vreg == copy.dst
                            && (*block != copy.block || inst_index != copy.inst_index) =>
                    {
                        return false;
                    }
                    MachineRegAccess::Use(_)
                    | MachineRegAccess::Def(_)
                    | MachineRegAccess::FixedUse(_)
                    | MachineRegAccess::FixedDef(_) => {}
                }
            }
        }

        for successor in cfg.successors(*block) {
            if *block == copy.block && *successor == loop_region.header {
                if state != PATH_WITH_SOURCE_DEF {
                    return false;
                }
                continue;
            }
            let states = if loop_region.blocks.contains(successor) {
                &mut entry_states
            } else {
                &mut exit_states
            };
            *states.entry(*successor).or_default() |= state;
        }
    }

    if exit_states
        .values()
        .any(|state| *state != PATH_WITH_SOURCE_DEF)
        || source.uses.iter().any(|use_slot| {
            !loop_region.blocks.contains(&use_slot.block)
                && !exit_states.contains_key(&use_slot.block)
        })
    {
        return false;
    }

    // Keep the non-SSA proof local: an observable next value may be consumed
    // only by a sealed immediate exit block and must die there. A shared exit
    // or a later use would require extending the per-path state beyond this
    // bounded natural-loop region.
    exit_states.keys().all(|exit| {
        !cfg.predecessors(*exit).is_empty()
            && cfg
                .predecessors(*exit)
                .iter()
                .all(|predecessor| loop_region.blocks.contains(predecessor))
            && liveness
                .block_liveness
                .get(&exit.raw())
                .is_some_and(|facts| {
                    !facts.live_in.contains(&copy.dst.raw())
                        && !facts.live_out.contains(&copy.dst.raw())
                        && !facts.live_out.contains(&copy.src.raw())
                })
    })
}

fn destination_use_is_local(
    loop_region: &SplitBackedgeLoop,
    seed_def: SlotIndex,
    use_slot: SlotIndex,
) -> bool {
    // Computing an end pointer from the seeded carrier in the preheader is
    // still before every next-value definition and remains observable after
    // coalescing. Uses on loop exits would observe a different iteration and
    // are deliberately rejected.
    loop_region.blocks.contains(&use_slot.block)
        || (use_slot.block == loop_region.preheader && seed_def < use_slot)
}

fn source_definition_dominates_uses(
    cfg: &MachineCfgFacts,
    source: &super::MachineLiveInterval,
) -> bool {
    let [definition] = source.defs.as_slice() else {
        return false;
    };
    source.uses.iter().all(|use_slot| {
        if definition.block == use_slot.block {
            definition.inst < use_slot.inst
        } else {
            cfg.dominates(definition.block, use_slot.block)
        }
    })
}

fn all_members_single_def(
    union_find: &UnionFind,
    liveness: &super::MachineLiveIntervals,
    root: usize,
) -> bool {
    union_find
        .parent
        .iter()
        .enumerate()
        .filter(|(raw, _)| union_find.find_const(*raw) == root)
        .all(|(raw, _)| {
            liveness
                .intervals
                .get(&(raw as u32))
                .is_some_and(|interval| interval.defs.len() == 1)
        })
}

fn collect_copy_pairs(function: &MachineFunction) -> Vec<CopyPair> {
    let mut pairs = Vec::new();
    for (block_id, block) in function.blocks.iter() {
        for (inst_index, inst) in block.insts.iter().enumerate() {
            match inst.opcode {
                MachineOpcode::Pseudo(PseudoOpcode::Copy) => {
                    if inst.implicit_uses.is_empty()
                        && inst.implicit_defs.is_empty()
                        && let [dst, src] = inst.operands.as_slice()
                    {
                        collect_copy_pair(block_id, inst_index, dst, src, &mut pairs);
                    }
                }
                MachineOpcode::Rv(_) | MachineOpcode::Pseudo(_) => {}
            }
        }
    }
    pairs
}

fn collect_copy_pair(
    block: MachineBlockId,
    inst_index: usize,
    dst: &MachineOperand,
    src: &MachineOperand,
    pairs: &mut Vec<CopyPair>,
) {
    let (Some(dst), Some(src)) = (operand_vreg(dst), operand_vreg(src)) else {
        return;
    };
    if dst != src {
        pairs.push(CopyPair {
            block,
            inst_index,
            dst,
            src,
        });
    }
}

fn zero_jump_target(inst: &MachineInst) -> Option<MachineBlockId> {
    let [
        MachineOperand::Reg(MachineReg::Phys(reg)),
        MachineOperand::Block(target),
    ] = inst.operands.as_slice()
    else {
        return None;
    };
    (inst.opcode == MachineOpcode::Rv(RvOpcode::Jal)
        && *reg == ZERO
        && inst.implicit_uses.is_empty()
        && inst.implicit_defs.is_empty())
    .then_some(*target)
}

fn thread_trivial_jump_targets(function: &mut MachineFunction) {
    let mut trivial_targets = vec![None; function.blocks.len()];
    for (block_id, block) in function.blocks.iter() {
        if let [jump] = block.insts.as_slice() {
            trivial_targets[block_id.raw() as usize] = zero_jump_target(jump);
        }
    }

    for (_, block) in function.blocks.iter_mut() {
        for inst in &mut block.insts {
            for operand in &mut inst.operands {
                let MachineOperand::Block(target) = operand else {
                    continue;
                };
                *target = resolve_trivial_jump_target(*target, &trivial_targets);
            }
        }
    }
}

fn resolve_trivial_jump_target(
    start: MachineBlockId,
    trivial_targets: &[Option<MachineBlockId>],
) -> MachineBlockId {
    let mut current = start;
    // A valid acyclic chain visits at most one target per block. Bounding the
    // walk by the block count detects cycles without allocating a visited set
    // for every branch operand in the function.
    for _ in 0..trivial_targets.len() {
        let raw = current.raw() as usize;
        let Some(target) = trivial_targets.get(raw) else {
            return start;
        };
        let Some(next) = *target else {
            return current;
        };
        if next == current {
            return start;
        }
        current = next;
    }
    start
}

fn operand_vreg(operand: &MachineOperand) -> Option<MachineVRegId> {
    match operand {
        MachineOperand::Reg(MachineReg::Virt(vreg)) => Some(*vreg),
        MachineOperand::Reg(MachineReg::Phys(_))
        | MachineOperand::Imm(_)
        | MachineOperand::Block(_)
        | MachineOperand::FrameIndex(_)
        | MachineOperand::Symbol(_)
        | MachineOperand::Label(_) => None,
    }
}

fn segment_sets_overlap(lhs: &[MachineLiveSegment], rhs: &[MachineLiveSegment]) -> bool {
    lhs.iter()
        .any(|lhs| rhs.iter().any(|rhs| segments_overlap(*lhs, *rhs)))
}

fn segments_overlap(lhs: MachineLiveSegment, rhs: MachineLiveSegment) -> bool {
    lhs.start <= rhs.end && rhs.start <= lhs.end
}

fn merge_segments(segments: &[MachineLiveSegment]) -> Vec<MachineLiveSegment> {
    let mut result = Vec::<MachineLiveSegment>::new();
    for segment in segments {
        let Some(last) = result.last_mut() else {
            result.push(*segment);
            continue;
        };
        if segment.start <= last.end {
            if segment.end > last.end {
                last.end = segment.end;
            }
        } else {
            result.push(*segment);
        }
    }
    result
}

fn rewrite_coalesced_vregs(function: &mut MachineFunction, union_find: &mut UnionFind) -> usize {
    let mut removed_copies = 0usize;
    for (_, block) in function.blocks.iter_mut() {
        let mut insts = Vec::new();
        for mut inst in std::mem::take(&mut block.insts) {
            rewrite_inst_vregs(&mut inst, union_find);
            match inst.opcode {
                MachineOpcode::Pseudo(PseudoOpcode::Copy) if copy_is_trivial(&inst) => {
                    removed_copies += 1;
                }
                MachineOpcode::Pseudo(PseudoOpcode::ParallelCopy)
                    if inst.implicit_uses.is_empty() && inst.implicit_defs.is_empty() =>
                {
                    removed_copies += remove_trivial_parallel_copies(&mut inst);
                    if !inst.operands.is_empty() {
                        insts.push(inst);
                    }
                }
                MachineOpcode::Rv(_) | MachineOpcode::Pseudo(_) => insts.push(inst),
            }
        }
        block.insts = insts;
    }
    removed_copies
}

fn rewrite_inst_vregs(inst: &mut MachineInst, union_find: &mut UnionFind) {
    for operand in &mut inst.operands {
        let MachineOperand::Reg(MachineReg::Virt(vreg)) = operand else {
            continue;
        };
        let root = union_find.find(vreg.raw() as usize) as u32;
        *vreg = MachineVRegId::from_raw(root);
    }
}

fn copy_is_trivial(inst: &MachineInst) -> bool {
    let [dst, src] = inst.operands.as_slice() else {
        return false;
    };
    inst.implicit_uses.is_empty() && inst.implicit_defs.is_empty() && dst == src
}

fn remove_trivial_parallel_copies(inst: &mut MachineInst) -> usize {
    let mut operands = Vec::new();
    let mut removed = 0usize;
    for pair in inst.operands.chunks(2) {
        let [dst, src] = pair else {
            operands.extend_from_slice(pair);
            continue;
        };
        if dst == src {
            removed += 1;
        } else {
            operands.push(dst.clone());
            operands.push(src.clone());
        }
    }
    inst.operands = operands;
    removed
}

struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(len: usize) -> Self {
        Self {
            parent: (0..len).collect(),
        }
    }

    fn find(&mut self, value: usize) -> usize {
        let parent = self.parent[value];
        if parent == value {
            value
        } else {
            let root = self.find(parent);
            self.parent[value] = root;
            root
        }
    }

    fn union(&mut self, lhs: usize, rhs: usize) -> (usize, usize) {
        let lhs = self.find(lhs);
        let rhs = self.find(rhs);
        debug_assert_ne!(lhs, rhs);
        let (root, absorbed) = if lhs <= rhs { (lhs, rhs) } else { (rhs, lhs) };
        self.parent[absorbed] = root;
        (root, absorbed)
    }

    fn find_const(&self, value: usize) -> usize {
        let parent = self.parent[value];
        if parent == value {
            value
        } else {
            self.find_const(parent)
        }
    }
}
