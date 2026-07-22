use super::{
    MachineBlockId, MachineFunction, MachineInst, MachineLiveSegment, MachineOpcode,
    MachineOperand, MachineReg, MachineVRegId, PseudoOpcode, RvOpcode, analyze_machine_liveness,
    target::ZERO,
};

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
            && split_backedge_phi_copy_is_safe(function, &liveness, copy);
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
    dst: MachineVRegId,
    src: MachineVRegId,
}

fn split_backedge_phi_copy_is_safe(
    function: &MachineFunction,
    liveness: &super::MachineLiveIntervals,
    copy: CopyPair,
) -> bool {
    let Some(split_block) = function.blocks.get(copy.block) else {
        return false;
    };
    let Some((jump, prefix)) = split_block.insts.split_last() else {
        return false;
    };
    let Some(loop_body) = zero_jump_target(jump) else {
        return false;
    };
    if prefix.is_empty()
        || !prefix.iter().all(|inst| {
            inst.opcode == MachineOpcode::Pseudo(PseudoOpcode::Copy)
                && inst.implicit_uses.is_empty()
                && inst.implicit_defs.is_empty()
        })
    {
        return false;
    }
    let Some(loop_body_block) = function.blocks.get(loop_body) else {
        return false;
    };
    if !function
        .block_successors(loop_body_block)
        .contains(&copy.block)
    {
        return false;
    }

    let Some(dst) = liveness.intervals.get(&copy.dst.raw()) else {
        return false;
    };
    let Some(src) = liveness.intervals.get(&copy.src.raw()) else {
        return false;
    };
    if dst.defs.len() < 2
        || src.defs.len() != 1
        || src.defs[0].block != loop_body
        || !dst.uses.iter().any(|use_slot| use_slot.block == loop_body)
        || dst.defs.iter().any(|def_slot| def_slot.block == loop_body)
    {
        return false;
    }

    // PERF: This is the non-SSA equivalent of coalescing one loop phi input.
    // The source is the body's single next-value definition, the destination
    // is used but not redefined in that body, and the surrounding interval
    // test proves they never need distinct registers. Removing the edge copy
    // avoids one hot move per unrolled pair without admitting arbitrary
    // multi-definition coalescing.
    true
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
        for inst in &block.insts {
            match inst.opcode {
                MachineOpcode::Pseudo(PseudoOpcode::Copy) => {
                    if inst.implicit_uses.is_empty()
                        && inst.implicit_defs.is_empty()
                        && let [dst, src] = inst.operands.as_slice()
                    {
                        collect_copy_pair(block_id, dst, src, &mut pairs);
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
    dst: &MachineOperand,
    src: &MachineOperand,
    pairs: &mut Vec<CopyPair>,
) {
    let (Some(dst), Some(src)) = (operand_vreg(dst), operand_vreg(src)) else {
        return;
    };
    if dst != src {
        pairs.push(CopyPair { block, dst, src });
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
