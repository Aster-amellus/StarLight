use super::{
    MachineFunction, MachineInst, MachineLiveSegment, MachineOpcode, MachineOperand, MachineReg,
    MachineVRegId, PseudoOpcode, analyze_machine_liveness,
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
    for (dst, src) in copy_pairs {
        let dst_root = union_find.find(dst.raw() as usize);
        let src_root = union_find.find(src.raw() as usize);
        if dst_root == src_root
            || classes.get(dst_root).copied().flatten() != classes.get(src_root).copied().flatten()
            || !all_members_single_def(&union_find, &liveness, dst_root)
            || !all_members_single_def(&union_find, &liveness, src_root)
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
    MachineCopyCoalesceStats {
        merged_pairs,
        removed_copies,
    }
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

fn collect_copy_pairs(function: &MachineFunction) -> Vec<(MachineVRegId, MachineVRegId)> {
    let mut pairs = Vec::new();
    for (_, block) in function.blocks.iter() {
        for inst in &block.insts {
            match inst.opcode {
                MachineOpcode::Pseudo(PseudoOpcode::Copy) => {
                    if let [dst, src] = inst.operands.as_slice() {
                        collect_copy_pair(dst, src, &mut pairs);
                    }
                }
                MachineOpcode::Rv(_) | MachineOpcode::Pseudo(_) => {}
            }
        }
    }
    pairs
}

fn collect_copy_pair(
    dst: &MachineOperand,
    src: &MachineOperand,
    pairs: &mut Vec<(MachineVRegId, MachineVRegId)>,
) {
    let (Some(dst), Some(src)) = (operand_vreg(dst), operand_vreg(src)) else {
        return;
    };
    if dst != src {
        pairs.push((dst, src));
    }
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
                MachineOpcode::Pseudo(PseudoOpcode::ParallelCopy) => {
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
    dst == src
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
