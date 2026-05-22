pub mod alias;
pub mod memory_ssa;
pub mod range;
pub mod scev;
pub mod use_def;

use std::collections::{HashMap, HashSet};

use crate::mir::{
    BasicBlockId, LocalId, MirFunction, MirType, Operand, Place, Rvalue, Statement, Terminator,
};

#[derive(Debug, Clone)]
pub struct Cfg {
    successors: Vec<Vec<BasicBlockId>>,
    predecessors: Vec<Vec<BasicBlockId>>,
}

impl Cfg {
    pub fn new(function: &MirFunction) -> Self {
        let mut successors = vec![Vec::new(); function.blocks.len()];
        let mut predecessors = vec![Vec::new(); function.blocks.len()];

        for (block_id, block) in function.blocks.iter() {
            let index = block_id.raw() as usize;
            let mut block_successors = Vec::new();
            push_terminator_successors(&block.terminator, &mut block_successors);
            for target in &block_successors {
                let target_index = target.raw() as usize;
                if target_index < predecessors.len()
                    && !predecessors[target_index].contains(&block_id)
                {
                    predecessors[target_index].push(block_id);
                }
            }
            if index < successors.len() {
                successors[index] = block_successors;
            }
        }

        Self {
            successors,
            predecessors,
        }
    }

    pub fn successors(&self, block: BasicBlockId) -> &[BasicBlockId] {
        self.successors
            .get(block.raw() as usize)
            .map_or(&[], Vec::as_slice)
    }

    pub fn predecessors(&self, block: BasicBlockId) -> &[BasicBlockId] {
        self.predecessors
            .get(block.raw() as usize)
            .map_or(&[], Vec::as_slice)
    }
}

#[derive(Debug, Clone)]
pub struct DominatorTree {
    doms: Vec<Vec<bool>>,
    idoms: Vec<Option<BasicBlockId>>,
    entry: BasicBlockId,
}

impl DominatorTree {
    pub fn new(function: &MirFunction, cfg: &Cfg) -> Self {
        let len = function.blocks.len();
        let entry = function.entry;
        let reachable = reachable_blocks(function.entry, cfg, len);
        let mut doms = vec![vec![false; len]; len];

        for block in 0..len {
            if !reachable[block] {
                doms[block][block] = true;
                continue;
            }
            if block == entry.raw() as usize {
                doms[block][block] = true;
            } else {
                doms[block][..len].copy_from_slice(&reachable[..len]);
            }
        }

        let mut changed = true;
        while changed {
            changed = false;
            for block in 0..len {
                if block == entry.raw() as usize || !reachable[block] {
                    continue;
                }
                let block_id = BasicBlockId::from_raw(block as u32);
                let preds = cfg
                    .predecessors(block_id)
                    .iter()
                    .copied()
                    .filter(|pred| reachable[pred.raw() as usize])
                    .collect::<Vec<_>>();
                if preds.is_empty() {
                    continue;
                }

                let mut next = vec![true; len];
                for pred in preds {
                    let pred_index = pred.raw() as usize;
                    for (index, value) in next.iter_mut().enumerate() {
                        *value &= doms[pred_index][index];
                    }
                }
                next[block] = true;

                if next != doms[block] {
                    doms[block] = next;
                    changed = true;
                }
            }
        }

        let idoms = compute_idoms(&doms, entry);
        Self { doms, idoms, entry }
    }

    pub fn entry(&self) -> BasicBlockId {
        self.entry
    }

    pub fn dominates(&self, dominator: BasicBlockId, block: BasicBlockId) -> bool {
        self.doms
            .get(block.raw() as usize)
            .and_then(|row| row.get(dominator.raw() as usize))
            .copied()
            .unwrap_or(false)
    }

    pub fn immediate_dominator(&self, block: BasicBlockId) -> Option<BasicBlockId> {
        self.idoms.get(block.raw() as usize).copied().flatten()
    }

    pub fn dominance_frontier(&self, cfg: &Cfg) -> Vec<Vec<BasicBlockId>> {
        let mut frontier = vec![Vec::new(); self.doms.len()];
        for block_index in 0..self.doms.len() {
            let block = BasicBlockId::from_raw(block_index as u32);
            if cfg.predecessors(block).len() < 2 {
                continue;
            }
            let Some(idom) = self.immediate_dominator(block) else {
                continue;
            };
            for pred in cfg.predecessors(block) {
                let mut runner = *pred;
                while runner != idom {
                    let runner_index = runner.raw() as usize;
                    if !frontier[runner_index].contains(&block) {
                        frontier[runner_index].push(block);
                    }
                    let Some(next) = self.immediate_dominator(runner) else {
                        break;
                    };
                    runner = next;
                }
            }
        }
        frontier
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NaturalLoop {
    pub header: BasicBlockId,
    pub latch: BasicBlockId,
    pub blocks: Vec<BasicBlockId>,
}

#[derive(Debug, Clone)]
pub struct LoopInfo {
    pub loops: Vec<NaturalLoop>,
}

impl LoopInfo {
    pub fn new(function: &MirFunction, cfg: &Cfg, doms: &DominatorTree) -> Self {
        let mut loops = Vec::new();
        for (block_id, _) in function.blocks.iter() {
            for target in cfg.successors(block_id) {
                if doms.dominates(*target, block_id) {
                    loops.push(collect_natural_loop(*target, block_id, cfg));
                }
            }
        }
        Self { loops }
    }
}

#[derive(Debug, Clone)]
pub struct SsaLitePlan {
    promotable_scalars: HashSet<LocalId>,
    scalar_address_aliases: HashMap<LocalId, LocalId>,
}

impl SsaLitePlan {
    pub fn new(function: &MirFunction) -> Self {
        let address_taken = address_taken_locals(function);
        let scalar_address_aliases = non_escaping_scalar_address_aliases(function);
        let scalar_address_targets = scalar_address_aliases
            .values()
            .copied()
            .collect::<HashSet<_>>();
        let mut promotable_scalars = HashSet::new();
        for (local_id, local) in function.locals.iter() {
            if (local.object.is_none() || matches!(local.ty, MirType::Pointer { .. }))
                && matches!(
                    local.ty,
                    MirType::I32 | MirType::F32 | MirType::Pointer { .. }
                )
                && (!address_taken.contains(&local_id)
                    || scalar_address_targets.contains(&local_id))
            {
                promotable_scalars.insert(local_id);
            }
        }
        Self {
            promotable_scalars,
            scalar_address_aliases,
        }
    }

    pub fn is_promotable(&self, local: LocalId) -> bool {
        self.promotable_scalars.contains(&local)
    }

    pub fn promotable_scalars(&self) -> &HashSet<LocalId> {
        &self.promotable_scalars
    }

    pub fn scalar_address_alias(&self, pointer: LocalId) -> Option<LocalId> {
        self.scalar_address_aliases.get(&pointer).copied()
    }

    pub fn scalar_address_aliases(&self) -> &HashMap<LocalId, LocalId> {
        &self.scalar_address_aliases
    }
}

fn compute_idoms(doms: &[Vec<bool>], entry: BasicBlockId) -> Vec<Option<BasicBlockId>> {
    let mut idoms = vec![None; doms.len()];
    for block in 0..doms.len() {
        if block == entry.raw() as usize {
            continue;
        }
        let strict_doms = (0..doms.len())
            .filter(|dom| *dom != block && doms[block][*dom])
            .collect::<Vec<_>>();
        for candidate in &strict_doms {
            if strict_doms
                .iter()
                .all(|other| *other == *candidate || doms[*candidate][*other])
            {
                idoms[block] = Some(BasicBlockId::from_raw(*candidate as u32));
                break;
            }
        }
    }
    idoms
}

fn reachable_blocks(entry: BasicBlockId, cfg: &Cfg, len: usize) -> Vec<bool> {
    let mut reachable = vec![false; len];
    let mut worklist = vec![entry];
    let mut cursor = 0usize;
    while cursor < worklist.len() {
        let block = worklist[cursor];
        cursor += 1;
        let index = block.raw() as usize;
        if index >= len || reachable[index] {
            continue;
        }
        reachable[index] = true;
        for target in cfg.successors(block) {
            worklist.push(*target);
        }
    }
    reachable
}

fn collect_natural_loop(header: BasicBlockId, latch: BasicBlockId, cfg: &Cfg) -> NaturalLoop {
    let mut set = HashSet::from([header, latch]);
    let mut stack = vec![latch];
    while let Some(block) = stack.pop() {
        for pred in cfg.predecessors(block) {
            if !set.insert(*pred) {
                continue;
            }
            if *pred != header {
                stack.push(*pred);
            }
        }
    }
    let mut blocks = set.into_iter().collect::<Vec<_>>();
    blocks.sort_by_key(|block| block.raw());
    NaturalLoop {
        header,
        latch,
        blocks,
    }
}

fn push_terminator_successors(terminator: &Terminator, out: &mut Vec<BasicBlockId>) {
    match terminator {
        Terminator::Goto(target) | Terminator::Call { target, .. } => push_unique(out, *target),
        Terminator::SwitchBool {
            false_target,
            true_target,
            ..
        } => {
            push_unique(out, *false_target);
            push_unique(out, *true_target);
        }
        Terminator::Return(_) | Terminator::Unreachable => {}
    }
}

fn push_unique(out: &mut Vec<BasicBlockId>, block: BasicBlockId) {
    if !out.contains(&block) {
        out.push(block);
    }
}

fn address_taken_locals(function: &MirFunction) -> HashSet<LocalId> {
    let mut out = HashSet::new();
    for (_, block) in function.blocks.iter() {
        for statement in &block.statements {
            if let Statement::Assign {
                rvalue: Rvalue::AddressOf(place),
                ..
            } = statement
            {
                collect_address_taken_place(place, &mut out);
            }
        }
    }
    out
}

fn non_escaping_scalar_address_aliases(function: &MirFunction) -> HashMap<LocalId, LocalId> {
    let mut address_counts = HashMap::<LocalId, usize>::new();
    let mut alias_defs = HashMap::<LocalId, Vec<LocalId>>::new();

    for (_, block) in function.blocks.iter() {
        for statement in &block.statements {
            let Statement::Assign { place, rvalue } = statement else {
                continue;
            };
            let Rvalue::AddressOf(Place::Local(target)) = rvalue else {
                continue;
            };
            if !is_scalar_address_target(function, *target) {
                continue;
            }
            *address_counts.entry(*target).or_default() += 1;
            if let Place::Local(pointer) = place {
                if is_pointer_local(function, *pointer) {
                    alias_defs.entry(*pointer).or_default().push(*target);
                }
            }
        }
    }

    let mut valid_aliases = Vec::<(LocalId, LocalId)>::new();
    let mut valid_counts = HashMap::<LocalId, usize>::new();
    for (pointer, targets) in alias_defs {
        if targets.len() != 1 {
            continue;
        }
        let target = targets[0];
        if alias_uses_do_not_escape(function, pointer, target) {
            valid_aliases.push((pointer, target));
            *valid_counts.entry(target).or_default() += 1;
        }
    }

    valid_aliases
        .into_iter()
        .filter(|(_, target)| address_counts.get(target) == valid_counts.get(target))
        .collect()
}

fn is_scalar_address_target(function: &MirFunction, local: LocalId) -> bool {
    function
        .locals
        .get(local)
        .is_some_and(|decl| decl.object.is_none() && matches!(decl.ty, MirType::I32 | MirType::F32))
}

fn is_pointer_local(function: &MirFunction, local: LocalId) -> bool {
    function
        .locals
        .get(local)
        .is_some_and(|decl| matches!(decl.ty, MirType::Pointer { .. }))
}

fn alias_uses_do_not_escape(function: &MirFunction, pointer: LocalId, target: LocalId) -> bool {
    for (_, block) in function.blocks.iter() {
        for statement in &block.statements {
            if !statement_allows_scalar_alias(statement, pointer, target) {
                return false;
            }
        }
        if !terminator_allows_scalar_alias(&block.terminator, pointer) {
            return false;
        }
    }
    true
}

fn statement_allows_scalar_alias(statement: &Statement, pointer: LocalId, target: LocalId) -> bool {
    match statement {
        Statement::Assign { place, rvalue } => {
            if matches!(
                (place, rvalue),
                (Place::Local(local), Rvalue::AddressOf(Place::Local(addressed)))
                    if *local == pointer && *addressed == target
            ) {
                return true;
            }
            if place_contains_local(place, pointer)
                && !matches!(place, Place::Deref(local) if *local == pointer)
            {
                return false;
            }
            rvalue_allows_scalar_alias(rvalue, pointer)
        }
        Statement::Store { address, value, .. } => {
            (!operand_contains_local(address, pointer)
                || operand_is_local_pointer(address, pointer))
                && operand_allows_scalar_alias_read(value, pointer)
        }
        Statement::ZeroInit { place, .. } => !place_contains_local(place, pointer),
    }
}

fn terminator_allows_scalar_alias(terminator: &Terminator, pointer: LocalId) -> bool {
    match terminator {
        Terminator::SwitchBool { discr, .. } => operand_allows_scalar_alias_read(discr, pointer),
        Terminator::Call {
            args, destination, ..
        } => {
            args.iter()
                .all(|arg| operand_allows_scalar_alias_read(arg, pointer))
                && destination
                    .as_ref()
                    .is_none_or(|place| !place_contains_local(place, pointer))
        }
        Terminator::Return(Some(value)) => operand_allows_scalar_alias_read(value, pointer),
        Terminator::Goto(_) | Terminator::Return(None) | Terminator::Unreachable => true,
    }
}

fn rvalue_allows_scalar_alias(rvalue: &Rvalue, pointer: LocalId) -> bool {
    match rvalue {
        Rvalue::Use(operand) => operand_allows_scalar_alias_read(operand, pointer),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            operand_allows_scalar_alias_read(arg, pointer)
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            operand_allows_scalar_alias_read(lhs, pointer)
                && operand_allows_scalar_alias_read(rhs, pointer)
        }
        Rvalue::Load(place) => place_allows_scalar_alias_read(place, pointer),
        Rvalue::AddressOf(place) => !place_contains_local(place, pointer),
    }
}

fn operand_allows_scalar_alias_read(operand: &Operand, pointer: LocalId) -> bool {
    match operand {
        Operand::Const(_) => true,
        Operand::Copy(place) | Operand::Move(place) => {
            place_allows_scalar_alias_read(place, pointer)
        }
    }
}

fn place_allows_scalar_alias_read(place: &Place, pointer: LocalId) -> bool {
    matches!(place, Place::Deref(local) if *local == pointer)
        || !place_contains_local(place, pointer)
}

fn operand_is_local_pointer(operand: &Operand, pointer: LocalId) -> bool {
    matches!(
        operand,
        Operand::Copy(place) | Operand::Move(place)
            if matches!(place.as_ref(), Place::Local(local) if local == &pointer)
    )
}

fn place_contains_local(place: &Place, needle: LocalId) -> bool {
    match place {
        Place::Local(local) | Place::Deref(local) => *local == needle,
        Place::Index { base, index, .. } => {
            place_contains_local(base, needle) || operand_contains_local(index, needle)
        }
        Place::Global(_) => false,
    }
}

fn operand_contains_local(operand: &Operand, needle: LocalId) -> bool {
    match operand {
        Operand::Const(_) => false,
        Operand::Copy(place) | Operand::Move(place) => place_contains_local(place, needle),
    }
}

fn collect_address_taken_place(place: &Place, out: &mut HashSet<LocalId>) {
    match place {
        Place::Local(local) => {
            out.insert(*local);
        }
        Place::Index { base, .. } => collect_address_taken_place(base, out),
        Place::Global(_) | Place::Deref(_) => {}
    }
}
