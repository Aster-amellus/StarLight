use std::collections::{HashMap, HashSet};

use crate::collection::Arena;
use crate::error::CompileError;
use crate::mir::analysis::{Cfg, DominatorTree, LoopInfo};
use crate::mir::core::loop_facts::LoopExitFacts;
use crate::mir::core::loop_shape::LoopSimplifyForm;
use crate::mir::ssa::promotion::SsaLitePlan;
use crate::mir::{
    BasicBlockId, LocalDecl, LocalId, LocalKind, MirFunction, MirProgram, MirType, Operand, Place,
    Rvalue, Statement, Terminator,
};

use super::tree::{
    MemoryObjectDecl, MemoryObjectId, MirSsaBlock, MirSsaBlockId, MirSsaCallDestination,
    MirSsaFunction, MirSsaIncoming, MirSsaOperand, MirSsaPhi, MirSsaPhiKind, MirSsaPlace,
    MirSsaProgram, MirSsaRvalue, MirSsaStatement, MirSsaSwitchIntCase, MirSsaTerminator,
    MirSsaValueDecl, MirSsaValueId, MirSsaValueOrigin,
};

pub fn build_ssa(program: &MirProgram) -> Result<MirSsaProgram, CompileError> {
    Ok(MirSsaProgram {
        symbols: program.symbols.clone(),
        globals: program.globals.clone(),
        functions: program
            .functions
            .iter()
            .map(build_function)
            .collect::<Result<Vec<_>, _>>()?,
    })
}

fn build_function(function: &MirFunction) -> Result<MirSsaFunction, CompileError> {
    FunctionBuilder::new(function)?.build()
}

struct FunctionBuilder<'a> {
    function: &'a MirFunction,
    cfg: Cfg,
    promotable: HashSet<LocalId>,
    scalar_address_aliases: HashMap<u32, LocalId>,
    memory_objects: Arena<MemoryObjectDecl>,
    local_memory_objects: HashMap<u32, MemoryObjectId>,
    phi_locals: Vec<Vec<LocalId>>,
    loop_exit_phi_locals: Vec<HashSet<LocalId>>,
    dom_children: Vec<Vec<BasicBlockId>>,
    param_indices: HashMap<u32, usize>,
    values: Arena<MirSsaValueDecl>,
    blocks: Vec<MirSsaBlock>,
    stacks: HashMap<u32, Vec<MirSsaValueId>>,
    visited: Vec<bool>,
}

impl<'a> FunctionBuilder<'a> {
    fn new(function: &'a MirFunction) -> Result<Self, CompileError> {
        let cfg = Cfg::new(function);
        let doms = DominatorTree::new(function, &cfg);
        let ssa_plan = SsaLitePlan::new(function);
        let promotable = ssa_plan.promotable_scalars().clone();
        if function.locals.iter().any(|(id, local)| {
            matches!(local.ty, MirType::Vector(_) | MirType::Mask(_)) && !promotable.contains(&id)
        }) {
            return Err(CompileError::new(
                "vector and predicate locals must remain promotable SSA values; address-taking and frame storage are unsupported",
            ));
        }
        let (memory_objects, local_memory_objects) = memory_objects(function)?;
        let scalar_address_aliases = ssa_plan
            .scalar_address_aliases()
            .iter()
            .map(|(pointer, target)| (pointer.raw(), *target))
            .collect();
        let (phi_locals, loop_exit_phi_locals) = place_phi_nodes(
            function,
            &cfg,
            &doms,
            &promotable,
            ssa_plan.scalar_address_aliases(),
        )?;
        let dom_children = dominator_children(function, &doms);
        let param_indices = param_indices(function);
        Ok(Self {
            function,
            cfg,
            promotable,
            scalar_address_aliases,
            memory_objects,
            local_memory_objects,
            phi_locals,
            loop_exit_phi_locals,
            dom_children,
            param_indices,
            values: Arena::new(),
            blocks: Vec::new(),
            stacks: HashMap::new(),
            visited: vec![false; function.blocks.len()],
        })
    }

    fn build(mut self) -> Result<MirSsaFunction, CompileError> {
        self.seed_param_values()?;
        self.seed_blocks()?;
        self.rename_block(self.function.entry)?;

        let block_ids = self.function.blocks.ids().collect::<Vec<_>>();
        for block_id in block_ids {
            if !self.visited[block_id.raw() as usize] {
                self.rename_block(block_id)?;
            }
        }

        let mut blocks = Arena::new();
        for block in self.blocks {
            blocks.push(block);
        }

        Ok(MirSsaFunction {
            symbol: self.function.symbol,
            sig: self.function.sig.clone(),
            memory_objects: self.memory_objects,
            values: self.values,
            blocks,
            entry: ssa_block(self.function.entry),
        })
    }

    fn seed_param_values(&mut self) -> Result<(), CompileError> {
        let params = self
            .function
            .locals
            .iter()
            .filter(|(_, local)| local.kind == LocalKind::Param)
            .map(|(local_id, _)| local_id)
            .collect::<Vec<_>>();
        for (index, local) in params.into_iter().enumerate() {
            if self.is_promotable(local) {
                let value = self.new_value(local, MirSsaValueOrigin::Param(index))?;
                self.push_value(local, value);
            }
        }
        Ok(())
    }

    fn seed_blocks(&mut self) -> Result<(), CompileError> {
        for (block_id, _) in self.function.blocks.iter() {
            let mut phis = Vec::new();
            for local in self.phi_locals[block_id.raw() as usize].clone() {
                let dst = self.new_value(
                    local,
                    MirSsaValueOrigin::Phi {
                        block: ssa_block(block_id),
                    },
                )?;
                phis.push(MirSsaPhi {
                    dst,
                    source: local,
                    kind: if self.loop_exit_phi_locals[block_id.raw() as usize].contains(&local) {
                        MirSsaPhiKind::LoopExit
                    } else {
                        MirSsaPhiKind::Merge
                    },
                    incomings: Vec::new(),
                });
            }
            self.blocks.push(MirSsaBlock {
                source: block_id,
                phis,
                statements: Vec::new(),
                terminator: MirSsaTerminator::Unreachable,
            });
        }
        Ok(())
    }

    fn rename_block(&mut self, block_id: BasicBlockId) -> Result<(), CompileError> {
        let block_index = self.block_index(block_id)?;
        if self.visited[block_index] {
            return Ok(());
        }
        self.visited[block_index] = true;

        let mut pushed = Vec::new();
        let phi_defs = self.blocks[block_index]
            .phis
            .iter()
            .map(|phi| (phi.source, phi.dst))
            .collect::<Vec<_>>();
        for (local, value) in phi_defs {
            self.push_value(local, value);
            pushed.push(local);
        }

        let mir_block = self
            .function
            .blocks
            .get(block_id)
            .cloned()
            .ok_or_else(|| CompileError::new("internal error: missing MIR block for SSA"))?;
        let mut statements = Vec::new();
        for statement in mir_block.statements {
            self.rename_statement(statement, &mut statements, &mut pushed)?;
        }
        let terminator = self.rename_terminator(mir_block.terminator, &mut pushed)?;

        self.blocks[block_index].statements = statements;
        self.blocks[block_index].terminator = terminator;

        self.add_successor_phi_incomings(block_id)?;

        for child in self.dom_children[block_index].clone() {
            self.rename_block(child)?;
        }

        for local in pushed.into_iter().rev() {
            self.pop_value(local);
        }

        Ok(())
    }

    fn rename_statement(
        &mut self,
        statement: Statement,
        out: &mut Vec<MirSsaStatement>,
        pushed: &mut Vec<LocalId>,
    ) -> Result<(), CompileError> {
        match statement {
            Statement::Assign { place, rvalue }
                if self
                    .scalar_alias_for_place(&place)
                    .is_some_and(|local| self.is_promotable(local)) =>
            {
                let local = self
                    .scalar_alias_for_place(&place)
                    .ok_or_else(|| CompileError::new("internal error: missing scalar alias"))?;
                let rvalue = self.rename_rvalue(rvalue)?;
                let dst = self.new_value(local, MirSsaValueOrigin::Statement)?;
                self.push_value(local, dst);
                pushed.push(local);
                out.push(MirSsaStatement::Assign { dst, rvalue });
            }
            Statement::Assign {
                place: Place::Local(local),
                rvalue,
            } if self.is_promotable(local) => {
                let rvalue = self.rename_rvalue(rvalue)?;
                let dst = self.new_value(local, MirSsaValueOrigin::Statement)?;
                self.push_value(local, dst);
                pushed.push(local);
                out.push(MirSsaStatement::Assign { dst, rvalue });
            }
            Statement::Assign { place, rvalue } => {
                let place = self.rename_place(place)?;
                let rvalue = self.rename_rvalue(rvalue)?;
                out.push(MirSsaStatement::AssignPlace { place, rvalue });
            }
            Statement::Store { address, value, ty } => {
                if let Some(local) = self.scalar_alias_for_address_operand(&address) {
                    if self.is_promotable(local) {
                        let value = self.rename_operand(value)?;
                        let dst = self.new_value(local, MirSsaValueOrigin::Statement)?;
                        self.push_value(local, dst);
                        pushed.push(local);
                        out.push(MirSsaStatement::Assign {
                            dst,
                            rvalue: MirSsaRvalue::Use(value),
                        });
                        return Ok(());
                    }
                }
                let address = self.rename_operand(address)?;
                let value = self.rename_operand(value)?;
                out.push(MirSsaStatement::Store { address, value, ty });
            }
            Statement::StorePointer {
                place,
                value,
                pointee,
            } => {
                let place = self.rename_place(place)?;
                let value = self.rename_operand(value)?;
                out.push(MirSsaStatement::StorePointer {
                    place,
                    value,
                    pointee,
                });
            }
            Statement::ZeroInit {
                place,
                elements,
                element,
            } => {
                let place = self.rename_place(place)?;
                out.push(MirSsaStatement::ZeroInit {
                    place,
                    elements,
                    element,
                });
            }
        }
        Ok(())
    }

    fn rename_terminator(
        &mut self,
        terminator: Terminator,
        pushed: &mut Vec<LocalId>,
    ) -> Result<MirSsaTerminator, CompileError> {
        match terminator {
            Terminator::Goto(target) => Ok(MirSsaTerminator::Goto(ssa_block(target))),
            Terminator::SwitchBool {
                discr,
                false_target,
                true_target,
            } => Ok(MirSsaTerminator::SwitchBool {
                discr: self.rename_operand(discr)?,
                false_target: ssa_block(false_target),
                true_target: ssa_block(true_target),
            }),
            Terminator::SwitchInt {
                discr,
                cases,
                default_target,
            } => Ok(MirSsaTerminator::SwitchInt {
                discr: self.rename_operand(discr)?,
                cases: cases
                    .into_iter()
                    .map(|case| MirSsaSwitchIntCase {
                        value: case.value,
                        target: ssa_block(case.target),
                    })
                    .collect(),
                default_target: ssa_block(default_target),
            }),
            Terminator::Call {
                callee,
                args,
                destination,
                target,
            } => {
                let args = args
                    .into_iter()
                    .map(|arg| self.rename_operand(arg))
                    .collect::<Result<Vec<_>, _>>()?;
                let destination = match destination {
                    Some(Place::Local(local)) if self.is_promotable(local) => {
                        let dst = self.new_value(local, MirSsaValueOrigin::Call)?;
                        self.push_value(local, dst);
                        pushed.push(local);
                        Some(MirSsaCallDestination::Value(dst))
                    }
                    Some(place)
                        if self
                            .scalar_alias_for_place(&place)
                            .is_some_and(|local| self.is_promotable(local)) =>
                    {
                        let local = self.scalar_alias_for_place(&place).ok_or_else(|| {
                            CompileError::new("internal error: missing scalar alias")
                        })?;
                        let dst = self.new_value(local, MirSsaValueOrigin::Call)?;
                        self.push_value(local, dst);
                        pushed.push(local);
                        Some(MirSsaCallDestination::Value(dst))
                    }
                    Some(place) => Some(MirSsaCallDestination::Place(self.rename_place(place)?)),
                    None => None,
                };
                Ok(MirSsaTerminator::Call {
                    callee,
                    args,
                    destination,
                    target: ssa_block(target),
                })
            }
            Terminator::Return(value) => Ok(MirSsaTerminator::Return(
                value.map(|value| self.rename_operand(value)).transpose()?,
            )),
            Terminator::Unreachable => Ok(MirSsaTerminator::Unreachable),
        }
    }

    fn add_successor_phi_incomings(&mut self, block_id: BasicBlockId) -> Result<(), CompileError> {
        for successor in self.cfg.successors(block_id).to_vec() {
            let successor_index = self.block_index(successor)?;
            let sources = self.blocks[successor_index]
                .phis
                .iter()
                .map(|phi| phi.source)
                .collect::<Vec<_>>();
            let incoming = sources
                .into_iter()
                .map(|source| Ok((source, self.current_value(source)?)))
                .collect::<Result<Vec<_>, CompileError>>()?;

            for (phi, (_, value)) in self.blocks[successor_index].phis.iter_mut().zip(incoming) {
                phi.incomings.push(MirSsaIncoming {
                    block: ssa_block(block_id),
                    value,
                });
            }
        }
        Ok(())
    }

    fn rename_rvalue(&mut self, rvalue: Rvalue) -> Result<MirSsaRvalue, CompileError> {
        match rvalue {
            Rvalue::Use(operand) => Ok(MirSsaRvalue::Use(self.rename_operand(operand)?)),
            Rvalue::Unary { op, arg, ty } => Ok(MirSsaRvalue::Unary {
                op,
                arg: self.rename_operand(arg)?,
                ty,
            }),
            Rvalue::Binary { op, lhs, rhs, ty } => Ok(MirSsaRvalue::Binary {
                op,
                lhs: self.rename_operand(lhs)?,
                rhs: self.rename_operand(rhs)?,
                ty,
            }),
            Rvalue::Cast { arg, from, to } => Ok(MirSsaRvalue::Cast {
                arg: self.rename_operand(arg)?,
                from,
                to,
            }),
            Rvalue::AddressOf(place) => Ok(MirSsaRvalue::AddressOf(self.rename_place(place)?)),
            Rvalue::Load(place) => {
                if let Some(local) = self.scalar_alias_for_place(&place) {
                    if self.is_promotable(local) {
                        return Ok(MirSsaRvalue::Use(MirSsaOperand::Value(
                            self.current_value(local)?,
                        )));
                    }
                }
                Ok(MirSsaRvalue::Load(self.rename_place(place)?))
            }
            Rvalue::LoadPointer { place, pointee } => Ok(MirSsaRvalue::LoadPointer {
                place: self.rename_place(place)?,
                pointee,
            }),
        }
    }

    fn rename_operand(&mut self, operand: Operand) -> Result<MirSsaOperand, CompileError> {
        match operand {
            Operand::Const(value) => Ok(MirSsaOperand::Const(value)),
            Operand::Copy(place) => match place.as_ref() {
                Place::Local(local) if self.is_promotable(*local) => {
                    Ok(MirSsaOperand::Value(self.current_value(*local)?))
                }
                _ if self
                    .scalar_alias_for_place(place.as_ref())
                    .is_some_and(|local| self.is_promotable(local)) =>
                {
                    let local = self
                        .scalar_alias_for_place(place.as_ref())
                        .ok_or_else(|| CompileError::new("internal error: missing scalar alias"))?;
                    Ok(MirSsaOperand::Value(self.current_value(local)?))
                }
                _ => Ok(MirSsaOperand::CopyPlace(Box::new(
                    self.rename_place(*place)?,
                ))),
            },
            Operand::Move(place) => match place.as_ref() {
                Place::Local(local) if self.is_promotable(*local) => {
                    Ok(MirSsaOperand::Value(self.current_value(*local)?))
                }
                _ if self
                    .scalar_alias_for_place(place.as_ref())
                    .is_some_and(|local| self.is_promotable(local)) =>
                {
                    let local = self
                        .scalar_alias_for_place(place.as_ref())
                        .ok_or_else(|| CompileError::new("internal error: missing scalar alias"))?;
                    Ok(MirSsaOperand::Value(self.current_value(local)?))
                }
                _ => Ok(MirSsaOperand::MovePlace(Box::new(
                    self.rename_place(*place)?,
                ))),
            },
        }
    }

    fn rename_place(&mut self, place: Place) -> Result<MirSsaPlace, CompileError> {
        match place {
            Place::Local(local) => Ok(MirSsaPlace::Memory(self.memory_object(local)?)),
            Place::Global(symbol) => Ok(MirSsaPlace::Global(symbol)),
            Place::Deref(local) => Ok(MirSsaPlace::Deref(Box::new(self.local_operand(local)?))),
            Place::Index {
                base,
                index,
                stride,
                element,
            } => Ok(MirSsaPlace::Index {
                base: Box::new(self.rename_place(*base)?),
                index: self.rename_operand(index)?,
                stride,
                element,
            }),
            Place::PointerIndex {
                base,
                index,
                stride,
                pointee,
            } => Ok(MirSsaPlace::PointerIndex {
                base: Box::new(self.rename_place(*base)?),
                index: self.rename_operand(index)?,
                stride,
                pointee,
            }),
        }
    }

    fn local_operand(&mut self, local: LocalId) -> Result<MirSsaOperand, CompileError> {
        if self.is_promotable(local) {
            Ok(MirSsaOperand::Value(self.current_value(local)?))
        } else {
            Ok(MirSsaOperand::CopyPlace(Box::new(MirSsaPlace::Memory(
                self.memory_object(local)?,
            ))))
        }
    }

    fn scalar_alias_for_place(&self, place: &Place) -> Option<LocalId> {
        match place {
            Place::Deref(pointer) => self.scalar_address_aliases.get(&pointer.raw()).copied(),
            Place::Local(_)
            | Place::Global(_)
            | Place::Index { .. }
            | Place::PointerIndex { .. } => None,
        }
    }

    fn scalar_alias_for_address_operand(&self, operand: &Operand) -> Option<LocalId> {
        match operand {
            Operand::Copy(place) | Operand::Move(place) => match place.as_ref() {
                Place::Local(pointer) => self.scalar_address_aliases.get(&pointer.raw()).copied(),
                Place::Global(_)
                | Place::Deref(_)
                | Place::Index { .. }
                | Place::PointerIndex { .. } => None,
            },
            Operand::Const(_) => None,
        }
    }

    fn current_value(&mut self, local: LocalId) -> Result<MirSsaValueId, CompileError> {
        if let Some(value) = self
            .stacks
            .get(&local.raw())
            .and_then(|stack| stack.last())
            .copied()
        {
            return Ok(value);
        }

        let origin = self.initial_origin(local)?;
        let value = self.new_value(local, origin)?;
        self.push_value(local, value);
        Ok(value)
    }

    fn initial_origin(&self, local: LocalId) -> Result<MirSsaValueOrigin, CompileError> {
        let decl = self.local_decl(local)?;
        if decl.kind == LocalKind::Param {
            Ok(MirSsaValueOrigin::Param(
                self.param_indices.get(&local.raw()).copied().unwrap_or(0),
            ))
        } else {
            Ok(MirSsaValueOrigin::InitialZero)
        }
    }

    fn new_value(
        &mut self,
        local: LocalId,
        origin: MirSsaValueOrigin,
    ) -> Result<MirSsaValueId, CompileError> {
        let decl = self.local_decl(local)?;
        Ok(self.values.push(MirSsaValueDecl {
            name: decl.name.clone(),
            source: Some(local),
            ty: decl.ty,
            kind: decl.kind,
            origin,
        }))
    }

    fn local_decl(&self, local: LocalId) -> Result<&crate::mir::LocalDecl, CompileError> {
        self.function
            .locals
            .get(local)
            .ok_or_else(|| CompileError::new("internal error: missing MIR local for SSA"))
    }

    fn memory_object(&self, local: LocalId) -> Result<MemoryObjectId, CompileError> {
        self.local_memory_objects
            .get(&local.raw())
            .copied()
            .ok_or_else(|| CompileError::new("internal error: missing SSA memory object"))
    }

    fn push_value(&mut self, local: LocalId, value: MirSsaValueId) {
        self.stacks.entry(local.raw()).or_default().push(value);
    }

    fn pop_value(&mut self, local: LocalId) {
        if let Some(stack) = self.stacks.get_mut(&local.raw()) {
            stack.pop();
        }
    }

    fn is_promotable(&self, local: LocalId) -> bool {
        self.promotable.contains(&local)
    }

    fn block_index(&self, block: BasicBlockId) -> Result<usize, CompileError> {
        let index = block.raw() as usize;
        if index < self.function.blocks.len() {
            Ok(index)
        } else {
            Err(CompileError::new(format!(
                "internal error: SSA block bb{} is out of range",
                block.raw()
            )))
        }
    }
}

fn place_phi_nodes(
    function: &MirFunction,
    cfg: &Cfg,
    doms: &DominatorTree,
    promotable: &HashSet<LocalId>,
    scalar_address_aliases: &HashMap<LocalId, LocalId>,
) -> Result<(Vec<Vec<LocalId>>, Vec<HashSet<LocalId>>), CompileError> {
    let mut phi_locals = vec![Vec::new(); function.blocks.len()];
    let exit_facts = LoopExitFacts::new(function, cfg);
    let loop_exit_phi_locals = loop_exit_phi_locals(function, cfg, doms, promotable, &exit_facts)?;
    let frontier = doms.dominance_frontier(cfg);
    let defs = definition_blocks(function, promotable, scalar_address_aliases);

    for local in promotable {
        let mut worklist = defs
            .get(local)
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .collect::<Vec<_>>();
        let mut has_phi = HashSet::new();
        let mut known_defs = defs.get(local).cloned().unwrap_or_default();
        for (block_index, forced) in loop_exit_phi_locals.iter().enumerate() {
            if !forced.contains(local) {
                continue;
            }
            let block = BasicBlockId::from_raw(block_index as u32);
            has_phi.insert(block);
            phi_locals[block_index].push(*local);
            if known_defs.insert(block) {
                worklist.push(block);
            }
        }
        while let Some(block) = worklist.pop() {
            for frontier_block in &frontier[block.raw() as usize] {
                if !exit_facts.is_live_at(*frontier_block, *local) {
                    continue;
                }
                if !has_phi.insert(*frontier_block) {
                    continue;
                }
                phi_locals[frontier_block.raw() as usize].push(*local);
                if known_defs.insert(*frontier_block) {
                    worklist.push(*frontier_block);
                }
            }
        }
    }

    for locals in &mut phi_locals {
        locals.sort_by_key(|local| local.raw());
        locals.dedup();
    }

    Ok((phi_locals, loop_exit_phi_locals))
}

fn loop_exit_phi_locals(
    function: &MirFunction,
    cfg: &Cfg,
    doms: &DominatorTree,
    promotable: &HashSet<LocalId>,
    exit_facts: &LoopExitFacts,
) -> Result<Vec<HashSet<LocalId>>, CompileError> {
    let loops = LoopInfo::new(function, cfg, doms);
    let mut exit_locals = vec![HashSet::new(); function.blocks.len()];

    for natural_loop in &loops.loops {
        let form = LoopSimplifyForm::analyze(function, cfg, natural_loop).ok_or_else(|| {
            CompileError::new(format!(
                "internal error: loop header bb{} is not in loop-simplify form before SSA",
                natural_loop.header.raw()
            ))
        })?;
        let contract = exit_facts.contract(function, form.region(), form.header())?;
        for output in contract.outputs() {
            if !promotable.contains(&output.local()) {
                continue;
            }
            for exit in output.exits() {
                exit_locals[exit.raw() as usize].insert(output.local());
            }
        }
    }

    Ok(exit_locals)
}

fn definition_blocks(
    function: &MirFunction,
    promotable: &HashSet<LocalId>,
    scalar_address_aliases: &HashMap<LocalId, LocalId>,
) -> HashMap<LocalId, HashSet<BasicBlockId>> {
    let mut defs = HashMap::<LocalId, HashSet<BasicBlockId>>::new();
    for (block_id, block) in function.blocks.iter() {
        for statement in &block.statements {
            match statement {
                Statement::Assign { place, .. } => {
                    if let Some(local) =
                        place_defines_promotable_scalar(place, promotable, scalar_address_aliases)
                    {
                        defs.entry(local).or_default().insert(block_id);
                    }
                }
                Statement::Store { address, .. } => {
                    if let Some(local) = address_defines_promotable_scalar(
                        address,
                        promotable,
                        scalar_address_aliases,
                    ) {
                        defs.entry(local).or_default().insert(block_id);
                    }
                }
                Statement::StorePointer { .. } | Statement::ZeroInit { .. } => {}
            }
        }
        if let Terminator::Call {
            destination: Some(destination),
            ..
        } = &block.terminator
        {
            if let Some(local) =
                place_defines_promotable_scalar(destination, promotable, scalar_address_aliases)
            {
                defs.entry(local).or_default().insert(block_id);
            }
        }
    }
    defs
}

fn place_defines_promotable_scalar(
    place: &Place,
    promotable: &HashSet<LocalId>,
    scalar_address_aliases: &HashMap<LocalId, LocalId>,
) -> Option<LocalId> {
    match place {
        Place::Local(local) if promotable.contains(local) => Some(*local),
        Place::Deref(pointer) => scalar_address_aliases
            .get(pointer)
            .copied()
            .filter(|local| promotable.contains(local)),
        Place::Local(_) | Place::Global(_) | Place::Index { .. } | Place::PointerIndex { .. } => {
            None
        }
    }
}

fn address_defines_promotable_scalar(
    address: &Operand,
    promotable: &HashSet<LocalId>,
    scalar_address_aliases: &HashMap<LocalId, LocalId>,
) -> Option<LocalId> {
    let (Operand::Copy(place) | Operand::Move(place)) = address else {
        return None;
    };
    let Place::Local(pointer) = place.as_ref() else {
        return None;
    };
    scalar_address_aliases
        .get(pointer)
        .copied()
        .filter(|local| promotable.contains(local))
}

fn dominator_children(function: &MirFunction, doms: &DominatorTree) -> Vec<Vec<BasicBlockId>> {
    let mut children = vec![Vec::new(); function.blocks.len()];
    for block in function.blocks.ids() {
        if block == doms.entry() {
            continue;
        }
        if let Some(parent) = doms.immediate_dominator(block) {
            let index = parent.raw() as usize;
            if index < children.len() {
                children[index].push(block);
            }
        }
    }
    children
}

fn param_indices(function: &MirFunction) -> HashMap<u32, usize> {
    function
        .locals
        .iter()
        .filter(|(_, local)| local.kind == LocalKind::Param)
        .enumerate()
        .map(|(index, (local, _))| (local.raw(), index))
        .collect()
}

fn ssa_block(block: BasicBlockId) -> MirSsaBlockId {
    MirSsaBlockId::from_raw(block.raw())
}

fn memory_objects(
    function: &MirFunction,
) -> Result<(Arena<MemoryObjectDecl>, HashMap<u32, MemoryObjectId>), CompileError> {
    let mut objects = Arena::new();
    let mut local_objects = HashMap::new();
    for (local_id, local) in function.locals.iter() {
        let object = objects.push(MemoryObjectDecl {
            name: local.name.clone(),
            ty: local.ty,
            object: local.object.clone(),
            kind: local.kind,
            source: Some(local_id),
            bytes: local_size(local)?,
            align: local_align(local)?,
        });
        local_objects.insert(local_id.raw(), object);
    }
    Ok((objects, local_objects))
}

fn local_size(local: &LocalDecl) -> Result<i64, CompileError> {
    if matches!(local.ty, MirType::Pointer { .. }) {
        return Ok(8);
    }
    if let Some(layout) = local.object.as_ref().and_then(|object| object.layout) {
        return i64::try_from(layout.size)
            .map_err(|_| CompileError::new("MIR object layout size overflows i64"));
    }
    if let Some(object) = &local.object {
        let elements = i64::try_from(object.element_count())
            .map_err(|_| CompileError::new("MIR object element count overflows i64"))?;
        let bytes = i64::try_from(object.element.storage_bytes())
            .map_err(|_| CompileError::new("MIR object element size overflows i64"))?;
        return elements
            .checked_mul(bytes)
            .map(|size| size.max(4))
            .ok_or_else(|| CompileError::new("MIR object size overflows i64"));
    }
    Ok(match local.ty {
        MirType::Void => 0,
        MirType::I32 | MirType::F32 => 4,
        MirType::F64 => 8,
        MirType::CInteger(kind) => (kind.bits() as i64 + 7) / 8,
        MirType::Pointer { .. } => 8,
        MirType::Vector(_) | MirType::Mask(_) => {
            // Sizeless values are admitted only when SSA promotion removes
            // their memory object.  A surviving reference never reaches LIR:
            // `memory_binding` is created lazily from actual place uses.
            0
        }
    })
}

fn local_align(local: &LocalDecl) -> Result<i64, CompileError> {
    if let Some(layout) = local.object.as_ref().and_then(|object| object.layout) {
        return i64::try_from(layout.align)
            .map_err(|_| CompileError::new("MIR object layout alignment overflows i64"));
    }
    Ok(8)
}
