use std::collections::{BTreeMap, HashMap, HashSet};

use crate::collection::Arena;
use crate::error::CompileError;
use crate::hir::tree::GlobalInit;
use crate::hir::types::ConstValue;
use crate::mir::analysis::SsaLitePlan;
use crate::mir::{LocalDecl, LocalId, LocalKind, MirFunction, MirProgram, MirType};
use crate::ssa::{
    SsaBlockId, SsaCallDestination, SsaFunction, SsaOperand, SsaPlace, SsaProgram, SsaRvalue,
    SsaStatement, SsaTerminator, SsaValueDecl, SsaValueId, SsaValueOrigin,
};

use super::tree::{
    FrameObject, FrameObjectId, LirBlock, LirBlockId, LirFunction, LirGlobal, LirOperand, LirPlace,
    LirProgram, LirRvalue, LirStatement, LirTerminator, VRegDecl, VRegId,
};

pub fn lower_ssa_to_lir(
    mir_program: &MirProgram,
    ssa_program: &SsaProgram,
) -> Result<LirProgram, CompileError> {
    if mir_program.functions.len() != ssa_program.functions.len() {
        return Err(CompileError::new(
            "internal error: MIR/SSA function count mismatch",
        ));
    }

    Ok(LirProgram {
        symbols: mir_program.symbols.clone(),
        globals: mir_program
            .globals
            .iter()
            .map(|global| LirGlobal {
                symbol: global.symbol,
                ty: global.ty,
                object: global.object.clone(),
                init: match &global.init {
                    GlobalInit::Zero => GlobalInit::Zero,
                    GlobalInit::ConstWords(words) => GlobalInit::ConstWords(words.clone()),
                },
            })
            .collect(),
        functions: mir_program
            .functions
            .iter()
            .zip(ssa_program.functions.iter())
            .map(|(mir_function, ssa_function)| {
                FunctionLowerer::new(mir_function, ssa_function).lower()
            })
            .collect::<Result<Vec<_>, _>>()?,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SsaLirProfitability {
    pub block_count: usize,
    pub phi_count: usize,
    pub phi_copy_count: usize,
    pub loop_phi_copy_count: usize,
    pub estimated_edge_copy_cost: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SsaLirSelection {
    pub direct_cost: usize,
    pub ssa_cost: usize,
    pub pressure_penalty: usize,
    pub selected: SsaLirSelectionKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SsaLirSelectionKind {
    Direct,
    Ssa,
}

impl SsaLirSelection {
    pub fn uses_ssa(self) -> bool {
        matches!(self.selected, SsaLirSelectionKind::Ssa)
    }
}

impl SsaLirSelectionKind {
    pub fn as_str(self) -> &'static str {
        match self {
            SsaLirSelectionKind::Direct => "direct",
            SsaLirSelectionKind::Ssa => "ssa",
        }
    }
}

impl SsaLirProfitability {
    pub fn should_lower_via_ssa(self) -> bool {
        self.estimated_edge_copy_cost <= 8 && self.loop_phi_copy_count <= 4
    }

    pub fn should_lower_via_ssa_with_lir_cost(
        self,
        direct: &LirFunction,
        ssa: &LirFunction,
    ) -> bool {
        self.select_with_lir_cost(direct, ssa).uses_ssa()
    }

    pub fn select_with_lir_cost(self, direct: &LirFunction, ssa: &LirFunction) -> SsaLirSelection {
        let direct_cost = estimate_lir_function_cost(direct);
        let ssa_cost = estimate_lir_function_cost(ssa);
        let pressure_penalty = self.boom_pressure_penalty();
        let selected = if self.loop_phi_copy_count > 24 || self.estimated_edge_copy_cost > 96 {
            SsaLirSelectionKind::Direct
        } else if ssa_cost.saturating_add(pressure_penalty) < direct_cost {
            SsaLirSelectionKind::Ssa
        } else if self.loop_phi_copy_count > 12 || self.estimated_edge_copy_cost > 48 {
            SsaLirSelectionKind::Direct
        } else if self.should_lower_via_ssa()
            && ssa_cost.saturating_add(pressure_penalty) <= direct_cost.saturating_add(1)
        {
            SsaLirSelectionKind::Ssa
        } else {
            SsaLirSelectionKind::Direct
        };

        SsaLirSelection {
            direct_cost,
            ssa_cost,
            pressure_penalty,
            selected,
        }
    }

    fn boom_pressure_penalty(self) -> usize {
        self.loop_phi_copy_count
            .saturating_mul(3)
            .saturating_add(self.estimated_edge_copy_cost / 2)
            .saturating_add(self.phi_copy_count / 4)
    }
}

pub fn estimate_lir_function_cost(function: &LirFunction) -> usize {
    let statement_cost = function
        .blocks
        .iter()
        .map(|(_, block)| block.statements.iter().map(statement_cost).sum::<usize>())
        .sum::<usize>();
    let terminator_cost = function
        .blocks
        .iter()
        .map(|(_, block)| terminator_cost(&block.terminator))
        .sum::<usize>();
    statement_cost
        + terminator_cost
        + function.blocks.len() * 2
        + function.frame_objects.len() * 6
        + function.vregs.len() / 6
}

fn statement_cost(statement: &LirStatement) -> usize {
    match statement {
        LirStatement::Assign { place, rvalue } => 1 + place_cost(place) + rvalue_cost(rvalue),
        LirStatement::Store { address, value, .. } => {
            4 + operand_cost(address) + operand_cost(value)
        }
        LirStatement::ZeroInit { elements, .. } => 4 + (*elements).min(16),
    }
}

fn terminator_cost(terminator: &LirTerminator) -> usize {
    match terminator {
        LirTerminator::Goto(_) => 2,
        LirTerminator::SwitchBool { discr, .. } => 3 + operand_cost(discr),
        LirTerminator::Call {
            args, destination, ..
        } => {
            4 + args.iter().map(operand_cost).sum::<usize>()
                + destination.as_ref().map(place_cost).unwrap_or(0)
        }
        LirTerminator::Return(Some(value)) => 1 + operand_cost(value),
        LirTerminator::Return(None) | LirTerminator::Unreachable => 1,
    }
}

fn rvalue_cost(rvalue: &LirRvalue) -> usize {
    match rvalue {
        LirRvalue::Use(operand) => operand_cost(operand),
        LirRvalue::Unary { arg, .. } | LirRvalue::Cast { arg, .. } => 1 + operand_cost(arg),
        LirRvalue::Binary { lhs, rhs, .. } => 1 + operand_cost(lhs) + operand_cost(rhs),
        LirRvalue::AddressOf(place) | LirRvalue::Load(place) => 1 + place_cost(place),
    }
}

fn operand_cost(operand: &LirOperand) -> usize {
    match operand {
        LirOperand::Const(_) => 0,
        LirOperand::Copy(place) | LirOperand::Move(place) => place_cost(place),
    }
}

fn place_cost(place: &LirPlace) -> usize {
    match place {
        LirPlace::VReg(_) => 0,
        LirPlace::FrameObject(_) | LirPlace::Global(_) => 1,
        LirPlace::Deref(address) => 1 + operand_cost(address),
        LirPlace::Index { base, index, .. } => 2 + place_cost(base) + operand_cost(index),
    }
}

pub fn estimate_ssa_lir_profitability(function: &SsaFunction) -> SsaLirProfitability {
    let mut phi_count = 0usize;
    let mut phi_copy_count = 0usize;
    let mut loop_phi_copy_count = 0usize;
    let mut edge_copy_counts = BTreeMap::<(u32, u32), usize>::new();

    for (block_id, block) in function.blocks.iter() {
        phi_count += block.phis.len();
        for phi in &block.phis {
            for incoming in &phi.incomings {
                if phi_copy_is_coalesced(function, phi.dst, incoming.value) {
                    continue;
                }
                phi_copy_count += 1;
                *edge_copy_counts
                    .entry((incoming.block.raw(), block_id.raw()))
                    .or_default() += 1;
                if incoming.block.raw() >= block_id.raw() {
                    loop_phi_copy_count += 1;
                }
            }
        }
    }

    let estimated_edge_copy_cost = edge_copy_counts
        .values()
        .copied()
        .map(|copies| copies + usize::from(copies > 1))
        .sum();

    SsaLirProfitability {
        block_count: function.blocks.len(),
        phi_count,
        phi_copy_count,
        loop_phi_copy_count,
        estimated_edge_copy_cost,
    }
}

fn phi_copy_is_coalesced(function: &SsaFunction, dst: SsaValueId, incoming: SsaValueId) -> bool {
    if dst == incoming {
        return true;
    }
    let _ = function;
    false
}

#[derive(Debug, Clone, Copy)]
enum LocalBinding {
    Frame(FrameObjectId),
}

#[derive(Debug, Clone, Copy)]
struct PhiCopy {
    dst: VRegId,
    src: VRegId,
}

struct FunctionLowerer<'a> {
    mir_function: &'a MirFunction,
    ssa_function: &'a SsaFunction,
    vregs: Arena<VRegDecl>,
    frame_objects: Arena<FrameObject>,
    blocks: Arena<LirBlock>,
    value_bindings: HashMap<u32, VRegId>,
    local_bindings: HashMap<u32, LocalBinding>,
    block_map: HashMap<u32, LirBlockId>,
    initial_zero_values: HashSet<u32>,
}

impl<'a> FunctionLowerer<'a> {
    fn new(mir_function: &'a MirFunction, ssa_function: &'a SsaFunction) -> Self {
        Self {
            mir_function,
            ssa_function,
            vregs: Arena::new(),
            frame_objects: Arena::new(),
            blocks: Arena::new(),
            value_bindings: HashMap::new(),
            local_bindings: HashMap::new(),
            block_map: HashMap::new(),
            initial_zero_values: HashSet::new(),
        }
    }

    fn lower(mut self) -> Result<LirFunction, CompileError> {
        self.bind_frame_objects();
        self.seed_blocks();
        self.lower_blocks()?;
        self.insert_phi_copies()?;
        self.insert_initial_zero_defs()?;
        let entry = self.map_block(self.ssa_function.entry)?;

        Ok(LirFunction {
            symbol: self.ssa_function.symbol,
            sig: self.ssa_function.sig.clone(),
            vregs: self.vregs,
            frame_objects: self.frame_objects,
            blocks: self.blocks,
            entry,
        })
    }

    fn bind_frame_objects(&mut self) {
        let ssa_plan = SsaLitePlan::new(self.mir_function);
        for (local_id, local) in self.mir_function.locals.iter() {
            if ssa_plan.is_promotable(local_id) {
                continue;
            }
            let frame = self.frame_objects.push(FrameObject {
                name: local.name.clone(),
                ty: local.ty,
                object: local.object.clone(),
                kind: local.kind,
                source: Some(local_id),
                bytes: local_size(local),
                align: 8,
            });
            self.local_bindings
                .insert(local_id.raw(), LocalBinding::Frame(frame));
        }
    }

    fn seed_blocks(&mut self) {
        for (block_id, block) in self.ssa_function.blocks.iter() {
            let lir_id = self.blocks.next_id();
            self.block_map.insert(block_id.raw(), lir_id);
            self.blocks.push(LirBlock {
                source: block.source,
                statements: Vec::new(),
                terminator: LirTerminator::Unreachable,
            });
        }
    }

    fn lower_blocks(&mut self) -> Result<(), CompileError> {
        for (block_id, block) in self.ssa_function.blocks.iter() {
            let statements = block
                .statements
                .iter()
                .map(|statement| self.lower_statement(statement))
                .collect::<Result<Vec<_>, _>>()?;
            let terminator = self.lower_terminator(&block.terminator)?;
            let lir_id = self.map_block(block_id)?;
            let Some(lir_block) = self.blocks.get_mut(lir_id) else {
                return Err(CompileError::new("internal error: missing LIR SSA block"));
            };
            lir_block.statements = statements;
            lir_block.terminator = terminator;
        }
        Ok(())
    }

    fn lower_statement(&mut self, statement: &SsaStatement) -> Result<LirStatement, CompileError> {
        match statement {
            SsaStatement::Assign { dst, rvalue } => Ok(LirStatement::Assign {
                place: LirPlace::VReg(self.value_vreg(*dst)?),
                rvalue: self.lower_rvalue(rvalue)?,
            }),
            SsaStatement::AssignPlace { place, rvalue } => Ok(LirStatement::Assign {
                place: self.lower_place(place)?,
                rvalue: self.lower_rvalue(rvalue)?,
            }),
            SsaStatement::Store { address, value, ty } => Ok(LirStatement::Store {
                address: self.lower_operand(address)?,
                value: self.lower_operand(value)?,
                ty: *ty,
            }),
            SsaStatement::ZeroInit {
                place,
                elements,
                element,
            } => Ok(LirStatement::ZeroInit {
                place: self.lower_place(place)?,
                elements: *elements,
                element: *element,
            }),
        }
    }

    fn lower_rvalue(&mut self, rvalue: &SsaRvalue) -> Result<LirRvalue, CompileError> {
        match rvalue {
            SsaRvalue::Use(operand) => Ok(LirRvalue::Use(self.lower_operand(operand)?)),
            SsaRvalue::Unary { op, arg, ty } => Ok(LirRvalue::Unary {
                op: *op,
                arg: self.lower_operand(arg)?,
                ty: *ty,
            }),
            SsaRvalue::Binary { op, lhs, rhs, ty } => Ok(LirRvalue::Binary {
                op: *op,
                lhs: self.lower_operand(lhs)?,
                rhs: self.lower_operand(rhs)?,
                ty: *ty,
            }),
            SsaRvalue::Cast { arg, from, to } => Ok(LirRvalue::Cast {
                arg: self.lower_operand(arg)?,
                from: *from,
                to: *to,
            }),
            SsaRvalue::AddressOf(place) => Ok(LirRvalue::AddressOf(self.lower_place(place)?)),
            SsaRvalue::Load(place) => Ok(LirRvalue::Load(self.lower_place(place)?)),
        }
    }

    fn lower_terminator(
        &mut self,
        terminator: &SsaTerminator,
    ) -> Result<LirTerminator, CompileError> {
        match terminator {
            SsaTerminator::Goto(target) => Ok(LirTerminator::Goto(self.map_block(*target)?)),
            SsaTerminator::SwitchBool {
                discr,
                false_target,
                true_target,
            } => Ok(LirTerminator::SwitchBool {
                discr: self.lower_operand(discr)?,
                false_target: self.map_block(*false_target)?,
                true_target: self.map_block(*true_target)?,
            }),
            SsaTerminator::Call {
                callee,
                args,
                destination,
                target,
            } => Ok(LirTerminator::Call {
                callee: *callee,
                args: args
                    .iter()
                    .map(|arg| self.lower_operand(arg))
                    .collect::<Result<Vec<_>, _>>()?,
                destination: destination
                    .as_ref()
                    .map(|destination| self.lower_call_destination(destination))
                    .transpose()?,
                target: self.map_block(*target)?,
            }),
            SsaTerminator::Return(Some(value)) => {
                Ok(LirTerminator::Return(Some(self.lower_operand(value)?)))
            }
            SsaTerminator::Return(None) => Ok(LirTerminator::Return(None)),
            SsaTerminator::Unreachable => Ok(LirTerminator::Unreachable),
        }
    }

    fn lower_call_destination(
        &mut self,
        destination: &SsaCallDestination,
    ) -> Result<LirPlace, CompileError> {
        match destination {
            SsaCallDestination::Value(value) => Ok(LirPlace::VReg(self.value_vreg(*value)?)),
            SsaCallDestination::Place(place) => self.lower_place(place),
        }
    }

    fn lower_operand(&mut self, operand: &SsaOperand) -> Result<LirOperand, CompileError> {
        match operand {
            SsaOperand::Const(value) => Ok(LirOperand::Const(*value)),
            SsaOperand::Value(value) => Ok(LirOperand::Copy(Box::new(LirPlace::VReg(
                self.value_vreg(*value)?,
            )))),
            SsaOperand::CopyPlace(place) => {
                Ok(LirOperand::Copy(Box::new(self.lower_place(place)?)))
            }
            SsaOperand::MovePlace(place) => {
                Ok(LirOperand::Move(Box::new(self.lower_place(place)?)))
            }
        }
    }

    fn lower_place(&mut self, place: &SsaPlace) -> Result<LirPlace, CompileError> {
        match place {
            SsaPlace::Local(local) => match self.local_binding(*local)? {
                LocalBinding::Frame(frame) => Ok(LirPlace::FrameObject(frame)),
            },
            SsaPlace::Global(symbol) => Ok(LirPlace::Global(*symbol)),
            SsaPlace::Deref(address) => Ok(LirPlace::Deref(Box::new(self.lower_operand(address)?))),
            SsaPlace::Index {
                base,
                index,
                stride,
                element,
            } => Ok(LirPlace::Index {
                base: Box::new(self.lower_place(base)?),
                index: self.lower_operand(index)?,
                stride: *stride,
                element: *element,
            }),
        }
    }

    fn insert_phi_copies(&mut self) -> Result<(), CompileError> {
        let mut edge_copies = BTreeMap::<(u32, u32), Vec<PhiCopy>>::new();
        for (block_id, block) in self.ssa_function.blocks.iter() {
            for phi in &block.phis {
                let dst = self.value_vreg(phi.dst)?;
                for incoming in &phi.incomings {
                    let src = self.value_vreg(incoming.value)?;
                    if src == dst {
                        continue;
                    }
                    edge_copies
                        .entry((incoming.block.raw(), block_id.raw()))
                        .or_default()
                        .push(PhiCopy { dst, src });
                }
            }
        }

        for ((pred_raw, succ_raw), copies) in edge_copies {
            let pred = self.map_block(SsaBlockId::from_raw(pred_raw))?;
            let succ = self.map_block(SsaBlockId::from_raw(succ_raw))?;
            let copies = self.resolve_parallel_phi_copies(copies)?;
            if self.edge_needs_split(pred, succ)? {
                let source = self
                    .blocks
                    .get(pred)
                    .map(|block| block.source)
                    .ok_or_else(|| CompileError::new("internal error: missing phi predecessor"))?;
                let split = self.blocks.next_id();
                self.blocks.push(LirBlock {
                    source,
                    statements: copies,
                    terminator: LirTerminator::Goto(succ),
                });
                self.redirect_edge(pred, succ, split)?;
            } else {
                let Some(block) = self.blocks.get_mut(pred) else {
                    return Err(CompileError::new("internal error: missing phi predecessor"));
                };
                block.statements.extend(copies);
            }
        }
        Ok(())
    }

    fn resolve_parallel_phi_copies(
        &mut self,
        mut copies: Vec<PhiCopy>,
    ) -> Result<Vec<LirStatement>, CompileError> {
        copies.retain(|copy| copy.dst != copy.src);
        let mut statements = Vec::new();
        while !copies.is_empty() {
            if let Some(index) = copies
                .iter()
                .position(|copy| !copies.iter().any(|other| other.src == copy.dst))
            {
                let copy = copies.remove(index);
                statements.push(phi_copy_statement(copy.dst, copy.src));
                continue;
            }

            let copy = copies[0];
            let temp = self.new_phi_temp(copy.src)?;
            statements.push(phi_copy_statement(temp, copy.src));
            for pending in &mut copies {
                if pending.src == copy.src {
                    pending.src = temp;
                }
            }
        }
        Ok(statements)
    }

    fn new_phi_temp(&mut self, src: VRegId) -> Result<VRegId, CompileError> {
        let src = self
            .vregs
            .get(src)
            .ok_or_else(|| CompileError::new("internal error: missing phi copy source vreg"))?;
        Ok(self.vregs.push(VRegDecl {
            name: None,
            ty: src.ty,
            kind: LocalKind::Temp,
            source: None,
        }))
    }

    fn insert_initial_zero_defs(&mut self) -> Result<(), CompileError> {
        if self.initial_zero_values.is_empty() {
            return Ok(());
        }
        let mut values = self.initial_zero_values.iter().copied().collect::<Vec<_>>();
        values.sort_unstable();
        let mut statements = Vec::new();
        for raw in values {
            let value = SsaValueId::from_raw(raw);
            let vreg = self.value_vreg(value)?;
            let decl = self.ssa_value(value)?;
            statements.push(LirStatement::Assign {
                place: LirPlace::VReg(vreg),
                rvalue: LirRvalue::Use(LirOperand::Const(zero_value(decl.ty))),
            });
        }
        let entry = self.map_block(self.ssa_function.entry)?;
        let Some(block) = self.blocks.get_mut(entry) else {
            return Err(CompileError::new("internal error: missing LIR entry block"));
        };
        statements.append(&mut block.statements);
        block.statements = statements;
        Ok(())
    }

    fn edge_needs_split(&self, pred: LirBlockId, succ: LirBlockId) -> Result<bool, CompileError> {
        let block = self
            .blocks
            .get(pred)
            .ok_or_else(|| CompileError::new("internal error: missing phi predecessor"))?;
        let successors = unique_successors(&block.terminator);
        Ok(matches!(block.terminator, LirTerminator::Call { .. })
            || successors.len() > 1 && successors.contains(&succ))
    }

    fn redirect_edge(
        &mut self,
        pred: LirBlockId,
        from: LirBlockId,
        to: LirBlockId,
    ) -> Result<(), CompileError> {
        let Some(block) = self.blocks.get_mut(pred) else {
            return Err(CompileError::new("internal error: missing phi predecessor"));
        };
        redirect_terminator_target(&mut block.terminator, from, to);
        Ok(())
    }

    fn value_vreg(&mut self, value: SsaValueId) -> Result<VRegId, CompileError> {
        if let Some(vreg) = self.value_bindings.get(&value.raw()).copied() {
            return Ok(vreg);
        }
        let decl = self.ssa_value(value)?;
        let origin = decl.origin;
        let ty = decl.ty;
        let source = decl.source;
        let kind = match origin {
            SsaValueOrigin::Param(_) => LocalKind::Param,
            SsaValueOrigin::InitialZero
            | SsaValueOrigin::Phi { .. }
            | SsaValueOrigin::Statement
            | SsaValueOrigin::Call => LocalKind::Temp,
        };
        let name = source
            .and_then(|local| self.mir_function.locals.get(local))
            .and_then(|local| local.name.clone());
        let vreg = self.vregs.push(VRegDecl {
            name,
            ty,
            kind,
            source,
        });
        if matches!(origin, SsaValueOrigin::InitialZero) {
            self.initial_zero_values.insert(value.raw());
        }
        self.value_bindings.insert(value.raw(), vreg);
        Ok(vreg)
    }

    fn ssa_value(&self, value: SsaValueId) -> Result<&SsaValueDecl, CompileError> {
        self.ssa_function
            .values
            .get(value)
            .ok_or_else(|| CompileError::new("internal error: missing SSA value"))
    }

    fn local_binding(&self, local: LocalId) -> Result<LocalBinding, CompileError> {
        self.local_bindings
            .get(&local.raw())
            .copied()
            .ok_or_else(|| CompileError::new("internal error: missing SSA local frame binding"))
    }

    fn map_block(&self, block: SsaBlockId) -> Result<LirBlockId, CompileError> {
        self.block_map
            .get(&block.raw())
            .copied()
            .ok_or_else(|| CompileError::new("internal error: missing SSA/LIR block mapping"))
    }
}

fn unique_successors(terminator: &LirTerminator) -> Vec<LirBlockId> {
    let mut successors = Vec::new();
    match terminator {
        LirTerminator::Goto(target) | LirTerminator::Call { target, .. } => {
            push_unique_block(&mut successors, *target);
        }
        LirTerminator::SwitchBool {
            false_target,
            true_target,
            ..
        } => {
            push_unique_block(&mut successors, *false_target);
            push_unique_block(&mut successors, *true_target);
        }
        LirTerminator::Return(_) | LirTerminator::Unreachable => {}
    }
    successors
}

fn redirect_terminator_target(terminator: &mut LirTerminator, from: LirBlockId, to: LirBlockId) {
    match terminator {
        LirTerminator::Goto(target) | LirTerminator::Call { target, .. } => {
            if *target == from {
                *target = to;
            }
        }
        LirTerminator::SwitchBool {
            false_target,
            true_target,
            ..
        } => {
            if *false_target == from {
                *false_target = to;
            }
            if *true_target == from {
                *true_target = to;
            }
        }
        LirTerminator::Return(_) | LirTerminator::Unreachable => {}
    }
}

fn push_unique_block(blocks: &mut Vec<LirBlockId>, block: LirBlockId) {
    if !blocks.contains(&block) {
        blocks.push(block);
    }
}

fn phi_copy_statement(dst: VRegId, src: VRegId) -> LirStatement {
    LirStatement::Assign {
        place: LirPlace::VReg(dst),
        rvalue: LirRvalue::Use(LirOperand::Copy(Box::new(LirPlace::VReg(src)))),
    }
}

fn zero_value(ty: MirType) -> ConstValue {
    match ty {
        MirType::F32 => ConstValue::F32(0.0f32.to_bits()),
        MirType::Void | MirType::I32 | MirType::Pointer { .. } => ConstValue::I32(0),
    }
}

fn local_size(local: &LocalDecl) -> i64 {
    if matches!(local.ty, MirType::Pointer { .. }) {
        return 8;
    }
    if let Some(object) = &local.object {
        return (object.element_count() as i64 * 4).max(4);
    }
    match local.ty {
        MirType::Void => 0,
        MirType::I32 | MirType::F32 => 4,
        MirType::Pointer { .. } => 8,
    }
}
