use std::collections::{BTreeMap, HashMap, HashSet};

use crate::collection::Arena;
use crate::error::CompileError;
use crate::hir::tree::GlobalInit;
use crate::hir::types::ConstValue;
use crate::mir::ssa::{
    MemoryObjectId, MirSsaBlockId, MirSsaCallDestination, MirSsaFunction, MirSsaOperand, MirSsaPhi,
    MirSsaPlace, MirSsaProgram, MirSsaRvalue, MirSsaStatement, MirSsaTerminator, MirSsaValueDecl,
    MirSsaValueId, MirSsaValueOrigin,
};
use crate::mir::{LocalKind, MirType};

use super::tree::{
    FrameObject, FrameObjectId, LirBlock, LirBlockId, LirFunction, LirGlobal, LirMemoryObject,
    LirOperand, LirPlace, LirProgram, LirRvalue, LirStatement, LirSwitchIntCase, LirTerminator,
    VRegDecl, VRegId,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PointerMemoryObject {
    Uninitialized,
    Unknown,
    Known(LirMemoryObject),
}

pub fn lower_mir_ssa_to_lir(program: &MirSsaProgram) -> Result<LirProgram, CompileError> {
    Ok(LirProgram {
        symbols: program.symbols.clone(),
        globals: program
            .globals
            .iter()
            .map(|global| LirGlobal {
                symbol: global.symbol,
                ty: global.ty,
                object: global.object.clone(),
                layout: global.layout,
                init: match &global.init {
                    GlobalInit::Zero => GlobalInit::Zero,
                    GlobalInit::ConstWords(words) => GlobalInit::ConstWords(words.clone()),
                    GlobalInit::ConstBytes(bytes) => GlobalInit::ConstBytes(bytes.clone()),
                },
                compiler_internal: global.compiler_internal,
            })
            .collect(),
        functions: program
            .functions
            .iter()
            .map(|function| FunctionLowerer::new(function).lower())
            .collect::<Result<Vec<_>, _>>()?,
    })
}

#[derive(Debug, Clone, Copy)]
struct PhiCopy {
    dst: VRegId,
    src: VRegId,
}

struct FunctionLowerer<'a> {
    ssa_function: &'a MirSsaFunction,
    vregs: Arena<VRegDecl>,
    frame_objects: Arena<FrameObject>,
    blocks: Arena<LirBlock>,
    value_bindings: HashMap<u32, VRegId>,
    memory_bindings: HashMap<u32, FrameObjectId>,
    block_map: HashMap<u32, LirBlockId>,
    initial_zero_values: HashSet<u32>,
    value_memory_objects: HashMap<u32, PointerMemoryObject>,
}

impl<'a> FunctionLowerer<'a> {
    fn new(ssa_function: &'a MirSsaFunction) -> Self {
        Self {
            ssa_function,
            vregs: Arena::new(),
            frame_objects: Arena::new(),
            blocks: Arena::new(),
            value_bindings: HashMap::new(),
            memory_bindings: HashMap::new(),
            block_map: HashMap::new(),
            initial_zero_values: HashSet::new(),
            value_memory_objects: HashMap::new(),
        }
    }

    fn lower(mut self) -> Result<LirFunction, CompileError> {
        self.seed_blocks();
        self.infer_pointer_memory_objects();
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

    fn lower_statement(
        &mut self,
        statement: &MirSsaStatement,
    ) -> Result<LirStatement, CompileError> {
        match statement {
            MirSsaStatement::Assign { dst, rvalue } => Ok(LirStatement::Assign {
                place: LirPlace::VReg(self.value_vreg(*dst)?),
                rvalue: self.lower_rvalue(rvalue)?,
            }),
            MirSsaStatement::AssignPlace { place, rvalue } => Ok(LirStatement::Assign {
                place: self.lower_place(place)?,
                rvalue: self.lower_rvalue(rvalue)?,
            }),
            MirSsaStatement::Store { address, value, ty } => Ok(LirStatement::Store {
                address: self.lower_operand(address)?,
                value: self.lower_operand(value)?,
                ty: *ty,
            }),
            MirSsaStatement::StorePointer {
                place,
                value,
                pointee,
            } => Ok(LirStatement::StorePointer {
                place: self.lower_place(place)?,
                value: self.lower_operand(value)?,
                pointee: *pointee,
            }),
            MirSsaStatement::ZeroInit {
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

    fn lower_rvalue(&mut self, rvalue: &MirSsaRvalue) -> Result<LirRvalue, CompileError> {
        match rvalue {
            MirSsaRvalue::Use(operand) => Ok(LirRvalue::Use(self.lower_operand(operand)?)),
            MirSsaRvalue::Unary { op, arg, ty } => Ok(LirRvalue::Unary {
                op: *op,
                arg: self.lower_operand(arg)?,
                ty: *ty,
            }),
            MirSsaRvalue::Binary { op, lhs, rhs, ty } => Ok(LirRvalue::Binary {
                op: *op,
                lhs: self.lower_operand(lhs)?,
                rhs: self.lower_operand(rhs)?,
                ty: *ty,
            }),
            MirSsaRvalue::Cast { arg, from, to } => Ok(LirRvalue::Cast {
                arg: self.lower_operand(arg)?,
                from: *from,
                to: *to,
            }),
            MirSsaRvalue::AddressOf(place) => Ok(LirRvalue::AddressOf(self.lower_place(place)?)),
            MirSsaRvalue::Load(place) => Ok(LirRvalue::Load(self.lower_place(place)?)),
            MirSsaRvalue::LoadPointer { place, pointee } => Ok(LirRvalue::LoadPointer {
                place: self.lower_place(place)?,
                pointee: *pointee,
            }),
        }
    }

    fn lower_terminator(
        &mut self,
        terminator: &MirSsaTerminator,
    ) -> Result<LirTerminator, CompileError> {
        match terminator {
            MirSsaTerminator::Goto(target) => Ok(LirTerminator::Goto(self.map_block(*target)?)),
            MirSsaTerminator::SwitchBool {
                discr,
                false_target,
                true_target,
            } => Ok(LirTerminator::SwitchBool {
                discr: self.lower_operand(discr)?,
                false_target: self.map_block(*false_target)?,
                true_target: self.map_block(*true_target)?,
            }),
            MirSsaTerminator::SwitchInt {
                discr,
                cases,
                default_target,
            } => Ok(LirTerminator::SwitchInt {
                discr: self.lower_operand(discr)?,
                cases: cases
                    .iter()
                    .map(|case| {
                        Ok(LirSwitchIntCase {
                            value: case.value,
                            target: self.map_block(case.target)?,
                        })
                    })
                    .collect::<Result<Vec<_>, CompileError>>()?,
                default_target: self.map_block(*default_target)?,
            }),
            MirSsaTerminator::Call {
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
            MirSsaTerminator::Return(Some(value)) => {
                Ok(LirTerminator::Return(Some(self.lower_operand(value)?)))
            }
            MirSsaTerminator::Return(None) => Ok(LirTerminator::Return(None)),
            MirSsaTerminator::Unreachable => Ok(LirTerminator::Unreachable),
        }
    }

    fn lower_call_destination(
        &mut self,
        destination: &MirSsaCallDestination,
    ) -> Result<LirPlace, CompileError> {
        match destination {
            MirSsaCallDestination::Value(value) => Ok(LirPlace::VReg(self.value_vreg(*value)?)),
            MirSsaCallDestination::Place(place) => self.lower_place(place),
        }
    }

    fn lower_operand(&mut self, operand: &MirSsaOperand) -> Result<LirOperand, CompileError> {
        match operand {
            MirSsaOperand::Const(value) => Ok(LirOperand::Const(*value)),
            MirSsaOperand::Value(value) => Ok(LirOperand::Copy(Box::new(LirPlace::VReg(
                self.value_vreg(*value)?,
            )))),
            MirSsaOperand::CopyPlace(place) => {
                Ok(LirOperand::Copy(Box::new(self.lower_place(place)?)))
            }
            MirSsaOperand::MovePlace(place) => {
                Ok(LirOperand::Move(Box::new(self.lower_place(place)?)))
            }
        }
    }

    fn lower_place(&mut self, place: &MirSsaPlace) -> Result<LirPlace, CompileError> {
        match place {
            MirSsaPlace::Memory(object) => Ok(LirPlace::FrameObject(self.memory_binding(*object)?)),
            MirSsaPlace::Global(symbol) => Ok(LirPlace::Global(*symbol)),
            MirSsaPlace::Deref(address) => {
                Ok(LirPlace::Deref(Box::new(self.lower_operand(address)?)))
            }
            MirSsaPlace::Index {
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
            MirSsaPlace::PointerIndex {
                base,
                index,
                stride,
                pointee,
            } => Ok(LirPlace::PointerIndex {
                base: Box::new(self.lower_place(base)?),
                index: self.lower_operand(index)?,
                stride: *stride,
                pointee: *pointee,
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
            let pred = self.map_block(MirSsaBlockId::from_raw(pred_raw))?;
            let succ = self.map_block(MirSsaBlockId::from_raw(succ_raw))?;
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
            memory_object: src.memory_object,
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
            let value = MirSsaValueId::from_raw(raw);
            let vreg = self.value_vreg(value)?;
            let decl = self.ssa_value(value)?;
            statements.push(LirStatement::Assign {
                place: LirPlace::VReg(vreg),
                rvalue: LirRvalue::Use(LirOperand::Const(zero_value(decl.ty)?)),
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

    fn value_vreg(&mut self, value: MirSsaValueId) -> Result<VRegId, CompileError> {
        if let Some(vreg) = self.value_bindings.get(&value.raw()).copied() {
            return Ok(vreg);
        }
        let decl = self.ssa_value(value)?;
        let origin = decl.origin;
        let ty = decl.ty;
        let source = decl.source;
        let kind = match origin {
            MirSsaValueOrigin::Param(_) => LocalKind::Param,
            MirSsaValueOrigin::InitialZero
            | MirSsaValueOrigin::Phi { .. }
            | MirSsaValueOrigin::Statement
            | MirSsaValueOrigin::Call => LocalKind::Temp,
        };
        let memory_object = self
            .value_memory_objects
            .get(&value.raw())
            .and_then(|object| match object {
                PointerMemoryObject::Known(object) => Some(*object),
                PointerMemoryObject::Uninitialized | PointerMemoryObject::Unknown => None,
            });
        let vreg = self.vregs.push(VRegDecl {
            name: decl.name.clone(),
            ty,
            kind,
            source,
            memory_object,
        });
        if matches!(origin, MirSsaValueOrigin::InitialZero) {
            self.initial_zero_values.insert(value.raw());
        }
        self.value_bindings.insert(value.raw(), vreg);
        Ok(vreg)
    }

    fn infer_pointer_memory_objects(&mut self) {
        for (value, decl) in self.ssa_function.values.iter() {
            if matches!(decl.ty, MirType::Pointer { .. }) {
                let initial = match decl.origin {
                    MirSsaValueOrigin::Statement | MirSsaValueOrigin::Phi { .. } => {
                        PointerMemoryObject::Uninitialized
                    }
                    MirSsaValueOrigin::Param(_)
                    | MirSsaValueOrigin::InitialZero
                    | MirSsaValueOrigin::Call => PointerMemoryObject::Unknown,
                };
                self.value_memory_objects.insert(value.raw(), initial);
            }
        }

        let mut changed = true;
        while changed {
            changed = false;
            for (_block_id, block) in self.ssa_function.blocks.iter() {
                for statement in &block.statements {
                    if let MirSsaStatement::Assign { dst, rvalue } = statement {
                        let fact = self.pointer_memory_object_from_rvalue(rvalue);
                        changed = self.set_value_memory_object(dst.raw(), fact) || changed;
                    }
                }
                for phi in &block.phis {
                    let fact = self.pointer_object_of_phi_incomings(phi);
                    changed = self.set_value_memory_object(phi.dst.raw(), fact) || changed;
                }
            }
        }
    }

    fn pointer_memory_object_from_rvalue(&mut self, rvalue: &MirSsaRvalue) -> PointerMemoryObject {
        match rvalue {
            MirSsaRvalue::AddressOf(place) => self.pointer_object_of_place(place),
            MirSsaRvalue::Use(operand) => self.pointer_object_of_operand(operand),
            _ => PointerMemoryObject::Unknown,
        }
    }

    fn pointer_object_of_phi_incomings(&self, phi: &MirSsaPhi) -> PointerMemoryObject {
        let mut object = None;
        let mut saw_incoming = false;
        for incoming in &phi.incomings {
            saw_incoming = true;
            let incoming_fact = self
                .value_memory_objects
                .get(&incoming.value.raw())
                .copied()
                .unwrap_or(PointerMemoryObject::Unknown);
            match incoming_fact {
                PointerMemoryObject::Uninitialized => {}
                PointerMemoryObject::Unknown => return PointerMemoryObject::Unknown,
                PointerMemoryObject::Known(incoming) => {
                    if object.is_some_and(|current| current != incoming) {
                        return PointerMemoryObject::Unknown;
                    }
                    object = Some(incoming);
                }
            }
        }
        match object {
            Some(object) => PointerMemoryObject::Known(object),
            None if saw_incoming => PointerMemoryObject::Uninitialized,
            None => PointerMemoryObject::Unknown,
        }
    }

    fn pointer_object_of_operand(&mut self, operand: &MirSsaOperand) -> PointerMemoryObject {
        match operand {
            MirSsaOperand::Const(_) => PointerMemoryObject::Unknown,
            MirSsaOperand::Value(value) => self
                .value_memory_objects
                .get(&value.raw())
                .copied()
                .unwrap_or(PointerMemoryObject::Unknown),
            // Reading a pointer from an object does not make the loaded
            // pointer alias that storage object.  Without an exact MemorySSA
            // store-to-load proof, its pointee identity is unknown.
            MirSsaOperand::CopyPlace(_) | MirSsaOperand::MovePlace(_) => {
                PointerMemoryObject::Unknown
            }
        }
    }

    fn pointer_object_of_place(&mut self, place: &MirSsaPlace) -> PointerMemoryObject {
        match place {
            MirSsaPlace::Memory(object) => {
                let frame = self.memory_binding(*object);
                match frame {
                    Ok(frame) => PointerMemoryObject::Known(LirMemoryObject::FrameObject(frame)),
                    Err(_) => PointerMemoryObject::Unknown,
                }
            }
            MirSsaPlace::Global(symbol) => {
                PointerMemoryObject::Known(LirMemoryObject::Global(*symbol))
            }
            _ => PointerMemoryObject::Unknown,
        }
    }

    fn set_value_memory_object(&mut self, value: u32, object: PointerMemoryObject) -> bool {
        let Some(existing) = self.value_memory_objects.get(&value).copied() else {
            return false;
        };
        let joined = match (existing, object) {
            (PointerMemoryObject::Unknown, _)
            | (PointerMemoryObject::Known(_), PointerMemoryObject::Uninitialized) => existing,
            (PointerMemoryObject::Uninitialized, incoming) => incoming,
            (PointerMemoryObject::Known(current), PointerMemoryObject::Known(incoming))
                if current != incoming =>
            {
                PointerMemoryObject::Unknown
            }
            (_, incoming) => incoming,
        };
        if joined == existing {
            false
        } else {
            self.value_memory_objects.insert(value, joined);
            true
        }
    }

    fn ssa_value(&self, value: MirSsaValueId) -> Result<&MirSsaValueDecl, CompileError> {
        self.ssa_function
            .values
            .get(value)
            .ok_or_else(|| CompileError::new("internal error: missing SSA value"))
    }

    fn memory_binding(&mut self, object: MemoryObjectId) -> Result<FrameObjectId, CompileError> {
        if let Some(frame) = self.memory_bindings.get(&object.raw()).copied() {
            return Ok(frame);
        }
        // Create frame slots only for memory objects that survive SSA cleanup.
        let decl = self
            .ssa_function
            .memory_objects
            .get(object)
            .ok_or_else(|| CompileError::new("internal error: missing SSA memory object"))?;
        let frame = self.frame_objects.push(FrameObject {
            name: decl.name.clone(),
            ty: decl.ty,
            object: decl.object.clone(),
            kind: decl.kind,
            source: decl.source,
            bytes: decl.bytes,
            align: decl.align,
        });
        self.memory_bindings.insert(object.raw(), frame);
        Ok(frame)
    }

    fn map_block(&self, block: MirSsaBlockId) -> Result<LirBlockId, CompileError> {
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
        LirTerminator::SwitchInt {
            cases,
            default_target,
            ..
        } => {
            push_unique_block(&mut successors, *default_target);
            for case in cases {
                push_unique_block(&mut successors, case.target);
            }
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
        LirTerminator::SwitchInt {
            cases,
            default_target,
            ..
        } => {
            if *default_target == from {
                *default_target = to;
            }
            for case in cases {
                if case.target == from {
                    case.target = to;
                }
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

fn zero_value(ty: MirType) -> Result<ConstValue, CompileError> {
    match ty {
        MirType::F32 => Ok(ConstValue::F32(0.0f32.to_bits())),
        MirType::F64 => Ok(ConstValue::F64(0.0f64.to_bits())),
        MirType::CInteger(kind) => Ok(ConstValue::zero(crate::hir::ScalarType::CInteger(kind))),
        MirType::Void | MirType::I32 | MirType::Pointer { .. } => Ok(ConstValue::I32(0)),
        MirType::Vector(_) | MirType::Mask(_) => Err(CompileError::new(
            "vector and predicate values must be defined before use",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        collection::Arena,
        hir::{
            symbol::{FunctionSig, SymbolId, SymbolTable},
            types::{HirType, ScalarType},
        },
        mir::{
            BasicBlockId, LocalId,
            ssa::{
                MemoryObjectDecl, MirSsaBlock, MirSsaFunction, MirSsaIncoming, MirSsaOperand,
                MirSsaPhi, MirSsaPhiKind, MirSsaPlace, MirSsaProgram, MirSsaRvalue,
                MirSsaStatement, MirSsaTerminator, MirSsaValueDecl,
            },
        },
    };

    fn pointer_value(name: &str) -> MirSsaValueDecl {
        MirSsaValueDecl {
            name: Some(name.to_string()),
            source: Some(LocalId::from_raw(0)),
            ty: MirType::Pointer {
                pointee: ScalarType::I32,
            },
            kind: LocalKind::Temp,
            origin: crate::mir::ssa::MirSsaValueOrigin::Statement,
        }
    }

    fn lookup_memory_object(function: &LirFunction, name: &str) -> Option<LirMemoryObject> {
        function.vregs.iter().find_map(|(_, vreg)| {
            if vreg.name.as_deref() == Some(name) {
                vreg.memory_object
            } else {
                None
            }
        })
    }

    #[test]
    fn pointer_memory_object_is_propagated_from_copy() {
        let mut memory_objects = Arena::new();
        let memory = memory_objects.push(MemoryObjectDecl {
            name: Some("memory".to_string()),
            ty: MirType::I32,
            object: None,
            kind: LocalKind::Temp,
            source: Some(LocalId::from_raw(0)),
            bytes: 8,
            align: 8,
        });
        let mut values = Arena::new();
        let source = values.push(pointer_value("source"));
        let copy = values.push(pointer_value("copy"));
        let mut blocks = Arena::new();
        let source_block = blocks.push(MirSsaBlock {
            source: BasicBlockId::from_raw(0),
            phis: Vec::new(),
            statements: vec![MirSsaStatement::Assign {
                dst: source,
                rvalue: MirSsaRvalue::AddressOf(MirSsaPlace::Memory(memory)),
            }],
            terminator: MirSsaTerminator::Unreachable,
        });
        blocks.push(MirSsaBlock {
            source: BasicBlockId::from_raw(1),
            phis: Vec::new(),
            statements: vec![MirSsaStatement::Assign {
                dst: copy,
                rvalue: MirSsaRvalue::Use(MirSsaOperand::Value(source)),
            }],
            terminator: MirSsaTerminator::Unreachable,
        });
        let function = MirSsaFunction {
            symbol: SymbolId::from_raw(0),
            sig: FunctionSig {
                ret: HirType::Void,
                params: Vec::new(),
            },
            memory_objects,
            values,
            blocks,
            entry: source_block,
        };
        let result = lower_mir_ssa_to_lir(&MirSsaProgram {
            symbols: SymbolTable::new(),
            globals: Vec::new(),
            functions: vec![function],
        });
        assert!(result.is_ok());
        let program = result.expect("expected lowered program");
        let function = &program.functions[0];
        let source_object =
            lookup_memory_object(function, "source").expect("expected source memory object");
        let copy_object =
            lookup_memory_object(function, "copy").expect("expected copy memory object");
        assert_eq!(source_object, copy_object);
    }

    #[test]
    fn pointer_loaded_from_storage_has_unknown_pointee_object() {
        let mut memory_objects = Arena::new();
        let pointer_slot = memory_objects.push(MemoryObjectDecl {
            name: Some("pointer_slot".to_string()),
            ty: MirType::Pointer {
                pointee: ScalarType::I32,
            },
            object: None,
            kind: LocalKind::Temp,
            source: Some(LocalId::from_raw(0)),
            bytes: 8,
            align: 8,
        });
        let mut values = Arena::new();
        let loaded = values.push(pointer_value("loaded"));
        let mut blocks = Arena::new();
        let entry = blocks.push(MirSsaBlock {
            source: BasicBlockId::from_raw(0),
            phis: Vec::new(),
            statements: vec![MirSsaStatement::Assign {
                dst: loaded,
                rvalue: MirSsaRvalue::Use(MirSsaOperand::CopyPlace(Box::new(MirSsaPlace::Memory(
                    pointer_slot,
                )))),
            }],
            terminator: MirSsaTerminator::Unreachable,
        });
        let program = lower_mir_ssa_to_lir(&MirSsaProgram {
            symbols: SymbolTable::new(),
            globals: Vec::new(),
            functions: vec![MirSsaFunction {
                symbol: SymbolId::from_raw(0),
                sig: FunctionSig {
                    ret: HirType::Void,
                    params: Vec::new(),
                },
                memory_objects,
                values,
                blocks,
                entry,
            }],
        })
        .expect("expected pointer load lowering to succeed");

        assert!(lookup_memory_object(&program.functions[0], "loaded").is_none());
    }

    #[test]
    fn pointer_memory_object_from_phi_incomings_is_noalias_unknown_when_objects_conflict() {
        let mut memory_objects = Arena::new();
        let first = memory_objects.push(MemoryObjectDecl {
            name: Some("first".to_string()),
            ty: MirType::I32,
            object: None,
            kind: LocalKind::Temp,
            source: Some(LocalId::from_raw(0)),
            bytes: 8,
            align: 8,
        });
        let second = memory_objects.push(MemoryObjectDecl {
            name: Some("second".to_string()),
            ty: MirType::I32,
            object: None,
            kind: LocalKind::Temp,
            source: Some(LocalId::from_raw(0)),
            bytes: 8,
            align: 8,
        });
        let mut values = Arena::new();
        let first_ptr = values.push(pointer_value("first_ptr"));
        let second_ptr = values.push(pointer_value("second_ptr"));
        let merged_ptr = values.push(pointer_value("merged_ptr"));
        let mut blocks = Arena::new();
        let first_block = blocks.push(MirSsaBlock {
            source: BasicBlockId::from_raw(0),
            phis: Vec::new(),
            statements: vec![MirSsaStatement::Assign {
                dst: first_ptr,
                rvalue: MirSsaRvalue::AddressOf(MirSsaPlace::Memory(first)),
            }],
            terminator: MirSsaTerminator::Unreachable,
        });
        blocks.push(MirSsaBlock {
            source: BasicBlockId::from_raw(1),
            phis: Vec::new(),
            statements: vec![MirSsaStatement::Assign {
                dst: second_ptr,
                rvalue: MirSsaRvalue::AddressOf(MirSsaPlace::Memory(second)),
            }],
            terminator: MirSsaTerminator::Unreachable,
        });
        let _third_block = blocks.push(MirSsaBlock {
            source: BasicBlockId::from_raw(2),
            phis: vec![MirSsaPhi {
                dst: merged_ptr,
                source: LocalId::from_raw(0),
                kind: MirSsaPhiKind::Merge,
                incomings: vec![
                    MirSsaIncoming {
                        block: first_block,
                        value: first_ptr,
                    },
                    MirSsaIncoming {
                        block: first_block,
                        value: second_ptr,
                    },
                ],
            }],
            statements: Vec::new(),
            terminator: MirSsaTerminator::Unreachable,
        });
        let function = MirSsaFunction {
            symbol: SymbolId::from_raw(0),
            sig: FunctionSig {
                ret: HirType::Void,
                params: Vec::new(),
            },
            memory_objects,
            values,
            blocks,
            entry: first_block,
        };
        let result = lower_mir_ssa_to_lir(&MirSsaProgram {
            symbols: SymbolTable::new(),
            globals: Vec::new(),
            functions: vec![function],
        });
        assert!(result.is_ok());
        let program = result.expect("expected lowered program");
        let function = &program.functions[0];
        assert!(lookup_memory_object(function, "merged_ptr").is_none());
    }

    #[test]
    fn pointer_memory_object_from_phi_incomings_is_known_when_objects_are_same() {
        let mut memory_objects = Arena::new();
        let shared = memory_objects.push(MemoryObjectDecl {
            name: Some("shared".to_string()),
            ty: MirType::I32,
            object: None,
            kind: LocalKind::Temp,
            source: Some(LocalId::from_raw(0)),
            bytes: 8,
            align: 8,
        });
        let mut values = Arena::new();
        let first_ptr = values.push(pointer_value("first_ptr"));
        let second_ptr = values.push(pointer_value("second_ptr"));
        let merged_ptr = values.push(pointer_value("merged_ptr"));
        let mut blocks = Arena::new();
        let first_block = blocks.push(MirSsaBlock {
            source: BasicBlockId::from_raw(0),
            phis: Vec::new(),
            statements: vec![MirSsaStatement::Assign {
                dst: first_ptr,
                rvalue: MirSsaRvalue::AddressOf(MirSsaPlace::Memory(shared)),
            }],
            terminator: MirSsaTerminator::Unreachable,
        });
        let _second_block = blocks.push(MirSsaBlock {
            source: BasicBlockId::from_raw(1),
            phis: Vec::new(),
            statements: vec![MirSsaStatement::Assign {
                dst: second_ptr,
                rvalue: MirSsaRvalue::AddressOf(MirSsaPlace::Memory(shared)),
            }],
            terminator: MirSsaTerminator::Unreachable,
        });
        let _third_block = blocks.push(MirSsaBlock {
            source: BasicBlockId::from_raw(2),
            phis: vec![MirSsaPhi {
                dst: merged_ptr,
                source: LocalId::from_raw(0),
                kind: MirSsaPhiKind::Merge,
                incomings: vec![
                    MirSsaIncoming {
                        block: first_block,
                        value: first_ptr,
                    },
                    MirSsaIncoming {
                        block: first_block,
                        value: second_ptr,
                    },
                ],
            }],
            statements: Vec::new(),
            terminator: MirSsaTerminator::Unreachable,
        });
        let function = MirSsaFunction {
            symbol: SymbolId::from_raw(0),
            sig: FunctionSig {
                ret: HirType::Void,
                params: Vec::new(),
            },
            memory_objects,
            values,
            blocks,
            entry: first_block,
        };
        let result = lower_mir_ssa_to_lir(&MirSsaProgram {
            symbols: SymbolTable::new(),
            globals: Vec::new(),
            functions: vec![function],
        });
        assert!(result.is_ok());
        let program = result.expect("expected lowered program");
        let function = &program.functions[0];
        let merged = lookup_memory_object(function, "merged_ptr")
            .expect("expected merged_ptr to keep known memory object");
        let first =
            lookup_memory_object(function, "first_ptr").expect("expected first_ptr memory object");
        let second = lookup_memory_object(function, "second_ptr")
            .expect("expected second_ptr memory object");
        assert_eq!(first, merged);
        assert_eq!(second, merged);
    }

    #[test]
    fn pointer_memory_object_survives_a_same_object_loop_phi() {
        let mut memory_objects = Arena::new();
        let shared = memory_objects.push(MemoryObjectDecl {
            name: Some("shared".to_string()),
            ty: MirType::I32,
            object: None,
            kind: LocalKind::Temp,
            source: Some(LocalId::from_raw(0)),
            bytes: 8,
            align: 8,
        });
        let loop_block = MirSsaBlockId::from_raw(1);
        let mut values = Arena::new();
        let source = values.push(pointer_value("source"));
        let mut merged_decl = pointer_value("merged");
        merged_decl.origin = MirSsaValueOrigin::Phi { block: loop_block };
        let merged = values.push(merged_decl);
        let back = values.push(pointer_value("back"));
        let mut blocks = Arena::new();
        let entry = blocks.push(MirSsaBlock {
            source: BasicBlockId::from_raw(0),
            phis: Vec::new(),
            statements: vec![MirSsaStatement::Assign {
                dst: source,
                rvalue: MirSsaRvalue::AddressOf(MirSsaPlace::Memory(shared)),
            }],
            terminator: MirSsaTerminator::Goto(loop_block),
        });
        let actual_loop = blocks.push(MirSsaBlock {
            source: BasicBlockId::from_raw(1),
            phis: vec![MirSsaPhi {
                dst: merged,
                source: LocalId::from_raw(0),
                kind: MirSsaPhiKind::Merge,
                incomings: vec![
                    MirSsaIncoming {
                        block: entry,
                        value: source,
                    },
                    MirSsaIncoming {
                        block: loop_block,
                        value: back,
                    },
                ],
            }],
            statements: vec![MirSsaStatement::Assign {
                dst: back,
                rvalue: MirSsaRvalue::Use(MirSsaOperand::Value(merged)),
            }],
            terminator: MirSsaTerminator::Goto(loop_block),
        });
        assert_eq!(actual_loop, loop_block);
        let program = lower_mir_ssa_to_lir(&MirSsaProgram {
            symbols: SymbolTable::new(),
            globals: Vec::new(),
            functions: vec![MirSsaFunction {
                symbol: SymbolId::from_raw(0),
                sig: FunctionSig {
                    ret: HirType::Void,
                    params: Vec::new(),
                },
                memory_objects,
                values,
                blocks,
                entry,
            }],
        })
        .expect("expected loop phi lowering to succeed");
        let function = &program.functions[0];
        let source_object =
            lookup_memory_object(function, "source").expect("expected source object");
        assert_eq!(
            lookup_memory_object(function, "merged"),
            Some(source_object)
        );
        assert_eq!(lookup_memory_object(function, "back"), Some(source_object));
    }
}
