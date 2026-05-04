use std::collections::BTreeMap;

use crate::collection::Arena;
use crate::error::CompileError;
use crate::hir::symbol::{FunctionSig, Symbol, SymbolId, SymbolKind};
use crate::hir::tree::{
    HirBinaryOp, HirBlock, HirBlockItem, HirDecl, HirExpr, HirExprKind, HirFunction, HirInit,
    HirPlace, HirProgram, HirStmt, HirUnaryOp, PlaceType,
};
use crate::hir::types::{ConstValue, HirType, ScalarType, ValueType, product_or_one};
use crate::mir::tree::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirGlobal,
    MirObjectType, MirProgram, MirType, MirUnaryOp, Operand, Place, Rvalue, Statement, Terminator,
};

pub fn build_mir(hir: &HirProgram) -> Result<MirProgram, CompileError> {
    MirBuilder::new().build(hir)
}

pub struct MirBuilder;

impl MirBuilder {
    pub fn new() -> Self {
        Self
    }

    pub fn build(self, hir: &HirProgram) -> Result<MirProgram, CompileError> {
        let globals =
            hir.globals
                .iter()
                .map(|global| {
                    let symbol = hir.symbols.get(global.symbol).ok_or_else(|| {
                        CompileError::new("internal error: invalid global symbol")
                    })?;
                    Ok(MirGlobal {
                        symbol: global.symbol,
                        ty: MirType::from_hir(symbol.ty),
                        object: object_type(symbol),
                        init: global.init.clone(),
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;

        let functions = hir
            .functions
            .iter()
            .map(|function| FunctionBuilder::new(hir, function).build())
            .collect::<Result<Vec<_>, _>>()?;

        Ok(MirProgram {
            symbols: hir.symbols.clone(),
            globals,
            functions,
        })
    }
}

impl Default for MirBuilder {
    fn default() -> Self {
        Self::new()
    }
}

struct FunctionBuilder<'a> {
    hir: &'a HirProgram,
    function: &'a HirFunction,
    locals: Arena<LocalDecl>,
    blocks: Arena<BasicBlock>,
    current: BasicBlockId,
    local_for_symbol: BTreeMap<u32, LocalId>,
    loop_stack: Vec<LoopTargets>,
}

#[derive(Clone, Copy)]
struct LoopTargets {
    head: BasicBlockId,
    exit: BasicBlockId,
}

#[derive(Clone)]
struct TypedOperand {
    operand: Operand,
    ty: ValueType,
}

impl<'a> FunctionBuilder<'a> {
    fn new(hir: &'a HirProgram, function: &'a HirFunction) -> Self {
        let mut blocks = Arena::new();
        let entry = blocks.push(BasicBlock {
            statements: Vec::new(),
            terminator: Terminator::Unreachable,
        });
        Self {
            hir,
            function,
            locals: Arena::new(),
            blocks,
            current: entry,
            local_for_symbol: BTreeMap::new(),
            loop_stack: Vec::new(),
        }
    }

    fn build(mut self) -> Result<MirFunction, CompileError> {
        let sig = self.function_sig()?;
        let entry = self.current;
        for param in &self.function.params {
            self.ensure_symbol_local(param.symbol, LocalKind::Param)?;
        }
        self.lower_block(&self.function.body)?;
        if !self.current_is_terminated() {
            self.set_terminator(Terminator::Return(None))?;
        }
        Ok(MirFunction {
            symbol: self.function.symbol,
            sig,
            locals: self.locals,
            blocks: self.blocks,
            entry,
        })
    }

    fn function_sig(&self) -> Result<FunctionSig, CompileError> {
        self.symbol(self.function.symbol)?
            .signature
            .clone()
            .ok_or_else(|| CompileError::new("internal error: missing function signature"))
    }

    fn lower_block(&mut self, block: &HirBlock) -> Result<(), CompileError> {
        for item in &block.items {
            self.ensure_open_block();
            match item {
                HirBlockItem::Decl(decl) => self.lower_decl(decl)?,
                HirBlockItem::Stmt(stmt) => self.lower_stmt(stmt)?,
            }
        }
        Ok(())
    }

    fn lower_decl(&mut self, decl: &HirDecl) -> Result<(), CompileError> {
        let local = self.ensure_symbol_local(decl.symbol, LocalKind::Source)?;
        let place = Place::Local(local);
        let Some(init) = &decl.init else {
            return Ok(());
        };
        match init {
            HirInit::Scalar(expr) => {
                let value = self.lower_expr(expr)?.operand;
                self.push_statement(Statement::Assign {
                    place,
                    rvalue: Rvalue::Use(value),
                })?;
            }
            HirInit::Aggregate(init) => {
                self.push_statement(Statement::ZeroInit {
                    place: place.clone(),
                    elements: product_or_one(&init.dims),
                    element: init.element,
                })?;
                for (index, expr) in init.elements.iter().enumerate() {
                    let Some(expr) = expr else {
                        continue;
                    };
                    let value = self.lower_expr(expr)?.operand;
                    let element_place = Place::Index {
                        base: Box::new(place.clone()),
                        index: Operand::Const(ConstValue::I32(index as i32)),
                        stride: 1,
                        element: init.element,
                    };
                    self.push_statement(Statement::Assign {
                        place: element_place,
                        rvalue: Rvalue::Use(value),
                    })?;
                }
            }
        }
        Ok(())
    }

    fn lower_stmt(&mut self, stmt: &HirStmt) -> Result<(), CompileError> {
        match stmt {
            HirStmt::Block(block) => self.lower_block(block),
            HirStmt::Empty => Ok(()),
            HirStmt::Expr(expr) => {
                self.lower_expr_maybe_void(expr)?;
                Ok(())
            }
            HirStmt::Assign { target, value } => {
                let target = self.lower_place(target)?;
                let value = self.lower_expr(value)?.operand;
                self.push_statement(Statement::Assign {
                    place: target,
                    rvalue: Rvalue::Use(value),
                })
            }
            HirStmt::If {
                cond,
                then_branch,
                else_branch,
            } => self.lower_if(cond, then_branch, else_branch.as_deref()),
            HirStmt::While { cond, body } => self.lower_while(cond, body),
            HirStmt::Break => {
                let Some(targets) = self.loop_stack.last().copied() else {
                    return Err(CompileError::new("break used outside loop"));
                };
                self.set_terminator(Terminator::Goto(targets.exit))
            }
            HirStmt::Continue => {
                let Some(targets) = self.loop_stack.last().copied() else {
                    return Err(CompileError::new("continue used outside loop"));
                };
                self.set_terminator(Terminator::Goto(targets.head))
            }
            HirStmt::Return(expr) => {
                let value = expr
                    .as_ref()
                    .map(|expr| self.lower_expr(expr).map(|value| value.operand))
                    .transpose()?;
                self.set_terminator(Terminator::Return(value))
            }
        }
    }

    fn lower_if(
        &mut self,
        cond: &HirExpr,
        then_branch: &HirStmt,
        else_branch: Option<&HirStmt>,
    ) -> Result<(), CompileError> {
        let then_bb = self.new_block();
        let else_bb = self.new_block();
        let join_bb = self.new_block();
        self.lower_condition(cond, then_bb, else_bb)?;

        self.current = then_bb;
        self.lower_stmt(then_branch)?;
        self.goto_if_open(join_bb)?;

        self.current = else_bb;
        if let Some(else_branch) = else_branch {
            self.lower_stmt(else_branch)?;
        }
        self.goto_if_open(join_bb)?;

        self.current = join_bb;
        Ok(())
    }

    fn lower_while(&mut self, cond: &HirExpr, body: &HirStmt) -> Result<(), CompileError> {
        let head_bb = self.new_block();
        let body_bb = self.new_block();
        let exit_bb = self.new_block();
        self.goto_if_open(head_bb)?;

        self.current = head_bb;
        self.lower_condition(cond, body_bb, exit_bb)?;

        self.current = body_bb;
        self.loop_stack.push(LoopTargets {
            head: head_bb,
            exit: exit_bb,
        });
        self.lower_stmt(body)?;
        self.loop_stack.pop();
        self.goto_if_open(head_bb)?;

        self.current = exit_bb;
        Ok(())
    }

    fn lower_expr_maybe_void(
        &mut self,
        expr: &HirExpr,
    ) -> Result<Option<TypedOperand>, CompileError> {
        if expr.ty == ValueType::Void {
            self.lower_void_expr(expr)?;
            Ok(None)
        } else {
            Ok(Some(self.lower_expr(expr)?))
        }
    }

    fn lower_void_expr(&mut self, expr: &HirExpr) -> Result<(), CompileError> {
        match &expr.kind {
            HirExprKind::Call { callee, args } => {
                self.lower_call(*callee, args, ValueType::Void)?;
                Ok(())
            }
            _ => Err(CompileError::new(
                "internal error: non-call void expression in HIR",
            )),
        }
    }

    fn lower_expr(&mut self, expr: &HirExpr) -> Result<TypedOperand, CompileError> {
        match &expr.kind {
            HirExprKind::Const(value) => Ok(TypedOperand {
                operand: Operand::Const(*value),
                ty: expr.ty,
            }),
            HirExprKind::Place(place) => self.lower_place_expr(place, expr.ty),
            HirExprKind::Call { callee, args } => self.lower_call(*callee, args, expr.ty),
            HirExprKind::Unary { op, expr: inner } => {
                let value = self.lower_expr(inner)?;
                let scalar = value
                    .ty
                    .scalar()
                    .ok_or_else(|| CompileError::new("unary MIR operand must be scalar"))?;
                let local = self.new_temp(MirType::from_value(expr.ty));
                self.push_statement(Statement::Assign {
                    place: Place::Local(local),
                    rvalue: Rvalue::Unary {
                        op: map_unary_op(*op),
                        arg: value.operand,
                        ty: scalar,
                    },
                })?;
                Ok(self.copy_local(local, expr.ty))
            }
            HirExprKind::Binary { op, lhs, rhs }
                if matches!(op, HirBinaryOp::And | HirBinaryOp::Or) =>
            {
                self.lower_short_circuit_value(*op, lhs, rhs)
            }
            HirExprKind::Binary { op, lhs, rhs } => {
                let lhs = self.lower_expr(lhs)?;
                let rhs = self.lower_expr(rhs)?;
                let ty = binary_operand_ty(*op, lhs.ty, rhs.ty)?;
                let local = self.new_temp(MirType::from_value(expr.ty));
                self.push_statement(Statement::Assign {
                    place: Place::Local(local),
                    rvalue: Rvalue::Binary {
                        op: map_binary_op(*op),
                        lhs: lhs.operand,
                        rhs: rhs.operand,
                        ty,
                    },
                })?;
                Ok(self.copy_local(local, expr.ty))
            }
            HirExprKind::Cast { expr: inner, to } => {
                let value = self.lower_expr(inner)?;
                let from = value
                    .ty
                    .scalar()
                    .ok_or_else(|| CompileError::new("cast source must be scalar"))?;
                let local = self.new_temp(MirType::from_value(expr.ty));
                self.push_statement(Statement::Assign {
                    place: Place::Local(local),
                    rvalue: Rvalue::Cast {
                        arg: value.operand,
                        from,
                        to: *to,
                    },
                })?;
                Ok(self.copy_local(local, expr.ty))
            }
        }
    }

    fn lower_place_expr(
        &mut self,
        hir_place: &HirPlace,
        ty: ValueType,
    ) -> Result<TypedOperand, CompileError> {
        let place = self.lower_place(hir_place)?;
        match &hir_place.result {
            PlaceType::Scalar(_) => Ok(TypedOperand {
                operand: Operand::Copy(Box::new(place)),
                ty,
            }),
            PlaceType::Array(_) => {
                let local = self.new_temp(MirType::from_value(ty));
                self.push_statement(Statement::Assign {
                    place: Place::Local(local),
                    rvalue: Rvalue::AddressOf(place),
                })?;
                Ok(self.copy_local(local, ty))
            }
            PlaceType::Pointer { .. } => {
                let symbol = self.symbol(hir_place.base)?;
                if hir_place.indices.is_empty() && matches!(symbol.ty, HirType::Pointer { .. }) {
                    Ok(TypedOperand {
                        operand: Operand::Copy(Box::new(place)),
                        ty,
                    })
                } else {
                    let local = self.new_temp(MirType::from_value(ty));
                    self.push_statement(Statement::Assign {
                        place: Place::Local(local),
                        rvalue: Rvalue::AddressOf(place),
                    })?;
                    Ok(self.copy_local(local, ty))
                }
            }
        }
    }

    fn lower_call(
        &mut self,
        callee: SymbolId,
        args: &[HirExpr],
        ty: ValueType,
    ) -> Result<TypedOperand, CompileError> {
        let mut mir_args = Vec::new();
        for arg in args {
            mir_args.push(self.lower_expr(arg)?.operand);
        }
        let destination = if ty == ValueType::Void {
            None
        } else {
            Some(Place::Local(self.new_temp(MirType::from_value(ty))))
        };
        let target = self.new_block();
        self.set_terminator(Terminator::Call {
            callee,
            args: mir_args,
            destination: destination.clone(),
            target,
        })?;
        self.current = target;
        match destination {
            Some(Place::Local(local)) => Ok(self.copy_local(local, ty)),
            None => Ok(TypedOperand {
                operand: Operand::Const(ConstValue::I32(0)),
                ty: ValueType::Void,
            }),
            Some(_) => Err(CompileError::new(
                "internal error: call destination must be local",
            )),
        }
    }

    fn lower_short_circuit_value(
        &mut self,
        op: HirBinaryOp,
        lhs: &HirExpr,
        rhs: &HirExpr,
    ) -> Result<TypedOperand, CompileError> {
        let result = self.new_temp(MirType::I32);
        let true_bb = self.new_block();
        let false_bb = self.new_block();
        let join_bb = self.new_block();
        let rhs_bb = self.new_block();
        match op {
            HirBinaryOp::And => {
                self.lower_condition(lhs, rhs_bb, false_bb)?;
                self.current = rhs_bb;
                self.lower_condition(rhs, true_bb, false_bb)?;
            }
            HirBinaryOp::Or => {
                self.lower_condition(lhs, true_bb, rhs_bb)?;
                self.current = rhs_bb;
                self.lower_condition(rhs, true_bb, false_bb)?;
            }
            _ => {
                return Err(CompileError::new(
                    "internal error: expected short-circuit operator",
                ));
            }
        }

        self.current = true_bb;
        self.push_statement(Statement::Assign {
            place: Place::Local(result),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(1))),
        })?;
        self.goto_if_open(join_bb)?;

        self.current = false_bb;
        self.push_statement(Statement::Assign {
            place: Place::Local(result),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(0))),
        })?;
        self.goto_if_open(join_bb)?;

        self.current = join_bb;
        Ok(self.copy_local(result, ValueType::Scalar(ScalarType::I32)))
    }

    fn lower_condition(
        &mut self,
        expr: &HirExpr,
        true_target: BasicBlockId,
        false_target: BasicBlockId,
    ) -> Result<(), CompileError> {
        match &expr.kind {
            HirExprKind::Binary {
                op: HirBinaryOp::And,
                lhs,
                rhs,
            } => {
                let rhs_bb = self.new_block();
                self.lower_condition(lhs, rhs_bb, false_target)?;
                self.current = rhs_bb;
                self.lower_condition(rhs, true_target, false_target)
            }
            HirExprKind::Binary {
                op: HirBinaryOp::Or,
                lhs,
                rhs,
            } => {
                let rhs_bb = self.new_block();
                self.lower_condition(lhs, true_target, rhs_bb)?;
                self.current = rhs_bb;
                self.lower_condition(rhs, true_target, false_target)
            }
            _ => {
                let value = self.lower_expr(expr)?;
                let discr = self.truth_operand(value)?;
                self.set_terminator(Terminator::SwitchBool {
                    discr,
                    false_target,
                    true_target,
                })
            }
        }
    }

    fn truth_operand(&mut self, value: TypedOperand) -> Result<Operand, CompileError> {
        let scalar = value
            .ty
            .scalar()
            .ok_or_else(|| CompileError::new("condition must be scalar"))?;
        let local = self.new_temp(MirType::I32);
        self.push_statement(Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Ne,
                lhs: value.operand,
                rhs: Operand::Const(ConstValue::zero(scalar)),
                ty: scalar,
            },
        })?;
        Ok(Operand::Copy(Box::new(Place::Local(local))))
    }

    fn lower_place(&mut self, place: &HirPlace) -> Result<Place, CompileError> {
        let symbol = self.symbol(place.base)?.clone();
        let mut out = self.base_place(&symbol, !place.indices.is_empty())?;
        let strides = index_strides(&symbol, place.indices.len());
        for (index, stride) in place.indices.iter().zip(strides.iter().copied()) {
            let value = self.lower_expr(index)?.operand;
            out = Place::Index {
                base: Box::new(out),
                index: value,
                stride,
                element: place_element(&symbol)?,
            };
        }
        Ok(out)
    }

    fn base_place(&mut self, symbol: &Symbol, indexed: bool) -> Result<Place, CompileError> {
        match symbol.kind {
            SymbolKind::GlobalObject => Ok(Place::Global(symbol.id)),
            SymbolKind::ConstScalar | SymbolKind::LocalObject | SymbolKind::Param => {
                let local = self.ensure_symbol_local(
                    symbol.id,
                    symbol_local_kind(symbol.kind).unwrap_or(LocalKind::Source),
                )?;
                if indexed && matches!(symbol.ty, HirType::Pointer { .. }) {
                    Ok(Place::Deref(local))
                } else {
                    Ok(Place::Local(local))
                }
            }
            SymbolKind::Function | SymbolKind::RuntimeFunction => {
                Err(CompileError::new("function symbol is not a MIR place"))
            }
        }
    }

    fn ensure_symbol_local(
        &mut self,
        symbol_id: SymbolId,
        fallback_kind: LocalKind,
    ) -> Result<LocalId, CompileError> {
        if let Some(local) = self.local_for_symbol.get(&symbol_id.raw()).copied() {
            return Ok(local);
        }
        let symbol = self.symbol(symbol_id)?.clone();
        let local = self.locals.push(LocalDecl {
            name: Some(symbol.name.clone()),
            ty: MirType::from_hir(symbol.ty),
            object: object_type(&symbol),
            kind: symbol_local_kind(symbol.kind).unwrap_or(fallback_kind),
        });
        self.local_for_symbol.insert(symbol_id.raw(), local);
        Ok(local)
    }

    fn new_temp(&mut self, ty: MirType) -> LocalId {
        self.locals.push(LocalDecl {
            name: None,
            ty,
            object: None,
            kind: LocalKind::Temp,
        })
    }

    fn copy_local(&self, local: LocalId, ty: ValueType) -> TypedOperand {
        TypedOperand {
            operand: Operand::Copy(Box::new(Place::Local(local))),
            ty,
        }
    }

    fn new_block(&mut self) -> BasicBlockId {
        self.blocks.push(BasicBlock {
            statements: Vec::new(),
            terminator: Terminator::Unreachable,
        })
    }

    fn current_is_terminated(&self) -> bool {
        self.blocks
            .get(self.current)
            .is_some_and(|block| !matches!(block.terminator, Terminator::Unreachable))
    }

    fn ensure_open_block(&mut self) {
        if self.current_is_terminated() {
            self.current = self.new_block();
        }
    }

    fn push_statement(&mut self, statement: Statement) -> Result<(), CompileError> {
        self.ensure_open_block();
        let block = self
            .blocks
            .get_mut(self.current)
            .ok_or_else(|| CompileError::new("internal error: invalid MIR block"))?;
        block.statements.push(statement);
        Ok(())
    }

    fn set_terminator(&mut self, terminator: Terminator) -> Result<(), CompileError> {
        let block = self
            .blocks
            .get_mut(self.current)
            .ok_or_else(|| CompileError::new("internal error: invalid MIR block"))?;
        block.terminator = terminator;
        Ok(())
    }

    fn goto_if_open(&mut self, target: BasicBlockId) -> Result<(), CompileError> {
        if !self.current_is_terminated() {
            self.set_terminator(Terminator::Goto(target))?;
        }
        Ok(())
    }

    fn symbol(&self, id: SymbolId) -> Result<&Symbol, CompileError> {
        self.hir
            .symbols
            .get(id)
            .ok_or_else(|| CompileError::new("internal error: invalid symbol id"))
    }
}

fn object_type(symbol: &Symbol) -> Option<MirObjectType> {
    symbol.array.as_ref().map(|array| MirObjectType {
        element: array.element,
        dims: array.dims.clone(),
    })
}

fn symbol_local_kind(kind: SymbolKind) -> Option<LocalKind> {
    match kind {
        SymbolKind::Param => Some(LocalKind::Param),
        SymbolKind::ConstScalar | SymbolKind::LocalObject => Some(LocalKind::Source),
        SymbolKind::GlobalObject | SymbolKind::Function | SymbolKind::RuntimeFunction => None,
    }
}

fn place_element(symbol: &Symbol) -> Result<ScalarType, CompileError> {
    if let HirType::Pointer { pointee } = symbol.ty {
        return Ok(pointee);
    }
    if let Some(array) = &symbol.array {
        return Ok(array.element);
    }
    symbol
        .ty
        .scalar()
        .ok_or_else(|| CompileError::new("place does not have scalar elements"))
}

fn index_strides(symbol: &Symbol, count: usize) -> Vec<usize> {
    match symbol.ty {
        HirType::Pointer { .. } => {
            let dims = symbol
                .array
                .as_ref()
                .map(|array| array.dims.as_slice())
                .unwrap_or(&[]);
            (0..count)
                .map(|index| {
                    if index == 0 {
                        product_or_one(dims)
                    } else {
                        product_or_one(dims.get(index..).unwrap_or(&[]))
                    }
                })
                .collect()
        }
        _ => {
            let dims = symbol
                .array
                .as_ref()
                .map(|array| array.dims.as_slice())
                .unwrap_or(&[]);
            (0..count)
                .map(|index| product_or_one(dims.get(index + 1..).unwrap_or(&[])))
                .collect()
        }
    }
}

fn binary_operand_ty(
    op: HirBinaryOp,
    lhs: ValueType,
    rhs: ValueType,
) -> Result<ScalarType, CompileError> {
    if op == HirBinaryOp::Rem {
        return Ok(ScalarType::I32);
    }
    let lhs = lhs
        .scalar()
        .ok_or_else(|| CompileError::new("binary MIR operand must be scalar"))?;
    let rhs = rhs
        .scalar()
        .ok_or_else(|| CompileError::new("binary MIR operand must be scalar"))?;
    if lhs == ScalarType::F32 || rhs == ScalarType::F32 {
        Ok(ScalarType::F32)
    } else {
        Ok(ScalarType::I32)
    }
}

fn map_unary_op(op: HirUnaryOp) -> MirUnaryOp {
    match op {
        HirUnaryOp::Pos => MirUnaryOp::Pos,
        HirUnaryOp::Neg => MirUnaryOp::Neg,
        HirUnaryOp::Not => MirUnaryOp::Not,
    }
}

fn map_binary_op(op: HirBinaryOp) -> MirBinaryOp {
    match op {
        HirBinaryOp::Or => MirBinaryOp::Or,
        HirBinaryOp::And => MirBinaryOp::And,
        HirBinaryOp::Eq => MirBinaryOp::Eq,
        HirBinaryOp::Ne => MirBinaryOp::Ne,
        HirBinaryOp::Lt => MirBinaryOp::Lt,
        HirBinaryOp::Le => MirBinaryOp::Le,
        HirBinaryOp::Gt => MirBinaryOp::Gt,
        HirBinaryOp::Ge => MirBinaryOp::Ge,
        HirBinaryOp::Add => MirBinaryOp::Add,
        HirBinaryOp::Sub => MirBinaryOp::Sub,
        HirBinaryOp::Mul => MirBinaryOp::Mul,
        HirBinaryOp::Div => MirBinaryOp::Div,
        HirBinaryOp::Rem => MirBinaryOp::Rem,
    }
}
