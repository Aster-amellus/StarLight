use std::collections::{BTreeMap, BTreeSet};

use crate::error::CompileError;
use crate::mir::core::cfg::terminator_successors;
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::framework::{ChangeSet, PassInfo};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, MirFunction, MirProgram, Operand, Place, Rvalue,
    Statement, Terminator,
};

pub struct InlineSmall;
pub struct InlineSelfRecursiveOnce;

const MAX_INLINE_BLOCKS: usize = 64;
const MAX_INLINE_STATEMENTS: usize = 640;
const MAX_INLINE_ROUNDS: usize = 8;
const MAX_CALLER_BLOCKS_AFTER_INLINE: usize = 128;
const MAX_CALLER_STATEMENTS_AFTER_INLINE: usize = 1600;
const LARGE_CALLER_STATEMENTS: usize = 512;
const MAX_LOOP_CALLEE_STATEMENTS_IN_LARGE_CALLER: usize = 160;
const MAX_TINY_LEAF_STATEMENTS: usize = 6;
const MAX_TINY_LEAF_CALLER_BLOCKS_AFTER_INLINE: usize = 256;
const MAX_TINY_LEAF_CALLER_STATEMENTS_AFTER_INLINE: usize = 4096;
const MAX_SELF_RECURSIVE_INLINE_BLOCKS: usize = 16;
const MAX_SELF_RECURSIVE_INLINE_STATEMENTS: usize = 96;
const MAX_SELF_RECURSIVE_INLINE_SITES_IN_SEED: usize = 2;
const MAX_SELF_RECURSIVE_INLINE_SITES_PER_ROUND: usize = 4;
const MAX_SELF_RECURSIVE_INLINE_ROUNDS: usize = 2;
const MAX_SELF_RECURSIVE_BLOCKS_AFTER_INLINE: usize = 96;
const MAX_SELF_RECURSIVE_STATEMENTS_AFTER_INLINE: usize = 768;

#[derive(Clone)]
struct InlineSite {
    block: BasicBlockId,
    args: Vec<Operand>,
    destination: Option<Place>,
    target: BasicBlockId,
}

impl MirPass for InlineSmall {
    fn info(&self) -> PassInfo {
        PassInfo::new("small-function-inlining")
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let inlined_calls = inline_small_program(program)?;
        ctx.stats
            .inc(self.info().name, "inlined_calls", inlined_calls);
        Ok(ChangeSet::cfg()
            .union(ChangeSet::locals())
            .preserved_if(inlined_calls != 0))
    }
}

impl MirPass for InlineSelfRecursiveOnce {
    fn info(&self) -> PassInfo {
        PassInfo::new("self-recursive-inlining")
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let mut changed_functions = 0usize;
        let mut inlined_calls = 0usize;
        for function in &mut program.functions {
            let function_inlined = inline_self_recursive_bounded(function)?;
            if function_inlined != 0 {
                changed_functions += 1;
                inlined_calls += function_inlined;
            }
        }
        ctx.stats
            .inc(self.info().name, "changed_functions", changed_functions);
        ctx.stats
            .inc(self.info().name, "inlined_calls", inlined_calls);
        Ok(ChangeSet::cfg()
            .union(ChangeSet::locals())
            .preserved_if(inlined_calls != 0))
    }
}

fn inline_small_program(program: &mut MirProgram) -> Result<usize, CompileError> {
    let mut total_inlined = 0usize;
    for _ in 0..MAX_INLINE_ROUNDS {
        let call_graph = collect_call_graph(program);
        let candidates = program
            .functions
            .iter()
            .filter(|function| is_inline_candidate(function, &call_graph))
            .map(|function| (function.symbol.raw(), function.clone()))
            .collect::<BTreeMap<_, _>>();

        if candidates.is_empty() {
            break;
        }

        let mut round_inlined = 0usize;
        for function in &mut program.functions {
            round_inlined += inline_function(function, &candidates)?;
        }
        if round_inlined == 0 {
            break;
        }
        total_inlined += round_inlined;
    }
    Ok(total_inlined)
}

fn inline_function(
    function: &mut MirFunction,
    candidates: &BTreeMap<u32, MirFunction>,
) -> Result<usize, CompileError> {
    let mut inlined = 0usize;
    let block_ids = function.blocks.ids().collect::<Vec<_>>();
    for block_id in block_ids {
        let terminator = function
            .blocks
            .get(block_id)
            .map(|block| block.terminator.clone());
        let Some(Terminator::Call {
            callee,
            args,
            destination,
            target,
        }) = terminator
        else {
            continue;
        };
        if callee == function.symbol {
            continue;
        }
        let Some(callee_function) = candidates.get(&callee.raw()) else {
            continue;
        };
        if !inline_call_is_profitable(function, callee_function) {
            continue;
        }
        inline_call(
            function,
            block_id,
            callee_function,
            &args,
            destination.as_ref(),
            target,
        )?;
        inlined += 1;
    }
    Ok(inlined)
}

fn inline_self_recursive_bounded(function: &mut MirFunction) -> Result<usize, CompileError> {
    let seed_sites = self_recursive_inline_sites(function);
    if !self_recursive_seed_is_profitable(function, &seed_sites) {
        return Ok(0);
    }

    // Reuse the original frame as the seed. Inlining the already-expanded
    // function would square the body size instead of deepening one level.
    let seed = function.clone();
    let seed_statements = function_statement_count(&seed);
    let mut inlined = 0usize;
    for _ in 0..MAX_SELF_RECURSIVE_INLINE_ROUNDS {
        let sites = self_recursive_inline_sites(function);
        if sites.is_empty() {
            break;
        }
        let sites = sites
            .into_iter()
            .take(MAX_SELF_RECURSIVE_INLINE_SITES_PER_ROUND)
            .collect::<Vec<_>>();
        if !self_recursive_round_is_profitable(function, &seed, seed_statements, sites.len()) {
            break;
        }
        for site in sites {
            inline_call(
                function,
                site.block,
                &seed,
                &site.args,
                site.destination.as_ref(),
                site.target,
            )?;
            inlined += 1;
        }
    }
    Ok(inlined)
}

fn self_recursive_inline_sites(function: &MirFunction) -> Vec<InlineSite> {
    function
        .blocks
        .iter()
        .filter_map(|(block_id, block)| {
            let Terminator::Call {
                callee,
                args,
                destination,
                target,
            } = &block.terminator
            else {
                return None;
            };
            (*callee == function.symbol).then(|| InlineSite {
                block: block_id,
                args: args.clone(),
                destination: destination.clone(),
                target: *target,
            })
        })
        .collect()
}

fn self_recursive_seed_is_profitable(function: &MirFunction, sites: &[InlineSite]) -> bool {
    if sites.is_empty() || sites.len() > MAX_SELF_RECURSIVE_INLINE_SITES_IN_SEED {
        return false;
    }
    if function.blocks.len() > MAX_SELF_RECURSIVE_INLINE_BLOCKS {
        return false;
    }
    if function
        .locals
        .iter()
        .any(|(_, local)| local.object.is_some())
    {
        return false;
    }
    if function_has_memory_write(function) || function_calls_non_self(function) {
        return false;
    }

    let statements = function_statement_count(function);
    if statements > MAX_SELF_RECURSIVE_INLINE_STATEMENTS {
        return false;
    }
    self_recursive_round_is_profitable(function, function, statements, sites.len())
}

fn self_recursive_round_is_profitable(
    function: &MirFunction,
    seed: &MirFunction,
    seed_statements: usize,
    site_count: usize,
) -> bool {
    if site_count == 0 || site_count > MAX_SELF_RECURSIVE_INLINE_SITES_PER_ROUND {
        return false;
    }
    let added_blocks = seed.blocks.len().saturating_mul(site_count);
    let added_statements = seed_statements.saturating_mul(site_count);
    function.blocks.len() + added_blocks <= MAX_SELF_RECURSIVE_BLOCKS_AFTER_INLINE
        && function_statement_count(function) + added_statements
            <= MAX_SELF_RECURSIVE_STATEMENTS_AFTER_INLINE
}

fn inline_call_is_profitable(caller: &MirFunction, callee: &MirFunction) -> bool {
    let caller_statements = function_statement_count(caller);
    let callee_statements = function_statement_count(callee);
    if is_tiny_leaf_candidate(callee, callee_statements) {
        return caller.blocks.len() + callee.blocks.len()
            <= MAX_TINY_LEAF_CALLER_BLOCKS_AFTER_INLINE
            && caller_statements + callee_statements
                <= MAX_TINY_LEAF_CALLER_STATEMENTS_AFTER_INLINE;
    }
    if caller.blocks.len() + callee.blocks.len() > MAX_CALLER_BLOCKS_AFTER_INLINE {
        return false;
    }
    if caller_statements + callee_statements > MAX_CALLER_STATEMENTS_AFTER_INLINE {
        return false;
    }
    if caller_statements > LARGE_CALLER_STATEMENTS
        && function_has_backedge(callee)
        && callee_statements > MAX_LOOP_CALLEE_STATEMENTS_IN_LARGE_CALLER
    {
        return false;
    }
    true
}

fn function_has_memory_write(function: &MirFunction) -> bool {
    function.blocks.iter().any(|(_, block)| {
        block.statements.iter().any(|statement| match statement {
            Statement::Assign { place, .. } => !matches!(place, Place::Local(_)),
            Statement::Store { .. } | Statement::ZeroInit { .. } => true,
        })
    })
}

fn function_calls_non_self(function: &MirFunction) -> bool {
    function.blocks.iter().any(|(_, block)| {
        matches!(
            block.terminator,
            Terminator::Call { callee, .. } if callee != function.symbol
        )
    })
}

fn is_tiny_leaf_candidate(function: &MirFunction, statement_count: usize) -> bool {
    if function.blocks.len() != 1 || statement_count > MAX_TINY_LEAF_STATEMENTS {
        return false;
    }
    if function
        .locals
        .iter()
        .any(|(_, local)| local.object.is_some())
    {
        return false;
    }
    let Some(block) = function.blocks.get(function.entry) else {
        return false;
    };
    if !terminator_is_tiny_leaf_return(&block.terminator) {
        return false;
    }
    block.statements.iter().all(statement_is_tiny_leaf_scalar)
}

fn terminator_is_tiny_leaf_return(terminator: &Terminator) -> bool {
    match terminator {
        Terminator::Return(None) | Terminator::Return(Some(Operand::Const(_))) => true,
        Terminator::Return(Some(Operand::Copy(place) | Operand::Move(place))) => {
            matches!(place.as_ref(), Place::Local(_))
        }
        Terminator::Goto(_)
        | Terminator::SwitchBool { .. }
        | Terminator::SwitchInt { .. }
        | Terminator::Call { .. }
        | Terminator::Unreachable => false,
    }
}

fn statement_is_tiny_leaf_scalar(statement: &Statement) -> bool {
    match statement {
        Statement::Assign { place, rvalue } => {
            matches!(place, Place::Local(_)) && rvalue_is_tiny_leaf_scalar(rvalue)
        }
        Statement::Store { .. } | Statement::ZeroInit { .. } => false,
    }
}

fn rvalue_is_tiny_leaf_scalar(rvalue: &Rvalue) -> bool {
    match rvalue {
        Rvalue::Use(operand) => operand_is_tiny_leaf_scalar(operand),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => operand_is_tiny_leaf_scalar(arg),
        Rvalue::Binary { lhs, rhs, .. } => {
            operand_is_tiny_leaf_scalar(lhs) && operand_is_tiny_leaf_scalar(rhs)
        }
        Rvalue::AddressOf(_) | Rvalue::Load(_) => false,
    }
}

fn operand_is_tiny_leaf_scalar(operand: &Operand) -> bool {
    match operand {
        Operand::Const(_) => true,
        Operand::Copy(place) | Operand::Move(place) => matches!(place.as_ref(), Place::Local(_)),
    }
}

fn inline_call(
    caller: &mut MirFunction,
    call_block: BasicBlockId,
    callee: &MirFunction,
    args: &[Operand],
    destination: Option<&Place>,
    continuation: BasicBlockId,
) -> Result<(), CompileError> {
    let mut local_map = BTreeMap::<u32, LocalId>::new();
    for (local_id, local) in callee.locals.iter() {
        let mapped = caller.locals.push(clone_inline_local(local));
        local_map.insert(local_id.raw(), mapped);
    }

    let mut block_map = BTreeMap::<u32, BasicBlockId>::new();
    for block_id in callee.blocks.ids() {
        let mapped = caller.blocks.push(BasicBlock {
            statements: Vec::new(),
            terminator: Terminator::Unreachable,
        });
        block_map.insert(block_id.raw(), mapped);
    }

    for (block_id, block) in callee.blocks.iter() {
        let mapped_id = mapped_block(&block_map, block_id)?;
        let mapped = if let Some(return_block) =
            map_return_block(block, &local_map, destination, continuation)?
        {
            return_block
        } else {
            BasicBlock {
                statements: block
                    .statements
                    .iter()
                    .map(|statement| map_statement(statement, &local_map))
                    .collect::<Result<Vec<_>, _>>()?,
                terminator: map_inline_terminator(&block.terminator, &local_map, &block_map)?,
            }
        };
        let Some(mapped_block) = caller.blocks.get_mut(mapped_id) else {
            return Err(CompileError::new(
                "internal error: missing inlined MIR block",
            ));
        };
        *mapped_block = mapped;
    }

    let entry = mapped_block(&block_map, callee.entry)?;
    let param_locals = callee
        .locals
        .iter()
        .filter(|(_, local)| local.kind == crate::mir::LocalKind::Param)
        .map(|(local_id, _)| mapped_local(&local_map, local_id))
        .collect::<Result<Vec<_>, _>>()?;
    if param_locals.len() != args.len() {
        return Err(CompileError::new(
            "internal error: inline argument count does not match callee params",
        ));
    }

    let Some(block) = caller.blocks.get_mut(call_block) else {
        return Err(CompileError::new(
            "internal error: missing call block during inline",
        ));
    };
    for (param, arg) in param_locals.into_iter().zip(args.iter()) {
        block.statements.push(Statement::Assign {
            place: Place::Local(param),
            rvalue: Rvalue::Use(arg.clone()),
        });
    }
    block.terminator = Terminator::Goto(entry);
    Ok(())
}

fn collect_call_graph(program: &MirProgram) -> BTreeMap<u32, Vec<u32>> {
    program
        .functions
        .iter()
        .map(|function| {
            let mut callees = Vec::new();
            for (_, block) in function.blocks.iter() {
                if let Terminator::Call { callee, .. } = block.terminator {
                    let callee = callee.raw();
                    if !callees.contains(&callee) {
                        callees.push(callee);
                    }
                }
            }
            (function.symbol.raw(), callees)
        })
        .collect()
}

fn is_inline_candidate(function: &MirFunction, call_graph: &BTreeMap<u32, Vec<u32>>) -> bool {
    if function.blocks.len() > MAX_INLINE_BLOCKS {
        return false;
    }
    if function_is_recursive(function.symbol.raw(), call_graph) {
        return false;
    }
    let mut statement_count = 0usize;
    for (_, block) in function.blocks.iter() {
        statement_count += block.statements.len();
        if statement_count > MAX_INLINE_STATEMENTS {
            return false;
        }
    }
    true
}

fn function_statement_count(function: &MirFunction) -> usize {
    function
        .blocks
        .iter()
        .map(|(_, block)| block.statements.len())
        .sum()
}

fn function_has_backedge(function: &MirFunction) -> bool {
    function.blocks.iter().any(|(block_id, block)| {
        terminator_successors(&block.terminator)
            .into_iter()
            .any(|successor| successor.raw() <= block_id.raw())
    })
}

fn function_is_recursive(symbol: u32, call_graph: &BTreeMap<u32, Vec<u32>>) -> bool {
    let mut stack = call_graph.get(&symbol).cloned().unwrap_or_default();
    let mut seen = BTreeSet::new();
    while let Some(callee) = stack.pop() {
        if callee == symbol {
            return true;
        }
        if !seen.insert(callee) {
            continue;
        }
        if let Some(next) = call_graph.get(&callee) {
            stack.extend(next.iter().copied());
        }
    }
    false
}

fn clone_inline_local(local: &LocalDecl) -> LocalDecl {
    LocalDecl {
        name: local.name.clone(),
        ty: local.ty,
        object: local.object.clone(),
        kind: match local.kind {
            crate::mir::LocalKind::Param | crate::mir::LocalKind::ReturnSlot => {
                crate::mir::LocalKind::Temp
            }
            other => other,
        },
    }
}

fn map_statement(
    statement: &Statement,
    local_map: &BTreeMap<u32, LocalId>,
) -> Result<Statement, CompileError> {
    match statement {
        Statement::Assign { place, rvalue } => Ok(Statement::Assign {
            place: map_place(place, local_map)?,
            rvalue: map_rvalue(rvalue, local_map)?,
        }),
        Statement::Store { address, value, ty } => Ok(Statement::Store {
            address: map_operand(address, local_map)?,
            value: map_operand(value, local_map)?,
            ty: *ty,
        }),
        Statement::ZeroInit {
            place,
            elements,
            element,
        } => Ok(Statement::ZeroInit {
            place: map_place(place, local_map)?,
            elements: *elements,
            element: *element,
        }),
    }
}

fn map_inline_terminator(
    terminator: &Terminator,
    local_map: &BTreeMap<u32, LocalId>,
    block_map: &BTreeMap<u32, BasicBlockId>,
) -> Result<Terminator, CompileError> {
    match terminator {
        Terminator::Goto(target) => Ok(Terminator::Goto(mapped_block(block_map, *target)?)),
        Terminator::SwitchBool {
            discr,
            false_target,
            true_target,
        } => Ok(Terminator::SwitchBool {
            discr: map_operand(discr, local_map)?,
            false_target: mapped_block(block_map, *false_target)?,
            true_target: mapped_block(block_map, *true_target)?,
        }),
        Terminator::SwitchInt {
            discr,
            cases,
            default_target,
        } => Ok(Terminator::SwitchInt {
            discr: map_operand(discr, local_map)?,
            cases: cases
                .iter()
                .map(|case| {
                    Ok(crate::mir::SwitchIntCase {
                        value: case.value,
                        target: mapped_block(block_map, case.target)?,
                    })
                })
                .collect::<Result<Vec<_>, CompileError>>()?,
            default_target: mapped_block(block_map, *default_target)?,
        }),
        Terminator::Call {
            callee,
            args,
            destination,
            target,
        } => Ok(Terminator::Call {
            callee: *callee,
            args: args
                .iter()
                .map(|arg| map_operand(arg, local_map))
                .collect::<Result<Vec<_>, _>>()?,
            destination: destination
                .as_ref()
                .map(|place| map_place(place, local_map))
                .transpose()?,
            target: mapped_block(block_map, *target)?,
        }),
        Terminator::Return(_) => Err(CompileError::new(
            "internal error: inline return must be handled by block rewrite",
        )),
        Terminator::Unreachable => Ok(Terminator::Unreachable),
    }
}

fn map_return_block(
    block: &BasicBlock,
    local_map: &BTreeMap<u32, LocalId>,
    destination: Option<&Place>,
    continuation: BasicBlockId,
) -> Result<Option<BasicBlock>, CompileError> {
    let Terminator::Return(value) = &block.terminator else {
        return Ok(None);
    };
    let mut mapped = BasicBlock {
        statements: block
            .statements
            .iter()
            .map(|statement| map_statement(statement, local_map))
            .collect::<Result<Vec<_>, _>>()?,
        terminator: Terminator::Goto(continuation),
    };
    if let (Some(destination), Some(value)) = (destination, value) {
        mapped.statements.push(Statement::Assign {
            place: destination.clone(),
            rvalue: Rvalue::Use(map_operand(value, local_map)?),
        });
    }
    Ok(Some(mapped))
}

fn map_rvalue(rvalue: &Rvalue, local_map: &BTreeMap<u32, LocalId>) -> Result<Rvalue, CompileError> {
    match rvalue {
        Rvalue::Use(operand) => Ok(Rvalue::Use(map_operand(operand, local_map)?)),
        Rvalue::Unary { op, arg, ty } => Ok(Rvalue::Unary {
            op: *op,
            arg: map_operand(arg, local_map)?,
            ty: *ty,
        }),
        Rvalue::Binary { op, lhs, rhs, ty } => Ok(Rvalue::Binary {
            op: *op,
            lhs: map_operand(lhs, local_map)?,
            rhs: map_operand(rhs, local_map)?,
            ty: *ty,
        }),
        Rvalue::Cast { arg, from, to } => Ok(Rvalue::Cast {
            arg: map_operand(arg, local_map)?,
            from: *from,
            to: *to,
        }),
        Rvalue::AddressOf(place) => Ok(Rvalue::AddressOf(map_place(place, local_map)?)),
        Rvalue::Load(place) => Ok(Rvalue::Load(map_place(place, local_map)?)),
    }
}

fn map_operand(
    operand: &Operand,
    local_map: &BTreeMap<u32, LocalId>,
) -> Result<Operand, CompileError> {
    match operand {
        Operand::Const(value) => Ok(Operand::Const(*value)),
        Operand::Copy(place) => Ok(Operand::Copy(Box::new(map_place(place, local_map)?))),
        Operand::Move(place) => Ok(Operand::Move(Box::new(map_place(place, local_map)?))),
    }
}

fn map_place(place: &Place, local_map: &BTreeMap<u32, LocalId>) -> Result<Place, CompileError> {
    match place {
        Place::Local(local) => Ok(Place::Local(mapped_local(local_map, *local)?)),
        Place::Global(symbol) => Ok(Place::Global(*symbol)),
        Place::Deref(local) => Ok(Place::Deref(mapped_local(local_map, *local)?)),
        Place::Index {
            base,
            index,
            stride,
            element,
        } => Ok(Place::Index {
            base: Box::new(map_place(base, local_map)?),
            index: map_operand(index, local_map)?,
            stride: *stride,
            element: *element,
        }),
    }
}

fn mapped_local(
    local_map: &BTreeMap<u32, LocalId>,
    local: LocalId,
) -> Result<LocalId, CompileError> {
    local_map
        .get(&local.raw())
        .copied()
        .ok_or_else(|| CompileError::new("internal error: missing inline local map entry"))
}

fn mapped_block(
    block_map: &BTreeMap<u32, BasicBlockId>,
    block: BasicBlockId,
) -> Result<BasicBlockId, CompileError> {
    block_map
        .get(&block.raw())
        .copied()
        .ok_or_else(|| CompileError::new("internal error: missing inline block map entry"))
}
