use std::collections::BTreeMap;

use crate::hir::ScalarType;
use crate::mir::analysis::LoopInfo;
use crate::mir::analysis::affine::AffineExpr;
use crate::mir::analysis::alias::{AliasFacts, MemoryBase};
use crate::mir::analysis::scev::ScevAnalysis;
use crate::mir::{BasicBlockId, MirFunction, Operand, Place, Rvalue, Statement, Terminator};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccessKind {
    Read,
    Write,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopAccess {
    pub kind: AccessKind,
    pub loop_header: BasicBlockId,
    pub block: BasicBlockId,
    pub base: Place,
    pub memory_base: MemoryBase,
    pub offset: Option<AffineExpr>,
    pub element_size: i64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LoopAccessAnalysis {
    accesses: BTreeMap<BasicBlockId, Vec<LoopAccess>>,
}

impl LoopAccessAnalysis {
    pub fn new(
        function: &MirFunction,
        loops: &LoopInfo,
        scev: &ScevAnalysis,
        alias: &AliasFacts,
    ) -> Self {
        let mut accesses = BTreeMap::<BasicBlockId, Vec<LoopAccess>>::new();
        for natural_loop in &loops.loops {
            for block_id in &natural_loop.blocks {
                let Some(block) = function.blocks.get(*block_id) else {
                    continue;
                };
                for statement in &block.statements {
                    collect_statement_accesses(
                        natural_loop.header,
                        *block_id,
                        statement,
                        scev,
                        alias,
                        &mut accesses,
                    );
                }
                collect_terminator_accesses(
                    natural_loop.header,
                    *block_id,
                    &block.terminator,
                    scev,
                    alias,
                    &mut accesses,
                );
            }
        }
        Self { accesses }
    }

    pub fn accesses(&self, loop_header: BasicBlockId) -> &[LoopAccess] {
        self.accesses.get(&loop_header).map_or(&[], Vec::as_slice)
    }
}

fn collect_statement_accesses(
    loop_header: BasicBlockId,
    block: BasicBlockId,
    statement: &Statement,
    scev: &ScevAnalysis,
    alias: &AliasFacts,
    out: &mut BTreeMap<BasicBlockId, Vec<LoopAccess>>,
) {
    match statement {
        Statement::Assign { place, rvalue } => {
            collect_place_access(
                loop_header,
                block,
                place,
                AccessKind::Write,
                scev,
                alias,
                out,
            );
            collect_rvalue_accesses(loop_header, block, rvalue, scev, alias, out);
        }
        Statement::Store { address, value, .. } => {
            collect_operand_accesses(loop_header, block, address, scev, alias, out);
            collect_operand_accesses(loop_header, block, value, scev, alias, out);
        }
        Statement::ZeroInit { place, .. } => {
            collect_place_access(
                loop_header,
                block,
                place,
                AccessKind::Write,
                scev,
                alias,
                out,
            );
        }
    }
}

fn collect_terminator_accesses(
    loop_header: BasicBlockId,
    block: BasicBlockId,
    terminator: &Terminator,
    scev: &ScevAnalysis,
    alias: &AliasFacts,
    out: &mut BTreeMap<BasicBlockId, Vec<LoopAccess>>,
) {
    match terminator {
        Terminator::SwitchBool { discr, .. } | Terminator::SwitchInt { discr, .. } => {
            collect_operand_accesses(loop_header, block, discr, scev, alias, out);
        }
        Terminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                collect_operand_accesses(loop_header, block, arg, scev, alias, out);
            }
            if let Some(destination) = destination {
                collect_place_access(
                    loop_header,
                    block,
                    destination,
                    AccessKind::Write,
                    scev,
                    alias,
                    out,
                );
            }
        }
        Terminator::Return(Some(value)) => {
            collect_operand_accesses(loop_header, block, value, scev, alias, out);
        }
        Terminator::Goto(_) | Terminator::Return(None) | Terminator::Unreachable => {}
    }
}

fn collect_rvalue_accesses(
    loop_header: BasicBlockId,
    block: BasicBlockId,
    rvalue: &Rvalue,
    scev: &ScevAnalysis,
    alias: &AliasFacts,
    out: &mut BTreeMap<BasicBlockId, Vec<LoopAccess>>,
) {
    match rvalue {
        Rvalue::Use(operand)
        | Rvalue::Unary { arg: operand, .. }
        | Rvalue::Cast { arg: operand, .. } => {
            collect_operand_accesses(loop_header, block, operand, scev, alias, out);
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            collect_operand_accesses(loop_header, block, lhs, scev, alias, out);
            collect_operand_accesses(loop_header, block, rhs, scev, alias, out);
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) => {
            // Address-taking is not a load, but it exposes the indexed base to
            // later alias/dependence reasoning. Recording it as a read-like use
            // keeps downstream loop transforms conservative around escapes.
            collect_place_access(
                loop_header,
                block,
                place,
                AccessKind::Read,
                scev,
                alias,
                out,
            );
        }
    }
}

fn collect_operand_accesses(
    loop_header: BasicBlockId,
    block: BasicBlockId,
    operand: &Operand,
    scev: &ScevAnalysis,
    alias: &AliasFacts,
    out: &mut BTreeMap<BasicBlockId, Vec<LoopAccess>>,
) {
    if let Operand::Copy(place) | Operand::Move(place) = operand {
        collect_place_access(
            loop_header,
            block,
            place,
            AccessKind::Read,
            scev,
            alias,
            out,
        );
    }
}

fn collect_place_access(
    loop_header: BasicBlockId,
    block: BasicBlockId,
    place: &Place,
    kind: AccessKind,
    scev: &ScevAnalysis,
    alias: &AliasFacts,
    out: &mut BTreeMap<BasicBlockId, Vec<LoopAccess>>,
) {
    let Some((base, offset, element_size)) = indexed_place_parts(loop_header, place, scev) else {
        return;
    };
    let memory_base = alias.place_base(&base);
    out.entry(loop_header).or_default().push(LoopAccess {
        kind,
        loop_header,
        block,
        base,
        memory_base,
        offset,
        element_size,
    });
}

fn indexed_place_parts(
    loop_header: BasicBlockId,
    place: &Place,
    scev: &ScevAnalysis,
) -> Option<(Place, Option<AffineExpr>, i64)> {
    let Place::Index {
        base,
        index,
        stride,
        element,
    } = place
    else {
        return None;
    };

    let (base, base_offset) = indexed_place_parts(loop_header, base, scev)
        .map(|(base, offset, _)| (base, offset))
        .unwrap_or_else(|| (base.as_ref().clone(), Some(AffineExpr::zero())));
    let index_offset = i64::try_from(*stride).ok().and_then(|stride| {
        scev.affine_for_operand(loop_header, index)
            .map(|expr| expr.scale(stride))
    });

    Some((
        base,
        add_optional_affine(base_offset, index_offset),
        scalar_size(*element),
    ))
}

fn add_optional_affine(lhs: Option<AffineExpr>, rhs: Option<AffineExpr>) -> Option<AffineExpr> {
    match (lhs, rhs) {
        (Some(lhs), Some(rhs)) => Some(lhs.add(rhs)),
        (Some(_), None) | (None, Some(_)) | (None, None) => None,
    }
}

fn scalar_size(ty: ScalarType) -> i64 {
    match ty {
        ScalarType::I32 | ScalarType::F32 => 4,
    }
}
