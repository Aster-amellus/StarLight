use crate::hir::symbol::SymbolId;
use crate::mir::{
    BasicBlockId, LocalId, MirFunction, Operand, Place, Rvalue, Statement, Terminator,
};

/// Function-wide direct local definition and value-use counts.
///
/// Definitions are scalar local assignment/zero-init roots and direct call
/// destinations. Indexed writes define memory, not the local used to form
/// their address. Uses follow the same address/value contexts as MIR liveness.
pub struct LocalAccessCounts {
    definitions: Vec<Vec<LocalDefinitionSite>>,
    uses: Vec<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LocalDefinitionSite {
    Statement { block: BasicBlockId, index: usize },
    Call { block: BasicBlockId },
}

impl LocalAccessCounts {
    pub fn analyze(function: &MirFunction) -> Self {
        let mut counts = Self {
            definitions: vec![Vec::new(); function.locals.len()],
            uses: vec![0; function.locals.len()],
        };
        for (block_id, block) in function.blocks.iter() {
            for (index, statement) in block.statements.iter().enumerate() {
                if let Some(Place::Local(local)) = statement_def_place(statement) {
                    counts.push_definition(
                        *local,
                        LocalDefinitionSite::Statement {
                            block: block_id,
                            index,
                        },
                    );
                }
                visit_statement_use_locals(statement, &mut |local| {
                    increment_local_count(&mut counts.uses, local);
                });
            }
            if let Terminator::Call {
                destination: Some(Place::Local(local)),
                ..
            } = &block.terminator
            {
                counts.push_definition(*local, LocalDefinitionSite::Call { block: block_id });
            }
            visit_terminator_use_locals(&block.terminator, &mut |local| {
                increment_local_count(&mut counts.uses, local);
            });
        }
        counts
    }

    pub fn definition_count(&self, local: LocalId) -> usize {
        self.definitions
            .get(local.raw() as usize)
            .map(Vec::len)
            .unwrap_or(0)
    }

    pub(crate) fn definition_sites(&self, local: LocalId) -> &[LocalDefinitionSite] {
        self.definitions
            .get(local.raw() as usize)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    pub(crate) fn unique_definition_where(
        &self,
        local: LocalId,
        mut predicate: impl FnMut(LocalDefinitionSite) -> bool,
    ) -> Option<LocalDefinitionSite> {
        let mut matches = self
            .definition_sites(local)
            .iter()
            .copied()
            .filter(|site| predicate(*site));
        let definition = matches.next()?;
        matches.next().is_none().then_some(definition)
    }

    pub fn use_count(&self, local: LocalId) -> usize {
        self.uses.get(local.raw() as usize).copied().unwrap_or(0)
    }

    pub fn is_single_def_single_use(&self, local: LocalId) -> bool {
        self.definition_count(local) == 1 && self.use_count(local) == 1
    }

    pub fn is_single_def_unused(&self, local: LocalId) -> bool {
        self.definition_count(local) == 1 && self.use_count(local) == 0
    }

    fn push_definition(&mut self, local: LocalId, site: LocalDefinitionSite) {
        if let Some(sites) = self.definitions.get_mut(local.raw() as usize) {
            sites.push(site);
        }
    }
}

impl LocalDefinitionSite {
    pub(crate) const fn block(self) -> BasicBlockId {
        match self {
            Self::Statement { block, .. } | Self::Call { block } => block,
        }
    }
}

fn increment_local_count(counts: &mut [usize], local: LocalId) {
    if let Some(count) = counts.get_mut(local.raw() as usize) {
        *count = count.saturating_add(1);
    }
}

/// Rewrites direct scalar-global reads represented as `Copy` or `Move`
/// operands while preserving global object identity in addresses and writes.
///
/// The callback is only queried for a direct `Place::Global` value operand.
/// Global bases of indexed places, `AddressOf` roots, and assignment
/// destinations remain unchanged; their value-producing index operands are
/// still visited.
pub fn rewrite_direct_global_operand_reads_in_statement(
    statement: &mut Statement,
    replacement: &mut impl FnMut(SymbolId) -> Option<LocalId>,
) {
    visit_statement_operands_mut(statement, &mut |operand| {
        rewrite_direct_global_operand_read(operand, replacement);
    });
}

pub fn rewrite_direct_global_operand_reads_in_terminator(
    terminator: &mut Terminator,
    replacement: &mut impl FnMut(SymbolId) -> Option<LocalId>,
) {
    visit_terminator_operands_mut(terminator, &mut |operand| {
        rewrite_direct_global_operand_read(operand, replacement);
    });
}

fn rewrite_direct_global_operand_read(
    operand: &mut Operand,
    replacement: &mut impl FnMut(SymbolId) -> Option<LocalId>,
) {
    let (Operand::Copy(place) | Operand::Move(place)) = operand else {
        return;
    };
    match place.as_mut() {
        Place::Global(symbol) => {
            if let Some(local) = replacement(*symbol) {
                **place = Place::Local(local);
            }
        }
        Place::Local(_) | Place::Deref(_) | Place::Index { .. } => {}
    }
}

/// Counts direct scalar-global value reads in a statement.
///
/// Both operand-form reads and `Load(Place::Global)` count. Address formation
/// and write targets only contribute reads from their index operands.
pub fn count_direct_global_reads_in_statement(statement: &Statement, symbol: SymbolId) -> usize {
    match statement {
        Statement::Assign { place, rvalue } => {
            count_direct_global_reads_in_place_address(place, symbol)
                + count_direct_global_reads_in_rvalue(rvalue, symbol)
        }
        Statement::Store { address, value, .. } => {
            count_direct_global_reads_in_operand(address, symbol)
                + count_direct_global_reads_in_operand(value, symbol)
        }
        Statement::ZeroInit { place, .. } => {
            count_direct_global_reads_in_place_address(place, symbol)
        }
    }
}

fn count_direct_global_reads_in_rvalue(rvalue: &Rvalue, symbol: SymbolId) -> usize {
    match rvalue {
        Rvalue::Use(operand) => count_direct_global_reads_in_operand(operand, symbol),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            count_direct_global_reads_in_operand(arg, symbol)
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            count_direct_global_reads_in_operand(lhs, symbol)
                + count_direct_global_reads_in_operand(rhs, symbol)
        }
        Rvalue::AddressOf(place) => count_direct_global_reads_in_place_address(place, symbol),
        Rvalue::Load(place) => count_direct_global_reads_in_place_value(place, symbol),
    }
}

fn count_direct_global_reads_in_operand(operand: &Operand, symbol: SymbolId) -> usize {
    match operand {
        Operand::Const(_) => 0,
        Operand::Copy(place) | Operand::Move(place) => {
            count_direct_global_reads_in_place_value(place, symbol)
        }
    }
}

fn count_direct_global_reads_in_place_value(place: &Place, symbol: SymbolId) -> usize {
    match place {
        Place::Global(current) => usize::from(*current == symbol),
        Place::Index { base, index, .. } => {
            count_direct_global_reads_in_place_address(base, symbol)
                + count_direct_global_reads_in_operand(index, symbol)
        }
        Place::Local(_) | Place::Deref(_) => 0,
    }
}

fn count_direct_global_reads_in_place_address(place: &Place, symbol: SymbolId) -> usize {
    match place {
        Place::Index { base, index, .. } => {
            count_direct_global_reads_in_place_address(base, symbol)
                + count_direct_global_reads_in_operand(index, symbol)
        }
        Place::Local(_) | Place::Global(_) | Place::Deref(_) => 0,
    }
}

pub fn visit_place_operands_mut(place: &mut Place, f: &mut impl FnMut(&mut Operand)) {
    match place {
        Place::Index { base, index, .. } => {
            visit_place_operands_mut(base, f);
            f(index);
        }
        Place::Local(_) | Place::Global(_) | Place::Deref(_) => {}
    }
}

pub fn visit_operand_uses_mut(operand: &mut Operand, f: &mut impl FnMut(&mut Operand)) {
    f(operand);
    match operand {
        Operand::Copy(place) | Operand::Move(place) => visit_place_operands_mut(place, f),
        Operand::Const(_) => {}
    }
}

pub fn visit_rvalue_operands_mut(rvalue: &mut Rvalue, f: &mut impl FnMut(&mut Operand)) {
    match rvalue {
        Rvalue::Use(operand) => visit_operand_uses_mut(operand, f),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => visit_operand_uses_mut(arg, f),
        Rvalue::Binary { lhs, rhs, .. } => {
            visit_operand_uses_mut(lhs, f);
            visit_operand_uses_mut(rhs, f);
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) => visit_place_operands_mut(place, f),
    }
}

pub fn visit_statement_operands_mut(statement: &mut Statement, f: &mut impl FnMut(&mut Operand)) {
    match statement {
        Statement::Assign { place, rvalue } => {
            visit_place_operands_mut(place, f);
            visit_rvalue_operands_mut(rvalue, f);
        }
        Statement::Store { address, value, .. } => {
            visit_operand_uses_mut(address, f);
            visit_operand_uses_mut(value, f);
        }
        Statement::ZeroInit { place, .. } => visit_place_operands_mut(place, f),
    }
}

/// Describes how the current statement uses the visited place.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaceContext {
    /// The place contributes a value or forms part of an address expression.
    Value,
    /// The outermost place is the destination of an assignment or zero-init.
    WriteTarget,
}

/// Visits every place in a statement in source evaluation order.
///
/// A compound place is visited before its base and index. Only the outermost
/// assignment destination is a [`PlaceContext::WriteTarget`]; its address
/// components are value inputs.
pub fn visit_statement_places(statement: &Statement, f: &mut impl FnMut(&Place, PlaceContext)) {
    match statement {
        Statement::Assign { place, rvalue } => {
            visit_place_tree(place, PlaceContext::WriteTarget, f);
            visit_rvalue_places(rvalue, f);
        }
        Statement::Store { address, value, .. } => {
            visit_operand_places(address, f);
            visit_operand_places(value, f);
        }
        Statement::ZeroInit { place, .. } => {
            visit_place_tree(place, PlaceContext::WriteTarget, f);
        }
    }
}

fn visit_rvalue_places(rvalue: &Rvalue, f: &mut impl FnMut(&Place, PlaceContext)) {
    match rvalue {
        Rvalue::Use(operand) => visit_operand_places(operand, f),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => visit_operand_places(arg, f),
        Rvalue::Binary { lhs, rhs, .. } => {
            visit_operand_places(lhs, f);
            visit_operand_places(rhs, f);
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) => {
            visit_place_tree(place, PlaceContext::Value, f);
        }
    }
}

fn visit_operand_places(operand: &Operand, f: &mut impl FnMut(&Place, PlaceContext)) {
    if let Operand::Copy(place) | Operand::Move(place) = operand {
        visit_place_tree(place, PlaceContext::Value, f);
    }
}

fn visit_place_tree(
    place: &Place,
    context: PlaceContext,
    f: &mut impl FnMut(&Place, PlaceContext),
) {
    f(place, context);
    if let Place::Index { base, index, .. } = place {
        visit_place_tree(base, PlaceContext::Value, f);
        visit_operand_places(index, f);
    }
}

pub fn visit_terminator_operands_mut(
    terminator: &mut Terminator,
    f: &mut impl FnMut(&mut Operand),
) {
    match terminator {
        Terminator::SwitchBool { discr, .. } => visit_operand_uses_mut(discr, f),
        Terminator::SwitchInt { discr, .. } => visit_operand_uses_mut(discr, f),
        Terminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                visit_operand_uses_mut(arg, f);
            }
            if let Some(destination) = destination {
                visit_place_operands_mut(destination, f);
            }
        }
        Terminator::Return(Some(value)) => visit_operand_uses_mut(value, f),
        Terminator::Goto(_) | Terminator::Return(None) | Terminator::Unreachable => {}
    }
}

pub fn visit_place_read_locals(place: &Place, f: &mut impl FnMut(LocalId)) {
    match place {
        Place::Local(local) | Place::Deref(local) => f(*local),
        Place::Global(_) => {}
        Place::Index { base, index, .. } => {
            visit_place_read_locals(base, f);
            visit_operand_locals(index, f);
        }
    }
}

pub fn visit_place_write_locals(place: &Place, f: &mut impl FnMut(LocalId)) {
    match place {
        Place::Local(_) | Place::Global(_) => {}
        Place::Deref(local) => f(*local),
        Place::Index { base, index, .. } => {
            visit_place_read_locals(base, f);
            visit_operand_locals(index, f);
        }
    }
}

pub fn visit_operand_locals(operand: &Operand, f: &mut impl FnMut(LocalId)) {
    match operand {
        Operand::Const(_) => {}
        Operand::Copy(place) | Operand::Move(place) => visit_place_read_locals(place, f),
    }
}

pub fn visit_rvalue_locals(rvalue: &Rvalue, f: &mut impl FnMut(LocalId)) {
    match rvalue {
        Rvalue::Use(operand) => visit_operand_locals(operand, f),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => visit_operand_locals(arg, f),
        Rvalue::Binary { lhs, rhs, .. } => {
            visit_operand_locals(lhs, f);
            visit_operand_locals(rhs, f);
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) => visit_place_read_locals(place, f),
    }
}

pub fn visit_statement_use_locals(statement: &Statement, f: &mut impl FnMut(LocalId)) {
    match statement {
        Statement::Assign { place, rvalue } => {
            visit_place_write_locals(place, f);
            visit_rvalue_locals(rvalue, f);
        }
        Statement::Store { address, value, .. } => {
            visit_operand_locals(address, f);
            visit_operand_locals(value, f);
        }
        Statement::ZeroInit { place, .. } => visit_place_write_locals(place, f),
    }
}

pub fn visit_terminator_use_locals(terminator: &Terminator, f: &mut impl FnMut(LocalId)) {
    match terminator {
        Terminator::Goto(_) | Terminator::Unreachable => {}
        Terminator::SwitchBool { discr, .. } => visit_operand_locals(discr, f),
        Terminator::SwitchInt { discr, .. } => visit_operand_locals(discr, f),
        Terminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                visit_operand_locals(arg, f);
            }
            if let Some(destination) = destination {
                visit_place_write_locals(destination, f);
            }
        }
        Terminator::Return(Some(value)) => visit_operand_locals(value, f),
        Terminator::Return(None) => {}
    }
}

pub fn statement_def_place(statement: &Statement) -> Option<&Place> {
    match statement {
        Statement::Assign { place, .. } | Statement::ZeroInit { place, .. } => Some(place),
        Statement::Store { .. } => None,
    }
}

/// Returns the last scalar-local assignment before one exact statement
/// boundary. Following the returned rvalue recursively is finite when every
/// next lookup uses the returned index as its new boundary.
pub(crate) fn reaching_local_rvalue(
    block: &crate::mir::BasicBlock,
    local: LocalId,
    before: usize,
) -> Option<(usize, &Rvalue)> {
    for (index, statement) in block.statements.get(..before)?.iter().enumerate().rev() {
        match statement {
            Statement::Assign {
                place: Place::Local(destination),
                rvalue,
            } if *destination == local => return Some((index, rvalue)),
            Statement::ZeroInit {
                place: Place::Local(destination),
                ..
            } if *destination == local => return None,
            Statement::Assign { .. } | Statement::Store { .. } | Statement::ZeroInit { .. } => {}
        }
    }
    None
}

pub fn statement_def_place_mut(statement: &mut Statement) -> Option<&mut Place> {
    match statement {
        Statement::Assign { place, .. } | Statement::ZeroInit { place, .. } => Some(place),
        Statement::Store { .. } => None,
    }
}

pub fn statement_defines_local(statement: &Statement, local: LocalId) -> bool {
    matches!(statement_def_place(statement), Some(Place::Local(def)) if *def == local)
}

pub fn statement_reads_local(statement: &Statement, local: LocalId) -> bool {
    match statement {
        // The written place is not always a pure def: `a[i] = x` also reads the
        // address expression `i`. Keeping that split explicit avoids alias and
        // MemorySSA mistakes in loop transforms.
        Statement::Assign { place, rvalue } => {
            place_address_uses_local(place, local) || rvalue_uses_local(rvalue, local)
        }
        Statement::Store { address, value, .. } => {
            operand_value_uses_local(address, local) || operand_value_uses_local(value, local)
        }
        Statement::ZeroInit { place, .. } => place_address_uses_local(place, local),
    }
}

pub fn terminator_reads_local(terminator: &Terminator, local: LocalId) -> bool {
    match terminator {
        Terminator::SwitchBool { discr, .. } => operand_value_uses_local(discr, local),
        Terminator::SwitchInt { discr, .. } => operand_value_uses_local(discr, local),
        Terminator::Call {
            args, destination, ..
        } => {
            args.iter().any(|arg| operand_value_uses_local(arg, local))
                || destination
                    .as_ref()
                    .is_some_and(|place| place_address_uses_local(place, local))
        }
        Terminator::Return(Some(value)) => operand_value_uses_local(value, local),
        Terminator::Goto(_) | Terminator::Return(None) | Terminator::Unreachable => false,
    }
}

pub fn statement_address_uses_local(statement: &Statement, local: LocalId) -> bool {
    match statement {
        Statement::Assign { place, rvalue } => {
            place_address_uses_local(place, local) || rvalue_address_uses_local(rvalue, local)
        }
        Statement::Store { address, value, .. } => {
            operand_address_uses_local(address, local) || operand_address_uses_local(value, local)
        }
        Statement::ZeroInit { place, .. } => place_address_uses_local(place, local),
    }
}

pub fn terminator_address_uses_local(terminator: &Terminator, local: LocalId) -> bool {
    match terminator {
        Terminator::SwitchBool { discr, .. } => operand_address_uses_local(discr, local),
        Terminator::SwitchInt { discr, .. } => operand_address_uses_local(discr, local),
        Terminator::Call {
            args, destination, ..
        } => {
            args.iter()
                .any(|arg| operand_address_uses_local(arg, local))
                || destination
                    .as_ref()
                    .is_some_and(|place| place_address_uses_local(place, local))
        }
        Terminator::Return(Some(value)) => operand_address_uses_local(value, local),
        Terminator::Goto(_) | Terminator::Return(None) | Terminator::Unreachable => false,
    }
}

pub fn rvalue_address_uses_local(rvalue: &Rvalue, local: LocalId) -> bool {
    match rvalue {
        Rvalue::Use(operand) => operand_address_uses_local(operand, local),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            operand_address_uses_local(arg, local)
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            operand_address_uses_local(lhs, local) || operand_address_uses_local(rhs, local)
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) => place_address_uses_local(place, local),
    }
}

pub fn operand_address_uses_local(operand: &Operand, local: LocalId) -> bool {
    match operand {
        Operand::Const(_) => false,
        Operand::Copy(place) | Operand::Move(place) => place_address_uses_local(place, local),
    }
}

pub fn place_address_uses_local(place: &Place, local: LocalId) -> bool {
    match place {
        Place::Local(_) | Place::Global(_) => false,
        Place::Deref(pointer) => *pointer == local,
        Place::Index { base, index, .. } => {
            place_value_uses_local(base, local) || operand_value_uses_local(index, local)
        }
    }
}

pub fn place_value_uses_local(place: &Place, local: LocalId) -> bool {
    match place {
        Place::Local(current) | Place::Deref(current) => *current == local,
        Place::Global(_) => false,
        Place::Index { base, index, .. } => {
            place_value_uses_local(base, local) || operand_value_uses_local(index, local)
        }
    }
}

pub fn operand_value_uses_local(operand: &Operand, local: LocalId) -> bool {
    match operand {
        Operand::Const(_) => false,
        Operand::Copy(place) | Operand::Move(place) => place_value_uses_local(place, local),
    }
}

pub fn rvalue_uses_local(rvalue: &Rvalue, local: LocalId) -> bool {
    match rvalue {
        Rvalue::Use(operand) => operand_value_uses_local(operand, local),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            operand_value_uses_local(arg, local)
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            operand_value_uses_local(lhs, local) || operand_value_uses_local(rhs, local)
        }
        Rvalue::AddressOf(place) => place_address_uses_local(place, local),
        Rvalue::Load(place) => place_value_uses_local(place, local),
    }
}
