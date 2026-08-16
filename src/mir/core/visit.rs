use crate::hir::symbol::SymbolId;
use crate::mir::core::expr::copy_local;
use crate::mir::{
    BasicBlockId, LocalId, MirFunction, Operand, Place, Rvalue, Statement, Terminator,
};

/// Returns whether a function contains a consuming `Move` operand anywhere,
/// including inside address expressions.
pub(crate) fn function_contains_move(function: &MirFunction) -> bool {
    function.blocks.iter().any(|(_, block)| {
        block.statements.iter().any(statement_contains_move)
            || terminator_contains_move(&block.terminator)
    })
}

fn statement_contains_move(statement: &Statement) -> bool {
    match statement {
        Statement::Assign { place, rvalue } => {
            place_contains_move(place) || rvalue_contains_move(rvalue)
        }
        Statement::Store { address, value, .. } => {
            operand_contains_move(address) || operand_contains_move(value)
        }
        Statement::StorePointer { place, value, .. } => {
            place_contains_move(place) || operand_contains_move(value)
        }
        Statement::ZeroInit { place, .. } => place_contains_move(place),
    }
}

fn terminator_contains_move(terminator: &Terminator) -> bool {
    match terminator {
        Terminator::Goto(_) | Terminator::Unreachable | Terminator::Return(None) => false,
        Terminator::SwitchBool { discr, .. } | Terminator::SwitchInt { discr, .. } => {
            operand_contains_move(discr)
        }
        Terminator::Call {
            args, destination, ..
        } => {
            args.iter().any(operand_contains_move)
                || destination.as_ref().is_some_and(place_contains_move)
        }
        Terminator::Return(Some(value)) => operand_contains_move(value),
    }
}

/// Returns whether evaluating an rvalue consumes storage, including through
/// an address expression. Passes that do not model move state must reject
/// such rvalues instead of treating them as reusable scalar expressions.
pub(crate) fn rvalue_contains_move(rvalue: &Rvalue) -> bool {
    match rvalue {
        Rvalue::Use(operand) => operand_contains_move(operand),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => operand_contains_move(arg),
        Rvalue::Binary { lhs, rhs, .. } => operand_contains_move(lhs) || operand_contains_move(rhs),
        Rvalue::AddressOf(place) | Rvalue::Load(place) | Rvalue::LoadPointer { place, .. } => {
            place_contains_move(place)
        }
    }
}

fn operand_contains_move(operand: &Operand) -> bool {
    match operand {
        Operand::Move(_) => true,
        Operand::Copy(place) => place_contains_move(place),
        Operand::Const(_) => false,
    }
}

fn place_contains_move(place: &Place) -> bool {
    match place {
        Place::Index { base, index, .. } | Place::PointerIndex { base, index, .. } => {
            place_contains_move(base) || operand_contains_move(index)
        }
        Place::Local(_) | Place::Global(_) | Place::Deref(_) => false,
    }
}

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

/// Maps direct scalar-global reads represented as `Copy` or `Move` operands
/// while preserving global object identity in addresses and writes.
///
/// The callback is only queried for a direct `Place::Global` value operand.
/// Global bases of indexed places, `AddressOf` roots, and assignment
/// destinations remain unchanged; their value-producing index operands are
/// still visited. Returning `None` observes the read without changing it.
pub fn map_direct_global_operand_reads_in_statement(
    statement: &mut Statement,
    replacement: &mut impl FnMut(SymbolId) -> Option<LocalId>,
) {
    visit_statement_operands_mut(statement, &mut |operand| {
        rewrite_direct_global_operand_read(operand, replacement);
    });
}

pub fn map_direct_global_operand_reads_in_terminator(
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
        Place::Local(_) | Place::Deref(_) | Place::Index { .. } | Place::PointerIndex { .. } => {}
    }
}

pub fn visit_place_operands_mut(place: &mut Place, f: &mut impl FnMut(&mut Operand)) {
    match place {
        Place::Index { base, index, .. } | Place::PointerIndex { base, index, .. } => {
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
        Rvalue::AddressOf(place) | Rvalue::Load(place) | Rvalue::LoadPointer { place, .. } => {
            visit_place_operands_mut(place, f)
        }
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
        Statement::StorePointer { place, value, .. } => {
            visit_place_operands_mut(place, f);
            visit_operand_uses_mut(value, f);
        }
        Statement::ZeroInit { place, .. } => visit_place_operands_mut(place, f),
    }
}

/// Visits each place whose stored value is read while evaluating a statement.
///
/// The visit order follows MIR evaluation order. Forming an address visits
/// only value-producing address inputs; it does not treat the addressed
/// memory as read. This distinction is required by MemorySSA and dead-store
/// legality, so keep it centralized rather than rebuilding it in each pass.
pub fn visit_statement_read_places(statement: &Statement, f: &mut impl FnMut(&Place)) {
    match statement {
        Statement::Assign { place, rvalue } => {
            visit_place_address_reads(place, f);
            visit_rvalue_read_places(rvalue, f);
        }
        Statement::Store { address, value, .. } => {
            visit_operand_read_places(address, f);
            visit_operand_read_places(value, f);
        }
        Statement::StorePointer { place, value, .. } => {
            visit_place_address_reads(place, f);
            visit_operand_read_places(value, f);
        }
        Statement::ZeroInit { place, .. } => visit_place_address_reads(place, f),
    }
}

/// Visits each place whose stored value is read while evaluating a terminator.
///
/// A call's implicit unknown-memory effect and destination write are not reads;
/// clients account for those effects after consuming this traversal.
pub fn visit_terminator_read_places(terminator: &Terminator, f: &mut impl FnMut(&Place)) {
    match terminator {
        Terminator::SwitchBool { discr, .. } | Terminator::SwitchInt { discr, .. } => {
            visit_operand_read_places(discr, f);
        }
        Terminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                visit_operand_read_places(arg, f);
            }
            if let Some(destination) = destination {
                visit_place_address_reads(destination, f);
            }
        }
        Terminator::Return(Some(value)) => visit_operand_read_places(value, f),
        Terminator::Goto(_) | Terminator::Return(None) | Terminator::Unreachable => {}
    }
}

/// MIR syntax that produced a replaceable load site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CopyLoadKind {
    /// `Operand::Copy(place)`.
    OperandCopy,
    /// `Rvalue::Load(place)`.
    ExplicitLoad,
}

/// Visits load sites that may be replaced by a copied scalar value.
///
/// The callback returns whether it recognized the complete place. An
/// unrecognized indexed place is followed into its address inputs; a
/// recognized one is not, because replacing the load also removes its address
/// evaluation. `Move` and `AddressOf` are never replacement sites.
pub fn visit_statement_copy_loads(
    statement: &Statement,
    f: &mut impl FnMut(&Place, CopyLoadKind) -> bool,
) {
    match statement {
        Statement::Assign { place, rvalue } => {
            visit_place_address_copy_loads(place, f);
            visit_rvalue_copy_loads(rvalue, f);
        }
        Statement::Store { address, value, .. } => {
            visit_operand_copy_loads(address, f);
            visit_operand_copy_loads(value, f);
        }
        Statement::StorePointer { place, value, .. } => {
            visit_place_address_copy_loads(place, f);
            visit_operand_copy_loads(value, f);
        }
        Statement::ZeroInit { place, .. } => visit_place_address_copy_loads(place, f),
    }
}

/// Terminator counterpart of [`visit_statement_copy_loads`].
pub fn visit_terminator_copy_loads(
    terminator: &Terminator,
    f: &mut impl FnMut(&Place, CopyLoadKind) -> bool,
) {
    match terminator {
        Terminator::SwitchBool { discr, .. } | Terminator::SwitchInt { discr, .. } => {
            visit_operand_copy_loads(discr, f);
        }
        Terminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                visit_operand_copy_loads(arg, f);
            }
            if let Some(destination) = destination {
                visit_place_address_copy_loads(destination, f);
            }
        }
        Terminator::Return(Some(value)) => visit_operand_copy_loads(value, f),
        Terminator::Goto(_) | Terminator::Return(None) | Terminator::Unreachable => {}
    }
}

pub fn visit_rvalue_copy_loads(rvalue: &Rvalue, f: &mut impl FnMut(&Place, CopyLoadKind) -> bool) {
    match rvalue {
        Rvalue::Use(operand) => visit_operand_copy_loads(operand, f),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            visit_operand_copy_loads(arg, f);
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            visit_operand_copy_loads(lhs, f);
            visit_operand_copy_loads(rhs, f);
        }
        Rvalue::AddressOf(place) => visit_place_address_copy_loads(place, f),
        Rvalue::Load(place) if !f(place, CopyLoadKind::ExplicitLoad) => {
            visit_place_address_copy_loads(place, f)
        }
        Rvalue::Load(_) => {}
        Rvalue::LoadPointer { place, .. } => visit_place_address_copy_loads(place, f),
    }
}

fn visit_operand_copy_loads(operand: &Operand, f: &mut impl FnMut(&Place, CopyLoadKind) -> bool) {
    match operand {
        Operand::Copy(place) if !f(place, CopyLoadKind::OperandCopy) => {
            visit_place_address_copy_loads(place, f)
        }
        Operand::Move(place) => visit_place_address_copy_loads(place, f),
        Operand::Copy(_) | Operand::Const(_) => {}
    }
}

fn visit_place_address_copy_loads(place: &Place, f: &mut impl FnMut(&Place, CopyLoadKind) -> bool) {
    if let Place::Index { base, index, .. } | Place::PointerIndex { base, index, .. } = place {
        visit_place_address_copy_loads(base, f);
        visit_operand_copy_loads(index, f);
    }
}

/// Replaces copyable load sites in one statement while preserving MIR
/// evaluation order and address/value context.
pub fn map_statement_copy_loads(
    statement: &mut Statement,
    replacement: &mut impl FnMut(&Place, CopyLoadKind) -> Option<LocalId>,
) {
    match statement {
        Statement::Assign { place, rvalue } => {
            map_place_address_copy_loads(place, replacement);
            map_rvalue_copy_loads(rvalue, replacement);
        }
        Statement::Store { address, value, .. } => {
            map_operand_copy_loads(address, replacement);
            map_operand_copy_loads(value, replacement);
        }
        Statement::StorePointer { place, value, .. } => {
            map_place_address_copy_loads(place, replacement);
            map_operand_copy_loads(value, replacement);
        }
        Statement::ZeroInit { place, .. } => map_place_address_copy_loads(place, replacement),
    }
}

/// Terminator counterpart of [`map_statement_copy_loads`].
pub fn map_terminator_copy_loads(
    terminator: &mut Terminator,
    replacement: &mut impl FnMut(&Place, CopyLoadKind) -> Option<LocalId>,
) {
    match terminator {
        Terminator::SwitchBool { discr, .. } | Terminator::SwitchInt { discr, .. } => {
            map_operand_copy_loads(discr, replacement);
        }
        Terminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                map_operand_copy_loads(arg, replacement);
            }
            if let Some(destination) = destination {
                map_place_address_copy_loads(destination, replacement);
            }
        }
        Terminator::Return(Some(value)) => map_operand_copy_loads(value, replacement),
        Terminator::Goto(_) | Terminator::Return(None) | Terminator::Unreachable => {}
    }
}

/// Replaces copyable load sites nested in one rvalue.
pub fn map_rvalue_copy_loads(
    rvalue: &mut Rvalue,
    replacement: &mut impl FnMut(&Place, CopyLoadKind) -> Option<LocalId>,
) {
    match rvalue {
        Rvalue::Use(operand) => map_operand_copy_loads(operand, replacement),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            map_operand_copy_loads(arg, replacement);
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            map_operand_copy_loads(lhs, replacement);
            map_operand_copy_loads(rhs, replacement);
        }
        Rvalue::AddressOf(place) => map_place_address_copy_loads(place, replacement),
        Rvalue::Load(place) => {
            if let Some(local) = replacement(place, CopyLoadKind::ExplicitLoad) {
                *rvalue = Rvalue::Use(copy_local(local));
            } else {
                map_place_address_copy_loads(place, replacement);
            }
        }
        Rvalue::LoadPointer { place, .. } => map_place_address_copy_loads(place, replacement),
    }
}

/// Replaces one copied place or copyable loads in its address inputs.
pub fn map_operand_copy_loads(
    operand: &mut Operand,
    replacement: &mut impl FnMut(&Place, CopyLoadKind) -> Option<LocalId>,
) {
    match operand {
        Operand::Copy(place) => {
            if let Some(local) = replacement(place, CopyLoadKind::OperandCopy) {
                *operand = copy_local(local);
            } else {
                map_place_address_copy_loads(place, replacement);
            }
        }
        Operand::Move(place) => map_place_address_copy_loads(place, replacement),
        Operand::Const(_) => {}
    }
}

fn map_place_address_copy_loads(
    place: &mut Place,
    replacement: &mut impl FnMut(&Place, CopyLoadKind) -> Option<LocalId>,
) {
    if let Place::Index { base, index, .. } | Place::PointerIndex { base, index, .. } = place {
        map_place_address_copy_loads(base, replacement);
        map_operand_copy_loads(index, replacement);
    }
}

fn visit_rvalue_read_places(rvalue: &Rvalue, f: &mut impl FnMut(&Place)) {
    match rvalue {
        Rvalue::Use(operand) => visit_operand_read_places(operand, f),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            visit_operand_read_places(arg, f);
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            visit_operand_read_places(lhs, f);
            visit_operand_read_places(rhs, f);
        }
        Rvalue::AddressOf(place) => visit_place_address_reads(place, f),
        Rvalue::Load(place) | Rvalue::LoadPointer { place, .. } => {
            visit_place_value_reads(place, f)
        }
    }
}

fn visit_operand_read_places(operand: &Operand, f: &mut impl FnMut(&Place)) {
    if let Operand::Copy(place) | Operand::Move(place) = operand {
        visit_place_value_reads(place, f);
    }
}

fn visit_place_value_reads(place: &Place, f: &mut impl FnMut(&Place)) {
    visit_place_address_reads(place, f);
    f(place);
}

fn visit_place_address_reads(place: &Place, f: &mut impl FnMut(&Place)) {
    match place {
        Place::Deref(local) => f(&Place::Local(*local)),
        Place::Index { base, index, .. } | Place::PointerIndex { base, index, .. } => {
            visit_place_address_reads(base, f);
            visit_operand_read_places(index, f);
        }
        Place::Local(_) | Place::Global(_) => {}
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
        Statement::StorePointer { place, value, .. } => {
            visit_place_tree(place, PlaceContext::WriteTarget, f);
            visit_operand_places(value, f);
        }
        Statement::ZeroInit { place, .. } => {
            visit_place_tree(place, PlaceContext::WriteTarget, f);
        }
    }
}

/// Visits each top-level place in a statement in source evaluation order.
///
/// Unlike [`visit_statement_places`], this does not descend through indexed
/// bases or indices. The callback owns the complete place tree and can choose
/// its own pre-order or post-order rewrite strategy.
pub fn visit_statement_place_roots_mut(
    statement: &mut Statement,
    f: &mut impl FnMut(&mut Place, PlaceContext),
) {
    match statement {
        Statement::Assign { place, rvalue } => {
            f(place, PlaceContext::WriteTarget);
            visit_rvalue_place_roots_mut(rvalue, f);
        }
        Statement::Store { address, value, .. } => {
            visit_operand_place_root_mut(address, f);
            visit_operand_place_root_mut(value, f);
        }
        Statement::StorePointer { place, value, .. } => {
            f(place, PlaceContext::WriteTarget);
            visit_operand_place_root_mut(value, f);
        }
        Statement::ZeroInit { place, .. } => f(place, PlaceContext::WriteTarget),
    }
}

fn visit_rvalue_place_roots_mut(rvalue: &mut Rvalue, f: &mut impl FnMut(&mut Place, PlaceContext)) {
    match rvalue {
        Rvalue::Use(operand) => visit_operand_place_root_mut(operand, f),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            visit_operand_place_root_mut(arg, f);
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            visit_operand_place_root_mut(lhs, f);
            visit_operand_place_root_mut(rhs, f);
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) | Rvalue::LoadPointer { place, .. } => {
            f(place, PlaceContext::Value)
        }
    }
}

fn visit_operand_place_root_mut(
    operand: &mut Operand,
    f: &mut impl FnMut(&mut Place, PlaceContext),
) {
    if let Operand::Copy(place) | Operand::Move(place) = operand {
        f(place, PlaceContext::Value);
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
        Rvalue::AddressOf(place) | Rvalue::Load(place) | Rvalue::LoadPointer { place, .. } => {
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
    if let Place::Index { base, index, .. } | Place::PointerIndex { base, index, .. } = place {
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
        Place::Index { base, index, .. } | Place::PointerIndex { base, index, .. } => {
            visit_place_read_locals(base, f);
            visit_operand_locals(index, f);
        }
    }
}

pub fn visit_place_write_locals(place: &Place, f: &mut impl FnMut(LocalId)) {
    match place {
        Place::Local(_) | Place::Global(_) => {}
        Place::Deref(local) => f(*local),
        Place::Index { base, index, .. } | Place::PointerIndex { base, index, .. } => {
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

/// Returns whether evaluating an operand obtains a value from non-local
/// storage. Address inputs are deliberately not classified separately: a
/// copied or moved non-local place is itself the memory-valued operation.
pub fn operand_reads_memory(operand: &Operand) -> bool {
    matches!(
        operand,
        Operand::Copy(place) | Operand::Move(place)
            if !matches!(place.as_ref(), Place::Local(_))
    )
}

/// Returns whether computing a place's address obtains an input value from
/// memory. The final `Deref` does not load its pointee, but every nested index
/// expression is evaluated and may itself be memory-valued.
pub fn place_address_reads_memory(place: &Place) -> bool {
    match place {
        Place::Local(_) | Place::Global(_) | Place::Deref(_) => false,
        Place::Index { base, index, .. } | Place::PointerIndex { base, index, .. } => {
            place_address_reads_memory(base) || operand_reads_memory(index)
        }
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
        Rvalue::AddressOf(place) | Rvalue::Load(place) | Rvalue::LoadPointer { place, .. } => {
            visit_place_read_locals(place, f)
        }
    }
}

/// Returns whether evaluating an rvalue obtains a value from memory.
///
/// `AddressOf` does not read the final pointee, but forming an indexed address
/// still evaluates all nested address operands. This value/address distinction
/// is shared by profitability and invalidation clients.
pub fn rvalue_reads_memory(rvalue: &Rvalue) -> bool {
    match rvalue {
        Rvalue::Use(operand) => operand_reads_memory(operand),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => operand_reads_memory(arg),
        Rvalue::Binary { lhs, rhs, .. } => operand_reads_memory(lhs) || operand_reads_memory(rhs),
        Rvalue::Load(_) | Rvalue::LoadPointer { .. } => true,
        Rvalue::AddressOf(place) => place_address_reads_memory(place),
    }
}

/// Returns whether a statement obtains an input value from memory.
///
/// Destination and store-address formation are excluded; callers that reason
/// about complete memory effects must use the read-place traversal instead.
pub fn statement_reads_memory(statement: &Statement) -> bool {
    match statement {
        Statement::Assign { rvalue, .. } => rvalue_reads_memory(rvalue),
        Statement::Store { value, .. } => operand_reads_memory(value),
        Statement::StorePointer { value, .. } => operand_reads_memory(value),
        Statement::ZeroInit { .. } => false,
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
        Statement::StorePointer { place, value, .. } => {
            visit_place_write_locals(place, f);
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
        Statement::Assign { place, .. }
        | Statement::StorePointer { place, .. }
        | Statement::ZeroInit { place, .. } => Some(place),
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
            Statement::Assign { .. }
            | Statement::Store { .. }
            | Statement::StorePointer { .. }
            | Statement::ZeroInit { .. } => {}
        }
    }
    None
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
        Statement::StorePointer { place, value, .. } => {
            place_address_uses_local(place, local) || operand_value_uses_local(value, local)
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

pub fn place_address_uses_local(place: &Place, local: LocalId) -> bool {
    match place {
        Place::Local(_) | Place::Global(_) => false,
        Place::Deref(pointer) => *pointer == local,
        Place::Index { base, index, .. } | Place::PointerIndex { base, index, .. } => {
            place_value_uses_local(base, local) || operand_value_uses_local(index, local)
        }
    }
}

pub fn place_value_uses_local(place: &Place, local: LocalId) -> bool {
    match place {
        Place::Local(current) | Place::Deref(current) => *current == local,
        Place::Global(_) => false,
        Place::Index { base, index, .. } | Place::PointerIndex { base, index, .. } => {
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
        Rvalue::Load(place) | Rvalue::LoadPointer { place, .. } => {
            place_value_uses_local(place, local)
        }
    }
}
