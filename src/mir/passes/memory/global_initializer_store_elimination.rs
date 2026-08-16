//! Removes writes which can only restore an unescaped zero-initialized global.
//!
//! StarLight compiles one complete SysY translation unit and installs the
//! language runtime functions itself.  Consequently, a runtime call cannot
//! name an arbitrary user global; it can reach one only through an address
//! passed by the program.  This pass still rejects every candidate whose
//! address is formed anywhere, and treats unclassified calls and pointer
//! writes as unknown writes.

use std::collections::{BTreeMap, BTreeSet};

use crate::error::CompileError;
use crate::hir::symbol::{SymbolId, SymbolKind, SymbolTable};
use crate::hir::{ConstValue, GlobalInit, ScalarType};
use crate::mir::core::expr::place_address_evaluation_is_discardable;
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::PassCounters;
use crate::mir::passes::framework::{ChangeSet, PassInfo};
use crate::mir::{MirGlobal, MirProgram, Operand, Place, Rvalue, Statement, Terminator};

pub struct GlobalInitializerStoreElim;

#[derive(Debug, Clone, Copy)]
struct Candidate {
    element: ScalarType,
    zero_writes: usize,
    discardable_zero_writes: usize,
    read_or_escaped: bool,
    nonzero_write: bool,
    call_destination: bool,
    unknown_write: bool,
}

impl Candidate {
    fn new(element: ScalarType) -> Self {
        Self {
            element,
            zero_writes: 0,
            discardable_zero_writes: 0,
            read_or_escaped: false,
            nonzero_write: false,
            call_destination: false,
            unknown_write: false,
        }
    }

    fn is_eligible(self) -> bool {
        self.discardable_zero_writes != 0
            && !self.read_or_escaped
            && !self.nonzero_write
            && !self.call_destination
            && !self.unknown_write
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlaceRoot {
    Local,
    Global(SymbolId),
    Deref,
}

impl MirPass for GlobalInitializerStoreElim {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by(
            "global-initializer-store-elimination",
            "STARLIGHT_DISABLE_GLOBAL_INITIALIZER_STORE_ELIM",
        )
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let mut candidates = zero_initialized_candidates(&program.globals);
        let mut counters = PassCounters::default();
        counters.add("zero_globals_seen", candidates.len());

        if candidates.is_empty() {
            counters.record(self.info().name, ctx);
            return Ok(PreservedAnalyses::All);
        }

        analyze_program(program, &mut candidates);
        record_rejections(&candidates, &mut counters);

        let eligible = candidates
            .iter()
            .filter_map(|(symbol, candidate)| candidate.is_eligible().then_some(*symbol))
            .collect::<BTreeSet<_>>();
        if eligible.is_empty() {
            counters.record(self.info().name, ctx);
            return Ok(PreservedAnalyses::All);
        }

        // PERF: A removed indexed store also removes its side-effect-free MIR
        // address expression.  On sl1/sl2/sl3 this deletes one store, one zero
        // materialization, and one pointer increment for every N^3 iteration.
        let stores_removed = remove_zero_writes(program, &eligible, &candidates);
        counters.add("globals_optimized", eligible.len());
        counters.add("stores_removed", stores_removed);
        counters.record(self.info().name, ctx);

        Ok(ChangeSet::memory().preserved_if(stores_removed != 0))
    }
}

fn zero_initialized_candidates(globals: &[MirGlobal]) -> BTreeMap<SymbolId, Candidate> {
    globals
        .iter()
        .filter_map(|global| {
            if !matches!(global.init, GlobalInit::Zero) {
                return None;
            }
            global_element(global).map(|element| (global.symbol, Candidate::new(element)))
        })
        .collect()
}

fn global_element(global: &MirGlobal) -> Option<ScalarType> {
    global
        .object
        .as_ref()
        .map(|object| object.element)
        .or_else(|| global.ty.scalar())
}

fn analyze_program(program: &MirProgram, candidates: &mut BTreeMap<SymbolId, Candidate>) {
    let functions = program
        .functions
        .iter()
        .map(|function| function.symbol)
        .collect::<BTreeSet<_>>();

    for function in &program.functions {
        for (_, block) in function.blocks.iter() {
            for statement in &block.statements {
                observe_statement(statement, candidates);
            }
            observe_terminator(&block.terminator, &program.symbols, &functions, candidates);
        }
    }
}

fn observe_statement(statement: &Statement, candidates: &mut BTreeMap<SymbolId, Candidate>) {
    match statement {
        Statement::Assign { place, rvalue } => {
            observe_place_address(place, candidates);
            observe_direct_write(place, Some(rvalue), candidates);
            observe_rvalue(rvalue, candidates);
        }
        Statement::ZeroInit { place, .. } => {
            observe_place_address(place, candidates);
            observe_direct_write(place, None, candidates);
        }
        Statement::Store { address, value, .. } => {
            observe_operand_value(address, candidates);
            observe_operand_value(value, candidates);
            // No pointer provenance is inferred here.  Rejecting every zero
            // global is conservative, but prevents an indirect write from
            // invalidating the all-writes-equal-to-initializer proof.
            reject_unknown_write(candidates);
        }
        Statement::StorePointer { place, value, .. } => {
            observe_place_address(place, candidates);
            observe_operand_value(value, candidates);
            reject_unknown_write(candidates);
        }
    }
}

fn observe_direct_write(
    place: &Place,
    rvalue: Option<&Rvalue>,
    candidates: &mut BTreeMap<SymbolId, Candidate>,
) {
    match place_root(place) {
        PlaceRoot::Global(symbol) => {
            let Some(candidate) = candidates.get_mut(&symbol) else {
                return;
            };
            let writes_zero =
                rvalue.is_none_or(|value| rvalue_is_exact_zero(value, candidate.element));
            if writes_zero {
                candidate.zero_writes += 1;
                candidate.discardable_zero_writes +=
                    usize::from(place_address_evaluation_is_discardable(place));
            } else {
                candidate.nonzero_write = true;
            }
        }
        PlaceRoot::Deref => reject_unknown_write(candidates),
        PlaceRoot::Local => {}
    }
}

fn observe_terminator(
    terminator: &Terminator,
    symbols: &SymbolTable,
    functions: &BTreeSet<SymbolId>,
    candidates: &mut BTreeMap<SymbolId, Candidate>,
) {
    match terminator {
        Terminator::Goto(_) | Terminator::Unreachable => {}
        Terminator::SwitchBool { discr, .. } | Terminator::SwitchInt { discr, .. } => {
            observe_operand_value(discr, candidates);
        }
        Terminator::Return(Some(value)) => observe_operand_value(value, candidates),
        Terminator::Return(None) => {}
        Terminator::Call {
            callee,
            args,
            destination,
            ..
        } => {
            for arg in args {
                observe_operand_value(arg, candidates);
            }
            if let Some(destination) = destination {
                observe_place_address(destination, candidates);
                match place_root(destination) {
                    PlaceRoot::Global(symbol) => {
                        if let Some(candidate) = candidates.get_mut(&symbol) {
                            candidate.call_destination = true;
                        }
                    }
                    PlaceRoot::Deref => reject_unknown_write(candidates),
                    PlaceRoot::Local => {}
                }
            }

            if !call_has_closed_body_or_runtime_contract(*callee, symbols, functions) {
                reject_unknown_write(candidates);
            }
        }
    }
}

fn call_has_closed_body_or_runtime_contract(
    callee: SymbolId,
    symbols: &SymbolTable,
    functions: &BTreeSet<SymbolId>,
) -> bool {
    symbols.get(callee).is_some_and(|symbol| match symbol.kind {
        SymbolKind::Function => functions.contains(&callee),
        // RuntimeFunction symbols are installed by the compiler, not declared
        // by the source program.  Their fixed SysY ABI cannot discover a user
        // global whose address has not escaped.
        SymbolKind::RuntimeFunction => true,
        SymbolKind::ConstScalar
        | SymbolKind::GlobalObject
        | SymbolKind::LocalObject
        | SymbolKind::Param => false,
    })
}

fn observe_rvalue(rvalue: &Rvalue, candidates: &mut BTreeMap<SymbolId, Candidate>) {
    match rvalue {
        Rvalue::Use(operand) => observe_operand_value(operand, candidates),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            observe_operand_value(arg, candidates);
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            observe_operand_value(lhs, candidates);
            observe_operand_value(rhs, candidates);
        }
        Rvalue::AddressOf(place) => {
            observe_place_address(place, candidates);
            if let PlaceRoot::Global(symbol) = place_root(place) {
                if let Some(candidate) = candidates.get_mut(&symbol) {
                    candidate.read_or_escaped = true;
                }
            }
        }
        Rvalue::Load(place) | Rvalue::LoadPointer { place, .. } => {
            observe_place_value(place, candidates);
        }
    }
}

fn observe_operand_value(operand: &Operand, candidates: &mut BTreeMap<SymbolId, Candidate>) {
    match operand {
        Operand::Const(_) => {}
        Operand::Copy(place) | Operand::Move(place) => observe_place_value(place, candidates),
    }
}

fn observe_place_value(place: &Place, candidates: &mut BTreeMap<SymbolId, Candidate>) {
    observe_place_address(place, candidates);
    if let PlaceRoot::Global(symbol) = place_root(place) {
        if let Some(candidate) = candidates.get_mut(&symbol) {
            candidate.read_or_escaped = true;
        }
    }
}

fn observe_place_address(place: &Place, candidates: &mut BTreeMap<SymbolId, Candidate>) {
    if let Place::Index { base, index, .. } | Place::PointerIndex { base, index, .. } = place {
        observe_place_address(base, candidates);
        observe_operand_value(index, candidates);
    }
}

fn place_root(place: &Place) -> PlaceRoot {
    match place {
        Place::Local(_) => PlaceRoot::Local,
        Place::Global(symbol) => PlaceRoot::Global(*symbol),
        Place::Deref(_) => PlaceRoot::Deref,
        Place::Index { base, .. } | Place::PointerIndex { base, .. } => place_root(base),
    }
}

fn rvalue_is_exact_zero(rvalue: &Rvalue, element: ScalarType) -> bool {
    matches!(
        rvalue,
        Rvalue::Use(Operand::Const(value)) if *value == ConstValue::zero(element)
    )
}

fn reject_unknown_write(candidates: &mut BTreeMap<SymbolId, Candidate>) {
    for candidate in candidates.values_mut() {
        candidate.unknown_write = true;
    }
}

fn remove_zero_writes(
    program: &mut MirProgram,
    eligible: &BTreeSet<SymbolId>,
    candidates: &BTreeMap<SymbolId, Candidate>,
) -> usize {
    let mut removed = 0usize;
    for function in &mut program.functions {
        for (_, block) in function.blocks.iter_mut() {
            block.statements.retain(|statement| {
                let remove = match statement {
                    Statement::Assign { place, rvalue } => {
                        let PlaceRoot::Global(symbol) = place_root(place) else {
                            return true;
                        };
                        eligible.contains(&symbol)
                            && place_address_evaluation_is_discardable(place)
                            && candidates.get(&symbol).is_some_and(|candidate| {
                                rvalue_is_exact_zero(rvalue, candidate.element)
                            })
                    }
                    Statement::ZeroInit { place, .. } => {
                        place_address_evaluation_is_discardable(place)
                            && matches!(place_root(place), PlaceRoot::Global(symbol) if eligible.contains(&symbol))
                    }
                    Statement::Store { .. } | Statement::StorePointer { .. } => false,
                };
                removed += usize::from(remove);
                !remove
            });
        }
    }
    removed
}

fn record_rejections(candidates: &BTreeMap<SymbolId, Candidate>, counters: &mut PassCounters) {
    for candidate in candidates.values() {
        counters.add(
            "rejected_read_or_escape",
            usize::from(candidate.read_or_escaped),
        );
        counters.add(
            "rejected_nonzero_write",
            usize::from(candidate.nonzero_write),
        );
        counters.add(
            "rejected_call_destination",
            usize::from(candidate.call_destination),
        );
        counters.add(
            "rejected_unknown_write",
            usize::from(candidate.unknown_write),
        );
        counters.add(
            "rejected_no_writes",
            usize::from(candidate.zero_writes == 0),
        );
        counters.add(
            "rejected_address_evaluation",
            candidate
                .zero_writes
                .saturating_sub(candidate.discardable_zero_writes),
        );
    }
}
