use std::collections::{BTreeMap, BTreeSet};

use crate::hir::symbol::{SymbolId, SymbolKind, SymbolTable};
use crate::mir::core::visit::{PlaceContext, visit_statement_places, visit_terminator_read_places};
use crate::mir::{LocalId, LocalKind, MirFunction, MirProgram, Operand, Place, Terminator};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum MemorySummaryBase {
    Global(SymbolId),
    Parameter(usize),
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct MemoryAccessSummary {
    pub(crate) read: bool,
    pub(crate) write: bool,
    pub(crate) must_write: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct FunctionMemorySummary {
    accesses: BTreeMap<MemorySummaryBase, MemoryAccessSummary>,
    unknown_global: bool,
    unknown_memory: bool,
}

impl FunctionMemorySummary {
    pub(crate) fn access(&self, base: MemorySummaryBase) -> MemoryAccessSummary {
        self.accesses.get(&base).copied().unwrap_or_default()
    }

    pub(crate) fn may_read_global(&self, symbol: SymbolId) -> bool {
        // An unresolved pointer base may alias any source global.  Consumers
        // must not interpret `unknown_memory` as disjoint from globals merely
        // because the call did not name one directly.
        self.unknown_global
            || self.unknown_memory
            || self.access(MemorySummaryBase::Global(symbol)).read
    }

    pub(crate) fn may_write_global(&self, symbol: SymbolId) -> bool {
        // Keep the same alias invariant as `may_read_global`: without an exact
        // pointer base, every global is a possible pointee.
        self.unknown_global
            || self.unknown_memory
            || self.access(MemorySummaryBase::Global(symbol)).write
    }
}

/// Fixed-point summaries for source functions.
///
/// Direct global effects are preserved across calls. Pointer-parameter effects
/// are recorded separately and substituted when an actual argument has an
/// exact global or caller-parameter base; all other pointer provenance remains
/// unknown rather than being guessed from source names.
#[derive(Debug, Clone)]
pub(crate) struct FunctionMemorySummaryAnalysis {
    summaries: BTreeMap<u32, FunctionMemorySummary>,
}

impl FunctionMemorySummaryAnalysis {
    pub(crate) fn new(program: &MirProgram) -> Self {
        let functions = program
            .functions
            .iter()
            .map(|function| (function.symbol.raw(), function))
            .collect::<BTreeMap<_, _>>();
        let mut summaries = functions
            .keys()
            .copied()
            .map(|symbol| (symbol, FunctionMemorySummary::default()))
            .collect::<BTreeMap<_, _>>();

        loop {
            let before = summaries.clone();
            for (symbol, function) in &functions {
                summaries.insert(
                    *symbol,
                    summarize_function(function, &program.symbols, &before),
                );
            }
            if summaries == before {
                return Self { summaries };
            }
        }
    }

    pub(crate) fn get(&self, symbol: SymbolId) -> Option<&FunctionMemorySummary> {
        self.summaries.get(&symbol.raw())
    }
}

fn summarize_function(
    function: &MirFunction,
    symbols: &SymbolTable,
    summaries: &BTreeMap<u32, FunctionMemorySummary>,
) -> FunctionMemorySummary {
    let parameters = pointer_parameters(function);
    let mut summary = FunctionMemorySummary::default();
    let mut block_writes = vec![BTreeSet::new(); function.blocks.len()];

    for (block_id, block) in function.blocks.iter() {
        for statement in &block.statements {
            visit_statement_places(statement, &mut |place, context| {
                let Some(base) = summary_base(place, &parameters) else {
                    return;
                };
                let access = summary.accesses.entry(base).or_default();
                match context {
                    PlaceContext::Value => access.read = true,
                    PlaceContext::WriteTarget => {
                        access.write = true;
                        block_writes[block_id.raw() as usize].insert(base);
                    }
                }
            });
        }
        visit_terminator_read_places(&block.terminator, &mut |place| {
            let Some(base) = summary_base(place, &parameters) else {
                return;
            };
            summary.accesses.entry(base).or_default().read = true;
        });
        let Terminator::Call { callee, args, .. } = &block.terminator else {
            continue;
        };
        let Some(callee_summary) = summaries.get(&callee.raw()) else {
            summarize_runtime_or_unknown_call(&mut summary, symbols, *callee, args, &parameters);
            continue;
        };
        summary.unknown_global |= callee_summary.unknown_global;
        summary.unknown_memory |= callee_summary.unknown_memory;
        for (base, access) in &callee_summary.accesses {
            let actual_base = match base {
                MemorySummaryBase::Global(symbol) => Some(MemorySummaryBase::Global(*symbol)),
                MemorySummaryBase::Parameter(index) => args
                    .get(*index)
                    .and_then(|argument| operand_summary_base(argument, &parameters)),
            };
            let Some(actual_base) = actual_base else {
                if access.read || access.write {
                    summary.unknown_memory = true;
                }
                continue;
            };
            let caller_access = summary.accesses.entry(actual_base).or_default();
            caller_access.read |= access.read;
            caller_access.write |= access.write;
            if access.must_write {
                block_writes[block_id.raw() as usize].insert(actual_base);
            }
        }
    }

    let must_writes = must_write_on_every_return(function, &block_writes);
    for base in must_writes {
        summary.accesses.entry(base).or_default().must_write = true;
    }
    summary
}

fn summarize_runtime_or_unknown_call(
    summary: &mut FunctionMemorySummary,
    symbols: &SymbolTable,
    callee: SymbolId,
    args: &[Operand],
    parameters: &BTreeMap<LocalId, usize>,
) {
    let Some(symbol) = symbols.get(callee) else {
        summary.unknown_global = true;
        summary.unknown_memory = true;
        return;
    };
    if symbol.kind != SymbolKind::RuntimeFunction {
        summary.unknown_global = true;
        summary.unknown_memory = true;
        return;
    }
    let Some(signature) = &symbol.signature else {
        summary.unknown_memory = true;
        return;
    };
    for (index, parameter) in signature.params.iter().enumerate() {
        if !parameter.is_pointer() {
            continue;
        }
        let Some(base) = args
            .get(index)
            .and_then(|argument| operand_summary_base(argument, parameters))
        else {
            summary.unknown_memory = true;
            continue;
        };
        let access = summary.accesses.entry(base).or_default();
        access.read = true;
        access.write = true;
    }
}

fn pointer_parameters(function: &MirFunction) -> BTreeMap<LocalId, usize> {
    function
        .locals
        .iter()
        .filter(|(_, local)| local.kind == LocalKind::Param)
        .enumerate()
        .filter_map(|(index, (local, declaration))| {
            matches!(declaration.ty, crate::mir::MirType::Pointer { .. }).then_some((local, index))
        })
        .collect()
}

fn summary_base(place: &Place, parameters: &BTreeMap<LocalId, usize>) -> Option<MemorySummaryBase> {
    match place {
        Place::Global(symbol) => Some(MemorySummaryBase::Global(*symbol)),
        Place::Deref(local) => parameters
            .get(local)
            .copied()
            .map(MemorySummaryBase::Parameter),
        Place::Index { base, .. } | Place::PointerIndex { base, .. } => {
            summary_base(base, parameters)
        }
        Place::Local(_) => None,
    }
}

fn operand_summary_base(
    operand: &Operand,
    parameters: &BTreeMap<LocalId, usize>,
) -> Option<MemorySummaryBase> {
    match operand {
        Operand::Copy(place) | Operand::Move(place) => match place.as_ref() {
            Place::Local(local) => parameters
                .get(local)
                .copied()
                .map(MemorySummaryBase::Parameter),
            other => summary_base(other, parameters),
        },
        Operand::Const(_) => None,
    }
}

fn must_write_on_every_return(
    function: &MirFunction,
    block_writes: &[BTreeSet<MemorySummaryBase>],
) -> BTreeSet<MemorySummaryBase> {
    let cfg = super::Cfg::new(function);
    let universe = block_writes
        .iter()
        .flat_map(|writes| writes.iter().copied())
        .collect::<BTreeSet<_>>();
    if universe.is_empty() {
        return BTreeSet::new();
    }
    let mut reachable = vec![false; function.blocks.len()];
    let mut worklist = vec![function.entry];
    while let Some(block) = worklist.pop() {
        let index = block.raw() as usize;
        if reachable.get(index).copied().unwrap_or(true) {
            continue;
        }
        reachable[index] = true;
        worklist.extend(cfg.successors(block).iter().copied());
    }

    let mut must_in = vec![universe.clone(); function.blocks.len()];
    let mut must_out = vec![universe.clone(); function.blocks.len()];
    must_in[function.entry.raw() as usize].clear();
    loop {
        let before = must_out.clone();
        for (block_id, _) in function.blocks.iter() {
            let index = block_id.raw() as usize;
            if !reachable[index] {
                continue;
            }
            let incoming = if block_id == function.entry {
                BTreeSet::new()
            } else {
                let predecessors = cfg
                    .predecessors(block_id)
                    .iter()
                    .copied()
                    .filter(|predecessor| reachable[predecessor.raw() as usize])
                    .collect::<Vec<_>>();
                let Some((first, rest)) = predecessors.split_first() else {
                    continue;
                };
                let mut intersection = must_out[first.raw() as usize].clone();
                for predecessor in rest {
                    intersection.retain(|base| must_out[predecessor.raw() as usize].contains(base));
                }
                intersection
            };
            must_in[index] = incoming.clone();
            let mut outgoing = incoming;
            outgoing.extend(block_writes[index].iter().copied());
            must_out[index] = outgoing;
        }
        if must_out == before {
            break;
        }
    }

    let mut returns = function
        .blocks
        .iter()
        .filter(|(block, data)| {
            reachable[block.raw() as usize] && matches!(data.terminator, Terminator::Return(_))
        })
        .map(|(block, _)| must_out[block.raw() as usize].clone());
    let Some(mut result) = returns.next() else {
        return BTreeSet::new();
    };
    for written in returns {
        result.retain(|base| written.contains(base));
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn symbol_by_name(program: &MirProgram, name: &str) -> Option<SymbolId> {
        program
            .symbols
            .iter()
            .find_map(|(id, symbol)| (symbol.name == name).then_some(id))
    }

    #[test]
    fn summary_tracks_global_read_write_must_write_and_call_propagation() {
        let program = match crate::build_mir(
            r#"
int always_written;
int maybe_written;

void leaf(int select) {
    if (select) {
        always_written = 1;
    } else {
        always_written = 2;
    }
    if (select) {
        maybe_written = maybe_written + 1;
    }
}

void wrapper(int select) {
    leaf(select);
}
"#,
        ) {
            Ok(program) => program,
            Err(error) => panic!("{error}"),
        };
        let analysis = FunctionMemorySummaryAnalysis::new(&program);
        let always_written = symbol_by_name(&program, "always_written").unwrap();
        let maybe_written = symbol_by_name(&program, "maybe_written").unwrap();
        let wrapper = symbol_by_name(&program, "wrapper").unwrap();
        let summary = analysis.get(wrapper).unwrap();

        let always = summary.access(MemorySummaryBase::Global(always_written));
        assert!(always.write);
        assert!(always.must_write);
        let maybe = summary.access(MemorySummaryBase::Global(maybe_written));
        assert!(maybe.read);
        assert!(maybe.write);
        assert!(!maybe.must_write);
    }

    #[test]
    fn summary_keeps_pointer_parameter_effects_separate_from_globals() {
        let program = match crate::build_mir(
            r#"
int untouched;

void copy_one(int unused, int values[]) {
    values[1] = values[0];
}
"#,
        ) {
            Ok(program) => program,
            Err(error) => panic!("{error}"),
        };
        let analysis = FunctionMemorySummaryAnalysis::new(&program);
        let copy_one = symbol_by_name(&program, "copy_one").unwrap();
        let untouched = symbol_by_name(&program, "untouched").unwrap();
        let summary = analysis.get(copy_one).unwrap();
        let parameter = summary.access(MemorySummaryBase::Parameter(1));

        assert!(parameter.read);
        assert!(parameter.write);
        assert!(!summary.may_read_global(untouched));
        assert!(!summary.may_write_global(untouched));
    }

    #[test]
    fn scalar_runtime_calls_do_not_clobber_source_globals() {
        let program = match crate::build_mir(
            r#"
int observed;
int untouched;

void observe() {
    putint(observed);
}
"#,
        ) {
            Ok(program) => program,
            Err(error) => panic!("{error}"),
        };
        let analysis = FunctionMemorySummaryAnalysis::new(&program);
        let observe = symbol_by_name(&program, "observe").unwrap();
        let observed = symbol_by_name(&program, "observed").unwrap();
        let untouched = symbol_by_name(&program, "untouched").unwrap();
        let summary = analysis.get(observe).unwrap();

        assert!(summary.may_read_global(observed));
        assert!(!summary.may_write_global(observed));
        assert!(!summary.may_read_global(untouched));
        assert!(!summary.may_write_global(untouched));
    }

    #[test]
    fn unresolved_pointer_effects_may_alias_any_global() {
        let program = match crate::build_mir(
            r#"
int scalar;
int values[1];

void write_one(int output[]) {
    output[0] = 1;
}

void wrapper() {
    write_one(values);
}
"#,
        ) {
            Ok(program) => program,
            Err(error) => panic!("{error}"),
        };
        let analysis = FunctionMemorySummaryAnalysis::new(&program);
        let scalar = symbol_by_name(&program, "scalar").unwrap();
        let wrapper = symbol_by_name(&program, "wrapper").unwrap();
        let summary = analysis.get(wrapper).unwrap();

        assert!(summary.may_read_global(scalar));
        assert!(summary.may_write_global(scalar));
    }
}
