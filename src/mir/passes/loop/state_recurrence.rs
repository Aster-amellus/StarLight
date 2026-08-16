use std::collections::{BTreeMap, HashSet};

use crate::error::CompileError;
use crate::hir::symbol::{SymbolId, SymbolKind, empty_symbol};
use crate::hir::tree::GlobalInit;
use crate::hir::{ArrayType, HirType, ScalarType};
use crate::mir::analysis::alias::MemoryKey;
use crate::mir::analysis::loop_transition::{
    LinearTransition, LoopTransition, LoopTransitionSet, StateKey,
};
use crate::mir::analysis::range::IntRangeFact;
use crate::mir::core::expr::{
    assign_i32_binary, const_i32, copied_local, copy_local, local_address_is_taken,
    local_is_plain_scalar, operand_const_i32,
};
use crate::mir::core::loop_facts::{
    LoopEliminationContract, LoopValueContract, local_defined_in_blocks, loop_local_def_counts,
};
use crate::mir::core::loop_shape::{CountedLoop, LoopConditionForm, LoopSimplifyForm};
use crate::mir::core::scalar_transfer::ScalarReplayPolicy;
use crate::mir::core::visit::visit_statement_use_locals;
use crate::mir::pass_manager::{MirPassContext, PassOutcome, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::{PassCounters, rejection_reasons};
use crate::mir::passes::framework::{AnalysisSnapshot, AnalysisUsage, ChangeSet, PassInfo};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalId, MirBinaryOp, MirFunction, MirGlobal, MirObjectType,
    MirProgram, MirType, Operand, Place, Rvalue, Statement, Terminator,
};

const MIN_REMAINING_ITERATIONS: i64 = 4;
const MIN_LINEAR_ITERATIONS: i32 = 64;

/// Collapses an exact scalar-global modular recurrence after its first update.
///
/// SCEV supplies loop control; LoopTransition and MemorySSA supply the state
/// equation and isolation proof. Keeping the first update preserves wrapping
/// i32 addition for an arbitrary entry value.
pub struct LoopStateRecurrence;
pub(crate) struct LoopMemoryStateRecurrence;
pub(crate) struct LoopLinearStateRecurrence;

#[derive(Clone, Copy)]
enum RecurrenceMode {
    All,
    Memory,
    Linear,
}

impl MirPass for LoopStateRecurrence {
    fn info(&self) -> PassInfo {
        recurrence_pass_info()
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        run_recurrences(program, ctx, RecurrenceMode::All)
    }
}

impl MirPass for LoopMemoryStateRecurrence {
    fn info(&self) -> PassInfo {
        recurrence_pass_info()
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        run_recurrences(program, ctx, RecurrenceMode::Memory)
    }
}

impl MirPass for LoopLinearStateRecurrence {
    fn info(&self) -> PassInfo {
        recurrence_pass_info()
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        run_recurrences(program, ctx, RecurrenceMode::Linear)
    }
}

fn recurrence_pass_info() -> PassInfo {
    PassInfo::disabled_by(
        "loop-state-recurrence",
        "STARLIGHT_DISABLE_LOOP_STATE_RECURRENCE",
    )
}

fn run_recurrences(
    program: &mut MirProgram,
    ctx: &mut MirPassContext,
    mode: RecurrenceMode,
) -> Result<PreservedAnalyses, CompileError> {
    let usage = match mode {
        RecurrenceMode::Linear => AnalysisUsage::scev_loops(),
        RecurrenceMode::All | RecurrenceMode::Memory => AnalysisUsage {
            alias: true,
            range: true,
            memory: true,
            ..AnalysisUsage::scev_loops()
        },
    };
    let globals = match mode {
        RecurrenceMode::Linear => Vec::new(),
        RecurrenceMode::All | RecurrenceMode::Memory => program.globals.clone(),
    };
    let mut snapshots = BTreeMap::new();
    for function in &program.functions {
        if matches!(mode, RecurrenceMode::Linear) && !may_have_linear_transition(function) {
            continue;
        }
        snapshots.insert(function.symbol, ctx.snapshot_function(function, usage));
    }

    let mut counters = PassCounters::default();
    let mut linear_by_function = BTreeMap::new();
    let mut transitions = BTreeMap::<Vec<i32>, LinearTransition>::new();
    if matches!(mode, RecurrenceMode::All | RecurrenceMode::Linear) {
        for function in &program.functions {
            let Some(analyses) = snapshots.get(&function.symbol) else {
                continue;
            };
            let candidates = analyze_linear_candidates(function, analyses, &mut counters)?;
            for candidate in &candidates {
                transitions
                    .entry(candidate.transition.table_key())
                    .or_insert_with(|| candidate.transition.clone());
            }
            if !candidates.is_empty() {
                linear_by_function.insert(function.symbol, candidates);
            }
        }
    }

    let mut table_symbols = BTreeMap::new();
    for (index, (key, transition)) in transitions.into_iter().enumerate() {
        let symbol = install_linear_transition_table(program, index, &transition)?;
        table_symbols.insert(key, symbol);
    }

    let tables_added = !table_symbols.is_empty();
    let mut changes = BTreeMap::new();
    for function in &mut program.functions {
        let linear_change = if let Some(candidates) = linear_by_function.remove(&function.symbol) {
            for candidate in candidates {
                let table = table_symbols
                    .get(&candidate.transition.table_key())
                    .copied()
                    .ok_or_else(|| {
                        CompileError::new("internal error: missing linear-transition power table")
                    })?;
                apply_linear_candidate(function, &candidate, table)?;
                counters.inc("linear_summaries");
                counters.inc("eliminated_backedges");
            }
            ChangeSet::cfg()
                .union(ChangeSet::scalar_values())
                .union(ChangeSet::address_values())
                .union(ChangeSet::memory())
                .union(ChangeSet::locals())
        } else {
            ChangeSet::none()
        };
        let memory_change = if matches!(mode, RecurrenceMode::All | RecurrenceMode::Memory)
            && linear_change.is_empty()
        {
            let Some(analyses) = snapshots.get(&function.symbol) else {
                return Err(CompileError::new(
                    "internal error: missing state-recurrence analysis snapshot",
                ));
            };
            optimize_function(function, &globals, analyses, &mut counters)?
        } else {
            ChangeSet::none()
        };
        let change = linear_change.union(memory_change);
        if !change.is_empty() {
            changes.insert(function.symbol, change);
        }
    }

    counters.record(recurrence_pass_info().name, ctx);
    if tables_added {
        Ok(PassOutcome::program(ChangeSet::all()))
    } else {
        Ok(PassOutcome::functions(changes))
    }
}

fn may_have_linear_transition(function: &MirFunction) -> bool {
    function.blocks.iter().any(|(_, block)| {
        if !matches!(block.terminator, Terminator::Goto(_)) {
            return false;
        }
        let mut definitions = HashSet::new();
        let mut entry_uses = HashSet::new();
        for statement in &block.statements {
            visit_statement_use_locals(statement, &mut |local| {
                if !definitions.contains(&local)
                    && local_is_plain_scalar(function, local, ScalarType::I32)
                {
                    entry_uses.insert(local);
                }
            });
            let Statement::Assign {
                place: Place::Local(local),
                ..
            } = statement
            else {
                continue;
            };
            if local_is_plain_scalar(function, *local, ScalarType::I32) {
                definitions.insert(*local);
            }
        }
        // PERF: A supported transition carries at least two state locals. Its
        // profitable form consumes both entry states, while the canonical
        // unit-step latch also consumes the old IV. Fewer than three locals
        // that are read before their latch definition leave at most one
        // state-dependent chain and are rejected by the summary cost gate.
        // This avoids rebuilding CFG/Dom/Loop/SCEV for functions that cannot
        // contain a profitable candidate; full legality is still proved by
        // `analyze_linear_candidates`.
        definitions.intersection(&entry_uses).take(3).count() == 3
    })
}

rejection_reasons! {
    #[derive(Debug, Clone, Copy)]
    enum Reject {
        Control => Capability, "rejected_control",
        State => Capability, "rejected_state",
        Memory => Capability, "rejected_memory",
        Boundary => Capability, "rejected_boundary",
        Domain => Capability, "rejected_domain",
        Trips => Profitability, "rejected_trips",
        Linear => Capability, "rejected_linear",
        LinearBound => Capability, "rejected_linear_bound",
        ChangingLinearBound => Capability, "rejected_changing_linear_bound",
        LinearTrips => Profitability, "rejected_linear_trips",
        Overlap => Capability, "rejected_linear_overlap",
    }
}

struct LinearCandidate {
    preheader: BasicBlockId,
    header: BasicBlockId,
    exit: BasicBlockId,
    control: CountedLoop,
    states: Vec<LocalId>,
    transition: LinearTransition,
    _boundary: LoopEliminationContract,
}

struct Candidate {
    preheader: BasicBlockId,
    header: BasicBlockId,
    body: BasicBlockId,
    exit: BasicBlockId,
    guard: Statement,
    control: CountedLoop,
    recurrence: ModularRecurrence,
}

struct ModularRecurrence {
    transition: LoopTransition,
    increment: i32,
    modulus: i32,
}

fn analyze_linear_candidates(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    counters: &mut PassCounters,
) -> Result<Vec<LinearCandidate>, CompileError> {
    let mut candidates = Vec::new();
    let mut occupied = HashSet::new();
    for natural_loop in &analyses.loops().loops {
        let Some(control) = analyses.counted_loop(function, natural_loop) else {
            continue;
        };
        let Some(form) = LoopSimplifyForm::analyze(function, analyses.cfg(), natural_loop) else {
            continue;
        };
        if !control.has_single_latch_body(function, natural_loop, &form)
            || control.condition_form != LoopConditionForm::Direct
            || control.comparison != control.condition
            || !control.has_exact_forward_lt_guard()
            || !control.has_zero_start_unit_step()
            || !function.blocks.get(control.preheader).is_some_and(
                |preheader| matches!(preheader.terminator, Terminator::Goto(target) if target == control.header),
            )
        {
            continue;
        }

        let contract = LoopValueContract::analyze(function, analyses.cfg(), &form)?;
        let mut states = contract
            .carried()
            .iter()
            .copied()
            .filter(|local| {
                *local != control.induction
                    && *local != control.condition
                    && *local != control.comparison
            })
            .collect::<Vec<_>>();
        states.sort_by_key(|local| local.raw());
        states.dedup();
        counters.inc("linear_candidates_seen");
        if !linear_bound_is_stable(function, natural_loop, &control, counters) {
            continue;
        }
        let Some(transitions) =
            LoopTransitionSet::analyze_local_block(function, control.latch, states.iter().copied())
        else {
            continue;
        };
        let Some(transition) = LinearTransition::analyze(&transitions) else {
            counters.reject(Reject::Linear);
            continue;
        };

        if operand_const_i32(&control.bound).is_some_and(|bound| bound < MIN_LINEAR_ITERATIONS) {
            counters.reject(Reject::LinearTrips);
            continue;
        }
        let boundary = match contract.elimination_contract(|local| {
            states.binary_search(&local).is_ok()
                || local == control.induction
                || local == control.condition
                || local == control.comparison
        }) {
            Ok(boundary) => boundary,
            Err(_) => {
                counters.reject(Reject::Boundary);
                continue;
            }
        };
        if natural_loop
            .blocks
            .iter()
            .any(|block| occupied.contains(block))
        {
            counters.reject(Reject::Overlap);
            continue;
        }
        occupied.extend(natural_loop.blocks.iter().copied());
        candidates.push(LinearCandidate {
            preheader: control.preheader,
            header: control.header,
            exit: control.exit,
            control,
            states,
            transition,
            _boundary: boundary,
        });
    }
    Ok(candidates)
}

fn linear_bound_is_stable(
    function: &MirFunction,
    natural_loop: &crate::mir::analysis::NaturalLoop,
    control: &CountedLoop,
    counters: &mut PassCounters,
) -> bool {
    // Invariant: the closed-form rewrite snapshots `bound` outside the loop,
    // so every original header test must observe that same value. A constant
    // proves this directly; a copied local must have neither an in-loop
    // definition nor an exposed address through which it could be changed.
    if operand_const_i32(&control.bound).is_some() {
        return true;
    }
    let Some(bound) = copied_local(&control.bound) else {
        counters.reject(Reject::LinearBound);
        return false;
    };
    let loop_blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
    if local_defined_in_blocks(function, &loop_blocks, bound)
        || local_address_is_taken(function, bound)
    {
        counters.reject(Reject::ChangingLinearBound);
        return false;
    }
    true
}

fn install_linear_transition_table(
    program: &mut MirProgram,
    requested_index: usize,
    transition: &LinearTransition,
) -> Result<SymbolId, CompileError> {
    let words = transition.power_table_words();
    let word_count = words.len();
    if word_count == 0 {
        return Err(CompileError::new(
            "internal error: empty linear-transition power table",
        ));
    }
    let names = program
        .symbols
        .iter()
        .map(|(_, symbol)| symbol.name.as_str())
        .collect::<HashSet<_>>();
    let mut index = requested_index;
    let name = loop {
        let name = format!("__starlight_linear_transition_{index}");
        if !names.contains(name.as_str()) {
            break name;
        }
        index = index.checked_add(1).ok_or_else(|| {
            CompileError::new("internal error: exhausted linear-transition symbol names")
        })?;
    };
    let mut symbol = empty_symbol(name, SymbolKind::GlobalObject, HirType::I32);
    symbol.array = Some(ArrayType::new(ScalarType::I32, vec![word_count]));
    symbol.is_const = true;
    let symbol = program.symbols.alloc(symbol);
    program.globals.push(MirGlobal {
        symbol,
        ty: MirType::I32,
        object: Some(MirObjectType {
            element: ScalarType::I32,
            dims: vec![word_count],
            layout: None,
        }),
        layout: None,
        init: GlobalInit::ConstWords(words),
        compiler_internal: true,
    });
    Ok(symbol)
}

fn apply_linear_candidate(
    function: &mut MirFunction,
    candidate: &LinearCandidate,
    table: SymbolId,
) -> Result<(), CompileError> {
    let preheader_valid = function.blocks.get(candidate.preheader).is_some_and(
        |preheader| matches!(preheader.terminator, Terminator::Goto(target) if target == candidate.header),
    );
    let header_valid = function.blocks.get(candidate.header).is_some_and(|header| {
        matches!(
            header.terminator,
            Terminator::SwitchBool {
                false_target,
                true_target,
                ..
            } if false_target == candidate.exit && true_target == candidate.control.body
        )
    });
    if !preheader_valid || !header_valid {
        return Err(CompileError::new(
            "internal error: linear-transition control changed before rewrite",
        ));
    }

    let [
        setup,
        bit_header,
        apply,
        shift,
        advance,
        finish,
        scalar_exit,
    ] = function.next_block_ids::<7>().ok_or_else(|| {
        CompileError::new("internal error: exhausted linear-transition block ids")
    })?;
    let remaining = function.push_named_temp("linear.remaining", MirType::I32);
    let profitable = function.push_named_temp("linear.profitable", MirType::I32);
    let bit = function.push_named_temp("linear.bit", MirType::I32);
    let table_pointer = function.push_named_temp(
        "linear.table_pointer",
        MirType::Pointer {
            pointee: ScalarType::I32,
        },
    );
    let coefficient_pointer = function.push_named_temp(
        "linear.coefficient_pointer",
        MirType::Pointer {
            pointee: ScalarType::I32,
        },
    );
    let coefficient = function.push_named_temp("linear.coefficient", MirType::I32);
    let product = function.push_named_temp("linear.product", MirType::I32);
    let accumulator = function.push_named_temp("linear.accumulator", MirType::I32);
    let nonzero = function.push_named_temp("linear.nonzero", MirType::I32);
    let next = candidate
        .states
        .iter()
        .map(|_| function.push_named_temp("linear.next", MirType::I32))
        .collect::<Vec<_>>();

    let preheader = function
        .blocks
        .get_mut(candidate.preheader)
        .ok_or_else(|| {
            CompileError::new("internal error: linear-transition preheader disappeared")
        })?;
    preheader.statements.extend([
        assign_i32_binary(
            remaining,
            MirBinaryOp::Sub,
            candidate.control.bound.clone(),
            copy_local(candidate.control.induction),
        ),
        assign_i32_binary(
            profitable,
            MirBinaryOp::Ge,
            copy_local(remaining),
            const_i32(MIN_LINEAR_ITERATIONS),
        ),
    ]);
    preheader.terminator = Terminator::SwitchBool {
        discr: copy_local(profitable),
        false_target: candidate.header,
        true_target: setup,
    };

    let header = function
        .blocks
        .get_mut(candidate.header)
        .ok_or_else(|| CompileError::new("internal error: linear-transition header disappeared"))?;
    let Terminator::SwitchBool { false_target, .. } = &mut header.terminator else {
        return Err(CompileError::new(
            "internal error: validated linear-transition header changed",
        ));
    };
    *false_target = scalar_exit;

    let setup_statements = vec![Statement::Assign {
        place: Place::Local(table_pointer),
        rvalue: Rvalue::AddressOf(Place::Global(table)),
    }];
    let bit_statements = vec![assign_i32_binary(
        bit,
        MirBinaryOp::BitAnd,
        copy_local(remaining),
        const_i32(1),
    )];
    let mut apply_statements = Vec::new();
    let dimension = candidate.transition.dimension();
    let row_words = dimension + 1;
    for (row, destination) in next.iter().copied().enumerate() {
        apply_statements.push(Statement::Assign {
            place: Place::Local(accumulator),
            rvalue: Rvalue::Use(const_i32(0)),
        });
        for (column, state) in candidate.states.iter().copied().enumerate() {
            let offset = linear_coefficient_offset(row, row_words, column)?;
            apply_statements.extend([
                Statement::Assign {
                    place: Place::Local(coefficient_pointer),
                    rvalue: Rvalue::AddressOf(linear_table_word(table_pointer, offset)),
                },
                Statement::Assign {
                    place: Place::Local(coefficient),
                    rvalue: Rvalue::Use(Operand::Copy(Box::new(Place::Deref(coefficient_pointer)))),
                },
                assign_i32_binary(
                    product,
                    MirBinaryOp::Mul,
                    copy_local(coefficient),
                    copy_local(state),
                ),
                assign_i32_binary(
                    accumulator,
                    MirBinaryOp::Add,
                    copy_local(accumulator),
                    copy_local(product),
                ),
            ]);
        }
        let constant_offset = linear_coefficient_offset(row, row_words, dimension)?;
        apply_statements.extend([
            Statement::Assign {
                place: Place::Local(coefficient_pointer),
                rvalue: Rvalue::AddressOf(linear_table_word(table_pointer, constant_offset)),
            },
            Statement::Assign {
                place: Place::Local(coefficient),
                rvalue: Rvalue::Use(Operand::Copy(Box::new(Place::Deref(coefficient_pointer)))),
            },
            assign_i32_binary(
                destination,
                MirBinaryOp::Add,
                copy_local(accumulator),
                copy_local(coefficient),
            ),
        ]);
    }
    apply_statements.extend(
        candidate
            .states
            .iter()
            .copied()
            .zip(next.iter().copied())
            .map(|(state, next)| Statement::Assign {
                place: Place::Local(state),
                rvalue: Rvalue::Use(copy_local(next)),
            }),
    );

    let shift_statements = vec![
        assign_i32_binary(
            remaining,
            MirBinaryOp::Shr,
            copy_local(remaining),
            const_i32(1),
        ),
        assign_i32_binary(
            nonzero,
            MirBinaryOp::Ne,
            copy_local(remaining),
            const_i32(0),
        ),
    ];
    let table_step = dimension
        .checked_mul(row_words)
        .and_then(|words| i32::try_from(words).ok())
        .ok_or_else(|| {
            CompileError::new("internal error: linear-transition table step overflow")
        })?;
    let advance_statements = vec![Statement::Assign {
        place: Place::Local(table_pointer),
        rvalue: Rvalue::AddressOf(linear_table_word(table_pointer, table_step)),
    }];
    let finish_statements = vec![
        Statement::Assign {
            place: Place::Local(candidate.control.induction),
            rvalue: Rvalue::Use(candidate.control.bound.clone()),
        },
        Statement::Assign {
            place: Place::Local(candidate.control.condition),
            rvalue: Rvalue::Use(const_i32(0)),
        },
    ];

    // PERF: Above 64 iterations, a dimension-N recurrence executes one
    // N-by-(N+1) matrix-vector product per set trip-count bit instead of one
    // dependent scalar chain per original iteration. Constant row offsets keep
    // one coefficient live at a time without a dependent address increment
    // after every load; the scalar loop remains the exact short-trip fallback.
    let blocks = [
        BasicBlock::goto(setup_statements, bit_header),
        BasicBlock::switch_bool(bit_statements, copy_local(bit), shift, apply),
        BasicBlock::goto(apply_statements, shift),
        BasicBlock::switch_bool(shift_statements, copy_local(nonzero), finish, advance),
        BasicBlock::goto(advance_statements, bit_header),
        BasicBlock::goto(finish_statements, candidate.exit),
        BasicBlock::goto(Vec::new(), candidate.exit),
    ];
    for (expected, block) in [
        setup,
        bit_header,
        apply,
        shift,
        advance,
        finish,
        scalar_exit,
    ]
    .into_iter()
    .zip(blocks)
    {
        if function.blocks.push(block) != expected {
            return Err(CompileError::new(
                "internal error: linear-transition block id changed",
            ));
        }
    }
    Ok(())
}

fn linear_table_word(pointer: LocalId, offset: i32) -> Place {
    Place::Index {
        base: Box::new(Place::Deref(pointer)),
        index: const_i32(offset),
        stride: 1,
        element: ScalarType::I32,
    }
}

fn linear_coefficient_offset(
    row: usize,
    row_words: usize,
    column: usize,
) -> Result<i32, CompileError> {
    row.checked_mul(row_words)
        .and_then(|offset| offset.checked_add(column))
        .and_then(|offset| i32::try_from(offset).ok())
        .ok_or_else(|| CompileError::new("internal error: linear-transition offset overflow"))
}

fn optimize_function(
    function: &mut MirFunction,
    globals: &[MirGlobal],
    analyses: &AnalysisSnapshot,
    counters: &mut PassCounters,
) -> Result<ChangeSet, CompileError> {
    if !analyses.memory().is_complete() {
        counters.reject(Reject::Memory);
        return Ok(ChangeSet::none());
    }
    for natural_loop in &analyses.loops().loops {
        counters.inc("loops_seen");
        let Some(control) = analyses.counted_loop(function, natural_loop) else {
            counters.reject(Reject::Control);
            continue;
        };
        let Some(form) = LoopSimplifyForm::analyze(function, analyses.cfg(), natural_loop) else {
            counters.reject(Reject::Boundary);
            continue;
        };
        if !control.has_single_latch_body(function, natural_loop, &form)
            || control.condition_form != LoopConditionForm::Direct
            || control.comparison != control.condition
            || !control.has_exact_forward_lt_guard()
            || !control.has_zero_start_unit_step()
        {
            counters.reject(Reject::Control);
            continue;
        }
        let Some(header) = function.blocks.get(control.header) else {
            counters.reject(Reject::Control);
            continue;
        };
        let [guard] = header.statements.as_slice() else {
            counters.reject(Reject::Control);
            continue;
        };

        for transitions in
            LoopTransitionSet::analyze_memory_block(function, control.latch, analyses.alias())
        {
            let Some(recurrence) = match_modular_recurrence(transitions) else {
                continue;
            };
            counters.inc("candidates_seen");
            let candidate = Candidate {
                preheader: control.preheader,
                header: control.header,
                body: control.body,
                exit: control.exit,
                guard: guard.clone(),
                control: control.clone(),
                recurrence,
            };
            match prove_candidate(function, globals, analyses, natural_loop, &form, &candidate) {
                Ok(boundary) => {
                    apply_candidate(function, &candidate, boundary)?;
                    counters.inc("collapsed_loops");
                    counters.inc("eliminated_backedges");
                    return Ok(ChangeSet::cfg().union(ChangeSet::memory()));
                }
                Err(reason) => counters.reject(reason),
            }
        }
    }
    Ok(ChangeSet::none())
}

fn match_modular_recurrence(transitions: LoopTransitionSet) -> Option<ModularRecurrence> {
    let transition = transitions.into_memory_transition()?;
    let StateKey::Memory(MemoryKey::Global(_)) = transition.state() else {
        return None;
    };
    let (dividend, modulus) = transition.binary(transition.root(), MirBinaryOp::Rem)?;
    let modulus = transition.constant(modulus)?;
    let (lhs, rhs) = transition.binary(dividend, MirBinaryOp::Add)?;
    let increment = match (
        transition.is_state_input(lhs),
        transition.constant(rhs),
        transition.constant(lhs),
        transition.is_state_input(rhs),
    ) {
        (true, Some(increment), _, _) | (_, _, Some(increment), true) => increment,
        _ => return None,
    };
    Some(ModularRecurrence {
        transition,
        increment,
        modulus,
    })
}

fn prove_candidate(
    function: &MirFunction,
    globals: &[MirGlobal],
    analyses: &AnalysisSnapshot,
    natural_loop: &crate::mir::analysis::NaturalLoop,
    form: &LoopSimplifyForm,
    candidate: &Candidate,
) -> Result<LoopEliminationContract, Reject> {
    let recurrence = &candidate.recurrence;
    let transition = &recurrence.transition;
    let loop_blocks = natural_loop.blocks.iter().copied().collect();
    let loop_def_counts =
        loop_local_def_counts(function, &loop_blocks).map_err(|_| Reject::Control)?;
    let bound_local = match &candidate.control.bound {
        Operand::Const(crate::hir::ConstValue::I32(_)) => None,
        bound => Some(copied_local(bound).ok_or(Reject::Control)?),
    };
    if recurrence.increment <= 0
        || recurrence.modulus <= 1
        || recurrence.increment >= recurrence.modulus
        || transition.result() == candidate.control.induction
        || transition.result() == candidate.control.condition
        || bound_local == Some(transition.result())
        || bound_local.is_some_and(|local| {
            loop_def_counts.contains_key(&local) || local_address_is_taken(function, local)
        })
    {
        return Err(Reject::State);
    }
    let Place::Global(symbol) = transition.write_place() else {
        return Err(Reject::State);
    };
    if !globals.iter().any(|global| {
        global.symbol == *symbol
            && global.object.is_none()
            && global.ty.scalar() == Some(ScalarType::I32)
    }) {
        return Err(Reject::State);
    }
    let body = function.blocks.get(candidate.body).ok_or(Reject::Control)?;
    if body.statements[transition.write_statement() + 1..]
        .iter()
        .any(|statement| !is_total_local_i32_assignment(function, statement))
    {
        return Err(Reject::State);
    }

    if !transition.has_isolated_memory_state(analyses.memory(), natural_loop) {
        return Err(Reject::Memory);
    }

    let contract =
        LoopValueContract::analyze(function, analyses.cfg(), form).map_err(|_| Reject::Boundary)?;
    let boundary = contract
        .elimination_contract(|_| false)
        .map_err(|_| Reject::Boundary)?;

    let IntRangeFact::Range {
        max: upper_bound, ..
    } = analyses
        .range()
        .in_state(candidate.header)
        .map(|state| state.operand_fact(&candidate.control.bound))
        .unwrap_or(IntRangeFact::Unknown)
    else {
        return Err(Reject::Domain);
    };
    let max_remaining = i64::from(upper_bound) - 1;
    if max_remaining < MIN_REMAINING_ITERATIONS {
        return Err(Reject::Trips);
    }
    let max_delta = max_remaining
        .checked_mul(i64::from(recurrence.increment))
        .ok_or(Reject::Domain)?;
    let per_step_max = i64::from(recurrence.modulus - 1)
        .checked_add(i64::from(recurrence.increment))
        .ok_or(Reject::Domain)?;
    let aggregate_max = i64::from(recurrence.modulus - 1)
        .checked_add(max_delta)
        .ok_or(Reject::Domain)?;
    if max_remaining > i64::from(i32::MAX)
        || max_delta > i64::from(i32::MAX)
        || per_step_max > i64::from(i32::MAX)
        || aggregate_max > i64::from(i32::MAX)
    {
        return Err(Reject::Domain);
    }
    Ok(boundary)
}

fn is_total_local_i32_assignment(function: &MirFunction, statement: &Statement) -> bool {
    let Statement::Assign {
        place: Place::Local(local),
        rvalue,
    } = statement
    else {
        return false;
    };
    function
        .locals
        .get(*local)
        .is_some_and(|decl| decl.ty == MirType::I32)
        && ScalarReplayPolicy::DirectCopy.accepts_rvalue(rvalue)
}

fn apply_candidate(
    function: &mut MirFunction,
    candidate: &Candidate,
    _boundary: LoopEliminationContract,
) -> Result<(), CompileError> {
    let summary = function.blocks.next_id();
    let recurrence = &candidate.recurrence;
    let transition = &recurrence.transition;
    let preheader_valid = function.blocks.get(candidate.preheader).is_some_and(
        |preheader| matches!(preheader.terminator, Terminator::Goto(target) if target == candidate.header),
    );
    let header_valid = function.blocks.get(candidate.header).is_some_and(|header| {
        matches!(
            header.terminator,
            Terminator::SwitchBool {
                false_target,
                true_target,
                ..
            } if false_target == candidate.exit && true_target == candidate.body
        )
    });
    if !preheader_valid || !header_valid {
        return Err(CompileError::new(
            "internal error: state-recurrence control changed before rewrite",
        ));
    }
    let state = Operand::Copy(Box::new(transition.write_place().clone()));
    let statements = vec![
        assign_i32_binary(
            transition.result(),
            MirBinaryOp::Sub,
            candidate.control.bound.clone(),
            copy_local(candidate.control.induction),
        ),
        assign_i32_binary(
            transition.result(),
            MirBinaryOp::Mul,
            copy_local(transition.result()),
            const_i32(recurrence.increment),
        ),
        assign_i32_binary(
            transition.result(),
            MirBinaryOp::Add,
            state,
            copy_local(transition.result()),
        ),
        assign_i32_binary(
            transition.result(),
            MirBinaryOp::Rem,
            copy_local(transition.result()),
            const_i32(recurrence.modulus),
        ),
        Statement::Assign {
            place: transition.write_place().clone(),
            rvalue: Rvalue::Use(copy_local(transition.result())),
        },
    ];

    let preheader = function
        .blocks
        .get_mut(candidate.preheader)
        .ok_or_else(|| {
            CompileError::new("internal error: state-recurrence preheader disappeared")
        })?;
    preheader.statements.push(candidate.guard.clone());
    preheader.terminator = Terminator::SwitchBool {
        discr: copy_local(candidate.control.condition),
        false_target: candidate.exit,
        true_target: candidate.body,
    };

    let header = function
        .blocks
        .get_mut(candidate.header)
        .ok_or_else(|| CompileError::new("internal error: state-recurrence header disappeared"))?;
    let Terminator::SwitchBool { true_target, .. } = &mut header.terminator else {
        return Err(CompileError::new(
            "internal error: validated state-recurrence header changed",
        ));
    };
    *true_target = summary;

    // PERF: The first iteration retains the original wrapping add/remainder.
    // Every later iteration is represented by this fixed five-statement
    // summary; conv2d's RNG loop removes up to 2046 global load/store/rem
    // iterations per generated element.
    let inserted = function
        .blocks
        .push(BasicBlock::goto(statements, candidate.exit));
    if inserted != summary {
        return Err(CompileError::new(
            "internal error: state-recurrence summary id changed",
        ));
    }
    Ok(())
}
