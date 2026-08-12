use std::collections::{BTreeMap, HashSet};

use crate::hir::{ConstValue, ScalarType};
use crate::mir::analysis::alias::{AliasFacts, MemoryBase, StaticObjectFacts};
use crate::mir::analysis::memory_ssa::{
    MemoryAccessKind, MemoryLocation, MemorySsaLite, ReachingMemoryDef,
};
use crate::mir::analysis::range::{IntRangeFact, RangeState};
use crate::mir::analysis::scev::ScevAnalysis;
use crate::mir::analysis::{Cfg, DominatorTree, LoopInfo, NaturalLoop};
use crate::mir::core::expr::{fold_binary_const, fold_unary_const, operand_local};
use crate::mir::core::loop_facts::{assigned_locals_in_blocks, i32_operand_is_loop_stable};
use crate::mir::core::loop_shape::{CountedLoop, analyze_counted_loop};
use crate::mir::core::visit::reaching_local_rvalue;
use crate::mir::{
    BasicBlockId, LocalId, MirFunction, MirType, Operand, Place, Rvalue, Statement, Terminator,
};

const MAX_OBJECT_ELEMENTS: usize = 128;
const MAX_INITIALIZER_TRIP_COUNT: usize = 128;
const MAX_INTERPRETER_STEPS: usize = 8_192;

/// Result of querying one load from a completely initialized small object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SmallObjectValueQuery {
    /// Every in-bounds index represented by the query has the same value.
    Constant(i32),
    /// The address is in bounds and stable, but the represented values differ.
    Dynamic,
    /// No complete initialization dominates this use.
    NotTracked,
    /// A potentially aliasing write separates initialization from this use.
    Clobbered,
    /// The address domain could not be proved finite and in bounds.
    UnknownDomain,
}

#[derive(Debug, Clone)]
struct ObjectValueFact {
    values: Vec<i32>,
    init_exit: BasicBlockId,
    base_stamp: ReachingMemoryDef,
    unknown_stamp: ReachingMemoryDef,
}

/// Bounded value facts for small aggregate objects initialized by exact loops.
///
/// This is deliberately a legality substrate rather than SROA: it retains no
/// speculative alias fact and answers a load only when complete initialization,
/// dominance, an in-bounds affine address, and MemorySSA epochs all agree.
#[derive(Debug, Clone, Default)]
pub(crate) struct SmallObjectValueAnalysis {
    facts: BTreeMap<MemoryBase, Vec<ObjectValueFact>>,
}

impl SmallObjectValueAnalysis {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        function: &MirFunction,
        objects: &StaticObjectFacts,
        cfg: &Cfg,
        dom: &DominatorTree,
        loops: &LoopInfo,
        scev: &ScevAnalysis,
        memory: &MemorySsaLite,
    ) -> Self {
        if !memory.is_complete() {
            return Self::default();
        }

        let mut analysis = Self::default();
        for natural_loop in &loops.loops {
            let Some(control) = analyze_counted_loop(function, cfg, natural_loop, scev) else {
                continue;
            };
            if !control.has_exact_forward_lt_guard() || !control.has_zero_start_unit_step() {
                continue;
            }
            let loop_blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
            let Some(assigned) = assigned_locals_in_blocks(function, &loop_blocks) else {
                continue;
            };
            // Invariant: the interpreter may replace the dynamic header with
            // a fixed trip count only when the compared bound cannot change
            // through either a direct definition or an exposed address.
            if !i32_operand_is_loop_stable(function, &control.bound, &assigned) {
                continue;
            }
            let Some(bound) = resolve_i32_constant(function, control.preheader, &control.bound)
            else {
                continue;
            };
            let Ok(trip_count) = usize::try_from(bound) else {
                continue;
            };
            if trip_count == 0 || trip_count > MAX_INITIALIZER_TRIP_COUNT {
                continue;
            }
            let Some(initialized) =
                simulate_initializer(function, objects, natural_loop, &control, trip_count)
            else {
                continue;
            };
            let Some(exit_state) = memory.in_state(control.exit) else {
                continue;
            };
            for (base, state) in initialized {
                let Some(values) = state.complete_values() else {
                    continue;
                };
                // The exit itself need not dominate unreachable scaffolding,
                // but every admitted query below must be dominated by it.
                if !dom.dominates(control.header, control.exit) {
                    continue;
                }
                analysis
                    .facts
                    .entry(base)
                    .or_default()
                    .push(ObjectValueFact {
                        values,
                        init_exit: control.exit,
                        base_stamp: exit_state.base(base),
                        unknown_stamp: exit_state.unknown(),
                    });
            }
        }
        analysis
    }

    pub(crate) fn object_count(&self) -> usize {
        self.facts.len()
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn query_place(
        &self,
        place: &Place,
        range: &RangeState,
        induction_domains: &BTreeMap<LocalId, (i32, i32)>,
        location: MemoryLocation,
        block: BasicBlockId,
        function: &MirFunction,
        objects: &StaticObjectFacts,
        alias: &AliasFacts,
        memory: &MemorySsaLite,
        dom: &DominatorTree,
    ) -> SmallObjectValueQuery {
        let base = alias.place_base(place);
        let Some(facts) = self.facts.get(&base) else {
            if syntactic_object_base(place).is_some_and(|base| self.facts.contains_key(&base)) {
                // Taking the object's address erased the precise provenance
                // required by MemorySSA. Report an alias barrier rather than
                // silently treating the complete initializer as absent.
                return SmallObjectValueQuery::Clobbered;
            }
            return SmallObjectValueQuery::NotTracked;
        };
        let Some(object) = objects.object(function, base) else {
            return SmallObjectValueQuery::NotTracked;
        };
        let Some((min, max)) = flat_index_range(place, range, induction_domains) else {
            return SmallObjectValueQuery::UnknownDomain;
        };
        if max >= object.element_count() {
            return SmallObjectValueQuery::UnknownDomain;
        }

        self.query_range(min, max, location, block, place, alias, memory, dom, facts)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn query_index(
        &self,
        base: MemoryBase,
        index: usize,
        original_place: &Place,
        location: MemoryLocation,
        block: BasicBlockId,
        alias: &AliasFacts,
        memory: &MemorySsaLite,
        dom: &DominatorTree,
    ) -> SmallObjectValueQuery {
        let Some(facts) = self.facts.get(&base) else {
            return SmallObjectValueQuery::NotTracked;
        };
        let original_base = alias.place_base(original_place);
        if original_base == base {
            return self.query_range(
                index,
                index,
                location,
                block,
                original_place,
                alias,
                memory,
                dom,
                facts,
            );
        }
        if original_base.is_precise()
            || !memory
                .accesses_at(location)
                .any(|access| matches!(&access.kind, MemoryAccessKind::Use { .. }))
        {
            return SmallObjectValueQuery::UnknownDomain;
        }
        let Some(state) = memory.state_before_location(location) else {
            return SmallObjectValueQuery::UnknownDomain;
        };
        self.query_range_from_state(base, index, index, block, &state, dom, facts)
    }

    fn query_range_from_state(
        &self,
        base: MemoryBase,
        min: usize,
        max: usize,
        block: BasicBlockId,
        state: &crate::mir::analysis::memory_ssa::MemoryState,
        dom: &DominatorTree,
        facts: &[ObjectValueFact],
    ) -> SmallObjectValueQuery {
        let mut had_dominating_fact = false;
        for fact in facts.iter().rev() {
            if !dom.dominates(fact.init_exit, block) {
                continue;
            }
            had_dominating_fact = true;
            // A precise local object whose address never escaped cannot be
            // reached by an unknown pointer. `AliasFacts` emits a Local base
            // only under that invariant; globals still require the unknown
            // epoch because an opaque pointer may designate them.
            if state.base(base) != fact.base_stamp
                || (!matches!(base, MemoryBase::Local(_)) && state.unknown() != fact.unknown_stamp)
            {
                continue;
            }
            let Some(values) = fact.values.get(min..=max) else {
                return SmallObjectValueQuery::UnknownDomain;
            };
            let Some(first) = values.first().copied() else {
                return SmallObjectValueQuery::UnknownDomain;
            };
            return if values.iter().all(|value| *value == first) {
                SmallObjectValueQuery::Constant(first)
            } else {
                SmallObjectValueQuery::Dynamic
            };
        }
        if had_dominating_fact {
            SmallObjectValueQuery::Clobbered
        } else {
            SmallObjectValueQuery::NotTracked
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn query_range(
        &self,
        min: usize,
        max: usize,
        location: MemoryLocation,
        block: BasicBlockId,
        place: &Place,
        alias: &AliasFacts,
        memory: &MemorySsaLite,
        dom: &DominatorTree,
        facts: &[ObjectValueFact],
    ) -> SmallObjectValueQuery {
        let Some(key) = alias
            .precise_place_key(place)
            .or_else(|| alias.exact_place_key(place))
        else {
            return SmallObjectValueQuery::UnknownDomain;
        };
        let Some(stamp) = memory.use_stamp_at(location, &key) else {
            return SmallObjectValueQuery::UnknownDomain;
        };

        let mut had_dominating_fact = false;
        for fact in facts.iter().rev() {
            if !dom.dominates(fact.init_exit, block) {
                continue;
            }
            had_dominating_fact = true;
            let base = key.base();
            if stamp.base != Some(fact.base_stamp)
                || (!matches!(base, MemoryBase::Local(_)) && stamp.unknown != fact.unknown_stamp)
            {
                continue;
            }
            let Some(values) = fact.values.get(min..=max) else {
                return SmallObjectValueQuery::UnknownDomain;
            };
            let Some(first) = values.first().copied() else {
                return SmallObjectValueQuery::UnknownDomain;
            };
            return if values.iter().all(|value| *value == first) {
                SmallObjectValueQuery::Constant(first)
            } else {
                SmallObjectValueQuery::Dynamic
            };
        }
        if had_dominating_fact {
            SmallObjectValueQuery::Clobbered
        } else {
            SmallObjectValueQuery::NotTracked
        }
    }
}

fn syntactic_object_base(place: &Place) -> Option<MemoryBase> {
    match place {
        Place::Local(local) => Some(MemoryBase::Local(local.raw())),
        Place::Global(symbol) => Some(MemoryBase::Global(symbol.raw())),
        Place::Index { base, .. } => syntactic_object_base(base),
        Place::Deref(_) => None,
    }
}

fn resolve_i32_constant(
    function: &MirFunction,
    preheader: BasicBlockId,
    operand: &Operand,
) -> Option<i32> {
    if let Operand::Const(ConstValue::I32(value)) = operand {
        return Some(*value);
    }
    let block = function.blocks.get(preheader)?;
    let mut local = operand_local(operand)?;
    let mut before = block.statements.len();
    loop {
        let (index, rvalue) = reaching_local_rvalue(block, local, before)?;
        let Rvalue::Use(value) = rvalue else {
            return None;
        };
        match value {
            Operand::Const(ConstValue::I32(value)) => return Some(*value),
            Operand::Copy(_) | Operand::Move(_) => {
                local = operand_local(value)?;
                before = index;
            }
            Operand::Const(ConstValue::F32(_)) => return None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AbstractValue {
    Unknown,
    I32(i32),
    Pointer { base: MemoryBase, offset: usize },
}

#[derive(Debug, Clone)]
struct ObjectState {
    values: Vec<Option<i32>>,
    writes: Vec<u8>,
}

impl ObjectState {
    fn new(elements: usize) -> Self {
        Self {
            values: vec![None; elements],
            writes: vec![0; elements],
        }
    }

    fn write(&mut self, index: usize, value: i32) -> Option<()> {
        let slot = self.values.get_mut(index)?;
        let writes = self.writes.get_mut(index)?;
        *writes = writes.checked_add(1)?;
        *slot = Some(value);
        Some(())
    }

    fn complete_values(self) -> Option<Vec<i32>> {
        self.values
            .into_iter()
            .zip(self.writes)
            .map(|(value, writes)| (writes == 1).then_some(value).flatten())
            .collect()
    }
}

struct InitializerInterpreter<'a> {
    function: &'a MirFunction,
    objects: &'a StaticObjectFacts,
    locals: Vec<AbstractValue>,
    object_states: BTreeMap<MemoryBase, ObjectState>,
    record_writes: bool,
    steps: usize,
}

impl<'a> InitializerInterpreter<'a> {
    fn new(function: &'a MirFunction, objects: &'a StaticObjectFacts) -> Self {
        Self {
            function,
            objects,
            locals: vec![AbstractValue::Unknown; function.locals.len()],
            object_states: BTreeMap::new(),
            record_writes: false,
            steps: 0,
        }
    }

    fn execute_block(&mut self, block: BasicBlockId) -> Option<BasicBlockId> {
        let block = self.function.blocks.get(block)?;
        for statement in &block.statements {
            self.steps = self.steps.checked_add(1)?;
            if self.steps > MAX_INTERPRETER_STEPS {
                return None;
            }
            self.execute_statement(statement)?;
        }
        match &block.terminator {
            Terminator::Goto(target) => Some(*target),
            Terminator::SwitchBool {
                discr,
                false_target,
                true_target,
            } => match self.eval_operand(discr) {
                AbstractValue::I32(0) => Some(*false_target),
                AbstractValue::I32(_) => Some(*true_target),
                AbstractValue::Unknown | AbstractValue::Pointer { .. } => None,
            },
            Terminator::SwitchInt {
                discr,
                cases,
                default_target,
            } => {
                let AbstractValue::I32(value) = self.eval_operand(discr) else {
                    return None;
                };
                Some(
                    cases
                        .iter()
                        .find(|case| case.value == value)
                        .map_or(*default_target, |case| case.target),
                )
            }
            Terminator::Call { .. } | Terminator::Return(_) | Terminator::Unreachable => None,
        }
    }

    fn execute_statement(&mut self, statement: &Statement) -> Option<()> {
        match statement {
            Statement::Assign { place, rvalue } => {
                let value = self.eval_rvalue(rvalue);
                if let Place::Local(local) = place {
                    if local_holds_abstract_value(self.function, *local) {
                        let slot = self.locals.get_mut(local.raw() as usize)?;
                        *slot = value;
                        return Some(());
                    }
                }
                if self.record_writes {
                    let pointer = self.place_address(place)?;
                    let AbstractValue::I32(value) = value else {
                        return None;
                    };
                    self.write_pointer(pointer, value)?;
                }
                Some(())
            }
            Statement::Store { address, value, .. } => {
                if !self.record_writes {
                    return Some(());
                }
                let pointer = self.eval_operand(address);
                let AbstractValue::I32(value) = self.eval_operand(value) else {
                    return None;
                };
                self.write_pointer(pointer, value)
            }
            Statement::ZeroInit {
                place,
                elements,
                element,
            } => {
                if !self.record_writes {
                    return Some(());
                }
                if *element != ScalarType::I32 {
                    return None;
                }
                let AbstractValue::Pointer { base, offset } = self.place_address(place)? else {
                    return None;
                };
                for index in offset..offset.checked_add(*elements)? {
                    self.write_pointer(
                        AbstractValue::Pointer {
                            base,
                            offset: index,
                        },
                        0,
                    )?;
                }
                Some(())
            }
        }
    }

    fn eval_rvalue(&self, rvalue: &Rvalue) -> AbstractValue {
        match rvalue {
            Rvalue::Use(operand) => self.eval_operand(operand),
            Rvalue::Unary { op, arg, ty } => {
                let AbstractValue::I32(value) = self.eval_operand(arg) else {
                    return AbstractValue::Unknown;
                };
                match fold_unary_const(*op, ConstValue::I32(value), *ty) {
                    Some(ConstValue::I32(value)) => AbstractValue::I32(value),
                    Some(ConstValue::F32(_)) | None => AbstractValue::Unknown,
                }
            }
            Rvalue::Binary { op, lhs, rhs, ty } => {
                let (AbstractValue::I32(lhs), AbstractValue::I32(rhs)) =
                    (self.eval_operand(lhs), self.eval_operand(rhs))
                else {
                    return AbstractValue::Unknown;
                };
                match fold_binary_const(*op, ConstValue::I32(lhs), ConstValue::I32(rhs), *ty) {
                    Some(ConstValue::I32(value)) => AbstractValue::I32(value),
                    Some(ConstValue::F32(_)) | None => AbstractValue::Unknown,
                }
            }
            Rvalue::Cast { arg, from, to }
                if *from == ScalarType::I32 && *to == ScalarType::I32 =>
            {
                self.eval_operand(arg)
            }
            Rvalue::Cast { .. } => AbstractValue::Unknown,
            Rvalue::AddressOf(place) => self.place_address(place).unwrap_or(AbstractValue::Unknown),
            Rvalue::Load(place) => self.eval_memory_place(place),
        }
    }

    fn eval_operand(&self, operand: &Operand) -> AbstractValue {
        match operand {
            Operand::Const(ConstValue::I32(value)) => AbstractValue::I32(*value),
            Operand::Const(ConstValue::F32(_)) => AbstractValue::Unknown,
            Operand::Copy(place) | Operand::Move(place) => match place.as_ref() {
                Place::Local(local) if local_holds_abstract_value(self.function, *local) => self
                    .locals
                    .get(local.raw() as usize)
                    .copied()
                    .unwrap_or(AbstractValue::Unknown),
                _ => self.eval_memory_place(place),
            },
        }
    }

    fn eval_memory_place(&self, place: &Place) -> AbstractValue {
        let Some(AbstractValue::Pointer { base, offset }) = self.place_address(place) else {
            return AbstractValue::Unknown;
        };
        self.object_states
            .get(&base)
            .and_then(|state| state.values.get(offset))
            .and_then(|value| *value)
            .map_or(AbstractValue::Unknown, AbstractValue::I32)
    }

    fn place_address(&self, place: &Place) -> Option<AbstractValue> {
        match place {
            Place::Local(local) => Some(AbstractValue::Pointer {
                base: MemoryBase::Local(local.raw()),
                offset: 0,
            }),
            Place::Global(symbol) => Some(AbstractValue::Pointer {
                base: MemoryBase::Global(symbol.raw()),
                offset: 0,
            }),
            Place::Deref(local) => self.locals.get(local.raw() as usize).copied(),
            Place::Index {
                base,
                index,
                stride,
                ..
            } => {
                let AbstractValue::Pointer { base, offset } = self.place_address(base)? else {
                    return None;
                };
                let AbstractValue::I32(index) = self.eval_operand(index) else {
                    return None;
                };
                let index = usize::try_from(index).ok()?;
                let offset = offset.checked_add(index.checked_mul(*stride)?)?;
                Some(AbstractValue::Pointer { base, offset })
            }
        }
    }

    fn write_pointer(&mut self, pointer: AbstractValue, value: i32) -> Option<()> {
        let AbstractValue::Pointer { base, offset } = pointer else {
            return None;
        };
        if !base.is_precise() {
            return None;
        }
        let Some(object) = self.objects.object(self.function, base) else {
            // A precise scalar write cannot alias a distinct aggregate fact.
            return Some(());
        };
        if object.element != ScalarType::I32 || object.element_count() > MAX_OBJECT_ELEMENTS {
            return Some(());
        }
        let state = self
            .object_states
            .entry(base)
            .or_insert_with(|| ObjectState::new(object.element_count()));
        state.write(offset, value)
    }
}

fn local_holds_abstract_value(function: &MirFunction, local: LocalId) -> bool {
    function.locals.get(local).is_some_and(|declaration| {
        // PERF: Array parameters retain pointee-shape metadata after inlining,
        // but the local itself still stores a pointer value. Tracking that
        // value lets bounded initialization reach the precise caller object;
        // aggregate locals remain memory because their MIR type is scalar.
        declaration.object.is_none() || matches!(declaration.ty, MirType::Pointer { .. })
    })
}

fn simulate_initializer(
    function: &MirFunction,
    objects: &StaticObjectFacts,
    natural_loop: &NaturalLoop,
    control: &CountedLoop,
    trip_count: usize,
) -> Option<BTreeMap<MemoryBase, ObjectState>> {
    let loop_blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
    let preheader = function.blocks.get(control.preheader)?;
    if !matches!(preheader.terminator, Terminator::Goto(target) if target == control.header) {
        return None;
    }

    let mut interpreter = InitializerInterpreter::new(function, objects);
    for statement in &preheader.statements {
        interpreter.execute_statement(statement)?;
    }
    interpreter.record_writes = true;

    for iteration in 0..trip_count {
        let iteration = i32::try_from(iteration).ok()?;
        *interpreter
            .locals
            .get_mut(control.induction.raw() as usize)? = AbstractValue::I32(iteration);
        let mut current = control.body;
        loop {
            if current == control.header {
                break;
            }
            if !loop_blocks.contains(&current) {
                return None;
            }
            current = interpreter.execute_block(current)?;
        }
    }

    Some(interpreter.object_states)
}

fn flat_index_range(
    place: &Place,
    range: &RangeState,
    induction_domains: &BTreeMap<LocalId, (i32, i32)>,
) -> Option<(usize, usize)> {
    match place {
        Place::Local(_) | Place::Global(_) => Some((0, 0)),
        Place::Deref(_) => None,
        Place::Index {
            base,
            index,
            stride,
            ..
        } => {
            let (base_min, base_max) = flat_index_range(base, range, induction_domains)?;
            let local_domain = operand_local(index).and_then(|local| induction_domains.get(&local));
            let (mut min, mut max) = match range.operand_fact(index) {
                IntRangeFact::Range { min, max } => (min, max),
                IntRangeFact::Unknown => local_domain.copied()?,
            };
            if let Some((domain_min, domain_max)) = local_domain {
                min = min.max(*domain_min);
                max = max.min(*domain_max);
            }
            if min > max {
                return None;
            }
            let min = usize::try_from(min).ok()?;
            let max = usize::try_from(max).ok()?;
            Some((
                base_min.checked_add(min.checked_mul(*stride)?)?,
                base_max.checked_add(max.checked_mul(*stride)?)?,
            ))
        }
    }
}
