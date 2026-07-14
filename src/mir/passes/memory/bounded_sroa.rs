use std::collections::BTreeSet;

use crate::error::CompileError;
use crate::hir::{ConstValue, ScalarType};
use crate::mir::analysis::alias::{AliasFacts, MemoryBase};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::{PassCounters, RejectClass, RejectReason};
use crate::mir::passes::framework::{AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo};
use crate::mir::{
    LocalDecl, LocalId, LocalKind, MirFunction, MirProgram, MirType, Operand, Place, Rvalue,
    Statement, Terminator,
};

const MAX_OBJECT_ELEMENTS: usize = 16;
const MAX_READ_ELEMENTS: usize = 4;
const MAX_FUNCTION_ELEMENTS: usize = 64;
const MAX_FUNCTION_READ_ELEMENTS: usize = 8;

pub struct BoundedSroa;

impl MirPass for BoundedSroa {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by("bounded-sroa", "STARLIGHT_DISABLE_BOUNDED_SROA")
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        FunctionPassDriver::new(
            self.info(),
            AnalysisUsage {
                alias: true,
                ..AnalysisUsage::none()
            },
        )
        .run(program, ctx, |function, analyses, counters| {
            scalarize_function(function, analyses.alias(), counters)
        })
    }
}

#[derive(Debug)]
struct ObjectPlan {
    object: LocalId,
    element: ScalarType,
    elements: Vec<LocalId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CandidateRejection {
    PointerEscape,
    RawPointerStore,
    NonConstantAccess,
    InvalidZeroInit,
    ReadPressure,
    GrowthBudget,
}

impl RejectReason for CandidateRejection {
    fn class(self) -> RejectClass {
        match self {
            Self::PointerEscape
            | Self::RawPointerStore
            | Self::NonConstantAccess
            | Self::InvalidZeroInit => RejectClass::Capability,
            Self::ReadPressure | Self::GrowthBudget => RejectClass::Profitability,
        }
    }

    fn counter_name(self) -> &'static str {
        match self {
            Self::PointerEscape => "rejected_pointer_escape",
            Self::RawPointerStore => "rejected_raw_pointer_store",
            Self::NonConstantAccess => "rejected_non_constant_access",
            Self::InvalidZeroInit => "rejected_invalid_zero_init",
            Self::ReadPressure => "rejected_read_pressure",
            Self::GrowthBudget => "rejected_growth_budget",
        }
    }
}

fn scalarize_function(
    function: &mut MirFunction,
    aliases: &AliasFacts,
    counters: &mut PassCounters,
) -> Result<ChangeSet, CompileError> {
    let candidates = function
        .locals
        .iter()
        .filter_map(|(object, decl)| {
            let object_ty = decl.object.as_ref()?;
            // Array parameters also carry shape metadata, but their MIR type
            // is a pointer to caller-owned storage. Only source locals with a
            // scalar storage type denote objects allocated by this function.
            (decl.kind == LocalKind::Source && decl.ty.scalar() == Some(object_ty.element))
                .then(|| (object, decl.name.clone(), object_ty.clone()))
        })
        .collect::<Vec<_>>();
    let mut plans = Vec::new();
    let mut promoted_elements = 0usize;
    let mut promoted_read_elements = 0usize;

    for (object, name, object_ty) in candidates {
        counters.add("objects_seen", 1);
        let element_count = object_ty.element_count();
        if element_count == 0 || element_count > MAX_OBJECT_ELEMENTS {
            counters.add("rejected_size", 1);
            continue;
        }
        let read_elements =
            match analyze_candidate(function, aliases, object, object_ty.element, element_count) {
                Ok(read_elements) => read_elements,
                Err(rejection) => {
                    counters.reject(rejection);
                    continue;
                }
            };

        // PERF: Bound aggregate compile-time growth and the number of values
        // made live across joins. Write-only scalar pieces die in SSA, while
        // at most eight read pieces per function can reach register allocation.
        if promoted_elements.saturating_add(element_count) > MAX_FUNCTION_ELEMENTS {
            counters.reject(CandidateRejection::GrowthBudget);
            continue;
        }
        if promoted_read_elements.saturating_add(read_elements.len()) > MAX_FUNCTION_READ_ELEMENTS {
            counters.reject(CandidateRejection::ReadPressure);
            continue;
        }

        // PERF: SROA is admitted only for a small object with at most four
        // observable elements. The 16-element storage cap bounds temporary
        // MIR growth, while the read cap bounds values that can survive SSA
        // DCE and reach register allocation. Write-only elements disappear in
        // SSA; read elements become ordinary promotable scalar live ranges.
        let mut elements = Vec::with_capacity(element_count);
        for index in 0..element_count {
            elements.push(function.locals.push(LocalDecl {
                name: Some(match name.as_deref() {
                    Some(name) => format!("{name}.sroa.{index}"),
                    None => format!("sroa.{}.{}", object.raw(), index),
                }),
                ty: scalar_mir_type(object_ty.element),
                object: None,
                kind: LocalKind::Temp,
            }));
        }
        counters.add("objects_promoted", 1);
        counters.add("elements_promoted", element_count);
        counters.add("read_elements_promoted", read_elements.len());
        promoted_elements += element_count;
        promoted_read_elements += read_elements.len();
        plans.push(ObjectPlan {
            object,
            element: object_ty.element,
            elements,
        });
    }

    if plans.is_empty() {
        return Ok(ChangeSet::none());
    }

    for (_, block) in function.blocks.iter_mut() {
        let mut rewritten = Vec::new();
        for mut statement in std::mem::take(&mut block.statements) {
            if let Statement::ZeroInit {
                place: Place::Local(object),
                elements,
                ..
            } = &statement
            {
                if let Some(plan) = plans.iter().find(|plan| plan.object == *object) {
                    for local in plan.elements.iter().take(*elements) {
                        rewritten.push(Statement::Assign {
                            place: Place::Local(*local),
                            rvalue: Rvalue::Use(Operand::Const(ConstValue::zero(plan.element))),
                        });
                    }
                    counters.add("zero_inits_scalarized", 1);
                    counters.add("accesses_rewritten", *elements);
                    continue;
                }
            }
            rewrite_statement(&mut statement, aliases, &plans, counters);
            rewritten.push(statement);
        }
        block.statements = rewritten;
        rewrite_terminator(&mut block.terminator, aliases, &plans, counters);
    }

    Ok(ChangeSet::memory().union(ChangeSet::locals()))
}

fn analyze_candidate(
    function: &MirFunction,
    aliases: &AliasFacts,
    object: LocalId,
    element: ScalarType,
    elements: usize,
) -> Result<BTreeSet<usize>, CandidateRejection> {
    let mut reads = BTreeSet::new();
    for (_, block) in function.blocks.iter() {
        for statement in &block.statements {
            analyze_statement(
                statement, function, aliases, object, element, elements, &mut reads,
            )?;
        }
        analyze_terminator(
            &block.terminator,
            aliases,
            object,
            element,
            elements,
            &mut reads,
        )?;
    }
    if reads.len() > MAX_READ_ELEMENTS {
        Err(CandidateRejection::ReadPressure)
    } else {
        Ok(reads)
    }
}

#[allow(clippy::too_many_arguments)]
fn analyze_statement(
    statement: &Statement,
    function: &MirFunction,
    aliases: &AliasFacts,
    object: LocalId,
    element: ScalarType,
    elements: usize,
    reads: &mut BTreeSet<usize>,
) -> Result<(), CandidateRejection> {
    match statement {
        Statement::Assign { place, rvalue }
            if is_allowed_pointer_alias_definition(function, aliases, object, place, rvalue) =>
        {
            Ok(())
        }
        Statement::Assign { place, rvalue } => {
            analyze_write_place(place, aliases, object, element, elements, reads)?;
            analyze_rvalue(rvalue, aliases, object, element, elements, reads)
        }
        Statement::Store { address, value, .. } => {
            if operand_points_to_object(address, aliases, object) {
                return Err(CandidateRejection::RawPointerStore);
            }
            analyze_operand(address, aliases, object, element, elements, reads)?;
            analyze_operand(value, aliases, object, element, elements, reads)
        }
        Statement::ZeroInit {
            place,
            elements: initialized,
            element: initialized_element,
        } if *place == Place::Local(object) => {
            if *initialized <= elements && *initialized_element == element {
                Ok(())
            } else {
                Err(CandidateRejection::InvalidZeroInit)
            }
        }
        Statement::ZeroInit { place, .. } => {
            // ZeroInit covers a contiguous object region, not one scalar
            // element. Only the direct whole-object form above is expandable.
            if place_targets_object(place, aliases, object) {
                return Err(CandidateRejection::InvalidZeroInit);
            }
            analyze_non_target_place(place, aliases, object, element, elements, reads)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn analyze_terminator(
    terminator: &Terminator,
    aliases: &AliasFacts,
    object: LocalId,
    element: ScalarType,
    elements: usize,
    reads: &mut BTreeSet<usize>,
) -> Result<(), CandidateRejection> {
    match terminator {
        Terminator::SwitchBool { discr, .. } | Terminator::SwitchInt { discr, .. } => {
            analyze_operand(discr, aliases, object, element, elements, reads)
        }
        Terminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                if operand_points_to_object(arg, aliases, object) {
                    return Err(CandidateRejection::PointerEscape);
                }
                analyze_operand(arg, aliases, object, element, elements, reads)?;
            }
            if let Some(destination) = destination {
                analyze_write_place(destination, aliases, object, element, elements, reads)?;
            }
            Ok(())
        }
        Terminator::Return(Some(value)) => {
            if operand_points_to_object(value, aliases, object) {
                return Err(CandidateRejection::PointerEscape);
            }
            analyze_operand(value, aliases, object, element, elements, reads)
        }
        Terminator::Goto(_) | Terminator::Return(None) | Terminator::Unreachable => Ok(()),
    }
}

fn is_allowed_pointer_alias_definition(
    function: &MirFunction,
    aliases: &AliasFacts,
    object: LocalId,
    destination: &Place,
    rvalue: &Rvalue,
) -> bool {
    let Place::Local(destination) = destination else {
        return false;
    };
    if !function
        .locals
        .get(*destination)
        .is_some_and(|decl| matches!(decl.ty, MirType::Pointer { .. }))
        || local_pointer_base(aliases, *destination) != MemoryBase::Local(object.raw())
    {
        return false;
    }

    // Inlined array parameters retain shape metadata on their pointer local.
    // That metadata does not allocate storage; the exact AliasFacts base is
    // the legality proof that this definition only forwards `object`.
    match rvalue {
        Rvalue::AddressOf(Place::Local(addressed)) => *addressed == object,
        Rvalue::Use(operand) => operand_points_to_object(operand, aliases, object),
        Rvalue::Unary { .. }
        | Rvalue::Binary { .. }
        | Rvalue::Cast { .. }
        | Rvalue::AddressOf(_)
        | Rvalue::Load(_) => false,
    }
}

fn local_pointer_base(aliases: &AliasFacts, local: LocalId) -> MemoryBase {
    aliases.address_base(&Operand::Copy(Box::new(Place::Local(local))))
}

fn operand_points_to_object(operand: &Operand, aliases: &AliasFacts, object: LocalId) -> bool {
    aliases.address_base(operand) == MemoryBase::Local(object.raw())
}

fn analyze_rvalue(
    rvalue: &Rvalue,
    aliases: &AliasFacts,
    object: LocalId,
    element: ScalarType,
    elements: usize,
    reads: &mut BTreeSet<usize>,
) -> Result<(), CandidateRejection> {
    match rvalue {
        Rvalue::Use(operand) => analyze_operand(operand, aliases, object, element, elements, reads),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            analyze_operand(arg, aliases, object, element, elements, reads)
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            analyze_operand(lhs, aliases, object, element, elements, reads)?;
            analyze_operand(rhs, aliases, object, element, elements, reads)
        }
        Rvalue::Load(place) => analyze_read_place(place, aliases, object, element, elements, reads),
        Rvalue::AddressOf(place) => {
            if place_targets_object(place, aliases, object) {
                return Err(CandidateRejection::PointerEscape);
            }
            analyze_non_target_place(place, aliases, object, element, elements, reads)
        }
    }
}

fn analyze_operand(
    operand: &Operand,
    aliases: &AliasFacts,
    object: LocalId,
    element: ScalarType,
    elements: usize,
    reads: &mut BTreeSet<usize>,
) -> Result<(), CandidateRejection> {
    if operand_points_to_object(operand, aliases, object) {
        return Err(CandidateRejection::PointerEscape);
    }
    match operand {
        Operand::Const(_) => Ok(()),
        Operand::Copy(place) | Operand::Move(place) => {
            analyze_read_place(place, aliases, object, element, elements, reads)
        }
    }
}

fn analyze_read_place(
    place: &Place,
    aliases: &AliasFacts,
    object: LocalId,
    element: ScalarType,
    elements: usize,
    reads: &mut BTreeSet<usize>,
) -> Result<(), CandidateRejection> {
    if let Some(index) = candidate_element(place, aliases, object, element, elements) {
        reads.insert(index);
        return Ok(());
    }
    if place_targets_object(place, aliases, object) {
        return Err(CandidateRejection::NonConstantAccess);
    }
    analyze_non_target_place(place, aliases, object, element, elements, reads)
}

fn analyze_write_place(
    place: &Place,
    aliases: &AliasFacts,
    object: LocalId,
    element: ScalarType,
    elements: usize,
    reads: &mut BTreeSet<usize>,
) -> Result<(), CandidateRejection> {
    if candidate_element(place, aliases, object, element, elements).is_some() {
        return Ok(());
    }
    if place_targets_object(place, aliases, object) {
        return Err(CandidateRejection::NonConstantAccess);
    }
    analyze_non_target_place(place, aliases, object, element, elements, reads)
}

fn analyze_non_target_place(
    place: &Place,
    aliases: &AliasFacts,
    object: LocalId,
    element: ScalarType,
    elements: usize,
    reads: &mut BTreeSet<usize>,
) -> Result<(), CandidateRejection> {
    match place {
        Place::Index { base, index, .. } => {
            analyze_non_target_place(base, aliases, object, element, elements, reads)?;
            analyze_operand(index, aliases, object, element, elements, reads)
        }
        Place::Local(_) | Place::Global(_) | Place::Deref(_) => Ok(()),
    }
}

fn place_targets_object(place: &Place, aliases: &AliasFacts, object: LocalId) -> bool {
    direct_root_local(place) == Some(object)
        || aliases.place_base(place) == MemoryBase::Local(object.raw())
}

fn direct_root_local(place: &Place) -> Option<LocalId> {
    match place {
        Place::Local(local) => Some(*local),
        Place::Index { base, .. } => direct_root_local(base),
        Place::Global(_) | Place::Deref(_) => None,
    }
}

fn candidate_element(
    place: &Place,
    aliases: &AliasFacts,
    object: LocalId,
    element: ScalarType,
    elements: usize,
) -> Option<usize> {
    if !matches!(place, Place::Deref(_) | Place::Index { .. }) {
        return None;
    }
    let (offset, actual_element) = constant_element_offset(place, aliases, object, element)?;
    (actual_element == element && offset < elements).then_some(offset)
}

fn constant_element_offset(
    place: &Place,
    aliases: &AliasFacts,
    object: LocalId,
    element: ScalarType,
) -> Option<(usize, ScalarType)> {
    match place {
        Place::Local(local) if *local == object => Some((0, element)),
        Place::Deref(_) if aliases.place_base(place) == MemoryBase::Local(object.raw()) => {
            Some((0, element))
        }
        Place::Index {
            base,
            index: Operand::Const(ConstValue::I32(index)),
            stride,
            element: actual_element,
        } => {
            let index = usize::try_from(*index).ok()?;
            let (base_offset, _) = constant_element_offset(base, aliases, object, element)?;
            let offset = index.checked_mul(*stride)?.checked_add(base_offset)?;
            Some((offset, *actual_element))
        }
        Place::Local(_) | Place::Global(_) | Place::Deref(_) | Place::Index { .. } => None,
    }
}

fn rewrite_statement(
    statement: &mut Statement,
    aliases: &AliasFacts,
    plans: &[ObjectPlan],
    counters: &mut PassCounters,
) {
    match statement {
        Statement::Assign { place, rvalue } => {
            rewrite_place(place, aliases, plans, counters);
            rewrite_rvalue(rvalue, aliases, plans, counters);
        }
        Statement::Store { address, value, .. } => {
            rewrite_operand(address, aliases, plans, counters);
            rewrite_operand(value, aliases, plans, counters);
        }
        Statement::ZeroInit { place, .. } => {
            rewrite_place(place, aliases, plans, counters);
        }
    }
}

fn rewrite_terminator(
    terminator: &mut Terminator,
    aliases: &AliasFacts,
    plans: &[ObjectPlan],
    counters: &mut PassCounters,
) {
    match terminator {
        Terminator::SwitchBool { discr, .. } | Terminator::SwitchInt { discr, .. } => {
            rewrite_operand(discr, aliases, plans, counters);
        }
        Terminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                rewrite_operand(arg, aliases, plans, counters);
            }
            if let Some(destination) = destination {
                rewrite_place(destination, aliases, plans, counters);
            }
        }
        Terminator::Return(Some(value)) => rewrite_operand(value, aliases, plans, counters),
        Terminator::Goto(_) | Terminator::Return(None) | Terminator::Unreachable => {}
    }
}

fn rewrite_rvalue(
    rvalue: &mut Rvalue,
    aliases: &AliasFacts,
    plans: &[ObjectPlan],
    counters: &mut PassCounters,
) {
    match rvalue {
        Rvalue::Use(operand) => rewrite_operand(operand, aliases, plans, counters),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            rewrite_operand(arg, aliases, plans, counters);
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            rewrite_operand(lhs, aliases, plans, counters);
            rewrite_operand(rhs, aliases, plans, counters);
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) => {
            rewrite_place(place, aliases, plans, counters);
        }
    }
}

fn rewrite_operand(
    operand: &mut Operand,
    aliases: &AliasFacts,
    plans: &[ObjectPlan],
    counters: &mut PassCounters,
) {
    if let Operand::Copy(place) | Operand::Move(place) = operand {
        rewrite_place(place, aliases, plans, counters);
    }
}

fn rewrite_place(
    place: &mut Place,
    aliases: &AliasFacts,
    plans: &[ObjectPlan],
    counters: &mut PassCounters,
) {
    for plan in plans {
        let Some(index) = candidate_element(
            place,
            aliases,
            plan.object,
            plan.element,
            plan.elements.len(),
        ) else {
            continue;
        };
        *place = Place::Local(plan.elements[index]);
        counters.add("accesses_rewritten", 1);
        return;
    }

    if let Place::Index { base, index, .. } = place {
        rewrite_place(base, aliases, plans, counters);
        rewrite_operand(index, aliases, plans, counters);
    }
}

fn scalar_mir_type(element: ScalarType) -> MirType {
    match element {
        ScalarType::I32 => MirType::I32,
        ScalarType::F32 => MirType::F32,
    }
}
