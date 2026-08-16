use std::collections::BTreeSet;

use crate::codegen::target::{
    DraftSpec, ExecutableSpec, SpecHash, SpecValidationErrors, TARGET_SPEC_SCHEMA_VERSION,
    TargetProfile, ValidationIssue, ValidationIssueKind, canonical, issue,
};
use crate::codegen::vector::{
    AbiSpec, CostSpec, ElementWidth, EncodingFieldRole, InactiveLanePolicy, Lmul,
    MaskRepresentation, MaskSpec, MemorySpec, OpcodeEncoding, OpcodeSpec, OperationCost,
    PredicationMode, RawInsnEncoding, RegisterRange, RegisterRef, RegisterSpec, TailPolicy,
    TailSpec, VectorCallingConvention, VectorCostScale, VectorLength, VectorMemoryMode,
    VectorOperation,
};
use crate::hir::TargetDataModel;

pub(super) fn validate(draft: DraftSpec) -> Result<ExecutableSpec, SpecValidationErrors> {
    let mut validator = Validator::default();
    validator.require(draft.schema_version.is_some(), "schema_version");
    validator.require(draft.profile.is_some(), "profile");
    validator.require(draft.element_widths.is_some(), "element_widths");
    validator.require(draft.vector_length.is_some(), "vector_length");
    validator.require(draft.lmuls.is_some(), "lmuls");
    validator.require(draft.mask.is_some(), "mask");
    validator.require(draft.tail.is_some(), "tail");
    validator.require(draft.memory.is_some(), "memory");
    validator.require(draft.registers.is_some(), "registers");
    validator.require(draft.opcodes.is_some(), "opcodes");
    validator.require(draft.abi.is_some(), "abi");
    validator.require(draft.cost.is_some(), "cost");

    if let Some(schema_version) = draft.schema_version {
        if schema_version != TARGET_SPEC_SCHEMA_VERSION {
            validator.push(
                "schema_version",
                ValidationIssueKind::UnsupportedSchemaVersion,
                format!(
                    "unsupported target spec schema version {schema_version}; expected {TARGET_SPEC_SCHEMA_VERSION}"
                ),
            );
        }
    }

    let DraftSpec {
        schema_version: Some(schema_version),
        profile: Some(profile),
        element_widths: Some(mut element_widths),
        vector_length: Some(vector_length),
        lmuls: Some(mut lmuls),
        mask: Some(mut mask),
        tail: Some(mut tail),
        memory: Some(mut memory),
        registers: Some(registers),
        opcodes: Some(mut opcodes),
        abi: Some(mut abi),
        cost: Some(cost),
    } = draft
    else {
        return Err(validator.finish());
    };

    validate_duplicate_capabilities(
        &element_widths,
        &lmuls,
        &mask,
        &tail,
        &memory,
        &opcodes,
        &abi,
        &mut validator,
    );
    normalize_values(
        &mut element_widths,
        &mut lmuls,
        &mut mask,
        &mut tail,
        &mut memory,
        &mut opcodes,
        &mut abi,
    );

    validate_profile_identity(&profile, &mut validator);
    validate_vector_length(vector_length, &element_widths, &mut validator);
    validate_mask(&mask, &registers, &mut validator);
    validate_memory(&memory, &mut validator);
    validate_registers(&registers, &lmuls, &mut validator);
    validate_opcodes(&opcodes, &element_widths, &mask, &mut validator);
    validate_abi(&abi, &registers, &mut validator);
    validate_cost(&cost, &mut validator);
    validate_profile_constraints(
        &profile,
        &element_widths,
        vector_length,
        &lmuls,
        &mask,
        &tail,
        &memory,
        &registers,
        &opcodes,
        &abi,
        &cost,
        &mut validator,
    );

    if !validator.is_empty() {
        return Err(validator.finish());
    }

    let mut executable = ExecutableSpec {
        schema_version,
        profile: profile.clone(),
        element_widths,
        vector_length,
        lmuls,
        mask,
        tail,
        memory,
        registers,
        opcodes,
        abi,
        data_model: data_model_for_profile(&profile),
        cost,
        normalized_hash: SpecHash::ZERO,
    };
    executable.normalized_hash = canonical::fingerprint(&executable);
    Ok(executable)
}

fn data_model_for_profile(profile: &TargetProfile) -> Option<TargetDataModel> {
    match profile {
        TargetProfile::ScalarRv64Gc | TargetProfile::Rvv10Fixed | TargetProfile::Rvv10Scalable => {
            Some(TargetDataModel::rv64_lp64d())
        }
        TargetProfile::CustomPredicated { .. } => None,
    }
}

fn normalize_values(
    element_widths: &mut [ElementWidth],
    lmuls: &mut [Lmul],
    mask: &mut MaskSpec,
    tail: &mut TailSpec,
    memory: &mut MemorySpec,
    opcodes: &mut [OpcodeSpec],
    abi: &mut AbiSpec,
) {
    element_widths.sort();
    lmuls.sort();
    mask.inactive_lane_policies.sort();
    tail.policies.sort();
    memory.modes.sort();

    for opcode in opcodes.iter_mut() {
        opcode.element_widths.sort();
        if let OpcodeEncoding::RawInsn(raw) = &mut opcode.encoding {
            raw.fields.sort_by(|left, right| {
                left.least_significant_bit
                    .cmp(&right.least_significant_bit)
                    .then(left.width.cmp(&right.width))
                    .then(left.name.cmp(&right.name))
                    .then(left.role.cmp(&right.role))
            });
        }
    }
    opcodes.sort();

    normalize_ranges(&mut abi.vector_arguments);
    normalize_ranges(&mut abi.vector_returns);
    normalize_ranges(&mut abi.predicate_arguments);
    normalize_ranges(&mut abi.predicate_returns);
    normalize_ranges(&mut abi.callee_saved_vectors);
    normalize_ranges(&mut abi.callee_saved_predicates);
}

fn normalize_ranges(ranges: &mut [RegisterRange]) {
    ranges.sort();
}

#[allow(clippy::too_many_arguments)]
fn validate_duplicate_capabilities(
    element_widths: &[ElementWidth],
    lmuls: &[Lmul],
    mask: &MaskSpec,
    tail: &TailSpec,
    memory: &MemorySpec,
    opcodes: &[OpcodeSpec],
    abi: &AbiSpec,
    validator: &mut Validator,
) {
    validate_duplicates("element_widths", element_widths, validator);
    validate_duplicates("lmuls", lmuls, validator);
    validate_duplicates(
        "mask.inactive_lane_policies",
        &mask.inactive_lane_policies,
        validator,
    );
    validate_duplicates("tail.policies", &tail.policies, validator);
    validate_duplicates("memory.modes", &memory.modes, validator);
    for (index, opcode) in opcodes.iter().enumerate() {
        validate_duplicates(
            &format!("opcodes[{index}].element_widths"),
            &opcode.element_widths,
            validator,
        );
    }
    validate_duplicates("abi.vector_arguments", &abi.vector_arguments, validator);
    validate_duplicates("abi.vector_returns", &abi.vector_returns, validator);
    validate_duplicates(
        "abi.predicate_arguments",
        &abi.predicate_arguments,
        validator,
    );
    validate_duplicates("abi.predicate_returns", &abi.predicate_returns, validator);
    validate_duplicates(
        "abi.callee_saved_vectors",
        &abi.callee_saved_vectors,
        validator,
    );
    validate_duplicates(
        "abi.callee_saved_predicates",
        &abi.callee_saved_predicates,
        validator,
    );
}

fn validate_duplicates<T: Ord>(path: &str, values: &[T], validator: &mut Validator) {
    let mut seen = BTreeSet::new();
    for (index, value) in values.iter().enumerate() {
        if !seen.insert(value) {
            validator.push(
                format!("{path}[{index}]"),
                ValidationIssueKind::DuplicateCapability,
                "duplicate capability is not permitted in an executable target spec",
            );
        }
    }
}

fn validate_profile_identity(profile: &TargetProfile, validator: &mut Validator) {
    if let TargetProfile::CustomPredicated { name, revision } = profile {
        if !valid_identifier(name) {
            validator.push(
                "profile.name",
                ValidationIssueKind::InvalidValue,
                "custom target name must be an ASCII identifier of at most 64 characters",
            );
        }
        if *revision == 0 {
            validator.push(
                "profile.revision",
                ValidationIssueKind::InvalidValue,
                "custom target revision must be nonzero",
            );
        }
    }
}

fn validate_vector_length(
    vector_length: VectorLength,
    element_widths: &[ElementWidth],
    validator: &mut Validator,
) {
    let Some(vector_bits) = vector_length.minimum_vector_bits() else {
        return;
    };
    if vector_bits == 0 || vector_bits % 8 != 0 {
        validator.push(
            "vector_length",
            ValidationIssueKind::InvalidValue,
            "vector width must be a nonzero multiple of eight bits",
        );
    }
    if let Some(maximum_width) = element_widths.iter().map(|width| width.bits() as u32).max() {
        if vector_bits < maximum_width {
            validator.push(
                "vector_length",
                ValidationIssueKind::CrossConstraint,
                format!(
                    "minimum vector width {vector_bits} is smaller than maximum element width {maximum_width}"
                ),
            );
        }
    }
}

fn validate_mask(mask: &MaskSpec, registers: &RegisterSpec, validator: &mut Validator) {
    match mask.representation {
        MaskRepresentation::None => {
            if !mask.inactive_lane_policies.is_empty() {
                validator.push(
                    "mask.inactive_lane_policies",
                    ValidationIssueKind::CrossConstraint,
                    "a target without masks cannot declare inactive-lane policies",
                );
            }
            if registers.dedicated_mask.is_some() {
                validator.push(
                    "registers.dedicated_mask",
                    ValidationIssueKind::CrossConstraint,
                    "a target without masks cannot reserve a mask register",
                );
            }
        }
        MaskRepresentation::VectorRegister(mask_register) => {
            if mask_register >= registers.vector_registers {
                validator.push(
                    "mask.representation",
                    ValidationIssueKind::CrossConstraint,
                    "mask vector register is outside the vector register file",
                );
            }
            if registers.dedicated_mask != Some(RegisterRef::Vector(mask_register)) {
                validator.push(
                    "registers.dedicated_mask",
                    ValidationIssueKind::CrossConstraint,
                    "dedicated mask register must match the mask representation",
                );
            }
            require_nonempty_policies(mask, validator);
        }
        MaskRepresentation::PredicateRegisters => {
            if registers.predicate_registers == 0 {
                validator.push(
                    "registers.predicate_registers",
                    ValidationIssueKind::CrossConstraint,
                    "predicate mask representation requires predicate registers",
                );
            }
            if let Some(RegisterRef::Vector(_)) = registers.dedicated_mask {
                validator.push(
                    "registers.dedicated_mask",
                    ValidationIssueKind::CrossConstraint,
                    "predicate masks cannot reserve a vector mask register",
                );
            }
            require_nonempty_policies(mask, validator);
        }
    }
}

fn require_nonempty_policies(mask: &MaskSpec, validator: &mut Validator) {
    if mask.inactive_lane_policies.is_empty() {
        validator.push(
            "mask.inactive_lane_policies",
            ValidationIssueKind::InvalidValue,
            "a masked target must declare at least one inactive-lane policy",
        );
    }
}

fn validate_memory(memory: &MemorySpec, validator: &mut Validator) {
    let segmented = memory.modes.contains(&VectorMemoryMode::Segmented);
    if segmented && !(2..=8).contains(&memory.maximum_segment_fields) {
        validator.push(
            "memory.maximum_segment_fields",
            ValidationIssueKind::CrossConstraint,
            "segmented memory requires a maximum field count from 2 through 8",
        );
    }
    if !segmented && memory.maximum_segment_fields != 0 {
        validator.push(
            "memory.maximum_segment_fields",
            ValidationIssueKind::CrossConstraint,
            "maximum segment fields must be zero when segmented memory is unsupported",
        );
    }
    if memory.fault_only_first && !memory.modes.contains(&VectorMemoryMode::UnitStride) {
        validator.push(
            "memory.fault_only_first",
            ValidationIssueKind::CrossConstraint,
            "fault-only-first support requires unit-stride memory",
        );
    }
}

fn validate_registers(registers: &RegisterSpec, lmuls: &[Lmul], validator: &mut Validator) {
    if let Some(mask_register) = registers.dedicated_mask {
        let in_range = match mask_register {
            RegisterRef::Vector(register) => register < registers.vector_registers,
            RegisterRef::Predicate(register) => register < registers.predicate_registers,
        };
        if !in_range {
            validator.push(
                "registers.dedicated_mask",
                ValidationIssueKind::InvalidValue,
                "dedicated mask register is outside its register file",
            );
        }
    }

    let maximum_group = lmuls
        .iter()
        .map(|lmul| lmul.physical_registers())
        .fold(0, u8::max);
    if maximum_group > registers.vector_registers {
        validator.push(
            "registers.vector_registers",
            ValidationIssueKind::CrossConstraint,
            "vector register file is smaller than the largest declared LMUL group",
        );
    }
    if maximum_group > 1 && !registers.aligned_lmul_groups {
        validator.push(
            "registers.aligned_lmul_groups",
            ValidationIssueKind::CrossConstraint,
            "multi-register LMUL values require aligned consecutive groups",
        );
    }
}

fn validate_opcodes(
    opcodes: &[OpcodeSpec],
    element_widths: &[ElementWidth],
    mask: &MaskSpec,
    validator: &mut Validator,
) {
    for (index, opcode) in opcodes.iter().enumerate() {
        let path = format!("opcodes[{index}]");
        if opcode.operation.requires_element_width() && opcode.element_widths.is_empty() {
            validator.push(
                format!("{path}.element_widths"),
                ValidationIssueKind::InvalidValue,
                "data operation must list at least one element width",
            );
        }
        if !opcode.operation.requires_element_width() && !opcode.element_widths.is_empty() {
            validator.push(
                format!("{path}.element_widths"),
                ValidationIssueKind::InvalidValue,
                "vector-length configuration operation must be width-independent",
            );
        }
        for width in &opcode.element_widths {
            if !element_widths.contains(width) {
                validator.push(
                    format!("{path}.element_widths"),
                    ValidationIssueKind::CrossConstraint,
                    format!("opcode uses unsupported element width {}", width.bits()),
                );
            }
        }
        if opcode.predication.permits_masked()
            && matches!(mask.representation, MaskRepresentation::None)
        {
            validator.push(
                format!("{path}.predication"),
                ValidationIssueKind::CrossConstraint,
                "masked opcode requires a mask representation",
            );
        }

        match &opcode.encoding {
            OpcodeEncoding::Mnemonic(mnemonic) => {
                if !valid_mnemonic(&mnemonic.mnemonic) {
                    validator.push(
                        format!("{path}.encoding.mnemonic"),
                        ValidationIssueKind::InvalidValue,
                        "mnemonic must be a nonempty ASCII assembler identifier of at most 64 characters",
                    );
                }
            }
            OpcodeEncoding::RawInsn(raw) => validate_raw_encoding(raw, opcode, &path, validator),
        }
    }

    validate_opcode_ambiguity(opcodes, validator);
}

fn validate_raw_encoding(
    raw: &RawInsnEncoding,
    opcode: &OpcodeSpec,
    opcode_path: &str,
    validator: &mut Validator,
) {
    let path = format!("{opcode_path}.encoding.raw");
    let full_mask = raw.instruction_width.full_mask();
    if raw.fixed_mask & !full_mask != 0 || raw.fixed_value & !full_mask != 0 {
        validator.push(
            &path,
            ValidationIssueKind::InvalidValue,
            "raw encoding sets bits outside the declared instruction width",
        );
    }
    if raw.fixed_value & !raw.fixed_mask != 0 {
        validator.push(
            format!("{path}.fixed_value"),
            ValidationIssueKind::InvalidValue,
            "fixed value contains bits not selected by fixed_mask",
        );
    }
    if raw.fixed_mask == 0 {
        validator.push(
            format!("{path}.fixed_mask"),
            ValidationIssueKind::IncompleteEncoding,
            "raw encoding must fix at least one opcode bit",
        );
    }

    let mut occupied = raw.fixed_mask & full_mask;
    let mut names = BTreeSet::new();
    let instruction_bits = raw.instruction_width.bits();
    let mut role_counts = RawRoleCounts::default();
    for (index, field) in raw.fields.iter().enumerate() {
        let field_path = format!("{path}.fields[{index}]");
        if !valid_identifier(&field.name) {
            validator.push(
                format!("{field_path}.name"),
                ValidationIssueKind::InvalidValue,
                "raw operand field name must be an ASCII identifier of at most 64 characters",
            );
        }
        if !names.insert(field.name.as_str()) {
            validator.push(
                format!("{field_path}.name"),
                ValidationIssueKind::DuplicateCapability,
                format!("duplicate raw operand field name `{}`", field.name),
            );
        }
        if field.width == 0
            || field.least_significant_bit >= instruction_bits
            || field.least_significant_bit as u16 + field.width as u16 > instruction_bits as u16
        {
            validator.push(
                &field_path,
                ValidationIssueKind::InvalidValue,
                "raw operand field lies outside the instruction word or has zero width",
            );
            continue;
        }
        let field_mask = contiguous_mask(field.least_significant_bit, field.width);
        if occupied & field_mask != 0 {
            validator.push(
                &field_path,
                ValidationIssueKind::OverlappingEncoding,
                "raw operand field overlaps fixed bits or another operand field",
            );
        }
        occupied |= field_mask;
        role_counts.add(field.role);
    }

    if occupied != full_mask {
        validator.push(
            &path,
            ValidationIssueKind::IncompleteEncoding,
            format!(
                "raw encoding leaves instruction bits 0x{:08x} unspecified",
                full_mask & !occupied
            ),
        );
    }
    validate_raw_roles(
        opcode.operation,
        opcode.predication,
        role_counts,
        &path,
        validator,
    );
}

fn contiguous_mask(least_significant_bit: u8, width: u8) -> u32 {
    if width == 32 {
        u32::MAX
    } else {
        ((1u32 << width) - 1) << least_significant_bit
    }
}

#[derive(Default, Clone, Copy)]
struct RawRoleCounts {
    vector_destinations: usize,
    vector_sources: usize,
    scalar_sources: usize,
    predicate_destinations: usize,
    predicate_sources: usize,
    immediates: usize,
}

impl RawRoleCounts {
    fn add(&mut self, role: EncodingFieldRole) {
        match role {
            EncodingFieldRole::VectorDestination => self.vector_destinations += 1,
            EncodingFieldRole::VectorSource => self.vector_sources += 1,
            EncodingFieldRole::ScalarSource => self.scalar_sources += 1,
            EncodingFieldRole::PredicateDestination => self.predicate_destinations += 1,
            EncodingFieldRole::PredicateSource => self.predicate_sources += 1,
            EncodingFieldRole::Immediate => self.immediates += 1,
        }
    }
}

fn validate_raw_roles(
    operation: VectorOperation,
    predication: PredicationMode,
    roles: RawRoleCounts,
    path: &str,
    validator: &mut Validator,
) {
    let valid = match operation {
        VectorOperation::ConfigureVectorLength => roles.scalar_sources >= 1,
        VectorOperation::ConfigureVectorLengthImmediate => roles.immediates >= 1,
        VectorOperation::UnitStrideLoad => {
            roles.vector_destinations >= 1 && roles.scalar_sources >= 1
        }
        VectorOperation::UnitStrideStore => roles.vector_sources >= 1 && roles.scalar_sources >= 1,
        VectorOperation::IntegerAdd
        | VectorOperation::IntegerSubtract
        | VectorOperation::IntegerMultiply
        | VectorOperation::BitwiseAnd
        | VectorOperation::BitwiseOr
        | VectorOperation::BitwiseXor => {
            roles.vector_destinations >= 1 && roles.vector_sources >= 2
        }
        VectorOperation::CompareEqualMask => {
            roles.predicate_destinations >= 1 && roles.vector_sources >= 2
        }
        VectorOperation::BroadcastScalar => {
            roles.vector_destinations == 1
                && roles.scalar_sources == 1
                && roles.vector_sources == 0
                && roles.predicate_destinations == 0
                && roles.immediates == 0
        }
    };
    if !valid {
        validator.push(
            format!("{path}.fields"),
            ValidationIssueKind::CrossConstraint,
            "raw operand roles do not describe the selected semantic operation",
        );
    }
    if predication.permits_masked() && roles.predicate_sources == 0 {
        validator.push(
            format!("{path}.fields"),
            ValidationIssueKind::CrossConstraint,
            "masked raw encoding requires a PredicateSource operand field",
        );
    }
}

fn validate_opcode_ambiguity(opcodes: &[OpcodeSpec], validator: &mut Validator) {
    for left_index in 0..opcodes.len() {
        for right_index in left_index + 1..opcodes.len() {
            let left = &opcodes[left_index];
            let right = &opcodes[right_index];
            if left.operation != right.operation || !predication_overlaps(left, right) {
                continue;
            }
            let widths_overlap =
                if left.element_widths.is_empty() || right.element_widths.is_empty() {
                    left.element_widths.is_empty() && right.element_widths.is_empty()
                } else {
                    left.element_widths
                        .iter()
                        .any(|width| right.element_widths.contains(width))
                };
            if widths_overlap {
                validator.push(
                    format!("opcodes[{right_index}]"),
                    ValidationIssueKind::DuplicateCapability,
                    format!(
                        "opcode capability overlaps opcodes[{left_index}] for the same operation, width, and mask form"
                    ),
                );
            }
        }
    }
}

fn predication_overlaps(left: &OpcodeSpec, right: &OpcodeSpec) -> bool {
    (left.predication.permits_unmasked() && right.predication.permits_unmasked())
        || (left.predication.permits_masked() && right.predication.permits_masked())
}

fn validate_abi(abi: &AbiSpec, registers: &RegisterSpec, validator: &mut Validator) {
    if abi.stack_alignment_bytes == 0 || !abi.stack_alignment_bytes.is_power_of_two() {
        validator.push(
            "abi.stack_alignment_bytes",
            ValidationIssueKind::InvalidValue,
            "stack alignment must be a nonzero power of two",
        );
    }
    validate_ranges(
        "abi.vector_arguments",
        &abi.vector_arguments,
        registers.vector_registers,
        validator,
    );
    validate_ranges(
        "abi.vector_returns",
        &abi.vector_returns,
        registers.vector_registers,
        validator,
    );
    validate_ranges(
        "abi.predicate_arguments",
        &abi.predicate_arguments,
        registers.predicate_registers,
        validator,
    );
    validate_ranges(
        "abi.predicate_returns",
        &abi.predicate_returns,
        registers.predicate_registers,
        validator,
    );
    validate_ranges(
        "abi.callee_saved_vectors",
        &abi.callee_saved_vectors,
        registers.vector_registers,
        validator,
    );
    validate_ranges(
        "abi.callee_saved_predicates",
        &abi.callee_saved_predicates,
        registers.predicate_registers,
        validator,
    );
    validate_disjoint_ranges(
        "abi.vector_arguments",
        &abi.vector_arguments,
        "abi.callee_saved_vectors",
        &abi.callee_saved_vectors,
        validator,
    );
    validate_disjoint_ranges(
        "abi.vector_returns",
        &abi.vector_returns,
        "abi.callee_saved_vectors",
        &abi.callee_saved_vectors,
        validator,
    );
    validate_disjoint_ranges(
        "abi.predicate_arguments",
        &abi.predicate_arguments,
        "abi.callee_saved_predicates",
        &abi.callee_saved_predicates,
        validator,
    );
    validate_disjoint_ranges(
        "abi.predicate_returns",
        &abi.predicate_returns,
        "abi.callee_saved_predicates",
        &abi.callee_saved_predicates,
        validator,
    );
}

fn validate_ranges(
    path: &str,
    ranges: &[RegisterRange],
    register_count: u8,
    validator: &mut Validator,
) {
    for (index, range) in ranges.iter().enumerate() {
        if range.count == 0 || range.end_exclusive() > register_count as u16 {
            validator.push(
                format!("{path}[{index}]"),
                ValidationIssueKind::InvalidValue,
                "ABI register range is empty or outside the declared register file",
            );
        }
        if let Some(previous) = index.checked_sub(1).and_then(|index| ranges.get(index)) {
            if previous.end_exclusive() > range.first as u16 {
                validator.push(
                    format!("{path}[{index}]"),
                    ValidationIssueKind::DuplicateCapability,
                    "ABI register ranges overlap",
                );
            }
        }
    }
}

fn validate_disjoint_ranges(
    left_path: &str,
    left: &[RegisterRange],
    right_path: &str,
    right: &[RegisterRange],
    validator: &mut Validator,
) {
    for left_range in left {
        for right_range in right {
            let overlap = (left_range.first as u16) < right_range.end_exclusive()
                && (right_range.first as u16) < left_range.end_exclusive();
            if overlap {
                validator.push(
                    right_path,
                    ValidationIssueKind::CrossConstraint,
                    format!("register range overlaps {left_path}"),
                );
                return;
            }
        }
    }
}

fn validate_cost(cost: &CostSpec, validator: &mut Validator) {
    validate_operation_cost("cost.scalar_alu", cost.scalar_alu, validator);
    validate_optional_cost("cost.vector_alu", cost.vector_alu, validator);
    validate_optional_cost("cost.vector_load", cost.vector_load, validator);
    validate_optional_cost("cost.vector_store", cost.vector_store, validator);
    validate_optional_cost("cost.predicate", cost.predicate, validator);
    validate_optional_cost(
        "cost.vector_length_setup",
        cost.vector_length_setup,
        validator,
    );
}

fn validate_optional_cost(path: &str, cost: Option<OperationCost>, validator: &mut Validator) {
    if let Some(cost) = cost {
        validate_operation_cost(path, cost, validator);
    }
}

fn validate_operation_cost(path: &str, cost: OperationCost, validator: &mut Validator) {
    if cost.latency == 0 || cost.reciprocal_throughput == 0 {
        validator.push(
            path,
            ValidationIssueKind::InvalidValue,
            "latency and reciprocal throughput costs must both be nonzero",
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_profile_constraints(
    profile: &TargetProfile,
    element_widths: &[ElementWidth],
    vector_length: VectorLength,
    lmuls: &[Lmul],
    mask: &MaskSpec,
    tail: &TailSpec,
    memory: &MemorySpec,
    registers: &RegisterSpec,
    opcodes: &[OpcodeSpec],
    abi: &AbiSpec,
    cost: &CostSpec,
    validator: &mut Validator,
) {
    match profile {
        TargetProfile::ScalarRv64Gc => validate_scalar_profile(
            element_widths,
            vector_length,
            lmuls,
            mask,
            tail,
            memory,
            registers,
            opcodes,
            abi,
            cost,
            validator,
        ),
        TargetProfile::Rvv10Fixed => validate_rvv_profile(
            false,
            element_widths,
            vector_length,
            lmuls,
            mask,
            tail,
            memory,
            registers,
            opcodes,
            abi,
            cost,
            validator,
        ),
        TargetProfile::Rvv10Scalable => validate_rvv_profile(
            true,
            element_widths,
            vector_length,
            lmuls,
            mask,
            tail,
            memory,
            registers,
            opcodes,
            abi,
            cost,
            validator,
        ),
        TargetProfile::CustomPredicated { .. } => validate_custom_profile(
            element_widths,
            vector_length,
            lmuls,
            mask,
            tail,
            memory,
            registers,
            opcodes,
            abi,
            cost,
            validator,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_scalar_profile(
    element_widths: &[ElementWidth],
    vector_length: VectorLength,
    lmuls: &[Lmul],
    mask: &MaskSpec,
    tail: &TailSpec,
    memory: &MemorySpec,
    registers: &RegisterSpec,
    opcodes: &[OpcodeSpec],
    abi: &AbiSpec,
    cost: &CostSpec,
    validator: &mut Validator,
) {
    let vector_state_empty = element_widths.is_empty()
        && matches!(vector_length, VectorLength::Scalar)
        && lmuls.is_empty()
        && matches!(mask.representation, MaskRepresentation::None)
        && mask.inactive_lane_policies.is_empty()
        && tail.policies.is_empty()
        && memory.modes.is_empty()
        && memory.maximum_segment_fields == 0
        && !memory.fault_only_first
        && matches!(
            memory.misaligned,
            crate::codegen::vector::MisalignedAccess::Unsupported
        )
        && registers.vector_registers == 0
        && registers.predicate_registers == 0
        && registers.dedicated_mask.is_none()
        && !registers.aligned_lmul_groups
        && opcodes.is_empty();
    if !vector_state_empty {
        validator.push(
            "profile",
            ValidationIssueKind::CrossConstraint,
            "ScalarRv64Gc must not declare vector capabilities",
        );
    }
    if abi.convention != VectorCallingConvention::None
        || abi.stack_alignment_bytes != 16
        || !abi_ranges_empty(abi)
        || abi.preserves_vector_length_state
    {
        validator.push(
            "abi",
            ValidationIssueKind::CrossConstraint,
            "ScalarRv64Gc requires a vector-free ABI",
        );
    }
    if cost.vector_scale != VectorCostScale::NotApplicable || any_vector_cost(cost) {
        validator.push(
            "cost",
            ValidationIssueKind::CrossConstraint,
            "ScalarRv64Gc must not declare vector costs",
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_rvv_profile(
    scalable: bool,
    element_widths: &[ElementWidth],
    vector_length: VectorLength,
    lmuls: &[Lmul],
    mask: &MaskSpec,
    tail: &TailSpec,
    memory: &MemorySpec,
    registers: &RegisterSpec,
    opcodes: &[OpcodeSpec],
    abi: &AbiSpec,
    cost: &CostSpec,
    validator: &mut Validator,
) {
    let length_matches = matches!(
        (scalable, vector_length),
        (false, VectorLength::Fixed { .. }) | (true, VectorLength::Scalable { .. })
    );
    if !length_matches {
        validator.push(
            "vector_length",
            ValidationIssueKind::CrossConstraint,
            "RVV fixed/scalable profile kind must match its vector length model",
        );
    }
    if let Some(vector_bits) = vector_length.minimum_vector_bits() {
        if !(128..=65_536).contains(&vector_bits) || !vector_bits.is_power_of_two() {
            validator.push(
                "vector_length",
                ValidationIssueKind::CrossConstraint,
                "RVV 1.0 VLEN must be a power of two from 128 through 65536 bits",
            );
        }
    }
    let required_widths = [
        ElementWidth::Bits8,
        ElementWidth::Bits16,
        ElementWidth::Bits32,
        ElementWidth::Bits64,
    ];
    if element_widths != required_widths {
        validator.push(
            "element_widths",
            ValidationIssueKind::CrossConstraint,
            "the full RVV 1.0 profile requires exactly e8, e16, e32, and e64",
        );
    }
    let required_lmuls = [
        Lmul::FractionalEighth,
        Lmul::FractionalQuarter,
        Lmul::FractionalHalf,
        Lmul::One,
        Lmul::Two,
        Lmul::Four,
        Lmul::Eight,
    ];
    if lmuls != required_lmuls {
        validator.push(
            "lmuls",
            ValidationIssueKind::CrossConstraint,
            "the full RVV 1.0 profile requires fractional LMUL through LMUL=8",
        );
    }
    if mask.representation != MaskRepresentation::VectorRegister(0)
        || !mask
            .inactive_lane_policies
            .contains(&InactiveLanePolicy::Agnostic)
        || !mask
            .inactive_lane_policies
            .contains(&InactiveLanePolicy::Undisturbed)
        || mask
            .inactive_lane_policies
            .iter()
            .any(|policy| matches!(policy, InactiveLanePolicy::Merge | InactiveLanePolicy::Zero))
    {
        validator.push(
            "mask",
            ValidationIssueKind::CrossConstraint,
            "RVV 1.0 requires v0 masks with agnostic and undisturbed inactive-lane policies",
        );
    }
    if !tail.policies.contains(&TailPolicy::Agnostic)
        || !tail.policies.contains(&TailPolicy::Undisturbed)
        || tail.policies.contains(&TailPolicy::Zero)
    {
        validator.push(
            "tail",
            ValidationIssueKind::CrossConstraint,
            "RVV 1.0 requires agnostic and undisturbed tail policies",
        );
    }
    if registers.vector_registers != 32
        || registers.predicate_registers != 0
        || registers.dedicated_mask != Some(RegisterRef::Vector(0))
        || !registers.aligned_lmul_groups
    {
        validator.push(
            "registers",
            ValidationIssueKind::CrossConstraint,
            "RVV 1.0 requires v0-v31, v0 as mask, and aligned LMUL groups",
        );
    }
    let required_memory_modes = [
        VectorMemoryMode::UnitStride,
        VectorMemoryMode::ConstantStride,
        VectorMemoryMode::IndexedUnordered,
        VectorMemoryMode::IndexedOrdered,
        VectorMemoryMode::Segmented,
    ];
    if memory.modes != required_memory_modes
        || memory.maximum_segment_fields != 8
        || !memory.fault_only_first
    {
        validator.push(
            "memory",
            ValidationIssueKind::CrossConstraint,
            "the full RVV 1.0 profile requires standard unit/strided/indexed/segmented modes and fault-only-first loads",
        );
    }
    if abi.convention != VectorCallingConvention::RiscVStandard
        || !abi_ranges_empty(abi)
        || abi.preserves_vector_length_state
        || abi.stack_alignment_bytes != 16
    {
        validator.push(
            "abi",
            ValidationIssueKind::CrossConstraint,
            "RVV built-ins use the standard psABI convention with caller-saved vector state",
        );
    }
    let expected_scale = if scalable {
        VectorCostScale::PerVscale
    } else {
        VectorCostScale::FixedVector
    };
    if cost.vector_scale != expected_scale || !vector_costs_complete(cost) {
        validator.push(
            "cost",
            ValidationIssueKind::CrossConstraint,
            "RVV profile requires complete vector costs with fixed/scalable cost scale matching VLEN",
        );
    }

    require_rvv_operations(opcodes, element_widths, validator);
}

fn require_rvv_operations(
    opcodes: &[OpcodeSpec],
    element_widths: &[ElementWidth],
    validator: &mut Validator,
) {
    for operation in [
        VectorOperation::ConfigureVectorLength,
        VectorOperation::ConfigureVectorLengthImmediate,
    ] {
        require_opcode(opcodes, operation, None, false, "opcodes", validator);
    }
    for width in element_widths {
        require_opcode(
            opcodes,
            VectorOperation::BroadcastScalar,
            Some(*width),
            false,
            "opcodes",
            validator,
        );
        for operation in [
            VectorOperation::UnitStrideLoad,
            VectorOperation::UnitStrideStore,
            VectorOperation::IntegerAdd,
            VectorOperation::IntegerSubtract,
            VectorOperation::IntegerMultiply,
            VectorOperation::BitwiseAnd,
            VectorOperation::BitwiseOr,
            VectorOperation::BitwiseXor,
            VectorOperation::CompareEqualMask,
        ] {
            require_opcode(
                opcodes,
                operation,
                Some(*width),
                false,
                "opcodes",
                validator,
            );
            require_opcode(opcodes, operation, Some(*width), true, "opcodes", validator);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_custom_profile(
    element_widths: &[ElementWidth],
    vector_length: VectorLength,
    lmuls: &[Lmul],
    mask: &MaskSpec,
    tail: &TailSpec,
    memory: &MemorySpec,
    registers: &RegisterSpec,
    opcodes: &[OpcodeSpec],
    abi: &AbiSpec,
    cost: &CostSpec,
    validator: &mut Validator,
) {
    if element_widths.is_empty() {
        validator.push(
            "element_widths",
            ValidationIssueKind::InvalidValue,
            "CustomPredicated requires at least one element width",
        );
    }
    if matches!(vector_length, VectorLength::Scalar) {
        validator.push(
            "vector_length",
            ValidationIssueKind::CrossConstraint,
            "CustomPredicated requires fixed or scalable vector length",
        );
    }
    if lmuls.is_empty() || !lmuls.contains(&Lmul::One) {
        validator.push(
            "lmuls",
            ValidationIssueKind::CrossConstraint,
            "CustomPredicated requires at least LMUL=1",
        );
    }
    if mask.representation != MaskRepresentation::PredicateRegisters
        || registers.predicate_registers == 0
    {
        validator.push(
            "mask",
            ValidationIssueKind::CrossConstraint,
            "CustomPredicated requires a nonempty predicate register file",
        );
    }
    if !matches!(
        registers.dedicated_mask,
        Some(RegisterRef::Predicate(register)) if register < registers.predicate_registers
    ) {
        validator.push(
            "registers.dedicated_mask",
            ValidationIssueKind::CrossConstraint,
            "CustomPredicated requires an in-range dedicated predicate mask register",
        );
    }
    if tail.policies.is_empty() {
        validator.push(
            "tail.policies",
            ValidationIssueKind::InvalidValue,
            "CustomPredicated requires an explicit tail policy",
        );
    }
    if registers.vector_registers == 0 {
        validator.push(
            "registers.vector_registers",
            ValidationIssueKind::InvalidValue,
            "CustomPredicated requires vector registers",
        );
    }
    if !memory.modes.contains(&VectorMemoryMode::UnitStride) {
        validator.push(
            "memory.modes",
            ValidationIssueKind::CrossConstraint,
            "CustomPredicated executable profile requires unit-stride memory",
        );
    }
    if abi.convention != VectorCallingConvention::CustomPredicated {
        validator.push(
            "abi.convention",
            ValidationIssueKind::CrossConstraint,
            "CustomPredicated requires its explicit calling convention",
        );
    }
    let expected_scale = match vector_length {
        VectorLength::Fixed { .. } => VectorCostScale::FixedVector,
        VectorLength::Scalable { .. } => VectorCostScale::PerVscale,
        VectorLength::Scalar => VectorCostScale::NotApplicable,
    };
    if cost.vector_scale != expected_scale || !vector_costs_complete(cost) {
        validator.push(
            "cost",
            ValidationIssueKind::CrossConstraint,
            "CustomPredicated requires complete costs matching its fixed/scalable length model",
        );
    }

    for width in element_widths {
        for operation in [
            VectorOperation::UnitStrideLoad,
            VectorOperation::UnitStrideStore,
            VectorOperation::IntegerAdd,
            VectorOperation::CompareEqualMask,
        ] {
            require_opcode(
                opcodes,
                operation,
                Some(*width),
                false,
                "opcodes",
                validator,
            );
            require_opcode(opcodes, operation, Some(*width), true, "opcodes", validator);
        }
    }
    if matches!(vector_length, VectorLength::Scalable { .. })
        && !supports_opcode(opcodes, VectorOperation::ConfigureVectorLength, None, false)
        && !supports_opcode(
            opcodes,
            VectorOperation::ConfigureVectorLengthImmediate,
            None,
            false,
        )
    {
        validator.push(
            "opcodes",
            ValidationIssueKind::CrossConstraint,
            "scalable CustomPredicated profile requires a vector-length configuration opcode",
        );
    }
}

fn require_opcode(
    opcodes: &[OpcodeSpec],
    operation: VectorOperation,
    width: Option<ElementWidth>,
    masked: bool,
    path: &str,
    validator: &mut Validator,
) {
    if !supports_opcode(opcodes, operation, width, masked) {
        let width_description = match width {
            Some(width) => format!(" for e{}", width.bits()),
            None => String::new(),
        };
        let mask_description = if masked { "masked" } else { "unmasked" };
        validator.push(
            path,
            ValidationIssueKind::CrossConstraint,
            format!("missing {mask_description} {operation:?}{width_description} capability"),
        );
    }
}

fn supports_opcode(
    opcodes: &[OpcodeSpec],
    operation: VectorOperation,
    width: Option<ElementWidth>,
    masked: bool,
) -> bool {
    opcodes.iter().any(|opcode| {
        opcode.operation == operation
            && match width {
                Some(width) => opcode.element_widths.contains(&width),
                None => opcode.element_widths.is_empty(),
            }
            && if masked {
                opcode.predication.permits_masked()
            } else {
                opcode.predication.permits_unmasked()
            }
    })
}

fn abi_ranges_empty(abi: &AbiSpec) -> bool {
    abi.vector_arguments.is_empty()
        && abi.vector_returns.is_empty()
        && abi.predicate_arguments.is_empty()
        && abi.predicate_returns.is_empty()
        && abi.callee_saved_vectors.is_empty()
        && abi.callee_saved_predicates.is_empty()
}

fn vector_costs_complete(cost: &CostSpec) -> bool {
    cost.vector_alu.is_some()
        && cost.vector_load.is_some()
        && cost.vector_store.is_some()
        && cost.predicate.is_some()
        && cost.vector_length_setup.is_some()
}

fn any_vector_cost(cost: &CostSpec) -> bool {
    cost.vector_alu.is_some()
        || cost.vector_load.is_some()
        || cost.vector_store.is_some()
        || cost.predicate.is_some()
        || cost.vector_length_setup.is_some()
}

fn valid_identifier(value: &str) -> bool {
    if value.is_empty() || value.len() > 64 {
        return false;
    }
    let mut characters = value.bytes();
    let Some(first) = characters.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == b'_')
        && characters.all(|character| character.is_ascii_alphanumeric() || character == b'_')
}

fn valid_mnemonic(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 64
        && value
            .bytes()
            .next()
            .is_some_and(|first| first.is_ascii_alphabetic())
        && value
            .bytes()
            .all(|character| character.is_ascii_alphanumeric() || matches!(character, b'_' | b'.'))
}

#[derive(Default)]
struct Validator {
    issues: Vec<ValidationIssue>,
}

impl Validator {
    fn require(&mut self, present: bool, path: &'static str) {
        if !present {
            self.push(
                path,
                ValidationIssueKind::MissingField,
                "required target spec field is missing",
            );
        }
    }

    fn push(
        &mut self,
        path: impl Into<String>,
        kind: ValidationIssueKind,
        message: impl Into<String>,
    ) {
        self.issues.push(issue(path, kind, message));
    }

    fn is_empty(&self) -> bool {
        self.issues.is_empty()
    }

    fn finish(self) -> SpecValidationErrors {
        SpecValidationErrors {
            issues: self.issues,
        }
    }
}
