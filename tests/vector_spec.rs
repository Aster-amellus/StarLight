use std::collections::BTreeSet;
use std::error::Error;
use std::io;

use starlight_compiler::codegen::target::{
    BuiltinProfile, DraftSpec, ExecutableSpec, SpecValidationErrors, TARGET_SPEC_SCHEMA_VERSION,
    TargetProfile, ValidationIssueKind,
};
use starlight_compiler::codegen::vector::{
    AbiSpec, ElementWidth, EncodingFieldRole, InactiveLanePolicy, InstructionWidth, Lmul,
    MaskRepresentation, OpcodeEncoding, OpcodeSpec, PredicationMode, RawEncodingField,
    RawInsnEncoding, RegisterRange, RegisterRef, VectorCallingConvention, VectorCostScale,
    VectorLength, VectorOperation,
};

#[test]
fn default_profile_remains_scalar_rv64gc() -> Result<(), Box<dyn Error>> {
    let profile = BuiltinProfile::default();
    assert_eq!(profile, BuiltinProfile::ScalarRv64Gc);

    let executable = profile.executable()?;
    assert_eq!(executable.schema_version(), TARGET_SPEC_SCHEMA_VERSION);
    assert_eq!(executable.profile(), &TargetProfile::ScalarRv64Gc);
    assert!(!executable.supports_vectors());
    assert!(executable.element_widths().is_empty());
    assert!(executable.lmuls().is_empty());
    assert!(executable.opcodes().is_empty());
    Ok(())
}

#[test]
fn rvv_fixed_profile_exposes_required_lowering_matrix() -> Result<(), Box<dyn Error>> {
    let executable = BuiltinProfile::Rvv10Fixed { vector_bits: 128 }.executable()?;
    assert_eq!(
        executable.vector_length(),
        VectorLength::Fixed { vector_bits: 128 }
    );
    assert_eq!(executable.cost().vector_scale, VectorCostScale::FixedVector);
    assert_eq!(
        executable.registers().dedicated_mask,
        Some(RegisterRef::Vector(0))
    );

    for operation in [
        VectorOperation::ConfigureVectorLength,
        VectorOperation::ConfigureVectorLengthImmediate,
    ] {
        assert!(executable.opcode_for(operation, None, false).is_some());
        assert!(executable.opcode_for(operation, None, true).is_none());
    }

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
        assert!(
            executable
                .opcode_for(operation, Some(ElementWidth::Bits32), false)
                .is_some(),
            "missing unmasked {operation:?}"
        );
        assert!(
            executable
                .opcode_for(operation, Some(ElementWidth::Bits32), true)
                .is_some(),
            "missing masked {operation:?}"
        );
    }

    assert!(executable.supports_vector_type(ElementWidth::Bits16, Lmul::FractionalEighth));
    assert!(!executable.supports_vector_type(ElementWidth::Bits64, Lmul::FractionalEighth));
    assert!(executable.supports_vector_type(ElementWidth::Bits64, Lmul::One));

    let Some(broadcast) = executable.opcode_for(
        VectorOperation::BroadcastScalar,
        Some(ElementWidth::Bits32),
        false,
    ) else {
        return Err(io::Error::other("missing RVV e32 scalar broadcast").into());
    };
    assert_eq!(broadcast.predication, PredicationMode::UnmaskedOnly);
    let OpcodeEncoding::Mnemonic(mnemonic) = &broadcast.encoding else {
        return Err(io::Error::other("RVV scalar broadcast was not a mnemonic").into());
    };
    assert_eq!(mnemonic.mnemonic, "vmv.v.x");
    assert!(
        executable
            .opcode_for(
                VectorOperation::BroadcastScalar,
                Some(ElementWidth::Bits32),
                true,
            )
            .is_none()
    );
    Ok(())
}

#[test]
fn scalable_profile_keeps_vscale_costs_and_no_fixed_width_claim() -> Result<(), Box<dyn Error>> {
    let executable = BuiltinProfile::Rvv10Scalable {
        minimum_vector_bits: 256,
    }
    .executable()?;
    assert_eq!(
        executable.vector_length(),
        VectorLength::Scalable {
            minimum_vector_bits: 256
        }
    );
    assert_eq!(executable.cost().vector_scale, VectorCostScale::PerVscale);
    assert_eq!(executable.profile(), &TargetProfile::Rvv10Scalable);
    Ok(())
}

#[test]
fn rvv_profile_accepts_partial_opcode_capabilities() -> Result<(), Box<dyn Error>> {
    let mut partial = BuiltinProfile::Rvv10Scalable {
        minimum_vector_bits: 128,
    }
    .draft();
    if let Some(opcodes) = &mut partial.opcodes {
        opcodes.retain(|opcode| {
            opcode.operation != VectorOperation::ConfigureVectorLengthImmediate
                && opcode.operation != VectorOperation::BroadcastScalar
        });
    }
    let executable = partial.validate()?;
    assert!(
        executable
            .opcode_for(VectorOperation::ConfigureVectorLength, None, false)
            .is_some()
    );
    assert!(
        executable
            .opcode_for(VectorOperation::ConfigureVectorLengthImmediate, None, false)
            .is_none()
    );
    assert!(
        executable
            .opcode_for(
                VectorOperation::BroadcastScalar,
                Some(ElementWidth::Bits32),
                false,
            )
            .is_none()
    );

    let mut no_vset = BuiltinProfile::Rvv10Scalable {
        minimum_vector_bits: 128,
    }
    .draft();
    if let Some(opcodes) = &mut no_vset.opcodes {
        opcodes.retain(|opcode| {
            !matches!(
                opcode.operation,
                VectorOperation::ConfigureVectorLength
                    | VectorOperation::ConfigureVectorLengthImmediate
            )
        });
    }
    let errors = rejected(no_vset.validate())?;
    assert!(errors.has("opcodes", ValidationIssueKind::CrossConstraint));
    Ok(())
}

#[test]
fn incomplete_and_unknown_drafts_fail_closed_with_field_diagnostics() -> Result<(), Box<dyn Error>>
{
    let errors = rejected(DraftSpec::empty().validate())?;
    assert_eq!(errors.issues().len(), 12);
    assert!(errors.has("schema_version", ValidationIssueKind::MissingField));
    assert!(errors.has("opcodes", ValidationIssueKind::MissingField));
    assert!(errors.has("cost", ValidationIssueKind::MissingField));

    let mut unknown = BuiltinProfile::ScalarRv64Gc.draft();
    unknown.schema_version = Some(TARGET_SPEC_SCHEMA_VERSION + 1);
    let errors = rejected(unknown.validate())?;
    assert!(errors.has(
        "schema_version",
        ValidationIssueKind::UnsupportedSchemaVersion
    ));
    Ok(())
}

#[test]
fn profile_cross_constraints_reject_mismatched_length_and_cost() -> Result<(), Box<dyn Error>> {
    let mut draft = BuiltinProfile::Rvv10Fixed { vector_bits: 128 }.draft();
    draft.vector_length = Some(VectorLength::Scalable {
        minimum_vector_bits: 128,
    });
    if let Some(cost) = &mut draft.cost {
        cost.vector_scale = VectorCostScale::PerVscale;
    }
    let errors = rejected(draft.validate())?;
    assert!(errors.has("vector_length", ValidationIssueKind::CrossConstraint));
    assert!(errors.has("cost", ValidationIssueKind::CrossConstraint));

    let invalid_vlen = BuiltinProfile::Rvv10Fixed { vector_bits: 96 };
    let errors = rejected(invalid_vlen.executable())?;
    assert!(errors.has("vector_length", ValidationIssueKind::CrossConstraint));
    Ok(())
}

#[test]
fn duplicate_capabilities_are_diagnosed_before_normalization() -> Result<(), Box<dyn Error>> {
    let mut draft = BuiltinProfile::Rvv10Fixed { vector_bits: 128 }.draft();
    if let Some(widths) = &mut draft.element_widths {
        widths.push(ElementWidth::Bits32);
    }
    if let Some(lmuls) = &mut draft.lmuls {
        lmuls.push(Lmul::One);
    }
    if let Some(opcodes) = &mut draft.opcodes
        && let Some(opcode) = opcodes
            .iter_mut()
            .find(|opcode| opcode.operation == VectorOperation::IntegerAdd)
    {
        opcode.element_widths.push(ElementWidth::Bits32);
    }
    if let Some(abi) = &mut draft.abi {
        let range = RegisterRange { first: 8, count: 1 };
        abi.vector_arguments.push(range);
        abi.vector_arguments.push(range);
    }

    let errors = rejected(draft.validate())?;
    for path in ["element_widths", "lmuls", "opcodes", "abi.vector_arguments"] {
        assert!(errors.issues().iter().any(|issue| {
            issue.kind() == ValidationIssueKind::DuplicateCapability
                && issue.path().starts_with(path)
        }));
    }
    Ok(())
}

#[test]
fn normalized_hash_is_order_independent_and_schema_stable() -> Result<(), Box<dyn Error>> {
    let original = BuiltinProfile::Rvv10Fixed { vector_bits: 128 }.draft();
    let mut reordered = original.clone();
    reverse(&mut reordered.element_widths);
    reverse(&mut reordered.lmuls);
    if let Some(mask) = &mut reordered.mask {
        mask.inactive_lane_policies.reverse();
    }
    if let Some(tail) = &mut reordered.tail {
        tail.policies.reverse();
    }
    if let Some(memory) = &mut reordered.memory {
        memory.modes.reverse();
    }
    if let Some(opcodes) = &mut reordered.opcodes {
        opcodes.reverse();
        for opcode in opcodes {
            opcode.element_widths.reverse();
        }
    }

    let original = original.validate()?;
    let reordered = reordered.validate()?;
    assert_eq!(original, reordered);
    assert_eq!(original.normalized_hash(), reordered.normalized_hash());
    assert_eq!(original.normalized_hash().to_hex().len(), 64);
    // This fingerprint includes the required RVV scalar-broadcast capability
    // (`vmv.v.x`) for every supported element width.
    assert_eq!(
        original.normalized_hash().to_hex(),
        "64247b3c275896429ec32e3f9de237f5c18b01fe41561d4d6e15fefdec74b51c"
    );

    let scalable = BuiltinProfile::Rvv10Scalable {
        minimum_vector_bits: 128,
    }
    .executable()?;
    assert_ne!(original.normalized_hash(), scalable.normalized_hash());
    Ok(())
}

#[test]
fn complete_custom_raw_encoding_reaches_executable_query() -> Result<(), Box<dyn Error>> {
    let executable = custom_draft_with_raw_add().validate()?;
    assert_eq!(
        executable.profile(),
        &TargetProfile::CustomPredicated {
            name: "acme_pred".to_string(),
            revision: 1,
        }
    );
    assert!(executable.data_model().is_none());
    assert!(executable.abi_hash().is_none());
    assert_eq!(
        executable.mask().representation,
        MaskRepresentation::PredicateRegisters
    );
    let Some(opcode) = executable.opcode_for(
        VectorOperation::IntegerAdd,
        Some(ElementWidth::Bits32),
        true,
    ) else {
        return Err(io::Error::other("validated raw add opcode was not queryable").into());
    };
    assert!(matches!(opcode.encoding, OpcodeEncoding::RawInsn(_)));
    assert_eq!(opcode.predication, PredicationMode::OptionalMask);
    Ok(())
}

#[test]
fn incomplete_raw_encoding_never_enters_executable_spec() -> Result<(), Box<dyn Error>> {
    let mut draft = custom_draft_with_raw_add();
    mutate_raw_add(&mut draft, |raw| {
        raw.fields.retain(|field| field.name != "pred");
    });
    let errors = rejected(draft.validate())?;
    assert!(
        errors
            .issues()
            .iter()
            .any(|issue| issue.kind() == ValidationIssueKind::IncompleteEncoding)
    );
    Ok(())
}

#[test]
fn masked_raw_encoding_requires_a_predicate_source() -> Result<(), Box<dyn Error>> {
    let mut draft = custom_draft_with_raw_add();
    mutate_raw_add(&mut draft, |raw| {
        if let Some(field) = raw.fields.iter_mut().find(|field| field.name == "pred") {
            field.role = EncodingFieldRole::Immediate;
        }
    });

    let errors = rejected(draft.validate())?;
    assert!(errors.issues().iter().any(|issue| {
        issue.kind() == ValidationIssueKind::CrossConstraint
            && issue.path().ends_with("encoding.raw.fields")
            && issue.message().contains("PredicateSource")
    }));
    Ok(())
}

#[test]
fn custom_raw_broadcast_requires_vector_destination_and_scalar_source() -> Result<(), Box<dyn Error>>
{
    let mut valid = custom_draft_with_raw_add();
    replace_broadcast_with_raw(&mut valid, complete_raw_broadcast());
    let executable = valid.validate()?;
    assert!(
        executable
            .opcode_for(
                VectorOperation::BroadcastScalar,
                Some(ElementWidth::Bits32),
                false,
            )
            .is_some()
    );

    let mut missing_scalar = custom_draft_with_raw_add();
    let mut raw = complete_raw_broadcast();
    if let Some(field) = raw.fields.iter_mut().find(|field| field.name == "rs1") {
        field.role = EncodingFieldRole::Immediate;
    }
    replace_broadcast_with_raw(&mut missing_scalar, raw);
    let errors = rejected(missing_scalar.validate())?;
    assert!(errors.issues().iter().any(|issue| {
        issue.kind() == ValidationIssueKind::CrossConstraint
            && issue.path().ends_with("encoding.raw.fields")
            && issue.message().contains("selected semantic operation")
    }));

    let mut missing_destination = custom_draft_with_raw_add();
    let mut raw = complete_raw_broadcast();
    if let Some(field) = raw.fields.iter_mut().find(|field| field.name == "vd") {
        field.role = EncodingFieldRole::Immediate;
    }
    replace_broadcast_with_raw(&mut missing_destination, raw);
    let errors = rejected(missing_destination.validate())?;
    assert!(errors.issues().iter().any(|issue| {
        issue.kind() == ValidationIssueKind::CrossConstraint
            && issue.path().ends_with("encoding.raw.fields")
            && issue.message().contains("selected semantic operation")
    }));
    Ok(())
}

#[test]
fn custom_predicated_does_not_require_scalar_broadcast() -> Result<(), Box<dyn Error>> {
    let mut draft = custom_draft_with_raw_add();
    if let Some(opcodes) = &mut draft.opcodes {
        opcodes.retain(|opcode| opcode.operation != VectorOperation::BroadcastScalar);
    }
    let executable = draft.validate()?;
    assert!(
        executable
            .opcode_for(
                VectorOperation::BroadcastScalar,
                Some(ElementWidth::Bits32),
                false,
            )
            .is_none()
    );
    Ok(())
}

#[test]
fn custom_predicated_requires_an_in_range_dedicated_predicate() -> Result<(), Box<dyn Error>> {
    let mut missing = custom_draft_with_raw_add();
    if let Some(registers) = &mut missing.registers {
        registers.dedicated_mask = None;
    }
    let errors = rejected(missing.validate())?;
    assert!(errors.has(
        "registers.dedicated_mask",
        ValidationIssueKind::CrossConstraint
    ));

    let mut out_of_range = custom_draft_with_raw_add();
    if let Some(registers) = &mut out_of_range.registers {
        registers.dedicated_mask = Some(RegisterRef::Predicate(registers.predicate_registers));
    }
    let errors = rejected(out_of_range.validate())?;
    assert!(errors.has(
        "registers.dedicated_mask",
        ValidationIssueKind::InvalidValue
    ));
    assert!(errors.has(
        "registers.dedicated_mask",
        ValidationIssueKind::CrossConstraint
    ));
    Ok(())
}

#[test]
fn overlapping_and_semantically_wrong_raw_fields_are_diagnosed() -> Result<(), Box<dyn Error>> {
    let mut overlapping = custom_draft_with_raw_add();
    mutate_raw_add(&mut overlapping, |raw| {
        if let Some(field) = raw.fields.iter_mut().find(|field| field.name == "vd") {
            field.least_significant_bit = 0;
        }
    });
    let errors = rejected(overlapping.validate())?;
    assert!(
        errors
            .issues()
            .iter()
            .any(|issue| issue.kind() == ValidationIssueKind::OverlappingEncoding)
    );

    let mut wrong_roles = custom_draft_with_raw_add();
    mutate_raw_add(&mut wrong_roles, |raw| {
        if let Some(field) = raw.fields.iter_mut().find(|field| field.name == "vd") {
            field.role = EncodingFieldRole::Immediate;
        }
    });
    let errors = rejected(wrong_roles.validate())?;
    assert!(errors.issues().iter().any(|issue| {
        issue.kind() == ValidationIssueKind::CrossConstraint
            && issue.path().ends_with("encoding.raw.fields")
    }));
    Ok(())
}

#[test]
fn every_schema_field_has_an_official_or_future_mapping() {
    let fields: BTreeSet<_> = ExecutableSpec::field_mappings()
        .iter()
        .map(|mapping| mapping.schema_field)
        .collect();
    let expected: BTreeSet<_> = [
        "schema_version",
        "profile",
        "element_widths",
        "vector_length",
        "lmuls",
        "mask",
        "tail",
        "memory",
        "registers",
        "opcodes",
        "abi",
        "cost",
    ]
    .into_iter()
    .collect();
    assert_eq!(fields, expected);
    assert!(ExecutableSpec::field_mappings().iter().all(|mapping| {
        !mapping.future_spec.is_empty()
            && !mapping.explanation.is_empty()
            && (mapping.official_spec.is_some() || !mapping.future_spec.is_empty())
    }));
}

fn rejected(
    result: Result<ExecutableSpec, SpecValidationErrors>,
) -> Result<SpecValidationErrors, Box<dyn Error>> {
    match result {
        Ok(_) => Err(io::Error::other("invalid draft unexpectedly became executable").into()),
        Err(errors) => Ok(errors),
    }
}

fn reverse<T>(values: &mut Option<Vec<T>>) {
    if let Some(values) = values {
        values.reverse();
    }
}

fn custom_draft_with_raw_add() -> DraftSpec {
    let mut draft = BuiltinProfile::Rvv10Fixed { vector_bits: 128 }.draft();
    draft.profile = Some(TargetProfile::CustomPredicated {
        name: "acme_pred".to_string(),
        revision: 1,
    });
    if let Some(mask) = &mut draft.mask {
        mask.representation = MaskRepresentation::PredicateRegisters;
        mask.inactive_lane_policies =
            vec![InactiveLanePolicy::Merge, InactiveLanePolicy::Undisturbed];
    }
    if let Some(registers) = &mut draft.registers {
        registers.vector_registers = 16;
        registers.predicate_registers = 8;
        registers.dedicated_mask = Some(RegisterRef::Predicate(0));
    }
    draft.abi = Some(AbiSpec {
        convention: VectorCallingConvention::CustomPredicated,
        stack_alignment_bytes: 16,
        vector_arguments: Vec::new(),
        vector_returns: Vec::new(),
        predicate_arguments: Vec::new(),
        predicate_returns: Vec::new(),
        callee_saved_vectors: Vec::new(),
        callee_saved_predicates: Vec::new(),
        preserves_vector_length_state: false,
    });
    mutate_raw_add(&mut draft, |raw| {
        *raw = complete_raw_add();
    });
    draft
}

fn mutate_raw_add(draft: &mut DraftSpec, mut mutate: impl FnMut(&mut RawInsnEncoding)) {
    let Some(opcodes) = &mut draft.opcodes else {
        return;
    };
    for opcode in opcodes {
        if opcode.operation != VectorOperation::IntegerAdd {
            continue;
        }
        if !matches!(opcode.encoding, OpcodeEncoding::RawInsn(_)) {
            opcode.encoding = OpcodeEncoding::RawInsn(complete_raw_add());
        }
        if let OpcodeEncoding::RawInsn(raw) = &mut opcode.encoding {
            mutate(raw);
        }
        return;
    }
}

fn replace_broadcast_with_raw(draft: &mut DraftSpec, raw: RawInsnEncoding) {
    let Some(opcodes) = &mut draft.opcodes else {
        return;
    };
    if let Some(opcode) = opcodes
        .iter_mut()
        .find(|opcode| opcode.operation == VectorOperation::BroadcastScalar)
    {
        opcode.element_widths = vec![ElementWidth::Bits32];
        opcode.predication = PredicationMode::UnmaskedOnly;
        opcode.encoding = OpcodeEncoding::RawInsn(raw);
    } else {
        opcodes.push(OpcodeSpec {
            operation: VectorOperation::BroadcastScalar,
            element_widths: vec![ElementWidth::Bits32],
            predication: PredicationMode::UnmaskedOnly,
            encoding: OpcodeEncoding::RawInsn(raw),
        });
    }
}

fn complete_raw_add() -> RawInsnEncoding {
    RawInsnEncoding {
        instruction_width: InstructionWidth::Bits32,
        fixed_mask: 0xfe00_007f,
        fixed_value: (0x2a << 25) | 0x0b,
        fields: vec![
            RawEncodingField {
                name: "vd".to_string(),
                role: EncodingFieldRole::VectorDestination,
                least_significant_bit: 7,
                width: 5,
            },
            RawEncodingField {
                name: "pred".to_string(),
                role: EncodingFieldRole::PredicateSource,
                least_significant_bit: 12,
                width: 3,
            },
            RawEncodingField {
                name: "vs1".to_string(),
                role: EncodingFieldRole::VectorSource,
                least_significant_bit: 15,
                width: 5,
            },
            RawEncodingField {
                name: "vs2".to_string(),
                role: EncodingFieldRole::VectorSource,
                least_significant_bit: 20,
                width: 5,
            },
        ],
    }
}

fn complete_raw_broadcast() -> RawInsnEncoding {
    RawInsnEncoding {
        instruction_width: InstructionWidth::Bits32,
        fixed_mask: 0xfff0_707f,
        fixed_value: 0x5e00_4057,
        fields: vec![
            RawEncodingField {
                name: "vd".to_string(),
                role: EncodingFieldRole::VectorDestination,
                least_significant_bit: 7,
                width: 5,
            },
            RawEncodingField {
                name: "rs1".to_string(),
                role: EncodingFieldRole::ScalarSource,
                least_significant_bit: 15,
                width: 5,
            },
        ],
    }
}
