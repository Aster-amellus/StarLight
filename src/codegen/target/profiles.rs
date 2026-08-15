use crate::codegen::target::{
    DraftSpec, ExecutableSpec, SpecValidationErrors, TARGET_SPEC_SCHEMA_VERSION, TargetProfile,
};
use crate::codegen::vector::{
    AbiSpec, CostSpec, CostUnit, ElementWidth, InactiveLanePolicy, Lmul, MaskRepresentation,
    MaskSpec, MemorySpec, MisalignedAccess, MnemonicEncoding, OpcodeEncoding, OpcodeSpec,
    OperationCost, PredicationMode, RegisterRef, RegisterSpec, TailPolicy, TailSpec,
    VectorCallingConvention, VectorCostScale, VectorLength, VectorMemoryMode, VectorOperation,
};

/// Built-in, fully specified target profiles.
///
/// The default is deliberately the existing scalar RV64GC target.  Merely
/// adding this target model therefore cannot enable vector emission.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BuiltinProfile {
    #[default]
    ScalarRv64Gc,
    Rvv10Fixed {
        vector_bits: u32,
    },
    Rvv10Scalable {
        minimum_vector_bits: u32,
    },
}

impl BuiltinProfile {
    pub fn draft(self) -> DraftSpec {
        match self {
            Self::ScalarRv64Gc => scalar_rv64gc(),
            Self::Rvv10Fixed { vector_bits } => rvv10(
                TargetProfile::Rvv10Fixed,
                VectorLength::Fixed { vector_bits },
                VectorCostScale::FixedVector,
            ),
            Self::Rvv10Scalable {
                minimum_vector_bits,
            } => rvv10(
                TargetProfile::Rvv10Scalable,
                VectorLength::Scalable {
                    minimum_vector_bits,
                },
                VectorCostScale::PerVscale,
            ),
        }
    }

    pub fn executable(self) -> Result<ExecutableSpec, SpecValidationErrors> {
        self.draft().validate()
    }
}

impl DraftSpec {
    /// Start a declarative custom-predicated draft with identity fields filled.
    /// All capability fields remain mandatory and must be supplied explicitly.
    pub fn custom_predicated(name: impl Into<String>, revision: u32) -> Self {
        Self {
            schema_version: Some(TARGET_SPEC_SCHEMA_VERSION),
            profile: Some(TargetProfile::CustomPredicated {
                name: name.into(),
                revision,
            }),
            ..Self::empty()
        }
    }
}

fn scalar_rv64gc() -> DraftSpec {
    DraftSpec {
        schema_version: Some(TARGET_SPEC_SCHEMA_VERSION),
        profile: Some(TargetProfile::ScalarRv64Gc),
        element_widths: Some(Vec::new()),
        vector_length: Some(VectorLength::Scalar),
        lmuls: Some(Vec::new()),
        mask: Some(MaskSpec {
            representation: MaskRepresentation::None,
            inactive_lane_policies: Vec::new(),
        }),
        tail: Some(TailSpec {
            policies: Vec::new(),
        }),
        memory: Some(MemorySpec {
            modes: Vec::new(),
            maximum_segment_fields: 0,
            fault_only_first: false,
            misaligned: MisalignedAccess::Unsupported,
        }),
        registers: Some(RegisterSpec {
            vector_registers: 0,
            predicate_registers: 0,
            dedicated_mask: None,
            aligned_lmul_groups: false,
        }),
        opcodes: Some(Vec::new()),
        abi: Some(AbiSpec {
            convention: VectorCallingConvention::None,
            stack_alignment_bytes: 16,
            vector_arguments: Vec::new(),
            vector_returns: Vec::new(),
            predicate_arguments: Vec::new(),
            predicate_returns: Vec::new(),
            callee_saved_vectors: Vec::new(),
            callee_saved_predicates: Vec::new(),
            preserves_vector_length_state: false,
        }),
        cost: Some(CostSpec {
            unit: CostUnit::AbstractUnits,
            vector_scale: VectorCostScale::NotApplicable,
            scalar_alu: unit_cost(),
            vector_alu: None,
            vector_load: None,
            vector_store: None,
            predicate: None,
            vector_length_setup: None,
        }),
    }
}

fn rvv10(
    profile: TargetProfile,
    vector_length: VectorLength,
    vector_scale: VectorCostScale,
) -> DraftSpec {
    let widths = vec![
        ElementWidth::Bits8,
        ElementWidth::Bits16,
        ElementWidth::Bits32,
        ElementWidth::Bits64,
    ];

    DraftSpec {
        schema_version: Some(TARGET_SPEC_SCHEMA_VERSION),
        profile: Some(profile),
        element_widths: Some(widths.clone()),
        vector_length: Some(vector_length),
        lmuls: Some(vec![
            Lmul::FractionalEighth,
            Lmul::FractionalQuarter,
            Lmul::FractionalHalf,
            Lmul::One,
            Lmul::Two,
            Lmul::Four,
            Lmul::Eight,
        ]),
        mask: Some(MaskSpec {
            representation: MaskRepresentation::VectorRegister(0),
            inactive_lane_policies: vec![
                InactiveLanePolicy::Agnostic,
                InactiveLanePolicy::Undisturbed,
            ],
        }),
        tail: Some(TailSpec {
            policies: vec![TailPolicy::Agnostic, TailPolicy::Undisturbed],
        }),
        memory: Some(MemorySpec {
            modes: vec![
                VectorMemoryMode::UnitStride,
                VectorMemoryMode::ConstantStride,
                VectorMemoryMode::IndexedUnordered,
                VectorMemoryMode::IndexedOrdered,
                VectorMemoryMode::Segmented,
            ],
            maximum_segment_fields: 8,
            fault_only_first: true,
            // The V extension does not by itself guarantee that the platform
            // supports misaligned vector accesses; stay conservative.
            misaligned: MisalignedAccess::Unsupported,
        }),
        registers: Some(RegisterSpec {
            vector_registers: 32,
            predicate_registers: 0,
            dedicated_mask: Some(RegisterRef::Vector(0)),
            aligned_lmul_groups: true,
        }),
        opcodes: Some(rvv10_opcodes(&widths)),
        abi: Some(AbiSpec {
            convention: VectorCallingConvention::RiscVStandard,
            stack_alignment_bytes: 16,
            vector_arguments: Vec::new(),
            vector_returns: Vec::new(),
            predicate_arguments: Vec::new(),
            predicate_returns: Vec::new(),
            callee_saved_vectors: Vec::new(),
            callee_saved_predicates: Vec::new(),
            preserves_vector_length_state: false,
        }),
        cost: Some(CostSpec {
            unit: CostUnit::AbstractUnits,
            vector_scale,
            scalar_alu: unit_cost(),
            vector_alu: Some(unit_cost()),
            vector_load: Some(unit_cost()),
            vector_store: Some(unit_cost()),
            predicate: Some(unit_cost()),
            vector_length_setup: Some(unit_cost()),
        }),
    }
}

fn unit_cost() -> OperationCost {
    OperationCost {
        latency: 1,
        reciprocal_throughput: 1,
    }
}

fn rvv10_opcodes(widths: &[ElementWidth]) -> Vec<OpcodeSpec> {
    let mut opcodes = vec![
        mnemonic_opcode(
            VectorOperation::ConfigureVectorLength,
            Vec::new(),
            PredicationMode::UnmaskedOnly,
            "vsetvli",
        ),
        mnemonic_opcode(
            VectorOperation::ConfigureVectorLengthImmediate,
            Vec::new(),
            PredicationMode::UnmaskedOnly,
            "vsetivli",
        ),
        mnemonic_opcode(
            VectorOperation::BroadcastScalar,
            widths.to_vec(),
            PredicationMode::UnmaskedOnly,
            "vmv.v.x",
        ),
        mnemonic_opcode(
            VectorOperation::IntegerAdd,
            widths.to_vec(),
            PredicationMode::OptionalMask,
            "vadd.vv",
        ),
        mnemonic_opcode(
            VectorOperation::IntegerSubtract,
            widths.to_vec(),
            PredicationMode::OptionalMask,
            "vsub.vv",
        ),
        mnemonic_opcode(
            VectorOperation::IntegerMultiply,
            widths.to_vec(),
            PredicationMode::OptionalMask,
            "vmul.vv",
        ),
        mnemonic_opcode(
            VectorOperation::BitwiseAnd,
            widths.to_vec(),
            PredicationMode::OptionalMask,
            "vand.vv",
        ),
        mnemonic_opcode(
            VectorOperation::BitwiseOr,
            widths.to_vec(),
            PredicationMode::OptionalMask,
            "vor.vv",
        ),
        mnemonic_opcode(
            VectorOperation::BitwiseXor,
            widths.to_vec(),
            PredicationMode::OptionalMask,
            "vxor.vv",
        ),
        mnemonic_opcode(
            VectorOperation::CompareEqualMask,
            widths.to_vec(),
            PredicationMode::OptionalMask,
            "vmseq.vv",
        ),
    ];

    for width in widths {
        let bits = width.bits();
        opcodes.push(mnemonic_opcode(
            VectorOperation::UnitStrideLoad,
            vec![*width],
            PredicationMode::OptionalMask,
            format!("vle{bits}.v"),
        ));
        opcodes.push(mnemonic_opcode(
            VectorOperation::UnitStrideStore,
            vec![*width],
            PredicationMode::OptionalMask,
            format!("vse{bits}.v"),
        ));
    }
    opcodes
}

fn mnemonic_opcode(
    operation: VectorOperation,
    element_widths: Vec<ElementWidth>,
    predication: PredicationMode,
    mnemonic: impl Into<String>,
) -> OpcodeSpec {
    OpcodeSpec {
        operation,
        element_widths,
        predication,
        encoding: OpcodeEncoding::Mnemonic(MnemonicEncoding {
            mnemonic: mnemonic.into(),
        }),
    }
}
