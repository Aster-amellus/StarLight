use crate::codegen::target::{ExecutableSpec, SpecHash, TargetProfile};
use crate::codegen::vector::{
    AbiSpec, CostSpec, CostUnit, EncodingFieldRole, InactiveLanePolicy, InstructionWidth, Lmul,
    MaskRepresentation, MaskSpec, MemorySpec, MisalignedAccess, OpcodeEncoding, OpcodeSpec,
    OperationCost, PredicationMode, RawEncodingField, RegisterRange, RegisterRef, RegisterSpec,
    TailPolicy, TailSpec, VectorCallingConvention, VectorCostScale, VectorLength, VectorMemoryMode,
    VectorOperation,
};
use crate::fingerprint::{CanonicalWriter, sha256};

pub(super) fn fingerprint(spec: &ExecutableSpec) -> SpecHash {
    let mut writer = CanonicalWriter::new();
    writer.bytes(b"starlight.target-spec");
    writer.u32(spec.schema_version);
    encode_profile(&mut writer, &spec.profile);
    writer.sequence(&spec.element_widths, |writer, width| {
        writer.u16(width.bits());
    });
    encode_vector_length(&mut writer, spec.vector_length);
    writer.sequence(&spec.lmuls, encode_lmul);
    encode_mask(&mut writer, &spec.mask);
    encode_tail(&mut writer, &spec.tail);
    encode_memory(&mut writer, &spec.memory);
    encode_registers(&mut writer, &spec.registers);
    writer.sequence(&spec.opcodes, encode_opcode);
    encode_abi(&mut writer, &spec.abi);
    encode_cost(&mut writer, &spec.cost);
    SpecHash(sha256(&writer.finish()))
}

fn encode_profile(writer: &mut CanonicalWriter, profile: &TargetProfile) {
    match profile {
        TargetProfile::ScalarRv64Gc => writer.u8(0),
        TargetProfile::Rvv10Fixed => writer.u8(1),
        TargetProfile::Rvv10Scalable => writer.u8(2),
        TargetProfile::CustomPredicated { name, revision } => {
            writer.u8(3);
            writer.string(name);
            writer.u32(*revision);
        }
    }
}

fn encode_vector_length(writer: &mut CanonicalWriter, vector_length: VectorLength) {
    match vector_length {
        VectorLength::Scalar => writer.u8(0),
        VectorLength::Fixed { vector_bits } => {
            writer.u8(1);
            writer.u32(vector_bits);
        }
        VectorLength::Scalable {
            minimum_vector_bits,
        } => {
            writer.u8(2);
            writer.u32(minimum_vector_bits);
        }
    }
}

fn encode_lmul(writer: &mut CanonicalWriter, lmul: &Lmul) {
    writer.u8(match lmul {
        Lmul::FractionalEighth => 0,
        Lmul::FractionalQuarter => 1,
        Lmul::FractionalHalf => 2,
        Lmul::One => 3,
        Lmul::Two => 4,
        Lmul::Four => 5,
        Lmul::Eight => 6,
    });
}

fn encode_mask(writer: &mut CanonicalWriter, mask: &MaskSpec) {
    match mask.representation {
        MaskRepresentation::None => writer.u8(0),
        MaskRepresentation::VectorRegister(register) => {
            writer.u8(1);
            writer.u8(register);
        }
        MaskRepresentation::PredicateRegisters => writer.u8(2),
    }
    writer.sequence(&mask.inactive_lane_policies, |writer, policy| {
        writer.u8(match policy {
            InactiveLanePolicy::Agnostic => 0,
            InactiveLanePolicy::Undisturbed => 1,
            InactiveLanePolicy::Merge => 2,
            InactiveLanePolicy::Zero => 3,
        });
    });
}

fn encode_tail(writer: &mut CanonicalWriter, tail: &TailSpec) {
    writer.sequence(&tail.policies, |writer, policy| {
        writer.u8(match policy {
            TailPolicy::Agnostic => 0,
            TailPolicy::Undisturbed => 1,
            TailPolicy::Zero => 2,
        });
    });
}

fn encode_memory(writer: &mut CanonicalWriter, memory: &MemorySpec) {
    writer.sequence(&memory.modes, |writer, mode| {
        writer.u8(match mode {
            VectorMemoryMode::UnitStride => 0,
            VectorMemoryMode::ConstantStride => 1,
            VectorMemoryMode::IndexedUnordered => 2,
            VectorMemoryMode::IndexedOrdered => 3,
            VectorMemoryMode::Segmented => 4,
        });
    });
    writer.u8(memory.maximum_segment_fields);
    writer.boolean(memory.fault_only_first);
    writer.u8(match memory.misaligned {
        MisalignedAccess::Unsupported => 0,
        MisalignedAccess::Supported => 1,
    });
}

fn encode_registers(writer: &mut CanonicalWriter, registers: &RegisterSpec) {
    writer.u8(registers.vector_registers);
    writer.u8(registers.predicate_registers);
    match registers.dedicated_mask {
        None => writer.u8(0),
        Some(RegisterRef::Vector(register)) => {
            writer.u8(1);
            writer.u8(register);
        }
        Some(RegisterRef::Predicate(register)) => {
            writer.u8(2);
            writer.u8(register);
        }
    }
    writer.boolean(registers.aligned_lmul_groups);
}

fn encode_opcode(writer: &mut CanonicalWriter, opcode: &OpcodeSpec) {
    writer.u8(match opcode.operation {
        VectorOperation::ConfigureVectorLength => 0,
        VectorOperation::ConfigureVectorLengthImmediate => 1,
        VectorOperation::UnitStrideLoad => 2,
        VectorOperation::UnitStrideStore => 3,
        VectorOperation::IntegerAdd => 4,
        VectorOperation::IntegerSubtract => 5,
        VectorOperation::IntegerMultiply => 6,
        VectorOperation::BitwiseAnd => 7,
        VectorOperation::BitwiseOr => 8,
        VectorOperation::BitwiseXor => 9,
        VectorOperation::CompareEqualMask => 10,
        VectorOperation::BroadcastScalar => 11,
    });
    writer.sequence(&opcode.element_widths, |writer, width| {
        writer.u16(width.bits());
    });
    writer.u8(match opcode.predication {
        PredicationMode::UnmaskedOnly => 0,
        PredicationMode::OptionalMask => 1,
        PredicationMode::RequiredMask => 2,
    });
    match &opcode.encoding {
        OpcodeEncoding::Mnemonic(mnemonic) => {
            writer.u8(0);
            writer.string(&mnemonic.mnemonic);
        }
        OpcodeEncoding::RawInsn(raw) => {
            writer.u8(1);
            writer.u8(match raw.instruction_width {
                InstructionWidth::Bits16 => 0,
                InstructionWidth::Bits32 => 1,
            });
            writer.u32(raw.fixed_mask);
            writer.u32(raw.fixed_value);
            writer.sequence(&raw.fields, encode_raw_field);
        }
    }
}

fn encode_raw_field(writer: &mut CanonicalWriter, field: &RawEncodingField) {
    writer.string(&field.name);
    writer.u8(match field.role {
        EncodingFieldRole::VectorDestination => 0,
        EncodingFieldRole::VectorSource => 1,
        EncodingFieldRole::ScalarSource => 2,
        EncodingFieldRole::PredicateDestination => 3,
        EncodingFieldRole::PredicateSource => 4,
        EncodingFieldRole::Immediate => 5,
    });
    writer.u8(field.least_significant_bit);
    writer.u8(field.width);
}

fn encode_abi(writer: &mut CanonicalWriter, abi: &AbiSpec) {
    writer.u8(match abi.convention {
        VectorCallingConvention::None => 0,
        VectorCallingConvention::RiscVStandard => 1,
        VectorCallingConvention::CustomPredicated => 2,
    });
    writer.u16(abi.stack_alignment_bytes);
    writer.sequence(&abi.vector_arguments, encode_range);
    writer.sequence(&abi.vector_returns, encode_range);
    writer.sequence(&abi.predicate_arguments, encode_range);
    writer.sequence(&abi.predicate_returns, encode_range);
    writer.sequence(&abi.callee_saved_vectors, encode_range);
    writer.sequence(&abi.callee_saved_predicates, encode_range);
    writer.boolean(abi.preserves_vector_length_state);
}

fn encode_range(writer: &mut CanonicalWriter, range: &RegisterRange) {
    writer.u8(range.first);
    writer.u8(range.count);
}

fn encode_cost(writer: &mut CanonicalWriter, cost: &CostSpec) {
    writer.u8(match cost.unit {
        CostUnit::AbstractUnits => 0,
    });
    writer.u8(match cost.vector_scale {
        VectorCostScale::NotApplicable => 0,
        VectorCostScale::FixedVector => 1,
        VectorCostScale::PerVscale => 2,
    });
    encode_operation_cost(writer, cost.scalar_alu);
    encode_optional_cost(writer, cost.vector_alu);
    encode_optional_cost(writer, cost.vector_load);
    encode_optional_cost(writer, cost.vector_store);
    encode_optional_cost(writer, cost.predicate);
    encode_optional_cost(writer, cost.vector_length_setup);
}

fn encode_optional_cost(writer: &mut CanonicalWriter, cost: Option<OperationCost>) {
    match cost {
        Some(cost) => {
            writer.u8(1);
            encode_operation_cost(writer, cost);
        }
        None => writer.u8(0),
    }
}

fn encode_operation_cost(writer: &mut CanonicalWriter, cost: OperationCost) {
    writer.u16(cost.latency);
    writer.u16(cost.reciprocal_throughput);
}

#[cfg(test)]
mod tests {
    use crate::codegen::target::BuiltinProfile;

    #[test]
    fn builtin_target_hashes_match_existing_canonical_encoding() {
        let cases = [
            (
                BuiltinProfile::ScalarRv64Gc,
                "9a2872af30cea5ec48480e57cbe7f46ad612b225fcbfbeabfc7f872a528c2dfc",
            ),
            (
                BuiltinProfile::Rvv10Fixed { vector_bits: 128 },
                "64247b3c275896429ec32e3f9de237f5c18b01fe41561d4d6e15fefdec74b51c",
            ),
            (
                BuiltinProfile::Rvv10Scalable {
                    minimum_vector_bits: 128,
                },
                "7aecff6620f86b34d2f2d5bd8f47863c314a5f9ad876e6143b45843322ee6d46",
            ),
        ];

        for (profile, expected) in cases {
            let executable = profile.executable().expect("built-in target must validate");
            assert_eq!(executable.normalized_hash().to_hex(), expected);
        }
    }
}
