use crate::codegen::target::{ExecutableSpec, SpecHash, TargetProfile};
use crate::codegen::vector::{
    AbiSpec, CostSpec, CostUnit, EncodingFieldRole, InactiveLanePolicy, InstructionWidth, Lmul,
    MaskRepresentation, MaskSpec, MemorySpec, MisalignedAccess, OpcodeEncoding, OpcodeSpec,
    OperationCost, PredicationMode, RawEncodingField, RegisterRange, RegisterRef, RegisterSpec,
    TailPolicy, TailSpec, VectorCallingConvention, VectorCostScale, VectorLength, VectorMemoryMode,
    VectorOperation,
};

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

struct CanonicalWriter {
    bytes: Vec<u8>,
}

impl CanonicalWriter {
    fn new() -> Self {
        Self { bytes: Vec::new() }
    }

    fn finish(self) -> Vec<u8> {
        self.bytes
    }

    fn u8(&mut self, value: u8) {
        self.bytes.push(value);
    }

    fn u16(&mut self, value: u16) {
        self.bytes.extend_from_slice(&value.to_be_bytes());
    }

    fn u32(&mut self, value: u32) {
        self.bytes.extend_from_slice(&value.to_be_bytes());
    }

    fn u64(&mut self, value: u64) {
        self.bytes.extend_from_slice(&value.to_be_bytes());
    }

    fn boolean(&mut self, value: bool) {
        self.u8(u8::from(value));
    }

    fn bytes(&mut self, value: &[u8]) {
        self.u64(value.len() as u64);
        self.bytes.extend_from_slice(value);
    }

    fn string(&mut self, value: &str) {
        self.bytes(value.as_bytes());
    }

    fn sequence<T>(&mut self, values: &[T], mut encode: impl FnMut(&mut Self, &T)) {
        self.u64(values.len() as u64);
        for value in values {
            encode(self, value);
        }
    }
}

// Compact, dependency-free SHA-256 used solely for stable descriptor identity.
fn sha256(input: &[u8]) -> [u8; 32] {
    const INITIAL: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    const ROUND: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    let bit_length = (input.len() as u64).wrapping_mul(8);
    let mut padded = input.to_vec();
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_length.to_be_bytes());

    let mut state = INITIAL;
    for chunk in padded.chunks_exact(64) {
        let mut words = [0u32; 64];
        for (index, word) in words.iter_mut().take(16).enumerate() {
            let offset = index * 4;
            *word = u32::from_be_bytes([
                chunk[offset],
                chunk[offset + 1],
                chunk[offset + 2],
                chunk[offset + 3],
            ]);
        }
        for index in 16..64 {
            let sigma0 = words[index - 15].rotate_right(7)
                ^ words[index - 15].rotate_right(18)
                ^ (words[index - 15] >> 3);
            let sigma1 = words[index - 2].rotate_right(17)
                ^ words[index - 2].rotate_right(19)
                ^ (words[index - 2] >> 10);
            words[index] = words[index - 16]
                .wrapping_add(sigma0)
                .wrapping_add(words[index - 7])
                .wrapping_add(sigma1);
        }

        let mut a = state[0];
        let mut b = state[1];
        let mut c = state[2];
        let mut d = state[3];
        let mut e = state[4];
        let mut f = state[5];
        let mut g = state[6];
        let mut h = state[7];

        for index in 0..64 {
            let sum1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let choice = (e & f) ^ ((!e) & g);
            let temporary1 = h
                .wrapping_add(sum1)
                .wrapping_add(choice)
                .wrapping_add(ROUND[index])
                .wrapping_add(words[index]);
            let sum0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let majority = (a & b) ^ (a & c) ^ (b & c);
            let temporary2 = sum0.wrapping_add(majority);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temporary1);
            d = c;
            c = b;
            b = a;
            a = temporary1.wrapping_add(temporary2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    let mut digest = [0u8; 32];
    for (index, word) in state.iter().enumerate() {
        let offset = index * 4;
        digest[offset..offset + 4].copy_from_slice(&word.to_be_bytes());
    }
    digest
}

#[cfg(test)]
mod tests {
    use super::sha256;

    #[test]
    fn sha256_matches_fips_known_answer() {
        assert_eq!(
            sha256(b"abc"),
            [
                0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae,
                0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61,
                0xf2, 0x00, 0x15, 0xad,
            ]
        );
    }
}
