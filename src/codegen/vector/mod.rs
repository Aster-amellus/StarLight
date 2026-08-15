//! Target-neutral vocabulary shared by vector planning and target lowering.
//!
//! These types deliberately describe capabilities rather than enabling code
//! generation.  A value becomes trusted target input only when it is contained
//! in a validated [`crate::codegen::target::ExecutableSpec`].

/// Element widths understood by the current vector lowering contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ElementWidth {
    Bits8,
    Bits16,
    Bits32,
    Bits64,
}

impl ElementWidth {
    pub const fn bits(self) -> u16 {
        match self {
            Self::Bits8 => 8,
            Self::Bits16 => 16,
            Self::Bits32 => 32,
            Self::Bits64 => 64,
        }
    }
}

/// Whether vector register width is absent, fixed, or runtime-scalable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VectorLength {
    Scalar,
    Fixed { vector_bits: u32 },
    Scalable { minimum_vector_bits: u32 },
}

impl VectorLength {
    pub const fn is_vector(self) -> bool {
        !matches!(self, Self::Scalar)
    }

    pub const fn minimum_vector_bits(self) -> Option<u32> {
        match self {
            Self::Scalar => None,
            Self::Fixed { vector_bits } => Some(vector_bits),
            Self::Scalable {
                minimum_vector_bits,
            } => Some(minimum_vector_bits),
        }
    }
}

/// RVV-compatible vector register grouping multipliers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Lmul {
    FractionalEighth,
    FractionalQuarter,
    FractionalHalf,
    One,
    Two,
    Four,
    Eight,
}

impl Lmul {
    pub const fn ratio(self) -> (u8, u8) {
        match self {
            Self::FractionalEighth => (1, 8),
            Self::FractionalQuarter => (1, 4),
            Self::FractionalHalf => (1, 2),
            Self::One => (1, 1),
            Self::Two => (2, 1),
            Self::Four => (4, 1),
            Self::Eight => (8, 1),
        }
    }

    /// Number of physical vector registers occupied by an allocation group.
    pub const fn physical_registers(self) -> u8 {
        match self {
            Self::FractionalEighth | Self::FractionalQuarter | Self::FractionalHalf | Self::One => {
                1
            }
            Self::Two => 2,
            Self::Four => 4,
            Self::Eight => 8,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum InactiveLanePolicy {
    Agnostic,
    Undisturbed,
    Merge,
    Zero,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MaskRepresentation {
    None,
    /// The mask occupies a vector register, as RVV masks occupy `v0`.
    VectorRegister(u8),
    /// Masks occupy a distinct predicate register file.
    PredicateRegisters,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MaskSpec {
    pub representation: MaskRepresentation,
    pub inactive_lane_policies: Vec<InactiveLanePolicy>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TailPolicy {
    Agnostic,
    Undisturbed,
    Zero,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TailSpec {
    pub policies: Vec<TailPolicy>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VectorMemoryMode {
    UnitStride,
    ConstantStride,
    IndexedUnordered,
    IndexedOrdered,
    Segmented,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MisalignedAccess {
    Unsupported,
    Supported,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MemorySpec {
    pub modes: Vec<VectorMemoryMode>,
    /// Zero when segmented memory is unsupported; otherwise the largest NF.
    pub maximum_segment_fields: u8,
    pub fault_only_first: bool,
    pub misaligned: MisalignedAccess,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RegisterRef {
    Vector(u8),
    Predicate(u8),
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RegisterSpec {
    pub vector_registers: u8,
    pub predicate_registers: u8,
    pub dedicated_mask: Option<RegisterRef>,
    /// Whether LMUL > 1 values require aligned consecutive register groups.
    pub aligned_lmul_groups: bool,
}

/// Semantic operations currently consumed by vector planning and lowering.
///
/// A target may omit an operation.  Consumers must query the executable spec
/// and reject lowering instead of inferring an instruction from its spelling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VectorOperation {
    ConfigureVectorLength,
    ConfigureVectorLengthImmediate,
    UnitStrideLoad,
    UnitStrideStore,
    IntegerAdd,
    IntegerSubtract,
    IntegerMultiply,
    BitwiseAnd,
    BitwiseOr,
    BitwiseXor,
    CompareEqualMask,
    BroadcastScalar,
}

impl VectorOperation {
    pub const fn requires_element_width(self) -> bool {
        !matches!(
            self,
            Self::ConfigureVectorLength | Self::ConfigureVectorLengthImmediate
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PredicationMode {
    UnmaskedOnly,
    OptionalMask,
    RequiredMask,
}

impl PredicationMode {
    pub const fn permits_masked(self) -> bool {
        matches!(self, Self::OptionalMask | Self::RequiredMask)
    }

    pub const fn permits_unmasked(self) -> bool {
        matches!(self, Self::UnmaskedOnly | Self::OptionalMask)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MnemonicEncoding {
    pub mnemonic: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum InstructionWidth {
    Bits16,
    Bits32,
}

impl InstructionWidth {
    pub const fn bits(self) -> u8 {
        match self {
            Self::Bits16 => 16,
            Self::Bits32 => 32,
        }
    }

    pub const fn full_mask(self) -> u32 {
        match self {
            Self::Bits16 => 0xffff,
            Self::Bits32 => u32::MAX,
        }
    }
}

/// Semantic role of a named field in a raw `.insn` description.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EncodingFieldRole {
    VectorDestination,
    VectorSource,
    ScalarSource,
    PredicateDestination,
    PredicateSource,
    Immediate,
}

/// A named, contiguous operand field in a raw instruction word.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RawEncodingField {
    pub name: String,
    pub role: EncodingFieldRole,
    pub least_significant_bit: u8,
    pub width: u8,
}

/// Complete encoding information for an assembler `.insn` directive.
///
/// Validation requires every instruction bit to be covered exactly once by
/// either `fixed_mask` or one named field.  Consequently an incomplete raw
/// description cannot enter an executable target spec.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RawInsnEncoding {
    pub instruction_width: InstructionWidth,
    pub fixed_mask: u32,
    pub fixed_value: u32,
    pub fields: Vec<RawEncodingField>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OpcodeEncoding {
    Mnemonic(MnemonicEncoding),
    RawInsn(RawInsnEncoding),
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OpcodeSpec {
    pub operation: VectorOperation,
    /// Empty only for width-setting operations; every data operation lists the
    /// element widths for which this encoding is legal.
    pub element_widths: Vec<ElementWidth>,
    pub predication: PredicationMode,
    pub encoding: OpcodeEncoding,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VectorCallingConvention {
    None,
    /// RISC-V psABI standard convention: vectors are not arguments or returns
    /// and all vector registers and vector configuration state are caller-saved.
    RiscVStandard,
    CustomPredicated,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RegisterRange {
    pub first: u8,
    pub count: u8,
}

impl RegisterRange {
    pub const fn end_exclusive(self) -> u16 {
        self.first as u16 + self.count as u16
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AbiSpec {
    pub convention: VectorCallingConvention,
    pub stack_alignment_bytes: u16,
    pub vector_arguments: Vec<RegisterRange>,
    pub vector_returns: Vec<RegisterRange>,
    pub predicate_arguments: Vec<RegisterRange>,
    pub predicate_returns: Vec<RegisterRange>,
    pub callee_saved_vectors: Vec<RegisterRange>,
    pub callee_saved_predicates: Vec<RegisterRange>,
    pub preserves_vector_length_state: bool,
}

/// Units used by the architecture-neutral profitability model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CostUnit {
    /// Relative instruction/resource units, not microarchitecture cycle claims.
    AbstractUnits,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VectorCostScale {
    NotApplicable,
    FixedVector,
    PerVscale,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OperationCost {
    pub latency: u16,
    pub reciprocal_throughput: u16,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CostSpec {
    pub unit: CostUnit,
    pub vector_scale: VectorCostScale,
    pub scalar_alu: OperationCost,
    pub vector_alu: Option<OperationCost>,
    pub vector_load: Option<OperationCost>,
    pub vector_store: Option<OperationCost>,
    pub predicate: Option<OperationCost>,
    pub vector_length_setup: Option<OperationCost>,
}
