//! Validated target descriptions for code generation.
//!
//! [`DraftSpec`] is intentionally permissive enough to be populated by a
//! future config reader.  It is never a lowering input.  [`ExecutableSpec`]
//! has private fields and can only be produced by complete, fail-closed
//! validation.

mod canonical;
mod profiles;
mod validation;

use std::error::Error;
use std::fmt;

use crate::codegen::vector::{
    AbiSpec, CostSpec, ElementWidth, Lmul, MaskSpec, MemorySpec, OpcodeSpec, RegisterSpec,
    TailSpec, VectorLength, VectorOperation,
};
use crate::hir::{AbiHash, TargetDataModel};

pub use profiles::BuiltinProfile;

/// Version of the normalized target descriptor and its hash encoding.
pub const TARGET_SPEC_SCHEMA_VERSION: u32 = 1;

/// The target family and execution model selected by a descriptor.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TargetProfile {
    ScalarRv64Gc,
    Rvv10Fixed,
    Rvv10Scalable,
    CustomPredicated { name: String, revision: u32 },
}

impl TargetProfile {
    pub const fn is_vector(&self) -> bool {
        !matches!(self, Self::ScalarRv64Gc)
    }
}

/// Untrusted, possibly incomplete target input.
///
/// Keeping every top-level field optional makes the trust boundary explicit:
/// callers may incrementally build a draft, while lowering can accept only an
/// [`ExecutableSpec`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DraftSpec {
    pub schema_version: Option<u32>,
    pub profile: Option<TargetProfile>,
    pub element_widths: Option<Vec<ElementWidth>>,
    pub vector_length: Option<VectorLength>,
    pub lmuls: Option<Vec<Lmul>>,
    pub mask: Option<MaskSpec>,
    pub tail: Option<TailSpec>,
    pub memory: Option<MemorySpec>,
    pub registers: Option<RegisterSpec>,
    pub opcodes: Option<Vec<OpcodeSpec>>,
    pub abi: Option<AbiSpec>,
    pub cost: Option<CostSpec>,
}

impl DraftSpec {
    pub const fn empty() -> Self {
        Self {
            schema_version: None,
            profile: None,
            element_widths: None,
            vector_length: None,
            lmuls: None,
            mask: None,
            tail: None,
            memory: None,
            registers: None,
            opcodes: None,
            abi: None,
            cost: None,
        }
    }

    /// Validate and normalize all fields before creating trusted target input.
    pub fn validate(self) -> Result<ExecutableSpec, SpecValidationErrors> {
        validation::validate(self)
    }

    pub const fn field_mappings() -> &'static [FieldMapping] {
        FIELD_MAPPINGS
    }
}

/// A normalized, completely validated target descriptor.
///
/// Fields are private so incomplete or unchecked raw encodings cannot be
/// smuggled into target lowering.  Consumers use the narrow read-only queries
/// below.
#[derive(Clone, PartialEq, Eq)]
pub struct ExecutableSpec {
    schema_version: u32,
    profile: TargetProfile,
    element_widths: Vec<ElementWidth>,
    vector_length: VectorLength,
    lmuls: Vec<Lmul>,
    mask: MaskSpec,
    tail: TailSpec,
    memory: MemorySpec,
    registers: RegisterSpec,
    opcodes: Vec<OpcodeSpec>,
    abi: AbiSpec,
    /// Derived from the validated profile. This is ABI metadata, not part of
    /// the version-one target descriptor or its canonical target hash.
    data_model: Option<TargetDataModel>,
    cost: CostSpec,
    normalized_hash: SpecHash,
}

impl fmt::Debug for ExecutableSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExecutableSpec")
            .field("schema_version", &self.schema_version)
            .field("profile", &self.profile)
            .field("element_widths", &self.element_widths)
            .field("vector_length", &self.vector_length)
            .field("lmuls", &self.lmuls)
            .field("mask", &self.mask)
            .field("tail", &self.tail)
            .field("memory", &self.memory)
            .field("registers", &self.registers)
            .field("opcodes", &self.opcodes)
            .field("abi", &self.abi)
            .field("data_model", &self.data_model)
            .field("cost", &self.cost)
            .field("normalized_hash", &self.normalized_hash)
            .finish()
    }
}

impl ExecutableSpec {
    pub const fn schema_version(&self) -> u32 {
        self.schema_version
    }

    pub const fn profile(&self) -> &TargetProfile {
        &self.profile
    }

    pub fn element_widths(&self) -> &[ElementWidth] {
        &self.element_widths
    }

    pub const fn vector_length(&self) -> VectorLength {
        self.vector_length
    }

    pub fn lmuls(&self) -> &[Lmul] {
        &self.lmuls
    }

    pub const fn mask(&self) -> &MaskSpec {
        &self.mask
    }

    pub const fn tail(&self) -> &TailSpec {
        &self.tail
    }

    pub const fn memory(&self) -> &MemorySpec {
        &self.memory
    }

    pub const fn registers(&self) -> &RegisterSpec {
        &self.registers
    }

    pub fn opcodes(&self) -> &[OpcodeSpec] {
        &self.opcodes
    }

    pub const fn abi(&self) -> &AbiSpec {
        &self.abi
    }

    pub const fn data_model(&self) -> Option<&TargetDataModel> {
        self.data_model.as_ref()
    }

    pub const fn abi_hash(&self) -> Option<AbiHash> {
        match self.data_model {
            Some(model) => Some(model.abi_hash()),
            None => None,
        }
    }

    pub const fn cost(&self) -> &CostSpec {
        &self.cost
    }

    pub const fn normalized_hash(&self) -> SpecHash {
        self.normalized_hash
    }

    pub const fn supports_vectors(&self) -> bool {
        self.vector_length.is_vector()
    }

    /// Whether a width/LMUL pair has at least one lane for every implementation
    /// covered by this profile.  The capability lists are not an unconstrained
    /// Cartesian product (for example, e64/mf8 is illegal at VLEN=128).
    pub fn supports_vector_type(&self, width: ElementWidth, lmul: Lmul) -> bool {
        if !self.element_widths.contains(&width) || !self.lmuls.contains(&lmul) {
            return false;
        }
        let Some(minimum_bits) = self.vector_length.minimum_vector_bits() else {
            return false;
        };
        let (numerator, denominator) = lmul.ratio();
        u64::from(minimum_bits) * u64::from(numerator)
            >= u64::from(width.bits()) * u64::from(denominator)
    }

    /// Find an encoding by semantic operation, element width, and mask form.
    ///
    /// Configuration operations use `None` for `element_width`; data
    /// operations require `Some`.  Ambiguous overlapping entries are rejected
    /// during validation, so this query has at most one answer.
    pub fn opcode_for(
        &self,
        operation: VectorOperation,
        element_width: Option<ElementWidth>,
        masked: bool,
    ) -> Option<&OpcodeSpec> {
        self.opcodes.iter().find(|opcode| {
            if opcode.operation != operation {
                return false;
            }
            let width_matches = match element_width {
                Some(width) => opcode.element_widths.contains(&width),
                None => opcode.element_widths.is_empty(),
            };
            width_matches
                && if masked {
                    opcode.predication.permits_masked()
                } else {
                    opcode.predication.permits_unmasked()
                }
        })
    }

    pub const fn field_mappings() -> &'static [FieldMapping] {
        FIELD_MAPPINGS
    }
}

/// Stable SHA-256 of the schema-versioned normalized descriptor.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SpecHash([u8; 32]);

impl SpecHash {
    const ZERO: Self = Self([0; 32]);

    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    pub fn to_hex(self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut result = String::with_capacity(64);
        for byte in self.0 {
            result.push(HEX[(byte >> 4) as usize] as char);
            result.push(HEX[(byte & 0x0f) as usize] as char);
        }
        result
    }
}

impl fmt::Debug for SpecHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SpecHash({self})")
    }
}

impl fmt::Display for SpecHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for byte in self.0 {
            write!(f, "{byte:02x}")?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValidationIssueKind {
    MissingField,
    UnsupportedSchemaVersion,
    InvalidValue,
    DuplicateCapability,
    CrossConstraint,
    IncompleteEncoding,
    OverlappingEncoding,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidationIssue {
    path: String,
    kind: ValidationIssueKind,
    message: String,
}

impl ValidationIssue {
    pub fn path(&self) -> &str {
        &self.path
    }

    pub const fn kind(&self) -> ValidationIssueKind {
        self.kind
    }

    pub fn message(&self) -> &str {
        &self.message
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecValidationErrors {
    issues: Vec<ValidationIssue>,
}

impl SpecValidationErrors {
    pub fn issues(&self) -> &[ValidationIssue] {
        &self.issues
    }

    pub fn has(&self, path: &str, kind: ValidationIssueKind) -> bool {
        self.issues
            .iter()
            .any(|issue| issue.path == path && issue.kind == kind)
    }
}

impl fmt::Display for SpecValidationErrors {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (index, issue) in self.issues.iter().enumerate() {
            if index != 0 {
                writeln!(f)?;
            }
            write!(f, "{}: {}", issue.path, issue.message)?;
        }
        Ok(())
    }
}

impl Error for SpecValidationErrors {}

/// Normative and planned ownership of a schema field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FieldMapping {
    pub schema_field: &'static str,
    pub official_spec: Option<&'static str>,
    pub future_spec: &'static str,
    pub explanation: &'static str,
}

const FIELD_MAPPINGS: &[FieldMapping] = &[
    FieldMapping {
        schema_field: "schema_version",
        official_spec: None,
        future_spec: "StarLight target descriptor version",
        explanation: "Versions the canonical form and makes unknown descriptors fail closed.",
    },
    FieldMapping {
        schema_field: "profile",
        official_spec: Some("RISC-V ISA naming and V extension version 1.0"),
        future_spec: "CustomPredicated target identity and revision",
        explanation: "Selects the cross-constraint set; it is not inferred from opcode names.",
    },
    FieldMapping {
        schema_field: "element_widths",
        official_spec: Some("RISC-V V 1.0 ELEN and vtype.vsew"),
        future_spec: "CustomPredicated supported element types",
        explanation: "Bounds legal SEW choices available to vector planning and selection.",
    },
    FieldMapping {
        schema_field: "vector_length",
        official_spec: Some("RISC-V V 1.0 VLEN, vl, and vsetvl(i)"),
        future_spec: "CustomPredicated fixed/scalable length contract",
        explanation: "Distinguishes an exact hardware width from a vscale-based minimum.",
    },
    FieldMapping {
        schema_field: "lmuls",
        official_spec: Some("RISC-V V 1.0 vtype.vlmul and register grouping"),
        future_spec: "CustomPredicated register grouping factors",
        explanation: "Constrains legal vector register groups and fractional groups.",
    },
    FieldMapping {
        schema_field: "mask",
        official_spec: Some("RISC-V V 1.0 v0 masking and vtype.vma"),
        future_spec: "CustomPredicated predicate file and inactive-lane policy",
        explanation: "Defines mask storage plus masked-off lane semantics.",
    },
    FieldMapping {
        schema_field: "tail",
        official_spec: Some("RISC-V V 1.0 vtype.vta tail policy"),
        future_spec: "CustomPredicated inactive tail semantics",
        explanation: "Prevents lowering from assuming preservation or zeroing not guaranteed by hardware.",
    },
    FieldMapping {
        schema_field: "memory",
        official_spec: Some(
            "RISC-V V 1.0 vector load/store addressing modes and fault-only-first loads",
        ),
        future_spec: "CustomPredicated vector memory capability table",
        explanation: "Separates unit-stride, strided, indexed, segmented, alignment, and fault behavior.",
    },
    FieldMapping {
        schema_field: "registers",
        official_spec: Some("RISC-V V 1.0 vector register file and LMUL alignment rules"),
        future_spec: "CustomPredicated vector and predicate register banks",
        explanation: "Describes allocatable banks and the dedicated mask location used by lowering.",
    },
    FieldMapping {
        schema_field: "opcodes",
        official_spec: Some("RISC-V V 1.0 instruction formats and encodings"),
        future_spec: "CustomPredicated mnemonic or complete raw .insn encoding",
        explanation: "Maps semantic lowering operations to verified assembler spellings or bit layouts.",
    },
    FieldMapping {
        schema_field: "abi",
        official_spec: Some("RISC-V psABI vector register convention"),
        future_spec: "CustomPredicated call-preservation and argument register contract",
        explanation: "Makes vector/predicate call clobbers and vector-state preservation explicit.",
    },
    FieldMapping {
        schema_field: "cost",
        official_spec: None,
        future_spec: "Target implementation tuning model",
        explanation: "Non-normative profitability data; abstract units avoid claiming ISA-defined cycle counts.",
    },
];

pub(super) fn issue(
    path: impl Into<String>,
    kind: ValidationIssueKind,
    message: impl Into<String>,
) -> ValidationIssue {
    ValidationIssue {
        path: path.into(),
        kind,
        message: message.into(),
    }
}
