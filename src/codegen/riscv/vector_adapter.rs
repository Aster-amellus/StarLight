//! Capability boundary between target descriptions and the RVV machine emitter.
//!
//! A validated target describes the ISA. [`RvvBackendCapabilities`] describes
//! the subset that this compiler backend is allowed to emit. Keeping the two
//! separate lets a deployment restrict instructions without weakening the
//! canonical RVV target contract.

use std::collections::BTreeSet;
use std::error::Error;
use std::fmt;

use crate::codegen::target::{ExecutableSpec, TargetProfile};
use crate::codegen::vector::{ElementWidth, Lmul, OpcodeEncoding, VectorOperation};
use crate::error::CompileError;
use crate::hir::tree::{RvvVectorType, VectorBinaryOp, VectorCompareOp, VectorIntrinsic};
use crate::lir::{LirProgram, LirTerminator};

use super::machine::RvOpcode;

/// One semantic operation and vector shape understood by an RVV backend
/// adapter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RvvBackendCapability {
    operation: VectorOperation,
    element_width: ElementWidth,
    lmul: Lmul,
    masked: bool,
}

impl RvvBackendCapability {
    pub const fn new(
        operation: VectorOperation,
        element_width: ElementWidth,
        lmul: Lmul,
        masked: bool,
    ) -> Self {
        Self {
            operation,
            element_width,
            lmul,
            masked,
        }
    }

    pub const fn operation(self) -> VectorOperation {
        self.operation
    }

    pub const fn element_width(self) -> ElementWidth {
        self.element_width
    }

    pub const fn lmul(self) -> Lmul {
        self.lmul
    }

    pub const fn masked(self) -> bool {
        self.masked
    }
}

/// A deployment-time restriction of the operations implemented by the
/// current RVV auto-vectorization adapter.
///
/// This set can only remove capabilities. Adding a new capability requires a
/// backend implementation and an update to [`CURRENT_RVV_CAPABILITIES`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RvvBackendCapabilities {
    enabled: BTreeSet<RvvBackendCapability>,
}

impl RvvBackendCapabilities {
    pub fn current() -> Self {
        Self {
            enabled: CURRENT_RVV_CAPABILITIES.iter().copied().collect(),
        }
    }

    pub fn supports(&self, capability: RvvBackendCapability) -> bool {
        self.enabled.contains(&capability)
    }

    pub fn enabled(&self) -> impl ExactSizeIterator<Item = RvvBackendCapability> + '_ {
        self.enabled.iter().copied()
    }

    pub fn without(mut self, capability: RvvBackendCapability) -> Self {
        self.enabled.remove(&capability);
        self
    }

    /// Build a restricted capability set, rejecting any claim that the
    /// compiled-in adapter does not implement.
    pub fn restricted_to(
        capabilities: impl IntoIterator<Item = RvvBackendCapability>,
    ) -> Result<Self, UnsupportedRvvBackendCapability> {
        let implemented = Self::current();
        let mut enabled = BTreeSet::new();
        for capability in capabilities {
            if !implemented.supports(capability) {
                return Err(UnsupportedRvvBackendCapability { capability });
            }
            enabled.insert(capability);
        }
        Ok(Self { enabled })
    }
}

impl Default for RvvBackendCapabilities {
    fn default() -> Self {
        Self::current()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnsupportedRvvBackendCapability {
    capability: RvvBackendCapability,
}

impl UnsupportedRvvBackendCapability {
    pub const fn capability(self) -> RvvBackendCapability {
        self.capability
    }
}

impl fmt::Display for UnsupportedRvvBackendCapability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "RVV backend does not implement {:?} for e{}, {:?}, masked={}",
            self.capability.operation,
            self.capability.element_width.bits(),
            self.capability.lmul,
            self.capability.masked,
        )
    }
}

impl Error for UnsupportedRvvBackendCapability {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum RvvAdapterError {
    UnsupportedTarget(TargetProfile),
    UnsupportedVectorType {
        element_width: ElementWidth,
        lmul: Lmul,
    },
    Disabled(RvvBackendCapability),
    NotImplemented(RvvBackendCapability),
    MissingTargetCapability(RvvBackendCapability),
    UnsupportedEncoding(RvvBackendCapability),
    MnemonicMismatch {
        capability: RvvBackendCapability,
        target: String,
        backend: &'static str,
    },
}

impl fmt::Display for RvvAdapterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedTarget(profile) => {
                write!(
                    f,
                    "RVV backend adapter does not support target profile {profile:?}"
                )
            }
            Self::UnsupportedVectorType {
                element_width,
                lmul,
            } => write!(
                f,
                "target does not support RVV backend vector type e{}, {lmul:?}",
                element_width.bits(),
            ),
            Self::Disabled(capability) => {
                write!(f, "RVV backend capability is disabled: {capability:?}")
            }
            Self::NotImplemented(capability) => {
                write!(
                    f,
                    "RVV backend capability is not implemented: {capability:?}"
                )
            }
            Self::MissingTargetCapability(capability) => {
                write!(f, "target lacks required vector operation {capability:?}")
            }
            Self::UnsupportedEncoding(capability) => write!(
                f,
                "RVV backend requires a mnemonic encoding for {capability:?}",
            ),
            Self::MnemonicMismatch {
                capability,
                target,
                backend,
            } => write!(
                f,
                "RVV backend maps {capability:?} to '{target}', expected '{backend}'",
            ),
        }
    }
}

pub(crate) struct Rvv10BackendAdapter<'a> {
    target: &'a ExecutableSpec,
    capabilities: &'a RvvBackendCapabilities,
}

impl<'a> Rvv10BackendAdapter<'a> {
    pub(crate) fn new(
        target: &'a ExecutableSpec,
        capabilities: &'a RvvBackendCapabilities,
    ) -> Result<Self, RvvAdapterError> {
        if !matches!(
            target.profile(),
            TargetProfile::Rvv10Fixed | TargetProfile::Rvv10Scalable
        ) {
            return Err(RvvAdapterError::UnsupportedTarget(target.profile().clone()));
        }
        Ok(Self {
            target,
            capabilities,
        })
    }

    pub(crate) fn opcode(
        &self,
        capability: RvvBackendCapability,
    ) -> Result<RvOpcode, RvvAdapterError> {
        if !self.capabilities.supports(capability) {
            return Err(RvvAdapterError::Disabled(capability));
        }
        let Some(backend_opcode) = backend_opcode(capability) else {
            return Err(RvvAdapterError::NotImplemented(capability));
        };
        if !self
            .target
            .supports_vector_type(capability.element_width, capability.lmul)
        {
            return Err(RvvAdapterError::UnsupportedVectorType {
                element_width: capability.element_width,
                lmul: capability.lmul,
            });
        }
        let query_width = capability
            .operation
            .requires_element_width()
            .then_some(capability.element_width);
        let Some(target_opcode) =
            self.target
                .opcode_for(capability.operation, query_width, capability.masked)
        else {
            return Err(RvvAdapterError::MissingTargetCapability(capability));
        };
        let OpcodeEncoding::Mnemonic(encoding) = &target_opcode.encoding else {
            return Err(RvvAdapterError::UnsupportedEncoding(capability));
        };
        if encoding.mnemonic != backend_opcode.mnemonic() {
            return Err(RvvAdapterError::MnemonicMismatch {
                capability,
                target: encoding.mnemonic.clone(),
                backend: backend_opcode.mnemonic(),
            });
        }
        Ok(backend_opcode)
    }
}

/// Validate every explicit RVV intrinsic in LIR against the same target and
/// deployment capability boundary used by automatic vector lowering.
///
/// Returns whether the program contains at least one explicit intrinsic.
pub(crate) fn validate_explicit_rvv_intrinsics(
    program: &LirProgram,
    target: &ExecutableSpec,
    capabilities: &RvvBackendCapabilities,
) -> Result<bool, CompileError> {
    let mut required = BTreeSet::new();
    for function in &program.functions {
        for (_, block) in function.blocks.iter() {
            let LirTerminator::Call { callee, .. } = &block.terminator else {
                continue;
            };
            let Some(name) = program
                .symbols
                .get(*callee)
                .map(|symbol| symbol.name.as_str())
            else {
                return Err(CompileError::new(
                    "internal error: explicit RVV call has an invalid symbol",
                ));
            };
            let intrinsic = match VectorIntrinsic::from_source_name(name) {
                Some(intrinsic) => intrinsic,
                None if name.starts_with("__riscv_") => {
                    return Err(CompileError::new(format!(
                        "explicit RVV intrinsic '{name}' has no backend capability mapping"
                    )));
                }
                None => continue,
            };
            required.insert(intrinsic_capability(intrinsic));
            required.insert(rvv_capability(
                intrinsic.rvv_type(),
                VectorOperation::ConfigureVectorLength,
                false,
            ));
        }
    }
    if required.is_empty() {
        return Ok(false);
    }
    let adapter = Rvv10BackendAdapter::new(target, capabilities)
        .map_err(|error| CompileError::new(error.to_string()))?;
    for capability in required {
        adapter
            .opcode(capability)
            .map_err(|error| CompileError::new(error.to_string()))?;
    }
    Ok(true)
}

const fn e8m1(operation: VectorOperation) -> RvvBackendCapability {
    RvvBackendCapability::new(operation, ElementWidth::Bits8, Lmul::One, false)
}

const fn e32m1(operation: VectorOperation) -> RvvBackendCapability {
    RvvBackendCapability::new(operation, ElementWidth::Bits32, Lmul::One, false)
}

const fn e16m1(operation: VectorOperation) -> RvvBackendCapability {
    RvvBackendCapability::new(operation, ElementWidth::Bits16, Lmul::One, false)
}

const fn e64m1(operation: VectorOperation) -> RvvBackendCapability {
    RvvBackendCapability::new(operation, ElementWidth::Bits64, Lmul::One, false)
}

const fn e8m1_masked(operation: VectorOperation) -> RvvBackendCapability {
    RvvBackendCapability::new(operation, ElementWidth::Bits8, Lmul::One, true)
}

const fn e32m1_masked(operation: VectorOperation) -> RvvBackendCapability {
    RvvBackendCapability::new(operation, ElementWidth::Bits32, Lmul::One, true)
}

const fn e16m1_masked(operation: VectorOperation) -> RvvBackendCapability {
    RvvBackendCapability::new(operation, ElementWidth::Bits16, Lmul::One, true)
}

const fn e64m1_masked(operation: VectorOperation) -> RvvBackendCapability {
    RvvBackendCapability::new(operation, ElementWidth::Bits64, Lmul::One, true)
}

const CURRENT_RVV_CAPABILITIES: &[RvvBackendCapability] = &[
    e8m1(VectorOperation::ConfigureVectorLength),
    e8m1(VectorOperation::ConfigureVectorLengthImmediate),
    e8m1(VectorOperation::UnitStrideLoad),
    e8m1(VectorOperation::UnitStrideStore),
    e8m1_masked(VectorOperation::UnitStrideStore),
    e8m1(VectorOperation::IntegerAdd),
    e8m1(VectorOperation::IntegerSubtract),
    e8m1(VectorOperation::IntegerMultiply),
    e8m1(VectorOperation::BitwiseAnd),
    e8m1(VectorOperation::BitwiseOr),
    e8m1(VectorOperation::BitwiseXor),
    e8m1(VectorOperation::CompareEqualMask),
    e8m1(VectorOperation::BroadcastScalar),
    e16m1(VectorOperation::ConfigureVectorLength),
    e16m1(VectorOperation::ConfigureVectorLengthImmediate),
    e16m1(VectorOperation::UnitStrideLoad),
    e16m1(VectorOperation::UnitStrideStore),
    e16m1_masked(VectorOperation::UnitStrideStore),
    e16m1(VectorOperation::IntegerAdd),
    e16m1(VectorOperation::IntegerSubtract),
    e16m1(VectorOperation::IntegerMultiply),
    e16m1(VectorOperation::BitwiseAnd),
    e16m1(VectorOperation::BitwiseOr),
    e16m1(VectorOperation::BitwiseXor),
    e16m1(VectorOperation::CompareEqualMask),
    e16m1(VectorOperation::BroadcastScalar),
    e32m1(VectorOperation::ConfigureVectorLength),
    e32m1(VectorOperation::ConfigureVectorLengthImmediate),
    e32m1(VectorOperation::UnitStrideLoad),
    e32m1(VectorOperation::UnitStrideStore),
    e32m1_masked(VectorOperation::UnitStrideStore),
    e32m1(VectorOperation::IntegerAdd),
    e32m1(VectorOperation::IntegerSubtract),
    e32m1(VectorOperation::IntegerMultiply),
    e32m1(VectorOperation::BitwiseAnd),
    e32m1(VectorOperation::BitwiseOr),
    e32m1(VectorOperation::BitwiseXor),
    e32m1(VectorOperation::CompareEqualMask),
    e32m1(VectorOperation::BroadcastScalar),
    e64m1(VectorOperation::ConfigureVectorLength),
    e64m1(VectorOperation::ConfigureVectorLengthImmediate),
    e64m1(VectorOperation::UnitStrideLoad),
    e64m1(VectorOperation::UnitStrideStore),
    e64m1_masked(VectorOperation::UnitStrideStore),
    e64m1(VectorOperation::IntegerAdd),
    e64m1(VectorOperation::IntegerSubtract),
    e64m1(VectorOperation::IntegerMultiply),
    e64m1(VectorOperation::BitwiseAnd),
    e64m1(VectorOperation::BitwiseOr),
    e64m1(VectorOperation::BitwiseXor),
    e64m1(VectorOperation::CompareEqualMask),
    e64m1(VectorOperation::BroadcastScalar),
];

fn backend_opcode(capability: RvvBackendCapability) -> Option<RvOpcode> {
    if capability.lmul != Lmul::One {
        return None;
    }
    match capability.operation {
        VectorOperation::ConfigureVectorLength if !capability.masked => Some(RvOpcode::Vsetvli),
        VectorOperation::ConfigureVectorLengthImmediate if !capability.masked => {
            Some(RvOpcode::Vsetivli)
        }
        VectorOperation::UnitStrideLoad if !capability.masked => match capability.element_width {
            ElementWidth::Bits8 => Some(RvOpcode::Vle8V),
            ElementWidth::Bits16 => Some(RvOpcode::Vle16V),
            ElementWidth::Bits32 => Some(RvOpcode::Vle32V),
            ElementWidth::Bits64 => Some(RvOpcode::Vle64V),
        },
        VectorOperation::UnitStrideStore => match (capability.element_width, capability.masked) {
            (ElementWidth::Bits8, false) => Some(RvOpcode::Vse8V),
            (ElementWidth::Bits8, true) => Some(RvOpcode::Vse8VMasked),
            (ElementWidth::Bits16, false) => Some(RvOpcode::Vse16V),
            (ElementWidth::Bits16, true) => Some(RvOpcode::Vse16VMasked),
            (ElementWidth::Bits32, false) => Some(RvOpcode::Vse32V),
            (ElementWidth::Bits32, true) => Some(RvOpcode::Vse32VMasked),
            (ElementWidth::Bits64, false) => Some(RvOpcode::Vse64V),
            (ElementWidth::Bits64, true) => Some(RvOpcode::Vse64VMasked),
        },
        VectorOperation::IntegerAdd if !capability.masked => Some(RvOpcode::VaddVv),
        VectorOperation::IntegerSubtract if !capability.masked => Some(RvOpcode::VsubVv),
        VectorOperation::IntegerMultiply if !capability.masked => Some(RvOpcode::VmulVv),
        VectorOperation::BitwiseAnd if !capability.masked => Some(RvOpcode::VandVv),
        VectorOperation::BitwiseOr if !capability.masked => Some(RvOpcode::VorVv),
        VectorOperation::BitwiseXor if !capability.masked => Some(RvOpcode::VxorVv),
        VectorOperation::BroadcastScalar if !capability.masked => Some(RvOpcode::VmvVx),
        VectorOperation::CompareEqualMask if !capability.masked => Some(RvOpcode::VmseqVv),
        _ => None,
    }
}

fn intrinsic_capability(intrinsic: VectorIntrinsic) -> RvvBackendCapability {
    let (operation, masked) = match intrinsic {
        VectorIntrinsic::SetVl { .. } => (VectorOperation::ConfigureVectorLength, false),
        VectorIntrinsic::Load { .. } => (VectorOperation::UnitStrideLoad, false),
        VectorIntrinsic::Store { .. } => (VectorOperation::UnitStrideStore, false),
        VectorIntrinsic::MaskedStore { .. } => (VectorOperation::UnitStrideStore, true),
        VectorIntrinsic::Splat { .. } => (VectorOperation::BroadcastScalar, false),
        VectorIntrinsic::Binary { op, .. } => (
            match op {
                VectorBinaryOp::Add => VectorOperation::IntegerAdd,
                VectorBinaryOp::Sub => VectorOperation::IntegerSubtract,
                VectorBinaryOp::Mul => VectorOperation::IntegerMultiply,
                VectorBinaryOp::BitAnd => VectorOperation::BitwiseAnd,
                VectorBinaryOp::BitOr => VectorOperation::BitwiseOr,
                VectorBinaryOp::BitXor => VectorOperation::BitwiseXor,
            },
            false,
        ),
        VectorIntrinsic::Compare { op, .. } => (
            match op {
                VectorCompareOp::Equal => VectorOperation::CompareEqualMask,
            },
            false,
        ),
    };
    rvv_capability(intrinsic.rvv_type(), operation, masked)
}

const fn rvv_capability(
    ty: RvvVectorType,
    operation: VectorOperation,
    masked: bool,
) -> RvvBackendCapability {
    let width = match ty {
        RvvVectorType::I8M1 => ElementWidth::Bits8,
        RvvVectorType::I16M1 => ElementWidth::Bits16,
        RvvVectorType::I32M1 => ElementWidth::Bits32,
        RvvVectorType::I64M1 => ElementWidth::Bits64,
    };
    RvvBackendCapability::new(operation, width, Lmul::One, masked)
}
