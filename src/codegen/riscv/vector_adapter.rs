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
        if !target.supports_vector_type(ElementWidth::Bits32, Lmul::One) {
            return Err(RvvAdapterError::UnsupportedVectorType {
                element_width: ElementWidth::Bits32,
                lmul: Lmul::One,
            });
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

const fn e32m1(operation: VectorOperation) -> RvvBackendCapability {
    RvvBackendCapability::new(operation, ElementWidth::Bits32, Lmul::One, false)
}

const CURRENT_RVV_CAPABILITIES: &[RvvBackendCapability] = &[
    e32m1(VectorOperation::ConfigureVectorLength),
    e32m1(VectorOperation::ConfigureVectorLengthImmediate),
    e32m1(VectorOperation::UnitStrideLoad),
    e32m1(VectorOperation::UnitStrideStore),
    e32m1(VectorOperation::IntegerAdd),
    e32m1(VectorOperation::IntegerSubtract),
    e32m1(VectorOperation::IntegerMultiply),
    e32m1(VectorOperation::BitwiseAnd),
    e32m1(VectorOperation::BitwiseOr),
    e32m1(VectorOperation::BitwiseXor),
    e32m1(VectorOperation::BroadcastScalar),
];

fn backend_opcode(capability: RvvBackendCapability) -> Option<RvOpcode> {
    if capability.element_width != ElementWidth::Bits32
        || capability.lmul != Lmul::One
        || capability.masked
    {
        return None;
    }
    match capability.operation {
        VectorOperation::ConfigureVectorLength => Some(RvOpcode::Vsetvli),
        VectorOperation::ConfigureVectorLengthImmediate => Some(RvOpcode::Vsetivli),
        VectorOperation::UnitStrideLoad => Some(RvOpcode::Vle32V),
        VectorOperation::UnitStrideStore => Some(RvOpcode::Vse32V),
        VectorOperation::IntegerAdd => Some(RvOpcode::VaddVv),
        VectorOperation::IntegerSubtract => Some(RvOpcode::VsubVv),
        VectorOperation::IntegerMultiply => Some(RvOpcode::VmulVv),
        VectorOperation::BitwiseAnd => Some(RvOpcode::VandVv),
        VectorOperation::BitwiseOr => Some(RvOpcode::VorVv),
        VectorOperation::BitwiseXor => Some(RvOpcode::VxorVv),
        VectorOperation::BroadcastScalar => Some(RvOpcode::VmvVx),
        VectorOperation::CompareEqualMask => None,
    }
}
