use std::fmt;

use crate::fingerprint::{CanonicalWriter, sha256};
use crate::hir::type_context::{DataLayout, ObjectLayout};

pub const ABI_SPEC_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ScalarCallingConvention {
    Rv64Lp64d,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TargetDataModel {
    schema_version: u32,
    data_layout: DataLayout,
    scalar_abi: ScalarCallingConvention,
    abi_hash: AbiHash,
}

impl TargetDataModel {
    pub fn rv64_lp64d() -> Self {
        Self::new(DataLayout::rv64_lp64d(), ScalarCallingConvention::Rv64Lp64d)
    }

    pub fn new(data_layout: DataLayout, scalar_abi: ScalarCallingConvention) -> Self {
        let mut model = Self {
            schema_version: ABI_SPEC_SCHEMA_VERSION,
            data_layout,
            scalar_abi,
            abi_hash: AbiHash::ZERO,
        };
        model.abi_hash = fingerprint_abi(&model);
        model
    }

    pub const fn schema_version(&self) -> u32 {
        self.schema_version
    }

    pub const fn data_layout(&self) -> DataLayout {
        self.data_layout
    }

    pub const fn scalar_abi(&self) -> ScalarCallingConvention {
        self.scalar_abi
    }

    pub const fn abi_hash(&self) -> AbiHash {
        self.abi_hash
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AbiHash([u8; 32]);

impl AbiHash {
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

impl fmt::Debug for AbiHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "AbiHash({self})")
    }
}

impl fmt::Display for AbiHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for byte in self.0 {
            write!(f, "{byte:02x}")?;
        }
        Ok(())
    }
}

fn fingerprint_abi(model: &TargetDataModel) -> AbiHash {
    let mut writer = CanonicalWriter::new();
    writer.bytes(b"starlight.abi-spec");
    writer.u32(model.schema_version);
    encode_layout(&mut writer, model.data_layout);
    writer.u8(match model.scalar_abi {
        ScalarCallingConvention::Rv64Lp64d => 0,
    });
    AbiHash(sha256(&writer.finish()))
}

fn encode_layout(writer: &mut CanonicalWriter, layout: DataLayout) {
    encode_object_layout(writer, layout.pointer_layout());
    encode_object_layout(writer, layout.scalar_layout());
}

fn encode_object_layout(writer: &mut CanonicalWriter, layout: ObjectLayout) {
    writer.u64(layout.size);
    writer.u64(layout.align);
}
