use std::error::Error;

use starlight_compiler::codegen::riscv::vector_adapter::{
    RvvBackendCapabilities, RvvBackendCapability,
};
use starlight_compiler::codegen::vector::{ElementWidth, Lmul, VectorOperation};

#[test]
fn deployment_capability_set_can_only_restrict_the_compiled_adapter() {
    let broadcast = e32m1(VectorOperation::BroadcastScalar);
    let restricted = RvvBackendCapabilities::current().without(broadcast);
    assert!(!restricted.supports(broadcast));
    assert!(restricted.supports(e32m1(VectorOperation::IntegerAdd)));
}

#[test]
fn deployment_cannot_claim_an_unimplemented_vector_shape() -> Result<(), Box<dyn Error>> {
    let unsupported = RvvBackendCapability::new(
        VectorOperation::IntegerAdd,
        ElementWidth::Bits64,
        Lmul::Two,
        false,
    );
    let error = RvvBackendCapabilities::restricted_to([unsupported])
        .err()
        .ok_or("unsupported capability was accepted")?;
    assert_eq!(error.capability(), unsupported);
    assert!(error.to_string().contains("does not implement"));
    Ok(())
}

const fn e32m1(operation: VectorOperation) -> RvvBackendCapability {
    RvvBackendCapability::new(operation, ElementWidth::Bits32, Lmul::One, false)
}
