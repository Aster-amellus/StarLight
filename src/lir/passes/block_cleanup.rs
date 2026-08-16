use std::collections::HashMap;

use super::copy_propagation::{
    kill_vreg, rewrite_operand, rewrite_place_address_operands, rewrite_rvalue, rewrite_terminator,
};
use super::*;

pub(super) fn cleanup_block(block: &mut crate::lir::LirBlock) -> bool {
    let mut copies = HashMap::<u32, VRegId>::new();
    let mut changed = false;
    for statement in &mut block.statements {
        let before = statement.clone();
        match statement {
            LirStatement::Assign { place, rvalue } => {
                rewrite_rvalue(rvalue, &copies);
                rewrite_place_address_operands(place, &copies);
                if let LirPlace::VReg(vreg) = place {
                    kill_vreg(*vreg, &mut copies);
                    if let LirRvalue::Use(LirOperand::Copy(src)) = rvalue {
                        if let LirPlace::VReg(src) = src.as_ref() {
                            if *src != *vreg {
                                copies.insert(vreg.raw(), *src);
                            }
                        }
                    }
                }
            }
            LirStatement::Store { address, value, .. } => {
                rewrite_operand(address, &copies);
                rewrite_operand(value, &copies);
            }
            LirStatement::StorePointer { place, value, .. } => {
                rewrite_place_address_operands(place, &copies);
                rewrite_operand(value, &copies);
            }
            LirStatement::ZeroInit { place, .. } => {
                rewrite_place_address_operands(place, &copies);
            }
        }
        changed |= *statement != before;
    }
    let before = block.terminator.clone();
    rewrite_terminator(&mut block.terminator, &mut copies);
    changed |= block.terminator != before;
    changed
}
