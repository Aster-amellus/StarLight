use std::collections::HashMap;

use super::copy_propagation::{
    copy_vreg, kill_vreg, rewrite_operand, rewrite_place_address_operands, rewrite_rvalue,
    rewrite_terminator,
};
use super::local_cse::{
    CseEntry, kill_all_memory_cse, kill_cse_memory_write, kill_cse_vreg, pure_rvalue_key,
};
use super::rvalue_simplify::simplify_rvalue;
use super::*;

pub(super) fn cleanup_block(block: &mut crate::lir::LirBlock) -> bool {
    let mut copies = HashMap::<u32, VRegId>::new();
    let mut pure_values = HashMap::<String, CseEntry>::new();
    let mut changed = false;
    for statement in &mut block.statements {
        let before = statement.clone();
        match statement {
            LirStatement::Assign { place, rvalue } => {
                rewrite_rvalue(rvalue, &copies);
                rewrite_place_address_operands(place, &copies);
                simplify_rvalue(rvalue);
                if let LirPlace::VReg(vreg) = place {
                    kill_vreg(*vreg, &mut copies);
                    kill_cse_vreg(*vreg, &mut pure_values);
                    if let Some((key, uses, memory_deps)) = pure_rvalue_key(rvalue) {
                        if let Some(entry) = pure_values.get(&key) {
                            *rvalue = LirRvalue::Use(copy_vreg(entry.value));
                        } else {
                            pure_values.insert(
                                key,
                                CseEntry {
                                    value: *vreg,
                                    uses,
                                    memory_deps,
                                },
                            );
                        }
                    }
                    if let LirRvalue::Use(LirOperand::Copy(src)) = rvalue {
                        if let LirPlace::VReg(src) = src.as_ref() {
                            if *src != *vreg {
                                copies.insert(vreg.raw(), *src);
                            }
                        }
                    }
                } else {
                    kill_cse_memory_write(place, &mut pure_values);
                }
            }
            LirStatement::Store { address, value, .. } => {
                rewrite_operand(address, &copies);
                rewrite_operand(value, &copies);
                kill_all_memory_cse(&mut pure_values);
            }
            LirStatement::ZeroInit { place, .. } => {
                rewrite_place_address_operands(place, &copies);
                kill_cse_memory_write(place, &mut pure_values);
            }
        }
        changed |= *statement != before;
    }
    let before = block.terminator.clone();
    rewrite_terminator(&mut block.terminator, &mut copies);
    changed |= block.terminator != before;
    changed
}
