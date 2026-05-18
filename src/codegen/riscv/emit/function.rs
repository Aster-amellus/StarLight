use super::util::*;
use super::*;

impl LirRiscvCodegen {
    pub(super) fn emit_function(
        &self,
        program: &LirProgram,
        function: &LirFunction,
        out: &mut Vec<String>,
    ) -> Result<(), CompileError> {
        let name = symbol_name(program, function.symbol)?;
        let reg_assignments = allocate_lir_function_registers(function);
        let mut cx = LirFunctionContext::new(&name, reg_assignments);
        self.bind_storage(function, &mut cx);
        let frame_size = align_to(cx.stack_used, 16);

        out.push(format!("\t.globl {name}"));
        out.push(format!("\t.type {name}, @function"));
        out.push(format!("{name}:"));
        emit_adjust_sp(out, -frame_size);
        emit_store_reg(out, "ra", "sp", frame_size - 8, "t6");
        emit_store_reg(out, "s0", "sp", frame_size - 16, "t6");
        emit_addi_or_li_add(out, "s0", "sp", frame_size, "t6");
        for (reg, offset) in &cx.saved_int_offsets {
            emit_store_reg(out, reg.name(), "s0", *offset, "t6");
        }
        for (reg, offset) in &cx.saved_float_offsets {
            emit_store_double(out, reg.name(), "s0", *offset, "t6");
        }
        self.store_params(function, &cx, out)?;
        let vreg_uses = lir_vreg_use_counts(function);
        let block_ids = function.blocks.ids().collect::<Vec<_>>();
        for (position, block_id) in block_ids.iter().copied().enumerate() {
            let Some(block) = function.blocks.get(block_id) else {
                return Err(CompileError::new("internal error: missing LIR block"));
            };
            let next_block = block_ids.get(position + 1).copied();
            cx.line(format!("{}:", cx.block_label(block_id)));
            let fused_branch = self.fused_compare_branch(block, &vreg_uses, next_block, &cx);
            let skip_idx = fused_branch.as_ref().map(|(_, idx)| *idx);
            for (i, statement) in block.statements.iter().enumerate() {
                if skip_idx == Some(i) {
                    continue;
                }
                self.emit_statement(program, function, statement, &mut cx)?;
            }
            if let Some((branch, _)) = fused_branch {
                self.emit_i32_compare_branch(program, function, branch, &mut cx)?;
            } else {
                self.emit_terminator(program, function, &block.terminator, next_block, &mut cx)?;
            }
        }
        cx.line(format!("{}:", cx.epilogue_label));

        out.extend(cx.asm.iter().cloned());
        for (reg, offset) in &cx.saved_float_offsets {
            emit_load_double(out, reg.name(), "s0", *offset, "t6");
        }
        for (reg, offset) in &cx.saved_int_offsets {
            emit_load_reg(out, reg.name(), "s0", *offset, "t6");
        }
        emit_load_reg(out, "ra", "s0", -8, "t6");
        emit_load_reg(out, "s0", "s0", -16, "t6");
        emit_adjust_sp(out, frame_size);
        out.push("\tret".to_string());
        out.push(format!("\t.size {name}, .-{name}"));
        Ok(())
    }

    pub(super) fn bind_storage(&self, function: &LirFunction, cx: &mut LirFunctionContext) {
        for (id, vreg) in function.vregs.iter() {
            if cx.allocated_reg(id).is_some() {
                continue;
            }
            let bytes = value_size(vreg.ty);
            let offset = cx.alloc(bytes, 8);
            cx.vreg_slots.insert(
                id.raw(),
                LirSlot {
                    offset,
                    ty: vreg.ty,
                    bytes,
                },
            );
        }
        for (id, object) in function.frame_objects.iter() {
            let offset = cx.alloc(object.bytes, object.align);
            cx.frame_slots.insert(
                id.raw(),
                LirSlot {
                    offset,
                    ty: object.ty,
                    bytes: object.bytes,
                },
            );
        }
    }
}

/// Layout blocks in reverse-postorder for better fallthrough behavior.
/// This puts loop bodies before their exits, reducing unconditional jumps.
fn layout_blocks(function: &LirFunction) -> Vec<LirBlockId> {
    let block_count = function.blocks.len();
    if block_count == 0 {
        return Vec::new();
    }

    let mut visited = vec![false; block_count];
    let mut postorder = Vec::with_capacity(block_count);

    fn dfs(
        function: &LirFunction,
        block_id: LirBlockId,
        visited: &mut [bool],
        postorder: &mut Vec<LirBlockId>,
    ) {
        let idx = block_id.raw() as usize;
        if idx >= visited.len() || visited[idx] {
            return;
        }
        visited[idx] = true;

        let Some(block) = function.blocks.get(block_id) else {
            return;
        };

        match &block.terminator {
            LirTerminator::Goto(target) => {
                dfs(function, *target, visited, postorder);
            }
            LirTerminator::SwitchBool {
                false_target,
                true_target,
                ..
            } => {
                // Visit true (likely back-edge/cold) first so false (fallthrough) comes later in RPO
                dfs(function, *true_target, visited, postorder);
                dfs(function, *false_target, visited, postorder);
            }
            LirTerminator::Call { target, .. } => {
                dfs(function, *target, visited, postorder);
            }
            LirTerminator::Return(_) | LirTerminator::Unreachable => {}
        }

        postorder.push(block_id);
    }

    dfs(function, function.entry, &mut visited, &mut postorder);

    // Add any unreachable blocks at the end
    for id in function.blocks.ids() {
        if !visited[id.raw() as usize] {
            postorder.push(id);
        }
    }

    postorder.reverse();
    postorder
}
