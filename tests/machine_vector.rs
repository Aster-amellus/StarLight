use starlight_compiler::codegen::riscv::machine::opcode::{ALL_RV64GC_OPCODES, ALL_RVV10_OPCODES};
use starlight_compiler::codegen::riscv::machine::target::{A0, A1, T0, V0, V1, V2, V3, ZERO};
use starlight_compiler::codegen::riscv::machine::{
    GreedyMachineAllocator, GreedyMachineAllocatorConfig, MachineFunction, MachineInst,
    MachineOpcode, MachineOperand, MachineReg, MachineRegBank, MachineSplitReason, PseudoOpcode,
    RegClass, Rv64GcTarget, RvExtension, RvOpcode, SlotIndex, VectorLmul, analyze_machine_liveness,
    apply_machine_register_assignments, emit_machine_function, schedule_machine_function,
    verify_machine_function,
};
use starlight_compiler::hir::symbol::{SymbolId, SymbolTable};

#[test]
fn rv64gc_default_keeps_vector_banks_disabled() {
    let scalar = Rv64GcTarget::default();
    assert!(
        scalar
            .allocatable_regs_for_bank(MachineRegBank::Vector, RegClass::Int)
            .is_empty()
    );
    assert!(
        scalar
            .allocatable_regs_for_bank(MachineRegBank::Mask, RegClass::Int)
            .is_empty()
    );
    assert!(
        ALL_RV64GC_OPCODES
            .iter()
            .all(|opcode| opcode.extension() != RvExtension::V)
    );
    assert!(
        ALL_RVV10_OPCODES
            .iter()
            .all(|opcode| opcode.extension() == RvExtension::V)
    );

    let rvv = scalar.with_vector(true);
    let vectors = rvv.allocatable_regs_for_bank(MachineRegBank::Vector, RegClass::Int);
    let masks = rvv.allocatable_regs_for_bank(MachineRegBank::Mask, RegClass::Int);
    assert_eq!(vectors.len(), 31);
    assert!(
        vectors
            .iter()
            .all(|reg| reg.bank() == MachineRegBank::Vector)
    );
    assert_eq!(masks, [V0]);
}

#[test]
fn verifier_and_emitter_accept_real_e32_m1_masked_sequence() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "vector_add");
    let entry = function.entry;
    function.append_inst(entry, vsetvli(ZERO, A0));
    function.append_inst(entry, vsetivli(ZERO, 4));
    function.append_inst(entry, vector_load(V1, A0));
    function.append_inst(entry, vector_load(V2, A1));
    function.append_inst(entry, rv3(RvOpcode::VmseqVv, V0, V1, V2));
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::VaddVvMasked),
            vec![reg(V3), reg(V1), reg(V2), reg(V0)],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Vse32VMasked),
            vec![reg(V3), reg(A0), reg(V0)],
        ),
    );
    function.append_inst(entry, ret());

    let verified = verify_machine_function(&function);
    assert!(verified.is_ok(), "{verified:?}");
    let emitted = emit_machine_function(&function, &SymbolTable::new());
    assert!(emitted.is_ok(), "{emitted:?}");
    let Ok(lines) = emitted else {
        return;
    };
    let asm = lines.join("\n");
    assert!(asm.contains("\tvsetvli zero, a0, e32, m1, tu, mu"), "{asm}");
    assert!(asm.contains("\tvsetivli zero, 4, e32, m1, ta, ma"), "{asm}");
    assert!(asm.contains("\tvle32.v v1, (a0)"), "{asm}");
    assert!(asm.contains("\tvle32.v v2, (a1)"), "{asm}");
    assert!(asm.contains("\tvmseq.vv v0, v1, v2"), "{asm}");
    assert!(asm.contains("\tvadd.vv v3, v1, v2, v0.t"), "{asm}");
    assert!(asm.contains("\tvse32.v v3, (a0), v0.t"), "{asm}");
}

#[test]
fn verifier_rejects_non_v0_mask_and_non_m1_group() {
    let mut wrong_mask = MachineFunction::new(SymbolId::from_raw(0), "wrong_mask");
    let entry = wrong_mask.entry;
    function_vector_prefix(&mut wrong_mask, entry);
    let non_v0_mask = starlight_compiler::codegen::riscv::machine::PhysReg::new_banked(
        "v1",
        RegClass::Int,
        MachineRegBank::Mask,
    );
    wrong_mask.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::VaddVvMasked),
            vec![reg(V3), reg(V1), reg(V2), reg(non_v0_mask)],
        ),
    );
    wrong_mask.append_inst(entry, ret());
    let error = verify_machine_function(&wrong_mask).err();
    assert!(
        error.as_ref().is_some_and(|error| error
            .to_string()
            .contains("not a legal LMUL=1 Mask register")),
        "{error:?}"
    );

    let mut wrong_group = MachineFunction::new(SymbolId::from_raw(0), "wrong_group");
    wrong_group.add_vector_vreg_with_lmul(VectorLmul::M2, Some("wide".to_string()));
    let error = verify_machine_function(&wrong_group).err();
    assert!(
        error
            .as_ref()
            .is_some_and(|error| error.to_string().contains("LMUL=1")),
        "{error:?}"
    );
}

#[test]
fn verifier_requires_dominating_vector_state() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "missing_vset");
    let entry = function.entry;
    function.append_inst(entry, vector_load(V1, A0));
    function.append_inst(entry, ret());

    let error = verify_machine_function(&function).err();
    assert!(
        error.as_ref().is_some_and(|error| error
            .to_string()
            .contains("requires a dominating e32,m1 vset")),
        "{error:?}"
    );
}

#[test]
fn verifier_requires_vector_state_on_every_predecessor_path() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "partial_vset");
    let entry = function.entry;
    let configured = function.append_block(Some("configured".to_string()));
    let unconfigured = function.append_block(Some("unconfigured".to_string()));
    let join = function.append_block(Some("join".to_string()));
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Beq),
            vec![reg(ZERO), reg(ZERO), MachineOperand::block(configured)],
        ),
    );
    function.append_inst(entry, jump(unconfigured));
    function.append_inst(configured, vsetivli(ZERO, 4));
    function.append_inst(configured, jump(join));
    function.append_inst(unconfigured, jump(join));
    function.append_inst(join, vector_load(V1, A0));
    function.append_inst(join, ret());

    let error = verify_machine_function(&function).err();
    assert!(
        error.as_ref().is_some_and(|error| error
            .to_string()
            .contains("requires a dominating e32,m1 vset")),
        "{error:?}"
    );
}

#[test]
fn verifier_encodes_vector_abi_limits_without_requiring_leaf_functions() {
    let mut parameter = MachineFunction::new(SymbolId::from_raw(0), "vector_parameter");
    parameter.vector_abi.vector_parameter_count = 1;
    let error = verify_machine_function(&parameter).err();
    assert!(
        error
            .as_ref()
            .is_some_and(|error| error.to_string().contains("parameters")),
        "{error:?}"
    );

    let mut returns = MachineFunction::new(SymbolId::from_raw(0), "vector_return");
    returns.vector_abi.returns_vector = true;
    let error = verify_machine_function(&returns).err();
    assert!(
        error
            .as_ref()
            .is_some_and(|error| error.to_string().contains("returns")),
        "{error:?}"
    );

    let mut call = MachineFunction::new(SymbolId::from_raw(0), "vector_call");
    call.add_vector_vreg(Some("unused_vector".to_string()));
    call.append_inst(
        call.entry,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::Call),
            vec![MachineOperand::Symbol(SymbolId::from_raw(1))],
        ),
    );
    call.append_inst(call.entry, ret());
    let verified = verify_machine_function(&call);
    assert!(verified.is_ok(), "{verified:?}");
}

#[test]
fn verifier_rejects_virtual_vector_live_across_call() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "vector_live_call");
    let entry = function.entry;
    let value = function.add_vector_vreg(Some("value".to_string()));
    function.append_inst(entry, vsetivli(ZERO, 4));
    function.append_inst(entry, virtual_vector_load(value, A0));
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::Call),
            vec![MachineOperand::Symbol(SymbolId::from_raw(1))],
        ),
    );
    function.append_inst(entry, virtual_vector_store(value, A0));
    function.append_inst(entry, ret());

    let error = verify_machine_function(&function).err();
    assert!(
        error
            .as_ref()
            .is_some_and(|error| error.to_string().contains("live across a call")),
        "{error:?}"
    );
}

#[test]
fn verifier_allows_separate_vector_regions_around_call_with_new_vset() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "vector_call_regions");
    let entry = function.entry;
    let before = function.add_vector_vreg(Some("before_call".to_string()));
    let after = function.add_vector_vreg(Some("after_call".to_string()));
    function.append_inst(entry, vsetivli(ZERO, 4));
    function.append_inst(entry, virtual_vector_load(before, A0));
    function.append_inst(entry, virtual_vector_store(before, A0));
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::Call),
            vec![MachineOperand::Symbol(SymbolId::from_raw(1))],
        ),
    );
    function.append_inst(entry, vsetivli(ZERO, 4));
    function.append_inst(entry, virtual_vector_load(after, A1));
    function.append_inst(entry, virtual_vector_store(after, A1));
    function.append_inst(entry, ret());

    let verified = verify_machine_function(&function);
    assert!(verified.is_ok(), "{verified:?}");
}

#[test]
fn verifier_requires_new_vector_state_after_call() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "vector_call_state");
    let entry = function.entry;
    let before = function.add_vector_vreg(Some("before_call".to_string()));
    let after = function.add_vector_vreg(Some("after_call".to_string()));
    function.append_inst(entry, vsetivli(ZERO, 4));
    function.append_inst(entry, virtual_vector_load(before, A0));
    function.append_inst(entry, virtual_vector_store(before, A0));
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::Call),
            vec![MachineOperand::Symbol(SymbolId::from_raw(1))],
        ),
    );
    function.append_inst(entry, virtual_vector_load(after, A1));
    function.append_inst(entry, virtual_vector_store(after, A1));
    function.append_inst(entry, ret());

    let error = verify_machine_function(&function).err();
    assert!(
        error.as_ref().is_some_and(|error| error
            .to_string()
            .contains("requires a dominating e32,m1 vset")),
        "{error:?}"
    );
}

#[test]
fn verifier_rejects_fixed_vector_value_live_across_call() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "fixed_vector_call");
    let entry = function.entry;
    function.append_inst(entry, vsetivli(ZERO, 4));
    function.append_inst(entry, vector_load(V1, A0));
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::Call),
            vec![MachineOperand::Symbol(SymbolId::from_raw(1))],
        ),
    );
    function.append_inst(entry, vsetivli(ZERO, 4));
    function.append_inst(entry, vector_store(V1, A1));
    function.append_inst(entry, ret());

    let error = verify_machine_function(&function).err();
    assert!(
        error.as_ref().is_some_and(|error| error
            .to_string()
            .contains("values live across calls are unsupported")),
        "{error:?}"
    );
}

#[test]
fn verifier_rejects_fixed_vector_live_in_outside_entry_block() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "fixed_vector_live_in");
    let entry = function.entry;
    let defined = function.append_block(Some("defined".to_string()));
    let undefined = function.append_block(Some("undefined".to_string()));
    let join = function.append_block(Some("join".to_string()));
    function.append_inst(entry, vsetivli(ZERO, 4));
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Beq),
            vec![reg(ZERO), reg(ZERO), MachineOperand::block(defined)],
        ),
    );
    function.append_inst(entry, jump(undefined));
    function.append_inst(defined, vector_load(V1, A0));
    function.append_inst(defined, jump(join));
    function.append_inst(undefined, jump(join));
    function.append_inst(join, vector_store(V1, A0));
    function.append_inst(join, ret());

    let error = verify_machine_function(&function).err();
    assert!(
        error.as_ref().is_some_and(|error| error
            .to_string()
            .contains("used before a definition on every path")),
        "{error:?}"
    );
}

#[test]
fn vector_liveness_and_ra_preserve_banks_and_v0_constraint() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "virtual_vector_add");
    let entry = function.entry;
    let lhs = function.add_vector_vreg(Some("lhs".to_string()));
    let rhs = function.add_vector_vreg(Some("rhs".to_string()));
    let mask = function.add_mask_vreg(Some("mask".to_string()));
    let sum = function.add_vector_vreg(Some("sum".to_string()));
    function.append_inst(entry, vsetivli(ZERO, 4));
    function.append_inst(entry, virtual_vector_load(lhs, A0));
    function.append_inst(entry, virtual_vector_load(rhs, A1));
    function.append_inst(entry, virtual_r3(RvOpcode::VmseqVv, mask, lhs, rhs));
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::VaddVvMasked),
            vec![vreg(sum), vreg(lhs), vreg(rhs), vreg(mask)],
        ),
    );
    function.append_inst(entry, virtual_vector_store(sum, A0));
    function.append_inst(entry, ret());

    let verified = verify_machine_function(&function);
    assert!(verified.is_ok(), "{verified:?}");
    let liveness = analyze_machine_liveness(&function);
    assert_eq!(
        liveness.intervals.get(&lhs.raw()).map(|it| it.bank),
        Some(MachineRegBank::Vector)
    );
    assert_eq!(
        liveness.intervals.get(&mask.raw()).map(|it| it.bank),
        Some(MachineRegBank::Mask)
    );

    let allocator = GreedyMachineAllocator::new(
        Rv64GcTarget::default().with_vector(true),
        GreedyMachineAllocatorConfig::default(),
    );
    let allocation = allocator.allocate_in_place(&mut function);
    assert!(allocation.spilled.is_empty(), "{allocation:?}");
    assert_eq!(allocation.assignments.get(&mask.raw()), Some(&V0));
    assert!(
        [lhs, rhs, sum].iter().all(|value| {
            allocation
                .assignments
                .get(&value.raw())
                .is_some_and(|reg| reg.bank() == MachineRegBank::Vector && *reg != V0)
        }),
        "{allocation:?}"
    );
    apply_machine_register_assignments(&mut function, &allocation.assignments);
    let verified = verify_machine_function(&function);
    assert!(verified.is_ok(), "{verified:?}");
    let emitted = emit_machine_function(&function, &SymbolTable::new());
    assert!(emitted.is_ok(), "{emitted:?}");
    let Ok(lines) = emitted else {
        return;
    };
    let asm = lines.join("\n");
    assert!(asm.contains("\tvmseq.vv v0,"), "{asm}");
    assert!(
        asm.contains("\tvadd.vv ") && asm.contains(", v0.t"),
        "{asm}"
    );
}

#[test]
fn tail_undisturbed_old_vd_is_live_tied_and_not_emitted() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "tail_undisturbed");
    let entry = function.entry;
    let destination = function.add_vector_vreg(Some("destination".to_string()));
    let lhs = function.add_vector_vreg(Some("lhs".to_string()));
    let rhs = function.add_vector_vreg(Some("rhs".to_string()));
    function.append_inst(entry, vsetivli(ZERO, 4));
    function.append_inst(entry, virtual_vector_load(destination, A0));
    function.append_inst(entry, virtual_vector_load(lhs, A0));
    function.append_inst(entry, virtual_vector_load(rhs, A1));
    function.append_inst(entry, vsetivli_with_policies(ZERO, 4, false, true));
    let alu_index = function
        .blocks
        .get(entry)
        .map_or(0, |block| block.insts.len());
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::VaddVv),
            vec![vreg(destination), vreg(lhs), vreg(rhs), vreg(destination)],
        ),
    );
    function.append_inst(entry, virtual_vector_store(destination, A0));
    function.append_inst(entry, ret());

    let verified = verify_machine_function(&function);
    assert!(verified.is_ok(), "{verified:?}");
    let liveness = analyze_machine_liveness(&function);
    let interval = liveness.intervals.get(&destination.raw());
    assert!(interval.is_some(), "{liveness:?}");
    if let Some(interval) = interval {
        assert!(interval.uses.contains(&SlotIndex::early(entry, alu_index)));
        assert!(interval.defs.contains(&SlotIndex::late(entry, alu_index)));
    }

    let allocator = GreedyMachineAllocator::new(
        Rv64GcTarget::default().with_vector(true),
        GreedyMachineAllocatorConfig::default(),
    );
    let allocation = allocator.allocate_in_place(&mut function);
    assert!(allocation.spilled.is_empty(), "{allocation:?}");
    apply_machine_register_assignments(&mut function, &allocation.assignments);
    let operands = function
        .blocks
        .get(entry)
        .and_then(|block| block.insts.get(alu_index))
        .map(|inst| &inst.operands);
    assert!(operands.is_some());
    if let Some(operands) = operands {
        assert_eq!(operands.first(), operands.get(3));
        assert!(matches!(
            operands.first(),
            Some(MachineOperand::Reg(MachineReg::Phys(reg)))
                if reg.bank() == MachineRegBank::Vector
        ));
    }
    let verified = verify_machine_function(&function);
    assert!(verified.is_ok(), "{verified:?}");
    let emitted = emit_machine_function(&function, &SymbolTable::new());
    assert!(emitted.is_ok(), "{emitted:?}");
    if let Ok(lines) = emitted {
        let alu = lines.iter().find(|line| line.starts_with("\tvadd.vv "));
        assert!(alu.is_some(), "{}", lines.join("\n"));
        if let Some(alu) = alu {
            assert_eq!(alu.matches(',').count(), 2, "{alu}");
        }
    }
}

#[test]
fn tail_undisturbed_load_uses_tied_old_vd_without_encoding_it() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "tail_load_merge");
    let entry = function.entry;
    function.append_inst(entry, vsetivli(ZERO, 4));
    function.append_inst(entry, vector_load(V1, A0));
    function.append_inst(entry, vsetivli_with_policies(ZERO, 4, false, true));
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Vle32V),
            vec![reg(V1), reg(A1), reg(V1)],
        ),
    );
    function.append_inst(entry, ret());

    let verified = verify_machine_function(&function);
    assert!(verified.is_ok(), "{verified:?}");
    let emitted = emit_machine_function(&function, &SymbolTable::new());
    assert!(emitted.is_ok(), "{emitted:?}");
    if let Ok(lines) = emitted {
        assert!(
            lines.iter().any(|line| line == "\tvle32.v v1, (a1)"),
            "{}",
            lines.join("\n")
        );
    }
}

#[test]
fn tail_undisturbed_scalar_broadcast_is_live_tied_and_assembles() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "scalar_broadcast");
    let entry = function.entry;
    let destination = function.add_vector_vreg(Some("destination".to_string()));
    function.append_inst(entry, vsetivli(ZERO, 4));
    function.append_inst(entry, virtual_vector_load(destination, A0));
    function.append_inst(entry, vsetivli_with_policies(ZERO, 4, false, true));
    let broadcast_index = function
        .blocks
        .get(entry)
        .map_or(0, |block| block.insts.len());
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::VmvVx),
            vec![vreg(destination), reg(A1), vreg(destination)],
        ),
    );
    function.append_inst(entry, virtual_vector_store(destination, A0));
    function.append_inst(entry, ret());

    let verified = verify_machine_function(&function);
    assert!(verified.is_ok(), "{verified:?}");
    let liveness = analyze_machine_liveness(&function);
    let interval = liveness.intervals.get(&destination.raw());
    assert!(interval.is_some(), "{liveness:?}");
    if let Some(interval) = interval {
        assert!(
            interval
                .uses
                .contains(&SlotIndex::early(entry, broadcast_index))
        );
        assert!(
            interval
                .defs
                .contains(&SlotIndex::late(entry, broadcast_index))
        );
    }

    let allocator = GreedyMachineAllocator::new(
        Rv64GcTarget::default().with_vector(true),
        GreedyMachineAllocatorConfig::default(),
    );
    let allocation = allocator.allocate_in_place(&mut function);
    assert!(allocation.spilled.is_empty(), "{allocation:?}");
    apply_machine_register_assignments(&mut function, &allocation.assignments);
    let operands = function
        .blocks
        .get(entry)
        .and_then(|block| block.insts.get(broadcast_index))
        .map(|inst| &inst.operands);
    assert!(operands.is_some());
    if let Some(operands) = operands {
        assert_eq!(operands.first(), operands.get(2));
    }
    let verified = verify_machine_function(&function);
    assert!(verified.is_ok(), "{verified:?}");
    let emitted = emit_machine_function(&function, &SymbolTable::new());
    assert!(emitted.is_ok(), "{emitted:?}");
    if let Ok(lines) = emitted {
        let broadcast = lines.iter().find(|line| line.starts_with("\tvmv.v.x "));
        assert!(broadcast.is_some(), "{}", lines.join("\n"));
        if let Some(broadcast) = broadcast {
            assert_eq!(broadcast.matches(',').count(), 1, "{broadcast}");
            assert!(broadcast.ends_with(", a1"), "{broadcast}");
        }
        let assembled = assemble_rvv(&lines.join("\n"));
        assert!(assembled.is_ok(), "{assembled:?}");
    }
}

#[test]
fn scalar_broadcast_enforces_tail_policy_and_old_vd_tie() {
    let mut missing = MachineFunction::new(SymbolId::from_raw(0), "broadcast_missing_merge");
    let entry = missing.entry;
    missing.append_inst(entry, vsetivli(ZERO, 4));
    missing.append_inst(entry, vector_load(V1, A0));
    missing.append_inst(entry, vsetivli_with_policies(ZERO, 4, false, true));
    missing.append_inst(
        entry,
        MachineInst::new(MachineOpcode::Rv(RvOpcode::VmvVx), vec![reg(V1), reg(A1)]),
    );
    missing.append_inst(entry, ret());
    let error = verify_machine_function(&missing).err();
    assert!(
        error.as_ref().is_some_and(|error| error
            .to_string()
            .contains("requires an old-vd merge operand")),
        "{error:?}"
    );

    let mut wrong = MachineFunction::new(SymbolId::from_raw(0), "broadcast_wrong_merge");
    let entry = wrong.entry;
    function_vector_prefix(&mut wrong, entry);
    wrong.append_inst(entry, vsetivli_with_policies(ZERO, 4, false, true));
    wrong.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::VmvVx),
            vec![reg(V1), reg(A1), reg(V2)],
        ),
    );
    wrong.append_inst(entry, ret());
    let error = verify_machine_function(&wrong).err();
    assert!(
        error.as_ref().is_some_and(|error| error
            .to_string()
            .contains("old-vd merge must be the same register")),
        "{error:?}"
    );

    let mut agnostic = MachineFunction::new(SymbolId::from_raw(0), "broadcast_agnostic_merge");
    let entry = agnostic.entry;
    agnostic.append_inst(entry, vsetivli(ZERO, 4));
    agnostic.append_inst(entry, vector_load(V1, A0));
    agnostic.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::VmvVx),
            vec![reg(V1), reg(A1), reg(V1)],
        ),
    );
    agnostic.append_inst(entry, ret());
    let error = verify_machine_function(&agnostic).err();
    assert!(
        error
            .as_ref()
            .is_some_and(|error| error.to_string().contains("must not carry an old-vd merge")),
        "{error:?}"
    );
}

#[test]
fn mask_undisturbed_old_vd_is_live_tied_and_not_emitted() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "mask_undisturbed");
    let entry = function.entry;
    let destination = function.add_vector_vreg(Some("destination".to_string()));
    let lhs = function.add_vector_vreg(Some("lhs".to_string()));
    let rhs = function.add_vector_vreg(Some("rhs".to_string()));
    let mask = function.add_mask_vreg(Some("mask".to_string()));
    function.append_inst(entry, vsetivli(ZERO, 4));
    function.append_inst(entry, virtual_vector_load(destination, A0));
    function.append_inst(entry, virtual_vector_load(lhs, A0));
    function.append_inst(entry, virtual_vector_load(rhs, A1));
    function.append_inst(entry, virtual_r3(RvOpcode::VmseqVv, mask, lhs, rhs));
    function.append_inst(entry, vsetivli_with_policies(ZERO, 4, true, false));
    let alu_index = function
        .blocks
        .get(entry)
        .map_or(0, |block| block.insts.len());
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::VaddVvMasked),
            vec![
                vreg(destination),
                vreg(lhs),
                vreg(rhs),
                vreg(mask),
                vreg(destination),
            ],
        ),
    );
    function.append_inst(entry, virtual_vector_store(destination, A0));
    function.append_inst(entry, ret());

    let verified = verify_machine_function(&function);
    assert!(verified.is_ok(), "{verified:?}");
    let liveness = analyze_machine_liveness(&function);
    let interval = liveness.intervals.get(&destination.raw());
    assert!(interval.is_some(), "{liveness:?}");
    if let Some(interval) = interval {
        assert!(interval.uses.contains(&SlotIndex::early(entry, alu_index)));
        assert!(interval.defs.contains(&SlotIndex::late(entry, alu_index)));
    }

    let allocator = GreedyMachineAllocator::new(
        Rv64GcTarget::default().with_vector(true),
        GreedyMachineAllocatorConfig::default(),
    );
    let allocation = allocator.allocate_in_place(&mut function);
    assert!(allocation.spilled.is_empty(), "{allocation:?}");
    assert_eq!(allocation.assignments.get(&mask.raw()), Some(&V0));
    apply_machine_register_assignments(&mut function, &allocation.assignments);
    let operands = function
        .blocks
        .get(entry)
        .and_then(|block| block.insts.get(alu_index))
        .map(|inst| &inst.operands);
    assert!(operands.is_some());
    if let Some(operands) = operands {
        assert_eq!(operands.first(), operands.get(4));
    }
    let verified = verify_machine_function(&function);
    assert!(verified.is_ok(), "{verified:?}");
    let emitted = emit_machine_function(&function, &SymbolTable::new());
    assert!(emitted.is_ok(), "{emitted:?}");
    if let Ok(lines) = emitted {
        let alu = lines.iter().find(|line| line.starts_with("\tvadd.vv "));
        assert!(alu.is_some(), "{}", lines.join("\n"));
        if let Some(alu) = alu {
            assert_eq!(alu.matches(',').count(), 3, "{alu}");
            assert!(alu.ends_with(", v0.t"), "{alu}");
        }
    }
}

#[test]
fn verifier_rejects_missing_wrong_and_agnostic_old_vd() {
    let mut missing_tail = MachineFunction::new(SymbolId::from_raw(0), "missing_tail_merge");
    let entry = missing_tail.entry;
    function_vector_prefix(&mut missing_tail, entry);
    missing_tail.append_inst(entry, vsetivli_with_policies(ZERO, 4, false, true));
    missing_tail.append_inst(entry, rv3(RvOpcode::VaddVv, V1, V1, V2));
    missing_tail.append_inst(entry, ret());
    let error = verify_machine_function(&missing_tail).err();
    assert!(
        error.as_ref().is_some_and(|error| error
            .to_string()
            .contains("requires an old-vd merge operand")),
        "{error:?}"
    );

    let mut missing_mask = MachineFunction::new(SymbolId::from_raw(0), "missing_mask_merge");
    let entry = missing_mask.entry;
    function_vector_prefix(&mut missing_mask, entry);
    missing_mask.append_inst(entry, rv3(RvOpcode::VmseqVv, V0, V1, V2));
    missing_mask.append_inst(entry, vsetivli_with_policies(ZERO, 4, true, false));
    missing_mask.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::VaddVvMasked),
            vec![reg(V1), reg(V1), reg(V2), reg(V0)],
        ),
    );
    missing_mask.append_inst(entry, ret());
    let error = verify_machine_function(&missing_mask).err();
    assert!(
        error.as_ref().is_some_and(|error| error
            .to_string()
            .contains("requires an old-vd merge operand")),
        "{error:?}"
    );

    let mut wrong_tie = MachineFunction::new(SymbolId::from_raw(0), "wrong_merge_tie");
    let entry = wrong_tie.entry;
    function_vector_prefix(&mut wrong_tie, entry);
    wrong_tie.append_inst(entry, vsetivli_with_policies(ZERO, 4, false, true));
    wrong_tie.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::VaddVv),
            vec![reg(V1), reg(V1), reg(V2), reg(V2)],
        ),
    );
    wrong_tie.append_inst(entry, ret());
    let error = verify_machine_function(&wrong_tie).err();
    assert!(
        error.as_ref().is_some_and(|error| error
            .to_string()
            .contains("old-vd merge must be the same register")),
        "{error:?}"
    );

    let mut agnostic = MachineFunction::new(SymbolId::from_raw(0), "agnostic_merge");
    let entry = agnostic.entry;
    function_vector_prefix(&mut agnostic, entry);
    agnostic.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::VaddVv),
            vec![reg(V1), reg(V1), reg(V2), reg(V1)],
        ),
    );
    agnostic.append_inst(entry, ret());
    let error = verify_machine_function(&agnostic).err();
    assert!(
        error
            .as_ref()
            .is_some_and(|error| error.to_string().contains("must not carry an old-vd merge")),
        "{error:?}"
    );
}

#[test]
fn mask_undisturbed_compare_is_two_address_and_emits_v0_t() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "masked_compare");
    let entry = function.entry;
    let lhs = function.add_vector_vreg(Some("lhs".to_string()));
    let rhs = function.add_vector_vreg(Some("rhs".to_string()));
    let mask = function.add_mask_vreg(Some("mask".to_string()));
    function.append_inst(entry, vsetivli(ZERO, 4));
    function.append_inst(entry, virtual_vector_load(lhs, A0));
    function.append_inst(entry, virtual_vector_load(rhs, A1));
    function.append_inst(entry, virtual_r3(RvOpcode::VmseqVv, mask, lhs, rhs));
    function.append_inst(entry, vsetivli_with_policies(ZERO, 4, true, false));
    let compare_index = function
        .blocks
        .get(entry)
        .map_or(0, |block| block.insts.len());
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::VmseqVvMasked),
            vec![vreg(mask), vreg(lhs), vreg(rhs), vreg(mask)],
        ),
    );
    function.append_inst(entry, ret());

    let verified = verify_machine_function(&function);
    assert!(verified.is_ok(), "{verified:?}");
    let liveness = analyze_machine_liveness(&function);
    let interval = liveness.intervals.get(&mask.raw());
    assert!(interval.is_some(), "{liveness:?}");
    if let Some(interval) = interval {
        assert!(
            interval
                .uses
                .contains(&SlotIndex::early(entry, compare_index))
        );
        assert!(
            interval
                .defs
                .contains(&SlotIndex::late(entry, compare_index))
        );
    }
    let allocator = GreedyMachineAllocator::new(
        Rv64GcTarget::default().with_vector(true),
        GreedyMachineAllocatorConfig::default(),
    );
    let allocation = allocator.allocate_in_place(&mut function);
    assert!(allocation.spilled.is_empty(), "{allocation:?}");
    assert_eq!(allocation.assignments.get(&mask.raw()), Some(&V0));
    apply_machine_register_assignments(&mut function, &allocation.assignments);
    let verified = verify_machine_function(&function);
    assert!(verified.is_ok(), "{verified:?}");
    let emitted = emit_machine_function(&function, &SymbolTable::new());
    assert!(emitted.is_ok(), "{emitted:?}");
    if let Ok(lines) = emitted {
        let masked_compare = lines
            .iter()
            .filter(|line| line.starts_with("\tvmseq.vv "))
            .last();
        assert!(masked_compare.is_some(), "{}", lines.join("\n"));
        if let Some(masked_compare) = masked_compare {
            assert!(masked_compare.ends_with(", v0.t"), "{masked_compare}");
        }
    }
}

#[test]
fn vector_state_and_liveness_follow_each_sparse_branch_edge() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "sparse_vector_edges");
    let entry = function.entry;
    let agnostic_target = function.append_block(Some("agnostic".to_string()));
    let undisturbed_target = function.append_block(Some("undisturbed".to_string()));
    let agnostic_value = function.add_vector_vreg(Some("agnostic_value".to_string()));
    let undisturbed_value = function.add_vector_vreg(Some("undisturbed_value".to_string()));
    function.append_inst(entry, vsetivli(ZERO, 4));
    function.append_inst(entry, virtual_vector_load(agnostic_value, A0));
    function.append_inst(entry, virtual_vector_load(undisturbed_value, A1));
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Beq),
            vec![reg(T0), reg(ZERO), MachineOperand::block(agnostic_target)],
        ),
    );
    function.append_inst(entry, vsetivli_with_policies(ZERO, 4, false, true));
    function.append_inst(entry, jump(undisturbed_target));
    function.append_inst(
        agnostic_target,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::VaddVv),
            vec![
                vreg(agnostic_value),
                vreg(agnostic_value),
                vreg(agnostic_value),
            ],
        ),
    );
    function.append_inst(agnostic_target, ret());
    function.append_inst(
        undisturbed_target,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::VaddVv),
            vec![
                vreg(undisturbed_value),
                vreg(undisturbed_value),
                vreg(undisturbed_value),
                vreg(undisturbed_value),
            ],
        ),
    );
    function.append_inst(undisturbed_target, ret());

    let verified = verify_machine_function(&function);
    assert!(verified.is_ok(), "{verified:?}");
    let liveness = analyze_machine_liveness(&function);
    let entry_liveness = liveness.block_liveness.get(&entry.raw());
    assert!(entry_liveness.is_some(), "{liveness:?}");
    if let Some(entry_liveness) = entry_liveness {
        assert!(entry_liveness.live_out.contains(&agnostic_value.raw()));
        assert!(entry_liveness.live_out.contains(&undisturbed_value.raw()));
    }

    let mut conflict = MachineFunction::new(SymbolId::from_raw(0), "conflicting_vector_edges");
    let entry = conflict.entry;
    let join = conflict.append_block(Some("join".to_string()));
    conflict.append_inst(entry, vsetivli(ZERO, 4));
    conflict.append_inst(entry, vector_load(V1, A0));
    conflict.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Beq),
            vec![reg(T0), reg(ZERO), MachineOperand::block(join)],
        ),
    );
    conflict.append_inst(entry, vsetivli_with_policies(ZERO, 4, false, true));
    conflict.append_inst(entry, jump(join));
    conflict.append_inst(join, vector_store(V1, A0));
    conflict.append_inst(join, ret());
    let error = verify_machine_function(&conflict).err();
    assert!(
        error.as_ref().is_some_and(|error| error
            .to_string()
            .contains("reaches conflicting vector policies")),
        "{error:?}"
    );
}

#[test]
fn vector_pressure_exhaustion_fails_closed_without_spill_rewrite() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "vector_pressure");
    let entry = function.entry;
    let values = (0..32)
        .map(|index| function.add_vector_vreg(Some(format!("v{index}"))))
        .collect::<Vec<_>>();
    function.append_inst(entry, vsetivli(ZERO, 4));
    for value in &values {
        function.append_inst(entry, virtual_vector_load(*value, A0));
    }
    for value in &values {
        function.append_inst(entry, virtual_vector_store(*value, A1));
    }
    function.append_inst(entry, ret());

    let allocator = GreedyMachineAllocator::new(
        Rv64GcTarget::default().with_vector(true),
        GreedyMachineAllocatorConfig::default(),
    );
    let allocation = allocator.allocate_in_place(&mut function);
    assert!(!allocation.spilled.is_empty(), "{allocation:?}");
    assert_eq!(
        allocation.stats.nonspillable_spilled,
        allocation.spilled.len()
    );
    assert_eq!(allocation.stats.rewrite_rounds, 0);
    assert!(
        allocation
            .split_plans
            .iter()
            .all(|plan| { plan.reason == MachineSplitReason::NonSpillableRegisterBankExhausted })
    );
    assert!(function.frame_objects.is_empty());
    assert!(function.blocks.iter().all(|(_, block)| {
        block.insts.iter().all(|inst| {
            !matches!(
                inst.opcode,
                MachineOpcode::Pseudo(PseudoOpcode::SpillLoad | PseudoOpcode::SpillStore)
            )
        })
    }));
}

#[test]
fn scheduler_keeps_scalar_loads_behind_vector_state_and_memory_effects() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "vector_barriers");
    let entry = function.entry;
    function.append_inst(entry, vsetivli(ZERO, 4));
    function.append_inst(entry, vector_load(V1, A0));
    function.append_inst(entry, vector_store(V1, A1));
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Lw),
            vec![reg(T0), reg(A0), MachineOperand::imm(0)],
        ),
    );
    function.append_inst(entry, ret());

    let before = function.blocks.get(entry).map(|block| block.insts.clone());
    let stats = schedule_machine_function(&mut function);
    let after = function.blocks.get(entry).map(|block| block.insts.clone());
    assert_eq!(stats.loads_hoisted, 0);
    assert_eq!(before, after);
}

fn function_vector_prefix(
    function: &mut MachineFunction,
    block: starlight_compiler::codegen::riscv::machine::MachineBlockId,
) {
    function.append_inst(block, vsetivli(ZERO, 4));
    function.append_inst(block, vector_load(V1, A0));
    function.append_inst(block, vector_load(V2, A1));
}

fn vsetivli(rd: starlight_compiler::codegen::riscv::machine::PhysReg, avl: i64) -> MachineInst {
    vsetivli_with_policies(rd, avl, true, true)
}

fn vsetivli_with_policies(
    rd: starlight_compiler::codegen::riscv::machine::PhysReg,
    avl: i64,
    tail_agnostic: bool,
    mask_agnostic: bool,
) -> MachineInst {
    MachineInst::new(
        MachineOpcode::Rv(RvOpcode::Vsetivli),
        vec![
            reg(rd),
            MachineOperand::imm(avl),
            MachineOperand::imm(32),
            MachineOperand::imm(1),
            MachineOperand::imm(i64::from(tail_agnostic)),
            MachineOperand::imm(i64::from(mask_agnostic)),
        ],
    )
}

fn vsetvli(
    rd: starlight_compiler::codegen::riscv::machine::PhysReg,
    avl: starlight_compiler::codegen::riscv::machine::PhysReg,
) -> MachineInst {
    MachineInst::new(
        MachineOpcode::Rv(RvOpcode::Vsetvli),
        vec![
            reg(rd),
            reg(avl),
            MachineOperand::imm(32),
            MachineOperand::imm(1),
            MachineOperand::imm(0),
            MachineOperand::imm(0),
        ],
    )
}

fn vector_load(
    dst: starlight_compiler::codegen::riscv::machine::PhysReg,
    base: starlight_compiler::codegen::riscv::machine::PhysReg,
) -> MachineInst {
    MachineInst::new(
        MachineOpcode::Rv(RvOpcode::Vle32V),
        vec![reg(dst), reg(base)],
    )
}

fn virtual_vector_load(
    dst: starlight_compiler::codegen::riscv::machine::MachineVRegId,
    base: starlight_compiler::codegen::riscv::machine::PhysReg,
) -> MachineInst {
    MachineInst::new(
        MachineOpcode::Rv(RvOpcode::Vle32V),
        vec![vreg(dst), reg(base)],
    )
}

fn vector_store(
    src: starlight_compiler::codegen::riscv::machine::PhysReg,
    base: starlight_compiler::codegen::riscv::machine::PhysReg,
) -> MachineInst {
    MachineInst::new(
        MachineOpcode::Rv(RvOpcode::Vse32V),
        vec![reg(src), reg(base)],
    )
}

fn virtual_vector_store(
    src: starlight_compiler::codegen::riscv::machine::MachineVRegId,
    base: starlight_compiler::codegen::riscv::machine::PhysReg,
) -> MachineInst {
    MachineInst::new(
        MachineOpcode::Rv(RvOpcode::Vse32V),
        vec![vreg(src), reg(base)],
    )
}

fn rv3(
    opcode: RvOpcode,
    dst: starlight_compiler::codegen::riscv::machine::PhysReg,
    lhs: starlight_compiler::codegen::riscv::machine::PhysReg,
    rhs: starlight_compiler::codegen::riscv::machine::PhysReg,
) -> MachineInst {
    MachineInst::new(
        MachineOpcode::Rv(opcode),
        vec![reg(dst), reg(lhs), reg(rhs)],
    )
}

fn virtual_r3(
    opcode: RvOpcode,
    dst: starlight_compiler::codegen::riscv::machine::MachineVRegId,
    lhs: starlight_compiler::codegen::riscv::machine::MachineVRegId,
    rhs: starlight_compiler::codegen::riscv::machine::MachineVRegId,
) -> MachineInst {
    MachineInst::new(
        MachineOpcode::Rv(opcode),
        vec![vreg(dst), vreg(lhs), vreg(rhs)],
    )
}

fn reg(reg: starlight_compiler::codegen::riscv::machine::PhysReg) -> MachineOperand {
    MachineOperand::reg(MachineReg::phys(reg))
}

fn vreg(reg: starlight_compiler::codegen::riscv::machine::MachineVRegId) -> MachineOperand {
    MachineOperand::reg(MachineReg::virt(reg))
}

fn ret() -> MachineInst {
    MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::Return), Vec::new())
}

fn jump(block: starlight_compiler::codegen::riscv::machine::MachineBlockId) -> MachineInst {
    MachineInst::new(
        MachineOpcode::Rv(RvOpcode::Jal),
        vec![reg(ZERO), MachineOperand::block(block)],
    )
}

fn assemble_rvv(asm: &str) -> Result<(), String> {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let mut child = match Command::new("riscv64-linux-gnu-gcc")
        .args([
            "-march=rv64gcv",
            "-mabi=lp64d",
            "-x",
            "assembler",
            "-c",
            "-o",
            "/dev/null",
            "-",
        ])
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(child) => child,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(format!("failed to start RVV assembler: {error}")),
    };
    let Some(mut stdin) = child.stdin.take() else {
        return Err("RVV assembler stdin was not piped".to_string());
    };
    stdin
        .write_all(asm.as_bytes())
        .map_err(|error| format!("failed to write RVV assembly: {error}"))?;
    drop(stdin);
    let output = child
        .wait_with_output()
        .map_err(|error| format!("failed to wait for RVV assembler: {error}"))?;
    if output.status.success() {
        Ok(())
    } else {
        Err(String::from_utf8_lossy(&output.stderr).into_owned())
    }
}
