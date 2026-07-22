use starlight_compiler::codegen::riscv::machine::{
    GreedyMachineAllocator, GreedyMachineAllocatorConfig, MachineFunction, MachineInst,
    MachineOpcode, MachineOperand, MachineReg, PseudoOpcode, RegClass, Rv64GcTarget, RvOpcode,
    analyze_machine_liveness, target::ZERO,
};
use starlight_compiler::hir::symbol::SymbolId;

#[test]
fn two_address_update_keeps_incoming_value_live_across_predecessors() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "two_address_loop");
    let entry = function.entry;
    let body = function.append_block(Some("body".to_string()));
    let latch = function.append_block(Some("latch".to_string()));
    let exit = function.append_block(Some("exit".to_string()));
    let carrier = function.add_vreg(RegClass::Int, None, Some("carrier".to_string()));
    let limit = function.add_vreg(RegClass::Int, None, Some("limit".to_string()));
    let temporary = function.add_vreg(RegClass::Int, None, Some("temporary".to_string()));
    let sink = function.add_vreg(RegClass::Int, None, Some("sink".to_string()));

    for (vreg, value) in [(carrier, 0), (limit, 8)] {
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(vreg)),
                    MachineOperand::imm(value),
                ],
            ),
        );
    }
    function.append_inst(entry, jump_to(body));
    function.append_inst(
        body,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
            vec![
                MachineOperand::reg(MachineReg::virt(temporary)),
                MachineOperand::imm(7),
            ],
        ),
    );
    function.append_inst(
        body,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addw),
            vec![
                MachineOperand::reg(MachineReg::virt(sink)),
                MachineOperand::reg(MachineReg::virt(temporary)),
                MachineOperand::reg(MachineReg::virt(temporary)),
            ],
        ),
    );
    function.append_inst(body, jump_to(latch));
    function.append_inst(
        latch,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addiw),
            vec![
                MachineOperand::reg(MachineReg::virt(carrier)),
                MachineOperand::reg(MachineReg::virt(carrier)),
                MachineOperand::imm(1),
            ],
        ),
    );
    function.append_inst(
        latch,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Blt),
            vec![
                MachineOperand::reg(MachineReg::virt(carrier)),
                MachineOperand::reg(MachineReg::virt(limit)),
                MachineOperand::block(body),
            ],
        ),
    );
    function.append_inst(latch, jump_to(exit));
    function.append_inst(
        exit,
        MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::Return), Vec::new()),
    );

    let liveness = analyze_machine_liveness(&function);
    let latch_facts = liveness
        .block_liveness
        .get(&latch.raw())
        .unwrap_or_else(|| panic!("missing latch liveness"));
    let body_facts = liveness
        .block_liveness
        .get(&body.raw())
        .unwrap_or_else(|| panic!("missing body liveness"));
    assert!(latch_facts.uses.contains(&carrier.raw()));
    assert!(latch_facts.live_in.contains(&carrier.raw()));
    assert!(body_facts.live_in.contains(&carrier.raw()));

    let allocation = GreedyMachineAllocator::new(
        Rv64GcTarget::default(),
        GreedyMachineAllocatorConfig::default(),
    )
    .allocate(&function);
    assert_ne!(
        allocation.assignments.get(&carrier.raw()),
        allocation.assignments.get(&temporary.raw())
    );
}

fn jump_to(target: starlight_compiler::codegen::riscv::machine::MachineBlockId) -> MachineInst {
    MachineInst::new(
        MachineOpcode::Rv(RvOpcode::Jal),
        vec![
            MachineOperand::reg(MachineReg::phys(ZERO)),
            MachineOperand::block(target),
        ],
    )
}
