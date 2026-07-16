#![allow(clippy::panic)]

use starlight_compiler::build_mir;
use starlight_compiler::hir::{ConstValue, ScalarType};
use starlight_compiler::mir::pass_manager::MirPassContext;
use starlight_compiler::mir::passes::dead_temp::DeadTempElim;
use starlight_compiler::mir::passes::loop_address::LoopStrengthReduce;
use starlight_compiler::mir::passes::loop_simplify::LoopSimplify;
use starlight_compiler::mir::passes::loop_unroll_and_jam::LoopUnrollAndJam;
use starlight_compiler::mir::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, MirBinaryOp, MirFunction, MirPass, MirProgram,
    Operand, Place, Rvalue, Statement, Terminator, verify_mir_program,
};

const EXACT_NEST: &str = r#"
int A[8][8];
int C[8][8];

int kernel(int n) {
    int i = 0;
    int j = 0;
    while (j < n) {
        int k = 0;
        int sum = 0;
        while (k < n) {
            sum = sum + C[i][k] * A[k][j];
            k = k + 1;
        }
        A[i][j] = sum;
        j = j + 1;
    }
    return 0;
}

int main() {
    return kernel(3);
}
"#;

const HIGH_PRESSURE_NEST: &str = r#"
int A[8][8];
int C[8][8];

int kernel(
    int n,
    int p0, int p1, int p2, int p3,
    int p4, int p5, int p6, int p7,
    int p8, int p9, int p10, int p11,
    int p12, int p13, int p14, int p15
) {
    int i = 0;
    int j = 0;
    while (j < n) {
        int k = 0;
        int sum = 0;
        while (k < n) {
            sum = sum + C[i][k] * A[k][j];
            k = k + 1;
        }
        A[i][j] = sum;
        j = j + 1;
    }
    return p0 + p1 + p2 + p3 + p4 + p5 + p6 + p7
         + p8 + p9 + p10 + p11 + p12 + p13 + p14 + p15;
}

int main() {
    return kernel(3, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}
"#;

#[derive(Debug, PartialEq)]
struct ProgramShape {
    blocks: Vec<Vec<BasicBlock>>,
    locals: Vec<Vec<LocalDecl>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AddDef {
    destination: LocalId,
    base: LocalId,
    amount: i32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct LessThanDef {
    destination: LocalId,
    lhs: LocalId,
    rhs: Operand,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PairDispatch {
    header: BasicBlockId,
    preheader: BasicBlockId,
    scalar_header: BasicBlockId,
    induction: LocalId,
    next_induction: LocalId,
}

fn prepare_program(source: &str) -> MirProgram {
    let mut program = match build_mir(source) {
        Ok(program) => program,
        Err(err) => panic!("failed to build MIR: {err}"),
    };
    let mut simplify = LoopSimplify;
    if let Err(err) = simplify.run(&mut program) {
        panic!("loop-simplify failed: {err}");
    }
    program
}

fn run_unroll_and_jam(program: &mut MirProgram) -> MirPassContext {
    let mut pass = LoopUnrollAndJam;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(program, &mut ctx) {
        panic!("loop-unroll-and-jam failed: {err}");
    }
    ctx
}

fn run_loop_reduce(program: &mut MirProgram) -> MirPassContext {
    let mut pass = LoopStrengthReduce;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(program, &mut ctx) {
        panic!("loop-reduce failed: {err}");
    }
    ctx
}

fn program_shape(program: &MirProgram) -> ProgramShape {
    ProgramShape {
        blocks: program
            .functions
            .iter()
            .map(|function| {
                function
                    .blocks
                    .iter()
                    .map(|(_, block)| block.clone())
                    .collect()
            })
            .collect(),
        locals: program
            .functions
            .iter()
            .map(|function| {
                function
                    .locals
                    .iter()
                    .map(|(_, local)| local.clone())
                    .collect()
            })
            .collect(),
    }
}

fn function_named<'a>(program: &'a MirProgram, name: &str) -> &'a MirFunction {
    for function in &program.functions {
        if program
            .symbols
            .get(function.symbol)
            .is_some_and(|symbol| symbol.name == name)
        {
            return function;
        }
    }
    panic!("missing MIR function {name}");
}

fn function_named_mut<'a>(program: &'a mut MirProgram, name: &str) -> &'a mut MirFunction {
    let index = program.functions.iter().position(|function| {
        program
            .symbols
            .get(function.symbol)
            .is_some_and(|symbol| symbol.name == name)
    });
    let Some(index) = index else {
        panic!("missing MIR function {name}");
    };
    &mut program.functions[index]
}

fn operand_local(operand: &Operand) -> Option<LocalId> {
    let place = match operand {
        Operand::Copy(place) | Operand::Move(place) => place,
        Operand::Const(_) => return None,
    };
    match place.as_ref() {
        Place::Local(local) => Some(*local),
        Place::Global(_) | Place::Deref(_) | Place::Index { .. } => None,
    }
}

fn operand_i32(operand: &Operand) -> Option<i32> {
    match operand {
        Operand::Const(ConstValue::I32(value)) => Some(*value),
        Operand::Const(ConstValue::F32(_)) | Operand::Copy(_) | Operand::Move(_) => None,
    }
}

fn add_defs(block: &BasicBlock) -> Vec<AddDef> {
    block
        .statements
        .iter()
        .filter_map(|statement| {
            let Statement::Assign {
                place: Place::Local(destination),
                rvalue:
                    Rvalue::Binary {
                        op: MirBinaryOp::Add,
                        lhs,
                        rhs,
                        ty: ScalarType::I32,
                    },
            } = statement
            else {
                return None;
            };
            let (base, amount) = operand_local(lhs)
                .zip(operand_i32(rhs))
                .or_else(|| operand_local(rhs).zip(operand_i32(lhs)))?;
            Some(AddDef {
                destination: *destination,
                base,
                amount,
            })
        })
        .collect()
}

fn less_than_defs(block: &BasicBlock) -> Vec<LessThanDef> {
    block
        .statements
        .iter()
        .filter_map(|statement| {
            let Statement::Assign {
                place: Place::Local(destination),
                rvalue:
                    Rvalue::Binary {
                        op: MirBinaryOp::Lt,
                        lhs,
                        rhs,
                        ty: ScalarType::I32,
                    },
            } = statement
            else {
                return None;
            };
            Some(LessThanDef {
                destination: *destination,
                lhs: operand_local(lhs)?,
                rhs: rhs.clone(),
            })
        })
        .collect()
}

fn switch_targets_on(block: &BasicBlock, discr: LocalId) -> Option<(BasicBlockId, BasicBlockId)> {
    let Terminator::SwitchBool {
        discr: operand,
        false_target,
        true_target,
    } = &block.terminator
    else {
        return None;
    };
    (operand_local(operand) == Some(discr)).then_some((*false_target, *true_target))
}

fn pair_dispatch(function: &MirFunction) -> Option<PairDispatch> {
    function.blocks.iter().find_map(|(header, block)| {
        for add in add_defs(block).into_iter().filter(|add| add.amount == 3) {
            for comparison in less_than_defs(block)
                .into_iter()
                .filter(|comparison| comparison.lhs == add.destination)
            {
                let (scalar_header, preheader) = switch_targets_on(block, comparison.destination)?;
                return Some(PairDispatch {
                    header,
                    preheader,
                    scalar_header,
                    induction: add.base,
                    next_induction: add.destination,
                });
            }
        }
        None
    })
}

fn set_pair_lane_offset(function: &mut MirFunction, dispatch: PairDispatch, amount: i32) -> bool {
    let Some(header) = function.blocks.get_mut(dispatch.header) else {
        return false;
    };
    for statement in &mut header.statements {
        let Statement::Assign {
            place: Place::Local(destination),
            rvalue:
                Rvalue::Binary {
                    op: MirBinaryOp::Add,
                    rhs: Operand::Const(ConstValue::I32(offset)),
                    ty: ScalarType::I32,
                    ..
                },
        } = statement
        else {
            continue;
        };
        if *destination == dispatch.next_induction {
            *offset = amount;
            return true;
        }
    }
    false
}

fn indexed_write_count(block: &BasicBlock) -> usize {
    block
        .statements
        .iter()
        .filter(|statement| {
            matches!(
                statement,
                Statement::Assign {
                    place: Place::Index { .. },
                    ..
                }
            )
        })
        .count()
}

fn i32_mul_count(block: &BasicBlock) -> usize {
    block
        .statements
        .iter()
        .filter(|statement| {
            matches!(
                statement,
                Statement::Assign {
                    rvalue: Rvalue::Binary {
                        op: MirBinaryOp::Mul,
                        ty: ScalarType::I32,
                        ..
                    },
                    ..
                }
            )
        })
        .count()
}

fn operand_is_direct_deref(operand: &Operand, ptr: LocalId) -> bool {
    matches!(
        operand,
        Operand::Copy(place) | Operand::Move(place)
            if place.as_ref() == &Place::Deref(ptr)
    )
}

fn operand_is_adjacent_from_deref(operand: &Operand, ptr: LocalId) -> bool {
    matches!(
        operand,
        Operand::Copy(place) | Operand::Move(place)
            if matches!(
                place.as_ref(),
                Place::Index {
                    base,
                    index: Operand::Const(ConstValue::I32(1)),
                    stride: 1,
                    element: ScalarType::I32,
                } if base.as_ref() == &Place::Deref(ptr)
            )
    )
}

fn assert_grouped_dispatch_and_cleanup(
    function: &MirFunction,
    induction: LocalId,
    scalar_header: BasicBlockId,
) {
    let mut group_guard = None;
    for (block_id, block) in function.blocks.iter() {
        for add in add_defs(block)
            .into_iter()
            .filter(|add| add.base == induction && add.amount == 3)
        {
            for comparison in less_than_defs(block)
                .into_iter()
                .filter(|comparison| comparison.lhs == add.destination)
            {
                if let Some((false_target, true_target)) =
                    switch_targets_on(block, comparison.destination)
                {
                    group_guard = Some((block_id, false_target, true_target, comparison.rhs));
                }
            }
        }
    }

    let Some((_group_header, cleanup_header, _group_preheader, bound)) = group_guard else {
        panic!("missing grouped guard in the form j + 3 < bound");
    };

    let Some(cleanup_block) = function.blocks.get(cleanup_header) else {
        panic!("missing factor-two cleanup header");
    };
    let cleanup_dispatch = add_defs(cleanup_block)
        .into_iter()
        .filter(|add| add.base == induction && add.amount == 1)
        .find_map(|add| {
            less_than_defs(cleanup_block)
                .into_iter()
                .find(|comparison| comparison.lhs == add.destination)
                .and_then(|comparison| {
                    switch_targets_on(cleanup_block, comparison.destination)
                        .map(|targets| (targets, comparison.rhs))
                })
        });
    let Some(((cleanup_false_target, _cleanup_preheader), cleanup_bound)) = cleanup_dispatch else {
        panic!("missing factor-two cleanup guard in the form j + 1 < bound");
    };
    assert_eq!(
        cleanup_false_target, scalar_header,
        "a failed factor-two guard must enter the preserved scalar loop"
    );
    assert_eq!(cleanup_bound, bound);

    let Some(scalar_header_block) = function.blocks.get(scalar_header) else {
        panic!("missing scalar cleanup header");
    };
    assert!(
        less_than_defs(scalar_header_block)
            .into_iter()
            .any(|comparison| comparison.lhs == induction && comparison.rhs == bound),
        "scalar cleanup must retain the original j < bound condition"
    );

    // The three structural guards define a factor-4 main loop, factor-2
    // cleanup, and scalar cleanup. Enumerating the boundary trip counts proves
    // that they neither skip nor duplicate iterations.
    let expected = [
        (0, 0, 0),
        (0, 0, 1),
        (0, 1, 0),
        (0, 1, 1),
        (1, 0, 0),
        (1, 0, 1),
        (1, 1, 0),
        (1, 1, 1),
    ];
    for (trip_count, expected_partition) in (0..=7).zip(expected) {
        let mut j = 0;
        let mut groups = 0;
        while j + 3 < trip_count {
            j += 4;
            groups += 1;
        }
        let mut pairs = 0;
        while j + 1 < trip_count {
            j += 2;
            pairs += 1;
        }
        let mut scalar_tail = 0;
        while j < trip_count {
            j += 1;
            scalar_tail += 1;
        }
        assert_eq!((groups, pairs, scalar_tail), expected_partition);
        assert_eq!(groups * 4 + pairs * 2 + scalar_tail, trip_count);
    }
}

#[test]
fn unroll_and_jam_groups_four_exact_affine_lanes_and_keeps_scalar_tail() {
    let mut program = prepare_program(EXACT_NEST);
    let ctx = run_unroll_and_jam(&mut program);
    assert_eq!(ctx.stats.counter("loop-unroll-and-jam", "rewrites"), 1);
    if let Err(err) = verify_mir_program(&program) {
        panic!("rewritten MIR failed verification: {err}");
    }

    let function = function_named(&program, "kernel");
    assert!(
        function
            .blocks
            .iter()
            .any(|(_, block)| i32_mul_count(block) == 4),
        "grouped inner body must carry four independent i32 multiply-accumulate lanes"
    );

    let Some((grouped_latch_id, grouped_latch, induction)) =
        function.blocks.iter().find_map(|(block_id, block)| {
            if indexed_write_count(block) != 4 {
                return None;
            }
            let induction = add_defs(block)
                .into_iter()
                .find(|add| add.amount == 4)?
                .base;
            Some((block_id, block, induction))
        })
    else {
        panic!("missing grouped latch with four indexed writes and a step-four update");
    };

    let Some((scalar_latch_id, scalar_header)) =
        function.blocks.iter().find_map(|(block_id, block)| {
            if block_id == grouped_latch_id || indexed_write_count(block) != 1 {
                return None;
            }
            let has_scalar_step = add_defs(block)
                .into_iter()
                .any(|add| add.base == induction && add.amount == 1);
            match (&block.terminator, has_scalar_step) {
                (Terminator::Goto(header), true) => Some((block_id, *header)),
                _ => None,
            }
        })
    else {
        panic!("missing preserved step-one scalar cleanup latch");
    };

    assert_ne!(grouped_latch_id, scalar_latch_id);
    assert_eq!(indexed_write_count(grouped_latch), 4);
    assert_grouped_dispatch_and_cleanup(function, induction, scalar_header);
}

#[test]
fn unroll_and_jam_rejects_exhausted_integer_pressure_reserve() {
    let mut program = prepare_program(HIGH_PRESSURE_NEST);
    let before = program_shape(&program);
    let ctx = run_unroll_and_jam(&mut program);

    assert_eq!(ctx.stats.counter("loop-unroll-and-jam", "rewrites"), 0);
    assert_eq!(
        ctx.stats
            .counter("loop-unroll-and-jam", "rejected_pressure"),
        1
    );
    assert_eq!(program_shape(&program), before);
}

#[test]
fn loop_reduce_coalesces_grouped_lane_cursors_after_unroll_and_jam() {
    let mut program = prepare_program(EXACT_NEST);
    let jam_ctx = run_unroll_and_jam(&mut program);
    assert_eq!(jam_ctx.stats.counter("loop-unroll-and-jam", "rewrites"), 1);

    let reduce_ctx = run_loop_reduce(&mut program);
    assert_eq!(
        reduce_ctx
            .stats
            .counter("loop-reduce", "constant_prefix_cursors_coalesced"),
        4,
        "three grouped lanes and the factor-two cleanup must share row cursors"
    );
    // The full nested adjacent-column cursor shadows the recursively
    // discovered A[k][0] base cursor. Loop reduction must prune that parent
    // before applying its register-pressure cap, rather than relying on a
    // later dead-temp cleanup to recover the register.
    assert!(
        reduce_ctx
            .stats
            .counter("loop-reduce", "shadowed_cursor_candidates_pruned")
            >= 1
    );
    let mut dead_temp = DeadTempElim;
    if let Err(err) = dead_temp.run(&mut program) {
        panic!("dead-temp-elimination failed: {err}");
    }
    if let Err(err) = verify_mir_program(&program) {
        panic!("cursor-coalesced MIR failed verification: {err}");
    }

    let function = function_named(&program, "kernel");
    let Some(grouped_body) = function
        .blocks
        .iter()
        .find_map(|(_, block)| (i32_mul_count(block) == 4).then_some(block))
    else {
        panic!("missing grouped multiply-accumulate body");
    };
    let grouped_operands = grouped_body
        .statements
        .iter()
        .filter_map(|statement| match statement {
            Statement::Assign {
                rvalue:
                    Rvalue::Binary {
                        op: MirBinaryOp::Mul,
                        lhs,
                        rhs,
                        ty: ScalarType::I32,
                    },
                ..
            } => Some([lhs, rhs]),
            _ => None,
        })
        .flatten()
        .collect::<Vec<_>>();
    let shared_lane_cursor = function.locals.iter().find_map(|(ptr, local)| {
        (local.name.as_deref() == Some("idx.ptr")
            && grouped_operands
                .iter()
                .any(|operand| operand_is_direct_deref(operand, ptr))
            && grouped_operands
                .iter()
                .any(|operand| operand_is_adjacent_from_deref(operand, ptr)))
        .then_some(ptr)
    });
    assert!(
        shared_lane_cursor.is_some(),
        "A[k][j] and A[k][j + 1] must share one stride-eight cursor with a +1 element load"
    );
    let row_stride_updates = grouped_body
        .statements
        .iter()
        .filter(|statement| {
            matches!(
                statement,
                Statement::Assign {
                    rvalue: Rvalue::AddressOf(Place::Index {
                        base,
                        index: Operand::Const(ConstValue::I32(1)),
                        stride: 8,
                        element: ScalarType::I32,
                    }),
                    ..
                } if matches!(base.as_ref(), Place::Deref(_))
            )
        })
        .count();
    assert_eq!(
        row_stride_updates, 1,
        "the grouped body must carry only one A-row cursor update"
    );
}

#[test]
fn loop_reduce_does_not_coalesce_non_dominating_prefix_definitions() {
    let mut program = prepare_program(EXACT_NEST);
    let jam_ctx = run_unroll_and_jam(&mut program);
    assert_eq!(jam_ctx.stats.counter("loop-unroll-and-jam", "rewrites"), 1);

    let function = function_named_mut(&mut program, "kernel");
    let Some(dispatch) = pair_dispatch(function) else {
        panic!("missing paired dispatch");
    };
    let conflict = function.blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(dispatch.next_induction),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Add,
                lhs: Operand::Copy(Box::new(Place::Local(dispatch.induction))),
                rhs: Operand::Const(ConstValue::I32(2)),
                ty: ScalarType::I32,
            },
        }],
        terminator: Terminator::Goto(dispatch.preheader),
    });
    let Some(pair_header) = function.blocks.get_mut(dispatch.header) else {
        panic!("missing paired header");
    };
    let Terminator::SwitchBool { false_target, .. } = &mut pair_header.terminator else {
        panic!("paired header must end in a boolean guard");
    };
    assert_eq!(*false_target, dispatch.scalar_header);
    *false_target = conflict;

    let ctx = run_loop_reduce(&mut program);

    assert!(ctx.stats.counter("loop-reduce", "candidates_applied") >= 2);
    assert_eq!(
        ctx.stats
            .counter("loop-reduce", "constant_prefix_cursors_coalesced"),
        0,
        "a dominating temp definition plus a conflicting side path does not establish one offset"
    );
}

#[test]
fn loop_reduce_does_not_coalesce_when_prefix_base_changes_before_seed() {
    let mut program = prepare_program(EXACT_NEST);
    let jam_ctx = run_unroll_and_jam(&mut program);
    assert_eq!(jam_ctx.stats.counter("loop-unroll-and-jam", "rewrites"), 1);

    let function = function_named_mut(&mut program, "kernel");
    let Some(dispatch) = pair_dispatch(function) else {
        panic!("missing paired dispatch");
    };
    let Some(pair_preheader) = function.blocks.get_mut(dispatch.preheader) else {
        panic!("missing paired preheader");
    };
    pair_preheader.statements.insert(
        0,
        Statement::Assign {
            place: Place::Local(dispatch.induction),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Add,
                lhs: Operand::Copy(Box::new(Place::Local(dispatch.induction))),
                rhs: Operand::Const(ConstValue::I32(8)),
                ty: ScalarType::I32,
            },
        },
    );

    let ctx = run_loop_reduce(&mut program);
    assert!(ctx.stats.counter("loop-reduce", "candidates_applied") >= 2);
    assert_eq!(
        ctx.stats
            .counter("loop-reduce", "constant_prefix_cursors_coalesced"),
        1,
        "the group must be invalidated while the independent factor-two cleanup remains"
    );
}

#[test]
fn loop_reduce_uses_exact_rv64_memory_immediate_bounds() {
    // Group lane one/two and the factor-two cleanup remain representable in
    // every case. Only the mutated last group lane crosses the byte edge.
    for (offset, expected_coalesced) in [(-512, 4), (511, 4), (512, 3)] {
        let mut program = prepare_program(EXACT_NEST);
        let jam_ctx = run_unroll_and_jam(&mut program);
        assert_eq!(jam_ctx.stats.counter("loop-unroll-and-jam", "rewrites"), 1);
        let function = function_named_mut(&mut program, "kernel");
        let Some(dispatch) = pair_dispatch(function) else {
            panic!("missing paired dispatch");
        };
        assert!(
            set_pair_lane_offset(function, dispatch, offset),
            "missing paired-lane offset definition"
        );

        let ctx = run_loop_reduce(&mut program);
        assert!(ctx.stats.counter("loop-reduce", "candidates_applied") >= 2);
        assert_eq!(
            ctx.stats
                .counter("loop-reduce", "constant_prefix_cursors_coalesced"),
            expected_coalesced,
            "unexpected cursor decision for {offset} i32 elements"
        );
    }
}

#[test]
fn unroll_and_jam_rejects_cross_lane_memory_dependence() {
    let source = r#"
int A[8][8];

int kernel(int n) {
    int i = 0;
    int j = 0;
    while (j < n) {
        int k = 0;
        int sum = 0;
        while (k < n) {
            sum = sum + A[i][k] * A[k][j];
            k = k + 1;
        }
        A[i][j] = sum;
        j = j + 1;
    }
    return 0;
}

int main() {
    return kernel(3);
}
"#;
    let mut program = prepare_program(source);
    let before = program_shape(&program);
    let ctx = run_unroll_and_jam(&mut program);

    assert_eq!(ctx.stats.counter("loop-unroll-and-jam", "rewrites"), 0);
    assert!(
        ctx.stats
            .counter("loop-unroll-and-jam", "rejected_dependence")
            >= 1,
        "the output A[i][j] can overlap the shared input A[i][k]"
    );
    assert_eq!(program_shape(&program), before);
}

#[test]
fn unroll_and_jam_rejects_transposed_lane_input() {
    let source = EXACT_NEST.replace("A[k][j]", "A[j][k]");
    let mut program = prepare_program(&source);
    let before = program_shape(&program);
    let ctx = run_unroll_and_jam(&mut program);

    assert_eq!(ctx.stats.counter("loop-unroll-and-jam", "rewrites"), 0);
    assert!(
        ctx.stats
            .counter("loop-unroll-and-jam", "rejected_dependence")
            >= 1,
        "A[j][k] does not satisfy the cross-lane A[k][j+1] independence proof"
    );
    assert_eq!(program_shape(&program), before);
}

#[test]
fn unroll_and_jam_rejects_row_stride_shorter_than_the_lane_group() {
    let source = EXACT_NEST.replace("[8][8]", "[8][3]");
    let mut program = prepare_program(&source);
    let before = program_shape(&program);
    let ctx = run_unroll_and_jam(&mut program);

    assert_eq!(ctx.stats.counter("loop-unroll-and-jam", "rewrites"), 0);
    assert!(
        ctx.stats
            .counter("loop-unroll-and-jam", "rejected_dependence")
            >= 1,
        "stride three permits A[k][j + 3] to alias A[k + 1][j]"
    );
    assert_eq!(program_shape(&program), before);
}

#[test]
fn unroll_and_jam_rejects_lane_private_accumulator_live_out() {
    let source = r#"
int A[8][8];
int C[8][8];

int kernel(int n) {
    int i = 0;
    int j = 0;
    int sum = 0;
    while (j < n) {
        int k = 0;
        sum = 0;
        while (k < n) {
            sum = sum + C[i][k] * A[k][j];
            k = k + 1;
        }
        A[i][j] = sum;
        j = j + 1;
    }
    return sum;
}

int main() {
    return kernel(3);
}
"#;
    let mut program = prepare_program(source);
    let before = program_shape(&program);
    let ctx = run_unroll_and_jam(&mut program);

    assert_eq!(ctx.stats.counter("loop-unroll-and-jam", "rewrites"), 0);
    assert!(
        ctx.stats
            .counter("loop-unroll-and-jam", "rejected_scalar_shape")
            >= 1,
        "the original final-lane accumulator is observable after the loop"
    );
    assert_eq!(program_shape(&program), before);
}

#[test]
fn unroll_and_jam_rejects_non_unit_outer_step() {
    let source = EXACT_NEST.replace("j = j + 1;", "j = j + 2;");
    let mut program = prepare_program(&source);
    let before = program_shape(&program);
    let ctx = run_unroll_and_jam(&mut program);

    assert_eq!(ctx.stats.counter("loop-unroll-and-jam", "rewrites"), 0);
    assert_eq!(program_shape(&program), before);
}

#[test]
fn unroll_and_jam_rejects_triangular_inner_bound() {
    let source = EXACT_NEST.replacen("while (k < n)", "while (k < j)", 1);
    let mut program = prepare_program(&source);
    let before = program_shape(&program);
    let ctx = run_unroll_and_jam(&mut program);

    assert_eq!(ctx.stats.counter("loop-unroll-and-jam", "rewrites"), 0);
    assert_eq!(program_shape(&program), before);
}
