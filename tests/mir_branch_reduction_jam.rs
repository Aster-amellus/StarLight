#![allow(clippy::panic)]

use std::collections::BTreeSet;

use starlight_compiler::build_mir;
use starlight_compiler::hir::{ConstValue, ScalarType};
use starlight_compiler::mir::core::visit::visit_statement_use_locals;
use starlight_compiler::mir::pass_manager::MirPassContext;
use starlight_compiler::mir::passes::cfg::SimplifyCfg;
use starlight_compiler::mir::passes::copy_prop::CopyProp;
use starlight_compiler::mir::passes::dead_temp::DeadTempElim;
use starlight_compiler::mir::passes::loop_address::LoopStrengthReduce;
use starlight_compiler::mir::passes::loop_branch_reduction_jam::LoopBranchReductionJam;
use starlight_compiler::mir::passes::loop_group::LoopOptimizerPipeline;
use starlight_compiler::mir::passes::loop_simplify::LoopSimplify;
use starlight_compiler::mir::passes::scalar_canonicalization::ScalarCanonicalization;
use starlight_compiler::mir::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, MirBinaryOp, MirFunction, MirPass, MirProgram,
    MirType, Operand, Place, Rvalue, Statement, Terminator, verify_mir_program,
};

const EXACT_BRANCH_REDUCTION: &str = r#"
int X[8][8];
int Y[8][8];
int Z[8][8];

int kernel(int n, int row) {
    int j = 0;
    while (j < n) {
        int k = 0;
        int sum = 0;
        while (k < n) {
            if (X[row][k] * Y[k][j] % 2 == 0) {
                sum = sum + Y[row][k] * X[k][j];
            }
            k = k + 1;
        }
        Z[row][j] = sum;
        j = j + 1;
    }
    return 0;
}

int main() {
    return kernel(3, 1);
}
"#;

const COMPARISON_BRANCH_REDUCTION: &str = r#"
int X[8][8];
int Y[8][8];
int Z[8][8];

int kernel(int n, int row) {
    int j = 0;
    while (j < n) {
        int k = 0;
        int sum = 0;
        while (k < n) {
            if (X[row][k] < Y[k][j]) {
                sum = sum + Y[row][k] * X[k][j];
            }
            k = k + 1;
        }
        Z[row][j] = sum;
        j = j + 1;
    }
    return 0;
}

int main() {
    return kernel(3, 1);
}
"#;

const LOCAL_ARRAY_BRANCH_REDUCTION: &str = r#"
int kernel(int n, int row) {
    int X[8][8];
    int Y[8][8];
    int Z[8][8];
    int j = 0;
    while (j < n) {
        int k = 0;
        int sum = 0;
        while (k < n) {
            if (X[row][k] * Y[k][j] % 2 == 0) {
                sum = sum + Y[row][k] * X[k][j];
            }
            k = k + 1;
        }
        Z[row][j] = sum;
        j = j + 1;
    }
    return 0;
}

int main() {
    return kernel(3, 1);
}
"#;

const HIGH_PRESSURE_BRANCH_REDUCTION: &str = r#"
int X[8][8];
int Y[8][8];
int Z[8][8];

int kernel(
    int n, int row,
    int p0, int p1, int p2, int p3,
    int p4, int p5, int p6, int p7,
    int p8, int p9, int p10, int p11,
    int p12, int p13, int p14, int p15
) {
    int j = 0;
    while (j < n) {
        int k = 0;
        int sum = 0;
        while (k < n) {
            if (X[row][k] * Y[k][j] % 2 == 0) {
                sum = sum + Y[row][k] * X[k][j];
            }
            k = k + 1;
        }
        Z[row][j] = sum;
        j = j + 1;
    }
    return p0 + p1 + p2 + p3 + p4 + p5 + p6 + p7
         + p8 + p9 + p10 + p11 + p12 + p13 + p14 + p15;
}

int main() {
    return kernel(3, 1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}
"#;

#[derive(Debug, PartialEq)]
struct ProgramShape {
    blocks: Vec<Vec<BasicBlock>>,
    locals: Vec<Vec<LocalDecl>>,
}

#[derive(Clone, Copy)]
struct AddDef {
    base: LocalId,
    amount: i32,
}

#[derive(Clone, Copy)]
struct BranchReductionShape {
    predicate_block: BasicBlockId,
    inner_latch: BasicBlockId,
    accumulator: LocalId,
    predicate_comparison: LocalId,
}

fn prepare_program(source: &str) -> MirProgram {
    let mut program = match build_mir(source) {
        Ok(program) => program,
        Err(err) => panic!("failed to build MIR: {err}"),
    };
    let mut simplify_cfg = SimplifyCfg;
    if let Err(err) = simplify_cfg.run(&mut program) {
        panic!("simplify-cfg failed: {err}");
    }
    let mut scalar = ScalarCanonicalization;
    if let Err(err) = scalar.run(&mut program) {
        panic!("scalar-canonicalization failed: {err}");
    }
    let mut copy_prop = CopyProp;
    if let Err(err) = copy_prop.run(&mut program) {
        panic!("copy-propagation failed: {err}");
    }
    let mut dead_temp = DeadTempElim;
    if let Err(err) = dead_temp.run(&mut program) {
        panic!("dead-temp-elimination failed: {err}");
    }
    let mut simplify = LoopSimplify;
    if let Err(err) = simplify.run(&mut program) {
        panic!("loop-simplify failed: {err}");
    }
    program
}

fn run_branch_jam(program: &mut MirProgram) -> MirPassContext {
    let mut pass = LoopBranchReductionJam;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(program, &mut ctx) {
        panic!("loop-branch-reduction-jam failed: {err}");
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

fn function_named<'a>(program: &'a MirProgram, name: &str) -> &'a MirFunction {
    program
        .functions
        .iter()
        .find(|function| {
            program
                .symbols
                .get(function.symbol)
                .is_some_and(|symbol| symbol.name == name)
        })
        .unwrap_or_else(|| panic!("missing MIR function {name}"))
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

fn push_temp_i32(function: &mut MirFunction, name: &str) -> LocalId {
    function.locals.push(LocalDecl {
        name: Some(name.to_string()),
        ty: MirType::I32,
        object: None,
        kind: starlight_compiler::mir::LocalKind::Temp,
    })
}

fn operand_local(operand: &Operand) -> Option<LocalId> {
    let Operand::Copy(place) = operand else {
        return None;
    };
    let Place::Local(local) = place.as_ref() else {
        return None;
    };
    Some(*local)
}

fn operand_i32(operand: &Operand) -> Option<i32> {
    match operand {
        Operand::Const(ConstValue::I32(value)) => Some(*value),
        Operand::Const(ConstValue::F32(_) | ConstValue::F64(_) | ConstValue::Integer { .. })
        | Operand::Copy(_)
        | Operand::Move(_) => None,
    }
}

fn copy_local(local: LocalId) -> Operand {
    Operand::Copy(Box::new(Place::Local(local)))
}

fn binary_destination(statement: &Statement, expected: MirBinaryOp) -> Option<LocalId> {
    let Statement::Assign {
        place: Place::Local(destination),
        rvalue: Rvalue::Binary { op, .. },
    } = statement
    else {
        return None;
    };
    (*op == expected).then_some(*destination)
}

fn copy_definition(statement: &Statement) -> Option<(LocalId, LocalId)> {
    let Statement::Assign {
        place: Place::Local(destination),
        rvalue: Rvalue::Use(source),
    } = statement
    else {
        return None;
    };
    Some((*destination, operand_local(source)?))
}

fn branch_reduction_shape(function: &MirFunction) -> Option<BranchReductionShape> {
    function.blocks.iter().find_map(|(predicate_block, block)| {
        let [product, remainder, comparison, ..] = block.statements.as_slice() else {
            return None;
        };
        binary_destination(product, MirBinaryOp::Mul)?;
        binary_destination(remainder, MirBinaryOp::Rem)?;
        let predicate_comparison = binary_destination(comparison, MirBinaryOp::Eq)?;
        let Terminator::SwitchBool {
            false_target: inner_latch,
            true_target,
            ..
        } = &block.terminator
        else {
            return None;
        };
        let reduction = function.blocks.get(*true_target)?;
        let [reduction_product, accumulate, write_back] = reduction.statements.as_slice() else {
            return None;
        };
        binary_destination(reduction_product, MirBinaryOp::Mul)?;
        let accumulate_temp = binary_destination(accumulate, MirBinaryOp::Add)?;
        let (accumulator, source) = copy_definition(write_back)?;
        if source != accumulate_temp
            || !matches!(&reduction.terminator, Terminator::Goto(target) if target == inner_latch)
        {
            return None;
        }
        Some(BranchReductionShape {
            predicate_block,
            inner_latch: *inner_latch,
            accumulator,
            predicate_comparison,
        })
    })
}

fn operand_matrix_root_local(operand: &Operand) -> Option<LocalId> {
    let Operand::Copy(place) = operand else {
        return None;
    };
    let Place::Index { base, .. } = place.as_ref() else {
        return None;
    };
    let Place::Index { base: root, .. } = base.as_ref() else {
        return None;
    };
    let Place::Local(local) = root.as_ref() else {
        return None;
    };
    Some(*local)
}

fn add_defs(block: &BasicBlock) -> Vec<AddDef> {
    block
        .statements
        .iter()
        .filter_map(|statement| {
            let Statement::Assign {
                place: Place::Local(_),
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
            Some(AddDef { base, amount })
        })
        .collect()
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

fn zero_initializes(statement: &Statement, local: LocalId) -> bool {
    matches!(
        statement,
        Statement::Assign {
            place: Place::Local(destination),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(0))),
        } if *destination == local
    )
}

fn outputs_accumulator(statement: &Statement, accumulator: LocalId) -> bool {
    matches!(
        statement,
        Statement::Assign {
            place: Place::Index { .. },
            rvalue: Rvalue::Use(value),
        } if operand_local(value) == Some(accumulator)
    )
}

fn constant_bound_branch_reduction(bound: i32) -> String {
    constant_bound_source(EXACT_BRANCH_REDUCTION, bound)
}

fn constant_bound_source(source: &str, bound: i32) -> String {
    source
        .replace("[8][8]", &format!("[{bound}][{bound}]"))
        .replace("while (j < n)", &format!("while (j < {bound})"))
        .replace("while (k < n)", &format!("while (k < {bound})"))
}

fn block_has_lt_bound(block: &BasicBlock, lhs: LocalId, bound: i32) -> bool {
    block.statements.iter().any(|statement| {
        matches!(
            statement,
            Statement::Assign {
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Lt,
                    lhs: operand,
                    rhs,
                    ty: ScalarType::I32,
                },
                ..
            } if operand_local(operand) == Some(lhs) && operand_i32(rhs) == Some(bound)
        )
    })
}

fn assert_quad_guards_and_tail_partition(function: &MirFunction, before_blocks: usize, bound: i32) {
    let added = function
        .blocks
        .iter()
        .skip(before_blocks)
        .map(|(id, block)| (id, block))
        .collect::<Vec<_>>();
    assert_eq!(added.len(), 12, "factor four must add its compact CFG");
    let quad_guard = added[0];
    let quad_preheader = added[1];
    let quad_outer_latch = added[11];
    let outer_step = add_defs(quad_outer_latch.1)
        .into_iter()
        .find(|add| add.amount == 4)
        .unwrap_or_else(|| panic!("missing factor-four outer update"));
    assert_eq!(indexed_write_count(quad_outer_latch.1), 4);
    assert!(block_has_lt_bound(quad_guard.1, outer_step.base, bound - 3));

    let Terminator::SwitchBool {
        false_target: scalar_header,
        true_target,
        ..
    } = quad_guard.1.terminator
    else {
        panic!("factor-four guard must branch to the quad and scalar schedules");
    };
    assert_eq!(true_target, quad_preheader.0);
    assert!(block_has_lt_bound(
        function
            .blocks
            .get(scalar_header)
            .unwrap_or_else(|| panic!("missing original scalar header")),
        outer_step.base,
        bound
    ));

    for amount in 1..=3 {
        assert!(
            add_defs(quad_preheader.1)
                .into_iter()
                .any(|add| add.base == outer_step.base && add.amount == amount),
            "quad preheader lost j + {amount}"
        );
    }

    // Legality invariant: the main schedule consumes four adjacent lanes only
    // when all four are in range. The untouched scalar loop then handles zero
    // to three tail lanes, so the two schedules neither overlap nor leave gaps.
    for trip_count in 0..=19 {
        let mut lane = 0;
        let mut visited = Vec::new();
        let mut counts = (0, 0);
        while lane < trip_count {
            if lane + 3 < trip_count {
                visited.extend(lane..lane + 4);
                lane += 4;
                counts.0 += 1;
            } else {
                visited.push(lane);
                lane += 1;
                counts.1 += 1;
            }
        }
        assert_eq!(counts, (trip_count / 4, trip_count % 4));
        assert_eq!(visited, (0..trip_count).collect::<Vec<_>>());
    }
}

fn assert_quad_predicated_paths(function: &MirFunction, before_blocks: usize) {
    let added = function
        .blocks
        .iter()
        .skip(before_blocks)
        .map(|(id, block)| (id, block))
        .collect::<Vec<_>>();
    let predicate_blocks = [
        (added[2].0, 0),
        (added[3].0, 1),
        (added[4].0, 2),
        (added[5].0, 3),
    ];
    let reduction_blocks = [
        (added[6].0, 0),
        (added[7].0, 1),
        (added[8].0, 2),
        (added[9].0, 3),
    ];
    let inner_latch = added[10].0;
    assert_eq!(
        added[2].1.statements.len(),
        added[3].1.statements.len() + 2,
        "the first predicate must load both loop-invariant lane operands once"
    );

    // PERF invariant: one four-block predicate chain selects four independent
    // straight-line reductions. Enumerating every mask proves that each true
    // lane executes exactly once and every false lane is skipped.
    for mask in 0_u8..16 {
        let mut block_id = added[2].0;
        let mut reductions = [0_usize; 4];
        let mut steps = 0;
        while block_id != inner_latch {
            steps += 1;
            assert!(steps <= 8, "quad predicate path did not converge");
            let block = function
                .blocks
                .get(block_id)
                .unwrap_or_else(|| panic!("missing quad block {block_id:?}"));
            if let Some((_, lane)) = predicate_blocks
                .iter()
                .find(|(candidate, _)| *candidate == block_id)
            {
                let Terminator::SwitchBool {
                    false_target,
                    true_target,
                    ..
                } = block.terminator
                else {
                    panic!("quad predicate block lost its conditional branch");
                };
                block_id = if mask & (1 << *lane) == 0 {
                    false_target
                } else {
                    true_target
                };
                continue;
            }
            if let Some((_, lane)) = reduction_blocks
                .iter()
                .find(|(candidate, _)| *candidate == block_id)
            {
                reductions[*lane] += 1;
                let Terminator::Goto(target) = block.terminator else {
                    panic!("quad reduction block lost its straight-line successor");
                };
                block_id = target;
                continue;
            }
            panic!("unexpected block {block_id:?} in quad predicate path");
        }
        for (lane, count) in reductions.into_iter().enumerate() {
            assert_eq!(
                count,
                usize::from(mask & (1 << lane) != 0),
                "mask {mask:04b}, lane {lane}"
            );
        }
    }
}

#[test]
fn branch_jam_quads_large_constant_crossed_reduction_with_scalar_tail() {
    let source = constant_bound_branch_reduction(32);
    let mut program = prepare_program(&source);
    let before_blocks = function_named(&program, "kernel").blocks.len();
    let ctx = run_branch_jam(&mut program);

    assert_eq!(
        ctx.stats.counter("loop-branch-reduction-jam", "rewrites"),
        1,
        "{:#?}",
        ctx.stats
    );
    assert_eq!(
        ctx.stats
            .counter("loop-branch-reduction-jam", "factor_four_rewrites"),
        1,
        "{:#?}",
        ctx.stats
    );
    assert_eq!(
        ctx.stats.counter(
            "loop-branch-reduction-jam",
            "budget_branches_saved_per_group"
        ),
        3
    );
    assert_eq!(
        ctx.stats
            .counter("loop-branch-reduction-jam", "budget_independent_chains"),
        4
    );
    if let Err(err) = verify_mir_program(&program) {
        panic!("factor-four MIR failed verification: {err}");
    }
    let function = function_named(&program, "kernel");
    assert_eq!(
        function.blocks.len(),
        before_blocks + 12,
        "factor four must add only its compact main schedule"
    );
    assert_quad_guards_and_tail_partition(function, before_blocks, 32);
}

#[test]
fn branch_jam_quad_predicated_schedule_executes_each_selected_lane_once() {
    let source = constant_bound_branch_reduction(32);
    let mut program = prepare_program(&source);
    let before_blocks = function_named(&program, "kernel").blocks.len();
    let ctx = run_branch_jam(&mut program);

    assert_eq!(
        ctx.stats
            .counter("loop-branch-reduction-jam", "factor_four_rewrites"),
        1,
        "{:#?}",
        ctx.stats
    );
    if let Err(err) = verify_mir_program(&program) {
        panic!("factor-four MIR failed verification: {err}");
    }
    assert_quad_predicated_paths(function_named(&program, "kernel"), before_blocks);
}

#[test]
fn branch_jam_accepts_pure_comparison_predicate_template() {
    let source = constant_bound_source(COMPARISON_BRANCH_REDUCTION, 32);
    let mut program = prepare_program(&source);
    let ctx = run_branch_jam(&mut program);

    assert_eq!(
        ctx.stats
            .counter("loop-branch-reduction-jam", "factor_four_rewrites"),
        1,
        "{:#?}",
        ctx.stats
    );
    if let Err(err) = verify_mir_program(&program) {
        panic!("comparison-predicate MIR failed verification: {err}");
    }
}

#[test]
fn branch_jam_does_not_require_crossed_input_objects() {
    let source =
        constant_bound_branch_reduction(32).replace("Y[row][k] * X[k][j]", "Y[row][k] * Y[k][j]");
    let mut program = prepare_program(&source);
    let ctx = run_branch_jam(&mut program);

    assert_eq!(
        ctx.stats
            .counter("loop-branch-reduction-jam", "factor_four_rewrites"),
        1,
        "{:#?}",
        ctx.stats
    );
    if let Err(err) = verify_mir_program(&program) {
        panic!("non-crossed branch-jam MIR failed verification: {err}");
    }
}

#[test]
fn branch_jam_matches_predicate_output_by_dataflow() {
    let source = constant_bound_source(COMPARISON_BRANCH_REDUCTION, 32);
    let mut program = prepare_program(&source);
    let predicate_block = function_named(&program, "kernel")
        .blocks
        .iter()
        .find_map(|(block_id, block)| {
            block
                .statements
                .iter()
                .any(|statement| {
                    matches!(
                        statement,
                        Statement::Assign {
                            rvalue: Rvalue::Binary {
                                op: MirBinaryOp::Lt,
                                lhs: Operand::Copy(lhs),
                                rhs: Operand::Copy(rhs),
                                ..
                            },
                            ..
                        } if matches!(lhs.as_ref(), Place::Index { .. })
                            && matches!(rhs.as_ref(), Place::Index { .. })
                    )
                })
                .then_some(block_id)
        })
        .unwrap_or_else(|| panic!("missing comparison predicate block"));
    let function = function_named_mut(&mut program, "kernel");
    let dead = push_temp_i32(function, "dead_predicate_suffix");
    let block = function
        .blocks
        .get_mut(predicate_block)
        .unwrap_or_else(|| panic!("missing predicate block"));
    block.statements.push(Statement::Assign {
        place: Place::Local(dead),
        rvalue: Rvalue::Binary {
            op: MirBinaryOp::Add,
            lhs: Operand::Const(ConstValue::I32(1)),
            rhs: Operand::Const(ConstValue::I32(2)),
            ty: ScalarType::I32,
        },
    });

    let ctx = run_branch_jam(&mut program);

    assert_eq!(
        ctx.stats
            .counter("loop-branch-reduction-jam", "factor_four_rewrites"),
        1,
        "{:#?}",
        ctx.stats
    );
    if let Err(err) = verify_mir_program(&program) {
        panic!("dataflow predicate MIR failed verification: {err}");
    }
}

#[test]
fn branch_jam_resolves_reduction_and_deep_update_copies_by_dataflow() {
    let source = constant_bound_branch_reduction(32);
    let mut program = prepare_program(&source);
    let shape = branch_reduction_shape(function_named(&program, "kernel"))
        .unwrap_or_else(|| panic!("missing branch-reduction diamond"));
    let function = function_named_mut(&mut program, "kernel");
    let dead_reduction = push_temp_i32(function, "dead_reduction_copy");
    let update_copies = (0..8)
        .map(|index| push_temp_i32(function, &format!("update_copy{index}")))
        .collect::<Vec<_>>();
    let true_block = match function
        .blocks
        .get(shape.predicate_block)
        .map(|block| &block.terminator)
    {
        Some(Terminator::SwitchBool { true_target, .. }) => *true_target,
        _ => panic!("predicate block lost its true edge"),
    };
    function
        .blocks
        .get_mut(true_block)
        .unwrap_or_else(|| panic!("missing reduction block"))
        .statements
        .insert(
            1,
            Statement::Assign {
                place: Place::Local(dead_reduction),
                rvalue: Rvalue::Use(copy_local(shape.accumulator)),
            },
        );

    let latch = function
        .blocks
        .get_mut(shape.inner_latch)
        .unwrap_or_else(|| panic!("missing inner latch"));
    let Some(mut induction_writeback) = latch.statements.pop() else {
        panic!("inner latch lost its induction writeback");
    };
    let Some((_, mut source)) = copy_definition(&induction_writeback) else {
        panic!("inner latch writeback is not a copy");
    };
    for destination in update_copies {
        latch.statements.push(Statement::Assign {
            place: Place::Local(destination),
            rvalue: Rvalue::Use(copy_local(source)),
        });
        source = destination;
    }
    let Statement::Assign { rvalue, .. } = &mut induction_writeback else {
        panic!("inner induction writeback is not an assignment");
    };
    *rvalue = Rvalue::Use(copy_local(source));
    latch.statements.push(induction_writeback);

    let ctx = run_branch_jam(&mut program);
    assert_eq!(
        ctx.stats
            .counter("loop-branch-reduction-jam", "factor_four_rewrites"),
        1,
        "{:#?}",
        ctx.stats
    );
    if let Err(err) = verify_mir_program(&program) {
        panic!("dataflow-matched branch jam failed verification: {err}");
    }
}

#[test]
fn branch_jam_uses_loop_facts_for_initializer_and_output_order() {
    let source = constant_bound_branch_reduction(32);
    let mut program = prepare_program(&source);
    let shape = branch_reduction_shape(function_named(&program, "kernel"))
        .unwrap_or_else(|| panic!("missing branch-reduction diamond"));
    let function = function_named_mut(&mut program, "kernel");
    let dead_initializer = push_temp_i32(function, "dead_initializer");
    let (_, inner_preheader) = function
        .blocks
        .iter_mut()
        .find(|(_, block)| {
            block.statements.len() == 2
                && block
                    .statements
                    .iter()
                    .any(|statement| zero_initializes(statement, shape.accumulator))
        })
        .unwrap_or_else(|| panic!("missing reduction preheader"));
    inner_preheader.statements.swap(0, 1);
    inner_preheader.statements.push(Statement::Assign {
        place: Place::Local(dead_initializer),
        rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(0))),
    });

    let (_, outer_latch) = function
        .blocks
        .iter_mut()
        .find(|(_, block)| {
            block
                .statements
                .iter()
                .any(|statement| outputs_accumulator(statement, shape.accumulator))
        })
        .unwrap_or_else(|| panic!("missing reduction output latch"));
    outer_latch.statements.swap(0, 1);

    let ctx = run_branch_jam(&mut program);
    assert_eq!(
        ctx.stats
            .counter("loop-branch-reduction-jam", "factor_four_rewrites"),
        1,
        "{:#?}",
        ctx.stats
    );
    if let Err(err) = verify_mir_program(&program) {
        panic!("loop-fact matched branch jam failed verification: {err}");
    }
}

#[test]
fn branch_jam_rejects_output_after_induction_writeback() {
    let source = constant_bound_branch_reduction(32);
    let mut program = prepare_program(&source);
    let shape = branch_reduction_shape(function_named(&program, "kernel"))
        .unwrap_or_else(|| panic!("missing branch-reduction diamond"));
    let function = function_named_mut(&mut program, "kernel");
    let (_, outer_latch) = function
        .blocks
        .iter_mut()
        .find(|(_, block)| {
            block
                .statements
                .iter()
                .any(|statement| outputs_accumulator(statement, shape.accumulator))
        })
        .unwrap_or_else(|| panic!("missing reduction output latch"));
    outer_latch.statements.rotate_left(1);

    let before = program_shape(&program);
    let ctx = run_branch_jam(&mut program);
    assert_eq!(
        ctx.stats.counter("loop-branch-reduction-jam", "rewrites"),
        0
    );
    assert_eq!(program_shape(&program), before);
}

#[test]
fn branch_jam_rejects_observable_extra_reduction_copy() {
    let source = constant_bound_branch_reduction(32);
    let mut program = prepare_program(&source);
    let shape = branch_reduction_shape(function_named(&program, "kernel"))
        .unwrap_or_else(|| panic!("missing branch-reduction diamond"));
    let function = function_named_mut(&mut program, "kernel");
    let observed = push_temp_i32(function, "observed_reduction_copy");
    let true_block = match function
        .blocks
        .get(shape.predicate_block)
        .map(|block| &block.terminator)
    {
        Some(Terminator::SwitchBool { true_target, .. }) => *true_target,
        _ => panic!("predicate block lost its true edge"),
    };
    function
        .blocks
        .get_mut(true_block)
        .unwrap_or_else(|| panic!("missing reduction block"))
        .statements
        .push(Statement::Assign {
            place: Place::Local(observed),
            rvalue: Rvalue::Use(copy_local(shape.accumulator)),
        });
    let Some((return_block, _)) = function
        .blocks
        .iter()
        .find(|(_, block)| matches!(block.terminator, Terminator::Return(Some(_))))
    else {
        panic!("missing kernel return block");
    };
    function
        .blocks
        .get_mut(return_block)
        .unwrap_or_else(|| panic!("missing kernel return block"))
        .terminator = Terminator::Return(Some(copy_local(observed)));

    let before = program_shape(&program);
    let ctx = run_branch_jam(&mut program);
    assert_eq!(
        ctx.stats.counter("loop-branch-reduction-jam", "rewrites"),
        0
    );
    assert_eq!(program_shape(&program), before);
}

#[test]
fn branch_jam_rejects_trip_count_below_smallest_factor_amortization_floor() {
    let source = constant_bound_branch_reduction(7);
    let mut program = prepare_program(&source);
    let before = program_shape(&program);
    let ctx = run_branch_jam(&mut program);

    assert_eq!(
        ctx.stats.counter("loop-branch-reduction-jam", "rewrites"),
        0,
        "{:#?}",
        ctx.stats
    );
    assert_eq!(
        ctx.stats
            .counter("loop-branch-reduction-jam", "rejected_domain"),
        1,
        "{:#?}",
        ctx.stats
    );
    assert_eq!(program_shape(&program), before);
}

#[test]
fn branch_jam_falls_back_to_factor_two_for_small_legal_domain() {
    let source = constant_bound_branch_reduction(8);
    let mut program = prepare_program(&source);
    let ctx = run_branch_jam(&mut program);

    assert_eq!(
        ctx.stats
            .counter("loop-branch-reduction-jam", "factor_two_rewrites"),
        1,
        "{:#?}",
        ctx.stats
    );
    assert_eq!(
        ctx.stats
            .counter("loop-branch-reduction-jam", "factor_four_rewrites"),
        0,
        "{:#?}",
        ctx.stats
    );
    if let Err(err) = verify_mir_program(&program) {
        panic!("factor-two fallback MIR failed verification: {err}");
    }
}

#[test]
fn branch_jam_retains_shared_row_cursor_after_pruning_shadowed_parents() {
    let source = constant_bound_branch_reduction(32);
    let mut program = prepare_program(&source);
    let before_blocks = function_named(&program, "kernel").blocks.len();
    let jam_ctx = run_branch_jam(&mut program);
    assert_eq!(
        jam_ctx
            .stats
            .counter("loop-branch-reduction-jam", "rewrites"),
        1
    );
    let jammed_blocks = function_named(&program, "kernel")
        .blocks
        .iter()
        .skip(before_blocks)
        .map(|(block_id, _)| block_id)
        .collect::<Vec<_>>();

    let reduce_ctx = run_loop_reduce(&mut program);
    // Four adjacent A[k][j] / B[k][j] lanes share cursor anchors. Their
    // recursively discovered A[k] / B[k] parents are never referenced once
    // the full nested places rewrite. The bounded cohort admits four raw mixed
    // candidates, then offset coalescing and shadow pruning must leave the four
    // cursors used by the transformed loop.
    assert!(
        reduce_ctx
            .stats
            .counter("loop-reduce", "shadowed_cursor_candidates_pruned")
            >= 2,
        "{:#?}",
        reduce_ctx.stats
    );
    assert_eq!(
        reduce_ctx
            .stats
            .counter("loop-reduce", "mixed_cowalk_candidates_retained"),
        4,
        "{:#?}",
        reduce_ctx.stats
    );
    assert_eq!(
        reduce_ctx
            .stats
            .counter("loop-reduce", "mixed_cowalk_candidates_dropped"),
        0,
        "{:#?}",
        reduce_ctx.stats
    );
    if let Err(err) = verify_mir_program(&program) {
        panic!("cursor-reduced branch-jam MIR failed verification: {err}");
    }
    let function = function_named(&program, "kernel");
    let cursor_locals = function
        .locals
        .iter()
        .filter_map(|(local, decl)| (decl.name.as_deref() == Some("idx.ptr")).then_some(local))
        .collect::<BTreeSet<_>>();
    let mut jammed_cursor_uses = BTreeSet::new();
    for block_id in jammed_blocks {
        let block = function
            .blocks
            .get(block_id)
            .unwrap_or_else(|| panic!("missing jammed block {block_id:?}"));
        for statement in &block.statements {
            visit_statement_use_locals(statement, &mut |local| {
                if cursor_locals.contains(&local) {
                    jammed_cursor_uses.insert(local);
                }
            });
        }
    }
    assert_eq!(
        jammed_cursor_uses.len(),
        4,
        "quad k-loop should carry two row-stride and two stride-one cursors"
    );
}

#[test]
fn branch_jam_quad_keeps_affine_cursors_in_its_compact_predicated_loop() {
    let source = constant_bound_branch_reduction(32);
    let mut program = prepare_program(&source);
    let before_blocks = function_named(&program, "kernel").blocks.len();
    let jam_ctx = run_branch_jam(&mut program);
    assert_eq!(
        jam_ctx
            .stats
            .counter("loop-branch-reduction-jam", "factor_four_rewrites"),
        1,
        "{:#?}",
        jam_ctx.stats
    );
    let quad_blocks = function_named(&program, "kernel")
        .blocks
        .iter()
        .skip(before_blocks)
        .map(|(block_id, _)| block_id)
        .collect::<Vec<_>>();

    let reduce_ctx = run_loop_reduce(&mut program);
    assert!(
        reduce_ctx
            .stats
            .counter("loop-reduce", "candidates_applied")
            >= 4,
        "{:#?}",
        reduce_ctx.stats
    );
    if let Err(err) = verify_mir_program(&program) {
        panic!("cursor-reduced factor-four MIR failed verification: {err}");
    }

    // PERF: The four-lane predicated loop still carries only four affine
    // streams. Keeping those streams as cursors removes repeated row-stride
    // address arithmetic from every k iteration without widening the pass's
    // four-cursor pressure bound.
    let function = function_named(&program, "kernel");
    let cursor_locals = function
        .locals
        .iter()
        .filter_map(|(local, decl)| (decl.name.as_deref() == Some("idx.ptr")).then_some(local))
        .collect::<BTreeSet<_>>();
    let mut quad_cursor_uses = BTreeSet::new();
    for block_id in quad_blocks {
        let block = function
            .blocks
            .get(block_id)
            .unwrap_or_else(|| panic!("missing factor-four block {block_id:?}"));
        for statement in &block.statements {
            visit_statement_use_locals(statement, &mut |local| {
                if cursor_locals.contains(&local) {
                    quad_cursor_uses.insert(local);
                }
            });
        }
    }
    assert_eq!(
        quad_cursor_uses.len(),
        4,
        "factor-four k-loop should carry its four bounded affine cursors"
    );
}

#[test]
fn loop_optimizer_preserves_affine_lane_shape_until_address_reduction() {
    let source = constant_bound_branch_reduction(32);
    let mut program = prepare_program(&source);
    let mut optimizer = LoopOptimizerPipeline;
    let mut ctx = MirPassContext::default();
    if let Err(err) = optimizer.run_with_context(&mut program, &mut ctx) {
        panic!("loop optimizer failed: {err}");
    }

    assert_eq!(
        ctx.stats
            .counter("loop-branch-reduction-jam", "factor_four_rewrites"),
        1,
        "{:#?}",
        ctx.stats
    );
    let child_names = ctx
        .stats
        .runs()
        .iter()
        .map(|run| run.name.as_str())
        .collect::<Vec<_>>();
    let branch_jam = child_names
        .iter()
        .position(|name| *name == "loop-branch-reduction-jam")
        .unwrap_or_else(|| panic!("missing branch reduction child: {:#?}", ctx.stats));
    let loop_reduce = child_names
        .iter()
        .enumerate()
        .skip(branch_jam + 1)
        .find_map(|(index, name)| (*name == "loop-reduce").then_some(index))
        .unwrap_or_else(|| panic!("missing address reduction child: {:#?}", ctx.stats));
    assert!(
        !child_names[branch_jam + 1..loop_reduce]
            .iter()
            .any(|name| *name == "scalar-canonicalization"),
        "scalar cleanup must not obscure unrolled affine lane offsets"
    );
}

#[test]
fn branch_jam_rejects_output_that_can_alias_an_input() {
    let source =
        constant_bound_branch_reduction(32).replace("Z[row][j] = sum;", "X[row][j] = sum;");
    let mut program = prepare_program(&source);
    let before = program_shape(&program);
    let ctx = run_branch_jam(&mut program);

    assert_eq!(
        ctx.stats.counter("loop-branch-reduction-jam", "rewrites"),
        0
    );
    assert!(
        ctx.stats
            .counter("loop-branch-reduction-jam", "rejected_dependence")
            >= 1
    );
    assert_eq!(program_shape(&program), before);
}

#[test]
fn branch_jam_rejects_speculative_common_load_without_equal_object_shape() {
    let source = constant_bound_branch_reduction(32).replace("int Y[32][32];", "int Y[33][32];");
    let mut program = prepare_program(&source);
    let before = program_shape(&program);
    let ctx = run_branch_jam(&mut program);

    assert_eq!(
        ctx.stats.counter("loop-branch-reduction-jam", "rewrites"),
        0
    );
    assert!(
        ctx.stats
            .counter("loop-branch-reduction-jam", "rejected_dependence")
            >= 1
    );
    assert_eq!(program_shape(&program), before);
}

#[test]
fn branch_jam_rejects_potentially_trapping_predicate() {
    let source = constant_bound_branch_reduction(32).replace("% 2 == 0", "% row == 0");
    let mut program = prepare_program(&source);
    let before = program_shape(&program);
    let ctx = run_branch_jam(&mut program);

    assert_eq!(
        ctx.stats.counter("loop-branch-reduction-jam", "rewrites"),
        0
    );
    assert!(
        ctx.stats
            .counter("loop-branch-reduction-jam", "rejected_predicate_shape")
            >= 1
    );
    assert_eq!(program_shape(&program), before);
}

#[test]
fn branch_jam_rejects_side_effecting_predicate() {
    let source = constant_bound_branch_reduction(32)
        .replace(
            "int kernel(int n, int row) {",
            "int observe(int x) { putint(x); return x; }\n\nint kernel(int n, int row) {",
        )
        .replace("X[row][k] * Y[k][j]", "observe(X[row][k]) * Y[k][j]");
    let mut program = prepare_program(&source);
    let before = program_shape(&program);
    let ctx = run_branch_jam(&mut program);

    assert_eq!(
        ctx.stats.counter("loop-branch-reduction-jam", "rewrites"),
        0
    );
    let rejected_cfg = ctx
        .stats
        .counter("loop-branch-reduction-jam", "rejected_control_shape")
        + ctx
            .stats
            .counter("loop-branch-reduction-jam", "rejected_nest_shape")
        + ctx
            .stats
            .counter("loop-branch-reduction-jam", "rejected_predicate_shape");
    assert!(rejected_cfg >= 1);
    assert_eq!(program_shape(&program), before);
}

#[test]
fn branch_jam_rejects_predicate_condition_reusing_accumulator() {
    let source = constant_bound_branch_reduction(32);
    let mut program = prepare_program(&source);
    let shape = branch_reduction_shape(function_named(&program, "kernel"))
        .unwrap_or_else(|| panic!("missing strict branch-reduction diamond"));
    let function = function_named_mut(&mut program, "kernel");
    let predicate = function
        .blocks
        .get_mut(shape.predicate_block)
        .unwrap_or_else(|| panic!("missing predicate block"));

    // Model valid non-SSA MIR where the frontend's bool-copy destination
    // reuses `sum`. Scalar execution then adds the product to true (1), while
    // duplicating only the second accumulator would add it to zero.
    predicate.statements.push(Statement::Assign {
        place: Place::Local(shape.accumulator),
        rvalue: Rvalue::Use(copy_local(shape.predicate_comparison)),
    });
    let Terminator::SwitchBool { discr, .. } = &mut predicate.terminator else {
        panic!("predicate block lost its bool terminator");
    };
    *discr = copy_local(shape.accumulator);

    if let Err(err) = verify_mir_program(&program) {
        panic!("crafted condition-collision MIR failed verification: {err}");
    }
    let before = program_shape(&program);
    let ctx = run_branch_jam(&mut program);

    assert_eq!(
        ctx.stats.counter("loop-branch-reduction-jam", "rewrites"),
        0
    );
    assert!(
        ctx.stats
            .counter("loop-branch-reduction-jam", "rejected_scalar_shape")
            >= 1
    );
    assert_eq!(program_shape(&program), before);
}

#[test]
fn branch_jam_rejects_inner_update_temp_reusing_accumulator() {
    let source = constant_bound_branch_reduction(32);
    let mut program = prepare_program(&source);
    let shape = branch_reduction_shape(function_named(&program, "kernel"))
        .unwrap_or_else(|| panic!("missing strict branch-reduction diamond"));
    let function = function_named_mut(&mut program, "kernel");
    let latch = function
        .blocks
        .get_mut(shape.inner_latch)
        .unwrap_or_else(|| panic!("missing inner latch"));
    let [update, copy] = latch.statements.as_mut_slice() else {
        panic!("inner latch no longer has update-and-copy shape");
    };

    // Reusing `sum` for k+1 is legal MIR, but the jammed loop carries only the
    // lane-zero write. Fresh lane accumulators would retain different
    // value, so this local-role collision must block the transformation.
    let Statement::Assign { place, .. } = update else {
        panic!("inner update is not an assignment");
    };
    *place = Place::Local(shape.accumulator);
    let Statement::Assign { rvalue, .. } = copy else {
        panic!("inner induction copy is not an assignment");
    };
    *rvalue = Rvalue::Use(copy_local(shape.accumulator));

    if let Err(err) = verify_mir_program(&program) {
        panic!("crafted update-collision MIR failed verification: {err}");
    }
    let before = program_shape(&program);
    let ctx = run_branch_jam(&mut program);

    assert_eq!(
        ctx.stats.counter("loop-branch-reduction-jam", "rewrites"),
        0
    );
    assert!(
        ctx.stats
            .counter("loop-branch-reduction-jam", "rejected_scalar_shape")
            >= 1
    );
    assert_eq!(program_shape(&program), before);
}

#[test]
fn branch_jam_rejects_indirectly_observable_lane_private_local() {
    let source = constant_bound_branch_reduction(32);
    let mut program = prepare_program(&source);
    let accumulator = branch_reduction_shape(function_named(&program, "kernel"))
        .unwrap_or_else(|| panic!("missing strict branch-reduction diamond"))
        .accumulator;
    let function = function_named_mut(&mut program, "kernel");
    let pointer = function.locals.push(LocalDecl {
        name: Some("escaped_accumulator".to_string()),
        ty: MirType::Pointer {
            pointee: ScalarType::I32,
        },
        object: None,
        kind: starlight_compiler::mir::LocalKind::Temp,
    });
    let observed = function.locals.push(LocalDecl {
        name: Some("observed_accumulator".to_string()),
        ty: MirType::I32,
        object: None,
        kind: starlight_compiler::mir::LocalKind::Temp,
    });
    let entry = function.entry;
    let entry_block = function
        .blocks
        .get_mut(entry)
        .unwrap_or_else(|| panic!("missing kernel entry"));
    entry_block.statements.insert(
        0,
        Statement::Assign {
            place: Place::Local(pointer),
            rvalue: Rvalue::AddressOf(Place::Local(accumulator)),
        },
    );
    let Some((return_block, _)) = function
        .blocks
        .iter()
        .find(|(_, block)| matches!(block.terminator, Terminator::Return(Some(_))))
    else {
        panic!("missing kernel return block");
    };
    let return_block = function
        .blocks
        .get_mut(return_block)
        .unwrap_or_else(|| panic!("missing kernel return block"));
    return_block.statements.push(Statement::Assign {
        place: Place::Local(observed),
        rvalue: Rvalue::Use(Operand::Copy(Box::new(Place::Deref(pointer)))),
    });
    return_block.terminator = Terminator::Return(Some(copy_local(observed)));

    if let Err(err) = verify_mir_program(&program) {
        panic!("crafted indirect-live-out MIR failed verification: {err}");
    }
    let before = program_shape(&program);
    let ctx = run_branch_jam(&mut program);

    assert_eq!(
        ctx.stats.counter("loop-branch-reduction-jam", "rewrites"),
        0
    );
    assert_eq!(
        ctx.stats
            .counter("loop-branch-reduction-jam", "rejected_address_taken"),
        1
    );
    assert_eq!(program_shape(&program), before);
}

#[test]
fn branch_jam_rejects_address_exposed_loop_control() {
    let source = constant_bound_branch_reduction(32);
    let mut program = prepare_program(&source);
    let function = function_named_mut(&mut program, "kernel");
    let induction = function
        .locals
        .iter()
        .find_map(|(local, declaration)| {
            (declaration.name.as_deref() == Some("j")).then_some(local)
        })
        .unwrap_or_else(|| panic!("missing outer induction"));
    let control_output = function
        .blocks
        .iter()
        .flat_map(|(_, block)| &block.statements)
        .find_map(|statement| {
            let Statement::Assign {
                place: Place::Local(destination),
                rvalue:
                    Rvalue::Binary {
                        op: MirBinaryOp::Lt,
                        lhs,
                        rhs,
                        ..
                    },
            } = statement
            else {
                return None;
            };
            (operand_local(lhs) == Some(induction) || operand_local(rhs) == Some(induction))
                .then_some(*destination)
        })
        .unwrap_or_else(|| panic!("missing outer comparison result"));
    let pointer = function.locals.push(LocalDecl {
        name: Some("escaped_loop_control".to_string()),
        ty: MirType::Pointer {
            pointee: ScalarType::I32,
        },
        object: None,
        kind: starlight_compiler::mir::LocalKind::Temp,
    });
    let observed = function.locals.push(LocalDecl {
        name: Some("observed_loop_control".to_string()),
        ty: MirType::I32,
        object: None,
        kind: starlight_compiler::mir::LocalKind::Temp,
    });
    let entry = function.entry;
    function
        .blocks
        .get_mut(entry)
        .unwrap_or_else(|| panic!("missing kernel entry"))
        .statements
        .insert(
            0,
            Statement::Assign {
                place: Place::Local(pointer),
                rvalue: Rvalue::AddressOf(Place::Local(control_output)),
            },
        );
    let (return_block, _) = function
        .blocks
        .iter()
        .find(|(_, block)| matches!(block.terminator, Terminator::Return(Some(_))))
        .unwrap_or_else(|| panic!("missing kernel return block"));
    let return_block = function
        .blocks
        .get_mut(return_block)
        .unwrap_or_else(|| panic!("missing kernel return block"));
    return_block.statements.push(Statement::Assign {
        place: Place::Local(observed),
        rvalue: Rvalue::Use(Operand::Copy(Box::new(Place::Deref(pointer)))),
    });
    return_block.terminator = Terminator::Return(Some(copy_local(observed)));

    if let Err(err) = verify_mir_program(&program) {
        panic!("crafted address-exposed output MIR failed verification: {err}");
    }
    let before = program_shape(&program);
    let ctx = run_branch_jam(&mut program);

    assert_eq!(
        ctx.stats.counter("loop-branch-reduction-jam", "rewrites"),
        0
    );
    assert_eq!(
        ctx.stats
            .counter("loop-branch-reduction-jam", "rejected_address_taken"),
        1
    );
    assert_eq!(program_shape(&program), before);
}

#[test]
fn branch_jam_rejects_pointer_local_matrix_root() {
    let source = constant_bound_source(LOCAL_ARRAY_BRANCH_REDUCTION, 32);
    let mut program = prepare_program(&source);

    // First prove that the otherwise identical real local-array shape is a
    // positive candidate; the negative half below changes only root identity.
    let mut positive = program.clone();
    let positive_ctx = run_branch_jam(&mut positive);
    assert_eq!(
        positive_ctx
            .stats
            .counter("loop-branch-reduction-jam", "rewrites"),
        1,
        "{:#?}",
        positive_ctx.stats
    );

    let shape = branch_reduction_shape(function_named(&program, "kernel"))
        .unwrap_or_else(|| panic!("missing strict local-array reduction diamond"));
    let root = {
        let function = function_named(&program, "kernel");
        let predicate = function
            .blocks
            .get(shape.predicate_block)
            .unwrap_or_else(|| panic!("missing predicate block"));
        let Statement::Assign {
            rvalue: Rvalue::Binary { lhs, rhs, .. },
            ..
        } = &predicate.statements[0]
        else {
            panic!("predicate product is not binary");
        };
        operand_matrix_root_local(lhs)
            .or_else(|| operand_matrix_root_local(rhs))
            .unwrap_or_else(|| panic!("predicate has no local matrix root"))
    };
    let function = function_named_mut(&mut program, "kernel");
    let root_decl = function
        .locals
        .get_mut(root)
        .unwrap_or_else(|| panic!("missing local matrix declaration"));
    root_decl.object = None;
    root_decl.ty = MirType::Pointer {
        pointee: ScalarType::I32,
    };

    // MIR verification intentionally permits a generic indexed local. The
    // branch-jam matcher must still reject it: a non-object local could carry
    // an aliased pointer value, so LocalId inequality is not a no-alias proof.
    if let Err(err) = verify_mir_program(&program) {
        panic!("crafted non-object-root MIR failed verification: {err}");
    }
    let before = program_shape(&program);
    let ctx = run_branch_jam(&mut program);

    assert_eq!(
        ctx.stats.counter("loop-branch-reduction-jam", "rewrites"),
        0
    );
    let rejected_root_shape = ctx
        .stats
        .counter("loop-branch-reduction-jam", "rejected_predicate_shape")
        + ctx
            .stats
            .counter("loop-branch-reduction-jam", "rejected_body_shape")
        + ctx
            .stats
            .counter("loop-branch-reduction-jam", "rejected_dependence");
    assert!(rejected_root_shape >= 1, "{:#?}", ctx.stats);
    assert_eq!(program_shape(&program), before);
}

#[test]
fn branch_jam_rejects_exhausted_integer_pressure_reserve() {
    let source = constant_bound_source(HIGH_PRESSURE_BRANCH_REDUCTION, 32);
    let mut program = prepare_program(&source);
    let before = program_shape(&program);
    let ctx = run_branch_jam(&mut program);

    assert_eq!(
        ctx.stats.counter("loop-branch-reduction-jam", "rewrites"),
        0
    );
    assert_eq!(
        ctx.stats
            .counter("loop-branch-reduction-jam", "rejected_pressure"),
        1
    );
    assert_eq!(program_shape(&program), before);
}
