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
    destination: LocalId,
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
        Operand::Const(ConstValue::F32(_)) | Operand::Copy(_) | Operand::Move(_) => None,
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

fn assert_scalar_tail_is_reachable(function: &MirFunction) {
    let Some((paired_latch_id, paired_latch, induction)) =
        function.blocks.iter().find_map(|(id, block)| {
            (indexed_write_count(block) == 2)
                .then(|| {
                    add_defs(block)
                        .into_iter()
                        .find(|add| add.amount == 2)
                        .map(|add| (id, block, add.base))
                })
                .flatten()
        })
    else {
        panic!("missing paired outer latch");
    };

    let Some((outer_header, scalar_latch_id)) = function.blocks.iter().find_map(|(id, block)| {
        if id == paired_latch_id || indexed_write_count(block) != 1 {
            return None;
        }
        let has_step_one = add_defs(block)
            .into_iter()
            .any(|add| add.base == induction && add.amount == 1);
        match (&block.terminator, has_step_one) {
            (Terminator::Goto(header), true) => Some((*header, id)),
            _ => None,
        }
    }) else {
        panic!("missing preserved scalar cleanup latch");
    };
    assert_ne!(paired_latch_id, scalar_latch_id);
    assert!(
        matches!(paired_latch.terminator, Terminator::Goto(target) if target == outer_header),
        "paired step-two latch must return through the original overflow-safe outer guard"
    );

    let Some(header) = function.blocks.get(outer_header) else {
        panic!("missing original outer header");
    };
    let Terminator::SwitchBool {
        true_target: pair_guard,
        ..
    } = header.terminator
    else {
        panic!("original outer header must remain a conditional j < bound guard");
    };
    let Some(pair_guard_block) = function.blocks.get(pair_guard) else {
        panic!("missing adjacent-lane guard");
    };
    let Some(scalar_body) = function.blocks.iter().find_map(|(id, block)| {
        let [inner_induction_init, accumulator_init] = block.statements.as_slice() else {
            return None;
        };
        let assigns_zero = [inner_induction_init, accumulator_init]
            .into_iter()
            .all(|statement| {
                matches!(
                    statement,
                    Statement::Assign {
                        place: Place::Local(_),
                        rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(0))),
                    }
                )
            });
        (assigns_zero && matches!(block.terminator, Terminator::Goto(_))).then_some(id)
    }) else {
        panic!("missing original scalar inner-loop preheader");
    };
    let Some(next_lane) = add_defs(pair_guard_block)
        .into_iter()
        .find(|add| add.base == induction && add.amount == 1)
    else {
        panic!("missing j + 1 in adjacent-lane guard");
    };
    let comparison_uses_next = pair_guard_block.statements.iter().any(|statement| {
        matches!(
            statement,
            Statement::Assign {
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Lt,
                    lhs,
                    ty: ScalarType::I32,
                    ..
                },
                ..
            } if operand_local(lhs) == Some(next_lane.destination)
        )
    });
    let pair_dispatches_to_scalar = comparison_uses_next
        && matches!(
            pair_guard_block.terminator,
            Terminator::SwitchBool {
                false_target,
                true_target,
                ..
            } if false_target == scalar_body && true_target != scalar_body
        );
    assert!(
        pair_dispatches_to_scalar,
        "failed j + 1 < bound guard must enter the original scalar body"
    );

    // The original `j < bound` guard executes before `j + 1`; this both proves
    // that the latter cannot overflow and preserves a scalar body for an odd
    // final lane. These boundary counts show the two schedules partition work.
    for trip_count in 0..=3 {
        let mut j = 0;
        let mut visited = 0;
        while j + 1 < trip_count {
            j += 2;
            visited += 2;
        }
        while j < trip_count {
            j += 1;
            visited += 1;
        }
        assert_eq!(visited, trip_count);
    }
}

#[test]
fn branch_jam_pairs_exact_crossed_reduction_and_preserves_conditional_loads() {
    let mut program = prepare_program(EXACT_BRANCH_REDUCTION);
    let before_blocks = function_named(&program, "kernel").blocks.len();
    let ctx = run_branch_jam(&mut program);

    assert_eq!(
        ctx.stats.counter("loop-branch-reduction-jam", "rewrites"),
        1,
        "{:#?}",
        ctx.stats
    );
    if let Err(err) = verify_mir_program(&program) {
        panic!("rewritten MIR failed verification: {err}");
    }
    let function = function_named(&program, "kernel");
    assert_eq!(function.blocks.len(), before_blocks + 11);
    let added = function
        .blocks
        .iter()
        .skip(before_blocks)
        .map(|(id, block)| (id, block))
        .collect::<Vec<_>>();

    // PERF invariant: p0=true loads the shared reduction operand once and p1
    // reuses it; p0=false/p1=true has its own load, while both false jumps to
    // the inner latch without speculating that load.
    assert_eq!(added[4].1.statements.len(), 4);
    assert_eq!(added[7].1.statements.len(), 3);
    assert_eq!(added[8].1.statements.len(), 4);
    assert_eq!(added[4].1.statements[0], added[8].1.statements[0]);
    assert!(matches!(
        added[5].1.terminator,
        Terminator::SwitchBool {
            false_target,
            true_target,
            ..
        } if false_target == added[9].0 && true_target == added[7].0
    ));
    assert!(matches!(
        added[6].1.terminator,
        Terminator::SwitchBool {
            false_target,
            true_target,
            ..
        } if false_target == added[9].0 && true_target == added[8].0
    ));
    assert_scalar_tail_is_reachable(function);
}

#[test]
fn branch_jam_retains_shared_row_cursor_after_pruning_shadowed_parents() {
    let mut program = prepare_program(EXACT_BRANCH_REDUCTION);
    let before_blocks = function_named(&program, "kernel").blocks.len();
    let jam_ctx = run_branch_jam(&mut program);
    assert_eq!(
        jam_ctx
            .stats
            .counter("loop-branch-reduction-jam", "rewrites"),
        1
    );
    let paired_blocks = function_named(&program, "kernel")
        .blocks
        .iter()
        .skip(before_blocks)
        .map(|(block_id, _)| block_id)
        .collect::<Vec<_>>();

    let reduce_ctx = run_loop_reduce(&mut program);
    // Two adjacent A[k][j] / B[k][j] lanes share cursor anchors. Their
    // recursively discovered A[k] / B[k] parents are never referenced once
    // the full nested places rewrite, so they must not consume the four-cursor
    // reserve needed by the independent A[row][k] stream.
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
        1,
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
    let mut paired_cursor_uses = BTreeSet::new();
    for block_id in paired_blocks {
        let block = function
            .blocks
            .get(block_id)
            .unwrap_or_else(|| panic!("missing paired block {block_id:?}"));
        for statement in &block.statements {
            visit_statement_use_locals(statement, &mut |local| {
                if cursor_locals.contains(&local) {
                    paired_cursor_uses.insert(local);
                }
            });
        }
    }
    assert_eq!(
        paired_cursor_uses.len(),
        4,
        "paired k-loop should carry two row-stride and two stride-one cursors"
    );
}

#[test]
fn branch_jam_rejects_output_that_can_alias_an_input() {
    let source = EXACT_BRANCH_REDUCTION.replace("Z[row][j] = sum;", "X[row][j] = sum;");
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
fn branch_jam_rejects_non_exact_predicate() {
    let source = EXACT_BRANCH_REDUCTION.replace("% 2 == 0", "% 3 == 0");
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
    let source = EXACT_BRANCH_REDUCTION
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
    let mut program = prepare_program(EXACT_BRANCH_REDUCTION);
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
    let mut program = prepare_program(EXACT_BRANCH_REDUCTION);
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

    // Reusing `sum` for k+1 is legal MIR, but the paired loop carries only the
    // lane-zero write. A fresh lane-one accumulator would retain a different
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
    let mut program = prepare_program(EXACT_BRANCH_REDUCTION);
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
fn branch_jam_rejects_pointer_local_matrix_root() {
    let mut program = prepare_program(LOCAL_ARRAY_BRANCH_REDUCTION);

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
    let mut program = prepare_program(HIGH_PRESSURE_BRANCH_REDUCTION);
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
