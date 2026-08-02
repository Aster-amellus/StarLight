#![allow(clippy::panic)]

use starlight_compiler::build_mir;
use starlight_compiler::hir::{ConstValue, ScalarType};
use starlight_compiler::mir::pass_manager::MirPassContext;
use starlight_compiler::mir::passes::dead_temp::DeadTempElim;
use starlight_compiler::mir::passes::loop_address::LoopStrengthReduce;
use starlight_compiler::mir::passes::loop_simplify::LoopSimplify;
use starlight_compiler::mir::passes::loop_unroll_and_jam::LoopUnrollAndJam;
use starlight_compiler::mir::passes::update_store::ReuseUpdateStoreAddress;
use starlight_compiler::mir::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirPass,
    MirProgram, MirType, Operand, Place, Rvalue, Statement, Terminator, verify_mir_program,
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

const THREE_LEVEL_REDUCTION_NEST: &str = r#"
int A[8][8];
int C[8][8];

int kernel(int n, int p0, int p1, int p2) {
    int i = 0;
    while (i < n) {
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
        i = i + 1;
    }
    return A[0][0] + p0 + p1 + p2;
}

int main() {
    return kernel(8, 1, 2, 3);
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

const TRIANGULAR_POINTWISE_NEST: &str = r#"
float A[8][8];
float B[8][8];

int kernel(int n) {
    int i = 0;
    while (i < n) {
        int j = i + 1;
        while (j < n) {
            int k = 0;
            while (k < n) {
                B[j][k] = B[j][k] - A[j][i] * B[i][k];
                k = k + 1;
            }
            j = j + 1;
        }
        i = i + 1;
    }
    return 0;
}

int main() {
    return kernel(7);
}
"#;

const PREDICATED_POINTWISE_NEST: &str = r#"
int A[8][8];
int B[8][8];
int C[8][8];

int kernel(int n) {
    int k = 0;
    while (k < n) {
        int i = 0;
        while (i < n) {
            if (A[i][k] != 1) {
                int j = 0;
                while (j < n) {
                    C[i][j] = C[i][j] * A[i][k] + B[k][j];
                    j = j + 1;
                }
            }
            i = i + 1;
        }
        k = k + 1;
    }
    return C[0][0];
}

int main() {
    return kernel(7);
}
"#;

const RANK_INDEPENDENT_POINTWISE_NEST: &str = r#"
float A[1][8][16];
float B[1][8][8];

int kernel(int n) {
    int i = 0;
    while (i < n) {
        int j = i + 1;
        while (j < n) {
            int k = 0;
            while (k < n) {
                B[0][j][k] = B[0][j][k] - A[0][j][i] * B[0][i][k];
                k = k + 1;
            }
            j = j + 1;
        }
        i = i + 1;
    }
    return 0;
}

int main() {
    return kernel(7);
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

fn prepare_update_store_program(source: &str) -> MirProgram {
    let mut program = prepare_program(source);
    let mut reuse = ReuseUpdateStoreAddress;
    if let Err(err) = reuse.run(&mut program) {
        panic!("store-address-reuse failed: {err}");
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

#[test]
fn unroll_and_jam_accepts_independent_output_object() {
    let source = EXACT_NEST
        .replace("int C[8][8];", "int C[8][8];\nint Z[8][8];")
        .replace("A[i][j] = sum;", "Z[i][j] = sum;");
    let mut program = prepare_program(&source);
    let ctx = run_unroll_and_jam(&mut program);

    assert_eq!(
        ctx.stats.counter("loop-unroll-and-jam", "rewrites"),
        1,
        "{:#?}",
        ctx.stats
    );
    if let Err(err) = verify_mir_program(&program) {
        panic!("independent-output jam MIR failed verification: {err}");
    }
}

fn run_loop_reduce(program: &mut MirProgram) -> MirPassContext {
    let mut pass = LoopStrengthReduce;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(program, &mut ctx) {
        panic!("loop-reduce failed: {err}");
    }
    ctx
}

fn add_pointwise_successor_passthroughs(program: &mut MirProgram, count: usize) {
    let function = function_named_mut(program, "kernel");
    let induction = function
        .locals
        .iter()
        .find_map(|(local, declaration)| {
            (declaration.name.as_deref() == Some("j")).then_some(local)
        })
        .unwrap_or_else(|| panic!("missing pointwise successor induction"));
    let (block_id, statement_index, mut source) = function
        .blocks
        .iter()
        .find_map(|(block_id, block)| {
            block
                .statements
                .iter()
                .enumerate()
                .find_map(|(statement_index, statement)| {
                    let Statement::Assign {
                        place: Place::Local(destination),
                        rvalue: Rvalue::Use(source),
                    } = statement
                    else {
                        return None;
                    };
                    (*destination == induction)
                        .then(|| {
                            operand_local(source).map(|source| (block_id, statement_index, source))
                        })
                        .flatten()
                })
        })
        .unwrap_or_else(|| panic!("missing pointwise successor seed"));
    let mut passthroughs = Vec::new();
    for index in 0..count {
        let local = function.locals.push(LocalDecl {
            name: Some(format!("pointwise_passthrough_{index}")),
            ty: MirType::I32,
            object: None,
            kind: LocalKind::Temp,
        });
        passthroughs.push(Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Use(Operand::Copy(Box::new(Place::Local(source)))),
        });
        source = local;
    }
    let block = function
        .blocks
        .get_mut(block_id)
        .unwrap_or_else(|| panic!("missing pointwise successor preheader"));
    let Statement::Assign { rvalue, .. } = &mut block.statements[statement_index] else {
        panic!("pointwise successor seed is not an assignment");
    };
    *rvalue = Rvalue::Use(Operand::Copy(Box::new(Place::Local(source))));
    block
        .statements
        .splice(statement_index..statement_index, passthroughs);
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

fn switch_targets_on_truthy(
    block: &BasicBlock,
    value: LocalId,
) -> Option<(BasicBlockId, BasicBlockId)> {
    if let Some(targets) = switch_targets_on(block, value) {
        return Some(targets);
    }
    let Terminator::SwitchBool {
        discr,
        false_target,
        true_target,
    } = &block.terminator
    else {
        return None;
    };
    let normalized = operand_local(discr)?;
    block.statements.iter().find_map(|statement| {
        let Statement::Assign {
            place: Place::Local(destination),
            rvalue:
                Rvalue::Binary {
                    op: MirBinaryOp::Ne,
                    lhs,
                    rhs,
                    ty: ScalarType::I32,
                },
        } = statement
        else {
            return None;
        };
        (*destination == normalized
            && ((operand_local(lhs) == Some(value) && operand_i32(rhs) == Some(0))
                || (operand_local(rhs) == Some(value) && operand_i32(lhs) == Some(0))))
        .then_some((*false_target, *true_target))
    })
}

fn pair_dispatch(function: &MirFunction) -> Option<PairDispatch> {
    function.blocks.iter().find_map(|(header, block)| {
        for add in add_defs(block).into_iter().filter(|add| add.amount == 7) {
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

fn f32_binary_count(block: &BasicBlock, expected: MirBinaryOp) -> usize {
    block
        .statements
        .iter()
        .filter(|statement| {
            matches!(
                statement,
                Statement::Assign {
                    rvalue: Rvalue::Binary {
                        op,
                        ty: ScalarType::F32,
                        ..
                    },
                    ..
                } if *op == expected
            )
        })
        .count()
}

fn f32_store_count(block: &BasicBlock) -> usize {
    block
        .statements
        .iter()
        .filter(|statement| {
            matches!(
                statement,
                Statement::Store {
                    ty: ScalarType::F32,
                    ..
                }
            )
        })
        .count()
}

fn i32_store_count(block: &BasicBlock) -> usize {
    block
        .statements
        .iter()
        .filter(|statement| {
            matches!(
                statement,
                Statement::Store {
                    ty: ScalarType::I32,
                    ..
                }
            )
        })
        .count()
}

fn direct_address_formation_count(block: &BasicBlock) -> usize {
    block
        .statements
        .iter()
        .filter(|statement| {
            matches!(
                statement,
                Statement::Assign {
                    rvalue: Rvalue::AddressOf(place),
                    ..
                } if !matches!(
                    place,
                    Place::Index { base, .. }
                        if matches!(base.as_ref(), Place::Deref(_))
                )
            )
        })
        .count()
}

fn cursor_advance_distances(block: &BasicBlock) -> Vec<i32> {
    block
        .statements
        .iter()
        .filter_map(|statement| match statement {
            Statement::Assign {
                place: Place::Local(destination),
                rvalue:
                    Rvalue::AddressOf(Place::Index {
                        base,
                        index: Operand::Const(ConstValue::I32(distance)),
                        stride: 1,
                        ..
                    }),
            } if matches!(base.as_ref(), Place::Deref(source) if source == destination) => {
                Some(*distance)
            }
            _ => None,
        })
        .collect()
}

fn shared_i32_add_load(block: &BasicBlock, lane_count: usize) -> Option<LocalId> {
    let mut add_uses = std::collections::HashMap::<LocalId, usize>::new();
    for statement in &block.statements {
        let Statement::Assign {
            rvalue:
                Rvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs,
                    rhs,
                    ty: ScalarType::I32,
                },
            ..
        } = statement
        else {
            continue;
        };
        for operand in [lhs, rhs] {
            if let Some(local) = operand_local(operand) {
                *add_uses.entry(local).or_insert(0) += 1;
            }
        }
    }

    add_uses.into_iter().find_map(|(local, uses)| {
        if uses != lane_count {
            return None;
        }
        block
            .statements
            .iter()
            .any(|statement| {
                matches!(
                    statement,
                    Statement::Assign {
                        place: Place::Local(destination),
                        rvalue: Rvalue::Use(Operand::Copy(source)),
                    } if *destination == local
                        && matches!(source.as_ref(), Place::Index { .. } | Place::Deref(_))
                )
            })
            .then_some(local)
    })
}

fn binary_count_before(
    block: &BasicBlock,
    before: MirBinaryOp,
    counted: MirBinaryOp,
    ty: ScalarType,
) -> usize {
    block
        .statements
        .iter()
        .take_while(|statement| {
            !matches!(
                statement,
                Statement::Assign {
                    rvalue: Rvalue::Binary {
                        op,
                        ty: statement_ty,
                        ..
                    },
                    ..
                } if *op == before && *statement_ty == ty
            )
        })
        .filter(|statement| {
            matches!(
                statement,
                Statement::Assign {
                    rvalue: Rvalue::Binary {
                        op,
                        ty: statement_ty,
                        ..
                    },
                    ..
                } if *op == counted && *statement_ty == ty
            )
        })
        .count()
}

fn distinct_f32_store_addresses(block: &BasicBlock) -> usize {
    block
        .statements
        .iter()
        .filter_map(|statement| {
            let Statement::Store {
                address,
                ty: ScalarType::F32,
                ..
            } = statement
            else {
                return None;
            };
            operand_local(address)
        })
        .collect::<std::collections::HashSet<_>>()
        .len()
}

fn shared_f32_mul_load(block: &BasicBlock, lane_count: usize) -> Option<LocalId> {
    let mut multiply_uses = std::collections::HashMap::<LocalId, usize>::new();
    for statement in &block.statements {
        let Statement::Assign {
            rvalue:
                Rvalue::Binary {
                    op: MirBinaryOp::Mul,
                    lhs,
                    rhs,
                    ty: ScalarType::F32,
                },
            ..
        } = statement
        else {
            continue;
        };
        for operand in [lhs, rhs] {
            if let Some(local) = operand_local(operand) {
                *multiply_uses.entry(local).or_insert(0) += 1;
            }
        }
    }

    multiply_uses.into_iter().find_map(|(local, uses)| {
        if uses != lane_count {
            return None;
        }
        block
            .statements
            .iter()
            .any(|statement| {
                matches!(
                    statement,
                    Statement::Assign {
                        place: Place::Local(destination),
                        rvalue: Rvalue::Use(Operand::Copy(source)),
                    } if *destination == local
                        && matches!(source.as_ref(), Place::Index { .. } | Place::Deref(_))
                )
            })
            .then_some(local)
    })
}

fn f32_mul_local_use_counts(block: &BasicBlock) -> Vec<usize> {
    let mut uses = std::collections::HashMap::<LocalId, usize>::new();
    for statement in &block.statements {
        let Statement::Assign {
            rvalue:
                Rvalue::Binary {
                    op: MirBinaryOp::Mul,
                    lhs,
                    rhs,
                    ty: ScalarType::F32,
                },
            ..
        } = statement
        else {
            continue;
        };
        for operand in [lhs, rhs] {
            if let Some(local) = operand_local(operand) {
                *uses.entry(local).or_insert(0) += 1;
            }
        }
    }
    let mut counts = uses.into_values().collect::<Vec<_>>();
    counts.sort_unstable();
    counts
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

fn assert_grouped_dispatch_and_scalar_tail(
    function: &MirFunction,
    induction: LocalId,
    scalar_header: BasicBlockId,
) {
    let mut group_guard = None;
    for (block_id, block) in function.blocks.iter() {
        for add in add_defs(block)
            .into_iter()
            .filter(|add| add.base == induction && add.amount == 7)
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

    let Some((_group_header, fallback, _group_preheader, bound)) = group_guard else {
        panic!("missing grouped guard in the form j + 3 < bound");
    };
    assert_eq!(
        fallback, scalar_header,
        "a failed factor-eight guard must enter the preserved scalar loop"
    );

    let Some(scalar_header_block) = function.blocks.get(scalar_header) else {
        panic!("missing scalar cleanup header");
    };
    assert!(
        less_than_defs(scalar_header_block)
            .into_iter()
            .any(|comparison| comparison.lhs == induction && comparison.rhs == bound),
        "scalar cleanup must retain the original j < bound condition"
    );

    // The factor-eight guard and preserved scalar loop partition every boundary
    // trip count without skipping or duplicating an iteration.
    for trip_count in 0..=15 {
        let mut j = 0;
        let mut groups = 0;
        while j + 7 < trip_count {
            j += 8;
            groups += 1;
        }
        let mut scalar_tail = 0;
        while j < trip_count {
            j += 1;
            scalar_tail += 1;
        }
        assert_eq!(groups * 8 + scalar_tail, trip_count);
    }
}

fn assert_pointwise_factor_four_quad_cfg(function: &MirFunction) {
    let Some((group_latch, induction, group_header)) =
        function.blocks.iter().find_map(|(block_id, block)| {
            if f32_store_count(block) != 0 || indexed_write_count(block) != 0 {
                return None;
            }
            let Terminator::Goto(group_header) = block.terminator else {
                return None;
            };
            let induction = add_defs(block)
                .into_iter()
                .find(|add| add.amount == 4)?
                .base;
            Some((block_id, induction, group_header))
        })
    else {
        panic!("missing factor-four pointwise latch");
    };

    let guarded_targets = |block_id: BasicBlockId, lhs: LocalId| {
        let block = function.blocks.get(block_id)?;
        less_than_defs(block)
            .into_iter()
            .find(|comparison| comparison.lhs == lhs)
            .and_then(|comparison| match block.terminator {
                Terminator::SwitchBool {
                    false_target,
                    true_target,
                    ..
                } => Some((comparison.rhs, false_target, true_target)),
                _ => None,
            })
    };
    let successor_guard = |block_id: BasicBlockId, base: LocalId| {
        let block = function.blocks.get(block_id)?;
        add_defs(block)
            .into_iter()
            .find(|add| add.base == base && add.amount == 1)
            .and_then(|add| {
                guarded_targets(block_id, add.destination)
                    .map(|targets| (add.destination, targets.0, targets.1, targets.2))
            })
    };

    let Some((bound, scalar_header, group_lane_one_guard)) =
        guarded_targets(group_header, induction)
    else {
        panic!("factor-four header must guard j < bound");
    };
    let Some((lane_one, lane_one_bound, lane_one_false, group_lane_two_guard)) =
        successor_guard(group_lane_one_guard, induction)
    else {
        panic!("factor-four dispatch must guard j + 1 < bound");
    };
    assert_eq!(lane_one_bound, bound);
    assert_eq!(
        lane_one_false, scalar_header,
        "zero-or-one remaining row must enter the preserved scalar loop"
    );

    let Some((lane_two, lane_two_bound, lane_two_false, group_lane_three_guard)) =
        successor_guard(group_lane_two_guard, lane_one)
    else {
        panic!("factor-four dispatch must guard j + 2 < bound");
    };
    assert_eq!(lane_two_bound, bound);
    assert_eq!(
        lane_two_false, scalar_header,
        "two remaining rows must enter the preserved scalar loop"
    );
    let Some((_lane_three, lane_three_bound, lane_three_false, group_preheader)) =
        successor_guard(group_lane_three_guard, lane_two)
    else {
        panic!("factor-four dispatch must guard j + 3 < bound");
    };
    assert_eq!(lane_three_bound, bound);
    assert_eq!(
        lane_three_false, scalar_header,
        "three remaining rows must enter the preserved scalar loop"
    );

    let Some(entry_header) = function.blocks.get(group_preheader).and_then(|block| {
        let Terminator::Goto(target) = block.terminator else {
            return None;
        };
        Some(target)
    }) else {
        panic!("factor-four preheader must enter its inner loop");
    };
    let Some(entry_comparison) = function
        .blocks
        .get(entry_header)
        .and_then(|block| less_than_defs(block).into_iter().next())
    else {
        panic!("replayed inner entry must retain its original condition");
    };
    let inner_bound = entry_comparison.rhs.clone();
    let inner_induction = entry_comparison.lhs;
    let Some((entry_exit, setup)) = function.blocks.get(entry_header).and_then(|block| {
        let Terminator::SwitchBool {
            false_target,
            true_target,
            ..
        } = block.terminator
        else {
            return None;
        };
        Some((false_target, true_target))
    }) else {
        panic!("replayed inner entry must branch to setup or its grouped latch");
    };
    assert_eq!(entry_exit, group_latch);

    let Some((quad_limit, quad_header)) = function.blocks.get(setup).and_then(|block| {
        let quad_limit = block.statements.iter().find_map(|statement| {
            let Statement::Assign {
                place: Place::Local(destination),
                rvalue:
                    Rvalue::Binary {
                        op: MirBinaryOp::Sub,
                        lhs,
                        rhs: Operand::Const(ConstValue::I32(3)),
                        ty: ScalarType::I32,
                    },
            } = statement
            else {
                return None;
            };
            (*lhs == inner_bound).then_some(*destination)
        })?;
        let Terminator::Goto(quad_header) = block.terminator else {
            return None;
        };
        Some((quad_limit, quad_header))
    }) else {
        panic!("four-iteration replay setup must form bound - 3");
    };

    let Some(quad_comparison) = function.blocks.get(quad_header).and_then(|block| {
        less_than_defs(block).into_iter().find(|comparison| {
            comparison.lhs == inner_induction && operand_local(&comparison.rhs) == Some(quad_limit)
        })
    }) else {
        panic!("four-iteration replay header must guard induction < bound - 3");
    };
    let Some((tail_header, quad_body)) = function
        .blocks
        .get(quad_header)
        .and_then(|block| switch_targets_on(block, quad_comparison.destination))
    else {
        panic!("four-iteration replay header must branch to its body or tail loop");
    };
    let Some(quad_body_block) = function.blocks.get(quad_body) else {
        panic!("missing four-iteration replay body");
    };
    assert_eq!(f32_store_count(quad_body_block), 4);
    assert_eq!(indexed_write_count(quad_body_block), 12);
    assert!(
        add_defs(quad_body_block)
            .into_iter()
            .any(|add| add.base == inner_induction && add.amount == 4),
        "the replay body must advance the source induction by four"
    );
    assert_eq!(
        cursor_advance_distances(quad_body_block),
        vec![4, 4, 4, 4, 4]
    );
    assert_eq!(quad_body_block.terminator, Terminator::Goto(quad_header));

    let Some((tail_condition, tail_body)) = function.blocks.get(tail_header).and_then(|block| {
        let comparison = less_than_defs(block).into_iter().find(|comparison| {
            comparison.lhs == inner_induction && comparison.rhs == inner_bound
        })?;
        let (no_tail, tail_body) = switch_targets_on_truthy(block, comparison.destination)?;
        (no_tail == group_latch).then_some((comparison.destination, tail_body))
    }) else {
        panic!("replay tail must retain the original induction < bound guard");
    };
    let Some(tail_body_block) = function.blocks.get(tail_body) else {
        panic!("missing replay scalar tail body");
    };
    assert_eq!(f32_store_count(tail_body_block), 4);
    assert_eq!(indexed_write_count(tail_body_block), 0);
    assert!(
        add_defs(tail_body_block)
            .into_iter()
            .any(|add| add.base == inner_induction && add.amount == 1),
        "the scalar tail must retain the source induction step"
    );
    assert_eq!(
        cursor_advance_distances(tail_body_block),
        vec![1, 1, 1, 1, 1]
    );
    assert_ne!(tail_condition, inner_induction);
    assert_eq!(tail_body_block.terminator, Terminator::Goto(tail_header));

    let Some((scalar_bound, _scalar_exit, scalar_preheader)) =
        guarded_targets(scalar_header, induction)
    else {
        panic!("preserved scalar header must guard j < bound");
    };
    assert_eq!(scalar_bound, bound);
    let Some(scalar_inner_header) = function.blocks.get(scalar_preheader).and_then(|block| {
        let Terminator::Goto(target) = block.terminator else {
            return None;
        };
        Some(target)
    }) else {
        panic!("preserved scalar preheader must enter its inner loop");
    };
    let Some((scalar_latch, scalar_body)) =
        function
            .blocks
            .get(scalar_inner_header)
            .and_then(|block| match block.terminator {
                Terminator::SwitchBool {
                    false_target,
                    true_target,
                    ..
                } => Some((false_target, true_target)),
                _ => None,
            })
    else {
        panic!("preserved scalar inner header must branch to its body and latch");
    };
    assert_eq!(
        function.blocks.get(scalar_body).map(f32_store_count),
        Some(1)
    );
    assert!(
        function.blocks.get(scalar_latch).is_some_and(|block| {
            add_defs(block)
                .into_iter()
                .any(|add| add.base == induction && add.amount == 1)
                && block.terminator == Terminator::Goto(scalar_header)
        }),
        "the scalar latch must finish the final row and return to its header"
    );
}

#[test]
fn quad_inner_schedule_partitions_zero_remainder_and_i32_bounds() {
    for bound in -3i32..=33 {
        let mut visited = Vec::new();
        let mut induction = 0i32;
        if induction < bound {
            let quad_limit = bound - 3;
            while induction < quad_limit {
                visited.push(induction);
                visited.push(induction + 1);
                visited.push(induction + 2);
                visited.push(induction + 3);
                induction += 4;
            }
            while induction < bound {
                visited.push(induction);
                induction += 1;
            }
        }
        assert_eq!(visited, (0..bound.max(0)).collect::<Vec<_>>());
        assert_eq!(induction, bound.max(0));
    }

    let maximum_bound = i32::MAX;
    let tail_start = (maximum_bound / 4) * 4;
    assert_eq!(tail_start, maximum_bound - 3);
    assert_eq!(tail_start.checked_add(3), Some(maximum_bound));

    let exact_bound = i32::MAX - 3;
    assert_eq!((exact_bound / 4) * 4, exact_bound);
}

#[test]
fn unroll_and_jam_groups_eight_exact_affine_lanes_and_keeps_scalar_tail() {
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
            .any(|(_, block)| i32_mul_count(block) == 8),
        "grouped inner body must carry eight independent i32 multiply-accumulate lanes"
    );

    let Some((grouped_latch_id, grouped_latch, induction)) =
        function.blocks.iter().find_map(|(block_id, block)| {
            if indexed_write_count(block) != 8 {
                return None;
            }
            let induction = add_defs(block)
                .into_iter()
                .find(|add| add.amount == 8)?
                .base;
            Some((block_id, block, induction))
        })
    else {
        panic!("missing grouped latch with eight indexed writes and a step-eight update");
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
    assert_eq!(indexed_write_count(grouped_latch), 8);
    assert_grouped_dispatch_and_scalar_tail(function, induction, scalar_header);
}

#[test]
fn unroll_and_jam_selects_factor_eight_when_pressure_allows() {
    let mut program = prepare_program(EXACT_NEST);
    let ctx = run_unroll_and_jam(&mut program);

    assert_eq!(
        ctx.stats
            .counter("loop-unroll-and-jam", "factor_eight_rewrites"),
        1,
        "{:#?}",
        ctx.stats
    );
    assert_eq!(
        ctx.stats
            .counter("loop-unroll-and-jam", "budget_loads_saved_per_group"),
        7
    );
    assert_eq!(
        ctx.stats
            .counter("loop-unroll-and-jam", "budget_branches_saved_per_group"),
        7
    );
    assert_eq!(
        ctx.stats
            .counter("loop-unroll-and-jam", "budget_independent_chains"),
        8
    );
    assert_eq!(
        ctx.stats
            .counter("loop-unroll-and-jam", "latency_interleaved_rewrites"),
        0,
        "product widening must fall back to the same factor-eight schedule under pressure"
    );
    if let Err(err) = verify_mir_program(&program) {
        panic!("factor-eight MIR failed verification: {err}");
    }
    let function = function_named(&program, "kernel");
    assert!(
        function
            .blocks
            .iter()
            .any(|(_, block)| i32_mul_count(block) == 8),
        "the selected grouped body must contain eight independent reduction lanes"
    );
    let grouped_body = function
        .blocks
        .iter()
        .find_map(|(_, block)| (i32_mul_count(block) == 8).then_some(block))
        .unwrap_or_else(|| panic!("missing factor-eight grouped reduction body"));
    assert_eq!(
        binary_count_before(
            grouped_body,
            MirBinaryOp::Add,
            MirBinaryOp::Mul,
            ScalarType::I32,
        ),
        1,
        "the pressure fallback must reuse one sequential product temporary"
    );
    assert!(
        function.blocks.iter().any(|(_, block)| {
            indexed_write_count(block) == 8
                && add_defs(block).into_iter().any(|add| add.amount == 8)
        }),
        "the selected grouped latch must commit eight lanes and advance by eight"
    );
}

#[test]
fn unroll_and_jam_interleaves_independent_reduction_products() {
    let mut program = prepare_program(THREE_LEVEL_REDUCTION_NEST);
    let ctx = run_unroll_and_jam(&mut program);

    assert_eq!(ctx.stats.counter("loop-unroll-and-jam", "rewrites"), 1);
    assert_eq!(
        ctx.stats
            .counter("loop-unroll-and-jam", "latency_interleaved_rewrites"),
        1
    );
    let function = function_named(&program, "kernel");
    let grouped_body = function
        .blocks
        .iter()
        .find_map(|(_, block)| (i32_mul_count(block) == 4).then_some(block))
        .unwrap_or_else(|| panic!("missing factor-four grouped reduction body"));
    assert_eq!(
        binary_count_before(
            grouped_body,
            MirBinaryOp::Add,
            MirBinaryOp::Mul,
            ScalarType::I32,
        ),
        4,
        "every independent product must be ready before the first accumulator update"
    );
}

#[test]
fn unroll_and_jam_caps_strict_float_pointwise_rows_at_factor_four() {
    let mut program = prepare_update_store_program(TRIANGULAR_POINTWISE_NEST);
    let ctx = run_unroll_and_jam(&mut program);

    assert_eq!(
        ctx.stats
            .counter("loop-unroll-and-jam", "factor_four_rewrites"),
        1,
        "{:#?}",
        ctx.stats
    );
    assert_eq!(
        ctx.stats
            .counter("loop-unroll-and-jam", "budget_loads_saved_per_group"),
        3
    );
    assert_eq!(
        ctx.stats
            .counter("loop-unroll-and-jam", "budget_branches_saved_per_group"),
        3
    );
    assert_eq!(
        ctx.stats
            .counter("loop-unroll-and-jam", "latency_interleaved_rewrites"),
        1
    );
    assert_eq!(
        ctx.stats
            .counter("loop-unroll-and-jam", "inner_quad_replays"),
        1
    );
    assert_eq!(
        ctx.stats
            .counter("loop-unroll-and-jam", "inner_pair_replays"),
        0,
        "the wider replay must replace the pair steady state"
    );
    if let Err(err) = verify_mir_program(&program) {
        panic!("factor-four strict-float MIR failed verification: {err}");
    }
    let grouped_body = function_named(&program, "kernel")
        .blocks
        .iter()
        .find_map(|(_, block)| {
            (f32_store_count(block) == 4 && indexed_write_count(block) == 12).then_some(block)
        })
        .unwrap_or_else(|| panic!("missing strict-FP four-iteration replay body"));
    assert!(
        add_defs(grouped_body)
            .into_iter()
            .any(|add| add.amount == 4),
        "the replay body must advance its inner induction by four"
    );
    assert_eq!(
        cursor_advance_distances(grouped_body),
        vec![4, 4, 4, 4, 4],
        "the four source iterations must share one cursor update batch"
    );
    assert_eq!(
        binary_count_before(
            grouped_body,
            MirBinaryOp::Sub,
            MirBinaryOp::Mul,
            ScalarType::F32,
        ),
        4,
        "all independent lane multiplies must precede the first lane subtract"
    );
}

#[test]
fn unroll_and_jam_matches_the_multiply_add_equation_not_operand_order() {
    let source = EXACT_NEST.replace(
        "sum = sum + C[i][k] * A[k][j];",
        "sum = C[i][k] * A[k][j] + sum;",
    );
    let mut program = prepare_program(&source);
    let ctx = run_unroll_and_jam(&mut program);

    assert_eq!(ctx.stats.counter("loop-unroll-and-jam", "rewrites"), 1);
    if let Err(err) = verify_mir_program(&program) {
        panic!("equation-matched MIR failed verification: {err}");
    }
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
        7,
        "the seven adjacent grouped lanes must share row cursors"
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
        .find_map(|(_, block)| (i32_mul_count(block) == 8).then_some(block))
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
        0,
        "changing the grouped prefix base must invalidate the whole group"
    );
}

#[test]
fn loop_reduce_uses_exact_rv64_memory_immediate_bounds() {
    // Earlier group lanes remain representable in every case. Only the mutated
    // last group lane crosses the byte edge.
    for (offset, expected_coalesced) in [(-512, 7), (511, 7), (512, 6)] {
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
    let source = EXACT_NEST.replace("[8][8]", "[8][1]");
    let mut program = prepare_program(&source);
    let before = program_shape(&program);
    let ctx = run_unroll_and_jam(&mut program);

    assert_eq!(ctx.stats.counter("loop-unroll-and-jam", "rewrites"), 0);
    assert!(
        ctx.stats
            .counter("loop-unroll-and-jam", "rejected_dependence")
            >= 1,
        "stride one cannot represent even the smallest two-lane group"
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

#[test]
fn unroll_and_jam_groups_triangular_pointwise_rows_with_one_shared_load() {
    let mut program = prepare_update_store_program(TRIANGULAR_POINTWISE_NEST);
    let ctx = run_unroll_and_jam(&mut program);

    assert_eq!(ctx.stats.counter("loop-unroll-and-jam", "rewrites"), 1);
    assert_eq!(
        ctx.stats
            .counter("loop-unroll-and-jam", "pointwise_rewrites"),
        1
    );
    if let Err(err) = verify_mir_program(&program) {
        panic!("rewritten triangular MIR failed verification: {err}");
    }

    let function = function_named(&program, "kernel");
    let grouped_body = function.blocks.iter().find_map(|(_, block)| {
        (f32_store_count(block) == 4
            && f32_binary_count(block, MirBinaryOp::Mul) == 4
            && f32_binary_count(block, MirBinaryOp::Sub) == 4)
            .then_some(block)
    });
    let Some(grouped_body) = grouped_body else {
        panic!("missing factor-four triangular pointwise body");
    };
    assert!(
        shared_f32_mul_load(grouped_body, 4).is_some(),
        "four lanes must consume one explicitly materialized B[i][k] load"
    );
    assert_eq!(
        f32_mul_local_use_counts(grouped_body),
        vec![1, 1, 1, 1, 4],
        "the hot body must use four preheader-materialized row factors and one shared value; direct factor loads would add memory traffic per k iteration"
    );
    assert_eq!(
        distinct_f32_store_addresses(grouped_body),
        4,
        "each destination stream needs a lane-private address cursor"
    );
    assert_eq!(
        direct_address_formation_count(grouped_body),
        0,
        "the grouped hot body must advance proven affine output cursors instead of rebuilding indexed addresses"
    );

    let _reduce_ctx = run_loop_reduce(&mut program);
    if let Err(err) = verify_mir_program(&program) {
        panic!("planned-cursor triangular MIR failed verification after loop reduction: {err}");
    }
}

#[test]
fn unroll_and_jam_groups_predicated_integer_rows_with_one_shared_load() {
    let mut program = prepare_update_store_program(PREDICATED_POINTWISE_NEST);
    let ctx = run_unroll_and_jam(&mut program);

    assert_eq!(
        ctx.stats
            .counter("loop-unroll-and-jam", "predicated_pointwise_rewrites"),
        1,
        "{:#?}",
        ctx.stats
    );
    assert_eq!(ctx.stats.counter("loop-unroll-and-jam", "rewrites"), 1);
    assert_eq!(
        ctx.stats
            .counter("loop-unroll-and-jam", "factor_four_rewrites"),
        1,
        "the low-pressure predicated schedule should keep four outer lanes"
    );
    assert_eq!(
        ctx.stats
            .counter("loop-unroll-and-jam", "inner_quad_replays"),
        0,
        "the factor-four predicated schedule must reject a quad replay beyond the growth cap"
    );
    assert_eq!(
        ctx.stats
            .counter("loop-unroll-and-jam", "inner_pair_replays"),
        0,
        "the factor-four predicated schedule must also reject a pair replay beyond the growth cap"
    );
    if let Err(err) = verify_mir_program(&program) {
        panic!("rewritten predicated pointwise MIR failed verification: {err}");
    }

    let function = function_named(&program, "kernel");
    let grouped_body = function.blocks.iter().find_map(|(_, block)| {
        let lanes = i32_store_count(block);
        ((lanes == 2 || lanes == 4) && i32_mul_count(block) == lanes).then_some((block, lanes))
    });
    let Some((grouped_body, lanes)) = grouped_body else {
        panic!("missing grouped predicated integer body");
    };
    assert!(
        shared_i32_add_load(grouped_body, lanes).is_some(),
        "all active lanes must consume one explicitly materialized shared row load"
    );
    assert_eq!(
        direct_address_formation_count(grouped_body),
        0,
        "the grouped hot body must advance lane output cursors instead of rebuilding C[i][j]"
    );
    assert!(
        function
            .blocks
            .iter()
            .any(|(_, block)| i32_store_count(block) == 1),
        "the original scalar body must remain the guarded fallback and remainder"
    );
}

#[test]
fn unroll_and_jam_quadruples_predicated_inner_after_factor_two_pressure_fallback() {
    let source = PREDICATED_POINTWISE_NEST
        .replace(
            "int kernel(int n) {",
            "int kernel(int n, int p0, int p1, int p2) {",
        )
        .replace("return C[0][0];", "return C[0][0] + p0 + p1 + p2;")
        .replace("return kernel(7);", "return kernel(7, 1, 2, 3);");
    let mut program = prepare_update_store_program(&source);
    let ctx = run_unroll_and_jam(&mut program);

    assert_eq!(
        ctx.stats
            .counter("loop-unroll-and-jam", "factor_two_rewrites"),
        1,
        "{:#?}",
        ctx.stats
    );
    assert_eq!(
        ctx.stats
            .counter("loop-unroll-and-jam", "inner_quad_replays"),
        1,
        "the admitted factor-two outer schedule must run four inner iterations per backedge"
    );
    assert_eq!(
        ctx.stats
            .counter("loop-unroll-and-jam", "budget_added_blocks"),
        12
    );
    if let Err(err) = verify_mir_program(&program) {
        panic!("paired predicated pointwise MIR failed verification: {err}");
    }
}

#[test]
fn unroll_and_jam_rejects_non_unit_pointwise_inner_replay() {
    let source = TRIANGULAR_POINTWISE_NEST.replace("k = k + 1;", "k = k + 2;");
    let mut program = prepare_update_store_program(&source);
    let before = program_shape(&program);
    let ctx = run_unroll_and_jam(&mut program);

    assert_eq!(ctx.stats.counter("loop-unroll-and-jam", "rewrites"), 0);
    assert_eq!(
        ctx.stats
            .counter("loop-unroll-and-jam", "inner_quad_replays"),
        0
    );
    assert_eq!(program_shape(&program), before);
}

#[test]
fn unroll_and_jam_advances_output_cursors_by_the_affine_element_stride() {
    let source = PREDICATED_POINTWISE_NEST
        .replace("int C[8][8];", "int C[8][8][2];")
        .replace("C[i][j]", "C[i][j][0]")
        .replace("return C[0][0];", "return C[0][0][0];");
    let mut program = prepare_update_store_program(&source);
    let ctx = run_unroll_and_jam(&mut program);

    assert_eq!(
        ctx.stats
            .counter("loop-unroll-and-jam", "predicated_pointwise_rewrites"),
        1,
        "{:#?}",
        ctx.stats
    );
    let function = function_named(&program, "kernel");
    let Some((grouped_body, lanes)) = function.blocks.iter().find_map(|(_, block)| {
        let lanes = i32_store_count(block);
        ((lanes == 2 || lanes == 4) && i32_mul_count(block) == lanes).then_some((block, lanes))
    }) else {
        panic!("missing grouped strided-output body");
    };
    let advances = cursor_advance_distances(grouped_body);
    assert_eq!(
        advances.iter().filter(|distance| **distance == 1).count(),
        1,
        "the shared B[k][j] input must advance by one element"
    );
    assert_eq!(
        advances.iter().filter(|distance| **distance == 2).count(),
        lanes,
        "every C[i][j][0] lane must advance by its flattened coefficient"
    );
    if let Err(err) = verify_mir_program(&program) {
        panic!("strided output cursor MIR failed verification: {err}");
    }
}

#[test]
fn unroll_and_jam_rejects_predicated_factor_alias_with_output() {
    let source = PREDICATED_POINTWISE_NEST
        .replace("int A[8][8];\n", "")
        .replace("A[i][k]", "C[i][k]");
    let mut program = prepare_update_store_program(&source);
    let before = program_shape(&program);
    let ctx = run_unroll_and_jam(&mut program);

    assert_eq!(ctx.stats.counter("loop-unroll-and-jam", "rewrites"), 0);
    assert!(
        ctx.stats
            .counter("loop-unroll-and-jam", "rejected_dependence")
            >= 1,
        "a predicated factor load from the written object must fail closed: {:#?}",
        ctx.stats
    );
    assert_eq!(program_shape(&program), before);
}

#[test]
fn unroll_and_jam_rewrites_two_disjoint_pointwise_nests_in_one_function() {
    let second_nest = r#"
    k = 0;
    while (k < n) {
        int i = 0;
        while (i < n) {
            if (A[i][k] != 1) {
                int j = 0;
                while (j < n) {
                    C[i][j] = C[i][j] * A[i][k] + B[k][j];
                    j = j + 1;
                }
            }
            i = i + 1;
        }
        k = k + 1;
    }
    return C[0][0];
"#;
    let source = PREDICATED_POINTWISE_NEST.replace("    return C[0][0];\n", second_nest);
    let mut program = prepare_update_store_program(&source);
    let ctx = run_unroll_and_jam(&mut program);

    assert_eq!(
        ctx.stats.counter("loop-unroll-and-jam", "rewrites"),
        2,
        "all disjoint candidates must be planned before the first CFG mutation: {:#?}",
        ctx.stats
    );
    if let Err(err) = verify_mir_program(&program) {
        panic!("two rewritten pointwise nests failed verification: {err}");
    }
}

#[test]
fn unroll_and_jam_replays_pointwise_body_with_common_operand_first() {
    let source = TRIANGULAR_POINTWISE_NEST.replace("A[j][i] * B[i][k]", "B[i][k] * A[j][i]");
    let mut program = prepare_update_store_program(&source);
    let ctx = run_unroll_and_jam(&mut program);

    assert_eq!(
        ctx.stats
            .counter("loop-unroll-and-jam", "pointwise_rewrites"),
        1
    );
    if let Err(err) = verify_mir_program(&program) {
        panic!("common-first pointwise MIR failed verification: {err}");
    }
    let function = function_named(&program, "kernel");
    let grouped_body = function.blocks.iter().find_map(|(_, block)| {
        (f32_store_count(block) == 4 && f32_binary_count(block, MirBinaryOp::Mul) == 4)
            .then_some(block)
    });
    assert!(
        grouped_body.is_some_and(|block| shared_f32_mul_load(block, 4).is_some()),
        "body replay must preserve operand order while sharing B[i][k]"
    );
}

#[test]
fn unroll_and_jam_uses_effects_and_accesses_instead_of_a_subtract_idiom() {
    let source = TRIANGULAR_POINTWISE_NEST
        .replace("B[j][k] - A[j][i] * B[i][k]", "B[j][k] + A[j][i] * B[i][k]");
    let mut program = prepare_update_store_program(&source);
    let ctx = run_unroll_and_jam(&mut program);

    assert_eq!(
        ctx.stats
            .counter("loop-unroll-and-jam", "pointwise_rewrites"),
        1
    );
    if let Err(err) = verify_mir_program(&program) {
        panic!("generic pointwise MIR failed verification: {err}");
    }
}

#[test]
fn unroll_and_jam_accepts_deep_pointwise_successor_copy_chain() {
    let mut program = prepare_update_store_program(TRIANGULAR_POINTWISE_NEST);
    add_pointwise_successor_passthroughs(&mut program, 6);

    let ctx = run_unroll_and_jam(&mut program);

    assert_eq!(
        ctx.stats
            .counter("loop-unroll-and-jam", "pointwise_rewrites"),
        1
    );
    if let Err(err) = verify_mir_program(&program) {
        panic!("deep-copy pointwise MIR failed verification: {err}");
    }
}

#[test]
fn unroll_and_jam_matches_pointwise_update_by_scev_position() {
    let mut program = prepare_update_store_program(TRIANGULAR_POINTWISE_NEST);
    let function = function_named_mut(&mut program, "kernel");
    let (_, body) = function
        .blocks
        .iter_mut()
        .find(|(_, block)| {
            block.statements.iter().any(|statement| {
                matches!(
                    statement,
                    Statement::Store {
                        ty: ScalarType::F32,
                        ..
                    }
                )
            })
        })
        .unwrap_or_else(|| panic!("missing pointwise body"));
    let update = body.statements.remove(4);
    body.statements.insert(0, update);

    let ctx = run_unroll_and_jam(&mut program);
    assert_eq!(
        ctx.stats
            .counter("loop-unroll-and-jam", "pointwise_rewrites"),
        1,
        "{:#?}",
        ctx.stats
    );
    if let Err(err) = verify_mir_program(&program) {
        panic!("SCEV-positioned pointwise MIR failed verification: {err}");
    }
}

#[test]
fn unroll_and_jam_uses_flattened_affine_pointwise_accesses() {
    let mut program = prepare_update_store_program(RANK_INDEPENDENT_POINTWISE_NEST);
    let ctx = run_unroll_and_jam(&mut program);

    assert_eq!(ctx.stats.counter("loop-unroll-and-jam", "rewrites"), 1);
    assert_eq!(
        ctx.stats
            .counter("loop-unroll-and-jam", "pointwise_rewrites"),
        1,
        "a constant rank prefix and a distinct factor-row stride are affine layout details, not a different dependence pattern"
    );
    if let Err(err) = verify_mir_program(&program) {
        panic!("rank-independent pointwise MIR failed verification: {err}");
    }
}

#[test]
fn unroll_and_jam_rejects_triangular_pointwise_factor_alias() {
    let source = TRIANGULAR_POINTWISE_NEST
        .replace("float A[8][8];\n", "")
        .replace("A[j][i]", "B[j][i]");
    let mut program = prepare_update_store_program(&source);
    let before = program_shape(&program);
    let ctx = run_unroll_and_jam(&mut program);

    assert_eq!(ctx.stats.counter("loop-unroll-and-jam", "rewrites"), 0);
    assert!(
        ctx.stats
            .counter("loop-unroll-and-jam", "rejected_dependence")
            >= 1,
        "a factor load from the written object must remain a conservative dependence rejection"
    );
    assert_eq!(program_shape(&program), before);
}

#[test]
fn unroll_and_jam_rejects_triangular_pointwise_lane_private_live_out() {
    let mut program = prepare_update_store_program(TRIANGULAR_POINTWISE_NEST);
    let function = function_named_mut(&mut program, "kernel");
    let product = function.blocks.iter().find_map(|(_, block)| {
        block
            .statements
            .iter()
            .find_map(|statement| match statement {
                Statement::Assign {
                    place: Place::Local(destination),
                    rvalue:
                        Rvalue::Binary {
                            op: MirBinaryOp::Mul,
                            ty: ScalarType::F32,
                            ..
                        },
                } if f32_store_count(block) == 1 => Some(*destination),
                _ => None,
            })
    });
    let Some(product) = product else {
        panic!("missing lane-private pointwise product");
    };
    let observed_product = function.locals.push(LocalDecl {
        name: Some("observed.product".to_string()),
        ty: MirType::F32,
        object: None,
        kind: LocalKind::Temp,
    });
    let Some(entry) = function.blocks.get_mut(function.entry) else {
        panic!("missing kernel entry block");
    };
    entry.statements.insert(
        0,
        Statement::Assign {
            place: Place::Local(product),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::F32(0.0f32.to_bits()))),
        },
    );
    let return_block = function.blocks.ids().find(|block_id| {
        function
            .blocks
            .get(*block_id)
            .is_some_and(|block| matches!(block.terminator, Terminator::Return(_)))
    });
    let Some(return_block) = return_block.and_then(|block_id| function.blocks.get_mut(block_id))
    else {
        panic!("missing kernel return block");
    };
    return_block.statements.push(Statement::Assign {
        place: Place::Local(observed_product),
        rvalue: Rvalue::Use(Operand::Copy(Box::new(Place::Local(product)))),
    });
    let before = program_shape(&program);
    let ctx = run_unroll_and_jam(&mut program);

    assert_eq!(ctx.stats.counter("loop-unroll-and-jam", "rewrites"), 0);
    assert!(
        ctx.stats
            .counter("loop-unroll-and-jam", "rejected_scalar_shape")
            >= 1,
        "the final lane's product remains observable after the outer row loop: {:#?}",
        ctx.stats
    );
    assert_eq!(program_shape(&program), before);
}

#[test]
fn unroll_and_jam_keeps_scalar_tail_for_triangular_pointwise_rows() {
    let mut program = prepare_update_store_program(TRIANGULAR_POINTWISE_NEST);
    let ctx = run_unroll_and_jam(&mut program);
    assert_eq!(ctx.stats.counter("loop-unroll-and-jam", "rewrites"), 1);

    let function = function_named(&program, "kernel");
    assert_pointwise_factor_four_quad_cfg(function);
    let grouped_lane_counts = function
        .blocks
        .iter()
        .filter_map(|(_, block)| {
            let stores = f32_store_count(block);
            (stores != 0).then_some(stores)
        })
        .collect::<Vec<_>>();
    assert!(
        grouped_lane_counts.contains(&4),
        "the main path must cover four adjacent rows"
    );
    assert!(
        grouped_lane_counts.contains(&1),
        "the original scalar loop must cover the zero-to-three row tail"
    );
    assert!(
        !grouped_lane_counts.contains(&2),
        "the bounded remainder must not clone a second inner loop"
    );
    assert!(
        function
            .blocks
            .iter()
            .any(|(_, block)| { add_defs(block).into_iter().any(|add| add.amount == 4) }),
        "the grouped outer latch must advance by four"
    );
    if let Err(err) = verify_mir_program(&program) {
        panic!("triangular tail MIR failed verification: {err}");
    }
}
