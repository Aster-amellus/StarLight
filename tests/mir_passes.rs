use starlight_compiler::collection::Arena;
use starlight_compiler::hir::{
    ConstValue, FunctionSig, HirType, Symbol, SymbolId, SymbolKind, SymbolTable,
};
use starlight_compiler::mir::passes::cfg::SimplifyCfg;
use starlight_compiler::mir::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirFunction, MirPass, MirProgram,
    MirType, Operand, Place, Rvalue, Statement, Terminator,
};

#[test]
fn simplify_cfg_folds_const_branch_and_removes_dead_blocks() {
    let mut program = program_with_const_branch();
    let mut pass = SimplifyCfg;

    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    assert_eq!(function.entry.raw(), 0);
    assert_eq!(function.blocks.len(), 1);

    let block_id = BasicBlockId::from_raw(0);
    let Some(block) = function.blocks.get(block_id) else {
        panic!("missing optimized entry block");
    };
    assert_eq!(
        block.terminator,
        Terminator::Return(Some(Operand::Const(ConstValue::I32(2))))
    );
}

#[test]
fn simplify_cfg_threads_empty_goto_chain() {
    let mut locals = Arena::new();
    let x = push_i32_local(&mut locals, "x");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(x, 1)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(2)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![assign_i32(x, 2)],
        terminator: Terminator::Return(Some(copy_local(x))),
    });

    let mut program = program_with_main(locals, blocks);
    run_simplify_cfg(&mut program);

    let function = &program.functions[0];
    assert_eq!(function.entry.raw(), 0);
    assert_eq!(function.blocks.len(), 1);
    let block = test_block(function, 0);
    assert_eq!(block.statements.len(), 2);
    assert_eq!(block.terminator, Terminator::Return(Some(copy_local(x))));
}

#[test]
fn simplify_cfg_merges_linear_blocks() {
    let mut locals = Arena::new();
    let x = push_i32_local(&mut locals, "x");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(x, 1)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![assign_i32(x, 2)],
        terminator: Terminator::Return(Some(copy_local(x))),
    });

    let mut program = program_with_main(locals, blocks);
    run_simplify_cfg(&mut program);

    let function = &program.functions[0];
    assert_eq!(function.blocks.len(), 1);
    let block = test_block(function, 0);
    assert_eq!(block.statements.len(), 2);
    assert_eq!(block.terminator, Terminator::Return(Some(copy_local(x))));
}

#[test]
fn simplify_cfg_keeps_multi_predecessor_target_separate() {
    let mut locals = Arena::new();
    let flag = push_i32_local(&mut locals, "flag");
    let x = push_i32_local(&mut locals, "x");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(flag),
            false_target: BasicBlockId::from_raw(1),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![assign_i32(x, 1)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![assign_i32(x, 2)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![assign_i32(x, 3)],
        terminator: Terminator::Return(Some(copy_local(x))),
    });

    let mut program = program_with_main(locals, blocks);
    run_simplify_cfg(&mut program);

    let function = &program.functions[0];
    assert_eq!(function.blocks.len(), 4);
    assert_eq!(
        test_block(function, 1).terminator,
        Terminator::Goto(BasicBlockId::from_raw(3))
    );
    assert_eq!(
        test_block(function, 2).terminator,
        Terminator::Goto(BasicBlockId::from_raw(3))
    );
}

#[test]
fn simplify_cfg_does_not_merge_entry_target() {
    let mut locals = Arena::new();
    let flag = push_i32_local(&mut locals, "flag");
    let x = push_i32_local(&mut locals, "x");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(flag),
            false_target: BasicBlockId::from_raw(1),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![assign_i32(x, 1)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(0)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(x))),
    });

    let mut program = program_with_main(locals, blocks);
    run_simplify_cfg(&mut program);

    let function = &program.functions[0];
    assert_eq!(function.blocks.len(), 3);
    assert_eq!(
        test_block(function, 1).terminator,
        Terminator::Goto(BasicBlockId::from_raw(0))
    );
}

fn program_with_const_branch() -> MirProgram {
    let (symbols, function_symbol) = symbol_table_with_main();
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: Operand::Const(ConstValue::I32(1)),
            false_target: BasicBlockId::from_raw(1),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(Operand::Const(ConstValue::I32(1)))),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(Operand::Const(ConstValue::I32(2)))),
    });

    program_with_symbol_table(symbols, function_symbol, Arena::new(), blocks)
}

fn run_simplify_cfg(program: &mut MirProgram) {
    let mut pass = SimplifyCfg;
    if let Err(err) = pass.run(program) {
        panic!("{err}");
    }
}

fn program_with_main(locals: Arena<LocalDecl>, blocks: Arena<BasicBlock>) -> MirProgram {
    let (symbols, function_symbol) = symbol_table_with_main();
    program_with_symbol_table(symbols, function_symbol, locals, blocks)
}

fn program_with_symbol_table(
    symbols: SymbolTable,
    function_symbol: SymbolId,
    locals: Arena<LocalDecl>,
    blocks: Arena<BasicBlock>,
) -> MirProgram {
    MirProgram {
        symbols,
        globals: Vec::new(),
        functions: vec![MirFunction {
            symbol: function_symbol,
            sig: FunctionSig {
                ret: HirType::I32,
                params: Vec::new(),
            },
            locals,
            blocks,
            entry: BasicBlockId::from_raw(0),
        }],
    }
}

fn push_i32_local(locals: &mut Arena<LocalDecl>, name: &str) -> LocalId {
    locals.push(LocalDecl {
        name: Some(name.to_string()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Source,
    })
}

fn assign_i32(local: LocalId, value: i32) -> Statement {
    Statement::Assign {
        place: Place::Local(local),
        rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(value))),
    }
}

fn copy_local(local: LocalId) -> Operand {
    Operand::Copy(Box::new(Place::Local(local)))
}

fn test_block(function: &MirFunction, raw: u32) -> &BasicBlock {
    let block_id = BasicBlockId::from_raw(raw);
    let Some(block) = function.blocks.get(block_id) else {
        panic!("missing test block bb{raw}");
    };
    block
}

fn symbol_table_with_main() -> (SymbolTable, SymbolId) {
    let mut symbols = SymbolTable::new();
    let function_symbol = symbols.alloc(Symbol {
        id: SymbolId::from_raw(0),
        name: "main".to_string(),
        kind: SymbolKind::Function,
        ty: HirType::I32,
        array: None,
        is_const: false,
        const_value: None,
        signature: Some(FunctionSig {
            ret: HirType::I32,
            params: Vec::new(),
        }),
    });
    (symbols, function_symbol)
}
