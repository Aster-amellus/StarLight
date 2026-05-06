use starlight_compiler::collection::Arena;
use starlight_compiler::hir::{
    ConstValue, FunctionSig, HirType, Symbol, SymbolId, SymbolKind, SymbolTable,
};
use starlight_compiler::mir::passes::cfg::SimplifyCfg;
use starlight_compiler::mir::{
    BasicBlock, BasicBlockId, MirFunction, MirPass, MirProgram, Operand, Terminator,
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

    MirProgram {
        symbols,
        globals: Vec::new(),
        functions: vec![MirFunction {
            symbol: function_symbol,
            sig: FunctionSig {
                ret: HirType::I32,
                params: Vec::new(),
            },
            locals: Arena::new(),
            blocks,
            entry: BasicBlockId::from_raw(0),
        }],
    }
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
