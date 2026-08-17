use starlight_compiler::codegen::riscv::abi::{
    BoundReturn, Rv64ArgLocation, Rv64ReturnLocation, bind_rv64_call_layout,
};
use starlight_compiler::codegen::riscv::machine::target::{
    A0, A1, A2, A3, A4, A5, A6, A7, FA0, FA1, FA7,
};
use starlight_compiler::codegen::riscv::machine::{
    MachineOpcode, MachineOperand, MachineReg, PseudoOpcode, RegClass,
    lower_lir_function_to_machine,
};
use starlight_compiler::collection::Arena;
use starlight_compiler::hir::abi::{AbiExtension, FunctionAbiPlan, ReturnAbi, ScalarAbiClass};
use starlight_compiler::hir::symbol::{FunctionSig, SymbolKind, SymbolTable, empty_symbol};
use starlight_compiler::hir::{
    ConstValue, HirType, ParamSig, ScalarType, SymbolId, TargetDataModel, TypeContext,
};
use starlight_compiler::lir::{
    LirBlock, LirFunction, LirOperand, LirPlace, LirTerminator, VRegDecl,
};
use starlight_compiler::mir::{BasicBlockId, LocalId, LocalKind, MirType};
use starlight_compiler::{
    CompileOptions, CompilerConfig, LanguageProfile, TypeFeature, TypeFeatureSet, build_lir,
    build_lir_with_config, build_typed_hir, build_typed_hir_with_config,
};

#[test]
fn hir_classifies_scalar_function_plans_once() {
    let source = r#"
        int i32_id(int x) { return x; }
        float f32_id(float x) { return x; }
        int main() { return i32_id(1); }
    "#;
    let hir = build_typed_hir(source).unwrap();
    assert!(hir.symbols.abi_model().is_some());

    let i32_plan = plan_by_name(&hir.symbols, "i32_id");
    assert_eq!(i32_plan.params.len(), 1);
    assert_scalar(
        i32_plan.params[0],
        ScalarAbiClass::Integer,
        32,
        4,
        4,
        Some(true),
        AbiExtension::SignExtend32To64,
    );
    assert!(matches!(
        i32_plan.ret,
        ReturnAbi::Direct(ret)
            if ret.class == ScalarAbiClass::Integer && ret.source_bits == 32
    ));

    let f32_plan = plan_by_name(&hir.symbols, "f32_id");
    assert_scalar(
        f32_plan.params[0],
        ScalarAbiClass::Float,
        32,
        4,
        4,
        None,
        AbiExtension::None,
    );
}

#[test]
fn hir_classifies_common_c_integer_signedness_and_pointer_plans() {
    let source = r#"
        int scalars(_Bool b, signed char sc, unsigned char uc,
                    short ss, unsigned short us, int si, unsigned int ui,
                    long sl, unsigned long ul, long long sll,
                    unsigned long long ull, int *p) {
            return b;
        }
    "#;
    let hir = build_typed_hir_with_config(source, scalar_integer_config()).unwrap();
    let plan = plan_by_name(&hir.symbols, "scalars");
    let expected = [
        (
            8,
            1,
            1,
            Some(false),
            AbiExtension::ZeroExtendTo32ThenSignExtend64,
        ),
        (
            8,
            1,
            1,
            Some(true),
            AbiExtension::SignExtendTo32ThenSignExtend64,
        ),
        (
            8,
            1,
            1,
            Some(false),
            AbiExtension::ZeroExtendTo32ThenSignExtend64,
        ),
        (
            16,
            2,
            2,
            Some(true),
            AbiExtension::SignExtendTo32ThenSignExtend64,
        ),
        (
            16,
            2,
            2,
            Some(false),
            AbiExtension::ZeroExtendTo32ThenSignExtend64,
        ),
        (32, 4, 4, Some(true), AbiExtension::SignExtend32To64),
        (32, 4, 4, Some(false), AbiExtension::SignExtend32To64),
        (64, 8, 8, Some(true), AbiExtension::None),
        (64, 8, 8, Some(false), AbiExtension::None),
        (64, 8, 8, Some(true), AbiExtension::None),
        (64, 8, 8, Some(false), AbiExtension::None),
        (64, 8, 8, None, AbiExtension::None),
    ];
    assert_eq!(plan.params.len(), expected.len());
    for (actual, (bits, size, align, signed, extension)) in
        plan.params.iter().copied().zip(expected)
    {
        assert_scalar(
            actual,
            ScalarAbiClass::Integer,
            bits,
            size,
            align,
            signed,
            extension,
        );
    }
}

#[test]
fn runtime_functions_get_production_abi_plans() {
    let hir = build_typed_hir("int main() { return getint(); }").unwrap();
    for name in ["getint", "getfloat", "putint", "putfloat", "getarray"] {
        let plan = plan_by_name(&hir.symbols, name);
        assert_eq!(plan.model, hir.symbols.abi_model().unwrap());
    }
    let getarray = plan_by_name(&hir.symbols, "getarray");
    assert_eq!(getarray.params.len(), 1);
    assert_eq!(getarray.params[0].source_bits, 64);
}

#[test]
fn codegen_accepts_pointer_abi_pointee_erasure_for_common_c_float_arrays() {
    let source = r#"
        float load(float values[]) { return 0.0; }
        int main() { return 0; }
    "#;
    let lir = build_lir_with_config(
        source,
        CompilerConfig::new().with_language_profile(LanguageProfile::CommonC),
    )
    .unwrap();

    let symbol = symbol_by_name(&lir.symbols, "load");
    let function = lir
        .functions
        .iter()
        .find(|function| function.symbol == symbol)
        .unwrap();
    lower_lir_function_to_machine(&lir.symbols, function).unwrap();
}

#[test]
fn codegen_accepts_runtime_float_array_pointer_abi() {
    let source = r#"
        float values[4];
        int main() {
            int n = getfarray(values);
            putfarray(n, values);
            return n;
        }
    "#;
    let lir = build_lir(source, CompileOptions::default()).unwrap();
    let main = symbol_by_name(&lir.symbols, "main");
    let function = lir
        .functions
        .iter()
        .find(|function| function.symbol == main)
        .unwrap();
    lower_lir_function_to_machine(&lir.symbols, function).unwrap();
}

#[test]
fn production_unspecified_function_params_fail_closed() {
    let mut types = TypeContext::new();
    let function_ty = types.function_unspecified(types.i32()).unwrap();
    let error = FunctionAbiPlan::classify_type_id(
        SymbolId::from_raw(0),
        function_ty,
        &types,
        &TargetDataModel::rv64_lp64d(),
    )
    .unwrap_err();
    assert!(error.to_string().contains("unspecified function parameter"));
}

#[test]
fn production_variadic_and_aggregate_signatures_fail_closed() {
    let mut types = TypeContext::new();
    let i32_ty = types.i32();
    let variadic = types.function_variadic(i32_ty, [i32_ty]).unwrap();
    let error = FunctionAbiPlan::classify_type_id(
        SymbolId::from_raw(0),
        variadic,
        &types,
        &TargetDataModel::rv64_lp64d(),
    )
    .unwrap_err();
    assert!(error.to_string().contains("variadic function ABI"));

    let array = types.array_of(i32_ty, 4).unwrap();
    let aggregate = types.function(i32_ty, [array]).unwrap();
    let error = FunctionAbiPlan::classify_type_id(
        SymbolId::from_raw(0),
        aggregate,
        &types,
        &TargetDataModel::rv64_lp64d(),
    )
    .unwrap_err();
    assert!(error.to_string().contains("aggregate by-value ABI"));
}

#[test]
fn manual_symbol_table_uses_explicit_legacy_compatibility() {
    let mut symbols = SymbolTable::new();
    let id = symbols.alloc(function_symbol(
        "manual",
        FunctionSig {
            ret: HirType::I32,
            params: vec![ParamSig::scalar(HirType::F32)],
        },
    ));
    let plan = symbols.resolve_function_abi_plan(id).unwrap();
    assert!(symbols.abi_model().is_none());
    assert_eq!(plan.params[0].class, ScalarAbiClass::Float);
}

#[test]
fn production_missing_plan_rejects() {
    let mut symbols = SymbolTable::new_for_abi(&TargetDataModel::rv64_lp64d());
    let id = symbols.alloc(function_symbol(
        "missing",
        FunctionSig {
            ret: HirType::Void,
            params: Vec::new(),
        },
    ));
    let lir = empty_lir_function(id);
    let error = lower_lir_function_to_machine(&symbols, &lir).unwrap_err();
    assert!(error.to_string().contains("missing production ABI plan"));
}

#[test]
fn production_plan_without_lowered_signature_rejects() {
    let mut symbols = SymbolTable::new_for_abi(&TargetDataModel::rv64_lp64d());
    let id = symbols.alloc(empty_symbol(
        "missing_signature".to_string(),
        SymbolKind::Function,
        HirType::Pointer {
            pointee: ScalarType::I32,
        },
    ));
    let sig = FunctionSig {
        ret: HirType::Void,
        params: Vec::new(),
    };
    let plan = FunctionAbiPlan::classify(id, &sig, &TargetDataModel::rv64_lp64d()).unwrap();
    let error = symbols.install_function_abi_plan(id, plan).unwrap_err();
    assert!(error.to_string().contains("no lowered function signature"));
}

#[test]
fn production_param_storage_type_mismatch_rejects() {
    let mut symbols = SymbolTable::new_for_abi(&TargetDataModel::rv64_lp64d());
    let sig = FunctionSig {
        ret: HirType::Void,
        params: vec![ParamSig::scalar(HirType::I32)],
    };
    let function = symbols.alloc(function_symbol("wrong_param", sig.clone()));
    symbols
        .install_function_abi_plan(
            function,
            FunctionAbiPlan::classify(function, &sig, &TargetDataModel::rv64_lp64d()).unwrap(),
        )
        .unwrap();
    let mut lir = empty_lir_function(function);
    lir.sig = sig;
    lir.vregs.push(VRegDecl {
        name: Some("wrong_param_storage".to_string()),
        ty: MirType::F32,
        kind: LocalKind::Param,
        source: Some(LocalId::from_raw(0)),
        memory_object: None,
    });

    let error = lower_lir_function_to_machine(&symbols, &lir).unwrap_err();
    assert!(error.to_string().contains("ABI param 0 has type I32"));
}

#[test]
fn production_call_arity_mismatch_rejects() {
    let mut symbols = SymbolTable::new_for_abi(&TargetDataModel::rv64_lp64d());
    let caller = symbols.alloc(function_symbol(
        "caller",
        FunctionSig {
            ret: HirType::Void,
            params: Vec::new(),
        },
    ));
    let callee_sig = FunctionSig {
        ret: HirType::Void,
        params: vec![ParamSig::scalar(HirType::I32)],
    };
    let callee = symbols.alloc(function_symbol("callee", callee_sig.clone()));
    install_plan(&mut symbols, caller);
    symbols
        .install_function_abi_plan(
            callee,
            FunctionAbiPlan::classify(callee, &callee_sig, &TargetDataModel::rv64_lp64d()).unwrap(),
        )
        .unwrap();
    let lir = caller_with_empty_call(caller, callee);
    let error = lower_lir_function_to_machine(&symbols, &lir).unwrap_err();
    assert!(error.to_string().contains("ABI call arity mismatch"));
}

#[test]
fn production_call_argument_type_mismatch_rejects() {
    let mut symbols = SymbolTable::new_for_abi(&TargetDataModel::rv64_lp64d());
    let caller = symbols.alloc(function_symbol(
        "caller",
        FunctionSig {
            ret: HirType::Void,
            params: Vec::new(),
        },
    ));
    let callee_sig = FunctionSig {
        ret: HirType::Void,
        params: vec![ParamSig::scalar(HirType::I32)],
    };
    let callee = symbols.alloc(function_symbol("callee", callee_sig.clone()));
    install_plan(&mut symbols, caller);
    symbols
        .install_function_abi_plan(
            callee,
            FunctionAbiPlan::classify(callee, &callee_sig, &TargetDataModel::rv64_lp64d()).unwrap(),
        )
        .unwrap();
    let mut lir = caller_with_empty_call(caller, callee);
    let block = lir.blocks.get_mut(lir.entry).unwrap();
    let LirTerminator::Call { args, .. } = &mut block.terminator else {
        unreachable!();
    };
    args.push(LirOperand::Const(ConstValue::F32(0)));

    let error = lower_lir_function_to_machine(&symbols, &lir).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("ABI call argument 0 has type F32")
    );
}

#[test]
fn production_return_none_for_nonvoid_rejects() {
    let mut symbols = SymbolTable::new_for_abi(&TargetDataModel::rv64_lp64d());
    let function = symbols.alloc(function_symbol(
        "nonvoid",
        FunctionSig {
            ret: HirType::I32,
            params: Vec::new(),
        },
    ));
    install_plan(&mut symbols, function);
    let mut lir = empty_lir_function(function);
    lir.sig.ret = HirType::I32;
    let error = lower_lir_function_to_machine(&symbols, &lir).unwrap_err();
    assert!(error.to_string().contains("returns no value"));
}

#[test]
fn production_return_value_for_void_rejects() {
    let mut symbols = SymbolTable::new_for_abi(&TargetDataModel::rv64_lp64d());
    let function = symbols.alloc(function_symbol(
        "void_value",
        FunctionSig {
            ret: HirType::Void,
            params: Vec::new(),
        },
    ));
    install_plan(&mut symbols, function);
    let mut lir = empty_lir_function(function);
    let block = lir
        .blocks
        .get_mut(starlight_compiler::lir::LirBlockId::from_raw(0))
        .unwrap();
    block.terminator = LirTerminator::Return(Some(starlight_compiler::lir::LirOperand::Const(
        ConstValue::I32(1),
    )));
    let error = lower_lir_function_to_machine(&symbols, &lir).unwrap_err();
    assert!(error.to_string().contains("returns a value"));
}

#[test]
fn production_return_operand_type_mismatch_rejects() {
    let mut symbols = SymbolTable::new_for_abi(&TargetDataModel::rv64_lp64d());
    let function = symbols.alloc(function_symbol(
        "wrong_return",
        FunctionSig {
            ret: HirType::I32,
            params: Vec::new(),
        },
    ));
    install_plan(&mut symbols, function);
    let mut lir = empty_lir_function(function);
    lir.sig.ret = HirType::I32;
    let block = lir.blocks.get_mut(lir.entry).unwrap();
    block.terminator = LirTerminator::Return(Some(LirOperand::Const(ConstValue::F32(0))));

    let error = lower_lir_function_to_machine(&symbols, &lir).unwrap_err();
    assert!(error.to_string().contains("ABI return has type I32"));
}

#[test]
fn production_call_destination_type_mismatch_rejects() {
    let mut symbols = SymbolTable::new_for_abi(&TargetDataModel::rv64_lp64d());
    let caller = symbols.alloc(function_symbol(
        "caller",
        FunctionSig {
            ret: HirType::Void,
            params: Vec::new(),
        },
    ));
    let callee_sig = FunctionSig {
        ret: HirType::I32,
        params: Vec::new(),
    };
    let callee = symbols.alloc(function_symbol("callee", callee_sig.clone()));
    install_plan(&mut symbols, caller);
    symbols
        .install_function_abi_plan(
            callee,
            FunctionAbiPlan::classify(callee, &callee_sig, &TargetDataModel::rv64_lp64d()).unwrap(),
        )
        .unwrap();
    let mut lir = caller_with_empty_call(caller, callee);
    let destination = lir.vregs.push(VRegDecl {
        name: Some("wrong_destination".to_string()),
        ty: MirType::F32,
        kind: LocalKind::Temp,
        source: None,
        memory_object: None,
    });
    let block = lir.blocks.get_mut(lir.entry).unwrap();
    let LirTerminator::Call {
        destination: slot, ..
    } = &mut block.terminator
    else {
        unreachable!();
    };
    *slot = Some(LirPlace::VReg(destination));

    let error = lower_lir_function_to_machine(&symbols, &lir).unwrap_err();
    assert!(error.to_string().contains("destination has F32"));
}

#[test]
fn rv64_binder_assigns_integer_float_mixed_stack_and_returns() {
    let int9 = plan_for_params(vec![HirType::I32; 9], HirType::I32);
    let int9_layout = bind_rv64_call_layout(&int9).unwrap();
    assert_eq!(
        arg_locations(&int9_layout),
        vec![
            Rv64ArgLocation::IntReg(A0),
            Rv64ArgLocation::IntReg(A1),
            Rv64ArgLocation::IntReg(A2),
            Rv64ArgLocation::IntReg(A3),
            Rv64ArgLocation::IntReg(A4),
            Rv64ArgLocation::IntReg(A5),
            Rv64ArgLocation::IntReg(A6),
            Rv64ArgLocation::IntReg(A7),
            Rv64ArgLocation::Stack { byte_offset: 0 },
        ]
    );
    assert_eq!(int9_layout.outgoing_stack_bytes, 16);
    assert_eq!(
        int9_layout.ret,
        BoundReturn::Direct {
            abi: int9.params[0],
            location: Rv64ReturnLocation::Reg {
                reg: A0,
                class: RegClass::Int
            }
        }
    );

    let int17 = plan_for_params(vec![HirType::I32; 17], HirType::Void);
    let int17_layout = bind_rv64_call_layout(&int17).unwrap();
    let int17_locations = arg_locations(&int17_layout);
    assert_eq!(
        int17_locations[8],
        Rv64ArgLocation::Stack { byte_offset: 0 }
    );
    assert_eq!(
        int17_locations[16],
        Rv64ArgLocation::Stack { byte_offset: 64 }
    );
    assert_eq!(int17_layout.outgoing_stack_bytes, 80);

    let float17 = plan_for_params(vec![HirType::F32; 17], HirType::F32);
    let float17_layout = bind_rv64_call_layout(&float17).unwrap();
    let float17_locations = arg_locations(&float17_layout);
    assert_eq!(float17_locations[0], Rv64ArgLocation::FloatReg(FA0));
    assert_eq!(float17_locations[7], Rv64ArgLocation::FloatReg(FA7));
    assert_eq!(float17_locations[8], Rv64ArgLocation::IntReg(A0));
    assert_eq!(float17_locations[15], Rv64ArgLocation::IntReg(A7));
    assert_eq!(
        float17_locations[16],
        Rv64ArgLocation::Stack { byte_offset: 0 }
    );
    assert_eq!(float17_layout.outgoing_stack_bytes, 16);
    assert_eq!(
        float17_layout.ret,
        BoundReturn::Direct {
            abi: float17.params[0],
            location: Rv64ReturnLocation::Reg {
                reg: FA0,
                class: RegClass::Float
            }
        }
    );

    let mixed = plan_for_params(
        vec![
            HirType::F32,
            HirType::I32,
            HirType::F32,
            HirType::Pointer {
                pointee: ScalarType::I32,
            },
        ],
        HirType::Void,
    );
    let mixed_layout = bind_rv64_call_layout(&mixed).unwrap();
    assert_eq!(
        arg_locations(&mixed_layout),
        vec![
            Rv64ArgLocation::FloatReg(FA0),
            Rv64ArgLocation::IntReg(A0),
            Rv64ArgLocation::FloatReg(FA1),
            Rv64ArgLocation::IntReg(A1),
        ]
    );
    assert_eq!(mixed_layout.outgoing_stack_bytes, 0);
    assert_eq!(mixed_layout.ret, BoundReturn::Void);
}

#[test]
fn rv64_binder_rejects_unknown_abi_identity() {
    let mut plan = plan_for_params(vec![HirType::I32], HirType::I32);
    plan.model.schema_version += 1;
    let error = bind_rv64_call_layout(&plan).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("unsupported RV64 ABI plan identity")
    );
}

#[test]
fn rv64_binder_rejects_forged_scalar_entries() {
    let mut plan = plan_for_params(vec![HirType::I32], HirType::I32);
    plan.params[0].extension = AbiExtension::None;
    let error = bind_rv64_call_layout(&plan).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("inconsistent RV64 scalar ABI entry")
    );
}

#[test]
fn machine_call_implicit_uses_and_callee_params_match_bound_layout() {
    let source = r#"
        int callee(int a0, int a1, int a2, int a3, int a4, int a5, int a6, int a7, int s0) {
            return a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + s0;
        }
        int main() {
            return callee(1, 2, 3, 4, 5, 6, 7, 8, 9);
        }
    "#;
    let lir = build_lir(source, CompileOptions::default()).unwrap();
    let callee = symbol_by_name(&lir.symbols, "callee");
    let main = symbol_by_name(&lir.symbols, "main");
    let layout =
        bind_rv64_call_layout(&lir.symbols.resolve_function_abi_plan(callee).unwrap()).unwrap();
    let machine = lower_lir_function_to_machine(
        &lir.symbols,
        lir.functions
            .iter()
            .find(|function| function.symbol == main)
            .unwrap(),
    )
    .unwrap();
    let call = machine
        .blocks
        .iter()
        .flat_map(|(_, block)| block.insts.iter())
        .find(|inst| matches!(inst.opcode, MachineOpcode::Pseudo(PseudoOpcode::Call)))
        .unwrap();
    let bound_regs = layout.implicit_arg_uses();
    assert_eq!(call.implicit_uses, bound_regs);
    assert_eq!(call.implicit_defs, layout.call_clobber_defs());
    assert_eq!(machine.max_outgoing_arg_bytes, layout.outgoing_stack_bytes);

    let callee_machine = lower_lir_function_to_machine(
        &lir.symbols,
        lir.functions
            .iter()
            .find(|function| function.symbol == callee)
            .unwrap(),
    )
    .unwrap();
    let first_copy = callee_machine
        .blocks
        .iter()
        .flat_map(|(_, block)| block.insts.iter())
        .find(|inst| {
            matches!(
                inst.opcode,
                MachineOpcode::Pseudo(PseudoOpcode::ParallelCopy)
            ) && inst.operands.len() == 16
        })
        .unwrap();
    let captured_param_regs = first_copy
        .operands
        .chunks(2)
        .filter_map(|chunk| match chunk {
            [_, MachineOperand::Reg(MachineReg::Phys(reg))] => Some(*reg),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(captured_param_regs, bound_regs[..8]);
    let return_inst = callee_machine
        .blocks
        .iter()
        .flat_map(|(_, block)| block.insts.iter())
        .find(|inst| matches!(inst.opcode, MachineOpcode::Pseudo(PseudoOpcode::Return)))
        .unwrap();
    assert_eq!(return_inst.implicit_uses, layout.return_implicit_uses());
    assert_eq!(return_inst.implicit_uses, [A0]);
}

fn scalar_integer_config() -> CompilerConfig {
    CompilerConfig::new()
        .with_language_profile(LanguageProfile::CommonC)
        .with_type_features(TypeFeatureSet::empty().with(TypeFeature::ScalarIntegers))
}

fn assert_scalar(
    abi: starlight_compiler::hir::ScalarAbi,
    class: ScalarAbiClass,
    bits: u16,
    size: u64,
    align: u64,
    signed: Option<bool>,
    extension: AbiExtension,
) {
    assert_eq!(abi.class, class);
    assert_eq!(abi.source_bits, bits);
    assert_eq!(abi.size, size);
    assert_eq!(abi.align, align);
    assert_eq!(abi.signed, signed);
    assert_eq!(abi.extension, extension);
}

fn arg_locations(
    layout: &starlight_compiler::codegen::riscv::abi::Rv64CallLayout,
) -> Vec<Rv64ArgLocation> {
    layout.args.iter().map(|arg| arg.location).collect()
}

fn plan_by_name<'a>(symbols: &'a SymbolTable, name: &str) -> &'a FunctionAbiPlan {
    let id = symbol_by_name(symbols, name);
    symbols.get_function_abi_plan(id).unwrap()
}

fn symbol_by_name(symbols: &SymbolTable, name: &str) -> SymbolId {
    symbols
        .iter()
        .find_map(|(id, symbol)| (symbol.name == name).then_some(id))
        .unwrap()
}

fn plan_for_params(params: Vec<HirType>, ret: HirType) -> FunctionAbiPlan {
    let sig = FunctionSig {
        ret,
        params: params.into_iter().map(ParamSig::scalar).collect(),
    };
    FunctionAbiPlan::classify(SymbolId::from_raw(0), &sig, &TargetDataModel::rv64_lp64d()).unwrap()
}

fn function_symbol(name: &str, signature: FunctionSig) -> starlight_compiler::hir::Symbol {
    let mut symbol = empty_symbol(
        name.to_string(),
        SymbolKind::Function,
        HirType::Pointer {
            pointee: ScalarType::I32,
        },
    );
    symbol.signature = Some(signature);
    symbol
}

fn install_plan(symbols: &mut SymbolTable, id: SymbolId) {
    let sig = symbols.get(id).unwrap().signature.clone().unwrap();
    let plan = FunctionAbiPlan::classify(id, &sig, &TargetDataModel::rv64_lp64d()).unwrap();
    symbols.install_function_abi_plan(id, plan).unwrap();
}

fn empty_lir_function(symbol: SymbolId) -> LirFunction {
    let mut blocks = Arena::new();
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(0),
        statements: Vec::new(),
        terminator: LirTerminator::Return(None),
    });
    LirFunction {
        symbol,
        sig: FunctionSig {
            ret: HirType::Void,
            params: Vec::new(),
        },
        vregs: Arena::new(),
        frame_objects: Arena::new(),
        blocks,
        entry: starlight_compiler::lir::LirBlockId::from_raw(0),
    }
}

fn caller_with_empty_call(caller: SymbolId, callee: SymbolId) -> LirFunction {
    let mut blocks = Arena::new();
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(0),
        statements: Vec::new(),
        terminator: LirTerminator::Call {
            callee,
            args: Vec::new(),
            destination: None,
            target: starlight_compiler::lir::LirBlockId::from_raw(1),
        },
    });
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(1),
        statements: Vec::new(),
        terminator: LirTerminator::Return(None),
    });
    LirFunction {
        symbol: caller,
        sig: FunctionSig {
            ret: HirType::Void,
            params: Vec::new(),
        },
        vregs: Arena::new(),
        frame_objects: Arena::new(),
        blocks,
        entry: starlight_compiler::lir::LirBlockId::from_raw(0),
    }
}
