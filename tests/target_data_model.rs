use starlight_compiler::codegen::target::{DraftSpec, TARGET_SPEC_SCHEMA_VERSION};
use starlight_compiler::hir::{ABI_SPEC_SCHEMA_VERSION, DataLayout, ObjectLayout, TargetDataModel};
use starlight_compiler::lir::{LirGlobal, lower_mir_ssa_to_lir};
use starlight_compiler::mir::ssa::build_ssa;
use starlight_compiler::mir::{MirType, build_mir};
use starlight_compiler::{
    BuiltinProfile, CommonCFeature, CommonCFeatureSet, CompilerConfig, LanguageProfile,
    TypeFeature, TypeFeatureSet, build_typed_hir_with_config,
};

fn common_c_config() -> CompilerConfig {
    CompilerConfig::new()
        .with_language_profile(LanguageProfile::CommonC)
        .with_common_c_features(CommonCFeatureSet::empty().with(CommonCFeature::Structs))
        .with_type_features(TypeFeatureSet::empty().with(TypeFeature::ScalarIntegers))
}

#[test]
fn builtin_profiles_share_scalar_abi_model_without_changing_target_hashes() {
    let scalar = BuiltinProfile::ScalarRv64Gc.executable().unwrap();
    let fixed = BuiltinProfile::Rvv10Fixed { vector_bits: 128 }
        .executable()
        .unwrap();
    let scalable = BuiltinProfile::Rvv10Scalable {
        minimum_vector_bits: 128,
    }
    .executable()
    .unwrap();

    assert_eq!(scalar.schema_version(), TARGET_SPEC_SCHEMA_VERSION);
    assert_eq!(scalar.data_model(), fixed.data_model());
    assert_eq!(scalar.data_model(), scalable.data_model());
    assert_eq!(scalar.abi_hash(), fixed.abi_hash());
    assert_eq!(scalar.abi_hash(), scalable.abi_hash());

    assert_eq!(
        scalar.normalized_hash().to_hex(),
        "9a2872af30cea5ec48480e57cbe7f46ad612b225fcbfbeabfc7f872a528c2dfc"
    );
    assert_eq!(
        fixed.normalized_hash().to_hex(),
        "64247b3c275896429ec32e3f9de237f5c18b01fe41561d4d6e15fefdec74b51c"
    );
    assert_eq!(
        scalable.normalized_hash().to_hex(),
        "7aecff6620f86b34d2f2d5bd8f47863c314a5f9ad876e6143b45843322ee6d46"
    );
}

#[test]
fn abi_hash_ignores_vector_cost_and_opcode_details() {
    let original = BuiltinProfile::Rvv10Fixed { vector_bits: 128 }
        .executable()
        .unwrap();
    let mut draft = BuiltinProfile::Rvv10Fixed { vector_bits: 128 }.draft();
    let mut cost = draft.cost.take().unwrap();
    cost.scalar_alu.latency += 7;
    draft.cost = Some(cost);
    let modified = draft.validate().unwrap();

    assert_ne!(original.normalized_hash(), modified.normalized_hash());
    assert_eq!(original.abi_hash(), modified.abi_hash());
}

#[test]
fn custom_predicated_target_has_no_implicit_scalar_data_model() {
    let target = DraftSpec::custom_predicated("future64", 1);
    assert!(target.validate().is_err());
}

#[test]
fn default_data_model_is_rv64_lp64d() {
    let model = TargetDataModel::rv64_lp64d();
    assert_eq!(model.schema_version(), ABI_SPEC_SCHEMA_VERSION);
    assert_eq!(model.data_layout(), DataLayout::rv64_lp64d());
    assert_eq!(
        model.data_layout().pointer_layout(),
        ObjectLayout::new(8, 8)
    );
    assert_eq!(model.data_layout().scalar_layout(), ObjectLayout::new(4, 4));
}

#[test]
fn hir_program_keeps_selected_data_model() {
    let program =
        build_typed_hir_with_config("int main(){ return 0; }", CompilerConfig::new()).unwrap();
    assert_eq!(program.data_model(), &TargetDataModel::rv64_lp64d());
}

#[test]
fn exact_object_layout_reaches_mir_and_lir() {
    let source = r#"
        struct S { char a; long b; };
        struct S g;
        int main(void) { return 0; }
    "#;
    let hir = build_typed_hir_with_config(source, common_c_config()).unwrap();
    let mir = build_mir(&hir).unwrap();
    let global = mir.globals.iter().find(|global| {
        mir.symbols
            .get(global.symbol)
            .is_some_and(|symbol| symbol.name == "g")
    });
    let global = global.unwrap();
    assert_eq!(global.layout, Some(ObjectLayout::new(16, 8)));

    let ssa = build_ssa(&mir).unwrap();
    let lir = lower_mir_ssa_to_lir(&ssa).unwrap();
    let global = lir.globals.iter().find(|global| {
        lir.symbols
            .get(global.symbol)
            .is_some_and(|symbol| symbol.name == "g")
    });
    assert_eq!(global.unwrap().layout, Some(ObjectLayout::new(16, 8)));
}

#[test]
fn production_array_metadata_preserves_narrow_scalar_size() {
    let source = "char g[3]; int main(void) { return 0; }";
    let hir = build_typed_hir_with_config(source, common_c_config()).unwrap();
    let mir = build_mir(&hir).unwrap();
    let global = mir.globals.iter().find(|global| {
        mir.symbols
            .get(global.symbol)
            .is_some_and(|symbol| symbol.name == "g")
    });
    let object = global.unwrap().object.as_ref().unwrap();
    assert_eq!(object.layout, Some(ObjectLayout::new(3, 1)));
}

#[test]
fn unsupported_record_address_shapes_fail_closed_before_scalar_place_lowering() {
    let record_array = r#"
        struct S { int value; };
        int read_value(struct S *values, int index) { return values[index].value; }
        int main(void) { return 0; }
    "#;
    let hir = build_typed_hir_with_config(record_array, common_c_config()).unwrap();
    let error = match build_mir(&hir) {
        Ok(_) => panic!("record array indexing unexpectedly reached scalar MIR"),
        Err(error) => error,
    };
    assert!(
        error
            .to_string()
            .contains("record array indexing requires byte-address MIR places"),
        "{error}"
    );

    let scalar_pointer_field = r#"
        struct S { unsigned char tag; int *pointer; };
        int first(int *pointer) { return pointer[0]; }
        int read_pointer(struct S *value) { return first(value->pointer); }
        int main(void) { return 0; }
    "#;
    let hir = build_typed_hir_with_config(scalar_pointer_field, common_c_config()).unwrap();
    let error = match build_mir(&hir) {
        Ok(_) => panic!("scalar pointer field unexpectedly reached scalar MIR"),
        Err(error) => error,
    };
    assert!(
        error
            .to_string()
            .contains("scalar pointer-valued record fields require pointer-slot MIR lowering"),
        "{error}"
    );
}

#[test]
fn legacy_none_pointer_global_helper_stays_four_bytes() {
    let global = LirGlobal {
        symbol: starlight_compiler::hir::SymbolId::from_raw(1),
        ty: MirType::Pointer {
            pointee: starlight_compiler::hir::ScalarType::I32,
        },
        object: None,
        layout: None,
        init: starlight_compiler::hir::GlobalInit::Zero,
        compiler_internal: false,
    };

    assert_eq!(
        starlight_compiler::codegen::riscv::machine::global_bytes(&global).expect("global bytes"),
        4
    );
}
