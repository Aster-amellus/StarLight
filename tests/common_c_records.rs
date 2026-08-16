use starlight_compiler::frontend::features::{CommonCFeature, CommonCFeatureSet};
use starlight_compiler::frontend::parser::LanguageProfile;
use starlight_compiler::hir::{DataLayout, RecordField, RecordKind, TypeContext};
use starlight_compiler::mir::{MirType, Place, Rvalue, Statement, verify_mir_program};
use starlight_compiler::{
    CompilerConfig, build_mir_with_config, build_typed_hir_with_config, compile_to_asm_with_config,
    compile_to_mir_dump_with_config,
};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_ID: AtomicU64 = AtomicU64::new(0);

fn features(features: &[CommonCFeature]) -> CompilerConfig {
    let mut set = CommonCFeatureSet::empty();
    for feature in features {
        set = set.with(*feature);
    }
    CompilerConfig::new()
        .with_language_profile(LanguageProfile::CommonC)
        .with_common_c_features(set)
}

fn records_config() -> CompilerConfig {
    features(&[
        CommonCFeature::Typedefs,
        CommonCFeature::Structs,
        CommonCFeature::Unions,
        CommonCFeature::Enums,
    ])
}

fn records_extension_config() -> CompilerConfig {
    features(&[
        CommonCFeature::Typedefs,
        CommonCFeature::Structs,
        CommonCFeature::Unions,
        CommonCFeature::Enums,
        CommonCFeature::BitFields,
        CommonCFeature::FlexibleArrayMembers,
        CommonCFeature::DesignatedInitializers,
        CommonCFeature::AnonymousMembers,
    ])
}

fn record_field(name: &str, ty: starlight_compiler::hir::TypeId) -> RecordField {
    RecordField {
        name: name.into(),
        ty,
        bit_width: None,
        anonymous: false,
    }
}

fn error_string<T>(result: Result<T, starlight_compiler::error::CompileError>) -> String {
    match result {
        Ok(_) => panic!("expected compilation to fail"),
        Err(error) => error.to_string(),
    }
}

fn temp_path(ext: &str) -> std::path::PathBuf {
    let id = TEMP_ID.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "starlight-common-c-records-{}-{id}.{ext}",
        std::process::id()
    ))
}

fn run_starlight(source: &str, config: CompilerConfig) -> i32 {
    let asm = compile_to_asm_with_config(source, config).unwrap();
    let asm_path = temp_path("s");
    let bin_path = temp_path("bin");
    std::fs::write(&asm_path, asm).unwrap();
    let status = Command::new("riscv64-linux-gnu-gcc")
        .arg("-static")
        .arg(&asm_path)
        .arg("-o")
        .arg(&bin_path)
        .status()
        .unwrap();
    assert!(status.success(), "failed to link generated assembly");
    let status = Command::new("/usr/bin/qemu-riscv64")
        .arg(&bin_path)
        .status()
        .unwrap();
    let _ = std::fs::remove_file(&asm_path);
    let _ = std::fs::remove_file(&bin_path);
    status.code().unwrap_or(-1)
}

fn run_starlight_with_c_harness(
    starlight_source: &str,
    harness_source: &str,
    config: CompilerConfig,
) -> i32 {
    let asm = compile_to_asm_with_config(starlight_source, config).unwrap();
    let asm_path = temp_path("s");
    let harness_path = temp_path("c");
    let bin_path = temp_path("harness-bin");
    std::fs::write(&asm_path, asm).unwrap();
    std::fs::write(&harness_path, harness_source).unwrap();
    let output = Command::new("riscv64-linux-gnu-gcc")
        .arg("-std=gnu11")
        .arg("-static")
        .arg(&asm_path)
        .arg(&harness_path)
        .arg("-o")
        .arg(&bin_path)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "failed to link generated assembly with C harness:\n{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let status = Command::new("/usr/bin/qemu-riscv64")
        .arg(&bin_path)
        .status()
        .unwrap();
    let _ = std::fs::remove_file(&asm_path);
    let _ = std::fs::remove_file(&harness_path);
    let _ = std::fs::remove_file(&bin_path);
    status.code().unwrap_or(-1)
}

fn run_gcc(source: &str) -> i32 {
    let source_path = temp_path("c");
    let bin_path = temp_path("gcc-bin");
    std::fs::write(&source_path, source).unwrap();
    let mut gcc = Command::new("riscv64-linux-gnu-gcc");
    gcc.arg("-std=gnu11")
        .arg("-static")
        .arg(&source_path)
        .arg("-o")
        .arg(&bin_path);
    let output = gcc.output().unwrap();
    assert!(
        output.status.success(),
        "GCC failed:\n{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let status = Command::new("/usr/bin/qemu-riscv64")
        .arg(&bin_path)
        .status()
        .unwrap();
    let _ = std::fs::remove_file(&source_path);
    let _ = std::fs::remove_file(&bin_path);
    status.code().unwrap_or(-1)
}

fn assert_starlight_matches_gcc(source: &str, config: CompilerConfig) {
    let starlight = run_starlight(source, config);
    let gcc = run_gcc(source);
    assert_eq!(starlight, gcc, "source:\n{source}");
}

#[test]
fn struct_feature_is_default_off() {
    let error = error_string(build_typed_hir_with_config(
        "struct S { int x; }; int main(void) { return 0; }",
        CompilerConfig::new().with_language_profile(LanguageProfile::CommonC),
    ));

    assert!(error.contains("struct type"), "{error}");
    assert!(error.contains("structs"), "{error}");
}

#[test]
fn data_layout_computes_struct_and_union_offsets() {
    let mut types = TypeContext::new();
    let ptr = types.pointer_to(types.i32()).unwrap();
    let structure = types
        .record(
            RecordKind::Struct,
            Some("S".into()),
            Some(vec![
                record_field("a", types.i32()),
                record_field("p", ptr),
                record_field("b", types.f32()),
            ]),
        )
        .unwrap();
    let union = types
        .record(
            RecordKind::Union,
            Some("U".into()),
            Some(vec![record_field("a", types.i32()), record_field("p", ptr)]),
        )
        .unwrap();

    let layout = DataLayout::rv64_lp64d()
        .record_layout(&types, structure)
        .unwrap();
    assert_eq!(layout.object.size, 24);
    assert_eq!(layout.object.align, 8);
    assert_eq!(
        layout
            .fields
            .iter()
            .map(|field| field.offset)
            .collect::<Vec<_>>(),
        vec![0, 8, 16]
    );

    let layout = DataLayout::rv64_lp64d()
        .record_layout(&types, union)
        .unwrap();
    assert_eq!(layout.object.size, 8);
    assert_eq!(layout.object.align, 8);
    assert!(layout.fields.iter().all(|field| field.offset == 0));
}

#[test]
fn struct_member_load_store_reaches_codegen() {
    assert_starlight_matches_gcc(
        r#"
        struct Pair { int x; int y; };
        int main(void) {
            struct Pair p;
            p.x = 10;
            p.y = 32;
            return p.x + p.y;
        }
        "#,
        records_config(),
    );
}

#[test]
fn nested_record_member_access_reaches_codegen() {
    assert_starlight_matches_gcc(
        r#"
        struct Inner { int v; };
        struct Outer { int pad; struct Inner inner; };
        int main(void) {
            struct Outer o;
            o.inner.v = 9;
            return o.inner.v;
        }
        "#,
        records_config(),
    );
}

#[test]
fn array_record_member_access_reaches_codegen() {
    assert_starlight_matches_gcc(
        r#"
        struct S { int a[2]; int z; };
        int main(void) {
            struct S s;
            s.a[0] = 4;
            s.a[1] = 8;
            s.z = 3;
            return s.a[0] + s.a[1] + s.z;
        }
        "#,
        records_config(),
    );
}

#[test]
fn pointer_member_function_body_reaches_codegen() {
    let asm = compile_to_asm_with_config(
        r#"
        struct Node { int value; };
        int get(struct Node *node) { return node->value; }
        int main(void) { return 0; }
        "#,
        records_config(),
    )
    .unwrap();

    assert!(asm.contains(".globl get"), "{asm}");
}

#[test]
fn pointer_valued_member_chain_loads_pointer_then_pointee() {
    let source = r#"
        struct Node { int value; struct Node *next; };
        int get(struct Node *node) { return node->next->value; }
        int main(void) { return 0; }
    "#;
    let mir = compile_to_mir_dump_with_config(source, records_config()).unwrap();
    assert!(
        mir.contains("load_ptr.i32"),
        "pointer field chain must materialize the intermediate pointer:\n{mir}"
    );

    let asm = compile_to_asm_with_config(source, records_config()).unwrap();
    assert!(
        asm.contains("\tld ") && asm.contains("\tlw "),
        "pointer field chain must use a pointer-width load before the final int load:\n{asm}"
    );
}

#[test]
fn pointer_valued_member_assignment_stores_pointer_width_and_reads_through() {
    let starlight_source = r#"
        struct Node { int value; struct Node *next; };
        int link_nodes(struct Node *a, struct Node *b) {
            a->next = b;
            return a->next->value;
        }
    "#;

    let mir = compile_to_mir_dump_with_config(starlight_source, records_config()).unwrap();
    assert!(
        mir.contains("store_ptr.i32"),
        "pointer field assignment must use the explicit pointer store path:\n{mir}"
    );
    assert!(
        mir.contains(".ptr.i32"),
        "pointer field assignment destination must preserve pointer-slot type:\n{mir}"
    );

    let asm = compile_to_asm_with_config(starlight_source, records_config()).unwrap();
    assert!(
        asm.contains("\tsd "),
        "pointer field assignment must lower to an RV64 pointer-width store:\n{asm}"
    );

    let harness = r#"
        struct Node { int value; struct Node *next; };
        int link_nodes(struct Node *a, struct Node *b);
        int main(void) {
            struct Node a = { 5, 0 };
            struct Node b = { 37, 0 };
            int got = link_nodes(&a, &b);
            return got + a.next->value;
        }
    "#;
    assert_eq!(
        run_starlight_with_c_harness(starlight_source, harness, records_config()),
        74
    );
}

#[test]
fn pointer_load_store_verifier_rejects_i32_slots() {
    let source = r#"
        struct Node { int value; struct Node *next; };
        int link_nodes(struct Node *a, struct Node *b) {
            int bias = 1;
            a->next = b;
            return bias + a->next->value;
        }
    "#;
    let program = build_mir_with_config(source, records_config()).unwrap();
    verify_mir_program(&program).unwrap();

    let function = program.functions.iter().next().unwrap();
    let i32_local = function
        .locals
        .iter()
        .find_map(|(local, decl)| (decl.ty == MirType::I32).then_some(local))
        .unwrap();

    let mut store_program = program.clone();
    let mut patched = false;
    for function in &mut store_program.functions {
        for (_, block) in function.blocks.iter_mut() {
            for statement in &mut block.statements {
                if let Statement::StorePointer { place, .. } = statement {
                    *place = Place::Local(i32_local);
                    patched = true;
                    break;
                }
            }
            if patched {
                break;
            }
        }
        if patched {
            break;
        }
    }
    assert!(patched, "test fixture must contain a pointer store");
    let store_error = verify_mir_program(&store_program)
        .err()
        .map(|error| error.to_string())
        .unwrap_or_default();
    assert!(
        store_error.contains("pointer store destination type mismatch"),
        "{store_error}"
    );

    let mut load_program = program.clone();
    let mut patched = false;
    for function in &mut load_program.functions {
        for (_, block) in function.blocks.iter_mut() {
            for statement in &mut block.statements {
                if let Statement::Assign {
                    rvalue: Rvalue::LoadPointer { place, .. },
                    ..
                } = statement
                {
                    *place = Place::Local(i32_local);
                    patched = true;
                    break;
                }
            }
            if patched {
                break;
            }
        }
        if patched {
            break;
        }
    }
    assert!(patched, "test fixture must contain a pointer load");
    let load_error = verify_mir_program(&load_program)
        .err()
        .map(|error| error.to_string())
        .unwrap_or_default();
    assert!(
        load_error.contains("pointer load source type mismatch"),
        "{load_error}"
    );

    let ssa = starlight_compiler::mir::ssa::build_ssa(&program).unwrap();
    starlight_compiler::mir::ssa::verify_mir_ssa_program(&ssa).unwrap();
    let i32_memory = ssa
        .functions
        .iter()
        .next()
        .and_then(|function| {
            function
                .memory_objects
                .iter()
                .find_map(|(object, decl)| (decl.ty == MirType::I32).then_some(object))
        })
        .unwrap();

    let mut ssa_store = ssa.clone();
    let mut patched = false;
    for function in &mut ssa_store.functions {
        for (_, block) in function.blocks.iter_mut() {
            for statement in &mut block.statements {
                if let starlight_compiler::mir::ssa::MirSsaStatement::StorePointer {
                    place, ..
                } = statement
                {
                    *place = starlight_compiler::mir::ssa::MirSsaPlace::Memory(i32_memory);
                    patched = true;
                    break;
                }
            }
            if patched {
                break;
            }
        }
        if patched {
            break;
        }
    }
    assert!(patched, "SSA fixture must contain a pointer store");
    let ssa_store_error = starlight_compiler::mir::ssa::verify_mir_ssa_program(&ssa_store)
        .err()
        .map(|error| error.to_string())
        .unwrap_or_default();
    assert!(
        ssa_store_error.contains("pointer store destination type mismatch"),
        "{ssa_store_error}"
    );

    let mut ssa_load = ssa.clone();
    let mut patched = false;
    for function in &mut ssa_load.functions {
        for (_, block) in function.blocks.iter_mut() {
            for statement in &mut block.statements {
                if let starlight_compiler::mir::ssa::MirSsaStatement::Assign {
                    rvalue: starlight_compiler::mir::ssa::MirSsaRvalue::LoadPointer { place, .. },
                    ..
                } = statement
                {
                    *place = starlight_compiler::mir::ssa::MirSsaPlace::Memory(i32_memory);
                    patched = true;
                    break;
                }
            }
            if patched {
                break;
            }
        }
        if patched {
            break;
        }
    }
    assert!(patched, "SSA fixture must contain a pointer load");
    let ssa_load_error = starlight_compiler::mir::ssa::verify_mir_ssa_program(&ssa_load)
        .err()
        .map(|error| error.to_string())
        .unwrap_or_default();
    assert!(
        ssa_load_error.contains("pointer load source type mismatch"),
        "{ssa_load_error}"
    );

    let lir = starlight_compiler::lir::lower_mir_ssa_to_lir(&ssa).unwrap();
    starlight_compiler::lir::verify_lir_program(&lir).unwrap();
    let i32_lir_place = lir
        .functions
        .iter()
        .next()
        .and_then(|function| {
            function
                .vregs
                .iter()
                .find_map(|(vreg, decl)| {
                    (decl.ty == MirType::I32)
                        .then_some(starlight_compiler::lir::LirPlace::VReg(vreg))
                })
                .or_else(|| {
                    function.frame_objects.iter().find_map(|(object, decl)| {
                        (decl.ty == MirType::I32)
                            .then_some(starlight_compiler::lir::LirPlace::FrameObject(object))
                    })
                })
        })
        .unwrap();

    let mut lir_store = lir.clone();
    let mut patched = false;
    for function in &mut lir_store.functions {
        for (_, block) in function.blocks.iter_mut() {
            for statement in &mut block.statements {
                if let starlight_compiler::lir::LirStatement::StorePointer { place, .. } = statement
                {
                    *place = i32_lir_place.clone();
                    patched = true;
                    break;
                }
            }
            if patched {
                break;
            }
        }
        if patched {
            break;
        }
    }
    assert!(patched, "LIR fixture must contain a pointer store");
    let lir_store_error = starlight_compiler::lir::verify_lir_program(&lir_store)
        .err()
        .map(|error| error.to_string())
        .unwrap_or_default();
    assert!(
        lir_store_error.contains("pointer store destination type mismatch"),
        "{lir_store_error}"
    );

    let mut lir_load = lir;
    let mut patched = false;
    for function in &mut lir_load.functions {
        for (_, block) in function.blocks.iter_mut() {
            for statement in &mut block.statements {
                if let starlight_compiler::lir::LirStatement::Assign {
                    rvalue: starlight_compiler::lir::LirRvalue::LoadPointer { place, .. },
                    ..
                } = statement
                {
                    *place = i32_lir_place.clone();
                    patched = true;
                    break;
                }
            }
            if patched {
                break;
            }
        }
        if patched {
            break;
        }
    }
    assert!(patched, "LIR fixture must contain a pointer load");
    let lir_load_error = starlight_compiler::lir::verify_lir_program(&lir_load)
        .err()
        .map(|error| error.to_string())
        .unwrap_or_default();
    assert!(
        lir_load_error.contains("pointer load source type mismatch"),
        "{lir_load_error}"
    );
}

#[test]
fn pointer_valued_member_assignment_rejects_untyped_and_incompatible_rhs() {
    let integer_error = error_string(build_typed_hir_with_config(
        r#"
        struct Node { int value; struct Node *next; };
        int bad(struct Node *a) {
            a->next = 1;
            return 0;
        }
        "#,
        records_config(),
    ));
    assert!(
        integer_error.contains("typed record pointer value"),
        "{integer_error}"
    );
    let null_error = error_string(build_typed_hir_with_config(
        r#"
        struct Node { int value; struct Node *next; };
        int bad(struct Node *a) {
            a->next = 0;
            return 0;
        }
        "#,
        records_config(),
    ));
    assert!(
        null_error.contains("typed record pointer value"),
        "{null_error}"
    );

    let mismatch_error = error_string(build_typed_hir_with_config(
        r#"
        struct A { int x; struct A *next; };
        struct B { int x; };
        int bad(struct A *a, struct B *b) {
            a->next = b;
            return 0;
        }
        "#,
        records_config(),
    ));
    assert!(
        mismatch_error.contains("incompatible CommonC record pointer assignment"),
        "{mismatch_error}"
    );
}

#[test]
fn tag_namespace_is_separate_from_ordinary_names() {
    build_typed_hir_with_config(
        r#"
        typedef int S;
        struct S { int x; };
        int main(void) {
            S scalar = 5;
            struct S record;
            record.x = scalar;
            return record.x;
        }
        "#,
        records_config(),
    )
    .unwrap();
}

#[test]
fn forward_declaration_then_definition_allows_record_pointer_member_access() {
    let asm = compile_to_asm_with_config(
        r#"
        struct Node;
        struct Node { int value; };
        int get(struct Node *node) { return node->value; }
        int main(void) { return 0; }
        "#,
        records_config(),
    )
    .unwrap();

    assert!(asm.contains(".globl get"), "{asm}");
}

#[test]
fn record_pointer_function_compatibility_uses_canonical_common_c_type() {
    let error = error_string(build_typed_hir_with_config(
        r#"
        struct A { int x; };
        struct B { int x; };
        int f(struct A *a);
        int f(struct B *b);
        int main(void) { return 0; }
        "#,
        records_config(),
    ));
    assert!(
        error.contains("incompatible function declaration"),
        "{error}"
    );

    build_typed_hir_with_config(
        r#"
        struct A;
        int f(struct A *a);
        struct A { int x; };
        int f(struct A *a) { return a->x; }
        int main(void) { return 0; }
        "#,
        records_config(),
    )
    .unwrap();
}

#[test]
fn completed_record_pointer_binds_original_scoped_tag_not_shadow_name() {
    build_typed_hir_with_config(
        r#"
        struct Node;
        struct Node { int value; };
        int get(struct Node *node) {
            {
                struct Node { int wrong; };
                return node->value;
            }
        }
        int main(void) { return 0; }
        "#,
        records_config(),
    )
    .unwrap();
}

#[test]
fn enum_variants_are_integer_constants() {
    assert_starlight_matches_gcc(
        "enum E { A = 3, B, C = A + B }; int main(void) { return C; }",
        records_config(),
    );
}

#[test]
fn enum_auto_increment_overflow_is_rejected_without_wrapping() {
    build_typed_hir_with_config(
        "enum E { A = 2147483647 }; int main(void) { return 0; }",
        records_config(),
    )
    .unwrap();

    let error = error_string(build_typed_hir_with_config(
        "enum E { A = 2147483647, B }; int main(void) { return 0; }",
        records_config(),
    ));
    assert!(error.contains("signed int ABI range"), "{error}");
}

#[test]
fn explicit_enum_values_are_checked_before_storing_current_int_abi() {
    for source in [
        "enum E { A = 2147483648 }; int main(void) { return 0; }",
        "enum E { A = -2147483649 }; int main(void) { return 0; }",
        "enum E { A = 2147483647 + 1 }; int main(void) { return 0; }",
        "enum E { A = 1 << 31 }; int main(void) { return 0; }",
    ] {
        let error = error_string(build_typed_hir_with_config(source, records_config()));
        assert!(error.contains("signed int ABI range"), "{error}");
    }

    build_typed_hir_with_config(
        "enum E { A = 1 << 30 }; int main(void) { return A == 1073741824; }",
        records_config(),
    )
    .unwrap();

    for source in [
        "enum E { A = 1 << -1 }; int main(void) { return 0; }",
        "enum E { A = 1 << 32 }; int main(void) { return 0; }",
    ] {
        let error = error_string(build_typed_hir_with_config(source, records_config()));
        assert!(error.contains("between 0 and 31"), "{error}");
    }
}

#[test]
fn enum_tag_definition_shadows_only_in_current_scope() {
    assert_starlight_matches_gcc(
        r#"
        enum E { A = 1 };
        int main(void) {
            int value = A;
            {
                enum E { A = 2 };
                value = value + A * 10;
            }
            return value;
        }
        "#,
        records_config(),
    );
}

#[test]
fn aggregate_by_value_parameter_and_return_fail_closed() {
    let param_error = error_string(build_typed_hir_with_config(
        "struct S { int x; }; int f(struct S s) { return s.x; } int main(void) { return 0; }",
        records_config(),
    ));
    assert!(
        param_error.contains("aggregate parameter type"),
        "{param_error}"
    );
    assert!(param_error.contains("psABI"), "{param_error}");

    let ret_error = error_string(build_typed_hir_with_config(
        "struct S { int x; }; struct S f(void); int main(void) { return 0; }",
        records_config(),
    ));
    assert!(ret_error.contains("aggregate return type"), "{ret_error}");
    assert!(ret_error.contains("psABI"), "{ret_error}");
}

#[test]
fn record_extensions_are_independently_gated() {
    let bitfield_gate = error_string(build_typed_hir_with_config(
        "struct S { int x:3; }; int main() { return 0; }",
        records_config(),
    ));
    assert!(bitfield_gate.contains("bit-fields"), "{bitfield_gate}");

    let fam_gate = error_string(build_typed_hir_with_config(
        "struct S { int len; int data[]; }; int main(void) { return 0; }",
        records_config(),
    ));
    assert!(fam_gate.contains("flexible-array-members"), "{fam_gate}");

    let designated_gate = error_string(build_typed_hir_with_config(
        "struct S { int x; }; struct S s = { .x = 1 }; int main(void) { return 0; }",
        records_config(),
    ));
    assert!(
        designated_gate.contains("designated-initializers"),
        "{designated_gate}"
    );

    let anonymous_gate = error_string(build_typed_hir_with_config(
        "struct Outer { union { int x; }; int y; }; int main(void) { return 0; }",
        records_config(),
    ));
    assert!(
        anonymous_gate.contains("anonymous-members"),
        "{anonymous_gate}"
    );
}

#[test]
fn bitfield_layout_and_member_access_reach_codegen() {
    assert_starlight_matches_gcc(
        r#"
        struct Flags { int a:3; int b:5; int c; };
        int main(void) {
            struct Flags f = { .b = 31, .a = 5, .c = 7 };
            f.a = 6;
            return f.a + f.b + f.c;
        }
        "#,
        records_extension_config(),
    );
}

#[test]
fn flexible_array_member_has_zero_size_tail_layout() {
    build_typed_hir_with_config(
        "struct Packet { int len; int data[]; }; int main(void) { struct Packet p; p.len = 4; return p.len; }",
        records_extension_config(),
    )
    .unwrap();

    let mut types = TypeContext::new();
    let fam = types.incomplete_array_of(types.i32()).unwrap();
    let packet = types
        .record(
            RecordKind::Struct,
            Some("Packet".into()),
            Some(vec![
                record_field("len", types.i32()),
                record_field("data", fam),
            ]),
        )
        .unwrap();
    let layout = DataLayout::rv64_lp64d()
        .record_layout(&types, packet)
        .unwrap();
    assert_eq!(layout.object.size, 4);
    assert_eq!(layout.fields[1].offset, 4);
    assert!(layout.fields[1].flexible_array_member);
}

#[test]
fn designated_initializers_map_to_member_offsets() {
    assert_starlight_matches_gcc(
        r#"
        struct Pair { int x; int y; };
        int main(void) {
            struct Pair p = { .y = 32, .x = 10 };
            return p.x + p.y;
        }
        "#,
        records_extension_config(),
    );
}

#[test]
fn mixed_designated_then_positional_initializer_advances_after_designator() {
    assert_starlight_matches_gcc(
        r#"
        struct Triple { int x; int y; int z; };
        int main(void) {
            struct Triple t = { .y = 2, 3 };
            return t.x + t.y + t.z * 10;
        }
        "#,
        records_extension_config(),
    );
}

#[test]
fn promoted_anonymous_designator_advances_after_top_level_container() {
    assert_starlight_matches_gcc(
        r#"
        struct Outer { union { int x; int y; }; int z; };
        int main(void) {
            struct Outer o = { .x = 2, 3 };
            return o.y + o.z * 10;
        }
        "#,
        records_extension_config(),
    );
}

#[test]
fn anonymous_members_are_promoted_and_ambiguous_lookup_is_rejected() {
    assert_starlight_matches_gcc(
        r#"
        struct Outer { union { int x; int y; }; int z; };
        int main(void) {
            struct Outer o;
            o.x = 12;
            o.z = 3;
            return o.y + o.z;
        }
        "#,
        records_extension_config(),
    );

    let error = error_string(build_typed_hir_with_config(
        r#"
        struct Bad {
            struct { int x; };
            union { int x; };
        };
        int main(void) { struct Bad b; return b.x; }
        "#,
        records_extension_config(),
    ));
    assert!(error.contains("ambiguous"), "{error}");
}

#[test]
fn record_extension_edge_cases_are_rejected() {
    let bitfield_width = error_string(build_typed_hir_with_config(
        "struct S { int x:33; }; int main(void) { return 0; }",
        records_extension_config(),
    ));
    assert!(bitfield_width.contains("1..32"), "{bitfield_width}");

    let fam_position = error_string(build_typed_hir_with_config(
        "struct S { int data[]; int len; }; int main(void) { return 0; }",
        records_extension_config(),
    ));
    assert!(fam_position.contains("last member"), "{fam_position}");

    let fam_init = error_string(build_typed_hir_with_config(
        "struct S { int len; int data[]; }; struct S s = { .data = 1 }; int main(void) { return 0; }",
        records_extension_config(),
    ));
    assert!(
        fam_init.contains("incomplete") || fam_init.contains("flexible"),
        "{fam_init}"
    );
}
