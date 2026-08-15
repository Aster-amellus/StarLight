use starlight_compiler::build_typed_hir;
use starlight_compiler::hir::{
    DataLayout, SymbolKind, TypeContext, TypeContextError, TypeDef, TypeLayoutError,
};

fn must<T, E: std::fmt::Display>(result: Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("{error}"),
    }
}

#[test]
fn rv64_scalar_and_pointer_layouts_are_fixed() {
    let mut types = TypeContext::new();
    let layout = DataLayout::rv64_lp64d();

    assert_eq!(
        layout.object_layout(&types, types.i32()),
        Ok((4_u64, 4_u64).into())
    );
    assert_eq!(
        layout.object_layout(&types, types.f32()),
        Ok((4_u64, 4_u64).into())
    );

    let ptr = must(types.pointer_to(types.i32()));
    assert_eq!(layout.object_layout(&types, ptr), Ok((8_u64, 8_u64).into()));
}

#[test]
fn arrays_use_checked_rv64_object_layout() {
    let mut types = TypeContext::new();
    let layout = DataLayout::rv64_lp64d();
    let row = must(types.array_of(types.i32(), 3));
    let matrix = must(types.array_of(row, 5));

    assert_eq!(
        layout.object_layout(&types, row),
        Ok((12_u64, 4_u64).into())
    );
    assert_eq!(
        layout.object_layout(&types, matrix),
        Ok((60_u64, 4_u64).into())
    );

    let huge = must(types.array_of(types.i32(), u64::MAX));
    assert_eq!(
        layout.object_layout(&types, huge),
        Err(TypeLayoutError::SizeOverflow)
    );
}

#[test]
fn incomplete_array_has_no_object_layout() {
    let mut types = TypeContext::new();
    let layout = DataLayout::rv64_lp64d();
    let incomplete = must(types.incomplete_array_of(types.i32()));

    assert_eq!(types.display(incomplete).to_string(), "[i32; ?]");
    assert_eq!(
        layout.object_layout(&types, incomplete),
        Err(TypeLayoutError::IncompleteObject {
            ty: "[i32; ?]".into()
        })
    );
}

#[test]
fn void_and_function_have_no_object_layout() {
    let mut types = TypeContext::new();
    let layout = DataLayout::rv64_lp64d();
    let i32_ty = types.i32();
    let f32_ty = types.f32();
    let f32_pointer = must(types.pointer_to(f32_ty));
    let function = must(types.function(i32_ty, [i32_ty, f32_pointer]));

    assert_eq!(
        layout.object_layout(&types, types.void()),
        Err(TypeLayoutError::NotObject { ty: "void".into() })
    );
    assert_eq!(
        layout.object_layout(&types, function),
        Err(TypeLayoutError::NotObject {
            ty: "fn(i32, *f32) -> i32".into()
        })
    );
}

#[test]
fn function_type_distinguishes_unspecified_prototype_and_variadic() {
    let mut types = TypeContext::new();
    let i32_ty = types.i32();
    let unspecified = must(types.function_unspecified(i32_ty));
    let prototype = must(types.function(i32_ty, []));
    let variadic = must(types.function_variadic(i32_ty, [i32_ty]));

    assert_ne!(unspecified, prototype);
    assert_ne!(prototype, variadic);
    assert_eq!(types.display(unspecified).to_string(), "fn(?) -> i32");
    assert_eq!(types.display(prototype).to_string(), "fn() -> i32");
    assert_eq!(types.display(variadic).to_string(), "fn(i32, ...) -> i32");
}

#[test]
fn interning_is_canonical_and_typedef_does_not_create_identity() {
    let mut types = TypeContext::new();
    let i32_alias = must(types.typedef_alias(types.i32()));
    let first = must(types.pointer_to(i32_alias));
    let second = must(types.intern(TypeDef::Pointer(types.i32())));

    assert_eq!(i32_alias, types.i32());
    assert_eq!(first, second);
}

#[test]
fn display_distinguishes_pointer_to_array_from_array_of_pointer() {
    let mut types = TypeContext::new();
    let array = must(types.array_of(types.i32(), 4));
    let pointer_to_array = must(types.pointer_to(array));
    let i32_pointer = must(types.pointer_to(types.i32()));
    let array_of_pointer = must(types.array_of(i32_pointer, 4));

    assert_eq!(types.display(pointer_to_array).to_string(), "*[i32; 4]");
    assert_eq!(types.display(array_of_pointer).to_string(), "[*i32; 4]");
}

#[test]
fn foreign_type_id_is_rejected_by_def_and_layout() {
    let left = TypeContext::new();
    let right = TypeContext::new();
    let layout = DataLayout::rv64_lp64d();

    assert_eq!(left.def(right.i32()), Err(TypeContextError::InvalidType));
    assert_eq!(
        layout.object_layout(&left, right.i32()),
        Err(TypeLayoutError::InvalidType)
    );
}

#[test]
fn public_constructors_reject_foreign_type_ids() {
    let mut left = TypeContext::new();
    let right = TypeContext::new();

    assert_eq!(
        left.pointer_to(right.i32()),
        Err(TypeContextError::InvalidType)
    );
    assert_eq!(
        left.array_of(right.i32(), 4),
        Err(TypeContextError::InvalidType)
    );
    assert_eq!(
        left.function(left.i32(), [right.i32()]),
        Err(TypeContextError::InvalidType)
    );
}

#[test]
fn foreign_id_cannot_alias_same_index_or_create_recursive_shape() {
    let mut left = TypeContext::new();
    let mut right = TypeContext::new();
    let right_pointer = must(right.pointer_to(right.i32()));

    assert_eq!(
        left.intern(TypeDef::Pointer(right_pointer)),
        Err(TypeContextError::InvalidType)
    );
    assert_eq!(left.display(left.i32()).to_string(), "i32");
}

#[test]
fn hir_program_owns_type_context_and_symbol_mapping() {
    let program = match build_typed_hir(
        r#"
        int g[2][3];
        float f(float x, int a[][3]) {
            int local = 1;
            return x + local + a[0][1];
        }
        int main() { return 0; }
        "#,
    ) {
        Ok(program) => program,
        Err(error) => panic!("{error}"),
    };

    for (symbol, _) in program.symbols.iter() {
        assert!(
            program.symbol_type(symbol).is_some(),
            "missing type id for symbol {symbol:?}"
        );
    }

    let type_context = program.type_context();
    let globals = program
        .symbols
        .iter()
        .find(|(_, symbol)| symbol.name == "g")
        .and_then(|(symbol, _)| program.symbol_type(symbol))
        .map(|ty| type_context.display(ty).to_string());
    assert_eq!(globals.as_deref(), Some("[[i32; 3]; 2]"));

    let function = program
        .symbols
        .iter()
        .find(|(_, symbol)| symbol.name == "f")
        .and_then(|(symbol, _)| program.symbol_type(symbol))
        .map(|ty| type_context.display(ty).to_string());
    assert_eq!(function.as_deref(), Some("fn(f32, *[i32; 3]) -> f32"));

    let param = program
        .symbols
        .iter()
        .find(|(_, symbol)| symbol.kind == SymbolKind::Param && symbol.name == "a")
        .and_then(|(symbol, _)| program.symbol_type(symbol))
        .map(|ty| type_context.display(ty).to_string());
    assert_eq!(param.as_deref(), Some("*[i32; 3]"));
}
