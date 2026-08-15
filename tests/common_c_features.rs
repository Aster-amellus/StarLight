use std::str::FromStr;

use starlight_compiler::frontend::features::{
    CommonCFeature, CommonCFeatureParseError, CommonCFeatureSet,
};
use starlight_compiler::{CompilerConfig, LanguageProfile, build_typed_hir_with_config};

#[test]
fn default_feature_set_is_empty() {
    let set = CommonCFeatureSet::default();

    assert_eq!(set, CommonCFeatureSet::empty());
    assert!(set.list().is_empty());
    assert!(!set.contains(CommonCFeature::Typedefs));
    assert_eq!(set.to_string(), "");
}

#[test]
fn single_features_can_be_enabled_and_listed_in_stable_order() {
    let set = CommonCFeatureSet::empty()
        .with(CommonCFeature::FunctionPointers)
        .with(CommonCFeature::Typedefs)
        .with(CommonCFeature::Structs);

    assert!(set.contains(CommonCFeature::Typedefs));
    assert!(set.contains(CommonCFeature::Structs));
    assert!(set.contains(CommonCFeature::FunctionPointers));
    assert_eq!(
        set.list(),
        [
            CommonCFeature::Typedefs,
            CommonCFeature::Structs,
            CommonCFeature::FunctionPointers
        ]
    );
    assert_eq!(set.to_string(), "typedefs,structs,function-pointers");
}

#[test]
fn csv_parser_accepts_stable_names_and_trims_whitespace() {
    let set = match CommonCFeatureSet::from_str(" typedefs, structs , function-pointers ") {
        Ok(set) => set,
        Err(error) => panic!("valid feature list rejected: {error}"),
    };

    assert_eq!(
        set,
        CommonCFeatureSet::empty()
            .with(CommonCFeature::Typedefs)
            .with(CommonCFeature::Structs)
            .with(CommonCFeature::FunctionPointers)
    );
    assert_eq!(set.to_string(), "typedefs,structs,function-pointers");
}

#[test]
fn parser_accepts_exact_presets_only() {
    assert_eq!(
        CommonCFeatureSet::from_str("types"),
        Ok(CommonCFeatureSet::all_types())
    );
    assert_eq!(
        CommonCFeatureSet::from_str(" all "),
        Ok(CommonCFeatureSet::all_supported())
    );
    assert!(CommonCFeatureSet::all_supported().contains(CommonCFeature::DesignatedInitializers));
    assert_eq!(
        CommonCFeatureSet::from_str("types,typedefs"),
        Err(CommonCFeatureParseError::ReservedPreset {
            name: "types".into()
        })
    );
    assert_eq!(
        CommonCFeatureSet::from_str("typedefs,all"),
        Err(CommonCFeatureParseError::ReservedPreset { name: "all".into() })
    );
}

#[test]
fn parser_reports_unknown_duplicate_and_empty_items_precisely() {
    assert_eq!(
        CommonCFeatureSet::from_str("typedefs,records"),
        Err(CommonCFeatureParseError::UnknownFeature {
            name: "records".into()
        })
    );
    assert_eq!(
        CommonCFeatureSet::from_str("typedefs,typedefs"),
        Err(CommonCFeatureParseError::DuplicateFeature {
            name: "typedefs".into()
        })
    );
    assert_eq!(
        CommonCFeatureSet::from_str("typedefs,,structs"),
        Err(CommonCFeatureParseError::EmptyFeature { index: 1 })
    );
}

#[test]
fn csv_parser_validates_dependencies() {
    assert_eq!(
        CommonCFeatureSet::from_str("bit-fields"),
        Err(CommonCFeatureParseError::MissingDependency {
            feature: CommonCFeature::BitFields,
            requires_any: vec![CommonCFeature::Structs, CommonCFeature::Unions]
        })
    );
    assert_eq!(
        CommonCFeatureSet::from_str("structs,bit-fields"),
        Ok(CommonCFeatureSet::empty()
            .with(CommonCFeature::Structs)
            .with(CommonCFeature::BitFields))
    );
}

#[test]
fn type_preset_excludes_non_type_initialization_syntax() {
    let set = CommonCFeatureSet::all_types();

    for feature in [
        CommonCFeature::Typedefs,
        CommonCFeature::Structs,
        CommonCFeature::Unions,
        CommonCFeature::Enums,
        CommonCFeature::BitFields,
        CommonCFeature::FlexibleArrayMembers,
        CommonCFeature::AnonymousMembers,
        CommonCFeature::FunctionPointers,
    ] {
        assert!(set.contains(feature), "{feature} not present");
    }
    assert!(!set.contains(CommonCFeature::DesignatedInitializers));
    assert!(set.validate_dependencies().is_ok());
}

#[test]
fn dependency_validation_is_fail_closed() {
    assert_eq!(
        CommonCFeatureSet::empty()
            .with(CommonCFeature::BitFields)
            .validate_dependencies(),
        Err(CommonCFeatureParseError::MissingDependency {
            feature: CommonCFeature::BitFields,
            requires_any: vec![CommonCFeature::Structs, CommonCFeature::Unions]
        })
    );
    assert!(
        CommonCFeatureSet::empty()
            .with(CommonCFeature::BitFields)
            .with(CommonCFeature::Structs)
            .validate_dependencies()
            .is_ok()
    );
    assert!(
        CommonCFeatureSet::empty()
            .with(CommonCFeature::AnonymousMembers)
            .with(CommonCFeature::Unions)
            .validate_dependencies()
            .is_ok()
    );
    assert_eq!(
        CommonCFeatureSet::empty()
            .with(CommonCFeature::FlexibleArrayMembers)
            .with(CommonCFeature::Unions)
            .validate_dependencies(),
        Err(CommonCFeatureParseError::MissingDependency {
            feature: CommonCFeature::FlexibleArrayMembers,
            requires_any: vec![CommonCFeature::Structs]
        })
    );
}

#[test]
fn compiler_config_rejects_features_outside_common_c() {
    let config = CompilerConfig::new()
        .with_common_c_features(CommonCFeatureSet::empty().with(CommonCFeature::Typedefs));
    let error = build_typed_hir_with_config("int main() { return 0; }", config)
        .expect_err("SysY unexpectedly accepted CommonC features");

    assert!(
        error.to_string().contains("CommonC language profile"),
        "{error}"
    );
}

#[test]
fn compiler_config_revalidates_programmatic_feature_dependencies() {
    let config = CompilerConfig::new()
        .with_language_profile(LanguageProfile::CommonC)
        .with_common_c_features(CommonCFeatureSet::empty().with(CommonCFeature::BitFields));
    let error = build_typed_hir_with_config("int main() { return 0; }", config)
        .expect_err("invalid CommonC feature dependency was accepted");

    assert!(error.to_string().contains("bit-fields"), "{error}");
    assert!(error.to_string().contains("structs"), "{error}");
}
