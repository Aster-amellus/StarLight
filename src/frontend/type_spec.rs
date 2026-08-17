use std::collections::BTreeSet;
use std::error::Error;
use std::fmt;
use std::str::FromStr;

use serde::Deserialize;

use crate::fingerprint::{CanonicalWriter, sha256};
use crate::frontend::ast::LanguageProfile;

pub const TYPE_SPEC_SCHEMA_VERSION: u32 = 1;
const MAX_ALIASES: usize = 4096;
const MAX_ALIAS_NAME_BYTES: usize = 1024;
const MAX_TYPE_SPEC_JSON_BYTES: usize = 8 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DraftTypeSpec {
    pub schema_version: Option<u32>,
    pub aliases: Option<Vec<DraftTypeAlias>>,
}

impl DraftTypeSpec {
    pub fn from_json(input: &str) -> Result<Self, TypeSpecJsonError> {
        if input.len() > MAX_TYPE_SPEC_JSON_BYTES {
            return Err(TypeSpecJsonError::ResourceLimit {
                bytes: input.len(),
                limit: MAX_TYPE_SPEC_JSON_BYTES,
            });
        }
        serde_json::from_str(input).map_err(TypeSpecJsonError::Syntax)
    }

    pub fn validate(self) -> Result<ExecutableTypeSpec, TypeSpecValidationErrors> {
        validate(self)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DraftTypeAlias {
    pub name: Option<String>,
    pub target: Option<TypeSpecBuiltin>,
    pub binding: Option<TypeAliasBinding>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TypeSpecBuiltin {
    Void,
    Int,
    Float,
    Double,
}

impl TypeSpecBuiltin {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Void => "void",
            Self::Int => "int",
            Self::Float => "float",
            Self::Double => "double",
        }
    }
}

impl fmt::Display for TypeSpecBuiltin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TypeAliasBinding {
    Contextual,
    Reserved,
}

impl TypeAliasBinding {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Contextual => "contextual",
            Self::Reserved => "reserved",
        }
    }
}

impl fmt::Display for TypeAliasBinding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Clone, PartialEq, Eq)]
pub struct ExecutableTypeSpec {
    schema_version: u32,
    aliases: Vec<TypeAlias>,
    normalized_hash: TypeSpecHash,
}

impl fmt::Debug for ExecutableTypeSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExecutableTypeSpec")
            .field("schema_version", &self.schema_version)
            .field("aliases", &self.aliases)
            .field("normalized_hash", &self.normalized_hash)
            .finish()
    }
}

impl ExecutableTypeSpec {
    pub fn builtin() -> Self {
        let mut executable = Self {
            schema_version: TYPE_SPEC_SCHEMA_VERSION,
            aliases: Vec::new(),
            normalized_hash: TypeSpecHash::ZERO,
        };
        executable.normalized_hash = fingerprint(&executable);
        executable
    }

    pub const fn schema_version(&self) -> u32 {
        self.schema_version
    }

    pub fn aliases(&self) -> &[TypeAlias] {
        &self.aliases
    }

    pub fn alias(&self, name: &str) -> Option<&TypeAlias> {
        self.aliases
            .binary_search_by(|alias| alias.name.as_str().cmp(name))
            .ok()
            .map(|index| &self.aliases[index])
    }

    pub const fn normalized_hash(&self) -> TypeSpecHash {
        self.normalized_hash
    }

    pub const fn field_mappings() -> &'static [TypeSpecFieldMapping] {
        FIELD_MAPPINGS
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TypeAlias {
    name: String,
    target: TypeSpecBuiltin,
    binding: TypeAliasBinding,
}

impl TypeAlias {
    pub fn name(&self) -> &str {
        &self.name
    }

    pub const fn target(&self) -> TypeSpecBuiltin {
        self.target
    }

    pub const fn binding(&self) -> TypeAliasBinding {
        self.binding
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TypeSpecHash([u8; 32]);

impl TypeSpecHash {
    const ZERO: Self = Self([0; 32]);

    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    pub fn to_hex(self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut result = String::with_capacity(64);
        for byte in self.0 {
            result.push(HEX[(byte >> 4) as usize] as char);
            result.push(HEX[(byte & 0x0f) as usize] as char);
        }
        result
    }
}

impl fmt::Debug for TypeSpecHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "TypeSpecHash({self})")
    }
}

impl fmt::Display for TypeSpecHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for byte in self.0 {
            write!(f, "{byte:02x}")?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypeSpecValidationIssueKind {
    MissingField,
    UnsupportedSchemaVersion,
    InvalidIdentifier,
    KeywordIdentifier,
    DuplicateAlias,
    ResourceLimit,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypeSpecValidationIssue {
    path: String,
    kind: TypeSpecValidationIssueKind,
    message: String,
}

impl TypeSpecValidationIssue {
    pub fn path(&self) -> &str {
        &self.path
    }

    pub const fn kind(&self) -> TypeSpecValidationIssueKind {
        self.kind
    }

    pub fn message(&self) -> &str {
        &self.message
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypeSpecValidationErrors {
    issues: Vec<TypeSpecValidationIssue>,
}

impl TypeSpecValidationErrors {
    pub fn issues(&self) -> &[TypeSpecValidationIssue] {
        &self.issues
    }

    pub fn has(&self, path: &str, kind: TypeSpecValidationIssueKind) -> bool {
        self.issues
            .iter()
            .any(|issue| issue.path == path && issue.kind == kind)
    }
}

impl fmt::Display for TypeSpecValidationErrors {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (index, issue) in self.issues.iter().enumerate() {
            if index != 0 {
                writeln!(f)?;
            }
            write!(f, "{}: {}", issue.path, issue.message)?;
        }
        Ok(())
    }
}

impl Error for TypeSpecValidationErrors {}

#[derive(Debug)]
pub enum TypeSpecJsonError {
    Syntax(serde_json::Error),
    ResourceLimit { bytes: usize, limit: usize },
}

impl fmt::Display for TypeSpecJsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Syntax(error) => write!(f, "invalid type spec JSON: {error}"),
            Self::ResourceLimit { bytes, limit } => {
                write!(f, "type spec JSON is {bytes} bytes; limit is {limit} bytes")
            }
        }
    }
}

impl Error for TypeSpecJsonError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Syntax(error) => Some(error),
            Self::ResourceLimit { .. } => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TypeSpecFieldMapping {
    pub schema_field: &'static str,
    pub official_spec: Option<&'static str>,
    pub future_spec: &'static str,
    pub explanation: &'static str,
}

const FIELD_MAPPINGS: &[TypeSpecFieldMapping] = &[
    TypeSpecFieldMapping {
        schema_field: "schema_version",
        official_spec: None,
        future_spec: "StarLight source type descriptor version",
        explanation: "Versions the canonical source type form and makes unknown descriptors fail closed.",
    },
    TypeSpecFieldMapping {
        schema_field: "aliases",
        official_spec: Some("C typedef-name spelling and basic type specifiers"),
        future_spec: "Source-language aliases admitted before parsing and lowering",
        explanation: "Maps explicit source names to the only built-in types trusted at this boundary.",
    },
    TypeSpecFieldMapping {
        schema_field: "aliases[].binding",
        official_spec: Some(
            "C lexical distinction between reserved keywords and typedef-name context",
        ),
        future_spec: "Alias binding policy for parser admission",
        explanation: "Keeps contextual aliases distinct from source names that must remain reserved.",
    },
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TypeFeature {
    Aliases,
    ScalarIntegers,
    ScalarFloats,
    RvvVectorIntrinsics,
}

impl TypeFeature {
    const ALL: [Self; 4] = [
        Self::Aliases,
        Self::ScalarIntegers,
        Self::ScalarFloats,
        Self::RvvVectorIntrinsics,
    ];

    const fn bit(self) -> u8 {
        match self {
            Self::Aliases => 1 << 0,
            Self::ScalarIntegers => 1 << 1,
            Self::ScalarFloats => 1 << 2,
            Self::RvvVectorIntrinsics => 1 << 3,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Aliases => "aliases",
            Self::ScalarIntegers => "scalar-integers",
            Self::ScalarFloats => "scalar-floats",
            Self::RvvVectorIntrinsics => "rvv-vector-intrinsics",
        }
    }
}

impl fmt::Display for TypeFeature {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for TypeFeature {
    type Err = TypeFeatureParseError;

    fn from_str(input: &str) -> Result<Self, Self::Err> {
        for feature in TypeFeature::ALL {
            if input == feature.as_str() {
                return Ok(feature);
            }
        }
        Err(TypeFeatureParseError::UnknownFeature { name: input.into() })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TypeFeatureSet {
    bits: u8,
}

impl TypeFeatureSet {
    pub const fn empty() -> Self {
        Self { bits: 0 }
    }

    pub fn all_supported() -> Self {
        let mut set = Self::empty();
        for feature in TypeFeature::ALL {
            set = set.with(feature);
        }
        set
    }

    pub const fn with(mut self, feature: TypeFeature) -> Self {
        self.bits |= feature.bit();
        self
    }

    pub const fn contains(self, feature: TypeFeature) -> bool {
        self.bits & feature.bit() != 0
    }

    pub const fn is_empty(self) -> bool {
        self.bits == 0
    }

    pub fn list(self) -> Vec<TypeFeature> {
        let mut features = Vec::new();
        for feature in TypeFeature::ALL {
            if self.contains(feature) {
                features.push(feature);
            }
        }
        features
    }
}

pub(crate) fn validate_type_configuration(
    profile: LanguageProfile,
    type_features: TypeFeatureSet,
    type_spec: &ExecutableTypeSpec,
) -> Result<(), TypeConfigurationError> {
    if !type_features.is_empty() && !profile.supports_common_c() {
        return Err(TypeConfigurationError::TypeFeaturesRequireCommonC {
            features: type_features,
        });
    }
    if !type_spec.aliases().is_empty() && !type_features.contains(TypeFeature::Aliases) {
        return Err(TypeConfigurationError::AliasesRequireFeature);
    }
    if type_spec
        .aliases()
        .iter()
        .any(|alias| alias.target() == TypeSpecBuiltin::Double)
        && !type_features.contains(TypeFeature::ScalarFloats)
    {
        return Err(TypeConfigurationError::DoubleAliasesRequireScalarFloats);
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TypeConfigurationError {
    TypeFeaturesRequireCommonC { features: TypeFeatureSet },
    AliasesRequireFeature,
    DoubleAliasesRequireScalarFloats,
}

impl fmt::Display for TypeConfigurationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TypeFeaturesRequireCommonC { features } => write!(
                f,
                "type features '{features}' require the CommonC language profile; aliases are only available under CommonC"
            ),
            Self::AliasesRequireFeature => write!(
                f,
                "type aliases in configured aliases require type feature 'aliases'"
            ),
            Self::DoubleAliasesRequireScalarFloats => write!(
                f,
                "configured aliases targeting 'double' require type feature 'scalar-floats'"
            ),
        }
    }
}

impl Error for TypeConfigurationError {}

impl fmt::Display for TypeFeatureSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut first = true;
        for feature in TypeFeature::ALL {
            if !self.contains(feature) {
                continue;
            }
            if first {
                first = false;
            } else {
                f.write_str(",")?;
            }
            f.write_str(feature.as_str())?;
        }
        Ok(())
    }
}

impl FromStr for TypeFeatureSet {
    type Err = TypeFeatureParseError;

    fn from_str(input: &str) -> Result<Self, Self::Err> {
        let trimmed = input.trim();
        if trimmed.is_empty() {
            return Ok(Self::empty());
        }
        if trimmed == "all" {
            return Ok(Self::all_supported());
        }

        let mut set = Self::empty();
        for (index, item) in input.split(',').enumerate() {
            let name = item.trim();
            if name.is_empty() {
                return Err(TypeFeatureParseError::EmptyFeature { index });
            }
            if name == "all" {
                return Err(TypeFeatureParseError::ReservedPreset { name: name.into() });
            }

            let feature = TypeFeature::from_str(name)?;
            if set.contains(feature) {
                return Err(TypeFeatureParseError::DuplicateFeature { name: name.into() });
            }
            set = set.with(feature);
        }
        Ok(set)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TypeFeatureParseError {
    UnknownFeature { name: String },
    DuplicateFeature { name: String },
    EmptyFeature { index: usize },
    ReservedPreset { name: String },
}

impl fmt::Display for TypeFeatureParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownFeature { name } => write!(f, "unknown type feature `{name}`"),
            Self::DuplicateFeature { name } => write!(f, "duplicate type feature `{name}`"),
            Self::EmptyFeature { index } => write!(f, "empty type feature at index {index}"),
            Self::ReservedPreset { name } => {
                write!(f, "type feature preset `{name}` must be used alone")
            }
        }
    }
}

impl Error for TypeFeatureParseError {}

fn validate(draft: DraftTypeSpec) -> Result<ExecutableTypeSpec, TypeSpecValidationErrors> {
    let mut validator = Validator::default();
    validator.require(draft.schema_version.is_some(), "schema_version");
    validator.require(draft.aliases.is_some(), "aliases");

    if let Some(schema_version) = draft.schema_version {
        if schema_version != TYPE_SPEC_SCHEMA_VERSION {
            validator.push(
                "schema_version",
                TypeSpecValidationIssueKind::UnsupportedSchemaVersion,
                format!(
                    "unsupported type spec schema version {schema_version}; expected {TYPE_SPEC_SCHEMA_VERSION}"
                ),
            );
        }
    }

    let DraftTypeSpec {
        schema_version: Some(schema_version),
        aliases: Some(aliases),
    } = draft
    else {
        return Err(validator.finish());
    };

    if aliases.len() > MAX_ALIASES {
        validator.push(
            "aliases",
            TypeSpecValidationIssueKind::ResourceLimit,
            format!("type spec aliases exceed limit {MAX_ALIASES}"),
        );
        return Err(validator.finish());
    }

    let mut seen = BTreeSet::new();
    let mut executable_aliases = Vec::with_capacity(aliases.len().min(MAX_ALIASES));
    for (index, alias) in aliases.into_iter().enumerate() {
        let path = format!("aliases[{index}]");
        validator.require(alias.name.is_some(), format!("{path}.name"));
        validator.require(alias.target.is_some(), format!("{path}.target"));
        validator.require(alias.binding.is_some(), format!("{path}.binding"));

        let DraftTypeAlias {
            name: Some(name),
            target: Some(target),
            binding: Some(binding),
        } = alias
        else {
            continue;
        };

        validate_alias_name(&name, &format!("{path}.name"), &mut validator);
        if !seen.insert(name.clone()) {
            validator.push(
                format!("{path}.name"),
                TypeSpecValidationIssueKind::DuplicateAlias,
                "duplicate type alias is not permitted in an executable type spec",
            );
        }
        executable_aliases.push(TypeAlias {
            name,
            target,
            binding,
        });
    }

    if !validator.is_empty() {
        return Err(validator.finish());
    }

    executable_aliases.sort();
    let mut executable = ExecutableTypeSpec {
        schema_version,
        aliases: executable_aliases,
        normalized_hash: TypeSpecHash::ZERO,
    };
    executable.normalized_hash = fingerprint(&executable);
    Ok(executable)
}

fn validate_alias_name(name: &str, path: &str, validator: &mut Validator) {
    if name.len() > MAX_ALIAS_NAME_BYTES {
        validator.push(
            path,
            TypeSpecValidationIssueKind::ResourceLimit,
            format!("type alias name exceeds {MAX_ALIAS_NAME_BYTES} bytes"),
        );
    }
    if !valid_ascii_identifier(name) {
        validator.push(
            path,
            TypeSpecValidationIssueKind::InvalidIdentifier,
            "type alias name must be a nonempty C ASCII identifier",
        );
    }
    if is_c_keyword(name) {
        validator.push(
            path,
            TypeSpecValidationIssueKind::KeywordIdentifier,
            "type alias name must not be a C keyword or built-in type name",
        );
    }
}

fn valid_ascii_identifier(name: &str) -> bool {
    let mut bytes = name.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    if !matches!(first, b'_' | b'a'..=b'z' | b'A'..=b'Z') {
        return false;
    }
    bytes.all(|byte| matches!(byte, b'_' | b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9'))
}

fn is_c_keyword(name: &str) -> bool {
    matches!(
        name,
        "auto"
            | "break"
            | "case"
            | "char"
            | "const"
            | "continue"
            | "default"
            | "do"
            | "double"
            | "else"
            | "enum"
            | "extern"
            | "float"
            | "for"
            | "goto"
            | "if"
            | "inline"
            | "int"
            | "long"
            | "register"
            | "restrict"
            | "return"
            | "short"
            | "signed"
            | "sizeof"
            | "static"
            | "struct"
            | "switch"
            | "typedef"
            | "union"
            | "unsigned"
            | "void"
            | "volatile"
            | "while"
            | "_Alignas"
            | "_Alignof"
            | "_Atomic"
            | "_Bool"
            | "_Complex"
            | "_Generic"
            | "_Imaginary"
            | "_Noreturn"
            | "_Static_assert"
            | "_Thread_local"
    )
}

fn fingerprint(spec: &ExecutableTypeSpec) -> TypeSpecHash {
    let mut writer = CanonicalWriter::new();
    writer.bytes(b"starlight.type-spec");
    writer.u32(spec.schema_version);
    writer.sequence(&spec.aliases, |writer, alias| {
        writer.string(&alias.name);
        encode_builtin(writer, alias.target);
        encode_binding(writer, alias.binding);
    });
    TypeSpecHash(sha256(&writer.finish()))
}

fn encode_builtin(writer: &mut CanonicalWriter, builtin: TypeSpecBuiltin) {
    writer.u8(match builtin {
        TypeSpecBuiltin::Void => 0,
        TypeSpecBuiltin::Int => 1,
        TypeSpecBuiltin::Float => 2,
        TypeSpecBuiltin::Double => 3,
    });
}

fn encode_binding(writer: &mut CanonicalWriter, binding: TypeAliasBinding) {
    writer.u8(match binding {
        TypeAliasBinding::Contextual => 0,
        TypeAliasBinding::Reserved => 1,
    });
}

fn issue(
    path: impl Into<String>,
    kind: TypeSpecValidationIssueKind,
    message: impl Into<String>,
) -> TypeSpecValidationIssue {
    TypeSpecValidationIssue {
        path: path.into(),
        kind,
        message: message.into(),
    }
}

#[derive(Default)]
struct Validator {
    issues: Vec<TypeSpecValidationIssue>,
}

impl Validator {
    fn require(&mut self, present: bool, path: impl Into<String>) {
        if !present {
            self.push(
                path,
                TypeSpecValidationIssueKind::MissingField,
                "required type spec field is missing",
            );
        }
    }

    fn push(
        &mut self,
        path: impl Into<String>,
        kind: TypeSpecValidationIssueKind,
        message: impl Into<String>,
    ) {
        self.issues.push(issue(path, kind, message));
    }

    fn is_empty(&self) -> bool {
        self.issues.is_empty()
    }

    fn finish(self) -> TypeSpecValidationErrors {
        TypeSpecValidationErrors {
            issues: self.issues,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        DraftTypeSpec, ExecutableTypeSpec, TypeAliasBinding, TypeFeature, TypeFeatureParseError,
        TypeFeatureSet, TypeSpecBuiltin, TypeSpecValidationIssueKind,
    };

    fn valid_json() -> &'static str {
        r#"{
            "schema_version": 1,
            "aliases": [
                { "name": "size_t", "target": "int", "binding": "contextual" },
                { "name": "real32", "target": "float", "binding": "reserved" }
            ]
        }"#
    }

    #[test]
    fn parses_and_validates_schema_one_aliases() {
        let executable = DraftTypeSpec::from_json(valid_json())
            .expect("valid JSON must parse")
            .validate()
            .expect("valid type spec must validate");

        assert_eq!(executable.schema_version(), 1);
        assert_eq!(executable.aliases()[0].name(), "real32");
        assert_eq!(executable.aliases()[0].target(), TypeSpecBuiltin::Float);
        assert_eq!(
            executable.aliases()[0].binding(),
            TypeAliasBinding::Reserved
        );
        assert_eq!(
            executable.alias("size_t").map(|alias| alias.target()),
            Some(TypeSpecBuiltin::Int)
        );
        assert_eq!(super::ExecutableTypeSpec::field_mappings().len(), 3);
    }

    #[test]
    fn parses_double_alias_target() {
        let executable = DraftTypeSpec::from_json(
            r#"{
                "schema_version": 1,
                "aliases": [
                    { "name": "real64", "target": "double", "binding": "contextual" }
                ]
            }"#,
        )
        .expect("double alias JSON must parse")
        .validate()
        .expect("double alias must validate");

        assert_eq!(
            executable.alias("real64").map(|alias| alias.target()),
            Some(TypeSpecBuiltin::Double)
        );
    }

    #[test]
    fn builtin_type_spec_is_empty_and_hash_stable() {
        let left = ExecutableTypeSpec::builtin();
        let right = DraftTypeSpec::from_json(r#"{"schema_version":1,"aliases":[]}"#)
            .expect("builtin JSON must parse")
            .validate()
            .expect("builtin JSON must validate");

        assert_eq!(left.schema_version(), 1);
        assert!(left.aliases().is_empty());
        assert_eq!(left.normalized_hash(), right.normalized_hash());
        assert_eq!(
            left.normalized_hash().to_hex(),
            "33015bcf21be5551629806f94fd979516d72a6443c644dae4262582526e4e0b5"
        );
    }

    #[test]
    fn rejects_unknown_json_fields() {
        let error = DraftTypeSpec::from_json(r#"{"schema_version":1,"aliases":[],"extra":0}"#)
            .expect_err("unknown field must fail closed");

        assert!(error.to_string().contains("unknown field"));
    }

    #[test]
    fn rejects_duplicate_json_fields() {
        let error =
            DraftTypeSpec::from_json(r#"{"schema_version":1,"schema_version":1,"aliases":[]}"#)
                .expect_err("duplicate field must fail closed");

        assert!(error.to_string().contains("duplicate field"));
    }

    #[test]
    fn rejects_oversized_json_input_before_parsing() {
        let oversized = " ".repeat(super::MAX_TYPE_SPEC_JSON_BYTES + 1);
        let error = DraftTypeSpec::from_json(&oversized).expect_err("oversized JSON must fail");

        assert!(error.to_string().contains("limit"));
        assert!(std::error::Error::source(&error).is_none());
    }

    #[test]
    fn rejects_unknown_schema_version() {
        let errors = DraftTypeSpec::from_json(r#"{"schema_version":2,"aliases":[]}"#)
            .expect("JSON must parse")
            .validate()
            .expect_err("unknown schema must fail closed");

        assert!(errors.has(
            "schema_version",
            TypeSpecValidationIssueKind::UnsupportedSchemaVersion
        ));
    }

    #[test]
    fn reports_missing_fields_with_paths() {
        let errors =
            DraftTypeSpec::from_json(r#"{"schema_version":1,"aliases":[{"name":"word"}]}"#)
                .expect("JSON must parse")
                .validate()
                .expect_err("missing alias fields must fail");

        assert!(errors.has(
            "aliases[0].target",
            TypeSpecValidationIssueKind::MissingField
        ));
        assert!(errors.has(
            "aliases[0].binding",
            TypeSpecValidationIssueKind::MissingField
        ));
    }

    #[test]
    fn rejects_invalid_keyword_and_duplicate_aliases() {
        let errors = DraftTypeSpec::from_json(
            r#"{
                "schema_version": 1,
                "aliases": [
                    { "name": "9bad", "target": "int", "binding": "contextual" },
                    { "name": "int", "target": "int", "binding": "contextual" },
                    { "name": "word", "target": "int", "binding": "contextual" },
                    { "name": "word", "target": "float", "binding": "reserved" }
                ]
            }"#,
        )
        .expect("JSON must parse")
        .validate()
        .expect_err("invalid aliases must fail");

        assert!(errors.has(
            "aliases[0].name",
            TypeSpecValidationIssueKind::InvalidIdentifier
        ));
        assert!(errors.has(
            "aliases[1].name",
            TypeSpecValidationIssueKind::KeywordIdentifier
        ));
        assert!(errors.has(
            "aliases[3].name",
            TypeSpecValidationIssueKind::DuplicateAlias
        ));
    }

    #[test]
    fn normalized_hash_is_order_independent() {
        let left = DraftTypeSpec::from_json(
            r#"{
                "schema_version": 1,
                "aliases": [
                    { "name": "b_type", "target": "float", "binding": "reserved" },
                    { "name": "a_type", "target": "int", "binding": "contextual" }
                ]
            }"#,
        )
        .expect("JSON must parse")
        .validate()
        .expect("left spec must validate");
        let right = DraftTypeSpec::from_json(
            r#"{
                "aliases": [
                    { "binding": "contextual", "target": "int", "name": "a_type" },
                    { "binding": "reserved", "target": "float", "name": "b_type" }
                ],
                "schema_version": 1
            }"#,
        )
        .expect("JSON must parse")
        .validate()
        .expect("right spec must validate");

        assert_eq!(left.aliases()[0].name(), "a_type");
        assert_eq!(left.normalized_hash(), right.normalized_hash());
    }

    #[test]
    fn enforces_resource_bounds_with_exact_paths() {
        let long_name = "a".repeat(1025);
        let draft = DraftTypeSpec {
            schema_version: Some(1),
            aliases: Some(vec![super::DraftTypeAlias {
                name: Some(long_name),
                target: Some(TypeSpecBuiltin::Int),
                binding: Some(TypeAliasBinding::Contextual),
            }]),
        };

        let errors = draft
            .validate()
            .expect_err("oversized alias name must fail validation");

        assert!(errors.has(
            "aliases[0].name",
            TypeSpecValidationIssueKind::ResourceLimit
        ));

        let many_aliases = (0..4097)
            .map(|index| super::DraftTypeAlias {
                name: Some(format!("alias_{index}")),
                target: Some(TypeSpecBuiltin::Int),
                binding: Some(TypeAliasBinding::Contextual),
            })
            .collect();
        let errors = DraftTypeSpec {
            schema_version: Some(1),
            aliases: Some(many_aliases),
        }
        .validate()
        .expect_err("too many aliases must fail validation");

        assert!(errors.has("aliases", TypeSpecValidationIssueKind::ResourceLimit));
    }

    #[test]
    fn parses_displays_and_lists_type_features() {
        assert_eq!("aliases".parse::<TypeFeature>(), Ok(TypeFeature::Aliases));
        assert_eq!(
            "scalar-integers".parse::<TypeFeature>(),
            Ok(TypeFeature::ScalarIntegers)
        );
        assert!(TypeFeatureSet::empty().is_empty());
        assert_eq!(
            "aliases,scalar-integers,scalar-floats,rvv-vector-intrinsics".parse::<TypeFeatureSet>(),
            Ok(TypeFeatureSet::all_supported())
        );
        assert_eq!(
            TypeFeatureSet::all_supported().to_string(),
            "aliases,scalar-integers,scalar-floats,rvv-vector-intrinsics"
        );
        assert!(!TypeFeatureSet::all_supported().is_empty());
        assert_eq!(
            TypeFeatureSet::all_supported().list(),
            vec![
                TypeFeature::Aliases,
                TypeFeature::ScalarIntegers,
                TypeFeature::ScalarFloats,
                TypeFeature::RvvVectorIntrinsics
            ]
        );
        assert!(TypeFeatureSet::all_supported().contains(TypeFeature::Aliases));
        assert!(TypeFeatureSet::all_supported().contains(TypeFeature::ScalarIntegers));
        assert!(TypeFeatureSet::all_supported().contains(TypeFeature::ScalarFloats));
        assert!(TypeFeatureSet::all_supported().contains(TypeFeature::RvvVectorIntrinsics));
        assert_eq!(
            "aliases,aliases".parse::<TypeFeatureSet>(),
            Err(TypeFeatureParseError::DuplicateFeature {
                name: "aliases".into()
            })
        );
        assert_eq!(
            "all,aliases".parse::<TypeFeatureSet>(),
            Err(TypeFeatureParseError::ReservedPreset { name: "all".into() })
        );
    }
}
