use std::fmt;
use std::str::FromStr;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CommonCFeature {
    Typedefs,
    Structs,
    Unions,
    Enums,
    BitFields,
    FlexibleArrayMembers,
    DesignatedInitializers,
    AnonymousMembers,
    FunctionPointers,
}

impl CommonCFeature {
    const ALL: [Self; 9] = [
        Self::Typedefs,
        Self::Structs,
        Self::Unions,
        Self::Enums,
        Self::BitFields,
        Self::FlexibleArrayMembers,
        Self::DesignatedInitializers,
        Self::AnonymousMembers,
        Self::FunctionPointers,
    ];

    const ALL_TYPES: [Self; 8] = [
        Self::Typedefs,
        Self::Structs,
        Self::Unions,
        Self::Enums,
        Self::BitFields,
        Self::FlexibleArrayMembers,
        Self::AnonymousMembers,
        Self::FunctionPointers,
    ];

    const fn bit(self) -> u16 {
        match self {
            Self::Typedefs => 1 << 0,
            Self::Structs => 1 << 1,
            Self::Unions => 1 << 2,
            Self::Enums => 1 << 3,
            Self::BitFields => 1 << 4,
            Self::FlexibleArrayMembers => 1 << 5,
            Self::DesignatedInitializers => 1 << 6,
            Self::AnonymousMembers => 1 << 7,
            Self::FunctionPointers => 1 << 8,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Typedefs => "typedefs",
            Self::Structs => "structs",
            Self::Unions => "unions",
            Self::Enums => "enums",
            Self::BitFields => "bit-fields",
            Self::FlexibleArrayMembers => "flexible-array-members",
            Self::DesignatedInitializers => "designated-initializers",
            Self::AnonymousMembers => "anonymous-members",
            Self::FunctionPointers => "function-pointers",
        }
    }
}

impl fmt::Display for CommonCFeature {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for CommonCFeature {
    type Err = CommonCFeatureParseError;

    fn from_str(input: &str) -> Result<Self, Self::Err> {
        for feature in CommonCFeature::ALL {
            if input == feature.as_str() {
                return Ok(feature);
            }
        }
        Err(CommonCFeatureParseError::UnknownFeature { name: input.into() })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CommonCFeatureSet {
    bits: u16,
}

impl CommonCFeatureSet {
    pub const fn empty() -> Self {
        Self { bits: 0 }
    }

    pub fn all_types() -> Self {
        let mut set = Self::empty();
        for feature in CommonCFeature::ALL_TYPES {
            set = set.with(feature);
        }
        set
    }

    pub fn all_supported() -> Self {
        let mut set = Self::empty();
        for feature in CommonCFeature::ALL {
            set = set.with(feature);
        }
        set
    }

    pub const fn with(mut self, feature: CommonCFeature) -> Self {
        self.bits |= feature.bit();
        self
    }

    pub const fn contains(self, feature: CommonCFeature) -> bool {
        self.bits & feature.bit() != 0
    }

    pub fn list(self) -> Vec<CommonCFeature> {
        let mut features = Vec::new();
        for feature in CommonCFeature::ALL {
            if self.contains(feature) {
                features.push(feature);
            }
        }
        features
    }

    pub fn validate_dependencies(self) -> Result<(), CommonCFeatureParseError> {
        self.require_any(
            CommonCFeature::BitFields,
            &[CommonCFeature::Structs, CommonCFeature::Unions],
        )?;
        self.require_any(
            CommonCFeature::FlexibleArrayMembers,
            &[CommonCFeature::Structs],
        )?;
        self.require_any(
            CommonCFeature::AnonymousMembers,
            &[CommonCFeature::Structs, CommonCFeature::Unions],
        )?;
        self.require_any(
            CommonCFeature::DesignatedInitializers,
            &[CommonCFeature::Structs, CommonCFeature::Unions],
        )
    }

    fn require_any(
        self,
        feature: CommonCFeature,
        dependencies: &[CommonCFeature],
    ) -> Result<(), CommonCFeatureParseError> {
        if !self.contains(feature)
            || dependencies
                .iter()
                .any(|dependency| self.contains(*dependency))
        {
            return Ok(());
        }

        Err(CommonCFeatureParseError::MissingDependency {
            feature,
            requires_any: dependencies.to_vec(),
        })
    }
}

impl fmt::Display for CommonCFeatureSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut first = true;
        for feature in CommonCFeature::ALL {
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

impl FromStr for CommonCFeatureSet {
    type Err = CommonCFeatureParseError;

    fn from_str(input: &str) -> Result<Self, Self::Err> {
        let trimmed = input.trim();
        if trimmed.is_empty() {
            return Ok(Self::empty());
        }
        match trimmed {
            "all" => return Ok(Self::all_supported()),
            "types" => return Ok(Self::all_types()),
            _ => {}
        }

        let mut set = Self::empty();
        for (index, item) in input.split(',').enumerate() {
            let name = item.trim();
            if name.is_empty() {
                return Err(CommonCFeatureParseError::EmptyFeature { index });
            }
            if matches!(name, "all" | "types") {
                return Err(CommonCFeatureParseError::ReservedPreset { name: name.into() });
            }

            let feature = CommonCFeature::from_str(name)?;
            if set.contains(feature) {
                return Err(CommonCFeatureParseError::DuplicateFeature { name: name.into() });
            }
            set = set.with(feature);
        }
        set.validate_dependencies()?;
        Ok(set)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CommonCFeatureParseError {
    UnknownFeature {
        name: String,
    },
    DuplicateFeature {
        name: String,
    },
    EmptyFeature {
        index: usize,
    },
    ReservedPreset {
        name: String,
    },
    MissingDependency {
        feature: CommonCFeature,
        requires_any: Vec<CommonCFeature>,
    },
}

impl fmt::Display for CommonCFeatureParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownFeature { name } => {
                write!(f, "unknown CommonC feature `{name}`")
            }
            Self::DuplicateFeature { name } => {
                write!(f, "duplicate CommonC feature `{name}`")
            }
            Self::EmptyFeature { index } => {
                write!(f, "empty CommonC feature at index {index}")
            }
            Self::ReservedPreset { name } => {
                write!(f, "CommonC feature preset `{name}` must be used alone")
            }
            Self::MissingDependency {
                feature,
                requires_any,
            } => {
                write!(f, "CommonC feature `{feature}` requires ")?;
                for (index, dependency) in requires_any.iter().enumerate() {
                    if index > 0 {
                        f.write_str(" or ")?;
                    }
                    write!(f, "`{dependency}`")?;
                }
                Ok(())
            }
        }
    }
}

impl std::error::Error for CommonCFeatureParseError {}
