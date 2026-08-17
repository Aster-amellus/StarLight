use std::collections::{BTreeMap, HashMap};
use std::fmt;

use super::{MachineInst, MachineOpcode, OperandProfile, PseudoOpcode, RvExtension, RvOpcode};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum RiscvSchedResource {
    Integer,
    LoadStore,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RiscvResourceUsage {
    pub resource: RiscvSchedResource,
    pub cycles: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RiscvInstructionTiming {
    pub latency: u32,
    pub micro_ops: u32,
    pub resources: Vec<RiscvResourceUsage>,
}

impl RiscvInstructionTiming {
    /// Describe one instruction using one kind of execution resource.
    pub fn single_resource(
        latency: u32,
        micro_ops: u32,
        resource: RiscvSchedResource,
        resource_cycles: u32,
    ) -> Self {
        Self {
            latency,
            micro_ops,
            resources: vec![RiscvResourceUsage {
                resource,
                cycles: resource_cycles,
            }],
        }
    }
}

/// Explicit microarchitecture parameters for the RV64 modulo scheduler.
///
/// The default is disabled because ISA features do not determine instruction
/// latency or execution-unit capacity. Enabling the scheduler is therefore an
/// opt-in claim that these parameters describe the intended processor closely
/// enough to drive code generation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RiscvModuloSchedulerConfig {
    enabled: bool,
    issue_width: u32,
    integer_capacity: u32,
    load_store_capacity: u32,
    max_search_states: u64,
    opcode_timings: HashMap<MachineOpcode, RiscvInstructionTiming>,
}

impl Default for RiscvModuloSchedulerConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            issue_width: 1,
            integer_capacity: 1,
            load_store_capacity: 1,
            max_search_states: 100_000,
            opcode_timings: HashMap::new(),
        }
    }
}

impl RiscvModuloSchedulerConfig {
    /// Enable modulo scheduling with explicit issue and execution-unit widths.
    ///
    /// Scalar RV64I ALU, load, store, and supported machine pseudo operations
    /// use conservative unit timing unless overridden with
    /// [`Self::with_opcode_timing`]. Other opcodes remain pinned until an
    /// explicit timing is supplied.
    pub fn enabled(issue_width: u32, integer_capacity: u32, load_store_capacity: u32) -> Self {
        Self {
            enabled: true,
            issue_width,
            integer_capacity,
            load_store_capacity,
            ..Self::default()
        }
    }

    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub const fn issue_width(&self) -> u32 {
        self.issue_width
    }

    pub const fn integer_capacity(&self) -> u32 {
        self.integer_capacity
    }

    pub const fn load_store_capacity(&self) -> u32 {
        self.load_store_capacity
    }

    pub const fn max_search_states(&self) -> u64 {
        self.max_search_states
    }

    pub fn with_max_search_states(mut self, max_search_states: u64) -> Self {
        self.max_search_states = max_search_states;
        self
    }

    pub fn with_opcode_timing(
        mut self,
        opcode: MachineOpcode,
        timing: RiscvInstructionTiming,
    ) -> Self {
        self.opcode_timings.insert(opcode, timing);
        self
    }

    pub fn opcode_timing(&self, opcode: MachineOpcode) -> Option<&RiscvInstructionTiming> {
        self.opcode_timings.get(&opcode)
    }
}

pub(crate) type SchedResource = RiscvSchedResource;
pub(crate) type ResourceUsage = RiscvResourceUsage;
pub(crate) type InstructionSchedClass = RiscvInstructionTiming;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SchedModelError {
    InvalidIssueWidth,
    InvalidResourceCapacity(SchedResource),
    InvalidInstructionWidth,
    MissingResourceCapacity(SchedResource),
    InvalidSearchBudget,
    PinnedOpcode(MachineOpcode),
}

impl fmt::Display for SchedModelError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidIssueWidth => formatter.write_str("issue width must be non-zero"),
            Self::InvalidResourceCapacity(resource) => {
                write!(formatter, "capacity for {resource:?} must be non-zero")
            }
            Self::InvalidInstructionWidth => {
                formatter.write_str("instruction timing widths must be non-zero")
            }
            Self::MissingResourceCapacity(resource) => {
                write!(
                    formatter,
                    "instruction timing references missing resource {resource:?}"
                )
            }
            Self::InvalidSearchBudget => {
                formatter.write_str("modulo schedule search budget must be non-zero")
            }
            Self::PinnedOpcode(opcode) => {
                write!(
                    formatter,
                    "opcode {} has no scheduling timing",
                    opcode.mnemonic()
                )
            }
        }
    }
}

/// Microarchitecture scheduling parameters, deliberately separate from ISA
/// feature legality.
///
/// The only built-in model is behavior-preserving: it provides abstract unit
/// costs for dependency construction and reference tests, but does not claim
/// to describe BOOM or any other RISC-V implementation. Production modulo
/// scheduling remains disabled until an explicitly calibrated tune is wired.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MachineSchedModel {
    issue_width: u32,
    resource_capacities: BTreeMap<SchedResource, u32>,
    opcode_classes: HashMap<MachineOpcode, InstructionSchedClass>,
    permits_codegen: bool,
}

impl MachineSchedModel {
    #[cfg(test)]
    pub(crate) fn behavior_preserving() -> Self {
        Self {
            issue_width: 1,
            resource_capacities: BTreeMap::from([
                (SchedResource::Integer, 1),
                (SchedResource::LoadStore, 1),
            ]),
            opcode_classes: HashMap::new(),
            permits_codegen: false,
        }
    }

    pub(crate) fn from_config(
        config: &RiscvModuloSchedulerConfig,
    ) -> Result<Self, SchedModelError> {
        if config.max_search_states == 0 {
            return Err(SchedModelError::InvalidSearchBudget);
        }
        let model = Self {
            issue_width: config.issue_width,
            resource_capacities: BTreeMap::from([
                (SchedResource::Integer, config.integer_capacity),
                (SchedResource::LoadStore, config.load_store_capacity),
            ]),
            opcode_classes: config.opcode_timings.clone(),
            permits_codegen: config.enabled,
        };
        model.validate()?;
        Ok(model)
    }

    #[cfg(test)]
    pub(crate) fn calibrated_for_test(issue_width: u32) -> Self {
        Self {
            issue_width,
            resource_capacities: BTreeMap::from([
                (SchedResource::Integer, issue_width),
                (SchedResource::LoadStore, 1),
            ]),
            opcode_classes: HashMap::new(),
            permits_codegen: true,
        }
    }

    #[cfg(test)]
    pub(crate) fn with_class_for_test(
        mut self,
        opcode: MachineOpcode,
        class: InstructionSchedClass,
    ) -> Self {
        self.opcode_classes.insert(opcode, class);
        self
    }

    pub(crate) fn validate(&self) -> Result<(), SchedModelError> {
        if self.issue_width == 0 {
            return Err(SchedModelError::InvalidIssueWidth);
        }
        for (resource, capacity) in &self.resource_capacities {
            if *capacity == 0 {
                return Err(SchedModelError::InvalidResourceCapacity(*resource));
            }
        }
        for class in self.opcode_classes.values() {
            if class.micro_ops == 0 {
                return Err(SchedModelError::InvalidInstructionWidth);
            }
            for usage in &class.resources {
                if usage.cycles == 0 {
                    return Err(SchedModelError::InvalidInstructionWidth);
                }
                if !self.resource_capacities.contains_key(&usage.resource) {
                    return Err(SchedModelError::MissingResourceCapacity(usage.resource));
                }
            }
        }
        Ok(())
    }

    pub(crate) const fn issue_width(&self) -> u32 {
        self.issue_width
    }

    pub(crate) fn resource_capacity(&self, resource: SchedResource) -> Option<u32> {
        self.resource_capacities.get(&resource).copied()
    }

    pub(crate) const fn permits_codegen(&self) -> bool {
        self.permits_codegen
    }

    pub(crate) fn class(
        &self,
        inst: &MachineInst,
    ) -> Result<InstructionSchedClass, SchedModelError> {
        if let Some(class) = self.opcode_classes.get(&inst.opcode) {
            return Ok(class.clone());
        }
        let (resource, micro_ops) = match inst.opcode {
            MachineOpcode::Rv(opcode)
                if opcode.extension() == RvExtension::I
                    && matches!(
                        opcode.profile(),
                        OperandProfile::R { .. }
                            | OperandProfile::I { .. }
                            | OperandProfile::Unary { .. }
                            | OperandProfile::U { .. }
                    )
                    && !matches!(opcode, RvOpcode::Auipc) =>
            {
                (SchedResource::Integer, 1)
            }
            MachineOpcode::Rv(opcode)
                if opcode.extension() == RvExtension::I
                    && matches!(
                        opcode.profile(),
                        OperandProfile::Load { .. } | OperandProfile::Store { .. }
                    ) =>
            {
                (SchedResource::LoadStore, 1)
            }
            MachineOpcode::Pseudo(
                PseudoOpcode::Copy
                | PseudoOpcode::LoadImm
                | PseudoOpcode::FrameAddress
                | PseudoOpcode::ParallelCopy,
            ) => {
                let micro_ops = if inst.opcode == MachineOpcode::Pseudo(PseudoOpcode::ParallelCopy)
                {
                    u32::try_from(inst.operands.len() / 2)
                        .map_err(|_| SchedModelError::InvalidInstructionWidth)?
                } else {
                    1
                };
                (SchedResource::Integer, micro_ops.max(1))
            }
            _ => return Err(SchedModelError::PinnedOpcode(inst.opcode)),
        };
        Ok(InstructionSchedClass {
            latency: 1,
            micro_ops,
            resources: vec![ResourceUsage {
                resource,
                cycles: micro_ops,
            }],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{
        MachineSchedModel, RiscvInstructionTiming, RiscvModuloSchedulerConfig, RiscvSchedResource,
        SchedModelError,
    };
    use crate::codegen::riscv::machine::{MachineInst, MachineOpcode, RvOpcode};

    #[test]
    fn behavior_preserving_model_pins_unmodeled_microarchitecture_ops() {
        let model = MachineSchedModel::behavior_preserving();
        let multiply = MachineInst::new(MachineOpcode::Rv(RvOpcode::Mul), Vec::new());
        assert!(matches!(
            model.class(&multiply),
            Err(SchedModelError::PinnedOpcode(MachineOpcode::Rv(
                RvOpcode::Mul
            )))
        ));
        assert!(!model.permits_codegen());
    }

    #[test]
    fn explicit_config_can_calibrate_a_previously_pinned_opcode() {
        let config = RiscvModuloSchedulerConfig::enabled(2, 2, 1).with_opcode_timing(
            MachineOpcode::Rv(RvOpcode::Mul),
            RiscvInstructionTiming::single_resource(3, 1, RiscvSchedResource::Integer, 1),
        );
        let model = MachineSchedModel::from_config(&config).assert_ok();
        let multiply = MachineInst::new(MachineOpcode::Rv(RvOpcode::Mul), Vec::new());
        assert_eq!(model.class(&multiply).assert_ok().latency, 3);
        assert!(model.permits_codegen());
    }

    #[test]
    fn zero_search_budget_is_rejected() {
        let config = RiscvModuloSchedulerConfig::enabled(2, 2, 1).with_max_search_states(0);
        assert_eq!(
            MachineSchedModel::from_config(&config),
            Err(SchedModelError::InvalidSearchBudget)
        );
    }

    trait AssertOk<T> {
        fn assert_ok(self) -> T;
    }

    impl<T, E: std::fmt::Debug> AssertOk<T> for Result<T, E> {
        fn assert_ok(self) -> T {
            match self {
                Ok(value) => value,
                Err(error) => panic!("expected Ok, got {error:?}"),
            }
        }
    }
}
