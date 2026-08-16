use crate::error::CompileError;
use crate::hir::TargetDataModel;
use crate::hir::abi::{FunctionAbiPlan, ReturnAbi, ScalarAbi, ScalarAbiClass, TargetAbiModel};
use crate::mir::MirType;

use super::machine::target::{
    A0, A1, A2, A3, A4, A5, A6, A7, FA0, FA1, FA2, FA3, FA4, FA5, FA6, FA7, FT0, FT1, FT2, FT3,
    FT4, FT5, FT6, FT7, FT8, FT9, FT10, FT11, RA, T0, T1, T2, T3, T4, T5, T6,
};
use super::machine::{PhysReg, RegClass};

pub const INT_ARG_REGS: [PhysReg; 8] = [A0, A1, A2, A3, A4, A5, A6, A7];
pub const FLOAT_ARG_REGS: [PhysReg; 8] = [FA0, FA1, FA2, FA3, FA4, FA5, FA6, FA7];

const CALLER_CLOBBERED_INT: [PhysReg; 16] = [
    RA, T0, T1, T2, T3, T4, T5, T6, A0, A1, A2, A3, A4, A5, A6, A7,
];
const CALLER_CLOBBERED_FLOAT: [PhysReg; 20] = [
    FT0, FT1, FA0, FA1, FA2, FA3, FA4, FA5, FA6, FA7, FT2, FT3, FT4, FT5, FT6, FT7, FT8, FT9, FT10,
    FT11,
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rv64CallLayout {
    pub args: Vec<BoundArg>,
    pub outgoing_stack_bytes: i64,
    pub ret: BoundReturn,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoundArg {
    pub abi: ScalarAbi,
    pub location: Rv64ArgLocation,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundReturn {
    Void,
    Direct {
        abi: ScalarAbi,
        location: Rv64ReturnLocation,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rv64ArgLocation {
    IntReg(PhysReg),
    FloatReg(PhysReg),
    Stack { byte_offset: i64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rv64ReturnLocation {
    Reg { reg: PhysReg, class: RegClass },
}

#[derive(Debug, Default)]
struct Rv64ArgState {
    int_index: usize,
    float_index: usize,
    stack_index: usize,
}

pub fn bind_rv64_call_layout(plan: &FunctionAbiPlan) -> Result<Rv64CallLayout, CompileError> {
    let expected = TargetAbiModel::from_data_model(&TargetDataModel::rv64_lp64d());
    if plan.model != expected {
        return Err(CompileError::new(format!(
            "unsupported RV64 ABI plan identity: expected {:?}, got {:?}",
            expected, plan.model
        )));
    }
    let mut state = Rv64ArgState::default();
    let mut args = Vec::with_capacity(plan.params.len());
    for param in &plan.params {
        validate_rv64_scalar(*param)?;
        args.push(BoundArg {
            abi: *param,
            location: state.assign(param.class),
        });
    }
    let outgoing_stack_bytes = align_to_16((state.stack_index * 8) as i64);
    let ret = match &plan.ret {
        ReturnAbi::Void => BoundReturn::Void,
        ReturnAbi::Direct(scalar) => {
            validate_rv64_scalar(*scalar)?;
            let location = match scalar.class {
                ScalarAbiClass::Integer => Rv64ReturnLocation::Reg {
                    reg: A0,
                    class: RegClass::Int,
                },
                ScalarAbiClass::Float => Rv64ReturnLocation::Reg {
                    reg: FA0,
                    class: RegClass::Float,
                },
            };
            BoundReturn::Direct {
                abi: *scalar,
                location,
            }
        }
    };
    Ok(Rv64CallLayout {
        args,
        outgoing_stack_bytes,
        ret,
    })
}

impl Rv64CallLayout {
    pub fn implicit_arg_uses(&self) -> Vec<PhysReg> {
        self.args
            .iter()
            .filter_map(|arg| match arg.location {
                Rv64ArgLocation::IntReg(reg) | Rv64ArgLocation::FloatReg(reg) => Some(reg),
                Rv64ArgLocation::Stack { .. } => None,
            })
            .collect()
    }

    pub fn call_clobber_defs(&self) -> Vec<PhysReg> {
        let mut defs =
            Vec::with_capacity(CALLER_CLOBBERED_INT.len() + CALLER_CLOBBERED_FLOAT.len() + 1);
        defs.extend_from_slice(&CALLER_CLOBBERED_INT);
        defs.extend_from_slice(&CALLER_CLOBBERED_FLOAT);
        if let BoundReturn::Direct {
            location: Rv64ReturnLocation::Reg { reg, .. },
            ..
        } = self.ret
        {
            if !defs.contains(&reg) {
                defs.push(reg);
            }
        }
        defs
    }

    pub fn return_implicit_uses(&self) -> Vec<PhysReg> {
        match self.ret {
            BoundReturn::Void => Vec::new(),
            BoundReturn::Direct {
                location: Rv64ReturnLocation::Reg { reg, .. },
                ..
            } => vec![reg],
        }
    }
}

pub fn scalar_abi_mir_type(abi: crate::hir::abi::ScalarAbi) -> MirType {
    // Pointer pointees in ScalarAbi are intentionally erased. Consumers may use
    // this lowered type only for ABI register/memory shape, never source typing.
    MirType::from_hir(abi.source)
}

impl Rv64ArgState {
    fn assign(&mut self, class: ScalarAbiClass) -> Rv64ArgLocation {
        match class {
            ScalarAbiClass::Float if self.float_index < FLOAT_ARG_REGS.len() => {
                let location = Rv64ArgLocation::FloatReg(FLOAT_ARG_REGS[self.float_index]);
                self.float_index += 1;
                location
            }
            ScalarAbiClass::Float => {
                self.float_index += 1;
                self.assign_integer_or_stack()
            }
            ScalarAbiClass::Integer => self.assign_integer_or_stack(),
        }
    }

    fn assign_integer_or_stack(&mut self) -> Rv64ArgLocation {
        if self.int_index < INT_ARG_REGS.len() {
            let location = Rv64ArgLocation::IntReg(INT_ARG_REGS[self.int_index]);
            self.int_index += 1;
            return location;
        }
        let index = self.stack_index;
        self.stack_index += 1;
        Rv64ArgLocation::Stack {
            byte_offset: (index * 8) as i64,
        }
    }
}

fn validate_rv64_scalar(abi: ScalarAbi) -> Result<(), CompileError> {
    let expected = crate::hir::abi::FunctionAbiPlan::classify(
        crate::hir::SymbolId::from_raw(0),
        &crate::hir::FunctionSig {
            ret: abi.source,
            params: Vec::new(),
        },
        &TargetDataModel::rv64_lp64d(),
    )?;
    let ReturnAbi::Direct(expected) = expected.ret else {
        return Err(CompileError::new("invalid RV64 scalar ABI source"));
    };
    if abi != expected {
        return Err(CompileError::new(format!(
            "inconsistent RV64 scalar ABI entry: expected {:?}, got {:?}",
            expected, abi
        )));
    }
    Ok(())
}

const fn align_to_16(value: i64) -> i64 {
    (value + 15) & !15
}
