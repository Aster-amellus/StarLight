use super::{MachineRegBank, PhysReg, RegClass, VectorLmul};

pub const ZERO: PhysReg = PhysReg::new("zero", RegClass::Int);
pub const RA: PhysReg = PhysReg::new("ra", RegClass::Int);
pub const SP: PhysReg = PhysReg::new("sp", RegClass::Int);
pub const GP: PhysReg = PhysReg::new("gp", RegClass::Int);
pub const TP: PhysReg = PhysReg::new("tp", RegClass::Int);
pub const T0: PhysReg = PhysReg::new("t0", RegClass::Int);
pub const T1: PhysReg = PhysReg::new("t1", RegClass::Int);
pub const T2: PhysReg = PhysReg::new("t2", RegClass::Int);
pub const S0: PhysReg = PhysReg::new("s0", RegClass::Int);
pub const S1: PhysReg = PhysReg::new("s1", RegClass::Int);
pub const A0: PhysReg = PhysReg::new("a0", RegClass::Int);
pub const A1: PhysReg = PhysReg::new("a1", RegClass::Int);
pub const A2: PhysReg = PhysReg::new("a2", RegClass::Int);
pub const A3: PhysReg = PhysReg::new("a3", RegClass::Int);
pub const A4: PhysReg = PhysReg::new("a4", RegClass::Int);
pub const A5: PhysReg = PhysReg::new("a5", RegClass::Int);
pub const A6: PhysReg = PhysReg::new("a6", RegClass::Int);
pub const A7: PhysReg = PhysReg::new("a7", RegClass::Int);
pub const S2: PhysReg = PhysReg::new("s2", RegClass::Int);
pub const S3: PhysReg = PhysReg::new("s3", RegClass::Int);
pub const S4: PhysReg = PhysReg::new("s4", RegClass::Int);
pub const S5: PhysReg = PhysReg::new("s5", RegClass::Int);
pub const S6: PhysReg = PhysReg::new("s6", RegClass::Int);
pub const S7: PhysReg = PhysReg::new("s7", RegClass::Int);
pub const S8: PhysReg = PhysReg::new("s8", RegClass::Int);
pub const S9: PhysReg = PhysReg::new("s9", RegClass::Int);
pub const S10: PhysReg = PhysReg::new("s10", RegClass::Int);
pub const S11: PhysReg = PhysReg::new("s11", RegClass::Int);
pub const T3: PhysReg = PhysReg::new("t3", RegClass::Int);
pub const T4: PhysReg = PhysReg::new("t4", RegClass::Int);
pub const T5: PhysReg = PhysReg::new("t5", RegClass::Int);
pub const T6: PhysReg = PhysReg::new("t6", RegClass::Int);

pub const FT0: PhysReg = PhysReg::new("ft0", RegClass::Float);
pub const FT1: PhysReg = PhysReg::new("ft1", RegClass::Float);
pub const FT2: PhysReg = PhysReg::new("ft2", RegClass::Float);
pub const FT3: PhysReg = PhysReg::new("ft3", RegClass::Float);
pub const FT4: PhysReg = PhysReg::new("ft4", RegClass::Float);
pub const FT5: PhysReg = PhysReg::new("ft5", RegClass::Float);
pub const FT6: PhysReg = PhysReg::new("ft6", RegClass::Float);
pub const FT7: PhysReg = PhysReg::new("ft7", RegClass::Float);
pub const FS0: PhysReg = PhysReg::new("fs0", RegClass::Float);
pub const FS1: PhysReg = PhysReg::new("fs1", RegClass::Float);
pub const FA0: PhysReg = PhysReg::new("fa0", RegClass::Float);
pub const FA1: PhysReg = PhysReg::new("fa1", RegClass::Float);
pub const FA2: PhysReg = PhysReg::new("fa2", RegClass::Float);
pub const FA3: PhysReg = PhysReg::new("fa3", RegClass::Float);
pub const FA4: PhysReg = PhysReg::new("fa4", RegClass::Float);
pub const FA5: PhysReg = PhysReg::new("fa5", RegClass::Float);
pub const FA6: PhysReg = PhysReg::new("fa6", RegClass::Float);
pub const FA7: PhysReg = PhysReg::new("fa7", RegClass::Float);
pub const FS2: PhysReg = PhysReg::new("fs2", RegClass::Float);
pub const FS3: PhysReg = PhysReg::new("fs3", RegClass::Float);
pub const FS4: PhysReg = PhysReg::new("fs4", RegClass::Float);
pub const FS5: PhysReg = PhysReg::new("fs5", RegClass::Float);
pub const FS6: PhysReg = PhysReg::new("fs6", RegClass::Float);
pub const FS7: PhysReg = PhysReg::new("fs7", RegClass::Float);
pub const FS8: PhysReg = PhysReg::new("fs8", RegClass::Float);
pub const FS9: PhysReg = PhysReg::new("fs9", RegClass::Float);
pub const FS10: PhysReg = PhysReg::new("fs10", RegClass::Float);
pub const FS11: PhysReg = PhysReg::new("fs11", RegClass::Float);
pub const FT8: PhysReg = PhysReg::new("ft8", RegClass::Float);
pub const FT9: PhysReg = PhysReg::new("ft9", RegClass::Float);
pub const FT10: PhysReg = PhysReg::new("ft10", RegClass::Float);
pub const FT11: PhysReg = PhysReg::new("ft11", RegClass::Float);

// RVV v0 is kept in a dedicated mask bank. The initial LMUL=1 data palette
// intentionally starts at v1, so masked operations can never allocate their
// destination over the architectural mask register.
pub const V0: PhysReg = PhysReg::new_banked("v0", RegClass::Int, MachineRegBank::Mask);
pub const V1: PhysReg = PhysReg::new_banked("v1", RegClass::Int, MachineRegBank::Vector);
pub const V2: PhysReg = PhysReg::new_banked("v2", RegClass::Int, MachineRegBank::Vector);
pub const V3: PhysReg = PhysReg::new_banked("v3", RegClass::Int, MachineRegBank::Vector);
pub const V4: PhysReg = PhysReg::new_banked("v4", RegClass::Int, MachineRegBank::Vector);
pub const V5: PhysReg = PhysReg::new_banked("v5", RegClass::Int, MachineRegBank::Vector);
pub const V6: PhysReg = PhysReg::new_banked("v6", RegClass::Int, MachineRegBank::Vector);
pub const V7: PhysReg = PhysReg::new_banked("v7", RegClass::Int, MachineRegBank::Vector);
pub const V8: PhysReg = PhysReg::new_banked("v8", RegClass::Int, MachineRegBank::Vector);
pub const V9: PhysReg = PhysReg::new_banked("v9", RegClass::Int, MachineRegBank::Vector);
pub const V10: PhysReg = PhysReg::new_banked("v10", RegClass::Int, MachineRegBank::Vector);
pub const V11: PhysReg = PhysReg::new_banked("v11", RegClass::Int, MachineRegBank::Vector);
pub const V12: PhysReg = PhysReg::new_banked("v12", RegClass::Int, MachineRegBank::Vector);
pub const V13: PhysReg = PhysReg::new_banked("v13", RegClass::Int, MachineRegBank::Vector);
pub const V14: PhysReg = PhysReg::new_banked("v14", RegClass::Int, MachineRegBank::Vector);
pub const V15: PhysReg = PhysReg::new_banked("v15", RegClass::Int, MachineRegBank::Vector);
pub const V16: PhysReg = PhysReg::new_banked("v16", RegClass::Int, MachineRegBank::Vector);
pub const V17: PhysReg = PhysReg::new_banked("v17", RegClass::Int, MachineRegBank::Vector);
pub const V18: PhysReg = PhysReg::new_banked("v18", RegClass::Int, MachineRegBank::Vector);
pub const V19: PhysReg = PhysReg::new_banked("v19", RegClass::Int, MachineRegBank::Vector);
pub const V20: PhysReg = PhysReg::new_banked("v20", RegClass::Int, MachineRegBank::Vector);
pub const V21: PhysReg = PhysReg::new_banked("v21", RegClass::Int, MachineRegBank::Vector);
pub const V22: PhysReg = PhysReg::new_banked("v22", RegClass::Int, MachineRegBank::Vector);
pub const V23: PhysReg = PhysReg::new_banked("v23", RegClass::Int, MachineRegBank::Vector);
pub const V24: PhysReg = PhysReg::new_banked("v24", RegClass::Int, MachineRegBank::Vector);
pub const V25: PhysReg = PhysReg::new_banked("v25", RegClass::Int, MachineRegBank::Vector);
pub const V26: PhysReg = PhysReg::new_banked("v26", RegClass::Int, MachineRegBank::Vector);
pub const V27: PhysReg = PhysReg::new_banked("v27", RegClass::Int, MachineRegBank::Vector);
pub const V28: PhysReg = PhysReg::new_banked("v28", RegClass::Int, MachineRegBank::Vector);
pub const V29: PhysReg = PhysReg::new_banked("v29", RegClass::Int, MachineRegBank::Vector);
pub const V30: PhysReg = PhysReg::new_banked("v30", RegClass::Int, MachineRegBank::Vector);
pub const V31: PhysReg = PhysReg::new_banked("v31", RegClass::Int, MachineRegBank::Vector);

pub const ALL_INT_REGS: [PhysReg; 32] = [
    ZERO, RA, SP, GP, TP, T0, T1, T2, S0, S1, A0, A1, A2, A3, A4, A5, A6, A7, S2, S3, S4, S5, S6,
    S7, S8, S9, S10, S11, T3, T4, T5, T6,
];

pub const ALL_FLOAT_REGS: [PhysReg; 32] = [
    FT0, FT1, FT2, FT3, FT4, FT5, FT6, FT7, FS0, FS1, FA0, FA1, FA2, FA3, FA4, FA5, FA6, FA7, FS2,
    FS3, FS4, FS5, FS6, FS7, FS8, FS9, FS10, FS11, FT8, FT9, FT10, FT11,
];

pub const INT_ALLOCATABLE_GREEDY: [PhysReg; 25] = [
    // PERF: x10-x15 (`a0`-`a5`) are both caller-saved and in the RVC compact
    // register bank. Prefer them over non-compact temporaries when copy
    // affinity and interference are equal, allowing GNU `rv64gc` assembly to
    // shrink eligible loads, stores, branches, and word ALU instructions.
    // `choose_register` reserves an ABI register when an overlapping,
    // unallocated interval belongs to its copy-affine component. That keeps
    // argument/return and loop-carried values from gaining copies while
    // unrelated short values still receive the encoding-friendly order.
    A0, A1, A2, A3, A4, A5, T0, T1, T2, A6, A7, S1, S2, S3, S4, S5, S6, S7, S8, S9, S10, S11, T3,
    T4, T5,
];

pub const FLOAT_ALLOCATABLE_GREEDY: [PhysReg; 31] = [
    FT0, FT1, FT2, FT3, FT4, FT5, FT6, FT7, FS0, FS1, FA0, FA1, FA2, FA3, FA4, FA5, FA6, FA7, FS2,
    FS3, FS4, FS5, FS6, FS7, FS8, FS9, FS10, FS11, FT8, FT9, FT10,
];

pub const ALL_VECTOR_REGS: [PhysReg; 32] = [
    V0, V1, V2, V3, V4, V5, V6, V7, V8, V9, V10, V11, V12, V13, V14, V15, V16, V17, V18, V19, V20,
    V21, V22, V23, V24, V25, V26, V27, V28, V29, V30, V31,
];

pub const VECTOR_ALLOCATABLE_M1: [PhysReg; 31] = [
    V1, V2, V3, V4, V5, V6, V7, V8, V9, V10, V11, V12, V13, V14, V15, V16, V17, V18, V19, V20, V21,
    V22, V23, V24, V25, V26, V27, V28, V29, V30, V31,
];

pub const MASK_ALLOCATABLE_M1: [PhysReg; 1] = [V0];
const NO_ALLOCATABLE_REGS: [PhysReg; 0] = [];

#[derive(Debug, Clone, Copy)]
pub struct Rv64GcTarget {
    pub use_frame_pointer: bool,
    pub enable_vector: bool,
}

impl Default for Rv64GcTarget {
    fn default() -> Self {
        Self {
            use_frame_pointer: true,
            enable_vector: false,
        }
    }
}

impl Rv64GcTarget {
    pub const fn with_vector(mut self, enable_vector: bool) -> Self {
        self.enable_vector = enable_vector;
        self
    }

    pub fn allocatable_regs(self, class: RegClass) -> &'static [PhysReg] {
        match class {
            RegClass::Int => &INT_ALLOCATABLE_GREEDY,
            RegClass::Float => &FLOAT_ALLOCATABLE_GREEDY,
        }
    }

    pub fn allocatable_regs_for_bank(
        self,
        bank: MachineRegBank,
        class: RegClass,
    ) -> &'static [PhysReg] {
        match (bank, class, self.enable_vector) {
            (MachineRegBank::Scalar, _, _) => self.allocatable_regs(class),
            (MachineRegBank::Vector, RegClass::Int, true) => &VECTOR_ALLOCATABLE_M1,
            (MachineRegBank::Mask, RegClass::Int, true) => &MASK_ALLOCATABLE_M1,
            (MachineRegBank::Vector | MachineRegBank::Mask, _, _) => &NO_ALLOCATABLE_REGS,
        }
    }

    pub fn is_reserved(self, reg: PhysReg) -> bool {
        match reg.bank() {
            MachineRegBank::Scalar => {
                matches!(reg.name(), "zero" | "sp" | "gp" | "tp" | "t6")
                    || reg == FT11
                    || (self.use_frame_pointer && reg == S0)
            }
            MachineRegBank::Vector | MachineRegBank::Mask => !self.enable_vector,
        }
    }
}

pub fn vector_reg_index(reg: PhysReg) -> Option<usize> {
    ALL_VECTOR_REGS
        .iter()
        .position(|candidate| candidate.name() == reg.name())
}

pub fn is_legal_vector_group(reg: PhysReg, lmul: VectorLmul) -> bool {
    let Some(index) = vector_reg_index(reg) else {
        return false;
    };
    let width = lmul.register_count();
    reg.bank() == MachineRegBank::Vector
        && index != 0
        && index % width == 0
        && index.saturating_add(width) <= ALL_VECTOR_REGS.len()
}
