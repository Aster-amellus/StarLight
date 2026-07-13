use super::{PhysReg, RegClass};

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

pub const FLOAT_ALLOCATABLE_GREEDY: [PhysReg; 32] = ALL_FLOAT_REGS;

#[derive(Debug, Clone, Copy)]
pub struct Rv64GcTarget {
    pub use_frame_pointer: bool,
}

impl Default for Rv64GcTarget {
    fn default() -> Self {
        Self {
            use_frame_pointer: true,
        }
    }
}

impl Rv64GcTarget {
    pub fn allocatable_regs(self, class: RegClass) -> &'static [PhysReg] {
        match class {
            RegClass::Int => &INT_ALLOCATABLE_GREEDY,
            RegClass::Float => &FLOAT_ALLOCATABLE_GREEDY,
        }
    }

    pub fn is_reserved(self, reg: PhysReg) -> bool {
        matches!(reg.name(), "zero" | "sp" | "gp" | "tp" | "t6")
            || (self.use_frame_pointer && reg == S0)
    }
}
