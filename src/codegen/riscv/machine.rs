use std::collections::HashMap;

use crate::mir::LocalId;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RegClass {
    Int,
    Float,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PhysReg {
    name: &'static str,
    class: RegClass,
}

impl PhysReg {
    pub const fn new(name: &'static str, class: RegClass) -> Self {
        Self { name, class }
    }

    pub fn name(self) -> &'static str {
        self.name
    }

    pub fn class(self) -> RegClass {
        self.class
    }

    pub fn is_compressed_friendly(self) -> bool {
        matches!(
            self.name,
            "s0" | "s1" | "a0" | "a1" | "a2" | "a3" | "a4" | "a5"
        )
    }

    pub fn riscv_number(self) -> Option<u32> {
        match self.name {
            "zero" => Some(0),
            "ra" => Some(1),
            "sp" => Some(2),
            "gp" => Some(3),
            "tp" => Some(4),
            "t0" => Some(5),
            "t1" => Some(6),
            "t2" => Some(7),
            "s0" => Some(8),
            "s1" => Some(9),
            "a0" => Some(10),
            "a1" => Some(11),
            "a2" => Some(12),
            "a3" => Some(13),
            "a4" => Some(14),
            "a5" => Some(15),
            "a6" => Some(16),
            "a7" => Some(17),
            "s2" => Some(18),
            "s3" => Some(19),
            "s4" => Some(20),
            "s5" => Some(21),
            "s6" => Some(22),
            "s7" => Some(23),
            "s8" => Some(24),
            "s9" => Some(25),
            "s10" => Some(26),
            "s11" => Some(27),
            "t3" => Some(28),
            "t4" => Some(29),
            "t5" => Some(30),
            "t6" => Some(31),
            _ => None,
        }
    }
}

pub const INT_CALLEE_SAVED: [PhysReg; 11] = [
    PhysReg::new("s1", RegClass::Int),
    PhysReg::new("s2", RegClass::Int),
    PhysReg::new("s3", RegClass::Int),
    PhysReg::new("s4", RegClass::Int),
    PhysReg::new("s5", RegClass::Int),
    PhysReg::new("s6", RegClass::Int),
    PhysReg::new("s7", RegClass::Int),
    PhysReg::new("s8", RegClass::Int),
    PhysReg::new("s9", RegClass::Int),
    PhysReg::new("s10", RegClass::Int),
    PhysReg::new("s11", RegClass::Int),
];

pub const FLOAT_CALLEE_SAVED: [PhysReg; 12] = [
    PhysReg::new("fs0", RegClass::Float),
    PhysReg::new("fs1", RegClass::Float),
    PhysReg::new("fs2", RegClass::Float),
    PhysReg::new("fs3", RegClass::Float),
    PhysReg::new("fs4", RegClass::Float),
    PhysReg::new("fs5", RegClass::Float),
    PhysReg::new("fs6", RegClass::Float),
    PhysReg::new("fs7", RegClass::Float),
    PhysReg::new("fs8", RegClass::Float),
    PhysReg::new("fs9", RegClass::Float),
    PhysReg::new("fs10", RegClass::Float),
    PhysReg::new("fs11", RegClass::Float),
];

pub const INT_CALLER_SAVED: [PhysReg; 7] = [
    PhysReg::new("t0", RegClass::Int),
    PhysReg::new("t1", RegClass::Int),
    PhysReg::new("t2", RegClass::Int),
    PhysReg::new("t3", RegClass::Int),
    PhysReg::new("t4", RegClass::Int),
    PhysReg::new("t5", RegClass::Int),
    PhysReg::new("t6", RegClass::Int),
];

pub const INT_ARG_REGS: [PhysReg; 8] = [
    PhysReg::new("a0", RegClass::Int),
    PhysReg::new("a1", RegClass::Int),
    PhysReg::new("a2", RegClass::Int),
    PhysReg::new("a3", RegClass::Int),
    PhysReg::new("a4", RegClass::Int),
    PhysReg::new("a5", RegClass::Int),
    PhysReg::new("a6", RegClass::Int),
    PhysReg::new("a7", RegClass::Int),
];

pub fn compressed_int_reg_pool() -> Vec<PhysReg> {
    INT_CALLEE_SAVED.to_vec()
}

pub fn compressed_int_leaf_pool() -> Vec<PhysReg> {
    INT_CALLEE_SAVED
        .iter()
        .copied()
        .chain(INT_ARG_REGS.iter().copied())
        .chain(INT_CALLER_SAVED.iter().copied())
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VReg {
    raw: u32,
    class: RegClass,
}

impl VReg {
    pub const fn new(raw: u32, class: RegClass) -> Self {
        Self { raw, class }
    }

    pub fn raw(self) -> u32 {
        self.raw
    }

    pub fn class(self) -> RegClass {
        self.class
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LiveInterval {
    pub local: LocalId,
    pub vreg: VReg,
    pub start: usize,
    pub end: usize,
}

#[derive(Debug, Clone, Default)]
pub struct RegisterAssignments {
    by_local: HashMap<u32, PhysReg>,
    used_int: Vec<PhysReg>,
    used_float: Vec<PhysReg>,
}

impl RegisterAssignments {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn assign(&mut self, local: LocalId, reg: PhysReg) {
        self.by_local.insert(local.raw(), reg);
        match reg.class() {
            RegClass::Int => push_unique(&mut self.used_int, reg),
            RegClass::Float => push_unique(&mut self.used_float, reg),
        }
    }

    pub fn get(&self, local: LocalId) -> Option<PhysReg> {
        self.by_local.get(&local.raw()).copied()
    }

    pub fn used_int_regs(&self) -> &[PhysReg] {
        &self.used_int
    }

    pub fn used_float_regs(&self) -> &[PhysReg] {
        &self.used_float
    }
}

fn push_unique(regs: &mut Vec<PhysReg>, reg: PhysReg) {
    if !regs.contains(&reg) {
        regs.push(reg);
    }
}
