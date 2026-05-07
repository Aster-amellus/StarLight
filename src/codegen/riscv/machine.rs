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
