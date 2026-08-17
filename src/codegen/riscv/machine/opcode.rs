use super::{MachineRegBank, RegClass};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RvExtension {
    I,
    M,
    A,
    F,
    D,
    Zicsr,
    Zifencei,
    V,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RegConstraint {
    Int,
    Float,
    Vector,
    Mask,
}

impl RegConstraint {
    pub fn matches(self, class: RegClass, bank: MachineRegBank) -> bool {
        matches!(
            (self, class, bank),
            (RegConstraint::Int, RegClass::Int, MachineRegBank::Scalar)
                | (
                    RegConstraint::Float,
                    RegClass::Float,
                    MachineRegBank::Scalar
                )
                | (RegConstraint::Vector, RegClass::Int, MachineRegBank::Vector)
                | (RegConstraint::Mask, RegClass::Int, MachineRegBank::Mask)
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ImmConstraint {
    I12,
    U20,
    Shamt5,
    Shamt6,
    Csr,
    UImm5,
    VectorSew,
    VectorLmul,
    VectorPolicy,
}

impl ImmConstraint {
    pub fn contains(self, value: i64) -> bool {
        match self {
            ImmConstraint::I12 => (-2048..=2047).contains(&value),
            ImmConstraint::U20 => (0..=0x000f_ffff).contains(&value),
            ImmConstraint::Shamt5 => (0..=31).contains(&value),
            ImmConstraint::Shamt6 => (0..=63).contains(&value),
            ImmConstraint::Csr => (0..=4095).contains(&value),
            ImmConstraint::UImm5 => (0..=31).contains(&value),
            ImmConstraint::VectorSew => matches!(value, 8 | 16 | 32 | 64),
            ImmConstraint::VectorLmul => value == 1,
            ImmConstraint::VectorPolicy => (0..=1).contains(&value),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OperandProfile {
    None,
    R {
        rd: RegConstraint,
        rs1: RegConstraint,
        rs2: RegConstraint,
    },
    R4 {
        rd: RegConstraint,
        rs1: RegConstraint,
        rs2: RegConstraint,
        rs3: RegConstraint,
    },
    I {
        rd: RegConstraint,
        rs1: RegConstraint,
        imm: ImmConstraint,
    },
    Unary {
        rd: RegConstraint,
        rs1: RegConstraint,
    },
    Load {
        rd: RegConstraint,
        base: RegConstraint,
        offset: ImmConstraint,
    },
    Store {
        src: RegConstraint,
        base: RegConstraint,
        offset: ImmConstraint,
    },
    Branch {
        rs1: RegConstraint,
        rs2: RegConstraint,
    },
    U {
        rd: RegConstraint,
        imm: ImmConstraint,
    },
    J {
        rd: RegConstraint,
    },
    Jalr {
        rd: RegConstraint,
        base: RegConstraint,
        offset: ImmConstraint,
    },
    Csr {
        rd: RegConstraint,
        rs1: RegConstraint,
    },
    CsrImm {
        rd: RegConstraint,
        imm: ImmConstraint,
    },
    AtomicLoad {
        rd: RegConstraint,
        base: RegConstraint,
    },
    AtomicStore {
        rd: RegConstraint,
        src: RegConstraint,
        base: RegConstraint,
    },
    VectorSetVl,
    VectorSetIvli,
    VectorLoad {
        masked: bool,
    },
    VectorStore {
        masked: bool,
    },
    VectorAlu {
        rd: RegConstraint,
        lhs: RegConstraint,
        rhs: RegConstraint,
        masked: bool,
        /// Whether a synthetic trailing old-vd operand is admitted. The
        /// operand is a machine-level use for undisturbed vector policies and
        /// is not part of the encoded RVV instruction.
        allows_merge: bool,
    },
    VectorUnary {
        rd: RegConstraint,
        src: RegConstraint,
        /// Whether a synthetic trailing old-vd operand is admitted. The
        /// operand is a machine-level use and is not encoded.
        allows_merge: bool,
    },
    Fence,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum OperandRole {
    Use,
    Def,
}

impl OperandProfile {
    pub(super) fn operand_role(self, index: usize) -> Option<OperandRole> {
        use OperandProfile::{
            AtomicLoad, AtomicStore, Branch, Csr, CsrImm, I, J, Jalr, Load, R, R4, Store, U, Unary,
            VectorAlu, VectorLoad, VectorSetIvli, VectorSetVl, VectorStore, VectorUnary,
        };
        match (self, index) {
            (R { .. }, 0) | (R4 { .. }, 0) => Some(OperandRole::Def),
            (R { .. }, 1 | 2) | (R4 { .. }, 1..=3) => Some(OperandRole::Use),
            (I { .. } | Unary { .. } | Load { .. } | Jalr { .. } | AtomicLoad { .. }, 0) => {
                Some(OperandRole::Def)
            }
            (I { .. } | Unary { .. } | Load { .. } | Jalr { .. } | AtomicLoad { .. }, 1) => {
                Some(OperandRole::Use)
            }
            (Store { .. } | Branch { .. }, 0 | 1) => Some(OperandRole::Use),
            (U { .. } | J { .. } | CsrImm { .. }, 0) => Some(OperandRole::Def),
            (Csr { .. }, 0) => Some(OperandRole::Def),
            (Csr { .. }, 2) => Some(OperandRole::Use),
            (AtomicStore { .. }, 0) => Some(OperandRole::Def),
            (AtomicStore { .. }, 1 | 2) => Some(OperandRole::Use),
            (VectorSetVl, 0) | (VectorSetIvli, 0) | (VectorLoad { .. }, 0) => {
                Some(OperandRole::Def)
            }
            (VectorSetVl, 1) | (VectorLoad { .. }, 1) => Some(OperandRole::Use),
            (VectorLoad { masked: false }, 2) | (VectorLoad { masked: true }, 2 | 3) => {
                Some(OperandRole::Use)
            }
            (VectorStore { masked: false }, 0 | 1) | (VectorStore { masked: true }, 0..=2) => {
                Some(OperandRole::Use)
            }
            (VectorAlu { .. }, 0) => Some(OperandRole::Def),
            (VectorAlu { .. }, 1 | 2) => Some(OperandRole::Use),
            (VectorAlu { masked: true, .. }, 3) => Some(OperandRole::Use),
            (
                VectorAlu {
                    masked: false,
                    allows_merge: true,
                    ..
                },
                3,
            )
            | (
                VectorAlu {
                    masked: true,
                    allows_merge: true,
                    ..
                },
                4,
            ) => Some(OperandRole::Use),
            (VectorUnary { .. }, 0) => Some(OperandRole::Def),
            (VectorUnary { .. }, 1) => Some(OperandRole::Use),
            (
                VectorUnary {
                    allows_merge: true, ..
                },
                2,
            ) => Some(OperandRole::Use),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PseudoOpcode {
    Copy,
    LoadImm,
    LoadAddress,
    FrameAddress,
    SpillLoad,
    SpillStore,
    Call,
    Return,
    ParallelCopy,
    JumpTable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MachineOpcode {
    Rv(RvOpcode),
    Pseudo(PseudoOpcode),
}

impl MachineOpcode {
    pub fn mnemonic(self) -> &'static str {
        match self {
            MachineOpcode::Rv(opcode) => opcode.mnemonic(),
            MachineOpcode::Pseudo(opcode) => opcode.mnemonic(),
        }
    }

    pub(super) fn operand_role(self, index: usize) -> Option<OperandRole> {
        match self {
            MachineOpcode::Rv(opcode) => opcode.profile().operand_role(index),
            MachineOpcode::Pseudo(opcode) => opcode.operand_role(index),
        }
    }
}

impl PseudoOpcode {
    pub fn mnemonic(self) -> &'static str {
        match self {
            PseudoOpcode::Copy => "pseudo.copy",
            PseudoOpcode::LoadImm => "pseudo.li",
            PseudoOpcode::LoadAddress => "pseudo.la",
            PseudoOpcode::FrameAddress => "pseudo.frameaddr",
            PseudoOpcode::SpillLoad => "pseudo.spill.load",
            PseudoOpcode::SpillStore => "pseudo.spill.store",
            PseudoOpcode::Call => "pseudo.call",
            PseudoOpcode::Return => "pseudo.ret",
            PseudoOpcode::ParallelCopy => "pseudo.parallelcopy",
            PseudoOpcode::JumpTable => "pseudo.jumptable",
        }
    }

    const fn operand_role(self, index: usize) -> Option<OperandRole> {
        match (self, index) {
            (PseudoOpcode::Copy, 0)
            | (
                PseudoOpcode::LoadImm
                | PseudoOpcode::LoadAddress
                | PseudoOpcode::FrameAddress
                | PseudoOpcode::SpillLoad,
                0,
            ) => Some(OperandRole::Def),
            (PseudoOpcode::Copy, 1) | (PseudoOpcode::SpillStore | PseudoOpcode::JumpTable, 0) => {
                Some(OperandRole::Use)
            }
            (PseudoOpcode::ParallelCopy, index) => Some(if index % 2 == 0 {
                OperandRole::Def
            } else {
                OperandRole::Use
            }),
            (
                PseudoOpcode::Call
                | PseudoOpcode::Return
                | PseudoOpcode::LoadImm
                | PseudoOpcode::LoadAddress
                | PseudoOpcode::FrameAddress
                | PseudoOpcode::SpillLoad
                | PseudoOpcode::SpillStore
                | PseudoOpcode::JumpTable,
                _,
            )
            | (PseudoOpcode::Copy, _) => None,
        }
    }
}

macro_rules! rv_opcodes {
    ($($name:ident => $mnemonic:literal,)*) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        #[repr(usize)]
        pub enum RvOpcode {
            $($name,)*
        }

        impl RvOpcode {
            pub fn mnemonic(self) -> &'static str {
                RV_OPCODE_MNEMONICS[self as usize]
            }
        }

        const RV_OPCODE_MNEMONICS: &[&str] = &[$($mnemonic,)*];
        const ALL_RV_OPCODES: &[RvOpcode] = &[$(RvOpcode::$name,)*];
    };
}

rv_opcodes! {
    Lui => "lui",
    Auipc => "auipc",
    Jal => "jal",
    Jalr => "jalr",
    Beq => "beq",
    Bne => "bne",
    Blt => "blt",
    Bge => "bge",
    Bltu => "bltu",
    Bgeu => "bgeu",
    Lb => "lb",
    Lh => "lh",
    Lw => "lw",
    Lbu => "lbu",
    Lhu => "lhu",
    Lwu => "lwu",
    Ld => "ld",
    Sb => "sb",
    Sh => "sh",
    Sw => "sw",
    Sd => "sd",
    Addi => "addi",
    Slti => "slti",
    Sltiu => "sltiu",
    Xori => "xori",
    Ori => "ori",
    Andi => "andi",
    Slli => "slli",
    Srli => "srli",
    Srai => "srai",
    Addiw => "addiw",
    Slliw => "slliw",
    Srliw => "srliw",
    Sraiw => "sraiw",
    Add => "add",
    Sub => "sub",
    Sll => "sll",
    Slt => "slt",
    Sltu => "sltu",
    Xor => "xor",
    Srl => "srl",
    Sra => "sra",
    Or => "or",
    And => "and",
    Addw => "addw",
    Subw => "subw",
    Sllw => "sllw",
    Srlw => "srlw",
    Sraw => "sraw",
    Fence => "fence",
    Ecall => "ecall",
    Ebreak => "ebreak",
    Mul => "mul",
    Mulh => "mulh",
    Mulhsu => "mulhsu",
    Mulhu => "mulhu",
    Div => "div",
    Divu => "divu",
    Rem => "rem",
    Remu => "remu",
    Mulw => "mulw",
    Divw => "divw",
    Divuw => "divuw",
    Remw => "remw",
    Remuw => "remuw",
    LrW => "lr.w",
    ScW => "sc.w",
    AmoSwapW => "amoswap.w",
    AmoAddW => "amoadd.w",
    AmoXorW => "amoxor.w",
    AmoAndW => "amoand.w",
    AmoOrW => "amoor.w",
    AmoMinW => "amomin.w",
    AmoMaxW => "amomax.w",
    AmoMinuW => "amominu.w",
    AmoMaxuW => "amomaxu.w",
    LrD => "lr.d",
    ScD => "sc.d",
    AmoSwapD => "amoswap.d",
    AmoAddD => "amoadd.d",
    AmoXorD => "amoxor.d",
    AmoAndD => "amoand.d",
    AmoOrD => "amoor.d",
    AmoMinD => "amomin.d",
    AmoMaxD => "amomax.d",
    AmoMinuD => "amominu.d",
    AmoMaxuD => "amomaxu.d",
    Flw => "flw",
    Fsw => "fsw",
    FmaddS => "fmadd.s",
    FmsubS => "fmsub.s",
    FnmsubS => "fnmsub.s",
    FnmaddS => "fnmadd.s",
    FaddS => "fadd.s",
    FsubS => "fsub.s",
    FmulS => "fmul.s",
    FdivS => "fdiv.s",
    FsqrtS => "fsqrt.s",
    FsgnjS => "fsgnj.s",
    FsgnjnS => "fsgnjn.s",
    FsgnjxS => "fsgnjx.s",
    FminS => "fmin.s",
    FmaxS => "fmax.s",
    FcvtWS => "fcvt.w.s",
    FcvtWuS => "fcvt.wu.s",
    FcvtLS => "fcvt.l.s",
    FcvtLuS => "fcvt.lu.s",
    FmvXW => "fmv.x.w",
    FeqS => "feq.s",
    FltS => "flt.s",
    FleS => "fle.s",
    FclassS => "fclass.s",
    FcvtSW => "fcvt.s.w",
    FcvtSWu => "fcvt.s.wu",
    FcvtSL => "fcvt.s.l",
    FcvtSLu => "fcvt.s.lu",
    FmvWX => "fmv.w.x",
    Fld => "fld",
    Fsd => "fsd",
    FmaddD => "fmadd.d",
    FmsubD => "fmsub.d",
    FnmsubD => "fnmsub.d",
    FnmaddD => "fnmadd.d",
    FaddD => "fadd.d",
    FsubD => "fsub.d",
    FmulD => "fmul.d",
    FdivD => "fdiv.d",
    FsqrtD => "fsqrt.d",
    FsgnjD => "fsgnj.d",
    FsgnjnD => "fsgnjn.d",
    FsgnjxD => "fsgnjx.d",
    FminD => "fmin.d",
    FmaxD => "fmax.d",
    FcvtSD => "fcvt.s.d",
    FcvtDS => "fcvt.d.s",
    FcvtWD => "fcvt.w.d",
    FcvtWuD => "fcvt.wu.d",
    FcvtLD => "fcvt.l.d",
    FcvtLuD => "fcvt.lu.d",
    FmvXD => "fmv.x.d",
    FeqD => "feq.d",
    FltD => "flt.d",
    FleD => "fle.d",
    FclassD => "fclass.d",
    FcvtDW => "fcvt.d.w",
    FcvtDWu => "fcvt.d.wu",
    FcvtDL => "fcvt.d.l",
    FcvtDLu => "fcvt.d.lu",
    FmvDX => "fmv.d.x",
    Csrrw => "csrrw",
    Csrrs => "csrrs",
    Csrrc => "csrrc",
    Csrrwi => "csrrwi",
    Csrrsi => "csrrsi",
    Csrrci => "csrrci",
    FenceI => "fence.i",
    Vsetvli => "vsetvli",
    Vsetivli => "vsetivli",
    Vle8V => "vle8.v",
    Vse8V => "vse8.v",
    Vse8VMasked => "vse8.v",
    Vle16V => "vle16.v",
    Vse16V => "vse16.v",
    Vse16VMasked => "vse16.v",
    Vle32V => "vle32.v",
    Vle32VMasked => "vle32.v",
    Vse32V => "vse32.v",
    Vse32VMasked => "vse32.v",
    Vle64V => "vle64.v",
    Vse64V => "vse64.v",
    Vse64VMasked => "vse64.v",
    VaddVv => "vadd.vv",
    VaddVvMasked => "vadd.vv",
    VaddVx => "vadd.vx",
    VaddVxMasked => "vadd.vx",
    VsubVv => "vsub.vv",
    VsubVvMasked => "vsub.vv",
    VmulVv => "vmul.vv",
    VmulVvMasked => "vmul.vv",
    VandVv => "vand.vv",
    VandVvMasked => "vand.vv",
    VorVv => "vor.vv",
    VorVvMasked => "vor.vv",
    VxorVv => "vxor.vv",
    VxorVvMasked => "vxor.vv",
    VmseqVv => "vmseq.vv",
    VmsltVv => "vmslt.vv",
    VmseqVvMasked => "vmseq.vv",
    VmsltVvMasked => "vmslt.vv",
    VmvVx => "vmv.v.x",
}

const RV64GC_OPCODE_COUNT: usize = RvOpcode::Vsetvli as usize;

const fn rv64gc_opcodes() -> [RvOpcode; RV64GC_OPCODE_COUNT] {
    let mut result = [RvOpcode::Lui; RV64GC_OPCODE_COUNT];
    let mut index = 0usize;
    while index < RV64GC_OPCODE_COUNT {
        result[index] = ALL_RV_OPCODES[index];
        index += 1;
    }
    result
}

const RV64GC_OPCODES: [RvOpcode; RV64GC_OPCODE_COUNT] = rv64gc_opcodes();
pub const ALL_RV64GC_OPCODES: &[RvOpcode] = &RV64GC_OPCODES;

pub const ALL_RVV10_OPCODES: &[RvOpcode] = &[
    RvOpcode::Vsetvli,
    RvOpcode::Vsetivli,
    RvOpcode::Vle8V,
    RvOpcode::Vse8V,
    RvOpcode::Vse8VMasked,
    RvOpcode::Vle16V,
    RvOpcode::Vse16V,
    RvOpcode::Vse16VMasked,
    RvOpcode::Vle32V,
    RvOpcode::Vle32VMasked,
    RvOpcode::Vse32V,
    RvOpcode::Vse32VMasked,
    RvOpcode::Vle64V,
    RvOpcode::Vse64V,
    RvOpcode::Vse64VMasked,
    RvOpcode::VaddVv,
    RvOpcode::VaddVvMasked,
    RvOpcode::VaddVx,
    RvOpcode::VaddVxMasked,
    RvOpcode::VsubVv,
    RvOpcode::VsubVvMasked,
    RvOpcode::VmulVv,
    RvOpcode::VmulVvMasked,
    RvOpcode::VandVv,
    RvOpcode::VandVvMasked,
    RvOpcode::VorVv,
    RvOpcode::VorVvMasked,
    RvOpcode::VxorVv,
    RvOpcode::VxorVvMasked,
    RvOpcode::VmseqVv,
    RvOpcode::VmsltVv,
    RvOpcode::VmseqVvMasked,
    RvOpcode::VmsltVvMasked,
    RvOpcode::VmvVx,
];

impl RvOpcode {
    pub fn extension(self) -> RvExtension {
        use RvOpcode::*;
        match self {
            Mul | Mulh | Mulhsu | Mulhu | Div | Divu | Rem | Remu | Mulw | Divw | Divuw | Remw
            | Remuw => RvExtension::M,
            LrW | ScW | AmoSwapW | AmoAddW | AmoXorW | AmoAndW | AmoOrW | AmoMinW | AmoMaxW
            | AmoMinuW | AmoMaxuW | LrD | ScD | AmoSwapD | AmoAddD | AmoXorD | AmoAndD | AmoOrD
            | AmoMinD | AmoMaxD | AmoMinuD | AmoMaxuD => RvExtension::A,
            Flw | Fsw | FmaddS | FmsubS | FnmsubS | FnmaddS | FaddS | FsubS | FmulS | FdivS
            | FsqrtS | FsgnjS | FsgnjnS | FsgnjxS | FminS | FmaxS | FcvtWS | FcvtWuS | FcvtLS
            | FcvtLuS | FmvXW | FeqS | FltS | FleS | FclassS | FcvtSW | FcvtSWu | FcvtSL
            | FcvtSLu | FmvWX => RvExtension::F,
            Fld | Fsd | FmaddD | FmsubD | FnmsubD | FnmaddD | FaddD | FsubD | FmulD | FdivD
            | FsqrtD | FsgnjD | FsgnjnD | FsgnjxD | FminD | FmaxD | FcvtSD | FcvtDS | FcvtWD
            | FcvtWuD | FcvtLD | FcvtLuD | FmvXD | FeqD | FltD | FleD | FclassD | FcvtDW
            | FcvtDWu | FcvtDL | FcvtDLu | FmvDX => RvExtension::D,
            Csrrw | Csrrs | Csrrc | Csrrwi | Csrrsi | Csrrci => RvExtension::Zicsr,
            FenceI => RvExtension::Zifencei,
            Vsetvli | Vsetivli | Vle8V | Vse8V | Vse8VMasked | Vle16V | Vse16V | Vse16VMasked
            | Vle32V | Vle32VMasked | Vse32V | Vse32VMasked | Vle64V | Vse64V | Vse64VMasked
            | VaddVv | VaddVvMasked | VaddVx | VaddVxMasked | VsubVv | VsubVvMasked | VmulVv
            | VmulVvMasked | VandVv | VandVvMasked | VorVv | VorVvMasked | VxorVv
            | VxorVvMasked | VmseqVv | VmsltVv => RvExtension::V,
            VmseqVvMasked | VmsltVvMasked | VmvVx => RvExtension::V,
            _ => RvExtension::I,
        }
    }

    pub fn profile(self) -> OperandProfile {
        use RvOpcode::*;
        match self {
            Lui | Auipc => OperandProfile::U {
                rd: RegConstraint::Int,
                imm: ImmConstraint::U20,
            },
            Jal => OperandProfile::J {
                rd: RegConstraint::Int,
            },
            Jalr => OperandProfile::Jalr {
                rd: RegConstraint::Int,
                base: RegConstraint::Int,
                offset: ImmConstraint::I12,
            },
            Beq | Bne | Blt | Bge | Bltu | Bgeu => OperandProfile::Branch {
                rs1: RegConstraint::Int,
                rs2: RegConstraint::Int,
            },
            Lb | Lh | Lw | Lbu | Lhu | Lwu | Ld => OperandProfile::Load {
                rd: RegConstraint::Int,
                base: RegConstraint::Int,
                offset: ImmConstraint::I12,
            },
            Sb | Sh | Sw | Sd => OperandProfile::Store {
                src: RegConstraint::Int,
                base: RegConstraint::Int,
                offset: ImmConstraint::I12,
            },
            Addi | Slti | Sltiu | Xori | Ori | Andi | Addiw => OperandProfile::I {
                rd: RegConstraint::Int,
                rs1: RegConstraint::Int,
                imm: ImmConstraint::I12,
            },
            Slli | Srli | Srai => OperandProfile::I {
                rd: RegConstraint::Int,
                rs1: RegConstraint::Int,
                imm: ImmConstraint::Shamt6,
            },
            Slliw | Srliw | Sraiw => OperandProfile::I {
                rd: RegConstraint::Int,
                rs1: RegConstraint::Int,
                imm: ImmConstraint::Shamt5,
            },
            Add | Sub | Sll | Slt | Sltu | Xor | Srl | Sra | Or | And | Addw | Subw | Sllw
            | Srlw | Sraw | Mul | Mulh | Mulhsu | Mulhu | Div | Divu | Rem | Remu | Mulw | Divw
            | Divuw | Remw | Remuw => OperandProfile::R {
                rd: RegConstraint::Int,
                rs1: RegConstraint::Int,
                rs2: RegConstraint::Int,
            },
            Fence => OperandProfile::Fence,
            Ecall | Ebreak | FenceI => OperandProfile::None,
            LrW | LrD => OperandProfile::AtomicLoad {
                rd: RegConstraint::Int,
                base: RegConstraint::Int,
            },
            ScW | AmoSwapW | AmoAddW | AmoXorW | AmoAndW | AmoOrW | AmoMinW | AmoMaxW
            | AmoMinuW | AmoMaxuW | ScD | AmoSwapD | AmoAddD | AmoXorD | AmoAndD | AmoOrD
            | AmoMinD | AmoMaxD | AmoMinuD | AmoMaxuD => OperandProfile::AtomicStore {
                rd: RegConstraint::Int,
                src: RegConstraint::Int,
                base: RegConstraint::Int,
            },
            Flw | Fld => OperandProfile::Load {
                rd: RegConstraint::Float,
                base: RegConstraint::Int,
                offset: ImmConstraint::I12,
            },
            Fsw | Fsd => OperandProfile::Store {
                src: RegConstraint::Float,
                base: RegConstraint::Int,
                offset: ImmConstraint::I12,
            },
            FmaddS | FmsubS | FnmsubS | FnmaddS | FmaddD | FmsubD | FnmsubD | FnmaddD => {
                OperandProfile::R4 {
                    rd: RegConstraint::Float,
                    rs1: RegConstraint::Float,
                    rs2: RegConstraint::Float,
                    rs3: RegConstraint::Float,
                }
            }
            FsqrtS | FsqrtD | FclassS | FclassD => OperandProfile::Unary {
                rd: if matches!(self, FclassS | FclassD) {
                    RegConstraint::Int
                } else {
                    RegConstraint::Float
                },
                rs1: RegConstraint::Float,
            },
            FaddS | FsubS | FmulS | FdivS | FsgnjS | FsgnjnS | FsgnjxS | FminS | FmaxS | FaddD
            | FsubD | FmulD | FdivD | FsgnjD | FsgnjnD | FsgnjxD | FminD | FmaxD => {
                OperandProfile::R {
                    rd: RegConstraint::Float,
                    rs1: RegConstraint::Float,
                    rs2: RegConstraint::Float,
                }
            }
            FcvtWS | FcvtWuS | FcvtLS | FcvtLuS | FmvXW | FcvtWD | FcvtWuD | FcvtLD | FcvtLuD
            | FmvXD | FeqS | FltS | FleS | FeqD | FltD | FleD => {
                if matches!(self, FeqS | FltS | FleS | FeqD | FltD | FleD) {
                    OperandProfile::R {
                        rd: RegConstraint::Int,
                        rs1: RegConstraint::Float,
                        rs2: RegConstraint::Float,
                    }
                } else {
                    OperandProfile::Unary {
                        rd: RegConstraint::Int,
                        rs1: RegConstraint::Float,
                    }
                }
            }
            FcvtSW | FcvtSWu | FcvtSL | FcvtSLu | FmvWX | FcvtDW | FcvtDWu | FcvtDL | FcvtDLu
            | FmvDX => OperandProfile::Unary {
                rd: RegConstraint::Float,
                rs1: RegConstraint::Int,
            },
            FcvtSD | FcvtDS => OperandProfile::Unary {
                rd: RegConstraint::Float,
                rs1: RegConstraint::Float,
            },
            Csrrw | Csrrs | Csrrc => OperandProfile::Csr {
                rd: RegConstraint::Int,
                rs1: RegConstraint::Int,
            },
            Csrrwi | Csrrsi | Csrrci => OperandProfile::CsrImm {
                rd: RegConstraint::Int,
                imm: ImmConstraint::UImm5,
            },
            Vsetvli => OperandProfile::VectorSetVl,
            Vsetivli => OperandProfile::VectorSetIvli,
            Vle8V => OperandProfile::VectorLoad { masked: false },
            Vse8V => OperandProfile::VectorStore { masked: false },
            Vse8VMasked => OperandProfile::VectorStore { masked: true },
            Vle16V => OperandProfile::VectorLoad { masked: false },
            Vse16V => OperandProfile::VectorStore { masked: false },
            Vse16VMasked => OperandProfile::VectorStore { masked: true },
            Vle32V => OperandProfile::VectorLoad { masked: false },
            Vle32VMasked => OperandProfile::VectorLoad { masked: true },
            Vse32V => OperandProfile::VectorStore { masked: false },
            Vse32VMasked => OperandProfile::VectorStore { masked: true },
            Vle64V => OperandProfile::VectorLoad { masked: false },
            Vse64V => OperandProfile::VectorStore { masked: false },
            Vse64VMasked => OperandProfile::VectorStore { masked: true },
            VaddVv | VsubVv | VmulVv | VandVv | VorVv | VxorVv => OperandProfile::VectorAlu {
                rd: RegConstraint::Vector,
                lhs: RegConstraint::Vector,
                rhs: RegConstraint::Vector,
                masked: false,
                allows_merge: true,
            },
            VaddVvMasked | VsubVvMasked | VmulVvMasked | VandVvMasked | VorVvMasked
            | VxorVvMasked => OperandProfile::VectorAlu {
                rd: RegConstraint::Vector,
                lhs: RegConstraint::Vector,
                rhs: RegConstraint::Vector,
                masked: true,
                allows_merge: true,
            },
            VaddVx => OperandProfile::VectorAlu {
                rd: RegConstraint::Vector,
                lhs: RegConstraint::Vector,
                rhs: RegConstraint::Int,
                masked: false,
                allows_merge: true,
            },
            VaddVxMasked => OperandProfile::VectorAlu {
                rd: RegConstraint::Vector,
                lhs: RegConstraint::Vector,
                rhs: RegConstraint::Int,
                masked: true,
                allows_merge: true,
            },
            VmseqVv | VmsltVv => OperandProfile::VectorAlu {
                rd: RegConstraint::Mask,
                lhs: RegConstraint::Vector,
                rhs: RegConstraint::Vector,
                masked: false,
                allows_merge: false,
            },
            VmseqVvMasked | VmsltVvMasked => OperandProfile::VectorAlu {
                rd: RegConstraint::Mask,
                lhs: RegConstraint::Vector,
                rhs: RegConstraint::Vector,
                masked: true,
                allows_merge: false,
            },
            VmvVx => OperandProfile::VectorUnary {
                rd: RegConstraint::Vector,
                src: RegConstraint::Int,
                allows_merge: true,
            },
        }
    }

    pub fn may_load(self) -> bool {
        matches!(
            self.profile(),
            OperandProfile::Load { .. }
                | OperandProfile::AtomicLoad { .. }
                | OperandProfile::VectorLoad { .. }
        )
    }

    pub fn may_store(self) -> bool {
        matches!(
            self.profile(),
            OperandProfile::Store { .. }
                | OperandProfile::AtomicStore { .. }
                | OperandProfile::VectorStore { .. }
        )
    }

    pub fn writes_vector_state(self) -> bool {
        matches!(self, RvOpcode::Vsetvli | RvOpcode::Vsetivli)
    }

    pub fn requires_vector_state(self) -> bool {
        self.extension() == RvExtension::V && !self.writes_vector_state()
    }

    pub fn is_branch(self) -> bool {
        matches!(
            self.profile(),
            OperandProfile::Branch { .. } | OperandProfile::J { .. } | OperandProfile::Jalr { .. }
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{
        MachineOpcode, OperandProfile, OperandRole, PseudoOpcode, RegConstraint, RvExtension,
        RvOpcode,
    };

    #[test]
    fn operand_roles_cover_irregular_machine_forms() {
        let csr = MachineOpcode::Rv(RvOpcode::Csrrw);
        assert_eq!(csr.operand_role(0), Some(OperandRole::Def));
        assert_eq!(csr.operand_role(1), None);
        assert_eq!(csr.operand_role(2), Some(OperandRole::Use));

        let atomic = MachineOpcode::Rv(RvOpcode::ScW);
        assert_eq!(atomic.operand_role(0), Some(OperandRole::Def));
        assert_eq!(atomic.operand_role(1), Some(OperandRole::Use));
        assert_eq!(atomic.operand_role(2), Some(OperandRole::Use));

        let copies = MachineOpcode::Pseudo(PseudoOpcode::ParallelCopy);
        assert_eq!(copies.operand_role(2), Some(OperandRole::Def));
        assert_eq!(copies.operand_role(3), Some(OperandRole::Use));
    }

    #[test]
    fn rvv_profiles_expose_register_state_and_memory_effects() {
        let masked_add = MachineOpcode::Rv(RvOpcode::VaddVvMasked);
        assert_eq!(masked_add.operand_role(0), Some(OperandRole::Def));
        assert_eq!(masked_add.operand_role(3), Some(OperandRole::Use));
        assert_eq!(masked_add.operand_role(4), Some(OperandRole::Use));
        assert!(matches!(
            RvOpcode::VaddVvMasked.profile(),
            OperandProfile::VectorAlu {
                rd: RegConstraint::Vector,
                lhs: RegConstraint::Vector,
                rhs: RegConstraint::Vector,
                masked: true,
                allows_merge: true,
            }
        ));

        assert_eq!(RvOpcode::Vsetvli.extension(), RvExtension::V);
        assert!(RvOpcode::Vsetvli.writes_vector_state());
        assert!(!RvOpcode::Vsetvli.requires_vector_state());
        assert!(RvOpcode::VaddVv.requires_vector_state());
        assert!(RvOpcode::Vle32V.may_load());
        assert!(RvOpcode::Vse32VMasked.may_store());

        let scalar_broadcast = MachineOpcode::Rv(RvOpcode::VmvVx);
        assert_eq!(scalar_broadcast.operand_role(0), Some(OperandRole::Def));
        assert_eq!(scalar_broadcast.operand_role(1), Some(OperandRole::Use));
        assert_eq!(scalar_broadcast.operand_role(2), Some(OperandRole::Use));
    }
}
