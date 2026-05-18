use super::RegClass;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RvExtension {
    I,
    M,
    A,
    F,
    D,
    Zicsr,
    Zifencei,
    C,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RegConstraint {
    Int,
    Float,
}

impl RegConstraint {
    pub fn matches(self, class: RegClass) -> bool {
        matches!(
            (self, class),
            (RegConstraint::Int, RegClass::Int) | (RegConstraint::Float, RegClass::Float)
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ImmConstraint {
    Any,
    I12,
    U20,
    Shamt5,
    Shamt6,
    Csr,
    UImm5,
}

impl ImmConstraint {
    pub fn contains(self, value: i64) -> bool {
        match self {
            ImmConstraint::Any => true,
            ImmConstraint::I12 => (-2048..=2047).contains(&value),
            ImmConstraint::U20 => (0..=0x000f_ffff).contains(&value),
            ImmConstraint::Shamt5 => (0..=31).contains(&value),
            ImmConstraint::Shamt6 => (0..=63).contains(&value),
            ImmConstraint::Csr => (0..=4095).contains(&value),
            ImmConstraint::UImm5 => (0..=31).contains(&value),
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
    Fence,
    Compressed(CompressedProfile),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompressedProfile {
    None,
    Reg,
    RegReg,
    RegImm(ImmConstraint),
    RegRegImm(ImmConstraint),
    RegOffset,
    RegRegOffset,
    Branch,
    Jump,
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
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RvOpcode {
    Lui,
    Auipc,
    Jal,
    Jalr,
    Beq,
    Bne,
    Blt,
    Bge,
    Bltu,
    Bgeu,
    Lb,
    Lh,
    Lw,
    Lbu,
    Lhu,
    Lwu,
    Ld,
    Sb,
    Sh,
    Sw,
    Sd,
    Addi,
    Slti,
    Sltiu,
    Xori,
    Ori,
    Andi,
    Slli,
    Srli,
    Srai,
    Addiw,
    Slliw,
    Srliw,
    Sraiw,
    Add,
    Sub,
    Sll,
    Slt,
    Sltu,
    Xor,
    Srl,
    Sra,
    Or,
    And,
    Addw,
    Subw,
    Sllw,
    Srlw,
    Sraw,
    Fence,
    Ecall,
    Ebreak,
    Mul,
    Mulh,
    Mulhsu,
    Mulhu,
    Div,
    Divu,
    Rem,
    Remu,
    Mulw,
    Divw,
    Divuw,
    Remw,
    Remuw,
    LrW,
    ScW,
    AmoSwapW,
    AmoAddW,
    AmoXorW,
    AmoAndW,
    AmoOrW,
    AmoMinW,
    AmoMaxW,
    AmoMinuW,
    AmoMaxuW,
    LrD,
    ScD,
    AmoSwapD,
    AmoAddD,
    AmoXorD,
    AmoAndD,
    AmoOrD,
    AmoMinD,
    AmoMaxD,
    AmoMinuD,
    AmoMaxuD,
    Flw,
    Fsw,
    FmaddS,
    FmsubS,
    FnmsubS,
    FnmaddS,
    FaddS,
    FsubS,
    FmulS,
    FdivS,
    FsqrtS,
    FsgnjS,
    FsgnjnS,
    FsgnjxS,
    FminS,
    FmaxS,
    FcvtWS,
    FcvtWuS,
    FcvtLS,
    FcvtLuS,
    FmvXW,
    FeqS,
    FltS,
    FleS,
    FclassS,
    FcvtSW,
    FcvtSWu,
    FcvtSL,
    FcvtSLu,
    FmvWX,
    Fld,
    Fsd,
    FmaddD,
    FmsubD,
    FnmsubD,
    FnmaddD,
    FaddD,
    FsubD,
    FmulD,
    FdivD,
    FsqrtD,
    FsgnjD,
    FsgnjnD,
    FsgnjxD,
    FminD,
    FmaxD,
    FcvtSD,
    FcvtDS,
    FcvtWD,
    FcvtWuD,
    FcvtLD,
    FcvtLuD,
    FmvXD,
    FeqD,
    FltD,
    FleD,
    FclassD,
    FcvtDW,
    FcvtDWu,
    FcvtDL,
    FcvtDLu,
    FmvDX,
    Csrrw,
    Csrrs,
    Csrrc,
    Csrrwi,
    Csrrsi,
    Csrrci,
    FenceI,
    CAddi4spn,
    CFld,
    CLw,
    CLd,
    CFsd,
    CSw,
    CSd,
    CNop,
    CAddi,
    CAddiw,
    CLi,
    CAddi16sp,
    CLui,
    CSrli,
    CSrai,
    CAndi,
    CSub,
    CXor,
    COr,
    CAnd,
    CSubw,
    CAddw,
    CJ,
    CBeqz,
    CBnez,
    CSlli,
    CFldsp,
    CLwsp,
    CLdsp,
    CJr,
    CMv,
    Cbreak,
    CJalr,
    CAdd,
    CFsdsp,
    CSwsp,
    CSdsp,
}

impl RvOpcode {
    pub fn mnemonic(self) -> &'static str {
        use RvOpcode::*;
        match self {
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
            CAddi4spn => "c.addi4spn",
            CFld => "c.fld",
            CLw => "c.lw",
            CLd => "c.ld",
            CFsd => "c.fsd",
            CSw => "c.sw",
            CSd => "c.sd",
            CNop => "c.nop",
            CAddi => "c.addi",
            CAddiw => "c.addiw",
            CLi => "c.li",
            CAddi16sp => "c.addi16sp",
            CLui => "c.lui",
            CSrli => "c.srli",
            CSrai => "c.srai",
            CAndi => "c.andi",
            CSub => "c.sub",
            CXor => "c.xor",
            COr => "c.or",
            CAnd => "c.and",
            CSubw => "c.subw",
            CAddw => "c.addw",
            CJ => "c.j",
            CBeqz => "c.beqz",
            CBnez => "c.bnez",
            CSlli => "c.slli",
            CFldsp => "c.fldsp",
            CLwsp => "c.lwsp",
            CLdsp => "c.ldsp",
            CJr => "c.jr",
            CMv => "c.mv",
            Cbreak => "c.ebreak",
            CJalr => "c.jalr",
            CAdd => "c.add",
            CFsdsp => "c.fsdsp",
            CSwsp => "c.swsp",
            CSdsp => "c.sdsp",
        }
    }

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
            CAddi4spn | CFld | CLw | CLd | CFsd | CSw | CSd | CNop | CAddi | CAddiw | CLi
            | CAddi16sp | CLui | CSrli | CSrai | CAndi | CSub | CXor | COr | CAnd | CSubw
            | CAddw | CJ | CBeqz | CBnez | CSlli | CFldsp | CLwsp | CLdsp | CJr | CMv | Cbreak
            | CJalr | CAdd | CFsdsp | CSwsp | CSdsp => RvExtension::C,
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
            CNop | Cbreak => OperandProfile::Compressed(CompressedProfile::None),
            CAddi4spn | CAddi | CAddiw | CLi | CAddi16sp | CLui | CSrli | CSrai | CAndi | CSlli => {
                OperandProfile::Compressed(CompressedProfile::RegImm(ImmConstraint::Any))
            }
            CFld | CLw | CLd | CFldsp | CLwsp | CLdsp => {
                OperandProfile::Compressed(CompressedProfile::RegOffset)
            }
            CFsd | CSw | CSd | CFsdsp | CSwsp | CSdsp => {
                OperandProfile::Compressed(CompressedProfile::RegRegOffset)
            }
            CSub | CXor | COr | CAnd | CSubw | CAddw | CMv | CAdd => {
                OperandProfile::Compressed(CompressedProfile::RegReg)
            }
            CJr | CJalr => OperandProfile::Compressed(CompressedProfile::Reg),
            CJ => OperandProfile::Compressed(CompressedProfile::Jump),
            CBeqz | CBnez => OperandProfile::Compressed(CompressedProfile::Branch),
        }
    }

    pub fn may_load(self) -> bool {
        matches!(
            self,
            RvOpcode::Lb
                | RvOpcode::Lh
                | RvOpcode::Lw
                | RvOpcode::Lbu
                | RvOpcode::Lhu
                | RvOpcode::Lwu
                | RvOpcode::Ld
                | RvOpcode::Flw
                | RvOpcode::Fld
                | RvOpcode::LrW
                | RvOpcode::LrD
                | RvOpcode::CLw
                | RvOpcode::CLd
                | RvOpcode::CFld
                | RvOpcode::CLwsp
                | RvOpcode::CLdsp
                | RvOpcode::CFldsp
        )
    }

    pub fn may_store(self) -> bool {
        matches!(
            self,
            RvOpcode::Sb
                | RvOpcode::Sh
                | RvOpcode::Sw
                | RvOpcode::Sd
                | RvOpcode::Fsw
                | RvOpcode::Fsd
                | RvOpcode::ScW
                | RvOpcode::ScD
                | RvOpcode::AmoSwapW
                | RvOpcode::AmoAddW
                | RvOpcode::AmoXorW
                | RvOpcode::AmoAndW
                | RvOpcode::AmoOrW
                | RvOpcode::AmoMinW
                | RvOpcode::AmoMaxW
                | RvOpcode::AmoMinuW
                | RvOpcode::AmoMaxuW
                | RvOpcode::AmoSwapD
                | RvOpcode::AmoAddD
                | RvOpcode::AmoXorD
                | RvOpcode::AmoAndD
                | RvOpcode::AmoOrD
                | RvOpcode::AmoMinD
                | RvOpcode::AmoMaxD
                | RvOpcode::AmoMinuD
                | RvOpcode::AmoMaxuD
                | RvOpcode::CSw
                | RvOpcode::CSd
                | RvOpcode::CFsd
                | RvOpcode::CSwsp
                | RvOpcode::CSdsp
                | RvOpcode::CFsdsp
        )
    }

    pub fn is_branch(self) -> bool {
        matches!(
            self,
            RvOpcode::Beq
                | RvOpcode::Bne
                | RvOpcode::Blt
                | RvOpcode::Bge
                | RvOpcode::Bltu
                | RvOpcode::Bgeu
                | RvOpcode::Jal
                | RvOpcode::Jalr
                | RvOpcode::CJ
                | RvOpcode::CBeqz
                | RvOpcode::CBnez
                | RvOpcode::CJr
                | RvOpcode::CJalr
        )
    }
}

pub const ALL_RV64GC_OPCODES: &[RvOpcode] = &[
    RvOpcode::Lui,
    RvOpcode::Auipc,
    RvOpcode::Jal,
    RvOpcode::Jalr,
    RvOpcode::Beq,
    RvOpcode::Bne,
    RvOpcode::Blt,
    RvOpcode::Bge,
    RvOpcode::Bltu,
    RvOpcode::Bgeu,
    RvOpcode::Lb,
    RvOpcode::Lh,
    RvOpcode::Lw,
    RvOpcode::Lbu,
    RvOpcode::Lhu,
    RvOpcode::Lwu,
    RvOpcode::Ld,
    RvOpcode::Sb,
    RvOpcode::Sh,
    RvOpcode::Sw,
    RvOpcode::Sd,
    RvOpcode::Addi,
    RvOpcode::Slti,
    RvOpcode::Sltiu,
    RvOpcode::Xori,
    RvOpcode::Ori,
    RvOpcode::Andi,
    RvOpcode::Slli,
    RvOpcode::Srli,
    RvOpcode::Srai,
    RvOpcode::Addiw,
    RvOpcode::Slliw,
    RvOpcode::Srliw,
    RvOpcode::Sraiw,
    RvOpcode::Add,
    RvOpcode::Sub,
    RvOpcode::Sll,
    RvOpcode::Slt,
    RvOpcode::Sltu,
    RvOpcode::Xor,
    RvOpcode::Srl,
    RvOpcode::Sra,
    RvOpcode::Or,
    RvOpcode::And,
    RvOpcode::Addw,
    RvOpcode::Subw,
    RvOpcode::Sllw,
    RvOpcode::Srlw,
    RvOpcode::Sraw,
    RvOpcode::Fence,
    RvOpcode::Ecall,
    RvOpcode::Ebreak,
    RvOpcode::Mul,
    RvOpcode::Mulh,
    RvOpcode::Mulhsu,
    RvOpcode::Mulhu,
    RvOpcode::Div,
    RvOpcode::Divu,
    RvOpcode::Rem,
    RvOpcode::Remu,
    RvOpcode::Mulw,
    RvOpcode::Divw,
    RvOpcode::Divuw,
    RvOpcode::Remw,
    RvOpcode::Remuw,
    RvOpcode::LrW,
    RvOpcode::ScW,
    RvOpcode::AmoSwapW,
    RvOpcode::AmoAddW,
    RvOpcode::AmoXorW,
    RvOpcode::AmoAndW,
    RvOpcode::AmoOrW,
    RvOpcode::AmoMinW,
    RvOpcode::AmoMaxW,
    RvOpcode::AmoMinuW,
    RvOpcode::AmoMaxuW,
    RvOpcode::LrD,
    RvOpcode::ScD,
    RvOpcode::AmoSwapD,
    RvOpcode::AmoAddD,
    RvOpcode::AmoXorD,
    RvOpcode::AmoAndD,
    RvOpcode::AmoOrD,
    RvOpcode::AmoMinD,
    RvOpcode::AmoMaxD,
    RvOpcode::AmoMinuD,
    RvOpcode::AmoMaxuD,
    RvOpcode::Flw,
    RvOpcode::Fsw,
    RvOpcode::FmaddS,
    RvOpcode::FmsubS,
    RvOpcode::FnmsubS,
    RvOpcode::FnmaddS,
    RvOpcode::FaddS,
    RvOpcode::FsubS,
    RvOpcode::FmulS,
    RvOpcode::FdivS,
    RvOpcode::FsqrtS,
    RvOpcode::FsgnjS,
    RvOpcode::FsgnjnS,
    RvOpcode::FsgnjxS,
    RvOpcode::FminS,
    RvOpcode::FmaxS,
    RvOpcode::FcvtWS,
    RvOpcode::FcvtWuS,
    RvOpcode::FcvtLS,
    RvOpcode::FcvtLuS,
    RvOpcode::FmvXW,
    RvOpcode::FeqS,
    RvOpcode::FltS,
    RvOpcode::FleS,
    RvOpcode::FclassS,
    RvOpcode::FcvtSW,
    RvOpcode::FcvtSWu,
    RvOpcode::FcvtSL,
    RvOpcode::FcvtSLu,
    RvOpcode::FmvWX,
    RvOpcode::Fld,
    RvOpcode::Fsd,
    RvOpcode::FmaddD,
    RvOpcode::FmsubD,
    RvOpcode::FnmsubD,
    RvOpcode::FnmaddD,
    RvOpcode::FaddD,
    RvOpcode::FsubD,
    RvOpcode::FmulD,
    RvOpcode::FdivD,
    RvOpcode::FsqrtD,
    RvOpcode::FsgnjD,
    RvOpcode::FsgnjnD,
    RvOpcode::FsgnjxD,
    RvOpcode::FminD,
    RvOpcode::FmaxD,
    RvOpcode::FcvtSD,
    RvOpcode::FcvtDS,
    RvOpcode::FcvtWD,
    RvOpcode::FcvtWuD,
    RvOpcode::FcvtLD,
    RvOpcode::FcvtLuD,
    RvOpcode::FmvXD,
    RvOpcode::FeqD,
    RvOpcode::FltD,
    RvOpcode::FleD,
    RvOpcode::FclassD,
    RvOpcode::FcvtDW,
    RvOpcode::FcvtDWu,
    RvOpcode::FcvtDL,
    RvOpcode::FcvtDLu,
    RvOpcode::FmvDX,
    RvOpcode::Csrrw,
    RvOpcode::Csrrs,
    RvOpcode::Csrrc,
    RvOpcode::Csrrwi,
    RvOpcode::Csrrsi,
    RvOpcode::Csrrci,
    RvOpcode::FenceI,
    RvOpcode::CAddi4spn,
    RvOpcode::CFld,
    RvOpcode::CLw,
    RvOpcode::CLd,
    RvOpcode::CFsd,
    RvOpcode::CSw,
    RvOpcode::CSd,
    RvOpcode::CNop,
    RvOpcode::CAddi,
    RvOpcode::CAddiw,
    RvOpcode::CLi,
    RvOpcode::CAddi16sp,
    RvOpcode::CLui,
    RvOpcode::CSrli,
    RvOpcode::CSrai,
    RvOpcode::CAndi,
    RvOpcode::CSub,
    RvOpcode::CXor,
    RvOpcode::COr,
    RvOpcode::CAnd,
    RvOpcode::CSubw,
    RvOpcode::CAddw,
    RvOpcode::CJ,
    RvOpcode::CBeqz,
    RvOpcode::CBnez,
    RvOpcode::CSlli,
    RvOpcode::CFldsp,
    RvOpcode::CLwsp,
    RvOpcode::CLdsp,
    RvOpcode::CJr,
    RvOpcode::CMv,
    RvOpcode::Cbreak,
    RvOpcode::CJalr,
    RvOpcode::CAdd,
    RvOpcode::CFsdsp,
    RvOpcode::CSwsp,
    RvOpcode::CSdsp,
];
