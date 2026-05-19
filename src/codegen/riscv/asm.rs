pub(crate) fn align_to(value: i64, align: i64) -> i64 {
    ((value + align - 1) / align) * align
}

pub(crate) fn cleanup_asm_lines(lines: Vec<String>) -> Vec<String> {
    let mut out = Vec::with_capacity(lines.len());
    let mut index = 0usize;
    while index < lines.len() {
        let line = &lines[index];
        if is_redundant_self_move(line)
            || is_redundant_self_float_move(line)
            || is_redundant_self_addi_zero(line)
        {
            index += 1;
            continue;
        }
        if let Some(rewritten) = fold_zero_li_into_adjacent_store(&lines, index) {
            out.push(rewritten);
            index += 2;
            continue;
        }
        if let Some(rewritten) = fold_def_into_following_move(&lines, index) {
            out.push(rewritten);
            index += 2;
            continue;
        }
        if let Some(rewritten) = fold_addi_into_adjacent_memory(&lines, index) {
            out.push(rewritten);
            index += 2;
            continue;
        }
        if let Some(rewritten) = fold_branch_over_fallthrough_jump(line, &lines[index + 1..]) {
            out.push(rewritten);
            index += 2;
            continue;
        }
        if jumps_to_next_label(line, &lines[index + 1..]) {
            index += 1;
            continue;
        }
        let normalized = normalize_addi_zero(line);
        if let Some(next) = lines.get(index + 1) {
            let next_normalized = normalize_addi_zero(next);
            if normalized == next_normalized && is_move_like(&normalized) {
                out.push(normalized);
                index += 2;
                continue;
            }
            if are_inverse_moves(&normalized, &next_normalized) {
                out.push(normalized);
                index += 2;
                continue;
            }
        }
        out.push(normalized);
        index += 1;
    }
    out
}

fn is_imm12(value: i64) -> bool {
    (-2048..=2047).contains(&value)
}

#[derive(Debug, Clone, Copy)]
struct AddiInst<'a> {
    dst: &'a str,
    base: &'a str,
    imm: i64,
}

#[derive(Debug, Clone, Copy)]
struct MemoryInst<'a> {
    opcode: &'a str,
    value_reg: &'a str,
    offset: i64,
    base: &'a str,
    is_load: bool,
}

fn fold_zero_li_into_adjacent_store(lines: &[String], index: usize) -> Option<String> {
    let (reg, value) = parse_li(lines.get(index)?)?;
    if value != 0 {
        return None;
    }
    let store = parse_memory_inst(lines.get(index + 1)?)?;
    if store.is_load || store.value_reg != reg {
        return None;
    }
    if !register_dead_after(lines, index + 2, reg) {
        return None;
    }
    Some(format!(
        "\t{} zero, {}({})",
        store.opcode, store.offset, store.base
    ))
}

fn fold_def_into_following_move(lines: &[String], index: usize) -> Option<String> {
    let inst = parse_rewritable_def_inst(lines.get(index)?)?;
    let (move_dst, move_src) = parse_move(lines.get(index + 1)?)?;
    if move_src != inst.dst || move_dst == move_src {
        return None;
    }
    if !is_register_name(move_dst) {
        return None;
    }
    if !register_dead_after(lines, index + 2, move_src) {
        return None;
    }
    Some(rewrite_first_operand(lines.get(index)?, move_dst))
}

fn parse_li(line: &str) -> Option<(&str, i64)> {
    let trimmed = line.trim();
    let rest = trimmed.strip_prefix("li ")?;
    let parts = split_operands(rest);
    if parts.len() == 2 {
        Some((parts[0], parts[1].parse().ok()?))
    } else {
        None
    }
}

#[derive(Debug, Clone, Copy)]
struct RewritableDefInst<'a> {
    dst: &'a str,
}

fn parse_rewritable_def_inst(line: &str) -> Option<RewritableDefInst<'_>> {
    let trimmed = line.trim();
    let (opcode, rest) = trimmed.split_once(' ')?;
    if !opcode_defines_first_operand(opcode) || opcode_has_fixed_destination_shape(opcode) {
        return None;
    }
    let parts = split_operands(rest);
    let dst = parts.first().copied()?;
    if is_register_name(dst) {
        Some(RewritableDefInst { dst })
    } else {
        None
    }
}

fn opcode_has_fixed_destination_shape(opcode: &str) -> bool {
    matches!(opcode, "fcvt.w.s")
}

fn rewrite_first_operand(line: &str, dst: &str) -> String {
    let trimmed = line.trim_start();
    let indent = &line[..line.len() - trimmed.len()];
    let Some((opcode, rest)) = trimmed.split_once(' ') else {
        return line.to_string();
    };
    let mut parts = split_operands(rest);
    if let Some(first) = parts.first_mut() {
        *first = dst;
    }
    format!("{indent}{opcode} {}", parts.join(", "))
}

fn fold_addi_into_adjacent_memory(lines: &[String], index: usize) -> Option<String> {
    let addi = parse_addi(lines.get(index)?)?;
    let memory = parse_memory_inst(lines.get(index + 1)?)?;
    if memory.base != addi.dst {
        return None;
    }
    if !memory.is_load && memory.value_reg == addi.dst {
        return None;
    }
    let offset = addi.imm.checked_add(memory.offset)?;
    if !is_imm12(offset) {
        return None;
    }
    let address_reg_dead = memory.is_load && memory.value_reg == addi.dst
        || register_dead_after(lines, index + 2, addi.dst);
    if !address_reg_dead {
        return None;
    }
    Some(format!(
        "\t{} {}, {}({})",
        memory.opcode, memory.value_reg, offset, addi.base
    ))
}

fn parse_addi(line: &str) -> Option<AddiInst<'_>> {
    let trimmed = line.trim();
    let rest = trimmed.strip_prefix("addi ")?;
    let parts = split_operands(rest);
    if parts.len() != 3 {
        return None;
    }
    Some(AddiInst {
        dst: parts[0],
        base: parts[1],
        imm: parts[2].parse().ok()?,
    })
}

fn parse_memory_inst(line: &str) -> Option<MemoryInst<'_>> {
    let trimmed = line.trim();
    let (opcode, rest) = trimmed.split_once(' ')?;
    let is_load = matches!(opcode, "lw" | "ld" | "flw" | "fld");
    let is_store = matches!(opcode, "sw" | "sd" | "fsw" | "fsd");
    if !is_load && !is_store {
        return None;
    }
    let parts = split_operands(rest);
    if parts.len() != 2 {
        return None;
    }
    let address = parts[1];
    let open = address.find('(')?;
    let close = address.strip_suffix(')')?;
    let offset = address[..open].parse().ok()?;
    let base = &close[open + 1..];
    Some(MemoryInst {
        opcode,
        value_reg: parts[0],
        offset,
        base,
        is_load,
    })
}

fn register_dead_after(lines: &[String], start: usize, reg: &str) -> bool {
    for line in lines.iter().skip(start) {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('.') && !trimmed.ends_with(':') {
            continue;
        }
        if is_label(trimmed) || trimmed == "ret" || trimmed.starts_with("call ") {
            return false;
        }
        if line_uses_register(trimmed, reg) {
            return false;
        }
        if line_defines_register(trimmed, reg) {
            return true;
        }
    }
    false
}

fn is_label(trimmed: &str) -> bool {
    trimmed.ends_with(':')
}

fn line_uses_register(trimmed: &str, reg: &str) -> bool {
    let Some((opcode, rest)) = trimmed.split_once(' ') else {
        return false;
    };
    let operands = split_operands(rest);
    let uses = if opcode_defines_first_operand(opcode) {
        operands.get(1..).unwrap_or(&[])
    } else {
        operands.as_slice()
    };
    uses.iter()
        .any(|operand| operand_mentions_register(operand, reg))
}

fn line_defines_register(trimmed: &str, reg: &str) -> bool {
    let Some((opcode, rest)) = trimmed.split_once(' ') else {
        return false;
    };
    if !opcode_defines_first_operand(opcode) {
        return false;
    }
    split_operands(rest).first().copied() == Some(reg)
}

fn opcode_defines_first_operand(opcode: &str) -> bool {
    !matches!(
        opcode,
        "beq"
            | "bne"
            | "blt"
            | "bge"
            | "j"
            | "jal"
            | "c.beqz"
            | "c.bnez"
            | "c.j"
            | "sw"
            | "sd"
            | "fsw"
            | "fsd"
    )
}

fn operand_mentions_register(operand: &str, reg: &str) -> bool {
    operand
        .split(|ch: char| ch == '(' || ch == ')' || ch == ',' || ch.is_whitespace())
        .any(|token| token == reg)
}

fn is_register_name(value: &str) -> bool {
    matches!(
        value,
        "zero"
            | "ra"
            | "sp"
            | "gp"
            | "tp"
            | "t0"
            | "t1"
            | "t2"
            | "s0"
            | "fp"
            | "s1"
            | "a0"
            | "a1"
            | "a2"
            | "a3"
            | "a4"
            | "a5"
            | "a6"
            | "a7"
            | "s2"
            | "s3"
            | "s4"
            | "s5"
            | "s6"
            | "s7"
            | "s8"
            | "s9"
            | "s10"
            | "s11"
            | "t3"
            | "t4"
            | "t5"
            | "t6"
            | "ft0"
            | "ft1"
            | "ft2"
            | "ft3"
            | "ft4"
            | "ft5"
            | "ft6"
            | "ft7"
            | "fs0"
            | "fs1"
            | "fa0"
            | "fa1"
            | "fa2"
            | "fa3"
            | "fa4"
            | "fa5"
            | "fa6"
            | "fa7"
            | "fs2"
            | "fs3"
            | "fs4"
            | "fs5"
            | "fs6"
            | "fs7"
            | "fs8"
            | "fs9"
            | "fs10"
            | "fs11"
            | "ft8"
            | "ft9"
            | "ft10"
            | "ft11"
    )
}

fn is_redundant_self_move(line: &str) -> bool {
    parse_move(line).is_some_and(|(dst, src)| dst == src)
}

fn is_redundant_self_float_move(line: &str) -> bool {
    parse_float_move(line).is_some_and(|(dst, src)| dst == src)
}

fn is_redundant_self_addi_zero(line: &str) -> bool {
    let trimmed = line.trim();
    let Some(rest) = trimmed.strip_prefix("addi ") else {
        return false;
    };
    let parts = split_operands(rest);
    parts.len() == 3 && parts[0] == parts[1] && parts[2] == "0"
}

fn normalize_addi_zero(line: &str) -> String {
    let trimmed = line.trim();
    let Some(rest) = trimmed.strip_prefix("addi ") else {
        return line.to_string();
    };
    let parts = split_operands(rest);
    if parts.len() == 3 && parts[2] == "0" {
        format!("\tmv {}, {}", parts[0], parts[1])
    } else {
        line.to_string()
    }
}

fn split_operands(rest: &str) -> Vec<&str> {
    rest.split(',').map(str::trim).collect()
}

fn are_inverse_moves(first: &str, second: &str) -> bool {
    if let (Some((first_dst, first_src)), Some((second_dst, second_src))) =
        (parse_move(first), parse_move(second))
    {
        return first_dst == second_src && first_src == second_dst;
    }

    if let (Some((first_dst, first_src)), Some((second_dst, second_src))) =
        (parse_float_move(first), parse_float_move(second))
    {
        return first_dst == second_src && first_src == second_dst;
    }

    false
}

fn parse_move(line: &str) -> Option<(&str, &str)> {
    let trimmed = line.trim();
    let rest = trimmed.strip_prefix("mv ")?;
    let parts = split_operands(rest);
    if parts.len() == 2 {
        Some((parts[0], parts[1]))
    } else {
        None
    }
}

fn parse_float_move(line: &str) -> Option<(&str, &str)> {
    let trimmed = line.trim();
    let rest = trimmed.strip_prefix("fsgnj.s ")?;
    let parts = split_operands(rest);
    if parts.len() == 3 && parts[1] == parts[2] {
        Some((parts[0], parts[1]))
    } else {
        None
    }
}

fn is_move_like(line: &str) -> bool {
    parse_move(line).is_some() || parse_float_move(line).is_some()
}

#[derive(Debug, Clone, Copy)]
struct ConditionalBranch<'a> {
    opcode: &'a str,
    operands: [&'a str; 2],
    target: &'a str,
}

fn fold_branch_over_fallthrough_jump(line: &str, following: &[String]) -> Option<String> {
    let branch = parse_conditional_branch(line)?;
    let jump_target = following
        .first()
        .and_then(|line| parse_unconditional_jump(line))?;
    let fallthrough_label = following
        .iter()
        .skip(1)
        .map(|line| line.trim())
        .find(|line| !line.is_empty())?;
    if fallthrough_label != format!("{}:", branch.target) {
        return None;
    }
    Some(branch.invert_to(jump_target))
}

impl ConditionalBranch<'_> {
    fn invert_to(self, target: &str) -> String {
        let inverse = match self.opcode {
            "beq" => "bne",
            "bne" => "beq",
            "blt" => "bge",
            "bge" => "blt",
            "c.beqz" => "c.bnez",
            "c.bnez" => "c.beqz",
            _ => unreachable!("conditional branch parser returned invalid opcode"),
        };
        if inverse.starts_with("c.") {
            format!("\t{inverse} {}, {target}", self.operands[0])
        } else {
            format!(
                "\t{inverse} {}, {}, {target}",
                self.operands[0], self.operands[1]
            )
        }
    }
}

fn parse_conditional_branch(line: &str) -> Option<ConditionalBranch<'_>> {
    let trimmed = line.trim();
    for opcode in ["beq", "bne", "blt", "bge"] {
        let Some(rest) = trimmed
            .strip_prefix(opcode)
            .and_then(|rest| rest.strip_prefix(' '))
        else {
            continue;
        };
        let parts = split_operands(rest);
        if parts.len() == 3 {
            return Some(ConditionalBranch {
                opcode,
                operands: [parts[0], parts[1]],
                target: parts[2],
            });
        }
    }
    for opcode in ["c.beqz", "c.bnez"] {
        let Some(rest) = trimmed
            .strip_prefix(opcode)
            .and_then(|rest| rest.strip_prefix(' '))
        else {
            continue;
        };
        let parts = split_operands(rest);
        if parts.len() == 2 {
            return Some(ConditionalBranch {
                opcode,
                operands: [parts[0], ""],
                target: parts[1],
            });
        }
    }
    None
}

fn parse_unconditional_jump(line: &str) -> Option<&str> {
    let trimmed = line.trim();
    if let Some(target) = trimmed
        .strip_prefix("j ")
        .or_else(|| trimmed.strip_prefix("c.j "))
    {
        return Some(target.trim());
    }
    let rest = trimmed.strip_prefix("jal ")?;
    let parts = split_operands(rest);
    (parts.len() == 2 && parts[0] == "zero").then_some(parts[1])
}

fn jumps_to_next_label(line: &str, following: &[String]) -> bool {
    let Some(target) = parse_unconditional_jump(line) else {
        return false;
    };
    let Some(next_label) = following
        .iter()
        .map(|line| line.trim())
        .find(|line| !line.is_empty())
    else {
        return false;
    };
    let target_label = format!("{target}:");
    next_label == target_label.as_str()
}

pub(crate) fn emit_addi_or_li_add(
    out: &mut Vec<String>,
    dst: &str,
    base: &str,
    imm: i64,
    tmp: &str,
) {
    if imm == 0 {
        if dst != base {
            out.push(format!("\tmv {dst}, {base}"));
        }
    } else if is_imm12(imm) {
        out.push(format!("\taddi {dst}, {base}, {imm}"));
    } else {
        out.push(format!("\tli {tmp}, {imm}"));
        out.push(format!("\tadd {dst}, {base}, {tmp}"));
    }
}

pub(crate) fn emit_store_reg(out: &mut Vec<String>, src: &str, base: &str, offset: i64, tmp: &str) {
    if is_imm12(offset) {
        out.push(format!("\tsd {src}, {offset}({base})"));
    } else {
        out.push(format!("\tli {tmp}, {offset}"));
        out.push(format!("\tadd {tmp}, {base}, {tmp}"));
        out.push(format!("\tsd {src}, 0({tmp})"));
    }
}

pub(crate) fn emit_store_word(
    out: &mut Vec<String>,
    src: &str,
    base: &str,
    offset: i64,
    tmp: &str,
) {
    if is_imm12(offset) {
        out.push(format!("\tsw {src}, {offset}({base})"));
    } else {
        out.push(format!("\tli {tmp}, {offset}"));
        out.push(format!("\tadd {tmp}, {base}, {tmp}"));
        out.push(format!("\tsw {src}, 0({tmp})"));
    }
}

pub(crate) fn emit_load_reg(out: &mut Vec<String>, dst: &str, base: &str, offset: i64, tmp: &str) {
    if is_imm12(offset) {
        out.push(format!("\tld {dst}, {offset}({base})"));
    } else {
        out.push(format!("\tli {tmp}, {offset}"));
        out.push(format!("\tadd {tmp}, {base}, {tmp}"));
        out.push(format!("\tld {dst}, 0({tmp})"));
    }
}

pub(crate) fn emit_load_word(out: &mut Vec<String>, dst: &str, base: &str, offset: i64, tmp: &str) {
    if is_imm12(offset) {
        out.push(format!("\tlw {dst}, {offset}({base})"));
    } else {
        out.push(format!("\tli {tmp}, {offset}"));
        out.push(format!("\tadd {tmp}, {base}, {tmp}"));
        out.push(format!("\tlw {dst}, 0({tmp})"));
    }
}

pub(crate) fn emit_store_float(
    out: &mut Vec<String>,
    src: &str,
    base: &str,
    offset: i64,
    tmp: &str,
) {
    if is_imm12(offset) {
        out.push(format!("\tfsw {src}, {offset}({base})"));
    } else {
        out.push(format!("\tli {tmp}, {offset}"));
        out.push(format!("\tadd {tmp}, {base}, {tmp}"));
        out.push(format!("\tfsw {src}, 0({tmp})"));
    }
}

pub(crate) fn emit_load_float(
    out: &mut Vec<String>,
    dst: &str,
    base: &str,
    offset: i64,
    tmp: &str,
) {
    if is_imm12(offset) {
        out.push(format!("\tflw {dst}, {offset}({base})"));
    } else {
        out.push(format!("\tli {tmp}, {offset}"));
        out.push(format!("\tadd {tmp}, {base}, {tmp}"));
        out.push(format!("\tflw {dst}, 0({tmp})"));
    }
}

pub(crate) fn emit_store_double(
    out: &mut Vec<String>,
    src: &str,
    base: &str,
    offset: i64,
    tmp: &str,
) {
    if is_imm12(offset) {
        out.push(format!("\tfsd {src}, {offset}({base})"));
    } else {
        out.push(format!("\tli {tmp}, {offset}"));
        out.push(format!("\tadd {tmp}, {base}, {tmp}"));
        out.push(format!("\tfsd {src}, 0({tmp})"));
    }
}

pub(crate) fn emit_load_double(
    out: &mut Vec<String>,
    dst: &str,
    base: &str,
    offset: i64,
    tmp: &str,
) {
    if is_imm12(offset) {
        out.push(format!("\tfld {dst}, {offset}({base})"));
    } else {
        out.push(format!("\tli {tmp}, {offset}"));
        out.push(format!("\tadd {tmp}, {base}, {tmp}"));
        out.push(format!("\tfld {dst}, 0({tmp})"));
    }
}

pub(crate) fn emit_adjust_sp(out: &mut Vec<String>, amount: i64) {
    if amount == 0 {
        return;
    }
    if is_imm12(amount) {
        out.push(format!("\taddi sp, sp, {amount}"));
    } else if amount < 0 {
        out.push(format!("\tli t6, {}", -amount));
        out.push("\tsub sp, sp, t6".to_string());
    } else {
        out.push(format!("\tli t6, {amount}"));
        out.push("\tadd sp, sp, t6".to_string());
    }
}

pub(crate) fn emit_const_words(out: &mut Vec<String>, words: &[u32]) {
    let mut index = 0usize;
    while index < words.len() {
        if words[index] != 0 {
            out.push(format!("\t.word 0x{:08x}", words[index]));
            index += 1;
            continue;
        }

        let start = index;
        while index < words.len() && words[index] == 0 {
            index += 1;
        }
        out.push(format!("\t.zero {}", (index - start) * 4));
    }
}

#[cfg(test)]
mod tests {
    use super::{cleanup_asm_lines, emit_const_words};

    #[test]
    fn cleanup_removes_redundant_moves_and_fallthrough_jump() {
        let lines = vec![
            "\tmv t0, t0".to_string(),
            "\taddi t1, t2, 0".to_string(),
            "\tmv t2, t1".to_string(),
            "\tjal zero, .L_next".to_string(),
            ".L_next:".to_string(),
        ];

        assert_eq!(
            cleanup_asm_lines(lines),
            vec!["\tmv t1, t2".to_string(), ".L_next:".to_string()]
        );
    }

    #[test]
    fn cleanup_removes_redundant_float_moves() {
        let lines = vec![
            "\tfsgnj.s ft0, ft0, ft0".to_string(),
            "\tfsgnj.s ft1, ft2, ft2".to_string(),
            "\tfsgnj.s ft2, ft1, ft1".to_string(),
        ];

        assert_eq!(
            cleanup_asm_lines(lines),
            vec!["\tfsgnj.s ft1, ft2, ft2".to_string()]
        );
    }

    #[test]
    fn cleanup_collapses_duplicate_moves() {
        let lines = vec![
            "\tmv s2, s1".to_string(),
            "\tmv s2, s1".to_string(),
            "\tfsgnj.s fs1, fs2, fs2".to_string(),
            "\tfsgnj.s fs1, fs2, fs2".to_string(),
        ];

        assert_eq!(
            cleanup_asm_lines(lines),
            vec![
                "\tmv s2, s1".to_string(),
                "\tfsgnj.s fs1, fs2, fs2".to_string()
            ]
        );
    }

    #[test]
    fn cleanup_folds_branch_over_fallthrough_jump() {
        let lines = vec![
            "\tbeq a0, zero, .L_false".to_string(),
            "\tj .L_true".to_string(),
            ".L_false:".to_string(),
        ];

        assert_eq!(
            cleanup_asm_lines(lines),
            vec![
                "\tbne a0, zero, .L_true".to_string(),
                ".L_false:".to_string()
            ]
        );
    }

    #[test]
    fn cleanup_folds_compressed_branch_over_fallthrough_jump() {
        let lines = vec![
            "\tc.beqz a0, .L_false".to_string(),
            "\tc.j .L_true".to_string(),
            ".L_false:".to_string(),
        ];

        assert_eq!(
            cleanup_asm_lines(lines),
            vec!["\tc.bnez a0, .L_true".to_string(), ".L_false:".to_string()]
        );
    }

    #[test]
    fn cleanup_rewrites_def_followed_by_dead_move() {
        let lines = vec![
            "\taddiw a0, s1, 1".to_string(),
            "\tmv s1, a0".to_string(),
            "\tli a0, 7".to_string(),
        ];

        assert_eq!(
            cleanup_asm_lines(lines),
            vec!["\taddiw s1, s1, 1".to_string(), "\tli a0, 7".to_string()]
        );
    }

    #[test]
    fn cleanup_rewrites_load_address_followed_by_dead_move() {
        let lines = vec![
            "\tla a0, buffer".to_string(),
            "\tmv s3, a0".to_string(),
            "\tlw a1, 0(s3)".to_string(),
            "\tli a0, 4".to_string(),
        ];

        assert_eq!(
            cleanup_asm_lines(lines),
            vec![
                "\tla s3, buffer".to_string(),
                "\tlw a1, 0(s3)".to_string(),
                "\tli a0, 4".to_string()
            ]
        );
    }

    #[test]
    fn cleanup_keeps_def_move_when_original_def_remains_live() {
        let lines = vec![
            "\taddiw a0, s1, 1".to_string(),
            "\tmv s1, a0".to_string(),
            "\taddw a2, a0, s1".to_string(),
        ];

        assert_eq!(cleanup_asm_lines(lines.clone()), lines);
    }

    #[test]
    fn cleanup_rewrites_dead_zero_li_store_to_zero_register() {
        let lines = vec![
            "\tli a1, 0".to_string(),
            "\tsw a1, -128(s0)".to_string(),
            "\tli a1, 5".to_string(),
        ];

        assert_eq!(
            cleanup_asm_lines(lines),
            vec!["\tsw zero, -128(s0)".to_string(), "\tli a1, 5".to_string()]
        );
    }

    #[test]
    fn cleanup_keeps_zero_li_store_when_value_register_stays_live() {
        let lines = vec![
            "\tli a1, 0".to_string(),
            "\tsw a1, -128(s0)".to_string(),
            "\taddw a2, a1, a3".to_string(),
        ];

        assert_eq!(cleanup_asm_lines(lines.clone()), lines);
    }

    #[test]
    fn cleanup_folds_dead_addi_into_adjacent_store() {
        let lines = vec![
            "\taddi a0, s0, -416".to_string(),
            "\tsw a1, 4(a0)".to_string(),
            "\tli a0, 2".to_string(),
        ];

        assert_eq!(
            cleanup_asm_lines(lines),
            vec!["\tsw a1, -412(s0)".to_string(), "\tli a0, 2".to_string()]
        );
    }

    #[test]
    fn cleanup_folds_addi_into_load_that_redefines_address_register() {
        let lines = vec![
            "\taddi a0, s0, -416".to_string(),
            "\tlw a0, 4(a0)".to_string(),
            "\tret".to_string(),
        ];

        assert_eq!(
            cleanup_asm_lines(lines),
            vec!["\tlw a0, -412(s0)".to_string(), "\tret".to_string()]
        );
    }

    #[test]
    fn cleanup_keeps_addi_when_store_value_uses_address_register() {
        let lines = vec![
            "\taddi a0, s0, -416".to_string(),
            "\tsw a0, 4(a0)".to_string(),
            "\tli a0, 2".to_string(),
        ];

        assert_eq!(cleanup_asm_lines(lines.clone()), lines);
    }

    #[test]
    fn cleanup_keeps_addi_when_address_register_remains_live() {
        let lines = vec![
            "\taddi a0, s0, -416".to_string(),
            "\tsw a1, 4(a0)".to_string(),
            "\tlw a2, 8(a0)".to_string(),
        ];

        assert_eq!(cleanup_asm_lines(lines.clone()), lines);
    }

    #[test]
    fn const_words_use_zero_for_zero_runs() {
        let mut out = Vec::new();
        emit_const_words(&mut out, &[0, 0, 7, 0]);

        assert_eq!(
            out,
            vec![
                "\t.zero 8".to_string(),
                "\t.word 0x00000007".to_string(),
                "\t.zero 4".to_string()
            ]
        );
    }
}
