use super::is_imm12;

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
        if let Some((rewritten, consumed)) = fold_zero_li_into_float_move(&lines, index) {
            out.push(rewritten);
            index += consumed;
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

fn fold_zero_li_into_float_move(lines: &[String], index: usize) -> Option<(String, usize)> {
    let (reg, value) = parse_li(lines.get(index)?)?;
    if value != 0 {
        return None;
    }
    let (float_dst, int_src) = parse_fmv_w_x(lines.get(index + 1)?)?;
    if int_src != reg {
        return None;
    }

    if let Some((move_dst, move_src)) = lines.get(index + 2).and_then(|line| parse_float_move(line))
    {
        if move_src == float_dst {
            if move_dst != move_src
                && is_register_name(move_dst)
                && register_dead_after(lines, index + 3, reg)
                && register_dead_after(lines, index + 3, float_dst)
            {
                return Some((format!("\tfmv.w.x {move_dst}, zero"), 3));
            }
            return None;
        }
    }

    if !register_dead_after(lines, index + 2, reg) {
        return None;
    }
    Some((format!("\tfmv.w.x {float_dst}, zero"), 2))
}

fn fold_def_into_following_move(lines: &[String], index: usize) -> Option<String> {
    let inst = parse_rewritable_def_inst(lines.get(index)?)?;
    let (move_dst, move_src) =
        parse_move(lines.get(index + 1)?).or_else(|| parse_float_move(lines.get(index + 1)?))?;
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

fn parse_fmv_w_x(line: &str) -> Option<(&str, &str)> {
    let trimmed = line.trim();
    let rest = trimmed.strip_prefix("fmv.w.x ")?;
    let parts = split_operands(rest);
    if parts.len() == 2 && is_register_name(parts[0]) && is_register_name(parts[1]) {
        Some((parts[0], parts[1]))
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
        if trimmed.starts_with("call ") && call_clobbers_without_using(reg) {
            return true;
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

fn call_clobbers_without_using(reg: &str) -> bool {
    matches!(
        reg,
        "t0" | "t1"
            | "t2"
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
            | "ft8"
            | "ft9"
            | "ft10"
            | "ft11"
    )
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
            "bltu" => "bgeu",
            "bgeu" => "bltu",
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
    for opcode in ["beq", "bne", "blt", "bge", "bltu", "bgeu"] {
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
