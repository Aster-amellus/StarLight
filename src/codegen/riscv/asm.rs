pub(crate) fn align_to(value: i64, align: i64) -> i64 {
    ((value + align - 1) / align) * align
}

pub(crate) fn is_compressed_reg(name: &str) -> bool {
    matches!(name, "s0" | "s1" | "a0" | "a1" | "a2" | "a3" | "a4" | "a5")
}

pub(crate) fn is_c_lw_offset(offset: i64) -> bool {
    (0..=124).contains(&offset) && offset % 4 == 0
}

pub(crate) fn is_c_sw_offset(offset: i64) -> bool {
    (0..=124).contains(&offset) && offset % 4 == 0
}

pub(crate) fn is_c_ld_offset(offset: i64) -> bool {
    (0..=248).contains(&offset) && offset % 8 == 0
}

pub(crate) fn is_c_sd_offset(offset: i64) -> bool {
    (0..=248).contains(&offset) && offset % 8 == 0
}

pub(crate) fn is_c_imm(imm: i32) -> bool {
    (-32..=31).contains(&imm) && imm != 0
}

pub(crate) fn is_c_li_imm(imm: i32) -> bool {
    (-32..=31).contains(&imm)
}

pub(crate) fn is_c_j_range(offset: i64) -> bool {
    (-2048..=2046).contains(&offset) && offset % 2 == 0
}

pub(crate) fn is_c_branch_range(offset: i64) -> bool {
    (-256..=254).contains(&offset) && offset % 2 == 0
}

pub(crate) fn is_imm12_i32(value: i32) -> bool {
    is_imm12_i64(i64::from(value))
}

pub(crate) fn is_imm12_i64(value: i64) -> bool {
    (-2048..=2047).contains(&value)
}

pub(crate) fn cleanup_asm_lines(lines: Vec<String>) -> Vec<String> {
    let mut out = Vec::with_capacity(lines.len());
    let mut index = 0usize;
    while index < lines.len() {
        let line = &lines[index];
        if is_redundant_self_move(line)
            || is_redundant_self_float_move(line)
            || is_redundant_self_addi_zero(line)
            || is_redundant_or_zero(line)
            || is_redundant_add_zero(line)
        {
            index += 1;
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
            if let Some(merged) = try_merge_li_store(line, next) {
                out.push(merged);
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

fn is_redundant_li_zero(line: &str) -> bool {
    let trimmed = line.trim();
    let Some(rest) = trimmed.strip_prefix("li ") else {
        return false;
    };
    let parts = split_operands(rest);
    parts.len() == 2 && parts[1] == "0"
}

fn is_redundant_or_zero(line: &str) -> bool {
    let trimmed = line.trim();
    let Some(rest) = trimmed.strip_prefix("or ") else {
        return false;
    };
    let parts = split_operands(rest);
    parts.len() == 3 && parts[0] == parts[1] && parts[2] == "zero"
}

fn is_redundant_add_zero(line: &str) -> bool {
    let trimmed = line.trim();
    let Some(rest) = trimmed.strip_prefix("add ") else {
        return false;
    };
    let parts = split_operands(rest);
    parts.len() == 3 && parts[0] == parts[1] && parts[2] == "zero"
}

fn try_merge_li_store(first: &str, second: &str) -> Option<String> {
    let t_first = first.trim();
    let t_second = second.trim();
    let (li_dst, li_val) = parse_li(t_first)?;
    let (sw_src, sw_base, sw_off) = parse_sw(t_second)?;
    if li_dst != sw_src {
        return None;
    }
    Some(format!("\tli t6, {li_val}\n\tsw t6, {sw_off}({sw_base})"))
}

fn parse_li(line: &str) -> Option<(&str, &str)> {
    let rest = line.strip_prefix("li ")?;
    let parts = split_operands(rest);
    (parts.len() == 2).then_some((parts[0], parts[1]))
}

fn parse_sw(line: &str) -> Option<(&str, &str, &str)> {
    let rest = line.strip_prefix("sw ")?;
    let parts = split_operands(rest);
    if parts.len() == 2 {
        let offset_base = parse_mem_operand(parts[1])?;
        Some((parts[0], offset_base.0, offset_base.1))
    } else {
        None
    }
}

fn parse_mem_operand(op: &str) -> Option<(&str, &str)> {
    let (offset, rest) = op.split_once('(')?;
    let base = rest.strip_suffix(')')?;
    Some((base, offset))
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

fn jumps_to_next_label(line: &str, following: &[String]) -> bool {
    let trimmed = line.trim();
    let Some(target) = trimmed.strip_prefix("j ") else {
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

pub(crate) fn emit_and_imm_or_li_and(
    out: &mut Vec<String>,
    dst: &str,
    src: &str,
    imm: i64,
    tmp: &str,
) {
    if is_imm12(imm) {
        out.push(format!("\tandi {dst}, {src}, {imm}"));
    } else {
        out.push(format!("\tli {tmp}, {imm}"));
        out.push(format!("\tand {dst}, {src}, {tmp}"));
    }
}

pub(crate) fn emit_or_imm_or_li_or(
    out: &mut Vec<String>,
    dst: &str,
    src: &str,
    imm: i64,
    tmp: &str,
) {
    if is_imm12(imm) {
        out.push(format!("\tori {dst}, {src}, {imm}"));
    } else {
        out.push(format!("\tli {tmp}, {imm}"));
        out.push(format!("\tor {dst}, {src}, {tmp}"));
    }
}

pub(crate) fn emit_xor_imm_or_li_xor(
    out: &mut Vec<String>,
    dst: &str,
    src: &str,
    imm: i64,
    tmp: &str,
) {
    if is_imm12(imm) {
        out.push(format!("\txori {dst}, {src}, {imm}"));
    } else {
        out.push(format!("\tli {tmp}, {imm}"));
        out.push(format!("\txor {dst}, {src}, {tmp}"));
    }
}

pub(crate) fn emit_addi_or_li_add(
    out: &mut Vec<String>,
    dst: &str,
    base: &str,
    imm: i64,
    tmp: &str,
) {
    if imm == 0 {
        out.push(format!("\tmv {dst}, {base}"));
    } else if is_imm12(imm) {
        out.push(format!("\taddi {dst}, {base}, {imm}"));
    } else {
        out.push(format!("\tli {tmp}, {imm}"));
        out.push(format!("\tadd {dst}, {base}, {tmp}"));
    }
}

pub(crate) fn emit_store_reg(out: &mut Vec<String>, src: &str, base: &str, offset: i64, tmp: &str) {
    if is_compressed_reg(src) && is_compressed_reg(base) && is_c_sd_offset(offset) {
        let c_off = offset / 8;
        out.push(format!("\tc.sd {src}, {c_off}({base})"));
    } else if is_imm12(offset) {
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
    if is_compressed_reg(src) && is_compressed_reg(base) && is_c_sw_offset(offset) {
        let c_off = offset / 4;
        out.push(format!("\tc.sw {src}, {c_off}({base})"));
    } else if is_imm12(offset) {
        out.push(format!("\tsw {src}, {offset}({base})"));
    } else {
        out.push(format!("\tli {tmp}, {offset}"));
        out.push(format!("\tadd {tmp}, {base}, {tmp}"));
        out.push(format!("\tsw {src}, 0({tmp})"));
    }
}

pub(crate) fn emit_load_reg(out: &mut Vec<String>, dst: &str, base: &str, offset: i64, tmp: &str) {
    if is_compressed_reg(dst) && is_compressed_reg(base) && is_c_ld_offset(offset) {
        let c_off = offset / 8;
        out.push(format!("\tc.ld {dst}, {c_off}({base})"));
    } else if is_imm12(offset) {
        out.push(format!("\tld {dst}, {offset}({base})"));
    } else {
        out.push(format!("\tli {tmp}, {offset}"));
        out.push(format!("\tadd {tmp}, {base}, {tmp}"));
        out.push(format!("\tld {dst}, 0({tmp})"));
    }
}

pub(crate) fn emit_load_word(out: &mut Vec<String>, dst: &str, base: &str, offset: i64, tmp: &str) {
    if is_compressed_reg(dst) && is_compressed_reg(base) && is_c_lw_offset(offset) {
        let c_off = offset / 4;
        out.push(format!("\tc.lw {dst}, {c_off}({base})"));
    } else if is_imm12(offset) {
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
    if is_compressed_reg(base) && is_c_sw_offset(offset) {
        let c_off = offset / 4;
        out.push(format!("\tc.fsw {src}, {c_off}({base})"));
    } else if is_imm12(offset) {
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
    if is_compressed_reg(base) && is_c_lw_offset(offset) {
        let c_off = offset / 4;
        out.push(format!("\tc.flw {dst}, {c_off}({base})"));
    } else if is_imm12(offset) {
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
    if is_compressed_reg(base) && is_c_sd_offset(offset) {
        let c_off = offset / 8;
        out.push(format!("\tc.fsd {src}, {c_off}({base})"));
    } else if is_imm12(offset) {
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
    if is_compressed_reg(base) && is_c_ld_offset(offset) {
        let c_off = offset / 8;
        out.push(format!("\tc.fld {dst}, {c_off}({base})"));
    } else if is_imm12(offset) {
        out.push(format!("\tfld {dst}, {offset}({base})"));
    } else {
        out.push(format!("\tli {tmp}, {offset}"));
        out.push(format!("\tadd {tmp}, {base}, {tmp}"));
        out.push(format!("\tfld {dst}, 0({tmp})"));
    }
}

pub(crate) fn emit_move_reg_compressed(out: &mut Vec<String>, dst: &str, src: &str) {
    if is_compressed_reg(dst) || is_compressed_reg(src) {
        out.push(format!("\tc.mv {dst}, {src}"));
    } else {
        out.push(format!("\tmv {dst}, {src}"));
    }
}

pub(crate) fn emit_addi_compressed(out: &mut Vec<String>, dst: &str, src: &str, imm: i32) {
    if imm != 0 && (is_compressed_reg(dst) || is_compressed_reg(src)) && is_c_imm(imm) {
        out.push(format!("\tc.addi {dst}, {imm}"));
    } else if is_imm12_i64(i64::from(imm)) {
        out.push(format!("\taddi {dst}, {src}, {imm}"));
    } else {
        out.push(format!("\tli t6, {imm}"));
        out.push(format!("\tadd {dst}, {src}, t6"));
    }
}

pub(crate) fn emit_li_compressed(out: &mut Vec<String>, dst: &str, imm: i32) {
    if imm == 0 {
        out.push(format!("\tc.li {dst}, 0"));
    } else if is_compressed_reg(dst) && is_c_li_imm(imm) {
        out.push(format!("\tc.li {dst}, {imm}"));
    } else {
        out.push(format!("\tli {dst}, {imm}"));
    }
}

pub(crate) fn emit_move_float_reg(out: &mut Vec<String>, dst: &str, src: &str) {
    out.push(format!("\tfsgnj.s {dst}, {src}, {src}"));
}

pub(crate) fn emit_signed_div_pow2(out: &mut Vec<String>, divisor: i32) {
    if divisor == 1 {
        return;
    }
    let shift = divisor.trailing_zeros();
    let mask = divisor - 1;
    out.push("\tsraiw t1, t0, 31".to_string());
    emit_and_imm_or_li_and(out, "t1", "t1", i64::from(mask), "t6");
    out.push("\taddw t0, t0, t1".to_string());
    out.push(format!("\tsraiw t0, t0, {shift}"));
}

pub(crate) fn emit_signed_rem_pow2(out: &mut Vec<String>, divisor: i32) {
    if divisor == 1 {
        out.push("\tli t0, 0".to_string());
        return;
    }
    let shift = divisor.trailing_zeros();
    let mask = divisor - 1;
    out.push("\tmv t1, t0".to_string());
    out.push("\tsraiw t3, t0, 31".to_string());
    emit_and_imm_or_li_and(out, "t3", "t3", i64::from(mask), "t6");
    out.push("\taddw t0, t0, t3".to_string());
    out.push(format!("\tsraiw t0, t0, {shift}"));
    out.push(format!("\tslliw t0, t0, {shift}"));
    out.push("\tsubw t0, t1, t0".to_string());
}

pub(crate) fn emit_adjust_sp(out: &mut Vec<String>, amount: i64) {
    if amount == 0 {
        return;
    }
    if (-32..=31).contains(&amount) && amount != 0 {
        out.push(format!("\tc.addi sp, {amount}"));
    } else if is_imm12(amount) {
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
            "\tj .L_next".to_string(),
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
    fn cleanup_removes_redundant_or_zero() {
        let lines = vec![
            "\tor t0, t0, zero".to_string(),
            "\tmv t1, t2".to_string(),
        ];
        assert_eq!(
            cleanup_asm_lines(lines),
            vec!["\tmv t1, t2".to_string()]
        );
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
