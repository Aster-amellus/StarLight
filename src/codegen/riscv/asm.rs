pub(crate) fn align_to(value: i64, align: i64) -> i64 {
    ((value + align - 1) / align) * align
}

#[path = "asm/cleanup.rs"]
mod cleanup;

pub(crate) use cleanup::cleanup_asm_lines;

fn is_imm12(value: i64) -> bool {
    (-2048..=2047).contains(&value)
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
    fn cleanup_rewrites_float_def_followed_by_dead_move() {
        let lines = vec![
            "\tfadd.s ft0, fa0, fa1".to_string(),
            "\tfsgnj.s fa0, ft0, ft0".to_string(),
            "\tflw ft0, 0(a0)".to_string(),
        ];

        assert_eq!(
            cleanup_asm_lines(lines),
            vec![
                "\tfadd.s fa0, fa0, fa1".to_string(),
                "\tflw ft0, 0(a0)".to_string()
            ]
        );
    }

    #[test]
    fn cleanup_treats_temp_float_reg_as_dead_at_call() {
        let lines = vec![
            "\tfmv.w.x ft0, a0".to_string(),
            "\tfsgnj.s fs2, ft0, ft0".to_string(),
            "\tcall _sysy_starttime".to_string(),
        ];

        assert_eq!(
            cleanup_asm_lines(lines),
            vec![
                "\tfmv.w.x fs2, a0".to_string(),
                "\tcall _sysy_starttime".to_string()
            ]
        );
    }

    #[test]
    fn cleanup_keeps_arg_float_reg_live_at_call() {
        let lines = vec![
            "\tfmv.w.x fa0, a0".to_string(),
            "\tfsgnj.s fs2, fa0, fa0".to_string(),
            "\tcall putfloat".to_string(),
        ];

        assert_eq!(
            cleanup_asm_lines(lines),
            vec![
                "\tfmv.w.x fa0, a0".to_string(),
                "\tfsgnj.s fs2, fa0, fa0".to_string(),
                "\tcall putfloat".to_string()
            ]
        );
    }

    #[test]
    fn cleanup_folds_zero_li_into_float_move() {
        let lines = vec![
            "\tli a0, 0".to_string(),
            "\tfmv.w.x fs2, a0".to_string(),
            "\tli a0, 1".to_string(),
        ];

        assert_eq!(
            cleanup_asm_lines(lines),
            vec!["\tfmv.w.x fs2, zero".to_string(), "\tli a0, 1".to_string()]
        );
    }

    #[test]
    fn cleanup_folds_zero_li_through_dead_float_move() {
        let lines = vec![
            "\tli a0, 0".to_string(),
            "\tfmv.w.x ft0, a0".to_string(),
            "\tfsgnj.s fs2, ft0, ft0".to_string(),
            "\tli a0, 1".to_string(),
            "\tfadd.s ft0, fa0, fa1".to_string(),
        ];

        assert_eq!(
            cleanup_asm_lines(lines),
            vec![
                "\tfmv.w.x fs2, zero".to_string(),
                "\tli a0, 1".to_string(),
                "\tfadd.s ft0, fa0, fa1".to_string()
            ]
        );
    }

    #[test]
    fn cleanup_keeps_zero_li_when_integer_source_stays_live() {
        let lines = vec![
            "\tli a0, 0".to_string(),
            "\tfmv.w.x fs2, a0".to_string(),
            "\tsw a0, 0(sp)".to_string(),
        ];

        assert_eq!(
            cleanup_asm_lines(lines),
            vec![
                "\tli a0, 0".to_string(),
                "\tfmv.w.x fs2, a0".to_string(),
                "\tsw a0, 0(sp)".to_string()
            ]
        );
    }

    #[test]
    fn cleanup_keeps_nonzero_li_before_float_move() {
        let lines = vec![
            "\tli a0, 1065353216".to_string(),
            "\tfmv.w.x fs2, a0".to_string(),
            "\tli a0, 1".to_string(),
        ];

        assert_eq!(
            cleanup_asm_lines(lines),
            vec![
                "\tli a0, 1065353216".to_string(),
                "\tfmv.w.x fs2, a0".to_string(),
                "\tli a0, 1".to_string()
            ]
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
