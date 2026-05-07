pub(crate) fn align_to(value: i64, align: i64) -> i64 {
    ((value + align - 1) / align) * align
}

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
        out.push(format!("\tmv {dst}, {base}"));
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
    out.push(format!("\tandi t1, t1, {mask}"));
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
    out.push(format!("\tandi t3, t3, {mask}"));
    out.push("\taddw t0, t0, t3".to_string());
    out.push(format!("\tsraiw t0, t0, {shift}"));
    out.push(format!("\tslliw t0, t0, {shift}"));
    out.push("\tsubw t0, t1, t0".to_string());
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
