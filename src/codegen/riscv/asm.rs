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

pub(crate) fn emit_store_mnemonic(
    out: &mut Vec<String>,
    mnemonic: &str,
    src: &str,
    base: &str,
    offset: i64,
    tmp: &str,
) {
    if is_imm12(offset) {
        out.push(format!("\t{mnemonic} {src}, {offset}({base})"));
    } else {
        out.push(format!("\tli {tmp}, {offset}"));
        out.push(format!("\tadd {tmp}, {base}, {tmp}"));
        out.push(format!("\t{mnemonic} {src}, 0({tmp})"));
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

pub(crate) fn emit_load_mnemonic(
    out: &mut Vec<String>,
    mnemonic: &str,
    dst: &str,
    base: &str,
    offset: i64,
    tmp: &str,
) {
    if is_imm12(offset) {
        out.push(format!("\t{mnemonic} {dst}, {offset}({base})"));
    } else {
        out.push(format!("\tli {tmp}, {offset}"));
        out.push(format!("\tadd {tmp}, {base}, {tmp}"));
        out.push(format!("\t{mnemonic} {dst}, 0({tmp})"));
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

pub(crate) fn emit_const_bytes(out: &mut Vec<String>, bytes: &[u8]) {
    let mut index = 0usize;
    while index < bytes.len() {
        if bytes[index] != 0 {
            out.push(format!("\t.byte 0x{:02x}", bytes[index]));
            index += 1;
            continue;
        }

        let start = index;
        while index < bytes.len() && bytes[index] == 0 {
            index += 1;
        }
        out.push(format!("\t.zero {}", index - start));
    }
}
