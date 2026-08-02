use std::collections::BTreeMap;

const CONDITIONAL_BRANCH_SHRINK_SAFE_BYTES: u64 = 3500;

/// Performs the one relaxation that requires final textual layout.
///
/// Register and memory peepholes belong to Machine IR, where operand roles and
/// physical liveness are explicit. At this point only exact post-expansion
/// branch distance is unavailable to the Machine pipeline.
pub(crate) fn cleanup_asm_lines(lines: Vec<String>) -> Vec<String> {
    remove_fallthrough_jumps(shrink_nearby_long_conditional_branches(lines))
}

fn remove_fallthrough_jumps(lines: Vec<String>) -> Vec<String> {
    lines
        .iter()
        .enumerate()
        .filter_map(|(index, line)| {
            let target = parse_unconditional_jump(line);
            let falls_through = target.is_some_and(|target| {
                lines[index + 1..]
                    .iter()
                    .map(|next| next.trim())
                    .take_while(|next| next.is_empty() || parse_label(next).is_some())
                    .any(|next| parse_label(next) == Some(target))
            });
            (!falls_through).then(|| line.clone())
        })
        .collect()
}

fn parse_unconditional_jump(line: &str) -> Option<&str> {
    let trimmed = line.trim();
    if let Some(target) = trimmed.strip_prefix("j ") {
        return Some(target.trim());
    }
    let rest = trimmed.strip_prefix("jal ")?;
    let operands = split_operands(rest);
    let [destination, target] = operands.as_slice() else {
        return None;
    };
    (*destination == "zero").then_some(*target)
}

fn shrink_nearby_long_conditional_branches(lines: Vec<String>) -> Vec<String> {
    let layout = estimate_asm_layout(&lines);
    let mut out = Vec::with_capacity(lines.len());
    let mut index = 0usize;

    while index < lines.len() {
        if let Some(rewritten) = shrink_long_conditional_branch_at(&lines, index, &layout) {
            out.push(rewritten);
            index += 4;
            continue;
        }
        out.push(lines[index].clone());
        index += 1;
    }

    out
}

fn shrink_long_conditional_branch_at(
    lines: &[String],
    index: usize,
    layout: &AsmLayout,
) -> Option<String> {
    let branch = parse_conditional_branch(lines.get(index)?)?;
    let long_target = parse_lla_t6(lines.get(index + 1)?)?;
    if !is_jalr_zero_t6(lines.get(index + 2)?) {
        return None;
    }
    if lines.get(index + 3)?.trim() != format!("{}:", branch.target) {
        return None;
    }
    if label_reference_count(lines, branch.target) != 1 {
        return None;
    }

    // Long-branch planning uses Machine instruction upper bounds before
    // pseudos have their exact final size. The text layer only relaxes a
    // compiler-generated trampoline when the measured final distance retains
    // the same conservative margin as Machine branch planning.
    let source = *layout.line_offsets.get(index)?;
    let target = *layout.label_offsets.get(long_target)?;
    if source.abs_diff(target) > CONDITIONAL_BRANCH_SHRINK_SAFE_BYTES {
        return None;
    }

    branch.invert_to(long_target)
}

#[derive(Debug, Clone)]
struct AsmLayout {
    line_offsets: Vec<u64>,
    label_offsets: BTreeMap<String, u64>,
}

fn estimate_asm_layout(lines: &[String]) -> AsmLayout {
    let mut line_offsets = Vec::with_capacity(lines.len());
    let mut label_offsets = BTreeMap::new();
    let mut offset = 0u64;

    for line in lines {
        line_offsets.push(offset);
        let trimmed = line.trim();
        if let Some(label) = parse_label(trimmed) {
            label_offsets.insert(label.to_string(), offset);
        }
        offset += estimated_asm_line_size(trimmed);
    }

    AsmLayout {
        line_offsets,
        label_offsets,
    }
}

fn estimated_asm_line_size(trimmed: &str) -> u64 {
    if trimmed.is_empty() || parse_label(trimmed).is_some() {
        return 0;
    }
    if let Some(rest) = trimmed.strip_prefix(".word ") {
        return 4 * rest.split(',').count() as u64;
    }
    if let Some(bytes) = trimmed
        .strip_prefix(".zero ")
        .and_then(|value| value.parse::<u64>().ok())
    {
        return bytes;
    }
    if trimmed.starts_with('.') {
        return 0;
    }

    let opcode = trimmed
        .split_once(char::is_whitespace)
        .map(|(opcode, _)| opcode)
        .unwrap_or(trimmed);
    match opcode {
        "call" | "la" | "lla" => 8,
        "li" => 16,
        _ => 4,
    }
}

fn parse_label(trimmed: &str) -> Option<&str> {
    let label = trimmed.strip_suffix(':')?;
    (!label.is_empty()).then_some(label)
}

fn split_operands(rest: &str) -> Vec<&str> {
    rest.split(',').map(str::trim).collect()
}

#[derive(Debug, Clone, Copy)]
struct ConditionalBranch<'a> {
    opcode: &'a str,
    operands: [&'a str; 2],
    target: &'a str,
}

impl ConditionalBranch<'_> {
    fn invert_to(self, target: &str) -> Option<String> {
        let inverse = match self.opcode {
            "beq" => "bne",
            "bne" => "beq",
            "blt" => "bge",
            "bge" => "blt",
            "bltu" => "bgeu",
            "bgeu" => "bltu",
            _ => return None,
        };
        Some(format!(
            "\t{inverse} {}, {}, {target}",
            self.operands[0], self.operands[1]
        ))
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
    None
}

fn parse_lla_t6(line: &str) -> Option<&str> {
    let rest = line.trim().strip_prefix("lla ")?;
    let parts = split_operands(rest);
    (parts.len() == 2 && parts[0] == "t6").then_some(parts[1])
}

fn is_jalr_zero_t6(line: &str) -> bool {
    let Some(rest) = line.trim().strip_prefix("jalr ") else {
        return false;
    };
    let parts = split_operands(rest);
    parts.len() == 3 && parts[0] == "zero" && parts[1] == "t6" && parts[2] == "0"
}

fn label_reference_count(lines: &[String], label: &str) -> usize {
    lines
        .iter()
        .map(|line| line.trim())
        .filter(|line| parse_label(line) != Some(label))
        .filter(|line| asm_line_references_label(line, label))
        .count()
}

fn asm_line_references_label(line: &str, label: &str) -> bool {
    line.split(|ch: char| ch == ',' || ch == '(' || ch == ')' || ch == ' ' || ch == '\t')
        .any(|token| token == label)
}

#[cfg(test)]
mod tests {
    use super::cleanup_asm_lines;

    #[test]
    fn shrinks_nearby_long_conditional_branch_trampoline() {
        let cleaned = cleanup_asm_lines(vec![
            "\tbeq a0, zero, .L_main_longbr0".to_string(),
            "\tlla t6, .L_main_bb2".to_string(),
            "\tjalr zero, t6, 0".to_string(),
            ".L_main_longbr0:".to_string(),
            "\taddi a0, a0, 1".to_string(),
            ".L_main_bb2:".to_string(),
            "\tret".to_string(),
        ]);

        assert_eq!(
            cleaned,
            vec![
                "\tbne a0, zero, .L_main_bb2".to_string(),
                "\taddi a0, a0, 1".to_string(),
                ".L_main_bb2:".to_string(),
                "\tret".to_string(),
            ]
        );
    }

    #[test]
    fn keeps_far_long_conditional_branch_trampoline() {
        let mut lines = vec![
            "\tbeq a0, zero, .L_main_longbr0".to_string(),
            "\tlla t6, .L_main_bb2".to_string(),
            "\tjalr zero, t6, 0".to_string(),
            ".L_main_longbr0:".to_string(),
        ];
        lines.extend((0..1000).map(|_| "\taddi a0, a0, 1".to_string()));
        lines.push(".L_main_bb2:".to_string());
        lines.push("\tret".to_string());

        let cleaned = cleanup_asm_lines(lines);

        assert!(cleaned.contains(&"\tbeq a0, zero, .L_main_longbr0".to_string()));
        assert!(cleaned.contains(&"\tlla t6, .L_main_bb2".to_string()));
        assert!(cleaned.contains(&"\tjalr zero, t6, 0".to_string()));
        assert!(cleaned.contains(&".L_main_longbr0:".to_string()));
    }

    #[test]
    fn removes_jump_to_fallthrough_through_empty_labels() {
        let cleaned = cleanup_asm_lines(vec![
            "\tj .L_epilogue".to_string(),
            ".L_empty:".to_string(),
            ".L_epilogue:".to_string(),
            "\tret".to_string(),
        ]);

        assert_eq!(
            cleaned,
            vec![
                ".L_empty:".to_string(),
                ".L_epilogue:".to_string(),
                "\tret".to_string(),
            ]
        );
    }

    #[test]
    fn keeps_jump_when_an_instruction_precedes_the_target() {
        let lines = vec![
            "\tj .L_epilogue".to_string(),
            ".L_other:".to_string(),
            "\taddi a0, a0, 1".to_string(),
            ".L_epilogue:".to_string(),
            "\tret".to_string(),
        ];

        assert_eq!(cleanup_asm_lines(lines.clone()), lines);
    }
}
