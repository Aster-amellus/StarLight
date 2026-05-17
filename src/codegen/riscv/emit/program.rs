use super::util::*;
use super::*;

impl LirRiscvCodegen {
    pub fn emit_program(self, program: &LirProgram) -> Result<String, CompileError> {
        let mut out = Vec::new();
        out.push("\t.option norelax".to_string());
        out.push("\t.text".to_string());
        for function in &program.functions {
            self.emit_function(program, function, &mut out)?;
        }

        if program
            .globals
            .iter()
            .any(|global| matches!(global.init, GlobalInit::ConstWords(_)))
        {
            out.push("\t.data".to_string());
            for global in &program.globals {
                let GlobalInit::ConstWords(words) = &global.init else {
                    continue;
                };
                let name = symbol_name(program, global.symbol)?;
                let bytes = global
                    .object
                    .as_ref()
                    .map(|object| object.element_count() as i64 * 4)
                    .unwrap_or(4);
                out.push(format!("\t.globl {name}"));
                out.push(format!("\t.p2align {}", if bytes >= 8 { 3 } else { 2 }));
                out.push(format!("{name}:"));
                emit_const_words(&mut out, words);
            }
        }

        if program
            .globals
            .iter()
            .any(|global| matches!(global.init, GlobalInit::Zero))
        {
            out.push("\t.bss".to_string());
            for global in &program.globals {
                if !matches!(global.init, GlobalInit::Zero) {
                    continue;
                }
                let name = symbol_name(program, global.symbol)?;
                let bytes = global
                    .object
                    .as_ref()
                    .map(|object| object.element_count() as i64 * 4)
                    .unwrap_or(4);
                out.push(format!("\t.globl {name}"));
                out.push(format!("\t.p2align {}", if bytes >= 8 { 3 } else { 2 }));
                out.push(format!("{name}:"));
                out.push(format!("\t.zero {bytes}"));
            }
        }

        let _ = self.options.optimize;
        Ok(cleanup_asm_lines(out).join("\n") + "\n")
    }
}
