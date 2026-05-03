use std::error::Error;
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
    pub line: usize,
    pub column: usize,
}

impl Span {
    pub fn new(start: usize, end: usize, line: usize, column: usize) -> Self {
        Self {
            start,
            end,
            line,
            column,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostic {
    pub span: Option<Span>,
    pub message: String,
}

impl Diagnostic {
    pub fn new(span: Option<Span>, message: impl Into<String>) -> Self {
        Self {
            span,
            message: message.into(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompileError {
    diagnostics: Vec<Diagnostic>,
}

impl CompileError {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            diagnostics: vec![Diagnostic::new(None, message)],
        }
    }

    pub fn at(span: Span, message: impl Into<String>) -> Self {
        Self {
            diagnostics: vec![Diagnostic::new(Some(span), message)],
        }
    }

    pub fn diagnostics(&self) -> &[Diagnostic] {
        &self.diagnostics
    }
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (index, diagnostic) in self.diagnostics.iter().enumerate() {
            if index > 0 {
                writeln!(f)?;
            }
            match diagnostic.span {
                Some(span) => write!(
                    f,
                    "error at {}:{}: {}",
                    span.line, span.column, diagnostic.message
                )?,
                None => write!(f, "error: {}", diagnostic.message)?,
            }
        }
        Ok(())
    }
}

impl Error for CompileError {}
