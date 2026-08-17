use crate::error::{CompileError, Span};
use crate::frontend::ast::LanguageProfile;

#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TokenKind {
    Ident(String),
    ReservedTypeAlias(String),
    Int(String),
    Float(String),
    String(String),
    Const,
    Typedef,
    Struct,
    Union,
    Enum,
    IntKw,
    FloatKw,
    Double,
    Void,
    Bool,
    Char,
    Signed,
    Unsigned,
    Short,
    Long,
    If,
    Else,
    While,
    For,
    Do,
    Switch,
    Case,
    Default,
    Break,
    Continue,
    Return,
    Plus,
    PlusPlus,
    PlusAssign,
    Minus,
    MinusMinus,
    MinusAssign,
    Arrow,
    Star,
    StarAssign,
    Slash,
    SlashAssign,
    Percent,
    PercentAssign,
    Not,
    Tilde,
    Amp,
    AmpAssign,
    Pipe,
    PipeAssign,
    Caret,
    CaretAssign,
    AndAnd,
    OrOr,
    EqEq,
    NotEq,
    Lt,
    Le,
    Shl,
    ShlAssign,
    Gt,
    Ge,
    Shr,
    ShrAssign,
    Assign,
    Question,
    Colon,
    DotDotDot,
    Dot,
    Comma,
    Semi,
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Eof,
}

pub struct Lexer<'a> {
    input: &'a str,
    bytes: &'a [u8],
    pos: usize,
    line: usize,
    column: usize,
    profile: LanguageProfile,
}

impl<'a> Lexer<'a> {
    pub fn new(input: &'a str) -> Self {
        Self::new_with_profile(input, LanguageProfile::default())
    }

    pub fn new_with_profile(input: &'a str, profile: LanguageProfile) -> Self {
        Self {
            input,
            bytes: input.as_bytes(),
            pos: 0,
            line: 1,
            column: 1,
            profile,
        }
    }

    pub fn tokenize(mut self) -> Result<Vec<Token>, CompileError> {
        let mut tokens = Vec::new();
        loop {
            let token = self.next_token()?;
            let eof = matches!(token.kind, TokenKind::Eof);
            tokens.push(token);
            if eof {
                break;
            }
        }
        Ok(tokens)
    }

    fn next_token(&mut self) -> Result<Token, CompileError> {
        self.skip_ws_and_comments()?;
        let start = self.pos;
        let line = self.line;
        let column = self.column;

        if self.pos >= self.bytes.len() {
            return Ok(Token {
                kind: TokenKind::Eof,
                span: Span::new(start, start, line, column),
            });
        }

        let ch = self.peek_byte();
        if is_ident_start(ch) {
            let text = self.take_while(is_ident_continue);
            let kind = match text {
                "const" => TokenKind::Const,
                "typedef" if self.profile.supports_common_c() => TokenKind::Typedef,
                "struct" if self.profile.supports_common_c() => TokenKind::Struct,
                "union" if self.profile.supports_common_c() => TokenKind::Union,
                "enum" if self.profile.supports_common_c() => TokenKind::Enum,
                "_Bool" if self.profile.supports_common_c() => TokenKind::Bool,
                "char" if self.profile.supports_common_c() => TokenKind::Char,
                "signed" if self.profile.supports_common_c() => TokenKind::Signed,
                "unsigned" if self.profile.supports_common_c() => TokenKind::Unsigned,
                "short" if self.profile.supports_common_c() => TokenKind::Short,
                "long" if self.profile.supports_common_c() => TokenKind::Long,
                "int" => TokenKind::IntKw,
                "float" => TokenKind::FloatKw,
                "double" if self.profile.supports_common_c() => TokenKind::Double,
                "void" => TokenKind::Void,
                "if" => TokenKind::If,
                "else" => TokenKind::Else,
                "while" => TokenKind::While,
                "for" if self.profile.supports_common_c() => TokenKind::For,
                "do" if self.profile.supports_common_c() => TokenKind::Do,
                "switch" if self.profile.supports_common_c() => TokenKind::Switch,
                "case" if self.profile.supports_common_c() => TokenKind::Case,
                "default" if self.profile.supports_common_c() => TokenKind::Default,
                "break" => TokenKind::Break,
                "continue" => TokenKind::Continue,
                "return" => TokenKind::Return,
                _ => TokenKind::Ident(text.to_string()),
            };
            return Ok(self.token(kind, start, line, column));
        }

        if ch.is_ascii_digit()
            || (ch == b'.' && self.peek_n(1).is_some_and(|next| next.is_ascii_digit()))
        {
            return self.lex_number(start, line, column);
        }

        if ch == b'"' {
            return self.lex_string(start, line, column);
        }

        let kind = match self.bump_byte() {
            b'+' if self.eat_byte(b'+') => TokenKind::PlusPlus,
            b'+' if self.eat_byte(b'=') => TokenKind::PlusAssign,
            b'+' => TokenKind::Plus,
            b'-' if self.eat_byte(b'-') => TokenKind::MinusMinus,
            b'-' if self.eat_byte(b'=') => TokenKind::MinusAssign,
            b'-' if self.eat_byte(b'>') => TokenKind::Arrow,
            b'-' => TokenKind::Minus,
            b'*' if self.eat_byte(b'=') => TokenKind::StarAssign,
            b'*' => TokenKind::Star,
            b'/' if self.eat_byte(b'=') => TokenKind::SlashAssign,
            b'/' => TokenKind::Slash,
            b'%' if self.eat_byte(b'=') => TokenKind::PercentAssign,
            b'%' => TokenKind::Percent,
            b'!' if self.eat_byte(b'=') => TokenKind::NotEq,
            b'!' => TokenKind::Not,
            b'&' if self.eat_byte(b'&') => TokenKind::AndAnd,
            b'&' if self.eat_byte(b'=') => TokenKind::AmpAssign,
            b'&' => TokenKind::Amp,
            b'|' if self.eat_byte(b'|') => TokenKind::OrOr,
            b'|' if self.eat_byte(b'=') => TokenKind::PipeAssign,
            b'|' => TokenKind::Pipe,
            b'^' if self.eat_byte(b'=') => TokenKind::CaretAssign,
            b'^' => TokenKind::Caret,
            b'~' => TokenKind::Tilde,
            b'=' if self.eat_byte(b'=') => TokenKind::EqEq,
            b'=' => TokenKind::Assign,
            b'<' if self.eat_byte(b'<') => {
                if self.eat_byte(b'=') {
                    TokenKind::ShlAssign
                } else {
                    TokenKind::Shl
                }
            }
            b'<' if self.eat_byte(b'=') => TokenKind::Le,
            b'<' => TokenKind::Lt,
            b'>' if self.eat_byte(b'>') => {
                if self.eat_byte(b'=') {
                    TokenKind::ShrAssign
                } else {
                    TokenKind::Shr
                }
            }
            b'>' if self.eat_byte(b'=') => TokenKind::Ge,
            b'>' => TokenKind::Gt,
            b'?' => TokenKind::Question,
            b':' => TokenKind::Colon,
            b'.' if self.eat_byte(b'.') && self.eat_byte(b'.') => TokenKind::DotDotDot,
            b'.' => TokenKind::Dot,
            b',' => TokenKind::Comma,
            b';' => TokenKind::Semi,
            b'(' => TokenKind::LParen,
            b')' => TokenKind::RParen,
            b'{' => TokenKind::LBrace,
            b'}' => TokenKind::RBrace,
            b'[' => TokenKind::LBracket,
            b']' => TokenKind::RBracket,
            other => {
                return Err(CompileError::at(
                    Span::new(start, self.pos, line, column),
                    format!("unexpected byte '{}'", other as char),
                ));
            }
        };
        Ok(self.token(kind, start, line, column))
    }

    fn lex_number(
        &mut self,
        start: usize,
        line: usize,
        column: usize,
    ) -> Result<Token, CompileError> {
        let mut is_float = false;
        if self.peek_byte() == b'0' && matches!(self.peek_n(1), Some(b'x' | b'X')) {
            self.bump_byte();
            self.bump_byte();
            while self.pos < self.bytes.len() && self.peek_byte().is_ascii_hexdigit() {
                self.bump_byte();
            }
            if self.pos < self.bytes.len() && self.peek_byte() == b'.' {
                is_float = true;
                self.bump_byte();
                while self.pos < self.bytes.len() && self.peek_byte().is_ascii_hexdigit() {
                    self.bump_byte();
                }
            }
            if self.pos < self.bytes.len() && matches!(self.peek_byte(), b'p' | b'P') {
                is_float = true;
                self.bump_byte();
                if self.pos < self.bytes.len() && matches!(self.peek_byte(), b'+' | b'-') {
                    self.bump_byte();
                }
                while self.pos < self.bytes.len() && self.peek_byte().is_ascii_digit() {
                    self.bump_byte();
                }
            }
        } else {
            while self.pos < self.bytes.len() && self.peek_byte().is_ascii_digit() {
                self.bump_byte();
            }
            if self.pos < self.bytes.len() && self.peek_byte() == b'.' {
                is_float = true;
                self.bump_byte();
                while self.pos < self.bytes.len() && self.peek_byte().is_ascii_digit() {
                    self.bump_byte();
                }
            }
            if self.pos < self.bytes.len() && matches!(self.peek_byte(), b'e' | b'E') {
                is_float = true;
                self.bump_byte();
                if self.pos < self.bytes.len() && matches!(self.peek_byte(), b'+' | b'-') {
                    self.bump_byte();
                }
                while self.pos < self.bytes.len() && self.peek_byte().is_ascii_digit() {
                    self.bump_byte();
                }
            }
        }

        let kind = if is_float {
            if self.profile.supports_common_c()
                && self.pos < self.bytes.len()
                && matches!(self.peek_byte(), b'f' | b'F' | b'l' | b'L')
            {
                self.bump_byte();
            }
            let text = &self.input[start..self.pos];
            TokenKind::Float(text.to_string())
        } else {
            while self.pos < self.bytes.len()
                && matches!(self.peek_byte(), b'u' | b'U' | b'l' | b'L')
            {
                self.bump_byte();
            }
            let text = &self.input[start..self.pos];
            TokenKind::Int(text.to_string())
        };
        Ok(self.token(kind, start, line, column))
    }

    fn lex_string(
        &mut self,
        start: usize,
        line: usize,
        column: usize,
    ) -> Result<Token, CompileError> {
        self.bump_byte();
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let ch = self.bump_byte();
            match ch {
                b'"' => return Ok(self.token(TokenKind::String(out), start, line, column)),
                b'\\' => {
                    let escaped = self.bump_byte();
                    out.push(match escaped {
                        b'n' => '\n',
                        b't' => '\t',
                        b'"' => '"',
                        b'\\' => '\\',
                        other => other as char,
                    });
                }
                other => out.push(other as char),
            }
        }
        Err(CompileError::at(
            Span::new(start, self.pos, line, column),
            "unterminated string literal",
        ))
    }

    fn skip_ws_and_comments(&mut self) -> Result<(), CompileError> {
        loop {
            while self.pos < self.bytes.len() && self.peek_byte().is_ascii_whitespace() {
                self.bump_byte();
            }
            if self.pos + 1 >= self.bytes.len() || self.peek_byte() != b'/' {
                return Ok(());
            }
            match self.peek_n(1) {
                Some(b'/') => {
                    while self.pos < self.bytes.len() && self.peek_byte() != b'\n' {
                        self.bump_byte();
                    }
                }
                Some(b'*') => {
                    let start = self.pos;
                    let line = self.line;
                    let column = self.column;
                    self.bump_byte();
                    self.bump_byte();
                    let mut closed = false;
                    while self.pos + 1 < self.bytes.len() {
                        if self.peek_byte() == b'*' && self.peek_n(1) == Some(b'/') {
                            self.bump_byte();
                            self.bump_byte();
                            closed = true;
                            break;
                        }
                        self.bump_byte();
                    }
                    if !closed {
                        return Err(CompileError::at(
                            Span::new(start, self.pos, line, column),
                            "unterminated block comment",
                        ));
                    }
                }
                _ => return Ok(()),
            }
        }
    }

    fn token(&self, kind: TokenKind, start: usize, line: usize, column: usize) -> Token {
        Token {
            kind,
            span: Span::new(start, self.pos, line, column),
        }
    }

    fn take_while(&mut self, pred: impl Fn(u8) -> bool) -> &'a str {
        let start = self.pos;
        while self.pos < self.bytes.len() && pred(self.peek_byte()) {
            self.bump_byte();
        }
        &self.input[start..self.pos]
    }

    fn eat_byte(&mut self, expected: u8) -> bool {
        if self.pos < self.bytes.len() && self.peek_byte() == expected {
            self.bump_byte();
            true
        } else {
            false
        }
    }

    fn peek_byte(&self) -> u8 {
        self.bytes[self.pos]
    }

    fn peek_n(&self, n: usize) -> Option<u8> {
        self.bytes.get(self.pos + n).copied()
    }

    fn bump_byte(&mut self) -> u8 {
        let byte = self.bytes[self.pos];
        self.pos += 1;
        if byte == b'\n' {
            self.line += 1;
            self.column = 1;
        } else {
            self.column += 1;
        }
        byte
    }
}

fn is_ident_start(ch: u8) -> bool {
    ch == b'_' || ch.is_ascii_alphabetic()
}

fn is_ident_continue(ch: u8) -> bool {
    is_ident_start(ch) || ch.is_ascii_digit()
}
