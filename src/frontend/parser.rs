use crate::error::CompileError;
use crate::frontend::ast::{
    AssignOp, BinaryOp, Block, BlockItem, Decl, Expr, ForInit, Function, Init, Item, LValue, Param,
    Program, Stmt, SwitchArm, SwitchLabel, Type, UnaryOp, UpdateOp, VarDef,
};
use crate::frontend::lexer::{Lexer, Token, TokenKind};

pub use crate::frontend::ast::LanguageProfile;

pub struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    profile: LanguageProfile,
}

impl Parser {
    pub fn new(source: &str) -> Result<Self, CompileError> {
        Self::new_with_profile(source, LanguageProfile::default())
    }

    pub fn new_with_profile(source: &str, profile: LanguageProfile) -> Result<Self, CompileError> {
        Ok(Self {
            tokens: Lexer::new_with_profile(source, profile).tokenize()?,
            pos: 0,
            profile,
        })
    }

    pub fn parse_program(&mut self) -> Result<Program, CompileError> {
        let mut items = Vec::new();
        while !self.at(&TokenKind::Eof) {
            items.push(self.parse_item()?);
        }
        Ok(Program {
            profile: self.profile,
            items,
        })
    }

    fn parse_item(&mut self) -> Result<Item, CompileError> {
        if self.eat(&TokenKind::Const) {
            let ty = self.parse_btype()?;
            let defs = self.parse_var_defs()?;
            self.expect(&TokenKind::Semi)?;
            return Ok(Item::Decl(Decl {
                is_const: true,
                ty,
                defs,
            }));
        }

        let ty = self.parse_type()?;
        let name = self.expect_ident()?;
        if self.eat(&TokenKind::LParen) {
            let params = self.parse_params()?;
            self.expect(&TokenKind::RParen)?;
            let body = self.parse_block()?;
            Ok(Item::Function(Function {
                ret: ty,
                name,
                params,
                body,
            }))
        } else {
            if ty == Type::Void {
                return Err(self.error_here("variables cannot have type void"));
            }
            let mut defs = vec![self.parse_var_def_tail(name)?];
            while self.eat(&TokenKind::Comma) {
                defs.push(self.parse_var_def()?);
            }
            self.expect(&TokenKind::Semi)?;
            Ok(Item::Decl(Decl {
                is_const: false,
                ty,
                defs,
            }))
        }
    }

    fn parse_decl(&mut self) -> Result<Decl, CompileError> {
        let is_const = self.eat(&TokenKind::Const);
        let ty = self.parse_btype()?;
        let defs = self.parse_var_defs()?;
        self.expect(&TokenKind::Semi)?;
        Ok(Decl { is_const, ty, defs })
    }

    fn parse_var_defs(&mut self) -> Result<Vec<VarDef>, CompileError> {
        let mut defs = vec![self.parse_var_def()?];
        while self.eat(&TokenKind::Comma) {
            defs.push(self.parse_var_def()?);
        }
        Ok(defs)
    }

    fn parse_var_def(&mut self) -> Result<VarDef, CompileError> {
        let name = self.expect_ident()?;
        self.parse_var_def_tail(name)
    }

    fn parse_var_def_tail(&mut self, name: String) -> Result<VarDef, CompileError> {
        let mut dims = Vec::new();
        while self.eat(&TokenKind::LBracket) {
            dims.push(self.parse_expr()?);
            self.expect(&TokenKind::RBracket)?;
        }
        let init = if self.eat(&TokenKind::Assign) {
            Some(self.parse_init()?)
        } else {
            None
        };
        Ok(VarDef { name, dims, init })
    }

    fn parse_init(&mut self) -> Result<Init, CompileError> {
        if self.eat(&TokenKind::LBrace) {
            let mut values = Vec::new();
            if !self.eat(&TokenKind::RBrace) {
                loop {
                    values.push(self.parse_init()?);
                    if self.eat(&TokenKind::Comma) {
                        if self.eat(&TokenKind::RBrace) {
                            break;
                        }
                    } else {
                        self.expect(&TokenKind::RBrace)?;
                        break;
                    }
                }
            }
            Ok(Init::List(values))
        } else {
            Ok(Init::Expr(self.parse_expr()?))
        }
    }

    fn parse_params(&mut self) -> Result<Vec<Param>, CompileError> {
        if self.at(&TokenKind::RParen) {
            return Ok(Vec::new());
        }
        let mut params = vec![self.parse_param()?];
        while self.eat(&TokenKind::Comma) {
            params.push(self.parse_param()?);
        }
        Ok(params)
    }

    fn parse_param(&mut self) -> Result<Param, CompileError> {
        let ty = self.parse_btype()?;
        let name = self.expect_ident()?;
        let mut dims = Vec::new();
        if self.eat(&TokenKind::LBracket) {
            self.expect(&TokenKind::RBracket)?;
            dims.push(None);
            while self.eat(&TokenKind::LBracket) {
                dims.push(Some(self.parse_expr()?));
                self.expect(&TokenKind::RBracket)?;
            }
        }
        Ok(Param { ty, name, dims })
    }

    fn parse_block(&mut self) -> Result<Block, CompileError> {
        self.expect(&TokenKind::LBrace)?;
        let mut items = Vec::new();
        while !self.eat(&TokenKind::RBrace) {
            if self.at(&TokenKind::Eof) {
                return Err(self.error_here("unterminated block"));
            }
            if self.at(&TokenKind::Const)
                || self.at(&TokenKind::IntKw)
                || self.at(&TokenKind::FloatKw)
            {
                items.push(BlockItem::Decl(self.parse_decl()?));
            } else {
                items.push(BlockItem::Stmt(self.parse_stmt()?));
            }
        }
        Ok(Block { items })
    }

    fn parse_stmt(&mut self) -> Result<Stmt, CompileError> {
        if self.at(&TokenKind::LBrace) {
            return Ok(Stmt::Block(self.parse_block()?));
        }
        if self.eat(&TokenKind::Semi) {
            return Ok(Stmt::Empty);
        }
        if self.eat(&TokenKind::If) {
            self.expect(&TokenKind::LParen)?;
            let cond = self.parse_expr()?;
            self.expect(&TokenKind::RParen)?;
            let then_branch = Box::new(self.parse_stmt()?);
            let else_branch = if self.eat(&TokenKind::Else) {
                Some(Box::new(self.parse_stmt()?))
            } else {
                None
            };
            return Ok(Stmt::If {
                cond,
                then_branch,
                else_branch,
            });
        }
        if self.eat(&TokenKind::While) {
            self.expect(&TokenKind::LParen)?;
            let cond = self.parse_expr()?;
            self.expect(&TokenKind::RParen)?;
            let body = Box::new(self.parse_stmt()?);
            return Ok(Stmt::While { cond, body });
        }
        if self.at(&TokenKind::For) {
            self.require_common_c("for statement")?;
            self.advance();
            return self.parse_for_stmt();
        }
        if self.at(&TokenKind::Do) {
            self.require_common_c("do-while statement")?;
            self.advance();
            return self.parse_do_while_stmt();
        }
        if self.at(&TokenKind::Switch) {
            self.require_common_c("switch statement")?;
            self.advance();
            return self.parse_switch_stmt();
        }
        if self.at(&TokenKind::Case) || self.at(&TokenKind::Default) {
            return Err(self.error_here("case/default label used outside a switch body"));
        }
        if self.eat(&TokenKind::Break) {
            self.expect(&TokenKind::Semi)?;
            return Ok(Stmt::Break);
        }
        if self.eat(&TokenKind::Continue) {
            self.expect(&TokenKind::Semi)?;
            return Ok(Stmt::Continue);
        }
        if self.eat(&TokenKind::Return) {
            let expr = if self.eat(&TokenKind::Semi) {
                None
            } else {
                let expr = self.parse_expr()?;
                self.expect(&TokenKind::Semi)?;
                Some(expr)
            };
            return Ok(Stmt::Return(expr));
        }

        let expr = self.parse_expr()?;
        if !self.profile.supports_common_c() && self.eat(&TokenKind::Assign) {
            let Expr::LValue(target) = expr else {
                return Err(self.error_here("assignment target must be an lvalue"));
            };
            let value = self.parse_expr()?;
            self.expect(&TokenKind::Semi)?;
            Ok(Stmt::Assign { target, value })
        } else {
            self.expect(&TokenKind::Semi)?;
            Ok(Stmt::Expr(expr))
        }
    }

    fn parse_for_stmt(&mut self) -> Result<Stmt, CompileError> {
        self.expect(&TokenKind::LParen)?;
        let init = if self.eat(&TokenKind::Semi) {
            None
        } else if self.starts_decl() {
            Some(ForInit::Decl(self.parse_decl()?))
        } else {
            let expr = self.parse_expr()?;
            self.expect(&TokenKind::Semi)?;
            Some(ForInit::Expr(expr))
        };
        let cond = if self.eat(&TokenKind::Semi) {
            None
        } else {
            let cond = self.parse_expr()?;
            self.expect(&TokenKind::Semi)?;
            Some(cond)
        };
        let step = if self.at(&TokenKind::RParen) {
            None
        } else {
            Some(self.parse_expr()?)
        };
        self.expect(&TokenKind::RParen)?;
        let body = Box::new(self.parse_stmt()?);
        Ok(Stmt::For {
            init,
            cond,
            step,
            body,
        })
    }

    fn parse_do_while_stmt(&mut self) -> Result<Stmt, CompileError> {
        let body = Box::new(self.parse_stmt()?);
        self.expect(&TokenKind::While)?;
        self.expect(&TokenKind::LParen)?;
        let cond = self.parse_expr()?;
        self.expect(&TokenKind::RParen)?;
        self.expect(&TokenKind::Semi)?;
        Ok(Stmt::DoWhile { body, cond })
    }

    fn parse_switch_stmt(&mut self) -> Result<Stmt, CompileError> {
        self.expect(&TokenKind::LParen)?;
        let discr = self.parse_expr()?;
        self.expect(&TokenKind::RParen)?;
        self.expect(&TokenKind::LBrace)?;

        let mut prologue = Vec::new();
        let mut arms: Vec<SwitchArm> = Vec::new();
        while !self.eat(&TokenKind::RBrace) {
            if self.at(&TokenKind::Eof) {
                return Err(self.error_here("unterminated switch body"));
            }
            if self.eat(&TokenKind::Case) {
                let value = self.parse_expr()?;
                self.expect(&TokenKind::Colon)?;
                arms.push(SwitchArm {
                    label: SwitchLabel::Case(value),
                    items: Vec::new(),
                });
                continue;
            }
            if self.eat(&TokenKind::Default) {
                self.expect(&TokenKind::Colon)?;
                arms.push(SwitchArm {
                    label: SwitchLabel::Default,
                    items: Vec::new(),
                });
                continue;
            }

            let item = self.parse_block_item()?;
            if let Some(arm) = arms.last_mut() {
                arm.items.push(item);
            } else {
                prologue.push(item);
            }
        }
        Ok(Stmt::Switch {
            discr,
            prologue,
            arms,
        })
    }

    fn parse_block_item(&mut self) -> Result<BlockItem, CompileError> {
        if self.starts_decl() {
            Ok(BlockItem::Decl(self.parse_decl()?))
        } else {
            Ok(BlockItem::Stmt(self.parse_stmt()?))
        }
    }

    fn starts_decl(&self) -> bool {
        self.at(&TokenKind::Const) || self.at(&TokenKind::IntKw) || self.at(&TokenKind::FloatKw)
    }

    fn parse_expr(&mut self) -> Result<Expr, CompileError> {
        self.parse_assignment()
    }

    fn parse_assignment(&mut self) -> Result<Expr, CompileError> {
        let expr = self.parse_conditional()?;
        let Some(op) = self.parse_assignment_op()? else {
            return Ok(expr);
        };
        let Expr::LValue(target) = expr else {
            return Err(self.error_at_previous("assignment target must be an lvalue"));
        };
        let value = self.parse_assignment()?;
        Ok(Expr::Assign {
            target,
            op,
            value: Box::new(value),
        })
    }

    fn parse_assignment_op(&mut self) -> Result<Option<AssignOp>, CompileError> {
        let op = if self.at(&TokenKind::Assign) {
            AssignOp::Assign
        } else if self.at(&TokenKind::PlusAssign) {
            AssignOp::Add
        } else if self.at(&TokenKind::MinusAssign) {
            AssignOp::Sub
        } else if self.at(&TokenKind::StarAssign) {
            AssignOp::Mul
        } else if self.at(&TokenKind::SlashAssign) {
            AssignOp::Div
        } else if self.at(&TokenKind::PercentAssign) {
            AssignOp::Rem
        } else if self.at(&TokenKind::AmpAssign) {
            AssignOp::BitAnd
        } else if self.at(&TokenKind::PipeAssign) {
            AssignOp::BitOr
        } else if self.at(&TokenKind::CaretAssign) {
            AssignOp::BitXor
        } else if self.at(&TokenKind::ShlAssign) {
            AssignOp::Shl
        } else if self.at(&TokenKind::ShrAssign) {
            AssignOp::Shr
        } else {
            return Ok(None);
        };
        if !self.profile.supports_common_c() && op == AssignOp::Assign {
            return Ok(None);
        }
        self.require_common_c("compound assignment operator")?;
        self.advance();
        Ok(Some(op))
    }

    fn parse_conditional(&mut self) -> Result<Expr, CompileError> {
        let cond = self.parse_logical_or()?;
        if !self.at(&TokenKind::Question) {
            return Ok(cond);
        }
        self.require_common_c("conditional operator")?;
        self.advance();
        let then_expr = self.parse_expr()?;
        self.expect(&TokenKind::Colon)?;
        let else_expr = self.parse_conditional()?;
        Ok(Expr::Conditional {
            cond: Box::new(cond),
            then_expr: Box::new(then_expr),
            else_expr: Box::new(else_expr),
        })
    }

    fn parse_logical_or(&mut self) -> Result<Expr, CompileError> {
        let mut expr = self.parse_logical_and()?;
        while self.eat(&TokenKind::OrOr) {
            let right = self.parse_logical_and()?;
            expr = Expr::Binary {
                op: BinaryOp::Or,
                left: Box::new(expr),
                right: Box::new(right),
            };
        }
        Ok(expr)
    }

    fn parse_logical_and(&mut self) -> Result<Expr, CompileError> {
        let mut expr = self.parse_bit_or()?;
        while self.eat(&TokenKind::AndAnd) {
            let right = self.parse_bit_or()?;
            expr = Expr::Binary {
                op: BinaryOp::And,
                left: Box::new(expr),
                right: Box::new(right),
            };
        }
        Ok(expr)
    }

    fn parse_bit_or(&mut self) -> Result<Expr, CompileError> {
        let mut expr = self.parse_bit_xor()?;
        while self.at(&TokenKind::Pipe) {
            self.require_common_c("bitwise-or operator")?;
            self.advance();
            let right = self.parse_bit_xor()?;
            expr = Expr::Binary {
                op: BinaryOp::BitOr,
                left: Box::new(expr),
                right: Box::new(right),
            };
        }
        Ok(expr)
    }

    fn parse_bit_xor(&mut self) -> Result<Expr, CompileError> {
        let mut expr = self.parse_bit_and()?;
        while self.at(&TokenKind::Caret) {
            self.require_common_c("bitwise-xor operator")?;
            self.advance();
            let right = self.parse_bit_and()?;
            expr = Expr::Binary {
                op: BinaryOp::BitXor,
                left: Box::new(expr),
                right: Box::new(right),
            };
        }
        Ok(expr)
    }

    fn parse_bit_and(&mut self) -> Result<Expr, CompileError> {
        let mut expr = self.parse_eq()?;
        while self.at(&TokenKind::Amp) {
            self.require_common_c("bitwise-and operator")?;
            self.advance();
            let right = self.parse_eq()?;
            expr = Expr::Binary {
                op: BinaryOp::BitAnd,
                left: Box::new(expr),
                right: Box::new(right),
            };
        }
        Ok(expr)
    }

    fn parse_eq(&mut self) -> Result<Expr, CompileError> {
        let mut expr = self.parse_rel()?;
        loop {
            let op = if self.eat(&TokenKind::EqEq) {
                BinaryOp::Eq
            } else if self.eat(&TokenKind::NotEq) {
                BinaryOp::Ne
            } else {
                break;
            };
            let right = self.parse_rel()?;
            expr = Expr::Binary {
                op,
                left: Box::new(expr),
                right: Box::new(right),
            };
        }
        Ok(expr)
    }

    fn parse_rel(&mut self) -> Result<Expr, CompileError> {
        let mut expr = self.parse_shift()?;
        loop {
            let op = if self.eat(&TokenKind::Lt) {
                BinaryOp::Lt
            } else if self.eat(&TokenKind::Le) {
                BinaryOp::Le
            } else if self.eat(&TokenKind::Gt) {
                BinaryOp::Gt
            } else if self.eat(&TokenKind::Ge) {
                BinaryOp::Ge
            } else {
                break;
            };
            let right = self.parse_shift()?;
            expr = Expr::Binary {
                op,
                left: Box::new(expr),
                right: Box::new(right),
            };
        }
        Ok(expr)
    }

    fn parse_shift(&mut self) -> Result<Expr, CompileError> {
        let mut expr = self.parse_add()?;
        loop {
            let op = if self.at(&TokenKind::Shl) {
                self.require_common_c("left-shift operator")?;
                self.advance();
                BinaryOp::Shl
            } else if self.at(&TokenKind::Shr) {
                self.require_common_c("right-shift operator")?;
                self.advance();
                BinaryOp::Shr
            } else {
                break;
            };
            let right = self.parse_add()?;
            expr = Expr::Binary {
                op,
                left: Box::new(expr),
                right: Box::new(right),
            };
        }
        Ok(expr)
    }

    fn parse_add(&mut self) -> Result<Expr, CompileError> {
        let mut expr = self.parse_mul()?;
        loop {
            let op = if self.eat(&TokenKind::Plus) {
                BinaryOp::Add
            } else if self.eat(&TokenKind::Minus) {
                BinaryOp::Sub
            } else {
                break;
            };
            let right = self.parse_mul()?;
            expr = Expr::Binary {
                op,
                left: Box::new(expr),
                right: Box::new(right),
            };
        }
        Ok(expr)
    }

    fn parse_mul(&mut self) -> Result<Expr, CompileError> {
        let mut expr = self.parse_unary()?;
        loop {
            let op = if self.eat(&TokenKind::Star) {
                BinaryOp::Mul
            } else if self.eat(&TokenKind::Slash) {
                BinaryOp::Div
            } else if self.eat(&TokenKind::Percent) {
                BinaryOp::Rem
            } else {
                break;
            };
            let right = self.parse_unary()?;
            expr = Expr::Binary {
                op,
                left: Box::new(expr),
                right: Box::new(right),
            };
        }
        Ok(expr)
    }

    fn parse_unary(&mut self) -> Result<Expr, CompileError> {
        if self.at(&TokenKind::PlusPlus) || self.at(&TokenKind::MinusMinus) {
            self.require_common_c("prefix increment/decrement")?;
            let op = if self.eat(&TokenKind::PlusPlus) {
                UpdateOp::Increment
            } else {
                self.advance();
                UpdateOp::Decrement
            };
            let operand = self.parse_unary()?;
            let Expr::LValue(target) = operand else {
                return Err(self.error_at_previous("prefix increment/decrement requires an lvalue"));
            };
            Ok(Expr::Update {
                target,
                op,
                prefix: true,
            })
        } else if self.eat(&TokenKind::Plus) {
            Ok(Expr::Unary {
                op: UnaryOp::Pos,
                expr: Box::new(self.parse_unary()?),
            })
        } else if self.eat(&TokenKind::Minus) {
            Ok(Expr::Unary {
                op: UnaryOp::Neg,
                expr: Box::new(self.parse_unary()?),
            })
        } else if self.eat(&TokenKind::Not) {
            Ok(Expr::Unary {
                op: UnaryOp::Not,
                expr: Box::new(self.parse_unary()?),
            })
        } else if self.at(&TokenKind::Tilde) {
            self.require_common_c("bitwise-not operator")?;
            self.advance();
            Ok(Expr::Unary {
                op: UnaryOp::BitNot,
                expr: Box::new(self.parse_unary()?),
            })
        } else {
            self.parse_postfix()
        }
    }

    fn parse_postfix(&mut self) -> Result<Expr, CompileError> {
        let mut expr = self.parse_primary()?;
        while self.at(&TokenKind::PlusPlus) || self.at(&TokenKind::MinusMinus) {
            self.require_common_c("postfix increment/decrement")?;
            let op = if self.eat(&TokenKind::PlusPlus) {
                UpdateOp::Increment
            } else {
                self.advance();
                UpdateOp::Decrement
            };
            let Expr::LValue(target) = expr else {
                return Err(
                    self.error_at_previous("postfix increment/decrement requires an lvalue")
                );
            };
            expr = Expr::Update {
                target,
                op,
                prefix: false,
            };
        }
        Ok(expr)
    }

    fn parse_primary(&mut self) -> Result<Expr, CompileError> {
        if self.eat(&TokenKind::LParen) {
            let expr = self.parse_expr()?;
            self.expect(&TokenKind::RParen)?;
            return Ok(expr);
        }
        match self.advance().kind.clone() {
            TokenKind::Int(value) => Ok(Expr::Int(value)),
            TokenKind::Float(value) => Ok(Expr::Float(value)),
            TokenKind::Ident(name) => {
                if self.eat(&TokenKind::LParen) {
                    let mut args = Vec::new();
                    if !self.at(&TokenKind::RParen) {
                        args.push(self.parse_expr()?);
                        while self.eat(&TokenKind::Comma) {
                            args.push(self.parse_expr()?);
                        }
                    }
                    self.expect(&TokenKind::RParen)?;
                    Ok(Expr::Call { name, args })
                } else {
                    let mut indices = Vec::new();
                    while self.eat(&TokenKind::LBracket) {
                        indices.push(self.parse_expr()?);
                        self.expect(&TokenKind::RBracket)?;
                    }
                    Ok(Expr::LValue(LValue { name, indices }))
                }
            }
            other => Err(self.error_at_previous(format!("expected expression, found {other:?}"))),
        }
    }

    fn parse_type(&mut self) -> Result<Type, CompileError> {
        if self.eat(&TokenKind::IntKw) {
            Ok(Type::Int)
        } else if self.eat(&TokenKind::FloatKw) {
            Ok(Type::Float)
        } else if self.eat(&TokenKind::Void) {
            Ok(Type::Void)
        } else {
            Err(self.error_here("expected type"))
        }
    }

    fn parse_btype(&mut self) -> Result<Type, CompileError> {
        match self.parse_type()? {
            Type::Void => Err(self.error_at_previous("expected int or float type")),
            ty => Ok(ty),
        }
    }

    fn expect_ident(&mut self) -> Result<String, CompileError> {
        match self.advance().kind.clone() {
            TokenKind::Ident(name) => Ok(name),
            other => Err(self.error_at_previous(format!("expected identifier, found {other:?}"))),
        }
    }

    fn expect(&mut self, expected: &TokenKind) -> Result<(), CompileError> {
        if self.eat(expected) {
            Ok(())
        } else {
            Err(self.error_here(format!(
                "expected {expected:?}, found {:?}",
                self.peek().kind
            )))
        }
    }

    fn require_common_c(&self, feature: &str) -> Result<(), CompileError> {
        if self.profile.supports_common_c() {
            Ok(())
        } else {
            Err(self.error_here(format!("{feature} requires the CommonC language profile")))
        }
    }

    fn eat(&mut self, expected: &TokenKind) -> bool {
        if self.at(expected) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn at(&self, expected: &TokenKind) -> bool {
        std::mem::discriminant(&self.peek().kind) == std::mem::discriminant(expected)
    }

    fn advance(&mut self) -> &Token {
        let pos = self.pos;
        if !self.at(&TokenKind::Eof) {
            self.pos += 1;
        }
        &self.tokens[pos]
    }

    fn peek(&self) -> &Token {
        &self.tokens[self.pos]
    }

    fn previous(&self) -> &Token {
        &self.tokens[self.pos.saturating_sub(1)]
    }

    fn error_here(&self, message: impl Into<String>) -> CompileError {
        CompileError::at(self.peek().span, message)
    }

    fn error_at_previous(&self, message: impl Into<String>) -> CompileError {
        CompileError::at(self.previous().span, message)
    }
}
