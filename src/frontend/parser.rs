use crate::error::CompileError;
use crate::frontend::ast::{
    BinaryOp, Block, BlockItem, Decl, Expr, Function, Init, Item, LValue, Param, Program, Stmt,
    Type, UnaryOp, VarDef,
};
use crate::frontend::lexer::{Lexer, Token, TokenKind};

pub struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    pub fn new(source: &str) -> Result<Self, CompileError> {
        Ok(Self {
            tokens: Lexer::new(source).tokenize()?,
            pos: 0,
        })
    }

    pub fn parse_program(&mut self) -> Result<Program, CompileError> {
        let mut items = Vec::new();
        while !self.at(&TokenKind::Eof) {
            items.push(self.parse_item()?);
        }
        Ok(Program { items })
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
        if self.eat(&TokenKind::Assign) {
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

    fn parse_expr(&mut self) -> Result<Expr, CompileError> {
        self.parse_or()
    }

    fn parse_or(&mut self) -> Result<Expr, CompileError> {
        let mut expr = self.parse_and()?;
        while self.eat(&TokenKind::OrOr) {
            let right = self.parse_and()?;
            expr = Expr::Binary {
                op: BinaryOp::Or,
                left: Box::new(expr),
                right: Box::new(right),
            };
        }
        Ok(expr)
    }

    fn parse_and(&mut self) -> Result<Expr, CompileError> {
        let mut expr = self.parse_eq()?;
        while self.eat(&TokenKind::AndAnd) {
            let right = self.parse_eq()?;
            expr = Expr::Binary {
                op: BinaryOp::And,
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
        let mut expr = self.parse_add()?;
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
        if self.eat(&TokenKind::Plus) {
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
        } else {
            self.parse_primary()
        }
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
