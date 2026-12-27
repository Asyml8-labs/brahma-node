// SPDX-License-Identifier: AGPL-3.0-only
//! Tokens to a statement tree, with Jinja2's grammar and operator precedence.

use std::sync::Arc;

use super::lexer::{Tok, Token};
use super::value::Value;
use crate::{err, Result};

/// Deeper nesting of expressions or blocks than this is refused.
/// Deepest syntax tree accepted; long operator and filter chains count too.
const MAX_NEST: usize = 1024;

#[derive(Debug)]
pub(crate) enum Expr {
    Const(Value),
    Name(String),
    List(Vec<Expr>),
    Tuple(Vec<Expr>),
    Dict(Vec<(Expr, Expr)>),
    Attr(Box<Expr>, String),
    Item(Box<Expr>, Box<Expr>),
    Slice(Box<Expr>, [Option<Box<Expr>>; 3]),
    Call(Box<Expr>, Args),
    Filter(Box<Expr>, String, Args),
    Test(Box<Expr>, String, Args),
    Not(Box<Expr>),
    Neg(Box<Expr>),
    Pos(Box<Expr>),
    Bin(BinOp, Box<Expr>, Box<Expr>),
    Concat(Vec<Expr>),
    And(Box<Expr>, Box<Expr>),
    Or(Box<Expr>, Box<Expr>),
    Compare(Box<Expr>, Vec<(CmpOp, Expr)>),
    Cond(Box<Expr>, Box<Expr>, Option<Box<Expr>>),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    Mod,
    Pow,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    In,
    NotIn,
}

#[derive(Debug, Default)]
pub(crate) struct Args {
    pub pos: Vec<Expr>,
    pub kw: Vec<(String, Expr)>,
    pub star: Option<Box<Expr>>,
    pub dstar: Option<Box<Expr>>,
}

#[derive(Debug, Clone)]
pub(crate) enum Target {
    Name(String),
    Tuple(Vec<Target>),
    Attr(String, String),
}

#[derive(Debug)]
pub(crate) struct ForLoop {
    pub target: Target,
    pub iter: Expr,
    pub cond: Option<Expr>,
    pub body: Vec<Stmt>,
    pub else_body: Vec<Stmt>,
    pub recursive: bool,
}

#[derive(Debug)]
pub(crate) struct MacroNode {
    pub name: String,
    pub params: Vec<(String, Option<Expr>)>,
    pub body: Vec<Stmt>,
    pub uses_varargs: bool,
    pub uses_kwargs: bool,
    pub uses_caller: bool,
}

#[derive(Debug)]
pub(crate) enum Stmt {
    Text(String),
    Output(Expr),
    If(Vec<(Expr, Vec<Stmt>)>, Vec<Stmt>),
    For(Arc<ForLoop>),
    Set(Target, Expr),
    SetBlock(Target, Vec<(String, Args)>, Vec<Stmt>),
    Macro(Arc<MacroNode>),
    CallBlock(Arc<MacroNode>, Expr),
    FilterBlock(Vec<(String, Args)>, Vec<Stmt>),
    With(Vec<(Target, Expr)>, Vec<Stmt>),
    Scope(Vec<Stmt>),
    Break,
    Continue,
}

pub(crate) fn parse(tokens: Vec<Token>) -> Result<Vec<Stmt>> {
    let mut p = Parser {
        toks: tokens,
        i: 0,
        nest: 0,
        loops: 0,
    };
    let (body, end) = p.subparse(&[])?;
    if let Some(end) = end {
        return Err(p.fail(&format!("Encountered unknown tag '{}'.", end)));
    }
    Ok(body)
}

struct Parser {
    toks: Vec<Token>,
    i: usize,
    nest: usize,
    loops: usize,
}

const EOF: Tok = Tok::Op("<eof>");

impl Parser {
    fn cur(&self) -> &Tok {
        self.toks.get(self.i).map_or(&EOF, |t| &t.tok)
    }
    fn look(&self) -> &Tok {
        self.toks.get(self.i + 1).map_or(&EOF, |t| &t.tok)
    }
    fn next(&mut self) -> Tok {
        let t = self.cur().clone();
        self.i += 1;
        t
    }
    fn line(&self) -> usize {
        self.toks
            .get(self.i)
            .or_else(|| self.toks.last())
            .map_or(1, |t| t.line)
    }
    fn fail(&self, msg: &str) -> crate::Error {
        err(format!("{} (line {})", msg, self.line()))
    }
    fn is_op(&self, op: &str) -> bool {
        matches!(self.cur(), Tok::Op(o) if *o == op)
    }
    fn is_name(&self, name: &str) -> bool {
        matches!(self.cur(), Tok::Name(n) if n == name)
    }
    fn skip_op(&mut self, op: &str) -> bool {
        if self.is_op(op) {
            self.i += 1;
            true
        } else {
            false
        }
    }
    fn skip_name(&mut self, name: &str) -> bool {
        if self.is_name(name) {
            self.i += 1;
            true
        } else {
            false
        }
    }
    fn expect_op(&mut self, op: &str) -> Result<()> {
        if self.skip_op(op) {
            Ok(())
        } else {
            Err(self.fail(&format!("expected '{}', got {}", op, describe(self.cur()))))
        }
    }
    fn expect_name(&mut self) -> Result<String> {
        match self.next() {
            Tok::Name(n) => Ok(n),
            t => {
                self.i -= 1;
                Err(self.fail(&format!("expected name, got {}", describe(&t))))
            }
        }
    }
    fn expect_block_end(&mut self) -> Result<()> {
        if *self.cur() == Tok::BlockEnd {
            self.i += 1;
            Ok(())
        } else {
            Err(self.fail(&format!(
                "expected end of statement block, got {}",
                describe(self.cur())
            )))
        }
    }
    /// One more link in a left-leaning chain such as `a + b + c`.
    fn link(&mut self, links: &mut usize) -> Result<()> {
        *links += 1;
        self.enter()
    }

    fn enter(&mut self) -> Result<()> {
        self.nest += 1;
        if self.nest > MAX_NEST {
            return Err(self.fail("template nested too deeply"));
        }
        Ok(())
    }

    /// Statements until a block tag named in `ends` (consumed, returned) or the end.
    fn subparse(&mut self, ends: &[&str]) -> Result<(Vec<Stmt>, Option<String>)> {
        let mut body = Vec::new();
        loop {
            match self.cur().clone() {
                Tok::Op("<eof>") if self.i >= self.toks.len() => {
                    if !ends.is_empty() {
                        return Err(self.fail(&format!(
                            "Unexpected end of template. Jinja was looking for the following tags: {}.",
                            ends.iter().map(|e| format!("'{}'", e)).collect::<Vec<_>>().join(" or ")
                        )));
                    }
                    return Ok((body, None));
                }
                Tok::Data(d) => {
                    self.i += 1;
                    body.push(Stmt::Text(d));
                }
                Tok::VarBegin => {
                    self.i += 1;
                    let e = self.parse_tuple(true, &[], false)?;
                    if *self.cur() != Tok::VarEnd {
                        return Err(self.fail(&format!(
                            "expected end of print statement, got {}",
                            describe(self.cur())
                        )));
                    }
                    self.i += 1;
                    body.push(Stmt::Output(e));
                }
                Tok::BlockBegin => {
                    self.i += 1;
                    let name = match self.cur() {
                        Tok::Name(n) => n.clone(),
                        t => {
                            return Err(
                                self.fail(&format!("tag name expected, got {}", describe(t)))
                            )
                        }
                    };
                    if ends.contains(&name.as_str()) {
                        self.i += 1;
                        return Ok((body, Some(name)));
                    }
                    self.enter()?;
                    let stmt = self.statement(&name)?;
                    self.nest -= 1;
                    body.push(stmt);
                }
                t => return Err(self.fail(&format!("unexpected {}", describe(&t)))),
            }
        }
    }

    fn body_until(&mut self, ends: &[&str]) -> Result<(Vec<Stmt>, String)> {
        let (body, end) = self.subparse(ends)?;
        Ok((body, end.unwrap_or_default()))
    }

    fn statement(&mut self, name: &str) -> Result<Stmt> {
        self.i += 1;
        match name {
            "if" => {
                let mut branches = Vec::new();
                let mut else_body = Vec::new();
                let mut cond = self.parse_tuple(false, &[], false)?;
                loop {
                    self.expect_block_end()?;
                    let (body, end) = self.body_until(&["elif", "else", "endif"])?;
                    branches.push((cond, body));
                    match end.as_str() {
                        "elif" => cond = self.parse_tuple(false, &[], false)?,
                        "else" => {
                            self.expect_block_end()?;
                            else_body = self.body_until(&["endif"])?.0;
                            break;
                        }
                        _ => break,
                    }
                }
                self.expect_block_end()?;
                Ok(Stmt::If(branches, else_body))
            }
            "for" => {
                let target = self.parse_target(&["in"], false)?;
                if !self.skip_name("in") {
                    return Err(self.fail("expected 'in'"));
                }
                let iter = self.parse_tuple(false, &["recursive"], false)?;
                let cond = if self.skip_name("if") {
                    Some(self.parse_expression(true)?)
                } else {
                    None
                };
                let recursive = self.skip_name("recursive");
                self.expect_block_end()?;
                self.loops += 1;
                let (body, end) = self.body_until(&["endfor", "else"])?;
                self.loops -= 1;
                let else_body = if end == "else" {
                    self.expect_block_end()?;
                    self.body_until(&["endfor"])?.0
                } else {
                    Vec::new()
                };
                self.expect_block_end()?;
                Ok(Stmt::For(Arc::new(ForLoop {
                    target,
                    iter,
                    cond,
                    body,
                    else_body,
                    recursive,
                })))
            }
            "set" => {
                let target = self.parse_target(&[], true)?;
                if self.skip_op("=") {
                    let e = self.parse_tuple(true, &[], false)?;
                    self.expect_block_end()?;
                    return Ok(Stmt::Set(target, e));
                }
                let filters = if self.is_op("|") {
                    self.parse_filter_chain(false)?
                } else {
                    Vec::new()
                };
                self.expect_block_end()?;
                let (body, _) = self.body_until(&["endset"])?;
                self.expect_block_end()?;
                Ok(Stmt::SetBlock(target, filters, body))
            }
            "macro" => {
                let name = self.expect_name()?;
                let params = self.parse_signature()?;
                self.expect_block_end()?;
                let saved = std::mem::replace(&mut self.loops, 0);
                let (body, _) = self.body_until(&["endmacro"])?;
                self.loops = saved;
                self.expect_block_end()?;
                Ok(Stmt::Macro(Arc::new(macro_node(name, params, body))))
            }
            "call" => {
                let params = if self.is_op("(") {
                    self.parse_signature()?
                } else {
                    Vec::new()
                };
                let call = self.parse_expression(true)?;
                if !matches!(call, Expr::Call(..)) {
                    return Err(self.fail("expected call"));
                }
                self.expect_block_end()?;
                let saved = std::mem::replace(&mut self.loops, 0);
                let (body, _) = self.body_until(&["endcall"])?;
                self.loops = saved;
                self.expect_block_end()?;
                Ok(Stmt::CallBlock(
                    Arc::new(macro_node("caller".into(), params, body)),
                    call,
                ))
            }
            "filter" => {
                let filters = self.parse_filter_chain(true)?;
                self.expect_block_end()?;
                let (body, _) = self.body_until(&["endfilter"])?;
                self.expect_block_end()?;
                Ok(Stmt::FilterBlock(filters, body))
            }
            "with" => {
                let mut targets = Vec::new();
                while *self.cur() != Tok::BlockEnd {
                    if !targets.is_empty() {
                        self.expect_op(",")?;
                    }
                    let t = self.parse_target(&[], false)?;
                    self.expect_op("=")?;
                    targets.push((t, self.parse_expression(true)?));
                }
                self.expect_block_end()?;
                let (body, _) = self.body_until(&["endwith"])?;
                self.expect_block_end()?;
                Ok(Stmt::With(targets, body))
            }
            "generation" => {
                self.expect_block_end()?;
                let (body, _) = self.body_until(&["endgeneration"])?;
                self.expect_block_end()?;
                Ok(Stmt::Scope(body))
            }
            "block" => {
                self.expect_name()?;
                self.skip_name("scoped");
                self.skip_name("required");
                self.expect_block_end()?;
                let (body, _) = self.body_until(&["endblock"])?;
                if matches!(self.cur(), Tok::Name(_)) {
                    self.i += 1;
                }
                self.expect_block_end()?;
                Ok(Stmt::Scope(body))
            }
            "print" => {
                let e = self.parse_tuple(true, &[], false)?;
                self.expect_block_end()?;
                Ok(Stmt::Output(e))
            }
            "break" | "continue" => {
                if self.loops == 0 {
                    return Err(self.fail(&format!("'{}' outside of a loop", name)));
                }
                self.expect_block_end()?;
                Ok(if name == "break" {
                    Stmt::Break
                } else {
                    Stmt::Continue
                })
            }
            "extends" | "include" | "import" | "from" => Err(self.fail(&format!(
                "'{}' needs a template loader, which chat templates do not have",
                name
            ))),
            _ => Err(self.fail(&format!("Encountered unknown tag '{}'.", name))),
        }
    }

    fn parse_signature(&mut self) -> Result<Vec<(String, Option<Expr>)>> {
        self.expect_op("(")?;
        let mut params: Vec<(String, Option<Expr>)> = Vec::new();
        while !self.is_op(")") {
            if !params.is_empty() {
                self.expect_op(",")?;
                if self.is_op(")") {
                    break;
                }
            }
            let name = self.expect_name()?;
            let default = if self.skip_op("=") {
                Some(self.parse_expression(true)?)
            } else {
                if params.iter().any(|p| p.1.is_some()) {
                    return Err(self.fail("non-default argument follows default argument"));
                }
                None
            };
            params.push((name, default));
        }
        self.expect_op(")")?;
        Ok(params)
    }

    fn parse_filter_chain(&mut self, start_inline: bool) -> Result<Vec<(String, Args)>> {
        let mut chain = Vec::new();
        let mut inline = start_inline;
        while self.is_op("|") || inline {
            if !inline {
                self.i += 1;
            }
            inline = false;
            let name = self.dotted_name()?;
            let args = if self.is_op("(") {
                self.parse_call_args()?
            } else {
                Args::default()
            };
            chain.push((name, args));
        }
        Ok(chain)
    }

    fn dotted_name(&mut self) -> Result<String> {
        let mut name = self.expect_name()?;
        while self.skip_op(".") {
            name.push('.');
            name.push_str(&self.expect_name()?);
        }
        Ok(name)
    }

    /// An assignment target: a name, `ns.attr` (with_namespace) or a tuple of names.
    fn parse_target(&mut self, extra_end: &[&str], with_namespace: bool) -> Result<Target> {
        if with_namespace && matches!(self.look(), Tok::Op(".")) {
            let ns = self.expect_name()?;
            self.i += 1;
            let attr = self.expect_name()?;
            return Ok(Target::Attr(ns, attr));
        }
        let e = self.parse_tuple_simplified(extra_end)?;
        to_target(e).ok_or_else(|| self.fail("can't assign to this expression"))
    }

    fn parse_tuple_simplified(&mut self, extra_end: &[&str]) -> Result<Expr> {
        let mut args = Vec::new();
        let mut is_tuple = false;
        loop {
            if !args.is_empty() {
                self.expect_op(",")?;
            }
            if self.is_tuple_end(extra_end) {
                break;
            }
            args.push(self.parse_primary()?);
            if self.is_op(",") {
                is_tuple = true;
            } else {
                break;
            }
        }
        if !is_tuple {
            return args
                .pop()
                .ok_or_else(|| self.fail("expected an expression"));
        }
        Ok(Expr::Tuple(args))
    }

    fn is_tuple_end(&self, extra_end: &[&str]) -> bool {
        match self.cur() {
            Tok::VarEnd | Tok::BlockEnd => true,
            Tok::Op(")") => true,
            Tok::Name(n) => extra_end.contains(&n.as_str()),
            _ => false,
        }
    }

    fn parse_tuple(
        &mut self,
        with_condexpr: bool,
        extra_end: &[&str],
        explicit_parens: bool,
    ) -> Result<Expr> {
        let mut args = Vec::new();
        let mut is_tuple = false;
        loop {
            if !args.is_empty() {
                self.expect_op(",")?;
            }
            if self.is_tuple_end(extra_end) {
                break;
            }
            args.push(self.parse_expression(with_condexpr)?);
            if self.is_op(",") {
                is_tuple = true;
            } else {
                break;
            }
        }
        if !is_tuple {
            if let Some(a) = args.pop() {
                return Ok(a);
            }
            if !explicit_parens {
                return Err(self.fail(&format!(
                    "Expected an expression, got {}",
                    describe(self.cur())
                )));
            }
        }
        Ok(Expr::Tuple(args))
    }

    fn parse_expression(&mut self, with_condexpr: bool) -> Result<Expr> {
        self.enter()?;
        let r = if with_condexpr {
            self.parse_condexpr()
        } else {
            self.parse_or()
        };
        self.nest -= 1;
        r
    }

    fn parse_condexpr(&mut self) -> Result<Expr> {
        let mut e1 = self.parse_or()?;
        let mut links = 0;
        while self.skip_name("if") {
            self.link(&mut links)?;
            let e2 = self.parse_or()?;
            let e3 = if self.skip_name("else") {
                Some(Box::new(self.parse_condexpr()?))
            } else {
                None
            };
            e1 = Expr::Cond(Box::new(e2), Box::new(e1), e3);
        }
        self.nest -= links;
        Ok(e1)
    }

    fn parse_or(&mut self) -> Result<Expr> {
        let mut left = self.parse_and()?;
        let mut links = 0;
        while self.skip_name("or") {
            self.link(&mut links)?;
            let right = self.parse_and()?;
            left = Expr::Or(Box::new(left), Box::new(right));
        }
        self.nest -= links;
        Ok(left)
    }

    fn parse_and(&mut self) -> Result<Expr> {
        let mut left = self.parse_not()?;
        let mut links = 0;
        while self.skip_name("and") {
            self.link(&mut links)?;
            let right = self.parse_not()?;
            left = Expr::And(Box::new(left), Box::new(right));
        }
        self.nest -= links;
        Ok(left)
    }

    fn parse_not(&mut self) -> Result<Expr> {
        if self.skip_name("not") {
            self.enter()?;
            let e = self.parse_not()?;
            self.nest -= 1;
            return Ok(Expr::Not(Box::new(e)));
        }
        self.parse_compare()
    }

    fn parse_compare(&mut self) -> Result<Expr> {
        let expr = self.parse_math1()?;
        let mut ops = Vec::new();
        loop {
            let op = match self.cur() {
                Tok::Op("==") => CmpOp::Eq,
                Tok::Op("!=") => CmpOp::Ne,
                Tok::Op("<") => CmpOp::Lt,
                Tok::Op("<=") => CmpOp::Le,
                Tok::Op(">") => CmpOp::Gt,
                Tok::Op(">=") => CmpOp::Ge,
                Tok::Name(n) if n == "in" => CmpOp::In,
                Tok::Name(n) if n == "not" && matches!(self.look(), Tok::Name(m) if m == "in") => {
                    self.i += 1;
                    CmpOp::NotIn
                }
                _ => break,
            };
            self.i += 1;
            ops.push((op, self.parse_math1()?));
        }
        if ops.is_empty() {
            return Ok(expr);
        }
        Ok(Expr::Compare(Box::new(expr), ops))
    }

    fn parse_math1(&mut self) -> Result<Expr> {
        let mut left = self.parse_concat()?;
        let mut links = 0;
        loop {
            let op = match self.cur() {
                Tok::Op("+") => BinOp::Add,
                Tok::Op("-") => BinOp::Sub,
                _ => break,
            };
            self.i += 1;
            self.link(&mut links)?;
            let right = self.parse_concat()?;
            left = Expr::Bin(op, Box::new(left), Box::new(right));
        }
        self.nest -= links;
        Ok(left)
    }

    fn parse_concat(&mut self) -> Result<Expr> {
        let mut args = vec![self.parse_math2()?];
        while self.skip_op("~") {
            args.push(self.parse_math2()?);
        }
        if args.len() == 1 {
            return Ok(args.pop().unwrap_or(Expr::Const(Value::None)));
        }
        Ok(Expr::Concat(args))
    }

    fn parse_math2(&mut self) -> Result<Expr> {
        let mut left = self.parse_pow()?;
        let mut links = 0;
        loop {
            let op = match self.cur() {
                Tok::Op("*") => BinOp::Mul,
                Tok::Op("/") => BinOp::Div,
                Tok::Op("//") => BinOp::FloorDiv,
                Tok::Op("%") => BinOp::Mod,
                _ => break,
            };
            self.i += 1;
            self.link(&mut links)?;
            let right = self.parse_pow()?;
            left = Expr::Bin(op, Box::new(left), Box::new(right));
        }
        self.nest -= links;
        Ok(left)
    }

    fn parse_pow(&mut self) -> Result<Expr> {
        let mut left = self.parse_unary(true)?;
        let mut links = 0;
        while self.skip_op("**") {
            self.link(&mut links)?;
            let right = self.parse_unary(true)?;
            left = Expr::Bin(BinOp::Pow, Box::new(left), Box::new(right));
        }
        self.nest -= links;
        Ok(left)
    }

    fn parse_unary(&mut self, with_filter: bool) -> Result<Expr> {
        self.enter()?;
        let mut node = if self.skip_op("-") {
            Expr::Neg(Box::new(self.parse_unary(false)?))
        } else if self.skip_op("+") {
            Expr::Pos(Box::new(self.parse_unary(false)?))
        } else {
            self.parse_primary()?
        };
        node = self.parse_postfix(node)?;
        if with_filter {
            node = self.parse_filter_expr(node)?;
        }
        self.nest -= 1;
        Ok(node)
    }

    fn parse_primary(&mut self) -> Result<Expr> {
        let t = self.next();
        Ok(match t {
            Tok::Name(n) => match n.as_str() {
                "true" | "True" => Expr::Const(Value::Bool(true)),
                "false" | "False" => Expr::Const(Value::Bool(false)),
                "none" | "None" => Expr::Const(Value::None),
                _ => Expr::Name(n),
            },
            Tok::Str(s) => {
                let mut s = s;
                while let Tok::Str(more) = self.cur() {
                    s.push_str(more);
                    self.i += 1;
                }
                Expr::Const(Value::from(s))
            }
            Tok::Int(i) => Expr::Const(Value::Int(i)),
            Tok::Float(f) => Expr::Const(Value::Float(f)),
            Tok::Op("(") => {
                self.enter()?;
                let e = self.parse_tuple(true, &[], true)?;
                self.nest -= 1;
                self.expect_op(")")?;
                e
            }
            Tok::Op("[") => {
                let mut items = Vec::new();
                while !self.is_op("]") {
                    if !items.is_empty() {
                        self.expect_op(",")?;
                    }
                    if self.is_op("]") {
                        break;
                    }
                    items.push(self.parse_expression(true)?);
                }
                self.expect_op("]")?;
                Expr::List(items)
            }
            Tok::Op("{") => {
                let mut items = Vec::new();
                while !self.is_op("}") {
                    if !items.is_empty() {
                        self.expect_op(",")?;
                    }
                    if self.is_op("}") {
                        break;
                    }
                    let k = self.parse_expression(true)?;
                    self.expect_op(":")?;
                    let v = self.parse_expression(true)?;
                    items.push((k, v));
                }
                self.expect_op("}")?;
                Expr::Dict(items)
            }
            t => {
                self.i -= 1;
                return Err(self.fail(&format!("unexpected {}", describe(&t))));
            }
        })
    }

    fn parse_postfix(&mut self, mut node: Expr) -> Result<Expr> {
        let mut links = 0;
        loop {
            if self.is_op(".") || self.is_op("[") || self.is_op("(") {
                self.link(&mut links)?;
            }
            if self.is_op(".") || self.is_op("[") {
                node = self.parse_subscript(node)?;
            } else if self.is_op("(") {
                let args = self.parse_call_args()?;
                node = Expr::Call(Box::new(node), args);
            } else {
                self.nest -= links;
                return Ok(node);
            }
        }
    }

    fn parse_filter_expr(&mut self, mut node: Expr) -> Result<Expr> {
        let mut links = 0;
        loop {
            if self.is_op("|") {
                for (name, args) in self.parse_filter_chain(false)? {
                    self.link(&mut links)?;
                    node = Expr::Filter(Box::new(node), name, args);
                }
            } else if self.is_name("is") {
                self.link(&mut links)?;
                node = self.parse_test(node)?;
            } else if self.is_op("(") {
                self.link(&mut links)?;
                let args = self.parse_call_args()?;
                node = Expr::Call(Box::new(node), args);
            } else {
                self.nest -= links;
                return Ok(node);
            }
        }
    }

    fn parse_test(&mut self, node: Expr) -> Result<Expr> {
        self.i += 1;
        let negated = self.skip_name("not");
        let name = self.dotted_name()?;
        let args = match self.cur() {
            Tok::Op("(") => self.parse_call_args()?,
            Tok::Name(n) if n == "else" || n == "or" || n == "and" => Args::default(),
            Tok::Name(n) if n == "is" => {
                return Err(self.fail("You cannot chain multiple tests with is"))
            }
            Tok::Name(_)
            | Tok::Str(_)
            | Tok::Int(_)
            | Tok::Float(_)
            | Tok::Op("[")
            | Tok::Op("{") => {
                let arg = self.parse_primary()?;
                let arg = self.parse_postfix(arg)?;
                Args {
                    pos: vec![arg],
                    ..Args::default()
                }
            }
            _ => Args::default(),
        };
        let t = Expr::Test(Box::new(node), name, args);
        Ok(if negated { Expr::Not(Box::new(t)) } else { t })
    }

    fn parse_subscript(&mut self, node: Expr) -> Result<Expr> {
        if self.skip_op(".") {
            return match self.next() {
                Tok::Name(n) => Ok(Expr::Attr(Box::new(node), n)),
                Tok::Int(i) => Ok(Expr::Item(
                    Box::new(node),
                    Box::new(Expr::Const(Value::Int(i))),
                )),
                t => {
                    self.i -= 1;
                    Err(self.fail(&format!("expected name or number, got {}", describe(&t))))
                }
            };
        }
        self.expect_op("[")?;
        let mut args = Vec::new();
        while !self.is_op("]") {
            if !args.is_empty() {
                self.expect_op(",")?;
            }
            args.push(self.parse_subscribed()?);
        }
        self.expect_op("]")?;
        let arg = if args.len() == 1 {
            args.pop().unwrap_or(Sub::Index(Expr::Const(Value::None)))
        } else {
            let mut items = Vec::new();
            for a in args {
                match a {
                    Sub::Index(e) => items.push(e),
                    Sub::Slice(_) => {
                        return Err(self.fail("slices in a tuple index are not supported"))
                    }
                }
            }
            Sub::Index(Expr::Tuple(items))
        };
        Ok(match arg {
            Sub::Index(e) => Expr::Item(Box::new(node), Box::new(e)),
            Sub::Slice(parts) => Expr::Slice(Box::new(node), parts),
        })
    }

    fn parse_subscribed(&mut self) -> Result<Sub> {
        let start = if self.is_op(":") {
            None
        } else {
            let e = self.parse_expression(true)?;
            if !self.is_op(":") {
                return Ok(Sub::Index(e));
            }
            Some(Box::new(e))
        };
        self.i += 1;
        let stop = if self.is_op(":") || self.is_op("]") || self.is_op(",") {
            None
        } else {
            Some(Box::new(self.parse_expression(true)?))
        };
        let step = if self.skip_op(":") {
            if self.is_op("]") || self.is_op(",") {
                None
            } else {
                Some(Box::new(self.parse_expression(true)?))
            }
        } else {
            None
        };
        Ok(Sub::Slice([start, stop, step]))
    }

    fn parse_call_args(&mut self) -> Result<Args> {
        self.expect_op("(")?;
        let mut a = Args::default();
        let mut first = true;
        while !self.is_op(")") {
            if !first {
                self.expect_op(",")?;
                if self.is_op(")") {
                    break;
                }
            }
            first = false;
            if self.skip_op("*") {
                a.star = Some(Box::new(self.parse_expression(true)?));
            } else if self.skip_op("**") {
                a.dstar = Some(Box::new(self.parse_expression(true)?));
            } else if matches!(self.cur(), Tok::Name(_)) && matches!(self.look(), Tok::Op("=")) {
                let key = self.expect_name()?;
                self.i += 1;
                let v = self.parse_expression(true)?;
                a.kw.push((key, v));
            } else {
                if !a.kw.is_empty() || a.star.is_some() || a.dstar.is_some() {
                    return Err(self.fail("Invalid argument syntax"));
                }
                a.pos.push(self.parse_expression(true)?);
            }
        }
        self.expect_op(")")?;
        Ok(a)
    }
}

enum Sub {
    Index(Expr),
    Slice([Option<Box<Expr>>; 3]),
}

fn to_target(e: Expr) -> Option<Target> {
    match e {
        Expr::Name(n) => Some(Target::Name(n)),
        Expr::Tuple(items) => items
            .into_iter()
            .map(to_target)
            .collect::<Option<Vec<_>>>()
            .map(Target::Tuple),
        _ => None,
    }
}

fn describe(t: &Tok) -> String {
    match t {
        Tok::Data(_) => "template data".into(),
        Tok::VarBegin => "'{{'".into(),
        Tok::VarEnd => "end of print statement".into(),
        Tok::BlockBegin => "'{%'".into(),
        Tok::BlockEnd => "end of statement block".into(),
        Tok::Name(n) => format!("'{}'", n),
        Tok::Str(_) => "string".into(),
        Tok::Int(_) => "integer".into(),
        Tok::Float(_) => "float".into(),
        Tok::Op("<eof>") => "end of template".into(),
        Tok::Op(o) => format!("'{}'", o),
    }
}

fn macro_node(name: String, params: Vec<(String, Option<Expr>)>, body: Vec<Stmt>) -> MacroNode {
    let mut names = Names::default();
    for s in &body {
        names.stmt(s);
    }
    for (_, d) in &params {
        if let Some(d) = d {
            names.expr(d);
        }
    }
    MacroNode {
        name,
        params,
        body,
        uses_varargs: names.varargs,
        uses_kwargs: names.kwargs,
        uses_caller: names.caller,
    }
}

/// Which of `varargs`, `kwargs` and `caller` a macro body reads (nested macros included, as
/// Jinja does).
#[derive(Default)]
struct Names {
    varargs: bool,
    kwargs: bool,
    caller: bool,
}

impl Names {
    fn stmts(&mut self, b: &[Stmt]) {
        for s in b {
            self.stmt(s);
        }
    }
    fn args(&mut self, a: &Args) {
        for e in &a.pos {
            self.expr(e);
        }
        for (_, e) in &a.kw {
            self.expr(e);
        }
        if let Some(e) = &a.star {
            self.expr(e);
        }
        if let Some(e) = &a.dstar {
            self.expr(e);
        }
    }
    fn stmt(&mut self, s: &Stmt) {
        match s {
            Stmt::Text(_) | Stmt::Break | Stmt::Continue => {}
            Stmt::Output(e) | Stmt::Set(_, e) => self.expr(e),
            Stmt::If(br, el) => {
                for (c, b) in br {
                    self.expr(c);
                    self.stmts(b);
                }
                self.stmts(el);
            }
            Stmt::For(f) => {
                self.expr(&f.iter);
                if let Some(c) = &f.cond {
                    self.expr(c);
                }
                self.stmts(&f.body);
                self.stmts(&f.else_body);
            }
            Stmt::SetBlock(_, fs, b) | Stmt::FilterBlock(fs, b) => {
                for (_, a) in fs {
                    self.args(a);
                }
                self.stmts(b);
            }
            Stmt::Macro(m) => {
                self.stmts(&m.body);
                for (_, d) in &m.params {
                    if let Some(d) = d {
                        self.expr(d);
                    }
                }
            }
            Stmt::CallBlock(m, c) => {
                self.expr(c);
                self.stmts(&m.body);
            }
            Stmt::With(t, b) => {
                for (_, e) in t {
                    self.expr(e);
                }
                self.stmts(b);
            }
            Stmt::Scope(b) => self.stmts(b),
        }
    }
    fn expr(&mut self, e: &Expr) {
        match e {
            Expr::Const(_) => {}
            Expr::Name(n) => match n.as_str() {
                "varargs" => self.varargs = true,
                "kwargs" => self.kwargs = true,
                "caller" => self.caller = true,
                _ => {}
            },
            Expr::List(v) | Expr::Tuple(v) | Expr::Concat(v) => {
                for x in v {
                    self.expr(x);
                }
            }
            Expr::Dict(v) => {
                for (k, x) in v {
                    self.expr(k);
                    self.expr(x);
                }
            }
            Expr::Attr(x, _) | Expr::Not(x) | Expr::Neg(x) | Expr::Pos(x) => self.expr(x),
            Expr::Item(a, b) | Expr::Bin(_, a, b) | Expr::And(a, b) | Expr::Or(a, b) => {
                self.expr(a);
                self.expr(b);
            }
            Expr::Slice(x, parts) => {
                self.expr(x);
                for p in parts.iter().flatten() {
                    self.expr(p);
                }
            }
            Expr::Call(x, a) | Expr::Filter(x, _, a) | Expr::Test(x, _, a) => {
                self.expr(x);
                self.args(a);
            }
            Expr::Compare(x, ops) => {
                self.expr(x);
                for (_, y) in ops {
                    self.expr(y);
                }
            }
            Expr::Cond(a, b, c) => {
                self.expr(a);
                self.expr(b);
                if let Some(c) = c {
                    self.expr(c);
                }
            }
        }
    }
}
