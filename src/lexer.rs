use crate::diagnostics::{Diagnostic, DiagnosticKind, Span};

#[derive(Debug, Clone, PartialEq)]
pub enum TokenKind {
    // Keywords
    Budget,
    Ram,
    Const,
    Device,
    Fn,
    Let,
    Mut,
    For,
    In,
    If,
    Else,
    Par,
    Return,
    True,
    False,
    Tensor,

    // Identifiers and literals
    Ident(String),
    Int(i128),
    Float(f64),
    Str(String),

    // Delimiters
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,

    // Punctuation
    Colon,
    Semi,
    Comma,
    Dot,
    DotDot,
    Arrow,

    // Operators
    Eq,
    EqEq,
    NotEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Amp,
    AmpAmp,
    PipePipe,
    Bang,

    Newline,
    Eof,
}

#[derive(Debug, Clone)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}

pub struct Lexer<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    line: usize,
    col: usize,
}

impl<'a> Lexer<'a> {
    pub fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
            line: 1,
            col: 1,
        }
    }

    pub fn tokenize(mut self) -> Result<Vec<Token>, Vec<Diagnostic>> {
        let mut tokens = Vec::new();
        let mut errors = Vec::new();

        while let Some(ch) = self.peek_char() {
            match ch {
                ' ' | '\t' | '\r' => {
                    self.advance_char();
                }
                '\n' => {
                    let span = Span::new(self.line, self.col, self.pos, 1);
                    self.advance_char();
                    if !matches!(
                        tokens.last().map(|t: &Token| &t.kind),
                        Some(TokenKind::Newline) | None
                    ) {
                        tokens.push(Token {
                            kind: TokenKind::Newline,
                            span,
                        });
                    }
                }
                '/' if self.peek_next_char() == Some('/') => {
                    while let Some(c) = self.peek_char() {
                        if c == '\n' {
                            break;
                        }
                        self.advance_char();
                    }
                }
                '/' if self.peek_next_char() == Some('*') => {
                    let start_line = self.line;
                    let start_col = self.col;
                    let start_pos = self.pos;
                    self.advance_char();
                    self.advance_char();
                    let mut depth = 1usize;
                    while depth > 0 {
                        match (self.peek_char(), self.peek_next_char()) {
                            (Some('/'), Some('*')) => {
                                self.advance_char();
                                self.advance_char();
                                depth += 1;
                            }
                            (Some('*'), Some('/')) => {
                                self.advance_char();
                                self.advance_char();
                                depth -= 1;
                            }
                            (Some(_), _) => {
                                self.advance_char();
                            }
                            (None, _) => {
                                errors.push(Diagnostic::new(
                                    DiagnosticKind::Lex,
                                    "unterminated block comment",
                                    Some(Span::new(start_line, start_col, start_pos, 2)),
                                ));
                                break;
                            }
                        }
                    }
                }
                '"' => match self.lex_string() {
                    Ok(tok) => tokens.push(tok),
                    Err(diag) => errors.push(diag),
                },
                '0'..='9' => match self.lex_number() {
                    Ok(tok) => tokens.push(tok),
                    Err(diag) => errors.push(diag),
                },
                c if is_ident_start(c) => tokens.push(self.lex_ident()),
                '(' => tokens.push(self.single_token(TokenKind::LParen)),
                ')' => tokens.push(self.single_token(TokenKind::RParen)),
                '{' => tokens.push(self.single_token(TokenKind::LBrace)),
                '}' => tokens.push(self.single_token(TokenKind::RBrace)),
                '[' => tokens.push(self.single_token(TokenKind::LBracket)),
                ']' => tokens.push(self.single_token(TokenKind::RBracket)),
                ':' => tokens.push(self.single_token(TokenKind::Colon)),
                ';' => tokens.push(self.single_token(TokenKind::Semi)),
                ',' => tokens.push(self.single_token(TokenKind::Comma)),
                '+' => tokens.push(self.single_token(TokenKind::Plus)),
                '*' => tokens.push(self.single_token(TokenKind::Star)),
                '/' => tokens.push(self.single_token(TokenKind::Slash)),
                '%' => tokens.push(self.single_token(TokenKind::Percent)),
                '.' => {
                    if self.peek_next_char() == Some('.') {
                        tokens.push(self.double_token(TokenKind::DotDot));
                    } else {
                        tokens.push(self.single_token(TokenKind::Dot));
                    }
                }
                '-' => {
                    if self.peek_next_char() == Some('>') {
                        tokens.push(self.double_token(TokenKind::Arrow));
                    } else {
                        tokens.push(self.single_token(TokenKind::Minus));
                    }
                }
                '=' => {
                    if self.peek_next_char() == Some('=') {
                        tokens.push(self.double_token(TokenKind::EqEq));
                    } else {
                        tokens.push(self.single_token(TokenKind::Eq));
                    }
                }
                '!' => {
                    if self.peek_next_char() == Some('=') {
                        tokens.push(self.double_token(TokenKind::NotEq));
                    } else {
                        tokens.push(self.single_token(TokenKind::Bang));
                    }
                }
                '<' => {
                    if self.peek_next_char() == Some('=') {
                        tokens.push(self.double_token(TokenKind::LtEq));
                    } else {
                        tokens.push(self.single_token(TokenKind::Lt));
                    }
                }
                '>' => {
                    if self.peek_next_char() == Some('=') {
                        tokens.push(self.double_token(TokenKind::GtEq));
                    } else {
                        tokens.push(self.single_token(TokenKind::Gt));
                    }
                }
                '&' => {
                    if self.peek_next_char() == Some('&') {
                        tokens.push(self.double_token(TokenKind::AmpAmp));
                    } else {
                        tokens.push(self.single_token(TokenKind::Amp));
                    }
                }
                '|' => {
                    if self.peek_next_char() == Some('|') {
                        tokens.push(self.double_token(TokenKind::PipePipe));
                    } else {
                        let span = Span::new(self.line, self.col, self.pos, ch.len_utf8());
                        self.advance_char();
                        errors.push(Diagnostic::new(
                            DiagnosticKind::Lex,
                            "unexpected '|' (did you mean '||' for logical OR?)",
                            Some(span),
                        ));
                    }
                }
                unexpected => {
                    let span = Span::new(self.line, self.col, self.pos, unexpected.len_utf8());
                    self.advance_char();
                    errors.push(Diagnostic::new(
                        DiagnosticKind::Lex,
                        format!("unexpected character '{}'", unexpected),
                        Some(span),
                    ));
                }
            }
        }

        if errors.is_empty() {
            tokens.push(Token {
                kind: TokenKind::Eof,
                span: Span::new(self.line, self.col, self.pos, 0),
            });
            Ok(tokens)
        } else {
            Err(errors)
        }
    }

    fn peek_char(&self) -> Option<char> {
        self.src[self.pos..].chars().next()
    }

    fn peek_next_char(&self) -> Option<char> {
        let mut iter = self.src[self.pos..].chars();
        iter.next()?;
        iter.next()
    }

    fn advance_char(&mut self) -> Option<char> {
        let ch = self.peek_char()?;
        self.pos += ch.len_utf8();
        if ch == '\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        Some(ch)
    }

    fn single_token(&mut self, kind: TokenKind) -> Token {
        let span = Span::new(self.line, self.col, self.pos, 1);
        self.advance_char();
        Token { kind, span }
    }

    fn double_token(&mut self, kind: TokenKind) -> Token {
        let span = Span::new(self.line, self.col, self.pos, 2);
        self.advance_char();
        self.advance_char();
        Token { kind, span }
    }

    fn lex_ident(&mut self) -> Token {
        let start_line = self.line;
        let start_col = self.col;
        let start_pos = self.pos;
        while let Some(c) = self.peek_char() {
            if is_ident_continue(c) {
                self.advance_char();
            } else {
                break;
            }
        }
        let text = &self.src[start_pos..self.pos];
        let kind = match text {
            "budget" => TokenKind::Budget,
            "ram" => TokenKind::Ram,
            "const" => TokenKind::Const,
            "device" => TokenKind::Device,
            "fn" => TokenKind::Fn,
            "let" => TokenKind::Let,
            "mut" => TokenKind::Mut,
            "for" => TokenKind::For,
            "in" => TokenKind::In,
            "if" => TokenKind::If,
            "else" => TokenKind::Else,
            "par" => TokenKind::Par,
            "return" => TokenKind::Return,
            "true" => TokenKind::True,
            "false" => TokenKind::False,
            "Tensor" => TokenKind::Tensor,
            _ => TokenKind::Ident(text.to_string()),
        };
        Token {
            kind,
            span: Span::new(start_line, start_col, start_pos, self.pos - start_pos),
        }
    }

    fn lex_number(&mut self) -> Result<Token, Diagnostic> {
        let start_line = self.line;
        let start_col = self.col;
        let start_pos = self.pos;
        let mut is_float = false;

        while let Some(c) = self.peek_char() {
            if c.is_ascii_digit() || c == '_' {
                self.advance_char();
            } else {
                break;
            }
        }

        if self.peek_char() == Some('.')
            && self.peek_next_char().is_some_and(|c| c.is_ascii_digit())
        {
            is_float = true;
            self.advance_char();
            while let Some(c) = self.peek_char() {
                if c.is_ascii_digit() || c == '_' {
                    self.advance_char();
                } else {
                    break;
                }
            }
        }

        let raw = &self.src[start_pos..self.pos];
        let cleaned: String = raw.chars().filter(|&c| c != '_').collect();
        let span = Span::new(start_line, start_col, start_pos, self.pos - start_pos);

        if is_float {
            let val = cleaned.parse::<f64>().map_err(|_| {
                Diagnostic::new(
                    DiagnosticKind::Lex,
                    format!("invalid floating-point literal '{}'", raw),
                    Some(span),
                )
            })?;
            Ok(Token {
                kind: TokenKind::Float(val),
                span,
            })
        } else {
            let val = cleaned.parse::<i128>().map_err(|_| {
                Diagnostic::new(
                    DiagnosticKind::Lex,
                    format!("invalid integer literal '{}'", raw),
                    Some(span),
                )
            })?;
            Ok(Token {
                kind: TokenKind::Int(val),
                span,
            })
        }
    }

    fn lex_string(&mut self) -> Result<Token, Diagnostic> {
        let start_line = self.line;
        let start_col = self.col;
        let start_pos = self.pos;
        self.advance_char(); // opening quote

        let mut value = String::new();
        let mut closed = false;
        while let Some(c) = self.peek_char() {
            match c {
                '"' => {
                    self.advance_char();
                    closed = true;
                    break;
                }
                '\\' => {
                    self.advance_char();
                    match self.advance_char() {
                        Some('n') => value.push('\n'),
                        Some('r') => value.push('\r'),
                        Some('t') => value.push('\t'),
                        Some('\\') => value.push('\\'),
                        Some('"') => value.push('"'),
                        Some(other) => {
                            let span = Span::new(
                                self.line,
                                self.col.saturating_sub(1),
                                self.pos.saturating_sub(1),
                                2,
                            );
                            return Err(Diagnostic::new(
                                DiagnosticKind::Lex,
                                format!("unknown escape sequence '\\{}'", other),
                                Some(span),
                            ));
                        }
                        None => break,
                    }
                }
                '\n' => {
                    break;
                }
                other => {
                    self.advance_char();
                    value.push(other);
                }
            }
        }

        let span = Span::new(start_line, start_col, start_pos, self.pos - start_pos);
        if !closed {
            return Err(Diagnostic::new(
                DiagnosticKind::Lex,
                "unterminated string literal",
                Some(span),
            ));
        }

        let _ = self.bytes;
        Ok(Token {
            kind: TokenKind::Str(value),
            span,
        })
    }
}

fn is_ident_start(c: char) -> bool {
    c.is_ascii_alphabetic() || c == '_'
}

fn is_ident_continue(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}
