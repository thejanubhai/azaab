use std::fmt;

/// Source location span with 1-based line and column numbers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Span {
    pub line: usize,
    pub col: usize,
    pub offset: usize,
    pub len: usize,
}

impl Span {
    pub fn new(line: usize, col: usize, offset: usize, len: usize) -> Self {
        Self {
            line,
            col,
            offset,
            len,
        }
    }

    pub fn merge(self, end: Span) -> Self {
        if self.offset == 0 && self.len == 0 && self.line == 0 {
            return end;
        }
        let end_offset = end.offset.saturating_add(end.len);
        let len = end_offset.saturating_sub(self.offset).max(self.len);
        Self {
            line: self.line,
            col: self.col,
            offset: self.offset,
            len,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiagnosticKind {
    Lex,
    Parse,
    Type,
    Borrow,
    DataRace,
    Recursion,
    Security,
    Budget,
    Codegen,
    Io,
}

impl DiagnosticKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Lex => "lex error",
            Self::Parse => "parse error",
            Self::Type => "type error",
            Self::Borrow => "borrow error",
            Self::DataRace => "data race error",
            Self::Recursion => "recursion error",
            Self::Security => "security error",
            Self::Budget => "error",
            Self::Codegen => "codegen error",
            Self::Io => "io error",
        }
    }

    pub fn code(self) -> &'static str {
        match self {
            Self::Lex => "E0001",
            Self::Parse => "E0002",
            Self::Type => "E0101",
            Self::Borrow => "E0201",
            Self::DataRace => "E0202",
            Self::Recursion => "E0301",
            Self::Security => "E0401",
            Self::Budget => "E0501",
            Self::Codegen => "E0601",
            Self::Io => "E0701",
        }
    }
}

impl fmt::Display for DiagnosticKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

#[derive(Debug, Clone)]
pub struct Diagnostic {
    pub kind: DiagnosticKind,
    pub message: String,
    pub span: Option<Span>,
    pub notes: Vec<String>,
    pub help: Option<String>,
}

impl Diagnostic {
    pub fn new(kind: DiagnosticKind, message: impl Into<String>, span: Option<Span>) -> Self {
        Self {
            kind,
            message: message.into(),
            span,
            notes: Vec::new(),
            help: None,
        }
    }

    pub fn with_note(mut self, note: impl Into<String>) -> Self {
        self.notes.push(note.into());
        self
    }

    pub fn with_help(mut self, help: impl Into<String>) -> Self {
        self.help = Some(help.into());
        self
    }

    /// Render a rich compiler diagnostic with file path, line:col, source snippet, and carets.
    pub fn render(&self, filename: &str, source: &str) -> String {
        let mut out = String::new();
        out.push_str(&format!("{}: {}\n", self.kind.label(), self.message));

        if let Some(span) = self.span {
            if span.line > 0 {
                let gutter_w = span.line.to_string().len();
                out.push_str(&format!(
                    "{:>width$}--> {}:{}:{}\n",
                    "",
                    filename,
                    span.line,
                    span.col,
                    width = gutter_w
                ));

                if let Some(line_text) = source.lines().nth(span.line - 1) {
                    let clean_line = line_text.trim_end_matches('\r');
                    out.push_str(&format!("{:>width$} |\n", "", width = gutter_w));
                    out.push_str(&format!(
                        "{:>width$} | {}\n",
                        span.line,
                        clean_line,
                        width = gutter_w
                    ));

                    let col_offset = span.col.saturating_sub(1);
                    let caret_count = span
                        .len
                        .max(1)
                        .min(clean_line.len().saturating_sub(col_offset).max(1));
                    let mut padding = String::new();
                    for (idx, ch) in clean_line.chars().enumerate() {
                        if idx >= col_offset {
                            break;
                        }
                        if ch == '\t' {
                            padding.push('\t');
                        } else {
                            padding.push(' ');
                        }
                    }
                    let carets = "^".repeat(caret_count);
                    out.push_str(&format!(
                        "{:>width$} | {}{}\n",
                        "",
                        padding,
                        carets,
                        width = gutter_w
                    ));
                }
            }
        }

        for note in &self.notes {
            out.push_str(&format!("  = note: {}\n", note));
        }
        if let Some(help) = &self.help {
            out.push_str(&format!("  = help: {}\n", help));
        }

        out
    }

    pub fn to_json(&self, filename: &str) -> String {
        let span_json = match self.span {
            Some(s) => format!(
                "{{\"line\":{},\"col\":{},\"offset\":{},\"len\":{}}}",
                s.line, s.col, s.offset, s.len
            ),
            None => "null".to_string(),
        };
        let notes_json = self
            .notes
            .iter()
            .map(|n| format!("\"{}\"", json_escape(n)))
            .collect::<Vec<_>>()
            .join(",");
        let help_json = match &self.help {
            Some(h) => format!("\"{}\"", json_escape(h)),
            None => "null".to_string(),
        };
        format!(
            "{{\"code\":\"{}\",\"kind\":\"{}\",\"message\":\"{}\",\"file\":\"{}\",\"span\":{},\"notes\":[{}],\"help\":{}}}",
            self.kind.code(),
            json_escape(self.kind.label()),
            json_escape(&self.message),
            json_escape(filename),
            span_json,
            notes_json,
            help_json
        )
    }
}

pub fn json_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 8);
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

pub fn render_diagnostics(diags: &[Diagnostic], filename: &str, source: &str) -> String {
    diags
        .iter()
        .map(|d| d.render(filename, source))
        .collect::<Vec<_>>()
        .join("\n")
}
