// SPDX-License-Identifier: AGPL-3.0-only
//! Text and source files, and the small rules every kind of file's text goes through: what
//! counts as blank, how long text is cut and what the cut says, how numbers are written.

use std::borrow::Cow;

/// Source files by extension.
const CODE: &[(&str, &str)] = &[
    ("py", "python"),
    ("pyi", "python"),
    ("js", "javascript"),
    ("mjs", "javascript"),
    ("cjs", "javascript"),
    ("jsx", "javascript"),
    ("ts", "typescript"),
    ("tsx", "typescript"),
    ("go", "go"),
    ("rs", "rust"),
    ("c", "c"),
    ("h", "c"),
    ("cc", "cpp"),
    ("cpp", "cpp"),
    ("cxx", "cpp"),
    ("hpp", "cpp"),
    ("hh", "cpp"),
    ("java", "java"),
    ("kt", "kotlin"),
    ("kts", "kotlin"),
    ("swift", "swift"),
    ("m", "objective-c"),
    ("mm", "objective-c"),
    ("rb", "ruby"),
    ("php", "php"),
    ("cs", "csharp"),
    ("fs", "fsharp"),
    ("scala", "scala"),
    ("sh", "shell"),
    ("bash", "shell"),
    ("zsh", "shell"),
    ("fish", "shell"),
    ("ps1", "powershell"),
    ("sql", "sql"),
    ("r", "r"),
    ("jl", "julia"),
    ("lua", "lua"),
    ("pl", "perl"),
    ("hs", "haskell"),
    ("ex", "elixir"),
    ("exs", "elixir"),
    ("erl", "erlang"),
    ("clj", "clojure"),
    ("dart", "dart"),
    ("zig", "zig"),
    ("nim", "nim"),
    ("vue", "vue"),
    ("svelte", "svelte"),
    ("html", "html"),
    ("htm", "html"),
    ("css", "css"),
    ("scss", "scss"),
    ("less", "less"),
    ("xml", "xml"),
    ("yaml", "yaml"),
    ("yml", "yaml"),
    ("toml", "toml"),
    ("ini", "ini"),
    ("cfg", "ini"),
    ("proto", "protobuf"),
    ("tf", "terraform"),
    ("dockerfile", "dockerfile"),
    ("makefile", "makefile"),
    ("cmake", "cmake"),
    ("gradle", "gradle"),
    ("ipynb", "json"),
];
/// Text files by extension.
const TEXT: &[(&str, &str)] = &[
    ("txt", "plain"),
    ("text", "plain"),
    ("log", "plain"),
    ("md", "markdown"),
    ("markdown", "markdown"),
    ("rst", "restructuredtext"),
    ("csv", "csv"),
    ("tsv", "tsv"),
    ("json", "json"),
    ("jsonl", "jsonl"),
    ("ndjson", "jsonl"),
    ("srt", "subtitles"),
    ("vtt", "subtitles"),
    ("tex", "latex"),
];
/// Languages a MIME type names, the first match first.
const MIME: &[(&str, &str)] = &[
    ("python", "python"),
    ("javascript", "javascript"),
    ("typescript", "typescript"),
    ("x-sh", "shell"),
    ("x-c", "c"),
    ("java", "java"),
];

fn lookup(table: &[(&'static str, &'static str)], key: &str) -> Option<&'static str> {
    table.iter().find(|(k, _)| *k == key).map(|&(_, v)| v)
}

/// A file name's extension in lower case ("dockerfile" and "makefile" are their own).
pub fn extension(name: &str) -> String {
    let base = name.rsplit('/').next().unwrap_or("").to_lowercase();
    if base == "dockerfile" || base == "makefile" {
        return base;
    }
    base.rsplit_once('.')
        .map(|(_, e)| e.to_string())
        .unwrap_or_default()
}

/// What a text file is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Source code, and its language.
    Code(&'static str),
    /// Anything else, and its format ("plain" when the name says nothing).
    Text(&'static str),
}

/// By the name's extension; the MIME type counts only when that says nothing.
pub fn kind(name: &str, mime: Option<&str>) -> Kind {
    let ext = extension(name);
    if let Some(lang) = lookup(CODE, &ext) {
        return Kind::Code(lang);
    }
    if let Some(format) = lookup(TEXT, &ext) {
        return Kind::Text(format);
    }
    let mime = mime.unwrap_or("").to_lowercase();
    match MIME.iter().find(|(k, _)| mime.contains(k)) {
        Some(&(_, lang)) => Kind::Code(lang),
        None => Kind::Text("plain"),
    }
}

/// The text and the encoding it was read as: UTF-8 (with or without a byte order mark), UTF-16
/// by its mark, else Latin-1.
pub fn decode(data: &[u8]) -> (String, &'static str) {
    let utf16 = |unit: fn([u8; 2]) -> u16| {
        let units = data[2..].chunks_exact(2);
        let odd = !units.remainder().is_empty();
        let mut out = String::with_capacity(data.len() / 2);
        let mut cut = false; // the text ends inside a surrogate pair
        for c in char::decode_utf16(units.map(|b| unit([b[0], b[1]]))) {
            cut = matches!(&c, Err(e) if e.unpaired_surrogate() < 0xDC00);
            out.push(c.unwrap_or(char::REPLACEMENT_CHARACTER));
        }
        if odd && !cut {
            out.push(char::REPLACEMENT_CHARACTER);
        }
        (out, "utf-16")
    };
    if data.starts_with(b"\xff\xfe") {
        return utf16(u16::from_le_bytes);
    }
    if data.starts_with(b"\xfe\xff") {
        return utf16(u16::from_be_bytes);
    }
    match std::str::from_utf8(data.strip_prefix(b"\xef\xbb\xbf").unwrap_or(data)) {
        Ok(s) => (s.to_string(), "utf-8"),
        Err(_) => (data.iter().map(|&b| b as char).collect(), "latin-1"),
    }
}

/// Python's str.isspace for one character.
fn is_space(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\x1c'..='\x1f')
}

pub fn is_blank(s: &str) -> bool {
    s.chars().all(is_space)
}

/// Python's str.strip.
pub fn strip(s: &str) -> &str {
    s.trim_matches(is_space)
}

/// The first `chars` characters.
pub fn clip(s: &str, chars: usize) -> &str {
    if s.len() <= chars {
        return s;
    }
    match s.char_indices().nth(chars) {
        Some((i, _)) => &s[..i],
        None => s,
    }
}

/// `n` with a comma between thousands.
pub fn commas(n: usize) -> String {
    let d = n.to_string();
    let mut out = String::with_capacity(d.len() + d.len() / 3);
    for (i, c) in d.char_indices() {
        if i > 0 && (d.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// Text of at most `limit` characters, with a last line that says so when it was cut.
pub fn cap<'a>(text: &'a str, limit: usize, what: &str) -> (Cow<'a, str>, bool) {
    let kept = clip(text, limit);
    if kept.len() == text.len() {
        return (Cow::Borrowed(text), false);
    }
    let note = format!(
        "\n[… truncated: showing the first {} of {} characters of this {what}]",
        commas(limit),
        commas(text.chars().count())
    );
    (Cow::Owned(kept.to_string() + &note), true)
}

/// A file's base name, without control characters or markup, at most 120 characters.
pub fn clean_name(name: &str) -> String {
    let base = name.rsplit(['/', '\\']).next().unwrap_or("");
    let base = if base.is_empty() { "file" } else { base };
    base.chars()
        .take(120)
        .map(|c| match c {
            '\0'..='\x1f' | '\x7f' | '"' | '<' | '>' | '&' => '_',
            c => c,
        })
        .collect()
}

/// Bytes in MB, to a tenth.
pub fn mb(n: usize) -> String {
    format!("{:.1} MB", n as f64 / f64::from(1 << 20))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_names_and_cuts() {
        assert_eq!(
            [0, 999, 1000, 60_000, 1_234_567].map(commas),
            ["0", "999", "1,000", "60,000", "1,234,567"]
        );
        assert_eq!(cap("héllo", 5, "file"), (Cow::Borrowed("héllo"), false));
        assert_eq!(
            cap("héllo!", 5, "file").0,
            "héllo\n[… truncated: showing the first 5 of 6 characters of this file]"
        );
        assert_eq!(clean_name("C:\\a\\b<c>\".txt"), "b_c__.txt");
        assert_eq!(clean_name("dir/"), "file");
        assert_eq!(clean_name(&"x".repeat(200)).len(), 120);
        assert_eq!(mb(26_214_401), "25.0 MB");
    }

    #[test]
    fn a_mime_type_counts_only_for_an_unknown_extension() {
        assert_eq!(kind("a.txt", Some("text/x-python")), Kind::Text("plain"));
        assert_eq!(kind("blob", Some("text/x-Python")), Kind::Code("python"));
        assert_eq!(kind("a.rs", Some("text/x-python")), Kind::Code("rust"));
        assert_eq!(kind("x/Dockerfile", None), Kind::Code("dockerfile"));
        assert_eq!(kind("blob", None), Kind::Text("plain"));
    }
}
