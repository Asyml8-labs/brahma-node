// SPDX-License-Identifier: AGPL-3.0-only
//! A pull parser for the XML parts of an Office or 3MF file: elements with their namespaces resolved,
//! and text. It holds the open elements and nothing else, so a large part costs no more memory
//! than its bytes. A document type declaration is refused, which leaves no entities to expand.
//! Encodings: UTF-8, UTF-16, Latin-1 and ASCII.

use std::borrow::Cow;
use std::collections::HashMap;

use crate::{Error, Result};

/// Elements open at once (Word nests a table in a table some 10 elements deep).
const MAX_DEPTH: usize = 1024;
const XML_NS: &str = "http://www.w3.org/XML/1998/namespace";
const XMLNS_NS: &str = "http://www.w3.org/2000/xmlns/";
/// What a part that declares a DTD is refused with.
pub const REFUSED: &str = "the document has a part this node does not read (too large, or a DTD)";

/// A namespace, by its place in `KNOWN` or in the order the document declared it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Ns(u32);

pub const NONE: Ns = Ns(0);
pub const WORD: Ns = Ns(1);
pub const DRAWING: Ns = Ns(2);
pub const COMPAT: Ns = Ns(3);
pub const RELS: Ns = Ns(4);
pub const SHEET: Ns = Ns(5);
/// A 3MF file's model, its production extension, and a package's relationships.
pub const MODEL: Ns = Ns(6);
pub const PRODUCTION: Ns = Ns(7);
pub const PACKAGE: Ns = Ns(8);
const KNOWN: [&str; 9] = [
    "",
    "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "http://schemas.openxmlformats.org/drawingml/2006/main",
    "http://schemas.openxmlformats.org/markup-compatibility/2006",
    "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "http://schemas.microsoft.com/3dmanufacturing/core/2015/02",
    "http://schemas.microsoft.com/3dmanufacturing/production/2015/06",
    "http://schemas.openxmlformats.org/package/2006/relationships",
];

#[derive(Debug, Clone, PartialEq)]
pub struct Attr<'a> {
    pub ns: Ns,
    pub local: &'a str,
    pub value: Cow<'a, str>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Element<'a> {
    pub ns: Ns,
    pub local: &'a str,
    pub attrs: Vec<Attr<'a>>,
}

impl Element<'_> {
    pub fn is(&self, ns: Ns, local: &str) -> bool {
        self.ns == ns && self.local == local
    }

    pub fn attr(&self, ns: Ns, local: &str) -> Option<&str> {
        self.attrs
            .iter()
            .find(|a| a.ns == ns && a.local == local)
            .map(|a| a.value.as_ref())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Event<'a> {
    Start(Element<'a>),
    /// The innermost open element ends. An empty element (`<a/>`) gives a start and an end.
    End,
    Text(Cow<'a, str>),
}

struct Open<'a> {
    qname: &'a str,
    /// Prefixes this element binds.
    binds: Vec<&'a str>,
}

pub struct Xml<'a> {
    s: &'a str,
    pos: usize,
    open: Vec<Open<'a>>,
    rooted: bool,
    /// The last start tag was an empty element's: its end comes next.
    pending_end: bool,
    /// What each prefix is bound to, innermost last ("" is the default namespace).
    scope: HashMap<&'a str, Vec<Ns>>,
    ids: HashMap<String, Ns>,
}

fn bad<T>(what: &str) -> Result<T> {
    Err(Error::Unreadable(format!("its XML is damaged: {what}")))
}

/// A part's bytes as text, by its byte order mark, its first bytes or its XML declaration.
pub fn decode(raw: &[u8]) -> Result<Cow<'_, str>> {
    let utf16 = |body: &[u8], unit: fn([u8; 2]) -> u16| {
        let units = body.chunks_exact(2).map(|b| unit([b[0], b[1]]));
        match char::decode_utf16(units).collect::<std::result::Result<String, _>>() {
            Ok(s) if body.len() % 2 == 0 => Ok(Cow::Owned(s)),
            _ => bad("not valid UTF-16"),
        }
    };
    match raw {
        [0xFF, 0xFE, rest @ ..] => return utf16(rest, u16::from_le_bytes),
        [0xFE, 0xFF, rest @ ..] => return utf16(rest, u16::from_be_bytes),
        [b'<', 0, ..] => return utf16(raw, u16::from_le_bytes),
        [0, b'<', ..] => return utf16(raw, u16::from_be_bytes),
        _ => {}
    }
    if let Some(rest) = raw.strip_prefix(b"\xef\xbb\xbf") {
        return utf8(rest);
    }
    match declared(raw).as_deref() {
        None | Some("utf-8" | "utf8") => utf8(raw),
        Some("us-ascii" | "ascii") if raw.is_ascii() => utf8(raw),
        Some("iso-8859-1" | "latin-1" | "latin1") => {
            Ok(Cow::Owned(raw.iter().map(|&b| b as char).collect()))
        }
        _ => bad("an encoding this node does not read"),
    }
}

fn utf8(raw: &[u8]) -> Result<Cow<'_, str>> {
    match std::str::from_utf8(raw) {
        Ok(s) => Ok(Cow::Borrowed(s)),
        Err(_) => bad("not valid UTF-8"),
    }
}

/// The encoding an XML declaration names, in lower case.
fn declared(raw: &[u8]) -> Option<String> {
    let head = raw.strip_prefix(b"<?xml")?;
    let end = head.iter().take(256).position(|&b| b == b'>')?;
    let decl = std::str::from_utf8(&head[..end]).ok()?;
    let v = decl.split_once("encoding")?.1.trim_start();
    let v = v.strip_prefix('=')?.trim_start();
    let quote = v.chars().next().filter(|c| "\"'".contains(*c))?;
    Some(v[1..].split(quote).next()?.to_ascii_lowercase())
}

fn is_name_start(c: char) -> bool {
    c.is_ascii_alphabetic() || c == '_' || c == ':' || c as u32 >= 0xC0
}

fn is_name_char(c: char) -> bool {
    is_name_start(c) || c.is_ascii_digit() || matches!(c, '-' | '.' | '\u{B7}')
}

fn is_xml_char(c: char) -> bool {
    matches!(c, '\t' | '\n' | '\r' | ' '..='\u{FFFD}' | '\u{10000}'..)
}

fn is_space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r')
}

/// The character a reference (`&name;`, without its marks) stands for.
fn reference(body: &str) -> Result<char> {
    let n = if let Some(h) = body.strip_prefix("#x") {
        u32::from_str_radix(h, 16).ok()
    } else if let Some(d) = body.strip_prefix('#') {
        d.parse().ok()
    } else {
        return match body {
            "lt" => Ok('<'),
            "gt" => Ok('>'),
            "amp" => Ok('&'),
            "quot" => Ok('"'),
            "apos" => Ok('\''),
            _ => bad("an undefined entity"),
        };
    };
    match n.and_then(char::from_u32).filter(|&c| is_xml_char(c)) {
        Some(c) => Ok(c),
        None => bad("an invalid character reference"),
    }
}

/// Text with its references resolved and its line ends made `\n`; in an attribute every space
/// character is a space.
fn unescape(s: &str, attr: bool) -> Result<Cow<'_, str>> {
    let special = |c: char| c == '&' || c == '\r' || attr && matches!(c, '\t' | '\n');
    if !s.contains(special) {
        return Ok(Cow::Borrowed(s));
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find(special) {
        out.push_str(&rest[..i]);
        let at = &rest[i..];
        rest = &at[1..];
        if at.starts_with('&') {
            let Some(end) = rest.find(';') else {
                return bad("'&' without a reference");
            };
            out.push(reference(&rest[..end])?);
            rest = &rest[end + 1..];
        } else {
            if at.starts_with('\r') {
                rest = rest.strip_prefix('\n').unwrap_or(rest);
            }
            out.push(if attr { ' ' } else { '\n' });
        }
    }
    out.push_str(rest);
    Ok(Cow::Owned(out))
}

fn split(qname: &str) -> Result<(&str, &str)> {
    match qname.split_once(':') {
        None => Ok(("", qname)),
        Some((p, l)) if !p.is_empty() && l.starts_with(is_name_start) && !l.contains(':') => {
            Ok((p, l))
        }
        _ => bad("a bad qualified name"),
    }
}

/// Two of `names` are the same.
fn repeats<T: Ord>(mut names: Vec<T>) -> bool {
    names.sort_unstable();
    names.windows(2).any(|w| w[0] == w[1])
}

impl<'a> Xml<'a> {
    pub fn new(s: &'a str) -> Result<Xml<'a>> {
        if !s.chars().all(is_xml_char) {
            return bad("a character XML does not allow");
        }
        let mut x = Xml {
            s,
            pos: 0,
            open: Vec::new(),
            rooted: false,
            pending_end: false,
            scope: HashMap::new(),
            ids: (0..)
                .map(Ns)
                .zip(KNOWN)
                .map(|(i, u)| (u.into(), i))
                .collect(),
        };
        let xml = x.id(XML_NS);
        x.scope.insert("xml", vec![xml]);
        if s.starts_with("<?xml") && s[5..].starts_with(is_space) {
            x.pos = 5;
            x.until("?>")?;
        }
        Ok(x)
    }

    /// Elements open now, the one that just started included.
    pub fn depth(&self) -> usize {
        self.open.len()
    }

    fn id(&mut self, uri: &str) -> Ns {
        if let Some(&n) = self.ids.get(uri) {
            return n;
        }
        let n = Ns(self.ids.len() as u32);
        self.ids.insert(uri.to_string(), n);
        n
    }

    fn rest(&self) -> &'a str {
        &self.s[self.pos..]
    }

    fn eat(&mut self, lit: &str) -> bool {
        let hit = self.rest().starts_with(lit);
        if hit {
            self.pos += lit.len();
        }
        hit
    }

    fn space(&mut self) -> bool {
        let r = self.rest();
        let n = r.len() - r.trim_start_matches(is_space).len();
        self.pos += n;
        n > 0
    }

    fn until(&mut self, end: &str) -> Result<&'a str> {
        let r = self.rest();
        let Some(i) = r.find(end) else {
            return bad("it ends early");
        };
        self.pos += i + end.len();
        Ok(&r[..i])
    }

    fn name(&mut self) -> Result<&'a str> {
        let r = self.rest();
        if !r.starts_with(is_name_start) {
            return bad("a name is missing");
        }
        let end = r.find(|c| !is_name_char(c)).unwrap_or(r.len());
        self.pos += end;
        Ok(&r[..end])
    }

    /// The next event; None once the document has ended whole.
    pub fn next(&mut self) -> Result<Option<Event<'a>>> {
        if self.pending_end {
            self.pending_end = false;
            self.close();
            return Ok(Some(Event::End));
        }
        loop {
            if self.rest().is_empty() {
                return if self.rooted && self.open.is_empty() {
                    Ok(None)
                } else {
                    bad("it ends early")
                };
            }
            if self.eat("<!--") {
                self.until("--")?;
                if !self.eat(">") {
                    return bad("'--' in a comment");
                }
            } else if self.eat("<?") {
                if self.name()?.eq_ignore_ascii_case("xml") {
                    return bad("a misplaced XML declaration");
                }
                self.until("?>")?;
            } else if self.eat("<![CDATA[") {
                let t = self.until("]]>")?;
                if self.open.is_empty() {
                    return bad("text outside the document");
                }
                return Ok(Some(Event::Text(lines(t))));
            } else if self.eat("<!DOCTYPE") {
                return if self.rooted {
                    bad("a misplaced DTD")
                } else {
                    Err(Error::Unreadable(REFUSED.into()))
                };
            } else if self.eat("</") {
                let q = self.name()?;
                self.space();
                if !self.eat(">") || self.open.last().map(|o| o.qname) != Some(q) {
                    return bad("an end tag does not match");
                }
                self.close();
                return Ok(Some(Event::End));
            } else if self.eat("<") {
                return self.start().map(|e| Some(Event::Start(e)));
            } else {
                let r = self.rest();
                let t = &r[..r.find('<').unwrap_or(r.len())];
                self.pos += t.len();
                if self.open.is_empty() {
                    if t.trim_matches(is_space).is_empty() {
                        continue;
                    }
                    return bad("text outside the document");
                }
                if t.contains("]]>") {
                    return bad("']]>' in text");
                }
                return unescape(t, false).map(|t| Some(Event::Text(t)));
            }
        }
    }

    fn close(&mut self) {
        for p in self.open.pop().into_iter().flat_map(|o| o.binds) {
            self.scope.get_mut(p).and_then(Vec::pop);
        }
    }

    fn start(&mut self) -> Result<Element<'a>> {
        if self.open.is_empty() && self.rooted {
            return bad("more than one document element");
        }
        if self.open.len() >= MAX_DEPTH {
            return bad("elements nested too deeply");
        }
        self.rooted = true;
        let qname = self.name()?;
        let mut raw: Vec<(&'a str, Cow<'a, str>)> = Vec::new();
        loop {
            let spaced = self.space();
            if self.eat("/>") {
                self.pending_end = true;
                break;
            }
            if self.eat(">") {
                break;
            }
            if !spaced {
                return bad("a malformed start tag");
            }
            let name = self.name()?;
            self.space();
            if !self.eat("=") {
                return bad("an attribute without a value");
            }
            self.space();
            let quote = if self.eat("\"") {
                "\""
            } else if self.eat("'") {
                "'"
            } else {
                return bad("an attribute value without quotes");
            };
            let v = self.until(quote)?;
            if v.contains('<') {
                return bad("'<' in an attribute");
            }
            raw.push((name, unescape(v, true)?));
        }
        if raw.len() > 1 && repeats(raw.iter().map(|(n, _)| *n).collect()) {
            return bad("an attribute appears twice");
        }
        let mut binds = Vec::new();
        for (name, uri) in &raw {
            let prefix = match name.strip_prefix("xmlns") {
                Some("") => "",
                Some(p) if p.starts_with(':') => split(name)?.1,
                _ => continue,
            };
            let reserved =
                prefix == "xmlns" || uri == XMLNS_NS || (prefix == "xml") != (uri == XML_NS);
            if reserved || !prefix.is_empty() && uri.is_empty() {
                return bad("a bad namespace declaration");
            }
            let id = self.id(uri);
            self.scope.entry(prefix).or_default().push(id);
            binds.push(prefix);
        }
        self.open.push(Open { qname, binds });
        let (prefix, local) = split(qname)?;
        let ns = self.resolve(prefix)?;
        let mut attrs = Vec::new();
        for (name, value) in raw {
            if name == "xmlns" || name.starts_with("xmlns:") {
                continue;
            }
            let (prefix, local) = split(name)?;
            let ns = if prefix.is_empty() {
                NONE
            } else {
                self.resolve(prefix)?
            };
            attrs.push(Attr { ns, local, value });
        }
        if attrs.len() > 1 && repeats(attrs.iter().map(|a| (a.ns, a.local)).collect()) {
            return bad("an attribute appears twice");
        }
        Ok(Element { ns, local, attrs })
    }

    fn resolve(&self, prefix: &str) -> Result<Ns> {
        match self.scope.get(prefix).and_then(|b| b.last()) {
            Some(&ns) => Ok(ns),
            None if prefix.is_empty() => Ok(NONE),
            None => bad("an undeclared namespace prefix"),
        }
    }
}

fn lines(s: &str) -> Cow<'_, str> {
    if s.contains('\r') {
        Cow::Owned(s.replace("\r\n", "\n").replace('\r', "\n"))
    } else {
        Cow::Borrowed(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The events of a document, written out: `<ns:name a=v>`, text, `/`.
    fn events(raw: &[u8]) -> Result<String> {
        let text = decode(raw)?;
        let mut x = Xml::new(&text)?;
        let mut out = String::new();
        while let Some(e) = x.next()? {
            match e {
                Event::Start(e) => {
                    out += &format!("<{}:{}", e.ns.0, e.local);
                    for a in e.attrs {
                        out += &format!(" {}:{}={}", a.ns.0, a.local, a.value);
                    }
                    out += ">";
                }
                Event::End => out += "/",
                Event::Text(t) => out += &t,
            }
        }
        Ok(out)
    }

    #[test]
    fn names_namespaces_and_text() {
        let w = KNOWN[1];
        let doc = format!(
            "<?xml version=\"1.0\"?>\r\n<!-- c --><w:a xmlns:w='{w}' xmlns='u' w:x='1&#10;\t&lt;' y=\"é\">\
             t&amp;\r\n<b xmlns=''/><![CDATA[<&\r]]><?pi x?><w:c>&#x41;</w:c ></w:a>\n"
        );
        let want = "<1:a 1:x=1\n < 0:y=é>t&\n<0:b>/<&\n<1:c>A//";
        assert_eq!(events(doc.as_bytes()).unwrap(), want);
        let units: Vec<u8> = doc.encode_utf16().flat_map(u16::to_be_bytes).collect();
        assert_eq!(events(&units).unwrap(), want);
        assert_eq!(events(&[&[0xFE, 0xFF][..], &units].concat()).unwrap(), want);
        let latin = b"<?xml version='1.0' encoding='ISO-8859-1'?><a>caf\xe9</a>";
        assert_eq!(events(latin).unwrap(), "<0:a>café/");
    }

    #[test]
    fn damaged_documents_are_refused() {
        for doc in [
            "",
            "text",
            "<a>",
            "<a></b>",
            "<a/><b/>",
            "<a/>x",
            "<a>&nope;</a>",
            "<a>&#0;</a>",
            "<a>&",
            "<a>]]></a>",
            "<a b='1' b='2'/>",
            "<a xmlns:p='u' xmlns:q='u' p:b='1' q:b='2'/>",
            "<a b='<'/>",
            "<a b=1/>",
            "<a b='1'c='2'/>",
            "<p:a/>",
            "<a xmlns:p=''/>",
            "<a xmlns:='u'/>",
            "<a><!-- -- --></a>",
            "<a><!--",
            "<a>\u{1}</a>",
            "<a:b:c xmlns:a='u'/>",
            "<a/><!DOCTYPE a>",
            "<?xml version='1.0' encoding='cp037'?><a/>",
        ] {
            assert!(events(doc.as_bytes()).is_err(), "{doc}");
        }
        assert!(events(b"<a>\xff</a>").is_err());
        let dtd = "<?xml version='1.0'?><!DOCTYPE d [<!ENTITY a 'b'>]><d>&a;</d>";
        assert_eq!(
            events(dtd.as_bytes()),
            Err(Error::Unreadable(REFUSED.into()))
        );
        let deep = "<a>".repeat(1_000_000);
        assert!(events(deep.as_bytes()).is_err());
    }
}
