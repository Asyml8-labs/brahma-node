// SPDX-License-Identifier: AGPL-3.0-only
//! A strict XML 1.0 + Namespaces reader and the canonical forms XML signatures digest
//! (Canonical XML 1.0 and Exclusive Canonical XML 1.0, without comments).
//!
//! Made for SAML: UTF-8 only, no DOCTYPE (so no DTD, no entities beyond the five predefined and
//! character references), processing instructions dropped (as lxml's remove_pis), at most
//! MAX_DEPTH deep and MAX_NODES nodes. Line ends and attribute values are normalized as XML 1.0
//! says, so a canonical form computed here matches one computed by libxml2.

use std::collections::BTreeMap;
use std::fmt;

pub const XML_NS: &str = "http://www.w3.org/XML/1998/namespace";
const MAX_DEPTH: usize = 128;
const MAX_NODES: usize = 100_000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XmlError(pub String);

impl fmt::Display for XmlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

fn err<T>(msg: impl Into<String>) -> Result<T, XmlError> {
    Err(XmlError(msg.into()))
}

#[derive(Debug, Clone, PartialEq)]
pub struct Attr {
    pub prefix: Option<String>,
    pub local: String,
    pub ns: Option<String>,
    pub value: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Elem {
    pub prefix: Option<String>,
    pub local: String,
    pub ns: Option<String>,
    pub attrs: Vec<Attr>,
    /// xmlns declarations made on this element: (prefix, uri); ("", "") undeclares the default.
    pub decls: Vec<(String, String)>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Kind {
    Element(Elem),
    Text(String),
    Comment(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Node {
    pub kind: Kind,
    pub parent: Option<usize>,
    pub children: Vec<usize>,
}

/// A parsed document: an arena of nodes; `root` is the document element.
#[derive(Debug, Clone)]
pub struct Doc {
    pub nodes: Vec<Node>,
    pub root: usize,
}

/// A borrowed element, for reading.
#[derive(Clone, Copy)]
pub struct El<'a> {
    pub doc: &'a Doc,
    pub id: usize,
}

impl<'a> El<'a> {
    pub fn elem(&self) -> &'a Elem {
        match &self.doc.nodes[self.id].kind {
            Kind::Element(e) => e,
            _ => unreachable!("El always names an element"),
        }
    }

    pub fn is(&self, ns: &str, local: &str) -> bool {
        let e = self.elem();
        e.local == local && e.ns.as_deref() == Some(ns)
    }

    /// An attribute with no namespace.
    pub fn attr(&self, name: &str) -> Option<&'a str> {
        self.elem()
            .attrs
            .iter()
            .find(|a| a.ns.is_none() && a.local == name)
            .map(|a| a.value.as_str())
    }

    pub fn parent(&self) -> Option<El<'a>> {
        let p = self.doc.nodes[self.id].parent?;
        Some(El {
            doc: self.doc,
            id: p,
        })
    }

    /// Child elements.
    pub fn children(&self) -> impl Iterator<Item = El<'a>> + 'a {
        let doc = self.doc;
        doc.nodes[self.id]
            .children
            .iter()
            .filter(move |&&c| matches!(doc.nodes[c].kind, Kind::Element(_)))
            .map(move |&c| El { doc, id: c })
    }

    pub fn find(&self, ns: &str, local: &str) -> Option<El<'a>> {
        self.children().find(|c| c.is(ns, local))
    }

    pub fn find_all(&self, ns: &'a str, local: &'a str) -> impl Iterator<Item = El<'a>> + 'a {
        self.children().filter(move |c| c.is(ns, local))
    }

    /// This element and every element below it, in document order.
    pub fn descendants(&self) -> Vec<El<'a>> {
        let mut out = Vec::new();
        let mut stack = vec![self.id];
        while let Some(n) = stack.pop() {
            if matches!(self.doc.nodes[n].kind, Kind::Element(_)) {
                out.push(El {
                    doc: self.doc,
                    id: n,
                });
                stack.extend(self.doc.nodes[n].children.iter().rev());
            }
        }
        out
    }

    /// All text below, joined (lxml's "".join(el.itertext())).
    pub fn text(&self) -> String {
        let mut s = String::new();
        let mut stack = vec![self.id];
        while let Some(n) = stack.pop() {
            match &self.doc.nodes[n].kind {
                Kind::Text(t) => s.push_str(t),
                Kind::Element(_) => stack.extend(self.doc.nodes[n].children.iter().rev()),
                Kind::Comment(_) => {}
            }
        }
        s
    }
}

impl Doc {
    pub fn root(&self) -> El<'_> {
        El {
            doc: self,
            id: self.root,
        }
    }

    pub fn el(&self, id: usize) -> El<'_> {
        El { doc: self, id }
    }

    /// The namespaces in scope at `id`: prefix ("" for the default) -> uri, nearest first wins.
    pub fn in_scope(&self, id: usize) -> BTreeMap<String, String> {
        let mut out = BTreeMap::new();
        let mut cur = Some(id);
        while let Some(n) = cur {
            if let Kind::Element(e) = &self.nodes[n].kind {
                for (p, u) in &e.decls {
                    out.entry(p.clone()).or_insert_with(|| u.clone());
                }
            }
            cur = self.nodes[n].parent;
        }
        out
    }
}

// -- reading ---------------------------------------------------------------------------------

struct Reader<'a> {
    s: &'a str,
    pos: usize,
}

fn is_name_start(c: char) -> bool {
    c.is_ascii_alphabetic() || c == '_' || c == ':' || (c as u32) >= 0xC0
}

fn is_name_char(c: char) -> bool {
    is_name_start(c) || c.is_ascii_digit() || c == '-' || c == '.' || c == '\u{B7}'
}

fn is_xml_char(c: char) -> bool {
    matches!(c as u32, 0x9 | 0xA | 0xD | 0x20..=0xD7FF | 0xE000..=0xFFFD | 0x10000..=0x10FFFF)
}

impl<'a> Reader<'a> {
    fn rest(&self) -> &'a str {
        &self.s[self.pos..]
    }

    fn eat(&mut self, lit: &str) -> bool {
        if self.rest().starts_with(lit) {
            self.pos += lit.len();
            true
        } else {
            false
        }
    }

    fn ws(&mut self) -> bool {
        let n = self.rest().len() - self.rest().trim_start_matches([' ', '\t', '\n']).len();
        self.pos += n;
        n > 0
    }

    fn until(&mut self, end: &str, what: &str) -> Result<&'a str, XmlError> {
        match self.rest().find(end) {
            Some(i) => {
                let s = &self.rest()[..i];
                self.pos += i + end.len();
                Ok(s)
            }
            None => err(format!("unterminated {what}")),
        }
    }

    fn name(&mut self) -> Result<&'a str, XmlError> {
        let r = self.rest();
        let mut chars = r.char_indices();
        match chars.next() {
            Some((_, c)) if is_name_start(c) => {}
            _ => return err("expected a name"),
        }
        let end = chars
            .find(|&(_, c)| !is_name_char(c))
            .map(|(i, _)| i)
            .unwrap_or(r.len());
        self.pos += end;
        Ok(&r[..end])
    }

    /// Character data up to `stop`, with references resolved. `attr` normalizes whitespace.
    fn chars(&mut self, stop: char, attr: bool) -> Result<String, XmlError> {
        let mut out = String::new();
        loop {
            let r = self.rest();
            let Some(i) = r.find(|c| {
                c == stop || c == '&' || c == '<' || (attr && c == '\t' || attr && c == '\n')
            }) else {
                if attr {
                    return err("unterminated attribute value");
                }
                out.push_str(r);
                self.pos += r.len();
                return Ok(out);
            };
            out.push_str(&r[..i]);
            self.pos += i;
            let c = self.rest().chars().next().unwrap();
            if c == stop {
                return Ok(out);
            }
            match c {
                '<' if attr => return err("'<' in an attribute value"),
                '<' => return Ok(out),
                '\t' | '\n' => {
                    out.push(' ');
                    self.pos += 1;
                }
                _ => {
                    self.pos += 1;
                    let body = self.until(";", "reference")?;
                    out.push(reference(body)?);
                }
            }
        }
    }
}

fn reference(body: &str) -> Result<char, XmlError> {
    let n = if let Some(h) = body.strip_prefix("#x") {
        u32::from_str_radix(h, 16).ok()
    } else if let Some(d) = body.strip_prefix('#') {
        d.parse::<u32>().ok()
    } else {
        return match body {
            "lt" => Ok('<'),
            "gt" => Ok('>'),
            "amp" => Ok('&'),
            "quot" => Ok('"'),
            "apos" => Ok('\''),
            _ => err("uses XML entities, which are refused"),
        };
    };
    match n.and_then(char::from_u32) {
        Some(c) if is_xml_char(c) => Ok(c),
        _ => err(format!("bad character reference &{body};")),
    }
}

fn split_qname(q: &str) -> Result<(Option<String>, String), XmlError> {
    match q.split_once(':') {
        None => Ok((None, q.to_string())),
        Some((p, l)) if !p.is_empty() && !l.is_empty() && !l.contains(':') => {
            Ok((Some(p.to_string()), l.to_string()))
        }
        _ => err(format!("bad qualified name {q:?}")),
    }
}

struct Pending {
    node: usize,
    qname: String,
    scope: BTreeMap<String, String>,
}

/// Parse a document.
pub fn parse(raw: &[u8]) -> Result<Doc, XmlError> {
    let raw = raw.strip_prefix(b"\xef\xbb\xbf").unwrap_or(raw);
    let text = std::str::from_utf8(raw).map_err(|_| XmlError("not UTF-8".into()))?;
    if let Some(c) = text.chars().find(|&c| !is_xml_char(c)) {
        return err(format!(
            "character U+{:04X} is not allowed in XML",
            c as u32
        ));
    }
    let text = text.replace("\r\n", "\n").replace('\r', "\n");
    let mut r = Reader { s: &text, pos: 0 };
    if r.rest().starts_with("<?xml") && r.rest()[5..].starts_with([' ', '\t', '\n', '?']) {
        let decl = r.until("?>", "XML declaration")?;
        if let Some(i) = decl.find("encoding") {
            let v = decl[i + 8..]
                .trim_start()
                .trim_start_matches('=')
                .trim_start();
            let v = v.trim_start_matches(['"', '\'']);
            let enc: String = v
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
                .collect();
            if !enc.eq_ignore_ascii_case("utf-8") {
                return err(format!("encoding {enc} is not accepted (UTF-8 only)"));
            }
        }
    }
    let mut doc = Doc {
        nodes: Vec::new(),
        root: usize::MAX,
    };
    let mut stack: Vec<Pending> = Vec::new();
    let mut base_scope = BTreeMap::new();
    base_scope.insert("xml".to_string(), XML_NS.to_string());
    loop {
        if r.rest().is_empty() {
            break;
        }
        if r.eat("<!--") {
            let c = r.until("-->", "comment")?;
            if c.contains("--") || c.ends_with('-') {
                return err("'--' inside a comment");
            }
            if let Some(top) = stack.last() {
                add(&mut doc, Kind::Comment(c.to_string()), Some(top.node))?;
            }
        } else if r.eat("<?") {
            let target = r.name()?;
            if target.eq_ignore_ascii_case("xml") {
                return err("misplaced XML declaration");
            }
            r.until("?>", "processing instruction")?;
        } else if r.rest().starts_with("<!DOCTYPE") || r.rest().starts_with("<!doctype") {
            return err("carries a DOCTYPE, which is refused");
        } else if r.eat("<![CDATA[") {
            let Some(top) = stack.last() else {
                return err("text outside the document element");
            };
            let c = r.until("]]>", "CDATA section")?.to_string();
            push_text(&mut doc, top.node, &c)?;
        } else if r.eat("</") {
            let q = r.name()?;
            r.ws();
            if !r.eat(">") {
                return err("malformed end tag");
            }
            match stack.pop() {
                Some(p) if p.qname == q => {}
                _ => return err(format!("end tag </{q}> does not match")),
            }
        } else if r.rest().starts_with('<') {
            r.pos += 1;
            if stack.is_empty() && doc.root != usize::MAX {
                return err("more than one document element");
            }
            if stack.len() >= MAX_DEPTH {
                return err("nested too deeply");
            }
            let qname = r.name()?.to_string();
            let mut raw_attrs: Vec<(String, String)> = Vec::new();
            let empty;
            loop {
                let had_ws = r.ws();
                if r.eat("/>") {
                    empty = true;
                    break;
                }
                if r.eat(">") {
                    empty = false;
                    break;
                }
                if !had_ws {
                    return err("attributes must be separated by whitespace");
                }
                let n = r.name()?.to_string();
                r.ws();
                if !r.eat("=") {
                    return err(format!("attribute {n} has no value"));
                }
                r.ws();
                let q = match r.rest().chars().next() {
                    Some(c @ ('"' | '\'')) => c,
                    _ => return err("attribute values must be quoted"),
                };
                r.pos += 1;
                let v = r.chars(q, true)?;
                r.pos += 1;
                if raw_attrs.iter().any(|(k, _)| *k == n) {
                    return err(format!("attribute {n} appears twice"));
                }
                raw_attrs.push((n, v));
            }
            let parent_scope = stack.last().map(|p| &p.scope).unwrap_or(&base_scope);
            let mut scope = parent_scope.clone();
            let mut decls = Vec::new();
            let mut attrs_raw = Vec::new();
            for (k, v) in raw_attrs {
                if k == "xmlns" {
                    decls.push((String::new(), v.clone()));
                    if v.is_empty() {
                        scope.remove("");
                    } else {
                        scope.insert(String::new(), v);
                    }
                } else if let Some(p) = k.strip_prefix("xmlns:") {
                    if v.is_empty()
                        || p == "xmlns"
                        || (p == "xml") != (v == XML_NS)
                        || v == "http://www.w3.org/2000/xmlns/"
                    {
                        return err(format!("bad namespace declaration xmlns:{p}"));
                    }
                    if p != "xml" {
                        decls.push((p.to_string(), v.clone()));
                    }
                    scope.insert(p.to_string(), v);
                } else {
                    attrs_raw.push((k, v));
                }
            }
            let (prefix, local) = split_qname(&qname)?;
            let ns = match &prefix {
                Some(p) => Some(
                    scope
                        .get(p)
                        .cloned()
                        .ok_or_else(|| XmlError(format!("prefix {p} is not declared")))?,
                ),
                None => scope.get("").cloned(),
            };
            let mut attrs = Vec::new();
            for (k, v) in attrs_raw {
                let (p, l) = split_qname(&k)?;
                let ans = match &p {
                    Some(p) => Some(
                        scope
                            .get(p)
                            .cloned()
                            .ok_or_else(|| XmlError(format!("prefix {p} is not declared")))?,
                    ),
                    None => None,
                };
                if attrs.iter().any(|a: &Attr| a.local == l && a.ns == ans) {
                    return err(format!("attribute {k} appears twice"));
                }
                attrs.push(Attr {
                    prefix: p,
                    local: l,
                    ns: ans,
                    value: v,
                });
            }
            let parent = stack.last().map(|p| p.node);
            let id = add(
                &mut doc,
                Kind::Element(Elem {
                    prefix,
                    local,
                    ns,
                    attrs,
                    decls,
                }),
                parent,
            )?;
            if parent.is_none() {
                doc.root = id;
            }
            if !empty {
                stack.push(Pending {
                    node: id,
                    qname,
                    scope,
                });
            }
        } else {
            let t = r.chars('<', false)?;
            if t.contains("]]>") {
                return err("']]>' in text");
            }
            match stack.last() {
                Some(top) => push_text(&mut doc, top.node, &t)?,
                None if t.trim_matches([' ', '\t', '\n']).is_empty() => {}
                None => return err("text outside the document element"),
            }
        }
    }
    if !stack.is_empty() {
        return err("the document ends inside an element");
    }
    if doc.root == usize::MAX {
        return err("no document element");
    }
    Ok(doc)
}

fn add(doc: &mut Doc, kind: Kind, parent: Option<usize>) -> Result<usize, XmlError> {
    if doc.nodes.len() >= MAX_NODES {
        return err("too many nodes");
    }
    let id = doc.nodes.len();
    doc.nodes.push(Node {
        kind,
        parent,
        children: Vec::new(),
    });
    if let Some(p) = parent {
        doc.nodes[p].children.push(id);
    }
    Ok(id)
}

fn push_text(doc: &mut Doc, parent: usize, t: &str) -> Result<(), XmlError> {
    if t.is_empty() {
        return Ok(());
    }
    if let Some(&last) = doc.nodes[parent].children.last() {
        if let Kind::Text(s) = &mut doc.nodes[last].kind {
            s.push_str(t);
            return Ok(());
        }
    }
    add(doc, Kind::Text(t.to_string()), Some(parent)).map(|_| ())
}

// -- canonical XML -----------------------------------------------------------------------------

/// Which canonical form.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum C14n {
    /// Canonical XML 1.0.
    Inclusive,
    /// Exclusive Canonical XML 1.0 with its InclusiveNamespaces PrefixList ("#default" for the
    /// default namespace).
    Exclusive(Vec<String>),
}

fn esc_text(s: &str, out: &mut String) {
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '\r' => out.push_str("&#xD;"),
            c => out.push(c),
        }
    }
}

fn esc_attr(s: &str, out: &mut String) {
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '"' => out.push_str("&quot;"),
            '\t' => out.push_str("&#x9;"),
            '\n' => out.push_str("&#xA;"),
            '\r' => out.push_str("&#xD;"),
            c => out.push(c),
        }
    }
}

fn qname(prefix: &Option<String>, local: &str) -> String {
    match prefix {
        Some(p) => format!("{p}:{local}"),
        None => local.to_string(),
    }
}

/// The canonical form of the subtree at `apex`, leaving out the subtree at `skip` (the
/// enveloped-signature transform) and comments.
pub fn canonicalize(doc: &Doc, apex: usize, skip: Option<usize>, mode: &C14n) -> Vec<u8> {
    let mut out = String::new();
    // xml:* attributes the apex inherits (Canonical XML 1.0, document subsets)
    let mut inherited: Vec<Attr> = Vec::new();
    if *mode == C14n::Inclusive {
        let mut cur = doc.nodes[apex].parent;
        while let Some(n) = cur {
            if let Kind::Element(e) = &doc.nodes[n].kind {
                for a in &e.attrs {
                    if a.ns.as_deref() == Some(XML_NS)
                        && !inherited.iter().any(|x| x.local == a.local)
                    {
                        inherited.push(a.clone());
                    }
                }
            }
            cur = doc.nodes[n].parent;
        }
    }
    let rendered = BTreeMap::new();
    write(doc, apex, skip, mode, &rendered, &inherited, &mut out);
    out.into_bytes()
}

fn write(
    doc: &Doc,
    id: usize,
    skip: Option<usize>,
    mode: &C14n,
    rendered: &BTreeMap<String, String>,
    inherited: &[Attr],
    out: &mut String,
) {
    if Some(id) == skip {
        return;
    }
    let e = match &doc.nodes[id].kind {
        Kind::Text(t) => return esc_text(t, out),
        Kind::Comment(_) => return,
        Kind::Element(e) => e,
    };
    let scope = doc.in_scope(id);
    // which namespace nodes to consider
    let wanted: Vec<String> = match mode {
        C14n::Inclusive => scope
            .keys()
            .filter(|p| *p != "xml")
            .cloned()
            .chain([String::new()])
            .collect(),
        C14n::Exclusive(list) => {
            let mut w: Vec<String> = vec![e.prefix.clone().unwrap_or_default()];
            for a in &e.attrs {
                if let Some(p) = &a.prefix {
                    w.push(p.clone());
                }
            }
            for p in list {
                w.push(if p == "#default" {
                    String::new()
                } else {
                    p.clone()
                });
            }
            w.retain(|p| p != "xml");
            w
        }
    };
    let mut mine = rendered.clone();
    let mut ns_out: BTreeMap<String, String> = BTreeMap::new();
    for p in wanted {
        let uri = scope.get(&p).cloned().unwrap_or_default();
        let before = rendered.get(&p).cloned().unwrap_or_default();
        if uri != before {
            ns_out.insert(p.clone(), uri.clone());
            mine.insert(p, uri);
        }
    }
    let name = qname(&e.prefix, &e.local);
    out.push('<');
    out.push_str(&name);
    for (p, u) in &ns_out {
        out.push_str(if p.is_empty() { " xmlns" } else { " xmlns:" });
        out.push_str(p);
        out.push_str("=\"");
        esc_attr(u, out);
        out.push('"');
    }
    let mut attrs: Vec<&Attr> = e.attrs.iter().collect();
    for a in inherited {
        if !attrs.iter().any(|x| x.ns == a.ns && x.local == a.local) {
            attrs.push(a);
        }
    }
    attrs.sort_by(|a, b| {
        (a.ns.as_deref().unwrap_or(""), a.local.as_str())
            .cmp(&(b.ns.as_deref().unwrap_or(""), b.local.as_str()))
    });
    for a in attrs {
        out.push(' ');
        out.push_str(&qname(&a.prefix, &a.local));
        out.push_str("=\"");
        esc_attr(&a.value, out);
        out.push('"');
    }
    out.push('>');
    for &c in &doc.nodes[id].children {
        write(doc, c, skip, mode, &mine, &[], out);
    }
    out.push_str("</");
    out.push_str(&name);
    out.push('>');
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c14n(xml: &str, mode: C14n) -> String {
        let d = parse(xml.as_bytes()).unwrap();
        String::from_utf8(canonicalize(&d, d.root, None, &mode)).unwrap()
    }

    #[test]
    fn reads_and_writes_the_canonical_form() {
        // the W3C Canonical XML 1.0 spec, 3.2 / 3.3 (whitespace, start and end tags)
        let x = "<?xml version=\"1.0\"?>\r\n<doc>\r\n   <e1   />\r\n   <e2   ></e2>\r\n   \
                 <e3   name = \"elem3\"   id=\"elem3\"   />\r\n   <e5 a:attr=\"out\" b:attr=\"sorted\" attr2=\"all\" attr=\"I'm\"\r\n      \
                 xmlns:b=\"http://www.ietf.org\"\r\n      xmlns:a=\"http://www.w3.org\"\r\n      xmlns=\"http://example.org\"/>\r\n</doc>";
        assert_eq!(
            c14n(x, C14n::Inclusive),
            "<doc>\n   <e1></e1>\n   <e2></e2>\n   <e3 id=\"elem3\" name=\"elem3\"></e3>\n   \
             <e5 xmlns=\"http://example.org\" xmlns:a=\"http://www.w3.org\" xmlns:b=\"http://www.ietf.org\" \
             attr=\"I'm\" attr2=\"all\" b:attr=\"sorted\" a:attr=\"out\"></e5>\n</doc>"
        );
        // 3.4 character modifications
        let x = "<doc><text>First line&#x0d;&#10;Second line</text><value>&#x32;</value>\
                 <compute><![CDATA[value>\"0\" && value<\"10\" ?\"valid\":\"error\"]]></compute>\
                 <norm attr=' &apos;   &#x20;&#13;&#xa;&#9;   &apos; '/></doc>";
        assert_eq!(
            c14n(x, C14n::Inclusive),
            "<doc><text>First line&#xD;\nSecond line</text><value>2</value>\
             <compute>value&gt;\"0\" &amp;&amp; value&lt;\"10\" ?\"valid\":\"error\"</compute>\
             <norm attr=\" '    &#xD;&#xA;&#x9;   ' \"></norm></doc>"
        );
    }

    #[test]
    fn a_subtree_keeps_the_namespaces_it_needs() {
        let x = "<r:R xmlns:r=\"urn:r\" xmlns:a=\"urn:a\" xmlns:u=\"urn:unused\" xml:lang=\"en\">\
                 <a:A ID=\"x\"><a:B r:k=\"1\">t</a:B></a:A></r:R>";
        let d = parse(x.as_bytes()).unwrap();
        let a = d.root().children().next().unwrap().id;
        assert_eq!(
            String::from_utf8(canonicalize(&d, a, None, &C14n::Exclusive(vec![]))).unwrap(),
            "<a:A xmlns:a=\"urn:a\" ID=\"x\"><a:B xmlns:r=\"urn:r\" r:k=\"1\">t</a:B></a:A>"
        );
        assert_eq!(
            String::from_utf8(canonicalize(&d, a, None, &C14n::Exclusive(vec!["u".into()]))).unwrap(),
            "<a:A xmlns:a=\"urn:a\" xmlns:u=\"urn:unused\" ID=\"x\"><a:B xmlns:r=\"urn:r\" r:k=\"1\">t</a:B></a:A>"
        );
        assert_eq!(
            String::from_utf8(canonicalize(&d, a, None, &C14n::Inclusive)).unwrap(),
            "<a:A xmlns:a=\"urn:a\" xmlns:r=\"urn:r\" xmlns:u=\"urn:unused\" ID=\"x\" xml:lang=\"en\">\
             <a:B r:k=\"1\">t</a:B></a:A>"
        );
        // a default namespace undeclared below
        let x = "<R xmlns=\"urn:d\"><A xmlns=\"\"><B/></A></R>";
        assert_eq!(
            c14n(x, C14n::Inclusive),
            "<R xmlns=\"urn:d\"><A xmlns=\"\"><B></B></A></R>"
        );
        assert_eq!(
            c14n(x, C14n::Exclusive(vec![])),
            "<R xmlns=\"urn:d\"><A xmlns=\"\"><B></B></A></R>"
        );
    }

    #[test]
    fn refusals() {
        for (x, why) in [
            ("<!DOCTYPE r [<!ENTITY e \"x\">]><r>&e;</r>", "DOCTYPE"),
            ("<r>&e;</r>", "entities"),
            ("<r><a></r>", "match"),
            ("<r/><r/>", "more than one"),
            ("<r a='1' a='2'/>", "twice"),
            (
                "<r xmlns:p='urn:1' xmlns:q='urn:1' p:a='1' q:a='2'/>",
                "twice",
            ),
            ("<p:r/>", "not declared"),
            ("<r a=1/>", "quoted"),
            ("<r a='<'/>", "'<'"),
            ("<r>]]></r>", "]]>"),
            ("<?xml version='1.0' encoding='ISO-8859-1'?><r/>", "UTF-8"),
            ("<r><!-- a -- b --></r>", "--"),
            ("<r>&#0;</r>", "character reference"),
            ("<r", "separated"),
            ("", "no document element"),
            ("text<r/>", "outside"),
        ] {
            let e = parse(x.as_bytes()).unwrap_err().0;
            assert!(e.contains(why), "{x}: {e}");
        }
        let deep = "<a>".repeat(200) + &"</a>".repeat(200);
        assert!(parse(deep.as_bytes()).is_err());
        // processing instructions are dropped, comments kept but not canonical
        assert_eq!(
            c14n("<?pi x?><r><?pi y?><!--c-->t</r>", C14n::Inclusive),
            "<r>t</r>"
        );
    }
}
