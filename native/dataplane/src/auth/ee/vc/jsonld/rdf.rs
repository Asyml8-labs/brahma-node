// SPDX-License-Identifier: LicenseRef-Brahma-Commercial
//! Node Map Generation and Deserialize JSON-LD to RDF (JSON-LD 1.1 API §7, §8).
//!
//! The input is already expanded. Generalized RDF is off, so blank-node predicates are dropped,
//! and rdfDirection is null, so @direction leaves the literal alone. Anything that is not a
//! well-formed IRI or blank node (relative IRIs, IRIs with spaces) is skipped, as is a literal
//! with a malformed language tag. Duplicate quads may come out; canonicalize drops them.

use super::{Quad, Term, RDF, XSD};
use serde_json::{Map, Value};
use std::collections::BTreeMap;

type Node = Map<String, Value>;
type Graph = BTreeMap<String, Node>;

/// The dataset an expanded JSON-LD document denotes.
pub fn to_rdf(expanded: &Value) -> Vec<Quad> {
    let mut nm = NodeMap {
        graphs: BTreeMap::new(),
        counter: 0,
        labels: BTreeMap::new(),
    };
    nm.graphs.insert("@default".into(), Graph::new());
    nm.generate(expanded, "@default", &Subject::None, None, None);

    let graphs = std::mem::take(&mut nm.graphs);
    let mut out = Vec::new();
    for (name, graph) in &graphs {
        let g = if name == "@default" {
            None
        } else {
            match resource(name) {
                Some(t) => Some(t),
                None => continue,
            }
        };
        for (id, node) in graph {
            let Some(s) = resource(id) else { continue };
            for (property, values) in node {
                let items = values.as_array().map(Vec::as_slice).unwrap_or(&[]);
                if property == "@type" {
                    for t in items.iter().filter_map(Value::as_str) {
                        if let Some(o) = resource(t) {
                            out.push(quad(&s, &format!("{RDF}type"), o, &g));
                        }
                    }
                    continue;
                }
                if property.starts_with('@') || !well_formed_iri(property) {
                    continue;
                }
                for item in items {
                    let mut list = Vec::new();
                    if let Some(o) = nm.object(item, &mut list) {
                        out.push(quad(&s, property, o, &g));
                    }
                    for (ls, lp, lo) in list {
                        out.push(Quad {
                            s: ls,
                            p: Term::Iri(lp),
                            o: lo,
                            g: g.clone(),
                        });
                    }
                }
            }
        }
    }
    out
}

fn quad(s: &Term, p: &str, o: Term, g: &Option<Term>) -> Quad {
    Quad {
        s: s.clone(),
        p: Term::Iri(p.to_string()),
        o,
        g: g.clone(),
    }
}

/// The active subject of Node Map Generation: a node id, or under @reverse the node reference
/// the value points back at.
enum Subject {
    None,
    Id(String),
    Reverse(Value),
}

struct NodeMap {
    graphs: BTreeMap<String, Graph>,
    counter: usize,
    labels: BTreeMap<String, String>,
}

/// A triple inside a list ladder: subject, predicate IRI, object.
type Triple = (Term, String, Term);

impl NodeMap {
    /// The blank node identifier issuer (§4.6): _:b0, _:b1, ...; the same old label always
    /// gets the same new one.
    fn blank(&mut self, old: Option<&str>) -> String {
        if let Some(id) = old.and_then(|o| self.labels.get(o)) {
            return id.clone();
        }
        let id = format!("_:b{}", self.counter);
        self.counter += 1;
        if let Some(o) = old {
            self.labels.insert(o.to_string(), id.clone());
        }
        id
    }

    fn relabel(&mut self, id: &str) -> String {
        if id.starts_with("_:") {
            self.blank(Some(id))
        } else {
            id.to_string()
        }
    }

    /// The value array of `property` on node `subject` of `graph`, created if missing.
    fn entry(&mut self, graph: &str, subject: &str, property: &str) -> &mut Vec<Value> {
        let node = self
            .graphs
            .entry(graph.to_string())
            .or_default()
            .entry(subject.to_string())
            .or_insert_with(|| node_with_id(subject));
        let v = node
            .entry(property.to_string())
            .or_insert_with(|| Value::Array(Vec::new()));
        if !v.is_array() {
            *v = Value::Array(vec![v.take()]);
        }
        match v {
            Value::Array(a) => a,
            _ => unreachable!(),
        }
    }

    /// Node Map Generation (§7.2).
    fn generate(
        &mut self,
        element: &Value,
        graph: &str,
        subject: &Subject,
        property: Option<&str>,
        mut list: Option<&mut Vec<Value>>,
    ) {
        if let Value::Array(items) = element {
            for item in items {
                self.generate(item, graph, subject, property, list.as_deref_mut());
            }
            return;
        }
        let Value::Object(src) = element else { return };
        let mut element = src.clone();
        self.graphs.entry(graph.to_string()).or_default();

        if let Some(types) = element.get("@type").cloned() {
            let relabelled = match types {
                Value::Array(ts) => {
                    Value::Array(ts.iter().map(|t| self.relabel_value(t)).collect())
                }
                t => self.relabel_value(&t),
            };
            element.insert("@type".into(), relabelled);
        }

        if element.contains_key("@value") {
            let element = Value::Object(element);
            match list {
                Some(l) => l.push(element),
                None => {
                    if let (Subject::Id(s), Some(p)) = (subject, property) {
                        add_unique(self.entry(graph, s, p), element);
                    }
                }
            }
            return;
        }

        if let Some(items) = element.get("@list") {
            let mut inner = Vec::new();
            self.generate(items, graph, subject, property, Some(&mut inner));
            let result =
                Value::Object(Map::from_iter([("@list".to_string(), Value::Array(inner))]));
            match list {
                Some(l) => l.push(result),
                None => {
                    if let (Subject::Id(s), Some(p)) = (subject, property) {
                        self.entry(graph, s, p).push(result);
                    }
                }
            }
            return;
        }

        // A node object.
        let id = match element.remove("@id") {
            Some(Value::String(i)) => self.relabel(&i),
            _ => self.blank(None),
        };
        self.graphs
            .entry(graph.to_string())
            .or_default()
            .entry(id.clone())
            .or_insert_with(|| node_with_id(&id));

        match subject {
            Subject::Reverse(r) => {
                if let Some(p) = property {
                    add_unique(self.entry(graph, &id, p), r.clone());
                }
            }
            _ => {
                if let Some(p) = property {
                    let reference = node_ref(&id);
                    match list {
                        Some(l) => l.push(reference),
                        None => {
                            if let Subject::Id(s) = subject {
                                add_unique(self.entry(graph, s, p), reference);
                            }
                        }
                    }
                }
            }
        }

        if let Some(types) = element.remove("@type") {
            let types = match types {
                Value::Array(ts) => ts,
                t => vec![t],
            };
            let entry = self.entry(graph, &id, "@type");
            for t in types {
                add_unique(entry, t);
            }
        }

        if let Some(index) = element.remove("@index") {
            // Expansion has already refused conflicting indexes; the first one stays.
            let node = self.graphs.get_mut(graph).and_then(|g| g.get_mut(&id));
            if let Some(node) = node {
                node.entry("@index").or_insert(index);
            }
        }

        if let Some(Value::Object(reverse)) = element.remove("@reverse") {
            let referenced = Subject::Reverse(node_ref(&id));
            for (p, values) in &reverse {
                let values = match values {
                    Value::Array(vs) => vs.clone(),
                    v => vec![v.clone()],
                };
                for v in &values {
                    self.generate(v, graph, &referenced, Some(p), None);
                }
            }
        }

        if let Some(g) = element.remove("@graph") {
            self.generate(&g, &id, &Subject::None, None, None);
        }

        if let Some(inc) = element.remove("@included") {
            self.generate(&inc, graph, &Subject::None, None, None);
        }

        for (p, value) in element {
            let p = if p.starts_with("_:") {
                self.blank(Some(&p))
            } else {
                p
            };
            self.entry(graph, &id, &p);
            self.generate(&value, graph, &Subject::Id(id.clone()), Some(&p), None);
        }
    }

    fn relabel_value(&mut self, t: &Value) -> Value {
        match t {
            Value::String(s) => Value::String(self.relabel(s)),
            t => t.clone(),
        }
    }

    /// Object to RDF (§8.2); list ladders go to `triples`.
    fn object(&mut self, item: &Value, triples: &mut Vec<Triple>) -> Option<Term> {
        let obj = item.as_object()?;
        if let Some(items) = obj.get("@list") {
            let items = items.as_array().map(Vec::as_slice).unwrap_or(&[]);
            return Some(self.list(items, triples));
        }
        if !obj.contains_key("@value") {
            return resource(obj.get("@id")?.as_str()?);
        }
        let value = &obj["@value"];
        let mut datatype = obj.get("@type").and_then(Value::as_str).map(str::to_string);
        let lang = obj.get("@language").and_then(Value::as_str);
        if let Some(dt) = &datatype {
            if dt != "@json" && !well_formed_iri(dt) {
                return None;
            }
        }
        if let Some(l) = lang {
            if !well_formed_lang(l) {
                return None;
            }
        }
        let xsd_double = format!("{XSD}double");
        let lexical = if datatype.as_deref() == Some("@json") {
            datatype = Some(format!("{RDF}JSON"));
            let mut s = String::new();
            jcs(value, &mut s);
            s
        } else {
            match value {
                Value::Bool(b) => {
                    datatype.get_or_insert_with(|| format!("{XSD}boolean"));
                    b.to_string()
                }
                Value::Number(n) => {
                    let f = n.as_f64().unwrap_or(0.0);
                    let integral = n.is_i64() || n.is_u64() || (f.fract() == 0.0 && f.abs() < 1e21);
                    if !integral || datatype.as_deref() == Some(xsd_double.as_str()) {
                        datatype.get_or_insert(xsd_double);
                        canonical_double(f)
                    } else {
                        datatype.get_or_insert_with(|| format!("{XSD}integer"));
                        if n.is_i64() || n.is_u64() {
                            n.to_string()
                        } else if f == 0.0 {
                            "0".into()
                        } else {
                            format!("{f:.0}")
                        }
                    }
                }
                Value::String(s) => s.clone(),
                _ => return None,
            }
        };
        let datatype = datatype.unwrap_or_else(|| match lang {
            Some(_) => format!("{RDF}langString"),
            None => format!("{XSD}string"),
        });
        Some(Term::Literal {
            value: lexical,
            datatype,
            lang: lang.map(str::to_string),
        })
    }

    /// List to RDF (§8.3): an rdf:first/rdf:rest ladder, or rdf:nil.
    fn list(&mut self, items: &[Value], triples: &mut Vec<Triple>) -> Term {
        let nil = Term::Iri(format!("{RDF}nil"));
        let bnodes: Vec<Term> = items
            .iter()
            .map(|_| blank_term(&self.blank(None)))
            .collect();
        for (i, item) in items.iter().enumerate() {
            let subject = bnodes[i].clone();
            let mut embedded = Vec::new();
            if let Some(o) = self.object(item, &mut embedded) {
                triples.push((subject.clone(), format!("{RDF}first"), o));
            }
            let rest = bnodes.get(i + 1).cloned().unwrap_or_else(|| nil.clone());
            triples.push((subject, format!("{RDF}rest"), rest));
            triples.append(&mut embedded);
        }
        bnodes.into_iter().next().unwrap_or(nil)
    }
}

fn node_with_id(id: &str) -> Node {
    Map::from_iter([("@id".to_string(), Value::String(id.to_string()))])
}

fn node_ref(id: &str) -> Value {
    Value::Object(node_with_id(id))
}

fn add_unique(values: &mut Vec<Value>, v: Value) {
    if !values.contains(&v) {
        values.push(v);
    }
}

fn blank_term(id: &str) -> Term {
    Term::Blank(id.trim_start_matches("_:").to_string())
}

/// An IRI or blank node term, if `id` is a well-formed one.
fn resource(id: &str) -> Option<Term> {
    if let Some(label) = id.strip_prefix("_:") {
        return (!label.is_empty()).then(|| Term::Blank(label.to_string()));
    }
    well_formed_iri(id).then(|| Term::Iri(id.to_string()))
}

/// An absolute IRI: a scheme, a colon, at most one "#", and nothing N-Quads could not carry
/// in <...>.
fn well_formed_iri(iri: &str) -> bool {
    let Some((scheme, _)) = iri.split_once(':') else {
        return false;
    };
    let mut sc = scheme.chars();
    sc.next().is_some_and(|c| c.is_ascii_alphabetic())
        && sc.all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
        && iri.matches('#').count() <= 1
        && !iri
            .chars()
            .any(|c| c <= ' ' || matches!(c, '<' | '>' | '"' | '{' | '}' | '|' | '^' | '`' | '\\'))
}

/// The BCP47 shape: 1-8 letters, then "-" subtags of 1-8 letters or digits.
fn well_formed_lang(tag: &str) -> bool {
    let mut parts = tag.split('-');
    let first = parts.next().unwrap_or("");
    (1..=8).contains(&first.len())
        && first.chars().all(|c| c.is_ascii_alphabetic())
        && parts.all(|p| (1..=8).contains(&p.len()) && p.chars().all(|c| c.is_ascii_alphanumeric()))
}

/// The shortest round-trip digits of a finite double and its decimal exponent n, so that
/// f = 0.d1d2... * 10^n (ECMAScript's k digits and n).
fn digits(f: f64) -> (String, i32) {
    let e = format!("{:e}", f.abs());
    let (mantissa, exp) = e.split_once('e').unwrap_or((&e, "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    (mantissa.replace('.', ""), exp + 1)
}

/// The canonical lexical form of xsd:double: one digit, a point, at least one more, "E" and the
/// exponent ("1.1E0", "1.0E21", "-5.0E-1").
fn canonical_double(f: f64) -> String {
    if f == 0.0 {
        return if f.is_sign_negative() {
            "-0.0E0"
        } else {
            "0.0E0"
        }
        .into();
    }
    let (d, n) = digits(f);
    let rest = if d.len() > 1 { &d[1..] } else { "0" };
    let sign = if f < 0.0 { "-" } else { "" };
    format!("{sign}{}.{rest}E{}", &d[..1], n - 1)
}

/// ECMAScript Number::toString, as JCS (RFC 8785) serializes numbers.
fn es_number(f: f64) -> String {
    if f == 0.0 {
        return "0".into();
    }
    if f < 0.0 {
        return format!("-{}", es_number(-f));
    }
    let (d, n) = digits(f);
    let k = d.len() as i32;
    if k <= n && n <= 21 {
        format!("{d}{}", "0".repeat((n - k) as usize))
    } else if 0 < n && n <= 21 {
        format!("{}.{}", &d[..n as usize], &d[n as usize..])
    } else if -6 < n && n <= 0 {
        format!("0.{}{d}", "0".repeat((-n) as usize))
    } else {
        let e = n - 1;
        let sign = if e < 0 { '-' } else { '+' };
        let m = if k == 1 {
            d.clone()
        } else {
            format!("{}.{}", &d[..1], &d[1..])
        };
        format!("{m}e{sign}{}", e.abs())
    }
}

/// JSON Canonicalization Scheme (RFC 8785), for @json literals.
fn jcs(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&es_number(n.as_f64().unwrap_or(0.0))),
        Value::String(s) => jcs_string(s, out),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                jcs(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort_by(|a, b| a.encode_utf16().cmp(b.encode_utf16()));
            out.push('{');
            for (i, k) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                jcs_string(k, out);
                out.push(':');
                jcs(&map[k], out);
            }
            out.push('}');
        }
    }
}

fn jcs_string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{8}' => out.push_str("\\b"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\u{c}' => out.push_str("\\f"),
            '\r' => out.push_str("\\r"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod unit {
    use super::*;

    #[test]
    fn doubles() {
        assert_eq!(canonical_double(1.1), "1.1E0");
        assert_eq!(canonical_double(1e21), "1.0E21");
        assert_eq!(canonical_double(-0.5), "-5.0E-1");
        assert_eq!(canonical_double(123.456), "1.23456E2");
        assert_eq!(canonical_double(5.0), "5.0E0");
    }

    #[test]
    fn es_numbers() {
        for (f, s) in [
            (0.0, "0"),
            (1.0, "1"),
            (-1.5, "-1.5"),
            (1e21, "1e+21"),
            (1e20, "100000000000000000000"),
            (1e-7, "1e-7"),
            (0.000001, "0.000001"),
            (123.456e-10, "1.23456e-8"),
            (0.1 + 0.2, "0.30000000000000004"),
            (9007199254740992.0, "9007199254740992"),
            (5e-324, "5e-324"),
            (1.7976931348623157e308, "1.7976931348623157e+308"),
        ] {
            assert_eq!(es_number(f), s);
        }
    }

    #[test]
    fn jcs_orders_keys_by_utf16() {
        let v: Value = serde_json::from_str(
            r#"{"\u20ac":1,"\ud83d\ude00":2,"a":[true,null,"\u0007\n"],"1":{}}"#,
        )
        .unwrap();
        let mut s = String::new();
        jcs(&v, &mut s);
        assert_eq!(
            s,
            "{\"1\":{},\"a\":[true,null,\"\\u0007\\n\"],\"\u{20ac}\":1,\"\u{1f600}\":2}"
        );
    }

    #[test]
    fn shapes() {
        assert!(well_formed_iri("http://a.example/x"));
        assert!(well_formed_iri("urn:x"));
        assert!(!well_formed_iri("http://a b"));
        assert!(!well_formed_iri("rel/path"));
        assert!(!well_formed_iri("1http:x"));
        assert!(!well_formed_iri("http://a.example/x##y"));
        assert!(well_formed_lang("en-US"));
        assert!(well_formed_lang("x-private1"));
        assert!(!well_formed_lang("a b"));
        assert!(!well_formed_lang("toolongtag"));
    }
}
