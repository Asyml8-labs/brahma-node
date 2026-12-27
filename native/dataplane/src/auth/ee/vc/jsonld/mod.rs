// SPDX-License-Identifier: LicenseRef-Brahma-Commercial
//! JSON-LD 1.1 to RDF, and RDF Dataset Canonicalization (RDFC-1.0), for ldp_vc Data Integrity
//! proofs. Ported by hand: the `json-ld` crate needs a newer Rust than this crate's MSRV.
//!
//! ```text
//! context.rs  Context Processing, Create Term Definition, IRI Expansion (JSON-LD 1.1 API §4)
//! expand.rs   the Expansion and Value Expansion algorithms (§5)
//! iri.rs      RFC 3986 reference resolution
//! rdf.rs      Node Map Generation and Deserialize JSON-LD to RDF (§7, §8), JCS for @json
//! canon.rs    RDFC-1.0 with SHA-256
//! ```
//!
//! Contexts are never fetched: the loader serves the bundled copies in contexts/ and the ones
//! the operator pinned in cfg["vc"]["contexts"], and refuses any other URL by name. Expansion
//! runs in safe mode: a property or type that no context defines, or a relative identifier,
//! would fall out of the signed data, so it is refused instead of letting an unsigned claim
//! through. Processing mode is always json-ld-1.1; there is no base IRI unless the caller gives
//! one (credentials are checked with none).

mod canon;
mod context;
mod expand;
mod iri;
mod rdf;

use serde_json::Value;
use std::collections::HashMap;

pub use canon::canonicalize;

/// Why a document could not be turned into canonical N-Quads.
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// A context URL that is neither bundled nor pinned.
    UnknownContext(String),
    /// Safe mode: what would have been dropped, as "a property 'x' that no context defines",
    /// "a type 'X' that no context defines" or "a relative identifier 'x'".
    Undefined(String),
    /// Not valid JSON-LD: the JSON-LD API error code, then detail ("invalid IRI mapping: ...").
    Invalid(String),
    /// RDFC-1.0 gave up: too many look-alike blank nodes.
    Tangled,
}

impl Error {
    pub fn invalid(code: &str, detail: impl std::fmt::Display) -> Self {
        Error::Invalid(format!("{code}: {detail}"))
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::UnknownContext(u) => write!(f, "unknown JSON-LD context {u}"),
            Error::Undefined(m) | Error::Invalid(m) => f.write_str(m),
            Error::Tangled => f.write_str("the blank nodes are too tangled to canonicalize"),
        }
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// Fetches a context document by URL; None refuses it.
pub type Loader<'a> = &'a dyn Fn(&str) -> Option<Value>;

/// What expansion is asked to do.
#[derive(Clone, Default)]
pub struct Options {
    /// The document's base IRI (None: relative IRIs stay relative, and are refused in safe mode).
    pub base: Option<String>,
    /// Refuse what would be dropped (always on for credentials; off only for the W3C suites).
    pub safe: bool,
    /// A context applied before the document's own (the W3C suites' expandContext option).
    pub expand_context: Option<Value>,
}

// -- RDF terms ----------------------------------------------------------------------------------

pub const RDF: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#";
pub const XSD: &str = "http://www.w3.org/2001/XMLSchema#";

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Term {
    Iri(String),
    /// A blank node label without the "_:".
    Blank(String),
    Literal {
        value: String,
        datatype: String,
        lang: Option<String>,
    },
}

impl Term {
    /// The IRI of an IRI term ("" for anything else).
    pub fn iri(&self) -> &str {
        match self {
            Term::Iri(i) => i,
            _ => "",
        }
    }

    /// The term in canonical N-Quads form.
    pub fn nt(&self) -> String {
        match self {
            Term::Iri(i) => format!("<{i}>"),
            Term::Blank(b) => format!("_:{b}"),
            Term::Literal {
                value,
                datatype,
                lang,
            } => {
                let mut s = String::with_capacity(value.len() + 2);
                s.push('"');
                for c in value.chars() {
                    match c {
                        '"' => s.push_str("\\\""),
                        '\\' => s.push_str("\\\\"),
                        '\n' => s.push_str("\\n"),
                        '\r' => s.push_str("\\r"),
                        '\t' => s.push_str("\\t"),
                        '\u{8}' => s.push_str("\\b"),
                        '\u{c}' => s.push_str("\\f"),
                        c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                            s.push_str(&format!("\\u{:04X}", c as u32))
                        }
                        c => s.push(c),
                    }
                }
                s.push('"');
                if let Some(l) = lang {
                    s.push('@');
                    s.push_str(l);
                } else if datatype != &format!("{XSD}string") {
                    s.push_str("^^<");
                    s.push_str(datatype);
                    s.push('>');
                }
                s
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Quad {
    pub s: Term,
    pub p: Term,
    pub o: Term,
    /// None: the default graph.
    pub g: Option<Term>,
}

impl Quad {
    /// One N-Quads line, with its newline.
    pub fn nquad(&self) -> String {
        match &self.g {
            Some(g) => format!(
                "{} {} {} {} .\n",
                self.s.nt(),
                self.p.nt(),
                self.o.nt(),
                g.nt()
            ),
            None => format!("{} {} {} .\n", self.s.nt(), self.p.nt(), self.o.nt()),
        }
    }
}

// -- the pipeline -------------------------------------------------------------------------------

/// The expanded form of a JSON-LD document (always an array).
pub fn expand(doc: &Value, load: Loader, opts: &Options) -> Result<Value> {
    expand::expand_document(doc, load, opts)
}

/// The RDF dataset a JSON-LD document denotes.
pub fn to_rdf(doc: &Value, load: Loader, opts: &Options) -> Result<Vec<Quad>> {
    let expanded = expand(doc, load, opts)?;
    Ok(rdf::to_rdf(&expanded))
}

/// RDFC-1.0 canonical N-Quads of a JSON-LD document, in safe mode with no base IRI.
pub fn canonize(doc: &Value, load: Loader) -> Result<String> {
    let opts = Options {
        safe: true,
        ..Options::default()
    };
    canonicalize(&to_rdf(doc, load, &opts)?)
}

// -- contexts -----------------------------------------------------------------------------------

/// The contexts this build carries, by URL.
pub const BUNDLED: [(&str, &str); 5] = [
    (
        "https://www.w3.org/2018/credentials/v1",
        include_str!("contexts/credentials-v1.jsonld"),
    ),
    (
        "https://www.w3.org/ns/credentials/v2",
        include_str!("contexts/credentials-v2.jsonld"),
    ),
    (
        "https://w3id.org/security/data-integrity/v2",
        include_str!("contexts/data-integrity-v2.jsonld"),
    ),
    (
        "https://w3id.org/security/multikey/v1",
        include_str!("contexts/multikey-v1.jsonld"),
    ),
    (
        "https://www.w3.org/ns/credentials/examples/v2",
        include_str!("contexts/examples-v2.jsonld"),
    ),
];

/// A bundled context document.
pub fn bundled(url: &str) -> Option<Value> {
    BUNDLED
        .iter()
        .find(|(u, _)| *u == url)
        .and_then(|(_, text)| serde_json::from_str(text).ok())
}

/// The loader for credentials: contexts the operator pinned ({url: document}, objects only)
/// first, then the bundled ones.
pub fn pinned_loader(pinned: &HashMap<String, Value>) -> impl Fn(&str) -> Option<Value> + '_ {
    move |url| {
        pinned
            .get(url)
            .filter(|v| v.is_object())
            .cloned()
            .or_else(|| bundled(url))
    }
}

/// A vendored W3C test bundle: zlib-compressed JSON under testdata/.
#[cfg(test)]
fn vendored(zz: &[u8]) -> Value {
    let Ok(json) = super::inflate::zlib(zz, 4 << 20) else {
        panic!("the vendored bundle does not inflate");
    };
    serde_json::from_slice(&json).expect("the vendored bundle parses")
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
