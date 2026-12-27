// SPDX-License-Identifier: LicenseRef-Brahma-Commercial
//! Context Processing, Create Term Definition and IRI Expansion (JSON-LD 1.1 API §4).

use super::iri;
use super::{Error, Loader, Result};
use serde_json::{Map, Value};
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

/// How many remote contexts one chain may pull in before it counts as a loop.
const REMOTE_MAX: usize = 32;

pub const KEYWORDS: [&str; 23] = [
    "@base",
    "@container",
    "@context",
    "@direction",
    "@graph",
    "@id",
    "@import",
    "@included",
    "@index",
    "@json",
    "@language",
    "@list",
    "@nest",
    "@none",
    "@prefix",
    "@propagate",
    "@protected",
    "@reverse",
    "@set",
    "@type",
    "@value",
    "@version",
    "@vocab",
];

pub fn is_keyword(s: &str) -> bool {
    KEYWORDS.contains(&s)
}

/// "@" 1*ALPHA: reserved for future keywords, so ignored.
pub fn keyword_form(s: &str) -> bool {
    s.len() > 1 && s.starts_with('@') && s[1..].bytes().all(|c| c.is_ascii_alphabetic())
}

/// One term's definition. `Option<Option<_>>` keeps "not set" apart from an explicit null.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TermDef {
    /// None: a null mapping (the term is kept only to block redefinition).
    pub iri: Option<String>,
    pub prefix: bool,
    pub protected: bool,
    pub reverse: bool,
    pub base_url: Option<String>,
    pub context: Option<Value>,
    /// Sorted, without duplicates.
    pub container: Vec<String>,
    pub direction: Option<Option<String>>,
    pub index: Option<String>,
    pub language: Option<Option<String>>,
    pub nest: Option<String>,
    pub type_mapping: Option<String>,
}

impl TermDef {
    pub fn has_container(&self, c: &str) -> bool {
        self.container.iter().any(|x| x == c)
    }

    /// Equal apart from the protected flag and the base URL.
    fn same_as(&self, other: &TermDef) -> bool {
        self.iri == other.iri
            && self.prefix == other.prefix
            && self.reverse == other.reverse
            && self.context == other.context
            && self.container == other.container
            && self.direction == other.direction
            && self.index == other.index
            && self.language == other.language
            && self.nest == other.nest
            && self.type_mapping == other.type_mapping
    }
}

/// The active context.
#[derive(Debug, Clone, Default)]
pub struct Context {
    pub terms: HashMap<String, Arc<TermDef>>,
    pub base: Option<String>,
    pub original_base: Option<String>,
    pub vocab: Option<String>,
    pub default_language: Option<String>,
    pub default_direction: Option<String>,
    pub previous: Option<Arc<Context>>,
}

impl Context {
    pub fn new(base: Option<String>) -> Self {
        Context {
            original_base: base.clone(),
            base,
            ..Context::default()
        }
    }

    pub fn term(&self, t: &str) -> Option<&TermDef> {
        self.terms.get(t).map(|d| &**d)
    }

    /// IRI Expansion (§5.2.2) outside context processing. None stands for null.
    pub fn expand_iri(&self, value: &str, doc_relative: bool, vocab: bool) -> Option<String> {
        if is_keyword(value) {
            return Some(value.to_string());
        }
        if keyword_form(value) {
            return None;
        }
        let def = self.term(value);
        if let Some(d) = def {
            if d.iri.as_deref().is_some_and(is_keyword) {
                return d.iri.clone();
            }
            if vocab {
                return d.iri.clone();
            }
        }
        if let Some(i) = value.find(':').filter(|&i| i > 0) {
            let (prefix, suffix) = (&value[..i], &value[i + 1..]);
            if prefix == "_" || suffix.starts_with("//") {
                return Some(value.to_string());
            }
            if let Some(p) = self.term(prefix) {
                if let (Some(piri), true) = (&p.iri, p.prefix) {
                    return Some(format!("{piri}{suffix}"));
                }
            }
            if iri::is_absolute(value) {
                return Some(value.to_string());
            }
        }
        if vocab {
            if let Some(v) = &self.vocab {
                return Some(format!("{v}{value}"));
            }
        }
        if doc_relative {
            if let Some(b) = &self.base {
                return Some(iri::resolve(value, b));
            }
        }
        Some(value.to_string())
    }

    fn has_protected(&self) -> bool {
        self.terms.values().any(|d| d.protected)
    }
}

/// What one expansion run shares: the loader and the documents it already returned.
pub struct Env<'a> {
    load: Loader<'a>,
    cache: RefCell<HashMap<String, Arc<Value>>>,
}

impl<'a> Env<'a> {
    pub fn new(load: Loader<'a>) -> Self {
        Env {
            load,
            cache: RefCell::new(HashMap::new()),
        }
    }

    /// The "@context" of the document at `url`.
    fn remote_context(&self, url: &str) -> Result<Arc<Value>> {
        if let Some(v) = self.cache.borrow().get(url) {
            return Ok(v.clone());
        }
        let doc = (self.load)(url).ok_or_else(|| Error::UnknownContext(url.to_string()))?;
        let ctx = match doc {
            Value::Object(mut m) => m.remove("@context"),
            _ => None,
        }
        .ok_or_else(|| {
            Error::invalid("invalid remote context", format!("{url} has no @context"))
        })?;
        let ctx = Arc::new(ctx);
        self.cache.borrow_mut().insert(url.to_string(), ctx.clone());
        Ok(ctx)
    }
}

/// The optional inputs of Context Processing.
#[derive(Clone, Copy)]
pub struct Flags {
    pub override_protected: bool,
    pub propagate: bool,
    pub validate_scoped: bool,
}

impl Default for Flags {
    fn default() -> Self {
        Flags {
            override_protected: false,
            propagate: true,
            validate_scoped: true,
        }
    }
}

fn resolve_url(url: &str, base: Option<&str>) -> Result<String> {
    match base {
        Some(b) if iri::is_absolute(b) => Ok(iri::resolve(url, b)),
        _ if iri::is_absolute(url) => Ok(url.to_string()),
        _ => Err(Error::invalid(
            "loading document failed",
            format!("the relative context URL {url} has no base"),
        )),
    }
}

/// Context Processing (§4.1.2).
pub fn process(
    env: &Env,
    active: &Arc<Context>,
    local: &Value,
    base_url: Option<&str>,
    remote: &[String],
    flags: Flags,
) -> Result<Arc<Context>> {
    let mut result: Context = (**active).clone();
    let mut propagate = flags.propagate;
    if let Some(p) = local.get("@propagate") {
        propagate = p
            .as_bool()
            .ok_or_else(|| Error::invalid("invalid @propagate value", p))?;
    }
    if !propagate && result.previous.is_none() {
        result.previous = Some(active.clone());
    }
    let items = match local {
        Value::Array(a) => a.as_slice(),
        v => std::slice::from_ref(v),
    };
    for item in items {
        let ctx = match item {
            Value::Null => {
                if !flags.override_protected && result.has_protected() {
                    return Err(Error::invalid(
                        "invalid context nullification",
                        "the context has protected terms",
                    ));
                }
                let old = std::mem::take(&mut result);
                result = Context::new(active.original_base.clone());
                if !propagate {
                    result.previous = Some(old.previous.clone().unwrap_or_else(|| Arc::new(old)));
                }
                continue;
            }
            Value::String(s) => {
                let url = resolve_url(s, base_url)?;
                if !flags.validate_scoped && remote.contains(&url) {
                    continue;
                }
                if remote.len() >= REMOTE_MAX {
                    return Err(Error::invalid("context overflow", &url));
                }
                let mut chain = remote.to_vec();
                chain.push(url.clone());
                let loaded = env.remote_context(&url)?;
                let inner = Flags {
                    validate_scoped: flags.validate_scoped,
                    ..Flags::default()
                };
                result =
                    (*process(env, &Arc::new(result), &loaded, Some(&url), &chain, inner)?).clone();
                continue;
            }
            Value::Object(m) => m,
            other => return Err(Error::invalid("invalid local context", other)),
        };
        let merged;
        let mut ctx = ctx;
        if let Some(v) = ctx.get("@version") {
            if v.as_f64() != Some(1.1) {
                return Err(Error::invalid("invalid @version value", v));
            }
        }
        if let Some(v) = ctx.get("@import") {
            let s = v
                .as_str()
                .ok_or_else(|| Error::invalid("invalid @import value", v))?;
            let url = resolve_url(s, base_url)?;
            let imported = env.remote_context(&url)?;
            let mut m = match &*imported {
                Value::Object(m) => m.clone(),
                _ => {
                    return Err(Error::invalid(
                        "invalid remote context",
                        format!("{url} is not a context definition"),
                    ))
                }
            };
            if m.contains_key("@import") {
                return Err(Error::invalid(
                    "invalid context entry",
                    format!("{url} has its own @import"),
                ));
            }
            for (k, v) in ctx {
                m.insert(k.clone(), v.clone());
            }
            merged = m;
            ctx = &merged;
        }
        if let (Some(v), true) = (ctx.get("@base"), remote.is_empty()) {
            result.base = match v {
                Value::Null => None,
                Value::String(s) if iri::is_absolute(s) => Some(s.clone()),
                Value::String(s) => match &result.base {
                    Some(b) => Some(iri::resolve(s, b)),
                    None => return Err(Error::invalid("invalid base IRI", s)),
                },
                other => return Err(Error::invalid("invalid base IRI", other)),
            };
        }
        if let Some(v) = ctx.get("@vocab") {
            result.vocab = match v {
                Value::Null => None,
                Value::String(s) => Some(
                    result
                        .expand_iri(s, true, true)
                        .ok_or_else(|| Error::invalid("invalid vocab mapping", s))?,
                ),
                other => return Err(Error::invalid("invalid vocab mapping", other)),
            };
        }
        if let Some(v) = ctx.get("@language") {
            result.default_language = match v {
                Value::Null => None,
                Value::String(s) => Some(s.to_lowercase()),
                other => return Err(Error::invalid("invalid default language", other)),
            };
        }
        if let Some(v) = ctx.get("@direction") {
            result.default_direction = match v {
                Value::Null => None,
                Value::String(s) if s == "ltr" || s == "rtl" => Some(s.clone()),
                other => return Err(Error::invalid("invalid base direction", other)),
            };
        }
        if let Some(v) = ctx.get("@propagate") {
            if !v.is_boolean() {
                return Err(Error::invalid("invalid @propagate value", v));
            }
        }
        let protected = match ctx.get("@protected") {
            None => false,
            Some(Value::Bool(b)) => *b,
            Some(other) => return Err(Error::invalid("invalid @protected value", other)),
        };
        let mut st = Definer {
            env,
            result,
            local: ctx,
            defined: HashMap::new(),
            base_url,
            protected,
            override_protected: flags.override_protected,
            remote,
        };
        for key in ctx.keys() {
            if !matches!(
                key.as_str(),
                "@base"
                    | "@direction"
                    | "@import"
                    | "@language"
                    | "@propagate"
                    | "@protected"
                    | "@version"
                    | "@vocab"
            ) {
                st.define(key)?;
            }
        }
        result = st.result;
    }
    Ok(Arc::new(result))
}

/// The state of Create Term Definition for one context definition.
struct Definer<'e, 'l, 'a> {
    env: &'e Env<'a>,
    result: Context,
    local: &'l Map<String, Value>,
    defined: HashMap<String, bool>,
    base_url: Option<&'l str>,
    protected: bool,
    override_protected: bool,
    remote: &'l [String],
}

const GEN_DELIMS: [char; 7] = [':', '/', '?', '#', '[', ']', '@'];

fn term_error(code: &str, term: &str, detail: impl std::fmt::Display) -> Error {
    Error::invalid(code, format!("term '{term}': {detail}"))
}

impl Definer<'_, '_, '_> {
    /// IRI Expansion during context processing: define what `value` depends on first.
    fn expand_iri(
        &mut self,
        value: &str,
        doc_relative: bool,
        vocab: bool,
    ) -> Result<Option<String>> {
        if is_keyword(value) {
            return Ok(Some(value.to_string()));
        }
        if keyword_form(value) {
            return Ok(None);
        }
        if self.local.contains_key(value) && self.defined.get(value) != Some(&true) {
            self.define(value)?;
        }
        if let Some(i) = value.find(':').filter(|&i| i > 0) {
            let (prefix, suffix) = (&value[..i], &value[i + 1..]);
            if prefix != "_"
                && !suffix.starts_with("//")
                && self.local.contains_key(prefix)
                && self.defined.get(prefix) != Some(&true)
            {
                self.define(prefix)?;
            }
        }
        Ok(self.result.expand_iri(value, doc_relative, vocab))
    }

    /// Create Term Definition (§4.2.2).
    fn define(&mut self, term: &str) -> Result<()> {
        match self.defined.get(term) {
            Some(true) => return Ok(()),
            Some(false) => {
                return Err(term_error(
                    "cyclic IRI mapping",
                    term,
                    "it refers to itself",
                ))
            }
            None => {}
        }
        if term.is_empty() {
            return Err(Error::invalid("invalid term definition", "the empty term"));
        }
        self.defined.insert(term.to_string(), false);
        let local = self.local;
        let raw = &local[term];
        if term == "@type" {
            let ok = match raw {
                Value::Object(m) => {
                    !m.is_empty()
                        && m.keys().all(|k| k == "@container" || k == "@protected")
                        && m.get("@container").map_or(true, |c| c == "@set")
                }
                _ => false,
            };
            if !ok {
                return Err(term_error("keyword redefinition", term, raw));
            }
        } else if is_keyword(term) {
            return Err(term_error("keyword redefinition", term, raw));
        } else if keyword_form(term) {
            self.defined.insert(term.to_string(), true);
            return Ok(());
        }
        let previous = self.result.terms.remove(term);
        let mut simple = false;
        let owned;
        let value: &Map<String, Value> = match raw {
            Value::Null => {
                owned = Map::from_iter([("@id".to_string(), Value::Null)]);
                &owned
            }
            Value::String(s) => {
                simple = true;
                owned = Map::from_iter([("@id".to_string(), Value::String(s.clone()))]);
                &owned
            }
            Value::Object(m) => m,
            other => return Err(term_error("invalid term definition", term, other)),
        };
        let mut def = TermDef {
            protected: self.protected,
            ..TermDef::default()
        };
        if let Some(p) = value.get("@protected") {
            def.protected = p
                .as_bool()
                .ok_or_else(|| term_error("invalid @protected value", term, p))?;
        }
        if let Some(t) = value.get("@type") {
            let t = t
                .as_str()
                .ok_or_else(|| term_error("invalid type mapping", term, t))?;
            let t = self.expand_iri(t, false, true)?;
            match t {
                Some(t)
                    if matches!(t.as_str(), "@id" | "@json" | "@none" | "@vocab")
                        || iri::is_absolute(&t) =>
                {
                    def.type_mapping = Some(t)
                }
                other => {
                    return Err(term_error(
                        "invalid type mapping",
                        term,
                        other.unwrap_or_default(),
                    ))
                }
            }
        }
        if let Some(r) = value.get("@reverse") {
            if value.contains_key("@id") || value.contains_key("@nest") {
                return Err(term_error(
                    "invalid reverse property",
                    term,
                    "@reverse with @id or @nest",
                ));
            }
            let r = r
                .as_str()
                .ok_or_else(|| term_error("invalid IRI mapping", term, r))?;
            if keyword_form(r) {
                self.defined.insert(term.to_string(), true);
                return Ok(());
            }
            match self.expand_iri(r, false, true)? {
                Some(i) if iri::is_absolute(&i) || i.starts_with("_:") => def.iri = Some(i),
                other => {
                    return Err(term_error(
                        "invalid IRI mapping",
                        term,
                        other.unwrap_or_default(),
                    ))
                }
            }
            if let Some(c) = value.get("@container") {
                match c {
                    Value::Null => {}
                    Value::String(s) if s == "@set" || s == "@index" => {
                        def.container = vec![s.clone()]
                    }
                    other => return Err(term_error("invalid reverse property", term, other)),
                }
            }
            def.reverse = true;
        } else if value.get("@id").is_some_and(|id| id.as_str() != Some(term)) {
            match &value["@id"] {
                Value::Null => {}
                Value::String(id) => {
                    if !is_keyword(id) && keyword_form(id) {
                        self.defined.insert(term.to_string(), true);
                        return Ok(());
                    }
                    let i = match self.expand_iri(id, false, true)? {
                        Some(i)
                            if is_keyword(&i) || iri::is_absolute(&i) || i.starts_with("_:") =>
                        {
                            i
                        }
                        other => {
                            return Err(term_error(
                                "invalid IRI mapping",
                                term,
                                other.unwrap_or_default(),
                            ))
                        }
                    };
                    if i == "@context" {
                        return Err(term_error("invalid keyword alias", term, "@context"));
                    }
                    let inner_colon = term
                        .char_indices()
                        .any(|(i, c)| c == ':' && i > 0 && i + 1 < term.len());
                    if inner_colon || term.contains('/') {
                        self.defined.insert(term.to_string(), true);
                        if self.expand_iri(term, false, true)?.as_deref() != Some(i.as_str()) {
                            return Err(term_error(
                                "invalid IRI mapping",
                                term,
                                format!("it does not expand to {i}"),
                            ));
                        }
                    }
                    if !term.contains(':')
                        && !term.contains('/')
                        && simple
                        && (i.starts_with("_:") || i.ends_with(&GEN_DELIMS[..]))
                    {
                        def.prefix = true;
                    }
                    def.iri = Some(i);
                }
                other => return Err(term_error("invalid IRI mapping", term, other)),
            }
        } else if let Some(i) = term.find(':').filter(|&i| i > 0) {
            let (prefix, suffix) = (&term[..i], &term[i + 1..]);
            if self.local.contains_key(prefix) {
                self.define(prefix)?;
            }
            def.iri = match self.result.term(prefix).and_then(|p| p.iri.as_deref()) {
                Some(p) => Some(format!("{p}{suffix}")),
                None => Some(term.to_string()),
            };
        } else if term.contains('/') {
            match self.result.expand_iri(term, false, true) {
                Some(i) if iri::is_absolute(&i) => def.iri = Some(i),
                other => {
                    return Err(term_error(
                        "invalid IRI mapping",
                        term,
                        other.unwrap_or_default(),
                    ))
                }
            }
        } else if term == "@type" {
            def.iri = Some("@type".to_string());
        } else if let Some(v) = &self.result.vocab {
            def.iri = Some(format!("{v}{term}"));
        } else {
            return Err(term_error(
                "invalid IRI mapping",
                term,
                "no @vocab to expand it",
            ));
        }
        if let (Some(c), false) = (value.get("@container"), def.reverse) {
            def.container = container_mapping(c)
                .ok_or_else(|| term_error("invalid container mapping", term, c))?;
            if def.has_container("@type") {
                let t = def.type_mapping.get_or_insert_with(|| "@id".to_string());
                if t != "@id" && t != "@vocab" {
                    return Err(term_error("invalid type mapping", term, t.clone()));
                }
            }
        }
        if let Some(ix) = value.get("@index") {
            let s = match ix.as_str() {
                Some(s) if def.has_container("@index") && !s.starts_with('@') => s,
                _ => return Err(term_error("invalid term definition", term, ix)),
            };
            if !self
                .expand_iri(s, false, true)?
                .is_some_and(|i| iri::is_absolute(&i))
            {
                return Err(term_error("invalid term definition", term, ix));
            }
            def.index = Some(s.to_string());
        }
        if let Some(c) = value.get("@context") {
            let flags = Flags {
                override_protected: true,
                propagate: true,
                validate_scoped: false,
            };
            let here = Arc::new(self.result.clone());
            match process(self.env, &here, c, self.base_url, self.remote, flags) {
                Ok(_) => {}
                Err(Error::Invalid(e)) => {
                    return Err(term_error("invalid scoped context", term, e))
                }
                Err(e) => return Err(e),
            }
            def.context = Some(c.clone());
            def.base_url = self.base_url.map(str::to_string);
        }
        if let (Some(l), false) = (value.get("@language"), value.contains_key("@type")) {
            def.language = Some(match l {
                Value::Null => None,
                Value::String(s) => Some(s.to_lowercase()),
                other => return Err(term_error("invalid language mapping", term, other)),
            });
        }
        if let (Some(d), false) = (value.get("@direction"), value.contains_key("@type")) {
            def.direction = Some(match d {
                Value::Null => None,
                Value::String(s) if s == "ltr" || s == "rtl" => Some(s.clone()),
                other => return Err(term_error("invalid base direction", term, other)),
            });
        }
        if let Some(n) = value.get("@nest") {
            match n.as_str() {
                Some(s) if !is_keyword(s) || s == "@nest" => def.nest = Some(s.to_string()),
                _ => return Err(term_error("invalid @nest value", term, n)),
            }
        }
        if let Some(p) = value.get("@prefix") {
            if term.contains(':') || term.contains('/') {
                return Err(term_error(
                    "invalid term definition",
                    term,
                    "@prefix on a compact IRI",
                ));
            }
            def.prefix = p
                .as_bool()
                .ok_or_else(|| term_error("invalid @prefix value", term, p))?;
            if def.prefix && def.iri.as_deref().is_some_and(is_keyword) {
                return Err(term_error(
                    "invalid term definition",
                    term,
                    "a keyword as a prefix",
                ));
            }
        }
        if let Some(k) = value.keys().find(|k| {
            !matches!(
                k.as_str(),
                "@id"
                    | "@reverse"
                    | "@container"
                    | "@context"
                    | "@direction"
                    | "@index"
                    | "@language"
                    | "@nest"
                    | "@prefix"
                    | "@protected"
                    | "@type"
            )
        }) {
            return Err(term_error(
                "invalid term definition",
                term,
                format!("unknown entry {k}"),
            ));
        }
        let mut def = Arc::new(def);
        if let Some(prev) = previous {
            if !self.override_protected && prev.protected {
                if !def.same_as(&prev) {
                    return Err(term_error(
                        "protected term redefinition",
                        term,
                        "it is protected",
                    ));
                }
                def = prev;
            }
        }
        self.result.terms.insert(term.to_string(), def);
        self.defined.insert(term.to_string(), true);
        Ok(())
    }
}

/// A valid @container value as a sorted list, or None.
fn container_mapping(c: &Value) -> Option<Vec<String>> {
    const ALLOWED: [&str; 7] = [
        "@graph",
        "@id",
        "@index",
        "@language",
        "@list",
        "@set",
        "@type",
    ];
    let mut list: Vec<String> = match c {
        Value::String(s) => vec![s.clone()],
        Value::Array(a) => a
            .iter()
            .map(|v| v.as_str().map(str::to_string))
            .collect::<Option<Vec<_>>>()?,
        _ => return None,
    };
    list.sort();
    list.dedup();
    if list.is_empty() || !list.iter().all(|s| ALLOWED.contains(&s.as_str())) {
        return None;
    }
    let has = |k: &str| list.iter().any(|s| s == k);
    let ok = if has("@graph") {
        list.iter()
            .all(|s| matches!(s.as_str(), "@graph" | "@id" | "@index" | "@set"))
            && !(has("@id") && has("@index"))
    } else if has("@list") {
        list.len() == 1
    } else {
        list.len() == 1 || (list.len() == 2 && has("@set"))
    };
    ok.then_some(list)
}
