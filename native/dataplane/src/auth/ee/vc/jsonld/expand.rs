// SPDX-License-Identifier: LicenseRef-Brahma-Commercial
//! The Expansion and Value Expansion algorithms (JSON-LD 1.1 API §5).

use super::context::{self, is_keyword, Context, Env, Flags};
use super::iri;
use super::{Error, Loader, Options, Result};
use serde_json::{Map, Value};
use std::sync::Arc;

/// The expand() API call: initial context, expandContext, expansion, then the top-level
/// unwrapping. Always returns an array.
pub fn expand_document(doc: &Value, load: Loader, opts: &Options) -> Result<Value> {
    let env = Env::new(load);
    let mut active = Arc::new(Context::new(opts.base.clone()));
    if let Some(ec) = &opts.expand_context {
        let local = match ec {
            Value::Object(m) if m.contains_key("@context") => &m["@context"],
            v => v,
        };
        active = context::process(
            &env,
            &active,
            local,
            opts.base.as_deref(),
            &[],
            Flags::default(),
        )?;
    }
    let ex = Expander {
        env: &env,
        safe: opts.safe,
        base_url: opts.base.as_deref(),
    };
    let mut out = ex.expand(&active, None, doc, false, false)?;
    if let Value::Object(m) = &mut out {
        if m.len() == 1 {
            if let Some(g) = m.remove("@graph") {
                out = g;
            }
        }
    }
    let out = Value::Array(match out {
        Value::Null => Vec::new(),
        Value::Array(a) => a,
        v => vec![v],
    });
    if opts.safe {
        check(&out)?;
    }
    Ok(out)
}

struct Expander<'e, 'a> {
    env: &'e Env<'a>,
    safe: bool,
    base_url: Option<&'e str>,
}

fn into_vec(v: Value) -> Vec<Value> {
    match v {
        Value::Array(a) => a,
        Value::Null => Vec::new(),
        v => vec![v],
    }
}

fn as_slice(v: &Value) -> &[Value] {
    match v {
        Value::Array(a) => a,
        v => std::slice::from_ref(v),
    }
}

fn obj(entries: Vec<(&str, Value)>) -> Value {
    Value::Object(
        entries
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect(),
    )
}

fn has(v: &Value, k: &str) -> bool {
    v.as_object().is_some_and(|m| m.contains_key(k))
}

fn is_list_object(v: &Value) -> bool {
    has(v, "@list")
}

fn is_value_object(v: &Value) -> bool {
    has(v, "@value")
}

fn is_graph_object(v: &Value) -> bool {
    v.as_object().is_some_and(|m| {
        m.contains_key("@graph")
            && m.keys()
                .all(|k| matches!(k.as_str(), "@graph" | "@id" | "@index"))
    })
}

fn is_node_object(v: &Value) -> bool {
    v.as_object().is_some_and(|m| {
        !m.contains_key("@value") && !m.contains_key("@list") && !m.contains_key("@set")
    })
}

/// "add value" with as array = true.
fn add_value(map: &mut Map<String, Value>, key: &str, v: Value) {
    let slot = map
        .entry(key.to_string())
        .or_insert_with(|| Value::Array(Vec::new()));
    if !slot.is_array() {
        *slot = Value::Array(vec![slot.take()]);
    }
    if let Value::Array(a) = slot {
        match v {
            Value::Array(items) => a.extend(items),
            v => a.push(v),
        }
    }
}

fn reverse_map(result: &mut Map<String, Value>) -> &mut Map<String, Value> {
    let slot = result
        .entry("@reverse".to_string())
        .or_insert_with(|| Value::Object(Map::new()));
    if !slot.is_object() {
        *slot = Value::Object(Map::new());
    }
    match slot {
        Value::Object(m) => m,
        _ => unreachable!("set to an object above"),
    }
}

/// Value Expansion (§5.3.2).
fn expand_value(active: &Context, prop: Option<&str>, v: &Value) -> Value {
    let def = prop.and_then(|p| active.term(p));
    let tm = def.and_then(|d| d.type_mapping.as_deref());
    if let (Some(t @ ("@id" | "@vocab")), Value::String(s)) = (tm, v) {
        let id = active.expand_iri(s, true, t == "@vocab");
        return obj(vec![("@id", id.map_or(Value::Null, Value::String))]);
    }
    let mut r = Map::new();
    r.insert("@value".to_string(), v.clone());
    match tm {
        Some(t) if !matches!(t, "@id" | "@vocab" | "@none") => {
            r.insert("@type".to_string(), Value::String(t.to_string()));
        }
        _ if v.is_string() => {
            let lang = match def.and_then(|d| d.language.as_ref()) {
                Some(l) => l.clone(),
                None => active.default_language.clone(),
            };
            let dir = match def.and_then(|d| d.direction.as_ref()) {
                Some(d) => d.clone(),
                None => active.default_direction.clone(),
            };
            if let Some(l) = lang {
                r.insert("@language".to_string(), Value::String(l));
            }
            if let Some(d) = dir {
                r.insert("@direction".to_string(), Value::String(d));
            }
        }
        _ => {}
    }
    Value::Object(r)
}

impl Expander<'_, '_> {
    /// A term's scoped context applied on top of `active`.
    fn scoped(
        &self,
        active: &Arc<Context>,
        term_ctx: &Context,
        term: &str,
        flags: Flags,
    ) -> Result<Arc<Context>> {
        match term_ctx.term(term) {
            Some(d) => match &d.context {
                Some(c) => {
                    let (c, base) = (c.clone(), d.base_url.clone());
                    context::process(self.env, active, &c, base.as_deref(), &[], flags)
                }
                None => Ok(active.clone()),
            },
            None => Ok(active.clone()),
        }
    }

    /// The Expansion Algorithm (§5.1.2). Null stands for "nothing".
    fn expand(
        &self,
        active: &Arc<Context>,
        prop: Option<&str>,
        elem: &Value,
        from_map: bool,
        inside_list: bool,
    ) -> Result<Value> {
        match elem {
            Value::Null => Ok(Value::Null),
            Value::Array(items) => {
                let list = inside_list
                    || prop
                        .and_then(|p| active.term(p))
                        .is_some_and(|d| d.has_container("@list"));
                let mut out = Vec::new();
                for item in items {
                    let mut e = self.expand(active, prop, item, from_map, false)?;
                    if list && e.is_array() {
                        e = obj(vec![("@list", e)]);
                    }
                    match e {
                        Value::Array(a) => out.extend(a),
                        Value::Null => {}
                        v => out.push(v),
                    }
                }
                Ok(Value::Array(out))
            }
            Value::Object(m) => self.expand_object(active, prop, m, from_map),
            scalar => {
                let Some(p) = prop.filter(|p| *p != "@graph") else {
                    return Ok(Value::Null);
                };
                let active = self.scoped(active, active, p, Flags::default())?;
                Ok(expand_value(&active, Some(p), scalar))
            }
        }
    }

    fn expand_object(
        &self,
        entry: &Arc<Context>,
        prop: Option<&str>,
        m: &Map<String, Value>,
        from_map: bool,
    ) -> Result<Value> {
        let mut active = entry.clone();
        if let (Some(prev), false) = (&entry.previous, from_map) {
            let mut revert = true;
            for k in m.keys() {
                match entry.expand_iri(k, false, true).as_deref() {
                    Some("@value") => revert = false,
                    Some("@id") if m.len() == 1 => revert = false,
                    _ => {}
                }
            }
            if revert {
                active = prev.clone();
            }
        }
        if let Some(p) = prop {
            let flags = Flags {
                override_protected: true,
                ..Flags::default()
            };
            active = self.scoped(&active, entry, p, flags)?;
        }
        if let Some(c) = m.get("@context") {
            active = context::process(self.env, &active, c, self.base_url, &[], Flags::default())?;
        }
        let type_scoped = active.clone();
        let mut type_keys = Vec::new();
        for (k, v) in m {
            if type_scoped.expand_iri(k, false, true).as_deref() == Some("@type") {
                type_keys.push(v);
            }
        }
        for v in &type_keys {
            let mut terms: Vec<&str> = as_slice(v).iter().filter_map(Value::as_str).collect();
            terms.sort_unstable();
            for t in terms {
                let flags = Flags {
                    propagate: false,
                    ..Flags::default()
                };
                active = self.scoped(&active, &type_scoped, t, flags)?;
            }
        }
        let input_type = type_keys
            .first()
            .and_then(|v| as_slice(v).last())
            .and_then(Value::as_str)
            .and_then(|t| active.expand_iri(t, false, true));
        let mut result = Map::new();
        self.expand_entries(
            &active,
            &type_scoped,
            prop,
            m,
            input_type.as_deref(),
            &mut result,
        )?;
        self.finish(prop, result)
    }

    /// Steps 13 and 14: the entries of `m` (and of its nested properties) into `result`.
    fn expand_entries(
        &self,
        active: &Arc<Context>,
        type_scoped: &Arc<Context>,
        prop: Option<&str>,
        m: &Map<String, Value>,
        input_type: Option<&str>,
        result: &mut Map<String, Value>,
    ) -> Result<()> {
        let mut nests = Vec::new();
        for (key, value) in m {
            if key == "@context" {
                continue;
            }
            let ep = match active.expand_iri(key, false, true) {
                Some(e) if is_keyword(&e) || e.contains(':') => e,
                _ => {
                    if self.safe {
                        return Err(Error::Undefined(format!(
                            "a property '{key}' that no context defines"
                        )));
                    }
                    continue;
                }
            };
            if is_keyword(&ep) {
                if prop == Some("@reverse") {
                    return Err(Error::invalid("invalid reverse property map", key));
                }
                if result.contains_key(&ep) && ep != "@included" && ep != "@type" {
                    return Err(Error::invalid("colliding keywords", &ep));
                }
                let ev = match ep.as_str() {
                    "@id" => {
                        let s = value
                            .as_str()
                            .ok_or_else(|| Error::invalid("invalid @id value", value))?;
                        let id = active.expand_iri(s, true, false);
                        result.insert(ep, id.map_or(Value::Null, Value::String));
                        continue;
                    }
                    "@type" => {
                        let mut types = Vec::new();
                        for t in as_slice(value) {
                            let t = t
                                .as_str()
                                .ok_or_else(|| Error::invalid("invalid type value", value))?;
                            match type_scoped.expand_iri(t, true, true) {
                                Some(e) => types.push(Value::String(e)),
                                None if self.safe => {
                                    return Err(Error::Undefined(format!(
                                        "a type '{t}' that no context defines"
                                    )))
                                }
                                None => {}
                            }
                        }
                        let ev = match (value.is_string(), types.pop()) {
                            (true, Some(t)) => t,
                            (true, None) => continue,
                            (false, last) => {
                                types.extend(last);
                                Value::Array(types)
                            }
                        };
                        match result.remove("@type") {
                            Some(prev) => {
                                let mut all = into_vec(prev);
                                all.extend(into_vec(ev));
                                Value::Array(all)
                            }
                            None => ev,
                        }
                    }
                    "@graph" => Value::Array(into_vec(self.expand(
                        active,
                        Some("@graph"),
                        value,
                        false,
                        false,
                    )?)),
                    "@included" => {
                        // Expanded under "@included" rather than null, so a value or list
                        // object is refused here instead of being dropped as free-floating.
                        let items = into_vec(self.expand(
                            active,
                            Some("@included"),
                            value,
                            false,
                            false,
                        )?);
                        if let Some(bad) = items.iter().find(|i| !is_node_object(i)) {
                            return Err(Error::invalid("invalid @included value", bad));
                        }
                        let mut all = result.remove("@included").map(into_vec).unwrap_or_default();
                        all.extend(items);
                        Value::Array(all)
                    }
                    "@value" => {
                        if input_type != Some("@json") && (value.is_object() || value.is_array()) {
                            return Err(Error::invalid("invalid value object value", value));
                        }
                        if value.is_null() {
                            result.insert(ep, Value::Null);
                            continue;
                        }
                        value.clone()
                    }
                    "@language" => match value {
                        Value::String(s) => Value::String(s.to_lowercase()),
                        v => return Err(Error::invalid("invalid language-tagged string", v)),
                    },
                    "@direction" => match value.as_str() {
                        Some("ltr" | "rtl") => value.clone(),
                        _ => return Err(Error::invalid("invalid base direction", value)),
                    },
                    "@index" => match value {
                        Value::String(_) => value.clone(),
                        v => return Err(Error::invalid("invalid @index value", v)),
                    },
                    "@list" => {
                        if prop.map_or(true, |p| p == "@graph") {
                            continue;
                        }
                        Value::Array(into_vec(self.expand(active, prop, value, false, true)?))
                    }
                    "@set" => self.expand(active, prop, value, false, false)?,
                    "@reverse" => {
                        if !value.is_object() {
                            return Err(Error::invalid("invalid @reverse value", value));
                        }
                        let ev = self.expand(active, Some("@reverse"), value, false, false)?;
                        if let Value::Object(mut em) = ev {
                            if let Some(Value::Object(twice)) = em.remove("@reverse") {
                                for (p, items) in twice {
                                    add_value(result, &p, items);
                                }
                            }
                            if !em.is_empty() {
                                let rm = reverse_map(result);
                                for (p, items) in em {
                                    for item in into_vec(items) {
                                        if is_value_object(&item) || is_list_object(&item) {
                                            return Err(Error::invalid(
                                                "invalid reverse property value",
                                                &p,
                                            ));
                                        }
                                        add_value(rm, &p, item);
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    "@nest" => {
                        nests.push(key.as_str());
                        continue;
                    }
                    _ => continue,
                };
                if !ev.is_null() {
                    result.insert(ep, ev);
                }
                continue;
            }

            let def = active.term(key);
            let container: &[String] = def.map_or(&[], |d| d.container.as_slice());
            let has_c = |c: &str| container.iter().any(|x| x == c);
            let mut ev = if def.and_then(|d| d.type_mapping.as_deref()) == Some("@json") {
                obj(vec![
                    ("@value", value.clone()),
                    ("@type", Value::String("@json".into())),
                ])
            } else if let (true, Value::Object(lm)) = (has_c("@language"), value) {
                let dir = match def.and_then(|d| d.direction.as_ref()) {
                    Some(d) => d.clone(),
                    None => active.default_direction.clone(),
                };
                let mut out = Vec::new();
                for (lang, lv) in lm {
                    let none = lang == "@none"
                        || active.expand_iri(lang, false, true).as_deref() == Some("@none");
                    for item in as_slice(lv) {
                        let s = match item {
                            Value::Null => continue,
                            Value::String(s) => s,
                            v => return Err(Error::invalid("invalid language map value", v)),
                        };
                        let mut v = Map::new();
                        v.insert("@value".into(), Value::String(s.clone()));
                        if !none {
                            v.insert("@language".into(), Value::String(lang.to_lowercase()));
                        }
                        if let Some(d) = &dir {
                            v.insert("@direction".into(), Value::String(d.clone()));
                        }
                        out.push(Value::Object(v));
                    }
                }
                Value::Array(out)
            } else if let (true, Value::Object(im)) =
                (has_c("@index") || has_c("@type") || has_c("@id"), value)
            {
                self.expand_index_map(active, key, container, im)?
            } else {
                self.expand(active, Some(key), value, false, false)?
            };
            if ev.is_null() {
                continue;
            }
            if has_c("@list") && !is_list_object(&ev) {
                ev = obj(vec![("@list", Value::Array(into_vec(ev)))]);
            }
            if has_c("@graph") && !has_c("@id") && !has_c("@index") {
                ev = Value::Array(
                    into_vec(ev)
                        .into_iter()
                        .map(|x| obj(vec![("@graph", Value::Array(into_vec(x)))]))
                        .collect(),
                );
            }
            if def.is_some_and(|d| d.reverse) {
                let rm = reverse_map(result);
                for item in into_vec(ev) {
                    if is_value_object(&item) || is_list_object(&item) {
                        return Err(Error::invalid("invalid reverse property value", key));
                    }
                    add_value(rm, &ep, item);
                }
            } else {
                add_value(result, &ep, ev);
            }
        }

        for nk in nests {
            for nv in as_slice(&m[nk]) {
                let nm = match nv {
                    Value::Object(nm)
                        if !nm.keys().any(|k| {
                            active.expand_iri(k, false, true).as_deref() == Some("@value")
                        }) =>
                    {
                        nm
                    }
                    _ => return Err(Error::invalid("invalid @nest value", nv)),
                };
                let flags = Flags {
                    override_protected: true,
                    ..Flags::default()
                };
                let nested = self.scoped(active, active, nk, flags)?;
                self.expand_entries(&nested, type_scoped, Some(nk), nm, input_type, result)?;
            }
        }
        Ok(())
    }

    /// An @index, @id or @type map.
    fn expand_index_map(
        &self,
        active: &Arc<Context>,
        key: &str,
        container: &[String],
        im: &Map<String, Value>,
    ) -> Result<Value> {
        let has_c = |c: &str| container.iter().any(|x| x == c);
        let index_key = active
            .term(key)
            .and_then(|d| d.index.clone())
            .unwrap_or_else(|| "@index".to_string());
        let mut out = Vec::new();
        for (index, iv) in im {
            let map_ctx = if has_c("@id") || has_c("@type") {
                let base = entry_or_previous(active);
                if has_c("@type") {
                    self.scoped(&base, &base, index, Flags::default())?
                } else {
                    base
                }
            } else {
                active.clone()
            };
            let expanded_index = active.expand_iri(index, false, true);
            let none = expanded_index.as_deref() == Some("@none");
            let iv = Value::Array(as_slice(iv).to_vec());
            for mut item in into_vec(self.expand(&map_ctx, Some(key), &iv, true, false)?) {
                if has_c("@graph") && !is_graph_object(&item) {
                    item = obj(vec![("@graph", Value::Array(into_vec(item)))]);
                }
                let Value::Object(o) = &mut item else {
                    out.push(item);
                    continue;
                };
                if has_c("@index") && index_key != "@index" && !none {
                    let re = expand_value(active, Some(&index_key), &Value::String(index.clone()));
                    if let Some(k) = active.expand_iri(&index_key, false, true) {
                        let mut vals = vec![re];
                        if let Some(existing) = o.remove(&k) {
                            vals.extend(into_vec(existing));
                        }
                        o.insert(k, Value::Array(vals));
                    }
                    if o.contains_key("@value") {
                        return Err(Error::invalid(
                            "invalid value object",
                            format!("a value in the index map of {key} under {index_key}"),
                        ));
                    }
                } else if has_c("@index") && !o.contains_key("@index") && !none {
                    o.insert("@index".into(), Value::String(index.clone()));
                } else if has_c("@id") && !o.contains_key("@id") && !none {
                    let id = active.expand_iri(index, true, false);
                    o.insert("@id".into(), id.map_or(Value::Null, Value::String));
                } else if has_c("@type") && !none {
                    let mut types = vec![expanded_index.clone().map_or(Value::Null, Value::String)];
                    if let Some(existing) = o.remove("@type") {
                        types.extend(into_vec(existing));
                    }
                    o.insert("@type".into(), Value::Array(types));
                }
                out.push(item);
            }
        }
        Ok(Value::Array(out))
    }

    /// Steps 15 to 20: value object checks, @set unwrapping, free-floating values.
    fn finish(&self, prop: Option<&str>, mut result: Map<String, Value>) -> Result<Value> {
        if result.contains_key("@value") {
            let allowed = |k: &str| {
                matches!(
                    k,
                    "@direction" | "@index" | "@language" | "@type" | "@value"
                )
            };
            if let Some(k) = result.keys().find(|k| !allowed(k)) {
                return Err(Error::invalid(
                    "invalid value object",
                    format!("it has {k}"),
                ));
            }
            let has_t = result.contains_key("@type");
            if has_t && (result.contains_key("@language") || result.contains_key("@direction")) {
                return Err(Error::invalid(
                    "invalid value object",
                    "@type with @language or @direction",
                ));
            }
            if result.get("@type").and_then(Value::as_str) != Some("@json") {
                let v = &result["@value"];
                if v.is_null() || v.as_array().is_some_and(Vec::is_empty) {
                    return Ok(Value::Null);
                }
                if !v.is_string() && result.contains_key("@language") {
                    return Err(Error::invalid("invalid language-tagged value", v));
                }
                if let Some(t) = result.get("@type") {
                    if !t.as_str().is_some_and(iri::is_absolute) {
                        return Err(Error::invalid("invalid typed value", t));
                    }
                }
            }
        } else if let Some(t) = result.get_mut("@type") {
            if !t.is_array() {
                *t = Value::Array(vec![t.take()]);
            }
        } else if result.contains_key("@set") || result.contains_key("@list") {
            let n = result.len();
            if n > 2 || (n == 2 && !result.contains_key("@index")) {
                return Err(Error::invalid(
                    "invalid set or list object",
                    format!("it has {n} entries"),
                ));
            }
            if let Some(s) = result.remove("@set") {
                return Ok(self.drop_free_floating(prop, s));
            }
        }
        if result.len() == 1 && result.contains_key("@language") {
            return Ok(Value::Null);
        }
        Ok(self.drop_free_floating(prop, Value::Object(result)))
    }

    fn drop_free_floating(&self, prop: Option<&str>, v: Value) -> Value {
        if prop.is_some_and(|p| p != "@graph") {
            return v;
        }
        match &v {
            Value::Object(m)
                if m.is_empty()
                    || m.contains_key("@value")
                    || m.contains_key("@list")
                    || (m.len() == 1 && m.contains_key("@id")) =>
            {
                Value::Null
            }
            _ => v,
        }
    }
}

fn entry_or_previous(active: &Arc<Context>) -> Arc<Context> {
    active.previous.clone().unwrap_or_else(|| active.clone())
}

/// "Absolute" as the safe-mode check sees it: a blank node, or a colon not in first place.
fn absolute(s: &str) -> bool {
    s.starts_with("_:") || (s.contains(':') && !s.starts_with(':'))
}

fn shown(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        v => v.to_string(),
    }
}

/// Safe mode: refuse expanded output with a relative property, type or identifier.
fn check(v: &Value) -> Result<()> {
    match v {
        Value::Array(a) => a.iter().try_for_each(check),
        Value::Object(m) => {
            for (k, v) in m {
                if !k.starts_with('@') && !absolute(k) {
                    return Err(Error::Undefined(format!(
                        "a property '{k}' that no context defines"
                    )));
                }
                if k == "@type" && !m.contains_key("@value") {
                    for t in as_slice(v) {
                        if !t.as_str().is_some_and(absolute) {
                            return Err(Error::Undefined(format!(
                                "a type '{}' that no context defines",
                                shown(t)
                            )));
                        }
                    }
                }
                if k == "@id" && !v.as_str().is_some_and(absolute) {
                    return Err(Error::Undefined(format!(
                        "a relative identifier '{}'",
                        shown(v)
                    )));
                }
                if k != "@value" {
                    check(v)?;
                }
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

#[cfg(test)]
#[path = "expand_tests.rs"]
mod expand_tests;
