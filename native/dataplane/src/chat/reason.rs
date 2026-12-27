// SPDX-License-Identifier: AGPL-3.0-only
//! What follows from the facts the knowledge store keeps (knowledge.rs, the layer cake's reasoner
//! layer): RDFS/OWL materialization and Datalog / SWRL-style rules, as brahma/reasoner.py and
//! brahma/rules.py compute them for the node's other knowledge features.
//!
//! Supported, as there:
//!
//! * RDFS: subClassOf and subPropertyOf transitivity, type inheritance, property inheritance,
//!   domain and range.
//! * OWL: TransitiveProperty, SymmetricProperty, inverseOf, equivalentClass, disjointWith (found
//!   as clashes, never stored).
//! * OWL 2 property chains `chain p := p1 o p2 o ... o pn` (a link `^q` is q's inverse).
//! * Rules `head :- body.` (or `body -> head.`), atoms `predicate(subject, object)`, `?x`
//!   variables, `?x != ?y` and `?x == ?y` tests, an optional `[name]` in front. Safe (every head
//!   variable is bound in the body, so evaluation ends), monotonic, evaluated semi-naively
//!   together with the axioms until nothing new follows. A fact a rule derived keeps the rule and
//!   the premises it first came from (`Reasoner::why`).
//!
//! The same rules files are read by the Python node's other features, so the syntax and the
//! errors are rules.py's.

use std::collections::{HashMap, HashSet, VecDeque};

pub const RDF_TYPE: &str = "rdf:type";
pub const SUBCLASS: &str = "rdfs:subClassOf";
pub const SUBPROP: &str = "rdfs:subPropertyOf";
pub const DOMAIN: &str = "rdfs:domain";
pub const RANGE: &str = "rdfs:range";
pub const TRANSITIVE: &str = "owl:TransitiveProperty";
pub const SYMMETRIC: &str = "owl:SymmetricProperty";
pub const INVERSE: &str = "owl:inverseOf";
pub const EQUIV: &str = "owl:equivalentClass";
pub const DISJOINT: &str = "owl:disjointWith";

const SCHEMA_PREDICATES: [&str; 7] = [SUBCLASS, SUBPROP, DOMAIN, RANGE, INVERSE, EQUIV, DISJOINT];
/// rules.py's limits: rules in one file, atoms in one body.
pub const MAX_RULES: usize = 2000;
pub const MAX_BODY: usize = 12;
const MAX_ROUNDS: usize = 10_000;

pub type Triple = (String, String, String);
/// An individual in two disjoint classes.
pub type Clash = (String, [String; 2]);

pub fn triple(s: &str, p: &str, o: &str) -> Triple {
    (s.to_string(), p.to_string(), o.to_string())
}

// -- rules ----------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Atom {
    pub p: String,
    pub s: String,
    pub o: String,
}

impl Atom {
    fn new(p: &str, s: &str, o: &str) -> Atom {
        Atom {
            p: p.into(),
            s: s.into(),
            o: o.into(),
        }
    }

    fn vars(&self) -> impl Iterator<Item = &String> {
        [&self.p, &self.s, &self.o]
            .into_iter()
            .filter(|t| is_var(t))
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Rule {
    pub head: Vec<Atom>,
    pub body: Vec<Atom>,
    /// (left, op, right), op "!=" or "=="
    pub tests: Vec<(String, String, String)>,
    pub name: String,
}

impl Rule {
    /// A rule, checked as rules.py's Rule.__post_init__: a body, at most MAX_BODY atoms, every
    /// head and test variable bound in the body.
    pub fn new(
        head: Vec<Atom>,
        body: Vec<Atom>,
        tests: Vec<(String, String, String)>,
        name: &str,
    ) -> Result<Rule, String> {
        let r = Rule {
            head,
            body,
            tests,
            name: name.to_string(),
        };
        let label = || {
            if r.name.is_empty() {
                r.text()
            } else {
                r.name.clone()
            }
        };
        if r.body.is_empty() {
            return Err(format!(
                "rule {}: an empty body would assert its head unconditionally",
                label()
            ));
        }
        if r.body.len() > MAX_BODY {
            return Err(format!("rule {}: more than {MAX_BODY} body atoms", label()));
        }
        let bound: HashSet<&String> = r.body.iter().flat_map(Atom::vars).collect();
        let mut free: Vec<&String> = r
            .head
            .iter()
            .flat_map(Atom::vars)
            .chain(
                r.tests
                    .iter()
                    .flat_map(|(a, _, b)| [a, b])
                    .filter(|t| is_var(t)),
            )
            .filter(|v| !bound.contains(v))
            .collect();
        free.sort();
        free.dedup();
        if !free.is_empty() {
            let names: Vec<&str> = free.iter().map(|s| s.as_str()).collect();
            return Err(format!(
                "rule {}: {} not bound in the body (every head variable must appear in the body)",
                label(),
                names.join(", ")
            ));
        }
        Ok(r)
    }

    /// The rule written out (its name in `why` when it has none).
    pub fn text(&self) -> String {
        let f = |a: &Atom| format!("{}({}, {})", quote(&a.p), quote(&a.s), quote(&a.o));
        let mut body: Vec<String> = self.body.iter().map(f).collect();
        body.extend(self.tests.iter().map(|(a, op, b)| format!("{a} {op} {b}")));
        format!(
            "{} :- {}.",
            self.head.iter().map(f).collect::<Vec<_>>().join(", "),
            body.join(", ")
        )
    }

    fn label(&self) -> String {
        if self.name.is_empty() {
            self.text()
        } else {
            self.name.clone()
        }
    }
}

pub fn is_var(t: &str) -> bool {
    t.starts_with('?') && t.len() > 1
}

/// Python's `\w` for one character.
fn word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn quote(t: &str) -> String {
    if is_var(t)
        || (!t.is_empty()
            && t.chars()
                .all(|c| word(c) || matches!(c, ':' | '.' | '-' | '^')))
    {
        t.to_string()
    } else {
        format!("\"{}\"", t.replace('"', "\\\""))
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Term(String),
    Op(&'static str),
}

const OPS: [&str; 11] = [":-", "<-", "←", "->", "→", "!=", "==", "(", ")", ",", "."];

/// Where a bare term may end: before whitespace, ( ) , [ ], a period that ends the rule, or the
/// end (rules.py's _TOKEN lookahead).
fn term_ends(rest: &str) -> bool {
    let mut it = rest.chars();
    match it.next() {
        None => true,
        Some(c) if c.is_whitespace() || matches!(c, '(' | ')' | ',' | '[' | ']') => true,
        Some('.') => none_or_ws(it.next()),
        _ => false,
    }
}

/// The end of the text, or whitespace.
fn none_or_ws(c: Option<char>) -> bool {
    match c {
        None => true,
        Some(c) => c.is_whitespace(),
    }
}

/// rules.py's tokenizer: quoted terms, operators, bare terms.
fn tokens(text: &str) -> Result<Vec<Tok>, String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < text.len() {
        let rest = &text[i..];
        let trimmed = rest.trim_start();
        if trimmed.is_empty() {
            break;
        }
        let start = i + (rest.len() - trimmed.len());
        let fail = || {
            let s: String = rest.chars().take(30).collect();
            format!("cannot read the rule at: {}", py_repr(&s))
        };
        let r = &text[start..];
        if let Some(body) = r.strip_prefix('"') {
            // "..." with \x escapes inside
            let mut end = None;
            let mut esc = false;
            for (k, c) in body.char_indices() {
                if esc {
                    esc = false;
                } else if c == '\\' {
                    esc = true;
                } else if c == '"' {
                    end = Some(k);
                    break;
                }
            }
            let Some(k) = end else {
                return Err(fail());
            };
            out.push(Tok::Term(body[..k].replace("\\\"", "\"")));
            i = start + 1 + k + 1;
            continue;
        }
        if let Some(op) = OPS
            .iter()
            .find(|op| r.starts_with(**op) && (**op != "." || none_or_ws(r[1..].chars().next())))
        {
            out.push(Tok::Op(op));
            i = start + op.len();
            continue;
        }
        if r.starts_with('[') || r.starts_with(']') {
            out.push(Tok::Op(if r.starts_with('[') { "[" } else { "]" }));
            i = start + 1;
            continue;
        }
        // a bare term: the shortest run of allowed characters at whose end a term may end
        let mut end = None;
        for (k, c) in r.char_indices() {
            if c.is_whitespace() || matches!(c, '(' | ')' | ',' | '"' | '[' | ']') {
                break;
            }
            let after = k + c.len_utf8();
            if term_ends(&r[after..]) {
                end = Some(after);
                break;
            }
        }
        let Some(k) = end else {
            return Err(fail());
        };
        out.push(Tok::Term(r[..k].to_string()));
        i = start + k;
    }
    Ok(out)
}

/// Python's repr of a str, for error messages.
fn py_repr(s: &str) -> String {
    if s.contains('\'') && !s.contains('"') {
        format!("\"{s}\"")
    } else {
        format!("'{}'", s.replace('\\', "\\\\").replace('\'', "\\'"))
    }
}

fn tok_text(t: &Tok) -> String {
    match t {
        Tok::Term(s) => s.clone(),
        Tok::Op(o) => o.to_string(),
    }
}

type Tests = Vec<(String, String, String)>;

fn atoms(tok: &[Tok]) -> Result<(Vec<Atom>, Tests), String> {
    let mut atoms = Vec::new();
    let mut tests = Vec::new();
    let mut i = 0;
    let term = |k: usize| match tok.get(k) {
        Some(Tok::Term(s)) => Some(s.clone()),
        _ => None,
    };
    let op = |k: usize, o: &str| matches!(tok.get(k), Some(Tok::Op(x)) if *x == o);
    while i < tok.len() {
        let Some(head) = term(i) else {
            return Err(format!(
                "expected an atom, found {}",
                py_repr(&tok_text(&tok[i]))
            ));
        };
        if op(i + 1, "(") {
            match (term(i + 2), op(i + 3, ","), term(i + 4), op(i + 5, ")")) {
                (Some(s), true, Some(o), true) => atoms.push(Atom::new(&head, &s, &o)),
                _ => return Err(format!("atom {head}(...) must have exactly two arguments")),
            }
            i += 6;
        } else if (op(i + 1, "!=") || op(i + 1, "==")) && term(i + 2).is_some() {
            let o = if op(i + 1, "!=") { "!=" } else { "==" };
            tests.push((head, o.to_string(), term(i + 2).unwrap_or_default()));
            i += 3;
        } else {
            return Err(format!(
                "expected predicate(subject, object) or a test, found {}",
                py_repr(&head)
            ));
        }
        if op(i, ",") {
            i += 1;
        }
    }
    Ok((atoms, tests))
}

/// One rule, `head :- body.` or `body -> head.`, with an optional `[name]` in front.
pub fn parse_rule(text: &str, name: &str) -> Result<Rule, String> {
    let mut tok = tokens(text.trim())?;
    let mut name = name.to_string();
    if tok.first() == Some(&Tok::Op("[")) {
        if tok.len() < 3 || tok[2] != Tok::Op("]") {
            return Err("a rule name is written [name] in front of the rule".into());
        }
        name = tok_text(&tok[1]);
        tok.drain(..3);
    }
    if tok.last() == Some(&Tok::Op(".")) {
        tok.pop();
    }
    let arrows: Vec<usize> = tok
        .iter()
        .enumerate()
        .filter(|(_, t)| matches!(t, Tok::Op(o) if [":-", "<-", "←", "->", "→"].contains(o)))
        .map(|(k, _)| k)
        .collect();
    if arrows.len() != 1 {
        return Err("a rule has exactly one ':-' (head :- body) or '->' (body -> head)".into());
    }
    let k = arrows[0];
    let (mut left, mut ltests) = atoms(&tok[..k])?;
    let (mut right, mut rtests) = atoms(&tok[k + 1..])?;
    if matches!(tok[k], Tok::Op("->") | Tok::Op("→")) {
        std::mem::swap(&mut left, &mut right);
        std::mem::swap(&mut ltests, &mut rtests);
    }
    if !ltests.is_empty() {
        return Err("tests (!=, ==) go in the body, not the head".into());
    }
    if left.is_empty() {
        return Err("a rule needs at least one head atom".into());
    }
    Rule::new(left, right, rtests, &name)
}

fn strip_quotes(t: &str) -> &str {
    if t.len() >= 2 && t.starts_with('"') && t.ends_with('"') {
        &t[1..t.len() - 1]
    } else {
        t
    }
}

/// `chain p := p1 o p2 o ... o pn` (or `p := ...`): the rule it stands for.
pub fn parse_chain(text: &str) -> Result<Rule, String> {
    let mut body = text.trim();
    if let Some(b) = body.strip_prefix("chain ") {
        body = b;
    }
    let Some((head, rest)) = body.split_once(":=") else {
        return Err("a property chain is written: chain p := p1 o p2 o ... o pn".into());
    };
    let p = strip_quotes(head.trim());
    let links: Vec<String> = split_links(rest.trim())
        .into_iter()
        .map(|x| strip_quotes(x.trim()).to_string())
        .filter(|x| !x.is_empty())
        .collect();
    if links.len() < 2 {
        return Err("a property chain needs at least two properties".into());
    }
    chain_rule(p, &links)
}

/// re.split(r"\s+o\s+|∘", text).
fn split_links(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut from = 0;
    let mut i = 0;
    let b = text.as_bytes();
    while i < text.len() {
        if text[i..].starts_with('∘') {
            out.push(&text[from..i]);
            i += '∘'.len_utf8();
            from = i;
            continue;
        }
        let c = text[i..].chars().next().unwrap_or(' ');
        if c.is_whitespace() {
            // \s+ o \s+
            let ws1 = text[i..]
                .char_indices()
                .find(|(_, c)| !c.is_whitespace())
                .map_or(text.len() - i, |(k, _)| k);
            let j = i + ws1;
            if j < text.len() && b[j] == b'o' {
                let rest = &text[j + 1..];
                let ws2 = rest
                    .char_indices()
                    .find(|(_, c)| !c.is_whitespace())
                    .map_or(rest.len(), |(k, _)| k);
                if ws2 > 0 {
                    out.push(&text[from..i]);
                    i = j + 1 + ws2;
                    from = i;
                    continue;
                }
            }
        }
        i += c.len_utf8();
    }
    out.push(&text[from..]);
    out
}

/// p ⊒ links[0] ∘ ... ∘ links[-1]; a link written ^q is q's inverse.
pub fn chain_rule(p: &str, links: &[String]) -> Result<Rule, String> {
    let body = links
        .iter()
        .enumerate()
        .map(|(i, q)| {
            let (a, b) = (format!("?x{i}"), format!("?x{}", i + 1));
            match q.strip_prefix('^') {
                Some(inv) => Atom::new(inv, &b, &a),
                None => Atom::new(q, &a, &b),
            }
        })
        .collect();
    let name = format!("chain {p} := {}", links.join(" o "));
    Rule::new(
        vec![Atom::new(p, "?x0", &format!("?x{}", links.len()))],
        body,
        Vec::new(),
        &name,
    )
}

/// Every rule and chain in a rules file: one per line; a rule may go on over following lines
/// until its closing period. `#` starts a comment, except on a line that starts with a quote.
pub fn parse(text: &str) -> Result<Vec<Rule>, String> {
    let mut rules = Vec::new();
    let mut buf = String::new();
    for raw in text.lines() {
        let line = if raw.trim_start().starts_with('"') {
            raw.trim_end().to_string()
        } else {
            raw.split('#').next().unwrap_or("").trim_end().to_string()
        };
        if line.trim().is_empty() {
            continue;
        }
        if buf.is_empty()
            && (line.trim_start().starts_with("chain ")
                || (line.contains(":=") && !line.contains(":-")))
        {
            rules.push(parse_chain(&line)?);
            continue;
        }
        buf = format!("{buf} {}", line.trim()).trim().to_string();
        if buf.ends_with('.') {
            rules.push(parse_rule(&buf, "")?);
            buf.clear();
        }
        if rules.len() > MAX_RULES {
            return Err(format!("more than {MAX_RULES} rules"));
        }
    }
    if !buf.is_empty() {
        let s: String = buf.chars().take(60).collect();
        return Err(format!(
            "unfinished rule (no closing period): {}",
            py_repr(&s)
        ));
    }
    Ok(rules)
}

// -- rule evaluation ------------------------------------------------------------------------------

type Env = HashMap<String, String>;

#[derive(Default)]
struct Index {
    by_p: HashMap<String, HashSet<(String, String)>>,
    by_ps: HashMap<(String, String), HashSet<String>>,
    by_po: HashMap<(String, String), HashSet<String>>,
}

impl Index {
    fn add(&mut self, t: &Triple) {
        let (s, p, o) = t;
        self.by_p
            .entry(p.clone())
            .or_default()
            .insert((s.clone(), o.clone()));
        self.by_ps
            .entry((p.clone(), s.clone()))
            .or_default()
            .insert(o.clone());
        self.by_po
            .entry((p.clone(), o.clone()))
            .or_default()
            .insert(s.clone());
    }

    fn match_atom(&self, a: &Atom, env: &Env) -> Vec<Env> {
        let val = |t: &String| -> String {
            if is_var(t) {
                env.get(t).cloned().unwrap_or_else(|| t.clone())
            } else {
                t.clone()
            }
        };
        let (p, s, o) = (val(&a.p), val(&a.s), val(&a.o));
        let with = |pairs: &[(&String, &String)]| {
            let mut e = env.clone();
            for (k, v) in pairs {
                e.insert((*k).clone(), (*v).clone());
            }
            e
        };
        if is_var(&p) {
            // a variable predicate: every predicate
            let mut out = Vec::new();
            for (pp, pairs) in &self.by_p {
                for (ss, oo) in pairs {
                    if let Some(e) = bind(env, [&a.p, &a.s, &a.o], [pp, ss, oo]) {
                        out.push(e);
                    }
                }
            }
            return out;
        }
        if !is_var(&s) && !is_var(&o) {
            let hit = self
                .by_ps
                .get(&(p.clone(), s.clone()))
                .is_some_and(|x| x.contains(&o));
            return if hit { vec![env.clone()] } else { Vec::new() };
        }
        if !is_var(&s) {
            return self
                .by_ps
                .get(&(p, s))
                .map(|x| x.iter().map(|v| with(&[(&o, v)])).collect())
                .unwrap_or_default();
        }
        if !is_var(&o) {
            return self
                .by_po
                .get(&(p, o))
                .map(|x| x.iter().map(|v| with(&[(&s, v)])).collect())
                .unwrap_or_default();
        }
        let Some(pairs) = self.by_p.get(&p) else {
            return Vec::new();
        };
        if s == o {
            return pairs
                .iter()
                .filter(|(x, y)| x == y)
                .map(|(x, _)| with(&[(&s, x)]))
                .collect();
        }
        pairs
            .iter()
            .map(|(x, y)| with(&[(&s, x), (&o, y)]))
            .collect()
    }
}

fn bind(env: &Env, pattern: [&String; 3], values: [&String; 3]) -> Option<Env> {
    let mut e = env.clone();
    for (k, v) in pattern.into_iter().zip(values) {
        if is_var(k) {
            match e.get(k) {
                Some(have) if have != v => return None,
                _ => {
                    e.insert(k.clone(), v.clone());
                }
            }
        } else if k != v {
            return None;
        }
    }
    Some(e)
}

fn ground(a: &Atom, env: &Env) -> Triple {
    let g = |t: &String| env.get(t).cloned().unwrap_or_else(|| t.clone());
    (g(&a.s), g(&a.p), g(&a.o))
}

fn tests_hold(tests: &[(String, String, String)], env: &Env) -> bool {
    tests.iter().all(|(l, op, r)| {
        let x = env.get(l).unwrap_or(l);
        let y = env.get(r).unwrap_or(r);
        !((op == "!=" && x == y) || (op == "==" && x != y))
    })
}

/// What a rule derived: the rule's name and the premises it came from first.
pub type Why = HashMap<Triple, (String, Vec<Triple>)>;

/// The semi-naive fixpoint of `rules` over `facts` (extended in place). `delta`: the facts new
/// since the last evaluation. Returns the facts derived here and why each was.
pub fn evaluate(
    rules: &[Rule],
    facts: &mut HashSet<Triple>,
    delta: HashSet<Triple>,
) -> (HashSet<Triple>, Why) {
    let mut idx = Index::default();
    for t in facts.iter() {
        idx.add(t);
    }
    let mut new_all = HashSet::new();
    let mut why = Why::new();
    let mut delta = delta;
    let mut rounds = 0;
    while !delta.is_empty() && rounds < MAX_ROUNDS {
        rounds += 1;
        let mut didx = Index::default();
        for t in &delta {
            didx.add(t);
        }
        let mut found: HashSet<Triple> = HashSet::new();
        for r in rules {
            for (i, first) in r.body.iter().enumerate() {
                // the atom matched against the delta
                let mut envs = didx.match_atom(first, &Env::new());
                for (j, a) in r.body.iter().enumerate() {
                    if j == i || envs.is_empty() {
                        continue;
                    }
                    envs = envs.iter().flat_map(|e| idx.match_atom(a, e)).collect();
                }
                for env in &envs {
                    if !tests_hold(&r.tests, env) {
                        continue;
                    }
                    for h in &r.head {
                        let t = ground(h, env);
                        if is_var(&t.0) || is_var(&t.1) || is_var(&t.2) {
                            continue;
                        }
                        if facts.contains(&t) || found.contains(&t) {
                            continue;
                        }
                        why.insert(
                            t.clone(),
                            (r.label(), r.body.iter().map(|a| ground(a, env)).collect()),
                        );
                        found.insert(t);
                    }
                }
            }
        }
        for t in &found {
            facts.insert(t.clone());
            idx.add(t);
        }
        new_all.extend(found.iter().cloned());
        delta = found;
    }
    (new_all, why)
}

// -- the axioms -----------------------------------------------------------------------------------

/// The schema part of the facts: class and property hierarchies, property kinds, and rules.
#[derive(Debug, Default, Clone)]
pub struct TBox {
    sub: HashMap<String, HashSet<String>>,
    subprop: HashMap<String, HashSet<String>>,
    domain: HashMap<String, HashSet<String>>,
    range: HashMap<String, HashSet<String>>,
    inverse: HashMap<String, HashSet<String>>,
    transitive: HashSet<String>,
    symmetric: HashSet<String>,
    disjoint: HashSet<(String, String)>,
    pub rules: Vec<Rule>,
}

fn add_to(m: &mut HashMap<String, HashSet<String>>, k: &str, v: &str) {
    m.entry(k.to_string()).or_default().insert(v.to_string());
}

fn closure(graph: &HashMap<String, HashSet<String>>, start: &str) -> HashSet<String> {
    let mut seen = HashSet::new();
    let mut todo = VecDeque::from([start.to_string()]);
    while let Some(c) = todo.pop_front() {
        if let Some(next) = graph.get(&c) {
            for n in next {
                if seen.insert(n.clone()) {
                    todo.push_back(n.clone());
                }
            }
        }
    }
    seen.remove(start);
    seen
}

impl TBox {
    /// Absorbs a schema triple; false when it is not one.
    pub fn add(&mut self, s: &str, p: &str, o: &str) -> bool {
        match p {
            SUBCLASS => add_to(&mut self.sub, s, o),
            EQUIV => {
                add_to(&mut self.sub, s, o);
                add_to(&mut self.sub, o, s);
            }
            SUBPROP => add_to(&mut self.subprop, s, o),
            DOMAIN => add_to(&mut self.domain, s, o),
            RANGE => add_to(&mut self.range, s, o),
            INVERSE => {
                add_to(&mut self.inverse, s, o);
                add_to(&mut self.inverse, o, s);
            }
            DISJOINT => {
                let pair = if s <= o { (s, o) } else { (o, s) };
                self.disjoint
                    .insert((pair.0.to_string(), pair.1.to_string()));
            }
            RDF_TYPE if o == TRANSITIVE => {
                self.transitive.insert(s.to_string());
            }
            RDF_TYPE if o == SYMMETRIC => {
                self.symmetric.insert(s.to_string());
            }
            _ => return false,
        }
        true
    }

    /// Rules and chains in rules.py's syntax; how many were added.
    pub fn add_rules(&mut self, text: &str) -> Result<usize, String> {
        let rs = parse(text)?;
        let n = rs.len();
        self.rules.extend(rs);
        Ok(n)
    }

    pub fn supers(&self, cls: &str) -> HashSet<String> {
        closure(&self.sub, cls)
    }

    pub fn superprops(&self, prop: &str) -> HashSet<String> {
        closure(&self.subprop, prop)
    }
}

pub struct Reasoner {
    pub tbox: TBox,
    /// fact -> (rule, premises), for the facts a rule derived
    pub why: Why,
}

impl Reasoner {
    /// Schema split from data: (reasoner, the data triples). Property typing stays visible in
    /// the data too.
    pub fn from_triples(triples: &[Triple]) -> (Reasoner, Vec<Triple>) {
        let mut tbox = TBox::default();
        let mut abox = Vec::new();
        for t in triples {
            if !tbox.add(&t.0, &t.1, &t.2) || t.1 == RDF_TYPE {
                abox.push(t.clone());
            }
        }
        (
            Reasoner {
                tbox,
                why: Why::new(),
            },
            abox,
        )
    }

    /// Forward-chains to a fixpoint: (every fact, the ones inferred).
    pub fn materialize(&mut self, abox: &[Triple]) -> (HashSet<Triple>, HashSet<Triple>) {
        let mut facts: HashSet<Triple> = abox.iter().cloned().collect();
        // the class hierarchy's closure is materialized too
        let classes: Vec<String> = self.tbox.sub.keys().cloned().collect();
        for c in classes {
            for s in self.tbox.supers(&c) {
                facts.insert((c.clone(), SUBCLASS.to_string(), s));
            }
        }
        let base = facts.clone();
        let mut by_pred: HashMap<String, HashSet<(String, String)>> = HashMap::new();
        for (s, p, o) in &facts {
            if p != RDF_TYPE {
                by_pred
                    .entry(p.clone())
                    .or_default()
                    .insert((s.clone(), o.clone()));
            }
        }
        let mut delta: VecDeque<Triple> = facts.iter().cloned().collect();
        let mut unruled: HashSet<Triple> = facts.clone();
        loop {
            while let Some((s, p, o)) = delta.pop_front() {
                let tb = &self.tbox;
                let mut new: Vec<Triple> = Vec::new();
                if p == RDF_TYPE {
                    for sup in tb.supers(&o) {
                        new.push((s.clone(), RDF_TYPE.into(), sup));
                    }
                } else if !SCHEMA_PREDICATES.contains(&p.as_str()) {
                    for sp in tb.superprops(&p) {
                        new.push((s.clone(), sp, o.clone()));
                    }
                    for d in tb.domain.get(&p).into_iter().flatten() {
                        new.push((s.clone(), RDF_TYPE.into(), d.clone()));
                    }
                    for r in tb.range.get(&p).into_iter().flatten() {
                        new.push((o.clone(), RDF_TYPE.into(), r.clone()));
                    }
                    for inv in tb.inverse.get(&p).into_iter().flatten() {
                        new.push((o.clone(), inv.clone(), s.clone()));
                    }
                    if tb.symmetric.contains(&p) {
                        new.push((o.clone(), p.clone(), s.clone()));
                    }
                    if tb.transitive.contains(&p) {
                        if let Some(pairs) = by_pred.get(&p) {
                            for (s2, o2) in pairs {
                                if *s2 == o {
                                    new.push((s.clone(), p.clone(), o2.clone()));
                                }
                            }
                            for (s0, o0) in pairs {
                                if *o0 == s {
                                    new.push((s0.clone(), p.clone(), o.clone()));
                                }
                            }
                        }
                    }
                }
                for t in new {
                    if facts.insert(t.clone()) {
                        if t.1 != RDF_TYPE {
                            by_pred
                                .entry(t.1.clone())
                                .or_default()
                                .insert((t.0.clone(), t.2.clone()));
                        }
                        unruled.insert(t.clone());
                        delta.push_back(t);
                    }
                }
            }
            if self.tbox.rules.is_empty() || unruled.is_empty() {
                break;
            }
            // rules and chains on what is new since they last ran; what they derive goes back
            // through the axioms, and round again, until nothing new follows
            let (derived, why) =
                evaluate(&self.tbox.rules, &mut facts, std::mem::take(&mut unruled));
            self.why.extend(why);
            for t in derived {
                if t.1 != RDF_TYPE {
                    by_pred
                        .entry(t.1.clone())
                        .or_default()
                        .insert((t.0.clone(), t.2.clone()));
                }
                delta.push_back(t);
            }
            if delta.is_empty() {
                break;
            }
        }
        let inferred = facts.difference(&base).cloned().collect();
        (facts, inferred)
    }

    /// Individuals in two disjoint classes.
    pub fn clashes(&self, facts: &HashSet<Triple>) -> Vec<Clash> {
        let mut types: HashMap<&String, HashSet<&String>> = HashMap::new();
        for (s, p, o) in facts {
            if p == RDF_TYPE {
                types.entry(s).or_default().insert(o);
            }
        }
        let mut out = Vec::new();
        for (ind, ts) in &types {
            for (a, b) in &self.tbox.disjoint {
                if ts.contains(a) && ts.contains(b) {
                    out.push(((*ind).clone(), [a.clone(), b.clone()]));
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(ts: &[(&str, &str, &str)]) -> Vec<Triple> {
        ts.iter().map(|(s, p, o)| triple(s, p, o)).collect()
    }

    #[test]
    fn rdfs_and_owl_axioms_materialize() {
        let all = set(&[
            (":Human", SUBCLASS, ":Mammal"),
            (":Mammal", SUBCLASS, ":Animal"),
            (":ancestorOf", RDF_TYPE, TRANSITIVE),
            (":parentOf", SUBPROP, ":ancestorOf"),
            (":marriedTo", RDF_TYPE, SYMMETRIC),
            (":knows", DOMAIN, ":Human"),
            (":Socrates", RDF_TYPE, ":Human"),
            (":Sophroniscus", ":parentOf", ":Socrates"),
            (":Socrates", ":parentOf", ":Lamprocles"),
            (":Socrates", ":marriedTo", ":Xanthippe"),
            (":Plato", ":knows", ":Greek"),
        ]);
        let (mut r, abox) = Reasoner::from_triples(&all);
        let (full, inferred) = r.materialize(&abox);
        // the class hierarchy's closure is among the facts, as given (reasoner.py's too)
        assert!(full.contains(&triple(":Human", SUBCLASS, ":Animal")));
        for t in [
            (":Socrates", RDF_TYPE, ":Animal"),
            (":Sophroniscus", ":ancestorOf", ":Lamprocles"),
            (":Xanthippe", ":marriedTo", ":Socrates"),
            (":Plato", RDF_TYPE, ":Human"),
            (":Plato", RDF_TYPE, ":Mammal"),
        ] {
            assert!(inferred.contains(&triple(t.0, t.1, t.2)), "{t:?}");
        }
    }

    #[test]
    fn rules_derive_with_their_premises_and_disjoint_classes_clash() {
        let mut all = set(&[
            ("imatinib", "inhibits", "kit"),
            ("kit", "mutated_in", "gist"),
            ("a", DISJOINT, "b"),
            ("x", RDF_TYPE, "a"),
            ("x", RDF_TYPE, "b"),
        ]);
        all.push(triple("y", "part of", "z"));
        let (mut r, abox) = Reasoner::from_triples(&all);
        r.tbox
            .add_rules(
                "# comment\n[cand] candidate_for(?d, ?t) :- inhibits(?d, ?g), mutated_in(?g, ?t).\n\
                 chain grand := parentOf o parentOf\n",
            )
            .unwrap();
        let (full, inferred) = r.materialize(&abox);
        let t = triple("imatinib", "candidate_for", "gist");
        assert!(inferred.contains(&t));
        let (rule, prem) = &r.why[&t];
        assert_eq!(rule, "cand");
        assert_eq!(
            prem,
            &vec![
                triple("imatinib", "inhibits", "kit"),
                triple("kit", "mutated_in", "gist")
            ]
        );
        let c = r.clashes(&full);
        assert_eq!(
            c,
            vec![("x".to_string(), ["a".to_string(), "b".to_string()])]
        );
    }

    #[test]
    fn the_rule_syntax_and_its_errors() {
        let r = parse_rule("body(?x, ?y), ?x != ?y -> \"part of\"(?y, ?x).", "").unwrap();
        assert_eq!(r.head, vec![Atom::new("part of", "?y", "?x")]);
        assert_eq!(r.tests, vec![("?x".into(), "!=".into(), "?y".into())]);
        assert_eq!(r.text(), "\"part of\"(?y, ?x) :- body(?x, ?y), ?x != ?y.");
        let c = parse_chain("chain uncle := ^childOf o brotherOf").unwrap();
        assert_eq!(c.body[0], Atom::new("childOf", "?x1", "?x0"));
        assert_eq!(c.name, "chain uncle := ^childOf o brotherOf");
        assert_eq!(parse("p := a ∘ b").unwrap()[0].body.len(), 2);
        for (bad, why) in [
            ("a(?x, ?y) :- .", "empty body"),
            ("a(?x, ?z) :- b(?x, ?y).", "?z not bound"),
            ("a(?x) :- b(?x, ?y).", "exactly two arguments"),
            ("a(?x, ?y) b(?x, ?y).", "exactly one ':-'"),
            ("a(?x, ?y), ?x != ?y :- b(?x, ?y).", "go in the body"),
        ] {
            let e = parse_rule(bad, "").unwrap_err();
            assert!(e.contains(why), "{bad}: {e}");
        }
        assert!(parse("a(?x, ?y) :- b(?x, ?y)")
            .unwrap_err()
            .contains("unfinished rule"));
        assert!(parse_chain("chain p := q")
            .unwrap_err()
            .contains("two properties"));
        // a period inside a term is part of it; one before whitespace ends the rule
        let r = parse_rule("ex:a.b(?x, ?y) :- c(?x, ?y).", "").unwrap();
        assert_eq!(r.head[0].p, "ex:a.b");
    }
}
