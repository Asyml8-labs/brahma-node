// SPDX-License-Identifier: LicenseRef-Brahma-Commercial
//! The W3C suites, vendored under testdata/ (see W3C-TESTS-LICENSE.md there): the RDFC-1.0
//! evaluation tests, the JSON-LD toRdf tests from their expanded form, and the Data Integrity
//! intermediate vectors.

use super::{canonicalize, rdf, Error, Quad, Term, RDF, XSD};
use serde_json::Value;
use sha2::{Digest, Sha256};

const RDFC10: &[u8] = include_bytes!("testdata/rdfc10-suite.json.zz");
const TORDF: &[u8] = include_bytes!("testdata/torfd-suite.json.zz");
const DI: &[u8] = include_bytes!("testdata/di-vectors.json.zz");

// -- a small N-Quads parser ---------------------------------------------------------------------

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
}

impl Parser<'_> {
    fn ws(&mut self) {
        while self.i < self.s.len() && matches!(self.s[self.i], b' ' | b'\t') {
            self.i += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.s.get(self.i).copied()
    }

    fn expect(&mut self, c: u8) -> Result<(), String> {
        if self.peek() == Some(c) {
            self.i += 1;
            Ok(())
        } else {
            Err(format!("expected '{}' at {}", c as char, self.i))
        }
    }

    /// The text up to (not including) the first byte in `stop`.
    fn until(&mut self, stop: &[u8]) -> &str {
        let start = self.i;
        while self.i < self.s.len() && !stop.contains(&self.s[self.i]) {
            self.i += 1;
        }
        std::str::from_utf8(&self.s[start..self.i]).unwrap()
    }

    fn hex(&mut self, n: usize) -> Result<char, String> {
        let h = std::str::from_utf8(&self.s[self.i..self.i + n]).map_err(|e| e.to_string())?;
        self.i += n;
        u32::from_str_radix(h, 16)
            .ok()
            .and_then(char::from_u32)
            .ok_or(format!("bad \\u escape {h}"))
    }

    /// The body of <...> or "...", unescaped, up to `end`.
    fn escaped(&mut self, end: u8) -> Result<String, String> {
        let mut out = String::new();
        loop {
            let chunk = self.until(&[end, b'\\']).to_string();
            out.push_str(&chunk);
            match self.peek() {
                Some(c) if c == end => {
                    self.i += 1;
                    return Ok(out);
                }
                Some(b'\\') => {
                    self.i += 1;
                    let c = self.peek().ok_or("dangling escape")?;
                    self.i += 1;
                    out.push(match c {
                        b't' => '\t',
                        b'b' => '\u{8}',
                        b'n' => '\n',
                        b'r' => '\r',
                        b'f' => '\u{c}',
                        b'"' => '"',
                        b'\'' => '\'',
                        b'\\' => '\\',
                        b'u' => self.hex(4)?,
                        b'U' => self.hex(8)?,
                        c => return Err(format!("bad escape \\{}", c as char)),
                    });
                }
                _ => return Err("unterminated term".into()),
            }
        }
    }

    fn term(&mut self) -> Result<Term, String> {
        self.ws();
        match self.peek() {
            Some(b'<') => {
                self.i += 1;
                Ok(Term::Iri(self.escaped(b'>')?))
            }
            Some(b'_') => {
                self.i += 1;
                self.expect(b':')?;
                let label = self.until(b" \t.").to_string();
                // A label may contain dots, but not end with one.
                let label = match label.strip_suffix('.') {
                    Some(l) => {
                        self.i -= 1;
                        l.to_string()
                    }
                    None => label,
                };
                Ok(Term::Blank(label))
            }
            Some(b'"') => {
                self.i += 1;
                let value = self.escaped(b'"')?;
                match self.peek() {
                    Some(b'@') => {
                        self.i += 1;
                        let lang = self.until(b" \t").to_string();
                        Ok(Term::Literal {
                            value,
                            datatype: format!("{RDF}langString"),
                            lang: Some(lang),
                        })
                    }
                    Some(b'^') => {
                        self.expect(b'^')?;
                        self.expect(b'^')?;
                        self.expect(b'<')?;
                        Ok(Term::Literal {
                            value,
                            datatype: self.escaped(b'>')?,
                            lang: None,
                        })
                    }
                    _ => Ok(Term::Literal {
                        value,
                        datatype: format!("{XSD}string"),
                        lang: None,
                    }),
                }
            }
            c => Err(format!("unexpected {:?} at {}", c.map(char::from), self.i)),
        }
    }
}

/// Parses N-Quads; comments and blank lines are skipped.
fn parse_nquads(text: &str) -> Vec<Quad> {
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut p = Parser {
            s: line.as_bytes(),
            i: 0,
        };
        let parse = |p: &mut Parser| -> Result<Quad, String> {
            let s = p.term()?;
            let pr = p.term()?;
            let o = p.term()?;
            p.ws();
            let g = if p.peek() == Some(b'.') {
                None
            } else {
                Some(p.term()?)
            };
            p.ws();
            p.expect(b'.')?;
            p.ws();
            if !matches!(p.peek(), None | Some(b'#')) {
                return Err("trailing text".into());
            }
            Ok(Quad { s, p: pr, o, g })
        };
        match parse(&mut p) {
            Ok(q) => out.push(q),
            Err(e) => panic!("N-Quads line {}: {e}: {line}", n + 1),
        }
    }
    out
}

fn suite(zz: &[u8]) -> Vec<Value> {
    super::vendored(zz).as_array().unwrap().clone()
}

// -- RDFC-1.0 -----------------------------------------------------------------------------------

#[test]
fn rdfc10_suite() {
    let tests = suite(RDFC10);
    let mut failures = Vec::new();
    for t in &tests {
        let id = t["id"].as_str().unwrap();
        let input = parse_nquads(t["input_nq"].as_str().unwrap());
        let got = canonicalize(&input);
        match (t.get("expected_nq").and_then(Value::as_str), got) {
            (Some(want), Ok(got)) if got == want => {}
            (None, Err(Error::Tangled)) => {}
            (want, got) => failures.push(format!("{id}: want {want:?}\n  got {got:?}")),
        }
    }
    assert!(tests.len() >= 64, "only {} RDFC-1.0 tests", tests.len());
    assert!(
        failures.is_empty(),
        "{} failed:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn nquads_round_trip_through_the_parser() {
    let text = "<http://a.example/s> <http://a.example/p> \"x\\ty\\u00E9\\U0001F600\\\"\"@en-GB <http://a.example/g> .\n";
    let q = parse_nquads(text);
    assert_eq!(
        q[0].o,
        Term::Literal {
            value: "x\ty\u{e9}\u{1f600}\"".into(),
            datatype: format!("{RDF}langString"),
            lang: Some("en-GB".into()),
        }
    );
    assert_eq!(q[0].nquad(), "<http://a.example/s> <http://a.example/p> \"x\\ty\u{e9}\u{1f600}\\\"\"@en-GB <http://a.example/g> .\n");
}

#[test]
fn duplicate_quads_count_once() {
    let text = "_:x <http://a.example/p> _:y .\n_:x <http://a.example/p> _:y .\n_:y <http://a.example/q> \"1\" .\n";
    assert_eq!(
        canonicalize(&parse_nquads(text)).unwrap(),
        "_:c14n0 <http://a.example/q> \"1\" .\n_:c14n1 <http://a.example/p> _:c14n0 .\n"
    );
}

// -- JSON-LD toRdf ------------------------------------------------------------------------------

#[test]
fn tordf_suite() {
    let tests = suite(TORDF);
    let mut failures = Vec::new();
    for t in &tests {
        let id = t["id"].as_str().unwrap();
        let got = canonicalize(&rdf::to_rdf(&t["expanded"]));
        let want = canonicalize(&parse_nquads(t["expected_nq"].as_str().unwrap()));
        if got != want {
            failures.push(format!("{id}:\n want {want:?}\n  got {got:?}"));
        }
    }
    assert!(tests.len() >= 300, "only {} toRdf tests", tests.len());
    assert!(
        failures.is_empty(),
        "{} failed:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn tordf_literals() {
    let doc: Value = serde_json::from_str(
        r#"[{"@id": "http://a.example/s", "http://a.example/p": [
            {"@value": 1.1}, {"@value": 1e21}, {"@value": 5.0}, {"@value": 7},
            {"@value": 3, "@type": "http://www.w3.org/2001/XMLSchema#double"},
            {"@value": true}, {"@value": "x", "@language": "en", "@direction": "ltr"},
            {"@value": "x", "@direction": "rtl"}, {"@value": "x", "@language": "a b"},
            {"@value": {"b": [1.0, 1e-7], "a": null}, "@type": "@json"}
        ]}]"#,
    )
    .unwrap();
    let got: Vec<String> = rdf::to_rdf(&doc).iter().map(|q| q.o.nt()).collect();
    assert_eq!(
        got,
        [
            "\"1.1E0\"^^<http://www.w3.org/2001/XMLSchema#double>",
            "\"1.0E21\"^^<http://www.w3.org/2001/XMLSchema#double>",
            "\"5\"^^<http://www.w3.org/2001/XMLSchema#integer>",
            "\"7\"^^<http://www.w3.org/2001/XMLSchema#integer>",
            "\"3.0E0\"^^<http://www.w3.org/2001/XMLSchema#double>",
            "\"true\"^^<http://www.w3.org/2001/XMLSchema#boolean>",
            "\"x\"@en",
            "\"x\"",
            "\"{\\\"a\\\":null,\\\"b\\\":[1,1e-7]}\"^^<http://www.w3.org/1999/02/22-rdf-syntax-ns#JSON>",
        ]
    );
}

// -- Data Integrity vectors ---------------------------------------------------------------------

/// A deterministic shuffle (xorshift), so a failure reproduces.
fn shuffle<T>(v: &mut [T], mut seed: u64) {
    for i in (1..v.len()).rev() {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        v.swap(i, (seed % (i as u64 + 1)) as usize);
    }
}

#[test]
fn data_integrity_vectors() {
    let tests = suite(DI);
    assert_eq!(tests.len(), 8);
    for (n, t) in tests.iter().enumerate() {
        let id = t["id"].as_str().unwrap();
        let canon = t["canon_nq"].as_str().unwrap();
        assert_eq!(
            hex::encode(Sha256::digest(canon.as_bytes())),
            t["sha256"].as_str().unwrap(),
            "{id}"
        );
        let mut quads = parse_nquads(canon);
        let relabel = |t: &Term| match t {
            Term::Blank(b) => Term::Blank(format!(
                "q{}x",
                b.len() * 7 + b.as_bytes()[b.len() - 1] as usize
            )),
            t => t.clone(),
        };
        for q in &mut quads {
            q.s = relabel(&q.s);
            q.o = relabel(&q.o);
            q.g = q.g.as_ref().map(relabel);
        }
        for seed in 1..6u64 {
            shuffle(&mut quads, seed * 0x9e37_79b9 + n as u64);
            assert_eq!(canonicalize(&quads).unwrap(), canon, "{id}");
        }
    }
}
