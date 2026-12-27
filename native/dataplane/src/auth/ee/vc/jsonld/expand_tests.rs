// SPDX-License-Identifier: LicenseRef-Brahma-Commercial
//! The W3C JSON-LD 1.1 expand suite (vendored in testdata/expand-suite.json.zz, see
//! testdata/W3C-TESTS-LICENSE.md), and safe mode on a signed credential.

use super::super::{bundled, expand, Error, Options};
use serde_json::{json, Value};

const SUITE: &[u8] = include_bytes!("testdata/expand-suite.json.zz");

/// JSON-LD equality: arrays are unordered except under @list (and inside @value).
fn same(a: &Value, b: &Value, ordered: bool) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => x.as_f64() == y.as_f64(),
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len()
                && x.iter().all(|(k, v)| {
                    y.get(k).is_some_and(|w| {
                        if k == "@value" {
                            v == w || same(v, w, true)
                        } else {
                            same(v, w, k == "@list")
                        }
                    })
                })
        }
        (Value::Array(x), Value::Array(y)) => {
            if x.len() != y.len() {
                return false;
            }
            if ordered {
                return x.iter().zip(y).all(|(v, w)| same(v, w, false));
            }
            let mut used = vec![false; y.len()];
            x.iter().all(
                |v| match (0..y.len()).find(|&i| !used[i] && same(v, &y[i], false)) {
                    Some(i) => {
                        used[i] = true;
                        true
                    }
                    None => false,
                },
            )
        }
        _ => a == b,
    }
}

fn code(e: &Error) -> String {
    match e {
        Error::UnknownContext(_) => "loading remote context failed".to_string(),
        Error::Invalid(m) => m.split(':').next().unwrap_or_default().to_string(),
        other => other.to_string(),
    }
}

#[test]
fn w3c_expand_suite() {
    let suite: Value = super::super::vendored(SUITE);
    let prefix = suite["prefix"].as_str().unwrap();
    let files = suite["files"].as_object().unwrap();
    let load = |url: &str| -> Option<Value> {
        url.strip_prefix(prefix)
            .and_then(|path| files.get(path))
            .cloned()
    };
    let tests = suite["tests"].as_array().unwrap();
    let mut failures = Vec::new();
    for t in tests {
        let id = t["id"].as_str().unwrap();
        let input = &files[t["input"].as_str().unwrap()];
        let opts = Options {
            base: t["base"].as_str().map(str::to_string),
            safe: false,
            expand_context: t
                .get("expandContext")
                .and_then(Value::as_str)
                .map(|p| files[p].clone()),
        };
        let got = expand(input, &load, &opts);
        match (t.get("expect"), t.get("error"), got) {
            (Some(want), _, Ok(got)) => {
                if !same(&got, want, false) {
                    failures.push(format!("{id}: got {got}, want {want}"));
                }
            }
            (Some(_), _, Err(e)) => failures.push(format!("{id}: unexpected error {e}")),
            (None, Some(want), Ok(got)) => {
                failures.push(format!("{id}: want error {want}, got {got}"))
            }
            (None, Some(want), Err(e)) => {
                if code(&e) != want.as_str().unwrap() {
                    failures.push(format!("{id}: want error {want}, got {e}"));
                }
            }
            (None, None, _) => failures.push(format!("{id}: no expectation")),
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} failed:\n{}",
        failures.len(),
        tests.len(),
        failures.join("\n")
    );
}

/// The vc-di-eddsa test vector (eddsa-rdfc-2022 signedDataInt.json).
fn signed_credential() -> Value {
    json!({
      "@context": [
        "https://www.w3.org/ns/credentials/v2",
        "https://www.w3.org/ns/credentials/examples/v2"
      ],
      "id": "urn:uuid:58172aac-d8ba-11ed-83dd-0b3aef56cc33",
      "type": [
        "VerifiableCredential",
        "AlumniCredential"
      ],
      "name": "Alumni Credential",
      "description": "A minimum viable example of an Alumni Credential.",
      "issuer": "https://vc.example/issuers/5678",
      "validFrom": "2023-01-01T00:00:00Z",
      "credentialSubject": {
        "id": "did:example:abcdefgh",
        "alumniOf": "The School of Examples"
      },
      "proof": {
        "type": "DataIntegrityProof",
        "cryptosuite": "eddsa-rdfc-2022",
        "created": "2023-02-24T23:36:38Z",
        "verificationMethod": "did:key:z6MkrJVnaZkeFzdQyMZu1cgjg7k1pZZ6pvBQ7XJPt4swbTQ2#z6MkrJVnaZkeFzdQyMZu1cgjg7k1pZZ6pvBQ7XJPt4swbTQ2",
        "proofPurpose": "assertionMethod",
        "proofValue": "z2YwC8z3ap7yx1nZYCg4L3j3ApHsF8kgPdSb5xoS1VR7vPG3F561B52hYnQF9iseabecm3ijx4K1FBTQsCZahKZme"
      }
    })
}

fn safe() -> Options {
    Options {
        safe: true,
        ..Options::default()
    }
}

#[test]
fn bundled_contexts_expand_a_signed_credential() {
    let out = expand(&signed_credential(), &bundled, &safe()).expect("expands in safe mode");
    let node = &out[0];
    assert_eq!(node["@id"], "urn:uuid:58172aac-d8ba-11ed-83dd-0b3aef56cc33");
    let types = node["@type"].as_array().unwrap();
    assert!(types.contains(&json!(
        "https://www.w3.org/2018/credentials#VerifiableCredential"
    )));
    assert!(types.contains(&json!(
        "https://www.w3.org/ns/credentials/examples#AlumniCredential"
    )));
    assert_eq!(
        node["https://www.w3.org/2018/credentials#issuer"],
        json!([{"@id": "https://vc.example/issuers/5678"}])
    );
    assert_eq!(
        node["https://www.w3.org/2018/credentials#validFrom"],
        json!([{"@value": "2023-01-01T00:00:00Z",
                "@type": "http://www.w3.org/2001/XMLSchema#dateTime"}])
    );
    let proof = &node["https://w3id.org/security#proof"][0]["@graph"][0];
    assert_eq!(
        proof["@type"],
        json!(["https://w3id.org/security#DataIntegrityProof"])
    );
    assert_eq!(
        proof["https://w3id.org/security#cryptosuite"],
        json!([{"@value": "eddsa-rdfc-2022",
                "@type": "https://w3id.org/security#cryptosuiteString"}])
    );
    assert_eq!(
        proof["https://w3id.org/security#proofPurpose"],
        json!([{"@id": "https://w3id.org/security#assertionMethod"}])
    );
}

#[test]
fn safe_mode_refuses_what_would_drop() {
    // credentials v2 maps undefined terms with its @vocab, so check on a bare context.
    let ctx = json!({"name": "http://schema.org/name", "Person": "http://schema.org/Person"});
    let doc = json!({"@context": ctx, "@id": "alice", "name": "Alice"});
    assert_eq!(
        expand(&doc, &bundled, &safe()),
        Err(Error::Undefined("a relative identifier 'alice'".into()))
    );
    let doc = json!({"@context": ctx, "@type": "Robot", "name": "Alice"});
    assert_eq!(
        expand(&doc, &bundled, &safe()),
        Err(Error::Undefined(
            "a type 'Robot' that no context defines".into()
        ))
    );
    let doc = json!({"@context": ctx, "@type": "Person", "name": "Alice", "age": 3});
    assert_eq!(
        expand(&doc, &bundled, &safe()),
        Err(Error::Undefined(
            "a property 'age' that no context defines".into()
        ))
    );
    // The same documents expand per spec with safe mode off.
    let out = expand(&doc, &bundled, &Options::default()).unwrap();
    assert_eq!(
        out,
        json!([{"@type": ["http://schema.org/Person"],
                "http://schema.org/name": [{"@value": "Alice"}]}])
    );
    let doc = json!({"@context": ctx, "@type": "@future", "name": "Alice"});
    assert_eq!(
        expand(&doc, &bundled, &safe()),
        Err(Error::Undefined(
            "a type '@future' that no context defines".into()
        ))
    );
    // Literals are not looked into.
    let doc = json!({"@context": ctx, "name": {"@value": "a:b c"}});
    assert!(expand(&doc, &bundled, &safe()).is_ok());
}

#[test]
fn unknown_contexts_are_named() {
    let doc = json!({"@context": "https://example.com/nope", "x": 1});
    assert_eq!(
        expand(&doc, &bundled, &safe()),
        Err(Error::UnknownContext("https://example.com/nope".into()))
    );
    let doc = json!({"@context": {"@import": "https://example.com/imp"}, "x": 1});
    assert_eq!(
        expand(&doc, &bundled, &safe()),
        Err(Error::UnknownContext("https://example.com/imp".into()))
    );
}
