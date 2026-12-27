// SPDX-License-Identifier: AGPL-3.0-only
//! `brahma._native.Chats`: the saved-chats store (brahma-dataplane `chats`), the one
//! implementation brahma/chats.py wraps.
//!
//! Values cross as JSON text, which both sides read and write the way Python's `json` does, lone
//! surrogate escapes included (`json.dumps` escapes them; `chats::to_json` writes them back the
//! same way), so a chat holding one round-trips. A refused change or an unreadable store raises
//! `ChatStoreError(message, status)`, which chats.py turns into its `ChatError`. Every call
//! releases the GIL while it reads and writes files.

use brahma_dataplane::chats as ch;
use pyo3::create_exception;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde_json::Value;
use std::path::PathBuf;

create_exception!(
    _native,
    ChatStoreError,
    PyValueError,
    "A refused change or an unreadable chat store: args are (message, HTTP status)."
);

fn err(e: ch::ChatError) -> PyErr {
    ChatStoreError::new_err((e.message, e.status))
}

fn parse(text: &str, what: &str) -> PyResult<Value> {
    ch::parse_json(text.as_bytes())
        .map_err(|_| ChatStoreError::new_err((format!("{what}: not JSON"), 400u16)))
}

fn out(v: &Value) -> String {
    ch::to_json(v, false)
}

/// One account's chat store under a BRAHMA_HOME (`account` None: the machine's own).
#[pyclass(name = "Chats", module = "brahma._native", frozen)]
pub struct Chats {
    home: PathBuf,
    account: Option<String>,
}

impl Chats {
    fn store(&self) -> ch::Store {
        ch::Chats::new(self.home.clone()).store(self.account.as_deref())
    }

    fn run<T: Send>(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&ch::Store) -> Result<T, ch::ChatError> + Send,
    ) -> PyResult<T> {
        let s = self.store();
        py.detach(|| f(&s)).map_err(err)
    }
}

#[pymethods]
impl Chats {
    #[new]
    #[pyo3(signature = (home, account=None))]
    fn new(home: PathBuf, account: Option<String>) -> Self {
        Chats { home, account }
    }

    /// The chats folder: HOME/chats, or HOME/users/<account>/chats.
    fn dir(&self) -> PathBuf {
        self.store().dir()
    }

    /// The index file.
    fn index_path(&self) -> PathBuf {
        self.store().index_path()
    }

    /// The listing (JSON): groups, and every chat's {id, title, group, updated, n}, newest first.
    fn summary(&self, py: Python<'_>) -> PyResult<String> {
        self.run(py, |s| s.summary().map(|v| out(&v)))
    }

    /// The index (JSON), a version 1 store moved first.
    fn load(&self, py: Python<'_>) -> PyResult<String> {
        self.run(py, |s| s.load().map(|v| out(&v)))
    }

    /// One chat with its messages (JSON).
    fn get(&self, py: Python<'_>, chat_id: &str) -> PyResult<String> {
        let id = chat_id.to_string();
        self.run(py, move |s| s.get(&id).map(|v| out(&v)))
    }

    /// One change, `body` the POST's JSON ({"op": ...}); the listing plus the chat or group.
    fn apply(&self, py: Python<'_>, body: &str) -> PyResult<String> {
        let body = parse(body, "body")?;
        self.run(py, move |s| s.apply(&body).map(|v| out(&v)))
    }

    /// Imported chats (`items` JSON) added or updated in one write:
    /// {added, updated, removed, full, group} as JSON.
    fn import_chats(&self, py: Python<'_>, items: &str, group_name: &str) -> PyResult<String> {
        let items = parse(items, "items")?;
        let g = group_name.to_string();
        self.run(py, move |s| {
            s.import_chats(&items, &g)
                .map(|r| out(&serde_json::to_value(r).unwrap_or(Value::Null)))
        })
    }

    /// Temporary files and orphan chat files removed: (tmp, orphans).
    fn heal(&self, py: Python<'_>) -> PyResult<(usize, usize)> {
        self.run(py, |s| s.heal().map(|h| (h.tmp, h.orphans)))
    }

    /// Every chat with its messages (JSON list).
    fn all_chats(&self, py: Python<'_>) -> PyResult<String> {
        self.run(py, |s| s.all_chats().map(|v| out(&Value::Array(v))))
    }

    /// The source of every imported chat (JSON list).
    #[pyo3(signature = (read_only=false))]
    fn imported_sources(&self, py: Python<'_>, read_only: bool) -> PyResult<String> {
        self.run(py, move |s| {
            s.imported_sources(read_only)
                .map(|v| out(&Value::Array(v.into_iter().map(Value::String).collect())))
        })
    }
}

/// A chat's messages (JSON) checked and cleaned as a save does (JSON).
#[pyfunction]
fn chat_messages(messages: &str) -> PyResult<String> {
    let v = parse(messages, "messages")?;
    ch::messages(Some(&v))
        .map(|m| out(&Value::Array(m)))
        .map_err(err)
}

/// `new` (JSON list) with the reactions, notes and reply_to of `old` (JSON list or null) carried
/// over where the message at the same place has the same role and content (JSON).
#[pyfunction]
fn chat_keep_reactions(old: &str, new: &str) -> PyResult<String> {
    let old = parse(old, "old")?;
    let new = match parse(new, "new")? {
        Value::Array(a) => a,
        _ => return Err(ChatStoreError::new_err(("new: a list", 400u16))),
    };
    Ok(out(&Value::Array(ch::keep_reactions(
        old.as_array().map(Vec::as_slice),
        new,
    ))))
}

/// The plain facts in `text` ("X is a Y."), as the front reads them out of a finished chat: a JSON
/// list of [subject, predicate, object, confidence]. `source` is "document" or "reply".
#[pyfunction]
fn knowledge_facts(py: Python<'_>, text: &str, source: &str) -> String {
    use brahma_dataplane::chat::knowledge::{facts_from, pattern_triples};
    let facts = py.detach(|| facts_from(&pattern_triples(text), text, source));
    let rows = facts
        .into_iter()
        .map(|f| serde_json::json!([f.s, f.p, f.o, f.confidence]));
    out(&Value::Array(rows.collect()))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("ChatStoreError", m.py().get_type::<ChatStoreError>())?;
    m.add_class::<Chats>()?;
    m.add_function(wrap_pyfunction!(chat_messages, m)?)?;
    m.add_function(wrap_pyfunction!(chat_keep_reactions, m)?)?;
    m.add_function(wrap_pyfunction!(knowledge_facts, m)?)?;
    m.add("CHAT_MAX_CHATS", ch::MAX_CHATS)?;
    m.add("CHAT_MAX_GROUPS", ch::MAX_GROUPS)?;
    m.add("CHAT_MAX_MESSAGES", ch::MAX_MESSAGES)?;
    m.add("CHAT_MAX_BYTES", ch::MAX_CHAT_BYTES)?;
    m.add("CHAT_MAX_TITLE", ch::MAX_TITLE)?;
    m.add("CHAT_REACTIONS", ch::REACTIONS.to_vec())?;
    m.add("CHAT_GROUP_ICONS", ch::GROUP_ICONS.to_vec())?;
    Ok(())
}
