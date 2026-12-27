// SPDX-License-Identifier: AGPL-3.0-only
//! `brahma._native.Tokenizer`, `check_stop` and `cut_stop`: a model's tokenizer and chat template
//! (brahma-engine `tokenizer` and `chattemplate`) with the calls the node makes on a transformers
//! tokenizer, and the stop strings that end a reply (brahma-engine `stops`).
//!
//! `Tokenizer(path)` reads a model's tokenizer folder: tokenizer.json (or tokenizer.model),
//! tokenizer_config.json and chat_template.jinja. Python values cross into the template as they
//! are (dicts keep their order); a template error is a ValueError with the template's message.
//! Encoding, decoding and rendering run with the GIL released.

use std::path::PathBuf;
use std::sync::Arc;

use brahma_engine::chattemplate::{Apply, ChatTemplate};
use brahma_engine::jinja::{Clock, List, Map, Value};
use brahma_engine::stops;
use brahma_engine::tokenizer::Tokenizer;
use pyo3::exceptions::{PyFileNotFoundError, PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};

/// Deeper Python values are refused (the template refuses them too).
const MAX_DEPTH: usize = 256;

fn verr(e: brahma_engine::Error) -> PyErr {
    PyValueError::new_err(e.0)
}

/// A Python value (None, bool, int, float, str, dict, list, tuple) as a template value.
fn to_value(o: &Bound<'_, PyAny>, depth: usize) -> PyResult<Value> {
    if depth > MAX_DEPTH {
        return Err(PyValueError::new_err(
            "chat template arguments nest too deeply",
        ));
    }
    if o.is_none() {
        return Ok(Value::None);
    }
    if let Ok(b) = o.cast::<PyBool>() {
        return Ok(Value::Bool(b.is_true()));
    }
    if o.is_instance_of::<PyInt>() {
        return o
            .extract::<i64>()
            .map(Value::Int)
            .map_err(|_| PyValueError::new_err("an integer too large for a chat template"));
    }
    if let Ok(f) = o.cast::<PyFloat>() {
        return Ok(Value::Float(f.value()));
    }
    if let Ok(s) = o.cast::<PyString>() {
        return Ok(Value::from(s.to_str()?));
    }
    if let Ok(d) = o.cast::<PyDict>() {
        let mut m = Map::new();
        for (k, v) in d.iter() {
            let key = match k.cast::<PyString>() {
                Ok(s) => s.to_str()?.to_string(),
                Err(_) => k.str()?.to_str()?.to_string(),
            };
            m.insert(key, to_value(&v, depth + 1)?);
        }
        return Ok(Value::from(m));
    }
    if let Ok(l) = o.cast::<PyList>() {
        let items = l
            .iter()
            .map(|v| to_value(&v, depth + 1))
            .collect::<PyResult<Vec<_>>>()?;
        return Ok(Value::from(items));
    }
    if let Ok(t) = o.cast::<PyTuple>() {
        let items = t
            .iter()
            .map(|v| to_value(&v, depth + 1))
            .collect::<PyResult<Vec<_>>>()?;
        return Ok(Value::Tuple(Arc::new(List::new(items))));
    }
    if let Ok(i) = o.extract::<i64>() {
        return Ok(Value::Int(i)); // numpy and torch integers
    }
    Err(PyTypeError::new_err(format!(
        "a chat template can't take a {}",
        o.get_type().name()?
    )))
}

/// What `Tokenizer.__call__` returns: `.input_ids`, or `["input_ids"]` as on a transformers
/// BatchEncoding.
#[pyclass(name = "Encoding", module = "brahma._native", frozen)]
pub struct Encoding {
    ids: Vec<u32>,
}

#[pymethods]
impl Encoding {
    #[getter]
    fn input_ids(&self) -> Vec<u32> {
        self.ids.clone()
    }

    fn __getitem__(&self, key: &str) -> PyResult<Vec<u32>> {
        if key == "input_ids" {
            Ok(self.ids.clone())
        } else {
            Err(PyKeyError::new_err(key.to_string()))
        }
    }

    fn __contains__(&self, key: &str) -> bool {
        key == "input_ids"
    }

    fn keys(&self) -> Vec<&'static str> {
        vec!["input_ids"]
    }

    fn __len__(&self) -> usize {
        1
    }

    fn __repr__(&self) -> String {
        format!("{{'input_ids': {:?}}}", self.ids)
    }
}

#[pyclass(name = "Tokenizer", module = "brahma._native", frozen)]
pub struct PyTokenizer {
    tok: Tokenizer,
    /// None when the model has no chat template; Err when it has one this engine can't read.
    template: Result<Option<ChatTemplate>, String>,
}

impl PyTokenizer {
    fn template(&self) -> PyResult<&ChatTemplate> {
        match &self.template {
            Ok(Some(t)) => Ok(t),
            Ok(None) => Err(PyValueError::new_err(
                "this model's tokenizer has no chat template",
            )),
            Err(e) => Err(PyValueError::new_err(e.clone())),
        }
    }
}

/// Token ids from a Python int sequence (a list, or numpy and torch integers).
fn ids_of(ids: &Bound<'_, PyAny>) -> PyResult<Vec<u32>> {
    ids.try_iter()?.map(|i| i?.extract::<u32>()).collect()
}

#[pymethods]
impl PyTokenizer {
    /// The tokenizer of a model's tokenizer folder.
    #[new]
    fn new(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        if !path.is_dir() {
            return Err(PyFileNotFoundError::new_err(format!(
                "{}: no such tokenizer folder",
                path.display()
            )));
        }
        py.detach(|| {
            let tok = Tokenizer::from_dir(&path).map_err(|e| e.0)?;
            let template = ChatTemplate::from_dir(&path).map_err(|e| e.0);
            Ok::<_, String>(PyTokenizer { tok, template })
        })
        .map_err(PyValueError::new_err)
    }

    /// Tokens in the vocabulary, added tokens included.
    fn __len__(&self) -> usize {
        self.tok.vocab_size()
    }

    #[pyo3(signature = (text, add_special_tokens=true))]
    fn __call__(&self, py: Python<'_>, text: &str, add_special_tokens: bool) -> Encoding {
        let ids = py.detach(|| self.tok.encode(text, add_special_tokens));
        Encoding { ids }
    }

    #[pyo3(signature = (ids, skip_special_tokens=false))]
    fn decode(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        skip_special_tokens: bool,
    ) -> PyResult<String> {
        let ids = ids_of(ids)?;
        Ok(py.detach(|| self.tok.decode(&ids, skip_special_tokens)))
    }

    /// One id -> its token (None when the vocabulary has no such id); a list -> a list.
    fn convert_ids_to_tokens<'py>(
        &self,
        py: Python<'py>,
        ids: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if ids.is_instance_of::<PyInt>() {
            let id = ids.extract::<u32>()?;
            return Ok(self.tok.id_token(id).into_pyobject(py)?.into_any());
        }
        let out: Vec<Option<&str>> = ids_of(ids)?
            .into_iter()
            .map(|i| self.tok.id_token(i))
            .collect();
        Ok(out.into_pyobject(py)?.into_any())
    }

    /// One token -> its id (unk_token_id when unknown); a list -> a list.
    fn convert_tokens_to_ids<'py>(
        &self,
        py: Python<'py>,
        tokens: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let id = |t: &str| self.tok.token_id(t).or(self.tok.unk_id());
        if let Ok(s) = tokens.cast::<PyString>() {
            return Ok(id(s.to_str()?).into_pyobject(py)?.into_any());
        }
        let out = tokens
            .try_iter()?
            .map(|t| Ok(id(t?.cast::<PyString>()?.to_str()?)))
            .collect::<PyResult<Vec<Option<u32>>>>()?;
        Ok(out.into_pyobject(py)?.into_any())
    }

    #[getter]
    fn eos_token_id(&self) -> Option<u32> {
        self.tok.eos_id()
    }

    #[getter]
    fn unk_token_id(&self) -> Option<u32> {
        self.tok.unk_id()
    }

    #[getter]
    fn all_special_ids(&self) -> Vec<u32> {
        self.tok.special_ids().to_vec()
    }

    /// The chat template's source; None when the model has none (or one this engine can't read).
    #[getter]
    fn chat_template(&self) -> Option<&str> {
        match &self.template {
            Ok(Some(t)) => Some(t.source()),
            _ => None,
        }
    }

    /// transformers' apply_chat_template: `tools` and `documents` go to the template as they are,
    /// any other keyword (Qwen3's enable_thinking) as a template variable. The token ids, or the
    /// text with tokenize=False.
    #[pyo3(signature = (messages, add_generation_prompt=false, continue_final_message=false,
                        tokenize=true, tools=None, documents=None, **vars))]
    #[allow(clippy::too_many_arguments)]
    fn apply_chat_template<'py>(
        &self,
        py: Python<'py>,
        messages: &Bound<'py, PyAny>,
        add_generation_prompt: bool,
        continue_final_message: bool,
        tokenize: bool,
        tools: Option<&Bound<'py, PyAny>>,
        documents: Option<&Bound<'py, PyAny>>,
        vars: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let template = self.template()?;
        let mut extra = Map::new();
        if let Some(vars) = vars {
            for (k, v) in vars.iter() {
                extra.insert(k.cast::<PyString>()?.to_str()?, to_value(&v, 0)?);
            }
        }
        let opts = Apply {
            tools: tools.map(|t| to_value(t, 0)).transpose()?,
            documents: documents.map(|d| to_value(d, 0)).transpose()?,
            add_generation_prompt,
            continue_final_message,
            vars: extra,
            now: Clock::now_local(),
        };
        let messages = to_value(messages, 0)?;
        if !tokenize {
            let text = py
                .detach(|| template.apply(&messages, &opts))
                .map_err(verr)?;
            return Ok(PyString::new(py, &text).into_any());
        }
        let ids = py
            .detach(|| {
                template
                    .apply(&messages, &opts)
                    .map(|text| self.tok.encode(&text, false))
            })
            .map_err(verr)?;
        Ok(ids.into_pyobject(py)?.into_any())
    }
}

/// The request's `stop` (None, a string or a list of strings) as a list, checked.
#[pyfunction]
#[pyo3(signature = (stop=None))]
fn check_stop(stop: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<String>> {
    let bad = || {
        PyValueError::new_err(format!(
            "stop: at most {} strings of 1-{} characters",
            stops::MAX_STOPS,
            stops::MAX_STOP_CHARS
        ))
    };
    let list = match stop {
        None => Vec::new(),
        Some(s) if s.is_none() => Vec::new(),
        Some(s) => {
            if let Ok(s) = s.cast::<PyString>() {
                vec![s.to_str().map_err(|_| bad())?.to_string()]
            } else if let Ok(l) = s.cast::<PyList>() {
                l.iter()
                    .map(|x| {
                        x.cast::<PyString>()
                            .map_err(|_| bad())?
                            .to_str()
                            .map(str::to_string)
                            .map_err(|_| bad())
                    })
                    .collect::<PyResult<Vec<String>>>()?
            } else {
                return Err(bad());
            }
        }
    };
    stops::check_stop(&list).map_err(verr)?;
    Ok(list)
}

/// -> (text up to the first stop string, whether one came up, how many characters of it may be
/// sent now: a tail that could be the start of a stop string waits for the next token).
#[pyfunction]
fn cut_stop(text: &str, stops: Vec<String>) -> (String, bool, usize) {
    let (keep, hit, safe) = stops::cut_stop(text, &stops);
    (text[..keep].to_string(), hit, text[..safe].chars().count())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTokenizer>()?;
    m.add_class::<Encoding>()?;
    m.add_function(wrap_pyfunction!(check_stop, m)?)?;
    m.add_function(wrap_pyfunction!(cut_stop, m)?)?;
    Ok(())
}
